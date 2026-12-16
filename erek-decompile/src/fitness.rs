//! Per-[`Op`] decompilation fitness taxonomy (`Trivial`, `NeedsWork`, `Hard`),
//! Stage-A classification, and documented guard-elision and fallback reasons.
//!
//! Workspace coverage histograms and fallback-honesty gates key directly off
//! [`fitness_of`], [`elision_reason`], and [`fallback_note`], making this
//! module the single executable source of truth for expressed, elided, and
//! fallback IR operations across both `Dialect::DynamicEcma` and
//! `Dialect::StaticArkTS`.

use erek_ir::op::Op;

/// Per-[`Op`] decompilation fitness class (`Trivial`, `NeedsWork`, or `Hard`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Fitness {
    /// Trivially expressible via a direct 1-to-1 syntactic mapping at Stage A
    /// (`36` [`Op`] variants, including `StoreGlobalRecord`, `TryStoreGlobal`,
    /// `AwaitUncaught`, and `Debugger`).
    Trivial,
    /// Requires multi-instruction Stage-A or Stage-B folding, control-flow or
    /// state-machine reconstruction, lexical/module slot naming, or typed
    /// `Dialect::StaticArkTS` recovery.
    NeedsWork,
    /// Coroutine/iterator driver plumbing or runtime-only construct with no
    /// standalone ECMAScript surface syntax (`9` [`Op`] variants; folded away
    /// when part of a recognized generator/async pattern, or emitted as an
    /// explicit loud fallback comment otherwise).
    Hard,
}

/// The stable op name used in dumps and the coverage histogram.
pub fn op_name(op: &Op) -> &'static str {
    use Op::*;
    match op {
        BinaryOp { .. } => "BinaryOp",
        UnaryOp { .. } => "UnaryOp",
        Compare { .. } => "Compare",
        Mov { .. } => "Mov",
        LoadConst(_) => "LoadConst",
        AllocObject { .. } => "AllocObject",
        AllocArray { .. } => "AllocArray",
        AllocRegExp { .. } => "AllocRegExp",
        AllocClosure { .. } => "AllocClosure",
        LoadProp { .. } => "LoadProp",
        StoreProp { .. } => "StoreProp",
        LoadPropIdx { .. } => "LoadPropIdx",
        StorePropIdx { .. } => "StorePropIdx",
        LoadPropDyn { .. } => "LoadPropDyn",
        StorePropDyn { .. } => "StorePropDyn",
        StoreOwnPropName { .. } => "StoreOwnPropName",
        StoreOwnPropDyn { .. } => "StoreOwnPropDyn",
        StoreOwnPropIdx { .. } => "StoreOwnPropIdx",
        DefineMethod { .. } => "DefineMethod",
        DeleteProp { .. } => "DeleteProp",
        TestProp { .. } => "TestProp",
        CopyDataProps { .. } => "CopyDataProps",
        SetObjectWithProto { .. } => "SetObjectWithProto",
        ArraySpread { .. } => "ArraySpread",
        CreateObjectWithExcludedKeys { .. } => "CreateObjectWithExcludedKeys",
        DefineGetterSetterByValue { .. } => "DefineGetterSetterByValue",
        GetTemplateObject { .. } => "GetTemplateObject",
        CreateIterResultObj { .. } => "CreateIterResultObj",
        GetIterator { .. } => "GetIterator",
        GetAsyncIterator { .. } => "GetAsyncIterator",
        IteratorNext { .. } => "IteratorNext",
        IteratorReturn { .. } => "IteratorReturn",
        IteratorThrow { .. } => "IteratorThrow",
        GetPropIterator { .. } => "GetPropIterator",
        NextPropName { .. } => "NextPropName",
        NewLexEnv { .. } => "NewLexEnv",
        NewLexEnvWithName { .. } => "NewLexEnvWithName",
        PopLexEnv => "PopLexEnv",
        GetEnv { .. } => "GetEnv",
        GetLexVar { .. } => "GetLexVar",
        PutLexVar { .. } => "PutLexVar",
        TryGetGlobal { .. } => "TryGetGlobal",
        StoreGlobal { .. } => "StoreGlobal",
        StoreGlobalRecord { .. } => "StoreGlobalRecord",
        TryStoreGlobal { .. } => "TryStoreGlobal",
        LoadModuleVar { .. } => "LoadModuleVar",
        StoreModuleVar { .. } => "StoreModuleVar",
        GetModuleNamespace { .. } => "GetModuleNamespace",
        DynamicImport { .. } => "DynamicImport",
        RequireModule { .. } => "RequireModule",
        Call { .. } => "Call",
        DefineFunc { .. } => "DefineFunc",
        DefineClass(_) => "DefineClass",
        DefineSendableClass(_) => "DefineSendableClass",
        LoadPrivate { .. } => "LoadPrivate",
        StorePrivate { .. } => "StorePrivate",
        DefinePrivate { .. } => "DefinePrivate",
        TestPrivate { .. } => "TestPrivate",
        CreatePrivateNames { .. } => "CreatePrivateNames",
        Throw { .. } => "Throw",
        ThrowIfSuperNotCalled { .. } => "ThrowIfSuperNotCalled",
        ThrowUndefinedIfHole { .. } => "ThrowUndefinedIfHole",
        ThrowUndefinedIfHoleWithName { .. } => "ThrowUndefinedIfHoleWithName",
        ThrowNotExists => "ThrowNotExists",
        ThrowPatternNonCoercible => "ThrowPatternNonCoercible",
        ThrowDeleteSuperProperty => "ThrowDeleteSuperProperty",
        ThrowConstAssignment { .. } => "ThrowConstAssignment",
        ThrowIfNotObject { .. } => "ThrowIfNotObject",
        CreateGenerator { .. } => "CreateGenerator",
        CreateAsyncGenerator { .. } => "CreateAsyncGenerator",
        SetGeneratorState { .. } => "SetGeneratorState",
        SuspendGenerator { .. } => "SuspendGenerator",
        ResumeGenerator { .. } => "ResumeGenerator",
        GetResumeMode { .. } => "GetResumeMode",
        Await { .. } => "Await",
        AwaitUncaught { .. } => "AwaitUncaught",
        AsyncFunctionEnter => "AsyncFunctionEnter",
        AsyncResolve { .. } => "AsyncResolve",
        AsyncReject { .. } => "AsyncReject",
        AsyncGeneratorResolve { .. } => "AsyncGeneratorResolve",
        AsyncGeneratorReject { .. } => "AsyncGeneratorReject",
        NotifyConcurrentResult { .. } => "NotifyConcurrentResult",
        LoadSymbol => "LoadSymbol",
        LoadNewTarget => "LoadNewTarget",
        LoadGlobalObject => "LoadGlobalObject",
        LoadFunction => "LoadFunction",
        GetUnmappedArgs => "GetUnmappedArgs",
        CopyRestArgs { .. } => "CopyRestArgs",
        LoadSuper { .. } => "LoadSuper",
        StoreSuper { .. } => "StoreSuper",
        StaticUnary { .. } => "StaticUnary",
        StaticBinary { .. } => "StaticBinary",
        StaticCompare { .. } => "StaticCompare",
        StaticCast { .. } => "StaticCast",
        CheckCast { .. } => "CheckCast",
        StaticInstanceOf { .. } => "StaticInstanceOf",
        LoadType { .. } => "LoadType",
        NewObject { .. } => "NewObject",
        NewArray { .. } => "NewArray",
        ArrayLen { .. } => "ArrayLen",
        LoadField { .. } => "LoadField",
        StoreField { .. } => "StoreField",
        LoadStaticField { .. } => "LoadStaticField",
        StoreStaticField { .. } => "StoreStaticField",
        LoadElem { .. } => "LoadElem",
        StoreElem { .. } => "StoreElem",
        CallStatic { .. } => "CallStatic",
        CallVirt { .. } => "CallVirt",
        EtsLoadByName { .. } => "EtsLoadByName",
        EtsStoreByName { .. } => "EtsStoreByName",
        EtsCallByName { .. } => "EtsCallByName",
        EtsNullCheck { .. } => "EtsNullCheck",
        EtsEquals { .. } => "EtsEquals",
        EtsTypeOf { .. } => "EtsTypeOf",
        EtsIsTrue { .. } => "EtsIsTrue",
        EtsNullValue => "EtsNullValue",
        EtsIsNullValue { .. } => "EtsIsNullValue",
        EtsAsyncOp { .. } => "EtsAsyncOp",
        Branch { .. } => "Branch",
        CondBranch { .. } => "CondBranch",
        Switch(_) => "Switch",
        Return { .. } => "Return",
        Phi { .. } => "Phi",
        Unreachable => "Unreachable",
        Debugger => "Debugger",
    }
}

/// Classify `op` into its [`Fitness`] tier ([`Fitness::Trivial`],
/// [`Fitness::NeedsWork`], or [`Fitness::Hard`]).
pub fn fitness_of(op: &Op) -> Fitness {
    use Op::*;
    match op {
        // ── T = 36 (trivially expressible via direct Stage-A syntactic mapping) ──
        BinaryOp { .. }
        | Compare { .. }
        | Mov { .. }
        | LoadConst(_)
        | AllocRegExp { .. }
        | LoadProp { .. }
        | StoreProp { .. }
        | LoadPropIdx { .. }
        | StorePropIdx { .. }
        | LoadPropDyn { .. }
        | StorePropDyn { .. }
        | DeleteProp { .. }
        | TestProp { .. }
        | TryGetGlobal { .. }
        | StoreGlobal { .. }
        // N72-C4: recovers to the same GlobalStore statement as
        // StoreGlobal (documented fold — recover.rs Stmt::GlobalStore),
        // so the same Trivial class applies.
        | StoreGlobalRecord { .. }
        | TryStoreGlobal { .. }
        | GetModuleNamespace { .. }
        | DynamicImport { .. }
        | RequireModule { .. }
        | Throw { .. }
        | Await { .. }
        | AwaitUncaught { .. }
        | LoadSymbol
        | LoadNewTarget
        | LoadGlobalObject
        | LoadFunction
        | GetUnmappedArgs
        | LoadSuper { .. }
        | StoreSuper { .. }
        | Branch { .. }
        | CondBranch { .. }
        | Switch(_)
        | Return { .. }
        | Unreachable
        | Debugger => Fitness::Trivial,
        // ── H (driver plumbing / no surface syntax) ──
        IteratorReturn { .. }
        | IteratorThrow { .. }
        | DefineSendableClass(_)
        | ResumeGenerator { .. }
        | GetResumeMode { .. }
        | AsyncResolve { .. }
        | AsyncReject { .. }
        | AsyncGeneratorResolve { .. }
        | AsyncGeneratorReject { .. } => Fitness::Hard,
        // ── N (everything else) ──
        _ => Fitness::NeedsWork,
    }
}

/// Whether `op` is one of the 28 `Dialect::StaticArkTS` typed compute, OOP, or
/// ETS operations (`#65`; full typed ArkTS 1.2 recovery lands in `#68`).
#[inline]
pub const fn is_static_op(op: &Op) -> bool {
    use Op::*;
    matches!(
        op,
        StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | LoadType { .. }
            | NewObject { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadField { .. }
            | StoreField { .. }
            | LoadStaticField { .. }
            | StoreStaticField { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | CallStatic { .. }
            | CallVirt { .. }
            | EtsLoadByName { .. }
            | EtsStoreByName { .. }
            | EtsCallByName { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. }
    )
}

/// The documented elision reason for the `Throw*` guard family (and the
/// async/generator/concurrent machinery bookkeeping) — `Some` iff Stage A
/// elides the op on purpose ("the `Throw*` guard family → elided", rows
/// 58–65/72, R6: a future `--keep-guards` flag re-enables them).
pub fn elision_reason(op: &Op) -> Option<&'static str> {
    use Op::*;
    Some(match op {
        ThrowIfSuperNotCalled { .. } => {
            "derived-ctor `this` guard; emitted source proves the condition can't fire (§5 row 58)"
        }
        ThrowUndefinedIfHole { .. } => {
            "TDZ guard; emitted source has no TDZ-hole reads (§5 row 59)"
        }
        ThrowUndefinedIfHoleWithName { .. } => {
            "TDZ guard (compile-time name); emitted source has no TDZ-hole reads (§5 row 60)"
        }
        ThrowConstAssignment { .. } => {
            "const-violation guard; elided — the const binding is reconstructed (§5 row 64)"
        }
        ThrowIfNotObject { .. } => {
            "for-in/for-of coercion guard; elided in loop reconstruction (§5 row 65)"
        }
        AsyncFunctionEnter => {
            "async-machinery entry; recognized and elided inside `async function` emission (§5 row 72)"
        }
        SetGeneratorState { .. } => {
            "generator state-machine transition bookkeeping; implicit in `function*`/`async function*` control flow"
        }
        NotifyConcurrentResult { .. } => {
            "ArkTS @Concurrent result notification; the function's `return` carries the source value"
        }
        EtsAsyncOp {
            kind: erek_ir::EtsAsyncKind::Dispatch,
            ..
        } => {
            "ArkTS 1.2 stackless coroutine entry/resume dispatch; implicit in `async` control flow (#68)"
        }
        _ => return None,
    })
}

/// The note attached to the hard-7 / Stage-A fallback nodes.
pub fn fallback_note(op: &Op) -> &'static str {
    use Op::*;
    match op {
        IteratorReturn { .. } | IteratorThrow { .. } => {
            "iterator-cleanup protocol (H); folding into for-of's implicit cleanup is d-P3 pattern work (§5 rows 32-33)"
        }
        DefineSendableClass(_) => {
            "ArkTS sendable/shared class (H); no JS surface syntax — emitted as `class` + `/* sendable */` at best (§5 row 51)"
        }
        ResumeGenerator { .. } | GetResumeMode { .. } => {
            "generator/async-driver plumbing (H); folds with SuspendGenerator into plain `yield` at Stage B (folds::generator_machine_fold, d-P11) or into plain `await` control flow in async bodies (folds::async_machine_fold, N68 remainder; §5 rows 68-69, R4)"
        }
        AsyncResolve { .. } | AsyncReject { .. } | AsyncGeneratorReject { .. } => {
            "async promise plumbing (H); the es2abc completion pair folds to plain `return`/`throw` at Stage B (folds::async_driver_fold, N68/G6 — the lift now carries the acc value; §5 rows 73-74, R4)"
        }
        AsyncGeneratorResolve { .. } => {
            "async-generator step resolution plumbing (H); folds to plain `yield`/`return` at Stage B (folds::async_generator_machine_fold, d-P14)"
        }
        ThrowDeleteSuperProperty => {
            "`delete super.x` reconstruction (N); the throw IS the delete's semantics, but the op carries no object operand — the member expression is unrecoverable at Stage A (§5 row 63)"
        }
        EtsAsyncOp {
            kind:
                erek_ir::EtsAsyncKind::Dispatch
                | erek_ir::EtsAsyncKind::Resolve
                | erek_ir::EtsAsyncKind::Reject,
            ..
        } => "ArkTS 1.2 coroutine driver plumbing (H); typed async recovery lands in #68",
        StaticUnary { .. }
        | StaticBinary { .. }
        | StaticCompare { .. }
        | StaticCast { .. }
        | CheckCast { .. }
        | StaticInstanceOf { .. }
        | LoadType { .. }
        | NewObject { .. }
        | NewArray { .. }
        | ArrayLen { .. }
        | LoadField { .. }
        | StoreField { .. }
        | LoadStaticField { .. }
        | StoreStaticField { .. }
        | LoadElem { .. }
        | StoreElem { .. }
        | CallStatic { .. }
        | CallVirt { .. }
        | EtsLoadByName { .. }
        | EtsStoreByName { .. }
        | EtsCallByName { .. }
        | EtsNullCheck { .. }
        | EtsEquals { .. }
        | EtsTypeOf { .. }
        | EtsIsTrue { .. }
        | EtsNullValue
        | EtsIsNullValue { .. }
        | EtsAsyncOp {
            kind: erek_ir::EtsAsyncKind::Await | erek_ir::EtsAsyncKind::Unpack,
            ..
        } => "StaticArkTS typed op (N); typed ArkTS 1.2 recovery lands in #68",
        _ => "unhandled at Stage A",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::{EmitOptions, decompile_module};
    use crate::names::op_name_hint;
    use crate::recover::{Outcome, recover_func};
    use erek_ir::function::{Block, FunctionData, Inst, Value, ValueDef};
    use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, InstId, ValueId};
    use erek_ir::module::{ClassData, Dialect, FieldData, FunctionKind, Modifiers, Module};
    use erek_ir::op::{
        EtsAsyncKind, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticElemTy, StaticScalarTy,
        StaticUnOp,
    };
    use erek_ir::ty::{StaticTy, Ty};

    fn push_void(m: &mut Module, b: BlockId, op: Op) -> InstId {
        assert!(!op.has_result(), "{op:?} unexpectedly produces a result");
        let iid = InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: b,
            loc: None,
        });
        m.block_mut(b).unwrap().insts.push(iid);
        iid
    }

    fn push_val(m: &mut Module, b: BlockId, ty: Ty, op: Op) -> ValueId {
        assert!(op.has_result(), "{op:?} produces no result");
        let iid = InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty,
        });
        m.block_mut(b).unwrap().insts.push(iid);
        vid
    }

    fn add_param(m: &mut Module, f: FuncId, ty: Ty) -> ValueId {
        let idx = m.func(f).unwrap().params.len() as u16;
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(idx),
            ty,
        });
        m.func_mut(f).unwrap().params.push(vid);
        vid
    }

    #[test]
    fn static_arkts_all_28_ops_classify_and_decompile_honestly_without_panic() {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);

        let desc_sample = m.sym.intern("Lpkg/Sample;");
        let name_sample = m.sym.intern("Sample");
        let mut sample_cls = ClassData::new(desc_sample, name_sample);
        let sym_count = m.sym.intern("count");
        let sym_shared = m.sym.intern("sharedCount");
        sample_cls.fields.push(FieldData {
            name: sym_count,
            ty: Ty::Static(StaticTy::I32),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        sample_cls.fields.push(FieldData {
            name: sym_shared,
            ty: Ty::Static(StaticTy::I32),
            modifiers: Modifiers::PUBLIC | Modifiers::STATIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        let cls_sample = ClassId::new(0);
        m.classes.push(sample_cls);

        let desc_arr = m.sym.intern("[I");
        let cls_arr = ClassId::new(1);
        m.classes.push(ClassData::new(desc_arr, desc_arr));

        let fld_inst = FieldId::new(0);
        let fld_static = FieldId::new(1);

        // External helper targets for CallStatic and CallVirt.
        let sym_static_helper = m.sym.intern("staticHelper");
        let fn_static_helper = FuncId::new(0);
        let mut fd_static_helper = FunctionData::with_dialect_and_modifiers(
            cls_sample,
            sym_static_helper,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        );
        fd_static_helper.is_external = true;
        m.functions.push(fd_static_helper);

        let sym_virt_helper = m.sym.intern("virtHelper");
        let fn_virt_helper = FuncId::new(1);
        let mut fd_virt_helper = FunctionData::with_dialect_and_modifiers(
            cls_sample,
            sym_virt_helper,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::EXTERNAL,
        );
        fd_virt_helper.is_external = true;
        m.functions.push(fd_virt_helper);

        // Synthetic StaticArkTS instance method exercising all 28 static Op variants.
        let sym_run = m.sym.intern("runStatic");
        let fn_run = FuncId::new(2);
        let b0 = BlockId::new(0);
        m.blocks.push(Block::default());
        let mut fd_run = FunctionData::with_dialect_and_modifiers(
            cls_sample,
            sym_run,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC,
        );
        fd_run.blocks.push(b0);
        m.functions.push(fd_run);
        m.classes[0].methods = vec![fn_static_helper, fn_virt_helper, fn_run];

        let ref_ty = Ty::Static(StaticTy::Reference(cls_sample));
        let arr_ty = Ty::Static(StaticTy::Reference(cls_arr));
        let i32_ty = Ty::Static(StaticTy::I32);
        let i64_ty = Ty::Static(StaticTy::I64);
        let u1_ty = Ty::Static(StaticTy::U1);

        let _p_this = add_param(&mut m, fn_run, ref_ty.clone());
        let p_num = add_param(&mut m, fn_run, i32_ty.clone());

        let sym_named_prop = m.sym.intern("namedProp");
        let sym_named_method = m.sym.intern("namedMethod");

        // 1. EtsAsyncOp (Dispatch — void)
        push_void(
            &mut m,
            b0,
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Dispatch,
                arg: None,
            },
        );
        // 2-5. StaticUnary, StaticBinary, StaticCompare, StaticCast
        let v_un = push_val(
            &mut m,
            b0,
            i32_ty.clone(),
            Op::StaticUnary {
                op: StaticUnOp::Neg,
                ty: StaticScalarTy::I32,
                src: p_num,
            },
        );
        let v_bin = push_val(
            &mut m,
            b0,
            i32_ty.clone(),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: v_un,
                rhs: p_num,
            },
        );
        let v_cmp = push_val(
            &mut m,
            b0,
            u1_ty.clone(),
            Op::StaticCompare {
                op: StaticCmpOp::Lt,
                ty: StaticCmpTy::I32,
                lhs: v_bin,
                rhs: p_num,
            },
        );
        let v_cast_num = push_val(
            &mut m,
            b0,
            i64_ty,
            Op::StaticCast {
                from: StaticScalarTy::I32,
                to: StaticScalarTy::I64,
                src: v_bin,
            },
        );
        // 6-9. LoadType, NewObject, CheckCast, StaticInstanceOf
        let v_ty_lit = push_val(
            &mut m,
            b0,
            ref_ty.clone(),
            Op::LoadType { class: cls_sample },
        );
        let v_obj = push_val(
            &mut m,
            b0,
            ref_ty.clone(),
            Op::NewObject { class: cls_sample },
        );
        let v_checked = push_val(
            &mut m,
            b0,
            ref_ty.clone(),
            Op::CheckCast {
                val: v_obj,
                target: cls_sample,
                non_null: true,
            },
        );
        let v_inst_of = push_val(
            &mut m,
            b0,
            u1_ty.clone(),
            Op::StaticInstanceOf {
                val: v_checked,
                target: cls_sample,
            },
        );
        // 10-13. NewArray, ArrayLen, StoreElem (void), LoadElem
        let v_arr = push_val(
            &mut m,
            b0,
            arr_ty,
            Op::NewArray {
                array_class: cls_arr,
                len: v_bin,
            },
        );
        let v_arr_len = push_val(&mut m, b0, i32_ty.clone(), Op::ArrayLen { arr: v_arr });
        push_void(
            &mut m,
            b0,
            Op::StoreElem {
                arr: v_arr,
                idx: v_arr_len,
                val: v_bin,
                elem_ty: StaticElemTy::I32,
            },
        );
        let v_elem = push_val(
            &mut m,
            b0,
            i32_ty.clone(),
            Op::LoadElem {
                arr: v_arr,
                idx: p_num,
                elem_ty: StaticElemTy::I32,
            },
        );
        // 14-17. StoreField (void), LoadField, StoreStaticField (void), LoadStaticField
        push_void(
            &mut m,
            b0,
            Op::StoreField {
                obj: v_checked,
                class: cls_sample,
                field: fld_inst,
                val: v_elem,
            },
        );
        let v_fld = push_val(
            &mut m,
            b0,
            i32_ty.clone(),
            Op::LoadField {
                obj: v_checked,
                class: cls_sample,
                field: fld_inst,
            },
        );
        push_void(
            &mut m,
            b0,
            Op::StoreStaticField {
                class: cls_sample,
                field: fld_static,
                val: v_fld,
            },
        );
        let v_sfld = push_val(
            &mut m,
            b0,
            i32_ty.clone(),
            Op::LoadStaticField {
                class: cls_sample,
                field: fld_static,
            },
        );
        // 18-19. CallStatic, CallVirt
        let v_call_s = push_val(
            &mut m,
            b0,
            i32_ty.clone(),
            Op::CallStatic {
                callee: fn_static_helper,
                args: Box::new([v_sfld, v_cmp, v_inst_of]),
            },
        );
        let v_call_v = push_val(
            &mut m,
            b0,
            ref_ty.clone(),
            Op::CallVirt {
                callee: fn_virt_helper,
                receiver: v_checked,
                args: Box::new([v_call_s, v_cast_num, v_ty_lit]),
            },
        );
        // 20-23. EtsStoreByName (void), EtsLoadByName, EtsCallByName, EtsNullCheck (void)
        push_void(
            &mut m,
            b0,
            Op::EtsStoreByName {
                obj: v_checked,
                field: sym_named_prop,
                val: v_call_v,
            },
        );
        let v_ets_ld = push_val(
            &mut m,
            b0,
            ref_ty.clone(),
            Op::EtsLoadByName {
                obj: v_checked,
                field: sym_named_prop,
            },
        );
        let v_ets_call = push_val(
            &mut m,
            b0,
            ref_ty.clone(),
            Op::EtsCallByName {
                receiver: v_checked,
                method: sym_named_method,
                args: Box::new([v_ets_ld]),
            },
        );
        push_void(&mut m, b0, Op::EtsNullCheck { val: v_ets_call });
        // 24-28. EtsEquals, EtsTypeOf, EtsIsTrue, EtsNullValue, EtsIsNullValue + remaining EtsAsyncOp kinds
        let v_ets_eq = push_val(
            &mut m,
            b0,
            u1_ty.clone(),
            Op::EtsEquals {
                strict: true,
                lhs: v_checked,
                rhs: v_ets_call,
            },
        );
        let v_ets_ty = push_val(&mut m, b0, ref_ty.clone(), Op::EtsTypeOf { val: v_ets_eq });
        let v_ets_true = push_val(&mut m, b0, u1_ty.clone(), Op::EtsIsTrue { val: v_ets_ty });
        let v_ets_null = push_val(&mut m, b0, ref_ty.clone(), Op::EtsNullValue);
        let v_ets_is_null = push_val(&mut m, b0, u1_ty, Op::EtsIsNullValue { val: v_ets_null });
        let v_await = push_val(
            &mut m,
            b0,
            ref_ty.clone(),
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Await,
                arg: Some(v_ets_true),
            },
        );
        let v_unpack = push_val(
            &mut m,
            b0,
            ref_ty.clone(),
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Unpack,
                arg: Some(v_await),
            },
        );
        let _v_resolve = push_val(
            &mut m,
            b0,
            ref_ty.clone(),
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Resolve,
                arg: Some(v_unpack),
            },
        );
        let v_reject = push_val(
            &mut m,
            b0,
            ref_ty,
            Op::EtsAsyncOp {
                kind: EtsAsyncKind::Reject,
                arg: Some(v_ets_is_null),
            },
        );
        push_void(
            &mut m,
            b0,
            Op::Return {
                value: Some(v_reject),
            },
        );

        let report = erek_ir::verify_module(&m);
        assert!(report.errors.is_empty(), "{:?}", report.errors);

        let expected_static_names = [
            "StaticUnary",
            "StaticBinary",
            "StaticCompare",
            "StaticCast",
            "CheckCast",
            "StaticInstanceOf",
            "LoadType",
            "NewObject",
            "NewArray",
            "ArrayLen",
            "LoadField",
            "StoreField",
            "LoadStaticField",
            "StoreStaticField",
            "LoadElem",
            "StoreElem",
            "CallStatic",
            "CallVirt",
            "EtsLoadByName",
            "EtsStoreByName",
            "EtsCallByName",
            "EtsNullCheck",
            "EtsEquals",
            "EtsTypeOf",
            "EtsIsTrue",
            "EtsNullValue",
            "EtsIsNullValue",
            "EtsAsyncOp",
        ];
        assert_eq!(expected_static_names.len(), 28);

        for inst in &m.insts {
            if matches!(inst.op, Op::Return { .. }) {
                assert!(!is_static_op(&inst.op));
                assert_eq!(fitness_of(&inst.op), Fitness::Trivial);
                continue;
            }
            assert!(is_static_op(&inst.op), "{:?}", inst.op);
            assert!(
                expected_static_names.contains(&op_name(&inst.op)),
                "unexpected op_name for {:?}",
                inst.op
            );
            let expect_elided = matches!(
                inst.op,
                Op::EtsAsyncOp {
                    kind: EtsAsyncKind::Dispatch,
                    ..
                }
            );
            assert_eq!(
                elision_reason(&inst.op).is_some(),
                expect_elided,
                "{:?}",
                inst.op
            );
            assert_eq!(fitness_of(&inst.op), Fitness::NeedsWork, "{:?}", inst.op);
        }

        // Verify symbol hints on the 7 named/field/call static ops.
        assert_eq!(
            op_name_hint(
                &m,
                &Op::LoadField {
                    obj: p_num,
                    class: cls_sample,
                    field: fld_inst,
                }
            )
            .as_deref(),
            Some("count")
        );
        assert_eq!(
            op_name_hint(
                &m,
                &Op::LoadStaticField {
                    class: cls_sample,
                    field: fld_static,
                }
            )
            .as_deref(),
            Some("sharedCount")
        );
        assert_eq!(
            op_name_hint(
                &m,
                &Op::CallStatic {
                    callee: fn_static_helper,
                    args: Box::new([]),
                }
            )
            .as_deref(),
            Some("staticHelper")
        );
        assert_eq!(
            op_name_hint(
                &m,
                &Op::CallVirt {
                    callee: fn_virt_helper,
                    receiver: p_num,
                    args: Box::new([]),
                }
            )
            .as_deref(),
            Some("virtHelper")
        );
        assert_eq!(
            op_name_hint(
                &m,
                &Op::EtsLoadByName {
                    obj: p_num,
                    field: sym_named_prop,
                }
            )
            .as_deref(),
            Some("namedProp")
        );
        assert_eq!(
            op_name_hint(
                &m,
                &Op::EtsStoreByName {
                    obj: p_num,
                    field: sym_named_prop,
                    val: p_num,
                }
            )
            .as_deref(),
            Some("namedProp")
        );
        assert_eq!(
            op_name_hint(
                &m,
                &Op::EtsCallByName {
                    receiver: p_num,
                    method: sym_named_method,
                    args: Box::new([]),
                }
            )
            .as_deref(),
            Some("namedMethod")
        );

        let rf = recover_func(&m, fn_run);
        for name in expected_static_names {
            let stat = rf
                .histogram
                .get(name)
                .unwrap_or_else(|| panic!("missing {name} in Stage-A histogram"));
            assert_eq!(
                stat.get(Outcome::Fallback),
                0,
                "{name} must not fall back at Stage A: {stat:?}"
            );
            match name {
                "EtsAsyncOp" => {
                    assert_eq!(stat.get(Outcome::Elided), 1, "{name}: {stat:?}");
                    assert_eq!(stat.get(Outcome::Plumbing), 4, "{name}: {stat:?}");
                }
                _ => {
                    assert!(
                        stat.get(Outcome::Expressed) >= 1,
                        "{name} must record Outcome::Expressed: {stat:?}"
                    );
                }
            }
        }

        let d1 = decompile_module(&m, &EmitOptions::default());
        let d2 = decompile_module(&m, &EmitOptions::default());
        assert_eq!(d1.text, d2.text);
        assert_eq!(d1.stats, d2.stats);
        assert!(
            d1.stats.fallback_comments.is_empty(),
            "unexpected fallback comments: {:?}\n{}",
            d1.stats.fallback_comments,
            d1.text
        );
        let code_lines: String = d1
            .text
            .lines()
            .filter(|l| !l.starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(!code_lines.contains("/* fallback"), "{}", d1.text);
        assert!(!code_lines.contains("/*fallback"), "{}", d1.text);
        assert!(d1.text.contains("class Sample"), "{}", d1.text);
        assert!(d1.text.contains("async runStatic("), "{}", d1.text);
        assert!(d1.text.contains("new Sample()"), "{}", d1.text);
        assert!(d1.text.contains("new FixedArray<int>("), "{}", d1.text);
        assert!(d1.text.contains(".toLong()"), "{}", d1.text);
        assert!(d1.text.contains("instanceof Sample"), "{}", d1.text);
        assert!(d1.text.contains("Sample.sharedCount"), "{}", d1.text);
        assert!(d1.text.contains("Sample.staticHelper("), "{}", d1.text);
        assert!(d1.text.contains(".virtHelper("), "{}", d1.text);
        assert!(d1.text.contains(".namedProp"), "{}", d1.text);
        assert!(d1.text.contains(".namedMethod("), "{}", d1.text);
        assert!(d1.text.contains("typeof "), "{}", d1.text);
        assert!(d1.text.contains("await "), "{}", d1.text);
        assert!(d1.text.contains("throw "), "{}", d1.text);
    }
}
