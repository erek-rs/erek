//! Unit tests for [`crate::op`] single-point visitors, arity contracts, and
//! opcode predicates.

use super::*;
use crate::consts::Const;

// ── Single-point operand & entity visitors ───────────────────────────────

/// The two single-point operand accessors must agree (drift guard
/// behind the verifier's arity check).
#[test]
fn operands_and_operands_mut_agree() {
    let v = || ValueId::new(1);
    let s = Sym::new(0);
    let mut ops = vec![
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: v(),
            rhs: v(),
        },
        Op::UnaryOp {
            op: UnOp::Minus,
            operand: v(),
        },
        Op::Mov { src: v() },
        Op::LoadConst(ConstId::new(0)),
        Op::AllocObject {
            shape: ConstId::new(0),
        },
        Op::LoadProp {
            object: v(),
            name: s,
        },
        Op::StorePropIdx {
            object: v(),
            index: v(),
            value: v(),
        },
        Op::DeleteProp {
            object: v(),
            key: v(),
        },
        Op::LoadPropIdx {
            object: v(),
            index: v(),
        },
        Op::LoadPropDyn {
            object: v(),
            key: v(),
        },
        Op::TestProp {
            object: v(),
            key: PropKey::Dynamic(v()),
        },
        Op::Call {
            callee: v(),
            this: Some(v()),
            args: vec![v(), v()],
            kind: CallKind::Direct,
        },
        Op::DefineFunc {
            body: FuncId::new(0),
            env: EnvBase::Current,
            captures: vec![Capture::new(s, v())],
            length: 2,
        },
        Op::Phi { entries: vec![] },
        Op::Branch {
            dest: BlockId::new(0),
        },
        Op::Return { value: Some(v()) },
        Op::Unreachable,
        // ── Full ISA coverage ops ──
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 3,
            kind: LexEnvKind::Plain,
        },
        Op::NewLexEnvWithName {
            parent: EnvBase::Value(v()),
            num_vars: 3,
            scope_names: ConstId::new(0),
        },
        Op::GetEnv {
            env: EnvBase::Value(v()),
            level: 1,
        },
        Op::RequireModule { specifier: v() },
        Op::Switch(Box::new(SwitchData {
            discriminant: v(),
            cases: vec![SwitchCase::new(ConstId::new(0), BlockId::new(1))],
            default_dest: BlockId::new(2),
        })),
        Op::PopLexEnv,
        Op::SetObjectWithProto {
            proto: v(),
            obj: v(),
        },
        Op::ArraySpread {
            dst: v(),
            index: v(),
            src: v(),
        },
        Op::CreateObjectWithExcludedKeys {
            obj: v(),
            keys: vec![v(), v()],
        },
        Op::DefineGetterSetterByValue {
            obj: v(),
            key: v(),
            getter: v(),
            setter: v(),
            set_name: v(),
        },
        Op::GetTemplateObject { literal: v() },
        Op::CreateIterResultObj {
            value: v(),
            done: v(),
        },
        Op::GetAsyncIterator { obj: v() },
        Op::CopyRestArgs { start_index: 1 },
        Op::GetUnmappedArgs,
        Op::LoadNewTarget,
        Op::LoadGlobalObject,
        Op::LoadFunction,
        Op::AsyncFunctionEnter,
        Op::AwaitUncaught {
            funcobj: v(),
            value: v(),
        },
        Op::ThrowUndefinedIfHoleWithName {
            name: s,
            value: v(),
        },
        Op::ThrowNotExists,
        Op::ThrowPatternNonCoercible,
        Op::ThrowDeleteSuperProperty,
        Op::Debugger,
        Op::DefineMethod {
            object: v(),
            name: s,
            func: v(),
            length: 1,
        },
        Op::DefineClass(Box::new(DefineClassData {
            ctor: FuncId::new(0),
            heritage: Some(v()),
            members: ConstId::new(0),
            member_attrs: Vec::new(),
            count: 2,
        })),
        Op::DefineSendableClass(Box::new(DefineClassData {
            ctor: FuncId::new(0),
            heritage: Some(v()),
            members: ConstId::new(0),
            member_attrs: Vec::new(),
            count: 2,
        })),
        Op::CreatePrivateNames {
            count: 2,
            names: ConstId::new(0),
        },
    ];
    for op in &mut ops {
        assert_eq!(op.operands().len(), op.operands_mut().len(), "{op:?}");
        if let Arity::Exact(n) = op.arity() {
            assert_eq!(op.operands().len(), n, "{op:?}");
        }
    }
}

/// All 125 variants' operand accessors (`operands`, `for_each_operand`,
/// `has_operand`, `operands_mut`), entity visitors, `Display`, and fixed
/// `arity()` agree in exact order on distinct `ValueId`s.
#[test]
fn all_125_variants_operand_visitors_agree_in_order() {
    use crate::function::EdgeKind;

    assert!(
        std::mem::size_of::<Op>() <= 40,
        "Op size {} exceeded 40B",
        std::mem::size_of::<Op>()
    );

    let mut next_id = 1u32;
    let mut v = || {
        let id = ValueId::new(next_id);
        next_id += 1;
        id
    };
    let s = Sym::new(0);
    let c = ConstId::new(0);
    let f = FuncId::new(0);
    let b = BlockId::new(0);
    let edge = |idx| Edge {
        from: BlockId::new(idx),
        kind: EdgeKind::Normal,
    };

    let mut ops = vec![
        // Compute (5)
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: v(),
            rhs: v(),
        },
        Op::UnaryOp {
            op: UnOp::Minus,
            operand: v(),
        },
        Op::Compare {
            op: CmpOp::Eq,
            lhs: v(),
            rhs: v(),
        },
        Op::Mov { src: v() },
        Op::LoadConst(c),
        // Objects / arrays (23)
        Op::AllocObject { shape: c },
        Op::AllocArray { shape: Some(c) },
        Op::AllocRegExp {
            pattern: s,
            flags: 0,
        },
        Op::AllocClosure { func: v() },
        Op::LoadProp {
            object: v(),
            name: s,
        },
        Op::StoreProp {
            object: v(),
            name: s,
            value: v(),
        },
        Op::LoadPropIdx {
            object: v(),
            index: v(),
        },
        Op::StorePropIdx {
            object: v(),
            index: v(),
            value: v(),
        },
        Op::LoadPropDyn {
            object: v(),
            key: v(),
        },
        Op::StorePropDyn {
            object: v(),
            key: v(),
            value: v(),
        },
        Op::StoreOwnPropName {
            object: v(),
            name: s,
            value: v(),
            kind: OwnStoreKind::OwnProp,
        },
        Op::StoreOwnPropDyn {
            object: v(),
            key: v(),
            value: v(),
            kind: OwnStoreKind::OwnProp,
        },
        Op::StoreOwnPropIdx {
            object: v(),
            index: v(),
            value: v(),
            kind: OwnStoreKind::OwnProp,
        },
        Op::DefineMethod {
            object: v(),
            name: s,
            func: v(),
            length: 1,
        },
        Op::DeleteProp {
            object: v(),
            key: v(),
        },
        Op::TestProp {
            object: v(),
            key: PropKey::Name(s),
        },
        Op::TestProp {
            object: v(),
            key: PropKey::Index(v()),
        },
        Op::TestProp {
            object: v(),
            key: PropKey::Dynamic(v()),
        },
        Op::CopyDataProps { dst: v(), src: v() },
        Op::SetObjectWithProto {
            proto: v(),
            obj: v(),
        },
        Op::ArraySpread {
            dst: v(),
            index: v(),
            src: v(),
        },
        Op::CreateObjectWithExcludedKeys {
            obj: v(),
            keys: vec![v(), v()],
        },
        Op::DefineGetterSetterByValue {
            obj: v(),
            key: v(),
            getter: v(),
            setter: v(),
            set_name: v(),
        },
        Op::GetTemplateObject { literal: v() },
        Op::CreateIterResultObj {
            value: v(),
            done: v(),
        },
        // Iteration (7)
        Op::GetIterator { obj: v() },
        Op::GetAsyncIterator { obj: v() },
        Op::IteratorNext { iterator: v() },
        Op::IteratorReturn { iterator: v() },
        Op::IteratorThrow { iterator: v() },
        Op::GetPropIterator { obj: v() },
        Op::NextPropName { iterator: v() },
        // Lexical / global / module (15)
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 2,
            kind: LexEnvKind::Plain,
        },
        Op::NewLexEnv {
            parent: EnvBase::Value(v()),
            num_vars: 2,
            kind: LexEnvKind::Plain,
        },
        Op::NewLexEnvWithName {
            parent: EnvBase::Current,
            num_vars: 2,
            scope_names: c,
        },
        Op::NewLexEnvWithName {
            parent: EnvBase::Value(v()),
            num_vars: 2,
            scope_names: c,
        },
        Op::PopLexEnv,
        Op::GetEnv {
            env: EnvBase::Current,
            level: 1,
        },
        Op::GetEnv {
            env: EnvBase::Value(v()),
            level: 1,
        },
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
        Op::GetLexVar {
            env: EnvBase::Value(v()),
            level: 0,
            slot: 1,
            kind: LexEnvKind::Plain,
        },
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 1,
            value: v(),
            kind: LexEnvKind::Plain,
        },
        Op::PutLexVar {
            env: EnvBase::Value(v()),
            level: 0,
            slot: 1,
            value: v(),
            kind: LexEnvKind::Plain,
        },
        Op::TryGetGlobal {
            name: s,
            default: None,
        },
        Op::TryGetGlobal {
            name: s,
            default: Some(v()),
        },
        Op::StoreGlobal {
            name: s,
            value: v(),
        },
        Op::StoreGlobalRecord {
            name: s,
            value: v(),
            is_const: true,
        },
        Op::TryStoreGlobal {
            name: s,
            value: v(),
        },
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::Local,
        },
        Op::StoreModuleVar {
            index: 0,
            value: v(),
        },
        Op::GetModuleNamespace { index: 0 },
        Op::DynamicImport { specifier: v() },
        Op::RequireModule { specifier: v() },
        // Calls / definitions (4)
        Op::Call {
            callee: v(),
            this: None,
            args: vec![],
            kind: CallKind::Dynamic,
        },
        Op::Call {
            callee: v(),
            this: Some(v()),
            args: vec![v(), v()],
            kind: CallKind::Direct,
        },
        Op::DefineFunc {
            body: f,
            env: EnvBase::Current,
            captures: vec![Capture::new(s, v()), Capture::new(s, v())],
            length: 2,
        },
        Op::DefineFunc {
            body: f,
            env: EnvBase::Value(v()),
            captures: vec![Capture::new(s, v()), Capture::new(s, v())],
            length: 2,
        },
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f,
            heritage: None,
            members: c,
            member_attrs: Vec::new(),
            count: 0,
        })),
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f,
            heritage: Some(v()),
            members: c,
            member_attrs: Vec::new(),
            count: 1,
        })),
        Op::DefineSendableClass(Box::new(DefineClassData {
            ctor: f,
            heritage: Some(v()),
            members: c,
            member_attrs: Vec::new(),
            count: 1,
        })),
        // Private properties (5)
        Op::LoadPrivate {
            level: 0,
            slot: 0,
            obj: v(),
        },
        Op::StorePrivate {
            level: 0,
            slot: 0,
            obj: v(),
            value: v(),
        },
        Op::DefinePrivate {
            level: 0,
            slot: 0,
            obj: v(),
            value: v(),
        },
        Op::TestPrivate {
            level: 0,
            slot: 0,
            obj: v(),
        },
        Op::CreatePrivateNames { count: 1, names: c },
        // Exceptions (9)
        Op::Throw { value: v() },
        Op::ThrowIfSuperNotCalled {
            value: v(),
            kind: SuperCheck::NotCalled,
        },
        Op::ThrowUndefinedIfHole {
            name: v(),
            value: v(),
        },
        Op::ThrowUndefinedIfHoleWithName {
            name: s,
            value: v(),
        },
        Op::ThrowNotExists,
        Op::ThrowPatternNonCoercible,
        Op::ThrowDeleteSuperProperty,
        Op::ThrowConstAssignment { name: v() },
        Op::ThrowIfNotObject { value: v() },
        // Generator / async / concurrent (14)
        Op::CreateGenerator { func: v() },
        Op::CreateAsyncGenerator { func: v() },
        Op::SetGeneratorState {
            genobj: v(),
            state: 1,
        },
        Op::SuspendGenerator {
            genobj: v(),
            value: v(),
        },
        Op::ResumeGenerator { genobj: v() },
        Op::GetResumeMode { genobj: v() },
        Op::Await { value: v() },
        Op::AwaitUncaught {
            funcobj: v(),
            value: v(),
        },
        Op::AsyncFunctionEnter,
        Op::AsyncResolve {
            funcobj: v(),
            value: v(),
        },
        Op::AsyncReject {
            funcobj: v(),
            value: v(),
        },
        Op::AsyncGeneratorResolve {
            genobj: v(),
            value: v(),
            done: v(),
        },
        Op::AsyncGeneratorReject {
            genobj: v(),
            value: v(),
        },
        Op::NotifyConcurrentResult { value: v() },
        // Frame / special value loaders (6)
        Op::LoadSymbol,
        Op::LoadNewTarget,
        Op::LoadGlobalObject,
        Op::LoadFunction,
        Op::GetUnmappedArgs,
        Op::CopyRestArgs { start_index: 1 },
        // Super (2)
        Op::LoadSuper {
            key: SuperKey::Name(s),
            this_value: v(),
        },
        Op::LoadSuper {
            key: SuperKey::Dynamic(v()),
            this_value: v(),
        },
        Op::StoreSuper {
            key: SuperKey::Name(s),
            this_value: v(),
            value: v(),
        },
        Op::StoreSuper {
            key: SuperKey::Dynamic(v()),
            this_value: v(),
            value: v(),
        },
        // Control (6)
        Op::Branch { dest: b },
        Op::CondBranch {
            cond: v(),
            true_dest: b,
            false_dest: BlockId::new(1),
        },
        Op::Switch(Box::new(SwitchData {
            discriminant: v(),
            cases: vec![
                SwitchCase::new(c, b),
                SwitchCase::new(ConstId::new(1), BlockId::new(2)),
            ],
            default_dest: BlockId::new(3),
        })),
        Op::Return { value: None },
        Op::Return { value: Some(v()) },
        Op::Phi {
            entries: vec![PhiInput::new(edge(0), v()), PhiInput::new(edge(1), v())],
        },
        Op::Unreachable,
        // Debug (1)
        Op::Debugger,
        // Static typed compute, OOP & ETS (28)
        Op::StaticUnary {
            op: StaticUnOp::Neg,
            ty: StaticScalarTy::I32,
            src: v(),
        },
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I64,
            lhs: v(),
            rhs: v(),
        },
        Op::StaticCompare {
            op: StaticCmpOp::Lt,
            ty: StaticCmpTy::I32,
            lhs: v(),
            rhs: v(),
        },
        Op::StaticCast {
            from: StaticScalarTy::I32,
            to: StaticScalarTy::F64,
            src: v(),
        },
        Op::CheckCast {
            val: v(),
            target: ClassId::new(1),
            non_null: true,
        },
        Op::StaticInstanceOf {
            val: v(),
            target: ClassId::new(2),
        },
        Op::LoadType {
            class: ClassId::new(3),
        },
        Op::NewObject {
            class: ClassId::new(4),
        },
        Op::NewArray {
            array_class: ClassId::new(5),
            len: v(),
        },
        Op::ArrayLen { arr: v() },
        Op::LoadField {
            obj: v(),
            class: ClassId::new(6),
            field: FieldId::new(1),
        },
        Op::StoreField {
            obj: v(),
            class: ClassId::new(6),
            field: FieldId::new(2),
            val: v(),
        },
        Op::LoadStaticField {
            class: ClassId::new(7),
            field: FieldId::new(0),
        },
        Op::StoreStaticField {
            class: ClassId::new(7),
            field: FieldId::new(3),
            val: v(),
        },
        Op::LoadElem {
            arr: v(),
            idx: v(),
            elem_ty: StaticElemTy::I32,
        },
        Op::StoreElem {
            arr: v(),
            idx: v(),
            val: v(),
            elem_ty: StaticElemTy::Ref,
        },
        Op::CallStatic {
            callee: f,
            args: Box::new([v(), v()]),
        },
        Op::CallVirt {
            callee: f,
            receiver: v(),
            args: Box::new([v(), v()]),
        },
        Op::EtsLoadByName { obj: v(), field: s },
        Op::EtsStoreByName {
            obj: v(),
            field: s,
            val: v(),
        },
        Op::EtsCallByName {
            receiver: v(),
            method: s,
            args: Box::new([v(), v()]),
        },
        Op::EtsNullCheck { val: v() },
        Op::EtsEquals {
            strict: false,
            lhs: v(),
            rhs: v(),
        },
        Op::EtsEquals {
            strict: true,
            lhs: v(),
            rhs: v(),
        },
        Op::EtsTypeOf { val: v() },
        Op::EtsIsTrue { val: v() },
        Op::EtsNullValue,
        Op::EtsIsNullValue { val: v() },
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Dispatch,
            arg: None,
        },
        Op::EtsAsyncOp {
            kind: EtsAsyncKind::Await,
            arg: Some(v()),
        },
    ];

    let absent = ValueId::new(u32::MAX);
    let mut distinct_discriminants = std::collections::HashSet::new();
    for op in &mut ops {
        distinct_discriminants.insert(std::mem::discriminant(op));
        let vec_ops = op.operands();
        let mut visited = Vec::new();
        op.for_each_operand(|val| visited.push(val));
        assert_eq!(visited, vec_ops, "for_each_operand order mismatch: {op:?}");

        let mut_ops: Vec<ValueId> = op.operands_mut().into_iter().map(|r| *r).collect();
        assert_eq!(mut_ops, vec_ops, "operands_mut order mismatch: {op:?}");

        for &operand in &vec_ops {
            assert!(
                op.has_operand(operand),
                "missing operand {operand} in {op:?}"
            );
        }
        assert!(!op.has_operand(absent), "unexpected absent match in {op:?}");

        if let Arity::Exact(n) = op.arity() {
            assert_eq!(vec_ops.len(), n, "arity mismatch: {op:?}");
        }

        // Terminator jump-target visitor parity (`Phi` must NOT yield block targets).
        let mut t_imm = Vec::new();
        let mut t_mut = Vec::new();
        op.for_each_block_target(|id| t_imm.push(id));
        op.for_each_block_target_mut(|id| t_mut.push(*id));
        assert_eq!(t_imm, t_mut, "block_target visitor mismatch: {op:?}");
        if op.is_phi() {
            assert!(t_imm.is_empty(), "Phi must not emit block targets: {op:?}");
        }

        // Entity visitor & mut-visitor parity across all 97 variants.
        let mut b_imm = Vec::new();
        let mut b_mut = Vec::new();
        op.for_each_block_id(|id| b_imm.push(id));
        op.for_each_block_id_mut(|id| {
            b_mut.push(*id);
            *id = BlockId::new(id.0 + 10);
        });
        assert_eq!(b_imm, b_mut, "block_id visitor mismatch: {op:?}");
        let mut b_after = Vec::new();
        op.for_each_block_id(|id| b_after.push(id));
        assert_eq!(
            b_after,
            b_imm
                .iter()
                .map(|id| BlockId::new(id.0 + 10))
                .collect::<Vec<_>>()
        );

        let mut c_imm = Vec::new();
        let mut c_mut = Vec::new();
        op.for_each_const_id(|id| c_imm.push(id));
        op.for_each_const_id_mut(|id| {
            c_mut.push(*id);
            *id = ConstId::new(id.0 + 10);
        });
        assert_eq!(c_imm, c_mut, "const_id visitor mismatch: {op:?}");

        let mut f_imm = Vec::new();
        let mut f_mut = Vec::new();
        op.for_each_func_id(|id| f_imm.push(id));
        op.for_each_func_id_mut(|id| {
            f_mut.push(*id);
            *id = FuncId::new(id.0 + 10);
        });
        assert_eq!(f_imm, f_mut, "func_id visitor mismatch: {op:?}");

        let mut s_imm = Vec::new();
        let mut s_mut = Vec::new();
        op.for_each_sym(|id| s_imm.push(id));
        op.for_each_sym_mut(|id| {
            s_mut.push(*id);
            *id = Sym::new(id.0 + 10);
        });
        assert_eq!(s_imm, s_mut, "sym visitor mismatch: {op:?}");

        let mut fld_imm = Vec::new();
        let mut fld_mut = Vec::new();
        op.for_each_field_ref(|cls_id, fld_id| fld_imm.push((cls_id, fld_id)));
        op.for_each_field_ref_mut(|cls_id, fld_id| {
            fld_mut.push((cls_id, *fld_id));
            *fld_id = FieldId::new(fld_id.0 + 10);
        });
        assert_eq!(fld_imm, fld_mut, "field_ref visitor mismatch: {op:?}");

        let mut cls_imm = Vec::new();
        let mut cls_mut = Vec::new();
        op.for_each_class_id(|id| cls_imm.push(id));
        op.for_each_class_id_mut(|id| {
            cls_mut.push(*id);
            *id = ClassId::new(id.0 + 10);
        });
        assert_eq!(cls_imm, cls_mut, "class_id visitor mismatch: {op:?}");

        let rendered = format!("{op}");
        assert!(!rendered.is_empty(), "empty Display output on {op:?}");
    }
    assert_eq!(
        distinct_discriminants.len(),
        125,
        "test must cover all 125 Op variants"
    );
}

#[test]
fn static_scalar_cmp_elem_binop_and_async_algebra_and_display() {
    assert_eq!(std::mem::size_of::<StaticScalarTy>(), 1);
    assert_eq!(std::mem::size_of::<StaticCmpTy>(), 1);
    assert_eq!(std::mem::size_of::<StaticElemTy>(), 1);
    assert_eq!(std::mem::size_of::<StaticUnOp>(), 1);
    assert_eq!(std::mem::size_of::<StaticBinOp>(), 1);
    assert_eq!(std::mem::size_of::<StaticCmpOp>(), 1);
    assert_eq!(std::mem::size_of::<EtsAsyncKind>(), 1);

    let scalars = [
        (StaticScalarTy::U1, StaticTy::U1, false, false, 1, "u1"),
        (StaticScalarTy::I8, StaticTy::I8, false, true, 8, "i8"),
        (StaticScalarTy::U8, StaticTy::U8, false, false, 8, "u8"),
        (StaticScalarTy::I16, StaticTy::I16, false, true, 16, "i16"),
        (StaticScalarTy::U16, StaticTy::U16, false, false, 16, "u16"),
        (StaticScalarTy::I32, StaticTy::I32, false, true, 32, "i32"),
        (StaticScalarTy::U32, StaticTy::U32, false, false, 32, "u32"),
        (StaticScalarTy::I64, StaticTy::I64, false, true, 64, "i64"),
        (StaticScalarTy::U64, StaticTy::U64, false, false, 64, "u64"),
        (StaticScalarTy::F32, StaticTy::F32, true, true, 32, "f32"),
        (StaticScalarTy::F64, StaticTy::F64, true, true, 64, "f64"),
    ];
    for (sty, expected_ty, is_flt, is_sgn, bits, text) in scalars {
        assert_eq!(sty.to_static_ty(), expected_ty);
        assert_eq!(StaticScalarTy::from_static_ty(expected_ty), Some(sty));
        assert_eq!(sty.is_float(), is_flt);
        assert_eq!(sty.is_integer(), !is_flt);
        assert_eq!(sty.is_signed(), is_sgn);
        assert_eq!(sty.bit_width(), bits);
        assert_eq!(format!("{sty}"), text);
    }
    assert_eq!(
        StaticScalarTy::from_static_ty(StaticTy::Reference(ClassId::new(0))),
        None
    );
    assert_eq!(StaticScalarTy::from_static_ty(StaticTy::Void), None);

    assert!(StaticCmpTy::F32.is_float());
    assert!(StaticCmpTy::F64.is_float());
    assert!(!StaticCmpTy::I32.is_float());
    assert!(StaticCmpTy::Ref.is_ref());
    assert!(!StaticCmpTy::U64.is_ref());
    assert_eq!(format!("{}", StaticCmpTy::Ref), "ref");

    assert_eq!(StaticElemTy::I32.scalar_ty(), Some(StaticScalarTy::I32));
    assert_eq!(StaticElemTy::F64.scalar_ty(), Some(StaticScalarTy::F64));
    assert_eq!(StaticElemTy::Ref.scalar_ty(), None);
    assert_eq!(format!("{}", StaticElemTy::Ref), "ref");

    for op in [
        StaticBinOp::Div,
        StaticBinOp::UDiv,
        StaticBinOp::Rem,
        StaticBinOp::URem,
    ] {
        assert!(op.may_trap(), "{op:?} must may_trap");
        assert!(!op.is_three_way_cmp());
        assert_eq!(op.result_ty(StaticScalarTy::I64), StaticScalarTy::I64);
    }
    for op in [
        StaticBinOp::Add,
        StaticBinOp::Sub,
        StaticBinOp::Mul,
        StaticBinOp::Shl,
        StaticBinOp::Shr,
        StaticBinOp::Ashr,
        StaticBinOp::BitAnd,
        StaticBinOp::BitOr,
        StaticBinOp::BitXor,
    ] {
        assert!(!op.may_trap(), "{op:?} must not may_trap");
        assert!(!op.is_three_way_cmp());
        assert_eq!(op.result_ty(StaticScalarTy::F64), StaticScalarTy::F64);
    }
    for op in [
        StaticBinOp::Cmp,
        StaticBinOp::UCmp,
        StaticBinOp::FCmpg,
        StaticBinOp::FCmpl,
    ] {
        assert!(!op.may_trap(), "{op:?} must not may_trap");
        assert!(op.is_three_way_cmp());
        assert_eq!(op.result_ty(StaticScalarTy::F64), StaticScalarTy::I32);
    }

    let cmp_inverses = [
        (StaticCmpOp::Eq, StaticCmpOp::Ne, StaticCmpOp::Eq),
        (StaticCmpOp::Ne, StaticCmpOp::Eq, StaticCmpOp::Ne),
        (StaticCmpOp::Lt, StaticCmpOp::Ge, StaticCmpOp::Gt),
        (StaticCmpOp::Le, StaticCmpOp::Gt, StaticCmpOp::Ge),
        (StaticCmpOp::Gt, StaticCmpOp::Le, StaticCmpOp::Lt),
        (StaticCmpOp::Ge, StaticCmpOp::Lt, StaticCmpOp::Le),
    ];
    for (op, inv, swapped) in cmp_inverses {
        assert_eq!(op.invert(), inv);
        assert_eq!(inv.invert(), op);
        assert_eq!(op.swap_operands(), swapped);
    }

    let recv = ValueId::new(10);
    let a0 = ValueId::new(11);
    let a1 = ValueId::new(12);
    let cv = Op::CallVirt {
        callee: FuncId::new(2),
        receiver: recv,
        args: Box::new([a0, a1]),
    };
    assert!(cv.has_result());
    assert_eq!(cv.operands(), vec![recv, a0, a1]);

    let ecn = Op::EtsCallByName {
        receiver: recv,
        method: Sym::new(3),
        args: Box::new([a0, a1]),
    };
    assert!(ecn.has_result());
    assert_eq!(ecn.operands(), vec![recv, a0, a1]);

    assert!(
        !Op::EtsAsyncOp {
            kind: EtsAsyncKind::Dispatch,
            arg: None,
        }
        .has_result()
    );
    for kind in [
        EtsAsyncKind::Await,
        EtsAsyncKind::Unpack,
        EtsAsyncKind::Resolve,
        EtsAsyncKind::Reject,
    ] {
        assert!(kind.has_result());
        assert!(kind.expects_arg());
        assert!(
            Op::EtsAsyncOp {
                kind,
                arg: Some(a0),
            }
            .has_result()
        );
    }
}

#[test]
fn env_base_first_operand_order_and_switch_predicates() {
    assert_eq!(EnvBase::default(), EnvBase::Current);
    assert_eq!(EnvBase::Current.as_value(), None);
    let env_val = ValueId::new(10);
    let val_a = ValueId::new(20);
    let val_b = ValueId::new(30);
    assert_eq!(EnvBase::Value(env_val).as_value(), Some(env_val));

    let mut visited_env = Vec::new();
    EnvBase::Current.for_each_operand(|v| visited_env.push(v));
    assert!(visited_env.is_empty());
    EnvBase::Value(env_val).for_each_operand(|v| visited_env.push(v));
    assert_eq!(visited_env, vec![env_val]);

    // `EnvBase::Value(env_val)` MUST be visited FIRST before `PutLexVar.value` and `DefineFunc.captures`!
    let mut put = Op::PutLexVar {
        env: EnvBase::Value(env_val),
        level: 2,
        slot: 3,
        value: val_a,
        kind: LexEnvKind::Plain,
    };
    assert_eq!(put.arity(), Arity::Variadic);
    assert_eq!(put.operands(), vec![env_val, val_a]);
    put.for_each_operand_mut(|v| *v = ValueId::new(v.raw() + 1));
    assert_eq!(put.operands(), vec![ValueId::new(11), ValueId::new(21)]);

    let def_fn = Op::DefineFunc {
        body: FuncId::new(0),
        env: EnvBase::Value(env_val),
        captures: vec![
            Capture::new(Sym::new(0), val_a),
            Capture::new(Sym::new(1), val_b),
        ],
        length: 1,
    };
    assert_eq!(def_fn.arity(), Arity::Variadic);
    assert_eq!(def_fn.operands(), vec![env_val, val_a, val_b]);

    let get_env = Op::GetEnv {
        env: EnvBase::Current,
        level: 0,
    };
    assert!(get_env.has_result());
    assert!(!get_env.is_terminator());
    assert_eq!(get_env.arity(), Arity::Variadic);
    assert!(get_env.operands().is_empty());

    let req = Op::RequireModule { specifier: val_a };
    assert!(req.has_result());
    assert!(!req.is_terminator());
    assert_eq!(req.arity(), Arity::Exact(1));
    assert_eq!(req.operands(), vec![val_a]);

    let mut sw = Op::Switch(Box::new(SwitchData {
        discriminant: val_a,
        cases: vec![
            SwitchCase::new(ConstId::new(1), BlockId::new(5)),
            SwitchCase::new(ConstId::new(2), BlockId::new(6)),
        ],
        default_dest: BlockId::new(7),
    }));
    assert!(!sw.has_result());
    assert!(sw.is_terminator());
    assert_eq!(sw.arity(), Arity::Exact(1));
    assert_eq!(sw.operands(), vec![val_a]);

    let mut targets = Vec::new();
    sw.for_each_block_target(|b| targets.push(b));
    assert_eq!(
        targets,
        vec![BlockId::new(5), BlockId::new(6), BlockId::new(7)]
    );
    sw.for_each_block_target_mut(|b| *b = BlockId::new(b.raw() + 100));
    let mut after_targets = Vec::new();
    sw.for_each_block_target(|b| after_targets.push(b));
    assert_eq!(
        after_targets,
        vec![BlockId::new(105), BlockId::new(106), BlockId::new(107)]
    );
}

// ── Boolean result & module-var predicates ───────────────────────────────

#[test]
fn produces_bool_and_produces_bool_in_cover_constants_movs_and_phis() {
    use crate::function::{EdgeKind, Inst, Value};
    use crate::id::InstId;

    let mut m = Module::new();
    let c_true = m.consts.push(Const::Bool(true));
    let c_num = m.consts.push(Const::number(1.0));
    let b0 = BlockId::new(0);

    let v_bool_const = ValueId::new(0);
    m.values.push(Value {
        def: ValueDef::Inst(InstId::new(0)),
        ty: Ty::Any,
    });
    m.insts.push(Inst {
        op: Op::LoadConst(c_true),
        result: Some(v_bool_const),
        block: b0,
        loc: None,
    });

    let v_mov = ValueId::new(1);
    m.values.push(Value {
        def: ValueDef::Inst(InstId::new(1)),
        ty: Ty::Any,
    });
    m.insts.push(Inst {
        op: Op::Mov { src: v_bool_const },
        result: Some(v_mov),
        block: b0,
        loc: None,
    });

    let v_num = ValueId::new(2);
    m.values.push(Value {
        def: ValueDef::Const(c_num),
        ty: Ty::DynPrim(DynPrim::Number),
    });

    assert!(
        Op::Compare {
            op: CmpOp::Eq,
            lhs: v_num,
            rhs: v_num,
        }
        .produces_bool()
    );
    assert!(
        Op::TestProp {
            object: v_num,
            key: PropKey::Name(Sym::new(0)),
        }
        .produces_bool()
    );
    assert!(
        Op::TestPrivate {
            level: 0,
            slot: 0,
            obj: v_num,
        }
        .produces_bool()
    );
    assert!(
        Op::DeleteProp {
            object: v_num,
            key: v_num,
        }
        .produces_bool()
    );
    assert!(!Op::LoadConst(c_true).produces_bool());
    assert!(Op::LoadConst(c_true).produces_bool_in(&m));
    assert!(!Op::LoadConst(c_num).produces_bool_in(&m));
    assert!(Op::Mov { src: v_mov }.produces_bool_in(&m));
    assert!(!Op::Mov { src: v_num }.produces_bool_in(&m));

    let edge = Edge {
        from: b0,
        kind: EdgeKind::Normal,
    };
    assert!(
        Op::Phi {
            entries: vec![
                PhiInput::new(edge, v_bool_const),
                PhiInput::new(edge, v_mov),
            ],
        }
        .produces_bool_in(&m)
    );
    assert!(
        !Op::Phi {
            entries: vec![
                PhiInput::new(edge, v_bool_const),
                PhiInput::new(edge, v_num)
            ],
        }
        .produces_bool_in(&m)
    );
}

#[test]
fn module_var_kind_local_and_lazy_predicates() {
    assert!(ModuleVarKind::Local.is_local());
    assert!(ModuleVarKind::SendableLocal.is_local());
    assert!(ModuleVarKind::SendableClass.is_local());
    assert!(!ModuleVarKind::External.is_local());
    assert!(!ModuleVarKind::SendableExternal.is_local());
    assert!(!ModuleVarKind::Lazy.is_local());
    assert!(!ModuleVarKind::LazySendable.is_local());

    assert!(ModuleVarKind::Lazy.is_lazy());
    assert!(ModuleVarKind::LazySendable.is_lazy());
    assert!(!ModuleVarKind::SendableClass.is_lazy());
}

// ── Coroutine / generator role-aware helpers (`#100`) ────────────────────

#[test]
fn resume_mode_from_code_and_code_roundtrip() {
    assert_eq!(ResumeMode::from_code(0), Some(ResumeMode::Return));
    assert_eq!(ResumeMode::from_code(1), Some(ResumeMode::Throw));
    assert_eq!(ResumeMode::from_code(2), Some(ResumeMode::Next));
    assert_eq!(ResumeMode::from_code(-1), None);
    assert_eq!(ResumeMode::from_code(3), None);
    assert_eq!(ResumeMode::from_code(i64::MIN), None);
    assert_eq!(ResumeMode::from_code(i64::MAX), None);

    for mode in [ResumeMode::Return, ResumeMode::Throw, ResumeMode::Next] {
        assert_eq!(ResumeMode::from_code(mode.code()), Some(mode));
    }
}

#[test]
fn coroutine_helpers_separate_handles_payloads_and_settlements() {
    let handle = ValueId::new(10);
    let payload = ValueId::new(20);
    let done = ValueId::new(30);
    let closure = ValueId::new(40);

    let async_res = Op::AsyncResolve {
        funcobj: handle,
        value: payload,
    };
    assert_eq!(async_res.coroutine_object(), Some(handle));
    assert_eq!(async_res.coroutine_payload(), Some(payload));
    assert_eq!(
        async_res.coroutine_transfer(),
        Some(CoroutineTransfer {
            kind: CoroutinePayloadKind::AsyncResolve,
            handle: Some(handle),
            payload,
        })
    );
    assert_eq!(
        async_res.async_settlement(),
        Some(AsyncSettlement {
            kind: CoroutinePayloadKind::AsyncResolve,
            handle,
            payload,
            done: None,
            is_reject: false,
            is_generator: false,
        })
    );
    assert!(async_res.is_coroutine_resolve());
    assert!(!async_res.is_coroutine_reject());

    let async_rej = Op::AsyncReject {
        funcobj: handle,
        value: payload,
    };
    assert_eq!(async_rej.coroutine_object(), Some(handle));
    assert_eq!(async_rej.coroutine_payload(), Some(payload));
    assert_eq!(
        async_rej.coroutine_transfer(),
        Some(CoroutineTransfer {
            kind: CoroutinePayloadKind::AsyncReject,
            handle: Some(handle),
            payload,
        })
    );
    assert_eq!(
        async_rej.async_settlement(),
        Some(AsyncSettlement {
            kind: CoroutinePayloadKind::AsyncReject,
            handle,
            payload,
            done: None,
            is_reject: true,
            is_generator: false,
        })
    );
    assert!(!async_rej.is_coroutine_resolve());
    assert!(async_rej.is_coroutine_reject());

    let agen_res = Op::AsyncGeneratorResolve {
        genobj: handle,
        value: payload,
        done,
    };
    assert_eq!(agen_res.coroutine_object(), Some(handle));
    assert_eq!(agen_res.coroutine_payload(), Some(payload));
    assert_ne!(agen_res.coroutine_payload(), Some(handle));
    assert_ne!(agen_res.coroutine_payload(), Some(done));
    assert_eq!(
        agen_res.coroutine_transfer(),
        Some(CoroutineTransfer {
            kind: CoroutinePayloadKind::AsyncGeneratorResolve,
            handle: Some(handle),
            payload,
        })
    );
    assert_eq!(
        agen_res.async_settlement(),
        Some(AsyncSettlement {
            kind: CoroutinePayloadKind::AsyncGeneratorResolve,
            handle,
            payload,
            done: Some(done),
            is_reject: false,
            is_generator: true,
        })
    );
    assert!(agen_res.is_coroutine_resolve());
    assert!(!agen_res.is_coroutine_reject());

    let agen_rej = Op::AsyncGeneratorReject {
        genobj: handle,
        value: payload,
    };
    assert_eq!(agen_rej.coroutine_object(), Some(handle));
    assert_eq!(agen_rej.coroutine_payload(), Some(payload));
    assert_eq!(
        agen_rej.coroutine_transfer(),
        Some(CoroutineTransfer {
            kind: CoroutinePayloadKind::AsyncGeneratorReject,
            handle: Some(handle),
            payload,
        })
    );
    assert_eq!(
        agen_rej.async_settlement(),
        Some(AsyncSettlement {
            kind: CoroutinePayloadKind::AsyncGeneratorReject,
            handle,
            payload,
            done: None,
            is_reject: true,
            is_generator: true,
        })
    );
    assert!(!agen_rej.is_coroutine_resolve());
    assert!(agen_rej.is_coroutine_reject());

    let suspend = Op::SuspendGenerator {
        genobj: handle,
        value: payload,
    };
    assert_eq!(suspend.coroutine_object(), Some(handle));
    assert_eq!(suspend.coroutine_payload(), Some(payload));
    assert_eq!(
        suspend.coroutine_transfer(),
        Some(CoroutineTransfer {
            kind: CoroutinePayloadKind::Suspend,
            handle: Some(handle),
            payload,
        })
    );
    assert_eq!(suspend.async_settlement(), None);
    assert!(!suspend.is_coroutine_resolve());
    assert!(!suspend.is_coroutine_reject());

    let await_op = Op::Await { value: payload };
    assert_eq!(await_op.coroutine_object(), None);
    assert_eq!(await_op.coroutine_payload(), Some(payload));
    assert_eq!(
        await_op.coroutine_transfer(),
        Some(CoroutineTransfer {
            kind: CoroutinePayloadKind::Await,
            handle: None,
            payload,
        })
    );
    assert_eq!(await_op.async_settlement(), None);

    let await_uncaught = Op::AwaitUncaught {
        funcobj: handle,
        value: payload,
    };
    assert_eq!(await_uncaught.coroutine_object(), Some(handle));
    assert_eq!(await_uncaught.coroutine_payload(), Some(payload));
    assert_eq!(
        await_uncaught.coroutine_transfer(),
        Some(CoroutineTransfer {
            kind: CoroutinePayloadKind::Await,
            handle: Some(handle),
            payload,
        })
    );
    assert_eq!(await_uncaught.async_settlement(), None);

    // Handle-only generator state ops expose `coroutine_object`, never payload/settlement.
    for handle_only in [
        Op::ResumeGenerator { genobj: handle },
        Op::GetResumeMode { genobj: handle },
        Op::SetGeneratorState {
            genobj: handle,
            state: 1,
        },
    ] {
        assert_eq!(
            handle_only.coroutine_object(),
            Some(handle),
            "{handle_only:?}"
        );
        assert_eq!(handle_only.coroutine_payload(), None, "{handle_only:?}");
        assert_eq!(handle_only.coroutine_transfer(), None, "{handle_only:?}");
        assert_eq!(handle_only.async_settlement(), None, "{handle_only:?}");
        assert!(!handle_only.is_coroutine_resolve());
        assert!(!handle_only.is_coroutine_reject());
    }

    // Factory/non-coroutine ops return `None` across all coroutine accessors.
    for non_transfer in [
        Op::CreateGenerator { func: closure },
        Op::CreateAsyncGenerator { func: closure },
        Op::AsyncFunctionEnter,
        Op::NotifyConcurrentResult { value: payload },
        Op::CreateIterResultObj {
            value: payload,
            done,
        },
        Op::Throw { value: payload },
        Op::Return {
            value: Some(payload),
        },
    ] {
        assert_eq!(non_transfer.coroutine_object(), None, "{non_transfer:?}");
        assert_eq!(non_transfer.coroutine_payload(), None, "{non_transfer:?}");
        assert_eq!(non_transfer.coroutine_transfer(), None, "{non_transfer:?}");
        assert_eq!(non_transfer.async_settlement(), None, "{non_transfer:?}");
        assert!(!non_transfer.is_coroutine_resolve());
        assert!(!non_transfer.is_coroutine_reject());
    }
}

// ── Named Op payloads (`PhiInput`, `Capture`, `SwitchCase`, `CoroutineTransfer`) ──

#[test]
fn named_op_payload_constructors_display_visitors_and_ordered_remapping() {
    use crate::remap::IdRemapper;

    #[derive(Default)]
    struct TraceRemapper {
        events: Vec<(&'static str, u32)>,
    }

    impl IdRemapper for TraceRemapper {
        fn remap_sym(&mut self, id: Sym) -> Sym {
            self.events.push(("sym", id.raw()));
            Sym::new(id.raw() + 100)
        }
        fn remap_const(&mut self, id: ConstId) -> ConstId {
            self.events.push(("const", id.raw()));
            ConstId::new(id.raw() + 200)
        }
        fn remap_class(&mut self, id: ClassId) -> ClassId {
            self.events.push(("class", id.raw()));
            ClassId::new(id.raw() + 300)
        }
        fn remap_field(&mut self, _owning_pre_remap_class: ClassId, id: FieldId) -> FieldId {
            self.events.push(("field", id.raw()));
            FieldId::new(id.raw() + 400)
        }
        fn remap_func(&mut self, id: FuncId) -> FuncId {
            self.events.push(("func", id.raw()));
            FuncId::new(id.raw() + 500)
        }
        fn remap_block(&mut self, id: BlockId) -> BlockId {
            self.events.push(("block", id.raw()));
            BlockId::new(id.raw() + 600)
        }
        fn remap_inst(&mut self, id: crate::id::InstId) -> crate::id::InstId {
            self.events.push(("inst", id.raw()));
            crate::id::InstId::new(id.raw() + 700)
        }
        fn remap_value(&mut self, id: ValueId) -> ValueId {
            self.events.push(("val", id.raw()));
            ValueId::new(id.raw() + 800)
        }
    }

    // 1. PhiInput constructors, Display, block/value visitors, and remap.
    let p_norm = PhiInput::normal(BlockId::new(1), ValueId::new(10));
    let p_exc = PhiInput::exceptional(BlockId::new(2), ValueId::new(20));
    let p_explicit = PhiInput::new(
        Edge {
            from: BlockId::new(3),
            kind: EdgeKind::Normal,
        },
        ValueId::new(30),
    );
    assert_eq!(p_norm.edge.kind, EdgeKind::Normal);
    assert_eq!(p_exc.edge.kind, EdgeKind::Exceptional);
    assert_eq!(p_explicit.edge.from, BlockId::new(3));

    let mut phi = Op::Phi {
        entries: vec![p_norm, p_exc],
    };
    assert_eq!(
        format!("{phi}"),
        "phi [(BlockId(1):Normal, ValueId(10)), (BlockId(2):Exceptional, ValueId(20))]"
    );
    let mut phi_blocks = Vec::new();
    phi.for_each_block_id(|b| phi_blocks.push(b));
    assert_eq!(phi_blocks, vec![BlockId::new(1), BlockId::new(2)]);

    let mut tr = TraceRemapper::default();
    phi.remap_ids(&mut tr);
    assert_eq!(
        phi,
        Op::Phi {
            entries: vec![
                PhiInput::normal(BlockId::new(601), ValueId::new(810)),
                PhiInput::exceptional(BlockId::new(602), ValueId::new(820)),
            ],
        }
    );

    // 2. Capture constructor, Display, operand & symbol order (`env` before `captures`).
    let mut def_fn = Op::DefineFunc {
        body: FuncId::new(4),
        env: EnvBase::Value(ValueId::new(1)),
        captures: vec![
            Capture::new(Sym::new(7), ValueId::new(2)),
            Capture::new(Sym::new(8), ValueId::new(3)),
        ],
        length: 2,
    };
    assert_eq!(
        format!("{def_fn}"),
        "define_func FuncId(4), env=ValueId(1), len=2, caps=[Sym(7):ValueId(2), Sym(8):ValueId(3)]"
    );
    let mut syms = Vec::new();
    def_fn.for_each_sym(|s| syms.push(s));
    assert_eq!(syms, vec![Sym::new(7), Sym::new(8)]);
    assert_eq!(
        def_fn.operands(),
        vec![ValueId::new(1), ValueId::new(2), ValueId::new(3)]
    );
    let mut tr_fn = TraceRemapper::default();
    def_fn.remap_ids(&mut tr_fn);
    assert_eq!(
        tr_fn.events,
        vec![
            ("val", 1),
            ("val", 2),
            ("val", 3),
            ("func", 4),
            ("sym", 7),
            ("sym", 8),
        ]
    );
    assert_eq!(
        def_fn,
        Op::DefineFunc {
            body: FuncId::new(504),
            env: EnvBase::Value(ValueId::new(801)),
            captures: vec![
                Capture::new(Sym::new(107), ValueId::new(802)),
                Capture::new(Sym::new(108), ValueId::new(803)),
            ],
            length: 2,
        }
    );

    // 3. SwitchCase constructor, Display, standalone SwitchData::remap_ids, and Op::remap_ids.
    let mut sw_data = SwitchData {
        discriminant: ValueId::new(5),
        cases: vec![
            SwitchCase::new(ConstId::new(1), BlockId::new(11)),
            SwitchCase::new(ConstId::new(2), BlockId::new(12)),
        ],
        default_dest: BlockId::new(13),
    };
    let sw_for_display = Op::Switch(Box::new(sw_data.clone()));
    assert_eq!(
        format!("{sw_for_display}"),
        "switch ValueId(5), default=BlockId(13), [ConstId(1) -> BlockId(11), ConstId(2) -> BlockId(12)]"
    );

    let mut tr_sw_data = TraceRemapper::default();
    sw_data.remap_ids(&mut tr_sw_data);
    assert_eq!(
        sw_data,
        SwitchData {
            discriminant: ValueId::new(805),
            cases: vec![
                SwitchCase::new(ConstId::new(201), BlockId::new(611)),
                SwitchCase::new(ConstId::new(202), BlockId::new(612)),
            ],
            default_dest: BlockId::new(613),
        }
    );
    // Case blocks were remapped in order (`11, 12`) before `default_dest` (`13`):
    let data_blocks: Vec<u32> = tr_sw_data
        .events
        .iter()
        .filter_map(|&(k, id)| (k == "block").then_some(id))
        .collect();
    assert_eq!(data_blocks, vec![11, 12, 13]);

    let mut sw_op = sw_for_display;
    let mut tr_sw_op = TraceRemapper::default();
    sw_op.remap_ids(&mut tr_sw_op);
    assert_eq!(sw_op, Op::Switch(Box::new(sw_data)));
    let op_blocks: Vec<u32> = tr_sw_op
        .events
        .iter()
        .filter_map(|&(k, id)| (k == "block").then_some(id))
        .collect();
    assert_eq!(op_blocks, vec![11, 12, 13]);
}

// ── Cross-Format Class-Member Projection (`DefineClassData` / `Op`) ──────

fn mk_test_module_with_funcs(kinds: &[FunctionKind]) -> (Module, Vec<FuncId>) {
    use crate::function::FunctionData;
    use crate::module::ClassData;

    let mut m = Module::new();
    let cls_sym = m.sym.intern("LTest;");
    m.classes.push(ClassData::new(cls_sym, cls_sym));
    let mut ids = Vec::with_capacity(kinds.len());
    for (i, &kind) in kinds.iter().enumerate() {
        let fn_sym = m.sym.intern(&format!("f{i}"));
        let fid = FuncId::new(m.functions.len() as u32);
        m.functions
            .push(FunctionData::new(ClassId::new(0), fn_sym, kind));
        m.classes[0].methods.push(fid);
        ids.push(fid);
    }
    (m, ids)
}

#[test]
fn class_member_projection_sendable_literal_buffer_ref_name_accessors_affiliates_and_layout() {
    let (mut m, fids) = mk_test_module_with_funcs(&[
        FunctionKind::Function, // ctor
        FunctionKind::Function, // getter body (tag = Getter)
        FunctionKind::Function, // setter body (tag = Setter)
        FunctionKind::Async,    // static async method (tag = Method -> falls back to fd.kind)
    ]);
    let ctor = fids[0];
    let f_get = fids[1];
    let f_set = fids[2];
    let f_stat = fids[3];

    let s_name_key = m.sym.intern("NAME");
    let s_cls_val = m.sym.intern("SharedStore");
    let s_prop = m.sym.intern("value");
    let s_stat = m.sym.intern("loadAsync");
    let s_field = m.sym.intern("count");

    let k_name = m.consts.intern(Const::String(s_name_key));
    let v_cls_name = m.consts.intern(Const::String(s_cls_val));
    let k_prop = m.consts.intern(Const::String(s_prop));
    let k_stat = m.consts.intern(Const::String(s_stat));

    let m_get = m
        .consts
        .intern(Const::method_ref_with_kind(f_get, LitMethodKind::Getter));
    let aff_0 = m.consts.intern(Const::MethodAffiliate(0));
    let m_set = m
        .consts
        .intern(Const::method_ref_with_kind(f_set, LitMethodKind::Setter));
    let aff_1 = m.consts.intern(Const::MethodAffiliate(1));
    let m_stat = m
        .consts
        .intern(Const::method_ref_with_kind(f_stat, LitMethodKind::Method));
    let aff_2 = m.consts.intern(Const::MethodAffiliate(2));

    // 4 logical pairs total:
    //   0: ("NAME", "SharedStore") -> non-static data pair
    //   1: ("value", Getter(f_get)) -> non-static accessor
    //   2: ("value", Setter(f_set)) -> non-static accessor
    //   3: ("loadAsync", Method(f_stat)) -> static (`pair_index = 3 >= nonStaticNum = 3`)
    let non_static_num = m.consts.intern(Const::Int32(3));

    // Trailing sendable field-layout buffer ref (stripped ONLY when `is_sendable == true`):
    let k_field = m.consts.intern(Const::String(s_field));
    let t_mask = m.consts.intern(Const::Int32(1));
    let field_layout_arr = m.consts.push_array([k_field, t_mask]);
    let field_layout_ref = m.consts.intern(Const::LiteralBufferRef(field_layout_arr));

    let raw_arr = m.consts.push_array([
        k_name,
        v_cls_name,
        k_prop,
        m_get,
        aff_0,
        k_prop,
        m_set,
        aff_1,
        k_stat,
        m_stat,
        aff_2,
        non_static_num,
        field_layout_ref,
    ]);
    // Wrap root twice in `LiteralBufferRef` to exercise iterative root unwrapping!
    let wrap1 = m.consts.intern(Const::LiteralBufferRef(raw_arr));
    let root_ref = m.consts.intern(Const::LiteralBufferRef(wrap1));

    let data = DefineClassData {
        ctor,
        heritage: None,
        members: root_ref,
        member_attrs: Vec::new(),
        count: 0,
    };
    let sendable_op = Op::DefineSendableClass(Box::new(data.clone()));

    let mut members = Vec::new();
    sendable_op.for_each_class_member(&m, |cm| members.push(cm));
    assert_eq!(members.len(), 4);
    assert_eq!(
        members[0],
        ClassMember {
            pair_index: 0,
            key: k_name,
            key_sym: Some(s_name_key),
            value: ClassMemberValue::Value(v_cls_name),
            is_static: false,
        }
    );
    assert_eq!(members[0].as_method(), None);

    let mut methods = Vec::new();
    sendable_op.for_each_class_method(&m, |mm| methods.push(mm));
    assert_eq!(methods.len(), 3);

    // Pair 1: Getter (`pair_index == 1`, preserving alignment past leading `"NAME"` pair 0!)
    assert_eq!(
        methods[0],
        ClassMethodMember {
            pair_index: 1,
            key: k_prop,
            key_sym: Some(s_prop),
            func: f_get,
            kind: FunctionKind::Getter,
            lit_kind: LitMethodKind::Getter,
            affiliate: Some(0),
            is_static: false,
        }
    );
    assert!(methods[0].is_getter());
    assert!(!methods[0].is_setter());
    assert!(methods[0].is_accessor());
    assert_eq!(members[1].as_method(), Some(methods[0]));

    // Pair 2: Setter
    assert_eq!(
        methods[1],
        ClassMethodMember {
            pair_index: 2,
            key: k_prop,
            key_sym: Some(s_prop),
            func: f_set,
            kind: FunctionKind::Setter,
            lit_kind: LitMethodKind::Setter,
            affiliate: Some(1),
            is_static: false,
        }
    );
    assert!(!methods[1].is_getter());
    assert!(methods[1].is_setter());
    assert!(methods[1].is_accessor());

    // Pair 3: Static async method (`FunctionKind::Async` from `module.func(f_stat)`)
    assert_eq!(
        methods[2],
        ClassMethodMember {
            pair_index: 3,
            key: k_stat,
            key_sym: Some(s_stat),
            func: f_stat,
            kind: FunctionKind::Async,
            lit_kind: LitMethodKind::Method,
            affiliate: Some(2),
            is_static: true,
        }
    );
    assert!(!methods[2].is_accessor());

    // Also verify sendable suffix stripping when trailing element is a direct `ArrayLiteral`
    // AND verify `Op::DefineClass` (`is_sendable = false`) does NOT strip the trailing pair!
    let zero_count = m.consts.intern(Const::Int32(0));
    let raw_arr_direct_layout =
        m.consts
            .push_array([k_stat, m_stat, aff_2, zero_count, field_layout_arr]);
    let sendable_direct = DefineClassData {
        ctor,
        heritage: None,
        members: raw_arr_direct_layout,
        member_attrs: Vec::new(),
        count: 0,
    };
    let mut sendable_direct_methods = Vec::new();
    sendable_direct.for_each_method_member(&m, true, |mm| sendable_direct_methods.push(mm));
    assert_eq!(sendable_direct_methods.len(), 1);
    assert!(sendable_direct_methods[0].is_static);

    // Non-sendable `Op::DefineClass` treats `[Int32(0), field_layout_arr]` as pair 1!
    let non_sendable_op = Op::DefineClass(Box::new(sendable_direct));
    let mut non_sendable_members = Vec::new();
    non_sendable_op.for_each_class_member(&m, |cm| non_sendable_members.push(cm));
    assert_eq!(non_sendable_members.len(), 2);
    assert!(!non_sendable_members[0].is_static);
    assert_eq!(
        non_sendable_members[1].value,
        ClassMemberValue::Value(field_layout_arr)
    );

    // Fallible short-circuiting & non-class ops:
    let mut visited_before_err = 0usize;
    let res = sendable_op.try_for_each_class_method(&m, |mm| {
        visited_before_err += 1;
        if mm.pair_index == 2 {
            Err("stop_at_setter")
        } else {
            Ok(())
        }
    });
    assert_eq!(res, Err("stop_at_setter"));
    assert_eq!(visited_before_err, 2);

    let mut noop_count = 0usize;
    Op::Debugger.for_each_class_member(&m, |_| noop_count += 1);
    Op::Debugger.for_each_class_method(&m, |_| noop_count += 1);
    assert_eq!(
        Op::Debugger.try_for_each_class_member(&m, |_| Err::<(), &str>("never")),
        Ok(())
    );
    assert_eq!(
        Op::Debugger.try_for_each_class_method(&m, |_| Err::<(), &str>("never")),
        Ok(())
    );
    assert_eq!(noop_count, 0);
}

#[test]
fn class_member_projection_object_literal_even_odd_disambiguation_and_stray_affiliates() {
    use crate::consts::ObjectEntry;

    let (mut m, fids) = mk_test_module_with_funcs(&[
        FunctionKind::Function,
        FunctionKind::Function,
        FunctionKind::Generator,
    ]);
    let ctor = fids[0];
    let f_a = fids[1];
    let f_b = fids[2];

    let s_a = m.sym.intern("alpha");
    let s_b = m.sym.intern("beta");
    let k_a = m.consts.intern(Const::String(s_a));
    let k_num = m.consts.intern(Const::Int32(42));
    let k_b = m.consts.intern(Const::String(s_b));
    let v_zero = m.consts.intern(Const::Int32(0));
    let m_a = m.consts.intern(Const::method_ref(f_a));
    let m_b = m.consts.intern(Const::method_ref_with_kind(
        f_b,
        LitMethodKind::GeneratorMethod,
    ));

    // 1. `ObjectLiteral` class members (string + numeric keys, methods + data values, `member_attrs`).
    let obj_lit = m.consts.push_object([
        ObjectEntry::new(k_a, m_a),
        ObjectEntry::new(k_num, v_zero),
        ObjectEntry::new(k_b, m_b),
    ]);
    let obj_data = DefineClassData {
        ctor,
        heritage: None,
        members: obj_lit,
        member_attrs: vec![
            MemberAttrs {
                is_static: false,
                kind: FunctionKind::Function,
            },
            MemberAttrs {
                is_static: true,
                kind: FunctionKind::Function,
            },
            // Omit index 2 from `member_attrs`: `ObjectLiteral` has `trailing_non_static = None` -> `is_static = false`!
        ],
        count: 0,
    };
    let mut obj_members = Vec::new();
    obj_data.for_each_member(&m, false, |cm| obj_members.push(cm));
    assert_eq!(obj_members.len(), 3);
    assert_eq!(obj_members[0].key_sym, Some(s_a));
    assert_eq!(
        obj_members[0].value,
        ClassMemberValue::Method {
            func: f_a,
            kind: FunctionKind::Function,
            lit_kind: LitMethodKind::Method,
            affiliate: None,
        }
    );
    assert!(!obj_members[0].is_static);

    assert_eq!(obj_members[1].key, k_num);
    assert_eq!(obj_members[1].key_sym, None);
    assert_eq!(obj_members[1].value, ClassMemberValue::Value(v_zero));
    assert!(obj_members[1].is_static);

    assert_eq!(obj_members[2].key_sym, Some(s_b));
    assert_eq!(
        obj_members[2].value,
        ClassMemberValue::Method {
            func: f_b,
            kind: FunctionKind::Generator,
            lit_kind: LitMethodKind::GeneratorMethod,
            affiliate: None,
        }
    );
    assert!(!obj_members[2].is_static);

    // 2. Even-length `[key, Int32(0)]` data pair MUST NOT be mistaken for `nonStaticNum`,
    //    whereas odd-length `[key, MethodRef, Int32(0)]` decodes `nonStaticNum = 0` (`is_static = true`).
    let even_arr = m.consts.push_array([k_a, v_zero]);
    let even_data = DefineClassData {
        ctor,
        heritage: None,
        members: even_arr,
        member_attrs: Vec::new(),
        count: 0,
    };
    let mut even_members = Vec::new();
    even_data.for_each_member(&m, false, |cm| even_members.push(cm));
    assert_eq!(
        even_members,
        vec![ClassMember {
            pair_index: 0,
            key: k_a,
            key_sym: Some(s_a),
            value: ClassMemberValue::Value(v_zero),
            is_static: false,
        }]
    );

    let odd_arr = m.consts.push_array([k_a, m_a, v_zero]);
    let odd_data = DefineClassData {
        ctor,
        heritage: None,
        members: odd_arr,
        member_attrs: Vec::new(),
        count: 0,
    };
    let mut odd_methods = Vec::new();
    odd_data.for_each_method_member(&m, false, |mm| odd_methods.push(mm));
    assert_eq!(odd_methods.len(), 1);
    assert!(odd_methods[0].is_static);
    assert_eq!(odd_methods[0].affiliate, None);

    // 3. Stray / repeated `MethodAffiliate` invalidates `nonStaticNum` WITHOUT shifting pairs!
    let aff_1 = m.consts.intern(Const::MethodAffiliate(1));
    let aff_stray = m.consts.intern(Const::MethodAffiliate(99));

    // (a) Repeated affiliate after MethodRef + leading stray affiliate + value-slot stray affiliate:
    let stray_arr = m.consts.push_array([
        aff_stray, // leading stray affiliate at key slot -> skipped (`idx += 1`)
        k_a, m_a, aff_1,     // consumed by `m_a` (`affiliate = Some(1)`)
        aff_stray, // second repeated affiliate -> stray (`idx += 1`), does NOT shift `k_num`!
        k_num,
        aff_stray, // stray affiliate in value slot -> bogus pair dropped (`idx += 2`), does NOT shift `k_b`!
        k_b, m_b,
        v_zero, // would be `nonStaticNum = 0` (`all static`), MUST be invalidated by `saw_stray_affiliate`!
    ]);
    let stray_data = DefineClassData {
        ctor,
        heritage: None,
        members: stray_arr,
        member_attrs: Vec::new(),
        count: 0,
    };
    let mut stray_members = Vec::new();
    stray_data.for_each_member(&m, false, |cm| stray_members.push(cm));
    assert_eq!(stray_members.len(), 2);
    assert_eq!(stray_members[0].pair_index, 0);
    assert_eq!(stray_members[0].key, k_a);
    assert!(!stray_members[0].is_static);
    assert_eq!(
        stray_members[0]
            .as_method()
            .map(|mm| (mm.func, mm.affiliate)),
        Some((f_a, Some(1)))
    );
    assert_eq!(stray_members[1].pair_index, 1);
    assert_eq!(stray_members[1].key, k_b);
    assert!(!stray_members[1].is_static);
    assert_eq!(
        stray_members[1]
            .as_method()
            .map(|mm| (mm.func, mm.affiliate)),
        Some((f_b, None))
    );

    // (b) `MethodAffiliate` following a non-method `Value` is NOT consumed by that pair;
    //     it is flagged as stray on the next step, invalidating `nonStaticNum` without shifting `k_b`.
    let val_then_aff = m
        .consts
        .push_array([k_a, k_num, aff_stray, k_b, m_b, v_zero]);
    let val_aff_data = DefineClassData {
        ctor,
        heritage: None,
        members: val_then_aff,
        member_attrs: Vec::new(),
        count: 0,
    };
    let mut val_aff_members = Vec::new();
    val_aff_data.for_each_member(&m, false, |cm| val_aff_members.push(cm));
    assert_eq!(val_aff_members.len(), 2);
    assert_eq!(val_aff_members[0].value, ClassMemberValue::Value(k_num));
    assert!(!val_aff_members[0].is_static);
    assert_eq!(val_aff_members[1].key, k_b);
    assert!(!val_aff_members[1].is_static);
}

#[test]
fn class_member_projection_numeric_counts_cycles_attr_precedence_and_partial_fallback() {
    use crate::consts::TypedArrayTag;

    let (mut m, fids) = mk_test_module_with_funcs(&[
        FunctionKind::Function,
        FunctionKind::Function,
        FunctionKind::Function,
    ]);
    let ctor = fids[0];
    let f0 = fids[1];
    let f1 = fids[2];

    let k0 = m.consts.intern(Const::String(m.sym.intern("m0")));
    let k1 = m.consts.intern(Const::String(m.sym.intern("m1")));
    let m0 = m
        .consts
        .intern(Const::method_ref_with_kind(f0, LitMethodKind::Getter));
    let m1 = m.consts.intern(Const::method_ref_with_kind(
        f1,
        LitMethodKind::AsyncGeneratorMethod,
    ));
    let m_oob = m.consts.intern(Const::method_ref(FuncId::new(9_999)));

    // 1. Valid `nonStaticNum = 1` encodings: Int8(1), Int32(1), Int64(1), UInt64(1), Number(1.0).
    let valid_ones = [
        m.consts.intern(Const::Int8(1)),
        m.consts.intern(Const::Int32(1)),
        m.consts.intern(Const::Int64(1)),
        m.consts.intern(Const::UInt64(1)),
        m.consts.intern(Const::Number(1.0f64.to_bits())),
    ];
    for tail in valid_ones {
        let arr = m.consts.push_array([k0, m0, k1, m1, tail]);
        let d = DefineClassData {
            ctor,
            heritage: None,
            members: arr,
            member_attrs: Vec::new(),
            count: 0,
        };
        let mut flags = Vec::new();
        d.for_each_method_member(&m, false, |mm| flags.push(mm.is_static));
        assert_eq!(
            flags,
            vec![false, true],
            "tail {tail:?} must set nonStaticNum = 1"
        );
    }

    // 2. Invalid `nonStaticNum` tails: negative Int8/Int32/Int64, negative/fractional/NaN/Inf/OOB Number,
    //    OOB Int32/UInt64, and non-numeric tail -> fallback `trailing_non_static = None` (all `false`).
    let invalid_tails = [
        m.consts.intern(Const::Int8((-1i8) as u8)),
        m.consts.intern(Const::Int32((-1i32) as u32)),
        m.consts.intern(Const::Int64(-1)),
        m.consts.intern(Const::Int32(3)), // > pair_count (2)
        m.consts.intern(Const::UInt64(u64::MAX)),
        m.consts.intern(Const::Number((-1.0f64).to_bits())),
        m.consts.intern(Const::Number(1.5f64.to_bits())),
        m.consts.intern(Const::Number(f64::NAN.to_bits())),
        m.consts.intern(Const::Number(f64::INFINITY.to_bits())),
        m.consts.intern(Const::Number(f64::NEG_INFINITY.to_bits())),
        m.consts.intern(Const::Number(3.0f64.to_bits())), // > pair_count (2)
        m.consts.intern(Const::String(m.sym.intern("not_a_count"))),
    ];
    for tail in invalid_tails {
        let arr = m.consts.push_array([k0, m0, k1, m1, tail]);
        let d = DefineClassData {
            ctor,
            heritage: None,
            members: arr,
            member_attrs: Vec::new(),
            count: 0,
        };
        let mut flags = Vec::new();
        d.for_each_method_member(&m, false, |mm| flags.push(mm.is_static));
        assert_eq!(
            flags,
            vec![false, false],
            "invalid tail {tail:?} must yield None"
        );
    }

    // 3. Authoritative `member_attrs` (conflicting `attr.kind` vs `lit_kind`) AND partial
    //    `member_attrs` falling back to `trailing_non_static` + `lit_kind` / OOB `FuncId` default!
    let c_one = m.consts.intern(Const::Int32(1));
    let partial_arr = m.consts.push_array([k0, m0, k1, m1, k0, m_oob, c_one]);
    let partial_data = DefineClassData {
        ctor,
        heritage: None,
        members: partial_arr,
        // Only covers `pair_index == 0`: overrides `is_static` to `true` (even though `0 < nonStaticNum = 1`)
        // and overrides `LitMethodKind::Getter` to `FunctionKind::Setter`!
        member_attrs: vec![MemberAttrs {
            is_static: true,
            kind: FunctionKind::Setter,
        }],
        count: 0,
    };
    let mut partial_methods = Vec::new();
    partial_data.for_each_method_member(&m, false, |mm| partial_methods.push(mm));
    assert_eq!(partial_methods.len(), 3);
    // Pair 0: authoritative `member_attrs[0]` wins!
    assert!(partial_methods[0].is_static);
    assert_eq!(partial_methods[0].kind, FunctionKind::Setter);
    assert_eq!(partial_methods[0].lit_kind, LitMethodKind::Getter);
    assert!(partial_methods[0].is_setter());
    // Pair 1 (`1 >= nonStaticNum = 1`): uncovered tail falls back to `trailing_non_static` (`true`) + `lit_kind`!
    assert!(partial_methods[1].is_static);
    assert_eq!(partial_methods[1].kind, FunctionKind::AsyncGenerator);
    // Pair 2 (`2 >= nonStaticNum = 1`): OOB `FuncId` with `LitMethodKind::Method` falls back to `FunctionKind::Function`!
    assert!(partial_methods[2].is_static);
    assert_eq!(partial_methods[2].kind, FunctionKind::Function);

    // 4. Missing/scalar/TypedArrayLiteral roots and cyclic `LiteralBufferRef` chains yield 0 members.
    let typed_arr = m.consts.push(Const::TypedArrayLiteral {
        tag: TypedArrayTag::I32,
        items: vec![c_one],
    });
    // Build a 2-node `LiteralBufferRef` cycle (`cyc_a -> cyc_b -> cyc_a`) using a fresh pool:
    let mut cyc_mod = Module::new();
    // Placeholder at ConstId(0) won't work since ConstPool is append-only; ConstId(1) referenced forward!
    let cyc_a = cyc_mod
        .consts
        .push(Const::LiteralBufferRef(ConstId::new(1)));
    let cyc_b = cyc_mod.consts.push(Const::LiteralBufferRef(cyc_a));
    assert_eq!(cyc_a, ConstId::new(0));
    assert_eq!(cyc_b, ConstId::new(1));
    let self_cyc = cyc_mod
        .consts
        .push(Const::LiteralBufferRef(ConstId::new(2)));
    assert_eq!(self_cyc, ConstId::new(2));

    for (target_mod, bad_root) in [
        (&m, ConstId::new(99_999)),
        (&m, c_one),
        (&m, typed_arr),
        (&cyc_mod, cyc_a),
        (&cyc_mod, self_cyc),
    ] {
        let bad_data = DefineClassData {
            ctor,
            heritage: None,
            members: bad_root,
            member_attrs: Vec::new(),
            count: 0,
        };
        let mut count = 0usize;
        bad_data.for_each_member(target_mod, true, |_| count += 1);
        assert_eq!(
            count, 0,
            "bad/cyclic root {bad_root:?} must yield 0 members"
        );
    }
}

#[test]
fn class_member_projection_malformed_positional_pairing_and_count_invalidation() {
    let (mut m, fids) = mk_test_module_with_funcs(&[
        FunctionKind::Function,
        FunctionKind::Function,
        FunctionKind::Function,
    ]);
    let ctor = fids[0];
    let f_stray = fids[1];
    let f_method = fids[2];

    let s_key = m.sym.intern("realKey");
    let k = m.consts.intern(Const::String(s_key));
    let m_stray = m.consts.intern(Const::method_ref(f_stray));
    let m_target = m.consts.intern(Const::method_ref(f_method));
    let aff = m.consts.intern(Const::MethodAffiliate(2));
    let zero = m.consts.intern(Const::Int32(0));

    // 1. Malformed `[MethodRef, k, M, aff, Int32(0)]`:
    //    - Positional slot `(0, 1)` pairs `(MethodRef, k)` as non-method `Value(k)` at `pair_index = 0`.
    //    - Positional slot `(2, 3)` sees `(M, aff)` — stray `MethodAffiliate` in value slot!
    //      Drops bogus pair `(M, aff)` (`idx += 2`) and sets `saw_stray_affiliate = true`.
    //    - Unconsumed tail `Int32(0)` is invalidated by `saw_stray_affiliate`, so pair 0 falls
    //      back to `is_static = false` and zero `ClassMethodMember`s are fabricated.
    let buf_misaligned_head = m.consts.push_array([m_stray, k, m_target, aff, zero]);
    let d_head = DefineClassData {
        ctor,
        heritage: None,
        members: buf_misaligned_head,
        member_attrs: Vec::new(),
        count: 0,
    };
    let mut head_members = Vec::new();
    d_head.for_each_member(&m, false, |cm| head_members.push(cm));
    assert_eq!(
        head_members,
        vec![ClassMember {
            pair_index: 0,
            key: m_stray,
            key_sym: None,
            value: ClassMemberValue::Value(k),
            is_static: false,
        }]
    );
    let mut head_methods = Vec::new();
    d_head.for_each_method_member(&m, false, |mm| head_methods.push(mm));
    assert!(head_methods.is_empty());

    // 2. Malformed `[k, aff, M, Int32(0)]`:
    //    - Positional slot `(0, 1)` sees `(k, aff)` — stray `MethodAffiliate` in value slot!
    //      Drops bogus pair `(k, aff)` (`idx += 2`) and sets `saw_stray_affiliate = true`.
    //    - Positional slot `(2, 3)` pairs `(M, Int32(0))` as non-method `Value(Int32(0))` at
    //      `pair_index = 0` (`is_static = false`), never misinterpreting `Int32(0)` as `nonStaticNum`
    //      or `M` as a callable value slot.
    let buf_aff_val = m.consts.push_array([k, aff, m_target, zero]);
    let d_aff_val = DefineClassData {
        ctor,
        heritage: None,
        members: buf_aff_val,
        member_attrs: Vec::new(),
        count: 0,
    };
    let mut aff_val_members = Vec::new();
    d_aff_val.for_each_member(&m, false, |cm| aff_val_members.push(cm));
    assert_eq!(
        aff_val_members,
        vec![ClassMember {
            pair_index: 0,
            key: m_target,
            key_sym: None,
            value: ClassMemberValue::Value(zero),
            is_static: false,
        }]
    );
    let mut aff_val_methods = Vec::new();
    d_aff_val.for_each_method_member(&m, false, |mm| aff_val_methods.push(mm));
    assert!(aff_val_methods.is_empty());
}
