//! Hermetic L1 integration and 256 KiB-stack tests for `#146`:
//! - `StaticClassType`, `StaticNominalRole`, `StaticFnThrowKind`, and `StaticCallableRole`
//!   metadata, heap accounting, ID remapping, and structural/cycle verification;
//! - `StaticTypeIndex` descriptor recognition, signed vs. unsigned fixed-array
//!   invariance, `{U...}` union deduplication (`N = 512` duplicate arms in linear
//!   time), `> 2,048`-class nominal diamond reachability on a 256 KiB stack, and
//!   `is_rest_array_packing_compatible`;
//! - `DominatedStaticCasts` exception-split (`SplitValueDom`) soundness across
//!   `try/catch` blocks;
//! - `verify_static_erasure_bridge` positive and negative adaptation verification.

use erek_ir::function::{Catch, TryRegion};
use erek_ir::module::{
    ClassData, Dialect, FieldData, FunctionKind, Modifiers, Module, Signature, SourceLang,
    StaticCallableRole, StaticClassType, StaticFnThrowKind, StaticNominalRole,
};
use erek_ir::query::{
    DominatedStaticCasts, ProvenStaticCast, VerifiedStaticErasureBridge,
    verify_static_erasure_bridge,
};
use erek_ir::remap::remap_module_body;
use erek_ir::ty::{
    ArrayDimInfo, ArrayVariance, MAX_STATIC_DESCRIPTOR_NESTING, StaticTy, StaticTypeIndex, Ty,
    classify_static_descriptor_bytes, collect_static_descriptor_component_spans,
    is_composite_static_descriptor_prefix, parse_static_callable_arity_bytes,
    parse_stdlib_nominal_role_bytes,
};
use erek_ir::{
    ClassId, FieldId, FrameAbi, FuncBuilder, FuncId, FunctionData, IdRemapper, Op, StaticElemTy,
    StaticScalarTy, VerifyErrorKind, verify_module,
};

fn push_arkts_class(module: &mut Module, desc: &str, name: &str) -> ClassId {
    let d_sym = module.sym.intern(desc);
    let n_sym = module.sym.intern(name);
    let mut cls = ClassData::new(d_sym, n_sym);
    cls.source_lang = SourceLang::ArkTS;
    cls.modifiers = Modifiers::PUBLIC;
    let cid = ClassId::new(module.classes.len() as u32);
    module.classes.push(cls);
    cid
}

struct OffsetClassRemapper(u32);

impl IdRemapper for OffsetClassRemapper {
    fn remap_class(&mut self, id: ClassId) -> ClassId {
        ClassId::new(id.raw() + self.0)
    }
}

#[test]
fn static_class_type_and_callable_role_metadata_verify_remap_and_reject_cycles() {
    assert_eq!(StaticCallableRole::default(), StaticCallableRole::Regular);
    assert_eq!(StaticFnThrowKind::default(), StaticFnThrowKind::NonThrowing);
    assert_eq!(StaticNominalRole::default(), StaticNominalRole::Regular);
    assert!(StaticClassType::default().is_default_regular());
    assert_eq!(
        StaticClassType::default().nominal_role(),
        Some(StaticNominalRole::Regular)
    );

    // 1. Valid structured metadata + heap growth + ClassId remapping.
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    m.classes[obj_cid.index()].static_type =
        StaticClassType::Nominal(StaticNominalRole::ObjectRoot);

    let int_box_cid = push_arkts_class(&mut m, "Lstd/core/Int;", "Int");
    m.classes[int_box_cid.index()].static_type =
        StaticClassType::Nominal(StaticNominalRole::BoxedPrimitive(StaticTy::I32));
    m.classes[int_box_cid.index()].super_class = Some(obj_cid);

    let arr_cid = push_arkts_class(&mut m, "[Lstd/core/Int;", "IntArray");
    m.classes[arr_cid.index()].static_type = StaticClassType::FixedArray {
        elem: Ty::Static(StaticTy::Reference(int_box_cid)),
    };
    assert!(!m.classes[arr_cid.index()].static_type.is_default_regular());
    assert_eq!(m.classes[arr_cid.index()].static_type.nominal_role(), None);

    let reflect_cid = push_arkts_class(&mut m, "i32", "i32");
    m.classes[reflect_cid.index()].static_type =
        StaticClassType::PrimitiveReflect(Ty::Static(StaticTy::I32));

    let bytes_before_union = m.approx_heap_bytes();
    let union_cid = push_arkts_class(&mut m, "{ULstd/core/Object;Lstd/core/Int;}", "ObjOrInt");
    m.classes[union_cid.index()].static_type = StaticClassType::Union {
        members: Box::new([
            Ty::Static(StaticTy::Reference(obj_cid)),
            Ty::Static(StaticTy::Reference(int_box_cid)),
        ]),
    };
    assert!(m.approx_heap_bytes() > bytes_before_union);

    let fn_sym = m.sym.intern("lambda_entry");
    let mut b = FuncBuilder::in_class(
        &mut m,
        obj_cid,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &[],
    );
    b.set_modifiers(Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::SYNTHETIC);
    b.set_static_role(StaticCallableRole::LambdaBody);
    b.ret(None);
    let fid = b.finish();
    assert_eq!(
        m.func(fid).unwrap().static_role,
        StaticCallableRole::LambdaBody
    );

    let r_ok = verify_module(&m);
    assert!(
        r_ok.is_ok(),
        "valid static metadata must verify: {:?}",
        r_ok.errors
    );

    // Remapping shifts all nested `ClassId`s inside `StaticClassType`.
    let mut shifted = m.clone();
    remap_module_body(&mut shifted, &mut OffsetClassRemapper(10));
    assert_eq!(
        shifted.classes[arr_cid.index()].static_type,
        StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(ClassId::new(int_box_cid.raw() + 10))),
        }
    );
    assert_eq!(
        shifted.classes[union_cid.index()].static_type,
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(ClassId::new(obj_cid.raw() + 10))),
                Ty::Static(StaticTy::Reference(ClassId::new(int_box_cid.raw() + 10))),
            ]),
        }
    );

    // 2. Verifier rejects out-of-range ClassId in `static_type` without emitting
    //    a duplicate `InvalidStaticClassType` alongside `ClassOutOfRange`.
    let mut m_oob = m.clone();
    m_oob.classes[arr_cid.index()].static_type = StaticClassType::FixedArray {
        elem: Ty::Static(StaticTy::Reference(ClassId::new(999))),
    };
    let r_oob = verify_module(&m_oob);
    assert!(
        r_oob
            .errors
            .iter()
            .any(|e| e.kind == VerifyErrorKind::ClassOutOfRange(ClassId::new(999))),
        "expected ClassOutOfRange(999), got: {:?}",
        r_oob.errors
    );
    assert!(
        !r_oob
            .errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::InvalidStaticClassType { .. })),
        "out-of-range ClassId must not emit duplicate InvalidStaticClassType: {:?}",
        r_oob.errors
    );

    // 3. Verifier rejects non-scalar `BoxedPrimitive(Void)` and `BoxedPrimitive(Reference)`.
    for bad_prim in [StaticTy::Void, StaticTy::Reference(obj_cid)] {
        let mut m_bad_box = m.clone();
        m_bad_box.classes[int_box_cid.index()].static_type =
            StaticClassType::Nominal(StaticNominalRole::BoxedPrimitive(bad_prim));
        let r_bad = verify_module(&m_bad_box);
        assert!(
            r_bad.errors.iter().any(|e| matches!(
                e.kind,
                VerifyErrorKind::InvalidStaticClassType { class, .. } if class == int_box_cid
            )),
            "expected InvalidStaticClassType for {bad_prim:?}, got: {:?}",
            r_bad.errors
        );
    }

    // 4. Verifier rejects cyclic `FixedArray` <-> `Union` graphs via iterative 3-color DFS,
    //    and `StaticTypeIndex` handles malformed cyclic graphs without panicking or hanging.
    let mut m_cyc = m.clone();
    m_cyc.classes[arr_cid.index()].static_type = StaticClassType::FixedArray {
        elem: Ty::Static(StaticTy::Reference(union_cid)),
    };
    m_cyc.classes[union_cid.index()].static_type = StaticClassType::Union {
        members: Box::new([Ty::Static(StaticTy::Reference(arr_cid))]),
    };
    let r_cyc = verify_module(&m_cyc);
    assert!(
        r_cyc
            .errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::StaticTypeCycle(_))),
        "expected StaticTypeCycle, got: {:?}",
        r_cyc.errors
    );
    let cyc_idx = StaticTypeIndex::build(&m_cyc);
    assert!(!cyc_idx.is_class_subtype(arr_cid, int_box_cid, ArrayVariance::Covariant));

    // Self-cyclic FixedArray (`A = FixedArray(A)`): `fixed_array_dims` returns `None` cleanly.
    let mut m_self_arr = m.clone();
    m_self_arr.classes[arr_cid.index()].static_type = StaticClassType::FixedArray {
        elem: Ty::Static(StaticTy::Reference(arr_cid)),
    };
    assert!(
        verify_module(&m_self_arr)
            .errors
            .iter()
            .any(|e| e.kind == VerifyErrorKind::StaticTypeCycle(arr_cid))
    );
    let self_arr_idx = StaticTypeIndex::build(&m_self_arr);
    assert_eq!(self_arr_idx.fixed_array_dims(arr_cid), None);

    // 5. Verifier rejects invalid `PrimitiveReflect`, `FixedArray`, and empty `Union` shapes (`#146`).
    let mut m_bad_reflect = m.clone();
    m_bad_reflect.classes[reflect_cid.index()].static_type =
        StaticClassType::PrimitiveReflect(Ty::Static(StaticTy::Reference(obj_cid)));
    assert!(verify_module(&m_bad_reflect).errors.iter().any(|e| {
        matches!(
            e.kind,
            VerifyErrorKind::InvalidStaticClassType { class, .. } if class == reflect_cid
        )
    }));

    let mut m_bad_arr_void = m.clone();
    m_bad_arr_void.classes[arr_cid.index()].static_type = StaticClassType::FixedArray {
        elem: Ty::Static(StaticTy::Void),
    };
    assert!(verify_module(&m_bad_arr_void).errors.iter().any(|e| {
        matches!(
            e.kind,
            VerifyErrorKind::InvalidStaticClassType { class, .. } if class == arr_cid
        )
    }));

    let mut m_bad_arr_reflect = m.clone();
    m_bad_arr_reflect.classes[arr_cid.index()].static_type = StaticClassType::FixedArray {
        elem: Ty::Static(StaticTy::Reference(reflect_cid)),
    };
    assert!(verify_module(&m_bad_arr_reflect).errors.iter().any(|e| {
        matches!(
            e.kind,
            VerifyErrorKind::InvalidStaticClassType { class, .. } if class == arr_cid
        )
    }));

    let mut m_empty_union = m.clone();
    m_empty_union.classes[union_cid.index()].static_type = StaticClassType::Union {
        members: Box::new([]),
    };
    assert!(verify_module(&m_empty_union).errors.iter().any(|e| {
        matches!(
            e.kind,
            VerifyErrorKind::InvalidStaticClassType { class, .. } if class == union_cid
        )
    }));
}

#[test]
fn signed_vs_unsigned_fixed_arrays_and_rest_array_packing_enforce_storage_invariance() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let null_cid = push_arkts_class(&mut m, "Lstd/core/Null;", "Null");
    let str_cid = push_arkts_class(&mut m, "Lstd/core/String;", "String");
    let int_box_cid = push_arkts_class(&mut m, "Lstd/core/Int;", "Int");
    let animal_cid = push_arkts_class(&mut m, "Lpkg/Animal;", "Animal");
    m.classes[animal_cid.index()].super_class = Some(obj_cid);
    let dog_cid = push_arkts_class(&mut m, "Lpkg/Dog;", "Dog");
    m.classes[dog_cid.index()].super_class = Some(animal_cid);

    let arr_z = push_arkts_class(&mut m, "[Z", "[Z");
    let arr_b = push_arkts_class(&mut m, "[B", "[B");
    let arr_h = push_arkts_class(&mut m, "[H", "[H");
    let arr_s = push_arkts_class(&mut m, "[S", "[S");
    let arr_c = push_arkts_class(&mut m, "[C", "[C");
    let arr_i = push_arkts_class(&mut m, "[I", "[I");
    let arr_u = push_arkts_class(&mut m, "[U", "[U");
    let arr_j = push_arkts_class(&mut m, "[J", "[J");
    let arr_q = push_arkts_class(&mut m, "[Q", "[Q");
    let arr_f = push_arkts_class(&mut m, "[F", "[F");
    let arr_d = push_arkts_class(&mut m, "[D", "[D");
    let arr_any = push_arkts_class(&mut m, "[A", "[A");

    let arr_2d_i = push_arkts_class(&mut m, "[[I", "[[I");
    let arr_2d_u = push_arkts_class(&mut m, "[[U", "[[U");
    let arr_obj = push_arkts_class(&mut m, "[Lstd/core/Object;", "[Object");
    let arr_str = push_arkts_class(&mut m, "[Lstd/core/String;", "[String");
    let arr_animal = push_arkts_class(&mut m, "[Lpkg/Animal;", "[Animal");
    let arr_dog = push_arkts_class(&mut m, "[Lpkg/Dog;", "[Dog");
    let arr_2d_animal = push_arkts_class(&mut m, "[[Lpkg/Animal;", "[[Animal");
    let arr_2d_dog = push_arkts_class(&mut m, "[[Lpkg/Dog;", "[[Dog");

    assert!(verify_module(&m).is_ok());
    let types = StaticTypeIndex::build(&m);
    assert!(types.approx_heap_bytes() > 0);
    assert_eq!(types.object_root_class(), Some(obj_cid));
    assert!(types.is_object_root(obj_cid));
    assert!(types.is_null_type(null_cid));
    // `std.core.Null` is a final heap singleton class extending `std.core.Object` (`#146`).
    assert!(types.is_class_subtype(null_cid, obj_cid, ArrayVariance::Covariant));
    assert_eq!(types.boxed_class_of(StaticTy::I32), Some(int_box_cid));
    assert_eq!(types.unboxed_primitive_of(int_box_cid), Some(StaticTy::I32));
    assert_eq!(
        types.fixed_array_elem(arr_str),
        Some(&Ty::Static(StaticTy::Reference(str_cid)))
    );
    assert_eq!(types.lookup_descriptor_str(&m, "[U"), Some(arr_u));

    assert_eq!(
        types.fixed_array_dims(arr_2d_i),
        Some(ArrayDimInfo {
            dimensions: 2,
            leaf_elem: Ty::Static(StaticTy::I32),
        })
    );
    assert_eq!(
        types.fixed_array_dims(arr_2d_dog),
        Some(ArrayDimInfo {
            dimensions: 2,
            leaf_elem: Ty::Static(StaticTy::Reference(dog_cid)),
        })
    );

    // Every signed/unsigned primitive array pair must stay strictly invariant
    // under BOTH `ArrayVariance::Invariant` and `ArrayVariance::Covariant`!
    let prim_arrays = [
        (arr_z, StaticTy::U1, StaticElemTy::U1),
        (arr_b, StaticTy::I8, StaticElemTy::I8),
        (arr_h, StaticTy::U8, StaticElemTy::U8),
        (arr_s, StaticTy::I16, StaticElemTy::I16),
        (arr_c, StaticTy::U16, StaticElemTy::U16),
        (arr_i, StaticTy::I32, StaticElemTy::I32),
        (arr_u, StaticTy::U32, StaticElemTy::U32),
        (arr_j, StaticTy::I64, StaticElemTy::I64),
        (arr_q, StaticTy::U64, StaticElemTy::U64),
        (arr_f, StaticTy::F32, StaticElemTy::F32),
        (arr_d, StaticTy::F64, StaticElemTy::F64),
    ];

    for (i, &(cid_a, sty_a, elem_op_a)) in prim_arrays.iter().enumerate() {
        assert_eq!(types.fixed_array_elem(cid_a), Some(&Ty::Static(sty_a)));
        assert!(StaticTypeIndex::elem_op_matches_storage(
            elem_op_a,
            &Ty::Static(sty_a)
        ));
        assert!(!StaticTypeIndex::elem_op_matches_storage(
            StaticElemTy::Ref,
            &Ty::Static(sty_a)
        ));
        // Every FixedArray is itself a heap object subtype of `std.core.Object`.
        assert!(types.is_class_subtype(cid_a, obj_cid, ArrayVariance::Invariant));
        assert!(types.is_class_subtype(cid_a, obj_cid, ArrayVariance::Covariant));
        // Primitive array is NEVER a subtype of `[Object` or `[A` (`any[]`).
        assert!(!types.is_class_subtype(cid_a, arr_obj, ArrayVariance::Covariant));
        assert!(!types.is_class_subtype(cid_a, arr_any, ArrayVariance::Covariant));

        for (j, &(cid_b, sty_b, elem_op_b)) in prim_arrays.iter().enumerate() {
            let same = i == j;
            assert_eq!(
                types.is_class_subtype(cid_a, cid_b, ArrayVariance::Invariant),
                same,
                "Invariant mismatch between {sty_a:?} and {sty_b:?}"
            );
            assert_eq!(
                types.is_class_subtype(cid_a, cid_b, ArrayVariance::Covariant),
                same,
                "Covariant primitive mismatch between {sty_a:?} and {sty_b:?}"
            );
            assert_eq!(
                StaticTypeIndex::elem_op_matches_storage(elem_op_a, &Ty::Static(sty_b)),
                same
            );
            assert_eq!(
                types.is_rest_array_packing_compatible(
                    cid_a,
                    &[elem_op_a],
                    &Ty::Static(StaticTy::Reference(cid_b)),
                ),
                same && elem_op_a == elem_op_b
            );
        }
    }

    // Explicit check on 2D signed vs unsigned (`[[I` vs `[[U`):
    assert!(!types.is_class_subtype(arr_2d_i, arr_2d_u, ArrayVariance::Covariant));
    assert!(!types.is_class_subtype(arr_2d_u, arr_2d_i, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(arr_2d_i, arr_obj, ArrayVariance::Covariant));
    assert!(!types.is_class_subtype(arr_2d_i, arr_obj, ArrayVariance::Invariant));

    // Reference fixed arrays: covariant under `Covariant`, strictly invariant under `Invariant`.
    assert!(types.is_class_subtype(arr_dog, arr_animal, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(arr_dog, arr_obj, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(arr_2d_dog, arr_2d_animal, ArrayVariance::Covariant));
    assert!(!types.is_class_subtype(arr_dog, arr_animal, ArrayVariance::Invariant));
    assert!(!types.is_class_subtype(arr_str, arr_obj, ArrayVariance::Invariant));
    assert!(!types.is_class_subtype(arr_2d_dog, arr_2d_animal, ArrayVariance::Invariant));

    // Rest-array packing MUST reject `String[] -> Object[]` even when `store_ops` is empty (`&[]`)!
    let obj_arr_ty = Ty::Static(StaticTy::Reference(arr_obj));
    let str_arr_ty = Ty::Static(StaticTy::Reference(arr_str));
    assert!(!types.is_rest_array_packing_compatible(arr_str, &[], &obj_arr_ty));
    assert!(!types.is_rest_array_packing_compatible(arr_str, &[StaticElemTy::Ref], &obj_arr_ty));
    assert!(!types.is_rest_array_packing_compatible(arr_obj, &[], &str_arr_ty));
    assert!(types.is_rest_array_packing_compatible(arr_str, &[], &str_arr_ty));
    assert!(types.is_rest_array_packing_compatible(
        arr_str,
        &[StaticElemTy::Ref, StaticElemTy::Ref],
        &str_arr_ty
    ));
    assert!(!types.is_rest_array_packing_compatible(arr_str, &[StaticElemTy::I32], &str_arr_ty));
    // Also reject `[I -> [U` even when `store_ops` is empty!
    assert!(!types.is_rest_array_packing_compatible(
        arr_i,
        &[],
        &Ty::Static(StaticTy::Reference(arr_u))
    ));
}

#[test]
fn stdlib_roles_and_union_512_duplicate_arms_dedup_in_linear_time() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let null_cid = push_arkts_class(&mut m, "Lstd/core/Null;", "Null");
    let str_cid = push_arkts_class(&mut m, "Lstd/core/String;", "String");
    let bigint_std = push_arkts_class(&mut m, "Lstd/core/BigInt;", "BigInt");
    let bigint_esc = push_arkts_class(&mut m, "Lescompat/BigInt;", "BigInt");
    let prom_cid = push_arkts_class(&mut m, "Lstd/core/Promise;", "Promise");
    let rarr_cid = push_arkts_class(&mut m, "Lstd/core/Array;", "Array");
    let ro_arr_cid = push_arkts_class(&mut m, "Lescompat/ReadonlyArray;", "ReadonlyArray");
    let enum_cid = push_arkts_class(&mut m, "Lstd/core/BaseEnum;", "BaseEnum");
    let fn0_cid = push_arkts_class(&mut m, "Lstd/core/Function0;", "Function0");
    let tfn3_cid = push_arkts_class(&mut m, "Lstd/core/ThrowingFunction3;", "ThrowingFunction3");
    let rfn16_cid = push_arkts_class(
        &mut m,
        "Lstd/core/RethrowingFunction16;",
        "RethrowingFunction16",
    );
    let fnr2_cid = push_arkts_class(&mut m, "Lstd/core/FunctionR2;", "FunctionR2");
    let fn_root_cid = push_arkts_class(&mut m, "Lstd/core/Function;", "Function");
    let fnn_cid = push_arkts_class(&mut m, "Lstd/core/FunctionN;", "FunctionN");
    let tfnn_cid = push_arkts_class(&mut m, "Lstd/core/ThrowingFunctionN;", "ThrowingFunctionN");
    let rfnn_cid = push_arkts_class(
        &mut m,
        "Lstd/core/RethrowingFunctionN;",
        "RethrowingFunctionN",
    );
    let lobj_cid = push_arkts_class(&mut m, "Lstd/core/LambdaObject;", "LambdaObject");
    let lval_cid = push_arkts_class(&mut m, "Lstd/core/LambdaValue;", "LambdaValue");
    let lamn_cid = push_arkts_class(&mut m, "Lstd/core/LambdaN;", "LambdaN");
    let lam4_cid = push_arkts_class(&mut m, "Lstd/core/Lambda4;", "Lambda4");
    let lamr16_cid = push_arkts_class(&mut m, "Lstd/core/LambdaR16;", "LambdaR16");
    // Register synthetic `UShort` BEFORE canonical `Char` to verify deterministic canonical wrapper priority (`#146`)!
    let _ushort_cid = push_arkts_class(&mut m, "Lstd/core/UShort;", "UShort");
    let char_cid = push_arkts_class(&mut m, "Lstd/core/Char;", "Char");

    let alpha_cid = push_arkts_class(&mut m, "Lpkg/Alpha;", "Alpha");
    let beta_cid = push_arkts_class(&mut m, "Lpkg/Beta;", "Beta");
    // Duplicate external stub for `Lpkg/Alpha;` to verify canonical representative dedup:
    let _alpha_dup = push_arkts_class(&mut m, "Lpkg/Alpha;", "AlphaDup");

    // Build a `{U...}` union descriptor with N = 512 duplicate `Lpkg/Alpha;` arms + nested `{U...}`!
    let mut big_union_desc = String::with_capacity(512 * 12 + 64);
    big_union_desc.push_str("{U");
    for idx in 0..512 {
        if idx == 256 {
            big_union_desc.push_str("{ULpkg/Alpha;Lpkg/Beta;Lpkg/Alpha;}");
        } else {
            big_union_desc.push_str("Lpkg/Alpha;");
        }
    }
    big_union_desc.push('}');
    let big_u_cid = push_arkts_class(&mut m, &big_union_desc, "BigDupUnion");

    let rev_u_cid = push_arkts_class(&mut m, "{ULpkg/Beta;Lpkg/Alpha;}", "BetaOrAlpha");
    let nullable_str_cid = push_arkts_class(
        &mut m,
        "L{ULstd/core/Null;Lstd/core/String;};",
        "NullableStr",
    );

    assert!(verify_module(&m).is_ok());
    let types = StaticTypeIndex::build(&m);
    assert_eq!(types.boxed_class_of(StaticTy::U16), Some(char_cid));

    // Verify all 512 duplicate arms + nested `{U...}` collapsed to `[Alpha, Beta]` in encounter order!
    assert_eq!(
        types.union_members(big_u_cid),
        Some(
            &[
                Ty::Static(StaticTy::Reference(alpha_cid)),
                Ty::Static(StaticTy::Reference(beta_cid)),
            ][..]
        )
    );
    // Order-independent union subtyping equivalence (`{UAlpha, Beta} == {UBeta, Alpha}`).
    assert!(types.is_class_subtype(big_u_cid, rev_u_cid, ArrayVariance::Invariant));
    assert!(types.is_class_subtype(rev_u_cid, big_u_cid, ArrayVariance::Invariant));
    assert!(types.is_class_subtype(big_u_cid, obj_cid, ArrayVariance::Covariant));

    // `{UNull, String} <: ObjectRoot` holds (`std.core.Null` extends `std.core.Object`, `#146`).
    assert!(types.is_class_subtype(nullable_str_cid, obj_cid, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(null_cid, nullable_str_cid, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(str_cid, nullable_str_cid, ArrayVariance::Covariant));

    // Verify stdlib nominal roles.
    assert_eq!(
        types.nominal_role(str_cid),
        Some(StaticNominalRole::StringType)
    );
    assert_eq!(
        types.nominal_role(bigint_std),
        Some(StaticNominalRole::BigIntType)
    );
    assert_eq!(
        types.nominal_role(bigint_esc),
        Some(StaticNominalRole::BigIntType)
    );
    assert_eq!(
        types.nominal_role(prom_cid),
        Some(StaticNominalRole::Promise)
    );
    assert_eq!(
        types.nominal_role(rarr_cid),
        Some(StaticNominalRole::ResizableArray { readonly: false })
    );
    assert_eq!(
        types.nominal_role(ro_arr_cid),
        Some(StaticNominalRole::ResizableArray { readonly: true })
    );
    assert_eq!(
        types.nominal_role(enum_cid),
        Some(StaticNominalRole::BaseEnum)
    );
    assert_eq!(
        types.nominal_role(fn0_cid),
        Some(StaticNominalRole::FunctionalInterface {
            fixed_arity: Some(0),
            has_rest: false,
            throwing: StaticFnThrowKind::NonThrowing,
        })
    );
    assert_eq!(
        types.nominal_role(tfn3_cid),
        Some(StaticNominalRole::FunctionalInterface {
            fixed_arity: Some(3),
            has_rest: false,
            throwing: StaticFnThrowKind::Throwing,
        })
    );
    assert_eq!(
        types.nominal_role(rfn16_cid),
        Some(StaticNominalRole::FunctionalInterface {
            fixed_arity: Some(16),
            has_rest: false,
            throwing: StaticFnThrowKind::Rethrowing,
        })
    );
    assert_eq!(
        types.nominal_role(fnr2_cid),
        Some(StaticNominalRole::FunctionalInterface {
            fixed_arity: Some(2),
            has_rest: true,
            throwing: StaticFnThrowKind::NonThrowing,
        })
    );
    assert_eq!(
        types.nominal_role(fn_root_cid),
        Some(StaticNominalRole::FunctionalInterface {
            fixed_arity: None,
            has_rest: false,
            throwing: StaticFnThrowKind::NonThrowing,
        })
    );
    assert_eq!(
        types.nominal_role(fnn_cid),
        Some(StaticNominalRole::FunctionalInterface {
            fixed_arity: None,
            has_rest: true,
            throwing: StaticFnThrowKind::NonThrowing,
        })
    );
    assert_eq!(
        types.nominal_role(tfnn_cid),
        Some(StaticNominalRole::FunctionalInterface {
            fixed_arity: None,
            has_rest: true,
            throwing: StaticFnThrowKind::Throwing,
        })
    );
    assert_eq!(
        types.nominal_role(rfnn_cid),
        Some(StaticNominalRole::FunctionalInterface {
            fixed_arity: None,
            has_rest: true,
            throwing: StaticFnThrowKind::Rethrowing,
        })
    );
    assert_eq!(
        types.nominal_role(lobj_cid),
        Some(StaticNominalRole::LambdaBase {
            fixed_arity: None,
            has_rest: false,
        })
    );
    assert_eq!(
        types.nominal_role(lval_cid),
        Some(StaticNominalRole::LambdaBase {
            fixed_arity: None,
            has_rest: false,
        })
    );
    assert_eq!(
        types.nominal_role(lamn_cid),
        Some(StaticNominalRole::LambdaBase {
            fixed_arity: None,
            has_rest: true,
        })
    );
    assert_eq!(
        types.nominal_role(lam4_cid),
        Some(StaticNominalRole::LambdaBase {
            fixed_arity: Some(4),
            has_rest: false,
        })
    );
    assert_eq!(
        types.nominal_role(lamr16_cid),
        Some(StaticNominalRole::LambdaBase {
            fixed_arity: Some(16),
            has_rest: true,
        })
    );
}

#[test]
fn deep_nominal_diamond_over_2048_classes_runs_within_256kib_stack_and_linear_memory() {
    let handle = std::thread::Builder::new()
        .name("static-index-256k".into())
        .stack_size(256 * 1024)
        .spawn(|| {
            let mut m = Module::with_dialect(Dialect::StaticArkTS);
            let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
            let root_iface = push_arkts_class(&mut m, "Lpkg/RootIface;", "RootIface");

            // 800 diamond layers * 3 classes (`Left_k`, `Right_k`, `Join_k`) = 2,400 classes
            // + `Object`, `RootIface`, `Unrelated` (3) + 1 condensed 2-node cycle SCC = 2,404 nominal SCCs (> 2048)!
            let layers = 800usize;
            let mut prev_join = obj_cid;
            let mut joins = Vec::with_capacity(layers);
            let mut lefts = Vec::with_capacity(layers);
            let mut rights = Vec::with_capacity(layers);

            for k in 0..layers {
                let left = push_arkts_class(&mut m, &format!("Lpkg/L{k};"), "L");
                m.classes[left.index()].super_class = Some(prev_join);
                if k == 0 {
                    m.classes[left.index()].interfaces.push(root_iface);
                }

                let right = push_arkts_class(&mut m, &format!("Lpkg/R{k};"), "R");
                m.classes[right.index()].modifiers |= Modifiers::INTERFACE;
                if k > 0 {
                    m.classes[right.index()].interfaces.push(rights[k - 1]);
                } else {
                    m.classes[right.index()].interfaces.push(root_iface);
                }

                let join = push_arkts_class(&mut m, &format!("Lpkg/J{k};"), "J");
                m.classes[join.index()].super_class = Some(left);
                m.classes[join.index()].interfaces.push(right);

                lefts.push(left);
                rights.push(right);
                joins.push(join);
                prev_join = join;
            }

            let unrelated = push_arkts_class(&mut m, "Lpkg/Unrelated;", "Unrelated");

            // Add a 2-node nominal cycle (`CycA <-> CycB`) to confirm cycle-safe Tarjan SCC condensation
            // in the `> 2048` LargeDag path!
            let cyc_a = push_arkts_class(&mut m, "Lpkg/CycA;", "CycA");
            let cyc_b = push_arkts_class(&mut m, "Lpkg/CycB;", "CycB");
            m.classes[cyc_a.index()].super_class = Some(cyc_b);
            m.classes[cyc_b.index()].super_class = Some(cyc_a);

            let types = StaticTypeIndex::build(&m);
            let leaf_join = joins[layers - 1];

            // Primary superclass spine + secondary interface diamond spine reachability
            // (including single-parent `lefts[k]` reaching secondary interfaces on `joins[k - 1]`, `#146`):
            assert!(types.is_nominal_subtype(leaf_join, obj_cid));
            assert!(types.is_nominal_subtype(leaf_join, root_iface));
            assert!(types.is_nominal_subtype(leaf_join, lefts[0]));
            assert!(types.is_nominal_subtype(leaf_join, rights[0]));
            assert!(types.is_nominal_subtype(leaf_join, rights[layers / 2]));
            assert!(types.is_nominal_subtype(joins[400], rights[100]));
            assert!(types.is_nominal_subtype(lefts[1], root_iface));
            assert!(types.is_nominal_subtype(lefts[1], rights[0]));
            assert!(types.is_nominal_subtype(lefts[500], rights[499]));

            // Negative cross-branch and reverse checks:
            assert!(!types.is_nominal_subtype(lefts[500], rights[500]));
            assert!(!types.is_nominal_subtype(rights[500], lefts[500]));
            assert!(!types.is_nominal_subtype(joins[100], joins[400]));
            assert!(!types.is_nominal_subtype(leaf_join, unrelated));
            assert!(!types.is_nominal_subtype(unrelated, root_iface));
            // `ObjectRoot` is still universal supertype of `unrelated` under `is_class_subtype`:
            assert!(types.is_class_subtype(unrelated, obj_cid, ArrayVariance::Covariant));

            // Cycle safety: `CycA` and `CycB` condense into one SCC.
            assert!(types.is_nominal_subtype(cyc_a, cyc_b));
            assert!(types.is_nominal_subtype(cyc_b, cyc_a));
            assert!(!types.is_nominal_subtype(cyc_a, leaf_join));
        })
        .unwrap();
    handle.join().unwrap();
}

#[test]
fn dominated_static_casts_respect_try_catch_exception_split_and_normal_dominance() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let err_cid = push_arkts_class(&mut m, "Lstd/core/Exception;", "Exception");
    m.classes[err_cid.index()].super_class = Some(obj_cid);
    let animal_cid = push_arkts_class(&mut m, "Lpkg/Animal;", "Animal");
    m.classes[animal_cid.index()].super_class = Some(obj_cid);
    let dog_cid = push_arkts_class(&mut m, "Lpkg/Dog;", "Dog");
    m.classes[dog_cid.index()].super_class = Some(animal_cid);

    let fn_sym = m.sym.intern("process_pet");
    let mut b = FuncBuilder::in_class(
        &mut m,
        obj_cid,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &[
            Ty::Static(StaticTy::Reference(obj_cid)),
            Ty::Static(StaticTy::Reference(dog_cid)),
            Ty::Static(StaticTy::U1),
        ],
    );
    b.set_modifiers(Modifiers::PUBLIC | Modifiers::STATIC);
    let p_obj = b.param(0).unwrap();
    let p_dog = b.param(1).unwrap();
    let p_cond = b.param(2).unwrap();

    let entry_bb = b.entry_block();
    let try_bb = b.new_block();
    let catch_bb = b.new_block();
    let post_try_bb = b.new_block();
    let left_bb = b.new_block();
    let right_bb = b.new_block();
    let join_bb = b.new_block();

    // `entry_bb`:
    // - `p_dog` statically proves `Animal` (when `non_null: false` -> redundant!),
    //   whereas `non_null: true` is NOT redundant until proven non-null.
    let (iid_static_redundant, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_dog,
            target: animal_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(animal_cid)),
    );
    let (iid_static_nonnull_needed, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_dog,
            target: animal_cid,
            non_null: true,
        },
        Ty::Static(StaticTy::Reference(animal_cid)),
    );
    let iid_static_nc_redundant = b.ets_null_check(p_dog);

    // Pre-`try` cast on `p_obj`: proves `Animal` (`non_null: false`) across `try`, `catch`, AND `post_try`!
    let (iid_pre_try_animal, v_pre_animal) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_obj,
            target: animal_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(animal_cid)),
    );
    let mov_p_obj = b.emit_val(
        Op::Mov { src: v_pre_animal },
        Ty::Static(StaticTy::Reference(animal_cid)),
    );
    b.branch(try_bb);

    // `try_bb` (protected by `catch_bb`):
    // Narrows `p_obj` from `Animal` to `Dog` with `non_null: true`.
    b.switch_to_block(try_bb);
    let (iid_try_dog_nonnull, v_try_dog) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_obj,
            target: dog_cid,
            non_null: true,
        },
        Ty::Static(StaticTy::Reference(dog_cid)),
    );
    // Subsequent checks inside the SAME `try_bb` ARE dominated if `iid_try_dog_nonnull` didn't throw!
    let (iid_try_same_bb_redundant, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: v_try_dog,
            target: animal_cid,
            non_null: true,
        },
        Ty::Static(StaticTy::Reference(animal_cid)),
    );
    let iid_try_nc_redundant = b.ets_null_check(v_try_dog);
    b.branch(post_try_bb);

    // `catch_bb`: `iid_try_dog_nonnull` might be the very op that threw!
    // Must see `Animal, non_null: false` (from `entry_bb`), NEVER `Dog, non_null: true`!
    b.switch_to_block(catch_bb);
    let exc_val = b.exception_param(Ty::Static(StaticTy::Reference(err_cid)));
    let (iid_catch_animal_redundant, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_obj,
            target: animal_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(animal_cid)),
    );
    let (iid_catch_dog_not_redundant, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_obj,
            target: dog_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(dog_cid)),
    );
    let iid_catch_nc_not_redundant = b.ets_null_check(p_obj);
    b.ret(Some(exc_val));

    b.add_try_region(TryRegion {
        protected: vec![try_bb],
        catches: vec![Catch {
            handler: catch_bb,
            exception: exc_val,
            type_class: Some(err_cid),
        }],
    });

    // `post_try_bb`: reachable ONLY via normal exit of `try_bb`, so `Dog, non_null: true` DOES dominate!
    b.switch_to_block(post_try_bb);
    let (iid_post_dog_redundant, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: mov_p_obj,
            target: dog_cid,
            non_null: true,
        },
        Ty::Static(StaticTy::Reference(dog_cid)),
    );
    let iid_post_nc_redundant = b.ets_null_check(mov_p_obj);
    // Branch into diamond `left_bb` / `right_bb` -> `join_bb` testing non-dominating sibling casts on `exc_like`:
    let fresh_any = b.ets_null_value();
    b.cond_branch(p_cond, left_bb, right_bb);

    b.switch_to_block(left_bb);
    let (iid_left_cast, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: fresh_any,
            target: dog_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(dog_cid)),
    );
    b.branch(join_bb);

    b.switch_to_block(right_bb);
    let (iid_right_cast, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: fresh_any,
            target: dog_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(dog_cid)),
    );
    b.branch(join_bb);

    b.switch_to_block(join_bb);
    let (iid_join_cast_not_redundant, res_join) = b.emit_val_with_id(
        Op::CheckCast {
            val: fresh_any,
            target: dog_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(dog_cid)),
    );
    b.ret(Some(res_join));
    let fid = b.finish();

    let report = verify_module(&m);
    assert!(
        report.is_ok(),
        "dominated-casts fixture must be verifier-clean: {:?}",
        report.errors
    );

    let types = StaticTypeIndex::build(&m);
    let dom_casts = DominatedStaticCasts::analyze(&m, &types, fid);

    // 1. Static `Value::ty` + non-null progression in `entry_bb`:
    assert!(dom_casts.is_redundant_check(iid_static_redundant));
    assert!(!dom_casts.is_redundant_check(iid_static_nonnull_needed));
    assert!(dom_casts.is_redundant_check(iid_static_nc_redundant));
    assert!(!dom_casts.is_redundant_check(iid_pre_try_animal));

    // 2. Intra-`try_bb` dominance:
    assert!(!dom_casts.is_redundant_check(iid_try_dog_nonnull));
    assert!(dom_casts.is_redundant_check(iid_try_same_bb_redundant));
    assert!(dom_casts.is_redundant_check(iid_try_nc_redundant));

    // 3. `catch_bb` exception-split soundness:
    assert_eq!(dom_casts.proven_at_block_entry(entry_bb, p_obj), None);
    assert_eq!(
        dom_casts.proven_at_block_entry(try_bb, p_obj),
        Some(ProvenStaticCast {
            target: Some(animal_cid),
            non_null: false,
        })
    );
    assert_eq!(
        dom_casts.proven_at_block_entry(catch_bb, p_obj),
        Some(ProvenStaticCast {
            target: Some(animal_cid),
            non_null: false,
        })
    );
    assert!(dom_casts.is_redundant_check(iid_catch_animal_redundant));
    assert!(!dom_casts.is_redundant_check(iid_catch_dog_not_redundant));
    assert!(!dom_casts.is_redundant_check(iid_catch_nc_not_redundant));

    // 4. `post_try_bb` normal-exit dominance (both raw `p_obj` and `Mov`-copied `mov_p_obj`):
    let want_post = Some(ProvenStaticCast {
        target: Some(dog_cid),
        non_null: true,
    });
    assert_eq!(
        dom_casts.proven_at_block_entry(post_try_bb, p_obj),
        want_post
    );
    assert_eq!(
        dom_casts.proven_at_block_entry(post_try_bb, mov_p_obj),
        want_post
    );
    assert!(dom_casts.is_redundant_check(iid_post_dog_redundant));
    assert!(dom_casts.is_redundant_check(iid_post_nc_redundant));

    // 5. Diamond join does NOT inherit sibling branch casts:
    assert!(!dom_casts.is_redundant_check(iid_left_cast));
    assert!(!dom_casts.is_redundant_check(iid_right_cast));
    assert!(!dom_casts.is_redundant_check(iid_join_cast_not_redundant));
    assert_eq!(dom_casts.proven_at_block_entry(join_bb, fresh_any), None);
}

#[test]
fn verify_static_erasure_bridge_accepts_valid_bridges_and_rejects_unsound_variants() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let err_cid = push_arkts_class(&mut m, "Lstd/core/Exception;", "Exception");
    m.classes[err_cid.index()].super_class = Some(obj_cid);
    let str_cid = push_arkts_class(&mut m, "Lstd/core/String;", "String");
    let int_cid = push_arkts_class(&mut m, "Lstd/core/Int;", "Int");
    let arr_obj = push_arkts_class(&mut m, "[Lstd/core/Object;", "[Object");
    let arr_str = push_arkts_class(&mut m, "[Lstd/core/String;", "[String");
    let svc_cid = push_arkts_class(&mut m, "Lpkg/IntService;", "IntService");
    m.classes[svc_cid.index()].super_class = Some(obj_cid);

    let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let int_box_ty = Ty::Static(StaticTy::Reference(int_cid));
    let i32_ty = Ty::Static(StaticTy::I32);
    let void_ty = Ty::Static(StaticTy::Void);
    let svc_ty = Ty::Static(StaticTy::Reference(svc_cid));
    let arr_obj_ty = Ty::Static(StaticTy::Reference(arr_obj));
    let arr_str_ty = Ty::Static(StaticTy::Reference(arr_str));

    // External stdlib `Int::toInt() -> i32`, `Int::valueOf(i32) -> Int`, and `Int::<ctor>(Int, i32) -> void`.
    let add_ext_method = |m: &mut Module,
                          owner: ClassId,
                          name: &str,
                          kind: FunctionKind,
                          is_static: bool,
                          param_tys: Vec<Ty>,
                          ret_ty: Ty|
     -> FuncId {
        let sym = m.sym.intern(name);
        let mods = if is_static {
            Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL
        } else {
            Modifiers::PUBLIC | Modifiers::EXTERNAL
        };
        let mut fd =
            FunctionData::with_dialect_and_modifiers(owner, sym, kind, Dialect::StaticArkTS, mods);
        fd.sig = Some(Signature {
            return_ty: Some(ret_ty),
            param_tys,
        });
        let fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(fd);
        m.classes[owner.index()].methods.push(fid);
        fid
    };

    let int_to_int = add_ext_method(
        &mut m,
        int_cid,
        "toInt",
        FunctionKind::Function,
        false,
        vec![int_box_ty.clone()],
        i32_ty.clone(),
    );
    let int_value_of = add_ext_method(
        &mut m,
        int_cid,
        "valueOf",
        FunctionKind::Function,
        true,
        vec![i32_ty.clone()],
        int_box_ty.clone(),
    );
    let int_ctor = add_ext_method(
        &mut m,
        int_cid,
        "init",
        FunctionKind::Constructor,
        false,
        vec![int_box_ty.clone(), i32_ty.clone()],
        void_ty.clone(),
    );

    // Specialized targets on `IntService`:
    let target_ref = add_ext_method(
        &mut m,
        svc_cid,
        "echo_specialized",
        FunctionKind::Function,
        false,
        vec![svc_ty.clone(), str_ty.clone()],
        str_ty.clone(),
    );
    let target_prim = add_ext_method(
        &mut m,
        svc_cid,
        "compute_specialized",
        FunctionKind::Function,
        false,
        vec![svc_ty.clone(), i32_ty.clone(), i32_ty.clone()],
        i32_ty.clone(),
    );
    let target_void = add_ext_method(
        &mut m,
        svc_cid,
        "accept_arr_specialized",
        FunctionKind::Function,
        false,
        vec![svc_ty.clone(), arr_str_ty.clone()],
        void_ty.clone(),
    );

    // Positive 1: Reference CheckCast + CallVirt + covariant return (`String -> Object`).
    let bridge_ref_ok = {
        let sym = m.sym.intern("echo_specialized");
        let mut b = FuncBuilder::in_class(
            &mut m,
            svc_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[svc_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![svc_ty.clone(), obj_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let this_copy = b.emit_val(Op::Mov { src: p_this }, svc_ty.clone());
        let x_str = b.check_cast(p_x, str_cid, false);
        let res = b.call_virt(target_ref, this_copy, [x_str]);
        let res_copy = b.emit_val(Op::Mov { src: res }, obj_ty.clone());
        b.ret(Some(res_copy));
        b.finish()
    };

    // Positive 2: Primitive unboxing (`Object -> CheckCast(Int) -> toInt` AND `Int -> toInt`)
    // + `CallStatic` forwarding + `Int::valueOf` static boxing -> `Object`.
    let bridge_prim_value_of_ok = {
        let sym = m.sym.intern("compute_specialized");
        let mut b = FuncBuilder::in_class(
            &mut m,
            svc_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[svc_ty.clone(), obj_ty.clone(), int_box_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![svc_ty.clone(), obj_ty.clone(), int_box_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p1 = b.param(1).unwrap();
        let p2 = b.param(2).unwrap();
        let p1_box = b.check_cast(p1, int_cid, true);
        let u1 = b.call_virt(int_to_int, p1_box, []);
        let u2 = b.call_virt(int_to_int, p2, []);
        let raw_res = b.call_static(target_prim, [p_this, u1, u2]);
        let boxed = b.call_static(int_value_of, [raw_res]);
        b.ret(Some(boxed));
        b.finish()
    };

    // Positive 3: Primitive return boxing via lifted `initobj` (`NewObject` + `CallStatic(ctor)`).
    let bridge_prim_initobj_ok = {
        let sym = m.sym.intern("compute_specialized");
        let mut b = FuncBuilder::in_class(
            &mut m,
            svc_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[svc_ty.clone(), int_box_ty.clone(), int_box_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(int_box_ty.clone()),
            param_tys: vec![svc_ty.clone(), int_box_ty.clone(), int_box_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p1 = b.param(1).unwrap();
        let p2 = b.param(2).unwrap();
        let u1 = b.call_virt(int_to_int, p1, []);
        let u2 = b.call_virt(int_to_int, p2, []);
        let raw_res = b.call_virt(target_prim, p_this, [u1, u2]);
        let box_obj = b.new_object(int_cid);
        let _ = b.call_static(int_ctor, [box_obj, raw_res]);
        b.ret(Some(box_obj));
        b.finish()
    };

    // Positive 4: Void-returning array-cast bridge (`Object[] -> CheckCast(String[]) -> void`).
    let bridge_void_arr_ok = {
        let sym = m.sym.intern("accept_arr_specialized");
        let mut b = FuncBuilder::in_class(
            &mut m,
            svc_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[svc_ty.clone(), arr_obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(void_ty.clone()),
            param_tys: vec![svc_ty.clone(), arr_obj_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_arr = b.param(1).unwrap();
        let cast_arr = b.check_cast(p_arr, arr_str, false);
        let _ = b.call_virt(target_void, p_this, [cast_arr]);
        b.ret(None);
        b.finish()
    };

    // Negative 1: Unconsumed `CheckCast` before forwarding call!
    let neg_unconsumed_cast = {
        let sym = m.sym.intern("echo_specialized");
        let mut b = FuncBuilder::in_class(
            &mut m,
            svc_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[svc_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![svc_ty.clone(), obj_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let _dead_cast = b.check_cast(p_x, int_cid, false);
        let x_str = b.check_cast(p_x, str_cid, false);
        let res = b.call_virt(target_ref, p_this, [x_str]);
        b.ret(Some(res));
        b.finish()
    };

    // Negative 2: Extra `EtsNullCheck` in bridge!
    let neg_extra_nullcheck = {
        let sym = m.sym.intern("echo_specialized");
        let mut b = FuncBuilder::in_class(
            &mut m,
            svc_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[svc_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![svc_ty.clone(), obj_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let _ = b.ets_null_check(p_x);
        let x_str = b.check_cast(p_x, str_cid, false);
        let res = b.call_virt(target_ref, p_this, [x_str]);
        b.ret(Some(res));
        b.finish()
    };

    // Negative 3: Non-empty `try_regions` (even single-block or with catch handler)!
    let neg_try_region = {
        let sym = m.sym.intern("echo_specialized");
        let mut b = FuncBuilder::in_class(
            &mut m,
            svc_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[svc_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![svc_ty.clone(), obj_ty.clone()],
        }));
        let entry = b.entry_block();
        let catch_bb = b.new_block();
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let x_str = b.check_cast(p_x, str_cid, false);
        let res = b.call_virt(target_ref, p_this, [x_str]);
        b.ret(Some(res));

        b.switch_to_block(catch_bb);
        let exc = b.exception_param(Ty::Static(StaticTy::Reference(err_cid)));
        b.ret(Some(exc));
        b.add_try_region(TryRegion {
            protected: vec![entry],
            catches: vec![Catch {
                handler: catch_bb,
                exception: exc,
                type_class: Some(err_cid),
            }],
        });
        b.finish()
    };

    // Positive 5: `CheckCast { non_null: true }` (`checkcast.nonnull`) on reference-to-reference
    // parameter narrowing (`0.1.0.7` `ets2panda` `GenericBridges_03`, `#146`)!
    let bridge_nonnull_ref_cast_ok = {
        let sym = m.sym.intern("echo_specialized");
        let mut b = FuncBuilder::in_class(
            &mut m,
            svc_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[svc_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![svc_ty.clone(), obj_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let x_str = b.check_cast(p_x, str_cid, true);
        let res = b.call_virt(target_ref, p_this, [x_str]);
        b.ret(Some(res));
        b.finish()
    };

    // Negative 5: `Mov`-only forwarding `String[] -> Object[]` violates `ArrayVariance::Invariant`!
    let target_obj_arr = add_ext_method(
        &mut m,
        svc_cid,
        "accept_obj_arr",
        FunctionKind::Function,
        false,
        vec![svc_ty.clone(), arr_obj_ty.clone()],
        void_ty.clone(),
    );
    let neg_covariant_array_forward = {
        let sym = m.sym.intern("accept_obj_arr");
        let mut b = FuncBuilder::in_class(
            &mut m,
            svc_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[svc_ty.clone(), arr_str_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(void_ty.clone()),
            param_tys: vec![svc_ty.clone(), arr_str_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_arr = b.param(1).unwrap();
        let _ = b.call_virt(target_obj_arr, p_this, [p_arr]);
        b.ret(None);
        b.finish()
    };

    // Negative 6: Swapped formal arguments `(this, u2, u1)`!
    let neg_swapped_args = {
        let sym = m.sym.intern("compute_specialized");
        let mut b = FuncBuilder::in_class(
            &mut m,
            svc_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[svc_ty.clone(), int_box_ty.clone(), int_box_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(int_box_ty.clone()),
            param_tys: vec![svc_ty.clone(), int_box_ty.clone(), int_box_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p1 = b.param(1).unwrap();
        let p2 = b.param(2).unwrap();
        let u1 = b.call_virt(int_to_int, p1, []);
        let u2 = b.call_virt(int_to_int, p2, []);
        let raw_res = b.call_virt(target_prim, p_this, [u2, u1]);
        let boxed = b.call_static(int_value_of, [raw_res]);
        b.ret(Some(boxed));
        b.finish()
    };

    // Negative 7: Extra memory side-effect (`StoreField`) in an otherwise valid bridge (`#146`)!
    let fld_sym = m.sym.intern("counter");
    m.classes[svc_cid.index()].fields.push(FieldData {
        name: fld_sym,
        ty: i32_ty.clone(),
        modifiers: Modifiers::PUBLIC,
        initial_value: None,
        annotations: Vec::new(),
    });
    let neg_side_effect = {
        let sym = m.sym.intern("compute_specialized");
        let mut b = FuncBuilder::in_class(
            &mut m,
            svc_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[svc_ty.clone(), int_box_ty.clone(), int_box_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(int_box_ty.clone()),
            param_tys: vec![svc_ty.clone(), int_box_ty.clone(), int_box_ty],
        }));
        let p_this = b.param(0).unwrap();
        let p1 = b.param(1).unwrap();
        let p2 = b.param(2).unwrap();
        let u1 = b.call_virt(int_to_int, p1, []);
        let u2 = b.call_virt(int_to_int, p2, []);
        b.store_field(p_this, svc_cid, FieldId::new(0), u1);
        let raw_res = b.call_virt(target_prim, p_this, [u1, u2]);
        let boxed = b.call_static(int_value_of, [raw_res]);
        b.ret(Some(boxed));
        b.finish()
    };

    let report = verify_module(&m);
    assert!(
        report.is_ok(),
        "erasure-bridge test module must be 100% verifier-clean: {:?}",
        report.errors
    );

    let types = StaticTypeIndex::build(&m);
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, bridge_ref_ok),
        Some(VerifiedStaticErasureBridge {
            target_func: target_ref,
        })
    );
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, bridge_prim_value_of_ok),
        Some(VerifiedStaticErasureBridge {
            target_func: target_prim,
        })
    );
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, bridge_prim_initobj_ok),
        Some(VerifiedStaticErasureBridge {
            target_func: target_prim,
        })
    );
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, bridge_void_arr_ok),
        Some(VerifiedStaticErasureBridge {
            target_func: target_void,
        })
    );
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, bridge_nonnull_ref_cast_ok),
        Some(VerifiedStaticErasureBridge {
            target_func: target_ref,
        })
    );

    for bad_fid in [
        target_ref, // bodyless external
        neg_unconsumed_cast,
        neg_extra_nullcheck,
        neg_try_region,
        neg_covariant_array_forward,
        neg_swapped_args,
        neg_side_effect,
    ] {
        assert_eq!(
            verify_static_erasure_bridge(&m, &types, bad_fid),
            None,
            "expected None for non-bridge {bad_fid}"
        );
    }
}

#[test]
fn dominated_casts_antichain_nulltype_nullable_union_and_512_hop_linear_peeling() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let null_cid = push_arkts_class(&mut m, "Lstd/core/Null;", "Null");
    let str_cid = push_arkts_class(&mut m, "Lstd/core/String;", "String");
    let super_a_cid = push_arkts_class(&mut m, "Lpkg/SuperA;", "SuperA");
    m.classes[super_a_cid.index()].modifiers |= Modifiers::INTERFACE;
    let iface_a_cid = push_arkts_class(&mut m, "Lpkg/InterfaceA;", "InterfaceA");
    m.classes[iface_a_cid.index()].modifiers |= Modifiers::INTERFACE;
    m.classes[iface_a_cid.index()].interfaces.push(super_a_cid);
    let iface_b_cid = push_arkts_class(&mut m, "Lpkg/InterfaceB;", "InterfaceB");
    m.classes[iface_b_cid.index()].modifiers |= Modifiers::INTERFACE;
    let unrelated_cid = push_arkts_class(&mut m, "Lpkg/Unrelated;", "Unrelated");
    m.classes[unrelated_cid.index()].modifiers |= Modifiers::INTERFACE;

    let nullable_str_cid = push_arkts_class(
        &mut m,
        "{ULstd/core/String;Lstd/core/Null;}",
        "NullableString",
    );

    let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
    let null_ty = Ty::Static(StaticTy::Reference(null_cid));
    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let nullable_str_ty = Ty::Static(StaticTy::Reference(nullable_str_cid));

    let fn_sym = m.sym.intern("antichain_and_null_rules");
    let mut b = FuncBuilder::in_class(
        &mut m,
        obj_cid,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        &[
            obj_ty.clone(),
            null_ty.clone(),
            nullable_str_ty.clone(),
            nullable_str_ty.clone(),
            nullable_str_ty,
        ],
    );
    b.set_modifiers(Modifiers::PUBLIC | Modifiers::STATIC);
    let p_x = b.param(0).unwrap();
    let p_null = b.param(1).unwrap();
    let p_opt_str_a = b.param(2).unwrap();
    let p_opt_str_b = b.param(3).unwrap();
    let p_opt_str_c = b.param(4).unwrap();

    let next_bb = b.new_block();

    // 1. Incomparable interface antichain: `CheckCast(x, InterfaceA)` then `CheckCast(x, InterfaceB)`.
    let (iid_cast_a1, v_a1) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_x,
            target: iface_a_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(iface_a_cid)),
    );
    let (iid_cast_b1, v_b1) = b.emit_val_with_id(
        Op::CheckCast {
            val: v_a1,
            target: iface_b_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(iface_b_cid)),
    );

    // 512-hop interleaved `Mov` / `CheckCast` chain rooted at `p_x`:
    let mut chain_cur = v_b1;
    for step in 0..512 {
        chain_cur = if step % 2 == 0 {
            b.emit_val(Op::Mov { src: chain_cur }, obj_ty.clone())
        } else {
            b.check_cast(chain_cur, iface_b_cid, false)
        };
    }

    // Both `InterfaceA` (and its super-interface `SuperA`) AND `InterfaceB` must remain proven!
    let (iid_cast_a2, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: chain_cur,
            target: iface_a_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(iface_a_cid)),
    );
    let (iid_cast_super_a, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: chain_cur,
            target: super_a_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(super_a_cid)),
    );
    let (iid_cast_b2, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_x,
            target: iface_b_cid,
            non_null: false,
        },
        Ty::Static(StaticTy::Reference(iface_b_cid)),
    );

    // 2. `std.core.Null` is a non-`nullptr` heap singleton (`ets.ldnullvalue`),
    //    distinct from VM `nullptr` (`undefined`, `#146`):
    //    - First `CheckCast { target: NullType, non_null: true }` checks `p_null != nullptr` -> NOT redundant;
    //    - Second `CheckCast { target: NullType, non_null: true }` IS redundant once `p_null != nullptr` is proven!
    let (iid_null_nonnull_1, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_null,
            target: null_cid,
            non_null: true,
        },
        null_ty.clone(),
    );
    let (iid_null_nonnull_2, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_null,
            target: null_cid,
            non_null: true,
        },
        null_ty.clone(),
    );
    // `EtsNullCheck(p_x)` rules out VM `nullptr`, NOT `std.core.Null`, so a subsequent
    // `CheckCast(p_x, NullType, non_null: false)` on `p_x: Object` is NOT redundant (and DOES prove `NullType`).
    let _ = b.ets_null_check(p_x);
    let (iid_null_after_nonnull, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_x,
            target: null_cid,
            non_null: false,
        },
        null_ty,
    );

    // 3. Union `{UString, Lstd/core/Null;}` (`#146`):
    //    Because `Lstd/core/Null;` is a non-`nullptr` heap object, `p_opt_str` can hold
    //    the `std.core.Null` singleton (which passes `EtsNullCheck` and throws `ClassCastException`
    //    on `checkcast String`!), so NEITHER `checkcast String` NOR post-`EtsNullCheck`
    //    `checkcast.nonnull String` may be marked redundant!
    let (iid_opt_nullable_cast_not_redundant, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_opt_str_a,
            target: str_cid,
            non_null: false,
        },
        str_ty.clone(),
    );
    let (iid_opt_nonnull_before_nc, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_opt_str_b,
            target: str_cid,
            non_null: true,
        },
        str_ty.clone(),
    );
    let _ = b.ets_null_check(p_opt_str_c);
    let (iid_opt_nonnull_after_nc_only_not_redundant, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_opt_str_c,
            target: str_cid,
            non_null: true,
        },
        str_ty.clone(),
    );
    // Whereas `p_opt_str_a` already executed `CheckCast(String, false)` + `EtsNullCheck`, so its
    // subsequent `CheckCast(String, true)` IS redundant!
    let _ = b.ets_null_check(p_opt_str_a);
    let (iid_opt_nonnull_after_cast_and_nc_redundant, _) = b.emit_val_with_id(
        Op::CheckCast {
            val: p_opt_str_a,
            target: str_cid,
            non_null: true,
        },
        str_ty,
    );

    b.branch(next_bb);
    b.switch_to_block(next_bb);
    b.ret(Some(chain_cur));
    let fid = b.finish();

    let report = verify_module(&m);
    assert!(report.is_ok(), "got errors: {:?}", report.errors);

    let types = StaticTypeIndex::build(&m);
    let dom = DominatedStaticCasts::analyze(&m, &types, fid);

    assert!(!dom.is_redundant_check(iid_cast_a1));
    assert!(!dom.is_redundant_check(iid_cast_b1));
    assert!(dom.is_redundant_check(iid_cast_a2));
    assert!(dom.is_redundant_check(iid_cast_super_a));
    assert!(dom.is_redundant_check(iid_cast_b2));

    // `p_x` narrowed further to `NullType` after the 512-hop `InterfaceA + InterfaceB` checks;
    // `NullType`, `InterfaceA`, and `InterfaceB` are pairwise incomparable so all 3 stay in
    // the 8-slot antichain (with `InterfaceA` covariantly proving its super-interface `SuperA`)!
    for v in [p_x, chain_cur] {
        assert!(dom.proves_class_at_block_entry(&types, next_bb, v, iface_a_cid));
        assert!(dom.proves_class_at_block_entry(&types, next_bb, v, super_a_cid));
        assert!(dom.proves_class_at_block_entry(&types, next_bb, v, iface_b_cid));
        assert!(dom.proves_class_at_block_entry(&types, next_bb, v, null_cid));
        assert!(!dom.proves_class_at_block_entry(&types, next_bb, v, unrelated_cid));
    }

    assert!(!dom.is_redundant_check(iid_null_nonnull_1));
    assert!(dom.is_redundant_check(iid_null_nonnull_2));
    assert!(!dom.is_redundant_check(iid_null_after_nonnull));
    assert!(dom.proves_class_at_block_entry(&types, next_bb, p_null, null_cid));
    assert_eq!(
        dom.proven_at_block_entry(next_bb, p_null),
        Some(ProvenStaticCast {
            target: Some(null_cid),
            non_null: true,
        })
    );
    assert_eq!(
        dom.proven_at_block_entry(next_bb, p_x).map(|p| p.non_null),
        Some(true)
    );

    // `{UString, std.core.Null}` casts to `String` are NOT redundant even after `EtsNullCheck` alone:
    assert!(!dom.is_redundant_check(iid_opt_nullable_cast_not_redundant));
    assert!(!dom.is_redundant_check(iid_opt_nonnull_before_nc));
    assert!(!dom.is_redundant_check(iid_opt_nonnull_after_nc_only_not_redundant));
    assert!(dom.is_redundant_check(iid_opt_nonnull_after_cast_and_nc_redundant));
}

#[test]
fn erasure_bridge_enforces_exact_stdlib_box_unbox_names_return_unbox_and_void_to_object() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let int_cid = push_arkts_class(&mut m, "Lstd/core/Int;", "Int");
    m.classes[int_cid.index()].super_class = Some(obj_cid);
    let float_cid = push_arkts_class(&mut m, "Lstd/core/Float;", "Float");
    m.classes[float_cid.index()].super_class = Some(obj_cid);
    let worker_cid = push_arkts_class(&mut m, "Lpkg/Worker;", "Worker");
    m.classes[worker_cid.index()].super_class = Some(obj_cid);

    let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
    let int_box_ty = Ty::Static(StaticTy::Reference(int_cid));
    let float_box_ty = Ty::Static(StaticTy::Reference(float_cid));
    let i32_ty = Ty::Static(StaticTy::I32);
    let f32_ty = Ty::Static(StaticTy::F32);
    let f64_ty = Ty::Static(StaticTy::F64);
    let void_ty = Ty::Static(StaticTy::Void);
    let worker_ty = Ty::Static(StaticTy::Reference(worker_cid));

    let add_ext_method = |m: &mut Module,
                          owner: ClassId,
                          name: &str,
                          kind: FunctionKind,
                          is_static: bool,
                          param_tys: Vec<Ty>,
                          ret_ty: Ty|
     -> FuncId {
        let sym = m.sym.intern(name);
        let mods = if is_static {
            Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL
        } else {
            Modifiers::PUBLIC | Modifiers::EXTERNAL
        };
        let mut fd =
            FunctionData::with_dialect_and_modifiers(owner, sym, kind, Dialect::StaticArkTS, mods);
        fd.sig = Some(Signature {
            return_ty: Some(ret_ty),
            param_tys,
        });
        let fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(fd);
        m.classes[owner.index()].methods.push(fid);
        fid
    };

    let int_unboxed = add_ext_method(
        &mut m,
        int_cid,
        "unboxed",
        FunctionKind::Function,
        false,
        vec![int_box_ty.clone()],
        i32_ty.clone(),
    );
    let int_hash_code = add_ext_method(
        &mut m,
        int_cid,
        "hashCode",
        FunctionKind::Function,
        false,
        vec![int_box_ty.clone()],
        i32_ty.clone(),
    );
    let int_parse_bad_box = add_ext_method(
        &mut m,
        int_cid,
        "parse",
        FunctionKind::Function,
        true,
        vec![i32_ty.clone()],
        int_box_ty.clone(),
    );
    // Wrong-overload `Float.<ctor>(Float, f64)` (must NOT be accepted when boxing `f32`, `#146`!):
    let float_ctor_f64 = add_ext_method(
        &mut m,
        float_cid,
        "<ctor>",
        FunctionKind::Constructor,
        false,
        vec![float_box_ty.clone(), f64_ty],
        void_ty.clone(),
    );

    let target_takes_i32 = add_ext_method(
        &mut m,
        worker_cid,
        "consume_i32",
        FunctionKind::Function,
        false,
        vec![worker_ty.clone(), i32_ty.clone()],
        i32_ty.clone(),
    );
    let target_returns_obj = add_ext_method(
        &mut m,
        worker_cid,
        "produce_erased",
        FunctionKind::Function,
        false,
        vec![worker_ty.clone()],
        obj_ty.clone(),
    );
    let target_returns_void = add_ext_method(
        &mut m,
        worker_cid,
        "run_void",
        FunctionKind::Function,
        false,
        vec![worker_ty.clone()],
        void_ty.clone(),
    );
    let target_returns_f32 = add_ext_method(
        &mut m,
        worker_cid,
        "produce_f32",
        FunctionKind::Function,
        false,
        vec![worker_ty.clone()],
        f32_ty,
    );
    let target_takes_int_box = add_ext_method(
        &mut m,
        worker_cid,
        "other_method",
        FunctionKind::Function,
        false,
        vec![worker_ty.clone(), int_box_ty.clone()],
        int_box_ty.clone(),
    );
    let static_helper_taking_this = add_ext_method(
        &mut m,
        worker_cid,
        "static_helper",
        FunctionKind::Function,
        true,
        vec![worker_ty.clone(), i32_ty.clone()],
        i32_ty.clone(),
    );

    // Negative A: `((Int) x).hashCode()` forwarding to `consume_i32` MUST return `None`!
    let neg_hashcode_unbox = {
        let sym = m.sym.intern("consume_i32");
        let mut b = FuncBuilder::in_class(
            &mut m,
            worker_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[worker_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![worker_ty.clone(), obj_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let as_int = b.check_cast(p_x, int_cid, false);
        let hc = b.call_virt(int_hash_code, as_int, []);
        let res = b.call_virt(target_takes_i32, p_this, [hc]);
        b.ret(Some(res));
        b.finish()
    };

    // Negative B: Non-`valueOf` static factory `Int::parse(i32) -> Int` MUST return `None`!
    let neg_parse_box = {
        let sym = m.sym.intern("consume_i32");
        let mut b = FuncBuilder::in_class(
            &mut m,
            worker_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[worker_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![worker_ty.clone(), obj_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let as_int = b.check_cast(p_x, int_cid, false);
        let unb = b.call_virt(int_unboxed, as_int, []);
        let raw_res = b.call_virt(target_takes_i32, p_this, [unb]);
        let bad_boxed = b.call_static(int_parse_bad_box, [raw_res]);
        b.ret(Some(bad_boxed));
        b.finish()
    };

    // Negative C (`#146`): Ordinary `f -> g` forwarding across distinct method names
    // without `StaticCallableRole::ClosureInvoke` MUST return `None`!
    let neg_unrelated_method_name = {
        let sym = m.sym.intern("caller_f");
        let mut b = FuncBuilder::in_class(
            &mut m,
            worker_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[worker_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![worker_ty.clone(), obj_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let as_int = b.check_cast(p_x, int_cid, false);
        let res = b.call_virt(target_takes_int_box, p_this, [as_int]);
        b.ret(Some(res));
        b.finish()
    };

    // Negative D (`#146`): Identical-signature `f(x: Int): Int -> this.f(x)` MUST return `None`!
    let neg_identical_sig_forward = {
        let sym = m.sym.intern("other_method");
        let mut b = FuncBuilder::in_class(
            &mut m,
            worker_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[worker_ty.clone(), int_box_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(int_box_ty.clone()),
            param_tys: vec![worker_ty.clone(), int_box_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let res = b.call_virt(target_takes_int_box, p_this, [p_x]);
        b.ret(Some(res));
        b.finish()
    };

    // Negative E (`#146`): Forwarding to a `Modifiers::STATIC` helper taking `this` MUST return `None`!
    let neg_static_target = {
        let sym = m.sym.intern("static_helper");
        let mut b = FuncBuilder::in_class(
            &mut m,
            worker_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[worker_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![worker_ty.clone(), obj_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let as_int = b.check_cast(p_x, int_cid, false);
        let unb = b.call_virt(int_unboxed, as_int, []);
        let res = b.call_static(static_helper_taking_this, [p_this, unb]);
        b.ret(Some(res));
        b.finish()
    };

    // Negative F (`#146`): `Float.<ctor>(Float, f64)` when boxing `f32` return MUST return `None`!
    let neg_wrong_ctor_overload = {
        let sym = m.sym.intern("produce_f32");
        let mut b = FuncBuilder::in_class(
            &mut m,
            worker_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            std::slice::from_ref(&worker_ty),
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![worker_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let raw_f32 = b.call_virt(target_returns_f32, p_this, []);
        let box_obj = b.new_object(float_cid);
        let _ = b.call_static(float_ctor_f64, [box_obj, raw_f32]);
        b.ret(Some(box_obj));
        b.finish()
    };

    // Positive A: Post-call return unboxing (`Object -> CheckCast(Int) -> Int.unboxed() -> i32`)
    // plus identity `Op::StaticCast(I32 -> I32)` pure copy tolerance!
    let pos_return_unbox = {
        let sym = m.sym.intern("produce_erased");
        let mut b = FuncBuilder::in_class(
            &mut m,
            worker_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            std::slice::from_ref(&worker_ty),
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![worker_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let raw_obj = b.call_virt(target_returns_obj, p_this, []);
        let as_int = b.check_cast(raw_obj, int_cid, false);
        let unb = b.call_virt(int_unboxed, as_int, []);
        let id_copy = b.static_cast(StaticScalarTy::I32, StaticScalarTy::I32, unb);
        b.ret(Some(id_copy));
        b.finish()
    };

    // Positive B: `void` target -> `ObjectRoot` bridge (`() => T` with `T = void`) returning `EtsNullValue`!
    let pos_void_to_object = {
        let sym = m.sym.intern("run_void");
        let mut b = FuncBuilder::in_class(
            &mut m,
            worker_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            std::slice::from_ref(&worker_ty),
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![worker_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let _ = b.call_virt(target_returns_void, p_this, []);
        let null_sentinel = b.ets_null_value();
        b.ret(Some(null_sentinel));
        b.finish()
    };

    // Positive C: Pattern B `<ctor>` return boxing via `Op::CallVirt` + nullable union `{UInt, Null}` <-> `ObjectRoot`
    // + `StaticCallableRole::ClosureInvoke` cross-name bridge on the same closure carrier class!
    let null_cid = push_arkts_class(&mut m, "Lstd/core/Null;", "Null");
    let u_int_null_cid = push_arkts_class(&mut m, "{ULstd/core/Int;Lstd/core/Null;}", "UIntNull");
    let u_int_null_ty = Ty::Static(StaticTy::Reference(u_int_null_cid));
    let _ = null_cid;

    let int_ctor = add_ext_method(
        &mut m,
        int_cid,
        "<ctor>",
        FunctionKind::Constructor,
        false,
        vec![int_box_ty.clone(), i32_ty.clone()],
        void_ty.clone(),
    );
    let target_nullable_union = add_ext_method(
        &mut m,
        worker_cid,
        "echo_nullable_int",
        FunctionKind::Function,
        false,
        vec![worker_ty.clone(), u_int_null_ty.clone()],
        u_int_null_ty.clone(),
    );

    let pos_ctor_callvirt_box = {
        let sym = m.sym.intern("consume_i32");
        let mut b = FuncBuilder::in_class(
            &mut m,
            worker_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[worker_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![worker_ty.clone(), obj_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let as_int = b.check_cast(p_x, int_cid, false);
        let unb = b.call_virt(int_unboxed, as_int, []);
        let raw_res = b.call_virt(target_takes_i32, p_this, [unb]);
        let box_obj = b.new_object(int_cid);
        let _ = b.call_virt(int_ctor, box_obj, [raw_res]);
        b.ret(Some(box_obj));
        b.finish()
    };

    let pos_nullable_union_bridge = {
        let sym = m.sym.intern("echo_nullable_int");
        let mut b = FuncBuilder::in_class(
            &mut m,
            worker_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[worker_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![worker_ty.clone(), obj_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let as_u = b.check_cast(p_x, u_int_null_cid, false);
        let res = b.call_virt(target_nullable_union, p_this, [as_u]);
        b.ret(Some(res));
        b.finish()
    };

    let pos_closure_invoke_bridge = {
        let sym = m.sym.intern("invoke1");
        let mut b = FuncBuilder::in_class(
            &mut m,
            worker_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[worker_ty.clone(), int_box_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_static_role(StaticCallableRole::ClosureInvoke {
            fixed_arity: Some(1),
            has_rest: false,
        });
        b.set_sig(Some(Signature {
            return_ty: Some(int_box_ty.clone()),
            param_tys: vec![worker_ty.clone(), int_box_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_x = b.param(1).unwrap();
        let res = b.call_virt(target_takes_int_box, p_this, [p_x]);
        b.ret(Some(res));
        b.finish()
    };

    let report = verify_module(&m);
    assert!(report.is_ok(), "got errors: {:?}", report.errors);

    let types = StaticTypeIndex::build(&m);
    for neg_fid in [
        neg_hashcode_unbox,
        neg_parse_box,
        neg_unrelated_method_name,
        neg_identical_sig_forward,
        neg_static_target,
        neg_wrong_ctor_overload,
    ] {
        assert_eq!(
            verify_static_erasure_bridge(&m, &types, neg_fid),
            None,
            "expected None for {neg_fid}"
        );
    }
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, pos_return_unbox),
        Some(VerifiedStaticErasureBridge {
            target_func: target_returns_obj,
        })
    );
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, pos_void_to_object),
        Some(VerifiedStaticErasureBridge {
            target_func: target_returns_void,
        })
    );
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, pos_ctor_callvirt_box),
        Some(VerifiedStaticErasureBridge {
            target_func: target_takes_i32,
        })
    );
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, pos_nullable_union_bridge),
        Some(VerifiedStaticErasureBridge {
            target_func: target_nullable_union,
        })
    );
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, pos_closure_invoke_bridge),
        Some(VerifiedStaticErasureBridge {
            target_func: target_takes_int_box,
        })
    );
}

#[test]
fn descriptor_classifier_bottom_up_arrays_and_chained_union_subtyping() {
    // 1. Shared `classify_static_descriptor_bytes` & `parse_stdlib_nominal_role_bytes`:
    assert_eq!(
        parse_stdlib_nominal_role_bytes(b"Lstd/core/FunctionN;"),
        StaticNominalRole::FunctionalInterface {
            fixed_arity: None,
            has_rest: true,
            throwing: StaticFnThrowKind::NonThrowing,
        }
    );
    // `PrimitiveReflect` requires `is_empty_external_stub == true`.
    assert_eq!(
        classify_static_descriptor_bytes(b"I", Some(ClassId::new(0)), false, |_| None),
        StaticClassType::Nominal(StaticNominalRole::Regular)
    );
    assert_eq!(
        classify_static_descriptor_bytes(b"I", Some(ClassId::new(0)), true, |_| None),
        StaticClassType::PrimitiveReflect(Ty::Static(StaticTy::I32))
    );
    // Malformed / unresolved / self-referential / overly nested descriptors degrade to `Nominal(Regular)`:
    for bad in [
        &b"[V"[..],
        &b"[["[..],
        &b"[Lunterminated"[..],
        &b"{U[V,I}"[..],
        &b"{ULmissing/Foo;I}"[..],
    ] {
        assert_eq!(
            classify_static_descriptor_bytes(bad, Some(ClassId::new(0)), true, |_| None),
            StaticClassType::Nominal(StaticNominalRole::Regular),
            "malformed descriptor {bad:?} must degrade to Nominal(Regular)"
        );
    }
    let mut deep_unions = Vec::new();
    for _ in 0..(MAX_STATIC_DESCRIPTOR_NESTING + 2) {
        deep_unions.extend_from_slice(b"{U");
    }
    deep_unions.push(b'I');
    deep_unions.extend(std::iter::repeat_n(b'}', MAX_STATIC_DESCRIPTOR_NESTING + 2));
    assert_eq!(
        classify_static_descriptor_bytes(&deep_unions, None, false, |_| None),
        StaticClassType::Nominal(StaticNominalRole::Regular)
    );
    // Self-referential `[Lself;` must degrade cleanly to `Nominal(Regular)`.
    assert_eq!(
        classify_static_descriptor_bytes(b"[Lpkg/Self;", Some(ClassId::new(7)), false, |s| (s
            == b"Lpkg/Self;")
            .then_some(ClassId::new(7)),),
        StaticClassType::Nominal(StaticNominalRole::Regular)
    );

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");

    // 2. Scalar `Ty::Static(I32)` <: class-backed `StaticClassType::Union { members: [I32, U32] }` (`#146`)!
    let u_iu_cid = push_arkts_class(&mut m, "{UIU}", "I32OrU32");

    // 3. Unresolved `[Lmissing/A;` vs `[Lmissing/B;` (and raw unverified `FixedArray { elem: Ty::Unknown }`)
    //    must NEVER merge into a shared canonical class or pass `is_rest_array_packing_compatible` (`#146`)!
    let miss_a = push_arkts_class(&mut m, "[Lmissing/A;", "MissArrA");
    let miss_b = push_arkts_class(&mut m, "[Lmissing/B;", "MissArrB");
    let unk_arr_a = push_arkts_class(&mut m, "Lsyn/UnkArrA;", "UnkArrA");
    m.classes[unk_arr_a.index()].static_type = StaticClassType::FixedArray { elem: Ty::Unknown };
    let unk_arr_b = push_arkts_class(&mut m, "Lsyn/UnkArrB;", "UnkArrB");
    m.classes[unk_arr_b.index()].static_type = StaticClassType::FixedArray { elem: Ty::Unknown };

    // 4. Bottom-up 2D `FixedArray` canonicalization when outer 2D arrays `A, C`
    //    are registered BEFORE inner 1D arrays `B, D` (`A, C, B, D` order, `#146`)!
    let arr2d_a = push_arkts_class(&mut m, "Lsyn/Arr2dA;", "Arr2dA");
    let arr2d_c = push_arkts_class(&mut m, "Lsyn/Arr2dC;", "Arr2dC");
    let arr1d_b = push_arkts_class(&mut m, "Lsyn/Arr1dB;", "Arr1dB");
    let arr1d_d = push_arkts_class(&mut m, "Lsyn/Arr1dD;", "Arr1dD");
    m.classes[arr1d_b.index()].static_type = StaticClassType::FixedArray {
        elem: Ty::Static(StaticTy::I32),
    };
    m.classes[arr1d_d.index()].static_type = StaticClassType::FixedArray {
        elem: Ty::Static(StaticTy::I32),
    };
    m.classes[arr2d_a.index()].static_type = StaticClassType::FixedArray {
        elem: Ty::Static(StaticTy::Reference(arr1d_b)),
    };
    m.classes[arr2d_c.index()].static_type = StaticClassType::FixedArray {
        elem: Ty::Static(StaticTy::Reference(arr1d_d)),
    };

    // 5. 2,048-deep chained union `U_0 = A_0 | A_1; U_i = U_{i-1} | A_{i+1}`
    //    + 1,024-arm opposite-order union equivalence (`#146`)!
    let num_arms = 2049usize;
    let mut arm_cids = Vec::with_capacity(num_arms);
    for idx in 0..num_arms {
        let cid = push_arkts_class(&mut m, &format!("Lpkg/Arm{idx};"), "Arm");
        m.classes[cid.index()].super_class = Some(obj_cid);
        arm_cids.push(cid);
    }

    let mut prev_u = push_arkts_class(&mut m, "Lsyn/ChainU0;", "ChainU0");
    m.classes[prev_u.index()].static_type = StaticClassType::Union {
        members: Box::new([
            Ty::Static(StaticTy::Reference(arm_cids[0])),
            Ty::Static(StaticTy::Reference(arm_cids[1])),
        ]),
    };
    for step in 1..2048usize {
        let next_u = push_arkts_class(&mut m, &format!("Lsyn/ChainU{step};"), "ChainU");
        m.classes[next_u.index()].static_type = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(prev_u)),
                Ty::Static(StaticTy::Reference(arm_cids[step + 1])),
            ]),
        };
        prev_u = next_u;
    }
    let chain_head = prev_u;

    let flat_1024_fwd = push_arkts_class(&mut m, "Lsyn/Flat1024Fwd;", "Flat1024Fwd");
    m.classes[flat_1024_fwd.index()].static_type = StaticClassType::Union {
        members: arm_cids[..1024]
            .iter()
            .map(|&c| Ty::Static(StaticTy::Reference(c)))
            .collect(),
    };
    let flat_1024_rev = push_arkts_class(&mut m, "Lsyn/Flat1024Rev;", "Flat1024Rev");
    m.classes[flat_1024_rev.index()].static_type = StaticClassType::Union {
        members: arm_cids[..1024]
            .iter()
            .rev()
            .map(|&c| Ty::Static(StaticTy::Reference(c)))
            .collect(),
    };
    let flat_all_rev = push_arkts_class(&mut m, "Lsyn/FlatAllRev;", "FlatAllRev");
    m.classes[flat_all_rev.index()].static_type = StaticClassType::Union {
        members: arm_cids
            .iter()
            .rev()
            .map(|&c| Ty::Static(StaticTy::Reference(c)))
            .collect(),
    };

    let types = StaticTypeIndex::build(&m);

    // Scalar vs class-backed union checks (`#146`):
    assert!(types.is_ty_subtype(
        &Ty::Static(StaticTy::I32),
        &Ty::Static(StaticTy::Reference(u_iu_cid)),
        ArrayVariance::Invariant,
    ));
    assert!(!types.is_ty_subtype(
        &Ty::Static(StaticTy::I64),
        &Ty::Static(StaticTy::Reference(u_iu_cid)),
        ArrayVariance::Invariant,
    ));

    // Malformed / unresolved fixed-array isolation checks (`#146`):
    assert_eq!(
        types.class_type(miss_a),
        Some(&StaticClassType::Nominal(StaticNominalRole::Regular))
    );
    assert!(!types.is_class_subtype(miss_a, miss_b, ArrayVariance::Invariant));
    assert!(!types.is_class_subtype(unk_arr_a, unk_arr_b, ArrayVariance::Invariant));
    assert!(!types.is_rest_array_packing_compatible(
        unk_arr_a,
        &[],
        &Ty::Static(StaticTy::Reference(unk_arr_a)),
    ));

    // Bottom-up 2D `FixedArray` equivalence (`A == C` and `B == D`, `#146`):
    assert!(types.is_class_subtype(arr1d_b, arr1d_d, ArrayVariance::Invariant));
    assert!(types.is_class_subtype(arr2d_a, arr2d_c, ArrayVariance::Invariant));
    assert!(types.is_class_subtype(arr2d_c, arr2d_a, ArrayVariance::Invariant));
    assert!(types.is_rest_array_packing_compatible(
        arr2d_a,
        &[StaticElemTy::Ref],
        &Ty::Static(StaticTy::Reference(arr2d_c)),
    ));

    // Direct `union_members(chain_head)` keeps `O(1)` 2-arm representation, while
    // `collect_union_arms(chain_head)` yields all 2,049 unique arms and subtyping is `O(N)` (`#146`)!
    assert_eq!(types.union_members(chain_head).map(<[Ty]>::len), Some(2));
    assert_eq!(
        types.collect_union_arms(chain_head).map(|v| v.len()),
        Some(num_arms)
    );
    assert!(types.is_class_subtype(flat_1024_fwd, flat_1024_rev, ArrayVariance::Invariant));
    assert!(types.is_class_subtype(flat_1024_rev, flat_1024_fwd, ArrayVariance::Invariant));
    assert!(!types.is_class_subtype(chain_head, flat_1024_rev, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(flat_1024_rev, chain_head, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(chain_head, flat_all_rev, ArrayVariance::Invariant));
    assert!(types.is_class_subtype(flat_all_rev, chain_head, ArrayVariance::Invariant));
}

#[test]
fn dominated_casts_64_pairwise_incomparable_interfaces_stay_bounded_and_sound() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let mut ifaces = Vec::with_capacity(64);
    for idx in 0..64usize {
        let cid = push_arkts_class(&mut m, &format!("Lpkg/Iface{idx};"), "Iface");
        m.classes[cid.index()].modifiers |= Modifiers::INTERFACE;
        ifaces.push(cid);
    }

    let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
    let fn_sym = m.sym.intern("many_ifaces");
    let mut b = FuncBuilder::in_class(
        &mut m,
        obj_cid,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        FrameAbi::for_static_arkts(true),
        std::slice::from_ref(&obj_ty),
    );
    b.set_modifiers(Modifiers::PUBLIC | Modifiers::STATIC);
    let p0 = b.param(0).unwrap();
    let tail_bb = b.new_block();

    for &ic in &ifaces {
        let _ = b.check_cast(p0, ic, false);
    }
    // Re-casting the 8 most recent incomparable interfaces (`56..64`) MUST all be proven redundant!
    let mut recent_rechecks = Vec::with_capacity(8);
    for &ic in &ifaces[56..64] {
        let (iid, _) = b.emit_val_with_id(
            Op::CheckCast {
                val: p0,
                target: ic,
                non_null: false,
            },
            Ty::Static(StaticTy::Reference(ic)),
        );
        recent_rechecks.push(iid);
    }
    b.branch(tail_bb);
    b.switch_to_block(tail_bb);
    b.ret(Some(p0));
    let fid = b.finish();

    assert!(verify_module(&m).is_ok());
    let types = StaticTypeIndex::build(&m);
    let dom = DominatedStaticCasts::analyze(&m, &types, fid);

    for iid in recent_rechecks {
        assert!(dom.is_redundant_check(iid));
    }
    for &ic in &ifaces[56..64] {
        assert!(dom.proves_class_at_block_entry(&types, tail_bb, p0, ic));
    }
}

#[test]
fn self_cyclic_union_and_64_level_diamond_union_dag_against_scalars_and_any() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let _obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");

    // 1. Malformed self-cyclic union `U = Union([Reference(U)])` (and 2-node mutual
    //    union cycle `U1 <-> U2`) queried against `Ty::Any`, `Ty::Static(I32)`,
    //    `Ty::Static(F64)`, and `Ty::Union` must terminate in `O(1)` without hanging!
    let self_u = push_arkts_class(&mut m, "Lsyn/SelfCyclicUnion;", "SelfCyclicUnion");
    m.classes[self_u.index()].static_type = StaticClassType::Union {
        members: Box::new([Ty::Static(StaticTy::Reference(self_u))]),
    };
    let cyc_u1 = push_arkts_class(&mut m, "Lsyn/MutCyclicU1;", "MutCyclicU1");
    let cyc_u2 = push_arkts_class(&mut m, "Lsyn/MutCyclicU2;", "MutCyclicU2");
    m.classes[cyc_u1.index()].static_type = StaticClassType::Union {
        members: Box::new([Ty::Static(StaticTy::Reference(cyc_u2))]),
    };
    m.classes[cyc_u2.index()].static_type = StaticClassType::Union {
        members: Box::new([Ty::Static(StaticTy::Reference(cyc_u1))]),
    };

    // 2. Acyclic 64-level diamond union DAG (`2^64` paths!) rooted at `I32`:
    //    `L_{0,a} = Union([I32])`, `L_{0,b} = Union([I32])`,
    //    `L_{k,a} = Union([L_{k-1,a}, L_{k-1,b}])`, `L_{k,b} = Union([L_{k-1,b}, L_{k-1,a}])`.
    let mut prev_a = push_arkts_class(&mut m, "Lsyn/Dia0A;", "Dia0A");
    let mut prev_b = push_arkts_class(&mut m, "Lsyn/Dia0B;", "Dia0B");
    m.classes[prev_a.index()].static_type = StaticClassType::Union {
        members: Box::new([Ty::Static(StaticTy::I32)]),
    };
    m.classes[prev_b.index()].static_type = StaticClassType::Union {
        members: Box::new([Ty::Static(StaticTy::I32)]),
    };
    for level in 1..=64usize {
        let next_a = push_arkts_class(&mut m, &format!("Lsyn/Dia{level}A;"), "DiaA");
        let next_b = push_arkts_class(&mut m, &format!("Lsyn/Dia{level}B;"), "DiaB");
        m.classes[next_a.index()].static_type = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(prev_a)),
                Ty::Static(StaticTy::Reference(prev_b)),
            ]),
        };
        m.classes[next_b.index()].static_type = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(prev_b)),
                Ty::Static(StaticTy::Reference(prev_a)),
            ]),
        };
        prev_a = next_a;
        prev_b = next_b;
    }
    let diamond_i32_top = prev_a;

    // Mixed 64-level diamond union DAG whose leaves include both `I32` and `F64`:
    let mut mix_a = push_arkts_class(&mut m, "Lsyn/Mix0A;", "Mix0A");
    let mut mix_b = push_arkts_class(&mut m, "Lsyn/Mix0B;", "Mix0B");
    m.classes[mix_a.index()].static_type = StaticClassType::Union {
        members: Box::new([Ty::Static(StaticTy::I32)]),
    };
    m.classes[mix_b.index()].static_type = StaticClassType::Union {
        members: Box::new([Ty::Static(StaticTy::F64)]),
    };
    for level in 1..=64usize {
        let next_a = push_arkts_class(&mut m, &format!("Lsyn/Mix{level}A;"), "MixA");
        let next_b = push_arkts_class(&mut m, &format!("Lsyn/Mix{level}B;"), "MixB");
        m.classes[next_a.index()].static_type = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(mix_a)),
                Ty::Static(StaticTy::Reference(mix_b)),
            ]),
        };
        m.classes[next_b.index()].static_type = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(mix_b)),
                Ty::Static(StaticTy::Reference(mix_a)),
            ]),
        };
        mix_a = next_a;
        mix_b = next_b;
    }
    let diamond_mix_top = mix_a;

    let types = StaticTypeIndex::build(&m);
    let self_u_ty = Ty::Static(StaticTy::Reference(self_u));
    let cyc_u1_ty = Ty::Static(StaticTy::Reference(cyc_u1));
    let dia_i32_ty = Ty::Static(StaticTy::Reference(diamond_i32_top));
    let dia_mix_ty = Ty::Static(StaticTy::Reference(diamond_mix_top));
    let i32_ty = Ty::Static(StaticTy::I32);
    let f64_ty = Ty::Static(StaticTy::F64);
    let inline_i32_f64 = Ty::union([i32_ty.clone(), f64_ty.clone()]);

    // Self-cyclic and mutually cyclic malformed unions terminate immediately:
    for bad_u in [&self_u_ty, &cyc_u1_ty] {
        assert!(types.is_ty_subtype(bad_u, &Ty::Any, ArrayVariance::Invariant));
        assert!(!types.is_ty_subtype(bad_u, &i32_ty, ArrayVariance::Invariant));
        assert!(!types.is_ty_subtype(bad_u, &f64_ty, ArrayVariance::Covariant));
        assert!(!types.is_ty_subtype(&i32_ty, bad_u, ArrayVariance::Invariant));
        assert!(!types.is_ty_subtype(&f64_ty, bad_u, ArrayVariance::Covariant));
        assert!(!types.is_ty_subtype(bad_u, &inline_i32_f64, ArrayVariance::Invariant));
    }

    // 64-level diamond union DAGs (`2^64` paths) memoize `MemoNode` pairs in `O(64)` steps:
    assert!(types.is_ty_subtype(&dia_i32_ty, &Ty::Any, ArrayVariance::Invariant));
    assert!(types.is_ty_subtype(&dia_i32_ty, &i32_ty, ArrayVariance::Invariant));
    assert!(!types.is_ty_subtype(&dia_i32_ty, &f64_ty, ArrayVariance::Invariant));
    assert!(types.is_ty_subtype(&i32_ty, &dia_i32_ty, ArrayVariance::Invariant));
    assert!(!types.is_ty_subtype(&f64_ty, &dia_i32_ty, ArrayVariance::Invariant));

    assert!(types.is_ty_subtype(&dia_mix_ty, &Ty::Any, ArrayVariance::Covariant));
    assert!(!types.is_ty_subtype(&dia_mix_ty, &i32_ty, ArrayVariance::Covariant));
    assert!(!types.is_ty_subtype(&dia_mix_ty, &f64_ty, ArrayVariance::Covariant));
    assert!(types.is_ty_subtype(&dia_mix_ty, &inline_i32_f64, ArrayVariance::Covariant));
    assert!(types.is_ty_subtype(&i32_ty, &dia_mix_ty, ArrayVariance::Covariant));
    assert!(types.is_ty_subtype(&f64_ty, &dia_mix_ty, ArrayVariance::Covariant));
}

#[test]
fn collective_1024_nominal_and_covariant_array_opposite_order_union_subtyping() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let str_cid = push_arkts_class(&mut m, "Lstd/core/String;", "String");
    m.classes[str_cid.index()].super_class = Some(obj_cid);
    let unrelated_cid = push_arkts_class(&mut m, "Lpkg/Unrelated;", "Unrelated");
    m.classes[unrelated_cid.index()].super_class = Some(obj_cid);
    let unrelated_arr_cid = push_arkts_class(&mut m, "[Lpkg/Unrelated;", "[Unrelated");

    let n = 1024usize;
    let mut parents = Vec::with_capacity(n);
    let mut children = Vec::with_capacity(n);
    let mut parent_arrays = Vec::with_capacity(n);
    let mut child_arrays = Vec::with_capacity(n);

    for i in 0..n {
        let p = push_arkts_class(&mut m, &format!("Lpkg/Parent{i};"), "Parent");
        m.classes[p.index()].super_class = Some(obj_cid);
        let c = push_arkts_class(&mut m, &format!("Lpkg/Child{i};"), "Child");
        m.classes[c.index()].super_class = Some(p);
        let pa = push_arkts_class(&mut m, &format!("[Lpkg/Parent{i};"), "[Parent");
        let ca = push_arkts_class(&mut m, &format!("[Lpkg/Child{i};"), "[Child");
        parents.push(p);
        children.push(c);
        parent_arrays.push(pa);
        child_arrays.push(ca);
    }

    let u_children_fwd = push_arkts_class(&mut m, "Lsyn/UChildrenFwd;", "UChildrenFwd");
    m.classes[u_children_fwd.index()].static_type = StaticClassType::Union {
        members: children
            .iter()
            .map(|&c| Ty::Static(StaticTy::Reference(c)))
            .collect(),
    };
    let u_parents_rev = push_arkts_class(&mut m, "Lsyn/UParentsRev;", "UParentsRev");
    m.classes[u_parents_rev.index()].static_type = StaticClassType::Union {
        members: parents
            .iter()
            .rev()
            .map(|&p| Ty::Static(StaticTy::Reference(p)))
            .collect(),
    };
    let mut bad_children_members: Vec<Ty> = children
        .iter()
        .map(|&c| Ty::Static(StaticTy::Reference(c)))
        .collect();
    bad_children_members[n - 1] = Ty::Static(StaticTy::Reference(unrelated_cid));
    let u_children_bad = push_arkts_class(&mut m, "Lsyn/UChildrenBad;", "UChildrenBad");
    m.classes[u_children_bad.index()].static_type = StaticClassType::Union {
        members: bad_children_members.into_boxed_slice(),
    };

    let u_child_arrs_fwd = push_arkts_class(&mut m, "Lsyn/UChildArrsFwd;", "UChildArrsFwd");
    m.classes[u_child_arrs_fwd.index()].static_type = StaticClassType::Union {
        members: child_arrays
            .iter()
            .map(|&c| Ty::Static(StaticTy::Reference(c)))
            .collect(),
    };
    let u_parent_arrs_rev = push_arkts_class(&mut m, "Lsyn/UParentArrsRev;", "UParentArrsRev");
    m.classes[u_parent_arrs_rev.index()].static_type = StaticClassType::Union {
        members: parent_arrays
            .iter()
            .rev()
            .map(|&p| Ty::Static(StaticTy::Reference(p)))
            .collect(),
    };
    let mut bad_child_arr_members: Vec<Ty> = child_arrays
        .iter()
        .map(|&c| Ty::Static(StaticTy::Reference(c)))
        .collect();
    bad_child_arr_members[n - 1] = Ty::Static(StaticTy::Reference(unrelated_arr_cid));
    let u_child_arrs_bad = push_arkts_class(&mut m, "Lsyn/UChildArrsBad;", "UChildArrsBad");
    m.classes[u_child_arrs_bad.index()].static_type = StaticClassType::Union {
        members: bad_child_arr_members.into_boxed_slice(),
    };

    // Also test top-array (`[A` vs `[Lstd/core/Object;`) vs primitive/any/2D fixed-array boundary rules
    // inside `>= 8`-arm right-hand unions so `RightUnionCone` exercises `min_any_array_dim` and `min_obj_root_array_dim`:
    let arr_i = push_arkts_class(&mut m, "[I", "[I");
    let arr_2d_i = push_arkts_class(&mut m, "[[I", "[[I");
    let arr_d = push_arkts_class(&mut m, "[D", "[D");
    let arr_any = push_arkts_class(&mut m, "[A", "[A");
    let arr_2d_any = push_arkts_class(&mut m, "[[A", "[[A");
    let arr_obj = push_arkts_class(&mut m, "[Lstd/core/Object;", "[Object");
    let arr_str = push_arkts_class(&mut m, "[Lstd/core/String;", "[String");

    let mut u_with_any_arr_arms: Vec<Ty> = parent_arrays[..8]
        .iter()
        .map(|&p| Ty::Static(StaticTy::Reference(p)))
        .collect();
    u_with_any_arr_arms.push(Ty::Static(StaticTy::Reference(arr_any)));
    u_with_any_arr_arms.push(Ty::Static(StaticTy::Reference(arr_d)));
    let u_with_any_arr = push_arkts_class(&mut m, "Lsyn/UWithAnyArr;", "UWithAnyArr");
    m.classes[u_with_any_arr.index()].static_type = StaticClassType::Union {
        members: u_with_any_arr_arms.into_boxed_slice(),
    };

    let mut u_with_obj_arr_arms: Vec<Ty> = parent_arrays[..8]
        .iter()
        .map(|&p| Ty::Static(StaticTy::Reference(p)))
        .collect();
    u_with_obj_arr_arms.push(Ty::Static(StaticTy::Reference(arr_obj)));
    u_with_obj_arr_arms.push(Ty::Static(StaticTy::Reference(arr_d)));
    let u_with_obj_arr = push_arkts_class(&mut m, "Lsyn/UWithObjArr;", "UWithObjArr");
    m.classes[u_with_obj_arr.index()].static_type = StaticClassType::Union {
        members: u_with_obj_arr_arms.into_boxed_slice(),
    };

    assert!(verify_module(&m).is_ok());
    let types = StaticTypeIndex::build(&m);

    // 1,024 opposite-order `Child_i <: Parent_i` nominal union coverage:
    assert!(types.is_class_subtype(u_children_fwd, u_parents_rev, ArrayVariance::Invariant));
    assert!(types.is_class_subtype(u_children_fwd, u_parents_rev, ArrayVariance::Covariant));
    assert!(!types.is_class_subtype(u_parents_rev, u_children_fwd, ArrayVariance::Covariant));
    assert!(!types.is_class_subtype(u_children_bad, u_parents_rev, ArrayVariance::Covariant));

    // 1,024 opposite-order `Child_i[] <: Parent_i[]` array union coverage:
    assert!(types.is_class_subtype(
        u_child_arrs_fwd,
        u_parent_arrs_rev,
        ArrayVariance::Covariant
    ));
    assert!(!types.is_class_subtype(
        u_child_arrs_fwd,
        u_parent_arrs_rev,
        ArrayVariance::Invariant,
    ));
    assert!(types.is_class_subtype(
        u_parent_arrs_rev,
        u_parent_arrs_rev,
        ArrayVariance::Invariant,
    ));
    assert!(!types.is_class_subtype(
        u_parent_arrs_rev,
        u_child_arrs_fwd,
        ArrayVariance::Covariant
    ));
    assert!(!types.is_class_subtype(
        u_child_arrs_bad,
        u_parent_arrs_rev,
        ArrayVariance::Covariant
    ));

    // `[I` is NEVER `<: [A` or `<: [Object`, whereas `[[I <: [A` and `[[I <: [Object` ARE true;
    // `[A <: [A` and `[[A <: [Object` ARE true, while `[A <: [Object` is FALSE!
    assert!(!types.is_class_subtype(arr_i, u_with_any_arr, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(arr_d, u_with_any_arr, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(arr_2d_i, u_with_any_arr, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(arr_str, u_with_any_arr, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(arr_any, u_with_any_arr, ArrayVariance::Covariant));

    assert!(!types.is_class_subtype(arr_i, u_with_obj_arr, ArrayVariance::Covariant));
    assert!(!types.is_class_subtype(arr_any, u_with_obj_arr, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(arr_2d_any, u_with_obj_arr, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(arr_2d_i, u_with_obj_arr, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(arr_str, u_with_obj_arr, ArrayVariance::Covariant));
}

#[test]
fn unified_descriptor_grammar_validator_and_component_spans_regressions() {
    // Non-composite descriptors return `None` from `collect_static_descriptor_component_spans`.
    for non_comp in [&b""[..], &b"I"[..], &b"V"[..], &b"Lpkg/Foo;"[..]] {
        assert_eq!(collect_static_descriptor_component_spans(non_comp), None);
    }

    // Valid component span extraction (deduplicated encounter order, zero intermediate
    // nested `{U...}` wrapper spans inside outer unions, direct `[`-element unions preserved):
    let composite = b"{ULpkg/A;[{U{UI}Lpkg/B;Lpkg/A;}[U}";
    let spans = collect_static_descriptor_component_spans(composite)
        .expect("valid nested composite descriptor");
    let span_strs: Vec<&str> = spans
        .iter()
        .map(|&(s, e)| std::str::from_utf8(&composite[s..e]).unwrap())
        .collect();
    assert_eq!(
        span_strs,
        vec![
            "Lpkg/A;",
            "[{U{UI}Lpkg/B;Lpkg/A;}",
            "{U{UI}Lpkg/B;Lpkg/A;}",
            "Lpkg/B;",
            "[U",
        ]
    );

    // 1. Empty / malformed nested unions & tokens (`{UI{U,}}`, `[{U[V}`, `{U[{U{UI}}],D}`, etc.):
    let mut brackets_256_plus_union = vec![b'['; MAX_STATIC_DESCRIPTOR_NESTING];
    brackets_256_plus_union.extend_from_slice(b"{UI}");

    for malformed in [
        &b"{U}"[..],
        &b"{U,}"[..],
        &b"L{U};"[..],
        &b"{UI{U,}}"[..],
        &b"{U{U}I}"[..],
        &b"{U,I}"[..],
        &b"{UI,}"[..],
        &b"{UI,,D}"[..],
        &b"[{U[V}"[..],
        &b"[{UI{U,}}"[..],
        &b"{U[{U{UI}}],D}"[..],
        brackets_256_plus_union.as_slice(),
    ] {
        assert_eq!(
            collect_static_descriptor_component_spans(malformed),
            None,
            "malformed descriptor {:?} must return None",
            String::from_utf8_lossy(malformed)
        );
        assert_eq!(
            classify_static_descriptor_bytes(malformed, None, false, |_| Some(ClassId::new(0))),
            StaticClassType::Nominal(StaticNominalRole::Regular),
            "malformed descriptor {:?} must classify as Nominal(Regular) even when resolve_class succeeds",
            String::from_utf8_lossy(malformed)
        );
    }

    // 2. `[{U[V}` MUST degrade to `Nominal(Regular)` in `StaticTypeIndex::build` even when
    //    `{U[V}` (or `[Lmissing/Foo;`) is pre-registered in `Module::classes` (in either order!).
    let mut m_pre = Module::with_dialect(Dialect::StaticArkTS);
    let arr_before_bad = push_arkts_class(&mut m_pre, "[{U[V}", "ArrBeforeBadUnion");
    let bad_u_cid = push_arkts_class(&mut m_pre, "{U[V}", "BadUnion");
    let arr_after_bad = push_arkts_class(&mut m_pre, "[[{U[V}", "Arr2dAfterBadUnion");
    let arr2d_before_missing =
        push_arkts_class(&mut m_pre, "[[Lmissing/Ghost;", "Arr2dBeforeMissing");
    let arr1d_missing = push_arkts_class(&mut m_pre, "[Lmissing/Ghost;", "Arr1dMissing");
    let pre_types = StaticTypeIndex::build(&m_pre);
    for cid in [
        arr_before_bad,
        bad_u_cid,
        arr_after_bad,
        arr2d_before_missing,
        arr1d_missing,
    ] {
        assert_eq!(
            pre_types.class_type(cid),
            Some(&StaticClassType::Nominal(StaticNominalRole::Regular)),
            "class {cid} referencing invalid/degraded composite stub must degrade to Nominal(Regular)"
        );
    }

    // 3. Exact cumulative depth boundary (`256` accepted vs `257` rejected):
    //    - `255` leading `[` + `{UI}` -> depth `255 + 1 = 256` (valid!) vs `256` leading `[` + `{UI}` -> `257` (rejected above).
    let mut brackets_255_plus_union = vec![b'['; MAX_STATIC_DESCRIPTOR_NESTING - 1];
    brackets_255_plus_union.extend_from_slice(b"{UI}");
    assert!(collect_static_descriptor_component_spans(&brackets_255_plus_union).is_some());

    //    - Union array member containing nested unions `{U[{U{UI}},D}` (internal depth = 4:
    //      outer `{U` [1] + `[` [2] + `{U` [3] + `{UI}` [4]):
    //      wrapped in `252` outer `{U`s -> cumulative depth `252 + 4 = 256` (accepted!),
    //      wrapped in `253` outer `{U`s -> cumulative depth `253 + 4 = 257` (rejected!).
    let build_wrapped_union_array = |outer_wrappers: usize| -> Vec<u8> {
        let mut buf = Vec::with_capacity(outer_wrappers * 3 + 32);
        for _ in 0..outer_wrappers {
            buf.extend_from_slice(b"{U");
        }
        buf.extend_from_slice(b"{U[{U{UI}},D}");
        buf.extend(std::iter::repeat_n(b'}', outer_wrappers));
        buf
    };
    let valid_depth_256 = build_wrapped_union_array(MAX_STATIC_DESCRIPTOR_NESTING - 4);
    let invalid_depth_257 = build_wrapped_union_array(MAX_STATIC_DESCRIPTOR_NESTING - 3);

    assert!(
        collect_static_descriptor_component_spans(&valid_depth_256).is_some(),
        "exact cumulative depth 256 must pass collect_static_descriptor_component_spans"
    );
    assert_eq!(
        classify_static_descriptor_bytes(&valid_depth_256, None, false, |s| {
            (s == b"[{U{UI}}").then_some(ClassId::new(1))
        }),
        StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(ClassId::new(1))),
                Ty::Static(StaticTy::F64),
            ]),
        }
    );

    assert_eq!(
        collect_static_descriptor_component_spans(&invalid_depth_257),
        None,
        "cumulative depth 257 must be rejected by collect_static_descriptor_component_spans"
    );
    assert_eq!(
        classify_static_descriptor_bytes(&invalid_depth_257, None, false, |_| Some(ClassId::new(
            1
        ))),
        StaticClassType::Nominal(StaticNominalRole::Regular),
        "cumulative depth 257 must be rejected by classify_static_descriptor_bytes"
    );
}

#[test]
fn erasure_bridge_rejects_ctor_widening_standalone_overloads_incomplete_sigs_and_accepts_generic_bridges_03()
 {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let str_cid = push_arkts_class(&mut m, "Lstd/core/String;", "String");
    m.classes[str_cid.index()].super_class = Some(obj_cid);
    let int_cid = push_arkts_class(&mut m, "Lstd/core/Int;", "Int");
    m.classes[int_cid.index()].super_class = Some(obj_cid);
    let animal_cid = push_arkts_class(&mut m, "Lpkg/Animal;", "Animal");
    m.classes[animal_cid.index()].super_class = Some(obj_cid);
    let dog_cid = push_arkts_class(&mut m, "Lpkg/Dog;", "Dog");
    m.classes[dog_cid.index()].super_class = Some(animal_cid);

    let standalone_no_super = push_arkts_class(&mut m, "Lpkg/StandaloneNoSuper;", "StandaloneA");
    let standalone_obj_super = push_arkts_class(&mut m, "Lpkg/StandaloneObjSuper;", "StandaloneB");
    m.classes[standalone_obj_super.index()].super_class = Some(obj_cid);

    let comparable_cid = push_arkts_class(&mut m, "Lpkg/Comparable;", "Comparable");
    m.classes[comparable_cid.index()].modifiers |= Modifiers::INTERFACE | Modifiers::EXTERNAL;
    m.classes[comparable_cid.index()].super_class = Some(obj_cid);

    let v_cid = push_arkts_class(&mut m, "Lpkg/V;", "V");
    m.classes[v_cid.index()].super_class = Some(obj_cid);
    m.classes[v_cid.index()].interfaces.push(comparable_cid);

    let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let int_box_ty = Ty::Static(StaticTy::Reference(int_cid));
    let animal_ty = Ty::Static(StaticTy::Reference(animal_cid));
    let dog_ty = Ty::Static(StaticTy::Reference(dog_cid));
    let sa_ty = Ty::Static(StaticTy::Reference(standalone_no_super));
    let sb_ty = Ty::Static(StaticTy::Reference(standalone_obj_super));
    let v_ty = Ty::Static(StaticTy::Reference(v_cid));
    let i32_ty = Ty::Static(StaticTy::I32);
    let void_ty = Ty::Static(StaticTy::Void);

    // 1. `<ctor>(this, String) -> <ctor>(this, Object)` MUST be rejected!
    let ctor_target = {
        let sym = m.sym.intern("<ctor>");
        let mut fd = FunctionData::with_dialect_and_modifiers(
            v_cid,
            sym,
            FunctionKind::Constructor,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::EXTERNAL,
        );
        fd.sig = Some(Signature {
            return_ty: Some(void_ty.clone()),
            param_tys: vec![v_ty.clone(), obj_ty.clone()],
        });
        let fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(fd);
        m.classes[v_cid.index()].methods.push(fid);
        fid
    };
    let neg_ctor_delegation = {
        let sym = m.sym.intern("<ctor>");
        let mut b = FuncBuilder::in_class(
            &mut m,
            v_cid,
            sym,
            FunctionKind::Constructor,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[v_ty.clone(), str_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(void_ty.clone()),
            param_tys: vec![v_ty.clone(), str_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_s = b.param(1).unwrap();
        let _ = b.call_static(ctor_target, [p_this, p_s]);
        b.ret(None);
        b.finish()
    };

    // 2. `f(String): Object -> this.f(Object): Object` (narrow-to-wide parameter forwarding) MUST be rejected!
    let target_takes_obj = {
        let sym = m.sym.intern("widen_f");
        let mut fd = FunctionData::with_dialect_and_modifiers(
            v_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::EXTERNAL,
        );
        fd.sig = Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![v_ty.clone(), obj_ty.clone()],
        });
        let fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(fd);
        m.classes[v_cid.index()].methods.push(fid);
        fid
    };
    let neg_param_widening = {
        let sym = m.sym.intern("widen_f");
        let mut b = FuncBuilder::in_class(
            &mut m,
            v_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[v_ty.clone(), str_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![v_ty.clone(), str_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let p_s = b.param(1).unwrap();
        let res = b.call_virt(target_takes_obj, p_this, [p_s]);
        b.ret(Some(res));
        b.finish()
    };

    // 3. Standalone `class C` (no supertype/interface, not `SYNTHETIC`) `f(Animal) -> f(Dog)` MUST be rejected
    //    (both when `super_class == None` and when `super_class == Some(Object)`):
    let make_standalone_overload =
        |m: &mut Module, owner: ClassId, owner_ty: &Ty, in_ty: &Ty| -> FuncId {
            let sym = m.sym.intern("feed");
            let mut t_fd = FunctionData::with_dialect_and_modifiers(
                owner,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                Modifiers::PUBLIC | Modifiers::EXTERNAL,
            );
            t_fd.sig = Some(Signature {
                return_ty: Some(void_ty.clone()),
                param_tys: vec![owner_ty.clone(), dog_ty.clone()],
            });
            let target_fid = FuncId::new(m.functions.len() as u32);
            m.functions.push(t_fd);
            m.classes[owner.index()].methods.push(target_fid);

            let mut b = FuncBuilder::in_class(
                m,
                owner,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[owner_ty.clone(), in_ty.clone()],
            );
            b.set_modifiers(Modifiers::PUBLIC); // NOT `SYNTHETIC`
            b.set_sig(Some(Signature {
                return_ty: Some(void_ty.clone()),
                param_tys: vec![owner_ty.clone(), in_ty.clone()],
            }));
            let p_this = b.param(0).unwrap();
            let p_a = b.param(1).unwrap();
            let as_dog = b.check_cast(p_a, dog_cid, false);
            let _ = b.call_virt(target_fid, p_this, [as_dog]);
            b.ret(None);
            b.finish()
        };
    let neg_standalone_no_super =
        make_standalone_overload(&mut m, standalone_no_super, &sa_ty, &animal_ty);
    let neg_standalone_obj_super =
        make_standalone_overload(&mut m, standalone_obj_super, &sb_ty, &animal_ty);
    let neg_standalone_obj_erased =
        make_standalone_overload(&mut m, standalone_obj_super, &sb_ty, &obj_ty);

    // 4. `<ctor>` boxing helper with `sig.return_ty: None` MUST be rejected!
    let bad_int_ctor_no_ret = {
        let sym = m.sym.intern("<ctor>");
        let mut fd = FunctionData::with_dialect_and_modifiers(
            int_cid,
            sym,
            FunctionKind::Constructor,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::EXTERNAL,
        );
        fd.sig = Some(Signature {
            return_ty: None,
            param_tys: vec![int_box_ty, i32_ty.clone()],
        });
        let fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(fd);
        m.classes[int_cid.index()].methods.push(fid);
        fid
    };
    let target_ret_i32 = {
        let sym = m.sym.intern("calc");
        let mut fd = FunctionData::with_dialect_and_modifiers(
            v_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::EXTERNAL,
        );
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![v_ty.clone()],
        });
        let fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(fd);
        m.classes[v_cid.index()].methods.push(fid);
        fid
    };
    let neg_ctor_helper_missing_ret = {
        let sym = m.sym.intern("calc");
        let mut b = FuncBuilder::in_class(
            &mut m,
            v_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            std::slice::from_ref(&v_ty),
        );
        b.set_modifiers(Modifiers::PUBLIC | Modifiers::SYNTHETIC);
        b.set_sig(Some(Signature {
            return_ty: Some(obj_ty.clone()),
            param_tys: vec![v_ty.clone()],
        }));
        let p_this = b.param(0).unwrap();
        let raw_i32 = b.call_virt(target_ret_i32, p_this, []);
        let box_obj = b.new_object(int_cid);
        let _ = b.call_static(bad_int_ctor_no_ret, [box_obj, raw_i32]);
        b.ret(Some(box_obj));
        b.finish()
    };

    // 5. `GenericBridges_03`-style `class V implements Comparable` (`Comparable` is an external stub,
    //    `V.compare` is NOT marked `SYNTHETIC` and uses `checkcast.nonnull V`) MUST be accepted!
    let v_compare_specialized = {
        let sym = m.sym.intern("compare");
        let mut b = FuncBuilder::in_class(
            &mut m,
            v_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[v_ty.clone(), v_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC);
        b.set_sig(Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![v_ty.clone(), v_ty.clone()],
        }));
        let c0 = b.const_i32(0);
        b.ret(Some(c0));
        b.finish()
    };
    let pos_generic_bridges_03 = {
        let sym = m.sym.intern("compare");
        let mut b = FuncBuilder::in_class(
            &mut m,
            v_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[v_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PUBLIC); // matches `0.1.0.7` `ets2panda` (`!SYNTHETIC`)
        b.set_sig(Some(Signature {
            return_ty: Some(i32_ty),
            param_tys: vec![v_ty, obj_ty],
        }));
        let p_this = b.param(0).unwrap();
        let p_other = b.param(1).unwrap();
        let other_v = b.check_cast(p_other, v_cid, true); // `checkcast.nonnull V`
        let res = b.call_virt(v_compare_specialized, p_this, [other_v]);
        b.ret(Some(res));
        b.finish()
    };

    let report = verify_module(&m);
    assert!(
        report.is_ok(),
        "bridge regression fixture must be verifier-clean: {:?}",
        report.errors
    );

    let types = StaticTypeIndex::build(&m);
    for neg_fid in [
        neg_ctor_delegation,
        neg_param_widening,
        neg_standalone_no_super,
        neg_standalone_obj_super,
        neg_standalone_obj_erased,
        neg_ctor_helper_missing_ret,
    ] {
        assert_eq!(
            verify_static_erasure_bridge(&m, &types, neg_fid),
            None,
            "expected None for non-bridge {neg_fid}"
        );
    }
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, pos_generic_bridges_03),
        Some(VerifiedStaticErasureBridge {
            target_func: v_compare_specialized,
        })
    );
}

#[test]
fn inline_right_union_cones_array_of_union_and_deep_nested_array_peeling() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let unrelated_cid = push_arkts_class(&mut m, "Lpkg/Unrelated;", "Unrelated");
    m.classes[unrelated_cid.index()].super_class = Some(obj_cid);
    let unrelated_arr_cid = push_arkts_class(&mut m, "[Lpkg/Unrelated;", "[Unrelated");

    let n = 1024usize;
    let mut parents = Vec::with_capacity(n);
    let mut children = Vec::with_capacity(n);
    let mut parent_arrays = Vec::with_capacity(n);
    let mut child_arrays = Vec::with_capacity(n);

    for i in 0..n {
        let p = push_arkts_class(&mut m, &format!("Lpkg/InlParent{i};"), "Parent");
        m.classes[p.index()].super_class = Some(obj_cid);
        let c = push_arkts_class(&mut m, &format!("Lpkg/InlChild{i};"), "Child");
        m.classes[c.index()].super_class = Some(p);
        let pa = push_arkts_class(&mut m, &format!("[Lpkg/InlParent{i};"), "[Parent");
        let ca = push_arkts_class(&mut m, &format!("[Lpkg/InlChild{i};"), "[Child");
        parents.push(p);
        children.push(c);
        parent_arrays.push(pa);
        child_arrays.push(ca);
    }

    let u_parents_class = push_arkts_class(&mut m, "Lsyn/UParentsClass;", "UParentsClass");
    m.classes[u_parents_class.index()].static_type = StaticClassType::Union {
        members: parents
            .iter()
            .rev()
            .map(|&p| Ty::Static(StaticTy::Reference(p)))
            .collect(),
    };
    let arr_of_class_union = push_arkts_class(&mut m, "Lsyn/ArrOfClassUnion;", "ArrOfClassUnion");
    m.classes[arr_of_class_union.index()].static_type = StaticClassType::FixedArray {
        elem: Ty::Static(StaticTy::Reference(u_parents_class)),
    };
    let arr2d_of_class_union =
        push_arkts_class(&mut m, "Lsyn/Arr2dOfClassUnion;", "Arr2dOfClassUnion");
    m.classes[arr2d_of_class_union.index()].static_type = StaticClassType::FixedArray {
        elem: Ty::Static(StaticTy::Reference(arr_of_class_union)),
    };
    let child0_2d = push_arkts_class(&mut m, "[[Lpkg/InlChild0;", "[[Child0");
    let unrelated_2d = push_arkts_class(&mut m, "[[Lpkg/Unrelated;", "[[Unrelated");

    let inline_parents_rev = Ty::union(
        parents
            .iter()
            .rev()
            .map(|&p| Ty::Static(StaticTy::Reference(p)))
            .collect::<Vec<_>>(),
    );
    let inline_children_fwd = Ty::union(
        children
            .iter()
            .map(|&c| Ty::Static(StaticTy::Reference(c)))
            .collect::<Vec<_>>(),
    );
    let inline_parent_arrs_rev = Ty::union(
        parent_arrays
            .iter()
            .rev()
            .map(|&pa| Ty::Static(StaticTy::Reference(pa)))
            .collect::<Vec<_>>(),
    );
    let inline_child_arrs_fwd = Ty::union(
        child_arrays
            .iter()
            .map(|&ca| Ty::Static(StaticTy::Reference(ca)))
            .collect::<Vec<_>>(),
    );

    // Test `[I <: [{UI,D}` invariance on verified class-backed union arrays (#146):
    let arr_i = push_arkts_class(&mut m, "[I", "[I");
    let arr_2d_i = push_arkts_class(&mut m, "[[I", "[[I");
    let arr_u_id = push_arkts_class(&mut m, "[{UID}", "[{UID}");
    let _u_id = push_arkts_class(&mut m, "{UID}", "{UID}");

    // 4D nested array `[[[[Child]]]] <: [[[[Parent]]]]` +primitive/any 4D boundary checks (#146):
    let p_deep = parents[0];
    let c_deep = children[0];
    let _p1 = parent_arrays[0];
    let _c1 = child_arrays[0];
    let _p2 = push_arkts_class(&mut m, "[[Lpkg/InlParent0;", "[[Parent0");
    let _p3 = push_arkts_class(&mut m, "[[[Lpkg/InlParent0;", "[[[Parent0");
    let p4 = push_arkts_class(&mut m, "[[[[Lpkg/InlParent0;", "[[[[Parent0");
    let _c2 = child0_2d;
    let _c3 = push_arkts_class(&mut m, "[[[Lpkg/InlChild0;", "[[[Child0");
    let c4 = push_arkts_class(&mut m, "[[[[Lpkg/InlChild0;", "[[[[Child0");
    let _obj1 = push_arkts_class(&mut m, "[Lstd/core/Object;", "[Object");
    let obj2 = push_arkts_class(&mut m, "[[Lstd/core/Object;", "[[Object");
    let _i3 = push_arkts_class(&mut m, "[[[I", "[[[I");
    let i4 = push_arkts_class(&mut m, "[[[[I", "[[[[I");
    let _a1 = push_arkts_class(&mut m, "[A", "[A");
    let _a2 = push_arkts_class(&mut m, "[[A", "[[A");
    let a3 = push_arkts_class(&mut m, "[[[A", "[[[A");
    let a4 = push_arkts_class(&mut m, "[[[[A", "[[[[A");

    let verify_rep = verify_module(&m);
    assert!(
        verify_rep.is_ok(),
        "verified 1,024-pair array-of-class-union fixture must pass verify_module: {:?}",
        verify_rep.errors
    );

    let types = StaticTypeIndex::build(&m);
    assert_eq!(
        types.fixed_array_dims(c4),
        Some(ArrayDimInfo {
            dimensions: 4,
            leaf_elem: Ty::Static(StaticTy::Reference(c_deep)),
        })
    );
    assert_eq!(
        types.fixed_array_dims(p4),
        Some(ArrayDimInfo {
            dimensions: 4,
            leaf_elem: Ty::Static(StaticTy::Reference(p_deep)),
        })
    );

    // 1. 1,024 opposite-order `Child_i <: Ty::union([Parent_{1023}, ..., Parent_0])` (#146):
    for &c in &children {
        let c_ty = Ty::Static(StaticTy::Reference(c));
        assert!(types.is_ty_subtype(&c_ty, &inline_parents_rev, ArrayVariance::Covariant));
        assert!(types.is_ty_subtype(&c_ty, &inline_parents_rev, ArrayVariance::Invariant));
    }
    assert!(types.is_ty_subtype(
        &inline_children_fwd,
        &inline_parents_rev,
        ArrayVariance::Covariant
    ));
    assert!(!types.is_ty_subtype(
        &Ty::Static(StaticTy::Reference(unrelated_cid)),
        &inline_parents_rev,
        ArrayVariance::Covariant,
    ));

    // 2. 1,024 opposite-order `Child_i[] <: Ty::union([Parent_{1023}[], ..., Parent_0[]])` (#146):
    for &ca in &child_arrays {
        let ca_ty = Ty::Static(StaticTy::Reference(ca));
        assert!(types.is_ty_subtype(&ca_ty, &inline_parent_arrs_rev, ArrayVariance::Covariant));
        assert!(!types.is_ty_subtype(&ca_ty, &inline_parent_arrs_rev, ArrayVariance::Invariant));
    }
    assert!(types.is_ty_subtype(
        &inline_child_arrs_fwd,
        &inline_parent_arrs_rev,
        ArrayVariance::Covariant,
    ));
    assert!(!types.is_ty_subtype(
        &inline_child_arrs_fwd,
        &inline_parent_arrs_rev,
        ArrayVariance::Invariant,
    ));
    assert!(!types.is_ty_subtype(
        &Ty::Static(StaticTy::Reference(unrelated_arr_cid)),
        &inline_parent_arrs_rev,
        ArrayVariance::Covariant,
    ));

    // 3. `Child_i[] <: ArrayOf(Union(Parent_{1023}..Parent_0))` (class-backed union element
    //    AND when `[ {UParent_{1023}..Parent_0} ]` itself sits inside a >= 8-arm RHS union, #146):
    let arr_class_u_ty = Ty::Static(StaticTy::Reference(arr_of_class_union));
    for &ca in &child_arrays {
        assert!(types.is_class_subtype(ca, arr_of_class_union, ArrayVariance::Covariant));
        assert!(!types.is_class_subtype(ca, arr_of_class_union, ArrayVariance::Invariant));
    }
    assert!(types.is_ty_subtype(
        &inline_child_arrs_fwd,
        &arr_class_u_ty,
        ArrayVariance::Covariant,
    ));
    assert!(!types.is_class_subtype(
        unrelated_arr_cid,
        arr_of_class_union,
        ArrayVariance::Covariant
    ));
    assert!(types.is_class_subtype(child0_2d, arr2d_of_class_union, ArrayVariance::Covariant));
    assert!(!types.is_class_subtype(unrelated_2d, arr2d_of_class_union, ArrayVariance::Covariant));

    // Right-hand union containing `[ {UParent_0..Parent_1023} ]` plus 8 scalar/nominal arms:
    let mut mixed_rhs_arms: Vec<Ty> = parents[..8]
        .iter()
        .map(|&p| Ty::Static(StaticTy::Reference(p)))
        .collect();
    mixed_rhs_arms.push(arr_class_u_ty);
    mixed_rhs_arms.push(Ty::Static(StaticTy::Reference(arr_u_id)));
    let mixed_rhs_inline = Ty::union(mixed_rhs_arms);
    assert!(types.is_ty_subtype(
        &inline_child_arrs_fwd,
        &mixed_rhs_inline,
        ArrayVariance::Covariant,
    ));
    // Unboxed `[I` is NEVER `<: [{UID}` (even inside a right-hand union), whereas `[[I <: [{UObject, ...}`!
    assert!(!types.is_class_subtype(arr_i, arr_u_id, ArrayVariance::Covariant));
    assert!(!types.is_ty_subtype(
        &Ty::Static(StaticTy::Reference(arr_i)),
        &mixed_rhs_inline,
        ArrayVariance::Covariant,
    ));
    let _ = arr_2d_i;

    // 4. Deep 4D nested array `[[[[Child]]]] <: [[[[Parent]]]]` (#146):
    assert!(types.is_class_subtype(c4, p4, ArrayVariance::Covariant));
    assert!(!types.is_class_subtype(c4, p4, ArrayVariance::Invariant));
    assert!(types.is_class_subtype(c4, c4, ArrayVariance::Invariant));
    assert!(!types.is_class_subtype(p4, c4, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(c4, obj2, ArrayVariance::Covariant));
    assert!(!types.is_class_subtype(c4, obj2, ArrayVariance::Invariant));
    assert!(!types.is_class_subtype(i4, a4, ArrayVariance::Covariant));
    assert!(types.is_class_subtype(i4, a3, ArrayVariance::Covariant));
}

#[test]
fn first_maximally_specific_candidate_handles_256_overriding_and_unrelated_interfaces() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");

    // Chain of 200 overriding interfaces `I_0 <- I_1 <- ... <- I_{199}` (`I_{k}` extends `I_{k-1}`)
    // plus 56 pairwise-unrelated interfaces `U_0 .. U_{55}`.
    let mut chain = Vec::with_capacity(200);
    for idx in 0..200usize {
        let cid = push_arkts_class(&mut m, &format!("Lpkg/ChainIface{idx};"), "ChainIface");
        m.classes[cid.index()].modifiers |= Modifiers::INTERFACE;
        if idx > 0 {
            m.classes[cid.index()].interfaces.push(chain[idx - 1]);
        }
        chain.push(cid);
    }
    let mut unrelated = Vec::with_capacity(56);
    for idx in 0..56usize {
        let cid = push_arkts_class(&mut m, &format!("Lpkg/UnrelIface{idx};"), "UnrelIface");
        m.classes[cid.index()].modifiers |= Modifiers::INTERFACE;
        unrelated.push(cid);
    }

    // Malformed mutual inheritance cycle `CycA <-> CycB` (unverified IR resilience):
    let cyc_a = push_arkts_class(&mut m, "Lpkg/CycIfaceA;", "CycIfaceA");
    let cyc_b = push_arkts_class(&mut m, "Lpkg/CycIfaceB;", "CycIfaceB");
    m.classes[cyc_a.index()].modifiers |= Modifiers::INTERFACE;
    m.classes[cyc_b.index()].modifiers |= Modifiers::INTERFACE;
    m.classes[cyc_a.index()].interfaces.push(cyc_b);
    m.classes[cyc_b.index()].interfaces.push(cyc_a);

    let types = StaticTypeIndex::build(&m);

    // Empty and singleton slices:
    let empty: &[(ClassId, u32)] = &[];
    assert_eq!(
        types.first_maximally_specific_candidate(empty, ArrayVariance::Covariant),
        None
    );
    assert_eq!(
        types.first_maximally_specific_candidate(&[(chain[0], 77u32)], ArrayVariance::Covariant),
        Some(77)
    );

    // 1. 256-candidate overriding chain where `Object` and `I_0..I_{198}` appear BEFORE `I_{199}`
    //    and `U_0..U_{54}` appear AFTER `I_{199}` -> `I_{199}` is the first unshadowed candidate!
    let mut cands_256 = Vec::with_capacity(256);
    cands_256.push((obj_cid, 9_999u32));
    for (i, &cid) in chain.iter().enumerate() {
        cands_256.push((cid, i as u32));
    }
    for (j, &cid) in unrelated[..55].iter().enumerate() {
        cands_256.push((cid, 1_000 + j as u32));
    }
    assert_eq!(cands_256.len(), 256);
    assert_eq!(
        types.first_maximally_specific_candidate(&cands_256, ArrayVariance::Covariant),
        Some(199)
    );

    // 2. Place `unrelated[0]` ahead of `I_{199}` (after `Object` and `I_0..I_{99}`):
    //    `Object` and `I_0..I_{99}` are shadowed by `I_{199}`, while `unrelated[0]` is NOT shadowed!
    let mut cands_unrel_first = Vec::with_capacity(256);
    cands_unrel_first.push((obj_cid, 1u32));
    for (i, &cid) in chain[..100].iter().enumerate() {
        cands_unrel_first.push((cid, 10 + i as u32));
    }
    cands_unrel_first.push((unrelated[0], 4_242u32));
    for (i, &cid) in chain[100..200].iter().enumerate() {
        cands_unrel_first.push((cid, 200 + i as u32));
    }
    for (j, &cid) in unrelated[1..55].iter().enumerate() {
        cands_unrel_first.push((cid, 500 + j as u32));
    }
    assert_eq!(cands_unrel_first.len(), 256);
    assert_eq!(
        types.first_maximally_specific_candidate(&cands_unrel_first, ArrayVariance::Covariant),
        Some(4_242)
    );

    // 3. Duplicate `(same_cid, _)` entries do NOT self-shadow (`other_cid != cid`):
    let mut dup_leaf_cands = vec![(chain[199], 314u32), (chain[199], 315u32)];
    for (i, &cid) in chain[..198].iter().enumerate() {
        dup_leaf_cands.push((cid, i as u32));
    }
    assert_eq!(
        types.first_maximally_specific_candidate(&dup_leaf_cands, ArrayVariance::Covariant),
        Some(314)
    );

    // 4. All candidates mutually shadow each other in a cycle -> falls back to `candidates[0].1`
    //    for both `<= 8` and `> 8` candidate slices:
    let small_cycle = [(cyc_a, 11u32), (cyc_b, 22u32)];
    assert_eq!(
        types.first_maximally_specific_candidate(&small_cycle, ArrayVariance::Covariant),
        Some(11)
    );
    let mut large_cycle = Vec::with_capacity(10);
    for k in 0..5u32 {
        large_cycle.push((cyc_a, 100 + k));
        large_cycle.push((cyc_b, 200 + k));
    }
    assert_eq!(
        types.first_maximally_specific_candidate(&large_cycle, ArrayVariance::Covariant),
        Some(100)
    );
}

#[test]
fn erasure_bridge_provenance_rejects_internal_markers_and_mismatched_base_overloads() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let animal_cid = push_arkts_class(&mut m, "Lpkg/Animal;", "Animal");
    m.classes[animal_cid.index()].super_class = Some(obj_cid);
    let dog_cid = push_arkts_class(&mut m, "Lpkg/Dog;", "Dog");
    m.classes[dog_cid.index()].super_class = Some(animal_cid);

    // 1. Internal marker interface (`!EXTERNAL`, empty `methods`):
    let internal_marker = push_arkts_class(&mut m, "Lpkg/InternalMarker;", "InternalMarker");
    m.classes[internal_marker.index()].modifiers = Modifiers::PUBLIC | Modifiers::INTERFACE;
    let kennel_cid = push_arkts_class(&mut m, "Lpkg/Kennel;", "Kennel");
    m.classes[kennel_cid.index()].super_class = Some(obj_cid);
    m.classes[kennel_cid.index()]
        .interfaces
        .push(internal_marker);

    // 2. `Base` declaring `Base.feed(i32)` (`!EXTERNAL` or `EXTERNAL` with populated method table)
    //    and `Sub extends Base` defining nonsynthetic `Sub.feed(Animal) -> Sub.feed(Dog)`:
    let base_cid = push_arkts_class(&mut m, "Lpkg/Base;", "Base");
    m.classes[base_cid.index()].super_class = Some(obj_cid);
    let sub_cid = push_arkts_class(&mut m, "Lpkg/Sub;", "Sub");
    m.classes[sub_cid.index()].super_class = Some(base_cid);

    // 3. Internal `FeedInterface` declaring `FeedInterface.feed(Object): void` and `FeedImpl`:
    let feed_iface = push_arkts_class(&mut m, "Lpkg/FeedInterface;", "FeedInterface");
    m.classes[feed_iface.index()].modifiers =
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ABSTRACT;
    let feed_impl = push_arkts_class(&mut m, "Lpkg/FeedImpl;", "FeedImpl");
    m.classes[feed_impl.index()].super_class = Some(obj_cid);
    m.classes[feed_impl.index()].interfaces.push(feed_iface);

    // 4. Empty `EXTERNAL` stub interface `ExtFeedStub` and `ExtFeedImpl` (testing both
    //    accepted `feed(Object) -> feed(Dog)` and rejected `feed(Animal) -> feed(Dog)`):
    let ext_feed_stub = push_arkts_class(&mut m, "Lpkg/ExtFeedStub;", "ExtFeedStub");
    m.classes[ext_feed_stub.index()].modifiers = Modifiers::INTERFACE | Modifiers::EXTERNAL;
    let ext_feed_impl = push_arkts_class(&mut m, "Lpkg/ExtFeedImpl;", "ExtFeedImpl");
    m.classes[ext_feed_impl.index()].super_class = Some(obj_cid);
    m.classes[ext_feed_impl.index()]
        .interfaces
        .push(ext_feed_stub);

    let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
    let animal_ty = Ty::Static(StaticTy::Reference(animal_cid));
    let dog_ty = Ty::Static(StaticTy::Reference(dog_cid));
    let i32_ty = Ty::Static(StaticTy::I32);
    let void_ty = Ty::Static(StaticTy::Void);
    let base_ty = Ty::Static(StaticTy::Reference(base_cid));
    let feed_iface_ty = Ty::Static(StaticTy::Reference(feed_iface));

    // `Base.feed(this: Base, x: i32) -> void`:
    {
        let sym = m.sym.intern("feed");
        let mut fd = FunctionData::with_dialect_and_modifiers(
            base_cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::ABSTRACT,
        );
        fd.sig = Some(Signature {
            return_ty: Some(void_ty.clone()),
            param_tys: vec![base_ty, i32_ty],
        });
        let fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(fd);
        m.classes[base_cid.index()].methods.push(fid);
    }

    // `FeedInterface.feed(this: FeedInterface, x: Object) -> void`:
    {
        let sym = m.sym.intern("feed");
        let mut fd = FunctionData::with_dialect_and_modifiers(
            feed_iface,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::ABSTRACT,
        );
        fd.sig = Some(Signature {
            return_ty: Some(void_ty.clone()),
            param_tys: vec![feed_iface_ty, obj_ty.clone()],
        });
        let fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(fd);
        m.classes[feed_iface.index()].methods.push(fid);
    }

    let build_nonsynthetic_feed_pair =
        |m: &mut Module, owner: ClassId, method_name: &str, in_ty: &Ty| -> (FuncId, FuncId) {
            let owner_ty = Ty::Static(StaticTy::Reference(owner));
            let sym = m.sym.intern(method_name);

            let mut target_b = FuncBuilder::in_class(
                m,
                owner,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[owner_ty.clone(), dog_ty.clone()],
            );
            target_b.set_modifiers(Modifiers::PUBLIC);
            target_b.set_sig(Some(Signature {
                return_ty: Some(void_ty.clone()),
                param_tys: vec![owner_ty.clone(), dog_ty.clone()],
            }));
            target_b.ret(None);
            let target_fid = target_b.finish();

            let mut bridge_b = FuncBuilder::in_class(
                m,
                owner,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[owner_ty.clone(), in_ty.clone()],
            );
            bridge_b.set_modifiers(Modifiers::PUBLIC); // nonsynthetic!
            bridge_b.set_sig(Some(Signature {
                return_ty: Some(void_ty.clone()),
                param_tys: vec![owner_ty, in_ty.clone()],
            }));
            let p_this = bridge_b.param(0).unwrap();
            let p_in = bridge_b.param(1).unwrap();
            let as_dog = bridge_b.check_cast(p_in, dog_cid, false);
            let _ = bridge_b.call_virt(target_fid, p_this, [as_dog]);
            bridge_b.ret(None);
            let bridge_fid = bridge_b.finish();

            (bridge_fid, target_fid)
        };

    let (neg_kennel_internal_marker, _) =
        build_nonsynthetic_feed_pair(&mut m, kennel_cid, "feed", &obj_ty);
    let (neg_sub_mismatched_base_param, _) =
        build_nonsynthetic_feed_pair(&mut m, sub_cid, "feed", &animal_ty);
    let (neg_sub_obj_against_i32_base, _) =
        build_nonsynthetic_feed_pair(&mut m, sub_cid, "feed", &obj_ty);
    let (neg_ext_stub_non_top_erased, _) =
        build_nonsynthetic_feed_pair(&mut m, ext_feed_impl, "adopt", &animal_ty);
    let (pos_declared_iface_bridge, pos_declared_target) =
        build_nonsynthetic_feed_pair(&mut m, feed_impl, "feed", &obj_ty);
    let (pos_ext_stub_iface_bridge, pos_ext_stub_target) =
        build_nonsynthetic_feed_pair(&mut m, ext_feed_impl, "feed", &obj_ty);

    let report = verify_module(&m);
    assert!(
        report.is_ok(),
        "provenance fixture must verify cleanly: {:?}",
        report.errors
    );

    let types = StaticTypeIndex::build(&m);
    for neg_fid in [
        neg_kennel_internal_marker,
        neg_sub_mismatched_base_param,
        neg_sub_obj_against_i32_base,
        neg_ext_stub_non_top_erased,
    ] {
        assert_eq!(
            verify_static_erasure_bridge(&m, &types, neg_fid),
            None,
            "nonsynthetic user overload {neg_fid} must not verify as an erasure bridge"
        );
    }

    assert_eq!(
        verify_static_erasure_bridge(&m, &types, pos_declared_iface_bridge),
        Some(VerifiedStaticErasureBridge {
            target_func: pos_declared_target,
        })
    );
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, pos_ext_stub_iface_bridge),
        Some(VerifiedStaticErasureBridge {
            target_func: pos_ext_stub_target,
        })
    );
}

#[test]
fn effective_static_type_verifier_duplicate_descriptor_canonicalization_and_helper_exports() {
    // 1. Exported single-source descriptor & arity helpers + union whitespace rejection (#146):
    assert!(is_composite_static_descriptor_prefix(b"[I"));
    assert!(is_composite_static_descriptor_prefix(b"{UID}"));
    assert!(is_composite_static_descriptor_prefix(b"L{UID};"));
    assert!(!is_composite_static_descriptor_prefix(b"Lpkg/Foo;"));
    assert!(!is_composite_static_descriptor_prefix(b"I"));
    assert!(!is_composite_static_descriptor_prefix(b""));

    for arity in 0u8..=16u8 {
        let s = arity.to_string();
        assert_eq!(
            parse_static_callable_arity_bytes(s.as_bytes()),
            Some(arity),
            "expected Some({arity}) for {s:?}"
        );
    }
    for bad_arity in [
        &b""[..],
        &b"00"[..],
        &b"01"[..],
        &b"17"[..],
        &b"99"[..],
        &b"-1"[..],
        &b" 1"[..],
        &b"1 "[..],
        &b"N"[..],
    ] {
        assert_eq!(parse_static_callable_arity_bytes(bad_arity), None);
    }

    // Programmatic `,` without whitespace remains valid, while any ASCII whitespace inside `{U...}` is rejected:
    assert!(collect_static_descriptor_component_spans(b"{ULpkg/A;,Lpkg/B;}").is_some());
    for ws_union in [
        &b"{U I}"[..],
        &b"{UI }"[..],
        &b"{UI, D}"[..],
        &b"{UI ,D}"[..],
        &b"{UI\tD}"[..],
        &b"{UI\nD}"[..],
        &b"{ULpkg/A ;I}"[..],
        &b"L{U Lpkg/A;};"[..],
    ] {
        assert_eq!(
            collect_static_descriptor_component_spans(ws_union),
            None,
            "whitespace-bearing union descriptor {:?} must be rejected",
            String::from_utf8_lossy(ws_union)
        );
        assert_eq!(
            classify_static_descriptor_bytes(ws_union, None, false, |_| Some(ClassId::new(0))),
            StaticClassType::Nominal(StaticNominalRole::Regular)
        );
    }

    // 2. `verify_module` catches mixed explicit + descriptor-inferred `A -> [Lpkg/A;` structural cycle (#146):
    {
        let mut m_cyc = Module::with_dialect(Dialect::StaticArkTS);
        let cls_a = push_arkts_class(&mut m_cyc, "Lpkg/A;", "A");
        let cls_b = push_arkts_class(&mut m_cyc, "[Lpkg/A;", "[A"); // default `Nominal(Regular)`!
        m_cyc.classes[cls_a.index()].static_type = StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(cls_b)),
        };
        let rep = verify_module(&m_cyc);
        assert!(
            rep.errors
                .iter()
                .any(|e| matches!(e.kind, VerifyErrorKind::StaticTypeCycle(_))),
            "expected StaticTypeCycle on mixed explicit/descriptor-inferred A -> [Lpkg/A;, got: {:?}",
            rep.errors
        );
    }

    // 3. `verify_module` catches explicit `FixedArray` and `Union` referencing a descriptor-inferred
    //    `PrimitiveReflect` empty `EXTERNAL` stub (`"i32"` with default `Nominal(Regular)`, #146):
    {
        let mut m_ref = Module::with_dialect(Dialect::StaticArkTS);
        let prim_stub = push_arkts_class(&mut m_ref, "i32", "i32");
        m_ref.classes[prim_stub.index()].modifiers = Modifiers::EXTERNAL;
        assert!(
            m_ref.classes[prim_stub.index()]
                .static_type
                .is_default_regular()
        );

        let bad_arr = push_arkts_class(&mut m_ref, "Lsyn/BadArr;", "BadArr");
        m_ref.classes[bad_arr.index()].static_type = StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(prim_stub)),
        };
        let bad_union = push_arkts_class(&mut m_ref, "Lsyn/BadUnion;", "BadUnion");
        m_ref.classes[bad_union.index()].static_type = StaticClassType::Union {
            members: Box::new([Ty::Static(StaticTy::Reference(prim_stub))]),
        };

        let rep = verify_module(&m_ref);
        assert!(
            rep.errors.iter().any(|e| matches!(
                e.kind,
                VerifyErrorKind::InvalidStaticClassType { class, .. } if class == bad_arr
            )),
            "expected InvalidStaticClassType for FixedArray referencing descriptor-inferred PrimitiveReflect: {:?}",
            rep.errors
        );
        assert!(
            rep.errors.iter().any(|e| matches!(
                e.kind,
                VerifyErrorKind::InvalidStaticClassType { class, .. } if class == bad_union
            )),
            "expected InvalidStaticClassType for Union referencing descriptor-inferred PrimitiveReflect: {:?}",
            rep.errors
        );
    }

    // 4. `verify_module` rejects conflicting explicit non-`Regular` duplicate-descriptor shapes (#146):
    {
        let mut m_conf = Module::with_dialect(Dialect::StaticArkTS);
        let dup_ext = push_arkts_class(&mut m_conf, "Lsyn/DupShape;", "DupShape");
        m_conf.classes[dup_ext.index()].modifiers = Modifiers::EXTERNAL;
        m_conf.classes[dup_ext.index()].static_type = StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::I32),
        };
        let dup_def = push_arkts_class(&mut m_conf, "Lsyn/DupShape;", "DupShape");
        m_conf.classes[dup_def.index()].static_type = StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::U32),
        };

        let rep = verify_module(&m_conf);
        assert!(
            rep.errors.iter().any(|e| matches!(
                e.kind,
                VerifyErrorKind::InvalidStaticClassType { class, .. }
                    if class == dup_ext || class == dup_def
            )),
            "expected InvalidStaticClassType on conflicting duplicate-descriptor explicit shapes: {:?}",
            rep.errors
        );
    }

    // 5. `StaticTypeIndex` prefers non-external and explicitly-shaped records when an `EXTERNAL`
    //    `Nominal(Regular)` stub precedes a defined `Union` or class sharing the same descriptor (#146):
    {
        let mut m_dup = Module::with_dialect(Dialect::StaticArkTS);
        let obj_ext = push_arkts_class(&mut m_dup, "Lstd/core/Object;", "Object");
        m_dup.classes[obj_ext.index()].modifiers = Modifiers::EXTERNAL;
        let obj_def = push_arkts_class(&mut m_dup, "Lstd/core/Object;", "Object");

        let a_ext = push_arkts_class(&mut m_dup, "Lpkg/Alpha;", "Alpha");
        m_dup.classes[a_ext.index()].modifiers = Modifiers::EXTERNAL;
        let a_def = push_arkts_class(&mut m_dup, "Lpkg/Alpha;", "Alpha");
        m_dup.classes[a_def.index()].super_class = Some(obj_def);

        let b_cid = push_arkts_class(&mut m_dup, "Lpkg/Beta;", "Beta");
        m_dup.classes[b_cid.index()].super_class = Some(obj_def);

        // Preceding `EXTERNAL` `Nominal(Regular)` stub for `"Lsyn/AlphaOrBeta;"` followed by
        // the defined `Union { members: [Alpha, Beta] }` class sharing `"Lsyn/AlphaOrBeta;"`:
        let u_ext_stub = push_arkts_class(&mut m_dup, "Lsyn/AlphaOrBeta;", "AlphaOrBeta");
        m_dup.classes[u_ext_stub.index()].modifiers = Modifiers::EXTERNAL;
        let u_def = push_arkts_class(&mut m_dup, "Lsyn/AlphaOrBeta;", "AlphaOrBeta");
        m_dup.classes[u_def.index()].static_type = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(a_ext)),
                Ty::Static(StaticTy::Reference(b_cid)),
            ]),
        };

        // Also test two duplicate explicit `FixedArray` records referencing `a_ext` vs `a_def`
        // (matching after descriptor canonicalization, so `verify_module` accepts!):
        let arr_ext = push_arkts_class(&mut m_dup, "[Lpkg/Alpha;", "[Alpha");
        m_dup.classes[arr_ext.index()].modifiers = Modifiers::EXTERNAL;
        m_dup.classes[arr_ext.index()].static_type = StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(a_ext)),
        };
        let arr_def = push_arkts_class(&mut m_dup, "[Lpkg/Alpha;", "[Alpha");
        m_dup.classes[arr_def.index()].static_type = StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(a_def)),
        };

        let rep = verify_module(&m_dup);
        assert!(
            rep.is_ok(),
            "compatible duplicate-descriptor stubs + definitions must verify cleanly: {:?}",
            rep.errors
        );

        let types = StaticTypeIndex::build(&m_dup);
        assert_eq!(types.object_root_class(), Some(obj_def));
        assert_eq!(
            types.lookup_descriptor_str(&m_dup, "Lpkg/Alpha;"),
            Some(a_def)
        );
        assert_eq!(
            types.lookup_descriptor_str(&m_dup, "Lsyn/AlphaOrBeta;"),
            Some(u_def)
        );
        assert_eq!(
            types.lookup_descriptor_str(&m_dup, "[Lpkg/Alpha;"),
            Some(arr_def)
        );

        let expected_union = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(a_def)),
                Ty::Static(StaticTy::Reference(b_cid)),
            ]),
        };
        assert_eq!(types.class_type(u_def), Some(&expected_union));
        assert_eq!(types.class_type(u_ext_stub), Some(&expected_union));
        assert!(types.is_class_subtype(a_def, u_def, ArrayVariance::Covariant));
        assert!(types.is_class_subtype(a_def, u_ext_stub, ArrayVariance::Covariant));
        assert!(types.is_class_subtype(a_ext, u_def, ArrayVariance::Covariant));
        assert!(types.is_class_subtype(b_cid, u_def, ArrayVariance::Covariant));
    }
}

#[test]
fn diamond_union_dag_10000_levels_20000_nodes_verifies_and_subtypes_on_256kib_stack() {
    // 10,000-level (`20,000`-node) diamond union DAG past `16,384` memo pairs (#146):
    const LEVELS: usize = 10_000;

    let handle = std::thread::Builder::new()
        .name("diamond-union-10k".into())
        .stack_size(256 * 1024)
        .spawn(|| {
            for (terminal_ty, expected) in [
                (Ty::Static(StaticTy::I32), true),
                (Ty::Static(StaticTy::F64), false),
            ] {
                let mut m = Module::with_dialect(Dialect::StaticArkTS);
                let mut prev_a = push_arkts_class(&mut m, "Lsyn/Dia0A;", "Dia0A");
                m.classes[prev_a.index()].static_type = StaticClassType::Union {
                    members: Box::new([terminal_ty.clone()]),
                };
                let mut prev_b = push_arkts_class(&mut m, "Lsyn/Dia0B;", "Dia0B");
                m.classes[prev_b.index()].static_type = StaticClassType::Union {
                    members: Box::new([terminal_ty]),
                };

                for lvl in 1..LEVELS {
                    let arms = Box::new([
                        Ty::Static(StaticTy::Reference(prev_a)),
                        Ty::Static(StaticTy::Reference(prev_b)),
                    ]);
                    let ua = push_arkts_class(&mut m, &format!("Lsyn/Dia{lvl}A;"), "DiaA");
                    m.classes[ua.index()].static_type = StaticClassType::Union {
                        members: arms.clone(),
                    };
                    let ub = push_arkts_class(&mut m, &format!("Lsyn/Dia{lvl}B;"), "DiaB");
                    m.classes[ub.index()].static_type = StaticClassType::Union { members: arms };
                    prev_a = ua;
                    prev_b = ub;
                }

                let rep = verify_module(&m);
                assert!(
                    rep.is_ok(),
                    "10,000-level diamond union DAG must verify: {:?}",
                    rep.errors
                );

                let types = StaticTypeIndex::build(&m);
                let top_ty = Ty::Static(StaticTy::Reference(prev_a));
                let i32_ty = Ty::Static(StaticTy::I32);
                assert_eq!(
                    types.is_ty_subtype(&top_ty, &i32_ty, ArrayVariance::Covariant),
                    expected
                );
            }
        })
        .expect("spawn 256KiB thread");
    handle.join().expect("256KiB thread join");
}

#[test]
fn left_array_of_union_1024_pairs_small_and_large_dag_covariance_and_512_dim_shared_cone() {
    // 1. `LargeDag` (`> 2,048` nominal SCCs: 1,024 `(Pi, Ci, Di)` triples = 3,073 nominal SCCs)
    //    testing `(Ci | Di)[] <: (P_{1023}[] | ... | P_0[])`, `(Ci | Di)[] !<: (Ci[] | Di[])`,
    //    and `>= 3`-provider overflow intersection (#146):
    {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
        let n = 1024usize;
        let mut parents = Vec::with_capacity(n);
        let mut c_children = Vec::with_capacity(n);
        let mut d_children = Vec::with_capacity(n);
        let mut parent_arrays = Vec::with_capacity(n);
        let mut cd_union_arrays = Vec::with_capacity(n);
        let mut c_arrays = Vec::with_capacity(n);
        let mut d_arrays = Vec::with_capacity(n);

        for i in 0..n {
            let p = push_arkts_class(&mut m, &format!("Lpkg/LP{i};"), "LP");
            m.classes[p.index()].super_class = Some(obj_cid);
            let c = push_arkts_class(&mut m, &format!("Lpkg/LC{i};"), "LC");
            m.classes[c.index()].super_class = Some(p);
            let d = push_arkts_class(&mut m, &format!("Lpkg/LD{i};"), "LD");
            m.classes[d.index()].super_class = Some(p);

            let pa = push_arkts_class(&mut m, &format!("[Lpkg/LP{i};"), "[LP");
            let ca = push_arkts_class(&mut m, &format!("[Lpkg/LC{i};"), "[LC");
            let da = push_arkts_class(&mut m, &format!("[Lpkg/LD{i};"), "[LD");

            let u_cd = push_arkts_class(&mut m, &format!("Lsyn/UCD{i};"), "UCD");
            m.classes[u_cd.index()].static_type = StaticClassType::Union {
                members: Box::new([
                    Ty::Static(StaticTy::Reference(c)),
                    Ty::Static(StaticTy::Reference(d)),
                ]),
            };
            let arr_cd = push_arkts_class(&mut m, &format!("Lsyn/ArrUCD{i};"), "ArrUCD");
            m.classes[arr_cd.index()].static_type = StaticClassType::FixedArray {
                elem: Ty::Static(StaticTy::Reference(u_cd)),
            };

            parents.push(p);
            c_children.push(c);
            d_children.push(d);
            parent_arrays.push(pa);
            c_arrays.push(ca);
            d_arrays.push(da);
            cd_union_arrays.push(arr_cd);
        }

        // Cross-pair `(C_0 | C_1)[]` where `P_0` and `P_1` are disjoint:
        let u_cross = push_arkts_class(&mut m, "Lsyn/UCross01;", "UCross01");
        m.classes[u_cross.index()].static_type = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(c_children[0])),
                Ty::Static(StaticTy::Reference(c_children[1])),
            ]),
        };
        let arr_cross = push_arkts_class(&mut m, "Lsyn/ArrCross01;", "ArrCross01");
        m.classes[arr_cross.index()].static_type = StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(u_cross)),
        };

        // Union-leaf RHS array `[(P_0 | P_1)]`:
        let u_p01 = push_arkts_class(&mut m, "Lsyn/UP01;", "UP01");
        m.classes[u_p01.index()].static_type = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(parents[0])),
                Ty::Static(StaticTy::Reference(parents[1])),
            ]),
        };
        let arr_p01 = push_arkts_class(&mut m, "Lsyn/ArrUP01;", "ArrUP01");
        m.classes[arr_p01.index()].static_type = StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(u_p01)),
        };

        // `>= 3` maximal RHS interface providers (`overflow = true` on `LargeDag`):
        let mut r_ifaces = Vec::with_capacity(6);
        let mut r_iface_arrs = Vec::with_capacity(6);
        for k in 0..6usize {
            let ri = push_arkts_class(&mut m, &format!("Lpkg/OverIface{k};"), "OverIface");
            m.classes[ri.index()].modifiers |= Modifiers::INTERFACE;
            let ra = push_arkts_class(&mut m, &format!("[Lpkg/OverIface{k};"), "[OverIface");
            r_ifaces.push(ri);
            r_iface_arrs.push(ra);
        }
        let over_c_match = push_arkts_class(&mut m, "Lpkg/OverCMatch;", "OverCMatch");
        m.classes[over_c_match.index()].super_class = Some(obj_cid);
        m.classes[over_c_match.index()]
            .interfaces
            .extend([r_ifaces[0], r_ifaces[1], r_ifaces[2]]);
        let over_d_match = push_arkts_class(&mut m, "Lpkg/OverDMatch;", "OverDMatch");
        m.classes[over_d_match.index()].super_class = Some(obj_cid);
        m.classes[over_d_match.index()]
            .interfaces
            .extend([r_ifaces[2], r_ifaces[3], r_ifaces[4]]);
        let over_d_disjoint = push_arkts_class(&mut m, "Lpkg/OverDDisjoint;", "OverDDisjoint");
        m.classes[over_d_disjoint.index()].super_class = Some(obj_cid);
        m.classes[over_d_disjoint.index()].interfaces.extend([
            r_ifaces[3],
            r_ifaces[4],
            r_ifaces[5],
        ]);

        let u_over_match = push_arkts_class(&mut m, "Lsyn/UOverMatch;", "UOverMatch");
        m.classes[u_over_match.index()].static_type = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(over_c_match)),
                Ty::Static(StaticTy::Reference(over_d_match)),
            ]),
        };
        let arr_over_match = push_arkts_class(&mut m, "Lsyn/ArrOverMatch;", "ArrOverMatch");
        m.classes[arr_over_match.index()].static_type = StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(u_over_match)),
        };

        let u_over_disjoint = push_arkts_class(&mut m, "Lsyn/UOverDisjoint;", "UOverDisjoint");
        m.classes[u_over_disjoint.index()].static_type = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(over_c_match)),
                Ty::Static(StaticTy::Reference(over_d_disjoint)),
            ]),
        };
        let arr_over_disjoint =
            push_arkts_class(&mut m, "Lsyn/ArrOverDisjoint;", "ArrOverDisjoint");
        m.classes[arr_over_disjoint.index()].static_type = StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(u_over_disjoint)),
        };

        let rhs_parent_arrs_class =
            push_arkts_class(&mut m, "Lsyn/RhsParentArrs1024;", "RhsParentArrs1024");
        m.classes[rhs_parent_arrs_class.index()].static_type = StaticClassType::Union {
            members: parent_arrays
                .iter()
                .rev()
                .chain(r_iface_arrs.iter())
                .map(|&pa| Ty::Static(StaticTy::Reference(pa)))
                .collect(),
        };

        let lhs_cd_arrs_class = push_arkts_class(&mut m, "Lsyn/LhsCdArrs1024;", "LhsCdArrs1024");
        m.classes[lhs_cd_arrs_class.index()].static_type = StaticClassType::Union {
            members: cd_union_arrays
                .iter()
                .map(|&ca| Ty::Static(StaticTy::Reference(ca)))
                .collect(),
        };

        let rhs_ci_or_di_0 = push_arkts_class(&mut m, "Lsyn/CiArrOrDiArr0;", "CiArrOrDiArr0");
        m.classes[rhs_ci_or_di_0.index()].static_type = StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(c_arrays[0])),
                Ty::Static(StaticTy::Reference(d_arrays[0])),
            ]),
        };

        let rhs_all_c_or_d_arrs = push_arkts_class(&mut m, "Lsyn/AllCiOrDiArrs;", "AllCiOrDiArrs");
        m.classes[rhs_all_c_or_d_arrs.index()].static_type = StaticClassType::Union {
            members: c_arrays
                .iter()
                .chain(d_arrays.iter())
                .map(|&a| Ty::Static(StaticTy::Reference(a)))
                .collect(),
        };

        let rep = verify_module(&m);
        assert!(
            rep.is_ok(),
            "LargeDag array-of-union fixture must verify: {:?}",
            rep.errors
        );

        let types = StaticTypeIndex::build(&m);
        for &arr_cd in &cd_union_arrays {
            assert!(types.is_class_subtype(
                arr_cd,
                rhs_parent_arrs_class,
                ArrayVariance::Covariant
            ));
            assert!(!types.is_class_subtype(
                arr_cd,
                rhs_parent_arrs_class,
                ArrayVariance::Invariant
            ));
        }
        assert!(types.is_class_subtype(
            lhs_cd_arrs_class,
            rhs_parent_arrs_class,
            ArrayVariance::Covariant
        ));
        assert!(!types.is_class_subtype(
            lhs_cd_arrs_class,
            rhs_parent_arrs_class,
            ArrayVariance::Invariant
        ));

        // Covariance soundness: `(Ci | Di)[] !<: (Ci[] | Di[])`!
        assert!(!types.is_class_subtype(
            cd_union_arrays[0],
            rhs_ci_or_di_0,
            ArrayVariance::Covariant
        ));
        assert!(!types.is_class_subtype(
            cd_union_arrays[0],
            rhs_all_c_or_d_arrs,
            ArrayVariance::Covariant
        ));
        assert!(!types.is_class_subtype(
            arr_cross,
            rhs_parent_arrs_class,
            ArrayVariance::Covariant
        ));

        // Adding single union-leaf RHS array `[(P_0 | P_1)]` makes `(C_0 | C_1)[]` subtype:
        let mut rhs_with_p01: Vec<Ty> = parent_arrays
            .iter()
            .rev()
            .map(|&pa| Ty::Static(StaticTy::Reference(pa)))
            .collect();
        rhs_with_p01.push(Ty::Static(StaticTy::Reference(arr_p01)));
        let rhs_with_p01_ty = Ty::union(rhs_with_p01);
        assert!(types.is_ty_subtype(
            &Ty::Static(StaticTy::Reference(arr_cross)),
            &rhs_with_p01_ty,
            ArrayVariance::Covariant
        ));

        // `>= 3`-provider overflow intersection on `LargeDag`:
        assert!(types.is_class_subtype(
            arr_over_match,
            rhs_parent_arrs_class,
            ArrayVariance::Covariant
        ));
        assert!(!types.is_class_subtype(
            arr_over_disjoint,
            rhs_parent_arrs_class,
            ArrayVariance::Covariant
        ));
    }

    // 2. `SmallDag` (`<= 2,048` nominal SCCs: 512 `(Pi, Ci, Di)` triples = 1,537 SCCs)
    //    exercising `SmallBitset` `direct_max_words` bitwise AND (#146):
    {
        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
        let n = 512usize;
        let mut parent_arrays = Vec::with_capacity(n);
        let mut cd_union_arrays = Vec::with_capacity(n);
        let mut c0_arr = ClassId::new(0);
        let mut d0_arr = ClassId::new(0);

        for i in 0..n {
            let p = push_arkts_class(&mut m, &format!("Lpkg/SP{i};"), "SP");
            m.classes[p.index()].super_class = Some(obj_cid);
            let c = push_arkts_class(&mut m, &format!("Lpkg/SC{i};"), "SC");
            m.classes[c.index()].super_class = Some(p);
            let d = push_arkts_class(&mut m, &format!("Lpkg/SD{i};"), "SD");
            m.classes[d.index()].super_class = Some(p);
            let pa = push_arkts_class(&mut m, &format!("[Lpkg/SP{i};"), "[SP");
            if i == 0 {
                c0_arr = push_arkts_class(&mut m, "[Lpkg/SC0;", "[SC0");
                d0_arr = push_arkts_class(&mut m, "[Lpkg/SD0;", "[SD0");
            }
            let u_cd = push_arkts_class(&mut m, &format!("Lsyn/SUCD{i};"), "SUCD");
            m.classes[u_cd.index()].static_type = StaticClassType::Union {
                members: Box::new([
                    Ty::Static(StaticTy::Reference(c)),
                    Ty::Static(StaticTy::Reference(d)),
                ]),
            };
            let arr_cd = push_arkts_class(&mut m, &format!("Lsyn/SArrUCD{i};"), "SArrUCD");
            m.classes[arr_cd.index()].static_type = StaticClassType::FixedArray {
                elem: Ty::Static(StaticTy::Reference(u_cd)),
            };
            parent_arrays.push(pa);
            cd_union_arrays.push(arr_cd);
        }

        let rhs = Ty::union(
            parent_arrays
                .iter()
                .rev()
                .map(|&pa| Ty::Static(StaticTy::Reference(pa)))
                .collect::<Vec<_>>(),
        );
        let lhs = Ty::union(
            cd_union_arrays
                .iter()
                .map(|&ca| Ty::Static(StaticTy::Reference(ca)))
                .collect::<Vec<_>>(),
        );
        let c0_or_d0_arr = Ty::union(vec![
            Ty::Static(StaticTy::Reference(c0_arr)),
            Ty::Static(StaticTy::Reference(d0_arr)),
        ]);

        assert!(verify_module(&m).is_ok());
        let types = StaticTypeIndex::build(&m);
        assert!(types.is_ty_subtype(&lhs, &rhs, ArrayVariance::Covariant));
        assert!(!types.is_ty_subtype(
            &Ty::Static(StaticTy::Reference(cd_union_arrays[0])),
            &c0_or_d0_arr,
            ArrayVariance::Covariant
        ));
    }

    // 3. `512`-dimension `A_1 = Base[] .. A_{512} = A_{511}[]` RHS union with `512` `Base`
    //    descendants sharing one `Rc<NominalDimCone>` (#146):
    {
        const DIMS: usize = 512;
        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
        let base_cid = push_arkts_class(&mut m, "Lpkg/DimBase;", "DimBase");
        m.classes[base_cid.index()].super_class = Some(obj_cid);
        let unrel_cid = push_arkts_class(&mut m, "Lpkg/DimUnrel;", "DimUnrel");
        m.classes[unrel_cid.index()].super_class = Some(obj_cid);

        let mut desc_cids = Vec::with_capacity(DIMS);
        for i in 0..DIMS {
            let c = push_arkts_class(&mut m, &format!("Lpkg/DimChild{i};"), "DimChild");
            m.classes[c.index()].super_class = Some(base_cid);
            desc_cids.push(c);
        }

        let mut base_dims = Vec::with_capacity(DIMS);
        let mut prev_b = base_cid;
        for d in 1..=DIMS {
            let a = push_arkts_class(&mut m, &format!("Lsyn/DimBaseArr{d};"), "DimBaseArr");
            m.classes[a.index()].static_type = StaticClassType::FixedArray {
                elem: Ty::Static(StaticTy::Reference(prev_b)),
            };
            base_dims.push(a);
            prev_b = a;
        }

        let mut child_dims = Vec::with_capacity(DIMS);
        let mut prev_c = desc_cids[DIMS - 1];
        for d in 1..=DIMS {
            let ca = push_arkts_class(&mut m, &format!("Lsyn/DimChildArr{d};"), "DimChildArr");
            m.classes[ca.index()].static_type = StaticClassType::FixedArray {
                elem: Ty::Static(StaticTy::Reference(prev_c)),
            };
            child_dims.push(ca);
            prev_c = ca;
        }

        let mut prev_u = unrel_cid;
        for d in 1..=64usize {
            let ua = push_arkts_class(&mut m, &format!("Lsyn/DimUnrelArr{d};"), "DimUnrelArr");
            m.classes[ua.index()].static_type = StaticClassType::FixedArray {
                elem: Ty::Static(StaticTy::Reference(prev_u)),
            };
            prev_u = ua;
        }

        let rhs_512 = push_arkts_class(&mut m, "Lsyn/RhsDimBase512;", "RhsDimBase512");
        m.classes[rhs_512.index()].static_type = StaticClassType::Union {
            members: base_dims
                .iter()
                .rev()
                .map(|&a| Ty::Static(StaticTy::Reference(a)))
                .collect(),
        };
        let lhs_512 = push_arkts_class(&mut m, "Lsyn/LhsDimChild512;", "LhsDimChild512");
        m.classes[lhs_512.index()].static_type = StaticClassType::Union {
            members: child_dims
                .iter()
                .map(|&ca| Ty::Static(StaticTy::Reference(ca)))
                .collect(),
        };

        let rep = verify_module(&m);
        assert!(
            rep.is_ok(),
            "512-dimension cone fixture must verify: {:?}",
            rep.errors
        );

        let types = StaticTypeIndex::build(&m);
        assert!(types.is_class_subtype(child_dims[0], rhs_512, ArrayVariance::Covariant));
        assert!(types.is_class_subtype(lhs_512, rhs_512, ArrayVariance::Covariant));
        assert!(!types.is_class_subtype(prev_u, rhs_512, ArrayVariance::Covariant));
    }
}

#[test]
fn canonical_representative_deduplicates_512_arm_union_aliases_and_defensive_inline_array_union() {
    // 1. `1` explicit `512`-arm `Union` + `512` default-shaped `EXTERNAL` aliases sharing its
    //    descriptor must take `O(P + N)` heap memory instead of `O(P * N)` (#146):
    {
        const ARMS: usize = 512;
        const ALIASES: usize = 512;

        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
        let mut arm_cids = Vec::with_capacity(ARMS);
        for i in 0..ARMS {
            let c = push_arkts_class(&mut m, &format!("Lpkg/UArm{i};"), "UArm");
            m.classes[c.index()].super_class = Some(obj_cid);
            arm_cids.push(c);
        }

        let mut aliases = Vec::with_capacity(ALIASES);
        for _ in 0..ALIASES {
            let al = push_arkts_class(&mut m, "Lsyn/SharedWideUnion;", "SharedWideUnion");
            m.classes[al.index()].modifiers = Modifiers::EXTERNAL;
            aliases.push(al);
        }

        let u_def = push_arkts_class(&mut m, "Lsyn/SharedWideUnion;", "SharedWideUnion");
        m.classes[u_def.index()].static_type = StaticClassType::Union {
            members: arm_cids
                .iter()
                .map(|&c| Ty::Static(StaticTy::Reference(c)))
                .collect(),
        };

        let rep = verify_module(&m);
        assert!(
            rep.is_ok(),
            "512-arm union + 512 external aliases must verify cleanly: {:?}",
            rep.errors
        );

        let types = StaticTypeIndex::build(&m);
        let heap = types.approx_heap_bytes();
        // `512 * 512 * size_of::<Ty>()` alone would exceed `6.2 MiB`; deduplicated `O(P + N)`
        // storage across ~1,026 classes (incl. `SmallDag` bitset matrix) is `< 768 KiB`.
        assert!(
            heap < 768 * 1024,
            "expected O(P + N) approx_heap_bytes (< 768 KiB) for 512-arm union + 512 aliases, got {heap} B"
        );
        let canon_ty = types.class_type(u_def).unwrap();
        for &al in &aliases {
            assert_eq!(types.class_type(al), Some(canon_ty));
        }
        assert!(types.is_class_subtype(arm_cids[0], aliases[0], ArrayVariance::Covariant));
        assert!(types.is_class_subtype(
            arm_cids[ARMS - 1],
            aliases[ALIASES - 1],
            ArrayVariance::Covariant
        ));
    }

    // 2. Dedicated defensive malformed-IR test: `FixedArray { elem: Ty::Union(512 arms) }`
    //    rejected by `verify_module` with `VerifyErrorKind::InvalidStaticClassType`, while
    //    `StaticTypeIndex` handles 64 nested outer dimensions safely without panicking or
    //    cloning 64 copies of the 512-arm `Ty::Union` (#146):
    {
        const ARMS: usize = 512;
        const DIMS: usize = 64;

        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
        let mut parents = Vec::with_capacity(ARMS);
        for i in 0..ARMS {
            let p = push_arkts_class(&mut m, &format!("Lpkg/DefP{i};"), "DefP");
            m.classes[p.index()].super_class = Some(obj_cid);
            parents.push(p);
        }
        let child0 = push_arkts_class(&mut m, "Lpkg/DefC0;", "DefC0");
        m.classes[child0.index()].super_class = Some(parents[0]);

        let inline_u = Ty::union(
            parents
                .iter()
                .map(|&p| Ty::Static(StaticTy::Reference(p)))
                .collect::<Vec<_>>(),
        );
        let a1 = push_arkts_class(&mut m, "Lsyn/MalformedInlineUnionArr1;", "BadArr1");
        m.classes[a1.index()].static_type = StaticClassType::FixedArray {
            elem: inline_u.clone(),
        };
        let mut top_bad_arr = a1;
        for d in 2..=DIMS {
            let next = push_arkts_class(&mut m, &format!("Lsyn/BadArr{d};"), "BadArr");
            m.classes[next.index()].static_type = StaticClassType::FixedArray {
                elem: Ty::Static(StaticTy::Reference(top_bad_arr)),
            };
            top_bad_arr = next;
        }

        let mut top_child_arr = child0;
        for d in 1..=DIMS {
            let ca = push_arkts_class(&mut m, &format!("Lsyn/DefC0Arr{d};"), "DefC0Arr");
            m.classes[ca.index()].static_type = StaticClassType::FixedArray {
                elem: Ty::Static(StaticTy::Reference(top_child_arr)),
            };
            top_child_arr = ca;
        }

        let rep = verify_module(&m);
        assert!(
            rep.errors.iter().any(|e| matches!(
                e.kind,
                VerifyErrorKind::InvalidStaticClassType { class, .. } if class == a1
            )),
            "expected InvalidStaticClassType for FixedArray {{ elem: Ty::Union }}, got: {:?}",
            rep.errors
        );

        let types = StaticTypeIndex::build(&m);
        assert_eq!(
            types.fixed_array_dims(top_bad_arr),
            Some(ArrayDimInfo {
                dimensions: DIMS as u32,
                leaf_elem: inline_u,
            })
        );
        assert!(types.is_class_subtype(top_child_arr, top_bad_arr, ArrayVariance::Covariant));
        // `64 * 512 * size_of::<Ty>()` would be `~786 KiB` in `fixed_array_peeled` alone;
        // deduplicated `PeeledFixedArray` handles keep total index heap `< 256 KiB`.
        assert!(
            types.approx_heap_bytes() < 256 * 1024,
            "expected deduplicated peeled array leaf storage (< 256 KiB), got {} B",
            types.approx_heap_bytes()
        );
    }
}

#[test]
fn erasure_bridge_forensic_sig_none_private_ancestor_filter_subtypes_and_array_whitespace() {
    // 1. Reject ASCII whitespace inside array nominal element descriptors (#146):
    for bad_desc in [
        &b"[Lpkg/A B;"[..],
        &b"[[Lpkg/A\tB;"[..],
        &b"[Lpkg/A\nB;"[..],
        &b"{U[Lpkg/A B;I}"[..],
        &b"{UI,[Lpkg/A B;}"[..],
        &b"L{U[Lpkg/A\rB;};"[..],
    ] {
        assert_eq!(
            collect_static_descriptor_component_spans(bad_desc),
            None,
            "whitespace-bearing array nominal descriptor {:?} must be rejected",
            String::from_utf8_lossy(bad_desc)
        );
        assert_eq!(
            classify_static_descriptor_bytes(bad_desc, None, false, |_| Some(ClassId::new(0))),
            StaticClassType::Nominal(StaticNominalRole::Regular)
        );
    }

    // 2. `verify_static_erasure_bridge` rejects forensic `sig: None`, `return_ty: None`,
    //    and `Modifiers::PRIVATE` ancestor methods, while accepting valid override bridges
    //    and matching `filter_class_subtypes_of` on `> 2,048`-SCC `LargeDag` (#146):
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let animal_cid = push_arkts_class(&mut m, "Lpkg/BrAnimal;", "BrAnimal");
    m.classes[animal_cid.index()].super_class = Some(obj_cid);
    let dog_cid = push_arkts_class(&mut m, "Lpkg/BrDog;", "BrDog");
    m.classes[dog_cid.index()].super_class = Some(animal_cid);

    let obj_ty = Ty::Static(StaticTy::Reference(obj_cid));
    let animal_ty = Ty::Static(StaticTy::Reference(animal_cid));
    let dog_ty = Ty::Static(StaticTy::Reference(dog_cid));
    let void_ty = Ty::Static(StaticTy::Void);

    // (a) External ancestor with forensic `sig: None` stub `feed`:
    let ext_forensic_base = push_arkts_class(&mut m, "Lpkg/ExtForensicBase;", "ExtForensicBase");
    m.classes[ext_forensic_base.index()].modifiers = Modifiers::PUBLIC | Modifiers::EXTERNAL;
    {
        let sym = m.sym.intern("feed");
        let fd = FunctionData::with_dialect_and_modifiers(
            ext_forensic_base,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::EXTERNAL,
        );
        assert!(fd.sig.is_none());
        let fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(fd);
        m.classes[ext_forensic_base.index()].methods.push(fid);
    }
    let sub_forensic = push_arkts_class(&mut m, "Lpkg/SubForensic;", "SubForensic");
    m.classes[sub_forensic.index()].super_class = Some(ext_forensic_base);

    // (b) Ancestor with `Modifiers::PRIVATE` `feed(Base, Object) -> void`:
    let priv_base = push_arkts_class(&mut m, "Lpkg/PrivBase;", "PrivBase");
    m.classes[priv_base.index()].super_class = Some(obj_cid);
    {
        let sym = m.sym.intern("feed");
        let priv_base_ty = Ty::Static(StaticTy::Reference(priv_base));
        let mut b = FuncBuilder::in_class(
            &mut m,
            priv_base,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            FrameAbi::for_static_arkts(false),
            &[priv_base_ty.clone(), obj_ty.clone()],
        );
        b.set_modifiers(Modifiers::PRIVATE);
        b.set_sig(Some(Signature {
            return_ty: Some(void_ty.clone()),
            param_tys: vec![priv_base_ty, obj_ty.clone()],
        }));
        b.ret(None);
        let _ = b.finish();
    }
    let sub_priv = push_arkts_class(&mut m, "Lpkg/SubPriv;", "SubPriv");
    m.classes[sub_priv.index()].super_class = Some(priv_base);

    // (c) Ancestor with `sig.return_ty == None`:
    let no_ret_base = push_arkts_class(&mut m, "Lpkg/NoRetBase;", "NoRetBase");
    m.classes[no_ret_base.index()].modifiers = Modifiers::PUBLIC | Modifiers::EXTERNAL;
    {
        let sym = m.sym.intern("feed");
        let no_ret_base_ty = Ty::Static(StaticTy::Reference(no_ret_base));
        let mut fd = FunctionData::with_dialect_and_modifiers(
            no_ret_base,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::EXTERNAL,
        );
        fd.sig = Some(Signature {
            return_ty: None,
            param_tys: vec![no_ret_base_ty, obj_ty.clone()],
        });
        let fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(fd);
        m.classes[no_ret_base.index()].methods.push(fid);
    }
    let sub_no_ret = push_arkts_class(&mut m, "Lpkg/SubNoRet;", "SubNoRet");
    m.classes[sub_no_ret.index()].super_class = Some(no_ret_base);

    // (d) Valid ancestor `ValidBase.feed(ValidBase, Object) -> void` + `> 2,048` nominal SCCs (`LargeDag`):
    let valid_base = push_arkts_class(&mut m, "Lpkg/ValidBase;", "ValidBase");
    m.classes[valid_base.index()].super_class = Some(obj_cid);
    {
        let sym = m.sym.intern("feed");
        let valid_base_ty = Ty::Static(StaticTy::Reference(valid_base));
        let mut fd = FunctionData::with_dialect_and_modifiers(
            valid_base,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::ABSTRACT,
        );
        fd.sig = Some(Signature {
            return_ty: Some(void_ty.clone()),
            param_tys: vec![valid_base_ty, obj_ty.clone()],
        });
        let fid = FuncId::new(m.functions.len() as u32);
        m.functions.push(fd);
        m.classes[valid_base.index()].methods.push(fid);
    }
    let sub_valid = push_arkts_class(&mut m, "Lpkg/SubValid;", "SubValid");
    m.classes[sub_valid.index()].super_class = Some(valid_base);

    let build_pair =
        |m: &mut Module, owner: ClassId, in_ty: &Ty, with_bridge_sig: bool| -> (FuncId, FuncId) {
            let owner_ty = Ty::Static(StaticTy::Reference(owner));
            let sym = m.sym.intern("feed");

            let mut target_b = FuncBuilder::in_class(
                m,
                owner,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[owner_ty.clone(), dog_ty.clone()],
            );
            target_b.set_modifiers(Modifiers::PUBLIC);
            target_b.set_sig(Some(Signature {
                return_ty: Some(void_ty.clone()),
                param_tys: vec![owner_ty.clone(), dog_ty.clone()],
            }));
            target_b.ret(None);
            let target_fid = target_b.finish();

            let mut bridge_b = FuncBuilder::in_class(
                m,
                owner,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(false),
                &[owner_ty.clone(), in_ty.clone()],
            );
            bridge_b.set_modifiers(Modifiers::PUBLIC);
            if with_bridge_sig {
                bridge_b.set_sig(Some(Signature {
                    return_ty: Some(void_ty.clone()),
                    param_tys: vec![owner_ty, in_ty.clone()],
                }));
            }
            let p_this = bridge_b.param(0).unwrap();
            let p_in = bridge_b.param(1).unwrap();
            let as_dog = bridge_b.check_cast(p_in, dog_cid, false);
            let _ = bridge_b.call_virt(target_fid, p_this, [as_dog]);
            bridge_b.ret(None);
            let bridge_fid = bridge_b.finish();
            (bridge_fid, target_fid)
        };

    let (neg_forensic_animal, _) = build_pair(&mut m, sub_forensic, &animal_ty, true);
    let (neg_forensic_obj, _) = build_pair(&mut m, sub_forensic, &obj_ty, true);
    let (neg_priv_anc, _) = build_pair(&mut m, sub_priv, &obj_ty, true);
    let (neg_no_ret_anc, _) = build_pair(&mut m, sub_no_ret, &obj_ty, true);
    let (neg_no_sig_bridge, _) = build_pair(&mut m, sub_valid, &obj_ty, false);
    let (pos_valid_large_dag, pos_valid_target) = build_pair(&mut m, sub_valid, &obj_ty, true);

    // Populate > 2,048 nominal SCCs (`2,200` classes across `animal_cid`, `valid_base`, and `obj_cid`):
    let mut filter_cands = vec![
        obj_cid, animal_cid, dog_cid, valid_base, sub_valid, priv_base, sub_priv,
    ];
    for idx in 0..2_150usize {
        let c = push_arkts_class(&mut m, &format!("Lpkg/LargeNode{idx};"), "LargeNode");
        m.classes[c.index()].super_class = Some(match idx % 3 {
            0 => animal_cid,
            1 => valid_base,
            _ => obj_cid,
        });
        if idx < 600 {
            filter_cands.push(c);
        }
    }
    let arr_dog = push_arkts_class(&mut m, "[Lpkg/BrDog;", "[BrDog");
    let prim_i32_stub = push_arkts_class(&mut m, "i32", "i32");
    m.classes[prim_i32_stub.index()].modifiers = Modifiers::EXTERNAL;
    let u_dogs = push_arkts_class(&mut m, "Lsyn/UDogAndSub;", "UDogAndSub");
    m.classes[u_dogs.index()].static_type = StaticClassType::Union {
        members: Box::new([
            Ty::Static(StaticTy::Reference(dog_cid)),
            Ty::Static(StaticTy::Reference(filter_cands[7])),
        ]),
    };
    let u_animal_or_valid = push_arkts_class(&mut m, "Lsyn/UAnimalOrValid;", "UAnimalOrValid");
    m.classes[u_animal_or_valid.index()].static_type = StaticClassType::Union {
        members: Box::new([
            Ty::Static(StaticTy::Reference(animal_cid)),
            Ty::Static(StaticTy::Reference(valid_base)),
        ]),
    };
    filter_cands.extend([
        arr_dog,
        prim_i32_stub,
        u_dogs,
        u_animal_or_valid,
        ClassId::new(999_999),
    ]);

    let rep = verify_module(&m);
    assert!(
        rep.is_ok(),
        "LargeDag bridge & cone filter fixture must verify: {:?}",
        rep.errors
    );

    let types = StaticTypeIndex::build(&m);
    for neg in [
        neg_forensic_animal,
        neg_forensic_obj,
        neg_priv_anc,
        neg_no_ret_anc,
        neg_no_sig_bridge,
    ] {
        assert_eq!(
            verify_static_erasure_bridge(&m, &types, neg),
            None,
            "expected None for rejected bridge candidate {neg}"
        );
    }
    assert_eq!(
        verify_static_erasure_bridge(&m, &types, pos_valid_large_dag),
        Some(VerifiedStaticErasureBridge {
            target_func: pos_valid_target,
        })
    );

    // 3. `filter_class_subtypes_of` parity on `LargeDag` for `<= 8` and `> 8` candidates (#146):
    assert_eq!(
        types.filter_class_subtypes_of(&[], animal_cid, ArrayVariance::Covariant),
        Vec::<bool>::new()
    );
    for sup in [
        animal_cid,
        valid_base,
        obj_cid,
        u_animal_or_valid,
        arr_dog,
        prim_i32_stub,
        ClassId::new(999_999),
    ] {
        for slice in [&filter_cands[..6], filter_cands.as_slice()] {
            let got = types.filter_class_subtypes_of(slice, sup, ArrayVariance::Covariant);
            let expected: Vec<bool> = slice
                .iter()
                .map(|&c| types.is_class_subtype(c, sup, ArrayVariance::Covariant))
                .collect();
            assert_eq!(
                got, expected,
                "filter_class_subtypes_of mismatch for sup={sup}"
            );
        }
    }
}

#[test]
fn mixed_raw_mutf8_and_normalized_utf8_union_descriptor_resolves_all_component_arms() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    // Arm 1: interned as normalized UTF-8 `"Lpkg/\0;"` (matches `0xC0 0x80` in raw MUTF-8):
    let nul_cls = push_arkts_class(&mut m, "Lpkg/\0;", "NulClass");

    // Arm 2: interned via raw MUTF-8 with a lone surrogate `0xED 0xA0 0x80` (`U+D800`):
    let lone_desc = m.sym.intern_raw_mutf8(b"Lpkg/\xED\xA0\x80;");
    let lone_name = m.sym.intern("LoneSurrogateClass");
    let mut lone_cls_data = ClassData::new(lone_desc, lone_name);
    lone_cls_data.source_lang = SourceLang::ArkTS;
    lone_cls_data.modifiers = Modifiers::EXTERNAL;
    let lone_cls = ClassId::new(m.classes.len() as u32);
    m.classes.push(lone_cls_data);

    // Arm 3 (supplemental check): normalized 4-byte UTF-8 `"Lpkg/\u{1F600};"` vs 6-byte CESU-8 pair:
    let astral_cls = push_arkts_class(&mut m, "Lpkg/\u{1F600};", "AstralClass");

    // Default-shaped external union stub carrying raw MUTF-8 `b"{ULpkg/\xC0\x80;Lpkg/\xED\xA0\x80;}"`:
    let union_desc = m
        .sym
        .intern_raw_mutf8(b"{ULpkg/\xC0\x80;Lpkg/\xED\xA0\x80;}");
    let union_name = m.sym.intern("MixedMutf8Union");
    let mut union_cls_data = ClassData::new(union_desc, union_name);
    union_cls_data.source_lang = SourceLang::ArkTS;
    union_cls_data.modifiers = Modifiers::EXTERNAL;
    let union_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(union_cls_data);

    // Also test a raw union combining `0xC0 0x80`, 6-byte CESU-8 surrogate pair, and lone surrogate:
    let union3_desc = m
        .sym
        .intern_raw_mutf8(b"{ULpkg/\xC0\x80;Lpkg/\xED\xA0\xBD\xED\xB8\x80;Lpkg/\xED\xA0\x80;}");
    let mut union3_cls_data = ClassData::new(union3_desc, union_name);
    union3_cls_data.source_lang = SourceLang::ArkTS;
    union3_cls_data.modifiers = Modifiers::EXTERNAL;
    let union3_cid = ClassId::new(m.classes.len() as u32);
    m.classes.push(union3_cls_data);

    let rep = verify_module(&m);
    assert!(
        rep.is_ok(),
        "mixed raw-MUTF-8 / normalized-UTF-8 union fixture must verify: {:?}",
        rep.errors
    );

    let types = StaticTypeIndex::build(&m);
    assert_eq!(
        types.class_type(union_cid),
        Some(&StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(nul_cls)),
                Ty::Static(StaticTy::Reference(lone_cls)),
            ]),
        })
    );
    assert_eq!(
        types.class_type(union3_cid),
        Some(&StaticClassType::Union {
            members: Box::new([
                Ty::Static(StaticTy::Reference(nul_cls)),
                Ty::Static(StaticTy::Reference(astral_cls)),
                Ty::Static(StaticTy::Reference(lone_cls)),
            ]),
        })
    );
}

#[test]
fn large_dag_512_arm_overflow_common_ancestor_array_union_coverage() {
    // `> 2,048`-SCC `LargeDag` with `N = 512` left union arms `C_0..C_{511}` sharing a common
    // ancestor `CommonA` that implements `512` unrelated provider interfaces `P_0..P_{511}`,
    // plus a private provider `Q_i` per `C_i` (`#146`):
    const N: usize = 512;

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");

    let mut p_ifaces = Vec::with_capacity(N);
    let mut p_arrs = Vec::with_capacity(N);
    let mut q_ifaces = Vec::with_capacity(N);
    let mut q_arrs = Vec::with_capacity(N);

    for i in 0..N {
        let p = push_arkts_class(&mut m, &format!("Lpkg/OvP{i};"), "OvP");
        m.classes[p.index()].modifiers |= Modifiers::INTERFACE;
        let pa = push_arkts_class(&mut m, &format!("[Lpkg/OvP{i};"), "[OvP");
        p_ifaces.push(p);
        p_arrs.push(pa);

        let q = push_arkts_class(&mut m, &format!("Lpkg/OvQ{i};"), "OvQ");
        m.classes[q.index()].modifiers |= Modifiers::INTERFACE;
        let qa = push_arkts_class(&mut m, &format!("[Lpkg/OvQ{i};"), "[OvQ");
        q_ifaces.push(q);
        q_arrs.push(qa);
    }

    let common_a = push_arkts_class(&mut m, "Lpkg/OvCommonA;", "OvCommonA");
    m.classes[common_a.index()].super_class = Some(obj_cid);
    m.classes[common_a.index()]
        .interfaces
        .extend_from_slice(&p_ifaces);

    // Extra partial shared interfaces `MultiHub0`, `MultiHub1` so a multi-core
    // positive variant exercises `core_nodes.len() > 2` (64-arm bit-parallel OR):
    let hub0 = push_arkts_class(&mut m, "Lpkg/OvHub0;", "OvHub0");
    m.classes[hub0.index()].modifiers |= Modifiers::INTERFACE;
    m.classes[hub0.index()].interfaces.push(q_ifaces[0]);
    let hub1 = push_arkts_class(&mut m, "Lpkg/OvHub1;", "OvHub1");
    m.classes[hub1.index()].modifiers |= Modifiers::INTERFACE;
    m.classes[hub1.index()].interfaces.push(q_ifaces[1]);

    let mut c_arms = Vec::with_capacity(N);
    let mut c_multi_core_arms = Vec::with_capacity(N);
    for (i, &q_iface) in q_ifaces.iter().enumerate() {
        let c = push_arkts_class(&mut m, &format!("Lpkg/OvC{i};"), "OvC");
        m.classes[c.index()].super_class = Some(common_a);
        m.classes[c.index()].interfaces.push(q_iface);
        c_arms.push(c);

        let cm = push_arkts_class(&mut m, &format!("Lpkg/OvCM{i};"), "OvCM");
        m.classes[cm.index()].super_class = Some(common_a);
        m.classes[cm.index()].interfaces.push(q_iface);
        if i < 4 {
            m.classes[cm.index()].interfaces.push(hub0);
        } else if i < 8 {
            m.classes[cm.index()].interfaces.push(hub1);
        }
        c_multi_core_arms.push(cm);
    }

    // Negative `C_{511}` variants omitting `CommonA`:
    // (a) Single private provider `Q_{511}`:
    let c_omit_single = push_arkts_class(&mut m, "Lpkg/OvCOmitSingle;", "OvCOmitSingle");
    m.classes[c_omit_single.index()].super_class = Some(obj_cid);
    m.classes[c_omit_single.index()]
        .interfaces
        .push(q_ifaces[N - 1]);

    // (b) `>= 3` providers `{Q_0, Q_1, Q_{511}}` so every arm in the 512-arm union overflows
    //     `Top2Providers` (`best_pivot == None`):
    let c_omit_overflow = push_arkts_class(&mut m, "Lpkg/OvCOmitOverflow;", "OvCOmitOverflow");
    m.classes[c_omit_overflow.index()].super_class = Some(obj_cid);
    m.classes[c_omit_overflow.index()].interfaces.extend([
        q_ifaces[0],
        q_ifaces[1],
        q_ifaces[N - 1],
    ]);

    // Ensure `> 2,048` condensed nominal SCCs (`LargeDag`):
    for pad in 0..300usize {
        let p = push_arkts_class(&mut m, &format!("Lpkg/OvPad{pad};"), "OvPad");
        m.classes[p.index()].super_class = Some(obj_cid);
    }

    let make_union_arr = |m: &mut Module, tag: &str, arms: &[ClassId]| -> ClassId {
        let u = push_arkts_class(m, &format!("Lsyn/OvU{tag};"), "OvU");
        m.classes[u.index()].static_type = StaticClassType::Union {
            members: arms
                .iter()
                .map(|&cid| Ty::Static(StaticTy::Reference(cid)))
                .collect(),
        };
        let a = push_arkts_class(m, &format!("Lsyn/OvArr{tag};"), "OvArr");
        m.classes[a.index()].static_type = StaticClassType::FixedArray {
            elem: Ty::Static(StaticTy::Reference(u)),
        };
        a
    };

    let lhs_pos = make_union_arr(&mut m, "Pos512", &c_arms);
    let lhs_multi_core_pos = make_union_arr(&mut m, "MultiCorePos512", &c_multi_core_arms);

    let mut neg_single_arms = c_arms.clone();
    neg_single_arms[N - 1] = c_omit_single;
    let lhs_neg_single = make_union_arr(&mut m, "NegSingle512", &neg_single_arms);

    let mut neg_overflow_arms = c_arms.clone();
    neg_overflow_arms[N - 1] = c_omit_overflow;
    let lhs_neg_overflow = make_union_arr(&mut m, "NegOverflow512", &neg_overflow_arms);

    let rhs_pq_arrs = push_arkts_class(&mut m, "Lsyn/OvRhsPqArrs;", "OvRhsPqArrs");
    m.classes[rhs_pq_arrs.index()].static_type = StaticClassType::Union {
        members: p_arrs
            .iter()
            .chain(q_arrs.iter())
            .map(|&a| Ty::Static(StaticTy::Reference(a)))
            .collect(),
    };

    let rep = verify_module(&m);
    assert!(
        rep.is_ok(),
        "LargeDag 512-arm overflow array-union fixture must verify: {:?}",
        rep.errors
    );

    let types = StaticTypeIndex::build(&m);

    // `(C_0 | ... | C_{511})[] <: (P_0[] | ... | P_{511}[] | Q_0[] | ... | Q_{511}[])`:
    assert!(types.is_class_subtype(lhs_pos, rhs_pq_arrs, ArrayVariance::Covariant));
    assert!(!types.is_class_subtype(lhs_pos, rhs_pq_arrs, ArrayVariance::Invariant));

    // Multi-core (`core_nodes.len() > 2`) 64-arm bit-parallel positive check:
    assert!(types.is_class_subtype(lhs_multi_core_pos, rhs_pq_arrs, ArrayVariance::Covariant));

    // Negative variants where `C_{511}` omits `CommonA`:
    assert!(!types.is_class_subtype(lhs_neg_single, rhs_pq_arrs, ArrayVariance::Covariant));
    assert!(!types.is_class_subtype(lhs_neg_overflow, rhs_pq_arrs, ArrayVariance::Covariant));
}

#[test]
fn retain_maximally_specific_candidates_512_interfaces_diamond_and_same_scc_pairs() {
    // Collective `O(V_anc + E_anc)` maximally-specific candidate filtering on a
    // `> 2,048`-SCC `LargeDag` (`#146`):
    const N_UNREL: usize = 512;

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let obj_cid = push_arkts_class(&mut m, "Lstd/core/Object;", "Object");
    let null_cid = push_arkts_class(&mut m, "Lstd/core/Null;", "Null");

    // 512 unrelated interfaces + 1D arrays `[UnrelI{i};`:
    let mut unrel_ifaces = Vec::with_capacity(N_UNREL);
    let mut unrel_arrs = Vec::with_capacity(N_UNREL);
    for i in 0..N_UNREL {
        let iface = push_arkts_class(&mut m, &format!("Lpkg/UnrelI{i};"), "UnrelI");
        m.classes[iface.index()].modifiers |= Modifiers::INTERFACE;
        let arr = push_arkts_class(&mut m, &format!("[Lpkg/UnrelI{i};"), "[UnrelI");
        unrel_ifaces.push(iface);
        unrel_arrs.push(arr);
    }

    // Diamond interface hierarchy: `SubI <: {LeftI, RightI} <: BaseI`:
    let base_i = push_arkts_class(&mut m, "Lpkg/BaseI;", "BaseI");
    m.classes[base_i.index()].modifiers |= Modifiers::INTERFACE;
    let left_i = push_arkts_class(&mut m, "Lpkg/LeftI;", "LeftI");
    m.classes[left_i.index()].modifiers |= Modifiers::INTERFACE;
    m.classes[left_i.index()].interfaces.push(base_i);
    let right_i = push_arkts_class(&mut m, "Lpkg/RightI;", "RightI");
    m.classes[right_i.index()].modifiers |= Modifiers::INTERFACE;
    m.classes[right_i.index()].interfaces.push(base_i);
    let sub_i = push_arkts_class(&mut m, "Lpkg/SubI;", "SubI");
    m.classes[sub_i.index()].modifiers |= Modifiers::INTERFACE;
    m.classes[sub_i.index()]
        .interfaces
        .extend([left_i, right_i]);

    let arr_base_i = push_arkts_class(&mut m, "[Lpkg/BaseI;", "[BaseI");
    let arr_sub_i = push_arkts_class(&mut m, "[Lpkg/SubI;", "[SubI");
    let arr_obj = push_arkts_class(&mut m, "[Lstd/core/Object;", "[Object");
    let arr_i32 = push_arkts_class(&mut m, "[I", "[I");
    let arr_u32 = push_arkts_class(&mut m, "[U", "[U");
    let prim_i32_reflect = push_arkts_class(&mut m, "i32", "i32");
    m.classes[prim_i32_reflect.index()].modifiers = Modifiers::EXTERNAL;

    // Duplicate-descriptor alias pair (`DupDef` and external stub `DupAlias` share descriptor):
    let dup_def = push_arkts_class(&mut m, "Lpkg/DupIface;", "DupIface");
    m.classes[dup_def.index()].modifiers |= Modifiers::INTERFACE;
    let dup_alias = push_arkts_class(&mut m, "Lpkg/DupIface;", "DupIfaceStub");
    m.classes[dup_alias.index()].modifiers = Modifiers::EXTERNAL | Modifiers::INTERFACE;

    // Union `{ULeftI, RightI}` (`<: BaseI`, and shadowed by `SubI` when `SubI` is present):
    let u_left_right = push_arkts_class(&mut m, "Lsyn/ULeftRight;", "ULeftRight");
    m.classes[u_left_right.index()].static_type = StaticClassType::Union {
        members: Box::new([
            Ty::Static(StaticTy::Reference(left_i)),
            Ty::Static(StaticTy::Reference(right_i)),
        ]),
    };

    // Pad nominal SCCs past 2,048 (`LargeDag`):
    for pad in 0..1_700usize {
        let p = push_arkts_class(&mut m, &format!("Lpkg/MaxSpecPad{pad};"), "MaxSpecPad");
        m.classes[p.index()].super_class = Some(obj_cid);
    }

    let rep = verify_module(&m);
    assert!(
        rep.is_ok(),
        "LargeDag retain_maximally_specific_candidates fixture must verify: {:?}",
        rep.errors
    );

    // Build a second unverified cyclic clone adding a 2-node mutual nominal cycle `CycA <-> CycB`
    // to verify same-SCC cycle retention as well:
    let mut m_with_cycle = m.clone();
    let cyc_a = push_arkts_class(&mut m_with_cycle, "Lpkg/MaxCycA;", "MaxCycA");
    let cyc_b = push_arkts_class(&mut m_with_cycle, "Lpkg/MaxCycB;", "MaxCycB");
    m_with_cycle.classes[cyc_a.index()].super_class = Some(cyc_b);
    m_with_cycle.classes[cyc_b.index()].super_class = Some(cyc_a);

    let types = StaticTypeIndex::build(&m);
    let cyc_types = StaticTypeIndex::build(&m_with_cycle);

    // 1. Empty and singleton inputs:
    assert_eq!(
        types.retain_maximally_specific_candidates::<u32>(&[], ArrayVariance::Covariant),
        Vec::<(ClassId, u32)>::new()
    );
    assert_eq!(
        types.retain_maximally_specific_candidates(&[(sub_i, 7u32)], ArrayVariance::Covariant),
        vec![(sub_i, 7u32)]
    );

    // 2. `512` unrelated interfaces on `> 2,048`-SCC `LargeDag`: all `512` retained in encounter order!
    let unrel_512: Vec<(ClassId, u32)> = unrel_ifaces
        .iter()
        .enumerate()
        .map(|(idx, &cid)| (cid, idx as u32))
        .collect();
    assert_eq!(
        types.retain_maximally_specific_candidates(&unrel_512, ArrayVariance::Covariant),
        unrel_512
    );

    // 3. Diamond sub-interface shadowing (`SubI <: {LeftI, RightI} <: BaseI` + `ObjectRoot`):
    //    Both small (`<= 8`) and large (`> 8`, mixed with all `512` unrelated interfaces) batches
    //    retain ONLY `SubI` from the diamond (and drop `ObjectRoot`), preserving encounter order.
    let small_diamond = [
        (base_i, 1u32),
        (left_i, 2u32),
        (sub_i, 3u32),
        (right_i, 4u32),
        (obj_cid, 5u32),
    ];
    assert_eq!(
        types.retain_maximally_specific_candidates(&small_diamond, ArrayVariance::Covariant),
        vec![(sub_i, 3u32)]
    );

    let mut large_diamond = vec![(obj_cid, 1000u32), (base_i, 1001u32), (left_i, 1002u32)];
    large_diamond.extend_from_slice(&unrel_512);
    large_diamond.push((sub_i, 1003u32));
    large_diamond.push((right_i, 1004u32));

    let mut expected_large_diamond = unrel_512.clone();
    expected_large_diamond.push((sub_i, 1003u32));
    assert_eq!(
        types.retain_maximally_specific_candidates(&large_diamond, ArrayVariance::Covariant),
        expected_large_diamond
    );

    // 4. Same-SCC (`CycA <-> CycB`) and duplicate-descriptor (`DupDef`, `DupAlias`) pairs:
    //    Neither is a strict proper subtype of the other, so BOTH are retained in `<= 8` and `> 8`!
    let small_same_scc = [
        (cyc_a, 10u32),
        (dup_def, 20u32),
        (cyc_b, 30u32),
        (dup_alias, 40u32),
    ];
    assert_eq!(
        cyc_types.retain_maximally_specific_candidates(&small_same_scc, ArrayVariance::Covariant),
        small_same_scc
    );

    let mut large_same_scc = vec![(cyc_a, 10u32), (dup_def, 20u32)];
    large_same_scc.extend_from_slice(&unrel_512[..16]);
    large_same_scc.extend([(cyc_b, 30u32), (dup_alias, 40u32), (obj_cid, 50u32)]);
    let got_large_same_scc =
        cyc_types.retain_maximally_specific_candidates(&large_same_scc, ArrayVariance::Covariant);
    let expected_same_scc: Vec<(ClassId, u32)> = large_same_scc
        .iter()
        .copied()
        .filter(|&(c, _)| c != obj_cid)
        .collect();
    assert_eq!(got_large_same_scc, expected_same_scc);

    // 5. Collective `> 8` FixedArray batch (`512` `[UnrelI` + `[BaseI` + `[SubI` + `[Object`):
    let mut large_arrays: Vec<(ClassId, u32)> =
        vec![(arr_obj, 900u32), (arr_base_i, 901u32), (arr_sub_i, 902u32)];
    for (idx, &a) in unrel_arrs.iter().enumerate() {
        large_arrays.push((a, idx as u32));
    }
    let got_cov_arrays =
        types.retain_maximally_specific_candidates(&large_arrays, ArrayVariance::Covariant);
    let mut expected_cov_arrays = vec![(arr_sub_i, 902u32)];
    for (idx, &a) in unrel_arrs.iter().enumerate() {
        expected_cov_arrays.push((a, idx as u32));
    }
    assert_eq!(got_cov_arrays, expected_cov_arrays);

    // Under `ArrayVariance::Invariant`, `[BaseI`, `[SubI`, and `[Object` do NOT subtype each other:
    assert_eq!(
        types.retain_maximally_specific_candidates(&large_arrays, ArrayVariance::Invariant),
        large_arrays
    );

    // 6. Differential parity check against pairwise strict-proper-subtype definition across
    //    mixed Nominal + Union + FixedArray + PrimitiveReflect + OOB batches (`> 8` entries):
    let mixed_batches: [&[(ClassId, u32)]; 2] = [
        &[
            (obj_cid, 1),
            (null_cid, 2),
            (base_i, 3),
            (u_left_right, 4),
            (dup_def, 5),
            (dup_alias, 6),
            (arr_base_i, 7),
            (arr_sub_i, 8),
            (arr_obj, 9),
            (arr_i32, 10),
            (arr_u32, 11),
            (prim_i32_reflect, 12),
            (cyc_a, 13),
            (cyc_b, 14),
            (ClassId::new(999_999), 15),
        ],
        &[
            (obj_cid, 1),
            (base_i, 2),
            (left_i, 3),
            (right_i, 4),
            (sub_i, 5),
            (u_left_right, 6),
            (unrel_ifaces[0], 7),
            (unrel_ifaces[1], 8),
            (unrel_ifaces[2], 9),
            (arr_base_i, 10),
            (arr_sub_i, 11),
            (prim_i32_reflect, 12),
        ],
    ];
    for variance in [ArrayVariance::Covariant, ArrayVariance::Invariant] {
        for batch in mixed_batches {
            let got = cyc_types.retain_maximally_specific_candidates(batch, variance);
            let expected: Vec<(ClassId, u32)> = batch
                .iter()
                .copied()
                .filter(|&(cid, _)| {
                    !batch.iter().any(|&(other, _)| {
                        other != cid
                            && cyc_types.is_class_subtype(other, cid, variance)
                            && !cyc_types.is_class_subtype(cid, other, variance)
                    })
                })
                .collect();
            assert_eq!(
                got, expected,
                "mixed batch parity mismatch under {variance:?}"
            );
        }
    }
}
