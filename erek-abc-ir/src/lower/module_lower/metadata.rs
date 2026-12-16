//! IR metadata to [`erek_abc`] container record builders: class/method/field
//! shells, access flags, static signatures, compile-time annotations, and
//! ECMAScript module records (`ModuleData` / `ModuleRequestPhase`).

use std::collections::{BTreeSet, HashMap, HashSet};

use erek_abc::isa::EntityKind;
use erek_abc::model::{
    Annotation, AnnotationElem, AnnotationValue, Annotations, JSON_FILE_CONTENT_FIELD, ModuleData,
    ModuleRecord, ModuleRequestPhase, ParamAnnotations, ResolvedMethodHandle,
};
use erek_abc::{
    AccessFlags, Field, FieldIdx, FieldValue, FunctionKind as FileFunctionKind, LiteralArray,
    LiteralValue, Method, MethodIdx, SourceLang as FileSourceLang, StringId, StringPool, Type,
};
use erek_ir::{
    AnnValue, ClassData, ClassId, ConstView, ExportDecl, FieldData, FuncId,
    FunctionKind as IrFunctionKind, ImportDecl, LitMethodKind, Modifiers, Module, ModuleRequest,
    SourceLang as IrSourceLang, StaticTy, Sym, Ty, TypedArrayTag,
};

use super::{intern_sym, rebuild_method_debug};
use crate::lower::LowerError;
use crate::lower::layout::LayoutResult;

pub(super) fn modifiers_to_access_flags(m: Modifiers) -> AccessFlags {
    let mut out = AccessFlags::empty();
    if m.contains(Modifiers::PUBLIC) {
        out |= AccessFlags::PUBLIC;
    }
    if m.contains(Modifiers::PRIVATE) {
        out |= AccessFlags::PRIVATE;
    }
    if m.contains(Modifiers::PROTECTED) {
        out |= AccessFlags::PROTECTED;
    }
    if m.contains(Modifiers::STATIC) {
        out |= AccessFlags::STATIC;
    }
    if m.contains(Modifiers::FINAL) {
        out |= AccessFlags::FINAL;
    }
    if m.contains(Modifiers::ABSTRACT) {
        out |= AccessFlags::ABSTRACT;
    }
    if m.contains(Modifiers::INTERFACE) {
        out |= AccessFlags::INTERFACE;
    }
    if m.contains(Modifiers::ENUM) {
        out |= AccessFlags::ENUM;
    }
    if m.contains(Modifiers::ANNOTATION) {
        out |= AccessFlags::ANNOTATION;
    }
    if m.contains(Modifiers::NATIVE) {
        out |= AccessFlags::NATIVE;
    }
    out
}

pub(crate) fn source_lang_to_file(lang: IrSourceLang) -> FileSourceLang {
    match lang {
        IrSourceLang::EcmaScript => FileSourceLang::EcmaScript,
        IrSourceLang::TypeScript => FileSourceLang::TypeScript,
        IrSourceLang::ArkTS => FileSourceLang::ArkTs,
    }
}

pub(super) fn function_kind_to_file(
    kind: IrFunctionKind,
    modifiers: Modifiers,
) -> FileFunctionKind {
    match kind {
        IrFunctionKind::Function => {
            if modifiers.contains(Modifiers::CONCURRENT) {
                FileFunctionKind::ConcurrentFunction
            } else if modifiers.contains(Modifiers::SENDABLE) {
                FileFunctionKind::SendableFunction
            } else {
                FileFunctionKind::Function
            }
        }
        IrFunctionKind::Constructor => FileFunctionKind::Function,
        IrFunctionKind::Getter | IrFunctionKind::Setter => FileFunctionKind::Function,
        IrFunctionKind::Generator => FileFunctionKind::GeneratorFunction,
        IrFunctionKind::Async => FileFunctionKind::AsyncFunction,
        IrFunctionKind::AsyncGenerator => FileFunctionKind::AsyncGeneratorFunction,
        IrFunctionKind::Arrow => FileFunctionKind::NcFunction,
        IrFunctionKind::AsyncArrow => FileFunctionKind::AsyncNcFunction,
    }
}

pub(super) fn method_access_flags(func_data: &erek_ir::FunctionData) -> AccessFlags {
    let mut flags = modifiers_to_access_flags(func_data.modifiers);
    let is_external = func_data.is_external || func_data.modifiers.contains(Modifiers::EXTERNAL);
    if flags.is_empty() && !is_external {
        flags = if func_data.kind == IrFunctionKind::Constructor {
            AccessFlags::PUBLIC
        } else {
            AccessFlags::PUBLIC | AccessFlags::STATIC
        };
    }
    if func_data.kind == IrFunctionKind::Constructor {
        flags |= AccessFlags::CONSTRUCTOR;
    }
    flags
}

pub(super) fn ty_to_file(ty: &Ty, class_desc_sids: &[StringId]) -> Type {
    match ty {
        Ty::Static(StaticTy::U1) => Type::Bool,
        Ty::Static(StaticTy::I8) => Type::I8,
        Ty::Static(StaticTy::U8) => Type::U8,
        Ty::Static(StaticTy::I16) => Type::I16,
        Ty::Static(StaticTy::U16) => Type::U16,
        Ty::Static(StaticTy::I32) => Type::I32,
        Ty::Static(StaticTy::U32) => Type::U32,
        Ty::Static(StaticTy::I64) => Type::I64,
        Ty::Static(StaticTy::U64) => Type::U64,
        Ty::Static(StaticTy::F32) => Type::F32,
        Ty::Static(StaticTy::F64) => Type::F64,
        Ty::Static(StaticTy::Void) => Type::Void,
        Ty::Static(StaticTy::Reference(cid)) => class_desc_sids
            .get(cid.index())
            .copied()
            .map(Type::Reference)
            .unwrap_or(Type::Tagged),
        _ => Type::Tagged,
    }
}

pub(super) fn is_external_class(cid: ClassId, cls: &ClassData, module: &Module) -> bool {
    if module
        .sym
        .to_mutf8_bytes(cls.descriptor)
        .is_some_and(|b| b.starts_with(b"["))
        && cls.fields.is_empty()
        && cls.methods.is_empty()
        && cls.annotations.is_empty()
        && module.class_es_module(cid).is_none()
        && cls.scope_names.is_none()
    {
        return true;
    }
    let desc = module.sym.as_str(cls.descriptor).unwrap_or("");
    if cls.role.is_global()
        || cls.role.is_module_record()
        || desc == "L_GLOBAL;"
        || !cls.fields.is_empty()
        || module.class_es_module(cid).is_some()
        || cls.scope_names.is_some()
    {
        return false;
    }
    if cls.methods.is_empty() {
        return cls.modifiers == Modifiers::NONE && cls.annotations.is_empty();
    }
    cls.methods.iter().all(|&fid| {
        module
            .func(fid)
            .is_some_and(|f| f.is_external || f.modifiers.contains(Modifiers::EXTERNAL))
    })
}

pub(super) fn build_dynamic_method_proto(
    func_data: &erek_ir::FunctionData,
    class_desc_sids: &[StringId],
) -> (Option<Type>, Vec<Type>) {
    match &func_data.sig {
        Some(sig) => {
            let ret = sig
                .return_ty
                .as_ref()
                .map(|t| ty_to_file(t, class_desc_sids));
            let mut args: Vec<Type> = sig
                .param_tys
                .iter()
                .map(|t| ty_to_file(t, class_desc_sids))
                .collect();
            while args.len() < func_data.params.len() {
                args.push(Type::Tagged);
            }
            (ret, args)
        }
        None => (
            Some(Type::Tagged),
            vec![Type::Tagged; func_data.params.len()],
        ),
    }
}

pub(super) fn build_method_shell(
    module: &Module,
    func_data: &erek_ir::FunctionData,
    layout: Option<&LayoutResult>,
    source_lang: FileSourceLang,
    class_desc_sids: &[StringId],
    strings: &mut StringPool,
) -> Result<Method, LowerError> {
    let name =
        intern_sym(&module.sym, strings, func_data.name).ok_or(LowerError::UntraceableEntity {
            func: FuncId::new(0),
            kind: EntityKind::StringId,
            raw: func_data.name.0,
        })?;
    let flags = method_access_flags(func_data);
    let (return_type, arg_types) = build_dynamic_method_proto(func_data, class_desc_sids);
    let debug = rebuild_method_debug(module, func_data, layout, strings);

    Ok(Method {
        name,
        offset: 0,
        access_flags: flags,
        function_kind: function_kind_to_file(func_data.kind, func_data.modifiers),
        source_lang,
        is_external: func_data.is_external || func_data.modifiers.contains(Modifiers::EXTERNAL),
        return_type,
        arg_types,
        body: None,
        annotations: Annotations::default(),
        param_annotations: ParamAnnotations::default(),
        debug,
    })
}

pub(super) fn build_dynamic_field_init_value(
    module: &Module,
    fdata: &FieldData,
    field_type: Type,
    strings: &mut StringPool,
) -> Option<FieldValue> {
    match fdata.initial_value.and_then(|cid| module.consts.get(cid)) {
        Some(ConstView::Bool(b)) => Some(FieldValue::I32(i32::from(b))),
        Some(ConstView::Int32(n)) => Some(FieldValue::I32(n as i32)),
        Some(ConstView::Float32(bits)) => Some(FieldValue::F32(f32::from_bits(bits))),
        Some(ConstView::Int64(n)) => Some(FieldValue::I64(n)),
        Some(ConstView::UInt64(n)) => Some(FieldValue::I64(n as i64)),
        Some(ConstView::Number(bits)) => {
            let v = f64::from_bits(bits);
            match field_type {
                Type::F32 => Some(FieldValue::F32(v as f32)),
                Type::F64 => Some(FieldValue::F64(v)),
                Type::I64 | Type::U64 => Some(FieldValue::I64(v as i64)),
                _ => Some(FieldValue::I32(v as i32)),
            }
        }
        Some(ConstView::String(sym)) => intern_sym(&module.sym, strings, sym).map(|sid| {
            if module.sym.as_str(fdata.name) == Some(JSON_FILE_CONTENT_FIELD) {
                FieldValue::JsonFileContent {
                    source_offset: 0,
                    content: sid,
                }
            } else {
                FieldValue::String(sid)
            }
        }),
        _ => None,
    }
}

pub(super) fn build_field_shell(
    module: &Module,
    fdata: &FieldData,
    name: StringId,
    class_desc_sids: &[StringId],
    strings: &mut StringPool,
) -> Field {
    let field_type = ty_to_file(&fdata.ty, class_desc_sids);
    let initial_value = build_dynamic_field_init_value(module, fdata, field_type, strings);
    Field {
        name,
        offset: 0,
        field_type,
        access_flags: modifiers_to_access_flags(fdata.modifiers),
        is_external: false,
        initial_value,
        annotations: Annotations::default(),
    }
}

pub(crate) fn build_single_annotation(
    module: &Module,
    ann: &erek_ir::Annotation,
    class_desc_sids: &[StringId],
    func_to_method_idx: &[MethodIdx],
    field_to_field_idx: &[Vec<FieldIdx>],
    materializer: &mut super::Materializer<'_, '_>,
) -> Result<Annotation, LowerError> {
    let Some(&class_descriptor) = class_desc_sids.get(ann.class.index()) else {
        return Err(LowerError::InvalidAnnotationValue {
            class: ann.class,
            element: None,
            reason: format!(
                "annotation class {:?} out of range (classes len {})",
                ann.class,
                class_desc_sids.len()
            ),
        });
    };
    let mut elements = Vec::with_capacity(ann.elements.len());
    for (ename, eval) in &ann.elements {
        let Some(name) = intern_sym(&module.sym, materializer.strings_mut(), *ename) else {
            return Err(LowerError::InvalidAnnotationValue {
                class: ann.class,
                element: Some(*ename),
                reason: format!(
                    "annotation element name {:?} missing from symbol table",
                    ename
                ),
            });
        };
        let value = ann_value_to_file(
            module,
            ann.class,
            *ename,
            eval,
            class_desc_sids,
            func_to_method_idx,
            field_to_field_idx,
            materializer,
        )?;
        elements.push(AnnotationElem { name, value });
    }
    Ok(Annotation {
        class_descriptor,
        elements,
    })
}

pub(crate) fn build_annotations(
    module: &Module,
    anns: &[erek_ir::Annotation],
    class_desc_sids: &[StringId],
    func_to_method_idx: &[MethodIdx],
    field_to_field_idx: &[Vec<FieldIdx>],
    materializer: &mut super::Materializer<'_, '_>,
) -> Result<Annotations, LowerError> {
    let mut compile_time = Vec::with_capacity(anns.len());
    for ann in anns {
        compile_time.push(build_single_annotation(
            module,
            ann,
            class_desc_sids,
            func_to_method_idx,
            field_to_field_idx,
            materializer,
        )?);
    }
    Ok(Annotations {
        compile_time,
        runtime: Vec::new(),
        compile_time_type: Vec::new(),
        runtime_type: Vec::new(),
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "annotation value lowering threads owning class/element error context and dense entity tables"
)]
fn ann_value_to_file(
    module: &Module,
    ann_class: ClassId,
    elem_name: Sym,
    val: &AnnValue,
    class_desc_sids: &[StringId],
    func_to_method_idx: &[MethodIdx],
    field_to_field_idx: &[Vec<FieldIdx>],
    materializer: &mut super::Materializer<'_, '_>,
) -> Result<AnnotationValue, LowerError> {
    let invalid = |reason: String| LowerError::InvalidAnnotationValue {
        class: ann_class,
        element: Some(elem_name),
        reason,
    };
    match val {
        AnnValue::Const(cid) => {
            let cv = module
                .consts
                .get(*cid)
                .ok_or_else(|| invalid(format!("constant {:?} out of range", cid)))?;
            match cv {
                ConstView::Bool(b) => Ok(AnnotationValue::Bool(b)),
                ConstView::Int32(n) => Ok(AnnotationValue::U32(n)),
                ConstView::Float32(bits) => Ok(AnnotationValue::F32(f32::from_bits(bits))),
                ConstView::Int64(n) => Ok(AnnotationValue::I64(n)),
                ConstView::UInt64(n) => Ok(AnnotationValue::U64(n)),
                ConstView::Number(bits) => {
                    let v = f64::from_bits(bits);
                    if bits != (-0.0f64).to_bits()
                        && v.is_finite()
                        && v >= 0.0
                        && v <= f64::from(u32::MAX)
                        && (v as u32 as f64).to_bits() == bits
                    {
                        Ok(AnnotationValue::U32(v as u32))
                    } else {
                        Ok(AnnotationValue::F64(v))
                    }
                }
                ConstView::String(sym) | ConstView::BigInt(sym) => {
                    let sid = intern_sym(&module.sym, materializer.strings_mut(), sym).ok_or_else(
                        || invalid(format!("string symbol {:?} missing from symbol table", sym)),
                    )?;
                    Ok(AnnotationValue::String(sid))
                }
                ConstView::MethodRef { func, .. } => {
                    let fdata = module
                        .func(func)
                        .ok_or_else(|| invalid(format!("method reference {:?} out of range", func)))?;
                    let name = intern_sym(&module.sym, materializer.strings_mut(), fdata.name)
                        .ok_or_else(|| {
                            invalid(format!(
                                "method {:?} name {:?} missing from symbol table",
                                func, fdata.name
                            ))
                        })?;
                    let method = func_to_method_idx.get(func.index()).copied();
                    Ok(AnnotationValue::Method {
                        name,
                        method,
                        offset: 0,
                    })
                }
                ConstView::Null => Ok(AnnotationValue::StringNullptr),
                ConstView::Undefined => Ok(AnnotationValue::Void),
                ConstView::ArrayLiteral(_)
                | ConstView::TypedArrayLiteral { .. }
                | ConstView::ObjectLiteral(_) => materializer
                    .materialize_inline_annotation_literal_array(*cid)
                    .map(AnnotationValue::LiteralArray)
                    .ok_or_else(|| {
                        invalid(format!(
                            "composite constant {:?} cannot be materialized as an annotation literal array in dialect {:?}",
                            cid, module.dialect
                        ))
                    }),
                ConstView::Hole
                | ConstView::AccessorPlaceholder
                | ConstView::MethodAffiliate(_) => Err(invalid(format!(
                    "internal constant {:?} is not a valid .abc annotation value",
                    cid
                ))),
            }
        }
        AnnValue::Class(cid) => class_desc_sids
            .get(cid.index())
            .copied()
            .map(AnnotationValue::Record)
            .ok_or_else(|| invalid(format!("referenced class {:?} out of range", cid))),
        AnnValue::Field(cid, fid) => {
            let fdata = module
                .classes
                .get(cid.index())
                .and_then(|c| c.fields.get(fid.index()))
                .ok_or_else(|| {
                    invalid(format!(
                        "referenced field ({:?}, {:?}) out of range",
                        cid, fid
                    ))
                })?;
            let name = intern_sym(&module.sym, materializer.strings_mut(), fdata.name).ok_or_else(
                || {
                    invalid(format!(
                        "field ({:?}, {:?}) name {:?} missing from symbol table",
                        cid, fid, fdata.name
                    ))
                },
            )?;
            let field = field_to_field_idx
                .get(cid.index())
                .and_then(|fs| fs.get(fid.index()))
                .copied();
            Ok(AnnotationValue::Enum {
                name,
                field,
                offset: 0,
            })
        }
        AnnValue::Name(sym) => intern_sym(&module.sym, materializer.strings_mut(), *sym)
            .map(AnnotationValue::String)
            .ok_or_else(|| invalid(format!("symbol {:?} missing from symbol table", sym))),
    }
}

/// Check iteratively (`O(1)` native stack) whether `file_anns` on an existing
/// `base_file` entity still lifts to `ir_anns` so canonical `rewrite_file`
/// invalidates stale `base_file` annotations whenever `ir_anns` on an existing
/// entity was mutated or cleared (`#148` `B2`).
#[expect(
    clippy::too_many_arguments,
    reason = "annotation fidelity comparison inspects strings, literal arrays, and dense class/method/field tables"
)]
pub(crate) fn file_annotations_match_ir(
    module: &Module,
    strings: &StringPool,
    literal_arrays: &[LiteralArray],
    class_desc_sids: &[StringId],
    func_to_method_idx: &[MethodIdx],
    field_to_field_idx: &[Vec<FieldIdx>],
    file_anns: &Annotations,
    ir_anns: &[erek_ir::Annotation],
) -> bool {
    let mut flat_file_anns = Vec::new();
    for ann in file_anns
        .compile_time
        .iter()
        .chain(file_anns.runtime.iter())
        .chain(file_anns.compile_time_type.iter())
        .chain(file_anns.runtime_type.iter())
    {
        if strings.to_mutf8_bytes(ann.class_descriptor).is_some() {
            flat_file_anns.push(ann);
        }
    }
    if flat_file_anns.len() != ir_anns.len() {
        return false;
    }
    for (f_ann, ir_ann) in flat_file_anns.into_iter().zip(ir_anns.iter()) {
        if class_desc_sids.get(ir_ann.class.index()).copied() != Some(f_ann.class_descriptor) {
            return false;
        }
        let valid_elems: Vec<&AnnotationElem> = f_ann
            .elements
            .iter()
            .filter(|e| strings.to_mutf8_bytes(e.name).is_some())
            .collect();
        if valid_elems.len() != ir_ann.elements.len() {
            return false;
        }
        for (f_el, (ir_name, ir_val)) in valid_elems.into_iter().zip(ir_ann.elements.iter()) {
            if !sym_matches_sid(&module.sym, *ir_name, strings, f_el.name) {
                return false;
            }
            if !file_ann_value_matches_ir(
                module,
                strings,
                literal_arrays,
                class_desc_sids,
                func_to_method_idx,
                field_to_field_idx,
                &f_el.value,
                ir_val,
            ) {
                return false;
            }
        }
    }
    true
}

fn sym_matches_sid(
    sym_table: &erek_ir::SymbolTable,
    sym: Sym,
    strings: &StringPool,
    sid: StringId,
) -> bool {
    match (sym_table.to_mutf8_bytes(sym), strings.to_mutf8_bytes(sid)) {
        (Some(lhs), Some(rhs)) => lhs.as_ref() == rhs.as_ref(),
        _ => false,
    }
}

fn method_handle_matches_sym(
    module: &Module,
    strings: &StringPool,
    func_to_method_idx: &[MethodIdx],
    field_to_field_idx: &[Vec<FieldIdx>],
    rmh: &ResolvedMethodHandle,
    sym: Sym,
) -> bool {
    let Some(lhs) = module.sym.to_mutf8_bytes(sym) else {
        return false;
    };
    if let Some(ent_bytes) = strings.to_mutf8_bytes(rmh.entity) {
        return lhs.as_ref() == ent_bytes.as_ref();
    }
    if let Some(midx) = rmh.target_method
        && let Some(fi) = func_to_method_idx.iter().position(|&m| m == midx)
        && let Some(fd) = module.functions.get(fi)
        && let Some(mbytes) = module.sym.to_mutf8_bytes(fd.name)
    {
        return lhs.as_ref() == mbytes.as_ref();
    }
    if let Some(fidx) = rmh.target_field {
        for (ci, fs) in field_to_field_idx.iter().enumerate() {
            if let Some(fi) = fs.iter().position(|&f| f == fidx)
                && let Some(fdata) = module.classes.get(ci).and_then(|c| c.fields.get(fi))
                && let Some(fbytes) = module.sym.to_mutf8_bytes(fdata.name)
            {
                return lhs.as_ref() == fbytes.as_ref();
            }
        }
    }
    false
}

#[expect(
    clippy::too_many_arguments,
    reason = "annotation value matching threads strings, literal arrays, and dense class/method/field tables"
)]
fn file_ann_value_matches_ir(
    module: &Module,
    strings: &StringPool,
    literal_arrays: &[LiteralArray],
    class_desc_sids: &[StringId],
    func_to_method_idx: &[MethodIdx],
    field_to_field_idx: &[Vec<FieldIdx>],
    f_val: &AnnotationValue,
    ir_val: &AnnValue,
) -> bool {
    let num_matches = |cid: erek_ir::ConstId, expected_f64: f64| -> bool {
        matches!(
            module.consts.get(cid),
            Some(ConstView::Number(bits)) if bits == expected_f64.to_bits()
        )
    };
    match (f_val, ir_val) {
        (AnnotationValue::Bool(b), AnnValue::Const(cid)) => {
            matches!(module.consts.get(*cid), Some(ConstView::Bool(x)) if x == *b)
        }
        (AnnotationValue::I8(x), AnnValue::Const(cid)) => num_matches(*cid, f64::from(*x)),
        (AnnotationValue::U8(x), AnnValue::Const(cid)) => num_matches(*cid, f64::from(*x)),
        (AnnotationValue::I16(x), AnnValue::Const(cid)) => num_matches(*cid, f64::from(*x)),
        (AnnotationValue::U16(x), AnnValue::Const(cid)) => num_matches(*cid, f64::from(*x)),
        (AnnotationValue::I32(x), AnnValue::Const(cid)) => {
            num_matches(*cid, f64::from(*x))
                || matches!(module.consts.get(*cid), Some(ConstView::Int32(n)) if (n as i32) == *x)
        }
        (AnnotationValue::U32(x), AnnValue::Const(cid)) => {
            num_matches(*cid, f64::from(*x))
                || matches!(module.consts.get(*cid), Some(ConstView::Int32(n)) if n == *x)
        }
        (AnnotationValue::I64(x), AnnValue::Const(cid)) => {
            num_matches(*cid, *x as f64)
                || matches!(module.consts.get(*cid), Some(ConstView::Int64(n)) if n == *x)
        }
        (AnnotationValue::U64(x), AnnValue::Const(cid)) => {
            num_matches(*cid, *x as f64)
                || matches!(module.consts.get(*cid), Some(ConstView::UInt64(n)) if n == *x)
        }
        (AnnotationValue::F32(x), AnnValue::Const(cid)) => {
            num_matches(*cid, f64::from(*x))
                || matches!(module.consts.get(*cid), Some(ConstView::Float32(b)) if b == x.to_bits())
        }
        (AnnotationValue::F64(x), AnnValue::Const(cid)) => num_matches(*cid, *x),
        (AnnotationValue::String(sid), AnnValue::Const(cid)) => match module.consts.get(*cid) {
            Some(ConstView::String(sym)) => sym_matches_sid(&module.sym, sym, strings, *sid),
            Some(ConstView::Null) => strings.to_mutf8_bytes(*sid).is_none(),
            _ => false,
        },
        (AnnotationValue::StringNullptr, AnnValue::Const(cid)) => {
            matches!(module.consts.get(*cid), Some(ConstView::Null))
        }
        (AnnotationValue::Void, AnnValue::Const(cid)) => {
            matches!(module.consts.get(*cid), Some(ConstView::Undefined))
        }
        (AnnotationValue::Record(sid), AnnValue::Class(cls_id)) => {
            class_desc_sids.get(cls_id.index()).copied() == Some(*sid)
        }
        (AnnotationValue::Annotation(nested), AnnValue::Class(cls_id)) => {
            class_desc_sids.get(cls_id.index()).copied() == Some(nested.class_descriptor)
        }
        (
            AnnotationValue::Method {
                name,
                method: Some(midx),
                ..
            },
            AnnValue::Const(cid),
        ) => {
            let _ = name;
            matches!(
                module.consts.get(*cid),
                Some(ConstView::MethodRef { func, .. })
                    if func_to_method_idx.get(func.index()).copied() == Some(*midx)
            )
        }
        (
            AnnotationValue::Method {
                name, method: None, ..
            },
            AnnValue::Name(sym),
        ) => sym_matches_sid(&module.sym, *sym, strings, *name),
        (
            AnnotationValue::Enum {
                field: Some(fidx), ..
            },
            AnnValue::Field(cid, fid),
        ) => {
            field_to_field_idx
                .get(cid.index())
                .and_then(|v| v.get(fid.index()))
                .copied()
                == Some(*fidx)
        }
        (
            AnnotationValue::Enum {
                name, field: None, ..
            },
            AnnValue::Name(sym),
        ) => sym_matches_sid(&module.sym, *sym, strings, *name),
        (AnnotationValue::MethodHandle(rmh), AnnValue::Name(sym)) => method_handle_matches_sym(
            module,
            strings,
            func_to_method_idx,
            field_to_field_idx,
            rmh,
            *sym,
        ),
        (AnnotationValue::Array { values, .. }, AnnValue::Const(root_cid)) => {
            let Some(ConstView::ArrayLiteral(root_items)) = module.consts.get(*root_cid) else {
                return false;
            };
            if values.len() != root_items.len() {
                return false;
            }
            let mut stack: Vec<(&[AnnotationValue], &[erek_ir::ConstId], usize)> =
                vec![(values, root_items, 0)];
            while let Some((vals, cids, pos)) = stack.last_mut() {
                if *pos < vals.len() {
                    let av = &vals[*pos];
                    let ic = cids[*pos];
                    *pos += 1;
                    match av {
                        AnnotationValue::Array {
                            values: child_vals, ..
                        } => {
                            let Some(ConstView::ArrayLiteral(child_cids)) = module.consts.get(ic)
                            else {
                                return false;
                            };
                            if child_vals.len() != child_cids.len() {
                                return false;
                            }
                            stack.push((child_vals, child_cids, 0));
                        }
                        AnnotationValue::LiteralArray(lit_vals) => {
                            if !file_literal_array_matches_const(
                                module,
                                strings,
                                literal_arrays,
                                func_to_method_idx,
                                lit_vals,
                                ic,
                            ) {
                                return false;
                            }
                        }
                        _ => {
                            if !file_ann_array_scalar_matches_const(
                                module,
                                strings,
                                func_to_method_idx,
                                field_to_field_idx,
                                av,
                                ic,
                            ) {
                                return false;
                            }
                        }
                    }
                } else {
                    stack.pop();
                }
            }
            true
        }
        (AnnotationValue::LiteralArray(vals), AnnValue::Const(root_cid)) => {
            file_literal_array_matches_const(
                module,
                strings,
                literal_arrays,
                func_to_method_idx,
                vals,
                *root_cid,
            )
        }
        _ => false,
    }
}

fn file_ann_array_scalar_matches_const(
    module: &Module,
    strings: &StringPool,
    func_to_method_idx: &[MethodIdx],
    field_to_field_idx: &[Vec<FieldIdx>],
    av: &AnnotationValue,
    cid: erek_ir::ConstId,
) -> bool {
    let Some(cv) = module.consts.get(cid) else {
        return false;
    };
    let num_eq = |expected: f64| matches!(cv, ConstView::Number(b) if b == expected.to_bits());
    match av {
        AnnotationValue::Bool(b) => matches!(cv, ConstView::Bool(x) if x == *b),
        AnnotationValue::I8(x) => num_eq(f64::from(*x)),
        AnnotationValue::U8(x) => num_eq(f64::from(*x)),
        AnnotationValue::I16(x) => num_eq(f64::from(*x)),
        AnnotationValue::U16(x) => num_eq(f64::from(*x)),
        AnnotationValue::I32(x) => {
            num_eq(f64::from(*x)) || matches!(cv, ConstView::Int32(n) if (n as i32) == *x)
        }
        AnnotationValue::U32(x) => {
            num_eq(f64::from(*x)) || matches!(cv, ConstView::Int32(n) if n == *x)
        }
        AnnotationValue::I64(x) => {
            num_eq(*x as f64) || matches!(cv, ConstView::Int64(n) if n == *x)
        }
        AnnotationValue::U64(x) => {
            num_eq(*x as f64) || matches!(cv, ConstView::UInt64(n) if n == *x)
        }
        AnnotationValue::F32(x) => {
            num_eq(f64::from(*x)) || matches!(cv, ConstView::Float32(b) if b == x.to_bits())
        }
        AnnotationValue::F64(x) => num_eq(*x),
        AnnotationValue::String(sid)
        | AnnotationValue::Record(sid)
        | AnnotationValue::Enum { name: sid, .. } => match cv {
            ConstView::String(sym) => sym_matches_sid(&module.sym, sym, strings, *sid),
            ConstView::Null => strings.to_mutf8_bytes(*sid).is_none(),
            _ => false,
        },
        AnnotationValue::Method {
            name,
            method: Some(midx),
            ..
        } => {
            let _ = name;
            matches!(
                cv,
                ConstView::MethodRef { func, .. }
                    if func_to_method_idx.get(func.index()).copied() == Some(*midx)
            )
        }
        AnnotationValue::Method {
            name, method: None, ..
        } => {
            matches!(cv, ConstView::String(sym) if sym_matches_sid(&module.sym, sym, strings, *name))
        }
        AnnotationValue::Annotation(nested) => {
            matches!(cv, ConstView::String(sym) if sym_matches_sid(&module.sym, sym, strings, nested.class_descriptor))
        }
        AnnotationValue::Void => matches!(cv, ConstView::Undefined),
        AnnotationValue::StringNullptr => matches!(cv, ConstView::Null),
        AnnotationValue::MethodHandle(rmh) => match cv {
            ConstView::String(sym) => method_handle_matches_sym(
                module,
                strings,
                func_to_method_idx,
                field_to_field_idx,
                rmh,
                sym,
            ),
            _ => false,
        },
        AnnotationValue::LiteralArray(_) | AnnotationValue::Array { .. } => false,
    }
}

fn file_literal_array_matches_const<'a>(
    module: &'a Module,
    strings: &StringPool,
    literal_arrays: &'a [LiteralArray],
    func_to_method_idx: &[MethodIdx],
    root_vals: &'a [LiteralValue],
    root_cid: erek_ir::ConstId,
) -> bool {
    struct LitMatchFrame<'a> {
        pair_key: Option<(u32, erek_ir::ConstId)>,
        vals: &'a [LiteralValue],
        items: &'a [erek_ir::ConstId],
        pos: usize,
    }

    let root_items = match module.consts.get(root_cid) {
        Some(ConstView::ArrayLiteral(items)) => {
            if items.len() != root_vals.len() {
                return false;
            }
            items
        }
        Some(ConstView::TypedArrayLiteral { tag, items }) => {
            return root_vals.len() == 1
                && literal_typed_array_matches(&root_vals[0], tag, items, module, strings);
        }
        _ => return false,
    };

    let mut active = BTreeSet::new();
    let mut completed_true: HashSet<(u32, erek_ir::ConstId)> = HashSet::new();
    let mut stack = vec![LitMatchFrame {
        pair_key: None,
        vals: root_vals,
        items: root_items,
        pos: 0,
    }];

    while let Some(frame) = stack.last_mut() {
        if frame.pos >= frame.vals.len() {
            if let Some(finished) = stack.pop()
                && let Some((tidx, cid)) = finished.pair_key
            {
                active.remove(&tidx);
                completed_true.insert((tidx, cid));
            }
            continue;
        }
        let lv = &frame.vals[frame.pos];
        let elem_cid = frame.items[frame.pos];
        frame.pos += 1;

        match lv {
            LiteralValue::LiteralArray(child_idx) | LiteralValue::LiteralBufferIndex(child_idx) => {
                if completed_true.contains(&(child_idx.0, elem_cid)) {
                    continue;
                }
                let Some(child_arr) = literal_arrays.get(child_idx.0 as usize) else {
                    return false;
                };
                if !active.insert(child_idx.0) {
                    return false;
                }
                match module.consts.get(elem_cid) {
                    Some(ConstView::ArrayLiteral(child_items)) => {
                        if child_arr.values.len() != child_items.len() {
                            return false;
                        }
                        stack.push(LitMatchFrame {
                            pair_key: Some((child_idx.0, elem_cid)),
                            vals: &child_arr.values,
                            items: child_items,
                            pos: 0,
                        });
                    }
                    Some(ConstView::TypedArrayLiteral { tag, items }) => {
                        active.remove(&child_idx.0);
                        if child_arr.values.len() != 1
                            || !literal_typed_array_matches(
                                &child_arr.values[0],
                                tag,
                                items,
                                module,
                                strings,
                            )
                        {
                            return false;
                        }
                        completed_true.insert((child_idx.0, elem_cid));
                    }
                    _ => return false,
                }
            }
            LiteralValue::ArrayU1(_)
            | LiteralValue::ArrayU8(_)
            | LiteralValue::ArrayI8(_)
            | LiteralValue::ArrayU16(_)
            | LiteralValue::ArrayI16(_)
            | LiteralValue::ArrayU32(_)
            | LiteralValue::ArrayI32(_)
            | LiteralValue::ArrayU64(_)
            | LiteralValue::ArrayI64(_)
            | LiteralValue::ArrayF32(_)
            | LiteralValue::ArrayF64(_)
            | LiteralValue::ArrayString(_) => {
                let Some(ConstView::TypedArrayLiteral { tag, items }) = module.consts.get(elem_cid)
                else {
                    return false;
                };
                if !literal_typed_array_matches(lv, tag, items, module, strings) {
                    return false;
                }
            }
            _ => {
                let Some(cv) = module.consts.get(elem_cid) else {
                    return false;
                };
                let ok = match lv {
                    LiteralValue::Bool(b) => matches!(cv, ConstView::Bool(x) if x == *b),
                    LiteralValue::Integer8(n) => {
                        matches!(cv, ConstView::Int32(x) if x == u32::from(*n))
                    }
                    LiteralValue::Integer(n) => matches!(cv, ConstView::Int32(x) if x == *n),
                    LiteralValue::BuiltinTypeIndex(n) => {
                        matches!(cv, ConstView::Int32(x) if x == u32::from(*n))
                    }
                    LiteralValue::BigInt(n) => matches!(cv, ConstView::Int64(x) if x == *n),
                    LiteralValue::Float(f) => {
                        matches!(cv, ConstView::Float32(bits) if bits == f.to_bits())
                    }
                    LiteralValue::Double(d) => {
                        matches!(cv, ConstView::Number(bits) if bits == d.to_bits())
                    }
                    LiteralValue::String(sid) | LiteralValue::EtsImplements(sid) => {
                        matches!(cv, ConstView::String(sym) if sym_matches_sid(&module.sym, sym, strings, *sid))
                    }
                    LiteralValue::Method(midx) | LiteralValue::AsyncMethod(midx) => matches!(
                        cv,
                        ConstView::MethodRef {
                            func,
                            kind: LitMethodKind::Method
                        } if func_to_method_idx.get(func.index()).copied() == Some(*midx)
                    ),
                    LiteralValue::GeneratorMethod(midx) => matches!(
                        cv,
                        ConstView::MethodRef {
                            func,
                            kind: LitMethodKind::GeneratorMethod
                        } if func_to_method_idx.get(func.index()).copied() == Some(*midx)
                    ),
                    LiteralValue::AsyncGeneratorMethod(midx) => matches!(
                        cv,
                        ConstView::MethodRef {
                            func,
                            kind: LitMethodKind::AsyncGeneratorMethod
                        } if func_to_method_idx.get(func.index()).copied() == Some(*midx)
                    ),
                    LiteralValue::Getter(midx) => matches!(
                        cv,
                        ConstView::MethodRef {
                            func,
                            kind: LitMethodKind::Getter
                        } if func_to_method_idx.get(func.index()).copied() == Some(*midx)
                    ),
                    LiteralValue::Setter(midx) => matches!(
                        cv,
                        ConstView::MethodRef {
                            func,
                            kind: LitMethodKind::Setter
                        } if func_to_method_idx.get(func.index()).copied() == Some(*midx)
                    ),
                    LiteralValue::Accessor(_) => matches!(cv, ConstView::AccessorPlaceholder),
                    LiteralValue::MethodAffiliate(n) => {
                        matches!(cv, ConstView::MethodAffiliate(x) if x == *n)
                    }
                    LiteralValue::NullValue(_) => matches!(cv, ConstView::Null),
                    LiteralValue::LiteralArray(_)
                    | LiteralValue::LiteralBufferIndex(_)
                    | LiteralValue::ArrayU1(_)
                    | LiteralValue::ArrayU8(_)
                    | LiteralValue::ArrayI8(_)
                    | LiteralValue::ArrayU16(_)
                    | LiteralValue::ArrayI16(_)
                    | LiteralValue::ArrayU32(_)
                    | LiteralValue::ArrayI32(_)
                    | LiteralValue::ArrayU64(_)
                    | LiteralValue::ArrayI64(_)
                    | LiteralValue::ArrayF32(_)
                    | LiteralValue::ArrayF64(_)
                    | LiteralValue::ArrayString(_) => false,
                };
                if !ok {
                    return false;
                }
            }
        }
    }
    true
}

fn literal_typed_array_matches(
    lv: &LiteralValue,
    tag: TypedArrayTag,
    items: &[erek_ir::ConstId],
    module: &Module,
    strings: &StringPool,
) -> bool {
    match (lv, tag) {
        (LiteralValue::ArrayU1(elems), TypedArrayTag::U1) => {
            elems.len() == items.len()
                && elems
                    .iter()
                    .zip(items.iter())
                    .all(|(e, &cid)| matches!(module.consts.get(cid), Some(ConstView::Bool(b)) if b == *e))
        }
        (LiteralValue::ArrayU8(elems), TypedArrayTag::U8) => {
            elems.len() == items.len()
                && elems.iter().zip(items.iter()).all(|(e, &cid)| {
                    matches!(module.consts.get(cid), Some(ConstView::Int32(n)) if n == u32::from(*e))
                })
        }
        (LiteralValue::ArrayI8(elems), TypedArrayTag::I8) => {
            elems.len() == items.len()
                && elems.iter().zip(items.iter()).all(|(e, &cid)| {
                    matches!(module.consts.get(cid), Some(ConstView::Int32(n)) if n == (i32::from(*e) as u32))
                })
        }
        (LiteralValue::ArrayU16(elems), TypedArrayTag::U16) => {
            elems.len() == items.len()
                && elems.iter().zip(items.iter()).all(|(e, &cid)| {
                    matches!(module.consts.get(cid), Some(ConstView::Int32(n)) if n == u32::from(*e))
                })
        }
        (LiteralValue::ArrayI16(elems), TypedArrayTag::I16) => {
            elems.len() == items.len()
                && elems.iter().zip(items.iter()).all(|(e, &cid)| {
                    matches!(module.consts.get(cid), Some(ConstView::Int32(n)) if n == (i32::from(*e) as u32))
                })
        }
        (LiteralValue::ArrayU32(elems), TypedArrayTag::U32) => {
            elems.len() == items.len()
                && elems.iter().zip(items.iter()).all(|(e, &cid)| {
                    matches!(module.consts.get(cid), Some(ConstView::Int32(n)) if n == *e)
                })
        }
        (LiteralValue::ArrayI32(elems), TypedArrayTag::I32) => {
            elems.len() == items.len()
                && elems.iter().zip(items.iter()).all(|(e, &cid)| {
                    matches!(module.consts.get(cid), Some(ConstView::Int32(n)) if n == (*e as u32))
                })
        }
        (LiteralValue::ArrayU64(elems), TypedArrayTag::U64) => {
            elems.len() == items.len()
                && elems.iter().zip(items.iter()).all(|(e, &cid)| {
                    matches!(module.consts.get(cid), Some(ConstView::UInt64(n)) if n == *e)
                })
        }
        (LiteralValue::ArrayI64(elems), TypedArrayTag::I64) => {
            elems.len() == items.len()
                && elems.iter().zip(items.iter()).all(|(e, &cid)| {
                    matches!(module.consts.get(cid), Some(ConstView::Int64(n)) if n == *e)
                })
        }
        (LiteralValue::ArrayF32(elems), TypedArrayTag::F32) => {
            elems.len() == items.len()
                && elems.iter().zip(items.iter()).all(|(e, &cid)| {
                    matches!(module.consts.get(cid), Some(ConstView::Float32(b)) if b == e.to_bits())
                })
        }
        (LiteralValue::ArrayF64(elems), TypedArrayTag::F64) => {
            elems.len() == items.len()
                && elems.iter().zip(items.iter()).all(|(e, &cid)| {
                    matches!(module.consts.get(cid), Some(ConstView::Number(b)) if b == e.to_bits())
                })
        }
        (LiteralValue::ArrayString(sids), TypedArrayTag::String) => {
            sids.len() == items.len()
                && sids.iter().zip(items.iter()).all(|(sid, &cid)| {
                    matches!(
                        module.consts.get(cid),
                        Some(ConstView::String(sym)) if sym_matches_sid(&module.sym, sym, strings, *sid)
                    )
                })
        }
        _ => false,
    }
}

pub(super) fn build_module_data(
    sym_table: &erek_ir::SymbolTable,
    strings: &mut StringPool,
    imports: &[ImportDecl],
    exports: &[ExportDecl],
    module_requests: &[ModuleRequest],
) -> Result<(ModuleData, Option<ModuleRequestPhase>), LowerError> {
    let mut requests: Vec<StringId> = Vec::new();
    let mut req_idx_by_sym: HashMap<Sym, u32> = HashMap::new();
    let mut phase_flags: Vec<u8> = Vec::new();
    let mut any_lazy = false;

    for req in module_requests {
        let sid =
            intern_sym(sym_table, strings, req.specifier).ok_or(LowerError::UntraceableEntity {
                func: FuncId::new(0),
                kind: EntityKind::StringId,
                raw: req.specifier.0,
            })?;
        let idx = requests.len() as u32;
        req_idx_by_sym.entry(req.specifier).or_insert(idx);
        requests.push(sid);
        if req.lazy {
            any_lazy = true;
            phase_flags.push(1);
        } else {
            phase_flags.push(0);
        }
    }

    let mut ensure_req = |spec: Sym,
                          strings: &mut StringPool,
                          requests: &mut Vec<StringId>,
                          phase_flags: &mut Vec<u8>|
     -> Result<u32, LowerError> {
        if let Some(&idx) = req_idx_by_sym.get(&spec) {
            return Ok(idx);
        }
        let sid = intern_sym(sym_table, strings, spec).ok_or(LowerError::UntraceableEntity {
            func: FuncId::new(0),
            kind: EntityKind::StringId,
            raw: spec.0,
        })?;
        let idx = requests.len() as u32;
        req_idx_by_sym.insert(spec, idx);
        requests.push(sid);
        phase_flags.push(0);
        Ok(idx)
    };

    let sym_sid = |s: Sym, strings: &mut StringPool| -> Result<StringId, LowerError> {
        intern_sym(sym_table, strings, s).ok_or(LowerError::UntraceableEntity {
            func: FuncId::new(0),
            kind: EntityKind::StringId,
            raw: s.0,
        })
    };

    let mut records = Vec::with_capacity(imports.len() + exports.len());
    for imp in imports {
        match imp {
            ImportDecl::Regular {
                local_name,
                import_name,
                module_request,
            } => {
                let module_request_idx =
                    ensure_req(*module_request, strings, &mut requests, &mut phase_flags)?;
                records.push(ModuleRecord::RegularImport {
                    local_name: sym_sid(*local_name, strings)?,
                    import_name: sym_sid(*import_name, strings)?,
                    module_request_idx,
                });
            }
            ImportDecl::Namespace {
                local_name,
                module_request,
            } => {
                let module_request_idx =
                    ensure_req(*module_request, strings, &mut requests, &mut phase_flags)?;
                records.push(ModuleRecord::NamespaceImport {
                    local_name: sym_sid(*local_name, strings)?,
                    module_request_idx,
                });
            }
        }
    }
    for exp in exports {
        match exp {
            ExportDecl::Local {
                local_name,
                export_name,
            } => {
                records.push(ModuleRecord::LocalExport {
                    local_name: sym_sid(*local_name, strings)?,
                    export_name: sym_sid(*export_name, strings)?,
                });
            }
            ExportDecl::Indirect {
                export_name,
                import_name,
                module_request,
            } => {
                let module_request_idx =
                    ensure_req(*module_request, strings, &mut requests, &mut phase_flags)?;
                records.push(ModuleRecord::IndirectExport {
                    export_name: sym_sid(*export_name, strings)?,
                    import_name: sym_sid(*import_name, strings)?,
                    module_request_idx,
                });
            }
            ExportDecl::Star { module_request } => {
                let module_request_idx =
                    ensure_req(*module_request, strings, &mut requests, &mut phase_flags)?;
                records.push(ModuleRecord::StarExport { module_request_idx });
            }
        }
    }

    let phase = any_lazy.then_some(ModuleRequestPhase {
        source_offset: 0,
        flags: phase_flags,
    });
    Ok((
        ModuleData {
            source_offset: 0,
            requests,
            records,
        },
        phase,
    ))
}
