//! ArkTS 1.2 (`static_core`, `Dialect::Static`, `0.0.0.6`–`0.1.0.7`) two-pass
//! deterministic (`N20`) entity/OOP reservation and Braun SSA lifter (`#66`).
//!
//! Architecture:
//! - **Pass 1 (`N20` deterministic, sequential)**:
//!   1. Reserves `ClassId` slots `0..file.classes.len()` in `File::classes`
//!      (`BTreeMap`) order, then deterministically appends `Modifiers::EXTERNAL`
//!      stub `ClassData` records for every external class, array descriptor
//!      (`"[I"`, `"[Lstd/core/String;"`, `"[[D"`, including component array/object
//!      descriptors), and primitive `lda.type` pseudo-class (`"i32"`, `"f64"`, …)
//!      referenced anywhere in headers, signatures, annotations, debug locals,
//!      catch blocks, or `StaticMethodCode::entities`.
//!   2. Reserves dense `FuncId` (`0..file_methods`, matching `MethodIdx`) and
//!      `(ClassId, FieldId)` (`0..file_fields`, matching `FieldIdx`) slots plus
//!      deterministic forensic `StaticEntityRef::{ExternalMethod, ExternalField}`
//!      stubs attached to their owning `ClassData`.
//!   3. Populates `ClassData`, `FieldData` (lifting typed `FieldValue` constants),
//!      `FunctionData` headers (`Modifiers`, `FuncRole`, `FunctionKind`,
//!      `FrameAbi::for_static_arkts`, `Signature`, `Annotations`), and pre-interns
//!      method string/debug symbols so `SymbolTable` and `ClassData` are frozen
//!      before method-body lifting.
//!   4. Validates acyclic `super_class` + `interfaces` inheritance via an
//!      iterative 3-color DFS workstack (`LiftError::CyclicClassHierarchy`).
//! - **Pass 2b/2c (sequential or deterministic Rayon-parallel)**:
//!   Lifts `StaticMethodCode` bodies through [`cfg::build_static_cfg`],
//!   [`erek_ir::ssa_build::SsaBuilder`], and [`translate::translate_static_bytecode`],
//!   replaying per-method `ConstPool` events and local arenas in declaration
//!   order so `parallel: true` and `parallel: false` produce bit-for-bit
//!   identical [`erek_ir::Module`]s.

pub(crate) mod cfg;
pub(crate) mod translate;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use rayon::prelude::*;

use erek_abc::isa::{StaticBytecode, StaticEntityKind};
use erek_abc::model::{AnnotationValue, Annotations};
use erek_abc::{
    AccessFlags, Class, Field, FieldValue, File, Method, MethodCode, StaticEntityRef, StringId,
    Type,
};
use erek_ir::op::StaticElemTy;
use erek_ir::ssa_build::LocalArenas;
use erek_ir::{
    BlockId, ClassData, ClassId, ClassRole, Const, ConstId, Dialect, FieldData, FieldId, FuncId,
    FuncRole, FunctionData, FunctionKind, IdRemapper, InstId, Modifiers, Module, Signature,
    SourceLang, StaticTy, Sym, Ty, ValueDef, ValueId,
};

use crate::lift::{
    LiftBackend, LiftDiagnostic, LiftDiagnosticKind, LiftError, LiftOptions, LiftOutput, Lifter,
    PARALLEL_MIN_BYTECODES, PARALLEL_MIN_METHODS, metadata, resolve,
};

use self::translate::{
    LiftedStaticBody, ParStaticBackend, SeqStaticBackend, StaticConstEvent,
    lift_static_method_body, populate_bodyless_params,
};

/// Lift a `Dialect::Static` (`0.0.0.6`–`0.1.0.7`) `.abc` container into a
/// verified [`erek_ir::Module`] (`Dialect::StaticArkTS`) using [`LiftOptions::default`].
pub fn lift_static_file(file: &File) -> Result<Module, LiftError> {
    lift_static_file_with_options(file, &LiftOptions::default())
}

/// Lift a `Dialect::Static` (`0.0.0.6`–`0.1.0.7`) `.abc` container into an
/// [`erek_ir::Module`] (`Dialect::StaticArkTS`) with explicit [`LiftOptions`].
pub fn lift_static_file_with_options(
    file: &File,
    options: &LiftOptions,
) -> Result<Module, LiftError> {
    lift_static_report_impl(file, options, false).map(|o| o.module)
}

/// Force-enable parallel static method-body lifting regardless of file size
/// (used by hermetic determinism tests).
#[cfg(test)]
pub(crate) fn lift_static_file_forced_parallel(
    file: &File,
    retain_tail_capacity: bool,
) -> Result<Module, LiftError> {
    lift_static_report_impl(
        file,
        &LiftOptions {
            retain_tail_capacity,
            parallel: true,
            ..LiftOptions::default()
        },
        true,
    )
    .map(|o| o.module)
}

/// Resolved call/signature metadata for a reserved [`FuncId`] (`0..total_funcs`).
#[derive(Clone)]
pub(crate) struct StaticMethodInfo {
    pub(crate) owner_class: ClassId,
    pub(crate) name: Sym,
    pub(crate) is_static: bool,
    pub(crate) has_proto: bool,
    pub(crate) explicit_arity: usize,
    pub(crate) ret_ty: Ty,
}

/// Resolved field metadata for a `FieldIdx` or forensic `ExternalField`.
#[derive(Clone)]
pub(crate) struct StaticFieldInfo {
    pub(crate) class_id: ClassId,
    pub(crate) field_id: FieldId,
    pub(crate) name: Sym,
    pub(crate) ty: Ty,
    pub(crate) is_static: bool,
}

/// Forensic `ExternalMethod` lookup key `(class_sid, name_sid, source_offset)`.
type ForensicMethodKey = (StringId, StringId, u32);

/// Forensic `ExternalField` lookup key `(class_sid, name_sid, field_type, is_static, source_offset)`.
type ForensicFieldKey = (StringId, StringId, Type, bool, u32);

/// Read-only Pass-1 identity, type, and class-hierarchy tables shared across
/// sequential and parallel method-body lifting.
pub(crate) struct StaticTable {
    pub(crate) sid_to_class: HashMap<StringId, ClassId>,
    pub(crate) primitive_pseudo_classes: HashMap<Type, ClassId>,
    pub(crate) array_elem_class: Vec<Option<ClassId>>,
    pub(crate) array_prim_elem_ty: Vec<Option<StaticElemTy>>,
    pub(crate) super_class: Vec<Option<ClassId>>,
    pub(crate) super_depth: Vec<u32>,
    pub(crate) method_infos: Vec<StaticMethodInfo>,
    pub(crate) field_infos: Vec<StaticFieldInfo>,
    pub(crate) forensic_methods: HashMap<ForensicMethodKey, FuncId>,
    pub(crate) forensic_fields: HashMap<ForensicFieldKey, StaticFieldInfo>,
    pub(crate) string_class_id: Option<ClassId>,
    pub(crate) class_class_id: Option<ClassId>,
    pub(crate) promise_class_id: Option<ClassId>,
}

impl StaticTable {
    /// Resolve `file` `Type` to its binding [`erek_ir::Ty`] in `O(1)`.
    pub(crate) fn ty_of(&self, ty: &Type) -> Ty {
        match ty {
            Type::Void => Ty::Static(StaticTy::Void),
            Type::Bool => Ty::Static(StaticTy::U1),
            Type::I8 => Ty::Static(StaticTy::I8),
            Type::U8 => Ty::Static(StaticTy::U8),
            Type::I16 => Ty::Static(StaticTy::I16),
            Type::U16 => Ty::Static(StaticTy::U16),
            Type::I32 => Ty::Static(StaticTy::I32),
            Type::U32 => Ty::Static(StaticTy::U32),
            Type::I64 => Ty::Static(StaticTy::I64),
            Type::U64 => Ty::Static(StaticTy::U64),
            Type::F32 => Ty::Static(StaticTy::F32),
            Type::F64 => Ty::Static(StaticTy::F64),
            Type::Tagged => Ty::Any,
            Type::Reference(sid) => self
                .sid_to_class
                .get(sid)
                .copied()
                .map_or(Ty::Any, |cid| Ty::Static(StaticTy::Reference(cid))),
        }
    }

    /// Resolve a `StaticEntityRef::Type { ty, descriptor, .. }` to its reserved
    /// [`ClassId`] (including array classes and primitive pseudo-classes).
    pub(crate) fn resolve_type_entity(&self, ty: &Type, descriptor: StringId) -> Option<ClassId> {
        match ty {
            Type::Reference(ref_sid) => self
                .sid_to_class
                .get(ref_sid)
                .or_else(|| self.sid_to_class.get(&descriptor))
                .copied(),
            _ => self
                .sid_to_class
                .get(&descriptor)
                .or_else(|| self.primitive_pseudo_classes.get(ty))
                .copied(),
        }
    }

    /// Compute the lowest common ancestor along the acyclic `super_class` chain
    /// in `O(depth)` with zero allocation and zero recursion.
    pub(crate) fn lca_class(&self, mut a: ClassId, mut b: ClassId) -> Option<ClassId> {
        if a == b {
            return Some(a);
        }
        let mut da = *self.super_depth.get(a.index())?;
        let mut db = *self.super_depth.get(b.index())?;
        while da > db {
            a = (*self.super_class.get(a.index())?)?;
            da -= 1;
        }
        while db > da {
            b = (*self.super_class.get(b.index())?)?;
            db -= 1;
        }
        while a != b {
            a = (*self.super_class.get(a.index())?)?;
            b = (*self.super_class.get(b.index())?)?;
        }
        Some(a)
    }
}

/// Parse a `MethodDebugInfo::local_vars` type descriptor under `static_core`,
/// recognizing both pandasm primitive names (`"i32"`, `"f64"`, `"u1"`, …) and
/// `ets2panda` / Panda single-letter LNP primitive signatures (`"I"`, `"D"`,
/// `"Z"`, `"J"`, …) so `START_LOCAL` primitives never synthesize phantom classes.
pub(super) fn parse_static_local_type_descriptor(desc: &str, sid: StringId) -> Type {
    match desc {
        "V" | "void" => Type::Void,
        "Z" | "u1" => Type::Bool,
        "B" | "i8" => Type::I8,
        "H" | "u8" => Type::U8,
        "S" | "i16" => Type::I16,
        "C" | "u16" => Type::U16,
        "I" | "i32" => Type::I32,
        "U" | "u32" => Type::U32,
        "J" | "i64" => Type::I64,
        "Q" | "u64" => Type::U64,
        "F" | "f32" => Type::F32,
        "D" | "f64" => Type::F64,
        "A" | "any" => Type::Tagged,
        _ => Type::from_descriptor(desc, sid),
    }
}

/// Canonical descriptor string for non-reference `Type` variants when referenced
/// by `StaticEntityRef::Type` (`lda.type`).
const fn canonical_non_ref_type_name(ty: &Type) -> Option<&'static str> {
    match ty {
        Type::Void => Some("void"),
        Type::Bool => Some("u1"),
        Type::I8 => Some("i8"),
        Type::U8 => Some("u8"),
        Type::I16 => Some("i16"),
        Type::U16 => Some("u16"),
        Type::I32 => Some("i32"),
        Type::U32 => Some("u32"),
        Type::I64 => Some("i64"),
        Type::U64 => Some("u64"),
        Type::F32 => Some("f32"),
        Type::F64 => Some("f64"),
        Type::Tagged => Some("any"),
        Type::Reference(_) => None,
    }
}

/// Pass-1 class registry tracking interned descriptor bytes for `O(1)` array
/// component resolution.
struct Pass1Classes {
    sym_to_class: HashMap<Sym, ClassId>,
    primitive_pseudo_classes: HashMap<Type, ClassId>,
    desc_bytes: Vec<Vec<u8>>,
}

impl Pass1Classes {
    fn with_capacity(cap: usize) -> Self {
        Self {
            sym_to_class: HashMap::with_capacity(cap),
            primitive_pseudo_classes: HashMap::new(),
            desc_bytes: Vec::with_capacity(cap),
        }
    }

    fn raw_bytes_of_sid(file: &File, sid: StringId) -> Option<Vec<u8>> {
        if let Some(raw) = file.strings.raw_mutf8(sid) {
            Some(raw.to_vec())
        } else {
            file.strings.as_str(sid).map(|s| s.as_bytes().to_vec())
        }
    }

    fn intern_bytes_sym(lf: &mut Lifter<'_>, bytes: &[u8]) -> Sym {
        match std::str::from_utf8(bytes) {
            Ok(s) => lf.sym(s),
            Err(_) => {
                let lossy = String::from_utf8_lossy(bytes);
                lf.module.sym.intern_lossy_raw(&lossy, bytes)
            }
        }
    }

    fn ensure_bytes_stub(&mut self, lf: &mut Lifter<'_>, bytes: &[u8]) -> ClassId {
        let sym = Self::intern_bytes_sym(lf, bytes);
        if let Some(&cid) = self.sym_to_class.get(&sym) {
            return cid;
        }
        let cid = ClassId::new(lf.module.classes.len() as u32);
        let mut cls = ClassData::new(sym, sym);
        cls.modifiers = Modifiers::EXTERNAL;
        cls.source_lang = SourceLang::ArkTS;
        cls.role = ClassRole::Normal;
        lf.module.classes.push(cls);
        self.sym_to_class.insert(sym, cid);
        self.desc_bytes.push(bytes.to_vec());
        cid
    }

    /// Iteratively peel leading `'['` array rank prefixes and register any
    /// component array (`"[..."`) or object (`"L...;"`) descriptors as
    /// `Modifiers::EXTERNAL` classes (stopping at primitive single-letter codes
    /// so `"[I"` never invents a phantom `"I"` class).
    fn ensure_array_components(&mut self, lf: &mut Lifter<'_>, bytes: &[u8]) {
        let mut rest = bytes;
        while let Some(stripped) = rest.strip_prefix(b"[") {
            rest = stripped;
            if rest.starts_with(b"[") {
                let _ = self.ensure_bytes_stub(lf, rest);
            } else {
                if rest.starts_with(b"L") && rest.ends_with(b";") && rest.len() >= 3 {
                    let _ = self.ensure_bytes_stub(lf, rest);
                }
                break;
            }
        }
    }

    fn ensure_sid(&mut self, lf: &mut Lifter<'_>, sid: StringId) -> Result<ClassId, LiftError> {
        if let Some(&cid) = lf.class_to_id.get(&sid) {
            return Ok(cid);
        }
        let sym = lf
            .sym_of_file_sid(sid)
            .ok_or(LiftError::UnresolvedEntity(sid.index() as u32))?;
        let bytes = Self::raw_bytes_of_sid(lf.file, sid)
            .ok_or(LiftError::UnresolvedEntity(sid.index() as u32))?;
        let cid = if let Some(&existing) = self.sym_to_class.get(&sym) {
            existing
        } else {
            let id = ClassId::new(lf.module.classes.len() as u32);
            let mut cls = ClassData::new(sym, sym);
            cls.modifiers = Modifiers::EXTERNAL;
            cls.source_lang = SourceLang::ArkTS;
            cls.role = ClassRole::Normal;
            lf.module.classes.push(cls);
            self.sym_to_class.insert(sym, id);
            self.desc_bytes.push(bytes.clone());
            id
        };
        lf.class_to_id.insert(sid, cid);
        if bytes.starts_with(b"[") {
            self.ensure_array_components(lf, &bytes);
        }
        Ok(cid)
    }

    fn ensure_type(&mut self, lf: &mut Lifter<'_>, ty: &Type) -> Result<(), LiftError> {
        if let Type::Reference(sid) = ty {
            let _ = self.ensure_sid(lf, *sid)?;
        }
        Ok(())
    }

    fn ensure_type_entity(
        &mut self,
        lf: &mut Lifter<'_>,
        ty: Type,
        descriptor: StringId,
    ) -> Result<ClassId, LiftError> {
        match ty {
            Type::Reference(ref_sid) => {
                let cid = self.ensure_sid(lf, ref_sid)?;
                if descriptor != ref_sid && lf.file.strings.resolve(descriptor).is_some() {
                    lf.class_to_id.entry(descriptor).or_insert(cid);
                }
                Ok(cid)
            }
            _ => {
                let cid = if lf
                    .file
                    .strings
                    .resolve(descriptor)
                    .is_some_and(|s| !s.is_empty())
                {
                    self.ensure_sid(lf, descriptor)?
                } else if let Some(&existing) = self.primitive_pseudo_classes.get(&ty) {
                    existing
                } else {
                    let name = canonical_non_ref_type_name(&ty).unwrap_or("unknown");
                    self.ensure_bytes_stub(lf, name.as_bytes())
                };
                self.primitive_pseudo_classes.entry(ty).or_insert(cid);
                lf.class_to_id.entry(descriptor).or_insert(cid);
                Ok(cid)
            }
        }
    }

    /// Iteratively scan an [`erek_abc::model::Annotations`] set (4 retention buckets +
    /// nested `Record`, `Annotation`, and `Array` payloads) to pre-register all
    /// referenced class descriptors in deterministic order (zero recursion).
    fn ensure_annotations(
        &mut self,
        lf: &mut Lifter<'_>,
        anns: &Annotations,
    ) -> Result<(), LiftError> {
        let mut val_stack: Vec<&[AnnotationValue]> = Vec::new();
        for ann in anns
            .compile_time
            .iter()
            .chain(anns.runtime.iter())
            .chain(anns.compile_time_type.iter())
            .chain(anns.runtime_type.iter())
        {
            if lf.file.strings.resolve(ann.class_descriptor).is_some() {
                let _ = self.ensure_sid(lf, ann.class_descriptor)?;
            }
            for elem in &ann.elements {
                let _ = lf.sym_of_file_sid(elem.name);
                self.visit_ann_value(lf, &elem.value, &mut val_stack)?;
                while let Some(slice) = val_stack.pop() {
                    for item in slice.iter().rev() {
                        self.visit_ann_value(lf, item, &mut val_stack)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn visit_ann_value<'a>(
        &mut self,
        lf: &mut Lifter<'_>,
        v: &'a AnnotationValue,
        stack: &mut Vec<&'a [AnnotationValue]>,
    ) -> Result<(), LiftError> {
        match v {
            AnnotationValue::Record(sid) => {
                if lf.file.strings.resolve(*sid).is_some() {
                    let _ = self.ensure_sid(lf, *sid)?;
                }
            }
            AnnotationValue::Annotation(nested) => {
                if lf.file.strings.resolve(nested.class_descriptor).is_some() {
                    let _ = self.ensure_sid(lf, nested.class_descriptor)?;
                }
            }
            AnnotationValue::String(sid)
            | AnnotationValue::Method { name: sid, .. }
            | AnnotationValue::Enum { name: sid, .. } => {
                let _ = lf.sym_of_file_sid(*sid);
            }
            AnnotationValue::MethodHandle(rmh) => {
                let _ = lf.sym_of_file_sid(rmh.entity);
            }
            AnnotationValue::Array { values, .. } => {
                stack.push(values);
            }
            _ => {}
        }
        Ok(())
    }
}

fn static_class_modifiers(flags: AccessFlags, is_external: bool) -> Modifiers {
    let mut m = metadata::modifiers(flags);
    if flags.contains(AccessFlags::SYNTHETIC) {
        m |= Modifiers::SYNTHETIC;
    }
    if is_external {
        m |= Modifiers::EXTERNAL;
    }
    m
}

fn static_field_modifiers(flags: AccessFlags, is_external: bool) -> Modifiers {
    let mut m = metadata::modifiers(flags);
    if flags.contains(AccessFlags::FINAL) {
        m |= Modifiers::FINAL | Modifiers::READONLY;
    }
    if flags.contains(AccessFlags::VOLATILE) {
        m |= Modifiers::VOLATILE;
    }
    if flags.contains(AccessFlags::SYNTHETIC) {
        m |= Modifiers::SYNTHETIC;
    }
    if flags.contains(AccessFlags::ENUM) {
        m |= Modifiers::ENUM;
    }
    if is_external {
        m |= Modifiers::EXTERNAL;
    }
    m
}

fn static_method_modifiers(flags: AccessFlags, is_external: bool) -> Modifiers {
    let mut m = metadata::modifiers(flags);
    if flags
        .intersects(AccessFlags::NATIVE | AccessFlags::FAST_NATIVE | AccessFlags::CRITICAL_NATIVE)
    {
        m |= Modifiers::NATIVE;
    }
    if flags.contains(AccessFlags::SYNTHETIC) {
        m |= Modifiers::SYNTHETIC;
    }
    if flags.contains(AccessFlags::VARARGS) {
        m |= Modifiers::VARARGS;
    }
    if flags.contains(AccessFlags::STRICT) {
        m |= Modifiers::STRICT;
    }
    if is_external {
        m |= Modifiers::EXTERNAL;
    }
    m
}

fn classify_static_class_role(desc: &str, is_external: bool) -> ClassRole {
    if !is_external && (desc == "LETSGLOBAL;" || desc.ends_with("/ETSGLOBAL;")) {
        ClassRole::Global
    } else {
        ClassRole::Normal
    }
}

fn method_has_async_signal(file: &File, method: &Method, ignore_body: bool) -> bool {
    for ann in method
        .annotations
        .compile_time
        .iter()
        .chain(method.annotations.runtime.iter())
        .chain(method.annotations.compile_time_type.iter())
        .chain(method.annotations.runtime_type.iter())
    {
        if file.strings.as_str(ann.class_descriptor) == Some("Larkruntime/annotation/Async;") {
            return true;
        }
    }
    if !ignore_body
        && let Some(body) = &method.body
        && let MethodCode::Static(_) = &body.code
    {
        let bcs = body.static_bytecodes();
        if bcs.iter().any(|bc| {
            matches!(
                bc,
                StaticBytecode::EtsAsyncAwait(_)
                    | StaticBytecode::EtsAsyncDispatch
                    | StaticBytecode::EtsAsyncUnpack(_)
                    | StaticBytecode::EtsAsyncResolve(_)
                    | StaticBytecode::EtsAsyncReject(_)
            )
        }) {
            return true;
        }
    }
    false
}

fn classify_static_function_kind(
    file: &File,
    method: &Method,
    name_str: &str,
    is_static: bool,
    ignore_body: bool,
) -> FunctionKind {
    if !is_static
        && (name_str == "<ctor>"
            || (name_str != "<cctor>" && method.access_flags.contains(AccessFlags::CONSTRUCTOR)))
    {
        return FunctionKind::Constructor;
    }
    if method_has_async_signal(file, method, ignore_body) {
        return FunctionKind::Async;
    }
    if !is_static && name_str.starts_with("%%get-") {
        return FunctionKind::Getter;
    }
    if !is_static && name_str.starts_with("%%set-") {
        return FunctionKind::Setter;
    }
    FunctionKind::Function
}

fn lift_static_field_initial_value(
    lf: &mut Lifter<'_>,
    field: &Field,
) -> Result<Option<ConstId>, LiftError> {
    let Some(iv) = &field.initial_value else {
        return Ok(None);
    };
    let cid = match iv {
        FieldValue::I32(v) => match field.field_type {
            Type::Bool => lf.const_scalar(Const::Bool(*v != 0)),
            _ => lf.const_scalar(Const::Int32(*v as u32)),
        },
        FieldValue::I64(v) => match field.field_type {
            Type::U64 => lf.const_scalar(Const::UInt64(*v as u64)),
            _ => lf.const_scalar(Const::Int64(*v)),
        },
        FieldValue::F32(v) => lf.const_scalar(Const::float32(*v)),
        FieldValue::F64(v) => lf.const_scalar(Const::number(*v)),
        FieldValue::String(sid) | FieldValue::JsonFileContent { content: sid, .. } => {
            let sym = lf
                .sym_of_file_sid(*sid)
                .ok_or(LiftError::UnresolvedEntity(sid.index() as u32))?;
            lf.const_scalar(Const::String(sym))
        }
        FieldValue::LiteralArrayRef { index, .. } => resolve::const_for_literal_array(lf, index.0)?,
        FieldValue::ModuleData(_) | FieldValue::ModuleRequestPhase(_) => return Ok(None),
    };
    Ok(Some(cid))
}

/// Iterative 3-color DFS (`0 = unvisited`, `1 = active stack`, `2 = verified
/// acyclic`, zero recursion) over `super_class` + `interfaces`.
fn verify_acyclic_class_hierarchy(classes: &[ClassData]) -> Result<Vec<u32>, LiftError> {
    let n = classes.len();
    let mut color = vec![0u8; n];
    let mut dfs: Vec<(usize, usize)> = Vec::new();
    for start in 0..n {
        if color[start] != 0 {
            continue;
        }
        color[start] = 1;
        dfs.push((start, 0));
        while let Some((ci_ref, edge_pos)) = dfs.last_mut() {
            let cur = *ci_ref;
            let cls = &classes[cur];
            let next_super = if *edge_pos == 0 {
                *edge_pos = 1;
                if let Some(sup) = cls.super_class {
                    Some(sup)
                } else {
                    continue;
                }
            } else {
                let iface_idx = *edge_pos - 1;
                if let Some(&iface) = cls.interfaces.get(iface_idx) {
                    *edge_pos += 1;
                    Some(iface)
                } else {
                    None
                }
            };
            if let Some(target_cid) = next_super {
                let target_idx = target_cid.index();
                if target_idx < n {
                    match color[target_idx] {
                        0 => {
                            color[target_idx] = 1;
                            dfs.push((target_idx, 0));
                        }
                        1 => return Err(LiftError::CyclicClassHierarchy),
                        _ => {}
                    }
                }
            } else {
                color[cur] = 2;
                dfs.pop();
            }
        }
    }

    // `super_class` is now guaranteed acyclic; compute root-distance depths
    // iteratively in `O(V)`.
    let mut depth = vec![u32::MAX; n];
    let mut chain: Vec<usize> = Vec::new();
    for start in 0..n {
        if depth[start] != u32::MAX {
            continue;
        }
        let mut cur = start;
        while depth[cur] == u32::MAX {
            chain.push(cur);
            match classes[cur].super_class {
                Some(sup) if sup.index() < n => cur = sup.index(),
                _ => {
                    if let Some(root) = chain.pop() {
                        depth[root] = 0;
                        cur = root;
                    }
                    break;
                }
            }
        }
        let mut base_d = depth[cur];
        while let Some(node) = chain.pop() {
            base_d += 1;
            depth[node] = base_d;
        }
    }
    Ok(depth)
}

fn classify_array_descriptor(
    bytes: &[u8],
    sym_to_class: &HashMap<Sym, ClassId>,
    sym_table: &erek_ir::SymbolTable,
) -> (Option<StaticElemTy>, Option<ClassId>) {
    let Some(comp) = bytes.strip_prefix(b"[") else {
        return (None, None);
    };
    let prim = match comp {
        b"Z" => Some(StaticElemTy::U1),
        b"B" => Some(StaticElemTy::I8),
        b"H" => Some(StaticElemTy::U8),
        b"S" => Some(StaticElemTy::I16),
        b"C" => Some(StaticElemTy::U16),
        b"I" => Some(StaticElemTy::I32),
        b"U" => Some(StaticElemTy::U32),
        b"J" => Some(StaticElemTy::I64),
        b"Q" => Some(StaticElemTy::U64),
        b"F" => Some(StaticElemTy::F32),
        b"D" => Some(StaticElemTy::F64),
        b"A" => Some(StaticElemTy::Ref),
        _ if comp.starts_with(b"[") || (comp.starts_with(b"L") && comp.ends_with(b";")) => {
            Some(StaticElemTy::Ref)
        }
        _ => None,
    };
    let elem_cid = if comp.starts_with(b"[") || (comp.starts_with(b"L") && comp.ends_with(b";")) {
        std::str::from_utf8(comp)
            .ok()
            .and_then(|s| sym_table.get(s))
            .and_then(|sym| sym_to_class.get(&sym).copied())
    } else {
        None
    };
    (prim, elem_cid)
}

pub(crate) fn lift_static_report_impl(
    file: &File,
    options: &LiftOptions,
    force_parallel: bool,
) -> Result<LiftOutput, LiftError> {
    let lf = lift_static_core(file, options, force_parallel, false)?;
    Ok(LiftOutput {
        module: lf.module,
        bytecode_spans: lf.bytecode_spans,
        diagnostics: lf.diagnostics,
    })
}

pub(crate) fn lift_static_lossless_impl(
    file: &File,
    options: &LiftOptions,
    force_parallel: bool,
) -> Result<crate::fidelity::LiftedAbc, LiftError> {
    let lf = lift_static_core(file, options, force_parallel, true)?;
    let fidelity = crate::fidelity::AbcFidelity::capture(
        file,
        &lf.module,
        &lf.sid_to_sym,
        &lf.class_to_id,
        &lf.field_ids,
        lf.raw_occurrences,
    );
    Ok(crate::fidelity::LiftedAbc {
        module: lf.module,
        bytecode_spans: lf.bytecode_spans,
        diagnostics: lf.diagnostics,
        fidelity,
    })
}

fn lift_static_core<'f>(
    file: &'f File,
    options: &LiftOptions,
    force_parallel: bool,
    record_fidelity: bool,
) -> Result<Lifter<'f>, LiftError> {
    if file.dialect() != Some(erek_abc::Dialect::Static) {
        return Err(LiftError::ExpectedStaticFile);
    }

    let mut lf = Lifter::new_with_fidelity(file, record_fidelity);
    debug_assert_eq!(lf.module.dialect, Dialect::StaticArkTS);

    let total_file_classes = file.classes.len();
    let total_file_methods: usize = file.classes.values().map(|c| c.methods.len()).sum();
    let total_file_fields: usize = file.classes.values().map(|c| c.fields.len()).sum();
    let total_bytecodes: usize = file
        .all_methods()
        .filter_map(|(_, m)| m.body.as_ref())
        .map(|b| b.insn_count())
        .sum();
    let use_parallel = force_parallel
        || (options.parallel
            && total_file_methods >= PARALLEL_MIN_METHODS
            && total_bytecodes >= PARALLEL_MIN_BYTECODES);

    let mut p1 = Pass1Classes::with_capacity(total_file_classes.saturating_add(16));
    lf.class_to_id
        .reserve(total_file_classes.saturating_add(16));
    lf.method_names.reserve(total_file_methods);
    lf.field_ids.reserve(total_file_fields);

    // ── Pass 1a: Reserve `ClassId(0..file.classes.len())` in `BTreeMap` order ─
    for (&class_sid, class) in &file.classes {
        if class.descriptor != class_sid {
            return Err(LiftError::UnresolvedEntity(class.descriptor.index() as u32));
        }
        let desc_sym = lf
            .sym_of_file_sid(class.descriptor)
            .ok_or(LiftError::UnresolvedEntity(class.descriptor.index() as u32))?;
        let name_sym = lf.sym_of_file_sid(class.name).unwrap_or(desc_sym);
        let bytes = Pass1Classes::raw_bytes_of_sid(file, class.descriptor)
            .ok_or(LiftError::UnresolvedEntity(class.descriptor.index() as u32))?;
        let cid = ClassId::new(lf.module.classes.len() as u32);
        let mut placeholder = ClassData::new(desc_sym, name_sym);
        placeholder.source_lang = metadata::source_lang(class.source_lang);
        placeholder.modifiers = static_class_modifiers(class.access_flags, class.is_external);
        lf.module.classes.push(placeholder);
        lf.class_to_id.insert(class_sid, cid);
        p1.sym_to_class.entry(desc_sym).or_insert(cid);
        p1.desc_bytes.push(bytes);
    }

    // Reserve file `MethodIdx` names and `FieldIdx` coordinates so forward
    // references inside annotations and literal arrays resolve in `O(1)`.
    for (&class_sid, class) in &file.classes {
        let cid = lf.class_to_id[&class_sid];
        for method in &class.methods {
            let name = lf
                .sym_of_file_sid(method.name)
                .ok_or(LiftError::UnresolvedEntity(method.name.index() as u32))?;
            lf.method_names.push(name);
        }
        for (fi, _field) in class.fields.iter().enumerate() {
            lf.field_ids.push((cid, FieldId::new(fi as u32)));
        }
    }

    // ── Pass 1b: Deterministically discover all external/array/primitive stub classes
    //    and forensic `ExternalField` / `ExternalMethod` entities ──────────────
    for ci in 0..total_file_classes {
        if p1.desc_bytes[ci].starts_with(b"[") {
            let b = p1.desc_bytes[ci].clone();
            p1.ensure_array_components(&mut lf, &b);
        }
    }

    let mut pending_forensic_fields: Vec<ForensicFieldKey> = Vec::new();
    let mut seen_forensic_fields: HashSet<ForensicFieldKey> = HashSet::new();
    let mut pending_forensic_methods: Vec<ForensicMethodKey> = Vec::new();
    let mut seen_forensic_methods: HashSet<ForensicMethodKey> = HashSet::new();
    let mut forensic_non_static: HashSet<ForensicMethodKey> = HashSet::new();
    let mut forensic_is_ctor: HashSet<ForensicMethodKey> = HashSet::new();
    let mut forensic_repaired: Vec<Option<LiftDiagnosticKind>> = if options.forensic {
        vec![None; total_file_methods]
    } else {
        Vec::new()
    };
    let mut p1b_func_idx = 0usize;

    for class in file.classes.values() {
        if let Some(sup) = class.super_class {
            let _ = p1.ensure_sid(&mut lf, sup)?;
        }
        for &iface in &class.interfaces {
            let _ = p1.ensure_sid(&mut lf, iface)?;
        }
        if let Some(sf) = class.source_file {
            let _ = lf.sym_of_file_sid(sf);
        }
        p1.ensure_annotations(&mut lf, &class.annotations)?;

        for field in &class.fields {
            let _ = lf
                .sym_of_file_sid(field.name)
                .ok_or(LiftError::UnresolvedEntity(field.name.index() as u32))?;
            p1.ensure_type(&mut lf, &field.field_type)?;
            p1.ensure_annotations(&mut lf, &field.annotations)?;
        }

        for method in &class.methods {
            let cur_func_idx = p1b_func_idx;
            p1b_func_idx += 1;
            let method_mods = static_method_modifiers(
                method.access_flags,
                method.is_external || class.is_external,
            );
            let is_bodyless_decl = method_mods.intersects(
                Modifiers::EXTERNAL
                    .union(Modifiers::ABSTRACT)
                    .union(Modifiers::NATIVE),
            );
            if let Some(rt) = &method.return_type {
                p1.ensure_type(&mut lf, rt)?;
            }
            for at in &method.arg_types {
                p1.ensure_type(&mut lf, at)?;
            }
            p1.ensure_annotations(&mut lf, &method.annotations)?;

            if let Some(dbg) = &method.debug {
                if let Some(sf) = dbg.source_file {
                    let _ = lf.sym_of_file_sid(sf);
                }
                for lv in &dbg.local_vars {
                    let _ = lf.sym_of_file_sid(lv.name);
                    if let Some(desc_str) = file.strings.resolve(lv.type_signature)
                        && !desc_str.is_empty()
                    {
                        let parsed =
                            parse_static_local_type_descriptor(desc_str, lv.type_signature);
                        p1.ensure_type(&mut lf, &parsed)?;
                    }
                }
                for p in &dbg.params {
                    let _ = lf.sym_of_file_sid(p.name);
                }
            }

            match (is_bodyless_decl, method.body.as_ref()) {
                (true, Some(_)) => {
                    if !options.forensic {
                        return Err(LiftError::BodylessMethodHasBody);
                    }
                    forensic_repaired[cur_func_idx] =
                        Some(LiftDiagnosticKind::DeclarationBodyStripped);
                    lf.diagnostics.push(LiftDiagnostic {
                        func: FuncId::new(cur_func_idx as u32),
                        method_offset: method.offset,
                        kind: LiftDiagnosticKind::DeclarationBodyStripped,
                    });
                    continue;
                }
                (true, None) => continue,
                (false, None) => {
                    if !options.forensic {
                        return Err(LiftError::NoBody);
                    }
                    forensic_repaired[cur_func_idx] = Some(LiftDiagnosticKind::MissingBodyStubbed);
                    lf.diagnostics.push(LiftDiagnostic {
                        func: FuncId::new(cur_func_idx as u32),
                        method_offset: method.offset,
                        kind: LiftDiagnosticKind::MissingBodyStubbed,
                    });
                    continue;
                }
                (false, Some(body)) => {
                    let MethodCode::Static(static_code) = &body.code else {
                        return Err(LiftError::ExpectedStaticMethodCode);
                    };
                    if options.forensic {
                        let known_empty = match &static_code.storage {
                            erek_abc::model::StaticCodeStorage::Decoded(v) => v.is_empty(),
                            erek_abc::model::StaticCodeStorage::Span(s) => {
                                s.insn_count == 0 || s.bytes().is_empty()
                            }
                        };
                        if known_empty {
                            forensic_repaired[cur_func_idx] =
                                Some(LiftDiagnosticKind::EmptyBodyStubbed);
                            lf.diagnostics.push(LiftDiagnostic {
                                func: FuncId::new(cur_func_idx as u32),
                                method_offset: method.offset,
                                kind: LiftDiagnosticKind::EmptyBodyStubbed,
                            });
                            continue;
                        }
                    }
                    let upper_bc_len = static_code.storage.len();
                    for tb in &body.try_blocks {
                        if options.forensic
                            && !crate::lift::is_valid_forensic_try_range(tb, upper_bc_len)
                        {
                            continue;
                        }
                        for cb in &tb.catches {
                            if options.forensic
                                && !crate::lift::is_valid_forensic_catch_range(cb, upper_bc_len)
                            {
                                continue;
                            }
                            if let Some(tc) = cb.type_class {
                                let _ = p1.ensure_sid(&mut lf, tc)?;
                            }
                        }
                    }
                    for (_, eref) in &static_code.entities {
                        match *eref {
                            StaticEntityRef::String { id, .. } => {
                                let _ = lf
                                    .sym_of_file_sid(id)
                                    .ok_or(LiftError::UnresolvedEntity(id.index() as u32))?;
                            }
                            StaticEntityRef::Type { ty, descriptor, .. } => {
                                let _ = p1.ensure_type_entity(&mut lf, ty, descriptor)?;
                            }
                            StaticEntityRef::ExternalField {
                                class: f_cls,
                                name: f_name,
                                field_type,
                                is_static,
                                source_offset,
                            } => {
                                let _ = p1.ensure_sid(&mut lf, f_cls)?;
                                let _ = lf
                                    .sym_of_file_sid(f_name)
                                    .ok_or(LiftError::UnresolvedEntity(f_name.index() as u32))?;
                                p1.ensure_type(&mut lf, &field_type)?;
                                let key = (f_cls, f_name, field_type, is_static, source_offset);
                                if seen_forensic_fields.insert(key) {
                                    pending_forensic_fields.push(key);
                                }
                            }
                            StaticEntityRef::ExternalMethod {
                                class: m_cls,
                                name: m_name,
                                source_offset,
                            } => {
                                let _ = p1.ensure_sid(&mut lf, m_cls)?;
                                let _ = lf
                                    .sym_of_file_sid(m_name)
                                    .ok_or(LiftError::UnresolvedEntity(m_name.index() as u32))?;
                                let key = (m_cls, m_name, source_offset);
                                if file.strings.as_str(m_name) == Some("<ctor>") {
                                    forensic_non_static.insert(key);
                                    forensic_is_ctor.insert(key);
                                }
                                if seen_forensic_methods.insert(key) {
                                    pending_forensic_methods.push(key);
                                }
                            }
                            StaticEntityRef::Method(_)
                            | StaticEntityRef::Field(_)
                            | StaticEntityRef::LiteralArray(_) => {}
                        }
                    }

                    if !pending_forensic_methods.is_empty() {
                        let bcs = body.static_bytecodes();
                        for bc in bcs.iter() {
                            use StaticBytecode::*;
                            let (raw_mid, is_instance, is_ctor) = match *bc {
                                InitobjShort(id, ..) | Initobj(id, ..) | InitobjRange(id, ..) => {
                                    (id.0, true, true)
                                }
                                CallVirtShort(id, ..)
                                | CallVirt(id, ..)
                                | CallVirtRange(id, ..)
                                | CallVirtAccShort(id, ..)
                                | CallVirtAcc(id, ..)
                                | EtsCallNameShort(id, ..)
                                | EtsCallName(id, ..)
                                | EtsCallNameRange(id, ..) => (id.0, true, false),
                                _ => continue,
                            };
                            if let Some(StaticEntityRef::ExternalMethod {
                                class: m_cls,
                                name: m_name,
                                source_offset,
                            }) = static_code
                                .entities
                                .get(&(StaticEntityKind::MethodId, raw_mid))
                            {
                                let key = (*m_cls, *m_name, *source_offset);
                                if is_instance {
                                    forensic_non_static.insert(key);
                                }
                                if is_ctor {
                                    forensic_is_ctor.insert(key);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let total_funcs = total_file_methods + pending_forensic_methods.len();
    let mut forensic_methods: HashMap<ForensicMethodKey, FuncId> =
        HashMap::with_capacity(pending_forensic_methods.len());
    for (idx, &key) in pending_forensic_methods.iter().enumerate() {
        let fid = FuncId::new((total_file_methods + idx) as u32);
        forensic_methods.insert(key, fid);
    }

    // ── Pass 1c: Populate `ClassData` headers, fields & cycle-check hierarchy ──
    let mut field_infos: Vec<StaticFieldInfo> = Vec::with_capacity(total_file_fields);
    let mut class_schedule: Vec<(ClassId, &Class, u32)> = Vec::with_capacity(total_file_classes);
    let mut func_base = 0u32;

    for (&class_sid, class) in &file.classes {
        let class_id = lf.class_to_id[&class_sid];
        let descriptor = lf.sym_of_file_sid(class.descriptor).expect("pre-interned");
        let name = lf.sym_of_file_sid(class.name).unwrap_or(descriptor);
        let source_file = class.source_file.and_then(|s| lf.sym_of_file_sid(s));
        let super_class = class.super_class.map(|s| lf.class_to_id[&s]);
        let interfaces: Vec<ClassId> = class.interfaces.iter().map(|s| lf.class_to_id[s]).collect();
        let desc_str = file.strings.resolve(class.descriptor).unwrap_or("");
        let role = classify_static_class_role(desc_str, class.is_external);
        let cls_modifiers = static_class_modifiers(class.access_flags, class.is_external);

        let mut fields = Vec::with_capacity(class.fields.len());
        for (fi, f) in class.fields.iter().enumerate() {
            let f_name = lf.sym_of_file_sid(f.name).expect("pre-interned");
            let f_ty = match &f.field_type {
                Type::Reference(sid) => Ty::Static(StaticTy::Reference(lf.class_to_id[sid])),
                other => metadata::ty_of(&mut lf, other),
            };
            let f_mods = static_field_modifiers(f.access_flags, f.is_external || class.is_external);
            let iv_res = lift_static_field_initial_value(&mut lf, f);
            let initial_value = lf.check_const_overflow(iv_res)?;
            let ann_res = metadata::lift_annotations(&mut lf, &f.annotations);
            let annotations = lf.check_const_overflow(ann_res)?;
            field_infos.push(StaticFieldInfo {
                class_id,
                field_id: FieldId::new(fi as u32),
                name: f_name,
                ty: f_ty.clone(),
                is_static: f_mods.contains(Modifiers::STATIC),
            });
            fields.push(FieldData {
                name: f_name,
                ty: f_ty,
                modifiers: f_mods,
                initial_value,
                annotations,
            });
        }

        let cls_ann_res = metadata::lift_annotations(&mut lf, &class.annotations);
        let annotations = lf.check_const_overflow(cls_ann_res)?;
        let methods: Vec<FuncId> = (0..class.methods.len())
            .map(|mi| FuncId::new(func_base + mi as u32))
            .collect();

        lf.module.classes[class_id.index()] = ClassData {
            descriptor,
            name,
            modifiers: cls_modifiers,
            source_lang: metadata::source_lang(class.source_lang),
            role,
            super_class,
            interfaces,
            fields,
            methods,
            annotations,
            source_file,
            module_record: None,
            scope_names: None,
        };
        class_schedule.push((class_id, class, func_base));
        func_base += class.methods.len() as u32;
    }

    // Untrusted cycle guard over `super_class` + `interfaces` (zero recursion).
    let super_depth = verify_acyclic_class_hierarchy(&lf.module.classes)?;
    let super_class_vec: Vec<Option<ClassId>> =
        lf.module.classes.iter().map(|c| c.super_class).collect();

    // Attach forensic `StaticEntityRef::ExternalField` declarations deterministically.
    let mut forensic_fields: HashMap<ForensicFieldKey, StaticFieldInfo> =
        HashMap::with_capacity(pending_forensic_fields.len());
    for key in pending_forensic_fields {
        let (cls_sid, name_sid, field_type, is_static, _off) = key;
        let owner_cid = lf.class_to_id[&cls_sid];
        let f_name = lf.sym_of_file_sid(name_sid).expect("pre-interned");
        let f_ty = match &field_type {
            Type::Reference(sid) => Ty::Static(StaticTy::Reference(lf.class_to_id[sid])),
            other => metadata::ty_of(&mut lf, other),
        };
        let mut f_mods = Modifiers::EXTERNAL;
        if is_static {
            f_mods |= Modifiers::STATIC;
        }
        let fid = FieldId::new(lf.module.classes[owner_cid.index()].fields.len() as u32);
        lf.module.classes[owner_cid.index()].fields.push(FieldData {
            name: f_name,
            ty: f_ty.clone(),
            modifiers: f_mods,
            initial_value: None,
            annotations: Vec::new(),
        });
        forensic_fields.insert(
            key,
            StaticFieldInfo {
                class_id: owner_cid,
                field_id: fid,
                name: f_name,
                ty: f_ty,
                is_static,
            },
        );
    }

    // Precompute `O(1)` array component metadata across all `ClassId`s.
    let num_classes = lf.module.classes.len();
    let mut array_prim_elem_ty = Vec::with_capacity(num_classes);
    let mut array_elem_class = Vec::with_capacity(num_classes);
    for bytes in &p1.desc_bytes {
        let (prim, elem_cid) = classify_array_descriptor(bytes, &p1.sym_to_class, &lf.module.sym);
        array_prim_elem_ty.push(prim);
        array_elem_class.push(elem_cid);
    }

    let lookup_known_class = |desc: &str| -> Option<ClassId> {
        lf.module
            .sym
            .get(desc)
            .and_then(|sym| p1.sym_to_class.get(&sym).copied())
    };
    let string_class_id = lookup_known_class("Lstd/core/String;");
    let class_class_id = lookup_known_class("Lstd/core/Class;");
    let promise_class_id = lookup_known_class("Lstd/core/Promise;");

    // ── Pass 1d: Reserve & populate `FunctionData` headers (`0..total_funcs`) ──
    if options.retain_tail_capacity {
        lf.module
            .functions
            .reserve(total_funcs.saturating_add((total_funcs >> 4).max(64)));
    } else {
        lf.module.functions.reserve_exact(total_funcs);
    }
    let mut method_infos: Vec<StaticMethodInfo> = Vec::with_capacity(total_funcs);

    for &(class_id, class, base) in &class_schedule {
        let cls_role = lf.module.classes[class_id.index()].role;
        for (mi, method) in class.methods.iter().enumerate() {
            let cur_func_idx = base as usize + mi;
            let repair = forensic_repaired.get(cur_func_idx).copied().flatten();
            let degraded_ext = matches!(
                repair,
                Some(LiftDiagnosticKind::MissingBodyStubbed | LiftDiagnosticKind::EmptyBodyStubbed)
            );
            let ignore_body = repair.is_some();
            let name_sym = lf.sym_of_file_sid(method.name).expect("pre-interned");
            let name_str = file.strings.resolve(method.name).unwrap_or("");
            let mods = static_method_modifiers(
                method.access_flags,
                method.is_external || class.is_external || degraded_ext,
            );
            let is_static = mods.contains(Modifiers::STATIC);
            let is_external = mods.contains(Modifiers::EXTERNAL);
            let kind =
                classify_static_function_kind(file, method, name_str, is_static, ignore_body);
            let mut fd = FunctionData::with_dialect_and_modifiers(
                class_id,
                name_sym,
                kind,
                Dialect::StaticArkTS,
                mods,
            );
            fd.role = if !is_external && name_str == "<cctor>" {
                if cls_role == ClassRole::Global {
                    FuncRole::ModuleInit
                } else {
                    FuncRole::ClassStaticInit
                }
            } else {
                FuncRole::Normal
            };
            let ret_ty = match &method.return_type {
                Some(Type::Reference(sid)) => Ty::Static(StaticTy::Reference(lf.class_to_id[sid])),
                Some(other) => metadata::ty_of(&mut lf, other),
                None => Ty::Static(StaticTy::Void),
            };
            let implicit_h = usize::from(!is_static);
            let mut param_tys = Vec::with_capacity(implicit_h + method.arg_types.len());
            if !is_static {
                param_tys.push(Ty::Static(StaticTy::Reference(class_id)));
            }
            for t in &method.arg_types {
                let ty = match t {
                    Type::Reference(sid) => Ty::Static(StaticTy::Reference(lf.class_to_id[sid])),
                    other => metadata::ty_of(&mut lf, other),
                };
                param_tys.push(ty);
            }
            fd.sig = Some(Signature {
                return_ty: Some(ret_ty.clone()),
                param_tys,
            });
            let ann_res = metadata::lift_annotations(&mut lf, &method.annotations);
            fd.annotations = lf.check_const_overflow(ann_res)?;
            method_infos.push(StaticMethodInfo {
                owner_class: class_id,
                name: name_sym,
                is_static,
                has_proto: true,
                explicit_arity: method.arg_types.len(),
                ret_ty,
            });
            lf.module.functions.push(fd);
        }
    }

    // Append forensic `StaticEntityRef::ExternalMethod` stubs (`total_file_methods..total_funcs`)
    // and register each stub's `FuncId` on its owning `ClassData::methods`.
    for key in pending_forensic_methods {
        let (cls_sid, name_sid, _off) = key;
        let owner_cid = lf.class_to_id[&cls_sid];
        let fid = forensic_methods[&key];
        let name_sym = lf.sym_of_file_sid(name_sid).expect("pre-interned");
        let is_static = !forensic_non_static.contains(&key);
        let is_ctor = forensic_is_ctor.contains(&key);
        let mut mods = Modifiers::EXTERNAL;
        if is_static {
            mods |= Modifiers::STATIC;
        }
        let kind = if is_ctor {
            FunctionKind::Constructor
        } else {
            FunctionKind::Function
        };
        let fd = FunctionData::with_dialect_and_modifiers(
            owner_cid,
            name_sym,
            kind,
            Dialect::StaticArkTS,
            mods,
        );
        lf.module.classes[owner_cid.index()].methods.push(fid);
        method_infos.push(StaticMethodInfo {
            owner_class: owner_cid,
            name: name_sym,
            is_static,
            has_proto: false,
            explicit_arity: 0,
            ret_ty: Ty::Any,
        });
        lf.module.functions.push(fd);
    }

    let table = StaticTable {
        sid_to_class: lf.class_to_id.clone(),
        primitive_pseudo_classes: p1.primitive_pseudo_classes,
        array_elem_class,
        array_prim_elem_ty,
        super_class: super_class_vec,
        super_depth,
        method_infos,
        field_infos,
        forensic_methods,
        forensic_fields,
        string_class_id,
        class_class_id,
        promise_class_id,
    };

    // ── Pass 2b/2c: Lift method bodies sequentially or in parallel ──────────
    lf.check_const_overflow(Ok(()))?;
    if use_parallel {
        let res = lift_static_methods_parallel(
            &mut lf,
            &table,
            &class_schedule,
            total_file_methods,
            options,
        );
        lf.check_const_overflow(res)?;
    } else {
        let est_blocks = total_file_methods.saturating_mul(5);
        if options.retain_tail_capacity {
            let bc_extra = (total_bytecodes >> 4).max(64);
            let blk_extra = (est_blocks >> 4).max(64);
            lf.module
                .insts
                .reserve(total_bytecodes.saturating_add(bc_extra));
            lf.module
                .values
                .reserve(total_bytecodes.saturating_add(bc_extra));
            lf.module
                .blocks
                .reserve(est_blocks.saturating_add(blk_extra));
        } else {
            lf.module.insts.reserve_exact(total_bytecodes);
            lf.module.values.reserve_exact(total_bytecodes);
            lf.module.blocks.reserve_exact(est_blocks);
        }
        let mut seq_spans: Vec<(InstId, erek_ir::BytecodeSpan)> = if options.capture_bytecode_spans
        {
            Vec::with_capacity(total_bytecodes)
        } else {
            Vec::new()
        };
        for &(class_id, class, base) in &class_schedule {
            for (mi, method) in class.methods.iter().enumerate() {
                let func_id = FuncId::new(base + mi as u32);
                let mut fd = std::mem::replace(
                    &mut lf.module.functions[func_id.index()],
                    FunctionData::with_dialect(
                        class_id,
                        Sym::new(0),
                        FunctionKind::Function,
                        Dialect::StaticArkTS,
                    ),
                );
                let res = {
                    let mut backend = SeqStaticBackend {
                        lf: &mut lf,
                        table: &table,
                    };
                    if fd.is_bodyless() {
                        populate_bodyless_params(&mut backend, class_id, method, &mut fd)
                            .map(|()| LiftedStaticBody::default())
                    } else {
                        match method.body.as_ref() {
                            Some(body) => lift_static_method_body(
                                &mut backend,
                                class_id,
                                func_id,
                                method,
                                body,
                                &mut fd,
                                options.forensic,
                                options.capture_bytecode_spans,
                            ),
                            None => Err(LiftError::NoBody),
                        }
                    }
                };
                let lifted_body = lf.check_const_overflow(res)?;
                if let Some(diag) = lifted_body.extra_diagnostic {
                    lf.diagnostics.push(diag);
                }
                if options.capture_bytecode_spans {
                    seq_spans.extend(lifted_body.inst_spans);
                }
                lf.module.functions[func_id.index()] = fd;
            }
        }
        if options.capture_bytecode_spans {
            lf.bytecode_spans = Some(crate::lift::build_bytecode_provenance(
                lf.module.insts.len(),
                seq_spans,
                &lf.module,
                options.retain_tail_capacity,
            )?);
        }
    }

    if options.forensic && lf.diagnostics.len() > 1 {
        lf.diagnostics.sort_by_key(|d| d.func.raw());
    }

    // Populate `params` on forensic `ExternalMethod` stubs (`total_file_methods..total_funcs`).
    for func_idx in total_file_methods..total_funcs {
        let info = &table.method_infos[func_idx];
        if !info.is_static {
            let values = &mut lf.module.values;
            let val = ValueId::new(values.len() as u32);
            values.push(erek_ir::Value {
                def: ValueDef::Param(0),
                ty: Ty::Static(StaticTy::Reference(info.owner_class)),
            });
            lf.module.functions[func_idx].params.push(val);
            lf.module.functions[func_idx].params.shrink_to_fit();
        }
    }

    if let Some(err) = lf.const_overflow {
        return Err(LiftError::ConstPoolOverflow(err));
    }

    if !options.retain_tail_capacity {
        lf.diagnostics.shrink_to_fit();
        for cls in &mut lf.module.classes {
            cls.interfaces.shrink_to_fit();
            cls.fields.shrink_to_fit();
            cls.methods.shrink_to_fit();
            cls.annotations.shrink_to_fit();
        }
        lf.module.classes.shrink_to_fit();
        lf.module.functions.shrink_to_fit();
        lf.module.blocks.shrink_to_fit();
        lf.module.insts.shrink_to_fit();
        lf.module.values.shrink_to_fit();
    }

    Ok(lf)
}

/// Completed per-method fragment produced by a Rayon worker during static Pass 2b.
pub(super) struct StaticMethodFragment {
    pub(super) fd: FunctionData,
    pub(super) extra_diagnostic: Option<LiftDiagnostic>,
    pub(super) inst_spans: Vec<(InstId, erek_ir::BytecodeSpan)>,
    pub(super) arenas: LocalArenas,
    pub(super) const_events: Vec<StaticConstEvent>,
    pub(super) raw_occurrences: Vec<crate::fidelity::RawLitOccurrence>,
    pub(super) debug_source_code_sid: Option<StringId>,
    pub(super) local_const_overflow: bool,
}

/// Finalize a static worker's result, prioritizing any worker-local
/// `ConstId` overflow ahead of intervening body errors (`#148`).
#[inline]
pub(super) fn finalize_static_worker_fragment(
    backend: ParStaticBackend<'_, '_>,
    fd: FunctionData,
    res: Result<LiftedStaticBody, LiftError>,
) -> Result<StaticMethodFragment, LiftError> {
    if backend.local_const_overflow {
        return Err(LiftError::ConstPoolOverflow(
            erek_ir::consts::ConstPoolOverflow,
        ));
    }
    let lifted_body = res?;
    Ok(StaticMethodFragment {
        fd,
        extra_diagnostic: lifted_body.extra_diagnostic,
        inst_spans: lifted_body.inst_spans,
        arenas: backend.arenas,
        const_events: backend.const_events,
        raw_occurrences: backend.raw_occurrences,
        debug_source_code_sid: backend.debug_source_code_sid,
        local_const_overflow: backend.local_const_overflow,
    })
}

/// Zero-allocation [`IdRemapper`] for merging worker-local [`ConstId`]s and
/// `0`-based arenas into [`Module`] during static Pass 2c.
struct StaticMergeRemapper<'a> {
    base_const_len: usize,
    const_map: &'a [ConstId],
    block_offset: u32,
    inst_offset: u32,
    value_offset: u32,
}

impl IdRemapper for StaticMergeRemapper<'_> {
    #[inline]
    fn remap_const(&mut self, id: ConstId) -> ConstId {
        id.index()
            .checked_sub(self.base_const_len)
            .and_then(|rel| self.const_map.get(rel).copied())
            .unwrap_or(id)
    }

    #[inline]
    fn remap_block(&mut self, id: BlockId) -> BlockId {
        BlockId::new(id.raw().wrapping_add(self.block_offset))
    }

    #[inline]
    fn remap_inst(&mut self, id: InstId) -> InstId {
        InstId::new(id.raw().wrapping_add(self.inst_offset))
    }

    #[inline]
    fn remap_value(&mut self, id: ValueId) -> ValueId {
        ValueId::new(id.raw().wrapping_add(self.value_offset))
    }
}

/// Validate that `root_idx` in `file.literal_arrays` is in-bounds and acyclic
/// in exact `resolve.rs` DFS pre-order (`O(1)` native stack, lock-free
/// `AtomicU8` memoization for valid subtrees across Rayon workers).
pub(super) fn validate_static_lit_array(
    file: &File,
    lit_valid_cache: &[AtomicU8],
    method_count: usize,
    root_idx: u32,
) -> Result<(), LiftError> {
    if lit_valid_cache
        .get(root_idx as usize)
        .is_some_and(|flag| flag.load(Ordering::Relaxed) == 1)
    {
        return Ok(());
    }
    let Some(root_arr) = file.literal_arrays.get(root_idx as usize) else {
        return Err(LiftError::LiteralArrayOutOfRange(root_idx));
    };

    struct Frame<'a> {
        idx: u32,
        values: &'a [erek_abc::LiteralValue],
        pos: usize,
    }

    let str_len = file.strings.len();
    let mut active = BTreeSet::new();
    active.insert(root_idx);
    let mut stack = vec![Frame {
        idx: root_idx,
        values: &root_arr.values,
        pos: 0,
    }];

    while let Some(pos) = stack.last().map(|f| f.pos) {
        let top = stack.len() - 1;
        let values = stack[top].values;
        if pos < values.len() {
            let v = &values[pos];
            stack[top].pos += 1;
            match v {
                erek_abc::LiteralValue::String(sid)
                | erek_abc::LiteralValue::EtsImplements(sid) => {
                    if sid.index() >= str_len {
                        return Err(LiftError::UnresolvedEntity(sid.index() as u32));
                    }
                }
                erek_abc::LiteralValue::ArrayString(sids) => {
                    for &sid in sids {
                        if sid.index() >= str_len {
                            return Err(LiftError::UnresolvedEntity(sid.index() as u32));
                        }
                    }
                }
                erek_abc::LiteralValue::Method(midx)
                | erek_abc::LiteralValue::GeneratorMethod(midx)
                | erek_abc::LiteralValue::AsyncMethod(midx)
                | erek_abc::LiteralValue::AsyncGeneratorMethod(midx)
                | erek_abc::LiteralValue::Getter(midx)
                | erek_abc::LiteralValue::Setter(midx) => {
                    if midx.index() >= method_count {
                        return Err(LiftError::UnresolvedEntity(midx.0));
                    }
                }
                erek_abc::LiteralValue::LiteralArray(child)
                | erek_abc::LiteralValue::LiteralBufferIndex(child) => {
                    let child_idx = child.0;
                    if lit_valid_cache
                        .get(child_idx as usize)
                        .is_some_and(|flag| flag.load(Ordering::Relaxed) == 1)
                    {
                        continue;
                    }
                    let Some(child_arr) = file.literal_arrays.get(child_idx as usize) else {
                        return Err(LiftError::LiteralArrayOutOfRange(child_idx));
                    };
                    if !active.insert(child_idx) {
                        return Err(LiftError::LiteralArrayCycle(child_idx));
                    }
                    stack.push(Frame {
                        idx: child_idx,
                        values: &child_arr.values,
                        pos: 0,
                    });
                }
                _ => {}
            }
        } else {
            let Some(done) = stack.pop() else {
                break;
            };
            active.remove(&done.idx);
            if let Some(slot) = lit_valid_cache.get(done.idx as usize) {
                slot.store(1, Ordering::Relaxed);
            }
        }
    }
    Ok(())
}

fn lift_static_methods_parallel<'f>(
    lf: &mut Lifter<'f>,
    table: &StaticTable,
    class_schedule: &[(ClassId, &'f Class, u32)],
    total_file_methods: usize,
    options: &LiftOptions,
) -> Result<(), LiftError> {
    if total_file_methods == 0 {
        if options.capture_bytecode_spans {
            lf.bytecode_spans = Some(crate::lift::build_bytecode_provenance(
                0,
                std::iter::empty(),
                &lf.module,
                options.retain_tail_capacity,
            )?);
        }
        return Ok(());
    }

    let mut jobs: Vec<(usize, ClassId, &'f Method, FunctionData)> =
        Vec::with_capacity(total_file_methods);
    for &(class_id, class, base) in class_schedule {
        for (mi, method) in class.methods.iter().enumerate() {
            let func_idx = base as usize + mi;
            let fd = std::mem::replace(
                &mut lf.module.functions[func_idx],
                FunctionData::with_dialect(
                    class_id,
                    Sym::new(0),
                    FunctionKind::Function,
                    Dialect::StaticArkTS,
                ),
            );
            jobs.push((func_idx, class_id, method, fd));
        }
    }

    let base_const_len = lf.module.consts.len();
    let lit_valid_cache: Vec<AtomicU8> = (0..lf.file.literal_arrays.len())
        .map(|_| AtomicU8::new(0))
        .collect();
    let min_err_idx = AtomicUsize::new(usize::MAX);

    let results: Vec<Option<Result<StaticMethodFragment, LiftError>>> = {
        let file = lf.file;
        let base_consts = &lf.module.consts;
        let base_sid_to_sym = &lf.sid_to_sym;
        let base_lit_cache = &lf.lit_cache;
        let total_method_count = lf.method_names.len();
        let record_fidelity = lf.record_fidelity;
        let forensic = options.forensic;
        let capture_bytecode_spans = options.capture_bytecode_spans;

        jobs.into_par_iter()
            .map(|(job_idx, class_id, method, mut fd)| {
                if job_idx > min_err_idx.load(Ordering::Relaxed) {
                    return None;
                }
                let insn_hint = method.body.as_ref().map_or(0, |b| b.insn_count());
                let mut backend = ParStaticBackend::new(
                    file,
                    table,
                    base_consts,
                    base_sid_to_sym,
                    base_lit_cache,
                    &lit_valid_cache,
                    total_method_count,
                    insn_hint,
                    record_fidelity,
                );
                let res = if fd.is_bodyless() {
                    populate_bodyless_params(&mut backend, class_id, method, &mut fd)
                        .map(|()| LiftedStaticBody::default())
                } else {
                    match method.body.as_ref() {
                        Some(body) => lift_static_method_body(
                            &mut backend,
                            class_id,
                            FuncId::new(job_idx as u32),
                            method,
                            body,
                            &mut fd,
                            forensic,
                            capture_bytecode_spans,
                        ),
                        None => Err(LiftError::NoBody),
                    }
                };
                match finalize_static_worker_fragment(backend, fd, res) {
                    Ok(frag) => Some(Ok(frag)),
                    Err(err) => {
                        min_err_idx.fetch_min(job_idx, Ordering::Relaxed);
                        Some(Err(err))
                    }
                }
            })
            .collect()
    };

    let mut sum_blocks = 0usize;
    let mut sum_insts = 0usize;
    let mut sum_values = 0usize;
    let mut has_err = false;
    for item in &results {
        match item {
            Some(Ok(frag)) => {
                sum_blocks += frag.arenas.blocks.len();
                sum_insts += frag.arenas.insts.len();
                sum_values += frag.arenas.values.len();
            }
            Some(Err(_)) => {
                has_err = true;
                break;
            }
            None => break,
        }
    }
    if has_err {
        for item in results.into_iter().flatten() {
            let _ = item?;
        }
        unreachable!("has_err implies at least one Err in results");
    }

    if options.retain_tail_capacity {
        lf.module
            .blocks
            .reserve(sum_blocks.saturating_add((sum_blocks >> 4).max(64)));
        lf.module
            .insts
            .reserve(sum_insts.saturating_add((sum_insts >> 4).max(64)));
        lf.module
            .values
            .reserve(sum_values.saturating_add((sum_values >> 4).max(64)));
    } else {
        lf.module.blocks.reserve_exact(sum_blocks);
        lf.module.insts.reserve_exact(sum_insts);
        lf.module.values.reserve_exact(sum_values);
    }

    let mut par_spans: Vec<(InstId, erek_ir::BytecodeSpan)> = if options.capture_bytecode_spans {
        Vec::with_capacity(sum_insts)
    } else {
        Vec::new()
    };

    let mut const_map: Vec<ConstId> = Vec::new();
    for (func_idx, item) in results.into_iter().enumerate() {
        let Some(res) = item else {
            unreachable!("no job before min_err_idx can be skipped");
        };
        let mut frag = res?;
        if frag.local_const_overflow {
            return Err(LiftError::ConstPoolOverflow(
                erek_ir::consts::ConstPoolOverflow,
            ));
        }
        const_map.clear();

        for ev in frag.const_events {
            match ev {
                StaticConstEvent::Intern(c) => {
                    const_map.push(lf.module.consts.try_intern(c)?);
                }
                StaticConstEvent::LitArray(idx) => {
                    let cid = resolve::const_for_literal_array(lf, idx)?;
                    const_map.push(cid);
                }
            }
        }

        let block_offset = lf.module.blocks.len() as u32;
        let inst_offset = lf.module.insts.len() as u32;
        let value_offset = lf.module.values.len() as u32;
        let mut remapper = StaticMergeRemapper {
            base_const_len,
            const_map: &const_map,
            block_offset,
            inst_offset,
            value_offset,
        };

        frag.fd.remap_ids(&mut remapper);
        for blk in &mut frag.arenas.blocks {
            blk.remap_ids(&mut remapper);
        }
        for inst in &mut frag.arenas.insts {
            inst.remap_ids(&mut remapper);
        }
        for val in &mut frag.arenas.values {
            val.remap_ids(&mut remapper);
        }

        if lf.record_fidelity && !frag.raw_occurrences.is_empty() {
            lf.raw_occurrences.reserve(frag.raw_occurrences.len());
            for occ in frag.raw_occurrences {
                lf.raw_occurrences.push(crate::fidelity::RawLitOccurrence {
                    func: occ.func,
                    inst: remapper.remap_inst(occ.inst),
                    op_kind: occ.op_kind,
                    orig_idx: occ.orig_idx,
                });
            }
        }

        if let Some(diag) = frag.extra_diagnostic {
            lf.diagnostics.push(diag);
        }

        if options.capture_bytecode_spans {
            for (local_iid, span) in frag.inst_spans {
                let global_iid = remapper.remap_inst(local_iid);
                par_spans.push((global_iid, span));
            }
        }

        if let Some(sid) = frag.debug_source_code_sid
            && let Some(dbg) = &mut frag.fd.debug
        {
            dbg.source_code = lf.backend_resolve_source_code(sid);
        }

        lf.module.blocks.append(&mut frag.arenas.blocks);
        lf.module.insts.append(&mut frag.arenas.insts);
        lf.module.values.append(&mut frag.arenas.values);
        lf.module.functions[func_idx] = frag.fd;
    }

    if options.capture_bytecode_spans {
        lf.bytecode_spans = Some(crate::lift::build_bytecode_provenance(
            sum_insts,
            par_spans,
            &lf.module,
            options.retain_tail_capacity,
        )?);
    }

    Ok(())
}
