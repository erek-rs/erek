//! Crate-private `.abc` wire-fidelity sidecar ([`AbcFidelity`]) paired with
//! [`LiftedAbc`] for lossless round-trip lowering and container rewriting (`#148`).
//!
//! Keeps format-layer wire tags (`Integer8`, `BuiltinTypeIndex`, `EtsImplements`,
//! `NullValue(u8)`, `Accessor(u8)`, `LiteralBufferIndex`, `static_core`
//! `AsyncMethod`, 4-bucket retention & typed scalar/nested annotations,
//! `ParamAnnotations`, wire-only `Type::U32` fields, and `static_core` header
//! export/visibility metadata) strictly out of [`erek_ir::Const`] and
//! [`erek_ir::Module`], while guaranteeing:
//!
//! - `lift_lossless(file, opts).module` is `100%` identical to
//!   [`crate::lift_file_with_options`], with zero extra interned symbols or
//!   constants (`WireStringArena` snapshots raw MUTF-8 wire bytes directly from
//!   `file.strings`, immune to `Module::sym` replacement or mutation);
//! - `parallel: true` (including forced-parallel small fixtures) and
//!   `parallel: false` produce `100%` identical `module` and `AbcFidelity`;
//! - all literal-array, annotation, and post-transform template validation and
//!   materialization passes run iteratively on explicit heap workstacks with
//!   zero call-stack or derived-trait recursion.

use std::collections::{HashMap, HashSet};

use erek_abc::model::{
    Annotation as FileAnnotation, AnnotationElem, AnnotationValue, Annotations,
    ES_MODULE_RECORD_DESCRIPTOR, ES_SCOPE_NAMES_RECORD_DESCRIPTOR, FieldValue, MethodHandleType,
    ModuleData, ModuleRecord as FileModuleRecord, ModuleRequestPhase, ParamAnnotations,
    ResolvedMethodHandle, SCOPE_NAMES_FIELD, TYPE_SUMMARY_OFFSET_FIELD,
};
use erek_abc::{
    AccessFlags, EntityRef, FieldIdx, File, FileType, FunctionKind as FileFunctionKind,
    LiteralArray, LiteralArrayIdx, LiteralValue, MethodCode, MethodIdx,
    SourceLang as FileSourceLang, StaticEntityRef, StringId, StringPool, Type, Version,
};
use erek_ir::{
    AnnValue, Annotation as IrAnnotation, ClassId, ConstId, ConstView, Dialect, EsModule,
    ExportDecl, FieldId, FuncId, FunctionKind as IrFunctionKind, ImportDecl, InstId, LitMethodKind,
    Modifiers, Module, ModuleRequest, ObjectEntry, Signature, SourceLang as IrSourceLang, Sym,
    SymbolTable, Ty, TypedArrayTag,
};

use crate::lower::LowerError;
use crate::lower::module_lower::intern_sym;

/// A lifted [`erek_ir::Module`] paired with private `.abc` wire-fidelity
/// provenance for lossless round-trip lowering and container rewriting (`#148`).
///
/// Produced by [`crate::lift_lossless`] and consumed by [`crate::lower_lossless`],
/// [`crate::rewrite_lossless`], and [`crate::rewrite_lossless_owned`]. IR analysis
/// and optimization passes operate directly on [`Self::module`]; untouched
/// literal-array occurrences, 4-bucket annotations, parameter annotations,
/// wire-only record fields, and static container metadata replay losslessly,
/// while mutated or newly synthesized IR constructs materialize cleanly via the
/// canonical lowerer.
#[derive(Clone, Debug)]
pub struct LiftedAbc {
    /// Canonical lifted SSA IR module (`100%` identical to [`crate::lift_file_with_options`]).
    pub module: Module,
    /// Method-relative `[start_pc, end_pc)` byte-offset provenance side table
    /// when [`crate::LiftOptions::capture_bytecode_spans`] is `true` (`None` otherwise).
    pub bytecode_spans: Option<erek_ir::BytecodeProvenance>,
    /// Forensic method-repair diagnostics ordered deterministically by
    /// ascending [`FuncId`] (empty when [`crate::LiftOptions::forensic`] is `false`).
    pub diagnostics: Vec<crate::lift::LiftDiagnostic>,
    pub(crate) fidelity: AbcFidelity,
}

/// Immutable flat MUTF-8 wire-string arena snapshotting `file.strings` at
/// [`crate::lift_lossless`] time (`#148`).
///
/// Decouples every [`WireText`] reference from [`erek_ir::Module::sym`] so
/// replacing or compacting `LiftedAbc::module.sym` can never cause a reused
/// numeric [`Sym`] ID to falsely match or replay mutated strings, while adding
/// zero entries to `Module::sym` and zero per-string `Box<[u8]>` allocations.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct WireStringArena {
    wire_len: usize,
    offsets: Vec<usize>,
    bytes: Vec<u8>,
}

impl WireStringArena {
    pub(crate) fn from_pool(pool: &StringPool) -> Self {
        let len = pool.len();
        let mut offsets = Vec::with_capacity(len.saturating_add(1));
        offsets.push(0);
        let mut bytes = Vec::new();
        for i in 0..len {
            if let Ok(raw_id) = u32::try_from(i)
                && let Some(cow) = pool.to_mutf8_bytes(StringId::new(raw_id))
            {
                bytes.extend_from_slice(cow.as_ref());
            }
            offsets.push(bytes.len());
        }
        Self {
            wire_len: len,
            offsets,
            bytes,
        }
    }

    #[inline]
    pub(crate) fn handle_for_sid(&self, sid: StringId) -> Option<WireText> {
        let idx = sid.index();
        if idx >= self.wire_len {
            return None;
        }
        let next = idx.checked_add(1)?;
        let id = u32::try_from(idx).ok()?;
        (next < self.offsets.len()).then_some(WireText(id))
    }

    pub(crate) fn intern_fallback_bytes(&mut self, raw: &[u8]) -> Option<WireText> {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        let idx = self.offsets.len().checked_sub(1)?;
        let id = u32::try_from(idx).ok()?;
        self.bytes.extend_from_slice(raw);
        self.offsets.push(self.bytes.len());
        Some(WireText(id))
    }
}

/// Compact `u32` handle into [`AbcFidelity::wire_strings`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WireText(u32);

impl WireText {
    #[inline]
    pub(crate) fn as_mutf8_bytes(self, arena: &WireStringArena) -> Option<&[u8]> {
        let idx = self.0 as usize;
        let start = *arena.offsets.get(idx)?;
        let end = *arena.offsets.get(idx.checked_add(1)?)?;
        arena.bytes.get(start..end)
    }

    #[inline]
    pub(crate) fn matches_sym(
        self,
        arena: &WireStringArena,
        sym_table: &SymbolTable,
        sym: Sym,
    ) -> bool {
        let Some(lhs) = self.as_mutf8_bytes(arena) else {
            return false;
        };
        let Some(rhs) = sym_table.to_mutf8_bytes(sym) else {
            return false;
        };
        lhs == rhs.as_ref()
    }

    #[inline]
    pub(crate) fn intern_into(
        self,
        arena: &WireStringArena,
        pool: &mut StringPool,
    ) -> Option<StringId> {
        let raw = self.as_mutf8_bytes(arena)?;
        pool.try_intern_mutf8(raw).ok()
    }
}

/// Exact wire method-reference tag in a literal array.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FidelityMethodTag {
    Method,
    GeneratorMethod,
    AsyncGeneratorMethod,
    AsyncMethod,
    Getter,
    Setter,
}

impl FidelityMethodTag {
    #[inline]
    const fn expected_ir_kind(self) -> LitMethodKind {
        match self {
            Self::Method | Self::AsyncMethod => LitMethodKind::Method,
            Self::GeneratorMethod => LitMethodKind::GeneratorMethod,
            Self::AsyncGeneratorMethod => LitMethodKind::AsyncGeneratorMethod,
            Self::Getter => LitMethodKind::Getter,
            Self::Setter => LitMethodKind::Setter,
        }
    }

    #[inline]
    const fn to_literal_value(self, midx: MethodIdx) -> LiteralValue {
        match self {
            Self::Method => LiteralValue::Method(midx),
            Self::GeneratorMethod => LiteralValue::GeneratorMethod(midx),
            Self::AsyncGeneratorMethod => LiteralValue::AsyncGeneratorMethod(midx),
            Self::AsyncMethod => LiteralValue::AsyncMethod(midx),
            Self::Getter => LiteralValue::Getter(midx),
            Self::Setter => LiteralValue::Setter(midx),
        }
    }
}

/// Bit-exact, non-recursive wire literal element (`NIT 3`: raw `u32`/`u64` float bits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FidelityLitElem {
    Bool(bool),
    Integer8(u8),
    Integer(u32),
    BigInt(i64),
    FloatBits(u32),
    DoubleBits(u64),
    String(WireText),
    EtsImplements {
        class: Option<ClassId>,
        text: WireText,
    },
    Method {
        func: Option<FuncId>,
        raw_idx: MethodIdx,
        kind: FidelityMethodTag,
    },
    Accessor(u8),
    MethodAffiliate(u16),
    BuiltinTypeIndex(u8),
    NullValue(u8),
    NestedArray(LiteralArrayIdx),
    NestedBufferIndex(LiteralArrayIdx),
    ArrayU1(Box<[bool]>),
    ArrayU8(Box<[u8]>),
    ArrayI8(Box<[i8]>),
    ArrayU16(Box<[u16]>),
    ArrayI16(Box<[i16]>),
    ArrayU32(Box<[u32]>),
    ArrayI32(Box<[i32]>),
    ArrayU64(Box<[u64]>),
    ArrayI64(Box<[i64]>),
    ArrayF32(Box<[u32]>),
    ArrayF64(Box<[u64]>),
    ArrayString(Box<[WireText]>),
}

impl FidelityLitElem {
    fn from_literal_value(
        wire_strings: &WireStringArena,
        v: &LiteralValue,
        method_count: usize,
        class_to_id: &HashMap<StringId, ClassId>,
        valid_wire_lits: Option<&[bool]>,
    ) -> Option<Self> {
        let wt = |sid: StringId| wire_strings.handle_for_sid(sid);
        let mk_method = |midx: MethodIdx, kind: FidelityMethodTag| Self::Method {
            func: (midx.index() < method_count).then_some(FuncId::new(midx.0)),
            raw_idx: midx,
            kind,
        };
        Some(match v {
            LiteralValue::Bool(b) => Self::Bool(*b),
            LiteralValue::Integer8(b) => Self::Integer8(*b),
            LiteralValue::Integer(n) => Self::Integer(*n),
            LiteralValue::BigInt(n) => Self::BigInt(*n),
            LiteralValue::Float(f) => Self::FloatBits(f.to_bits()),
            LiteralValue::Double(d) => Self::DoubleBits(d.to_bits()),
            LiteralValue::String(sid) => Self::String(wt(*sid)?),
            LiteralValue::EtsImplements(sid) => Self::EtsImplements {
                class: class_to_id.get(sid).copied(),
                text: wt(*sid)?,
            },
            LiteralValue::Method(midx) => mk_method(*midx, FidelityMethodTag::Method),
            LiteralValue::GeneratorMethod(midx) => {
                mk_method(*midx, FidelityMethodTag::GeneratorMethod)
            }
            LiteralValue::AsyncGeneratorMethod(midx) => {
                mk_method(*midx, FidelityMethodTag::AsyncGeneratorMethod)
            }
            LiteralValue::AsyncMethod(midx) => mk_method(*midx, FidelityMethodTag::AsyncMethod),
            LiteralValue::Getter(midx) => mk_method(*midx, FidelityMethodTag::Getter),
            LiteralValue::Setter(midx) => mk_method(*midx, FidelityMethodTag::Setter),
            LiteralValue::Accessor(b) => Self::Accessor(*b),
            LiteralValue::MethodAffiliate(n) => Self::MethodAffiliate(*n),
            LiteralValue::BuiltinTypeIndex(b) => Self::BuiltinTypeIndex(*b),
            LiteralValue::NullValue(b) => Self::NullValue(*b),
            LiteralValue::LiteralArray(idx) => {
                if let Some(valid) = valid_wire_lits
                    && !valid.get(idx.index()).copied().unwrap_or(false)
                {
                    return None;
                }
                Self::NestedArray(*idx)
            }
            LiteralValue::LiteralBufferIndex(idx) => {
                if let Some(valid) = valid_wire_lits
                    && !valid.get(idx.index()).copied().unwrap_or(false)
                {
                    return None;
                }
                Self::NestedBufferIndex(*idx)
            }
            LiteralValue::ArrayU1(xs) => Self::ArrayU1(xs.clone().into_boxed_slice()),
            LiteralValue::ArrayU8(xs) => Self::ArrayU8(xs.clone().into_boxed_slice()),
            LiteralValue::ArrayI8(xs) => Self::ArrayI8(xs.clone().into_boxed_slice()),
            LiteralValue::ArrayU16(xs) => Self::ArrayU16(xs.clone().into_boxed_slice()),
            LiteralValue::ArrayI16(xs) => Self::ArrayI16(xs.clone().into_boxed_slice()),
            LiteralValue::ArrayU32(xs) => Self::ArrayU32(xs.clone().into_boxed_slice()),
            LiteralValue::ArrayI32(xs) => Self::ArrayI32(xs.clone().into_boxed_slice()),
            LiteralValue::ArrayU64(xs) => Self::ArrayU64(xs.clone().into_boxed_slice()),
            LiteralValue::ArrayI64(xs) => Self::ArrayI64(xs.clone().into_boxed_slice()),
            LiteralValue::ArrayF32(xs) => Self::ArrayF32(
                xs.iter()
                    .map(|f| f.to_bits())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
            LiteralValue::ArrayF64(xs) => Self::ArrayF64(
                xs.iter()
                    .map(|f| f.to_bits())
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ),
            LiteralValue::ArrayString(sids) => {
                let mut texts = Vec::with_capacity(sids.len());
                for &sid in sids {
                    texts.push(wt(sid)?);
                }
                Self::ArrayString(texts.into_boxed_slice())
            }
        })
    }

    #[inline]
    const fn is_typed_array(&self) -> bool {
        matches!(
            self,
            Self::ArrayU1(_)
                | Self::ArrayU8(_)
                | Self::ArrayI8(_)
                | Self::ArrayU16(_)
                | Self::ArrayI16(_)
                | Self::ArrayU32(_)
                | Self::ArrayI32(_)
                | Self::ArrayU64(_)
                | Self::ArrayI64(_)
                | Self::ArrayF32(_)
                | Self::ArrayF64(_)
                | Self::ArrayString(_)
        )
    }
}

/// Wire literal-array template for one slot in `file.literal_arrays`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FidelityLiteralArray {
    pub(crate) source_offset: Option<u32>,
    /// `None` only if an unreferenced malformed literal array carried a dangling `StringId`.
    pub(crate) elems: Option<Vec<FidelityLitElem>>,
}

/// Literal-array-carrying IR opcode discriminant (`B1`, `NIT 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum LitOpKind {
    AllocArray,
    AllocObject,
    DefineClass,
    DefineSendableClass,
    NewLexEnvWithName,
    CreatePrivateNames,
}

/// Extract `(LitOpKind, ConstId)` from any literal-array-carrying IR [`erek_ir::Op`].
#[inline]
pub(crate) fn extract_lit_op_const(op: &erek_ir::Op) -> Option<(LitOpKind, ConstId)> {
    match op {
        erek_ir::Op::AllocArray { shape: Some(cid) } => Some((LitOpKind::AllocArray, *cid)),
        erek_ir::Op::AllocObject { shape } => Some((LitOpKind::AllocObject, *shape)),
        erek_ir::Op::DefineClass(d) => Some((LitOpKind::DefineClass, d.members)),
        erek_ir::Op::DefineSendableClass(d) => Some((LitOpKind::DefineSendableClass, d.members)),
        erek_ir::Op::NewLexEnvWithName { scope_names, .. } => {
            Some((LitOpKind::NewLexEnvWithName, *scope_names))
        }
        erek_ir::Op::CreatePrivateNames { names, .. } => {
            Some((LitOpKind::CreatePrivateNames, *names))
        }
        _ => None,
    }
}

/// Pre-merge occurrence recorded at instruction emission time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RawLitOccurrence {
    pub(crate) func: FuncId,
    pub(crate) inst: InstId,
    pub(crate) op_kind: LitOpKind,
    pub(crate) orig_idx: LiteralArrayIdx,
}

/// Post-lift occurrence binding `(FuncId, InstId)` to its original
/// `LiteralArrayIdx` and lifted `ConstId` (`B1`, `NIT 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InstLitOccurrence {
    pub(crate) func: FuncId,
    pub(crate) inst: InstId,
    pub(crate) op_kind: LitOpKind,
    pub(crate) orig_idx: LiteralArrayIdx,
    pub(crate) lifted_const: ConstId,
}

/// Pre-validated, `Sync` occurrence lookup table shared across parallel `isel` workers.
#[derive(Clone, Debug, Default)]
pub(crate) struct ValidOccurrences {
    entries: Vec<InstLitOccurrence>,
}

impl ValidOccurrences {
    #[inline]
    pub(crate) fn lookup(
        &self,
        func: FuncId,
        inst: InstId,
        op_kind: LitOpKind,
        current_cid: ConstId,
    ) -> Option<LiteralArrayIdx> {
        let pos = self
            .entries
            .binary_search_by_key(&(func.raw(), inst.raw()), |occ| {
                (occ.func.raw(), occ.inst.raw())
            })
            .ok()?;
        let occ = &self.entries[pos];
        (occ.op_kind == op_kind && occ.lifted_const == current_cid).then_some(occ.orig_idx)
    }
}

// ---------------------------------------------------------------------------
// Flat non-recursive wire annotation arena (`B2`, zero recursion)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FidelityAnnNodeId(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FidelityAnnValId(u32);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FidelityAnnNode {
    pub(crate) class: Option<ClassId>,
    pub(crate) class_desc: WireText,
    pub(crate) elems: Vec<(WireText, FidelityAnnValId)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FidelityAnnValue {
    Bool(bool),
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32Bits(u32),
    F64Bits(u64),
    String(WireText),
    StringNullptr,
    Void,
    Record {
        class: Option<ClassId>,
        desc: WireText,
    },
    Method {
        name: WireText,
        func: Option<FuncId>,
        offset: u32,
    },
    Enum {
        name: WireText,
        field: Option<(ClassId, FieldId)>,
        offset: u32,
    },
    MethodHandle {
        handle_type: MethodHandleType,
        entity: Option<WireText>,
        target_func: Option<FuncId>,
        target_field: Option<(ClassId, FieldId)>,
        entity_offset: u32,
    },
    Annotation(FidelityAnnNodeId),
    LiteralArray(Vec<FidelityLitElem>),
    Array {
        tag: u8,
        items: Box<[FidelityAnnValId]>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FidelityAnnBucket {
    CompileTime,
    Runtime,
    CompileTimeType,
    RuntimeType,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FidelityLiftedAnn {
    pub(crate) lifted_ir_idx: usize,
    pub(crate) bucket: FidelityAnnBucket,
    pub(crate) node_id: FidelityAnnNodeId,
    pub(crate) lifted_ir: IrAnnotation,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct FidelityBuckets {
    pub(crate) compile_time: Vec<FidelityAnnNodeId>,
    pub(crate) runtime: Vec<FidelityAnnNodeId>,
    pub(crate) compile_time_type: Vec<FidelityAnnNodeId>,
    pub(crate) runtime_type: Vec<FidelityAnnNodeId>,
}

impl FidelityBuckets {
    pub(crate) fn is_empty(&self) -> bool {
        self.compile_time.is_empty()
            && self.runtime.is_empty()
            && self.compile_time_type.is_empty()
            && self.runtime_type.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FidelityEntityAnnotations {
    pub(crate) buckets: FidelityBuckets,
    pub(crate) entries: Vec<FidelityLiftedAnn>,
    pub(crate) lifted_ir_snapshot: Vec<IrAnnotation>,
    pub(crate) capture_complete: bool,
    pub(crate) has_entity_fallback: bool,
}

impl Default for FidelityEntityAnnotations {
    fn default() -> Self {
        Self {
            buckets: FidelityBuckets::default(),
            entries: Vec::new(),
            lifted_ir_snapshot: Vec::new(),
            capture_complete: true,
            has_entity_fallback: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FidelityParamAnnotations {
    pub(crate) compile_time: Vec<Vec<FidelityAnnNodeId>>,
    pub(crate) runtime: Vec<Vec<FidelityAnnNodeId>>,
    pub(crate) lifted_param_len: usize,
    pub(crate) capture_complete: bool,
    pub(crate) has_entity_fallback: bool,
}

impl Default for FidelityParamAnnotations {
    fn default() -> Self {
        Self {
            compile_time: Vec::new(),
            runtime: Vec::new(),
            lifted_param_len: 0,
            capture_complete: true,
            has_entity_fallback: false,
        }
    }
}

impl FidelityParamAnnotations {
    pub(crate) fn is_empty(&self) -> bool {
        self.compile_time.is_empty() && self.runtime.is_empty()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct FidelityAnnArena {
    nodes: Vec<FidelityAnnNode>,
    values: Vec<FidelityAnnValue>,
}

enum CaptureTask<'a> {
    EnterAnn(&'a FileAnnotation),
    FinishAnn {
        class: Option<ClassId>,
        class_desc: WireText,
        elem_names: Vec<WireText>,
    },
    EnterVal(&'a AnnotationValue),
    FinishArr {
        tag: u8,
        count: usize,
    },
}

enum ReplayTask<'a> {
    EnterNode(FidelityAnnNodeId),
    FinishNode {
        err_cls: ClassId,
        class_descriptor: StringId,
        elem_names: Vec<StringId>,
    },
    EnterVal {
        err_cls: ClassId,
        fval: &'a FidelityAnnValue,
    },
    FinishArr {
        err_cls: ClassId,
        tag: u8,
        count: usize,
    },
}

struct CapturedBucket {
    nodes: Vec<FidelityAnnNodeId>,
    capture_complete: bool,
    has_entity_fallback: bool,
}

impl FidelityAnnArena {
    #[inline]
    pub(crate) fn node(&self, id: FidelityAnnNodeId) -> Option<&FidelityAnnNode> {
        self.nodes.get(id.0 as usize)
    }

    #[inline]
    pub(crate) fn val(&self, id: FidelityAnnValId) -> Option<&FidelityAnnValue> {
        self.values.get(id.0 as usize)
    }

    fn alloc_node(&mut self, node: FidelityAnnNode) -> Option<FidelityAnnNodeId> {
        let id = FidelityAnnNodeId(u32::try_from(self.nodes.len()).ok()?);
        self.nodes.push(node);
        Some(id)
    }

    fn alloc_val(&mut self, val: FidelityAnnValue) -> Option<FidelityAnnValId> {
        let id = FidelityAnnValId(u32::try_from(self.values.len()).ok()?);
        self.values.push(val);
        Some(id)
    }

    /// Iteratively capture one [`FileAnnotation`] into the flat arena (`O(1)` native stack),
    /// returning `(node_id, used_method_handle_entity_fallback)`.
    fn capture_single_annotation(
        &mut self,
        root: &FileAnnotation,
        method_count: usize,
        wire_strings: &WireStringArena,
        class_to_id: &HashMap<StringId, ClassId>,
        field_ids: &[(ClassId, FieldId)],
        valid_wire_lits: &[bool],
    ) -> Option<(FidelityAnnNodeId, bool)> {
        let wt = |sid: StringId| wire_strings.handle_for_sid(sid);
        let mut tasks: Vec<CaptureTask<'_>> = vec![CaptureTask::EnterAnn(root)];
        let mut built_nodes: Vec<FidelityAnnNodeId> = Vec::new();
        let mut built_vals: Vec<FidelityAnnValId> = Vec::new();
        let mut used_fallback = false;

        while let Some(task) = tasks.pop() {
            match task {
                CaptureTask::EnterAnn(ann) => {
                    let class_desc = wt(ann.class_descriptor)?;
                    let class = class_to_id.get(&ann.class_descriptor).copied();
                    let mut elem_names = Vec::with_capacity(ann.elements.len());
                    let mut elem_vals = Vec::with_capacity(ann.elements.len());
                    for el in &ann.elements {
                        let ename = wt(el.name)?;
                        elem_names.push(ename);
                        elem_vals.push(&el.value);
                    }
                    tasks.push(CaptureTask::FinishAnn {
                        class,
                        class_desc,
                        elem_names,
                    });
                    for v in elem_vals.into_iter().rev() {
                        tasks.push(CaptureTask::EnterVal(v));
                    }
                }
                CaptureTask::FinishAnn {
                    class,
                    class_desc,
                    elem_names,
                } => {
                    let count = elem_names.len();
                    let split_at = built_vals.len().checked_sub(count)?;
                    let val_ids = built_vals.split_off(split_at);
                    let elems = elem_names.into_iter().zip(val_ids).collect();
                    let nid = self.alloc_node(FidelityAnnNode {
                        class,
                        class_desc,
                        elems,
                    })?;
                    built_nodes.push(nid);
                }
                CaptureTask::EnterVal(val) => match val {
                    AnnotationValue::Bool(b) => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::Bool(*b))?);
                    }
                    AnnotationValue::I8(x) => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::I8(*x))?);
                    }
                    AnnotationValue::U8(x) => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::U8(*x))?);
                    }
                    AnnotationValue::I16(x) => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::I16(*x))?);
                    }
                    AnnotationValue::U16(x) => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::U16(*x))?);
                    }
                    AnnotationValue::I32(x) => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::I32(*x))?);
                    }
                    AnnotationValue::U32(x) => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::U32(*x))?);
                    }
                    AnnotationValue::I64(x) => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::I64(*x))?);
                    }
                    AnnotationValue::U64(x) => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::U64(*x))?);
                    }
                    AnnotationValue::F32(x) => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::F32Bits(x.to_bits()))?);
                    }
                    AnnotationValue::F64(x) => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::F64Bits(x.to_bits()))?);
                    }
                    AnnotationValue::String(sid) => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::String(wt(*sid)?))?);
                    }
                    AnnotationValue::StringNullptr => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::StringNullptr)?);
                    }
                    AnnotationValue::Void => {
                        built_vals.push(self.alloc_val(FidelityAnnValue::Void)?);
                    }
                    AnnotationValue::Record(sid) => {
                        let desc = wt(*sid)?;
                        let class = class_to_id.get(sid).copied();
                        built_vals.push(self.alloc_val(FidelityAnnValue::Record { class, desc })?);
                    }
                    AnnotationValue::Method {
                        name,
                        method,
                        offset,
                    } => {
                        let name_wt = wt(*name)?;
                        let func = method
                            .filter(|m| m.index() < method_count)
                            .map(|m| FuncId::new(m.0));
                        built_vals.push(self.alloc_val(FidelityAnnValue::Method {
                            name: name_wt,
                            func,
                            offset: *offset,
                        })?);
                    }
                    AnnotationValue::Enum {
                        name,
                        field,
                        offset,
                    } => {
                        let name_wt = wt(*name)?;
                        let resolved_field =
                            field.and_then(|fidx| field_ids.get(fidx.index()).copied());
                        built_vals.push(self.alloc_val(FidelityAnnValue::Enum {
                            name: name_wt,
                            field: resolved_field,
                            offset: *offset,
                        })?);
                    }
                    AnnotationValue::MethodHandle(rmh) => {
                        let entity = wt(rmh.entity);
                        let target_func = rmh
                            .target_method
                            .filter(|m| m.index() < method_count)
                            .map(|m| FuncId::new(m.0));
                        let target_field = rmh
                            .target_field
                            .and_then(|fidx| field_ids.get(fidx.index()).copied());
                        if entity.is_none() && target_func.is_none() && target_field.is_none() {
                            return None;
                        }
                        if entity.is_none() {
                            used_fallback = true;
                        }
                        built_vals.push(self.alloc_val(FidelityAnnValue::MethodHandle {
                            handle_type: rmh.handle_type,
                            entity,
                            target_func,
                            target_field,
                            entity_offset: rmh.entity_offset,
                        })?);
                    }
                    AnnotationValue::LiteralArray(vals) => {
                        let mut elems = Vec::with_capacity(vals.len());
                        for lv in vals {
                            elems.push(FidelityLitElem::from_literal_value(
                                wire_strings,
                                lv,
                                method_count,
                                class_to_id,
                                Some(valid_wire_lits),
                            )?);
                        }
                        built_vals.push(self.alloc_val(FidelityAnnValue::LiteralArray(elems))?);
                    }
                    AnnotationValue::Annotation(nested) => {
                        tasks.push(CaptureTask::FinishArr {
                            tag: 0,
                            count: usize::MAX,
                        });
                        tasks.push(CaptureTask::EnterAnn(nested));
                    }
                    AnnotationValue::Array { tag, values } => {
                        tasks.push(CaptureTask::FinishArr {
                            tag: *tag,
                            count: values.len(),
                        });
                        for item in values.iter().rev() {
                            tasks.push(CaptureTask::EnterVal(item));
                        }
                    }
                },
                CaptureTask::FinishArr { tag, count } => {
                    if count == usize::MAX {
                        let nid = built_nodes.pop()?;
                        built_vals.push(self.alloc_val(FidelityAnnValue::Annotation(nid))?);
                    } else {
                        let split_at = built_vals.len().checked_sub(count)?;
                        let items = built_vals.split_off(split_at).into_boxed_slice();
                        built_vals.push(self.alloc_val(FidelityAnnValue::Array { tag, items })?);
                    }
                }
            }
        }
        built_nodes.pop().map(|nid| (nid, used_fallback))
    }

    fn capture_bucket(
        &mut self,
        list: &[FileAnnotation],
        method_count: usize,
        wire_strings: &WireStringArena,
        class_to_id: &HashMap<StringId, ClassId>,
        field_ids: &[(ClassId, FieldId)],
        valid_wire_lits: &[bool],
    ) -> CapturedBucket {
        let mut nodes = Vec::with_capacity(list.len());
        let mut capture_complete = true;
        let mut has_entity_fallback = false;
        for ann in list {
            if let Some((nid, used_fb)) = self.capture_single_annotation(
                ann,
                method_count,
                wire_strings,
                class_to_id,
                field_ids,
                valid_wire_lits,
            ) {
                nodes.push(nid);
                has_entity_fallback |= used_fb;
            } else {
                capture_complete = false;
            }
        }
        CapturedBucket {
            nodes,
            capture_complete,
            has_entity_fallback,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "captures 4-bucket entity annotations against pre-indexed class, field, string, and literal-validity tables"
    )]
    pub(crate) fn capture_entity_annotations(
        &mut self,
        anns: &Annotations,
        lifted_ir_snapshot: Vec<IrAnnotation>,
        method_count: usize,
        wire_strings: &WireStringArena,
        class_to_id: &HashMap<StringId, ClassId>,
        field_ids: &[(ClassId, FieldId)],
        valid_wire_lits: &[bool],
    ) -> FidelityEntityAnnotations {
        let mut buckets = FidelityBuckets::default();
        let mut entries = Vec::with_capacity(lifted_ir_snapshot.len());
        let mut ir_cursor = 0usize;
        let mut capture_complete = true;
        let mut has_entity_fallback = false;

        for (bucket, list) in [
            (FidelityAnnBucket::CompileTime, &anns.compile_time),
            (FidelityAnnBucket::Runtime, &anns.runtime),
            (FidelityAnnBucket::CompileTimeType, &anns.compile_time_type),
            (FidelityAnnBucket::RuntimeType, &anns.runtime_type),
        ] {
            let bucket_out = match bucket {
                FidelityAnnBucket::CompileTime => &mut buckets.compile_time,
                FidelityAnnBucket::Runtime => &mut buckets.runtime,
                FidelityAnnBucket::CompileTimeType => &mut buckets.compile_time_type,
                FidelityAnnBucket::RuntimeType => &mut buckets.runtime_type,
            };
            bucket_out.reserve(list.len());
            for ann in list {
                let lifted_ir = if class_to_id.contains_key(&ann.class_descriptor) {
                    let idx = ir_cursor;
                    let item = lifted_ir_snapshot.get(idx).cloned();
                    ir_cursor += 1;
                    item.map(|ir_ann| (idx, ir_ann))
                } else {
                    None
                };
                if let Some((nid, used_fb)) = self.capture_single_annotation(
                    ann,
                    method_count,
                    wire_strings,
                    class_to_id,
                    field_ids,
                    valid_wire_lits,
                ) {
                    has_entity_fallback |= used_fb;
                    bucket_out.push(nid);
                    if let Some((lifted_ir_idx, ir_ann)) = lifted_ir {
                        entries.push(FidelityLiftedAnn {
                            lifted_ir_idx,
                            bucket,
                            node_id: nid,
                            lifted_ir: ir_ann,
                        });
                    }
                } else {
                    capture_complete = false;
                }
            }
        }

        FidelityEntityAnnotations {
            buckets,
            entries,
            lifted_ir_snapshot,
            capture_complete,
            has_entity_fallback,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "captures 2-bucket parameter annotations against pre-indexed class, field, string, and literal-validity tables"
    )]
    pub(crate) fn capture_param_annotations(
        &mut self,
        pa: &ParamAnnotations,
        lifted_param_len: usize,
        method_count: usize,
        wire_strings: &WireStringArena,
        class_to_id: &HashMap<StringId, ClassId>,
        field_ids: &[(ClassId, FieldId)],
        valid_wire_lits: &[bool],
    ) -> FidelityParamAnnotations {
        let mut capture_complete = true;
        let mut has_entity_fallback = false;
        let mut compile_time = Vec::with_capacity(pa.compile_time.len());
        for slot_anns in &pa.compile_time {
            let captured = self.capture_bucket(
                slot_anns,
                method_count,
                wire_strings,
                class_to_id,
                field_ids,
                valid_wire_lits,
            );
            capture_complete &= captured.capture_complete;
            has_entity_fallback |= captured.has_entity_fallback;
            compile_time.push(captured.nodes);
        }
        let mut runtime = Vec::with_capacity(pa.runtime.len());
        for slot_anns in &pa.runtime {
            let captured = self.capture_bucket(
                slot_anns,
                method_count,
                wire_strings,
                class_to_id,
                field_ids,
                valid_wire_lits,
            );
            capture_complete &= captured.capture_complete;
            has_entity_fallback |= captured.has_entity_fallback;
            runtime.push(captured.nodes);
        }
        FidelityParamAnnotations {
            compile_time,
            runtime,
            lifted_param_len,
            capture_complete,
            has_entity_fallback,
        }
    }

    /// Iteratively replay one [`FidelityAnnNodeId`] back into an [`erek_abc::model::Annotation`]
    /// (`O(1)` native stack), returning [`LowerError::InvalidAnnotationValue`] if any referenced
    /// entity handle was invalidated out-of-bounds.
    #[expect(
        clippy::too_many_arguments,
        reason = "remaps classes, methods, fields, strings, and nested literal arrays directly"
    )]
    pub(crate) fn replay_single_node(
        &self,
        module: &Module,
        root_id: FidelityAnnNodeId,
        wire_strings: &WireStringArena,
        strings: &mut StringPool,
        class_desc_sids: &[StringId],
        func_to_method_idx: &[MethodIdx],
        field_to_field_idx: &[Vec<FieldIdx>],
        resolve_orig_lit: &mut dyn FnMut(
            &mut StringPool,
            LiteralArrayIdx,
        ) -> Option<LiteralArrayIdx>,
    ) -> Result<FileAnnotation, LowerError> {
        let mk_err = |cls: ClassId, msg: String| LowerError::InvalidAnnotationValue {
            class: cls,
            element: None,
            reason: msg,
        };
        let mut tasks: Vec<ReplayTask<'_>> = vec![ReplayTask::EnterNode(root_id)];
        let mut built_nodes: Vec<FileAnnotation> = Vec::new();
        let mut built_vals: Vec<AnnotationValue> = Vec::new();

        while let Some(task) = tasks.pop() {
            match task {
                ReplayTask::EnterNode(nid) => {
                    let node = self.nodes.get(nid.0 as usize).ok_or_else(|| {
                        mk_err(
                            ClassId::new(u32::MAX),
                            format!("fidelity annotation node {} out of bounds", nid.0),
                        )
                    })?;
                    let err_cls = node.class.unwrap_or_else(|| ClassId::new(u32::MAX));
                    let class_descriptor = match node.class {
                        Some(cid) => *class_desc_sids.get(cid.index()).ok_or_else(|| {
                            mk_err(cid, format!("annotation ClassId {cid:?} is out of bounds"))
                        })?,
                        None => node
                            .class_desc
                            .intern_into(wire_strings, strings)
                            .ok_or_else(|| {
                                mk_err(
                                    err_cls,
                                    "annotation class descriptor wire string could not be interned"
                                        .to_string(),
                                )
                            })?,
                    };
                    let mut elem_names = Vec::with_capacity(node.elems.len());
                    let mut elem_vals = Vec::with_capacity(node.elems.len());
                    for (ename, vid) in &node.elems {
                        let name_sid =
                            ename.intern_into(wire_strings, strings).ok_or_else(|| {
                                mk_err(
                                    err_cls,
                                    "annotation element name wire string could not be interned"
                                        .to_string(),
                                )
                            })?;
                        let fval = self.values.get(vid.0 as usize).ok_or_else(|| {
                            mk_err(
                                err_cls,
                                format!("fidelity annotation value {} out of bounds", vid.0),
                            )
                        })?;
                        elem_names.push(name_sid);
                        elem_vals.push(fval);
                    }
                    tasks.push(ReplayTask::FinishNode {
                        err_cls,
                        class_descriptor,
                        elem_names,
                    });
                    for fval in elem_vals.into_iter().rev() {
                        tasks.push(ReplayTask::EnterVal { err_cls, fval });
                    }
                }
                ReplayTask::FinishNode {
                    err_cls,
                    class_descriptor,
                    elem_names,
                } => {
                    let count = elem_names.len();
                    let split_at = built_vals.len().checked_sub(count).ok_or_else(|| {
                        mk_err(err_cls, "annotation value stack underflow".to_string())
                    })?;
                    let vals = built_vals.split_off(split_at);
                    let elements = elem_names
                        .into_iter()
                        .zip(vals)
                        .map(|(name, value)| AnnotationElem { name, value })
                        .collect();
                    built_nodes.push(FileAnnotation {
                        class_descriptor,
                        elements,
                    });
                }
                ReplayTask::EnterVal { err_cls, fval } => match fval {
                    FidelityAnnValue::Bool(b) => built_vals.push(AnnotationValue::Bool(*b)),
                    FidelityAnnValue::I8(x) => built_vals.push(AnnotationValue::I8(*x)),
                    FidelityAnnValue::U8(x) => built_vals.push(AnnotationValue::U8(*x)),
                    FidelityAnnValue::I16(x) => built_vals.push(AnnotationValue::I16(*x)),
                    FidelityAnnValue::U16(x) => built_vals.push(AnnotationValue::U16(*x)),
                    FidelityAnnValue::I32(x) => built_vals.push(AnnotationValue::I32(*x)),
                    FidelityAnnValue::U32(x) => built_vals.push(AnnotationValue::U32(*x)),
                    FidelityAnnValue::I64(x) => built_vals.push(AnnotationValue::I64(*x)),
                    FidelityAnnValue::U64(x) => built_vals.push(AnnotationValue::U64(*x)),
                    FidelityAnnValue::F32Bits(b) => {
                        built_vals.push(AnnotationValue::F32(f32::from_bits(*b)))
                    }
                    FidelityAnnValue::F64Bits(b) => {
                        built_vals.push(AnnotationValue::F64(f64::from_bits(*b)))
                    }
                    FidelityAnnValue::String(wt) => {
                        let sid = wt.intern_into(wire_strings, strings).ok_or_else(|| {
                            mk_err(
                                err_cls,
                                "annotation string payload could not be interned".to_string(),
                            )
                        })?;
                        built_vals.push(AnnotationValue::String(sid));
                    }
                    FidelityAnnValue::StringNullptr => {
                        built_vals.push(AnnotationValue::StringNullptr)
                    }
                    FidelityAnnValue::Void => built_vals.push(AnnotationValue::Void),
                    FidelityAnnValue::Record { class, desc } => {
                        let sid = match class {
                            Some(cid) => *class_desc_sids.get(cid.index()).ok_or_else(|| {
                                mk_err(
                                    err_cls,
                                    format!("annotation Record ClassId {cid:?} is out of bounds"),
                                )
                            })?,
                            None => desc.intern_into(wire_strings, strings).ok_or_else(|| {
                                mk_err(
                                    err_cls,
                                    "annotation Record descriptor could not be interned"
                                        .to_string(),
                                )
                            })?,
                        };
                        built_vals.push(AnnotationValue::Record(sid));
                    }
                    FidelityAnnValue::Method { name, func, offset } => {
                        let name_sid =
                            name.intern_into(wire_strings, strings).ok_or_else(|| {
                                mk_err(
                                    err_cls,
                                    "annotation Method name could not be interned".to_string(),
                                )
                            })?;
                        let method = match func {
                            Some(fid) => {
                                Some(*func_to_method_idx.get(fid.index()).ok_or_else(|| {
                                    mk_err(
                                        err_cls,
                                        format!(
                                            "annotation Method FuncId {fid:?} is out of bounds"
                                        ),
                                    )
                                })?)
                            }
                            None => None,
                        };
                        built_vals.push(AnnotationValue::Method {
                            name: name_sid,
                            method,
                            offset: *offset,
                        });
                    }
                    FidelityAnnValue::Enum {
                        name,
                        field,
                        offset,
                    } => {
                        let name_sid =
                            name.intern_into(wire_strings, strings).ok_or_else(|| {
                                mk_err(
                                    err_cls,
                                    "annotation Enum name could not be interned".to_string(),
                                )
                            })?;
                        let resolved_field = match field {
                            Some((cid, fid)) => Some(
                                field_to_field_idx
                                    .get(cid.index())
                                    .and_then(|fs| fs.get(fid.index()))
                                    .copied()
                                    .ok_or_else(|| {
                                        mk_err(
                                            err_cls,
                                            format!(
                                                "annotation Enum field ({cid:?}, {fid:?}) is out of bounds"
                                            ),
                                        )
                                    })?,
                            ),
                            None => None,
                        };
                        built_vals.push(AnnotationValue::Enum {
                            name: name_sid,
                            field: resolved_field,
                            offset: *offset,
                        });
                    }
                    FidelityAnnValue::MethodHandle {
                        handle_type,
                        entity,
                        target_func,
                        target_field,
                        entity_offset,
                    } => {
                        let target_method = match target_func {
                            Some(fid) => Some(
                                *func_to_method_idx.get(fid.index()).ok_or_else(|| {
                                    mk_err(
                                        err_cls,
                                        format!(
                                            "annotation MethodHandle FuncId {fid:?} is out of bounds"
                                        ),
                                    )
                                })?,
                            ),
                            None => None,
                        };
                        let resolved_field = match target_field {
                            Some((cid, fid)) => Some(
                                field_to_field_idx
                                    .get(cid.index())
                                    .and_then(|fs| fs.get(fid.index()))
                                    .copied()
                                    .ok_or_else(|| {
                                        mk_err(
                                            err_cls,
                                            format!(
                                                "annotation MethodHandle field ({cid:?}, {fid:?}) is out of bounds"
                                            ),
                                        )
                                    })?,
                            ),
                            None => None,
                        };
                        let ent_sid = entity
                            .and_then(|wt| wt.intern_into(wire_strings, strings))
                            .or_else(|| {
                                target_func
                                    .and_then(|fid| module.func(fid))
                                    .and_then(|fd| intern_sym(&module.sym, strings, fd.name))
                            })
                            .or_else(|| {
                                target_field
                                    .and_then(|(cid, fid)| {
                                        module
                                            .classes
                                            .get(cid.index())
                                            .and_then(|c| c.fields.get(fid.index()))
                                    })
                                    .and_then(|fd| intern_sym(&module.sym, strings, fd.name))
                            })
                            .ok_or_else(|| {
                                mk_err(
                                    err_cls,
                                    "annotation MethodHandle entity could not be interned"
                                        .to_string(),
                                )
                            })?;
                        built_vals.push(AnnotationValue::MethodHandle(ResolvedMethodHandle {
                            handle_type: *handle_type,
                            entity: ent_sid,
                            target_method,
                            target_field: resolved_field,
                            entity_offset: *entity_offset,
                        }));
                    }
                    FidelityAnnValue::LiteralArray(elems) => {
                        let mut lvals = Vec::with_capacity(elems.len());
                        for el in elems {
                            let lv = materialize_fidelity_lit_elem_direct(
                                el,
                                wire_strings,
                                strings,
                                class_desc_sids,
                                func_to_method_idx,
                                resolve_orig_lit,
                            )
                            .ok_or_else(|| {
                                mk_err(
                                    err_cls,
                                    "inline annotation LiteralArray element could not be materialized"
                                        .to_string(),
                                )
                            })?;
                            lvals.push(lv);
                        }
                        built_vals.push(AnnotationValue::LiteralArray(lvals));
                    }
                    FidelityAnnValue::Annotation(child_nid) => {
                        tasks.push(ReplayTask::FinishArr {
                            err_cls,
                            tag: 0,
                            count: usize::MAX,
                        });
                        tasks.push(ReplayTask::EnterNode(*child_nid));
                    }
                    FidelityAnnValue::Array { tag, items } => {
                        tasks.push(ReplayTask::FinishArr {
                            err_cls,
                            tag: *tag,
                            count: items.len(),
                        });
                        for &vid in items.iter().rev() {
                            let child_val = self.values.get(vid.0 as usize).ok_or_else(|| {
                                mk_err(
                                    err_cls,
                                    format!(
                                        "fidelity annotation array item {} out of bounds",
                                        vid.0
                                    ),
                                )
                            })?;
                            tasks.push(ReplayTask::EnterVal {
                                err_cls,
                                fval: child_val,
                            });
                        }
                    }
                },
                ReplayTask::FinishArr {
                    err_cls,
                    tag,
                    count,
                } => {
                    if count == usize::MAX {
                        let ann = built_nodes.pop().ok_or_else(|| {
                            mk_err(err_cls, "nested annotation stack underflow".to_string())
                        })?;
                        built_vals.push(AnnotationValue::Annotation(Box::new(ann)));
                    } else {
                        let split_at = built_vals.len().checked_sub(count).ok_or_else(|| {
                            mk_err(err_cls, "annotation array stack underflow".to_string())
                        })?;
                        let values = built_vals.split_off(split_at);
                        built_vals.push(AnnotationValue::Array { tag, values });
                    }
                }
            }
        }
        built_nodes.pop().ok_or_else(|| {
            mk_err(
                ClassId::new(u32::MAX),
                "empty annotation replay stack".to_string(),
            )
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "remaps classes, methods, fields, strings, and nested literal arrays directly"
    )]
    fn replay_bucket(
        &self,
        module: &Module,
        ids: &[FidelityAnnNodeId],
        wire_strings: &WireStringArena,
        strings: &mut StringPool,
        class_desc_sids: &[StringId],
        func_to_method_idx: &[MethodIdx],
        field_to_field_idx: &[Vec<FieldIdx>],
        resolve_orig_lit: &mut dyn FnMut(
            &mut StringPool,
            LiteralArrayIdx,
        ) -> Option<LiteralArrayIdx>,
    ) -> Result<Vec<FileAnnotation>, LowerError> {
        let mut out = Vec::with_capacity(ids.len());
        for &nid in ids {
            out.push(self.replay_single_node(
                module,
                nid,
                wire_strings,
                strings,
                class_desc_sids,
                func_to_method_idx,
                field_to_field_idx,
                resolve_orig_lit,
            )?);
        }
        Ok(out)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "remaps classes, methods, fields, strings, and nested literal arrays directly"
    )]
    pub(crate) fn replay_buckets(
        &self,
        module: &Module,
        buckets: &FidelityBuckets,
        wire_strings: &WireStringArena,
        strings: &mut StringPool,
        class_desc_sids: &[StringId],
        func_to_method_idx: &[MethodIdx],
        field_to_field_idx: &[Vec<FieldIdx>],
        resolve_orig_lit: &mut dyn FnMut(
            &mut StringPool,
            LiteralArrayIdx,
        ) -> Option<LiteralArrayIdx>,
    ) -> Result<Annotations, LowerError> {
        Ok(Annotations {
            compile_time: self.replay_bucket(
                module,
                &buckets.compile_time,
                wire_strings,
                strings,
                class_desc_sids,
                func_to_method_idx,
                field_to_field_idx,
                resolve_orig_lit,
            )?,
            runtime: self.replay_bucket(
                module,
                &buckets.runtime,
                wire_strings,
                strings,
                class_desc_sids,
                func_to_method_idx,
                field_to_field_idx,
                resolve_orig_lit,
            )?,
            compile_time_type: self.replay_bucket(
                module,
                &buckets.compile_time_type,
                wire_strings,
                strings,
                class_desc_sids,
                func_to_method_idx,
                field_to_field_idx,
                resolve_orig_lit,
            )?,
            runtime_type: self.replay_bucket(
                module,
                &buckets.runtime_type,
                wire_strings,
                strings,
                class_desc_sids,
                func_to_method_idx,
                field_to_field_idx,
                resolve_orig_lit,
            )?,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "remaps classes, methods, fields, strings, and nested literal arrays directly"
    )]
    pub(crate) fn replay_param_annotations(
        &self,
        module: &Module,
        pa: &FidelityParamAnnotations,
        wire_strings: &WireStringArena,
        strings: &mut StringPool,
        class_desc_sids: &[StringId],
        func_to_method_idx: &[MethodIdx],
        field_to_field_idx: &[Vec<FieldIdx>],
        resolve_orig_lit: &mut dyn FnMut(
            &mut StringPool,
            LiteralArrayIdx,
        ) -> Option<LiteralArrayIdx>,
    ) -> Result<ParamAnnotations, LowerError> {
        if !pa.capture_complete {
            return Err(LowerError::InvalidAnnotationValue {
                class: ClassId::new(u32::MAX),
                element: None,
                reason:
                    "wire parameter annotation failed lossless capture (dangling string or literal handle)"
                        .to_string(),
            });
        }
        let mut compile_time = Vec::with_capacity(pa.compile_time.len());
        for slot in &pa.compile_time {
            compile_time.push(self.replay_bucket(
                module,
                slot,
                wire_strings,
                strings,
                class_desc_sids,
                func_to_method_idx,
                field_to_field_idx,
                resolve_orig_lit,
            )?);
        }
        let mut runtime = Vec::with_capacity(pa.runtime.len());
        for slot in &pa.runtime {
            runtime.push(self.replay_bucket(
                module,
                slot,
                wire_strings,
                strings,
                class_desc_sids,
                func_to_method_idx,
                field_to_field_idx,
                resolve_orig_lit,
            )?);
        }
        Ok(ParamAnnotations {
            compile_time,
            runtime,
        })
    }
}

fn materialize_fidelity_lit_elem_direct(
    el: &FidelityLitElem,
    wire_strings: &WireStringArena,
    strings: &mut StringPool,
    class_desc_sids: &[StringId],
    func_to_method_idx: &[MethodIdx],
    resolve_orig_lit: &mut dyn FnMut(&mut StringPool, LiteralArrayIdx) -> Option<LiteralArrayIdx>,
) -> Option<LiteralValue> {
    Some(match el {
        FidelityLitElem::Bool(b) => LiteralValue::Bool(*b),
        FidelityLitElem::Integer8(b) => LiteralValue::Integer8(*b),
        FidelityLitElem::Integer(n) => LiteralValue::Integer(*n),
        FidelityLitElem::BigInt(n) => LiteralValue::BigInt(*n),
        FidelityLitElem::FloatBits(b) => LiteralValue::Float(f32::from_bits(*b)),
        FidelityLitElem::DoubleBits(b) => LiteralValue::Double(f64::from_bits(*b)),
        FidelityLitElem::String(wt) => LiteralValue::String(wt.intern_into(wire_strings, strings)?),
        FidelityLitElem::EtsImplements { class, text } => {
            let sid = match class {
                Some(cid) => *class_desc_sids.get(cid.index())?,
                None => text.intern_into(wire_strings, strings)?,
            };
            LiteralValue::EtsImplements(sid)
        }
        FidelityLitElem::Method { func, kind, .. } => {
            let fid = (*func)?;
            let midx = *func_to_method_idx.get(fid.index())?;
            kind.to_literal_value(midx)
        }
        FidelityLitElem::Accessor(b) => LiteralValue::Accessor(*b),
        FidelityLitElem::MethodAffiliate(n) => LiteralValue::MethodAffiliate(*n),
        FidelityLitElem::BuiltinTypeIndex(b) => LiteralValue::BuiltinTypeIndex(*b),
        FidelityLitElem::NullValue(b) => LiteralValue::NullValue(*b),
        FidelityLitElem::NestedArray(orig) => {
            LiteralValue::LiteralArray(resolve_orig_lit(strings, *orig)?)
        }
        FidelityLitElem::NestedBufferIndex(orig) => {
            LiteralValue::LiteralBufferIndex(resolve_orig_lit(strings, *orig)?)
        }
        FidelityLitElem::ArrayU1(xs) => LiteralValue::ArrayU1(xs.to_vec()),
        FidelityLitElem::ArrayU8(xs) => LiteralValue::ArrayU8(xs.to_vec()),
        FidelityLitElem::ArrayI8(xs) => LiteralValue::ArrayI8(xs.to_vec()),
        FidelityLitElem::ArrayU16(xs) => LiteralValue::ArrayU16(xs.to_vec()),
        FidelityLitElem::ArrayI16(xs) => LiteralValue::ArrayI16(xs.to_vec()),
        FidelityLitElem::ArrayU32(xs) => LiteralValue::ArrayU32(xs.to_vec()),
        FidelityLitElem::ArrayI32(xs) => LiteralValue::ArrayI32(xs.to_vec()),
        FidelityLitElem::ArrayU64(xs) => LiteralValue::ArrayU64(xs.to_vec()),
        FidelityLitElem::ArrayI64(xs) => LiteralValue::ArrayI64(xs.to_vec()),
        FidelityLitElem::ArrayF32(xs) => {
            LiteralValue::ArrayF32(xs.iter().map(|&b| f32::from_bits(b)).collect())
        }
        FidelityLitElem::ArrayF64(xs) => {
            LiteralValue::ArrayF64(xs.iter().map(|&b| f64::from_bits(b)).collect())
        }
        FidelityLitElem::ArrayString(texts) => {
            let mut sids = Vec::with_capacity(texts.len());
            for wt in texts.iter() {
                sids.push(wt.intern_into(wire_strings, strings)?);
            }
            LiteralValue::ArrayString(sids)
        }
    })
}

// ---------------------------------------------------------------------------
// Class, Field, Method & ModuleData wire templates (`B3`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FidelityType {
    Void,
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
    Tagged,
    Reference {
        class: Option<ClassId>,
        desc: WireText,
    },
}

impl FidelityType {
    fn from_file_type(
        wire_strings: &WireStringArena,
        ty: &Type,
        class_to_id: &HashMap<StringId, ClassId>,
    ) -> Option<Self> {
        Some(match ty {
            Type::Void => Self::Void,
            Type::Bool => Self::Bool,
            Type::I8 => Self::I8,
            Type::U8 => Self::U8,
            Type::I16 => Self::I16,
            Type::U16 => Self::U16,
            Type::I32 => Self::I32,
            Type::U32 => Self::U32,
            Type::I64 => Self::I64,
            Type::U64 => Self::U64,
            Type::F32 => Self::F32,
            Type::F64 => Self::F64,
            Type::Tagged => Self::Tagged,
            Type::Reference(sid) => Self::Reference {
                class: class_to_id.get(sid).copied(),
                desc: wire_strings.handle_for_sid(*sid)?,
            },
        })
    }

    pub(crate) fn to_file_type(
        &self,
        wire_strings: &WireStringArena,
        strings: &mut StringPool,
        class_desc_sids: &[StringId],
    ) -> Option<Type> {
        Some(match self {
            Self::Void => Type::Void,
            Self::Bool => Type::Bool,
            Self::I8 => Type::I8,
            Self::U8 => Type::U8,
            Self::I16 => Type::I16,
            Self::U16 => Type::U16,
            Self::I32 => Type::I32,
            Self::U32 => Type::U32,
            Self::I64 => Type::I64,
            Self::U64 => Type::U64,
            Self::F32 => Type::F32,
            Self::F64 => Type::F64,
            Self::Tagged => Type::Tagged,
            Self::Reference { class, desc } => {
                let sid = class
                    .and_then(|cid| class_desc_sids.get(cid.index()).copied())
                    .or_else(|| desc.intern_into(wire_strings, strings))?;
                Type::Reference(sid)
            }
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FidelityModuleRecord {
    RegularImport {
        local_name: WireText,
        import_name: WireText,
        module_request_idx: u32,
    },
    NamespaceImport {
        local_name: WireText,
        module_request_idx: u32,
    },
    LocalExport {
        local_name: WireText,
        export_name: WireText,
    },
    IndirectExport {
        export_name: WireText,
        import_name: WireText,
        module_request_idx: u32,
    },
    StarExport {
        module_request_idx: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FidelityModuleData {
    pub(crate) source_offset: u32,
    pub(crate) requests: Vec<WireText>,
    pub(crate) records: Vec<FidelityModuleRecord>,
}

impl FidelityModuleData {
    fn from_file(wire_strings: &WireStringArena, md: &ModuleData) -> Option<Self> {
        let wt = |sid: StringId| wire_strings.handle_for_sid(sid);
        let mut requests = Vec::with_capacity(md.requests.len());
        for &sid in &md.requests {
            requests.push(wt(sid)?);
        }
        let mut records = Vec::with_capacity(md.records.len());
        for rec in &md.records {
            records.push(match rec {
                FileModuleRecord::RegularImport {
                    local_name,
                    import_name,
                    module_request_idx,
                } => FidelityModuleRecord::RegularImport {
                    local_name: wt(*local_name)?,
                    import_name: wt(*import_name)?,
                    module_request_idx: *module_request_idx,
                },
                FileModuleRecord::NamespaceImport {
                    local_name,
                    module_request_idx,
                } => FidelityModuleRecord::NamespaceImport {
                    local_name: wt(*local_name)?,
                    module_request_idx: *module_request_idx,
                },
                FileModuleRecord::LocalExport {
                    local_name,
                    export_name,
                } => FidelityModuleRecord::LocalExport {
                    local_name: wt(*local_name)?,
                    export_name: wt(*export_name)?,
                },
                FileModuleRecord::IndirectExport {
                    export_name,
                    import_name,
                    module_request_idx,
                } => FidelityModuleRecord::IndirectExport {
                    export_name: wt(*export_name)?,
                    import_name: wt(*import_name)?,
                    module_request_idx: *module_request_idx,
                },
                FileModuleRecord::StarExport { module_request_idx } => {
                    FidelityModuleRecord::StarExport {
                        module_request_idx: *module_request_idx,
                    }
                }
            });
        }
        Some(Self {
            source_offset: md.source_offset,
            requests,
            records,
        })
    }

    pub(crate) fn to_file_module_data(
        &self,
        wire_strings: &WireStringArena,
        strings: &mut StringPool,
    ) -> Option<ModuleData> {
        let mut requests = Vec::with_capacity(self.requests.len());
        for wt in &self.requests {
            requests.push(wt.intern_into(wire_strings, strings)?);
        }
        let mut records = Vec::with_capacity(self.records.len());
        for rec in &self.records {
            records.push(match rec {
                FidelityModuleRecord::RegularImport {
                    local_name,
                    import_name,
                    module_request_idx,
                } => FileModuleRecord::RegularImport {
                    local_name: local_name.intern_into(wire_strings, strings)?,
                    import_name: import_name.intern_into(wire_strings, strings)?,
                    module_request_idx: *module_request_idx,
                },
                FidelityModuleRecord::NamespaceImport {
                    local_name,
                    module_request_idx,
                } => FileModuleRecord::NamespaceImport {
                    local_name: local_name.intern_into(wire_strings, strings)?,
                    module_request_idx: *module_request_idx,
                },
                FidelityModuleRecord::LocalExport {
                    local_name,
                    export_name,
                } => FileModuleRecord::LocalExport {
                    local_name: local_name.intern_into(wire_strings, strings)?,
                    export_name: export_name.intern_into(wire_strings, strings)?,
                },
                FidelityModuleRecord::IndirectExport {
                    export_name,
                    import_name,
                    module_request_idx,
                } => FileModuleRecord::IndirectExport {
                    export_name: export_name.intern_into(wire_strings, strings)?,
                    import_name: import_name.intern_into(wire_strings, strings)?,
                    module_request_idx: *module_request_idx,
                },
                FidelityModuleRecord::StarExport { module_request_idx } => {
                    FileModuleRecord::StarExport {
                        module_request_idx: *module_request_idx,
                    }
                }
            });
        }
        Some(ModuleData {
            source_offset: self.source_offset,
            requests,
            records,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FidelityModuleRequestPhase {
    pub(crate) source_offset: u32,
    pub(crate) flags: Vec<u8>,
}

impl FidelityModuleRequestPhase {
    pub(crate) fn to_file_phase(&self) -> ModuleRequestPhase {
        ModuleRequestPhase {
            source_offset: self.source_offset,
            flags: self.flags.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FidelityFieldValue {
    I32(i32),
    I64(i64),
    F32Bits(u32),
    F64Bits(u64),
    String(WireText),
    JsonFileContent {
        source_offset: u32,
        content: WireText,
    },
    LiteralArrayRef {
        orig_idx: LiteralArrayIdx,
        source_offset: Option<u32>,
    },
    ModuleData(FidelityModuleData),
    ModuleRequestPhase(FidelityModuleRequestPhase),
}

impl FidelityFieldValue {
    pub(crate) fn to_non_lit_file_value(
        &self,
        wire_strings: &WireStringArena,
        strings: &mut StringPool,
    ) -> Option<FieldValue> {
        Some(match self {
            Self::I32(v) => FieldValue::I32(*v),
            Self::I64(v) => FieldValue::I64(*v),
            Self::F32Bits(b) => FieldValue::F32(f32::from_bits(*b)),
            Self::F64Bits(b) => FieldValue::F64(f64::from_bits(*b)),
            Self::String(wt) => FieldValue::String(wt.intern_into(wire_strings, strings)?),
            Self::JsonFileContent {
                source_offset,
                content,
            } => FieldValue::JsonFileContent {
                source_offset: *source_offset,
                content: content.intern_into(wire_strings, strings)?,
            },
            Self::ModuleData(fmd) => {
                FieldValue::ModuleData(fmd.to_file_module_data(wire_strings, strings)?)
            }
            Self::ModuleRequestPhase(fph) => FieldValue::ModuleRequestPhase(fph.to_file_phase()),
            Self::LiteralArrayRef { .. } => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FidelityFieldRole {
    /// Ordinary scalar, string, JSON, array-ref, or uninitialized field.
    Normal,
    /// `--merge-abc` `scopeNames` (`Type::U32` `LiteralArrayRef`) field on a record class.
    ClassScopeNames {
        orig_idx: LiteralArrayIdx,
        source_offset: Option<u32>,
        lifted_const: Option<ConstId>,
    },
    /// Standalone `_ESScopeNamesRecord` per-source-file `Type::U32` `LiteralArrayRef` field.
    StandaloneScopeNames {
        orig_idx: LiteralArrayIdx,
        source_offset: Option<u32>,
    },
    /// `typeSummaryOffset` (or other non-scope `Type::U32` `LiteralArrayRef`) field.
    TypeSummaryOffset {
        orig_idx: LiteralArrayIdx,
        source_offset: Option<u32>,
    },
    /// `--merge-abc` `moduleRecordIdx` (`FieldValue::ModuleData`) field on a record class.
    ClassModuleData,
    /// `--merge-abc` `moduleRequestPhaseIdx` (`FieldValue::ModuleRequestPhase`) field on a record class.
    ClassModulePhase,
    /// Standalone `_ESModuleRecord` `FieldValue::ModuleData` field.
    StandaloneModuleData,
    /// Standalone `_ESModuleRecord` / `_ModuleRequestPhaseRecord` `FieldValue::ModuleRequestPhase` field.
    StandaloneModulePhase,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FidelityFieldTemplate {
    pub(crate) name: WireText,
    pub(crate) lifted_name: Sym,
    pub(crate) field_type: FidelityType,
    pub(crate) lifted_ty: Ty,
    pub(crate) access_flags: AccessFlags,
    pub(crate) lifted_modifiers: Modifiers,
    pub(crate) is_external: bool,
    pub(crate) wire_value: Option<FidelityFieldValue>,
    pub(crate) lifted_initial_value: Option<ConstId>,
    pub(crate) role: FidelityFieldRole,
    pub(crate) annotations: FidelityEntityAnnotations,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FidelityClassTemplate {
    pub(crate) descriptor: WireText,
    pub(crate) lifted_descriptor: Sym,
    pub(crate) name: WireText,
    pub(crate) lifted_name: Sym,
    pub(crate) access_flags: AccessFlags,
    pub(crate) lifted_modifiers: Modifiers,
    pub(crate) source_lang: FileSourceLang,
    pub(crate) lifted_source_lang: IrSourceLang,
    pub(crate) lifted_source_file: Option<Sym>,
    pub(crate) lifted_super_class: Option<ClassId>,
    pub(crate) lifted_interfaces: Vec<ClassId>,
    pub(crate) is_external: bool,
    pub(crate) lifted_scope_names: Option<ConstId>,
    pub(crate) lifted_es_module: Option<EsModule>,
    pub(crate) fields: Vec<FidelityFieldTemplate>,
    pub(crate) annotations: FidelityEntityAnnotations,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FidelityMethodTemplate {
    pub(crate) owner_class: ClassId,
    pub(crate) wire_owner_source_lang: FileSourceLang,
    pub(crate) lifted_owner_source_lang: IrSourceLang,
    pub(crate) name: WireText,
    pub(crate) lifted_name: Sym,
    pub(crate) access_flags: AccessFlags,
    pub(crate) lifted_modifiers: Modifiers,
    pub(crate) function_kind: FileFunctionKind,
    pub(crate) lifted_kind: IrFunctionKind,
    pub(crate) source_lang: FileSourceLang,
    pub(crate) is_external: bool,
    pub(crate) lifted_is_external: bool,
    pub(crate) had_body: bool,
    pub(crate) return_type: Option<FidelityType>,
    pub(crate) arg_types: Vec<FidelityType>,
    pub(crate) lifted_sig: Option<Signature>,
    pub(crate) annotations: FidelityEntityAnnotations,
    pub(crate) param_annotations: FidelityParamAnnotations,
}

impl FidelityMethodTemplate {
    #[inline]
    pub(crate) fn param_annotations_still_valid(&self, func_data: &erek_ir::FunctionData) -> bool {
        func_data.class_id == self.owner_class
            && func_data.sig.as_ref().map(|s| s.param_tys.as_slice())
                == self.lifted_sig.as_ref().map(|s| s.param_tys.as_slice())
            && func_data.params.len() == self.param_annotations.lifted_param_len
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FidelityClassRef {
    pub(crate) class: Option<ClassId>,
    pub(crate) fallback_desc: WireText,
}

// ---------------------------------------------------------------------------
// Deterministic Base-File Fingerprint (`B4`, zero RandomState, zero recursion)
// ---------------------------------------------------------------------------

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

struct FnvHasher(u64);

impl FnvHasher {
    #[inline]
    const fn new() -> Self {
        Self(FNV_OFFSET_BASIS)
    }

    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(FNV_PRIME);
        }
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    #[inline]
    fn write_u16(&mut self, v: u16) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    #[inline]
    fn write_opt_sid(&mut self, opt: Option<StringId>) {
        match opt {
            Some(sid) => {
                self.write_u8(1);
                self.write_usize(sid.index());
            }
            None => self.write_u8(0),
        }
    }

    #[inline]
    fn write_opt_u32(&mut self, opt: Option<u32>) {
        match opt {
            Some(v) => {
                self.write_u8(1);
                self.write_u32(v);
            }
            None => self.write_u8(0),
        }
    }

    #[inline]
    const fn finish(self) -> u64 {
        self.0
    }
}

fn hash_file_type(h: &mut FnvHasher, ty: &Type) {
    match ty {
        Type::Void => h.write_u8(0),
        Type::Bool => h.write_u8(1),
        Type::I8 => h.write_u8(2),
        Type::U8 => h.write_u8(3),
        Type::I16 => h.write_u8(4),
        Type::U16 => h.write_u8(5),
        Type::I32 => h.write_u8(6),
        Type::U32 => h.write_u8(7),
        Type::I64 => h.write_u8(8),
        Type::U64 => h.write_u8(9),
        Type::F32 => h.write_u8(10),
        Type::F64 => h.write_u8(11),
        Type::Tagged => h.write_u8(12),
        Type::Reference(sid) => {
            h.write_u8(13);
            h.write_usize(sid.index());
        }
    }
}

fn hash_literal_value(h: &mut FnvHasher, v: &LiteralValue) {
    match v {
        LiteralValue::Bool(b) => {
            h.write_u8(1);
            h.write_u8(u8::from(*b));
        }
        LiteralValue::Integer8(b) => {
            h.write_u8(2);
            h.write_u8(*b);
        }
        LiteralValue::Integer(n) => {
            h.write_u8(3);
            h.write_u32(*n);
        }
        LiteralValue::BigInt(n) => {
            h.write_u8(4);
            h.write_u64(*n as u64);
        }
        LiteralValue::Float(f) => {
            h.write_u8(5);
            h.write_u32(f.to_bits());
        }
        LiteralValue::Double(d) => {
            h.write_u8(6);
            h.write_u64(d.to_bits());
        }
        LiteralValue::String(sid) => {
            h.write_u8(7);
            h.write_usize(sid.index());
        }
        LiteralValue::EtsImplements(sid) => {
            h.write_u8(8);
            h.write_usize(sid.index());
        }
        LiteralValue::Method(m) => {
            h.write_u8(9);
            h.write_u32(m.0);
        }
        LiteralValue::GeneratorMethod(m) => {
            h.write_u8(10);
            h.write_u32(m.0);
        }
        LiteralValue::AsyncGeneratorMethod(m) => {
            h.write_u8(11);
            h.write_u32(m.0);
        }
        LiteralValue::AsyncMethod(m) => {
            h.write_u8(12);
            h.write_u32(m.0);
        }
        LiteralValue::Getter(m) => {
            h.write_u8(13);
            h.write_u32(m.0);
        }
        LiteralValue::Setter(m) => {
            h.write_u8(14);
            h.write_u32(m.0);
        }
        LiteralValue::Accessor(b) => {
            h.write_u8(15);
            h.write_u8(*b);
        }
        LiteralValue::MethodAffiliate(n) => {
            h.write_u8(16);
            h.write_u16(*n);
        }
        LiteralValue::BuiltinTypeIndex(b) => {
            h.write_u8(17);
            h.write_u8(*b);
        }
        LiteralValue::NullValue(b) => {
            h.write_u8(18);
            h.write_u8(*b);
        }
        LiteralValue::LiteralArray(idx) => {
            h.write_u8(19);
            h.write_u32(idx.0);
        }
        LiteralValue::LiteralBufferIndex(idx) => {
            h.write_u8(20);
            h.write_u32(idx.0);
        }
        LiteralValue::ArrayU1(xs) => {
            h.write_u8(21);
            h.write_usize(xs.len());
            for &x in xs {
                h.write_u8(u8::from(x));
            }
        }
        LiteralValue::ArrayU8(xs) => {
            h.write_u8(22);
            h.write_usize(xs.len());
            h.write_bytes(xs);
        }
        LiteralValue::ArrayI8(xs) => {
            h.write_u8(23);
            h.write_usize(xs.len());
            for &x in xs {
                h.write_u8(x as u8);
            }
        }
        LiteralValue::ArrayU16(xs) => {
            h.write_u8(24);
            h.write_usize(xs.len());
            for &x in xs {
                h.write_u16(x);
            }
        }
        LiteralValue::ArrayI16(xs) => {
            h.write_u8(25);
            h.write_usize(xs.len());
            for &x in xs {
                h.write_u16(x as u16);
            }
        }
        LiteralValue::ArrayU32(xs) => {
            h.write_u8(26);
            h.write_usize(xs.len());
            for &x in xs {
                h.write_u32(x);
            }
        }
        LiteralValue::ArrayI32(xs) => {
            h.write_u8(27);
            h.write_usize(xs.len());
            for &x in xs {
                h.write_u32(x as u32);
            }
        }
        LiteralValue::ArrayU64(xs) => {
            h.write_u8(28);
            h.write_usize(xs.len());
            for &x in xs {
                h.write_u64(x);
            }
        }
        LiteralValue::ArrayI64(xs) => {
            h.write_u8(29);
            h.write_usize(xs.len());
            for &x in xs {
                h.write_u64(x as u64);
            }
        }
        LiteralValue::ArrayF32(xs) => {
            h.write_u8(30);
            h.write_usize(xs.len());
            for &x in xs {
                h.write_u32(x.to_bits());
            }
        }
        LiteralValue::ArrayF64(xs) => {
            h.write_u8(31);
            h.write_usize(xs.len());
            for &x in xs {
                h.write_u64(x.to_bits());
            }
        }
        LiteralValue::ArrayString(sids) => {
            h.write_u8(32);
            h.write_usize(sids.len());
            for &sid in sids {
                h.write_usize(sid.index());
            }
        }
    }
}

enum AnnHashTask<'a> {
    Ann(&'a FileAnnotation),
    Elem(&'a AnnotationElem),
    Val(&'a AnnotationValue),
}

/// Iteratively hash a slice of [`FileAnnotation`]s (`O(1)` native stack).
fn hash_annotation_slice(h: &mut FnvHasher, slice: &[FileAnnotation]) {
    h.write_usize(slice.len());
    let mut stack: Vec<AnnHashTask<'_>> = Vec::with_capacity(slice.len());
    for ann in slice.iter().rev() {
        stack.push(AnnHashTask::Ann(ann));
    }
    while let Some(task) = stack.pop() {
        match task {
            AnnHashTask::Ann(ann) => {
                h.write_u8(0xA0);
                h.write_usize(ann.class_descriptor.index());
                h.write_usize(ann.elements.len());
                for el in ann.elements.iter().rev() {
                    stack.push(AnnHashTask::Elem(el));
                }
            }
            AnnHashTask::Elem(el) => {
                h.write_u8(0xA1);
                h.write_usize(el.name.index());
                stack.push(AnnHashTask::Val(&el.value));
            }
            AnnHashTask::Val(val) => match val {
                AnnotationValue::Bool(b) => {
                    h.write_u8(1);
                    h.write_u8(u8::from(*b));
                }
                AnnotationValue::I8(x) => {
                    h.write_u8(2);
                    h.write_u8(*x as u8);
                }
                AnnotationValue::U8(x) => {
                    h.write_u8(3);
                    h.write_u8(*x);
                }
                AnnotationValue::I16(x) => {
                    h.write_u8(4);
                    h.write_u16(*x as u16);
                }
                AnnotationValue::U16(x) => {
                    h.write_u8(5);
                    h.write_u16(*x);
                }
                AnnotationValue::I32(x) => {
                    h.write_u8(6);
                    h.write_u32(*x as u32);
                }
                AnnotationValue::U32(x) => {
                    h.write_u8(7);
                    h.write_u32(*x);
                }
                AnnotationValue::I64(x) => {
                    h.write_u8(8);
                    h.write_u64(*x as u64);
                }
                AnnotationValue::U64(x) => {
                    h.write_u8(9);
                    h.write_u64(*x);
                }
                AnnotationValue::F32(x) => {
                    h.write_u8(10);
                    h.write_u32(x.to_bits());
                }
                AnnotationValue::F64(x) => {
                    h.write_u8(11);
                    h.write_u64(x.to_bits());
                }
                AnnotationValue::String(sid) => {
                    h.write_u8(12);
                    h.write_usize(sid.index());
                }
                AnnotationValue::StringNullptr => h.write_u8(13),
                AnnotationValue::Void => h.write_u8(14),
                AnnotationValue::Record(sid) => {
                    h.write_u8(15);
                    h.write_usize(sid.index());
                }
                AnnotationValue::Method {
                    name,
                    method,
                    offset,
                } => {
                    h.write_u8(16);
                    h.write_usize(name.index());
                    h.write_u32(*offset);
                    h.write_opt_u32(method.map(|m| m.0));
                }
                AnnotationValue::Enum {
                    name,
                    field,
                    offset,
                } => {
                    h.write_u8(17);
                    h.write_usize(name.index());
                    h.write_u32(*offset);
                    h.write_opt_u32(field.map(|f| f.0));
                }
                AnnotationValue::MethodHandle(rmh) => {
                    h.write_u8(18);
                    h.write_u8(rmh.handle_type as u8);
                    h.write_usize(rmh.entity.index());
                    h.write_u32(rmh.entity_offset);
                    h.write_opt_u32(rmh.target_method.map(|m| m.0));
                    h.write_opt_u32(rmh.target_field.map(|f| f.0));
                }
                AnnotationValue::LiteralArray(vals) => {
                    h.write_u8(19);
                    h.write_usize(vals.len());
                    for lv in vals {
                        hash_literal_value(h, lv);
                    }
                }
                AnnotationValue::Annotation(nested) => {
                    h.write_u8(20);
                    stack.push(AnnHashTask::Ann(nested));
                }
                AnnotationValue::Array { tag, values } => {
                    h.write_u8(21);
                    h.write_u8(*tag);
                    h.write_usize(values.len());
                    for child in values.iter().rev() {
                        stack.push(AnnHashTask::Val(child));
                    }
                }
            },
        }
    }
}

fn hash_annotations(h: &mut FnvHasher, anns: &Annotations) {
    hash_annotation_slice(h, &anns.compile_time);
    hash_annotation_slice(h, &anns.runtime);
    hash_annotation_slice(h, &anns.compile_time_type);
    hash_annotation_slice(h, &anns.runtime_type);
}

fn hash_param_annotations(h: &mut FnvHasher, pa: &ParamAnnotations) {
    h.write_usize(pa.compile_time.len());
    for slot in &pa.compile_time {
        hash_annotation_slice(h, slot);
    }
    h.write_usize(pa.runtime.len());
    for slot in &pa.runtime {
        hash_annotation_slice(h, slot);
    }
}

fn hash_field_value(h: &mut FnvHasher, iv: Option<&FieldValue>) {
    let Some(fv) = iv else {
        h.write_u8(0);
        return;
    };
    match fv {
        FieldValue::I32(v) => {
            h.write_u8(1);
            h.write_u32(*v as u32);
        }
        FieldValue::I64(v) => {
            h.write_u8(2);
            h.write_u64(*v as u64);
        }
        FieldValue::F32(v) => {
            h.write_u8(3);
            h.write_u32(v.to_bits());
        }
        FieldValue::F64(v) => {
            h.write_u8(4);
            h.write_u64(v.to_bits());
        }
        FieldValue::String(sid) => {
            h.write_u8(5);
            h.write_usize(sid.index());
        }
        FieldValue::ModuleData(md) => {
            h.write_u8(6);
            h.write_u32(md.source_offset);
            h.write_usize(md.requests.len());
            for &req_sid in &md.requests {
                h.write_usize(req_sid.index());
            }
            h.write_usize(md.records.len());
            for rec in &md.records {
                match rec {
                    FileModuleRecord::RegularImport {
                        local_name,
                        import_name,
                        module_request_idx,
                    } => {
                        h.write_u8(1);
                        h.write_usize(local_name.index());
                        h.write_usize(import_name.index());
                        h.write_u32(*module_request_idx);
                    }
                    FileModuleRecord::NamespaceImport {
                        local_name,
                        module_request_idx,
                    } => {
                        h.write_u8(2);
                        h.write_usize(local_name.index());
                        h.write_u32(*module_request_idx);
                    }
                    FileModuleRecord::LocalExport {
                        local_name,
                        export_name,
                    } => {
                        h.write_u8(3);
                        h.write_usize(local_name.index());
                        h.write_usize(export_name.index());
                    }
                    FileModuleRecord::IndirectExport {
                        export_name,
                        import_name,
                        module_request_idx,
                    } => {
                        h.write_u8(4);
                        h.write_usize(export_name.index());
                        h.write_usize(import_name.index());
                        h.write_u32(*module_request_idx);
                    }
                    FileModuleRecord::StarExport { module_request_idx } => {
                        h.write_u8(5);
                        h.write_u32(*module_request_idx);
                    }
                }
            }
        }
        FieldValue::LiteralArrayRef {
            index,
            source_offset,
        } => {
            h.write_u8(7);
            h.write_u32(index.0);
            h.write_opt_u32(*source_offset);
        }
        FieldValue::ModuleRequestPhase(ph) => {
            h.write_u8(8);
            h.write_u32(ph.source_offset);
            h.write_usize(ph.flags.len());
            h.write_bytes(&ph.flags);
        }
        FieldValue::JsonFileContent {
            source_offset,
            content,
        } => {
            h.write_u8(9);
            h.write_u32(*source_offset);
            h.write_usize(content.index());
        }
    }
}

/// Deterministic structural digest of the source [`erek_abc::File`] (`B4`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AbcBaseFingerprint {
    pub(crate) version: Version,
    pub(crate) file_type: FileType,
    pub(crate) strings_len: usize,
    pub(crate) strings_digest: u64,
    pub(crate) classes_len: usize,
    pub(crate) methods_len: usize,
    pub(crate) fields_len: usize,
    pub(crate) classes_digest: u64,
    pub(crate) literal_arrays_len: usize,
    pub(crate) literal_arrays_digest: u64,
    pub(crate) static_meta_digest: u64,
}

impl AbcBaseFingerprint {
    pub(crate) fn from_file(file: &File) -> Self {
        let strings_len = file.strings.len();
        let mut sh = FnvHasher::new();
        sh.write_usize(strings_len);
        for i in 0..strings_len {
            if let Ok(raw_id) = u32::try_from(i)
                && let Some(bytes) = file.strings.to_mutf8_bytes(StringId::new(raw_id))
            {
                sh.write_usize(bytes.len());
                sh.write_bytes(bytes.as_ref());
            } else {
                sh.write_usize(usize::MAX);
            }
        }

        let classes_len = file.classes.len();
        let mut methods_len = 0usize;
        let mut fields_len = 0usize;
        let mut ch = FnvHasher::new();
        ch.write_usize(classes_len);
        for (&desc_sid, cls) in &file.classes {
            ch.write_usize(desc_sid.index());
            ch.write_usize(cls.descriptor.index());
            ch.write_usize(cls.name.index());
            ch.write_u8(u8::from(cls.is_external));
            ch.write_u32(cls.access_flags.bits());
            ch.write_u8(cls.source_lang as u8);
            ch.write_opt_sid(cls.source_file);
            ch.write_opt_sid(cls.super_class);
            ch.write_usize(cls.interfaces.len());
            for &iface_sid in &cls.interfaces {
                ch.write_usize(iface_sid.index());
            }
            hash_annotations(&mut ch, &cls.annotations);

            ch.write_usize(cls.methods.len());
            methods_len += cls.methods.len();
            for m in &cls.methods {
                ch.write_usize(m.name.index());
                ch.write_u8(u8::from(m.is_external));
                ch.write_u32(m.access_flags.bits());
                ch.write_u8(m.function_kind as u8);
                ch.write_u8(m.source_lang as u8);
                match &m.return_type {
                    Some(rt) => {
                        ch.write_u8(1);
                        hash_file_type(&mut ch, rt);
                    }
                    None => ch.write_u8(0),
                }
                ch.write_usize(m.arg_types.len());
                for at in &m.arg_types {
                    hash_file_type(&mut ch, at);
                }
                hash_annotations(&mut ch, &m.annotations);
                hash_param_annotations(&mut ch, &m.param_annotations);
            }

            ch.write_usize(cls.fields.len());
            fields_len += cls.fields.len();
            for f in &cls.fields {
                ch.write_usize(f.name.index());
                hash_file_type(&mut ch, &f.field_type);
                ch.write_u32(f.access_flags.bits());
                ch.write_u8(u8::from(f.is_external));
                hash_field_value(&mut ch, f.initial_value.as_ref());
                hash_annotations(&mut ch, &f.annotations);
            }
        }

        let literal_arrays_len = file.literal_arrays.len();
        let mut lh = FnvHasher::new();
        lh.write_usize(literal_arrays_len);
        for la in &file.literal_arrays {
            lh.write_opt_u32(la.source_offset);
            lh.write_usize(la.values.len());
            for v in &la.values {
                hash_literal_value(&mut lh, v);
            }
        }

        let mut mh = FnvHasher::new();
        mh.write_u32(file.static_quickened_flag());
        match file.static_exported_classes() {
            Some(sids) => {
                mh.write_u8(1);
                mh.write_usize(sids.len());
                for &sid in sids {
                    mh.write_usize(sid.index());
                }
            }
            None => mh.write_u8(0),
        }
        match file.static_export_metadata() {
            Some(bytes) => {
                mh.write_u8(1);
                mh.write_usize(bytes.len());
                mh.write_bytes(bytes);
            }
            None => mh.write_u8(0),
        }
        let region_only = file.static_region_only_classes();
        mh.write_usize(region_only.len());
        for &sid in region_only {
            mh.write_usize(sid.index());
        }
        match file.static_known_external_classes() {
            Some(sids) => {
                mh.write_u8(1);
                mh.write_usize(sids.len());
                for &sid in sids {
                    mh.write_usize(sid.index());
                }
            }
            None => mh.write_u8(0),
        }

        Self {
            version: file.version,
            file_type: file.file_type,
            strings_len,
            strings_digest: sh.finish(),
            classes_len,
            methods_len,
            fields_len,
            classes_digest: ch.finish(),
            literal_arrays_len,
            literal_arrays_digest: lh.finish(),
            static_meta_digest: mh.finish(),
        }
    }
}

// ---------------------------------------------------------------------------
// Complete Crate-Private `AbcFidelity` Sidecar
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AbcFidelity {
    pub(crate) version: Version,
    pub(crate) file_type: FileType,
    pub(crate) lifted_dialect: Dialect,
    pub(crate) lifted_classes_len: usize,
    pub(crate) fingerprint: AbcBaseFingerprint,
    pub(crate) wire_strings: WireStringArena,
    pub(crate) lifted_syms: Vec<Option<WireText>>,
    pub(crate) literal_arrays: Vec<FidelityLiteralArray>,
    pub(crate) inst_occurrences: Vec<InstLitOccurrence>,
    pub(crate) ann_arena: FidelityAnnArena,
    pub(crate) classes: Vec<FidelityClassTemplate>,
    pub(crate) methods: Vec<FidelityMethodTemplate>,
    pub(crate) lifted_standalone_imports: Vec<ImportDecl>,
    pub(crate) lifted_standalone_exports: Vec<ExportDecl>,
    pub(crate) lifted_standalone_requests: Vec<ModuleRequest>,
    /// Sorted `(Sym, WireText, min_source_offset)` table preserving string `source_offset` provenance.
    pub(crate) string_source_offsets: Vec<(Sym, WireText, u32)>,
    /// Sorted `(ClassId, min_source_offset)` table preserving static `Type` `source_offset` provenance.
    pub(crate) static_type_source_offsets: Vec<(ClassId, u32)>,
    pub(crate) static_quickened_flag: u32,
    pub(crate) static_exported_classes: Option<Vec<FidelityClassRef>>,
    pub(crate) static_export_metadata: Option<Vec<u8>>,
    pub(crate) static_region_only_classes: Vec<FidelityClassRef>,
    pub(crate) static_known_external_classes: Option<Vec<FidelityClassRef>>,
}

impl AbcFidelity {
    /// Capture complete wire fidelity from `file` and the finished `module`
    /// without mutating `module` (`M4`).
    pub(crate) fn capture(
        file: &File,
        module: &Module,
        sid_to_sym: &[u32],
        class_to_id: &HashMap<StringId, ClassId>,
        field_ids: &[(ClassId, FieldId)],
        raw_occurrences: Vec<RawLitOccurrence>,
    ) -> Self {
        let sym_table = &module.sym;
        let fingerprint = AbcBaseFingerprint::from_file(file);
        let mut wire_strings = WireStringArena::from_pool(&file.strings);

        let mut lifted_syms: Vec<Option<WireText>> = vec![None; sym_table.len()];
        for (sid_idx, &sym_raw) in sid_to_sym.iter().enumerate() {
            if sym_raw != u32::MAX
                && let Ok(sid_u32) = u32::try_from(sid_idx)
                && let Some(wt) = wire_strings.handle_for_sid(StringId::new(sid_u32))
                && let Some(slot) = lifted_syms.get_mut(sym_raw as usize)
            {
                *slot = Some(wt);
            }
        }
        for (sym_idx, slot) in lifted_syms.iter_mut().enumerate() {
            if slot.is_none()
                && let Ok(sym_u32) = u32::try_from(sym_idx)
                && let Some(bytes) = sym_table.to_mutf8_bytes(Sym::new(sym_u32))
            {
                *slot = wire_strings.intern_fallback_bytes(bytes.as_ref());
            }
        }

        let total_file_methods: usize = file.classes.values().map(|c| c.methods.len()).sum();

        // 1. Wire literal-array templates (`0..file.literal_arrays.len()`), plus iterative
        //    transitive bounds & cycle validation (`O(L)`, zero recursion).
        let mut literal_arrays = Vec::with_capacity(file.literal_arrays.len());
        for la in &file.literal_arrays {
            let mut elems = Vec::with_capacity(la.values.len());
            let mut all_ok = true;
            for lv in &la.values {
                if let Some(fe) = FidelityLitElem::from_literal_value(
                    &wire_strings,
                    lv,
                    total_file_methods,
                    class_to_id,
                    None,
                ) {
                    elems.push(fe);
                } else {
                    all_ok = false;
                    break;
                }
            }
            literal_arrays.push(FidelityLiteralArray {
                source_offset: la.source_offset,
                elems: all_ok.then_some(elems),
            });
        }
        let valid_wire_lits = compute_valid_wire_lits(&literal_arrays);
        for (la, &ok) in literal_arrays.iter_mut().zip(valid_wire_lits.iter()) {
            if !ok {
                la.elems = None;
            }
        }

        // 2. Finalize sorted sparse `inst_occurrences` keyed by `(func, inst)` (`B1`, `M1`).
        let mut inst_occurrences = Vec::with_capacity(raw_occurrences.len());
        if !raw_occurrences.is_empty() {
            let block_owner = build_block_owner_table(module);
            for raw in raw_occurrences {
                if let Some(inst) = module.inst(raw.inst)
                    && block_owner.get(inst.block.index()).copied() == Some(raw.func.raw())
                    && let Some((op_kind, lifted_const)) = extract_lit_op_const(&inst.op)
                    && op_kind == raw.op_kind
                {
                    inst_occurrences.push(InstLitOccurrence {
                        func: raw.func,
                        inst: raw.inst,
                        op_kind,
                        orig_idx: raw.orig_idx,
                        lifted_const,
                    });
                }
            }
        }
        inst_occurrences.sort_unstable_by_key(|occ| (occ.func.raw(), occ.inst.raw()));
        inst_occurrences.dedup_by_key(|occ| (occ.func.raw(), occ.inst.raw()));

        // 3. Flat annotation arena + class, field, and method templates (`B2`, `B3`).
        let mut ann_arena = FidelityAnnArena::default();
        let mut classes = Vec::with_capacity(file.classes.len());
        let mut methods = Vec::with_capacity(total_file_methods);
        let is_dynamic_container = file.dialect() != Some(erek_abc::Dialect::Static);

        let wt_or_sym =
            |arena: &mut WireStringArena, sid: StringId, fallback_sym: Sym| -> WireText {
                if let Some(wt) = arena.handle_for_sid(sid) {
                    return wt;
                }
                if let Some(Some(wt)) = lifted_syms.get(fallback_sym.index()).copied() {
                    return wt;
                }
                let bytes = sym_table.to_mutf8_bytes(fallback_sym).unwrap_or_default();
                arena
                    .intern_fallback_bytes(bytes.as_ref())
                    .unwrap_or(WireText(0))
            };

        let mut running_func_idx = 0usize;
        for (ci, (&class_sid, file_cls)) in file.classes.iter().enumerate() {
            let cid = ClassId::new(u32::try_from(ci).unwrap_or(u32::MAX));
            let cls_data = &module.classes[ci];
            let class_desc_exact = file.strings.as_str(class_sid);
            let is_standalone_module_record = is_dynamic_container
                && matches!(
                    class_desc_exact,
                    Some(ES_MODULE_RECORD_DESCRIPTOR | "L_ModuleRequestPhaseRecord;")
                );
            let is_standalone_scope_record =
                is_dynamic_container && class_desc_exact == Some(ES_SCOPE_NAMES_RECORD_DESCRIPTOR);

            let cls_desc_wt =
                wt_or_sym(&mut wire_strings, file_cls.descriptor, cls_data.descriptor);
            let cls_name_wt = wire_strings
                .handle_for_sid(file_cls.name)
                .unwrap_or(cls_desc_wt);

            let cls_anns = ann_arena.capture_entity_annotations(
                &file_cls.annotations,
                cls_data.annotations.clone(),
                total_file_methods,
                &wire_strings,
                class_to_id,
                field_ids,
                &valid_wire_lits,
            );

            let mut field_templates = Vec::with_capacity(file_cls.fields.len());
            for (fi, file_field) in file_cls.fields.iter().enumerate() {
                let fdata = &cls_data.fields[fi];
                let fname_wt = wt_or_sym(&mut wire_strings, file_field.name, fdata.name);
                let ftype = FidelityType::from_file_type(
                    &wire_strings,
                    &file_field.field_type,
                    class_to_id,
                )
                .unwrap_or(FidelityType::Tagged);

                let (wire_value, role) = classify_wire_field(
                    file,
                    &wire_strings,
                    file_field,
                    fdata.initial_value,
                    cls_data.scope_names,
                    is_dynamic_container,
                    is_standalone_module_record,
                    is_standalone_scope_record,
                );

                let f_anns = ann_arena.capture_entity_annotations(
                    &file_field.annotations,
                    fdata.annotations.clone(),
                    total_file_methods,
                    &wire_strings,
                    class_to_id,
                    field_ids,
                    &valid_wire_lits,
                );

                field_templates.push(FidelityFieldTemplate {
                    name: fname_wt,
                    lifted_name: fdata.name,
                    field_type: ftype,
                    lifted_ty: fdata.ty.clone(),
                    access_flags: file_field.access_flags,
                    lifted_modifiers: fdata.modifiers,
                    is_external: file_field.is_external,
                    wire_value,
                    lifted_initial_value: fdata.initial_value,
                    role,
                    annotations: f_anns,
                });
            }

            classes.push(FidelityClassTemplate {
                descriptor: cls_desc_wt,
                lifted_descriptor: cls_data.descriptor,
                name: cls_name_wt,
                lifted_name: cls_data.name,
                access_flags: file_cls.access_flags,
                lifted_modifiers: cls_data.modifiers,
                source_lang: file_cls.source_lang,
                lifted_source_lang: cls_data.source_lang,
                lifted_source_file: cls_data.source_file,
                lifted_super_class: cls_data.super_class,
                lifted_interfaces: cls_data.interfaces.clone(),
                is_external: file_cls.is_external,
                lifted_scope_names: cls_data.scope_names,
                lifted_es_module: module.class_es_module(cid).cloned(),
                fields: field_templates,
                annotations: cls_anns,
            });

            for file_method in &file_cls.methods {
                let fdata = &module.functions[running_func_idx];
                running_func_idx += 1;

                let mname_wt = wt_or_sym(&mut wire_strings, file_method.name, fdata.name);
                let return_type = file_method
                    .return_type
                    .as_ref()
                    .and_then(|rt| FidelityType::from_file_type(&wire_strings, rt, class_to_id));
                let mut arg_types = Vec::with_capacity(file_method.arg_types.len());
                for at in &file_method.arg_types {
                    arg_types.push(
                        FidelityType::from_file_type(&wire_strings, at, class_to_id)
                            .unwrap_or(FidelityType::Tagged),
                    );
                }

                let m_anns = ann_arena.capture_entity_annotations(
                    &file_method.annotations,
                    fdata.annotations.clone(),
                    total_file_methods,
                    &wire_strings,
                    class_to_id,
                    field_ids,
                    &valid_wire_lits,
                );
                let p_anns = ann_arena.capture_param_annotations(
                    &file_method.param_annotations,
                    fdata.params.len(),
                    total_file_methods,
                    &wire_strings,
                    class_to_id,
                    field_ids,
                    &valid_wire_lits,
                );

                methods.push(FidelityMethodTemplate {
                    owner_class: cid,
                    wire_owner_source_lang: file_cls.source_lang,
                    lifted_owner_source_lang: cls_data.source_lang,
                    name: mname_wt,
                    lifted_name: fdata.name,
                    access_flags: file_method.access_flags,
                    lifted_modifiers: fdata.modifiers,
                    function_kind: file_method.function_kind,
                    lifted_kind: fdata.kind,
                    source_lang: file_method.source_lang,
                    is_external: file_method.is_external,
                    lifted_is_external: fdata.is_external,
                    had_body: file_method.body.is_some(),
                    return_type,
                    arg_types,
                    lifted_sig: fdata.sig.clone(),
                    annotations: m_anns,
                    param_annotations: p_anns,
                });
            }
        }

        // 4. String & static type `source_offset` provenance maps (sorted by dense ID, `N20`).
        let mut str_off_map: HashMap<Sym, (WireText, u32)> = HashMap::new();
        let mut ty_off_map: HashMap<ClassId, u32> = HashMap::new();
        let sym_for_sid = |sid: StringId| -> Option<Sym> {
            if let Some(&cached) = sid_to_sym.get(sid.index())
                && cached != u32::MAX
            {
                return Some(Sym::new(cached));
            }
            if let Some(raw) = file.strings.raw_mutf8(sid) {
                sym_table.get_raw_mutf8(raw)
            } else {
                file.strings.as_str(sid).and_then(|s| sym_table.get(s))
            }
        };
        for (_, method) in file.all_methods() {
            if let Some(body) = &method.body {
                for entity in body.entities.values() {
                    if let EntityRef::String {
                        id,
                        source_offset: Some(off),
                    } = *entity
                        && let Some(sym) = sym_for_sid(id)
                        && let Some(wt) = wire_strings.handle_for_sid(id)
                    {
                        str_off_map
                            .entry(sym)
                            .and_modify(|(_, cur)| *cur = (*cur).min(off))
                            .or_insert((wt, off));
                    }
                }
                if let MethodCode::Static(smc) = &body.code {
                    for entity in smc.entities.values() {
                        match *entity {
                            StaticEntityRef::String {
                                id,
                                source_offset: Some(off),
                            } => {
                                if let Some(sym) = sym_for_sid(id)
                                    && let Some(wt) = wire_strings.handle_for_sid(id)
                                {
                                    str_off_map
                                        .entry(sym)
                                        .and_modify(|(_, cur)| *cur = (*cur).min(off))
                                        .or_insert((wt, off));
                                }
                            }
                            StaticEntityRef::Type {
                                descriptor,
                                source_offset: Some(off),
                                ..
                            } => {
                                if let Some(&cid) = class_to_id.get(&descriptor) {
                                    ty_off_map
                                        .entry(cid)
                                        .and_modify(|cur| *cur = (*cur).min(off))
                                        .or_insert(off);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        let mut string_source_offsets: Vec<(Sym, WireText, u32)> = str_off_map
            .into_iter()
            .map(|(s, (wt, off))| (s, wt, off))
            .collect();
        string_source_offsets.sort_unstable_by_key(|(s, _, _)| s.raw());

        let mut static_type_source_offsets: Vec<(ClassId, u32)> = ty_off_map.into_iter().collect();
        static_type_source_offsets.sort_unstable_by_key(|(c, _)| c.0);

        // 5. Static container metadata (`B3`, `M7`).
        let map_class_sids = |sids: &[StringId]| -> Vec<FidelityClassRef> {
            sids.iter()
                .filter_map(|&sid| {
                    let fallback_desc = wire_strings.handle_for_sid(sid)?;
                    Some(FidelityClassRef {
                        class: class_to_id.get(&sid).copied(),
                        fallback_desc,
                    })
                })
                .collect()
        };
        let static_quickened_flag = file.static_quickened_flag();
        let static_exported_classes = file.static_exported_classes().map(map_class_sids);
        let static_export_metadata = file.static_export_metadata().map(<[u8]>::to_vec);
        let static_region_only_classes = map_class_sids(file.static_region_only_classes());
        let static_known_external_classes =
            file.static_known_external_classes().map(map_class_sids);

        Self {
            version: file.version,
            file_type: file.file_type,
            lifted_dialect: module.dialect,
            lifted_classes_len: module.classes.len(),
            fingerprint,
            wire_strings,
            lifted_syms,
            literal_arrays,
            inst_occurrences,
            ann_arena,
            classes,
            methods,
            lifted_standalone_imports: module.imports.clone(),
            lifted_standalone_exports: module.exports.clone(),
            lifted_standalone_requests: module.module_requests.clone(),
            string_source_offsets,
            static_type_source_offsets,
            static_quickened_flag,
            static_exported_classes,
            static_export_metadata,
            static_region_only_classes,
            static_known_external_classes,
        }
    }

    #[inline]
    pub(crate) fn sym_unchanged(&self, sym_table: &SymbolTable, sym: Sym) -> bool {
        self.lifted_syms
            .get(sym.index())
            .copied()
            .flatten()
            .is_some_and(|wt| wt.matches_sym(&self.wire_strings, sym_table, sym))
    }

    pub(crate) fn all_lifted_syms_unchanged(&self, sym_table: &SymbolTable) -> bool {
        self.lifted_syms.iter().enumerate().all(|(i, opt)| {
            opt.is_some_and(|wt| {
                u32::try_from(i)
                    .ok()
                    .is_some_and(|raw| wt.matches_sym(&self.wire_strings, sym_table, Sym::new(raw)))
            })
        })
    }

    pub(crate) fn const_syms_unchanged(&self, module: &Module, root_cid: ConstId) -> bool {
        let mut visited: HashSet<ConstId> = HashSet::new();
        let mut stack: Vec<ConstId> = vec![root_cid];
        while let Some(cid) = stack.pop() {
            if !visited.insert(cid) {
                continue;
            }
            let Some(view) = module.consts.get(cid) else {
                return false;
            };
            match view {
                ConstView::String(sym) | ConstView::BigInt(sym) => {
                    if !self.sym_unchanged(&module.sym, sym) {
                        return false;
                    }
                }
                ConstView::ArrayLiteral(items) | ConstView::TypedArrayLiteral { items, .. } => {
                    stack.extend(items.iter().copied());
                }
                ConstView::ObjectLiteral(entries) => {
                    for entry in entries {
                        stack.push(entry.key);
                        stack.push(entry.value);
                    }
                }
                _ => {}
            }
        }
        true
    }

    pub(crate) fn ir_ann_syms_unchanged(&self, module: &Module, ann: &IrAnnotation) -> bool {
        for (ename, eval) in &ann.elements {
            if !self.sym_unchanged(&module.sym, *ename) {
                return false;
            }
            match eval {
                AnnValue::Name(sym) => {
                    if !self.sym_unchanged(&module.sym, *sym) {
                        return false;
                    }
                }
                AnnValue::Const(cid) => {
                    if !self.const_syms_unchanged(module, *cid) {
                        return false;
                    }
                }
                AnnValue::Class(_) | AnnValue::Field(_, _) => {}
            }
        }
        true
    }

    pub(crate) fn ann_entry_matches_ir(
        &self,
        module: &Module,
        entry: &FidelityLiftedAnn,
        ir_ann: &IrAnnotation,
        validator: &mut LiteralTemplateValidator<'_>,
    ) -> bool {
        if entry.lifted_ir == *ir_ann && self.ir_ann_syms_unchanged(module, ir_ann) {
            return true;
        }
        if entry.lifted_ir.class != ir_ann.class
            || entry.lifted_ir.elements.len() != ir_ann.elements.len()
        {
            return false;
        }
        let Some(node) = self.ann_arena.node(entry.node_id) else {
            return false;
        };
        if node.elems.len() != ir_ann.elements.len() {
            return false;
        }
        for i in 0..ir_ann.elements.len() {
            let (orig_name, orig_val) = &entry.lifted_ir.elements[i];
            let (cur_name, cur_val) = &ir_ann.elements[i];
            if orig_name != cur_name || !self.sym_unchanged(&module.sym, *cur_name) {
                return false;
            }
            let (_, val_id) = node.elems[i];
            let mut inline_lit_matches = |cid: ConstId| -> bool {
                let Some(FidelityAnnValue::LiteralArray(elems)) = self.ann_arena.val(val_id) else {
                    return false;
                };
                validator.inline_elems_match_const(elems, cid)
            };
            match (orig_val, cur_val) {
                (AnnValue::Name(s1), AnnValue::Name(s2)) => {
                    if s1 != s2 || !self.sym_unchanged(&module.sym, *s2) {
                        return false;
                    }
                }
                (AnnValue::Class(c1), AnnValue::Class(c2)) => {
                    if c1 != c2 {
                        return false;
                    }
                }
                (AnnValue::Field(c1, f1), AnnValue::Field(c2, f2)) => {
                    if c1 != c2 || f1 != f2 {
                        return false;
                    }
                }
                (AnnValue::Const(c1), AnnValue::Const(c2)) => {
                    if c1 == c2 && self.const_syms_unchanged(module, *c2) {
                        continue;
                    }
                    if !inline_lit_matches(*c2) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }

    #[inline]
    pub(crate) fn string_source_offset(&self, sym_table: &SymbolTable, sym: Sym) -> Option<u32> {
        let pos = self
            .string_source_offsets
            .binary_search_by_key(&sym.raw(), |(s, _, _)| s.raw())
            .ok()?;
        let (_, wt, off) = self.string_source_offsets[pos];
        wt.matches_sym(&self.wire_strings, sym_table, sym)
            .then_some(off)
    }

    #[inline]
    pub(crate) fn static_type_source_offset(&self, cid: ClassId) -> Option<u32> {
        let pos = self
            .static_type_source_offsets
            .binary_search_by_key(&cid.0, |(c, _)| c.0)
            .ok()?;
        Some(self.static_type_source_offsets[pos].1)
    }

    /// Validate `base_file` against [`Self::fingerprint`] AND validate that `module`
    /// still preserves a valid base classes/functions prefix (`B4`) **before** any
    /// method bodies on `base_file` are cleared or mutated.
    pub(crate) fn validate_base_file(
        &self,
        base_file: &File,
        module: &Module,
    ) -> Result<(), LowerError> {
        let actual = AbcBaseFingerprint::from_file(base_file);
        if actual.version != self.fingerprint.version {
            return Err(LowerError::IncompatibleBaseFile {
                reason: format!(
                    "base_file version {} does not match lifted source version {}",
                    actual.version, self.fingerprint.version
                ),
            });
        }
        if actual.file_type != self.fingerprint.file_type {
            return Err(LowerError::IncompatibleBaseFile {
                reason: format!(
                    "base_file file_type {:?} does not match lifted source file_type {:?}",
                    actual.file_type, self.fingerprint.file_type
                ),
            });
        }
        if actual.strings_len != self.fingerprint.strings_len
            || actual.strings_digest != self.fingerprint.strings_digest
        {
            return Err(LowerError::IncompatibleBaseFile {
                reason: format!(
                    "base_file string pool (len {}) does not match lifted source string pool (len {})",
                    actual.strings_len, self.fingerprint.strings_len
                ),
            });
        }
        if actual.classes_len != self.fingerprint.classes_len
            || actual.methods_len != self.fingerprint.methods_len
            || actual.fields_len != self.fingerprint.fields_len
            || actual.classes_digest != self.fingerprint.classes_digest
        {
            return Err(LowerError::IncompatibleBaseFile {
                reason: format!(
                    "base_file class/method/field metadata ({}/{}/{}) does not match lifted source ({}/{}/{})",
                    actual.classes_len,
                    actual.methods_len,
                    actual.fields_len,
                    self.fingerprint.classes_len,
                    self.fingerprint.methods_len,
                    self.fingerprint.fields_len
                ),
            });
        }
        if actual.literal_arrays_len != self.fingerprint.literal_arrays_len
            || actual.literal_arrays_digest != self.fingerprint.literal_arrays_digest
        {
            return Err(LowerError::IncompatibleBaseFile {
                reason: format!(
                    "base_file literal_arrays table (len {}) does not match lifted source (len {})",
                    actual.literal_arrays_len, self.fingerprint.literal_arrays_len
                ),
            });
        }
        if actual.static_meta_digest != self.fingerprint.static_meta_digest {
            return Err(LowerError::IncompatibleBaseFile {
                reason: "base_file static container visibility/export metadata does not match lifted source"
                    .to_string(),
            });
        }
        if module.dialect != self.lifted_dialect {
            return Err(LowerError::IncompatibleBaseFile {
                reason: format!(
                    "module dialect {:?} does not match lifted dialect {:?}",
                    module.dialect, self.lifted_dialect
                ),
            });
        }
        if module.classes.len() < self.classes.len() {
            return Err(LowerError::IncompatibleBaseFile {
                reason: format!(
                    "module has {} classes, fewer than base_file's {} classes",
                    module.classes.len(),
                    self.classes.len()
                ),
            });
        }
        let mut seen_base_descs: HashSet<Vec<u8>> = HashSet::with_capacity(self.classes.len());
        for ci in 0..self.classes.len() {
            let cls_data = &module.classes[ci];
            let Some(bytes) = module.sym.to_mutf8_bytes(cls_data.descriptor) else {
                return Err(LowerError::IncompatibleBaseFile {
                    reason: format!(
                        "module class {ci} descriptor {:?} is not in module.sym",
                        cls_data.descriptor
                    ),
                });
            };
            if !seen_base_descs.insert(bytes.into_owned()) {
                return Err(LowerError::IncompatibleBaseFile {
                    reason: format!(
                        "module base class {ci} descriptor collides with another base class descriptor"
                    ),
                });
            }
        }
        if module.functions.len() < self.methods.len() {
            return Err(LowerError::IncompatibleBaseFile {
                reason: format!(
                    "module has {} functions, fewer than base_file's {} methods",
                    module.functions.len(),
                    self.methods.len()
                ),
            });
        }
        for (fi, mtpl) in self.methods.iter().enumerate() {
            let fdata = &module.functions[fi];
            if fdata.class_id != mtpl.owner_class {
                return Err(LowerError::IncompatibleBaseFile {
                    reason: format!(
                        "module function {fi} owner {:?} no longer corresponds to base_file method owner {:?}",
                        fdata.class_id, mtpl.owner_class
                    ),
                });
            }
        }
        Ok(())
    }

    /// Apply recorded `Dialect::Static` container header & external-class
    /// visibility metadata onto `file` (`B3`, `M7`), synchronizing any renamed
    /// [`ClassId`] descriptors through `module`.
    ///
    /// Always applies `static_known_external_classes` **after**
    /// `set_static_region_only_classes` so newly synthesized external stub
    /// classes do not perturb `known_external_classes`.
    pub(crate) fn apply_static_container_metadata(&self, module: &Module, file: &mut File) {
        let resolve_ref = |r: &FidelityClassRef, strings: &mut StringPool| -> Option<StringId> {
            if let Some(cid) = r.class
                && let Some(cls_data) = module.classes.get(cid.index())
                && let Some(sid) = intern_sym(&module.sym, strings, cls_data.descriptor)
            {
                return Some(sid);
            }
            r.fallback_desc.intern_into(&self.wire_strings, strings)
        };
        if self.static_quickened_flag != 0 {
            file.set_static_quickened_flag(self.static_quickened_flag);
        }
        if let Some(exported) = &self.static_exported_classes {
            let sids = exported
                .iter()
                .filter_map(|r| resolve_ref(r, &mut file.strings))
                .collect();
            file.set_static_exported_classes(Some(sids));
        } else {
            file.set_static_exported_classes(None);
        }
        if let Some(meta) = &self.static_export_metadata {
            file.set_static_export_metadata(Some(meta.clone()));
        }
        if !self.static_region_only_classes.is_empty() {
            let sids = self
                .static_region_only_classes
                .iter()
                .filter_map(|r| resolve_ref(r, &mut file.strings))
                .collect();
            file.set_static_region_only_classes(sids);
        }
        match &self.static_known_external_classes {
            Some(known) => {
                let sids = known
                    .iter()
                    .filter_map(|r| resolve_ref(r, &mut file.strings))
                    .collect();
                file.set_static_known_external_classes(Some(sids));
            }
            None => {
                file.set_static_known_external_classes(None);
            }
        }
    }
}

/// Iteratively compute transitive literal-array validity over `0..literal_arrays.len()`
/// (`O(L)` total, zero recursion).
///
/// An index `i` is `true` iff `literal_arrays[i].elems.is_some()`, `i` reaches no
/// reference cycle, and every transitively reachable `NestedArray(child)` /
/// `NestedBufferIndex(child)` is in `0..literal_arrays.len()` and valid.
fn compute_valid_wire_lits(literal_arrays: &[FidelityLiteralArray]) -> Vec<bool> {
    // 0 = Unvisited, 1 = Visiting (active on stack -> cycle!), 2 = Valid, 3 = Invalid
    let len = literal_arrays.len();
    let mut state = vec![0u8; len];
    let mut stack: Vec<(usize, usize)> = Vec::new();

    for root in 0..len {
        if state[root] != 0 {
            continue;
        }
        if literal_arrays[root].elems.is_none() {
            state[root] = 3;
            continue;
        }
        state[root] = 1;
        stack.push((root, 0));

        while let Some((cur, pos)) = stack.last().copied() {
            let Some(elems) = literal_arrays[cur].elems.as_deref() else {
                state[cur] = 3;
                stack.pop();
                if let Some(&(parent, _)) = stack.last() {
                    state[parent] = 3;
                }
                continue;
            };
            if pos >= elems.len() {
                if state[cur] == 1 {
                    state[cur] = 2;
                }
                stack.pop();
                if state[cur] == 3
                    && let Some(&(parent, _)) = stack.last()
                {
                    state[parent] = 3;
                }
                continue;
            }
            if let Some((_, p)) = stack.last_mut() {
                *p = pos + 1;
            }
            if state[cur] == 3 {
                if let Some((_, p)) = stack.last_mut() {
                    *p = elems.len();
                }
                continue;
            }
            if let FidelityLitElem::NestedArray(child) | FidelityLitElem::NestedBufferIndex(child) =
                elems[pos]
            {
                let cidx = child.index();
                let Some(&cstate) = state.get(cidx) else {
                    state[cur] = 3;
                    if let Some((_, p)) = stack.last_mut() {
                        *p = elems.len();
                    }
                    continue;
                };
                match cstate {
                    0 => {
                        if literal_arrays[cidx].elems.is_none() {
                            state[cidx] = 3;
                            state[cur] = 3;
                            if let Some((_, p)) = stack.last_mut() {
                                *p = elems.len();
                            }
                        } else {
                            state[cidx] = 1;
                            stack.push((cidx, 0));
                        }
                    }
                    1 | 3 => {
                        state[cur] = 3;
                        if let Some((_, p)) = stack.last_mut() {
                            *p = elems.len();
                        }
                    }
                    2 => {}
                    _ => {}
                }
            }
        }
    }

    state.into_iter().map(|s| s == 2).collect()
}

#[expect(
    clippy::too_many_arguments,
    reason = "classifies wire FieldValue and role directly from decoded Field and lifted snapshot"
)]
fn classify_wire_field(
    file: &File,
    wire_strings: &WireStringArena,
    file_field: &erek_abc::Field,
    lifted_iv: Option<ConstId>,
    class_lifted_scope_names: Option<ConstId>,
    is_dynamic_container: bool,
    is_standalone_module_record: bool,
    is_standalone_scope_record: bool,
) -> (Option<FidelityFieldValue>, FidelityFieldRole) {
    let Some(iv) = &file_field.initial_value else {
        return (None, FidelityFieldRole::Normal);
    };
    match iv {
        FieldValue::I32(v) => (Some(FidelityFieldValue::I32(*v)), FidelityFieldRole::Normal),
        FieldValue::I64(v) => (Some(FidelityFieldValue::I64(*v)), FidelityFieldRole::Normal),
        FieldValue::F32(v) => (
            Some(FidelityFieldValue::F32Bits(v.to_bits())),
            FidelityFieldRole::Normal,
        ),
        FieldValue::F64(v) => (
            Some(FidelityFieldValue::F64Bits(v.to_bits())),
            FidelityFieldRole::Normal,
        ),
        FieldValue::String(sid) => (
            wire_strings
                .handle_for_sid(*sid)
                .map(FidelityFieldValue::String),
            FidelityFieldRole::Normal,
        ),
        FieldValue::JsonFileContent {
            source_offset,
            content,
        } => (
            wire_strings
                .handle_for_sid(*content)
                .map(|wt| FidelityFieldValue::JsonFileContent {
                    source_offset: *source_offset,
                    content: wt,
                }),
            FidelityFieldRole::Normal,
        ),
        FieldValue::ModuleData(md) => {
            let fmd =
                FidelityModuleData::from_file(wire_strings, md).map(FidelityFieldValue::ModuleData);
            let role = if is_standalone_module_record {
                FidelityFieldRole::StandaloneModuleData
            } else {
                FidelityFieldRole::ClassModuleData
            };
            (fmd, role)
        }
        FieldValue::ModuleRequestPhase(ph) => {
            let fph = Some(FidelityFieldValue::ModuleRequestPhase(
                FidelityModuleRequestPhase {
                    source_offset: ph.source_offset,
                    flags: ph.flags.clone(),
                },
            ));
            let role = if is_standalone_module_record {
                FidelityFieldRole::StandaloneModulePhase
            } else {
                FidelityFieldRole::ClassModulePhase
            };
            (fph, role)
        }
        FieldValue::LiteralArrayRef {
            index,
            source_offset,
        } => {
            let fv = Some(FidelityFieldValue::LiteralArrayRef {
                orig_idx: *index,
                source_offset: *source_offset,
            });
            if is_dynamic_container && file_field.field_type == Type::U32 && lifted_iv.is_none() {
                if is_standalone_scope_record {
                    return (
                        fv,
                        FidelityFieldRole::StandaloneScopeNames {
                            orig_idx: *index,
                            source_offset: *source_offset,
                        },
                    );
                }
                if file.strings.resolve(file_field.name) == Some(SCOPE_NAMES_FIELD) {
                    return (
                        fv,
                        FidelityFieldRole::ClassScopeNames {
                            orig_idx: *index,
                            source_offset: *source_offset,
                            lifted_const: class_lifted_scope_names,
                        },
                    );
                }
                let _ = TYPE_SUMMARY_OFFSET_FIELD;
                return (
                    fv,
                    FidelityFieldRole::TypeSummaryOffset {
                        orig_idx: *index,
                        source_offset: *source_offset,
                    },
                );
            }
            (fv, FidelityFieldRole::Normal)
        }
    }
}

// ---------------------------------------------------------------------------
// Iterative Post-Transform Literal-Template Validator (`B4`, zero recursion)
// ---------------------------------------------------------------------------

enum ChildCursor<'m> {
    Array {
        items: &'m [ConstId],
        pos: usize,
    },
    Object {
        entries: &'m [ObjectEntry],
        pos: usize,
    },
}

impl<'m> ChildCursor<'m> {
    fn new(view: ConstView<'m>) -> Option<(Self, usize)> {
        match view {
            ConstView::ArrayLiteral(items) => Some((Self::Array { items, pos: 0 }, items.len())),
            ConstView::ObjectLiteral(entries) => {
                Some((Self::Object { entries, pos: 0 }, entries.len() * 2))
            }
            _ => None,
        }
    }

    fn at(&self, idx: usize) -> Option<ConstId> {
        match self {
            Self::Array { items, .. } => items.get(idx).copied(),
            Self::Object { entries, .. } => {
                let entry = entries.get(idx / 2)?;
                Some(if idx.is_multiple_of(2) {
                    entry.key
                } else {
                    entry.value
                })
            }
        }
    }

    #[inline]
    const fn pos(&self) -> usize {
        match self {
            Self::Array { pos, .. } | Self::Object { pos, .. } => *pos,
        }
    }

    #[inline]
    fn advance(&mut self) {
        match self {
            Self::Array { pos, .. } | Self::Object { pos, .. } => *pos += 1,
        }
    }
}

struct ValFrame<'a> {
    lit_idx: LiteralArrayIdx,
    target_cid: ConstId,
    elems: &'a [FidelityLitElem],
    cursor: ChildCursor<'a>,
}

/// Memoized iterative `(LiteralArrayIdx, ConstId)` projection validator (`B4`).
pub(crate) struct LiteralTemplateValidator<'a> {
    module: &'a Module,
    fidelity: &'a AbcFidelity,
    memo: HashMap<(LiteralArrayIdx, ConstId), bool>,
    wire_only_memo: HashMap<LiteralArrayIdx, bool>,
}

impl<'a> LiteralTemplateValidator<'a> {
    pub(crate) fn new(module: &'a Module, fidelity: &'a AbcFidelity) -> Self {
        Self {
            module,
            fidelity,
            memo: HashMap::new(),
            wire_only_memo: HashMap::new(),
        }
    }

    /// Check that `orig_idx` in `fidelity.literal_arrays` has all internal
    /// nested indices and `FuncId`s in bounds (for wire-only unprojected slots
    /// such as `typeSummaryOffset` whose `FieldData::initial_value` is `None`),
    /// propagating negative results to active ancestors on the workstack.
    pub(crate) fn validate_wire_only_slot(&mut self, root_idx: LiteralArrayIdx) -> bool {
        if let Some(&cached) = self.wire_only_memo.get(&root_idx) {
            return cached;
        }
        let num_lits = self.fidelity.literal_arrays.len();
        let num_funcs = self.module.functions.len();
        let num_classes = self.module.classes.len();
        if root_idx.index() >= num_lits {
            self.wire_only_memo.insert(root_idx, false);
            return false;
        }
        let mut active: HashSet<LiteralArrayIdx> = HashSet::new();
        let mut stack: Vec<(LiteralArrayIdx, usize)> = vec![(root_idx, 0)];
        active.insert(root_idx);

        while let Some((cur_idx, pos)) = stack.last_mut() {
            let cur = *cur_idx;
            let Some(elems) = self
                .fidelity
                .literal_arrays
                .get(cur.index())
                .and_then(|la| la.elems.as_deref())
            else {
                return self.fail_wire_only_stack(&stack);
            };
            if *pos < elems.len() {
                let el = &elems[*pos];
                *pos += 1;
                match el {
                    FidelityLitElem::Method { func, .. } => {
                        let Some(fid) = *func else {
                            return self.fail_wire_only_stack(&stack);
                        };
                        if fid.index() >= num_funcs {
                            return self.fail_wire_only_stack(&stack);
                        }
                    }
                    FidelityLitElem::EtsImplements {
                        class: Some(cid), ..
                    } => {
                        if cid.index() >= num_classes {
                            return self.fail_wire_only_stack(&stack);
                        }
                    }
                    FidelityLitElem::NestedArray(child)
                    | FidelityLitElem::NestedBufferIndex(child) => {
                        if let Some(&cached) = self.wire_only_memo.get(child) {
                            if cached {
                                continue;
                            }
                            return self.fail_wire_only_stack(&stack);
                        }
                        if child.index() >= num_lits || !active.insert(*child) {
                            self.wire_only_memo.insert(*child, false);
                            return self.fail_wire_only_stack(&stack);
                        }
                        stack.push((*child, 0));
                    }
                    _ => {}
                }
            } else {
                stack.pop();
                active.remove(&cur);
                self.wire_only_memo.insert(cur, true);
            }
        }
        true
    }

    fn fail_wire_only_stack(&mut self, stack: &[(LiteralArrayIdx, usize)]) -> bool {
        for &(idx, _) in stack {
            self.wire_only_memo.insert(idx, false);
        }
        false
    }

    /// Iteratively validate (`O(1)` native stack, active-edge cycle guard,
    /// `(LiteralArrayIdx, ConstId)` pair memoization) that
    /// `fidelity.literal_arrays[root_idx]` semantically projects to
    /// `module.consts.get(root_cid)` (`B4`).
    pub(crate) fn validate_pair(&mut self, root_idx: LiteralArrayIdx, root_cid: ConstId) -> bool {
        if let Some(&cached) = self.memo.get(&(root_idx, root_cid)) {
            return cached;
        }

        let mut active: HashSet<LiteralArrayIdx> = HashSet::new();
        let first = match self.enter_pair(root_idx, root_cid, &mut active) {
            PairEntry::Cached(ok) => return ok,
            PairEntry::Frame(frame) => frame,
        };
        let mut stack: Vec<ValFrame<'a>> = vec![first];

        'outer: while let Some(top) = stack.last_mut() {
            let pos = top.cursor.pos();
            if pos < top.elems.len() {
                let el = &top.elems[pos];
                let Some(child_cid) = top.cursor.at(pos) else {
                    return self.fail_stack(&stack);
                };
                top.cursor.advance();

                match el {
                    FidelityLitElem::NestedArray(nested_idx)
                    | FidelityLitElem::NestedBufferIndex(nested_idx) => {
                        match self.enter_pair(*nested_idx, child_cid, &mut active) {
                            PairEntry::Cached(true) => continue,
                            PairEntry::Cached(false) => return self.fail_stack(&stack),
                            PairEntry::Frame(child_frame) => {
                                stack.push(child_frame);
                                continue 'outer;
                            }
                        }
                    }
                    other => {
                        if !self.scalar_or_typed_array_matches(other, child_cid) {
                            return self.fail_stack(&stack);
                        }
                    }
                }
            } else {
                let Some(done) = stack.pop() else {
                    break;
                };
                active.remove(&done.lit_idx);
                self.memo.insert((done.lit_idx, done.target_cid), true);
            }
        }
        true
    }

    fn fail_stack(&mut self, stack: &[ValFrame<'_>]) -> bool {
        for frame in stack {
            self.memo.insert((frame.lit_idx, frame.target_cid), false);
        }
        false
    }

    fn enter_pair(
        &mut self,
        lit_idx: LiteralArrayIdx,
        target_cid: ConstId,
        active: &mut HashSet<LiteralArrayIdx>,
    ) -> PairEntry<'a> {
        if let Some(&cached) = self.memo.get(&(lit_idx, target_cid)) {
            return PairEntry::Cached(cached);
        }
        let Some(elems) = self
            .fidelity
            .literal_arrays
            .get(lit_idx.index())
            .and_then(|la| la.elems.as_deref())
        else {
            self.memo.insert((lit_idx, target_cid), false);
            return PairEntry::Cached(false);
        };
        let Some(view) = self.module.consts.get(target_cid) else {
            self.memo.insert((lit_idx, target_cid), false);
            return PairEntry::Cached(false);
        };

        // Direct root `ConstView::TypedArrayLiteral` matching a 1-element `[Array*(...)]`.
        if elems.len() == 1
            && elems[0].is_typed_array()
            && matches!(view, ConstView::TypedArrayLiteral { .. })
        {
            let ok = self.scalar_or_typed_array_matches(&elems[0], target_cid);
            self.memo.insert((lit_idx, target_cid), ok);
            return PairEntry::Cached(ok);
        }

        let Some((cursor, child_len)) = ChildCursor::new(view) else {
            self.memo.insert((lit_idx, target_cid), false);
            return PairEntry::Cached(false);
        };
        if child_len != elems.len() {
            self.memo.insert((lit_idx, target_cid), false);
            return PairEntry::Cached(false);
        }
        if !active.insert(lit_idx) {
            return PairEntry::Cached(false);
        }
        PairEntry::Frame(ValFrame {
            lit_idx,
            target_cid,
            elems,
            cursor,
        })
    }

    fn scalar_or_typed_array_matches(&self, el: &FidelityLitElem, cid: ConstId) -> bool {
        let Some(view) = self.module.consts.get(cid) else {
            return false;
        };
        let wire_strings = &self.fidelity.wire_strings;
        let sym_table = &self.module.sym;
        let num_funcs = self.module.functions.len();
        match el {
            FidelityLitElem::Bool(b) => matches!(view, ConstView::Bool(x) if x == *b),
            FidelityLitElem::Integer8(b) => {
                matches!(view, ConstView::Int32(x) if x == u32::from(*b))
            }
            FidelityLitElem::Integer(n) => matches!(view, ConstView::Int32(x) if x == *n),
            FidelityLitElem::BigInt(n) => matches!(view, ConstView::Int64(x) if x == *n),
            FidelityLitElem::FloatBits(bits) => {
                matches!(view, ConstView::Float32(x) if x == *bits)
            }
            FidelityLitElem::DoubleBits(bits) => {
                matches!(view, ConstView::Number(x) if x == *bits)
            }
            FidelityLitElem::String(wt) => {
                matches!(view, ConstView::String(sym) if wt.matches_sym(wire_strings, sym_table, sym))
            }
            FidelityLitElem::EtsImplements { class, text } => match view {
                ConstView::String(sym) => {
                    text.matches_sym(wire_strings, sym_table, sym)
                        || class
                            .and_then(|cid| self.module.classes.get(cid.index()))
                            .is_some_and(|c| {
                                c.descriptor == sym && sym_table.to_mutf8_bytes(sym).is_some()
                            })
                }
                _ => false,
            },
            FidelityLitElem::Method { func, kind, .. } => {
                let Some(expected_fid) = *func else {
                    return false;
                };
                expected_fid.index() < num_funcs
                    && matches!(
                        view,
                        ConstView::MethodRef { func: actual_fid, kind: actual_kind }
                            if actual_fid == expected_fid && actual_kind == kind.expected_ir_kind()
                    )
            }
            FidelityLitElem::Accessor(_) => matches!(view, ConstView::AccessorPlaceholder),
            FidelityLitElem::MethodAffiliate(n) => {
                matches!(view, ConstView::MethodAffiliate(x) if x == *n)
            }
            FidelityLitElem::BuiltinTypeIndex(b) => {
                matches!(view, ConstView::Int32(x) if x == u32::from(*b))
            }
            FidelityLitElem::NullValue(_) => matches!(view, ConstView::Null),
            FidelityLitElem::ArrayU1(bs) => matches!(
                view,
                ConstView::TypedArrayLiteral { tag: TypedArrayTag::U1, items }
                    if items.len() == bs.len()
                        && items.iter().zip(bs.iter()).all(|(&ic, &b)| {
                            matches!(self.module.consts.get(ic), Some(ConstView::Bool(x)) if x == b)
                        })
            ),
            FidelityLitElem::ArrayU8(xs) => matches!(
                view,
                ConstView::TypedArrayLiteral { tag: TypedArrayTag::U8, items }
                    if items.len() == xs.len()
                        && items.iter().zip(xs.iter()).all(|(&ic, &x)| {
                            matches!(self.module.consts.get(ic), Some(ConstView::Int32(v)) if v == u32::from(x))
                        })
            ),
            FidelityLitElem::ArrayI8(xs) => matches!(
                view,
                ConstView::TypedArrayLiteral { tag: TypedArrayTag::I8, items }
                    if items.len() == xs.len()
                        && items.iter().zip(xs.iter()).all(|(&ic, &x)| {
                            matches!(self.module.consts.get(ic), Some(ConstView::Int32(v)) if v == (i32::from(x) as u32))
                        })
            ),
            FidelityLitElem::ArrayU16(xs) => matches!(
                view,
                ConstView::TypedArrayLiteral { tag: TypedArrayTag::U16, items }
                    if items.len() == xs.len()
                        && items.iter().zip(xs.iter()).all(|(&ic, &x)| {
                            matches!(self.module.consts.get(ic), Some(ConstView::Int32(v)) if v == u32::from(x))
                        })
            ),
            FidelityLitElem::ArrayI16(xs) => matches!(
                view,
                ConstView::TypedArrayLiteral { tag: TypedArrayTag::I16, items }
                    if items.len() == xs.len()
                        && items.iter().zip(xs.iter()).all(|(&ic, &x)| {
                            matches!(self.module.consts.get(ic), Some(ConstView::Int32(v)) if v == (i32::from(x) as u32))
                        })
            ),
            FidelityLitElem::ArrayU32(xs) => matches!(
                view,
                ConstView::TypedArrayLiteral { tag: TypedArrayTag::U32, items }
                    if items.len() == xs.len()
                        && items.iter().zip(xs.iter()).all(|(&ic, &x)| {
                            matches!(self.module.consts.get(ic), Some(ConstView::Int32(v)) if v == x)
                        })
            ),
            FidelityLitElem::ArrayI32(xs) => matches!(
                view,
                ConstView::TypedArrayLiteral { tag: TypedArrayTag::I32, items }
                    if items.len() == xs.len()
                        && items.iter().zip(xs.iter()).all(|(&ic, &x)| {
                            matches!(self.module.consts.get(ic), Some(ConstView::Int32(v)) if v == (x as u32))
                        })
            ),
            FidelityLitElem::ArrayU64(xs) => matches!(
                view,
                ConstView::TypedArrayLiteral { tag: TypedArrayTag::U64, items }
                    if items.len() == xs.len()
                        && items.iter().zip(xs.iter()).all(|(&ic, &x)| {
                            matches!(self.module.consts.get(ic), Some(ConstView::UInt64(v)) if v == x)
                        })
            ),
            FidelityLitElem::ArrayI64(xs) => matches!(
                view,
                ConstView::TypedArrayLiteral { tag: TypedArrayTag::I64, items }
                    if items.len() == xs.len()
                        && items.iter().zip(xs.iter()).all(|(&ic, &x)| {
                            matches!(self.module.consts.get(ic), Some(ConstView::Int64(v)) if v == x)
                        })
            ),
            FidelityLitElem::ArrayF32(bits) => matches!(
                view,
                ConstView::TypedArrayLiteral { tag: TypedArrayTag::F32, items }
                    if items.len() == bits.len()
                        && items.iter().zip(bits.iter()).all(|(&ic, &b)| {
                            matches!(self.module.consts.get(ic), Some(ConstView::Float32(v)) if v == b)
                        })
            ),
            FidelityLitElem::ArrayF64(bits) => matches!(
                view,
                ConstView::TypedArrayLiteral { tag: TypedArrayTag::F64, items }
                    if items.len() == bits.len()
                        && items.iter().zip(bits.iter()).all(|(&ic, &b)| {
                            matches!(self.module.consts.get(ic), Some(ConstView::Number(v)) if v == b)
                        })
            ),
            FidelityLitElem::ArrayString(texts) => matches!(
                view,
                ConstView::TypedArrayLiteral { tag: TypedArrayTag::String, items }
                    if items.len() == texts.len()
                        && items.iter().zip(texts.iter()).all(|(&ic, wt)| {
                            matches!(
                                self.module.consts.get(ic),
                                Some(ConstView::String(sym)) if wt.matches_sym(wire_strings, sym_table, sym)
                            )
                        })
            ),
            FidelityLitElem::NestedArray(_) | FidelityLitElem::NestedBufferIndex(_) => false,
        }
    }

    /// Pre-validate all surviving instruction occurrences in `fidelity.inst_occurrences`
    /// into a read-only `Sync` [`ValidOccurrences`] table.
    pub(crate) fn build_valid_occurrences(&mut self) -> ValidOccurrences {
        if self.fidelity.inst_occurrences.is_empty() {
            return ValidOccurrences::default();
        }
        let block_owner = build_block_owner_table(self.module);
        let mut entries = Vec::new();
        for occ in &self.fidelity.inst_occurrences {
            let Some(inst) = self.module.inst(occ.inst) else {
                continue;
            };
            if block_owner.get(inst.block.index()).copied() != Some(occ.func.raw()) {
                continue;
            }
            let Some((cur_kind, cur_cid)) = extract_lit_op_const(&inst.op) else {
                continue;
            };
            if cur_kind == occ.op_kind && self.validate_pair(occ.orig_idx, cur_cid) {
                entries.push(InstLitOccurrence {
                    lifted_const: cur_cid,
                    ..*occ
                });
            }
        }
        ValidOccurrences { entries }
    }

    pub(crate) fn inline_elems_match_const(
        &mut self,
        elems: &[FidelityLitElem],
        cid: ConstId,
    ) -> bool {
        let Some(ConstView::ArrayLiteral(items)) = self.module.consts.get(cid) else {
            return false;
        };
        if items.len() != elems.len() {
            return false;
        }
        for (el, &item_cid) in elems.iter().zip(items.iter()) {
            let ok = match el {
                FidelityLitElem::NestedArray(child_orig)
                | FidelityLitElem::NestedBufferIndex(child_orig) => {
                    self.validate_pair(*child_orig, item_cid)
                }
                other => self.scalar_or_typed_array_matches(other, item_cid),
            };
            if !ok {
                return false;
            }
        }
        true
    }
}

enum PairEntry<'a> {
    Cached(bool),
    Frame(ValFrame<'a>),
}

fn build_block_owner_table(module: &Module) -> Vec<u32> {
    let mut block_owner = vec![u32::MAX; module.blocks.len()];
    for (fi, fd) in module.functions.iter().enumerate() {
        let Ok(fi_u32) = u32::try_from(fi) else {
            break;
        };
        if fi_u32 == u32::MAX {
            break;
        }
        for &bid in &fd.blocks {
            if let Some(slot) = block_owner.get_mut(bid.index()) {
                *slot = fi_u32;
            }
        }
    }
    block_owner
}

// ---------------------------------------------------------------------------
// Iterative Standalone `lower_lossless` Literal-Template Materializer
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum NestedLitKind {
    Array,
    BufferIndex,
}

struct LosslessMatFrame<'a> {
    orig_idx: LiteralArrayIdx,
    source_offset: Option<u32>,
    parent_edge: Option<NestedLitKind>,
    elems: &'a [FidelityLitElem],
    pos: usize,
    built: Vec<LiteralValue>,
}

/// Per-`orig_idx` literal-array materializer for standalone [`crate::lower_lossless`],
/// preserving duplicate literal arrays, `source_offset`s, wire tags, and
/// `LiteralArray` vs `LiteralBufferIndex` edges (`O(1)` native stack).
pub(crate) struct LosslessLitMaterializer {
    orig_to_out: Vec<Option<Option<LiteralArrayIdx>>>,
}

impl LosslessLitMaterializer {
    pub(crate) fn new(num_orig_lits: usize) -> Self {
        Self {
            orig_to_out: vec![None; num_orig_lits],
        }
    }

    pub(crate) fn materialize_orig(
        &mut self,
        root_orig: LiteralArrayIdx,
        fidelity: &AbcFidelity,
        strings: &mut StringPool,
        literal_arrays: &mut Vec<LiteralArray>,
        class_desc_sids: &[StringId],
        func_to_method_idx: &[MethodIdx],
    ) -> Option<LiteralArrayIdx> {
        if let Some(Some(cached)) = self.orig_to_out.get(root_orig.index()).copied() {
            return cached;
        }
        let root_tpl = fidelity.literal_arrays.get(root_orig.index())?;
        let root_elems = root_tpl.elems.as_deref()?;

        let mut active: HashSet<LiteralArrayIdx> = HashSet::new();
        active.insert(root_orig);
        let mut stack = vec![LosslessMatFrame {
            orig_idx: root_orig,
            source_offset: root_tpl.source_offset,
            parent_edge: None,
            elems: root_elems,
            pos: 0,
            built: Vec::with_capacity(root_elems.len()),
        }];

        'outer: while let Some(mut frame) = stack.pop() {
            while frame.pos < frame.elems.len() {
                let el = &frame.elems[frame.pos];
                frame.pos += 1;

                let nested = match el {
                    FidelityLitElem::NestedArray(child) => Some((*child, NestedLitKind::Array)),
                    FidelityLitElem::NestedBufferIndex(child) => {
                        Some((*child, NestedLitKind::BufferIndex))
                    }
                    _ => None,
                };

                if let Some((child_orig, edge_kind)) = nested {
                    if let Some(Some(cached_opt)) =
                        self.orig_to_out.get(child_orig.index()).copied()
                    {
                        let Some(child_out) = cached_opt else {
                            return self.abort_orig_stack(frame, stack);
                        };
                        frame.built.push(match edge_kind {
                            NestedLitKind::Array => LiteralValue::LiteralArray(child_out),
                            NestedLitKind::BufferIndex => {
                                LiteralValue::LiteralBufferIndex(child_out)
                            }
                        });
                        continue;
                    }
                    if !active.insert(child_orig) {
                        return self.abort_orig_stack(frame, stack);
                    }
                    let Some(child_tpl) = fidelity.literal_arrays.get(child_orig.index()) else {
                        return self.abort_orig_stack(frame, stack);
                    };
                    let Some(child_elems) = child_tpl.elems.as_deref() else {
                        return self.abort_orig_stack(frame, stack);
                    };
                    stack.push(frame);
                    stack.push(LosslessMatFrame {
                        orig_idx: child_orig,
                        source_offset: child_tpl.source_offset,
                        parent_edge: Some(edge_kind),
                        elems: child_elems,
                        pos: 0,
                        built: Vec::with_capacity(child_elems.len()),
                    });
                    continue 'outer;
                }

                let mut no_nested =
                    |_s: &mut StringPool, _o: LiteralArrayIdx| -> Option<LiteralArrayIdx> { None };
                let Some(lv) = materialize_fidelity_lit_elem_direct(
                    el,
                    &fidelity.wire_strings,
                    strings,
                    class_desc_sids,
                    func_to_method_idx,
                    &mut no_nested,
                ) else {
                    return self.abort_orig_stack(frame, stack);
                };
                frame.built.push(lv);
            }

            active.remove(&frame.orig_idx);
            let Ok(out_raw) = u32::try_from(literal_arrays.len()) else {
                return self.abort_orig_stack(frame, stack);
            };
            let out_idx = LiteralArrayIdx(out_raw);
            literal_arrays.push(LiteralArray {
                source_offset: frame.source_offset,
                values: frame.built,
            });
            if let Some(slot) = self.orig_to_out.get_mut(frame.orig_idx.index()) {
                *slot = Some(Some(out_idx));
            }
            if let Some(parent) = stack.last_mut() {
                let lv = match frame.parent_edge.unwrap_or(NestedLitKind::Array) {
                    NestedLitKind::Array => LiteralValue::LiteralArray(out_idx),
                    NestedLitKind::BufferIndex => LiteralValue::LiteralBufferIndex(out_idx),
                };
                parent.built.push(lv);
            } else {
                return Some(out_idx);
            }
        }
        None
    }

    fn abort_orig_stack(
        &mut self,
        cur: LosslessMatFrame<'_>,
        stack: Vec<LosslessMatFrame<'_>>,
    ) -> Option<LiteralArrayIdx> {
        if let Some(slot) = self.orig_to_out.get_mut(cur.orig_idx.index()) {
            *slot = Some(None);
        }
        for f in stack {
            if let Some(slot) = self.orig_to_out.get_mut(f.orig_idx.index()) {
                *slot = Some(None);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_string_arena_handle_for_sid_enforces_original_wire_len_after_fallback_intern() {
        let mut pool = StringPool::new();
        let s0 = pool.get_or_intern("alpha");
        let s1 = pool.get_or_intern("beta");
        let orig_len = pool.len() as u32;
        let mut arena = WireStringArena::from_pool(&pool);

        let fb = arena
            .intern_fallback_bytes(b"<synthesized-fallback>")
            .expect("fallback handle");
        assert_eq!(
            fb.as_mutf8_bytes(&arena),
            Some(&b"<synthesized-fallback>"[..])
        );
        assert!(arena.handle_for_sid(s0).is_some());
        assert!(arena.handle_for_sid(s1).is_some());
        assert_eq!(
            arena.handle_for_sid(StringId::new(orig_len)),
            None,
            "dangling wire StringId(orig_pool_len) must not alias synthesized fallback WireText"
        );
    }

    #[test]
    fn compute_valid_wire_lits_rejects_dangling_uncaptured_and_cyclic_subgraphs() {
        let lits = vec![
            // 0: valid leaf
            FidelityLiteralArray {
                source_offset: None,
                elems: Some(vec![FidelityLitElem::Integer8(1)]),
            },
            // 1: valid DAG node referencing 0 twice
            FidelityLiteralArray {
                source_offset: None,
                elems: Some(vec![
                    FidelityLitElem::NestedArray(LiteralArrayIdx(0)),
                    FidelityLitElem::NestedBufferIndex(LiteralArrayIdx(0)),
                ]),
            },
            // 2: out-of-bounds child
            FidelityLiteralArray {
                source_offset: None,
                elems: Some(vec![FidelityLitElem::NestedArray(LiteralArrayIdx(99))]),
            },
            // 3: transitive parent of 2 -> invalid
            FidelityLiteralArray {
                source_offset: None,
                elems: Some(vec![FidelityLitElem::NestedBufferIndex(LiteralArrayIdx(2))]),
            },
            // 4 <-> 5: mutual cycle -> both invalid
            FidelityLiteralArray {
                source_offset: None,
                elems: Some(vec![FidelityLitElem::NestedArray(LiteralArrayIdx(5))]),
            },
            FidelityLiteralArray {
                source_offset: None,
                elems: Some(vec![FidelityLitElem::NestedArray(LiteralArrayIdx(4))]),
            },
            // 6: uncaptured (`elems: None`)
            FidelityLiteralArray {
                source_offset: None,
                elems: None,
            },
        ];
        assert_eq!(
            compute_valid_wire_lits(&lits),
            vec![true, true, false, false, false, false, false]
        );
    }
}
