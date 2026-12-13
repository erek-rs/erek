//! Programmatic Safe Rust static `.abc` (`static_core` / ArkTS 1.2) container
//! builder for hermetic L1 test synthesis (`#69`).
//!
//! [`StaticAbcBuilder`] constructs valid, Adler-32-checksummed `0.1.0.7`
//! (`72B` header, default), `0.0.0.6` (`72B` header), and `0.0.0.5` (`64B`
//! header) static `.abc` byte buffers without external toolchains or binary
//! test fixtures.

#![forbid(unsafe_code)]

use std::collections::HashMap;

use crate::error::Error;
use crate::file::adler32_abc;
use crate::isa::{
    EntityId, STATIC_SOURCE_LANG_ETS, STATIC_TYPE_ID_F32, STATIC_TYPE_ID_F64, STATIC_TYPE_ID_I8,
    STATIC_TYPE_ID_I16, STATIC_TYPE_ID_I32, STATIC_TYPE_ID_I64, STATIC_TYPE_ID_REFERENCE,
    STATIC_TYPE_ID_TAGGED, STATIC_TYPE_ID_U1, STATIC_TYPE_ID_U8, STATIC_TYPE_ID_U16,
    STATIC_TYPE_ID_U32, STATIC_TYPE_ID_U64, STATIC_TYPE_ID_VOID, STATIC_VERSION_BYTES,
    StaticBytecode, StaticEntityKind, Version, encode_static, relocate_static_entity_id,
};
use crate::string_pool::mutf8_encode_cow;
use crate::types::{AccessFlags, AnnotationValueType as AVT, Dialect, SourceLang};

const MAGIC: [u8; 8] = *b"PANDA\0\0\0";
const STATIC_V5_HEADER_SIZE: usize = 64;
const STATIC_V6_V7_HEADER_SIZE: usize = 72;
const PRIMITIVE_CLASS_IDX_COUNT: u32 = 12;

/// Handle to an interned MUTF-8 `StringItem` in [`StaticAbcBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StaticStringId(u32);

impl StaticStringId {
    /// Raw 0-based string index inside the builder.
    #[inline]
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self.0
    }

    /// Symbolic [`EntityId`] for [`StaticEntityKind::StringId`] operands in
    /// [`StaticAbcBuilder::method_set_body`].
    ///
    /// During [`StaticAbcBuilder::finalize`], `StringId` operand slots carrying
    /// a builder string index are relocated automatically to the final
    /// `StringItem` file byte offset.
    #[inline]
    #[must_use]
    pub const fn entity_id(self) -> EntityId {
        EntityId(self.0)
    }
}

/// Handle to a defined or external class/type in [`StaticAbcBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StaticClassId(u32);

impl StaticClassId {
    /// Raw 0-based class index inside the builder.
    #[inline]
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self.0
    }

    /// `u32` index in the file-wide `RegionHeader::class_idx` table (after the
    /// 12 primitive field-type entries `0x00..=0x0b`).
    #[inline]
    #[must_use]
    pub const fn region_index(self) -> u32 {
        PRIMITIVE_CLASS_IDX_COUNT + self.0
    }

    /// [`EntityId`] for [`StaticEntityKind::TypeId`] bytecode operands
    /// (`newobj`, `initobj*`, `newarr`, `checkcast`, `isinstance`, `lda.type`).
    #[inline]
    #[must_use]
    pub const fn entity_id(self) -> EntityId {
        EntityId(self.region_index())
    }
}

/// Handle to a `ProtoItem` signature in [`StaticAbcBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StaticProtoId(u32);

impl StaticProtoId {
    /// Raw 0-based prototype index in `RegionHeader::proto_idx`.
    #[inline]
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self.0
    }
}

/// Handle to a defined or external field in [`StaticAbcBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StaticFieldId(u32);

impl StaticFieldId {
    /// Raw 0-based field index in `RegionHeader::field_idx`.
    #[inline]
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self.0
    }

    /// [`EntityId`] for [`StaticEntityKind::FieldId`] bytecode operands
    /// (`ldobj*`, `stobj*`, `ldstatic*`, `ststatic*`, `ets.{ld,st}obj.name*`).
    #[inline]
    #[must_use]
    pub const fn entity_id(self) -> EntityId {
        EntityId(self.0)
    }
}

/// Handle to a defined or external method in [`StaticAbcBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StaticMethodId(u32);

impl StaticMethodId {
    /// Raw 0-based method index in `RegionHeader::method_idx`.
    #[inline]
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self.0
    }

    /// [`EntityId`] for [`StaticEntityKind::MethodId`] bytecode operands
    /// (`call*`, `call.virt*`, `initobj*`, `ets.call.name*`).
    #[inline]
    #[must_use]
    pub const fn entity_id(self) -> EntityId {
        EntityId(self.0)
    }
}

/// Handle to a top-level `LiteralArrayItem` in [`StaticAbcBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StaticLiteralArrayId(u32);

impl StaticLiteralArrayId {
    /// Raw 0-based index in the header `literalarray_idx` table.
    #[inline]
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self.0
    }

    /// [`EntityId`] for [`StaticEntityKind::LiteralarrayId`] bytecode operands
    /// (`lda.const`).
    #[inline]
    #[must_use]
    pub const fn entity_id(self) -> EntityId {
        EntityId(self.0)
    }
}

/// Handle to an `AnnotationItem` in [`StaticAbcBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StaticAnnotationId(u32);

impl StaticAnnotationId {
    /// Raw 0-based annotation index inside the builder.
    #[inline]
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self.0
    }
}

/// Static value or reference type used in [`StaticAbcBuilder`] prototypes,
/// field declarations, and [`StaticEntityKind::TypeId`] operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticType {
    Void,
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
    I64,
    U64,
    /// `static_core` `any` / `tagged` (`Proto` shorty `0x0d`, field encoding `0x0b`).
    Tagged,
    /// Class or array reference (`Proto` shorty `0x0e`, field `class_off`).
    Reference(StaticClassId),
}

impl StaticType {
    /// `RegionHeader::class_idx` [`EntityId`] for non-`Void` types.
    #[inline]
    #[must_use]
    pub const fn entity_id(self) -> Option<EntityId> {
        match self {
            Self::Void => None,
            Self::Bool => Some(EntityId(0)),
            Self::I8 => Some(EntityId(1)),
            Self::U8 => Some(EntityId(2)),
            Self::I16 => Some(EntityId(3)),
            Self::U16 => Some(EntityId(4)),
            Self::I32 => Some(EntityId(5)),
            Self::U32 => Some(EntityId(6)),
            Self::F32 => Some(EntityId(7)),
            Self::F64 => Some(EntityId(8)),
            Self::I64 => Some(EntityId(9)),
            Self::U64 => Some(EntityId(10)),
            Self::Tagged => Some(EntityId(11)),
            Self::Reference(cls) => Some(cls.entity_id()),
        }
    }

    #[inline]
    const fn proto_shorty_code(self) -> u8 {
        match self {
            Self::Void => STATIC_TYPE_ID_VOID,
            Self::Bool => STATIC_TYPE_ID_U1,
            Self::I8 => STATIC_TYPE_ID_I8,
            Self::U8 => STATIC_TYPE_ID_U8,
            Self::I16 => STATIC_TYPE_ID_I16,
            Self::U16 => STATIC_TYPE_ID_U16,
            Self::I32 => STATIC_TYPE_ID_I32,
            Self::U32 => STATIC_TYPE_ID_U32,
            Self::F32 => STATIC_TYPE_ID_F32,
            Self::F64 => STATIC_TYPE_ID_F64,
            Self::I64 => STATIC_TYPE_ID_I64,
            Self::U64 => STATIC_TYPE_ID_U64,
            Self::Tagged => STATIC_TYPE_ID_TAGGED,
            Self::Reference(_) => STATIC_TYPE_ID_REFERENCE,
        }
    }
}

/// Initial value encoded on a defined static `FieldItem`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StaticFieldInit {
    /// `FieldTag::INT_VALUE (0x01)` signed `SLEB128` integer.
    I32(i32),
    /// `FieldTag::VALUE (0x02)` inline 32-bit unsigned word.
    InlineU32(u32),
    /// `FieldTag::VALUE (0x02)` indirect 8-byte signed 64-bit integer item.
    I64(i64),
    /// `FieldTag::VALUE (0x02)` indirect 8-byte unsigned 64-bit integer item.
    U64(u64),
    /// `FieldTag::VALUE (0x02)` inline IEEE-754 `f32` bits.
    F32(f32),
    /// `FieldTag::VALUE (0x02)` indirect 8-byte IEEE-754 `f64` item.
    F64(f64),
    /// `FieldTag::VALUE (0x02)` `StringItem` file offset (`Lstd/core/String;`).
    String(StaticStringId),
    /// `FieldTag::VALUE (0x02)` `LiteralArrayItem` file offset (`[...` array).
    LiteralArray(StaticLiteralArrayId),
}

/// Single tagged entry inside a heterogeneous static `LiteralArrayItem`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StaticLiteralElem {
    TagValue(u8),
    Bool(bool),
    I32(i32),
    U32(u32),
    F32(f32),
    F64(f64),
    String(StaticStringId),
    /// `static_core` `LiteralTag::BIGINT = 0x06` (`8` bytes).
    BigInt(i64),
    /// `static_core` `LiteralTag::METHOD = 0x07`.
    Method(StaticMethodId),
    /// `static_core` `LiteralTag::GENERATORMETHOD = 0x08`.
    GeneratorMethod(StaticMethodId),
    /// `static_core` `LiteralTag::ACCESSOR = 0x09`.
    Accessor(u8),
    /// `static_core` `LiteralTag::METHODAFFILIATE = 0x0a`.
    MethodAffiliate(u16),
    /// `static_core` `LiteralTag::ASYNCGENERATORMETHOD = 0x17`.
    AsyncGeneratorMethod(StaticMethodId),
    /// `static_core` `LiteralTag::ASYNCMETHOD = 0x18`.
    AsyncMethod(StaticMethodId),
    /// `static_core` `LiteralTag::LITERALARRAY = 0x19`.
    LiteralArray(StaticLiteralArrayId),
    /// `static_core` `LiteralTag::NULLVALUE = 0xff`.
    NullValue(u8),
}

/// Homogeneous typed static `LiteralArrayItem` (`LiteralTag::ARRAY_*`, `0x0b..=0x16`).
#[derive(Clone, Debug, PartialEq)]
pub enum StaticTypedArray {
    U1(Vec<bool>),
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    String(Vec<StaticStringId>),
}

/// Element value inside a static `AnnotationItem`.
#[derive(Clone, Debug, PartialEq)]
pub enum StaticAnnotationValue {
    Bool(bool),
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    String(StaticStringId),
    Record(StaticClassId),
    Method(StaticMethodId),
    Enum(StaticFieldId),
    Annotation(StaticAnnotationId),
    LiteralArray(StaticLiteralArrayId),
    /// Untyped empty annotation array (`tag = b'H'` / `TypeId::VOID`, `count = 0`).
    EmptyArray,
    I32Array(Vec<i32>),
    StringArray(Vec<StaticStringId>),
    RecordArray(Vec<StaticClassId>),
}

/// Named element of an `AnnotationItem`.
#[derive(Clone, Debug, PartialEq)]
pub struct StaticAnnotationElem {
    pub name: StaticStringId,
    pub value: StaticAnnotationValue,
}

/// Catch handler specified by 0-based instruction indices `[handler_insn..end_insn)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticCatchDef {
    /// Exception class handle, or `None` for `.catchall`.
    pub type_class: Option<StaticClassId>,
    /// Handler entry instruction index.
    pub handler_insn: u32,
    /// Exclusive end instruction index of the handler (`<= insn_count`; used to
    /// compute byte `code_size`).
    pub end_insn: u32,
}

/// Try block specified by 0-based instruction indices `[start_insn..end_insn)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticTryDef {
    pub start_insn: u32,
    pub end_insn: u32,
    pub catches: Vec<StaticCatchDef>,
}

/// Raw byte-PC catch handler for low-level or boundary/corrupt container tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticRawCatchDef {
    pub type_class: Option<StaticClassId>,
    pub handler_pc: u32,
    pub code_size: u32,
}

/// Local variable scope entry for [`StaticMethodDebugDef`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticDebugLocalDef {
    pub reg: i32,
    pub name: StaticStringId,
    pub type_name: StaticStringId,
    pub type_signature: Option<StaticStringId>,
    pub start_insn: u32,
    pub end_insn: u32,
}

/// Optional DWARF / `LineNumberProgram` debug info attached to a defined method.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StaticMethodDebugDef {
    pub line_start: u32,
    pub source_file: Option<StaticStringId>,
    pub source_code: Option<StaticStringId>,
    pub param_names: Vec<StaticStringId>,
    /// Additional `(insn_index, line)` rows emitted after `(0, line_start)`.
    pub lines: Vec<(u32, u32)>,
    /// `(insn_index, column)` entries.
    pub columns: Vec<(u32, u32)>,
    /// Local variable scopes `[start_insn..end_insn)`.
    pub locals: Vec<StaticDebugLocalDef>,
}

#[derive(Clone, Copy)]
enum StagedSourceLang {
    None,
    Typed(SourceLang),
    Raw(u8),
}

impl StagedSourceLang {
    #[inline]
    fn resolve(self) -> Result<Option<u8>, Error> {
        match self {
            Self::None => Ok(None),
            Self::Typed(lang) => encode_static_source_lang(lang).map(Some),
            Self::Raw(raw) => Ok(Some(raw)),
        }
    }
}

#[derive(Clone)]
struct ClassDef {
    descriptor: String,
    is_external: bool,
    in_header_class_idx: bool,
    super_class: Option<StaticClassId>,
    access_flags: AccessFlags,
    interfaces: Vec<StaticClassId>,
    source_lang: StagedSourceLang,
    source_file: Option<StaticStringId>,
    fields: Vec<StaticFieldId>,
    methods: Vec<StaticMethodId>,
    annotations: Vec<StaticAnnotationId>,
    runtime_annotations: Vec<StaticAnnotationId>,
    type_annotations: Vec<StaticAnnotationId>,
    runtime_type_annotations: Vec<StaticAnnotationId>,
}

#[derive(Clone)]
struct ProtoDef {
    return_type: StaticType,
    arg_types: Vec<StaticType>,
}

#[derive(Clone)]
struct FieldDef {
    owner: StaticClassId,
    name: StaticStringId,
    field_type: StaticType,
    access_flags: AccessFlags,
    is_external: bool,
    initial_value: Option<StaticFieldInit>,
    annotations: Vec<StaticAnnotationId>,
    runtime_annotations: Vec<StaticAnnotationId>,
}

#[derive(Clone)]
enum StagedCodeBody {
    Encoded {
        num_vregs: u32,
        num_args: u32,
        bytes: Vec<u8>,
        insn_offsets: Vec<u32>,
        string_relocs: Vec<(u32, u32, StaticStringId)>,
    },
    Raw {
        num_vregs: u32,
        num_args: u32,
        bytes: Vec<u8>,
    },
}

#[derive(Clone)]
enum StagedTryBlock {
    Insn(StaticTryDef),
    Raw {
        start_pc: u32,
        length: u32,
        catches: Vec<StaticRawCatchDef>,
    },
}

#[derive(Clone)]
struct MethodDef {
    owner: StaticClassId,
    proto: StaticProtoId,
    name: StaticStringId,
    access_flags: AccessFlags,
    is_external: bool,
    source_lang: StagedSourceLang,
    body: Option<StagedCodeBody>,
    try_blocks: Vec<StagedTryBlock>,
    debug_info: Option<StaticMethodDebugDef>,
    annotations: Vec<StaticAnnotationId>,
    runtime_annotations: Vec<StaticAnnotationId>,
    type_annotations: Vec<StaticAnnotationId>,
    runtime_type_annotations: Vec<StaticAnnotationId>,
    param_annotations: Vec<Vec<StaticAnnotationId>>,
    runtime_param_annotations: Vec<Vec<StaticAnnotationId>>,
}

#[derive(Clone)]
enum LiteralArrayDef {
    Tagged(Vec<StaticLiteralElem>),
    Typed {
        array: StaticTypedArray,
        compact: bool,
    },
}

#[derive(Clone)]
struct AnnotationDef {
    class: StaticClassId,
    elements: Vec<StaticAnnotationElem>,
}

#[derive(Clone, Copy)]
enum PatchTarget {
    Class(StaticClassId),
    Field(StaticFieldId),
    Method(StaticMethodId),
    LiteralArray(StaticLiteralArrayId),
    Annotation(StaticAnnotationId),
}

#[derive(Clone, Copy)]
struct PatchU32 {
    at: usize,
    target: PatchTarget,
}

/// Programmatic builder for static (`0.0.0.5`, `0.0.0.6`, `0.1.0.7`) `.abc`
/// containers (`#69`).
pub struct StaticAbcBuilder {
    version: Version,
    quickened_flag: u32,
    strings: Vec<String>,
    string_lookup: HashMap<String, StaticStringId>,
    classes: Vec<ClassDef>,
    protos: Vec<ProtoDef>,
    fields: Vec<FieldDef>,
    methods: Vec<MethodDef>,
    literal_arrays: Vec<LiteralArrayDef>,
    annotations: Vec<AnnotationDef>,
    exported_classes: Vec<StaticClassId>,
    export_metadata: Option<Vec<u8>>,
}

impl Default for StaticAbcBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl StaticAbcBuilder {
    /// Create a new static `.abc` builder targeting `0.1.0.7` (`72B` header).
    #[must_use]
    pub fn new() -> Self {
        let [maj, min, pat, bld] = STATIC_VERSION_BYTES;
        Self {
            version: Version::new(maj, min, pat, bld),
            quickened_flag: 0,
            strings: Vec::new(),
            string_lookup: HashMap::new(),
            classes: Vec::new(),
            protos: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            literal_arrays: Vec::new(),
            annotations: Vec::new(),
            exported_classes: Vec::new(),
            export_metadata: None,
        }
    }

    /// Create a new static `.abc` builder targeting an explicit static version
    /// (`0.0.0.5`, `0.0.0.6`, or `0.1.0.7`).
    #[must_use]
    pub fn with_version(version: Version) -> Self {
        let mut b = Self::new();
        b.version = version;
        b
    }

    /// Configure the emitted static `.abc` header version (`0.0.0.5`, `0.0.0.6`,
    /// or `0.1.0.7`).
    pub fn set_version(&mut self, version: Version) -> &mut Self {
        self.version = version;
        self
    }

    /// Configure the static header `quickened_flag` word at `+0x1c` (default `0`).
    pub fn set_quickened_flag(&mut self, quickened_flag: u32) -> &mut Self {
        self.quickened_flag = quickened_flag;
        self
    }

    /// Intern (deduplicated in insertion order) a UTF-8 string into the
    /// container's `StringItem` section.
    pub fn intern_string(&mut self, text: &str) -> StaticStringId {
        if let Some(&existing) = self.string_lookup.get(text) {
            return existing;
        }
        let id = StaticStringId(self.strings.len() as u32);
        let owned = text.to_owned();
        self.strings.push(owned.clone());
        self.string_lookup.insert(owned, id);
        id
    }

    /// Add a defined (`is_external = false`) class/record with default
    /// `SourceLang::ArkTs` (`STATIC_SOURCE_LANG_ETS = 5`).
    pub fn add_class(&mut self, descriptor: &str, access_flags: AccessFlags) -> StaticClassId {
        let id = StaticClassId(self.classes.len() as u32);
        self.classes.push(ClassDef {
            descriptor: descriptor.to_owned(),
            is_external: false,
            in_header_class_idx: true,
            super_class: None,
            access_flags,
            interfaces: Vec::new(),
            source_lang: StagedSourceLang::Typed(SourceLang::ArkTs),
            source_file: None,
            fields: Vec::new(),
            methods: Vec::new(),
            annotations: Vec::new(),
            runtime_annotations: Vec::new(),
            type_annotations: Vec::new(),
            runtime_type_annotations: Vec::new(),
        });
        id
    }

    /// Add an external (`ForeignClassItem`) class/type (e.g. `"Lstd/core/Object;"`,
    /// `"Lstd/core/String;"`, `"[I"`) listed in both `header.class_idx` and
    /// `RegionHeader::class_idx`.
    pub fn add_external_class(&mut self, descriptor: &str) -> StaticClassId {
        self.add_external_class_with_visibility(descriptor, true)
    }

    /// Add an external (`ForeignClassItem`) class/type referenced only via
    /// `RegionHeader::class_idx` (omitted from top-level `header.class_idx`).
    pub fn add_region_only_external_class(&mut self, descriptor: &str) -> StaticClassId {
        self.add_external_class_with_visibility(descriptor, false)
    }

    fn add_external_class_with_visibility(
        &mut self,
        descriptor: &str,
        in_header_class_idx: bool,
    ) -> StaticClassId {
        let id = StaticClassId(self.classes.len() as u32);
        self.classes.push(ClassDef {
            descriptor: descriptor.to_owned(),
            is_external: true,
            in_header_class_idx,
            super_class: None,
            access_flags: AccessFlags::empty(),
            interfaces: Vec::new(),
            source_lang: StagedSourceLang::None,
            source_file: None,
            fields: Vec::new(),
            methods: Vec::new(),
            annotations: Vec::new(),
            runtime_annotations: Vec::new(),
            type_annotations: Vec::new(),
            runtime_type_annotations: Vec::new(),
        });
        id
    }

    /// Set the superclass of a defined class.
    pub fn class_set_super(&mut self, class: StaticClassId, super_class: StaticClassId) {
        if let Some(cls) = self.classes.get_mut(class.0 as usize) {
            cls.super_class = Some(super_class);
        }
    }

    /// Append an implemented interface to a defined class.
    pub fn class_add_interface(&mut self, class: StaticClassId, iface: StaticClassId) {
        if let Some(cls) = self.classes.get_mut(class.0 as usize) {
            cls.interfaces.push(iface);
        }
    }

    /// Override a defined class's `SourceLang` tag (`SourceLang::ArkTs` -> `5`,
    /// `SourceLang::PandaAssembly` -> `1`, `SourceLang::EcmaScript` -> `0`;
    /// dynamic-only `JavaScript` / `TypeScript` are rejected during [`Self::finalize`]).
    pub fn class_set_source_lang(&mut self, class: StaticClassId, lang: Option<SourceLang>) {
        if let Some(cls) = self.classes.get_mut(class.0 as usize) {
            cls.source_lang = match lang {
                Some(l) => StagedSourceLang::Typed(l),
                None => StagedSourceLang::None,
            };
        }
    }

    /// Override a defined class's raw `ClassTag::SOURCE_LANG` wire byte (useful
    /// for testing unknown language recovery in `Strict` vs `Forensic` mode).
    pub fn class_set_raw_source_lang(&mut self, class: StaticClassId, raw_lang: Option<u8>) {
        if let Some(cls) = self.classes.get_mut(class.0 as usize) {
            cls.source_lang = match raw_lang {
                Some(raw) => StagedSourceLang::Raw(raw),
                None => StagedSourceLang::None,
            };
        }
    }

    /// Set `ClassTag::SOURCE_FILE` on a defined class.
    pub fn class_set_source_file(&mut self, class: StaticClassId, source_file: StaticStringId) {
        if let Some(cls) = self.classes.get_mut(class.0 as usize) {
            cls.source_file = Some(source_file);
        }
    }

    /// Attach a compile-time `AnnotationItem` (`ClassTag::ANNOTATION`) to `class`.
    pub fn class_add_annotation(&mut self, class: StaticClassId, ann: StaticAnnotationId) {
        if let Some(cls) = self.classes.get_mut(class.0 as usize) {
            cls.annotations.push(ann);
        }
    }

    /// Attach a runtime `AnnotationItem` (`ClassTag::RUNTIME_ANNOTATION`) to `class`.
    pub fn class_add_runtime_annotation(&mut self, class: StaticClassId, ann: StaticAnnotationId) {
        if let Some(cls) = self.classes.get_mut(class.0 as usize) {
            cls.runtime_annotations.push(ann);
        }
    }

    /// Attach a compile-time type `AnnotationItem` (`ClassTag::TYPE_ANNOTATION`) to `class`.
    pub fn class_add_type_annotation(&mut self, class: StaticClassId, ann: StaticAnnotationId) {
        if let Some(cls) = self.classes.get_mut(class.0 as usize) {
            cls.type_annotations.push(ann);
        }
    }

    /// Attach a runtime type `AnnotationItem` (`ClassTag::RUNTIME_TYPE_ANNOTATION`) to `class`.
    pub fn class_add_runtime_type_annotation(
        &mut self,
        class: StaticClassId,
        ann: StaticAnnotationId,
    ) {
        if let Some(cls) = self.classes.get_mut(class.0 as usize) {
            cls.runtime_type_annotations.push(ann);
        }
    }

    /// Register `class` in the static export table (`0.0.0.6` / `0.1.0.7`).
    pub fn add_exported_class(&mut self, class: StaticClassId) {
        self.exported_classes.push(class);
    }

    /// Set an optional `0.1.0.7` export metadata blob (`has_metadata = 1`).
    ///
    /// Matching upstream `static_core/libarkfile/file_item_container.cpp`
    /// (`MetadataItem::Alignment() == 1`), `metadata` is emitted verbatim with
    /// zero trailing alignment padding.
    pub fn set_export_metadata(&mut self, metadata: Vec<u8>) {
        self.export_metadata = Some(metadata);
    }

    /// Create a static `ProtoItem` using `static_core` shorty codes
    /// (`TAGGED = 0x0d`, `REFERENCE = 0x0e`).
    pub fn add_proto(
        &mut self,
        return_type: StaticType,
        arg_types: &[StaticType],
    ) -> StaticProtoId {
        let id = StaticProtoId(self.protos.len() as u32);
        self.protos.push(ProtoDef {
            return_type,
            arg_types: arg_types.to_vec(),
        });
        id
    }

    /// Add a defined field to a non-external `owner` class.
    pub fn add_field(
        &mut self,
        owner: StaticClassId,
        name: &str,
        field_type: StaticType,
        access_flags: AccessFlags,
        initial_value: Option<StaticFieldInit>,
    ) -> StaticFieldId {
        let name_id = self.intern_string(name);
        let id = StaticFieldId(self.fields.len() as u32);
        self.fields.push(FieldDef {
            owner,
            name: name_id,
            field_type,
            access_flags,
            is_external: false,
            initial_value,
            annotations: Vec::new(),
            runtime_annotations: Vec::new(),
        });
        if let Some(cls) = self.classes.get_mut(owner.0 as usize) {
            cls.fields.push(id);
        }
        id
    }

    /// Add an external (`ForeignFieldItem`) field to `owner` inside the
    /// container's `foreign` section (`class_idx`, `type_idx`, `name_off`,
    /// `access_flags: uleb128`).
    pub fn add_external_field(
        &mut self,
        owner: StaticClassId,
        name: &str,
        field_type: StaticType,
        access_flags: AccessFlags,
    ) -> StaticFieldId {
        let name_id = self.intern_string(name);
        let id = StaticFieldId(self.fields.len() as u32);
        self.fields.push(FieldDef {
            owner,
            name: name_id,
            field_type,
            access_flags,
            is_external: true,
            initial_value: None,
            annotations: Vec::new(),
            runtime_annotations: Vec::new(),
        });
        id
    }

    /// Attach a compile-time `AnnotationItem` to `field`.
    pub fn field_add_annotation(&mut self, field: StaticFieldId, ann: StaticAnnotationId) {
        if let Some(f) = self.fields.get_mut(field.0 as usize) {
            f.annotations.push(ann);
        }
    }

    /// Attach a runtime `AnnotationItem` to `field`.
    pub fn field_add_runtime_annotation(&mut self, field: StaticFieldId, ann: StaticAnnotationId) {
        if let Some(f) = self.fields.get_mut(field.0 as usize) {
            f.runtime_annotations.push(ann);
        }
    }

    /// Add a defined method (default `SourceLang::ArkTs` = wire `5`) to a
    /// non-external `owner` class.
    pub fn add_method(
        &mut self,
        owner: StaticClassId,
        name: &str,
        proto: StaticProtoId,
        access_flags: AccessFlags,
    ) -> StaticMethodId {
        let name_id = self.intern_string(name);
        let id = StaticMethodId(self.methods.len() as u32);
        self.methods.push(MethodDef {
            owner,
            proto,
            name: name_id,
            access_flags,
            is_external: false,
            source_lang: StagedSourceLang::Typed(SourceLang::ArkTs),
            body: None,
            try_blocks: Vec::new(),
            debug_info: None,
            annotations: Vec::new(),
            runtime_annotations: Vec::new(),
            type_annotations: Vec::new(),
            runtime_type_annotations: Vec::new(),
            param_annotations: Vec::new(),
            runtime_param_annotations: Vec::new(),
        });
        if let Some(cls) = self.classes.get_mut(owner.0 as usize) {
            cls.methods.push(id);
        }
        id
    }

    /// Add an external (`ForeignMethodItem`) method to `owner` inside the
    /// container's `foreign` section (`class_idx`, `proto_idx`, `name_off`,
    /// `access_flags: uleb128`).
    pub fn add_external_method(
        &mut self,
        owner: StaticClassId,
        name: &str,
        proto: StaticProtoId,
        access_flags: AccessFlags,
    ) -> StaticMethodId {
        let name_id = self.intern_string(name);
        let id = StaticMethodId(self.methods.len() as u32);
        self.methods.push(MethodDef {
            owner,
            proto,
            name: name_id,
            access_flags,
            is_external: true,
            source_lang: StagedSourceLang::None,
            body: None,
            try_blocks: Vec::new(),
            debug_info: None,
            annotations: Vec::new(),
            runtime_annotations: Vec::new(),
            type_annotations: Vec::new(),
            runtime_type_annotations: Vec::new(),
            param_annotations: Vec::new(),
            runtime_param_annotations: Vec::new(),
        });
        id
    }

    /// Override a defined method's `MethodTag::SOURCE_LANG` (`ArkTs`, `PandaAssembly`,
    /// or `EcmaScript`; dynamic-only `JavaScript` / `TypeScript` are rejected
    /// during [`Self::finalize`]).
    pub fn method_set_source_lang(&mut self, method: StaticMethodId, lang: Option<SourceLang>) {
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.source_lang = match lang {
                Some(l) => StagedSourceLang::Typed(l),
                None => StagedSourceLang::None,
            };
        }
    }

    /// Encode `program` via [`encode_static`] and attach it as `method`'s
    /// `CodeItem` body.
    ///
    /// Any [`StaticEntityKind::StringId`] operand carrying a
    /// [`StaticStringId::entity_id`] (`raw < strings.len()`) is automatically
    /// relocated to its final `StringItem` file offset during [`Self::finalize`].
    pub fn method_set_body(
        &mut self,
        method: StaticMethodId,
        num_vregs: u32,
        num_args: u32,
        program: &[StaticBytecode],
    ) -> Result<(), Error> {
        let m = self
            .methods
            .get_mut(method.0 as usize)
            .ok_or_else(|| Error::Malformed {
                field: "method",
                context: format!("invalid StaticMethodId({})", method.0),
            })?;
        if m.is_external {
            return Err(Error::Malformed {
                field: "method",
                context: "external method cannot carry a CodeItem body".into(),
            });
        }
        let (bytes, insn_offsets) = encode_static(program).map_err(|e| Error::Malformed {
            field: "code",
            context: format!("encode_static failed: {e}"),
        })?;

        let mut string_relocs = Vec::new();
        for (insn_idx, insn) in program.iter().enumerate() {
            let byte_off = insn_offsets[insn_idx];
            let (ops, ops_len) = insn.entity_operands_inline();
            for (ent_ord, &(kind, eid)) in ops[..ops_len].iter().enumerate() {
                if kind == StaticEntityKind::StringId {
                    string_relocs.push((byte_off, ent_ord as u32, StaticStringId(eid.0)));
                }
            }
        }

        m.body = Some(StagedCodeBody::Encoded {
            num_vregs,
            num_args,
            bytes,
            insn_offsets,
            string_relocs,
        });
        Ok(())
    }

    /// Attach raw, unencoded instruction bytes to `method` (useful for
    /// testing malformed/truncated bytecodes or out-of-bounds raw entity IDs).
    pub fn method_set_raw_body(
        &mut self,
        method: StaticMethodId,
        num_vregs: u32,
        num_args: u32,
        raw_bytes: Vec<u8>,
    ) {
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.body = Some(StagedCodeBody::Raw {
                num_vregs,
                num_args,
                bytes: raw_bytes,
            });
        }
    }

    /// Append an instruction-indexed [`StaticTryDef`] to `method`.
    pub fn method_add_try_block(&mut self, method: StaticMethodId, try_def: StaticTryDef) {
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.try_blocks.push(StagedTryBlock::Insn(try_def));
        }
    }

    /// Append a byte-PC-indexed try/catch block to `method`.
    pub fn method_add_raw_try_block(
        &mut self,
        method: StaticMethodId,
        start_pc: u32,
        length: u32,
        catches: Vec<StaticRawCatchDef>,
    ) {
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.try_blocks.push(StagedTryBlock::Raw {
                start_pc,
                length,
                catches,
            });
        }
    }

    /// Attach DWARF / `LineNumberProgram` debug info to `method`.
    pub fn method_set_debug_info(
        &mut self,
        method: StaticMethodId,
        debug_info: StaticMethodDebugDef,
    ) {
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.debug_info = Some(debug_info);
        }
    }

    /// Attach a compile-time `AnnotationItem` to `method`.
    pub fn method_add_annotation(&mut self, method: StaticMethodId, ann: StaticAnnotationId) {
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.annotations.push(ann);
        }
    }

    /// Attach a runtime `AnnotationItem` to `method`.
    pub fn method_add_runtime_annotation(
        &mut self,
        method: StaticMethodId,
        ann: StaticAnnotationId,
    ) {
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.runtime_annotations.push(ann);
        }
    }

    /// Attach a compile-time type `AnnotationItem` to `method`.
    pub fn method_add_type_annotation(&mut self, method: StaticMethodId, ann: StaticAnnotationId) {
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.type_annotations.push(ann);
        }
    }

    /// Attach a runtime type `AnnotationItem` to `method`.
    pub fn method_add_runtime_type_annotation(
        &mut self,
        method: StaticMethodId,
        ann: StaticAnnotationId,
    ) {
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.runtime_type_annotations.push(ann);
        }
    }

    /// Set per-parameter compile-time annotations on `method`.
    pub fn method_set_param_annotations(
        &mut self,
        method: StaticMethodId,
        per_param: Vec<Vec<StaticAnnotationId>>,
    ) {
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.param_annotations = per_param;
        }
    }

    /// Set per-parameter runtime annotations on `method`.
    pub fn method_set_runtime_param_annotations(
        &mut self,
        method: StaticMethodId,
        per_param: Vec<Vec<StaticAnnotationId>>,
    ) {
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.runtime_param_annotations = per_param;
        }
    }

    /// Add a heterogeneous tagged `LiteralArrayItem` (`StaticLiteralTag` pairs).
    pub fn add_literal_array(&mut self, elems: Vec<StaticLiteralElem>) -> StaticLiteralArrayId {
        let id = StaticLiteralArrayId(self.literal_arrays.len() as u32);
        self.literal_arrays.push(LiteralArrayDef::Tagged(elems));
        id
    }

    /// Add a homogeneous typed `LiteralArrayItem` in canonical `static_core`
    /// `AsmEmitter` wire layout (`[2 + len: u32, ARRAY_*: u8, len: u32, raw_elements...]`).
    pub fn add_typed_literal_array(&mut self, array: StaticTypedArray) -> StaticLiteralArrayId {
        let id = StaticLiteralArrayId(self.literal_arrays.len() as u32);
        self.literal_arrays.push(LiteralArrayDef::Typed {
            array,
            compact: false,
        });
        id
    }

    /// Add a homogeneous typed `LiteralArrayItem` in compact wire layout
    /// (`[len: u32, ARRAY_*: u8, raw_elements...]`).
    pub fn add_compact_typed_literal_array(
        &mut self,
        array: StaticTypedArray,
    ) -> StaticLiteralArrayId {
        let id = StaticLiteralArrayId(self.literal_arrays.len() as u32);
        self.literal_arrays.push(LiteralArrayDef::Typed {
            array,
            compact: true,
        });
        id
    }

    /// Add an `AnnotationItem` whose `class` handle names the annotation record.
    pub fn add_annotation(
        &mut self,
        class: StaticClassId,
        elements: Vec<StaticAnnotationElem>,
    ) -> StaticAnnotationId {
        let id = StaticAnnotationId(self.annotations.len() as u32);
        self.annotations.push(AnnotationDef { class, elements });
        id
    }

    /// Append an element to an existing `AnnotationItem`.
    pub fn annotation_add_element(&mut self, ann: StaticAnnotationId, elem: StaticAnnotationElem) {
        if let Some(a) = self.annotations.get_mut(ann.0 as usize) {
            a.elements.push(elem);
        }
    }

    /// Append an element to an existing heterogeneous tagged `LiteralArrayItem`.
    pub fn literal_array_push(&mut self, lit: StaticLiteralArrayId, elem: StaticLiteralElem) {
        if let Some(LiteralArrayDef::Tagged(elems)) = self.literal_arrays.get_mut(lit.0 as usize) {
            elems.push(elem);
        }
    }

    /// Alias for [`Self::finalize`].
    pub fn build(&self) -> Result<Vec<u8>, Error> {
        self.finalize()
    }

    /// Serialize the staged static container into an Adler-32-checksummed `.abc`
    /// byte vector.
    pub fn finalize(&self) -> Result<Vec<u8>, Error> {
        if !Dialect::is_static_version(self.version) {
            return Err(Error::UnsupportedOutputVersion(self.version));
        }
        let header_size = match self.version.as_bytes() {
            [0, 0, 0, 5] => STATIC_V5_HEADER_SIZE,
            _ => STATIC_V6_V7_HEADER_SIZE,
        };

        self.validate_handles_and_cycles()?;

        let region_class_count = PRIMITIVE_CLASS_IDX_COUNT as usize + self.classes.len();
        if region_class_count > usize::from(u16::MAX)
            || self.methods.len() > usize::from(u16::MAX)
            || self.fields.len() > usize::from(u16::MAX)
            || self.protos.len() >= usize::from(u16::MAX)
        {
            return Err(Error::Malformed {
                field: "index_section",
                context: "static RegionHeader subtable exceeds u16 index capacity".into(),
            });
        }

        // Check whether any method has debug info without an explicit source_file
        // on either the debug info or owning class; if so, ensure an empty string
        // item exists so LNP `SET_FILE` always points at a valid `StringItem`.
        let needs_fallback_empty_str = self.methods.iter().any(|m| {
            m.debug_info.as_ref().is_some_and(|dbg| {
                dbg.source_file.is_none()
                    && self
                        .classes
                        .get(m.owner.0 as usize)
                        .and_then(|c| c.source_file)
                        .is_none()
            })
        });

        let mut buf = Vec::with_capacity(1024);
        // Reserve header + 4-byte non-zero-offset guard so every item offset is
        // strictly `> header_size` (`AbcReader::get_span` invariant).
        buf.resize(header_size + 4, 0);

        // 1. Emit `StringItem`s (`string_offsets[i] > header_size`).
        let mut string_offsets = Vec::with_capacity(self.strings.len());
        for s in &self.strings {
            let off = current_off(&buf)?;
            write_mutf8_string_item(&mut buf, s);
            string_offsets.push(off);
        }
        let fallback_empty_str_off = if needs_fallback_empty_str {
            if let Some(&id) = self.string_lookup.get("") {
                string_offsets[id.0 as usize]
            } else {
                let off = current_off(&buf)?;
                write_mutf8_string_item(&mut buf, "");
                off
            }
        } else {
            0
        };

        // 2. Emit `foreign` section (`ForeignClassItem`, `ForeignFieldItem`, `ForeignMethodItem`).
        let mut class_offsets = vec![0u32; self.classes.len()];
        let mut field_offsets = vec![0u32; self.fields.len()];
        let mut method_offsets = vec![0u32; self.methods.len()];

        let foreign_start = current_off(&buf)?;
        for (idx, cls) in self.classes.iter().enumerate() {
            if cls.is_external {
                let off = current_off(&buf)?;
                write_mutf8_string_item(&mut buf, &cls.descriptor);
                class_offsets[idx] = off;
            }
        }
        for (idx, fld) in self.fields.iter().enumerate() {
            if fld.is_external {
                let off = current_off(&buf)?;
                let class_idx =
                    u16::try_from(fld.owner.region_index()).map_err(|_| Error::Malformed {
                        field: "field",
                        context: "class_idx overflow".into(),
                    })?;
                let type_eid = fld.field_type.entity_id().ok_or_else(|| Error::Malformed {
                    field: "field_type",
                    context: "field cannot have Void type".into(),
                })?;
                let type_idx = u16::try_from(type_eid.0).map_err(|_| Error::Malformed {
                    field: "field_type",
                    context: "type_idx overflow".into(),
                })?;
                let name_off = string_offsets[fld.name.0 as usize];
                buf.extend_from_slice(&class_idx.to_le_bytes());
                buf.extend_from_slice(&type_idx.to_le_bytes());
                buf.extend_from_slice(&name_off.to_le_bytes());
                write_uleb128(&mut buf, fld.access_flags.bits());
                field_offsets[idx] = off;
            }
        }
        for (idx, mth) in self.methods.iter().enumerate() {
            if mth.is_external {
                let off = current_off(&buf)?;
                let class_idx =
                    u16::try_from(mth.owner.region_index()).map_err(|_| Error::Malformed {
                        field: "method",
                        context: "class_idx overflow".into(),
                    })?;
                let proto_idx = mth.proto.0 as u16;
                let name_off = string_offsets[mth.name.0 as usize];
                buf.extend_from_slice(&class_idx.to_le_bytes());
                buf.extend_from_slice(&proto_idx.to_le_bytes());
                buf.extend_from_slice(&name_off.to_le_bytes());
                write_uleb128(&mut buf, mth.access_flags.bits());
                method_offsets[idx] = off;
            }
        }
        let foreign_end = current_off(&buf)?;
        let foreign_size = foreign_end - foreign_start;
        let foreign_off = if foreign_size > 0 { foreign_start } else { 0 };

        // 3. Emit `ProtoItem`s.
        let mut proto_offsets = Vec::with_capacity(self.protos.len());
        for proto in &self.protos {
            align_to(&mut buf, 2);
            let off = current_off(&buf)?;
            write_static_proto_item(&mut buf, proto)?;
            proto_offsets.push(off);
        }

        // 4. Emit `LineNumberProgramItem`s, `DebugInfoItem`s, and `CodeItem`s.
        let mut lnp_offsets: Vec<u32> = Vec::new();
        let mut method_debug_offsets = vec![None; self.methods.len()];
        let mut method_code_offsets = vec![None; self.methods.len()];

        for (m_idx, mth) in self.methods.iter().enumerate() {
            if mth.is_external {
                continue;
            }
            let insn_offsets_slice: &[u32] = match &mth.body {
                Some(StagedCodeBody::Encoded { insn_offsets, .. }) => insn_offsets,
                _ => &[],
            };
            let code_byte_len: u32 = match &mth.body {
                Some(StagedCodeBody::Encoded { bytes, .. } | StagedCodeBody::Raw { bytes, .. }) => {
                    bytes.len() as u32
                }
                None => 0,
            };

            if let Some(dbg) = &mth.debug_info {
                let class_sf = self
                    .classes
                    .get(mth.owner.0 as usize)
                    .and_then(|c| c.source_file);
                let (lnp_bytes, cp_bytes) = encode_debug_lnp_and_cp(
                    dbg,
                    class_sf,
                    fallback_empty_str_off,
                    &string_offsets,
                    insn_offsets_slice,
                    code_byte_len,
                )?;
                let lnp_idx = lnp_offsets.len() as u32;
                let lnp_off = current_off(&buf)?;
                buf.extend_from_slice(&lnp_bytes);
                lnp_offsets.push(lnp_off);

                let dbg_off = current_off(&buf)?;
                write_uleb128(&mut buf, dbg.line_start);
                write_uleb128(&mut buf, dbg.param_names.len() as u32);
                for pname in &dbg.param_names {
                    write_uleb128(&mut buf, string_offsets[pname.0 as usize]);
                }
                write_uleb128(&mut buf, cp_bytes.len() as u32);
                buf.extend_from_slice(&cp_bytes);
                write_uleb128(&mut buf, lnp_idx);
                method_debug_offsets[m_idx] = Some(dbg_off);
            }

            if let Some(body) = &mth.body {
                let (num_vregs, num_args, mut code_bytes, insn_offs_opt) = match body {
                    StagedCodeBody::Encoded {
                        num_vregs,
                        num_args,
                        bytes,
                        insn_offsets,
                        string_relocs,
                    } => {
                        let mut patched = bytes.clone();
                        for &(byte_off, op_idx, str_id) in string_relocs {
                            if let Some(&str_off) = string_offsets.get(str_id.0 as usize) {
                                let start = byte_off as usize;
                                relocate_static_entity_id(
                                    &mut patched[start..],
                                    op_idx,
                                    EntityId(str_off),
                                )
                                .map_err(|e| Error::Malformed {
                                    field: "code_relocation",
                                    context: e.to_string(),
                                })?;
                            }
                        }
                        (
                            *num_vregs,
                            *num_args,
                            patched,
                            Some(insn_offsets.as_slice()),
                        )
                    }
                    StagedCodeBody::Raw {
                        num_vregs,
                        num_args,
                        bytes,
                    } => (*num_vregs, *num_args, bytes.clone(), None),
                };

                let code_off = current_off(&buf)?;
                write_uleb128(&mut buf, num_vregs);
                write_uleb128(&mut buf, num_args);
                write_uleb128(&mut buf, code_bytes.len() as u32);
                write_uleb128(&mut buf, mth.try_blocks.len() as u32);
                buf.append(&mut code_bytes);
                for tb in &mth.try_blocks {
                    write_try_block(&mut buf, tb, insn_offs_opt, code_byte_len)?;
                }
                method_code_offsets[m_idx] = Some(code_off);
            }
        }

        // 5. Emit `LiteralArrayItem`s (recording 4-byte patches for method & nested array refs).
        let mut patches: Vec<PatchU32> = Vec::new();
        let mut lit_offsets = Vec::with_capacity(self.literal_arrays.len());
        for lit in &self.literal_arrays {
            align_to(&mut buf, 4);
            let off = current_off(&buf)?;
            write_static_literal_array(&mut buf, lit, &string_offsets, &mut patches);
            lit_offsets.push(off);
        }

        // 6. Emit `AnnotationItem`s (plus 8-byte scalar64 and value-array subitems)
        //    and `ParamAnnotationsItem`s.
        let mut ann_offsets = Vec::with_capacity(self.annotations.len());
        for ann in &self.annotations {
            // Emit out-of-line 8-byte scalars and value arrays before the AnnotationItem header.
            let mut elem_payloads: Vec<(u8, Option<u32>, Option<PatchTarget>)> =
                Vec::with_capacity(ann.elements.len());
            for elem in &ann.elements {
                let encoded = encode_annotation_elem_value(
                    &mut buf,
                    &elem.value,
                    &string_offsets,
                    &mut patches,
                )?;
                elem_payloads.push(encoded);
            }
            align_to(&mut buf, 2);
            let ann_off = current_off(&buf)?;
            let class_idx = ann.class.region_index() as u16;
            let count = u16::try_from(ann.elements.len()).map_err(|_| Error::Malformed {
                field: "annotation",
                context: "annotation element count exceeds u16::MAX".into(),
            })?;
            buf.extend_from_slice(&class_idx.to_le_bytes());
            buf.extend_from_slice(&count.to_le_bytes());
            for (elem, &(_tag, imm_opt, patch_opt)) in ann.elements.iter().zip(&elem_payloads) {
                let name_off = string_offsets[elem.name.0 as usize];
                buf.extend_from_slice(&name_off.to_le_bytes());
                if let Some(target) = patch_opt {
                    patches.push(PatchU32 {
                        at: buf.len(),
                        target,
                    });
                    buf.extend_from_slice(&0u32.to_le_bytes());
                } else {
                    buf.extend_from_slice(&imm_opt.unwrap_or(0).to_le_bytes());
                }
            }
            for &(tag, _, _) in &elem_payloads {
                buf.push(tag);
            }
            ann_offsets.push(ann_off);
        }

        let mut method_param_ann_offs = vec![None; self.methods.len()];
        let mut method_rt_param_ann_offs = vec![None; self.methods.len()];
        for (m_idx, mth) in self.methods.iter().enumerate() {
            if !mth.param_annotations.is_empty() {
                align_to(&mut buf, 4);
                let off = current_off(&buf)?;
                write_param_annotations_item(&mut buf, &mth.param_annotations, &ann_offsets);
                method_param_ann_offs[m_idx] = Some(off);
            }
            if !mth.runtime_param_annotations.is_empty() {
                align_to(&mut buf, 4);
                let off = current_off(&buf)?;
                write_param_annotations_item(
                    &mut buf,
                    &mth.runtime_param_annotations,
                    &ann_offsets,
                );
                method_rt_param_ann_offs[m_idx] = Some(off);
            }
        }

        // Pre-emit indirect 8-byte `FieldTag::VALUE` items for defined I64/U64/F64 fields.
        let mut field_value64_offs: HashMap<usize, u32> = HashMap::new();
        for (f_idx, fld) in self.fields.iter().enumerate() {
            if fld.is_external {
                continue;
            }
            let bits64_opt = match fld.initial_value {
                Some(StaticFieldInit::I64(v)) => Some(v as u64),
                Some(StaticFieldInit::U64(v)) => Some(v),
                Some(StaticFieldInit::F64(v)) => Some(v.to_bits()),
                _ => None,
            };
            if let Some(bits) = bits64_opt {
                align_to(&mut buf, 4);
                let off = current_off(&buf)?;
                buf.extend_from_slice(&bits.to_le_bytes());
                field_value64_offs.insert(f_idx, off);
            }
        }

        // 7. Emit defined `ClassItem`s (with inline `FieldItem`s and `MethodItem`s).
        for (c_idx, cls) in self.classes.iter().enumerate() {
            if cls.is_external {
                continue;
            }
            let cls_off = current_off(&buf)?;
            class_offsets[c_idx] = cls_off;

            write_mutf8_string_item(&mut buf, &cls.descriptor);
            if let Some(sup) = cls.super_class {
                patches.push(PatchU32 {
                    at: buf.len(),
                    target: PatchTarget::Class(sup),
                });
                buf.extend_from_slice(&0u32.to_le_bytes());
            } else {
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
            write_uleb128(&mut buf, cls.access_flags.bits());
            write_uleb128(&mut buf, cls.fields.len() as u32);
            write_uleb128(&mut buf, cls.methods.len() as u32);

            if !cls.interfaces.is_empty() {
                buf.push(1); // ClassTag::INTERFACES
                write_uleb128(&mut buf, cls.interfaces.len() as u32);
                for iface in &cls.interfaces {
                    let iface_idx = iface.region_index() as u16;
                    buf.extend_from_slice(&iface_idx.to_le_bytes());
                }
            }
            if let Some(raw_lang) = cls.source_lang.resolve()? {
                buf.push(2); // ClassTag::SOURCE_LANG
                buf.push(raw_lang);
            }
            write_tagged_ann_list(&mut buf, 3, &cls.runtime_annotations, &ann_offsets);
            write_tagged_ann_list(&mut buf, 4, &cls.annotations, &ann_offsets);
            write_tagged_ann_list(&mut buf, 5, &cls.runtime_type_annotations, &ann_offsets);
            write_tagged_ann_list(&mut buf, 6, &cls.type_annotations, &ann_offsets);
            if let Some(sf) = cls.source_file {
                buf.push(7); // ClassTag::SOURCE_FILE
                buf.extend_from_slice(&string_offsets[sf.0 as usize].to_le_bytes());
            }
            buf.push(0); // ClassTag::NOTHING

            let owner_class_idx = StaticClassId(c_idx as u32).region_index() as u16;

            // Inline `FieldItem`s.
            for &fid in &cls.fields {
                let f_idx = fid.0 as usize;
                let fld = &self.fields[f_idx];
                let f_off = current_off(&buf)?;
                field_offsets[f_idx] = f_off;

                let type_eid = fld.field_type.entity_id().ok_or_else(|| Error::Malformed {
                    field: "field_type",
                    context: "field cannot have Void type".into(),
                })?;
                let type_idx = type_eid.0 as u16;
                let name_off = string_offsets[fld.name.0 as usize];
                buf.extend_from_slice(&owner_class_idx.to_le_bytes());
                buf.extend_from_slice(&type_idx.to_le_bytes());
                buf.extend_from_slice(&name_off.to_le_bytes());
                write_uleb128(&mut buf, fld.access_flags.bits());

                if let Some(init) = fld.initial_value {
                    match init {
                        StaticFieldInit::I32(v) => {
                            buf.push(1); // FieldTag::INT_VALUE
                            write_sleb128_i32(&mut buf, v);
                        }
                        StaticFieldInit::InlineU32(v) => {
                            buf.push(2); // FieldTag::VALUE
                            buf.extend_from_slice(&v.to_le_bytes());
                        }
                        StaticFieldInit::F32(v) => {
                            buf.push(2); // FieldTag::VALUE
                            buf.extend_from_slice(&v.to_bits().to_le_bytes());
                        }
                        StaticFieldInit::I64(_)
                        | StaticFieldInit::U64(_)
                        | StaticFieldInit::F64(_) => {
                            buf.push(2); // FieldTag::VALUE (indirect 8B offset)
                            let val_off = field_value64_offs[&f_idx];
                            buf.extend_from_slice(&val_off.to_le_bytes());
                        }
                        StaticFieldInit::String(sid) => {
                            buf.push(2); // FieldTag::VALUE
                            buf.extend_from_slice(&string_offsets[sid.0 as usize].to_le_bytes());
                        }
                        StaticFieldInit::LiteralArray(lid) => {
                            buf.push(2); // FieldTag::VALUE
                            buf.extend_from_slice(&lit_offsets[lid.0 as usize].to_le_bytes());
                        }
                    }
                }
                write_tagged_ann_list(&mut buf, 3, &fld.runtime_annotations, &ann_offsets);
                write_tagged_ann_list(&mut buf, 4, &fld.annotations, &ann_offsets);
                buf.push(0); // FieldTag::NOTHING
            }

            // Inline `MethodItem`s.
            for &mid in &cls.methods {
                let m_idx = mid.0 as usize;
                let mth = &self.methods[m_idx];
                let m_off = current_off(&buf)?;
                method_offsets[m_idx] = m_off;

                let proto_idx = mth.proto.0 as u16;
                let name_off = string_offsets[mth.name.0 as usize];
                buf.extend_from_slice(&owner_class_idx.to_le_bytes());
                buf.extend_from_slice(&proto_idx.to_le_bytes());
                buf.extend_from_slice(&name_off.to_le_bytes());
                write_uleb128(&mut buf, mth.access_flags.bits());

                if let Some(code_off) = method_code_offsets[m_idx] {
                    buf.push(1); // MethodTag::CODE
                    buf.extend_from_slice(&code_off.to_le_bytes());
                }
                if let Some(raw_lang) = mth.source_lang.resolve()? {
                    buf.push(2); // MethodTag::SOURCE_LANG
                    buf.push(raw_lang);
                }
                write_tagged_ann_list(&mut buf, 3, &mth.runtime_annotations, &ann_offsets);
                if let Some(rt_p_off) = method_rt_param_ann_offs[m_idx] {
                    buf.push(4); // MethodTag::RUNTIME_PARAM_ANNOTATION
                    buf.extend_from_slice(&rt_p_off.to_le_bytes());
                }
                if let Some(dbg_off) = method_debug_offsets[m_idx] {
                    buf.push(5); // MethodTag::DEBUG_INFO
                    buf.extend_from_slice(&dbg_off.to_le_bytes());
                }
                write_tagged_ann_list(&mut buf, 6, &mth.annotations, &ann_offsets);
                if let Some(p_off) = method_param_ann_offs[m_idx] {
                    buf.push(7); // MethodTag::PARAM_ANNOTATION
                    buf.extend_from_slice(&p_off.to_le_bytes());
                }
                write_tagged_ann_list(&mut buf, 8, &mth.type_annotations, &ann_offsets);
                write_tagged_ann_list(&mut buf, 9, &mth.runtime_type_annotations, &ann_offsets);
                buf.push(0); // MethodTag::NOTHING
            }
        }

        // 8. Backpatch all 4-byte cross-item offset slots.
        for patch in patches {
            let resolved = match patch.target {
                PatchTarget::Class(cid) => class_offsets[cid.0 as usize],
                PatchTarget::Field(fid) => field_offsets[fid.0 as usize],
                PatchTarget::Method(mid) => method_offsets[mid.0 as usize],
                PatchTarget::LiteralArray(lid) => lit_offsets[lid.0 as usize],
                PatchTarget::Annotation(aid) => ann_offsets[aid.0 as usize],
            };
            buf[patch.at..patch.at + 4].copy_from_slice(&resolved.to_le_bytes());
        }

        // 9. Emit 4-byte-aligned top-level index tables & file-wide `IndexHeader`.
        let header_class_offs: Vec<u32> = self
            .classes
            .iter()
            .enumerate()
            .filter(|(_, c)| c.in_header_class_idx)
            .map(|(i, _)| class_offsets[i])
            .collect();
        let num_classes = header_class_offs.len() as u32;
        let class_idx_off = if header_class_offs.is_empty() {
            0
        } else {
            align_to(&mut buf, 4);
            let off = current_off(&buf)?;
            for &co in &header_class_offs {
                buf.extend_from_slice(&co.to_le_bytes());
            }
            off
        };

        let (export_raw_size, export_off) = if header_size == STATIC_V6_V7_HEADER_SIZE {
            if self.version == Version::new(0, 0, 0, 6) {
                if self.exported_classes.is_empty() {
                    (0, 0)
                } else {
                    align_to(&mut buf, 4);
                    let off = current_off(&buf)?;
                    for &cid in &self.exported_classes {
                        buf.extend_from_slice(&class_offsets[cid.0 as usize].to_le_bytes());
                    }
                    (self.exported_classes.len() as u32, off)
                }
            } else if self.exported_classes.is_empty() && self.export_metadata.is_none() {
                (0, 0)
            } else {
                align_to(&mut buf, 4);
                let off = current_off(&buf)?;
                if let Some(meta) = &self.export_metadata {
                    buf.extend_from_slice(&1u32.to_le_bytes());
                    buf.extend_from_slice(&(meta.len() as u32).to_le_bytes());
                    for &cid in &self.exported_classes {
                        buf.extend_from_slice(&class_offsets[cid.0 as usize].to_le_bytes());
                    }
                    buf.extend_from_slice(meta);
                } else {
                    buf.extend_from_slice(&0u32.to_le_bytes());
                    for &cid in &self.exported_classes {
                        buf.extend_from_slice(&class_offsets[cid.0 as usize].to_le_bytes());
                    }
                }
                let end_off = current_off(&buf)?;
                (end_off - off, off)
            }
        } else {
            (0, 0)
        };

        // In `>= 0.0.0.7` (`0.1.0.7`), `literalarray_idx`, `index_section`,
        // `IndexHeader` subtables, and `lnp_idx` follow `export_table`
        // directly without 4-byte padding when `metadata.len() % 4 != 0`
        // (`static_core/libarkfile/file_item_container.cpp:882-908`).
        let align_after_export =
            header_size == STATIC_V5_HEADER_SIZE || self.version == Version::new(0, 0, 0, 6);

        let num_literalarrays = lit_offsets.len() as u32;
        let literalarray_idx_off = if lit_offsets.is_empty() {
            0
        } else {
            if align_after_export {
                align_to(&mut buf, 4);
            }
            let off = current_off(&buf)?;
            for &lo in &lit_offsets {
                buf.extend_from_slice(&lo.to_le_bytes());
            }
            off
        };

        let num_lnps = lnp_offsets.len() as u32;
        let lnp_idx_off = if lnp_offsets.is_empty() {
            0
        } else {
            if align_after_export {
                align_to(&mut buf, 4);
            }
            let off = current_off(&buf)?;
            for &lo in &lnp_offsets {
                buf.extend_from_slice(&lo.to_le_bytes());
            }
            off
        };

        // Region subtables (`class_idx`, `method_idx`, `field_idx`, `proto_idx`).
        if align_after_export {
            align_to(&mut buf, 4);
        }
        let reg_class_idx_off = current_off(&buf)?;
        for prim_enc in 0..PRIMITIVE_CLASS_IDX_COUNT {
            buf.extend_from_slice(&prim_enc.to_le_bytes());
        }
        for &co in &class_offsets {
            buf.extend_from_slice(&co.to_le_bytes());
        }
        let reg_class_idx_size = region_class_count as u32;

        let reg_method_idx_size = self.methods.len() as u32;
        let reg_method_idx_off = if method_offsets.is_empty() {
            0
        } else {
            if align_after_export {
                align_to(&mut buf, 4);
            }
            let off = current_off(&buf)?;
            for &mo in &method_offsets {
                buf.extend_from_slice(&mo.to_le_bytes());
            }
            off
        };

        let reg_field_idx_size = self.fields.len() as u32;
        let reg_field_idx_off = if field_offsets.is_empty() {
            0
        } else {
            if align_after_export {
                align_to(&mut buf, 4);
            }
            let off = current_off(&buf)?;
            for &fo in &field_offsets {
                buf.extend_from_slice(&fo.to_le_bytes());
            }
            off
        };

        let reg_proto_idx_size = self.protos.len() as u32;
        let reg_proto_idx_off = if proto_offsets.is_empty() {
            0
        } else {
            if align_after_export {
                align_to(&mut buf, 4);
            }
            let off = current_off(&buf)?;
            for &po in &proto_offsets {
                buf.extend_from_slice(&po.to_le_bytes());
            }
            off
        };

        // Single file-wide `IndexHeader` (`40` bytes).
        if align_after_export {
            align_to(&mut buf, 4);
        }
        let index_section_off = current_off(&buf)?;
        let file_size = index_section_off
            .checked_add(40)
            .ok_or_else(|| Error::Malformed {
                field: "file_size",
                context: "static .abc buffer exceeded u32::MAX bytes".into(),
            })?;
        buf.extend_from_slice(&0u32.to_le_bytes()); // start = 0
        buf.extend_from_slice(&file_size.to_le_bytes()); // end = file_size
        buf.extend_from_slice(&reg_class_idx_size.to_le_bytes());
        buf.extend_from_slice(&reg_class_idx_off.to_le_bytes());
        buf.extend_from_slice(&reg_method_idx_size.to_le_bytes());
        buf.extend_from_slice(&reg_method_idx_off.to_le_bytes());
        buf.extend_from_slice(&reg_field_idx_size.to_le_bytes());
        buf.extend_from_slice(&reg_field_idx_off.to_le_bytes());
        buf.extend_from_slice(&reg_proto_idx_size.to_le_bytes());
        buf.extend_from_slice(&reg_proto_idx_off.to_le_bytes());

        // 10. Populate static header & compute Adler-32 checksum over `buf[12..]`.
        buf[0..8].copy_from_slice(&MAGIC);
        buf[12..16].copy_from_slice(self.version.as_bytes());
        buf[16..20].copy_from_slice(&file_size.to_le_bytes());
        buf[20..24].copy_from_slice(&foreign_off.to_le_bytes());
        buf[24..28].copy_from_slice(&foreign_size.to_le_bytes());
        buf[28..32].copy_from_slice(&self.quickened_flag.to_le_bytes());
        buf[32..36].copy_from_slice(&num_classes.to_le_bytes());
        buf[36..40].copy_from_slice(&class_idx_off.to_le_bytes());
        if header_size == STATIC_V5_HEADER_SIZE {
            buf[40..44].copy_from_slice(&num_lnps.to_le_bytes());
            buf[44..48].copy_from_slice(&lnp_idx_off.to_le_bytes());
            buf[48..52].copy_from_slice(&num_literalarrays.to_le_bytes());
            buf[52..56].copy_from_slice(&literalarray_idx_off.to_le_bytes());
            buf[56..60].copy_from_slice(&1u32.to_le_bytes());
            buf[60..64].copy_from_slice(&index_section_off.to_le_bytes());
        } else {
            buf[40..44].copy_from_slice(&export_raw_size.to_le_bytes());
            buf[44..48].copy_from_slice(&export_off.to_le_bytes());
            buf[48..52].copy_from_slice(&num_lnps.to_le_bytes());
            buf[52..56].copy_from_slice(&lnp_idx_off.to_le_bytes());
            buf[56..60].copy_from_slice(&num_literalarrays.to_le_bytes());
            buf[60..64].copy_from_slice(&literalarray_idx_off.to_le_bytes());
            buf[64..68].copy_from_slice(&1u32.to_le_bytes());
            buf[68..72].copy_from_slice(&index_section_off.to_le_bytes());
        }

        let checksum = adler32_abc(&buf[12..]);
        buf[8..12].copy_from_slice(&checksum.to_le_bytes());
        Ok(buf)
    }

    fn validate_handles_and_cycles(&self) -> Result<(), Error> {
        let check_cls = |cid: StaticClassId, ctx: &'static str| -> Result<(), Error> {
            if (cid.0 as usize) >= self.classes.len() {
                return Err(Error::Malformed {
                    field: ctx,
                    context: format!("StaticClassId({}) out of bounds", cid.0),
                });
            }
            Ok(())
        };
        let check_str = |sid: StaticStringId, ctx: &'static str| -> Result<(), Error> {
            if (sid.0 as usize) >= self.strings.len() {
                return Err(Error::Malformed {
                    field: ctx,
                    context: format!("StaticStringId({}) out of bounds", sid.0),
                });
            }
            Ok(())
        };
        let check_ann = |aid: StaticAnnotationId, ctx: &'static str| -> Result<(), Error> {
            if (aid.0 as usize) >= self.annotations.len() {
                return Err(Error::Malformed {
                    field: ctx,
                    context: format!("StaticAnnotationId({}) out of bounds", aid.0),
                });
            }
            Ok(())
        };
        let check_lit = |lid: StaticLiteralArrayId, ctx: &'static str| -> Result<(), Error> {
            if (lid.0 as usize) >= self.literal_arrays.len() {
                return Err(Error::Malformed {
                    field: ctx,
                    context: format!("StaticLiteralArrayId({}) out of bounds", lid.0),
                });
            }
            Ok(())
        };
        let check_mth = |mid: StaticMethodId, ctx: &'static str| -> Result<(), Error> {
            if (mid.0 as usize) >= self.methods.len() {
                return Err(Error::Malformed {
                    field: ctx,
                    context: format!("StaticMethodId({}) out of bounds", mid.0),
                });
            }
            Ok(())
        };
        let check_fld = |fid: StaticFieldId, ctx: &'static str| -> Result<(), Error> {
            if (fid.0 as usize) >= self.fields.len() {
                return Err(Error::Malformed {
                    field: ctx,
                    context: format!("StaticFieldId({}) out of bounds", fid.0),
                });
            }
            Ok(())
        };
        let check_ty = |ty: StaticType, allow_void: bool, ctx: &'static str| -> Result<(), Error> {
            match ty {
                StaticType::Void if !allow_void => Err(Error::Malformed {
                    field: ctx,
                    context: "Void type is only permitted as a Proto return type".into(),
                }),
                StaticType::Reference(cid) => check_cls(cid, ctx),
                _ => Ok(()),
            }
        };

        for &ec in &self.exported_classes {
            check_cls(ec, "export_table")?;
        }
        for cls in &self.classes {
            let _ = cls.source_lang.resolve()?;
            if let Some(sup) = cls.super_class {
                check_cls(sup, "super_class")?;
            }
            for &iface in &cls.interfaces {
                check_cls(iface, "interface")?;
            }
            if let Some(sf) = cls.source_file {
                check_str(sf, "source_file")?;
            }
            for list in [
                &cls.annotations,
                &cls.runtime_annotations,
                &cls.type_annotations,
                &cls.runtime_type_annotations,
            ] {
                for &aid in list {
                    check_ann(aid, "class_annotation")?;
                }
            }
        }
        for proto in &self.protos {
            check_ty(proto.return_type, true, "proto_return_type")?;
            for &arg in &proto.arg_types {
                check_ty(arg, false, "proto_arg_type")?;
            }
        }
        for fld in &self.fields {
            check_cls(fld.owner, "field_owner")?;
            check_str(fld.name, "field_name")?;
            check_ty(fld.field_type, false, "field_type")?;
            if !fld.is_external && self.classes[fld.owner.0 as usize].is_external {
                return Err(Error::Malformed {
                    field: "field_owner",
                    context: "defined field cannot be owned by an external class".into(),
                });
            }
            if let Some(init) = fld.initial_value {
                match init {
                    StaticFieldInit::String(sid) => check_str(sid, "field_init_string")?,
                    StaticFieldInit::LiteralArray(lid) => {
                        check_lit(lid, "field_init_literal_array")?;
                    }
                    _ => {}
                }
            }
            for &aid in fld.annotations.iter().chain(&fld.runtime_annotations) {
                check_ann(aid, "field_annotation")?;
            }
        }
        for mth in &self.methods {
            let _ = mth.source_lang.resolve()?;
            check_cls(mth.owner, "method_owner")?;
            check_str(mth.name, "method_name")?;
            if (mth.proto.0 as usize) >= self.protos.len() {
                return Err(Error::Malformed {
                    field: "method_proto",
                    context: format!("StaticProtoId({}) out of bounds", mth.proto.0),
                });
            }
            if !mth.is_external && self.classes[mth.owner.0 as usize].is_external {
                return Err(Error::Malformed {
                    field: "method_owner",
                    context: "defined method cannot be owned by an external class".into(),
                });
            }
            for tb in &mth.try_blocks {
                match tb {
                    StagedTryBlock::Insn(def) => {
                        for c in &def.catches {
                            if let Some(tc) = c.type_class {
                                check_cls(tc, "catch_type_class")?;
                            }
                        }
                    }
                    StagedTryBlock::Raw { catches, .. } => {
                        for c in catches {
                            if let Some(tc) = c.type_class {
                                check_cls(tc, "catch_type_class")?;
                            }
                        }
                    }
                }
            }
            if let Some(dbg) = &mth.debug_info {
                if let Some(sf) = dbg.source_file {
                    check_str(sf, "debug_source_file")?;
                }
                if let Some(sc) = dbg.source_code {
                    check_str(sc, "debug_source_code")?;
                }
                for &pn in &dbg.param_names {
                    check_str(pn, "debug_param_name")?;
                }
                for loc in &dbg.locals {
                    check_str(loc.name, "debug_local_name")?;
                    check_str(loc.type_name, "debug_local_type")?;
                    if let Some(sig) = loc.type_signature {
                        check_str(sig, "debug_local_sig")?;
                    }
                }
            }
            for list in [
                &mth.annotations,
                &mth.runtime_annotations,
                &mth.type_annotations,
                &mth.runtime_type_annotations,
            ] {
                for &aid in list {
                    check_ann(aid, "method_annotation")?;
                }
            }
            for per_param in [&mth.param_annotations, &mth.runtime_param_annotations] {
                for slot in per_param {
                    for &aid in slot {
                        check_ann(aid, "param_annotation")?;
                    }
                }
            }
        }

        // Validate literal arrays & check nested literal-array cycles iteratively (0 recursion).
        let mut lit_state = vec![0u8; self.literal_arrays.len()]; // 0=unvisited, 1=visiting, 2=done
        let mut dfs_stack: Vec<(usize, bool)> = Vec::new();
        for root in 0..self.literal_arrays.len() {
            match &self.literal_arrays[root] {
                LiteralArrayDef::Tagged(elems) => {
                    for elem in elems {
                        match *elem {
                            StaticLiteralElem::String(sid) => check_str(sid, "literal_string")?,
                            StaticLiteralElem::Method(mid)
                            | StaticLiteralElem::GeneratorMethod(mid)
                            | StaticLiteralElem::AsyncGeneratorMethod(mid)
                            | StaticLiteralElem::AsyncMethod(mid) => {
                                check_mth(mid, "literal_method")?;
                            }
                            StaticLiteralElem::LiteralArray(lid) => {
                                check_lit(lid, "literal_array")?;
                            }
                            _ => {}
                        }
                    }
                }
                LiteralArrayDef::Typed {
                    array: StaticTypedArray::String(sids),
                    ..
                } => {
                    for &sid in sids {
                        check_str(sid, "literal_array_string")?;
                    }
                }
                LiteralArrayDef::Typed { .. } => {}
            }

            if lit_state[root] != 0 {
                continue;
            }
            dfs_stack.push((root, false));
            while let Some((node, leaving)) = dfs_stack.pop() {
                if leaving {
                    lit_state[node] = 2;
                    continue;
                }
                if lit_state[node] == 2 {
                    continue;
                }
                if lit_state[node] == 1 {
                    return Err(Error::Malformed {
                        field: "literal_array",
                        context: format!("cyclic nested StaticLiteralArrayId({node})"),
                    });
                }
                lit_state[node] = 1;
                dfs_stack.push((node, true));
                if let LiteralArrayDef::Tagged(elems) = &self.literal_arrays[node] {
                    for elem in elems {
                        if let StaticLiteralElem::LiteralArray(child) = *elem {
                            let cidx = child.0 as usize;
                            if lit_state[cidx] == 1 {
                                return Err(Error::Malformed {
                                    field: "literal_array",
                                    context: format!("cyclic nested StaticLiteralArrayId({cidx})"),
                                });
                            }
                            if lit_state[cidx] == 0 {
                                dfs_stack.push((cidx, false));
                            }
                        }
                    }
                }
            }
        }

        // Validate annotations & check nested annotation cycles iteratively (0 recursion).
        let mut ann_state = vec![0u8; self.annotations.len()];
        for root in 0..self.annotations.len() {
            let ann = &self.annotations[root];
            check_cls(ann.class, "annotation_class")?;
            for elem in &ann.elements {
                check_str(elem.name, "annotation_elem_name")?;
                match &elem.value {
                    StaticAnnotationValue::String(sid) => check_str(*sid, "annotation_string")?,
                    StaticAnnotationValue::Record(cid) => check_cls(*cid, "annotation_record")?,
                    StaticAnnotationValue::Method(mid) => {
                        check_mth(*mid, "annotation_method")?;
                    }
                    StaticAnnotationValue::Enum(fid) => {
                        check_fld(*fid, "annotation_enum")?;
                    }
                    StaticAnnotationValue::Annotation(aid) => {
                        check_ann(*aid, "nested_annotation")?;
                    }
                    StaticAnnotationValue::LiteralArray(lid) => {
                        check_lit(*lid, "annotation_literal_array")?;
                    }
                    StaticAnnotationValue::StringArray(sids) => {
                        for &sid in sids {
                            check_str(sid, "annotation_string_array")?;
                        }
                    }
                    StaticAnnotationValue::RecordArray(cids) => {
                        for &cid in cids {
                            check_cls(cid, "annotation_record_array")?;
                        }
                    }
                    _ => {}
                }
            }

            if ann_state[root] != 0 {
                continue;
            }
            dfs_stack.push((root, false));
            while let Some((node, leaving)) = dfs_stack.pop() {
                if leaving {
                    ann_state[node] = 2;
                    continue;
                }
                if ann_state[node] == 2 {
                    continue;
                }
                if ann_state[node] == 1 {
                    return Err(Error::Malformed {
                        field: "nested annotation",
                        context: format!("cyclic StaticAnnotationId({node})"),
                    });
                }
                ann_state[node] = 1;
                dfs_stack.push((node, true));
                for elem in &self.annotations[node].elements {
                    if let StaticAnnotationValue::Annotation(child) = elem.value {
                        let cidx = child.0 as usize;
                        if ann_state[cidx] == 1 {
                            return Err(Error::Malformed {
                                field: "nested annotation",
                                context: format!("cyclic StaticAnnotationId({cidx})"),
                            });
                        }
                        if ann_state[cidx] == 0 {
                            dfs_stack.push((cidx, false));
                        }
                    }
                }
            }
        }

        Ok(())
    }
}

#[inline]
fn encode_static_source_lang(lang: SourceLang) -> Result<u8, Error> {
    match lang {
        SourceLang::EcmaScript => Ok(0),
        SourceLang::PandaAssembly => Ok(1),
        SourceLang::ArkTs => Ok(STATIC_SOURCE_LANG_ETS),
        SourceLang::JavaScript | SourceLang::TypeScript => {
            Err(Error::UnknownSourceLang(lang as u8))
        }
    }
}

#[inline]
fn current_off(buf: &[u8]) -> Result<u32, Error> {
    u32::try_from(buf.len()).map_err(|_| Error::Malformed {
        field: "file_size",
        context: "static .abc buffer exceeded u32::MAX bytes".into(),
    })
}

#[inline]
fn align_to(buf: &mut Vec<u8>, align: usize) {
    while !buf.len().is_multiple_of(align) {
        buf.push(0);
    }
}

#[inline]
fn write_uleb128(buf: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if val == 0 {
            break;
        }
    }
}

#[inline]
fn write_sleb128_i32(buf: &mut Vec<u8>, mut val: i32) {
    loop {
        let byte = (val & 0x7f) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            buf.push(byte);
            break;
        }
        buf.push(byte | 0x80);
    }
}

fn write_mutf8_string_item(buf: &mut Vec<u8>, text: &str) {
    let raw = mutf8_encode_cow(text);
    let utf16_len = text.encode_utf16().count() as u32;
    let is_ascii = u32::from(raw.is_ascii());
    write_uleb128(buf, (utf16_len << 1) | is_ascii);
    buf.extend_from_slice(&raw);
    buf.push(0);
}

fn write_static_proto_item(buf: &mut Vec<u8>, proto: &ProtoDef) -> Result<(), Error> {
    let mut shorties = Vec::with_capacity(1 + proto.arg_types.len());
    let mut refs = Vec::new();

    shorties.push(proto.return_type.proto_shorty_code());
    if let StaticType::Reference(cid) = proto.return_type {
        refs.push(cid);
    }
    for &arg in &proto.arg_types {
        shorties.push(arg.proto_shorty_code());
        if let StaticType::Reference(cid) = arg {
            refs.push(cid);
        }
    }

    // `ProtoDataAccessor` reads `u16` blocks of 4 nibbles until a `0` nibble
    // terminates the stream; if the nibble count is an exact multiple of 4, a
    // trailing `0x0000` `u16` block terminates the loop.
    let mut pos = 0usize;
    while pos < shorties.len() {
        let mut word = 0u16;
        for slot in 0..4usize {
            if let Some(&nibble) = shorties.get(pos + slot) {
                word |= u16::from(nibble & 0x0f) << (slot * 4);
            }
        }
        buf.extend_from_slice(&word.to_le_bytes());
        pos += 4;
    }
    if shorties.len().is_multiple_of(4) {
        buf.extend_from_slice(&0u16.to_le_bytes());
    }

    for cid in refs {
        let idx = u16::try_from(cid.region_index()).map_err(|_| Error::Malformed {
            field: "proto_ref_type",
            context: "class_idx exceeds u16::MAX".into(),
        })?;
        buf.extend_from_slice(&idx.to_le_bytes());
    }
    Ok(())
}

fn insn_boundary_pc(insn_offsets: &[u32], code_byte_len: u32, insn_idx: u32) -> Result<u32, Error> {
    let idx = insn_idx as usize;
    if idx < insn_offsets.len() {
        Ok(insn_offsets[idx])
    } else if idx == insn_offsets.len() {
        Ok(code_byte_len)
    } else {
        Err(Error::Malformed {
            field: "insn_index",
            context: format!(
                "instruction index {insn_idx} out of bounds for method with {} instructions",
                insn_offsets.len()
            ),
        })
    }
}

fn write_try_block(
    buf: &mut Vec<u8>,
    tb: &StagedTryBlock,
    insn_offsets_opt: Option<&[u32]>,
    code_byte_len: u32,
) -> Result<(), Error> {
    match tb {
        StagedTryBlock::Insn(def) => {
            let insn_offsets = insn_offsets_opt.ok_or_else(|| Error::Malformed {
                field: "try_block",
                context: "instruction-indexed StaticTryDef requires method_set_body".into(),
            })?;
            if def.end_insn < def.start_insn {
                return Err(Error::Malformed {
                    field: "try_block",
                    context: "StaticTryDef end_insn < start_insn".into(),
                });
            }
            let start_pc = insn_boundary_pc(insn_offsets, code_byte_len, def.start_insn)?;
            let end_pc = insn_boundary_pc(insn_offsets, code_byte_len, def.end_insn)?;
            write_uleb128(buf, start_pc);
            write_uleb128(buf, end_pc - start_pc);
            write_uleb128(buf, def.catches.len() as u32);
            for c in &def.catches {
                if c.end_insn < c.handler_insn {
                    return Err(Error::Malformed {
                        field: "catch_block",
                        context: "StaticCatchDef end_insn < handler_insn".into(),
                    });
                }
                let raw_type_idx = match c.type_class {
                    None => 0,
                    Some(cid) => cid.region_index() + 1,
                };
                let handler_pc = insn_boundary_pc(insn_offsets, code_byte_len, c.handler_insn)?;
                let handler_end_pc = insn_boundary_pc(insn_offsets, code_byte_len, c.end_insn)?;
                write_uleb128(buf, raw_type_idx);
                write_uleb128(buf, handler_pc);
                write_uleb128(buf, handler_end_pc - handler_pc);
            }
        }
        StagedTryBlock::Raw {
            start_pc,
            length,
            catches,
        } => {
            write_uleb128(buf, *start_pc);
            write_uleb128(buf, *length);
            write_uleb128(buf, catches.len() as u32);
            for c in catches {
                let raw_type_idx = match c.type_class {
                    None => 0,
                    Some(cid) => cid.region_index() + 1,
                };
                write_uleb128(buf, raw_type_idx);
                write_uleb128(buf, c.handler_pc);
                write_uleb128(buf, c.code_size);
            }
        }
    }
    Ok(())
}

fn encode_debug_lnp_and_cp(
    dbg: &StaticMethodDebugDef,
    class_source_file: Option<StaticStringId>,
    fallback_empty_str_off: u32,
    string_offsets: &[u32],
    insn_offsets: &[u32],
    code_byte_len: u32,
) -> Result<(Vec<u8>, Vec<u8>), Error> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum EventKind {
        Line(u32),
        Column(u32),
        StartLocal(usize),
        EndLocal(i32),
    }

    let resolve_pc = |insn_idx: u32| -> Result<u32, Error> {
        if insn_offsets.is_empty() {
            Ok(insn_idx)
        } else {
            insn_boundary_pc(insn_offsets, code_byte_len, insn_idx)
        }
    };

    let mut prog = Vec::new();
    let mut cp = Vec::new();

    // Ensure `file_` in `LineNumberProgramProcessor` is always valid (`> header_size`).
    if let Some(sf) = dbg.source_file {
        prog.push(0x09); // SET_FILE
        write_uleb128(&mut cp, string_offsets[sf.0 as usize]);
    } else if class_source_file.is_none() {
        prog.push(0x09); // SET_FILE
        write_uleb128(&mut cp, fallback_empty_str_off);
    }
    if let Some(sc) = dbg.source_code {
        prog.push(0x0a); // SET_SOURCE_CODE
        write_uleb128(&mut cp, string_offsets[sc.0 as usize]);
    }

    // Collect PC-ordered events (preserving insertion order at equal PCs).
    let mut events: Vec<(u32, usize, EventKind)> = Vec::new();
    let mut seq = 0usize;
    for &(insn_idx, line) in &dbg.lines {
        events.push((resolve_pc(insn_idx)?, seq, EventKind::Line(line)));
        seq += 1;
    }
    for &(insn_idx, col) in &dbg.columns {
        events.push((resolve_pc(insn_idx)?, seq, EventKind::Column(col)));
        seq += 1;
    }
    for (l_idx, loc) in dbg.locals.iter().enumerate() {
        events.push((
            resolve_pc(loc.start_insn)?,
            seq,
            EventKind::StartLocal(l_idx),
        ));
        seq += 1;
        events.push((resolve_pc(loc.end_insn)?, seq, EventKind::EndLocal(loc.reg)));
        seq += 1;
    }
    events.sort_by_key(|&(pc, order, _)| (pc, order));

    let mut cur_pc = 0u32;
    let mut cur_line = dbg.line_start;
    for (target_pc, _, kind) in events {
        if target_pc > cur_pc {
            prog.push(0x01); // ADVANCE_PC
            write_uleb128(&mut cp, target_pc - cur_pc);
            cur_pc = target_pc;
        }
        match kind {
            EventKind::Line(target_line) => {
                let diff = (target_line as i64) - (cur_line as i64);
                let diff_i32 = i32::try_from(diff).map_err(|_| Error::Malformed {
                    field: "debug_line",
                    context: "line delta overflowed i32".into(),
                })?;
                if diff_i32 != 0 {
                    prog.push(0x02); // ADVANCE_LINE
                    write_sleb128_i32(&mut cp, diff_i32);
                    cur_line = target_line;
                }
                // Special opcode `0x10`: `adjust = 4 -> pc_off = 0, line_off = (4 % 15) - 4 = 0`.
                prog.push(0x10);
            }
            EventKind::Column(col) => {
                prog.push(0x0b); // SET_COLUMN
                write_uleb128(&mut cp, col);
            }
            EventKind::StartLocal(l_idx) => {
                let loc = &dbg.locals[l_idx];
                if let Some(sig) = loc.type_signature {
                    prog.push(0x04); // START_LOCAL_EXTENDED
                    write_sleb128_i32(&mut prog, loc.reg);
                    write_uleb128(&mut cp, string_offsets[loc.name.0 as usize]);
                    write_uleb128(&mut cp, string_offsets[loc.type_name.0 as usize]);
                    write_uleb128(&mut cp, string_offsets[sig.0 as usize]);
                } else {
                    prog.push(0x03); // START_LOCAL
                    write_sleb128_i32(&mut prog, loc.reg);
                    write_uleb128(&mut cp, string_offsets[loc.name.0 as usize]);
                    write_uleb128(&mut cp, string_offsets[loc.type_name.0 as usize]);
                }
            }
            EventKind::EndLocal(reg) => {
                prog.push(0x05); // END_LOCAL
                write_sleb128_i32(&mut prog, reg);
            }
        }
    }
    prog.push(0x00); // END_SEQUENCE
    Ok((prog, cp))
}

fn write_static_literal_array(
    buf: &mut Vec<u8>,
    lit: &LiteralArrayDef,
    string_offsets: &[u32],
    patches: &mut Vec<PatchU32>,
) {
    match lit {
        LiteralArrayDef::Tagged(elems) => {
            let raw_count = (elems.len() * 2) as u32;
            buf.extend_from_slice(&raw_count.to_le_bytes());
            for elem in elems {
                match *elem {
                    StaticLiteralElem::TagValue(v) => {
                        buf.push(0x00);
                        buf.push(v);
                    }
                    StaticLiteralElem::Bool(v) => {
                        buf.push(0x01);
                        buf.push(u8::from(v));
                    }
                    StaticLiteralElem::I32(v) => {
                        buf.push(0x02);
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    StaticLiteralElem::U32(v) => {
                        buf.push(0x02);
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    StaticLiteralElem::F32(v) => {
                        buf.push(0x03);
                        buf.extend_from_slice(&v.to_bits().to_le_bytes());
                    }
                    StaticLiteralElem::F64(v) => {
                        buf.push(0x04);
                        buf.extend_from_slice(&v.to_bits().to_le_bytes());
                    }
                    StaticLiteralElem::String(sid) => {
                        buf.push(0x05);
                        buf.extend_from_slice(&string_offsets[sid.0 as usize].to_le_bytes());
                    }
                    StaticLiteralElem::BigInt(v) => {
                        buf.push(0x06);
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    StaticLiteralElem::Method(mid) => {
                        buf.push(0x07);
                        patches.push(PatchU32 {
                            at: buf.len(),
                            target: PatchTarget::Method(mid),
                        });
                        buf.extend_from_slice(&0u32.to_le_bytes());
                    }
                    StaticLiteralElem::GeneratorMethod(mid) => {
                        buf.push(0x08);
                        patches.push(PatchU32 {
                            at: buf.len(),
                            target: PatchTarget::Method(mid),
                        });
                        buf.extend_from_slice(&0u32.to_le_bytes());
                    }
                    StaticLiteralElem::Accessor(v) => {
                        buf.push(0x09);
                        buf.push(v);
                    }
                    StaticLiteralElem::MethodAffiliate(v) => {
                        buf.push(0x0a);
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    StaticLiteralElem::AsyncGeneratorMethod(mid) => {
                        buf.push(0x17);
                        patches.push(PatchU32 {
                            at: buf.len(),
                            target: PatchTarget::Method(mid),
                        });
                        buf.extend_from_slice(&0u32.to_le_bytes());
                    }
                    StaticLiteralElem::AsyncMethod(mid) => {
                        buf.push(0x18);
                        patches.push(PatchU32 {
                            at: buf.len(),
                            target: PatchTarget::Method(mid),
                        });
                        buf.extend_from_slice(&0u32.to_le_bytes());
                    }
                    StaticLiteralElem::LiteralArray(lid) => {
                        buf.push(0x19);
                        patches.push(PatchU32 {
                            at: buf.len(),
                            target: PatchTarget::LiteralArray(lid),
                        });
                        buf.extend_from_slice(&0u32.to_le_bytes());
                    }
                    StaticLiteralElem::NullValue(v) => {
                        buf.push(0xff);
                        buf.push(v);
                    }
                }
            }
        }
        LiteralArrayDef::Typed { array, compact } => {
            let (tag, len) = match array {
                StaticTypedArray::U1(v) => (0x0bu8, v.len() as u32),
                StaticTypedArray::U8(v) => (0x0cu8, v.len() as u32),
                StaticTypedArray::I8(v) => (0x0du8, v.len() as u32),
                StaticTypedArray::U16(v) => (0x0eu8, v.len() as u32),
                StaticTypedArray::I16(v) => (0x0fu8, v.len() as u32),
                StaticTypedArray::U32(v) => (0x10u8, v.len() as u32),
                StaticTypedArray::I32(v) => (0x11u8, v.len() as u32),
                StaticTypedArray::U64(v) => (0x12u8, v.len() as u32),
                StaticTypedArray::I64(v) => (0x13u8, v.len() as u32),
                StaticTypedArray::F32(v) => (0x14u8, v.len() as u32),
                StaticTypedArray::F64(v) => (0x15u8, v.len() as u32),
                StaticTypedArray::String(v) => (0x16u8, v.len() as u32),
            };
            if *compact {
                buf.extend_from_slice(&len.to_le_bytes());
                buf.push(tag);
            } else {
                buf.extend_from_slice(&(len + 2).to_le_bytes());
                buf.push(tag);
                buf.extend_from_slice(&len.to_le_bytes());
            }
            match array {
                StaticTypedArray::U1(v) => {
                    for &b in v {
                        buf.push(u8::from(b));
                    }
                }
                StaticTypedArray::U8(v) => buf.extend_from_slice(v),
                StaticTypedArray::I8(v) => {
                    for &x in v {
                        buf.push(x as u8);
                    }
                }
                StaticTypedArray::U16(v) => {
                    for &x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                StaticTypedArray::I16(v) => {
                    for &x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                StaticTypedArray::U32(v) => {
                    for &x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                StaticTypedArray::I32(v) => {
                    for &x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                StaticTypedArray::U64(v) => {
                    for &x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                StaticTypedArray::I64(v) => {
                    for &x in v {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                StaticTypedArray::F32(v) => {
                    for &x in v {
                        buf.extend_from_slice(&x.to_bits().to_le_bytes());
                    }
                }
                StaticTypedArray::F64(v) => {
                    for &x in v {
                        buf.extend_from_slice(&x.to_bits().to_le_bytes());
                    }
                }
                StaticTypedArray::String(v) => {
                    for &sid in v {
                        buf.extend_from_slice(&string_offsets[sid.0 as usize].to_le_bytes());
                    }
                }
            }
        }
    }
}

fn encode_annotation_elem_value(
    buf: &mut Vec<u8>,
    value: &StaticAnnotationValue,
    string_offsets: &[u32],
    patches: &mut Vec<PatchU32>,
) -> Result<(u8, Option<u32>, Option<PatchTarget>), Error> {
    match value {
        StaticAnnotationValue::Bool(v) => Ok((AVT::U1 as u8, Some(u32::from(*v)), None)),
        StaticAnnotationValue::I8(v) => Ok((AVT::I8 as u8, Some(*v as u8 as u32), None)),
        StaticAnnotationValue::U8(v) => Ok((AVT::U8 as u8, Some(u32::from(*v)), None)),
        StaticAnnotationValue::I16(v) => Ok((AVT::I16 as u8, Some(*v as u16 as u32), None)),
        StaticAnnotationValue::U16(v) => Ok((AVT::U16 as u8, Some(u32::from(*v)), None)),
        StaticAnnotationValue::I32(v) => Ok((AVT::I32 as u8, Some(*v as u32), None)),
        StaticAnnotationValue::U32(v) => Ok((AVT::U32 as u8, Some(*v), None)),
        StaticAnnotationValue::I64(v) => {
            align_to(buf, 4);
            let off = current_off(buf)?;
            buf.extend_from_slice(&v.to_le_bytes());
            Ok((AVT::I64 as u8, Some(off), None))
        }
        StaticAnnotationValue::U64(v) => {
            align_to(buf, 4);
            let off = current_off(buf)?;
            buf.extend_from_slice(&v.to_le_bytes());
            Ok((AVT::U64 as u8, Some(off), None))
        }
        StaticAnnotationValue::F32(v) => Ok((AVT::F32 as u8, Some(v.to_bits()), None)),
        StaticAnnotationValue::F64(v) => {
            align_to(buf, 4);
            let off = current_off(buf)?;
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
            Ok((AVT::F64 as u8, Some(off), None))
        }
        StaticAnnotationValue::String(sid) => Ok((
            AVT::String as u8,
            Some(string_offsets[sid.0 as usize]),
            None,
        )),
        StaticAnnotationValue::Record(cid) => {
            Ok((AVT::Record as u8, None, Some(PatchTarget::Class(*cid))))
        }
        StaticAnnotationValue::Method(mid) => {
            Ok((AVT::Method as u8, None, Some(PatchTarget::Method(*mid))))
        }
        StaticAnnotationValue::Enum(fid) => {
            Ok((AVT::Enum as u8, None, Some(PatchTarget::Field(*fid))))
        }
        StaticAnnotationValue::Annotation(aid) => Ok((
            AVT::Annotation as u8,
            None,
            Some(PatchTarget::Annotation(*aid)),
        )),
        StaticAnnotationValue::LiteralArray(lid) => Ok((
            AVT::LiteralArray as u8,
            None,
            Some(PatchTarget::LiteralArray(*lid)),
        )),
        StaticAnnotationValue::EmptyArray => {
            let off = current_off(buf)?;
            write_uleb128(buf, 0);
            Ok((AVT::Array as u8, Some(off), None))
        }
        StaticAnnotationValue::I32Array(vals) => {
            let off = current_off(buf)?;
            write_uleb128(buf, vals.len() as u32);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            Ok((AVT::ArrayI32 as u8, Some(off), None))
        }
        StaticAnnotationValue::StringArray(sids) => {
            let off = current_off(buf)?;
            write_uleb128(buf, sids.len() as u32);
            for &sid in sids {
                buf.extend_from_slice(&string_offsets[sid.0 as usize].to_le_bytes());
            }
            Ok((AVT::ArrayString as u8, Some(off), None))
        }
        StaticAnnotationValue::RecordArray(cids) => {
            let off = current_off(buf)?;
            write_uleb128(buf, cids.len() as u32);
            for &cid in cids {
                patches.push(PatchU32 {
                    at: buf.len(),
                    target: PatchTarget::Class(cid),
                });
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
            Ok((AVT::ArrayRecord as u8, Some(off), None))
        }
    }
}

fn write_tagged_ann_list(
    buf: &mut Vec<u8>,
    tag: u8,
    anns: &[StaticAnnotationId],
    ann_offsets: &[u32],
) {
    for &aid in anns {
        buf.push(tag);
        buf.extend_from_slice(&ann_offsets[aid.0 as usize].to_le_bytes());
    }
}

fn write_param_annotations_item(
    buf: &mut Vec<u8>,
    per_param: &[Vec<StaticAnnotationId>],
    ann_offsets: &[u32],
) {
    buf.extend_from_slice(&(per_param.len() as u32).to_le_bytes());
    for slot in per_param {
        buf.extend_from_slice(&(slot.len() as u32).to_le_bytes());
        for &aid in slot {
            buf.extend_from_slice(&ann_offsets[aid.0 as usize].to_le_bytes());
        }
    }
}
