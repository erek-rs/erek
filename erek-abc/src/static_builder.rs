//! Programmatic Safe Rust static `.abc` (`static_core` / ArkTS 1.2) container
//! writer ([`StaticAbcBuilder`]).
//!
//! [`StaticAbcBuilder`] constructs valid, Adler-32-checksummed `0.1.0.7`
//! (`72B` header, default), `0.0.0.6` (`72B` header), and `0.0.0.5` (`64B`
//! header) static `.abc` byte buffers in 100% pure Safe Rust, powering both
//! hermetic L1 fixture synthesis and [`crate::encode`] on
//! [`crate::Dialect::Static`] models.
//!
//! # `static_core/libarkfile` Layout & Ordering Invariants
//!
//! - **`CompareMUtf8ToMUtf8` Binary-Search Tables**: sorts top-level
//!   `header.class_idx` and `export_table` class descriptors by upstream
//!   `CompareMUtf8ToMUtf8` so `libarkfile::File::GetClassId` and runtime export
//!   lookups succeed, while allowing `RegionHeader`-only external classes to be
//!   omitted from `header.class_idx` (`in_header_class_idx = false`).
//! - **`MethodCompByName` Inline Method Ordering**: sorts defined inline
//!   `ClassItem::methods` by `(utf16_len, mutf8_bytes)` without perturbing
//!   caller-held [`StaticMethodId`] / `RegionHeader::method_idx` slots.
//! - **`0.0.0.6` vs. `0.1.0.7` Export Table & 1-Byte-Aligned Metadata**: emits
//!   `N × 4B` entry-count export tables on `0.0.0.6`, and byte-sized
//!   `[has_metadata: u32, ...]` export tables on `0.1.0.7` (supporting unpadded
//!   1-byte-aligned `export_metadata` blobs where `literalarray_idx_off`,
//!   `index_section_off`, and `lnp_idx_off` follow immediately without 4-byte
//!   padding when `meta_len % 4 != 0`).
//! - **Multi-Region `IndexSection` Partitioning (`MAX_INDEX_16 = 65,534`)**:
//!   automatically splits classes across multiple `ClassItem`-bounded `40`-byte
//!   `IndexHeader` regions whenever `class_idx`, `method_idx`, `field_idx`, or
//!   `proto_idx` exceeds `65,534` `u16` entries, relocating per-method static
//!   bytecode operands via [`crate::isa::relocate_static_entity_id`].
//! - **Full Static Wire Fidelity**: encodes swapped static `TypeId` (`TAGGED =
//!   0x0d`, `REFERENCE = 0x0e`), `SourceLanguage::ETS = 5`, `SLEB128`
//!   `INT_VALUE` and inline/8-byte `VALUE` fields, static `LiteralTag`
//!   (`BIGINT = 0x06`, `ASYNCMETHOD = 0x18`, homogeneous `ARRAY_*`), full
//!   scalar/array/nested annotations, and multi-row DWARF/LNP debug tables.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::HashMap;

use crate::error::Error;
use crate::file::adler32_abc;
use crate::isa::{
    EntityId, STATIC_SOURCE_LANG_ETS, STATIC_TYPE_ID_F32, STATIC_TYPE_ID_F64, STATIC_TYPE_ID_I8,
    STATIC_TYPE_ID_I16, STATIC_TYPE_ID_I32, STATIC_TYPE_ID_I64, STATIC_TYPE_ID_REFERENCE,
    STATIC_TYPE_ID_TAGGED, STATIC_TYPE_ID_U1, STATIC_TYPE_ID_U8, STATIC_TYPE_ID_U16,
    STATIC_TYPE_ID_U32, STATIC_TYPE_ID_U64, STATIC_TYPE_ID_VOID, STATIC_VERSION_BYTES,
    StaticBytecode, StaticEntityKind, StaticOperand, Version, encode_static,
    relocate_static_entity_id,
};
use crate::string_pool::mutf8_encode_cow;
use crate::types::{AccessFlags, AnnotationValueType as AVT, Dialect, SourceLang};

const MAGIC: [u8; 8] = *b"PANDA\0\0\0";
const STATIC_V5_HEADER_SIZE: usize = 64;
const STATIC_V6_V7_HEADER_SIZE: usize = 72;
const PRIMITIVE_CLASS_IDX_COUNT: u32 = 12;
const MAX_INDEX_16: usize = (u16::MAX as usize) - 1; // 65,534
const MAX_STRING_UTF16_LEN: u32 = 0x7fff_ffff;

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
    #[inline]
    pub(crate) const fn from_raw_internal(raw: u32) -> Self {
        Self(raw)
    }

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
    /// `void` return type (`TypeId::VOID = 0x00`).
    Void,
    /// 1-bit boolean (`u1`, `TypeId::U1 = 0x02`).
    Bool,
    /// Signed 8-bit integer (`i8`, `TypeId::I8 = 0x03`).
    I8,
    /// Unsigned 8-bit integer (`u8`, `TypeId::U8 = 0x04`).
    U8,
    /// Signed 16-bit integer (`i16`, `TypeId::I16 = 0x05`).
    I16,
    /// Unsigned 16-bit integer (`u16`, `TypeId::U16 = 0x06`).
    U16,
    /// Signed 32-bit integer (`i32`, `TypeId::I32 = 0x07`).
    I32,
    /// Unsigned 32-bit integer (`u32`, `TypeId::U32 = 0x08`).
    U32,
    /// 32-bit IEEE-754 float (`f32`, `TypeId::F32 = 0x09`).
    F32,
    /// 64-bit IEEE-754 float (`f64`, `TypeId::F64 = 0x0a`).
    F64,
    /// Signed 64-bit integer (`i64`, `TypeId::I64 = 0x0b`).
    I64,
    /// Unsigned 64-bit integer (`u64`, `TypeId::U64 = 0x0c`).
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
    /// `static_core` `LiteralTag::TAGVALUE = 0x00` (`1` byte).
    TagValue(u8),
    /// `static_core` `LiteralTag::BOOL = 0x01` (`1` byte).
    Bool(bool),
    /// `static_core` `LiteralTag::INTEGER = 0x02` signed 32-bit integer.
    I32(i32),
    /// `static_core` `LiteralTag::INTEGER = 0x02` unsigned 32-bit integer.
    U32(u32),
    /// `static_core` `LiteralTag::FLOAT = 0x03` IEEE-754 `f32`.
    F32(f32),
    /// `static_core` `LiteralTag::DOUBLE = 0x04` IEEE-754 `f64`.
    F64(f64),
    /// `static_core` `LiteralTag::STRING = 0x05` `StringItem` offset.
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
    /// `ARRAY_U1` (`0x0b`) boolean elements.
    U1(Vec<bool>),
    /// `ARRAY_U8` (`0x0c`) unsigned 8-bit integer elements.
    U8(Vec<u8>),
    /// `ARRAY_I8` (`0x0d`) signed 8-bit integer elements.
    I8(Vec<i8>),
    /// `ARRAY_U16` (`0x0e`) unsigned 16-bit integer elements.
    U16(Vec<u16>),
    /// `ARRAY_I16` (`0x0f`) signed 16-bit integer elements.
    I16(Vec<i16>),
    /// `ARRAY_U32` (`0x10`) unsigned 32-bit integer elements.
    U32(Vec<u32>),
    /// `ARRAY_I32` (`0x11`) signed 32-bit integer elements.
    I32(Vec<i32>),
    /// `ARRAY_U64` (`0x12`) unsigned 64-bit integer elements.
    U64(Vec<u64>),
    /// `ARRAY_I64` (`0x13`) signed 64-bit integer elements.
    I64(Vec<i64>),
    /// `ARRAY_F32` (`0x14`) IEEE-754 `f32` elements.
    F32(Vec<f32>),
    /// `ARRAY_F64` (`0x15`) IEEE-754 `f64` elements.
    F64(Vec<f64>),
    /// `ARRAY_STRING` (`0x16`) `StringItem` handle elements.
    String(Vec<StaticStringId>),
}

/// Target of a method-handle annotation value in [`StaticAbcBuilder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StaticMethodHandleTarget {
    /// Method target (`INVOKE_*`).
    Method(StaticMethodId),
    /// Field target (`PUT_*` / `GET_*`).
    Field(StaticFieldId),
}

/// Element value inside a static `AnnotationItem`.
#[derive(Clone, Debug, PartialEq)]
pub enum StaticAnnotationValue {
    /// 1-bit boolean scalar (`'1'`).
    Bool(bool),
    /// Signed 8-bit integer scalar (`'2'`).
    I8(i8),
    /// Unsigned 8-bit integer scalar (`'3'`).
    U8(u8),
    /// Signed 16-bit integer scalar (`'4'`).
    I16(i16),
    /// Unsigned 16-bit integer scalar (`'5'`).
    U16(u16),
    /// Signed 32-bit integer scalar (`'6'`).
    I32(i32),
    /// Unsigned 32-bit integer scalar (`'7'`).
    U32(u32),
    /// Signed 64-bit integer scalar (`'8'`).
    I64(i64),
    /// Unsigned 64-bit integer scalar (`'9'`).
    U64(u64),
    /// 32-bit IEEE-754 float scalar (`'A'`).
    F32(f32),
    /// 64-bit IEEE-754 float scalar (`'B'`).
    F64(f64),
    /// `StringItem` reference (`'C'`).
    String(StaticStringId),
    /// `ClassItem` descriptor reference (`'D'`).
    Record(StaticClassId),
    /// `MethodItem` reference (`'E'`).
    Method(StaticMethodId),
    /// Enum `FieldItem` reference (`'F'`).
    Enum(StaticFieldId),
    /// Nested `AnnotationItem` reference (`'G'`).
    Annotation(StaticAnnotationId),
    /// `MethodHandleItem` reference (`'J'`).
    MethodHandle {
        /// Raw `MethodHandleType` discriminant (`0..=8`).
        handle_type: u8,
        /// Referenced method or field handle.
        target: StaticMethodHandleTarget,
    },
    /// `LiteralArrayItem` reference (`'#'`).
    LiteralArray(StaticLiteralArrayId),
    /// Void sentinel (`'I'`).
    Void,
    /// Null string pointer sentinel (`'*'`).
    StringNullptr,
    /// Untyped empty annotation array (`tag = b'H'` / `TypeId::VOID`, `count = 0`).
    EmptyArray,
    /// Typed `bool[]` annotation array (`'K'`).
    U1Array(Vec<bool>),
    /// Typed `i8[]` annotation array (`'L'`).
    I8Array(Vec<i8>),
    /// Typed `u8[]` annotation array (`'M'`).
    U8Array(Vec<u8>),
    /// Typed `i16[]` annotation array (`'N'`).
    I16Array(Vec<i16>),
    /// Typed `u16[]` annotation array (`'O'`).
    U16Array(Vec<u16>),
    /// Typed `i32[]` annotation array (`'P'`).
    I32Array(Vec<i32>),
    /// Typed `u32[]` annotation array (`'Q'`).
    U32Array(Vec<u32>),
    /// Typed `i64[]` annotation array (`'R'`).
    I64Array(Vec<i64>),
    /// Typed `u64[]` annotation array (`'S'`).
    U64Array(Vec<u64>),
    /// Typed `f32[]` annotation array (`'T'`).
    F32Array(Vec<f32>),
    /// Typed `f64[]` annotation array (`'U'`).
    F64Array(Vec<f64>),
    /// Typed `StringItem[]` annotation array (`'V'`).
    StringArray(Vec<StaticStringId>),
    /// Typed `ClassItem[]` annotation array (`'W'`).
    RecordArray(Vec<StaticClassId>),
    /// Typed `MethodItem[]` annotation array (`'X'`).
    MethodArray(Vec<StaticMethodId>),
    /// Typed enum `FieldItem[]` annotation array (`'Y'`).
    EnumArray(Vec<StaticFieldId>),
    /// Typed nested `AnnotationItem[]` annotation array (`'Z'`).
    AnnotationArray(Vec<StaticAnnotationId>),
    /// Typed `MethodHandleItem[]` annotation array (`'@'`).
    MethodHandleArray(Vec<(u8, StaticMethodHandleTarget)>),
}

/// Symbolic entity target for relocate-capable static bytecode emission
/// ([`StaticAbcBuilder::method_set_body_with_relocs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StaticCodeEntity {
    /// Relocate `StaticEntityKind::StringId` to a `StringItem` file byte offset.
    String(StaticStringId),
    /// Relocate `StaticEntityKind::TypeId` to a per-region `class_idx` slot.
    Type(StaticType),
    /// Relocate `StaticEntityKind::MethodId` to a per-region `method_idx` slot.
    Method(StaticMethodId),
    /// Relocate `StaticEntityKind::FieldId` to a per-region `field_idx` slot.
    Field(StaticFieldId),
    /// Relocate `StaticEntityKind::LiteralarrayId` to a header `literalarray_idx` slot.
    LiteralArray(StaticLiteralArrayId),
}

/// Explicit entity operand relocation entry for a static instruction at
/// `insn_index` (`entity_ordinal` in `StaticBytecode::entity_operands_inline`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticCodeReloc {
    /// 0-based instruction index within the method's `StaticBytecode` slice.
    pub insn_index: u32,
    /// 0-based entity-operand ordinal on that instruction.
    pub entity_ordinal: u32,
    /// Symbolic builder handle to patch into the operand slot.
    pub target: StaticCodeEntity,
}

/// Named element of an `AnnotationItem`.
#[derive(Clone, Debug, PartialEq)]
pub struct StaticAnnotationElem {
    /// Interned element key name handle.
    pub name: StaticStringId,
    /// Element value payload.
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
    /// Inclusive start instruction index of the guarded try range.
    pub start_insn: u32,
    /// Exclusive end instruction index of the guarded try range.
    pub end_insn: u32,
    /// Ordered catch and catch-all handlers for this try range.
    pub catches: Vec<StaticCatchDef>,
}

/// Raw byte-PC catch handler for low-level or boundary/corrupt container tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticRawCatchDef {
    /// Exception class handle, or `None` for `.catchall`.
    pub type_class: Option<StaticClassId>,
    /// Raw handler byte PC inside the `CodeItem` instruction stream.
    pub handler_pc: u32,
    /// Raw handler byte span inside the `CodeItem` instruction stream.
    pub code_size: u32,
}

/// Local variable scope entry for [`StaticMethodDebugDef`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticDebugLocalDef {
    /// Virtual register number (`-1` for accumulator).
    pub reg: i32,
    /// Local variable identifier string handle.
    pub name: StaticStringId,
    /// Local variable display type string handle.
    pub type_name: StaticStringId,
    /// Optional extended type signature (`START_LOCAL_EXTENDED`).
    pub type_signature: Option<StaticStringId>,
    /// Inclusive start instruction index of the variable's live range.
    pub start_insn: u32,
    /// Exclusive end instruction index of the variable's live range.
    pub end_insn: u32,
}

/// Optional DWARF / `LineNumberProgram` debug info attached to a defined method.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StaticMethodDebugDef {
    /// Initial 1-based line number (`line_start` in `DebugInfoItem`).
    pub line_start: u32,
    /// Optional per-method `SET_FILE` override string handle.
    pub source_file: Option<StaticStringId>,
    /// Optional `SET_SOURCE_CODE` inline source text string handle.
    pub source_code: Option<StaticStringId>,
    /// Ordered parameter name handles (`DebugInfoItem::parameters`).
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
    descriptor: Box<[u8]>,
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
        multi_region_relocs: Vec<(u32, u32, StaticCodeEntity)>,
    },
    Relocated {
        num_vregs: u32,
        num_args: u32,
        bytes: Vec<u8>,
        insn_offsets: Vec<u32>,
        relocs: Vec<(u32, u32, StaticCodeEntity)>,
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
    debug_param_name_slots: Option<Vec<Option<StaticStringId>>>,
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
struct LiteralArrayEntry {
    def: LiteralArrayDef,
    in_header_table: bool,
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
    MethodHandle(usize),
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
    strings: Vec<Box<[u8]>>,
    string_lookup: HashMap<Box<[u8]>, StaticStringId>,
    classes: Vec<ClassDef>,
    protos: Vec<ProtoDef>,
    fields: Vec<FieldDef>,
    methods: Vec<MethodDef>,
    literal_arrays: Vec<LiteralArrayEntry>,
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
        let raw = mutf8_encode_cow(text);
        self.intern_mutf8(&raw)
    }

    /// Intern (deduplicated in insertion order) raw MUTF-8 bytes (without a
    /// trailing NUL byte) losslessly into the container's `StringItem` section,
    /// preserving lone surrogates (`ED A0..BF 80..BF`) byte-for-byte.
    pub fn intern_mutf8(&mut self, mutf8_bytes: &[u8]) -> StaticStringId {
        let clean = sanitize_mutf8_cow(mutf8_bytes);
        if let Some(&existing) = self.string_lookup.get(clean.as_ref()) {
            return existing;
        }
        let id = StaticStringId(self.strings.len() as u32);
        let owned: Box<[u8]> = clean.into_owned().into_boxed_slice();
        self.strings.push(owned.clone());
        self.string_lookup.insert(owned, id);
        id
    }

    /// Add a defined (`is_external = false`) class/record with default
    /// `SourceLang::ArkTs` (`STATIC_SOURCE_LANG_ETS = 5`).
    pub fn add_class(&mut self, descriptor: &str, access_flags: AccessFlags) -> StaticClassId {
        let raw = mutf8_encode_cow(descriptor);
        self.add_class_mutf8(&raw, access_flags)
    }

    /// Add a defined (`is_external = false`) class/record from raw MUTF-8
    /// descriptor bytes.
    pub fn add_class_mutf8(
        &mut self,
        descriptor_mutf8: &[u8],
        access_flags: AccessFlags,
    ) -> StaticClassId {
        let id = StaticClassId(self.classes.len() as u32);
        let descriptor = sanitize_mutf8_cow(descriptor_mutf8)
            .into_owned()
            .into_boxed_slice();
        self.classes.push(ClassDef {
            descriptor,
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
        let raw = mutf8_encode_cow(descriptor);
        self.add_external_class_mutf8(&raw, true)
    }

    /// Add an external (`ForeignClassItem`) class/type referenced only via
    /// `RegionHeader::class_idx` (omitted from top-level `header.class_idx`).
    pub fn add_region_only_external_class(&mut self, descriptor: &str) -> StaticClassId {
        let raw = mutf8_encode_cow(descriptor);
        self.add_external_class_mutf8(&raw, false)
    }

    /// Add an external (`ForeignClassItem`) class/type from raw MUTF-8
    /// descriptor bytes with explicit top-level `header.class_idx` visibility.
    pub fn add_external_class_mutf8(
        &mut self,
        descriptor_mutf8: &[u8],
        in_header_class_idx: bool,
    ) -> StaticClassId {
        let id = StaticClassId(self.classes.len() as u32);
        let descriptor = sanitize_mutf8_cow(descriptor_mutf8)
            .into_owned()
            .into_boxed_slice();
        self.classes.push(ClassDef {
            descriptor,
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
        self.add_field_with_name_id(owner, name_id, field_type, access_flags, initial_value)
    }

    /// Add a defined field using a pre-interned [`StaticStringId`] name.
    pub fn add_field_with_name_id(
        &mut self,
        owner: StaticClassId,
        name: StaticStringId,
        field_type: StaticType,
        access_flags: AccessFlags,
        initial_value: Option<StaticFieldInit>,
    ) -> StaticFieldId {
        let id = StaticFieldId(self.fields.len() as u32);
        self.fields.push(FieldDef {
            owner,
            name,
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
        self.add_external_field_with_name_id(owner, name_id, field_type, access_flags)
    }

    /// Add an external (`ForeignFieldItem`) field using a pre-interned
    /// [`StaticStringId`] name.
    pub fn add_external_field_with_name_id(
        &mut self,
        owner: StaticClassId,
        name: StaticStringId,
        field_type: StaticType,
        access_flags: AccessFlags,
    ) -> StaticFieldId {
        let id = StaticFieldId(self.fields.len() as u32);
        self.fields.push(FieldDef {
            owner,
            name,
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
        self.add_method_with_name_id(owner, name_id, proto, access_flags)
    }

    /// Add a defined method using a pre-interned [`StaticStringId`] name.
    pub fn add_method_with_name_id(
        &mut self,
        owner: StaticClassId,
        name: StaticStringId,
        proto: StaticProtoId,
        access_flags: AccessFlags,
    ) -> StaticMethodId {
        let id = StaticMethodId(self.methods.len() as u32);
        self.methods.push(MethodDef {
            owner,
            proto,
            name,
            access_flags,
            is_external: false,
            source_lang: StagedSourceLang::Typed(SourceLang::ArkTs),
            body: None,
            try_blocks: Vec::new(),
            debug_info: None,
            debug_param_name_slots: None,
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
        self.add_external_method_with_name_id(owner, name_id, proto, access_flags)
    }

    /// Add an external (`ForeignMethodItem`) method using a pre-interned
    /// [`StaticStringId`] name.
    pub fn add_external_method_with_name_id(
        &mut self,
        owner: StaticClassId,
        name: StaticStringId,
        proto: StaticProtoId,
        access_flags: AccessFlags,
    ) -> StaticMethodId {
        let id = StaticMethodId(self.methods.len() as u32);
        self.methods.push(MethodDef {
            owner,
            proto,
            name,
            access_flags,
            is_external: true,
            source_lang: StagedSourceLang::None,
            body: None,
            try_blocks: Vec::new(),
            debug_info: None,
            debug_param_name_slots: None,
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
    /// Returns [`Error::BytecodeEncode`] if static ISA instruction encoding fails.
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
        let sanitized = sanitize_wide_entity_operands_for_encode(program);
        let crate::isa::EncodedCode {
            code: bytes,
            inst_offsets: insn_offsets,
        } = encode_static(&sanitized)?;

        let mut string_relocs = Vec::new();
        let mut multi_region_relocs = Vec::new();
        let num_classes = self.classes.len() as u32;
        let num_methods = self.methods.len() as u32;
        let num_fields = self.fields.len() as u32;
        let num_lits = self.literal_arrays.len() as u32;
        for (insn_idx, insn) in program.iter().enumerate() {
            let byte_off = insn_offsets[insn_idx];
            let (ops, ops_len) = insn.entity_operands_inline();
            for (ent_ord, &(kind, eid)) in ops[..ops_len].iter().enumerate() {
                let ord = ent_ord as u32;
                match kind {
                    StaticEntityKind::StringId => {
                        let sid = StaticStringId(eid.0);
                        string_relocs.push((byte_off, ord, sid));
                        if (sid.0 as usize) < self.strings.len() {
                            multi_region_relocs.push((
                                byte_off,
                                ord,
                                StaticCodeEntity::String(sid),
                            ));
                        }
                    }
                    StaticEntityKind::TypeId => {
                        if let Some(prim_ty) = static_type_from_primitive_region_idx(eid.0) {
                            multi_region_relocs.push((
                                byte_off,
                                ord,
                                StaticCodeEntity::Type(prim_ty),
                            ));
                        } else if eid.0 >= PRIMITIVE_CLASS_IDX_COUNT
                            && (eid.0 - PRIMITIVE_CLASS_IDX_COUNT) < num_classes
                        {
                            let cid = StaticClassId(eid.0 - PRIMITIVE_CLASS_IDX_COUNT);
                            multi_region_relocs.push((
                                byte_off,
                                ord,
                                StaticCodeEntity::Type(StaticType::Reference(cid)),
                            ));
                        }
                    }
                    StaticEntityKind::MethodId => {
                        if eid.0 < num_methods {
                            multi_region_relocs.push((
                                byte_off,
                                ord,
                                StaticCodeEntity::Method(StaticMethodId(eid.0)),
                            ));
                        }
                    }
                    StaticEntityKind::FieldId => {
                        if eid.0 < num_fields {
                            multi_region_relocs.push((
                                byte_off,
                                ord,
                                StaticCodeEntity::Field(StaticFieldId(eid.0)),
                            ));
                        }
                    }
                    StaticEntityKind::LiteralarrayId => {
                        if eid.0 < num_lits {
                            multi_region_relocs.push((
                                byte_off,
                                ord,
                                StaticCodeEntity::LiteralArray(StaticLiteralArrayId(eid.0)),
                            ));
                        }
                    }
                }
            }
        }

        let m = self
            .methods
            .get_mut(method.0 as usize)
            .ok_or_else(|| Error::Malformed {
                field: "method",
                context: format!("invalid StaticMethodId({})", method.0),
            })?;
        m.body = Some(StagedCodeBody::Encoded {
            num_vregs,
            num_args,
            bytes,
            insn_offsets,
            string_relocs,
            multi_region_relocs,
        });
        Ok(())
    }

    /// Encode `program` via [`encode_static`] and attach explicit symbolic
    /// [`StaticCodeReloc`] entries across all 5 [`StaticEntityKind`]s, enabling
    /// per-region `u16` entity relocation when subtables exceed `MAX_INDEX_16`
    /// (`65,534`).
    ///
    /// Returns [`Error::BytecodeEncode`] if static ISA instruction encoding fails.
    pub fn method_set_body_with_relocs(
        &mut self,
        method: StaticMethodId,
        num_vregs: u32,
        num_args: u32,
        program: &[StaticBytecode],
        relocs: &[StaticCodeReloc],
    ) -> Result<(), Error> {
        let is_ext = self
            .methods
            .get(method.0 as usize)
            .ok_or_else(|| Error::Malformed {
                field: "method",
                context: format!("invalid StaticMethodId({})", method.0),
            })?
            .is_external;
        if is_ext {
            return Err(Error::Malformed {
                field: "method",
                context: "external method cannot carry a CodeItem body".into(),
            });
        }
        let sanitized = sanitize_wide_entity_operands_for_encode(program);
        let crate::isa::EncodedCode {
            code: bytes,
            inst_offsets: insn_offsets,
        } = encode_static(&sanitized)?;
        let mut staged_relocs = Vec::with_capacity(relocs.len());
        for r in relocs {
            let Some(&byte_off) = insn_offsets.get(r.insn_index as usize) else {
                return Err(Error::Malformed {
                    field: "code_relocation",
                    context: format!(
                        "relocation insn_index {} out of bounds for {} instructions",
                        r.insn_index,
                        insn_offsets.len()
                    ),
                });
            };
            staged_relocs.push((byte_off, r.entity_ordinal, r.target));
        }
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.body = Some(StagedCodeBody::Relocated {
                num_vregs,
                num_args,
                bytes,
                insn_offsets,
                relocs: staged_relocs,
            });
        }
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

    /// Set optional per-parameter presence slots (`None` -> wire `0` for unnamed
    /// parameters) overriding `StaticMethodDebugDef::param_names` on `method`.
    pub fn method_set_debug_param_slots(
        &mut self,
        method: StaticMethodId,
        slots: Vec<Option<StaticStringId>>,
    ) {
        if let Some(m) = self.methods.get_mut(method.0 as usize) {
            m.debug_param_name_slots = Some(slots);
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
        self.literal_arrays.push(LiteralArrayEntry {
            def: LiteralArrayDef::Tagged(elems),
            in_header_table: true,
        });
        id
    }

    /// Add an unindexed heterogeneous tagged `LiteralArrayItem` (emitted for
    /// `AnnotationValue::LiteralArray` without adding an entry to
    /// `header.literalarray_idx`).
    pub(crate) fn add_unindexed_literal_array(
        &mut self,
        elems: Vec<StaticLiteralElem>,
    ) -> StaticLiteralArrayId {
        let id = StaticLiteralArrayId(self.literal_arrays.len() as u32);
        self.literal_arrays.push(LiteralArrayEntry {
            def: LiteralArrayDef::Tagged(elems),
            in_header_table: false,
        });
        id
    }

    /// Add a homogeneous typed `LiteralArrayItem` in canonical `static_core`
    /// `AsmEmitter` wire layout (`[2 + len: u32, ARRAY_*: u8, len: u32, raw_elements...]`).
    pub fn add_typed_literal_array(&mut self, array: StaticTypedArray) -> StaticLiteralArrayId {
        let id = StaticLiteralArrayId(self.literal_arrays.len() as u32);
        self.literal_arrays.push(LiteralArrayEntry {
            def: LiteralArrayDef::Typed {
                array,
                compact: false,
            },
            in_header_table: true,
        });
        id
    }

    /// Add an unindexed homogeneous typed `LiteralArrayItem` (for
    /// `AnnotationValue::LiteralArray`).
    pub(crate) fn add_unindexed_typed_literal_array(
        &mut self,
        array: StaticTypedArray,
    ) -> StaticLiteralArrayId {
        let id = StaticLiteralArrayId(self.literal_arrays.len() as u32);
        self.literal_arrays.push(LiteralArrayEntry {
            def: LiteralArrayDef::Typed {
                array,
                compact: false,
            },
            in_header_table: false,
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
        self.literal_arrays.push(LiteralArrayEntry {
            def: LiteralArrayDef::Typed {
                array,
                compact: true,
            },
            in_header_table: true,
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
        if let Some(entry) = self.literal_arrays.get_mut(lit.0 as usize)
            && let LiteralArrayDef::Tagged(elems) = &mut entry.def
        {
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

        let mut string_stats = Vec::with_capacity(self.strings.len());
        for s in &self.strings {
            let stats = mutf8_string_stats(s).ok_or_else(|| Error::Malformed {
                field: "string_item",
                context: "MUTF-8 string UTF-16 length exceeded 0x7fff_ffff".into(),
            })?;
            string_stats.push(stats);
        }

        // Precompute `MethodCompByName` (`(utf16_len, mutf8_bytes)`, stable on
        // ties/overloads) inline emission order for every defined class without
        // renumbering `StaticMethodId`.
        let mut sorted_class_methods: Vec<Vec<StaticMethodId>> =
            Vec::with_capacity(self.classes.len());
        for cls in &self.classes {
            if cls.is_external {
                sorted_class_methods.push(Vec::new());
                continue;
            }
            let mut mlist = cls.methods.clone();
            mlist.sort_by(|a, b| {
                let na = self.methods[a.0 as usize].name.0 as usize;
                let nb = self.methods[b.0 as usize].name.0 as usize;
                string_stats[na]
                    .0
                    .cmp(&string_stats[nb].0)
                    .then_with(|| compare_mutf8(&self.strings[na], &self.strings[nb]))
            });
            sorted_class_methods.push(mlist);
        }

        let region_class_count = PRIMITIVE_CLASS_IDX_COUNT as usize + self.classes.len();
        let single_region = region_class_count <= MAX_INDEX_16
            && self.methods.len() <= MAX_INDEX_16
            && self.fields.len() <= MAX_INDEX_16
            && self.protos.len() <= MAX_INDEX_16;
        let region_plan = if single_region {
            RegionPlan::Single
        } else {
            RegionPlan::Multi(self.build_multi_region_plan(&sorted_class_methods)?)
        };
        let mut region_first_off = match &region_plan {
            RegionPlan::Single => Vec::new(),
            RegionPlan::Multi(mp) => vec![None; mp.regions.len()],
        };

        // Precompute dense `header.literalarray_idx` indices for indexed literal arrays.
        let mut lit_header_indices: Vec<Option<u32>> =
            Vec::with_capacity(self.literal_arrays.len());
        let mut next_header_lit_idx = 0u32;
        for entry in &self.literal_arrays {
            if entry.in_header_table {
                lit_header_indices.push(Some(next_header_lit_idx));
                next_header_lit_idx =
                    next_header_lit_idx
                        .checked_add(1)
                        .ok_or_else(|| Error::Malformed {
                            field: "literal_array",
                            context: "literalarray_idx exceeded u32::MAX entries".into(),
                        })?;
            } else {
                lit_header_indices.push(None);
            }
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
        for (s, &stats) in self.strings.iter().zip(&string_stats) {
            let off = current_off(&buf)?;
            write_mutf8_bytes_with_stats(&mut buf, s, stats);
            string_offsets.push(off);
        }
        let fallback_empty_str_off = if needs_fallback_empty_str {
            if let Some(&id) = self.string_lookup.get(b"".as_slice()) {
                string_offsets[id.0 as usize]
            } else {
                let off = current_off(&buf)?;
                write_mutf8_bytes_with_stats(&mut buf, b"", (0, 1));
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
                if let RegionPlan::Multi(mp) = &region_plan {
                    mark_region_off(&mut region_first_off, mp.class_reg[idx], off);
                }
                write_mutf8_bytes_item(&mut buf, &cls.descriptor)?;
                class_offsets[idx] = off;
            }
        }
        for (idx, fld) in self.fields.iter().enumerate() {
            if fld.is_external {
                let off = current_off(&buf)?;
                let reg_idx = match &region_plan {
                    RegionPlan::Single => 0,
                    RegionPlan::Multi(mp) => {
                        let r = mp.field_reg[idx];
                        mark_region_off(&mut region_first_off, r, off);
                        r
                    }
                };
                let class_idx = region_plan.class_slot(reg_idx, fld.owner)?;
                let type_idx = region_plan.type_slot(reg_idx, fld.field_type)?;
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
                let reg_idx = match &region_plan {
                    RegionPlan::Single => 0,
                    RegionPlan::Multi(mp) => {
                        let r = mp.method_reg[idx];
                        mark_region_off(&mut region_first_off, r, off);
                        r
                    }
                };
                let class_idx = region_plan.class_slot(reg_idx, mth.owner)?;
                let proto_idx = region_plan.proto_slot(reg_idx, mth.proto)?;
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
        for (p_idx, proto) in self.protos.iter().enumerate() {
            align_to(&mut buf, 2);
            let off = current_off(&buf)?;
            let reg_idx = match &region_plan {
                RegionPlan::Single => 0,
                RegionPlan::Multi(mp) => {
                    let r = mp.proto_reg[p_idx];
                    mark_region_off(&mut region_first_off, r, off);
                    r
                }
            };
            write_static_proto_item(&mut buf, proto, &region_plan, reg_idx)?;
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
            let m_reg_idx = match &region_plan {
                RegionPlan::Single => 0,
                RegionPlan::Multi(mp) => mp.method_reg[m_idx],
            };
            let insn_offsets_slice: &[u32] = match &mth.body {
                Some(
                    StagedCodeBody::Encoded { insn_offsets, .. }
                    | StagedCodeBody::Relocated { insn_offsets, .. },
                ) => insn_offsets,
                _ => &[],
            };
            let code_byte_len: u32 = match &mth.body {
                Some(
                    StagedCodeBody::Encoded { bytes, .. }
                    | StagedCodeBody::Relocated { bytes, .. }
                    | StagedCodeBody::Raw { bytes, .. },
                ) => bytes.len() as u32,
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
                if let Some(slots) = &mth.debug_param_name_slots {
                    write_uleb128(&mut buf, slots.len() as u32);
                    for slot in slots {
                        match slot {
                            Some(pname) => {
                                write_uleb128(&mut buf, string_offsets[pname.0 as usize]);
                            }
                            None => write_uleb128(&mut buf, 0),
                        }
                    }
                } else {
                    write_uleb128(&mut buf, dbg.param_names.len() as u32);
                    for pname in &dbg.param_names {
                        write_uleb128(&mut buf, string_offsets[pname.0 as usize]);
                    }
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
                        multi_region_relocs,
                    } => {
                        let mut patched = bytes.clone();
                        if matches!(region_plan, RegionPlan::Single) {
                            for &(byte_off, op_idx, str_id) in string_relocs {
                                if let Some(&str_off) = string_offsets.get(str_id.0 as usize) {
                                    let start = byte_off as usize;
                                    relocate_static_entity_id(
                                        &mut patched[start..],
                                        op_idx,
                                        EntityId(str_off),
                                    )
                                    .map_err(|e| {
                                        Error::Malformed {
                                            field: "code_relocation",
                                            context: e.to_string(),
                                        }
                                    })?;
                                }
                            }
                        } else {
                            apply_static_code_relocs(
                                &mut patched,
                                multi_region_relocs,
                                &region_plan,
                                m_reg_idx,
                                &string_offsets,
                                &lit_header_indices,
                            )?;
                        }
                        (
                            *num_vregs,
                            *num_args,
                            patched,
                            Some(insn_offsets.as_slice()),
                        )
                    }
                    StagedCodeBody::Relocated {
                        num_vregs,
                        num_args,
                        bytes,
                        insn_offsets,
                        relocs,
                    } => {
                        let mut patched = bytes.clone();
                        apply_static_code_relocs(
                            &mut patched,
                            relocs,
                            &region_plan,
                            m_reg_idx,
                            &string_offsets,
                            &lit_header_indices,
                        )?;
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
                    write_try_block(
                        &mut buf,
                        tb,
                        insn_offs_opt,
                        code_byte_len,
                        &region_plan,
                        m_reg_idx,
                    )?;
                }
                method_code_offsets[m_idx] = Some(code_off);
            }
        }

        // 5. Emit `LiteralArrayItem`s (recording 4-byte patches for method & nested array refs).
        let mut patches: Vec<PatchU32> = Vec::new();
        let mut staged_method_handles: Vec<(u8, StaticMethodHandleTarget)> = Vec::new();
        let mut lit_offsets = Vec::with_capacity(self.literal_arrays.len());
        let mut header_lit_offsets = Vec::with_capacity(next_header_lit_idx as usize);
        for entry in &self.literal_arrays {
            align_to(&mut buf, 4);
            let off = current_off(&buf)?;
            write_static_literal_array(&mut buf, &entry.def, &string_offsets, &mut patches);
            lit_offsets.push(off);
            if entry.in_header_table {
                header_lit_offsets.push(off);
            }
        }

        // 6. Emit `AnnotationItem`s (plus 8-byte scalar64 and value-array subitems)
        //    and `ParamAnnotationsItem`s.
        let mut ann_offsets = Vec::with_capacity(self.annotations.len());
        for (a_idx, ann) in self.annotations.iter().enumerate() {
            let mut elem_payloads: Vec<(u8, Option<u32>, Option<PatchTarget>)> =
                Vec::with_capacity(ann.elements.len());
            for elem in &ann.elements {
                let encoded = encode_annotation_elem_value(
                    &mut buf,
                    &elem.value,
                    &string_offsets,
                    &mut patches,
                    &mut staged_method_handles,
                )?;
                elem_payloads.push(encoded);
            }
            align_to(&mut buf, 2);
            let ann_off = current_off(&buf)?;
            let reg_idx = match &region_plan {
                RegionPlan::Single => 0,
                RegionPlan::Multi(mp) => {
                    let r = mp.ann_reg[a_idx];
                    mark_region_off(&mut region_first_off, r, ann_off);
                    r
                }
            };
            let class_idx = region_plan.class_slot(reg_idx, ann.class)?;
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

        // 7. Emit defined `ClassItem`s (with inline `FieldItem`s in declaration
        //    order and inline `MethodItem`s in `MethodCompByName` order).
        for (c_idx, cls) in self.classes.iter().enumerate() {
            if cls.is_external {
                continue;
            }
            let cls_cid = StaticClassId(c_idx as u32);
            let cls_off = current_off(&buf)?;
            class_offsets[c_idx] = cls_off;
            let cls_reg_idx = match &region_plan {
                RegionPlan::Single => 0,
                RegionPlan::Multi(mp) => {
                    let r = mp.class_reg[c_idx];
                    mark_region_off(&mut region_first_off, r, cls_off);
                    r
                }
            };

            write_mutf8_bytes_item(&mut buf, &cls.descriptor)?;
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
                for &iface in &cls.interfaces {
                    let iface_idx = region_plan.class_slot(cls_reg_idx, iface)?;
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

            // Inline `FieldItem`s (kept in declaration order).
            for &fid in &cls.fields {
                let f_idx = fid.0 as usize;
                let fld = &self.fields[f_idx];
                let f_off = current_off(&buf)?;
                field_offsets[f_idx] = f_off;
                let f_reg_idx = match &region_plan {
                    RegionPlan::Single => 0,
                    RegionPlan::Multi(mp) => {
                        let r = mp.field_reg[f_idx];
                        mark_region_off(&mut region_first_off, r, f_off);
                        r
                    }
                };
                let owner_class_idx = region_plan.class_slot(f_reg_idx, cls_cid)?;
                let type_idx = region_plan.type_slot(f_reg_idx, fld.field_type)?;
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

            // Inline `MethodItem`s (emitted in `MethodCompByName` order).
            for &mid in &sorted_class_methods[c_idx] {
                let m_idx = mid.0 as usize;
                let mth = &self.methods[m_idx];
                let m_off = current_off(&buf)?;
                method_offsets[m_idx] = m_off;
                let m_reg_idx = match &region_plan {
                    RegionPlan::Single => 0,
                    RegionPlan::Multi(mp) => {
                        let r = mp.method_reg[m_idx];
                        mark_region_off(&mut region_first_off, r, m_off);
                        r
                    }
                };
                let owner_class_idx = region_plan.class_slot(m_reg_idx, cls_cid)?;
                let proto_idx = region_plan.proto_slot(m_reg_idx, mth.proto)?;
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

        // Emit any staged `MethodHandleItem`s now that all field/method offsets exist.
        let mut method_handle_offsets = Vec::with_capacity(staged_method_handles.len());
        for &(handle_type, target) in &staged_method_handles {
            let off = current_off(&buf)?;
            buf.push(handle_type);
            let entity_off = match target {
                StaticMethodHandleTarget::Method(mid) => method_offsets[mid.0 as usize],
                StaticMethodHandleTarget::Field(fid) => field_offsets[fid.0 as usize],
            };
            write_uleb128(&mut buf, entity_off);
            method_handle_offsets.push(off);
        }

        // 8. Backpatch all 4-byte cross-item offset slots.
        for patch in patches {
            let resolved = match patch.target {
                PatchTarget::Class(cid) => class_offsets[cid.0 as usize],
                PatchTarget::Field(fid) => field_offsets[fid.0 as usize],
                PatchTarget::Method(mid) => method_offsets[mid.0 as usize],
                PatchTarget::LiteralArray(lid) => lit_offsets[lid.0 as usize],
                PatchTarget::Annotation(aid) => ann_offsets[aid.0 as usize],
                PatchTarget::MethodHandle(mh_idx) => method_handle_offsets[mh_idx],
            };
            buf[patch.at..patch.at + 4].copy_from_slice(&resolved.to_le_bytes());
        }

        // 9. Emit 4-byte-aligned top-level index tables (`CompareMUtf8ToMUtf8`-sorted
        //    `header.class_idx` and `export_table`) & `IndexSection`.
        let mut header_class_indices: Vec<usize> = self
            .classes
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.in_header_class_idx.then_some(i))
            .collect();
        header_class_indices.sort_by(|&a, &b| {
            compare_mutf8(&self.classes[a].descriptor, &self.classes[b].descriptor)
                .then_with(|| a.cmp(&b))
        });
        let num_classes = header_class_indices.len() as u32;
        let class_idx_off = if header_class_indices.is_empty() {
            0
        } else {
            align_to(&mut buf, 4);
            let off = current_off(&buf)?;
            for &c_idx in &header_class_indices {
                buf.extend_from_slice(&class_offsets[c_idx].to_le_bytes());
            }
            off
        };

        let mut sorted_exports = self.exported_classes.clone();
        sorted_exports.sort_by(|a, b| {
            compare_mutf8(
                &self.classes[a.0 as usize].descriptor,
                &self.classes[b.0 as usize].descriptor,
            )
            .then_with(|| a.0.cmp(&b.0))
        });
        sorted_exports.dedup_by(|a, b| {
            a.0 == b.0
                || self.classes[a.0 as usize].descriptor == self.classes[b.0 as usize].descriptor
        });

        let (export_raw_size, export_off) = if header_size == STATIC_V6_V7_HEADER_SIZE {
            if self.version == Version::new(0, 0, 0, 6) {
                if sorted_exports.is_empty() {
                    (0, 0)
                } else {
                    align_to(&mut buf, 4);
                    let off = current_off(&buf)?;
                    for &cid in &sorted_exports {
                        buf.extend_from_slice(&class_offsets[cid.0 as usize].to_le_bytes());
                    }
                    (sorted_exports.len() as u32, off)
                }
            } else if sorted_exports.is_empty() && self.export_metadata.is_none() {
                (0, 0)
            } else {
                align_to(&mut buf, 4);
                let off = current_off(&buf)?;
                if let Some(meta) = &self.export_metadata {
                    buf.extend_from_slice(&1u32.to_le_bytes());
                    buf.extend_from_slice(&(meta.len() as u32).to_le_bytes());
                    for &cid in &sorted_exports {
                        buf.extend_from_slice(&class_offsets[cid.0 as usize].to_le_bytes());
                    }
                    buf.extend_from_slice(meta);
                } else {
                    buf.extend_from_slice(&0u32.to_le_bytes());
                    for &cid in &sorted_exports {
                        buf.extend_from_slice(&class_offsets[cid.0 as usize].to_le_bytes());
                    }
                }
                let end_off = current_off(&buf)?;
                (end_off - off, off)
            }
        } else {
            (0, 0)
        };

        let align_after_export =
            header_size == STATIC_V5_HEADER_SIZE || self.version == Version::new(0, 0, 0, 6);

        let num_literalarrays = header_lit_offsets.len() as u32;
        let literalarray_idx_off = if header_lit_offsets.is_empty() {
            0
        } else {
            if align_after_export {
                align_to(&mut buf, 4);
            }
            let off = current_off(&buf)?;
            for &lo in &header_lit_offsets {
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

        // Emit `IndexHeader` subtables and `IndexSection` (single file-wide
        // `IndexHeader` when all subtables fit within `MAX_INDEX_16 = 65,534`,
        // or contiguous disjoint multi-region `IndexHeader`s above `65,534`).
        let (num_indexes, index_section_off, file_size) = match &region_plan {
            RegionPlan::Single => {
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

                if align_after_export {
                    align_to(&mut buf, 4);
                }
                let idx_sec_off = current_off(&buf)?;
                let fsize = idx_sec_off
                    .checked_add(40)
                    .ok_or_else(|| Error::Malformed {
                        field: "file_size",
                        context: "static .abc buffer exceeded u32::MAX bytes".into(),
                    })?;
                buf.extend_from_slice(&0u32.to_le_bytes());
                buf.extend_from_slice(&fsize.to_le_bytes());
                buf.extend_from_slice(&reg_class_idx_size.to_le_bytes());
                buf.extend_from_slice(&reg_class_idx_off.to_le_bytes());
                buf.extend_from_slice(&reg_method_idx_size.to_le_bytes());
                buf.extend_from_slice(&reg_method_idx_off.to_le_bytes());
                buf.extend_from_slice(&reg_field_idx_size.to_le_bytes());
                buf.extend_from_slice(&reg_field_idx_off.to_le_bytes());
                buf.extend_from_slice(&reg_proto_idx_size.to_le_bytes());
                buf.extend_from_slice(&reg_proto_idx_off.to_le_bytes());
                (1u32, idx_sec_off, fsize)
            }
            RegionPlan::Multi(mp) => {
                #[derive(Clone, Copy)]
                struct RegionSubtableOffsets {
                    c_size: u32,
                    c_off: u32,
                    m_size: u32,
                    m_off: u32,
                    f_size: u32,
                    f_off: u32,
                    p_size: u32,
                    p_off: u32,
                }
                let mut subtables: Vec<RegionSubtableOffsets> =
                    Vec::with_capacity(mp.regions.len());
                for reg in &mp.regions {
                    if align_after_export {
                        align_to(&mut buf, 4);
                    }
                    let c_off = current_off(&buf)?;
                    for prim_enc in 0..PRIMITIVE_CLASS_IDX_COUNT {
                        buf.extend_from_slice(&prim_enc.to_le_bytes());
                    }
                    for &cid in &reg.classes {
                        buf.extend_from_slice(&class_offsets[cid.0 as usize].to_le_bytes());
                    }
                    let c_size = PRIMITIVE_CLASS_IDX_COUNT + (reg.classes.len() as u32);

                    let m_size = reg.methods.len() as u32;
                    let m_off = if reg.methods.is_empty() {
                        0
                    } else {
                        if align_after_export {
                            align_to(&mut buf, 4);
                        }
                        let off = current_off(&buf)?;
                        for &mid in &reg.methods {
                            buf.extend_from_slice(&method_offsets[mid.0 as usize].to_le_bytes());
                        }
                        off
                    };

                    let f_size = reg.fields.len() as u32;
                    let f_off = if reg.fields.is_empty() {
                        0
                    } else {
                        if align_after_export {
                            align_to(&mut buf, 4);
                        }
                        let off = current_off(&buf)?;
                        for &fid in &reg.fields {
                            buf.extend_from_slice(&field_offsets[fid.0 as usize].to_le_bytes());
                        }
                        off
                    };

                    let p_size = reg.protos.len() as u32;
                    let p_off = if reg.protos.is_empty() {
                        0
                    } else {
                        if align_after_export {
                            align_to(&mut buf, 4);
                        }
                        let off = current_off(&buf)?;
                        for &pid in &reg.protos {
                            buf.extend_from_slice(&proto_offsets[pid.0 as usize].to_le_bytes());
                        }
                        off
                    };
                    subtables.push(RegionSubtableOffsets {
                        c_size,
                        c_off,
                        m_size,
                        m_off,
                        f_size,
                        f_off,
                        p_size,
                        p_off,
                    });
                }

                if align_after_export {
                    align_to(&mut buf, 4);
                }
                let idx_sec_off = current_off(&buf)?;
                let n_reg = u32::try_from(mp.regions.len()).map_err(|_| Error::Malformed {
                    field: "index_section",
                    context: "num_indexes exceeded u32::MAX".into(),
                })?;
                let headers_bytes = n_reg.checked_mul(40).ok_or_else(|| Error::Malformed {
                    field: "index_section",
                    context: "IndexHeader table overflowed u32::MAX bytes".into(),
                })?;
                let fsize =
                    idx_sec_off
                        .checked_add(headers_bytes)
                        .ok_or_else(|| Error::Malformed {
                            field: "file_size",
                            context: "static .abc buffer exceeded u32::MAX bytes".into(),
                        })?;

                for (r_idx, st) in subtables.iter().enumerate() {
                    let start = if r_idx == 0 {
                        0
                    } else {
                        region_first_off[r_idx].unwrap_or(idx_sec_off)
                    };
                    let end = if r_idx + 1 < subtables.len() {
                        region_first_off[r_idx + 1].unwrap_or(idx_sec_off)
                    } else {
                        fsize
                    };
                    buf.extend_from_slice(&start.to_le_bytes());
                    buf.extend_from_slice(&end.to_le_bytes());
                    buf.extend_from_slice(&st.c_size.to_le_bytes());
                    buf.extend_from_slice(&st.c_off.to_le_bytes());
                    buf.extend_from_slice(&st.m_size.to_le_bytes());
                    buf.extend_from_slice(&st.m_off.to_le_bytes());
                    buf.extend_from_slice(&st.f_size.to_le_bytes());
                    buf.extend_from_slice(&st.f_off.to_le_bytes());
                    buf.extend_from_slice(&st.p_size.to_le_bytes());
                    buf.extend_from_slice(&st.p_off.to_le_bytes());
                }
                (n_reg, idx_sec_off, fsize)
            }
        };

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
            buf[56..60].copy_from_slice(&num_indexes.to_le_bytes());
            buf[60..64].copy_from_slice(&index_section_off.to_le_bytes());
        } else {
            buf[40..44].copy_from_slice(&export_raw_size.to_le_bytes());
            buf[44..48].copy_from_slice(&export_off.to_le_bytes());
            buf[48..52].copy_from_slice(&num_lnps.to_le_bytes());
            buf[52..56].copy_from_slice(&lnp_idx_off.to_le_bytes());
            buf[56..60].copy_from_slice(&num_literalarrays.to_le_bytes());
            buf[60..64].copy_from_slice(&literalarray_idx_off.to_le_bytes());
            buf[64..68].copy_from_slice(&num_indexes.to_le_bytes());
            buf[68..72].copy_from_slice(&index_section_off.to_le_bytes());
        }

        let checksum = adler32_abc(&buf[12..]);
        buf[8..12].copy_from_slice(&checksum.to_le_bytes());
        Ok(buf)
    }

    fn build_multi_region_plan(
        &self,
        sorted_class_methods: &[Vec<StaticMethodId>],
    ) -> Result<MultiRegionPlan, Error> {
        let mut regions: Vec<BuiltRegion> = vec![BuiltRegion::default()];
        let mut class_reg = vec![0usize; self.classes.len()];
        let mut field_reg = vec![0usize; self.fields.len()];
        let mut method_reg = vec![0usize; self.methods.len()];
        let mut proto_reg = vec![0usize; self.protos.len()];
        let mut ann_reg = vec![0usize; self.annotations.len()];

        let mut req_classes: Vec<StaticClassId> = Vec::new();
        let mut req_methods: Vec<StaticMethodId> = Vec::new();
        let mut req_fields: Vec<StaticFieldId> = Vec::new();
        let mut req_protos: Vec<StaticProtoId> = Vec::new();

        // 1. ForeignClassItem
        for (c_idx, cls) in self.classes.iter().enumerate() {
            if cls.is_external {
                req_classes.clear();
                req_classes.push(StaticClassId(c_idx as u32));
                class_reg[c_idx] = assign_to_region(
                    &mut regions,
                    &mut req_classes,
                    &mut req_methods,
                    &mut req_fields,
                    &mut req_protos,
                )?;
            }
        }
        // 2. ForeignFieldItem
        for (f_idx, fld) in self.fields.iter().enumerate() {
            if fld.is_external {
                req_classes.clear();
                req_fields.clear();
                req_classes.push(fld.owner);
                if let StaticType::Reference(tc) = fld.field_type {
                    req_classes.push(tc);
                }
                req_fields.push(StaticFieldId(f_idx as u32));
                field_reg[f_idx] = assign_to_region(
                    &mut regions,
                    &mut req_classes,
                    &mut req_methods,
                    &mut req_fields,
                    &mut req_protos,
                )?;
            }
        }
        // 3. ForeignMethodItem
        for (m_idx, mth) in self.methods.iter().enumerate() {
            if mth.is_external {
                req_classes.clear();
                req_methods.clear();
                req_protos.clear();
                req_classes.push(mth.owner);
                req_protos.push(mth.proto);
                req_methods.push(StaticMethodId(m_idx as u32));
                method_reg[m_idx] = assign_to_region(
                    &mut regions,
                    &mut req_classes,
                    &mut req_methods,
                    &mut req_fields,
                    &mut req_protos,
                )?;
            }
        }
        // 4. ProtoItem
        for (p_idx, proto) in self.protos.iter().enumerate() {
            req_classes.clear();
            req_protos.clear();
            if let StaticType::Reference(tc) = proto.return_type {
                req_classes.push(tc);
            }
            for &arg in &proto.arg_types {
                if let StaticType::Reference(tc) = arg {
                    req_classes.push(tc);
                }
            }
            req_protos.push(StaticProtoId(p_idx as u32));
            proto_reg[p_idx] = assign_to_region(
                &mut regions,
                &mut req_classes,
                &mut req_methods,
                &mut req_fields,
                &mut req_protos,
            )?;
        }
        // 5. AnnotationItem
        for (a_idx, ann) in self.annotations.iter().enumerate() {
            req_classes.clear();
            req_classes.push(ann.class);
            ann_reg[a_idx] = assign_to_region(
                &mut regions,
                &mut req_classes,
                &mut req_methods,
                &mut req_fields,
                &mut req_protos,
            )?;
        }
        // 6. Defined ClassItem + inline FieldItems + sorted inline MethodItems
        for (c_idx, cls) in self.classes.iter().enumerate() {
            if cls.is_external {
                continue;
            }
            let owner_cid = StaticClassId(c_idx as u32);
            req_classes.clear();
            req_classes.push(owner_cid);
            req_classes.extend_from_slice(&cls.interfaces);
            class_reg[c_idx] = assign_to_region(
                &mut regions,
                &mut req_classes,
                &mut req_methods,
                &mut req_fields,
                &mut req_protos,
            )?;

            for &fid in &cls.fields {
                let f_idx = fid.0 as usize;
                let fld = &self.fields[f_idx];
                req_classes.clear();
                req_fields.clear();
                req_classes.push(owner_cid);
                if let StaticType::Reference(tc) = fld.field_type {
                    req_classes.push(tc);
                }
                req_fields.push(fid);
                field_reg[f_idx] = assign_to_region(
                    &mut regions,
                    &mut req_classes,
                    &mut req_methods,
                    &mut req_fields,
                    &mut req_protos,
                )?;
            }

            for &mid in &sorted_class_methods[c_idx] {
                let m_idx = mid.0 as usize;
                let mth = &self.methods[m_idx];
                req_classes.clear();
                req_methods.clear();
                req_fields.clear();
                req_protos.clear();
                req_classes.push(owner_cid);
                req_protos.push(mth.proto);
                req_methods.push(mid);
                for tb in &mth.try_blocks {
                    match tb {
                        StagedTryBlock::Insn(def) => {
                            for c in &def.catches {
                                if let Some(tc) = c.type_class {
                                    req_classes.push(tc);
                                }
                            }
                        }
                        StagedTryBlock::Raw { catches, .. } => {
                            for c in catches {
                                if let Some(tc) = c.type_class {
                                    req_classes.push(tc);
                                }
                            }
                        }
                    }
                }
                let body_relocs: &[(u32, u32, StaticCodeEntity)] = match &mth.body {
                    Some(StagedCodeBody::Encoded {
                        multi_region_relocs,
                        ..
                    }) => multi_region_relocs,
                    Some(StagedCodeBody::Relocated { relocs, .. }) => relocs,
                    _ => &[],
                };
                for &(_, _, ent) in body_relocs {
                    match ent {
                        StaticCodeEntity::Type(StaticType::Reference(tc)) => {
                            req_classes.push(tc);
                        }
                        StaticCodeEntity::Method(target_m) => req_methods.push(target_m),
                        StaticCodeEntity::Field(target_f) => req_fields.push(target_f),
                        StaticCodeEntity::String(_)
                        | StaticCodeEntity::Type(_)
                        | StaticCodeEntity::LiteralArray(_) => {}
                    }
                }
                method_reg[m_idx] = assign_to_region(
                    &mut regions,
                    &mut req_classes,
                    &mut req_methods,
                    &mut req_fields,
                    &mut req_protos,
                )?;
            }
        }

        Ok(MultiRegionPlan {
            regions,
            class_reg,
            field_reg,
            method_reg,
            proto_reg,
            ann_reg,
        })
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
        let check_mh = |target: StaticMethodHandleTarget, ctx: &'static str| -> Result<(), Error> {
            match target {
                StaticMethodHandleTarget::Method(mid) => check_mth(mid, ctx),
                StaticMethodHandleTarget::Field(fid) => check_fld(fid, ctx),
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
            if let Some(StagedCodeBody::Relocated { relocs, .. }) = &mth.body {
                for &(_, _, ent) in relocs {
                    match ent {
                        StaticCodeEntity::String(sid) => check_str(sid, "code_string")?,
                        StaticCodeEntity::Type(ty) => check_ty(ty, false, "code_type")?,
                        StaticCodeEntity::Method(mid) => check_mth(mid, "code_method")?,
                        StaticCodeEntity::Field(fid) => check_fld(fid, "code_field")?,
                        StaticCodeEntity::LiteralArray(lid) => {
                            check_lit(lid, "code_literal_array")?;
                            if !self.literal_arrays[lid.0 as usize].in_header_table {
                                return Err(Error::Malformed {
                                    field: "code_literal_array",
                                    context: format!(
                                        "lda.const target StaticLiteralArrayId({}) is not in header.literalarray_idx",
                                        lid.0
                                    ),
                                });
                            }
                        }
                    }
                }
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
                if let Some(slots) = &mth.debug_param_name_slots {
                    for pn in slots.iter().flatten() {
                        check_str(*pn, "debug_param_name")?;
                    }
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
            match &self.literal_arrays[root].def {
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
                if let LiteralArrayDef::Tagged(elems) = &self.literal_arrays[node].def {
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
                    StaticAnnotationValue::MethodHandle { target, .. } => {
                        check_mh(*target, "annotation_method_handle")?;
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
                    StaticAnnotationValue::MethodArray(mids) => {
                        for &mid in mids {
                            check_mth(mid, "annotation_method_array")?;
                        }
                    }
                    StaticAnnotationValue::EnumArray(fids) => {
                        for &fid in fids {
                            check_fld(fid, "annotation_enum_array")?;
                        }
                    }
                    StaticAnnotationValue::AnnotationArray(aids) => {
                        for &aid in aids {
                            check_ann(aid, "annotation_annotation_array")?;
                        }
                    }
                    StaticAnnotationValue::MethodHandleArray(mhs) => {
                        for &(_, target) in mhs {
                            check_mh(target, "annotation_method_handle_array")?;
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
                    match &elem.value {
                        StaticAnnotationValue::Annotation(child) => {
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
                        StaticAnnotationValue::AnnotationArray(children) => {
                            for child in children {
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
                        _ => {}
                    }
                }
            }
        }

        Ok(())
    }
}

#[derive(Default)]
struct BuiltRegion {
    classes: Vec<StaticClassId>,
    class_map: HashMap<StaticClassId, u16>,
    methods: Vec<StaticMethodId>,
    method_map: HashMap<StaticMethodId, u16>,
    fields: Vec<StaticFieldId>,
    field_map: HashMap<StaticFieldId, u16>,
    protos: Vec<StaticProtoId>,
    proto_map: HashMap<StaticProtoId, u16>,
}

struct MultiRegionPlan {
    regions: Vec<BuiltRegion>,
    class_reg: Vec<usize>,
    field_reg: Vec<usize>,
    method_reg: Vec<usize>,
    proto_reg: Vec<usize>,
    ann_reg: Vec<usize>,
}

enum RegionPlan {
    Single,
    Multi(MultiRegionPlan),
}

impl RegionPlan {
    fn class_slot(&self, reg_idx: usize, cid: StaticClassId) -> Result<u16, Error> {
        match self {
            Self::Single => u16::try_from(cid.region_index()).map_err(|_| Error::Malformed {
                field: "class_idx",
                context: "class_idx exceeds u16::MAX".into(),
            }),
            Self::Multi(mp) => mp.regions[reg_idx]
                .class_map
                .get(&cid)
                .copied()
                .ok_or_else(|| Error::Malformed {
                    field: "class_idx",
                    context: format!("missing StaticClassId({}) in region {reg_idx}", cid.0),
                }),
        }
    }

    fn type_slot(&self, reg_idx: usize, ty: StaticType) -> Result<u16, Error> {
        match ty {
            StaticType::Void => Err(Error::Malformed {
                field: "type_idx",
                context: "Void type has no region class_idx entry".into(),
            }),
            StaticType::Reference(cid) => self.class_slot(reg_idx, cid),
            _ => {
                let raw = ty.entity_id().map_or(0, |e| e.0);
                Ok(raw as u16)
            }
        }
    }

    fn method_slot(&self, reg_idx: usize, mid: StaticMethodId) -> Result<u16, Error> {
        match self {
            Self::Single => u16::try_from(mid.0).map_err(|_| Error::Malformed {
                field: "method_idx",
                context: "method_idx exceeds u16::MAX".into(),
            }),
            Self::Multi(mp) => mp.regions[reg_idx]
                .method_map
                .get(&mid)
                .copied()
                .ok_or_else(|| Error::Malformed {
                    field: "method_idx",
                    context: format!("missing StaticMethodId({}) in region {reg_idx}", mid.0),
                }),
        }
    }

    fn field_slot(&self, reg_idx: usize, fid: StaticFieldId) -> Result<u16, Error> {
        match self {
            Self::Single => u16::try_from(fid.0).map_err(|_| Error::Malformed {
                field: "field_idx",
                context: "field_idx exceeds u16::MAX".into(),
            }),
            Self::Multi(mp) => mp.regions[reg_idx]
                .field_map
                .get(&fid)
                .copied()
                .ok_or_else(|| Error::Malformed {
                    field: "field_idx",
                    context: format!("missing StaticFieldId({}) in region {reg_idx}", fid.0),
                }),
        }
    }

    fn proto_slot(&self, reg_idx: usize, pid: StaticProtoId) -> Result<u16, Error> {
        match self {
            Self::Single => u16::try_from(pid.0).map_err(|_| Error::Malformed {
                field: "proto_idx",
                context: "proto_idx exceeds u16::MAX".into(),
            }),
            Self::Multi(mp) => mp.regions[reg_idx]
                .proto_map
                .get(&pid)
                .copied()
                .ok_or_else(|| Error::Malformed {
                    field: "proto_idx",
                    context: format!("missing StaticProtoId({}) in region {reg_idx}", pid.0),
                }),
        }
    }
}

fn dedup_preserve_order<T: Copy + Eq>(items: &mut Vec<T>) {
    let mut keep = 0usize;
    for i in 0..items.len() {
        let candidate = items[i];
        if !items[..keep].contains(&candidate) {
            items[keep] = candidate;
            keep += 1;
        }
    }
    items.truncate(keep);
}

fn assign_to_region(
    regions: &mut Vec<BuiltRegion>,
    req_classes: &mut Vec<StaticClassId>,
    req_methods: &mut Vec<StaticMethodId>,
    req_fields: &mut Vec<StaticFieldId>,
    req_protos: &mut Vec<StaticProtoId>,
) -> Result<usize, Error> {
    dedup_preserve_order(req_classes);
    dedup_preserve_order(req_methods);
    dedup_preserve_order(req_fields);
    dedup_preserve_order(req_protos);

    let max_classes = MAX_INDEX_16 - (PRIMITIVE_CLASS_IDX_COUNT as usize);
    if req_classes.len() > max_classes
        || req_methods.len() > MAX_INDEX_16
        || req_fields.len() > MAX_INDEX_16
        || req_protos.len() > MAX_INDEX_16
    {
        return Err(Error::Malformed {
            field: "index_section",
            context: "single item exceeds 16-bit RegionHeader subtable capacity (65,534)".into(),
        });
    }

    let fits_current = {
        let last_idx = regions.len() - 1;
        let reg = &regions[last_idx];
        let add_c = req_classes
            .iter()
            .filter(|c| !reg.class_map.contains_key(c))
            .count();
        let add_m = req_methods
            .iter()
            .filter(|m| !reg.method_map.contains_key(m))
            .count();
        let add_f = req_fields
            .iter()
            .filter(|f| !reg.field_map.contains_key(f))
            .count();
        let add_p = req_protos
            .iter()
            .filter(|p| !reg.proto_map.contains_key(p))
            .count();
        reg.classes.len() + add_c <= max_classes
            && reg.methods.len() + add_m <= MAX_INDEX_16
            && reg.fields.len() + add_f <= MAX_INDEX_16
            && reg.protos.len() + add_p <= MAX_INDEX_16
    };
    if !fits_current {
        regions.push(BuiltRegion::default());
    }
    let reg_idx = regions.len() - 1;
    let reg = &mut regions[reg_idx];
    for &cid in req_classes.iter() {
        if !reg.class_map.contains_key(&cid) {
            let slot = (PRIMITIVE_CLASS_IDX_COUNT as usize + reg.classes.len()) as u16;
            reg.classes.push(cid);
            reg.class_map.insert(cid, slot);
        }
    }
    for &mid in req_methods.iter() {
        if !reg.method_map.contains_key(&mid) {
            let slot = reg.methods.len() as u16;
            reg.methods.push(mid);
            reg.method_map.insert(mid, slot);
        }
    }
    for &fid in req_fields.iter() {
        if !reg.field_map.contains_key(&fid) {
            let slot = reg.fields.len() as u16;
            reg.fields.push(fid);
            reg.field_map.insert(fid, slot);
        }
    }
    for &pid in req_protos.iter() {
        if !reg.proto_map.contains_key(&pid) {
            let slot = reg.protos.len() as u16;
            reg.protos.push(pid);
            reg.proto_map.insert(pid, slot);
        }
    }
    req_classes.clear();
    req_methods.clear();
    req_fields.clear();
    req_protos.clear();
    Ok(reg_idx)
}

#[inline]
fn mark_region_off(region_first_off: &mut [Option<u32>], reg_idx: usize, off: u32) {
    if let Some(slot) = region_first_off.get_mut(reg_idx)
        && slot.is_none()
    {
        *slot = Some(off);
    }
}

#[inline]
const fn static_type_from_primitive_region_idx(raw: u32) -> Option<StaticType> {
    match raw {
        0 => Some(StaticType::Bool),
        1 => Some(StaticType::I8),
        2 => Some(StaticType::U8),
        3 => Some(StaticType::I16),
        4 => Some(StaticType::U16),
        5 => Some(StaticType::I32),
        6 => Some(StaticType::U32),
        7 => Some(StaticType::F32),
        8 => Some(StaticType::F64),
        9 => Some(StaticType::I64),
        10 => Some(StaticType::U64),
        11 => Some(StaticType::Tagged),
        _ => None,
    }
}

fn apply_static_code_relocs(
    patched: &mut [u8],
    relocs: &[(u32, u32, StaticCodeEntity)],
    region_plan: &RegionPlan,
    reg_idx: usize,
    string_offsets: &[u32],
    lit_header_indices: &[Option<u32>],
) -> Result<(), Error> {
    for &(byte_off, op_idx, target) in relocs {
        let raw_id = match target {
            StaticCodeEntity::String(sid) => string_offsets
                .get(sid.0 as usize)
                .copied()
                .ok_or_else(|| Error::Malformed {
                    field: "code_relocation",
                    context: format!("StaticStringId({}) out of bounds", sid.0),
                })?,
            StaticCodeEntity::Type(ty) => u32::from(region_plan.type_slot(reg_idx, ty)?),
            StaticCodeEntity::Method(mid) => u32::from(region_plan.method_slot(reg_idx, mid)?),
            StaticCodeEntity::Field(fid) => u32::from(region_plan.field_slot(reg_idx, fid)?),
            StaticCodeEntity::LiteralArray(lid) => {
                let h_idx = lit_header_indices
                    .get(lid.0 as usize)
                    .and_then(|&x| x)
                    .ok_or_else(|| Error::Malformed {
                        field: "code_relocation",
                        context: format!(
                            "StaticLiteralArrayId({}) is not in header.literalarray_idx",
                            lid.0
                        ),
                    })?;
                let _ = u16::try_from(h_idx).map_err(|_| Error::Malformed {
                    field: "code_relocation",
                    context: format!("lda.const literalarray_idx {h_idx} exceeds u16::MAX"),
                })?;
                h_idx
            }
        };
        let start = byte_off as usize;
        relocate_static_entity_id(&mut patched[start..], op_idx, EntityId(raw_id)).map_err(
            |e| Error::Malformed {
                field: "code_relocation",
                context: e.to_string(),
            },
        )?;
    }
    Ok(())
}

fn sanitize_wide_entity_operands_for_encode(
    program: &[StaticBytecode],
) -> Cow<'_, [StaticBytecode]> {
    use crate::pandasm::parse::RawOperand;

    let needs_clamp = program.iter().any(|insn| {
        let (ops, ops_len) = insn.entity_operands_inline();
        ops[..ops_len]
            .iter()
            .any(|&(kind, eid)| kind != StaticEntityKind::StringId && eid.0 > u32::from(u16::MAX))
    });
    if !needs_clamp {
        return Cow::Borrowed(program);
    }
    let mut cloned = program.to_vec();
    for insn in &mut cloned {
        let (eops, eops_len) = insn.entity_operands_inline();
        let has_wide = eops[..eops_len]
            .iter()
            .any(|&(kind, eid)| kind != StaticEntityKind::StringId && eid.0 > u32::from(u16::MAX));
        if !has_wide {
            continue;
        }
        let (ops, ops_len) = insn.operands_inline();
        let mut raw_ops = [RawOperand::I(0); StaticBytecode::MAX_OPERANDS];
        for (dst, &op) in raw_ops[..ops_len].iter_mut().zip(&ops[..ops_len]) {
            *dst = match op {
                StaticOperand::Reg(r) => RawOperand::R(r),
                StaticOperand::Imm(i) => RawOperand::I(i),
                StaticOperand::Label(l) => RawOperand::L(l),
                StaticOperand::Entity(kind, raw_id) => {
                    if kind != StaticEntityKind::StringId && raw_id > u32::from(u16::MAX) {
                        RawOperand::E(0)
                    } else {
                        RawOperand::E(raw_id)
                    }
                }
            };
        }
        if let Some(rebuilt) = crate::pandasm::static_insn_ctor::construct_static_insn(
            insn.mnemonic(),
            &raw_ops[..ops_len],
        ) {
            *insn = rebuilt;
        }
    }
    Cow::Owned(cloned)
}

fn sanitize_mutf8_cow(bytes: &[u8]) -> Cow<'_, [u8]> {
    if !bytes.contains(&0) {
        return Cow::Borrowed(bytes);
    }
    let mut out = Vec::with_capacity(bytes.len() + 2);
    for &b in bytes {
        if b == 0 {
            out.extend_from_slice(&[0xc0, 0x80]);
        } else {
            out.push(b);
        }
    }
    Cow::Owned(out)
}

fn mutf8_string_stats(bytes_without_nul: &[u8]) -> Option<(u32, u8)> {
    let mut is_ascii = 1u8;
    for &b in bytes_without_nul {
        if b > 0x7f {
            is_ascii = 0;
            break;
        }
    }
    let len = bytes_without_nul.len();
    let mut pos = 0usize;
    let mut utf16_units = 0u64;
    while pos < len {
        let d0 = bytes_without_nul[pos];
        if (d0 & 0x80) == 0 {
            utf16_units += 1;
            pos += 1;
        } else if (d0 & 0x20) == 0 {
            if len - pos < 2 {
                utf16_units += 1;
                pos += 1;
            } else {
                utf16_units += 1;
                pos += 2;
            }
        } else if (d0 & 0x10) == 0 {
            if len - pos < 3 {
                utf16_units += 1;
                pos += 1;
            } else {
                utf16_units += 1;
                pos += 3;
            }
        } else if len - pos < 4 {
            utf16_units += 1;
            pos += 1;
        } else {
            utf16_units += 2;
            pos += 4;
        }
    }
    let utf16_len = u32::try_from(utf16_units).ok()?;
    (utf16_len <= MAX_STRING_UTF16_LEN).then_some((utf16_len, is_ascii))
}

fn convert_mutf8_to_utf16_pair(data: &[u8]) -> (u32, usize) {
    let d0 = data[0];
    if (d0 & 0x80) == 0 {
        return (u32::from(d0), 1);
    }
    let Some(&d1) = data.get(1) else {
        return (u32::from(d0), 1);
    };
    if (d0 & 0x20) == 0 {
        return ((u32::from(d0 & 0x1f) << 6) | u32::from(d1 & 0x3f), 2);
    }
    let Some(&d2) = data.get(2) else {
        return (u32::from(d0), 1);
    };
    if (d0 & 0x10) == 0 {
        return (
            (u32::from(d0 & 0x0f) << 12) | (u32::from(d1 & 0x3f) << 6) | u32::from(d2 & 0x3f),
            3,
        );
    }
    let Some(&d3) = data.get(3) else {
        return (u32::from(d0), 1);
    };
    let code_point = (u32::from(d0 & 0x0f) << 18)
        | (u32::from(d1 & 0x3f) << 12)
        | (u32::from(d2 & 0x3f) << 6)
        | u32::from(d3 & 0x3f);
    let lead = ((code_point >> 10).wrapping_add(0xd7c0)) & 0xffff;
    let tail = (code_point & 0x3ff).wrapping_add(0xdc00);
    ((lead << 16) | tail, 4)
}

/// Bit-exact Rust counterpart of `panda::utf::CompareMUtf8ToMUtf8`
/// (`libpandabase/utils/utf.cpp:228-267`), used by `libarkfile` `File::GetClassId`
/// (`std::lower_bound` on `header.class_idx` and `export_table`).
pub(crate) fn compare_mutf8(mut s1: &[u8], mut s2: &[u8]) -> Ordering {
    let mut c1: u32;
    let mut c2: u32;
    loop {
        let b1 = s1.first().copied().unwrap_or(0);
        let b2 = s2.first().copied().unwrap_or(0);
        if b1 == 0 && b2 == 0 {
            return Ordering::Equal;
        }
        if b1 == 0 {
            return Ordering::Less;
        }
        if b2 == 0 {
            return Ordering::Greater;
        }
        let (p1, n1) = convert_mutf8_to_utf16_pair(s1);
        let (p2, n2) = convert_mutf8_to_utf16_pair(s2);
        c1 = p1;
        c2 = p2;
        s1 = &s1[n1..];
        s2 = &s2[n2..];
        if c1 != c2 {
            break;
        }
    }
    let c1p1 = (c1 >> 16) as u16;
    let c1p2 = (c1 & 0xffff) as u16;
    let c2p1 = (c2 >> 16) as u16;
    let c2p2 = (c2 & 0xffff) as u16;
    match c1p1.cmp(&c2p1) {
        Ordering::Equal => c1p2.cmp(&c2p2),
        ord => ord,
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

#[inline]
fn write_mutf8_bytes_with_stats(
    buf: &mut Vec<u8>,
    raw_mutf8: &[u8],
    (utf16_len, is_ascii): (u32, u8),
) {
    write_uleb128(buf, (utf16_len << 1) | u32::from(is_ascii));
    buf.extend_from_slice(raw_mutf8);
    buf.push(0);
}

fn write_mutf8_bytes_item(buf: &mut Vec<u8>, raw_mutf8: &[u8]) -> Result<(), Error> {
    let stats = mutf8_string_stats(raw_mutf8).ok_or_else(|| Error::Malformed {
        field: "string_item",
        context: "MUTF-8 string UTF-16 length exceeded 0x7fff_ffff".into(),
    })?;
    write_mutf8_bytes_with_stats(buf, raw_mutf8, stats);
    Ok(())
}

fn write_static_proto_item(
    buf: &mut Vec<u8>,
    proto: &ProtoDef,
    region_plan: &RegionPlan,
    reg_idx: usize,
) -> Result<(), Error> {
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
        let idx = region_plan.class_slot(reg_idx, cid)?;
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
    region_plan: &RegionPlan,
    reg_idx: usize,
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
                    Some(cid) => u32::from(region_plan.class_slot(reg_idx, cid)?) + 1,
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
                    Some(cid) => u32::from(region_plan.class_slot(reg_idx, cid)?) + 1,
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
        EndLocal(i32),
        Line(u32),
        Column(u32),
        StartLocal(usize),
    }

    impl EventKind {
        #[inline]
        const fn priority(self) -> u8 {
            match self {
                Self::EndLocal(_) => 0,
                Self::Line(_) => 1,
                Self::Column(_) => 2,
                Self::StartLocal(_) => 3,
            }
        }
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

    let mut events: Vec<(u32, u8, usize, EventKind)> = Vec::new();
    let mut seq = 0usize;
    for &(insn_idx, line) in &dbg.lines {
        let kind = EventKind::Line(line);
        events.push((resolve_pc(insn_idx)?, kind.priority(), seq, kind));
        seq += 1;
    }
    for &(insn_idx, col) in &dbg.columns {
        let kind = EventKind::Column(col);
        events.push((resolve_pc(insn_idx)?, kind.priority(), seq, kind));
        seq += 1;
    }
    for (l_idx, loc) in dbg.locals.iter().enumerate() {
        let s_pc = resolve_pc(loc.start_insn)?;
        let e_pc = resolve_pc(loc.end_insn)?;
        let s_kind = EventKind::StartLocal(l_idx);
        events.push((s_pc, s_kind.priority(), seq, s_kind));
        seq += 1;
        let e_kind = EventKind::EndLocal(loc.reg);
        events.push((e_pc, e_kind.priority(), seq, e_kind));
        seq += 1;
    }
    events.sort_by_key(|&(pc, prio, order, _)| (pc, prio, order));

    let mut active_regs: HashMap<i32, usize> = HashMap::new();
    let mut deferred_same_pc_ends: Vec<i32> = Vec::new();
    let mut cur_pc = 0u32;
    let mut cur_line = dbg.line_start;
    let mut idx = 0usize;

    while idx < events.len() {
        let group_pc = events[idx].0;
        let group_end = events[idx..]
            .iter()
            .position(|e| e.0 != group_pc)
            .map_or(events.len(), |d| idx + d);
        deferred_same_pc_ends.clear();

        for &(_, _, _, kind) in &events[idx..group_end] {
            match kind {
                EventKind::EndLocal(reg) => {
                    if let Some(cnt) = active_regs.get_mut(&reg).filter(|c| **c > 0) {
                        *cnt -= 1;
                        if group_pc > cur_pc {
                            prog.push(0x01); // ADVANCE_PC
                            write_uleb128(&mut cp, group_pc - cur_pc);
                            cur_pc = group_pc;
                        }
                        prog.push(0x05); // END_LOCAL
                        write_sleb128_i32(&mut prog, reg);
                    } else {
                        deferred_same_pc_ends.push(reg);
                    }
                }
                EventKind::Line(target_line) => {
                    if group_pc > cur_pc {
                        prog.push(0x01); // ADVANCE_PC
                        write_uleb128(&mut cp, group_pc - cur_pc);
                        cur_pc = group_pc;
                    }
                    let line_delta = target_line.wrapping_sub(cur_line) as i32;
                    if line_delta != 0 {
                        prog.push(0x02); // ADVANCE_LINE
                        write_sleb128_i32(&mut cp, line_delta);
                        cur_line = target_line;
                    }
                    prog.push(0x10);
                }
                EventKind::Column(col) => {
                    if group_pc > cur_pc {
                        prog.push(0x01); // ADVANCE_PC
                        write_uleb128(&mut cp, group_pc - cur_pc);
                        cur_pc = group_pc;
                    }
                    prog.push(0x0b); // SET_COLUMN
                    write_uleb128(&mut cp, col);
                }
                EventKind::StartLocal(l_idx) => {
                    if group_pc > cur_pc {
                        prog.push(0x01); // ADVANCE_PC
                        write_uleb128(&mut cp, group_pc - cur_pc);
                        cur_pc = group_pc;
                    }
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
                    *active_regs.entry(loc.reg).or_insert(0) += 1;
                }
            }
        }

        for &reg in &deferred_same_pc_ends {
            if let Some(cnt) = active_regs.get_mut(&reg).filter(|c| **c > 0) {
                *cnt -= 1;
                if group_pc > cur_pc {
                    prog.push(0x01); // ADVANCE_PC
                    write_uleb128(&mut cp, group_pc - cur_pc);
                    cur_pc = group_pc;
                }
                prog.push(0x05); // END_LOCAL
                write_sleb128_i32(&mut prog, reg);
            }
        }

        idx = group_end;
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
    staged_method_handles: &mut Vec<(u8, StaticMethodHandleTarget)>,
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
        StaticAnnotationValue::MethodHandle {
            handle_type,
            target,
        } => {
            let mh_idx = staged_method_handles.len();
            staged_method_handles.push((*handle_type, *target));
            Ok((
                AVT::MethodHandle as u8,
                None,
                Some(PatchTarget::MethodHandle(mh_idx)),
            ))
        }
        StaticAnnotationValue::LiteralArray(lid) => Ok((
            AVT::LiteralArray as u8,
            None,
            Some(PatchTarget::LiteralArray(*lid)),
        )),
        StaticAnnotationValue::Void => Ok((AVT::Void as u8, Some(0), None)),
        StaticAnnotationValue::StringNullptr => Ok((AVT::StringNullptr as u8, Some(0), None)),
        StaticAnnotationValue::EmptyArray => {
            let off = current_off(buf)?;
            write_uleb128(buf, 0);
            Ok((AVT::Array as u8, Some(off), None))
        }
        StaticAnnotationValue::U1Array(vals) => {
            let off = current_off(buf)?;
            write_uleb128(buf, vals.len() as u32);
            for &v in vals {
                buf.push(u8::from(v));
            }
            Ok((AVT::ArrayU1 as u8, Some(off), None))
        }
        StaticAnnotationValue::I8Array(vals) => {
            let off = current_off(buf)?;
            write_uleb128(buf, vals.len() as u32);
            for &v in vals {
                buf.push(v as u8);
            }
            Ok((AVT::ArrayI8 as u8, Some(off), None))
        }
        StaticAnnotationValue::U8Array(vals) => {
            let off = current_off(buf)?;
            write_uleb128(buf, vals.len() as u32);
            buf.extend_from_slice(vals);
            Ok((AVT::ArrayU8 as u8, Some(off), None))
        }
        StaticAnnotationValue::I16Array(vals) => {
            let off = current_off(buf)?;
            write_uleb128(buf, vals.len() as u32);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            Ok((AVT::ArrayI16 as u8, Some(off), None))
        }
        StaticAnnotationValue::U16Array(vals) => {
            let off = current_off(buf)?;
            write_uleb128(buf, vals.len() as u32);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            Ok((AVT::ArrayU16 as u8, Some(off), None))
        }
        StaticAnnotationValue::I32Array(vals) => {
            let off = current_off(buf)?;
            write_uleb128(buf, vals.len() as u32);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            Ok((AVT::ArrayI32 as u8, Some(off), None))
        }
        StaticAnnotationValue::U32Array(vals) => {
            let off = current_off(buf)?;
            write_uleb128(buf, vals.len() as u32);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            Ok((AVT::ArrayU32 as u8, Some(off), None))
        }
        StaticAnnotationValue::I64Array(vals) => {
            let off = current_off(buf)?;
            write_uleb128(buf, vals.len() as u32);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            Ok((AVT::ArrayI64 as u8, Some(off), None))
        }
        StaticAnnotationValue::U64Array(vals) => {
            let off = current_off(buf)?;
            write_uleb128(buf, vals.len() as u32);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            Ok((AVT::ArrayU64 as u8, Some(off), None))
        }
        StaticAnnotationValue::F32Array(vals) => {
            let off = current_off(buf)?;
            write_uleb128(buf, vals.len() as u32);
            for &v in vals {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            Ok((AVT::ArrayF32 as u8, Some(off), None))
        }
        StaticAnnotationValue::F64Array(vals) => {
            let off = current_off(buf)?;
            write_uleb128(buf, vals.len() as u32);
            for &v in vals {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            Ok((AVT::ArrayF64 as u8, Some(off), None))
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
        StaticAnnotationValue::MethodArray(mids) => {
            let off = current_off(buf)?;
            write_uleb128(buf, mids.len() as u32);
            for &mid in mids {
                patches.push(PatchU32 {
                    at: buf.len(),
                    target: PatchTarget::Method(mid),
                });
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
            Ok((AVT::ArrayMethod as u8, Some(off), None))
        }
        StaticAnnotationValue::EnumArray(fids) => {
            let off = current_off(buf)?;
            write_uleb128(buf, fids.len() as u32);
            for &fid in fids {
                patches.push(PatchU32 {
                    at: buf.len(),
                    target: PatchTarget::Field(fid),
                });
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
            Ok((AVT::ArrayEnum as u8, Some(off), None))
        }
        StaticAnnotationValue::AnnotationArray(aids) => {
            let off = current_off(buf)?;
            write_uleb128(buf, aids.len() as u32);
            for &aid in aids {
                patches.push(PatchU32 {
                    at: buf.len(),
                    target: PatchTarget::Annotation(aid),
                });
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
            Ok((AVT::ArrayAnnotation as u8, Some(off), None))
        }
        StaticAnnotationValue::MethodHandleArray(mhs) => {
            let off = current_off(buf)?;
            write_uleb128(buf, mhs.len() as u32);
            for &(ht, target) in mhs {
                let mh_idx = staged_method_handles.len();
                staged_method_handles.push((ht, target));
                patches.push(PatchU32 {
                    at: buf.len(),
                    target: PatchTarget::MethodHandle(mh_idx),
                });
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
            Ok((AVT::ArrayMethodHandle as u8, Some(off), None))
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
