#![forbid(unsafe_code)]

use crate::Error;
use crate::vendor_enums as sys;

/// ABC file type (corresponds to C++ `PandaFileType` in `file.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum FileType {
    /// Unrecognized, truncated, or structurally invalid container header.
    Invalid = -1,
    /// Dynamic ECMAScript / ArkTS 1.0–1.1 container (`60`-byte header).
    Dynamic = 0,
    /// Static ArkTS 1.2 / `static_core` container (`64`-byte or `72`-byte header).
    Static = 1,
}

impl TryFrom<i8> for FileType {
    type Error = i8;
    fn try_from(v: i8) -> Result<Self, i8> {
        match v {
            -1 => Ok(Self::Invalid),
            0 => Ok(Self::Dynamic),
            1 => Ok(Self::Static),
            _ => Err(v),
        }
    }
}

/// Annotation element value type (corresponds to C++ `pandasm::Value::Type`).
///
/// Stored in the binary as an ASCII character via `GetTypeAsChar` (scalar) and
/// `GetArrayTypeAsChar` (array).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum AnnotationValueType {
    U1 = b'1',
    I8 = b'2',
    U8 = b'3',
    I16 = b'4',
    U16 = b'5',
    I32 = b'6',
    U32 = b'7',
    I64 = b'8',
    U64 = b'9',
    F32 = b'A',
    F64 = b'B',
    String = b'C',
    Record = b'D',
    Method = b'E',
    Enum = b'F',
    Annotation = b'G',
    Array = b'H',
    Void = b'I',
    MethodHandle = b'J',
    StringNullptr = b'*',
    LiteralArray = b'#',
    ArrayU1 = b'K',
    ArrayI8 = b'L',
    ArrayU8 = b'M',
    ArrayI16 = b'N',
    ArrayU16 = b'O',
    ArrayI32 = b'P',
    ArrayU32 = b'Q',
    ArrayI64 = b'R',
    ArrayU64 = b'S',
    ArrayF32 = b'T',
    ArrayF64 = b'U',
    ArrayString = b'V',
    ArrayRecord = b'W',
    ArrayMethod = b'X',
    ArrayEnum = b'Y',
    ArrayAnnotation = b'Z',
    ArrayMethodHandle = b'@',
    Unknown = b'0',
}

impl TryFrom<u8> for AnnotationValueType {
    type Error = u8;
    fn try_from(v: u8) -> Result<Self, u8> {
        match v {
            b'1' => Ok(Self::U1),
            b'2' => Ok(Self::I8),
            b'3' => Ok(Self::U8),
            b'4' => Ok(Self::I16),
            b'5' => Ok(Self::U16),
            b'6' => Ok(Self::I32),
            b'7' => Ok(Self::U32),
            b'8' => Ok(Self::I64),
            b'9' => Ok(Self::U64),
            b'A' => Ok(Self::F32),
            b'B' => Ok(Self::F64),
            b'C' => Ok(Self::String),
            b'D' => Ok(Self::Record),
            b'E' => Ok(Self::Method),
            b'F' => Ok(Self::Enum),
            b'G' => Ok(Self::Annotation),
            b'H' => Ok(Self::Array),
            b'I' => Ok(Self::Void),
            b'J' => Ok(Self::MethodHandle),
            b'*' => Ok(Self::StringNullptr),
            b'#' => Ok(Self::LiteralArray),
            b'K' => Ok(Self::ArrayU1),
            b'L' => Ok(Self::ArrayI8),
            b'M' => Ok(Self::ArrayU8),
            b'N' => Ok(Self::ArrayI16),
            b'O' => Ok(Self::ArrayU16),
            b'P' => Ok(Self::ArrayI32),
            b'Q' => Ok(Self::ArrayU32),
            b'R' => Ok(Self::ArrayI64),
            b'S' => Ok(Self::ArrayU64),
            b'T' => Ok(Self::ArrayF32),
            b'U' => Ok(Self::ArrayF64),
            b'V' => Ok(Self::ArrayString),
            b'W' => Ok(Self::ArrayRecord),
            b'X' => Ok(Self::ArrayMethod),
            b'Y' => Ok(Self::ArrayEnum),
            b'Z' => Ok(Self::ArrayAnnotation),
            b'@' => Ok(Self::ArrayMethodHandle),
            b'0' => Ok(Self::Unknown),
            _ => Err(v),
        }
    }
}

bitflags::bitflags! {
    /// Access flags for classes, methods, and fields.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct AccessFlags: u32 {
        /// `ACC_PUBLIC` (`0x0001`).
        const PUBLIC       = sys::AbcAccessFlags_ABC_ACC_PUBLIC;
        /// `ACC_PRIVATE` (`0x0002`).
        const PRIVATE      = sys::AbcAccessFlags_ABC_ACC_PRIVATE;
        /// `ACC_PROTECTED` (`0x0004`).
        const PROTECTED    = sys::AbcAccessFlags_ABC_ACC_PROTECTED;
        /// `ACC_STATIC` (`0x0008`).
        const STATIC       = sys::AbcAccessFlags_ABC_ACC_STATIC;
        /// `ACC_FINAL` (`0x0010`).
        const FINAL        = sys::AbcAccessFlags_ABC_ACC_FINAL;
        /// `ACC_SUPER` (`0x0020`).
        const SUPER        = sys::AbcAccessFlags_ABC_ACC_SUPER;
        /// `ACC_SYNCHRONIZED` (`0x0020`).
        const SYNCHRONIZED = sys::AbcAccessFlags_ABC_ACC_SYNCHRONIZED;
        /// `ACC_BRIDGE` (`0x0040`).
        const BRIDGE       = sys::AbcAccessFlags_ABC_ACC_BRIDGE;
        /// `ACC_VOLATILE` (`0x0040`).
        const VOLATILE     = sys::AbcAccessFlags_ABC_ACC_VOLATILE;
        /// `ACC_TRANSIENT` (`0x0080`).
        const TRANSIENT    = sys::AbcAccessFlags_ABC_ACC_TRANSIENT;
        /// `ACC_VARARGS` (`0x0080`).
        const VARARGS      = sys::AbcAccessFlags_ABC_ACC_VARARGS;
        /// `ACC_NATIVE` (`0x0100`).
        const NATIVE       = sys::AbcAccessFlags_ABC_ACC_NATIVE;
        /// `ACC_INTERFACE` (`0x0200`).
        const INTERFACE    = sys::AbcAccessFlags_ABC_ACC_INTERFACE;
        /// `ACC_ABSTRACT` (`0x0400`).
        const ABSTRACT     = sys::AbcAccessFlags_ABC_ACC_ABSTRACT;
        /// `ACC_STRICT` (`0x0800`).
        const STRICT       = sys::AbcAccessFlags_ABC_ACC_STRICT;
        /// `ACC_SYNTHETIC` (`0x1000`).
        const SYNTHETIC    = sys::AbcAccessFlags_ABC_ACC_SYNTHETIC;
        /// `ACC_ANNOTATION` (`0x2000`).
        const ANNOTATION   = sys::AbcAccessFlags_ABC_ACC_ANNOTATION;
        /// `ACC_ENUM` (`0x4000`).
        const ENUM         = sys::AbcAccessFlags_ABC_ACC_ENUM;
        /// `ACC_CONSTRUCTOR` (`0x0001_0000`).
        const CONSTRUCTOR            = sys::AbcAccessFlags_ABC_ACC_CONSTRUCTOR;
        /// `ACC_HAS_DEFAULT_METHODS` (`0x0002_0000`).
        const HAS_DEFAULT_METHODS    = sys::AbcAccessFlags_ABC_ACC_HAS_DEFAULT_METHODS;
        /// `ACC_DEFAULT_INTERFACE_METHOD` (`0x0004_0000`).
        const DEFAULT_INTERFACE_METHOD = sys::AbcAccessFlags_ABC_ACC_DEFAULT_INTERFACE_METHOD;
        /// `ACC_SINGLE_IMPL` (`0x0008_0000`).
        const SINGLE_IMPL  = sys::AbcAccessFlags_ABC_ACC_SINGLE_IMPL;
        /// `ACC_INTRINSIC` (`0x0020_0000`).
        const INTRINSIC    = sys::AbcAccessFlags_ABC_ACC_INTRINSIC;
        /// `ACC_PROXY` (`0x0002_0000`).
        const PROXY        = sys::AbcAccessFlags_ABC_ACC_PROXY;
        /// `ACC_FAST_NATIVE` (`0x0008_0000`).
        const FAST_NATIVE  = sys::AbcAccessFlags_ABC_ACC_FAST_NATIVE;
        /// `ACC_CRITICAL_NATIVE` (`0x0010_0000`).
        const CRITICAL_NATIVE = sys::AbcAccessFlags_ABC_ACC_CRITICAL_NATIVE;
    }
}

/// Trait for types that carry [`AccessFlags`].
pub trait HasAccessFlags {
    /// Return the item's raw [`AccessFlags`] bitmask.
    fn access_flags(&self) -> AccessFlags;

    /// Whether [`AccessFlags::STATIC`] is set.
    fn is_static(&self) -> bool {
        self.access_flags().contains(AccessFlags::STATIC)
    }
}

/// Resolved type used in method signatures and field declarations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    /// `void` return type (`TypeId::VOID`).
    Void,
    /// 1-bit boolean (`u1`, `TypeId::U1`).
    Bool,
    /// Signed 8-bit integer (`i8`, `TypeId::I8`).
    I8,
    /// Unsigned 8-bit integer (`u8`, `TypeId::U8`).
    U8,
    /// Signed 16-bit integer (`i16`, `TypeId::I16`).
    I16,
    /// Unsigned 16-bit integer (`u16`, `TypeId::U16`).
    U16,
    /// Signed 32-bit integer (`i32`, `TypeId::I32`).
    I32,
    /// Unsigned 32-bit integer (`u32`, `TypeId::U32`).
    U32,
    /// Signed 64-bit integer (`i64`, `TypeId::I64`).
    I64,
    /// Unsigned 64-bit integer (`u64`, `TypeId::U64`).
    U64,
    /// 32-bit IEEE-754 float (`f32`, `TypeId::F32`).
    F32,
    /// 64-bit IEEE-754 float (`f64`, `TypeId::F64`).
    F64,
    /// Dynamically tagged value (`any`, `TypeId::TAGGED`; `0x0e` in dynamic `libpandafile`,
    /// `0x0d` in static `libarkfile`).
    Tagged,
    /// Class or array reference descriptor (`TypeId::REFERENCE`; `0x0d` in dynamic
    /// `libpandafile`, `0x0e` in static `libarkfile`).
    Reference(crate::StringId),
}

impl Type {
    /// Convert a raw TypeId to a Type, consuming a reference descriptor if needed.
    pub(crate) fn from_raw(id: TypeId, ref_desc: Option<crate::StringId>) -> Result<Type, Error> {
        match id {
            TypeId::Void => Ok(Type::Void),
            TypeId::U1 => Ok(Type::Bool),
            TypeId::I8 => Ok(Type::I8),
            TypeId::U8 => Ok(Type::U8),
            TypeId::I16 => Ok(Type::I16),
            TypeId::U16 => Ok(Type::U16),
            TypeId::I32 => Ok(Type::I32),
            TypeId::U32 => Ok(Type::U32),
            TypeId::F32 => Ok(Type::F32),
            TypeId::F64 => Ok(Type::F64),
            TypeId::I64 => Ok(Type::I64),
            TypeId::U64 => Ok(Type::U64),
            TypeId::Tagged => Ok(Type::Tagged),
            TypeId::Reference => ref_desc.map(Type::Reference).ok_or(Error::Malformed {
                field: "reference_type",
                context: "missing descriptor for Reference type".into(),
            }),
        }
    }

    /// Parse a field type descriptor string into a `Type`.
    ///
    /// Primitive descriptors (`"u1"`, `"i32"`, `"f64"`, etc.) map to the
    /// corresponding variant.  Everything else becomes `Type::Reference(sid)`.
    pub fn from_descriptor(descriptor: &str, descriptor_id: crate::StringId) -> Type {
        match descriptor {
            "u1" => Type::Bool,
            "i8" => Type::I8,
            "u8" => Type::U8,
            "i16" => Type::I16,
            "u16" => Type::U16,
            "i32" => Type::I32,
            "u32" => Type::U32,
            "i64" => Type::I64,
            "u64" => Type::U64,
            "f32" => Type::F32,
            "f64" => Type::F64,
            "any" => Type::Tagged,
            _ => Type::Reference(descriptor_id),
        }
    }

    /// Extract the raw FFI type byte for the builder.
    pub(crate) fn as_raw_u8(&self) -> u8 {
        match self {
            Type::Void => sys::Type_TypeId_VOID,
            Type::Bool => sys::Type_TypeId_U1,
            Type::I8 => sys::Type_TypeId_I8,
            Type::U8 => sys::Type_TypeId_U8,
            Type::I16 => sys::Type_TypeId_I16,
            Type::U16 => sys::Type_TypeId_U16,
            Type::I32 => sys::Type_TypeId_I32,
            Type::U32 => sys::Type_TypeId_U32,
            Type::F32 => sys::Type_TypeId_F32,
            Type::F64 => sys::Type_TypeId_F64,
            Type::I64 => sys::Type_TypeId_I64,
            Type::U64 => sys::Type_TypeId_U64,
            Type::Tagged => sys::Type_TypeId_TAGGED,
            Type::Reference(_) => sys::Type_TypeId_REFERENCE,
        }
    }
}

/// Raw type discriminant for internal FFI use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum TypeId {
    Void = sys::Type_TypeId_VOID,
    U1 = sys::Type_TypeId_U1,
    I8 = sys::Type_TypeId_I8,
    U8 = sys::Type_TypeId_U8,
    I16 = sys::Type_TypeId_I16,
    U16 = sys::Type_TypeId_U16,
    I32 = sys::Type_TypeId_I32,
    U32 = sys::Type_TypeId_U32,
    F32 = sys::Type_TypeId_F32,
    F64 = sys::Type_TypeId_F64,
    I64 = sys::Type_TypeId_I64,
    U64 = sys::Type_TypeId_U64,
    Reference = sys::Type_TypeId_REFERENCE,
    Tagged = sys::Type_TypeId_TAGGED,
}

impl TryFrom<u8> for TypeId {
    type Error = Error;
    fn try_from(v: u8) -> Result<Self, Error> {
        match v {
            x if x == Self::Void as u8 => Ok(Self::Void),
            x if x == Self::U1 as u8 => Ok(Self::U1),
            x if x == Self::I8 as u8 => Ok(Self::I8),
            x if x == Self::U8 as u8 => Ok(Self::U8),
            x if x == Self::I16 as u8 => Ok(Self::I16),
            x if x == Self::U16 as u8 => Ok(Self::U16),
            x if x == Self::I32 as u8 => Ok(Self::I32),
            x if x == Self::U32 as u8 => Ok(Self::U32),
            x if x == Self::F32 as u8 => Ok(Self::F32),
            x if x == Self::F64 as u8 => Ok(Self::F64),
            x if x == Self::I64 as u8 => Ok(Self::I64),
            x if x == Self::U64 as u8 => Ok(Self::U64),
            x if x == Self::Reference as u8 => Ok(Self::Reference),
            x if x == Self::Tagged as u8 => Ok(Self::Tagged),
            _ => Err(Error::UnknownTypeId(v)),
        }
    }
}

/// Source language of a class or method.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SourceLang {
    /// ECMAScript (`.language ECMAScript`, wire `0`).
    EcmaScript = sys::SourceLang_ECMASCRIPT,
    /// Default untagged PandaAssembly (`.language PandaAssembly`, wire `1`).
    PandaAssembly = sys::SourceLang_PANDA_ASSEMBLY,
    /// JavaScript (`.language JavaScript`, wire `2`).
    JavaScript = sys::SourceLang_JAVASCRIPT,
    /// TypeScript (`.language TypeScript`, wire `3`).
    TypeScript = sys::SourceLang_TYPESCRIPT,
    /// ArkTS (`.language ArkTS` wire `4` in dynamic `.abc`; `.language eTS` wire `5` in
    /// `static_core` ArkTS 1.2 `.abc`).
    ArkTs = sys::SourceLang_ARKTS,
}

impl TryFrom<u8> for SourceLang {
    type Error = Error;
    fn try_from(v: u8) -> Result<Self, Error> {
        match v {
            x if x == Self::EcmaScript as u8 => Ok(Self::EcmaScript),
            x if x == Self::PandaAssembly as u8 => Ok(Self::PandaAssembly),
            x if x == Self::JavaScript as u8 => Ok(Self::JavaScript),
            x if x == Self::TypeScript as u8 => Ok(Self::TypeScript),
            x if x == Self::ArkTs as u8 => Ok(Self::ArkTs),
            _ => Err(Error::UnknownSourceLang(v)),
        }
    }
}

/// Function kind encoded in dynamic `MethodItem::access_flags[8..15]` (always
/// [`FunctionKind::None`] under [`Dialect::Static`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FunctionKind {
    /// Untyped or static-VM method (`NONE = 0x0`).
    None = sys::FunctionKind_NONE,
    /// Ordinary JS/TS function (`FUNCTION = 0x1`).
    Function = sys::FunctionKind_FUNCTION,
    /// Non-constructor function such as arrow or concise method (`NC_FUNCTION = 0x2`).
    NcFunction = sys::FunctionKind_NC_FUNCTION,
    /// Generator function `function*` (`GENERATOR_FUNCTION = 0x3`).
    GeneratorFunction = sys::FunctionKind_GENERATOR_FUNCTION,
    /// Async function `async function` (`ASYNC_FUNCTION = 0x4`).
    AsyncFunction = sys::FunctionKind_ASYNC_FUNCTION,
    /// Async generator function `async function*` (`ASYNC_GENERATOR_FUNCTION = 0x5`).
    AsyncGeneratorFunction = sys::FunctionKind_ASYNC_GENERATOR_FUNCTION,
    /// Async arrow / non-constructor function (`ASYNC_NC_FUNCTION = 0x6`).
    AsyncNcFunction = sys::FunctionKind_ASYNC_NC_FUNCTION,
    /// `@Concurrent` taskpool function (`CONCURRENT_FUNCTION = 0x7`).
    ConcurrentFunction = sys::FunctionKind_CONCURRENT_FUNCTION,
    /// `@Sendable` class/function (`SENDABLE_FUNCTION = 0x8` bitmask in `access_flags[8..15]`).
    SendableFunction = sys::FunctionKind_SENDABLE_FUNCTION,
}

impl TryFrom<u8> for FunctionKind {
    type Error = Error;
    fn try_from(v: u8) -> Result<Self, Error> {
        match v {
            x if x == Self::None as u8 => Ok(Self::None),
            x if x == Self::Function as u8 => Ok(Self::Function),
            x if x == Self::NcFunction as u8 => Ok(Self::NcFunction),
            x if x == Self::GeneratorFunction as u8 => Ok(Self::GeneratorFunction),
            x if x == Self::AsyncFunction as u8 => Ok(Self::AsyncFunction),
            x if x == Self::AsyncGeneratorFunction as u8 => Ok(Self::AsyncGeneratorFunction),
            x if x == Self::AsyncNcFunction as u8 => Ok(Self::AsyncNcFunction),
            x if x == Self::ConcurrentFunction as u8 => Ok(Self::ConcurrentFunction),
            x if x == Self::SendableFunction as u8 => Ok(Self::SendableFunction),
            _ => Err(Error::UnknownFunctionKind(v)),
        }
    }
}

/// Bytecode container dialect classified from `(FileType, Version)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dialect {
    /// Modern dynamic ECMAScript / ArkTS 1.0–1.1 container (`0.0.0.3`, `9.0.0.0`..=`24.0.0.0`).
    DynamicModern,
    /// Legacy pre-2022-08-18 dynamic container (`0.0.0.2`).
    DynamicLegacy,
    /// Static ArkTS 1.2 / Panda static VM container (`0.0.0.5`, `0.0.0.6`, `0.1.0.7`).
    Static,
}

impl Dialect {
    /// Legacy dynamic `.abc` format version (`0.0.0.2`).
    pub const LEGACY_VERSION: crate::isa::Version = crate::isa::Version::new(0, 0, 0, 2);

    /// Whether `version` is a known static ArkTS 1.2 / `static_core` header
    /// version (`0.0.0.5` HarmonyOS 6.0, `0.0.0.6` HarmonyOS 6.1, or `0.1.0.7`
    /// HarmonyOS 7.0). Note that `0.0.0.3` is dynamic (quickfix `.abc`).
    #[inline]
    pub const fn is_static_version(version: crate::isa::Version) -> bool {
        matches!(
            version.as_bytes(),
            [0, 0, 0, 5] | [0, 0, 0, 6] | [0, 1, 0, 7]
        )
    }

    /// Classify an `.abc` header `(file_type, version)` into its [`Dialect`].
    /// Returns `None` when `file_type` is [`FileType::Invalid`].
    #[inline]
    pub const fn from_header(file_type: FileType, version: crate::isa::Version) -> Option<Self> {
        match file_type {
            FileType::Static => Some(Self::Static),
            FileType::Dynamic => {
                if Self::is_static_version(version) {
                    Some(Self::Static)
                } else {
                    let b = version.as_bytes();
                    if b[0] == 0 && b[1] == 0 && b[2] == 0 && b[3] == 2 {
                        Some(Self::DynamicLegacy)
                    } else {
                        Some(Self::DynamicModern)
                    }
                }
            }
            FileType::Invalid => None,
        }
    }
}

/// Convert a raw `ProtoItem` shorty nibble into [`TypeId`], accounting for
/// `static_core/libarkfile`'s swapped `TAGGED (0x0d)` / `REFERENCE (0x0e)`
/// discriminants under [`Dialect::Static`] (`#63`).
#[inline]
pub(crate) fn type_id_from_shorty(v: u8, dialect: Dialect) -> Result<TypeId, Error> {
    if dialect == Dialect::Static {
        match v {
            crate::isa::STATIC_TYPE_ID_TAGGED => Ok(TypeId::Tagged),
            crate::isa::STATIC_TYPE_ID_REFERENCE => Ok(TypeId::Reference),
            other => TypeId::try_from(other),
        }
    } else {
        TypeId::try_from(v)
    }
}

/// Convert dynamic `FieldItem::type_off` encoding (`vendor/generated/type.h`
/// `Type::GetTypeFromFieldEncoding`) into [`TypeId`].
#[inline]
pub(crate) const fn field_encoding_to_type_id(enc: u32) -> TypeId {
    match enc {
        0x00 => TypeId::U1,
        0x01 => TypeId::I8,
        0x02 => TypeId::U8,
        0x03 => TypeId::I16,
        0x04 => TypeId::U16,
        0x05 => TypeId::I32,
        0x06 => TypeId::U32,
        0x07 => TypeId::F32,
        0x08 => TypeId::F64,
        0x09 => TypeId::I64,
        0x0a => TypeId::U64,
        0x0c => TypeId::Tagged,
        _ => TypeId::Reference,
    }
}

/// Convert `static_core/libarkfile` `FieldItem::type_off` encoding (`code - 2`
/// from `static_core/libarkfile/types.yaml`: `0x00..=0x0a` = `u1..u64`,
/// `0x0b` = `Tagged`, `0x0c` or `>= header_size` = `Reference`) into [`TypeId`].
#[inline]
pub(crate) const fn static_field_encoding_to_type_id(enc: u32) -> TypeId {
    match enc {
        0x00 => TypeId::U1,
        0x01 => TypeId::I8,
        0x02 => TypeId::U8,
        0x03 => TypeId::I16,
        0x04 => TypeId::U16,
        0x05 => TypeId::I32,
        0x06 => TypeId::U32,
        0x07 => TypeId::F32,
        0x08 => TypeId::F64,
        0x09 => TypeId::I64,
        0x0a => TypeId::U64,
        0x0b => TypeId::Tagged,
        _ => TypeId::Reference,
    }
}
