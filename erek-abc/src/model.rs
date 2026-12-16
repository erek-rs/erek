//! Offset-decoupled owned data structures for a decoded `.abc` container.
//!
//! Every public container type is owned (with zero lifetimes on [`File`],
//! [`Class`], [`Method`], and [`Field`]) and resolves cross-item wire offsets
//! into dense semantic indices ([`StringId`], [`MethodIdx`], [`FieldIdx`],
//! [`LiteralArrayIdx`]) so downstream analyses and [`crate::encode`] never rely
//! on raw source-file offsets. Optional `source_offset` fields are retained
//! solely as provenance for byte-exact [`crate::pandasm`] disassembly.
//!
//! # Four Wire-Level Divergences: Dynamic `libpandafile` vs. Static `libarkfile`
//!
//! Container decoding and encoding branch explicitly on [`Dialect`] to respect
//! four wire-level differences introduced by `static_core/libarkfile`:
//!
//! 1. **Swapped `TypeId::TAGGED` / `TypeId::REFERENCE`**:
//!    Dynamic `libpandafile` assigns `REFERENCE = 0x0d` and `TAGGED = 0x0e`
//!    (field encoding `0x0b = Reference`, `0x0c = Tagged`), whereas static
//!    `libarkfile` assigns **`TAGGED (any) = 0x0d`** and **`REFERENCE = 0x0e`**
//!    (field encoding `code - 2`: `0x00..=0x0a` = `u1..u64`, **`0x0b = Tagged`**,
//!    `0x0c` or `>= header_size` = [`Type::Reference`]). Both `ProtoItem` shorty
//!    nibbles and `FieldItem::type_idx` switch mappings under [`Dialect::Static`].
//! 2. **`SourceLanguage::ETS = 5`**:
//!    Static ArkTS 1.2 records and methods encode `ClassTag::SOURCE_LANG = 5`
//!    ([`SourceLang::ArkTs`], disassembled as `.language eTS`), whereas dynamic
//!    `libpandafile` uses `ARKTS = 4` (`0..=4`).
//! 3. **`MethodItem::access_flags` Bits `8..15`**:
//!    Dynamic `libpandafile` packs an 8-bit [`FunctionKind`] into method
//!    `access_flags[8..15]`. Static `libarkfile` uses standard Panda access
//!    flags across `0x0001..=0x8000` (`ACC_NATIVE = 0x0100`,
//!    `ACC_INTERFACE = 0x0200`, `ACC_ABSTRACT = 0x0400`, `ACC_STRICT = 0x0800`,
//!    `ACC_SYNTHETIC = 0x1000`, `ACC_ANNOTATION = 0x2000`,
//!    `ACC_ENUM = 0x4000`); under [`Dialect::Static`], [`Method::function_kind`]
//!    is always [`FunctionKind::None`], [`Method::access_flags`] retains the
//!    full bitmask, and dynamic `es2abc` `Type::U32` field-offset heuristics
//!    are never applied.
//! 4. **Static `FieldValue` & `LiteralTag`**:
//!    Static `FieldTag::INT_VALUE (0x01)` encodes a signed **`SLEB128`**
//!    integer, while `FieldTag::VALUE (0x02)` stores `4` bytes inline for
//!    `<= 32`-bit scalars, `String` (`Lstd/core/String;`), or `LiteralArray`
//!    offsets, and a `4`-byte file offset to an `8`-byte little-endian item for
//!    `I64` / `U64` / `F64` fields. Static `LiteralTag` inserts
//!    `BIGINT = 0x06` (`8B`, [`LiteralValue::BigInt`]), shifting
//!    `METHOD..ARRAY_STRING` to `0x07..=0x16`, `ASYNCGENERATORMETHOD = 0x17`,
//!    `ASYNCMETHOD = 0x18` ([`LiteralValue::AsyncMethod`]),
//!    `LITERALARRAY = 0x19`, and `NULLVALUE = 0xff`. Static homogeneous typed
//!    arrays (`ARRAY_U1..ARRAY_STRING`, `0x0b..=0x16`) store compact
//!    `[len_elems: u32, tag: u8, raw_elements...]` payloads (alongside
//!    `AsmEmitter`'s canonical `[2 + len_elems: u32, tag: u8, len_elems: u32,
//!    raw_elements...]` framing emitted by
//!    [`crate::static_builder::StaticAbcBuilder`] and accepted transparently by
//!    the static literal reader).
//!
//! # Entity Resolution (`EntityRef`, `StaticEntityRef`) & IC-Slot Sync
//!
//! - **Dynamic methods ([`MethodBody::entities`] / [`MethodEntities`])**:
//!   sorted `(EntityKind, raw_operand_id) -> EntityRef` table queried via
//!   binary search, resolving strings, methods, and literal arrays without
//!   per-method `HashMap` overhead. When [`MethodBody::ic_size`] is `Some(n)`,
//!   [`crate::encode`] updates `_ESSlotNumberAnnotation` (`SlotNumber`) to `n`.
//! - **Static methods ([`StaticMethodCode::entities`] / [`StaticMethodEntities`])**:
//!   isolated sorted `(StaticEntityKind, raw_operand_id) -> StaticEntityRef`
//!   table covering all five static entity index domains:
//!
//! | [`StaticEntityKind`] | ISA Properties | Raw Operand Semantics | Resolved [`StaticEntityRef`] |
//! | :--- | :--- | :--- | :--- |
//! | [`StaticEntityKind::TypeId`] | `type_id` | `u16` index into `RegionHeader::class_idx` | [`StaticEntityRef::Type`] |
//! | [`StaticEntityKind::MethodId`] | `method_id`, `static_method_id` | `u16` index into `RegionHeader::method_idx` | [`StaticEntityRef::Method`] (or forensic `ExternalMethod`) |
//! | [`StaticEntityKind::FieldId`] | `field_id`, `static_field_id` | `u16` index into `RegionHeader::field_idx` (`u32` zero-extended in `ets.{ld,st}obj.name*`) | [`StaticEntityRef::Field`] (or forensic `ExternalField`) |
//! | [`StaticEntityKind::StringId`] | `string_id` | `u32` file offset of MUTF-8 `StringItem` | [`StaticEntityRef::String`] |
//! | [`StaticEntityKind::LiteralarrayId`] | `literalarray_id` | `u32`/`u16` index into header `literalarray_idx` | [`StaticEntityRef::LiteralArray`] |
//!
//! # Five Structural Dynamic `Type::U32` Field-Blob Relocations
//!
//! Upstream `es2abc` stores raw container offsets inside five [`Type::U32`]
//! fields on dynamic module/record classes. [`crate::decode`] parses all five
//! structurally into [`FieldValue`] so [`crate::encode`] relocates them cleanly:
//!
//! 1. [`TYPE_SUMMARY_OFFSET_FIELD`] (`"typeSummaryOffset"`) →
//!    [`FieldValue::LiteralArrayRef`] (or [`FieldValue::I32`]`(0)` when `0`).
//! 2. [`MODULE_REQUEST_PHASE_FIELD`] (`"moduleRequestPhaseIdx"`) →
//!    [`FieldValue::ModuleRequestPhase`] (untagged `ModuleLazyImportFlagAccessor`
//!    lazy-import byte array).
//! 3. [`ES_MODULE_RECORD_DESCRIPTOR`] (`"L_ESModuleRecord;"`) /
//!    [`MODULE_RECORD_IDX_FIELD`] (`"moduleRecordIdx"`) →
//!    [`FieldValue::ModuleData`] (untagged `ModuleDataAccessor` ES import/export
//!    declarations).
//! 4. [`ES_SCOPE_NAMES_RECORD_DESCRIPTOR`] (`"L_ESScopeNamesRecord;"`) /
//!    [`SCOPE_NAMES_FIELD`] (`"scopeNames"`) → [`FieldValue::LiteralArrayRef`].
//! 5. [`JSON_FILE_CONTENT_FIELD`] (`"jsonFileContent"`) →
//!    [`FieldValue::JsonFileContent`] (relocated `StringItem` reference).
//!
//! # Two-Pass Nested `LiteralArray` Recovery & Bounded DWARF/LNP Debug Info
//!
//! - **Transitive `LiteralArray` Discovery**: [`crate::decode`] walks header
//!   tables (`<= 12.0.6.0`), method index regions, `scopeNames`,
//!   `typeSummaryOffset`, and annotation-embedded literal arrays iteratively to
//!   recover every transitive [`LiteralValue::LiteralArray`] target—required on
//!   `13.0.1.0+` / `24.0.0.0` where the header literal-array table is empty.
//! - **Iterative `AnnotationValue` Traits**: `Drop`, `Clone`, `PartialEq`, and
//!   `Debug` on [`AnnotationValue`], [`AnnotationElem`], and [`Annotation`] run
//!   on explicit heap workstacks (zero call-stack recursion).
//! - **Bounded Pure-Rust DWARF/LNP State Machine**: [`MethodDebugInfo`]
//!   (`line_table`, `column_table`, `local_vars`, `params`, `source_file`,
//!   `source_code`) is decoded by a bounded pure-Rust `LineNumberProgram`
//!   processor shared between [`crate::decode`] and [`crate::inspect_summary`]
//!   (preserving `ProcessBegin()` row-0 emission, `LINE_BASE = -4`,
//!   `LINE_RANGE = 15`, and [`crate::Error::DebugInfoExtraction`] when a debug
//!   item leaves `file_ = EntityId(0)`).

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::ops::Index;
use std::sync::Arc;

use crate::isa::{Bytecode, StaticBytecode, StaticEntityKind, Version};
use crate::{StringId, StringPool};

// Re-export leaf and classification types belonging to the container model.
pub use crate::annotation::{
    AnnotationElem, AnnotationValue, MethodHandleType, ResolvedMethodHandle,
};
pub use crate::code::{CatchBlock, TryBlock};
pub use crate::debug::{ColumnEntry, LineEntry, LocalVarInfo, ParamInfo};
pub use crate::decode::{
    ES_MODULE_RECORD_DESCRIPTOR, ES_SCOPE_NAMES_RECORD_DESCRIPTOR, JSON_FILE_CONTENT_FIELD,
    MODULE_RECORD_IDX_FIELD, MODULE_REQUEST_PHASE_FIELD, SCOPE_NAMES_FIELD,
    TYPE_SUMMARY_OFFSET_FIELD,
};
pub use crate::file::{inspect_export_metadata, inspect_exported_classes};
pub use crate::literal::{LiteralArrayIdx, LiteralValue};
pub use crate::module::{ModuleData, ModuleRecord, ModuleRequestPhase};
pub use crate::types::{
    AccessFlags, Dialect, FileType, FunctionKind, HasAccessFlags, SourceLang, Type,
};

// ---------------------------------------------------------------------------
// Dense entity indices & typed bytecode entity references (`#50` `R3-D2`)
// ---------------------------------------------------------------------------

/// Dense 0-based index into [`File::all_methods`] (iterating `File::classes`
/// in `BTreeMap` order, then `Class::methods` in `Vec` order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MethodIdx(pub u32);

impl MethodIdx {
    /// Underlying `usize` index into [`File::all_methods`].
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Dense 0-based index into [`File::all_fields`] (iterating `File::classes`
/// in `BTreeMap` order, then `Class::fields` in `Vec` order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FieldIdx(pub u32);

impl FieldIdx {
    /// Underlying `usize` index into [`File::all_fields`].
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Class-qualified method entry returned by [`File::method_table`] and [`File::method_by_idx`].
#[derive(Clone, Copy, Debug)]
pub struct MethodEntry<'a> {
    /// Interned descriptor of the owning [`Class`] (e.g. `"L_GLOBAL;"`).
    pub class_descriptor: StringId,
    /// Owning [`Class`] record in [`File::classes`].
    pub class: &'a Class,
    /// Decoded [`Method`] record.
    pub method: &'a Method,
}

/// Class-qualified field entry returned by [`File::field_table`] and [`File::field_by_idx`].
#[derive(Clone, Copy, Debug)]
pub struct FieldEntry<'a> {
    /// Interned descriptor of the owning [`Class`].
    pub class_descriptor: StringId,
    /// Owning [`Class`] record in [`File::classes`].
    pub class: &'a Class,
    /// Decoded [`Field`] record.
    pub field: &'a Field,
}

/// Typed target of a bytecode entity operand in [`MethodBody::entities`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EntityRef {
    /// String entity (`EntityKind::StringId`): interned string + optional
    /// wire offset provenance (`Some(off)` from decode / `.pa` parse for
    /// `ark_disasm` `# STRING` `[offset:0x…]` byte-identity; `None` on
    /// hand-built / lowered models).
    String {
        /// Interned string handle in [`File::strings`].
        id: StringId,
        /// Optional wire offset of the source `StringItem`.
        source_offset: Option<u32>,
    },
    /// Method entity (`EntityKind::MethodId`) → [`MethodIdx`] in [`File::all_methods`].
    Method(MethodIdx),
    /// Foreign/unowned method item not present in `Class::methods` (retains
    /// interned name + source offset for `ark_disasm` fallback signature
    /// rendering; rejected with `Error::CodeRelocation` on `encode`).
    ExternalMethod {
        /// Interned foreign method name.
        name: StringId,
        /// Wire offset of the unowned `ForeignMethodItem`.
        source_offset: u32,
    },
    /// Literal-array entity (`EntityKind::LiteralarrayId`) → [`LiteralArrayIdx`]
    /// in [`File::literal_arrays`].
    LiteralArray(LiteralArrayIdx),
}

impl EntityRef {
    /// Construct an offsetless string entity reference.
    #[inline]
    #[must_use]
    pub const fn string(id: StringId) -> Self {
        Self::String {
            id,
            source_offset: None,
        }
    }

    /// Construct a string entity reference carrying wire offset provenance.
    #[inline]
    #[must_use]
    pub const fn string_with_offset(id: StringId, off: u32) -> Self {
        Self::String {
            id,
            source_offset: Some(off),
        }
    }

    /// Construct a method entity reference.
    #[inline]
    #[must_use]
    pub const fn method(idx: MethodIdx) -> Self {
        Self::Method(idx)
    }

    /// Construct a literal-array entity reference.
    #[inline]
    #[must_use]
    pub const fn literal_array(idx: LiteralArrayIdx) -> Self {
        Self::LiteralArray(idx)
    }
}

/// Typed target of a `static_core` / ArkTS 1.2 bytecode entity operand in
/// [`StaticMethodCode::entities`] (`#63`, `#64`).
///
/// Kept strictly isolated from dynamic [`EntityRef`] so dynamic pipelines
/// never carry unreachable static arms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticEntityRef {
    /// String entity (`StaticEntityKind::StringId`): interned string + optional
    /// wire offset provenance.
    String {
        /// Interned string handle in [`File::strings`].
        id: StringId,
        /// Optional wire offset of the source `StringItem`.
        source_offset: Option<u32>,
    },
    /// Type/class entity (`StaticEntityKind::TypeId`): resolved [`Type`] +
    /// interned descriptor + optional wire offset provenance.
    Type {
        /// Resolved primitive, tagged, or reference [`Type`].
        ty: Type,
        /// Interned class or primitive descriptor string.
        descriptor: StringId,
        /// Optional wire offset of the source `ClassItem` / `ForeignClassItem`.
        source_offset: Option<u32>,
    },
    /// Method entity (`StaticEntityKind::MethodId`) → [`MethodIdx`] in
    /// [`File::all_methods`] (including `is_external: true` methods attached
    /// to their foreign [`Class`] in [`File::classes`]).
    Method(MethodIdx),
    /// Forensic fallback when an unowned external method cannot be placed on a
    /// [`Class`].
    ExternalMethod {
        /// Interned owner class descriptor.
        class: StringId,
        /// Interned method name.
        name: StringId,
        /// Wire offset of the unowned `ForeignMethodItem`.
        source_offset: u32,
    },
    /// Field entity (`StaticEntityKind::FieldId`) → [`FieldIdx`] in
    /// [`File::all_fields`] (including `is_external: true` fields attached
    /// to their foreign [`Class`] in [`File::classes`]).
    Field(FieldIdx),
    /// Forensic fallback when an unowned external field cannot be placed on a
    /// [`Class`].
    ExternalField {
        /// Interned owner class descriptor.
        class: StringId,
        /// Interned field name.
        name: StringId,
        /// Resolved field [`Type`].
        field_type: Type,
        /// Whether the referencing bytecode instruction was a static field op (`ldstatic*` / `ststatic*`).
        is_static: bool,
        /// Wire offset of the unowned `ForeignFieldItem`.
        source_offset: u32,
    },
    /// Literal-array entity (`StaticEntityKind::LiteralarrayId`) →
    /// [`LiteralArrayIdx`] in [`File::literal_arrays`].
    LiteralArray(LiteralArrayIdx),
}

impl StaticEntityRef {
    /// Construct an offsetless static string entity reference.
    #[inline]
    #[must_use]
    pub const fn string(id: StringId) -> Self {
        Self::String {
            id,
            source_offset: None,
        }
    }

    /// Construct a static string entity reference carrying wire offset provenance.
    #[inline]
    #[must_use]
    pub const fn string_with_offset(id: StringId, off: u32) -> Self {
        Self::String {
            id,
            source_offset: Some(off),
        }
    }

    /// Construct an offsetless static type entity reference.
    #[inline]
    #[must_use]
    pub const fn ty(ty: Type, descriptor: StringId) -> Self {
        Self::Type {
            ty,
            descriptor,
            source_offset: None,
        }
    }

    /// Construct a static type entity reference carrying wire offset provenance.
    #[inline]
    #[must_use]
    pub const fn ty_with_offset(ty: Type, descriptor: StringId, off: u32) -> Self {
        Self::Type {
            ty,
            descriptor,
            source_offset: Some(off),
        }
    }

    /// Construct a static method entity reference.
    #[inline]
    #[must_use]
    pub const fn method(idx: MethodIdx) -> Self {
        Self::Method(idx)
    }

    /// Construct a static field entity reference.
    #[inline]
    #[must_use]
    pub const fn field(idx: FieldIdx) -> Self {
        Self::Field(idx)
    }

    /// Construct a static literal-array entity reference.
    #[inline]
    #[must_use]
    pub const fn literal_array(idx: LiteralArrayIdx) -> Self {
        Self::LiteralArray(idx)
    }
}

// ---------------------------------------------------------------------------
// Compact sorted MethodEntities & Dual-mode MethodCode (`#49`)
// ---------------------------------------------------------------------------

/// Original wire instruction byte offsets and code byte length recorded during `.abc` decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WireCodeOffsets<'a> {
    /// Method-relative starting byte offset of each instruction (`len == insn_count`).
    pub inst_offsets: &'a [u32],
    /// Total byte length of the method's instruction stream (`CodeItem::code_size`).
    pub code_byte_len: u32,
}

struct Fnv1aHasher(u64);

impl Fnv1aHasher {
    #[inline]
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl std::hash::Hasher for Fnv1aHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

fn fnv1a_hash_slice<T: std::hash::Hash>(items: &[T]) -> u64 {
    use std::hash::Hasher;
    let mut hasher = Fnv1aHasher::new();
    hasher.write(&(items.len() as u64).to_le_bytes());
    T::hash_slice(items, &mut hasher);
    hasher.finish()
}

#[derive(Clone, Debug)]
pub(crate) struct DecodedWireOffsets {
    pub(crate) inst_offsets: Box<[u32]>,
    pub(crate) code_byte_len: u32,
    pub(crate) code_fp: u64,
}

impl DecodedWireOffsets {
    pub(crate) fn from_dynamic(
        bcs: &[Bytecode],
        inst_offsets: Box<[u32]>,
        code_byte_len: u32,
    ) -> Self {
        debug_assert_eq!(bcs.len(), inst_offsets.len());
        Self {
            inst_offsets,
            code_byte_len,
            code_fp: fnv1a_hash_slice(bcs),
        }
    }

    pub(crate) fn from_static(
        bcs: &[StaticBytecode],
        inst_offsets: Box<[u32]>,
        code_byte_len: u32,
    ) -> Self {
        debug_assert_eq!(bcs.len(), inst_offsets.len());
        Self {
            inst_offsets,
            code_byte_len,
            code_fp: fnv1a_hash_slice(bcs),
        }
    }

    fn as_wire_offsets_for<T: std::hash::Hash>(&self, bcs: &[T]) -> Option<WireCodeOffsets<'_>> {
        (self.inst_offsets.len() == bcs.len() && fnv1a_hash_slice(bcs) == self.code_fp).then_some(
            WireCodeOffsets {
                inst_offsets: &self.inst_offsets,
                code_byte_len: self.code_byte_len,
            },
        )
    }
}

#[inline]
const fn entity_key_rank(key: &(crate::isa::EntityKind, u32)) -> (u8, u32) {
    (key.0 as u8, key.1)
}

#[inline]
fn entity_key_cmp(
    lhs: &(crate::isa::EntityKind, u32),
    rhs: &(crate::isa::EntityKind, u32),
) -> Ordering {
    entity_key_rank(lhs).cmp(&entity_key_rank(rhs))
}

/// Compact sorted `(EntityKind, raw_operand_id) -> EntityRef` table on
/// [`MethodBody`] (`#49`).
///
/// Replaces per-method `HashMap` bucket overhead with a dense `Vec` sorted
/// strictly by `(kind as u8, raw_id)` and queried via binary search.
#[derive(Clone, Debug, Default)]
pub struct MethodEntities {
    entries: Vec<((crate::isa::EntityKind, u32), EntityRef)>,
    wire_offsets: Option<DecodedWireOffsets>,
}

impl PartialEq for MethodEntities {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

impl Eq for MethodEntities {}

impl MethodEntities {
    /// Construct an empty entity table.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            wire_offsets: None,
        }
    }

    /// Construct an empty entity table with pre-reserved capacity.
    #[inline]
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            entries: Vec::with_capacity(cap),
            wire_offsets: None,
        }
    }

    #[inline]
    pub(crate) const fn with_wire_offsets(wire_offsets: DecodedWireOffsets) -> Self {
        Self {
            entries: Vec::new(),
            wire_offsets: Some(wire_offsets),
        }
    }

    pub(crate) fn replace_entries_from_iter<
        T: IntoIterator<Item = ((crate::isa::EntityKind, u32), EntityRef)>,
    >(
        &mut self,
        iter: T,
    ) {
        let wire_offsets = self.wire_offsets.take();
        *self = Self::from_iter(iter);
        self.wire_offsets = wire_offsets;
    }

    pub(crate) fn extend_entries<
        T: IntoIterator<Item = ((crate::isa::EntityKind, u32), EntityRef)>,
    >(
        &mut self,
        iter: T,
    ) {
        let wire_offsets = self.wire_offsets.take();
        let prev = std::mem::take(&mut self.entries);
        let extra = iter.into_iter();
        let (lo, _) = extra.size_hint();
        let mut all = Vec::with_capacity(prev.len() + lo);
        all.extend(prev);
        all.extend(extra);
        *self = Self::from_iter(all);
        self.wire_offsets = wire_offsets;
    }

    /// Number of stored `(EntityKind, raw_id)` mappings.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the entity table is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Remove all entries from the table.
    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Whether `key` is present in the table.
    #[inline]
    #[must_use]
    pub fn contains_key(&self, key: &(crate::isa::EntityKind, u32)) -> bool {
        self.get(key).is_some()
    }

    /// Binary-search lookup by `&(EntityKind, raw_id)`.
    #[inline]
    #[must_use]
    pub fn get(&self, key: &(crate::isa::EntityKind, u32)) -> Option<&EntityRef> {
        let pos = self
            .entries
            .binary_search_by(|(k, _)| entity_key_cmp(k, key))
            .ok()?;
        Some(&self.entries[pos].1)
    }

    /// Mutable binary-search lookup by `&(EntityKind, raw_id)`.
    #[inline]
    pub fn get_mut(&mut self, key: &(crate::isa::EntityKind, u32)) -> Option<&mut EntityRef> {
        let pos = self
            .entries
            .binary_search_by(|(k, _)| entity_key_cmp(k, key))
            .ok()?;
        Some(&mut self.entries[pos].1)
    }

    /// Insert or replace `(key, value)`, returning any displaced [`EntityRef`].
    pub fn insert(
        &mut self,
        key: (crate::isa::EntityKind, u32),
        value: EntityRef,
    ) -> Option<EntityRef> {
        if let Some((last_k, _)) = self.entries.last()
            && entity_key_cmp(last_k, &key).is_lt()
        {
            self.entries.push((key, value));
            return None;
        }
        match self
            .entries
            .binary_search_by(|(k, _)| entity_key_cmp(k, &key))
        {
            Ok(pos) => Some(std::mem::replace(&mut self.entries[pos].1, value)),
            Err(pos) => {
                self.entries.insert(pos, (key, value));
                None
            }
        }
    }

    /// Remove `key` from the table, returning its [`EntityRef`] if present.
    pub fn remove(&mut self, key: &(crate::isa::EntityKind, u32)) -> Option<EntityRef> {
        let pos = self
            .entries
            .binary_search_by(|(k, _)| entity_key_cmp(k, key))
            .ok()?;
        Some(self.entries.remove(pos).1)
    }

    /// Iterate `(&(EntityKind, raw_id), &EntityRef)` in canonical `(kind, raw_id)` order.
    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = (&(crate::isa::EntityKind, u32), &EntityRef)>
    + DoubleEndedIterator
    + '_ {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    /// Iterate `&(EntityKind, raw_id)` keys in canonical `(kind, raw_id)` order.
    pub fn keys(
        &self,
    ) -> impl ExactSizeIterator<Item = &(crate::isa::EntityKind, u32)> + DoubleEndedIterator + '_
    {
        self.entries.iter().map(|(k, _)| k)
    }

    /// Iterate `&EntityRef` values in canonical `(kind, raw_id)` order.
    pub fn values(&self) -> impl ExactSizeIterator<Item = &EntityRef> + DoubleEndedIterator + '_ {
        self.entries.iter().map(|(_, v)| v)
    }

    /// Mutably iterate `&mut EntityRef` values in canonical `(kind, raw_id)` order.
    pub fn values_mut(
        &mut self,
    ) -> impl ExactSizeIterator<Item = &mut EntityRef> + DoubleEndedIterator + '_ {
        self.entries.iter_mut().map(|(_, v)| v)
    }
}

impl Index<&(crate::isa::EntityKind, u32)> for MethodEntities {
    type Output = EntityRef;

    fn index(&self, key: &(crate::isa::EntityKind, u32)) -> &Self::Output {
        match self.get(key) {
            Some(v) => v,
            None => panic!("no entry found for key {key:?} in MethodEntities"),
        }
    }
}

impl FromIterator<((crate::isa::EntityKind, u32), EntityRef)> for MethodEntities {
    fn from_iter<T: IntoIterator<Item = ((crate::isa::EntityKind, u32), EntityRef)>>(
        iter: T,
    ) -> Self {
        let raw: Vec<_> = iter.into_iter().collect();
        if raw.is_empty() {
            return Self::new();
        }
        // Tag original position so last-write-wins on duplicate keys after stable sort.
        let mut indexed: Vec<_> = raw.into_iter().enumerate().collect();
        indexed.sort_by(|(ia, (ka, _)), (ib, (kb, _))| {
            entity_key_cmp(ka, kb).then_with(|| ia.cmp(ib))
        });
        let mut entries: Vec<((crate::isa::EntityKind, u32), EntityRef)> =
            Vec::with_capacity(indexed.len());
        for (_, (k, v)) in indexed {
            if let Some((last_k, last_v)) = entries.last_mut()
                && *last_k == k
            {
                *last_v = v;
            } else {
                entries.push((k, v));
            }
        }
        Self {
            entries,
            wire_offsets: None,
        }
    }
}

impl From<HashMap<(crate::isa::EntityKind, u32), EntityRef>> for MethodEntities {
    fn from(map: HashMap<(crate::isa::EntityKind, u32), EntityRef>) -> Self {
        // Keys in `HashMap` are unique; sorting by `(kind as u8, raw_id)`
        // establishes a canonical `N20`-deterministic layout independent of
        // `HashMap` bucket iteration order.
        let mut entries: Vec<_> = map.into_iter().collect();
        entries.sort_by(|(ka, _), (kb, _)| entity_key_cmp(ka, kb));
        Self {
            entries,
            wire_offsets: None,
        }
    }
}

impl<'a> IntoIterator for &'a MethodEntities {
    type Item = (&'a (crate::isa::EntityKind, u32), &'a EntityRef);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'a, ((crate::isa::EntityKind, u32), EntityRef)>,
        fn(
            &'a ((crate::isa::EntityKind, u32), EntityRef),
        ) -> (&'a (crate::isa::EntityKind, u32), &'a EntityRef),
    >;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter().map(|(k, v)| (k, v))
    }
}

impl IntoIterator for MethodEntities {
    type Item = ((crate::isa::EntityKind, u32), EntityRef);
    type IntoIter = std::vec::IntoIter<((crate::isa::EntityKind, u32), EntityRef)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

/// Validated zero-copy byte range inside a shared `Arc<[u8]>` `.abc` backing
/// buffer for lazy method-body decoding (`#49`).
#[derive(Clone, Debug)]
pub struct MethodSpan {
    /// Shared `.abc` file buffer owning the method's instruction bytes.
    pub backing: Arc<[u8]>,
    /// Starting byte offset of the instruction stream inside [`Self::backing`].
    pub offset: u32,
    /// Byte length of the instruction stream (`CodeItem::code_size`).
    pub len: u32,
    /// Validated instruction count decoded during container scan.
    pub insn_count: u32,
    /// `true` when the container uses the legacy `0.0.0.2` dynamic ISA.
    pub legacy: bool,
}

impl MethodSpan {
    /// Borrow the raw instruction slice inside [`Self::backing`].
    #[inline]
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        let start = self.offset as usize;
        let end = start.saturating_add(self.len as usize);
        self.backing.get(start..end).unwrap_or(&[])
    }

    /// Decode the dynamic instruction stream together with each instruction's
    /// method-relative starting wire byte offset (`(Bytecode, byte_offset)`).
    ///
    /// Dispatches to [`crate::isa::decode_legacy`] when [`Self::legacy`] is
    /// `true` and [`crate::isa::decode`] otherwise, returning an empty `Vec`
    /// when [`Self::bytes`] is empty or malformed.
    #[must_use]
    pub fn decode_with_offsets(&self) -> Vec<(Bytecode, u32)> {
        let raw = self.bytes();
        if raw.is_empty() {
            return Vec::new();
        }
        let res = if self.legacy {
            crate::isa::decode_legacy(raw)
        } else {
            crate::isa::decode(raw)
        };
        res.unwrap_or_default()
    }

    fn decode_bytecodes(&self) -> Vec<Bytecode> {
        self.decode_with_offsets()
            .into_iter()
            .map(|(bc, _)| bc)
            .collect()
    }
}

impl PartialEq for MethodSpan {
    fn eq(&self, other: &Self) -> bool {
        self.insn_count == other.insn_count
            && self.legacy == other.legacy
            && self.bytes() == other.bytes()
    }
}

impl Eq for MethodSpan {}

/// Validated zero-copy byte range inside a shared `Arc<[u8]>` static `.abc`
/// backing buffer for lazy static method-body decoding (`#63`).
#[derive(Clone, Debug)]
pub struct StaticMethodSpan {
    /// Shared static `.abc` file buffer owning the method's instruction bytes.
    pub backing: Arc<[u8]>,
    /// Starting byte offset of the instruction stream inside [`Self::backing`].
    pub offset: u32,
    /// Byte length of the instruction stream (`CodeItem::code_size`).
    pub len: u32,
    /// Validated static instruction count decoded during container scan.
    pub insn_count: u32,
}

impl StaticMethodSpan {
    /// Borrow the raw instruction slice inside [`Self::backing`].
    #[inline]
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        let start = self.offset as usize;
        let end = start.saturating_add(self.len as usize);
        self.backing.get(start..end).unwrap_or(&[])
    }

    /// Decode the static instruction stream together with each instruction's
    /// method-relative starting wire byte offset (`(StaticBytecode, byte_offset)`).
    ///
    /// Uses [`crate::isa::decode_static`], returning an empty `Vec` when
    /// [`Self::bytes`] is empty or malformed.
    #[must_use]
    pub fn decode_with_offsets(&self) -> Vec<(StaticBytecode, u32)> {
        let raw = self.bytes();
        if raw.is_empty() {
            return Vec::new();
        }
        crate::isa::decode_static(raw).unwrap_or_default()
    }

    fn decode_static_bytecodes(&self) -> Vec<StaticBytecode> {
        self.decode_with_offsets()
            .into_iter()
            .map(|(bc, _)| bc)
            .collect()
    }
}

impl PartialEq for StaticMethodSpan {
    fn eq(&self, other: &Self) -> bool {
        self.insn_count == other.insn_count && self.bytes() == other.bytes()
    }
}

impl Eq for StaticMethodSpan {}

#[inline]
const fn static_entity_key_rank(key: &(StaticEntityKind, u32)) -> (u8, u32) {
    (key.0 as u8, key.1)
}

#[inline]
fn static_entity_key_cmp(lhs: &(StaticEntityKind, u32), rhs: &(StaticEntityKind, u32)) -> Ordering {
    static_entity_key_rank(lhs).cmp(&static_entity_key_rank(rhs))
}

/// Compact sorted `(StaticEntityKind, raw_operand_id) -> StaticEntityRef`
/// table on [`StaticMethodCode`] (`#63`, `N20` deterministic binary search).
#[derive(Clone, Debug, Default)]
pub struct StaticMethodEntities {
    entries: Vec<((StaticEntityKind, u32), StaticEntityRef)>,
    wire_offsets: Option<DecodedWireOffsets>,
}

impl PartialEq for StaticMethodEntities {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

impl Eq for StaticMethodEntities {}

impl StaticMethodEntities {
    /// Construct an empty static entity table.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            wire_offsets: None,
        }
    }

    /// Construct an empty static entity table with pre-reserved capacity.
    #[inline]
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            entries: Vec::with_capacity(cap),
            wire_offsets: None,
        }
    }

    #[inline]
    pub(crate) const fn with_wire_offsets(wire_offsets: DecodedWireOffsets) -> Self {
        Self {
            entries: Vec::new(),
            wire_offsets: Some(wire_offsets),
        }
    }

    pub(crate) fn replace_entries_from_iter<
        T: IntoIterator<Item = ((StaticEntityKind, u32), StaticEntityRef)>,
    >(
        &mut self,
        iter: T,
    ) {
        let wire_offsets = self.wire_offsets.take();
        *self = Self::from_iter(iter);
        self.wire_offsets = wire_offsets;
    }

    /// Number of stored `(StaticEntityKind, raw_id)` mappings.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the static entity table is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Remove all entries from the table.
    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Whether `key` is present in the table.
    #[inline]
    #[must_use]
    pub fn contains_key(&self, key: &(StaticEntityKind, u32)) -> bool {
        self.get(key).is_some()
    }

    /// Binary-search lookup by `&(StaticEntityKind, raw_id)`.
    #[inline]
    #[must_use]
    pub fn get(&self, key: &(StaticEntityKind, u32)) -> Option<&StaticEntityRef> {
        let pos = self
            .entries
            .binary_search_by(|(k, _)| static_entity_key_cmp(k, key))
            .ok()?;
        Some(&self.entries[pos].1)
    }

    /// Mutable binary-search lookup by `&(StaticEntityKind, raw_id)`.
    #[inline]
    pub fn get_mut(&mut self, key: &(StaticEntityKind, u32)) -> Option<&mut StaticEntityRef> {
        let pos = self
            .entries
            .binary_search_by(|(k, _)| static_entity_key_cmp(k, key))
            .ok()?;
        Some(&mut self.entries[pos].1)
    }

    /// Insert or replace `(key, value)`, returning any displaced [`StaticEntityRef`].
    pub fn insert(
        &mut self,
        key: (StaticEntityKind, u32),
        value: StaticEntityRef,
    ) -> Option<StaticEntityRef> {
        if let Some((last_k, _)) = self.entries.last()
            && static_entity_key_cmp(last_k, &key).is_lt()
        {
            self.entries.push((key, value));
            return None;
        }
        match self
            .entries
            .binary_search_by(|(k, _)| static_entity_key_cmp(k, &key))
        {
            Ok(pos) => Some(std::mem::replace(&mut self.entries[pos].1, value)),
            Err(pos) => {
                self.entries.insert(pos, (key, value));
                None
            }
        }
    }

    /// Remove `key` from the table, returning its [`StaticEntityRef`] if present.
    pub fn remove(&mut self, key: &(StaticEntityKind, u32)) -> Option<StaticEntityRef> {
        let pos = self
            .entries
            .binary_search_by(|(k, _)| static_entity_key_cmp(k, key))
            .ok()?;
        Some(self.entries.remove(pos).1)
    }

    /// Iterate `(&(StaticEntityKind, raw_id), &StaticEntityRef)` in canonical order.
    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = (&(StaticEntityKind, u32), &StaticEntityRef)>
    + DoubleEndedIterator
    + '_ {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    /// Iterate `&(StaticEntityKind, raw_id)` keys in canonical order.
    pub fn keys(
        &self,
    ) -> impl ExactSizeIterator<Item = &(StaticEntityKind, u32)> + DoubleEndedIterator + '_ {
        self.entries.iter().map(|(k, _)| k)
    }

    /// Iterate `&StaticEntityRef` values in canonical order.
    pub fn values(
        &self,
    ) -> impl ExactSizeIterator<Item = &StaticEntityRef> + DoubleEndedIterator + '_ {
        self.entries.iter().map(|(_, v)| v)
    }

    /// Mutably iterate `&mut StaticEntityRef` values in canonical order.
    pub fn values_mut(
        &mut self,
    ) -> impl ExactSizeIterator<Item = &mut StaticEntityRef> + DoubleEndedIterator + '_ {
        self.entries.iter_mut().map(|(_, v)| v)
    }
}

impl Index<&(StaticEntityKind, u32)> for StaticMethodEntities {
    type Output = StaticEntityRef;

    fn index(&self, key: &(StaticEntityKind, u32)) -> &Self::Output {
        match self.get(key) {
            Some(v) => v,
            None => panic!("no entry found for key {key:?} in StaticMethodEntities"),
        }
    }
}

impl FromIterator<((StaticEntityKind, u32), StaticEntityRef)> for StaticMethodEntities {
    fn from_iter<T: IntoIterator<Item = ((StaticEntityKind, u32), StaticEntityRef)>>(
        iter: T,
    ) -> Self {
        let raw: Vec<_> = iter.into_iter().collect();
        if raw.is_empty() {
            return Self::new();
        }
        let mut indexed: Vec<_> = raw.into_iter().enumerate().collect();
        indexed.sort_by(|(ia, (ka, _)), (ib, (kb, _))| {
            static_entity_key_cmp(ka, kb).then_with(|| ia.cmp(ib))
        });
        let mut entries: Vec<((StaticEntityKind, u32), StaticEntityRef)> =
            Vec::with_capacity(indexed.len());
        for (_, (k, v)) in indexed {
            if let Some((last_k, last_v)) = entries.last_mut()
                && *last_k == k
            {
                *last_v = v;
            } else {
                entries.push((k, v));
            }
        }
        Self {
            entries,
            wire_offsets: None,
        }
    }
}

impl From<HashMap<(StaticEntityKind, u32), StaticEntityRef>> for StaticMethodEntities {
    fn from(map: HashMap<(StaticEntityKind, u32), StaticEntityRef>) -> Self {
        let mut entries: Vec<_> = map.into_iter().collect();
        entries.sort_by(|(ka, _), (kb, _)| static_entity_key_cmp(ka, kb));
        Self {
            entries,
            wire_offsets: None,
        }
    }
}

impl<'a> IntoIterator for &'a StaticMethodEntities {
    type Item = (&'a (StaticEntityKind, u32), &'a StaticEntityRef);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'a, ((StaticEntityKind, u32), StaticEntityRef)>,
        fn(
            &'a ((StaticEntityKind, u32), StaticEntityRef),
        ) -> (&'a (StaticEntityKind, u32), &'a StaticEntityRef),
    >;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter().map(|(k, v)| (k, v))
    }
}

impl IntoIterator for StaticMethodEntities {
    type Item = ((StaticEntityKind, u32), StaticEntityRef);
    type IntoIter = std::vec::IntoIter<((StaticEntityKind, u32), StaticEntityRef)>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

/// Dual-mode static instruction storage (`#63`): eagerly materialized
/// [`StaticBytecode`]s or a validated zero-copy [`StaticMethodSpan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StaticCodeStorage {
    /// Eagerly materialized static instructions.
    Decoded(Vec<StaticBytecode>),
    /// Zero-copy validated byte range inside the backing `.abc` buffer.
    Span(StaticMethodSpan),
}

impl Default for StaticCodeStorage {
    #[inline]
    fn default() -> Self {
        Self::Decoded(Vec::new())
    }
}

impl From<Vec<StaticBytecode>> for StaticCodeStorage {
    #[inline]
    fn from(v: Vec<StaticBytecode>) -> Self {
        Self::Decoded(v)
    }
}

impl StaticCodeStorage {
    /// Number of static instructions without materializing lazy spans.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Decoded(v) => v.len(),
            Self::Span(s) => s.insn_count as usize,
        }
    }

    /// Whether the static method contains zero instructions.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow decoded static instructions directly when eager, or decode
    /// transiently on the fly when backed by a [`StaticMethodSpan`].
    #[must_use]
    pub fn decode_cow(&self) -> Cow<'_, [StaticBytecode]> {
        match self {
            Self::Decoded(v) => Cow::Borrowed(v.as_slice()),
            Self::Span(s) => Cow::Owned(s.decode_static_bytecodes()),
        }
    }

    /// Consume `self` and return an owned `Vec<StaticBytecode>`.
    #[must_use]
    pub fn into_vec(self) -> Vec<StaticBytecode> {
        match self {
            Self::Decoded(v) => v,
            Self::Span(s) => s.decode_static_bytecodes(),
        }
    }
}

/// Isolated static (`0.0.0.5` / `0.0.0.6` / `0.1.0.7`) method payload pairing
/// [`StaticCodeStorage`] with [`StaticMethodEntities`] (`#63`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StaticMethodCode {
    /// Eager or zero-copy static instruction sequence.
    pub storage: StaticCodeStorage,
    /// `(StaticEntityKind, raw_operand_id) -> StaticEntityRef` lookup table.
    pub entities: StaticMethodEntities,
}

/// Dual-mode method instruction storage (`#49`, `#63`): eagerly materialized
/// dynamic [`Bytecode`]s, a validated zero-copy dynamic [`MethodSpan`], or an
/// isolated [`StaticMethodCode`] for `Dialect::Static` containers.
#[derive(Clone, Debug, PartialEq)]
pub enum MethodCode {
    /// Eagerly materialized dynamic [`Bytecode`] instructions.
    Decoded(Vec<Bytecode>),
    /// Zero-copy validated dynamic [`MethodSpan`].
    Span(MethodSpan),
    /// Isolated static ArkTS 1.2 / `static_core` method code and entity table.
    Static(StaticMethodCode),
}

impl Default for MethodCode {
    #[inline]
    fn default() -> Self {
        Self::Decoded(Vec::new())
    }
}

impl From<Vec<Bytecode>> for MethodCode {
    #[inline]
    fn from(v: Vec<Bytecode>) -> Self {
        Self::Decoded(v)
    }
}

impl MethodCode {
    /// Whether this body holds `static_core` / ArkTS 1.2 [`StaticBytecode`]
    /// instructions ([`MethodCode::Static`]) rather than dynamic [`Bytecode`]s.
    #[inline]
    #[must_use]
    pub const fn is_static(&self) -> bool {
        matches!(self, Self::Static(_))
    }

    /// Number of instructions in the method across **both** dynamic and static
    /// dialects without materializing lazy spans.
    ///
    /// Prefer [`Self::insn_count`] when querying dialect-agnostic instruction
    /// counts; note that on [`MethodCode::Static`], `len()` / `insn_count()` is
    /// the static instruction count whereas dynamic [`Self::decode_cow`] and
    /// [`Self::into_vec`] return empty slices/vectors (use
    /// [`Self::static_bytecodes`] or [`Self::into_static_vec`] instead).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Decoded(v) => v.len(),
            Self::Span(s) => s.insn_count as usize,
            Self::Static(s) => s.storage.len(),
        }
    }

    /// Dialect-agnostic instruction count across both dynamic ([`Bytecode`]) and
    /// static ([`StaticBytecode`]) method bodies without materializing lazy spans.
    #[inline]
    #[must_use]
    pub fn insn_count(&self) -> usize {
        self.len()
    }

    /// Whether the method contains zero instructions (covers both dynamic and
    /// static dialects).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Yield decoded **dynamic** [`Bytecode`] instructions (borrowing directly
    /// when eager [`MethodCode::Decoded`] or decoding transiently from a dynamic
    /// [`MethodSpan`]).
    ///
    /// Returns an empty slice (`&[]`) when `self` is [`MethodCode::Static`],
    /// even when [`Self::insn_count`] / [`Self::len`] is non-zero; use
    /// [`Self::static_bytecodes`] (or [`MethodBody::static_bytecodes`]) to read
    /// [`StaticBytecode`] streams.
    #[must_use]
    pub fn decode_cow(&self) -> Cow<'_, [Bytecode]> {
        match self {
            Self::Decoded(v) => Cow::Borrowed(v.as_slice()),
            Self::Span(s) => Cow::Owned(s.decode_bytecodes()),
            Self::Static(_) => Cow::Borrowed(&[]),
        }
    }

    /// Yield decoded **static** (`0.0.0.6` / `0.1.0.7`) [`StaticBytecode`]
    /// instructions when [`MethodCode::Static`], or return `&[]` for dynamic
    /// method bodies.
    #[must_use]
    pub fn static_bytecodes(&self) -> Cow<'_, [StaticBytecode]> {
        self.decode_static_cow()
    }

    /// Alias for [`Self::static_bytecodes`]: borrow or transiently decode
    /// [`StaticBytecode`]s when [`MethodCode::Static`], or return `&[]` for
    /// dynamic method bodies.
    #[must_use]
    pub fn decode_static_cow(&self) -> Cow<'_, [StaticBytecode]> {
        match self {
            Self::Static(s) => s.storage.decode_cow(),
            Self::Decoded(_) | Self::Span(_) => Cow::Borrowed(&[]),
        }
    }

    /// Borrow the static entity table if this is a [`MethodCode::Static`] body.
    #[inline]
    #[must_use]
    pub fn static_entities(&self) -> Option<&StaticMethodEntities> {
        match self {
            Self::Static(s) => Some(&s.entities),
            Self::Decoded(_) | Self::Span(_) => None,
        }
    }

    /// Mutably borrow the static entity table if this is a [`MethodCode::Static`] body.
    #[inline]
    pub fn static_entities_mut(&mut self) -> Option<&mut StaticMethodEntities> {
        match self {
            Self::Static(s) => Some(&mut s.entities),
            Self::Decoded(_) | Self::Span(_) => None,
        }
    }

    /// Consume `self` and return an owned dynamic `Vec<Bytecode>`.
    ///
    /// Returns an empty `Vec` when `self` is [`MethodCode::Static`] (even if
    /// [`Self::insn_count`] > 0); use [`Self::into_static_vec`] to extract
    /// owned [`StaticBytecode`] instructions from static method bodies.
    #[must_use]
    pub fn into_vec(self) -> Vec<Bytecode> {
        match self {
            Self::Decoded(v) => v,
            Self::Span(s) => s.decode_bytecodes(),
            Self::Static(_) => Vec::new(),
        }
    }

    /// Consume `self` and return an owned static `Vec<StaticBytecode>` (empty
    /// for dynamic [`MethodCode::Decoded`] / [`MethodCode::Span`] bodies).
    #[must_use]
    pub fn into_static_vec(self) -> Vec<StaticBytecode> {
        match self {
            Self::Static(s) => s.storage.into_vec(),
            Self::Decoded(_) | Self::Span(_) => Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

/// Fully-decoded ABC file.
#[derive(Clone, Debug)]
pub struct File {
    /// 4-byte container format version (`M.m.p.b`).
    pub version: Version,
    /// Declared Adler-32 checksum from the file header (`+0x08`).
    pub checksum: u32,
    /// Logical container byte size (`header.file_size`, `+0x10`).
    pub size: u32,
    /// Classified container file type (`Dynamic` vs. `Static`).
    pub file_type: FileType,
    /// String interner — all string data lives here.
    pub strings: StringPool,
    /// Classes keyed by interned descriptor (e.g. `"L_GLOBAL;"`).
    pub classes: BTreeMap<StringId, Class>,
    /// Literal arrays (indexed by [`LiteralArrayIdx`]). Beyond header-table
    /// entries this includes arrays reached through method index regions,
    /// scope-names / type-summary fields, and nested literal-array payloads
    /// recovered transitively at decode.
    pub literal_arrays: Vec<LiteralArray>,
    /// The raw header literal-array index table, in header order and
    /// INCLUDING the module-record / module-request-phase blob slots that
    /// [`File::literal_arrays`] excludes (they are untagged blobs, not
    /// literal arrays). Only populated for files whose header carries the
    /// table (version ≤ 12.0.6.0 — vendored
    /// `LAST_CONTAINS_LITERAL_IN_HEADER_VERSION`); empty for 13.x+/24.x
    /// (no header table) and for hand-built models. The pandasm emitter's
    /// byte-identity with upstream `ark_disasm` depends on the original
    /// header positions, which are otherwise unrecoverable once the
    /// excluded slots are dropped.
    pub literal_array_header_offsets: Vec<u32>,
}

/// A decoded class with nested methods, fields, and annotations.
#[derive(Clone, Debug)]
pub struct Class {
    /// Interned Panda descriptor (e.g. `"L_GLOBAL;"`, `"Lcom/example/Foo;"`, `"[I"`).
    pub descriptor: StringId,
    /// Interned display/record name stripped of surrounding `L` and `;` with `/` → `.`.
    pub name: StringId,
    /// Access flags (`ACC_PUBLIC`, `ACC_FINAL`, `ACC_INTERFACE`, `ACC_ANNOTATION`, etc.).
    pub access_flags: AccessFlags,
    /// Source language tag (`ClassTag::SOURCE_LANG`).
    pub source_lang: SourceLang,
    /// Optional source file path (`ClassTag::SOURCE_FILE`).
    pub source_file: Option<StringId>,
    /// `true` when decoded from `ForeignClassItem` inside `foreign_off..foreign_off + foreign_size`.
    pub is_external: bool,
    /// Optional superclass descriptor (`None` when `super_class_off == 0`).
    pub super_class: Option<StringId>,
    /// Implemented interface descriptors (`ClassTag::INTERFACES`).
    pub interfaces: Vec<StringId>,
    /// Methods owned by (or attached to) this class.
    pub methods: Vec<Method>,
    /// Fields owned by (or attached to) this class.
    pub fields: Vec<Field>,
    /// Class-level annotations grouped by retention policy.
    pub annotations: Annotations,
}

/// A decoded method.
#[derive(Clone, Debug)]
pub struct Method {
    /// Interned method name (e.g. `"func_main_0"`, `".ctor"`, `"_ctor_"`).
    pub name: StringId,
    /// Offset of the method item in the source file; 0 for hand-built
    /// models. This is the file's unique method identity — names are not
    /// unique across classes.
    pub offset: u32,
    /// Method access flags (`ACC_PUBLIC`, `ACC_STATIC`, `ACC_NATIVE`, etc.).
    pub access_flags: AccessFlags,
    /// Dynamic ECMAScript function kind (`access_flags[8..15]`; `FunctionKind::None` on `Dialect::Static`).
    pub function_kind: FunctionKind,
    /// Source language tag (`MethodTag::SOURCE_LANG` or inherited from owning [`Class`]).
    pub source_lang: SourceLang,
    /// `true` when decoded from `ForeignMethodItem` without an inline `MethodItem` definition.
    pub is_external: bool,
    /// Prototype return type (`Some(Type::Void)` / `Some(Type::Tagged)` / etc.).
    pub return_type: Option<Type>,
    /// Explicit prototype parameter types (excluding implicit receiver `this`).
    pub arg_types: Vec<Type>,
    /// Method instruction body and exception handlers (`None` for external/abstract/native methods).
    pub body: Option<MethodBody>,
    /// Method-level annotations grouped by retention policy.
    pub annotations: Annotations,
    /// Per-parameter annotations, indexed by parameter position.
    pub param_annotations: ParamAnnotations,
    /// Optional DWARF / `LineNumberProgram` debug information (`MethodTag::DEBUG_INFO`).
    pub debug: Option<MethodDebugInfo>,
}

/// Per-parameter annotations, indexed by parameter position.
///
/// Both `compile_time` (`MethodTag::PARAM_ANNOTATION`) and `runtime`
/// (`MethodTag::RUNTIME_PARAM_ANNOTATION`) buckets are decoded and sealed
/// independently on [`crate::encode`] without cross-bucket folding.
#[derive(Clone, Debug, Default)]
pub struct ParamAnnotations {
    /// Compile-time parameter annotations (`MethodTag::PARAM_ANNOTATION`), indexed by parameter slot.
    pub compile_time: Vec<Vec<Annotation>>,
    /// Runtime-visible parameter annotations (`MethodTag::RUNTIME_PARAM_ANNOTATION`), indexed by parameter slot.
    pub runtime: Vec<Vec<Annotation>>,
}

/// A decoded field.
#[derive(Clone, Debug)]
pub struct Field {
    /// Interned field name.
    pub name: StringId,
    /// Offset of the field item in the source file; 0 for hand-built
    /// models. This is the file's unique field identity — names are not
    /// unique across classes.
    pub offset: u32,
    /// Declared scalar, tagged, or reference [`Type`].
    pub field_type: Type,
    /// Field access flags (`ACC_PUBLIC`, `ACC_STATIC`, `ACC_FINAL`, etc.).
    pub access_flags: AccessFlags,
    /// `true` when decoded from `ForeignFieldItem`.
    pub is_external: bool,
    /// Optional constant or structural blob value (`FieldTag::INT_VALUE` / `FieldTag::VALUE`).
    pub initial_value: Option<FieldValue>,
    /// Field-level annotations grouped by retention policy.
    pub annotations: Annotations,
}

/// Initial value of a field.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldValue {
    /// 32-bit integer value (`FieldTag::INT_VALUE` or `<= 32`-bit `FieldTag::VALUE`).
    I32(i32),
    /// 64-bit integer value (`FieldTag::VALUE` pointing to an 8-byte `ValueItem`).
    I64(i64),
    /// 32-bit IEEE-754 float value (`FieldTag::VALUE`).
    F32(f32),
    /// 64-bit IEEE-754 float value (`FieldTag::VALUE` pointing to an 8-byte `ValueItem`).
    F64(f64),
    /// String item reference (`FieldTag::VALUE` + `u32` `StringItem` offset),
    /// used for static/constant string fields (`Type::Reference` or `Type::U32`).
    String(StringId),
    /// Module-record field (standalone `_ESModuleRecord`, or `moduleRecordIdx`
    /// on the module's own record class in `--merge-abc` output): the u32 wire
    /// value is the source-file offset of an untagged ModuleDataAccessor-format
    /// blob (vendored `module_data_accessor-inl.h`). Decode reads the blob
    /// structurally into this model; encode re-emits it as a fresh
    /// literal-array item and writes the field value as the item's NEW layout
    /// offset (never the stale source offset).
    ModuleData(ModuleData),
    /// Tagged literal-array reference field (standalone `_ESScopeNamesRecord`,
    /// `scopeNames` on `--merge-abc` module records, or non-zero
    /// `typeSummaryOffset` fields): `index` names the decoded entry in
    /// [`File::literal_arrays`] used by [`crate::encode`], while
    /// `source_offset` optionally retains the wire offset for `pandasm`
    /// byte-identity with `ark_disasm`.
    LiteralArrayRef {
        /// Target index inside [`File::literal_arrays`].
        index: LiteralArrayIdx,
        /// Optional wire byte offset from the source `.abc` file.
        source_offset: Option<u32>,
    },
    /// `moduleRequestPhaseIdx` field (on `_ModuleRequestPhaseRecord`, or on
    /// the module's own record in merge-abc output): the u32 wire value is
    /// the source-file offset of an untagged module-request-phase blob
    /// (vendored `ModuleLazyImportFlagAccessor` layout). Decode reads the
    /// blob structurally; encode re-emits it and relocates the field value,
    /// exactly like [`FieldValue::ModuleData`].
    ModuleRequestPhase(ModuleRequestPhase),
    /// `jsonFileContent` field (`--merge-abc` JSON module record emitted by
    /// `es2panda` `Emitter::GenJsonContentRecord`, read at runtime by
    /// `JSPandaFile` via `GetStringData(EntityId(offset))`): the u32 wire value
    /// is the source-file offset of a `StringItem` holding the raw JSON text.
    /// Decode resolves the string (keeping `source_offset` for `pandasm`
    /// byte-identity with `ark_disasm`); encode re-emits a `ScalarValueItem`
    /// `Type::ID` over the `StringItem` so the offset relocates automatically.
    JsonFileContent {
        /// Original wire byte offset of the JSON `StringItem` in the source `.abc` file.
        source_offset: u32,
        /// Interned raw JSON text string handle.
        content: StringId,
    },
}

impl FieldValue {
    /// Construct an offsetless [`FieldValue::LiteralArrayRef`] pointing at `index`.
    #[inline]
    #[must_use]
    pub const fn literal_array_ref(index: LiteralArrayIdx) -> Self {
        Self::LiteralArrayRef {
            index,
            source_offset: None,
        }
    }
}

/// Decoded method body (dual-mode instructions + exception handlers).
#[derive(Clone, Debug)]
pub struct MethodBody {
    /// Number of virtual registers used by this method.
    pub num_vregs: u32,
    /// Number of arguments (including `this` for instance methods).
    pub num_args: u32,
    /// Dual-mode instruction payload (`Decoded(Vec<Bytecode>)` or lazy
    /// zero-copy `Span(MethodSpan)`).
    pub code: MethodCode,
    /// `(EntityKind, raw_operand_id)` → resolved [`EntityRef`]. Bytecodes
    /// retain their raw immediate/index operands while semantic consumers and
    /// [`crate::encode`] consult this compact sorted table directly.
    pub entities: MethodEntities,
    /// Ordered exception-handler ranges in instruction-index coordinates.
    pub try_blocks: Vec<TryBlock>,
    /// Total IC-slot consumption of this bytecode, as computed by the
    /// lower that produced it (N73).
    ///
    /// `None` for decoded bodies: a plain decode → encode round-trip
    /// keeps the source annotation verbatim. `Some(n)` tells [`crate::encode`]
    /// to sync the method's `SlotNumber` element to `n`.
    pub ic_size: Option<u32>,
}

impl MethodBody {
    /// Yield decoded **dynamic** [`Bytecode`] instructions directly when eager
    /// or transiently from a lazy [`MethodSpan`].
    ///
    /// Returns `&[]` when [`Self::code`] is [`MethodCode::Static`] (even when
    /// [`Self::insn_count`] > 0); use [`Self::static_bytecodes`] for static
    /// ArkTS 1.2 method bodies.
    #[must_use]
    pub fn bytecodes(&self) -> Cow<'_, [Bytecode]> {
        self.code.decode_cow()
    }

    /// Yield decoded **static** (`0.0.0.6` / `0.1.0.7`) [`StaticBytecode`]
    /// instructions when [`MethodCode::Static`], or return `&[]` for dynamic
    /// method bodies.
    #[must_use]
    pub fn static_bytecodes(&self) -> Cow<'_, [StaticBytecode]> {
        self.code.static_bytecodes()
    }

    /// Borrow the static entity table when [`MethodCode::Static`], or `None`
    /// for dynamic method bodies.
    #[inline]
    #[must_use]
    pub fn static_entities(&self) -> Option<&StaticMethodEntities> {
        self.code.static_entities()
    }

    /// Dialect-agnostic instruction count across both dynamic and static method
    /// bodies without materializing lazy spans.
    #[inline]
    #[must_use]
    pub fn insn_count(&self) -> usize {
        self.code.insn_count()
    }

    /// Original `.abc` wire instruction byte offsets and total code byte length
    /// recorded during eager container decoding ([`crate::decode`],
    /// [`crate::decode_arc`], or [`crate::decode_with_options`] with
    /// `lazy_code: false`).
    ///
    /// - For eager dynamic ([`MethodCode::Decoded`]) and static
    ///   ([`MethodCode::Static`] with [`StaticCodeStorage::Decoded`]) bodies,
    ///   returns `Some(WireCodeOffsets)` when the instruction slice still
    ///   matches the decoded wire stream, or `None` on hand-built / `.pa`-parsed
    ///   bodies or when the instruction vector has been mutated in place after
    ///   decoding.
    /// - For lazy [`MethodCode::Span`] and [`StaticCodeStorage::Span`] bodies,
    ///   returns `None`: callers decoding lazy spans obtain instructions and
    ///   wire byte offsets together in a single pass via
    ///   [`MethodSpan::decode_with_offsets`] + [`MethodSpan::len`] (or
    ///   [`StaticMethodSpan::decode_with_offsets`] + [`StaticMethodSpan::len`]).
    #[must_use]
    pub fn wire_offsets(&self) -> Option<WireCodeOffsets<'_>> {
        match &self.code {
            MethodCode::Decoded(bcs) => self
                .entities
                .wire_offsets
                .as_ref()
                .and_then(|w| w.as_wire_offsets_for(bcs)),
            MethodCode::Static(s) => match &s.storage {
                StaticCodeStorage::Decoded(bcs) => s
                    .entities
                    .wire_offsets
                    .as_ref()
                    .and_then(|w| w.as_wire_offsets_for(bcs)),
                StaticCodeStorage::Span(_) => None,
            },
            MethodCode::Span(_) => None,
        }
    }

    #[inline]
    pub(crate) fn recorded_wire_inst_offsets(&self) -> Option<&[u32]> {
        match &self.code {
            MethodCode::Decoded(_) => self
                .entities
                .wire_offsets
                .as_ref()
                .map(|w| w.inst_offsets.as_ref()),
            MethodCode::Static(s) => match &s.storage {
                StaticCodeStorage::Decoded(_) => s
                    .entities
                    .wire_offsets
                    .as_ref()
                    .map(|w| w.inst_offsets.as_ref()),
                StaticCodeStorage::Span(_) => None,
            },
            MethodCode::Span(_) => None,
        }
    }
}

/// Four kinds of annotations grouped by retention policy.
#[derive(Clone, Debug, Default)]
pub struct Annotations {
    /// Compile-time invisible annotations (`ANNOTATION`).
    pub compile_time: Vec<Annotation>,
    /// Runtime-visible annotations (`RUNTIME_ANNOTATION`).
    pub runtime: Vec<Annotation>,
    /// Compile-time type annotations (`TYPE_ANNOTATION`).
    pub compile_time_type: Vec<Annotation>,
    /// Runtime-visible type annotations (`RUNTIME_TYPE_ANNOTATION`).
    pub runtime_type: Vec<Annotation>,
}

/// A single decoded annotation.
pub struct Annotation {
    /// Interned descriptor of the annotation record/class (e.g. `"L_ESSlotNumberAnnotation;"`).
    pub class_descriptor: StringId,
    /// Ordered key/value annotation elements.
    pub elements: Vec<AnnotationElem>,
}

/// Per-method debug information.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MethodDebugInfo {
    /// Optional per-method source file path (`SET_FILE` or inherited from [`Class::source_file`]).
    pub source_file: Option<StringId>,
    /// Optional embedded source code text (`SET_SOURCE_CODE`).
    pub source_code: Option<StringId>,
    /// Instruction-index → 1-based line number table.
    pub line_table: Vec<LineEntry>,
    /// Instruction-index → 0-based column number table.
    pub column_table: Vec<ColumnEntry>,
    /// Local variable live-range scopes.
    pub local_vars: Vec<LocalVarInfo>,
    /// Parameter debug names and derived prototype signatures.
    pub params: Vec<ParamInfo>,
}

/// Decoded literal array.
#[derive(Clone, Debug, PartialEq)]
pub struct LiteralArray {
    /// Optional wire offset in the source `.abc` / `.pa` file (`None` on
    /// hand-built or lowered models).
    pub source_offset: Option<u32>,
    /// Ordered decoded literal values.
    pub values: Vec<LiteralValue>,
}

impl LiteralArray {
    /// Create a literal array without wire offset provenance (`source_offset: None`).
    #[inline]
    #[must_use]
    pub const fn new(values: Vec<LiteralValue>) -> Self {
        Self {
            source_offset: None,
            values,
        }
    }

    /// Create a literal array recording its wire `source_offset`.
    #[inline]
    #[must_use]
    pub const fn with_source_offset(source_offset: u32, values: Vec<LiteralValue>) -> Self {
        Self {
            source_offset: Some(source_offset),
            values,
        }
    }
}

// ---------------------------------------------------------------------------
// Convenience methods
// ---------------------------------------------------------------------------

impl File {
    /// Bytecode dialect implied by [`Self::file_type`] and [`Self::version`].
    #[inline]
    pub const fn dialect(&self) -> Option<crate::Dialect> {
        crate::Dialect::from_header(self.file_type, self.version)
    }

    /// Look up a class by descriptor string (convenience).
    pub fn class_by_str(&self, descriptor: &str) -> Option<&Class> {
        let sid = self.strings.get(descriptor)?;
        self.classes.get(&sid)
    }

    /// Flat iterator over `(class_descriptor, method)` across all classes
    /// (indexed by [`MethodIdx`]).
    pub fn all_methods(&self) -> impl Iterator<Item = (StringId, &Method)> {
        self.classes
            .iter()
            .flat_map(|(&desc, c)| c.methods.iter().map(move |m| (desc, m)))
    }

    /// Flat iterator over `(class_descriptor, field)` across all classes
    /// (indexed by [`FieldIdx`]).
    pub fn all_fields(&self) -> impl Iterator<Item = (StringId, &Field)> {
        self.classes
            .iter()
            .flat_map(|(&desc, c)| c.fields.iter().map(move |f| (desc, f)))
    }

    /// Dense [`MethodEntry`] table indexed by [`MethodIdx`].
    #[must_use]
    pub fn method_table(&self) -> Vec<MethodEntry<'_>> {
        self.classes
            .iter()
            .flat_map(|(&class_descriptor, class)| {
                class.methods.iter().map(move |method| MethodEntry {
                    class_descriptor,
                    class,
                    method,
                })
            })
            .collect()
    }

    /// Look up [`MethodEntry`] by [`MethodIdx`].
    #[must_use]
    pub fn method_by_idx(&self, idx: MethodIdx) -> Option<MethodEntry<'_>> {
        let mut rem = idx.index();
        for (&class_descriptor, class) in &self.classes {
            if rem < class.methods.len() {
                return Some(MethodEntry {
                    class_descriptor,
                    class,
                    method: &class.methods[rem],
                });
            }
            rem -= class.methods.len();
        }
        None
    }

    /// Dense [`FieldEntry`] table indexed by [`FieldIdx`].
    #[must_use]
    pub fn field_table(&self) -> Vec<FieldEntry<'_>> {
        self.classes
            .iter()
            .flat_map(|(&class_descriptor, class)| {
                class.fields.iter().map(move |field| FieldEntry {
                    class_descriptor,
                    class,
                    field,
                })
            })
            .collect()
    }

    /// Look up [`FieldEntry`] by [`FieldIdx`].
    #[must_use]
    pub fn field_by_idx(&self, idx: FieldIdx) -> Option<FieldEntry<'_>> {
        let mut rem = idx.index();
        for (&class_descriptor, class) in &self.classes {
            if rem < class.fields.len() {
                return Some(FieldEntry {
                    class_descriptor,
                    class,
                    field: &class.fields[rem],
                });
            }
            rem -= class.fields.len();
        }
        None
    }

    /// Find the first [`LiteralArray`] carrying `source_offset == Some(off)`.
    #[must_use]
    pub fn literal_array_by_offset(&self, off: u32) -> Option<(LiteralArrayIdx, &LiteralArray)> {
        self.literal_arrays.iter().enumerate().find_map(|(i, la)| {
            (la.source_offset == Some(off)).then_some((LiteralArrayIdx(i as u32), la))
        })
    }

    /// Decode module data from the literal array at the given index.
    ///
    /// Module data is stored as a special literal array in ABC files.
    /// Returns `Err` if the index is out of bounds or the data cannot be
    /// parsed as valid module data.
    pub fn decode_module(&self, index: usize) -> Result<ModuleData, crate::Error> {
        let la = self
            .literal_arrays
            .get(index)
            .ok_or_else(|| crate::Error::Malformed {
                field: "literal_array_index",
                context: format!("index {index} out of bounds"),
            })?;
        ModuleData::from_literal_values(&la.values)
    }

    /// Static `.abc` header `quickened_flag` (`+0x1c`, `0` when unset or dynamic).
    #[inline]
    #[must_use]
    pub fn static_quickened_flag(&self) -> u32 {
        self.strings
            .static_container_meta()
            .map_or(0, |m| m.quickened_flag)
    }

    /// Set the static `.abc` header `quickened_flag` (`+0x1c`).
    pub fn set_static_quickened_flag(&mut self, quickened_flag: u32) {
        self.strings.static_container_meta_mut().quickened_flag = quickened_flag;
    }

    /// Exported class descriptor [`StringId`]s recorded from a static `.abc`
    /// header `export_table`, or `None` when not explicitly populated.
    ///
    /// When `None`, static [`crate::encode`] auto-exports defined (`!is_external`)
    /// [`AccessFlags::PUBLIC`] classes whose descriptor equals `"LETSGLOBAL;"`
    /// or ends with `"/ETSGLOBAL;"`.
    #[inline]
    #[must_use]
    pub fn static_exported_classes(&self) -> Option<&[StringId]> {
        self.strings
            .static_container_meta()
            .and_then(|m| m.exported_classes.as_deref())
    }

    /// Override the static `.abc` header `export_table` class descriptors
    /// (`Some(vec)` for an explicit export list, `None` for `ETSGLOBAL`
    /// auto-discovery on [`crate::encode`]).
    pub fn set_static_exported_classes(&mut self, exported: Option<Vec<StringId>>) {
        self.strings.static_container_meta_mut().exported_classes = exported;
    }

    /// Raw unpadded `0.1.0.7` export metadata blob (`has_metadata == 1`), if
    /// present on this static `.abc` file.
    #[inline]
    #[must_use]
    pub fn static_export_metadata(&self) -> Option<&[u8]> {
        self.strings
            .static_container_meta()
            .and_then(|m| m.export_metadata.as_deref())
    }

    /// Set or clear the raw unpadded `0.1.0.7` export metadata blob
    /// (`has_metadata == 1`).
    pub fn set_static_export_metadata(&mut self, metadata: Option<Vec<u8>>) {
        self.strings.static_container_meta_mut().export_metadata = metadata;
    }

    /// Sorted slice of external class descriptor [`StringId`]s recorded as
    /// `RegionHeader`-only (omitted from top-level `header.class_idx`), or
    /// `&[]` when none is present.
    #[inline]
    #[must_use]
    pub fn static_region_only_classes(&self) -> &[StringId] {
        self.strings
            .static_container_meta()
            .map_or(&[], |m| m.region_only_classes.as_slice())
    }

    /// Whether `class_descriptor` was recorded as a `RegionHeader`-only
    /// external class (omitted from top-level `header.class_idx`).
    #[inline]
    #[must_use]
    pub fn is_static_region_only_class(&self, class_descriptor: StringId) -> bool {
        self.static_region_only_classes()
            .binary_search(&class_descriptor)
            .is_ok()
    }

    /// Set the external class descriptors that should be emitted only in
    /// `RegionHeader::class_idx` (and omitted from top-level `header.class_idx`).
    ///
    /// Also snapshots all external classes currently present in [`Self::classes`]
    /// (together with `classes`) into [`Self::static_known_external_classes`];
    /// use [`Self::set_static_known_external_classes`] to override or clear
    /// that snapshot independently.
    pub fn set_static_region_only_classes(&mut self, mut classes: Vec<StringId>) {
        classes.sort_unstable();
        classes.dedup();
        let mut known: Vec<StringId> = self
            .classes
            .iter()
            .filter_map(|(&sid, cls)| cls.is_external.then_some(sid))
            .collect();
        known.extend(classes.iter().copied());
        known.sort_unstable();
        known.dedup();
        let meta = self.strings.static_container_meta_mut();
        meta.region_only_classes = classes;
        meta.known_external_classes = Some(known);
    }

    /// Explicit sorted slice of external class descriptor [`StringId`]s whose
    /// `header.class_idx` vs. `RegionHeader`-only visibility is known on this
    /// static `.abc` file, or `None` when not explicitly populated.
    ///
    /// During static [`crate::encode`], external classes present in this slice
    /// and absent from [`Self::static_region_only_classes`] are emitted in
    /// top-level `header.class_idx`, whereas external classes absent from both
    /// slices fall back to descriptor-prefix heuristics (`[` / `{` / `L{`
    /// default to `RegionHeader`-only).
    #[inline]
    #[must_use]
    pub fn static_known_external_classes(&self) -> Option<&[StringId]> {
        self.strings
            .static_container_meta()
            .and_then(|m| m.known_external_classes.as_deref())
    }

    /// Set or clear the explicit sorted list of external class descriptor
    /// [`StringId`]s whose `header.class_idx` vs. `RegionHeader`-only
    /// visibility is known on this static `.abc` file.
    ///
    /// Passing `Some(list)` sorts and deduplicates `list` before storing it.
    /// Passing `None` clears the explicit known-external-class list if static
    /// container metadata is already present, without allocating metadata when
    /// none exists yet.
    pub fn set_static_known_external_classes(&mut self, classes: Option<Vec<StringId>>) {
        match classes {
            Some(mut list) => {
                list.sort_unstable();
                list.dedup();
                self.strings
                    .static_container_meta_mut()
                    .known_external_classes = Some(list);
            }
            None => {
                if let Some(meta) = self.strings.static_container_meta_mut_if_present() {
                    meta.known_external_classes = None;
                }
            }
        }
    }

    pub(crate) fn is_known_static_external_class(&self, class_descriptor: StringId) -> bool {
        self.static_known_external_classes()
            .is_some_and(|known| known.binary_search(&class_descriptor).is_ok())
    }
}

impl HasAccessFlags for Method {
    fn access_flags(&self) -> AccessFlags {
        self.access_flags
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::static_builder::{StaticAbcBuilder, StaticType};
    use crate::{decode, encode};

    fn mk_external_class(descriptor: StringId) -> Class {
        Class {
            descriptor,
            name: descriptor,
            access_flags: AccessFlags::empty(),
            source_lang: SourceLang::ArkTs,
            source_file: None,
            is_external: true,
            super_class: None,
            interfaces: Vec::new(),
            methods: Vec::new(),
            fields: Vec::new(),
            annotations: Annotations::default(),
        }
    }

    #[test]
    fn static_external_class_metadata_accessors_and_override() {
        let mut fresh = File {
            version: Version::new(0, 1, 0, 7),
            checksum: 0,
            size: 0,
            file_type: FileType::Static,
            strings: StringPool::new(),
            classes: BTreeMap::new(),
            literal_arrays: Vec::new(),
            literal_array_header_offsets: Vec::new(),
        };

        // Fresh file carries no allocated static metadata.
        assert!(fresh.strings.static_container_meta().is_none());
        assert_eq!(fresh.static_region_only_classes(), &[]);
        assert_eq!(fresh.static_known_external_classes(), None);

        // Clearing `known_external_classes` on a fresh file must not allocate metadata.
        fresh.set_static_known_external_classes(None);
        assert!(fresh.strings.static_container_meta().is_none());
        assert_eq!(fresh.static_region_only_classes(), &[]);
        assert_eq!(fresh.static_known_external_classes(), None);

        // Build and decode a static `.abc` with one header-visible and one region-only
        // external class, then insert an additional `[I` external class into `file.classes`.
        let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
        let c_ets = b.add_class("Lapp/ETSGLOBAL;", AccessFlags::PUBLIC);
        let c_hdr = b.add_external_class("Lext/HeaderVisible;");
        let c_reg_a = b.add_region_only_external_class("Lext/RegionA;");
        let c_reg_b = b.add_region_only_external_class("Lext/RegionB;");
        let proto = b.add_proto(
            StaticType::Void,
            &[
                StaticType::Reference(c_hdr),
                StaticType::Reference(c_reg_a),
                StaticType::Reference(c_reg_b),
            ],
        );
        let m = b.add_method(
            c_ets,
            "run",
            proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        b.method_set_body(m, 0, 3, &[StaticBytecode::ReturnVoid])
            .expect("set body");

        let mut file = decode(&b.finalize().expect("finalize")).expect("decode");
        let hdr_sid = file.strings.get("Lext/HeaderVisible;").expect("hdr");
        let reg_a_sid = file.strings.get("Lext/RegionA;").expect("reg_a");
        let reg_b_sid = file.strings.get("Lext/RegionB;").expect("reg_b");

        let mut orig_region = vec![reg_a_sid, reg_b_sid];
        orig_region.sort_unstable();
        let mut orig_known = vec![hdr_sid, reg_a_sid, reg_b_sid];
        orig_known.sort_unstable();

        assert_eq!(file.static_region_only_classes(), orig_region.as_slice());
        assert_eq!(
            file.static_known_external_classes(),
            Some(orig_known.as_slice())
        );

        // Insert a new external array class `[I` and call `set_static_region_only_classes`,
        // which snapshots all current `is_external` classes (including `[I`) as known.
        let arr_sid = file.strings.get_or_intern("[I");
        file.classes.insert(arr_sid, mk_external_class(arr_sid));
        let app_sid = file.strings.get("Lapp/ETSGLOBAL;").expect("app");
        let run_method = &mut file.classes.get_mut(&app_sid).expect("app cls").methods[0];
        run_method.arg_types.push(Type::Reference(arr_sid));
        run_method.body.as_mut().expect("body").num_args = 4;

        file.set_static_region_only_classes(vec![reg_b_sid, reg_a_sid, reg_b_sid]);
        assert_eq!(file.static_region_only_classes(), orig_region.as_slice());
        let mut expanded_known = vec![hdr_sid, reg_a_sid, reg_b_sid, arr_sid];
        expanded_known.sort_unstable();
        assert_eq!(
            file.static_known_external_classes(),
            Some(expanded_known.as_slice())
        );

        // Override `known_external_classes` independently (with unsorted/duplicate input)
        // so `[I` is treated as newly added rather than header-visible on encode.
        file.set_static_known_external_classes(Some(vec![reg_b_sid, hdr_sid, reg_a_sid, hdr_sid]));
        assert_eq!(file.static_region_only_classes(), orig_region.as_slice());
        assert_eq!(
            file.static_known_external_classes(),
            Some(orig_known.as_slice())
        );
        assert!(file.is_known_static_external_class(hdr_sid));
        assert!(!file.is_known_static_external_class(arr_sid));

        let roundtrip = decode(&encode(&file).expect("encode")).expect("decode roundtrip");
        assert!(!roundtrip.is_static_region_only_class(
            roundtrip.strings.get("Lext/HeaderVisible;").expect("hdr")
        ));
        assert!(
            roundtrip
                .is_static_region_only_class(roundtrip.strings.get("Lext/RegionA;").expect("regA"))
        );
        assert!(roundtrip.is_static_region_only_class(roundtrip.strings.get("[I").expect("arr")));

        // Clearing `known_external_classes` when metadata is present retains `region_only_classes`.
        file.set_static_known_external_classes(None);
        assert!(file.strings.static_container_meta().is_some());
        assert_eq!(file.static_known_external_classes(), None);
        assert_eq!(file.static_region_only_classes(), orig_region.as_slice());
    }

    #[test]
    fn eager_dynamic_wire_offsets_preserve_non_canonical_jmp32_and_entities() {
        use crate::builder::{Builder, CodeEntity};
        use crate::isa::{EntityId, Imm, Label};
        use crate::{adler32_abc, decode_lazy};

        let mut b = Builder::new();
        let cls = b.add_global_class();
        let proto = b.create_proto(Type::Tagged, &[]);

        // Method 1: raw 5-byte `jmp.32 +5` (`0x98, 0x05, 0x00, 0x00, 0x00`) -> `returnundefined` (`0x65`).
        let m_jmp = b.class_add_method(
            cls,
            "raw_jmp32",
            proto,
            AccessFlags::PUBLIC,
            &[0x98, 0x05, 0x00, 0x00, 0x00, 0x65],
            1,
            0,
        );
        b.method_set_source_lang(m_jmp, SourceLang::EcmaScript);

        // Method 2: raw 5-byte `jmp.32 +5` followed by a string operand and two literal-array
        // operands (`slice.len() > 1` in `decode` Pass 4) to ensure both `replace_entries_from_iter`
        // and `extend_entries` preserve `wire_offsets`.
        let s_hi = b.add_string("hello-wire");
        let la0 = b.add_literal_array("la0");
        b.literal_array_add_integer(la0, 10);
        let la1 = b.add_literal_array("la1");
        b.literal_array_add_integer(la1, 20);

        let tail = crate::isa::encode(&[
            Bytecode::LdaStr(EntityId(0)),
            Bytecode::Createarraywithbuffer(Imm(0), EntityId(0)),
            Bytecode::Createarraywithbuffer(Imm(1), EntityId(0)),
            Bytecode::Returnundefined,
        ])
        .expect("encode tail");
        let mut raw_multi = vec![0x98, 0x05, 0x00, 0x00, 0x00];
        raw_multi.extend_from_slice(&tail.code);
        let m_multi = b.class_add_method(
            cls,
            "raw_jmp32_with_multi_entities",
            proto,
            AccessFlags::PUBLIC,
            &raw_multi,
            2,
            0,
        );
        b.method_set_source_lang(m_multi, SourceLang::EcmaScript);
        b.relocate_code_id(
            m_multi,
            5 + tail.inst_offsets[0],
            0,
            CodeEntity::String(s_hi),
        )
        .expect("reloc str");
        b.relocate_code_id(
            m_multi,
            5 + tail.inst_offsets[1],
            0,
            CodeEntity::LiteralArray(la0),
        )
        .expect("reloc la0");
        b.relocate_code_id(
            m_multi,
            5 + tail.inst_offsets[2],
            0,
            CodeEntity::LiteralArray(la1),
        )
        .expect("reloc la1");

        let abc = b.finalize().expect("finalize");
        assert_eq!(
            u32::from_le_bytes(abc[8..12].try_into().expect("crc")),
            adler32_abc(&abc[12..])
        );

        let eager = decode(&abc).expect("eager decode");
        let lazy = decode_lazy(Arc::from(abc.as_slice())).expect("lazy decode");

        for ((_, m_e), (_, m_l)) in eager.all_methods().zip(lazy.all_methods()) {
            let name = eager.strings.resolve(m_e.name).expect("name");
            let body_e = m_e.body.as_ref().expect("eager body");
            let body_l = m_l.body.as_ref().expect("lazy body");
            assert_eq!(body_l.wire_offsets(), None);

            let MethodCode::Span(span) = &body_l.code else {
                panic!("expected MethodCode::Span on lazy decode");
            };
            let span_pairs = span.decode_with_offsets();
            let expected_offsets: Vec<u32> = span_pairs.iter().map(|&(_, off)| off).collect();
            let expected_bcs: Vec<Bytecode> = span_pairs.into_iter().map(|(bc, _)| bc).collect();
            assert_eq!(body_e.bytecodes().as_ref(), expected_bcs.as_slice());

            let wire = body_e.wire_offsets().expect("eager wire_offsets");
            assert_eq!(wire.inst_offsets, expected_offsets.as_slice());
            assert_eq!(wire.code_byte_len, span.len);

            if name == "raw_jmp32" {
                assert_eq!(
                    wire,
                    WireCodeOffsets {
                        inst_offsets: &[0, 5],
                        code_byte_len: 6,
                    }
                );
                assert_eq!(
                    body_e.bytecodes().as_ref(),
                    &[Bytecode::Jmp(Label(1)), Bytecode::Returnundefined]
                );
                // Entity-table equality must ignore the private `wire_offsets` sidecar.
                assert_eq!(body_e.entities, MethodEntities::new());
            } else {
                assert_eq!(wire.inst_offsets[0], 0);
                assert_eq!(wire.inst_offsets[1], 5);
                assert_eq!(body_e.entities.len(), 3);
            }
        }
    }

    #[test]
    fn eager_legacy_0_0_0_2_wire_offsets_preserve_two_byte_ecma_widths() {
        use crate::builder::Builder;
        use crate::{adler32_abc, decode_lazy};

        let mut b = Builder::new();
        let cls = b.add_global_class();
        let proto = b.create_proto(Type::Tagged, &[]);
        // Legacy `0.0.0.2`: `ecma.ldtrue` (`0xFF, 0x07`, 2B) + `ecma.returnundefined` (`0xFF, 0x11`, 2B).
        let m = b.class_add_method(
            cls,
            "legacy_bool_ret",
            proto,
            AccessFlags::PUBLIC,
            &[0xFF, 0x07, 0xFF, 0x11],
            1,
            0,
        );
        b.method_set_source_lang(m, SourceLang::EcmaScript);
        let mut abc = b.finalize().expect("finalize");
        abc[12..16].copy_from_slice(&[0, 0, 0, 2]);
        let crc = adler32_abc(&abc[12..]);
        abc[8..12].copy_from_slice(&crc.to_le_bytes());

        let eager = decode(&abc).expect("eager legacy decode");
        let lazy = decode_lazy(Arc::from(abc.as_slice())).expect("lazy legacy decode");

        let body_e = eager
            .all_methods()
            .next()
            .expect("method")
            .1
            .body
            .as_ref()
            .expect("eager body");
        let body_l = lazy
            .all_methods()
            .next()
            .expect("method")
            .1
            .body
            .as_ref()
            .expect("lazy body");
        assert_eq!(body_l.wire_offsets(), None);

        let MethodCode::Span(span) = &body_l.code else {
            panic!("expected legacy MethodCode::Span");
        };
        assert!(span.legacy);
        assert_eq!(
            span.decode_with_offsets(),
            vec![(Bytecode::Ldtrue, 0), (Bytecode::Returnundefined, 2)]
        );
        assert_eq!(span.len, 4);
        assert_eq!(
            body_e.wire_offsets(),
            Some(WireCodeOffsets {
                inst_offsets: &[0, 2],
                code_byte_len: 4,
            })
        );
    }

    #[test]
    fn eager_static_0_1_0_7_wire_offsets_preserve_non_canonical_jmp32() {
        use crate::decode_lazy;
        use crate::isa::{Label, STATIC_JMP_IMM32_OPCODE};

        let mut b = StaticAbcBuilder::with_version(Version::new(0, 1, 0, 7));
        let cls = b.add_class("Lapp/ETSGLOBAL;", AccessFlags::PUBLIC);
        let proto = b.add_proto(StaticType::Void, &[]);
        let m = b.add_method(
            cls,
            "rawStaticJmp32",
            proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        // Raw 5-byte static `jmp.32 +5` (`0x24, 0x05, 0, 0, 0`) + 1-byte `return.void` (`0x92`).
        b.method_set_raw_body(
            m,
            0,
            0,
            vec![STATIC_JMP_IMM32_OPCODE, 0x05, 0x00, 0x00, 0x00, 0x92],
        );

        let abc = b.finalize().expect("finalize static");
        let eager = decode(&abc).expect("eager static decode");
        let lazy = decode_lazy(Arc::from(abc.as_slice())).expect("lazy static decode");

        let mut body_e = eager
            .all_methods()
            .next()
            .expect("method")
            .1
            .body
            .clone()
            .expect("eager body");
        let body_l = lazy
            .all_methods()
            .next()
            .expect("method")
            .1
            .body
            .as_ref()
            .expect("lazy body");
        assert_eq!(body_l.wire_offsets(), None);

        let MethodCode::Static(static_lazy) = &body_l.code else {
            panic!("expected static lazy body");
        };
        let StaticCodeStorage::Span(span) = &static_lazy.storage else {
            panic!("expected StaticCodeStorage::Span");
        };
        assert_eq!(
            span.decode_with_offsets(),
            vec![
                (StaticBytecode::Jmp(Label(1)), 0),
                (StaticBytecode::ReturnVoid, 5)
            ]
        );
        assert_eq!(span.len, 6);

        assert_eq!(
            body_e.wire_offsets(),
            Some(WireCodeOffsets {
                inst_offsets: &[0, 5],
                code_byte_len: 6,
            })
        );
        assert_eq!(body_e.static_entities(), Some(&StaticMethodEntities::new()));

        // Mutating the static decoded instruction vector in-place invalidates `wire_offsets()`.
        let MethodCode::Static(static_eager) = &mut body_e.code else {
            panic!("expected static eager body");
        };
        let StaticCodeStorage::Decoded(bcs) = &mut static_eager.storage else {
            panic!("expected StaticCodeStorage::Decoded");
        };
        bcs[0] = StaticBytecode::Nop;
        assert_eq!(body_e.wire_offsets(), None);
    }

    #[test]
    fn hand_built_and_in_place_mutated_method_bodies_return_no_wire_offsets() {
        use crate::builder::Builder;

        let hand_built = MethodBody {
            num_vregs: 1,
            num_args: 0,
            code: MethodCode::Decoded(vec![Bytecode::Ldtrue, Bytecode::Returnundefined]),
            entities: MethodEntities::new(),
            try_blocks: Vec::new(),
            ic_size: None,
        };
        assert_eq!(hand_built.wire_offsets(), None);

        let hand_built_static = MethodBody {
            num_vregs: 0,
            num_args: 0,
            code: MethodCode::Static(StaticMethodCode {
                storage: StaticCodeStorage::Decoded(vec![StaticBytecode::ReturnVoid]),
                entities: StaticMethodEntities::new(),
            }),
            entities: MethodEntities::new(),
            try_blocks: Vec::new(),
            ic_size: None,
        };
        assert_eq!(hand_built_static.wire_offsets(), None);

        let mut b = Builder::new();
        let cls = b.add_global_class();
        let proto = b.create_proto(Type::Tagged, &[]);
        let m = b.class_add_method(
            cls,
            "mut_target",
            proto,
            AccessFlags::PUBLIC,
            &[0x98, 0x05, 0x00, 0x00, 0x00, 0x65],
            1,
            0,
        );
        b.method_set_source_lang(m, SourceLang::EcmaScript);
        let abc = b.finalize().expect("finalize");

        let mut decoded = decode(&abc).expect("decode");
        let cls_entry = decoded.classes.values_mut().next().expect("class");
        let body = cls_entry.methods[0].body.as_mut().expect("body");
        assert_eq!(
            body.wire_offsets(),
            Some(WireCodeOffsets {
                inst_offsets: &[0, 5],
                code_byte_len: 6,
            })
        );

        // Same-length in-place replacement changes `code_fp` and invalidates `wire_offsets()` to `None`.
        let MethodCode::Decoded(bcs) = &mut body.code else {
            panic!("expected MethodCode::Decoded");
        };
        bcs[0] = Bytecode::Ldtrue;
        assert_eq!(body.wire_offsets(), None);

        // Length change also returns `None`.
        let MethodCode::Decoded(bcs) = &mut body.code else {
            panic!("expected MethodCode::Decoded");
        };
        bcs.push(Bytecode::Returnundefined);
        assert_eq!(body.wire_offsets(), None);
    }
}
