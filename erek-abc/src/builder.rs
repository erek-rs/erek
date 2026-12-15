//! Programmatic dynamic `.abc` [`Builder`] and dialect-dispatched semantic
//! [`File`](crate::File) → `.abc` binary re-encoder ([`encode`],
//! [`encode_with_options`]).
//!
//! # Pure-Rust `ItemContainer` Layout & Multi-`IndexHeader` Splitting
//!
//! [`Builder`] is an owned, lock-free `Send + Sync` value type implementing
//! upstream `libpandafile::ItemContainer` layout and serialization across
//! dynamic `.abc` format versions `9.0.0.0`–`24.0.0.0` (selected via
//! [`Builder::set_api`] or [`Builder::set_file_version`]):
//!
//! - **Canonical Sorting & Three-Band Item Sectioning**: sorts
//!   `header.class_idx` by raw MUTF-8 `CompareMUtf8ToMUtf8` so runtime
//!   `File::GetClassId` binary search succeeds, orders inline `ClassItem`
//!   methods by `MethodCompByName` (`(utf16_len, mutf8_bytes)`), inherits
//!   class-level `MethodTag::SOURCE_LANG` where omitted, and emits foreign,
//!   indexed, and line-number-program/value bands in upstream section order.
//! - **Header `literalarray_idx` Version Gating**: emits the header
//!   `literalarray_idx` table on versions `<= 12.0.6.0`
//!   (`LAST_CONTAINS_LITERAL_IN_HEADER_VERSION`, preserving model literal-array
//!   positions `0..file.literal_arrays.len()` ahead of annotation/module arrays)
//!   and omits it on `13.0.1.0+` / `24.0.0.0`.
//! - **`MAX_INDEX_16 = 65,534` Multi-`IndexHeader` Splitting**: partitions
//!   classes and methods across multiple 40-byte `IndexHeader` regions whenever
//!   any region-indexed `16`-bit subtable (`class_idx`,
//!   `method_string_literal`, `field_idx`, `proto_idx`) would exceed `65,534`
//!   entries (`SetHeaderIndex`), patching per-method bytecode operands via
//!   [`Builder::relocate_code_id`] and [`crate::isa::relocate_entity_id`].
//! - **Deduplication, Multi-Row DWARF/LNP & Checksum Backfill**:
//!   [`Builder::deduplicate`] folds identical `CodeItem`, `DebugInfoItem`,
//!   `LineNumberProgramItem`, and `AnnotationItem` instances; [`encode`]
//!   interleaves `line_table` ([`Builder::lnp_emit_special_opcode`]),
//!   `column_table`, and `local_vars` in ascending PC order to preserve 100% of
//!   debug rows, synchronizes `_ESSlotNumberAnnotation` whenever
//!   [`crate::MethodBody::ic_size`] is `Some(n)`, and backfills the header
//!   Adler-32 checksum ([`crate::adler32_abc`]).
//!
//! # Dialect-Dispatched Re-Encoding ([`encode`], [`encode_with_options`])
//!
//! [`encode`] and [`encode_with_options`] inspect [`crate::File::dialect`]:
//! - [`crate::Dialect::DynamicModern`] (`9.0.0.0`–`24.0.0.0`) serializes via
//!   [`Builder`], pre-allocating [`LiteralArrayHandle`]s for nested/cyclic
//!   literal-array graphs, indexing [`crate::StringId`] handles in a dense
//!   `Vec<Option<StringHandle>>`, and relocating all five structural
//!   `Type::U32` `es2abc` field blobs (`ModuleData`, `ModuleRequestPhase`,
//!   `scopeNames`, `typeSummaryOffset`, `jsonFileContent`).
//! - [`crate::Dialect::Static`] (`0.0.0.6`–`0.1.0.7`) routes to the static
//!   ArkTS 1.2 container writer backed by [`crate::StaticAbcBuilder`],
//!   preserving `quickened_flag`, `export_table`, `0.1.0.7` `export_metadata`,
//!   and `RegionHeader`-only external class visibility.
//! - [`crate::Dialect::DynamicLegacy`] (`0.0.0.2`) and static `0.0.0.5` return
//!   [`crate::Error::UnsupportedOutputVersion`].

pub use crate::encode::{
    AnnotationElemDef, AnnotationElemDefEx, AnnotationElemValue, AnnotationHandle, Builder,
    CatchBlockDef, ClassHandle, CodeEntity, CodeHandle, DebugInfoHandle, EncodeOptions,
    FieldHandle, LiteralArrayHandle, LnpHandle, MethodHandle, MethodHandleItemHandle,
    ModuleRecordDef, ParamHandle, ProtoHandle, StringHandle, encode, encode_with_options,
};
