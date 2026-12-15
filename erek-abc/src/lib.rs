//! Pure Safe Rust ArkCompiler (`.abc`) bytecode ISA, container reader/writer,
//! and `pandasm` `.pa` assembler/disassembler.
//!
//! `erek-abc` reads, writes, inspects, disassembles, and assembles `.abc`
//! (ArkCompiler Bytecode) containers and instruction streams used by
//! OpenHarmony / HarmonyOS across both **dynamic** (ECMAScript / JavaScript /
//! TypeScript / ArkTS 1.0–1.1) and **static** (ArkTS 1.2 / `static_core`)
//! toolchains, with zero internal workspace dependencies and zero C/C++ FFI.
//!
//! # Quick Start
//!
//! ```no_run
//! use erek_abc::{File, decode, encode};
//!
//! // Decode a dynamic or static .abc container
//! let data: Vec<u8> = std::fs::read("input.abc").unwrap();
//! let file: File = decode(&data).unwrap();
//!
//! for (desc_id, class) in &file.classes {
//!     let desc = file.strings.resolve(*desc_id).unwrap();
//!     println!("{desc}: {} methods", class.methods.len());
//! }
//!
//! // Re-encode with full entity and field-blob relocation
//! let output = encode(&file).unwrap();
//! std::fs::write("output.abc", &output).unwrap();
//! ```
//!
//! # Domain Submodules
//!
//! - [`isa`] — dynamic (`9.0.0.0`–`24.0.0.0` + legacy `0.0.0.2`) and static
//!   ArkTS 1.2 (`0.0.0.6`–`0.1.0.7`) instruction decoders, Fenwick-tree
//!   branch-relaxing encoders returning [`isa::EncodedCode`], zero-allocation
//!   in-place entity operand patchers, and [`Version`] / HarmonyOS API tables.
//! - [`model`] — offset-decoupled owned container representation ([`File`],
//!   [`Class`], [`Method`], [`Field`], [`MethodEntry`], [`FieldEntry`],
//!   [`EntityRef`], [`StaticEntityRef`], [`Dialect`], [`model::Annotations`],
//!   [`model::ModuleData`], [`model::MethodDebugInfo`]).
//! - [`builder`] — programmatic `Send + Sync` dynamic `.abc` [`Builder`]
//!   (`ItemContainer` parity across `9.0.0.0`–`24.0.0.0`) and dialect-dispatched
//!   semantic [`encode`] / [`encode_with_options`].
//! - [`static_builder`] — programmatic static ArkTS 1.2 `.abc`
//!   [`StaticAbcBuilder`] (`0.0.0.5` `64B` and `0.0.0.6` / `0.1.0.7` `72B`).
//! - [`pandasm`] — `ark_disasm`-byte-identical `.pa` text disassembler
//!   ([`pandasm::emit_file`], [`pandasm::emit_file_to_writer`]) and `O(N)`
//!   `.pa` text assembler ([`pandasm::parse_file`],
//!   [`pandasm::parse_file_with_version`]) for both dynamic and `.language eTS`
//!   static files.
//! - [`string_pool`] — flat-arena lossless MUTF-8 [`StringPool`] with sorted
//!   cold lone-surrogate wire storage and droppable SipHash lookup tables.
//!
//! # Dual-Track Upstream Architecture & Pure-Rust Codegen Boundary
//!
//! OpenHarmony's `arkcompiler_runtime_core` houses two distinct VM and ISA
//! stacks sharing the Panda `.abc` container lineage:
//!
//! | Dimension | Dynamic Track (ArkTS 1.0/1.1, JS/TS) | Static Track (ArkTS 1.2 / eTS) |
//! | :--- | :--- | :--- |
//! | **Upstream Source Tree** | Root `isa/`, `libpandafile/` + `arkcompiler_ets_runtime` (`es2abc`) | `static_core/isa/`, `static_core/plugins/ets/`, `static_core/libarkfile/` (`ets2panda`) |
//! | **`.abc` Header Versions** | `0.0.0.2` (legacy `60B`), `0.0.0.3` (quickfix `60B`), `9.0.0.0`–`24.0.0.0` (`60B`) | `0.0.0.5` (`64B`, HarmonyOS 6.0), `0.0.0.6` (`72B`, HarmonyOS 6.1), `0.1.0.7` (`72B`, HarmonyOS 7.0) |
//! | **HAP Packaging Path** | `ets/modules.abc` | `ets/modules_static.abc` (`module.json`: `"arkTSMode": "static"`, `"staticDepModuleInfos"`) |
//! | **Frame Calling Convention** | `[func][new.target][this]` + explicit args (`H = 3` hidden prefix params) | `H = 0` for `static` methods; `H = 1` (`params[0] = this`) for instance methods & constructors |
//! | **Vendor Specs (`vendor/`)** | `vendor/arkcompiler_runtime_core/` (`[files]` in `vendor/UPSTREAM.toml`) | `vendor/static_core/` (9 read-only files: 5 YAML specifications, 3 Ruby generator scripts, and `LICENSE` in `vendor/UPSTREAM.toml`; **never** vendoring or compiling `static_core/libarkfile` C++ sources) |
//! | **Generated Rust ISA** | [`isa::Bytecode`] (`isa::insn`) | [`isa::StaticBytecode`] (`isa::static_insn`) |
//!
//! `vendor/UPSTREAM.toml` SHA-256-pins both the dynamic specifications and the
//! 9 read-only `vendor/static_core/` files (5 YAML specifications, 3 Ruby
//! generator scripts, and `LICENSE`; **never** vendoring or compiling
//! `static_core/libarkfile` C++ sources).
//! Pre-generated pure-Rust ISA, legacy-translation, and version tables are
//! checked into `src/isa/generated/` and verified byte-for-byte in CI via
//! `python3 scripts/vendor-gen.py verify` (requiring zero Ruby, `bindgen`, or
//! C++ toolchains during `cargo build`).
//!
//! Differential C++17 `libpandafile`, `ItemContainer`, and `BytecodeEmitter`
//! verification lives strictly in the excluded `oracles/abc-cpp/` workspace
//! behind a narrow C99 FFI firewall that catches C++ exceptions
//! (`SUPPORT_KNOWN_EXCEPTION`), silences library `stdout`/`stderr`,
//! bounds-checks header offsets and counts in 64-bit arithmetic before
//! allocation (`validate_abc_header`), and locks `110` compile-time C++17
//! `static_assert` enum invariants.
//!
//! # Container Wire Format & Header Evolution (`60B` vs `64B` vs `72B`)
//!
//! Every `.abc` container begins with `magic = *b"PANDA\0\0\0"` (`+0x00..+0x08`),
//! an Adler-32 `checksum: u32` (`+0x08`, computed via [`adler32_abc`] with seed
//! `1` and modulo `65,521` over `data[12..file_size]`), `version: [u8; 4]`
//! (`+0x0c`), `file_size: u32` (`+0x10`), `foreign_off: u32` (`+0x14`), and
//! `foreign_size: u32` (`+0x18`):
//!
//! - **Dynamic `60`-byte header (`0.0.0.2`, `0.0.0.3`, `9.0.0.0`–`24.0.0.0`)**:
//!   places `(num_classes, class_idx_off)` at `+0x1c..+0x24`,
//!   `(num_lnps, lnp_idx_off)` at `+0x24..+0x2c`,
//!   `(num_literalarrays, literalarray_idx_off)` at `+0x2c..+0x34` (populated
//!   through `12.0.6.0`; empty / `u32::MAX` sentinel in `13.0.1.0+` and
//!   `24.0.0.0`), and `(num_indexes, index_section_off)` at `+0x34..+0x3c`.
//! - **Static `64`-byte & `72`-byte headers (`0.0.0.5` → `0.0.0.6` → `0.1.0.7`)**:
//!   `static_core` inserts `quickened_flag: u32` at `+0x1c` (`0.0.0.5`+) and an
//!   export/metadata table pair `(num_export_table, export_table_off)` at
//!   `+0x28..+0x30` (`0.0.0.6`+):
//!
//! | Offset | `0.0.0.5` (`64B`) | `0.0.0.6` (`72B`) | `0.1.0.7` (`72B`, `>= 0.0.0.7`) |
//! | :--- | :--- | :--- | :--- |
//! | `+0x00..+0x1c` | `magic[8]`, `checksum`, `version[4]`, `file_size`, `foreign_off`, `foreign_size` | Same | Same |
//! | `+0x1c` | `quickened_flag: u32` | `quickened_flag: u32` | `quickened_flag: u32` |
//! | `+0x20..+0x28` | `num_classes`, `class_idx_off` | `num_classes`, `class_idx_off` | `num_classes`, `class_idx_off` |
//! | `+0x28..+0x30` | *(absent — `num_lnps` starts at `+0x28`)* | `num_export_table` (**entry count**, `N × 4B` `*/ETSGLOBAL;` class offsets), `export_table_off` | `num_export_table` (**byte size**: `[0..4]` = `has_metadata` `0`/`1`; if `0`, `[4..size]` = `u32` export class offsets; if `1`, `[4..8]` = `meta_len`, `[8..size-meta_len]` = `u32` export class offsets with `(size - 8 - meta_len) % 4 == 0`, `[size-meta_len..size]` = 1-byte-aligned metadata blob), `export_table_off` |
//! | `tail` (`24B`) | `num_lnps`, `lnp_idx_off`, `num_literalarrays`, `literalarray_idx_off`, `num_indexes`, `index_section_off` | Same at `+0x30..+0x48` | Same at `+0x30..+0x48` (`literalarray_idx_off`, `index_section_off`, and `lnp_idx_off` follow `export_table_off + num_export_table` without 4-byte padding when `meta_len % 4 != 0`) |
//!
//! # Format Version Compatibility & Disambiguation
//!
//! [`Dialect`] classifies `(FileType, Version)` explicitly across [`File::dialect`]
//! and [`FileSummary::dialect`] so static and dynamic containers never cross-contaminate:
//!
//! 1. **Modern Dynamic (`9.0.0.0`–`24.0.0.0` & Quickfix `0.0.0.3`, [`Dialect::DynamicModern`])**:
//!    Opcode byte assignments evolve additively across `9.0.0.0`, `11.0.2.0`,
//!    `12.0.2.0`, `12.0.6.0`, `13.0.1.0`, and `24.0.0.0` (adding prefixed ops
//!    such as `callruntime.*` without renumbering existing opcodes), while
//!    container differences—`13.0.1.0+` header `literalarray_idx` removal,
//!    `--merge-abc` per-record `moduleRecordIdx` / `scopeNames` fields, and
//!    `12.0.6.0+` `#*#` method name mangling—are handled transparently. Note
//!    that `0.0.0.3` (`60B` header) is dynamic quickfix bytecode, never static.
//! 2. **Legacy Pre-Freeze Dynamic (`0.0.0.2`, [`Dialect::DynamicLegacy`])**:
//!    OpenHarmony 3.0–4.0 pre-freeze containers use distinct `ecma.*` prefixed
//!    opcode numbering and a file-end global literal-array offset table.
//!    [`decode`] translates `0.0.0.2` methods into canonical [`isa::Bytecode`]
//!    streams via [`isa::decode_legacy`]; [`encode`] rejects `0.0.0.2` output
//!    with [`Error::UnsupportedOutputVersion`] unless retargeted to
//!    `9.0.0.0`–`24.0.0.0`.
//! 3. **Static ArkTS 1.2 (`0.0.0.5`–`0.1.0.7`, [`Dialect::Static`])**:
//!    - Header-only classification ([`file_type`],
//!      [`Dialect::is_static_version`], [`Dialect::from_header`]) recognizes
//!      `0.0.0.5` (`64B` header), `0.0.0.6` (`72B` header), and `0.1.0.7`
//!      (`72B` header) as [`FileType::Static`] / [`Dialect::Static`], and never
//!      falls back to the `60B` dynamic header parser when a static header is
//!      malformed.
//!    - Full decoding and summary inspection—both [`decode`] **and**
//!      [`inspect_summary`] (in both `verify = false` and `verify = true`
//!      modes)—accept `0.0.0.6`..=`0.1.0.7` and reject `0.0.0.5` with
//!      [`Error::StaticVersionBelowMinimum`] (`minimum: 0.0.0.6`, matching
//!      upstream `MIN_VERSION = 0.0.0.6` because `0.0.0.5` reused one version
//!      tuple across two incompatible `0xFF` `ets.*` sub-opcode tables).
//!    - Semantic re-encoding ([`encode`] / [`encode_with_options`]) accepts
//!      `0.0.0.6`..=`0.1.0.7` and rejects `0.0.0.5` with
//!      [`Error::UnsupportedOutputVersion`], and
//!      [`pandasm::parse_file_with_version`] rejects `0.0.0.5` with
//!      [`pandasm::ParseError`], while low-level
//!      [`StaticAbcBuilder::set_version`] continues to support synthesizing
//!      `0.0.0.5` `64B` test fixtures.
//!
//! # Safety, Determinism & Memory Modes
//!
//! - **100% Safe Rust & Zero Recursion**: Enforces `#![forbid(unsafe_code)]`,
//!   `#![deny(missing_docs)]`, and non-test `deny(clippy::unwrap_used)`. Deep
//!   or cyclic annotation and literal-array graphs use explicit heap workstacks
//!   with cycle guards (`256 KiB` stack budget), and ID assignment / layout /
//!   branch relaxation are bit-exact deterministic (`N20`).
//! - **Strict vs. Forensic & Zero-Copy Lazy Modes**: [`DecodeMode::Strict`]
//!   rejects malformed headers, items, strings, bytecodes, jump targets,
//!   try/catch spans, annotations, literal arrays, and LNP streams, while
//!   Adler-32 digest verification over `data[12..file_size]` is performed
//!   explicitly via [`validate_checksum`] (and recorded as a `"checksum"`
//!   [`DecodeDiagnostic`] entry in [`DecodeMode::Forensic`]).
//!   [`DecodeMode::Forensic`] ([`decode_with_options`]) records structured
//!   [`DecodeDiagnostic`] entries while recovering intact items. [`decode_lazy`]
//!   validates method bodies in one streaming pass and retains zero-copy
//!   [`model::MethodSpan`] / [`model::StaticMethodSpan`] slices over a shared
//!   `Arc<[u8]>`, while [`inspect_summary`] verifies whole containers in
//!   bounded low-RSS streaming memory.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

#[allow(
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case,
    dead_code,
    reason = "pre-generated vendor enum constants emitted by scripts/vendor-gen.py"
)]
pub(crate) mod vendor_enums {
    include!("generated/vendor_enums.rs");
}

pub mod builder;
pub mod isa;
pub mod model;
pub mod pandasm;
pub mod static_builder;
pub mod string_pool;

mod annotation;
mod code;
mod debug;
mod decode;
mod encode;
mod error;
pub(crate) mod file;
mod literal;
mod module;
mod types;

// 1. Codecs, builders, summaries & error (21)
pub use builder::{Builder, EncodeOptions, encode, encode_with_options};
pub use decode::{
    DecodeDiagnostic, DecodeDiagnostics, DecodeMode, DecodeOptions, FileSummary, VerifySummary,
    decode, decode_arc, decode_lazy, decode_with_options, inspect_summary,
    inspect_summary_zeropadded,
};
pub use error::Error;
pub use file::{adler32_abc, file_type, validate_checksum};
pub use static_builder::StaticAbcBuilder;

// 2. Version & string pool (5)
pub use isa::{ParseVersionError, Version};
pub use string_pool::{StringId, StringPool, StringPoolOverflow};

// 3. Core model types (25)
pub use model::{
    AccessFlags, CatchBlock, Class, Dialect, EntityRef, Field, FieldEntry, FieldIdx, FieldValue,
    File, FileType, FunctionKind, LiteralArray, LiteralArrayIdx, LiteralValue, Method, MethodBody,
    MethodCode, MethodEntities, MethodEntry, MethodIdx, SourceLang, StaticEntityRef, TryBlock,
    Type,
};
