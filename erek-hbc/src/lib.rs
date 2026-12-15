//! Pure Safe Rust Meta Hermes Bytecode (`.hbc` `v84`–`v99`) ISA codec, container reader,
//! deterministic [`HbcBuilder`] assembler, literal/string/regex/debug codecs, and `.hasm`
//! disassembler.
//!
//! `erek-hbc` operates in 100% pure Safe Rust (`#![forbid(unsafe_code)]`) with zero internal
//! workspace, C/C++, crypto, or bignum crate dependencies.
//!
//! # Domain Submodules & Root Surface
//!
//! The crate root exports the primary container reader ([`HbcFile`]), header/footer summary
//! inspectors ([`BytecodeFileHeader`], [`HbcSummary`], [`inspect_summary`],
//! [`validate_footer_hash`]), programmatic container assembler ([`HbcBuilder`], [`FunctionSpec`]),
//! `.hasm` disassemblers ([`disassemble_hbc`], [`disassemble_hbc_to_writer`],
//! [`disassemble_function`]), and core instruction/entity identifiers ([`HbcVersion`], [`HbcOp`],
//! [`Reg`], [`Label`], [`FunctionId`], [`StringId`], [`BigIntId`], [`RegExpId`], [`ShapeId`]).
//! Specialized wire domains live under four dedicated submodules:
//!
//! - [`isa`] — Multi-version (`v84`–`v99`) opcode tables (`264` [`isa::RawMnemonic`]s,
//!   [`HbcBuiltin`], [`isa::HbcRegexOpcode`]), width-erased [`HbcOp`] (`202` variants),
//!   [`isa::CodeSlice`] + [`isa::decode`] / [`isa::decode_unlinked`], deterministic Fenwick-tree
//!   branch-relaxing [`isa::encode`] / [`isa::EncodedCode`], and version-aware stack-frame
//!   register helpers ([`call_this_reg_for`], [`call_arg_reg_for`]).
//! - [`debug`] — Global [`HbcDebugInfo`] and per-function [`debug::FunctionDebugOffsets`] codecs
//!   across `v84`–`v90` (`lexicalData`), `v94`–`v96` (`scopeDescData` + `textifiedCallees` +
//!   `stringTable`), Early `v98`, and Release `v98`/`v99` (4-header SLEB128 `sourceLocations`
//!   with explicit `(lineTag & 1) == 0` absent-location markers).
//! - [`sld`] — Serialized Literal Buffer (`SLD`) run-length (`RLE`) decoders and encoders
//!   ([`SldValue`]) across Legacy dual/triple literal buffers and Hermes V1 unified
//!   `literalValueBuffer` + `objKeyBuffer` + [`ShapeTableEntry`] tables.
//! - [`regex`] — Compiled `6`-byte [`regex::RegexBytecodeHeader`], [`regex::RegexSyntaxFlags`],
//!   and all `29` [`isa::HbcRegexOpcode`] state-machine instruction decoders
//!   ([`regex::parse_regex_bytecode`]).
//!
//! # Container Architecture: Legacy (`v84`–`v96`) vs. Hermes V1 (`v98`–`v99`)
//!
//! Every executable `.hbc` bundle begins with a `128`-byte [`BytecodeFileHeader`] ([`HEADER_SIZE`],
//! carrying [`HBC_MAGIC`] = `0x1F19_03C1_03BC_1FC6`; non-executable binary diffs carry
//! [`HBC_DELTA_MAGIC`] = `!HBC_MAGIC`), followed by `4`-byte (`alignof(uint32_t)`) aligned pool
//! tables, unaligned function bytecode + aligned switch jump/string tables, per-function overflow
//! headers / `HBCExceptionHandlerInfo` / `DebugOffsets`, optional global `DebugInfo` at
//! `debug_info_offset`, a `20`-byte FIPS 180-4 SHA-1 `BytecodeFileFooter` over
//! `bytes[..file_length - 20]`, and optional trailing `epilogue` metadata after `file_length`.
//!
//! | Architectural Feature | Legacy Hermes (`v84`, `v85`, `v89`, `v90`, `v94`, `v96`) | Hermes V1 (`v98` Early/Release & `v99`) |
//! | :--- | :--- | :--- |
//! | **Header & `BigInt` pool** | `v84`–`v85` omit `BigInt` fields (`27B` pad); `v89`–`v96` add `bigIntTable`/`bigIntStorage` (`19B` pad) | `V98Variant::Early` vs. `V98Variant::Release` (`numStringSwitchImms` added in Release `v98` & `v99`) |
//! | **Function headers** | `16B` `SmallFuncHeader`; `31B` overflow `FunctionHeader` at `(infoOffset << 16) \| offset` | `12B` `SmallFuncHeader` (`FuncKind::{Normal, Generator, Async}`); `37B` (`v98`) / `36B` (`v99`) overflow header at `(functionName << 24) \| (offset & 0x00FF_FFFF)` |
//! | **Literal & shape pools** | Separate `arrayBuffer`, `objKeyBuffer`, `objValueBuffer`; `0x60` = 1-byte `ByteStringTag` | Unified `literalValueBuffer` + `objKeyBuffer` + `8B` [`ShapeTableEntry`]; `0x60` = `Undefined`, `v99` key `0x00` = `PrivateName` |
//! | **Inline-cache sentinels** | `highestReadCacheIndex` / `highestWriteCacheIndex` | [`V1_PROPERTY_CACHING_DISABLED`] (`0xFF`) marks uncached ops (`0` slots allocated) |
//! | **Switch tables** | `SwitchImm` (`4B` file-aligned dense `i32` PC-relative table) | `UIntSwitchImm` (`4B` dense `i32` table) followed by `StringSwitchImm` (`8B` `(StringId, i32)` table) |
//! | **Caller stack-frame tail** | `6` reserved metadata slots (`this` at `r_{frame_size - 7}`) | `7` reserved metadata slots including `SHLocals` (`this` at `r_{frame_size - 8}`) |
//!
//! # Strings, Unpaired UTF-16 Surrogates & Arbitrary-Precision `BigInt`s
//!
//! - **Dual Latin-1 & UTF-16LE storage**: Hermes packs ASCII/Latin-1 strings as 8-bit bytes and
//!   non-Latin-1 strings as 2-byte-aligned UTF-16LE code units, indexed by `4`-byte
//!   `SmallStringTableEntry` records (`length == 0xFF` redirects into `8`-byte
//!   `OverflowStringTableEntry` records) and classified by RLE `StringKind` runs with unfinalized
//!   Jenkins hashes on `Identifier` entries.
//! - **Lossless lone-surrogate preservation**: [`HbcString`] provides exact `utf8: Option<String>`
//!   whenever all UTF-16 code units form valid Unicode scalar values, and always preserves a
//!   lossless CESU-8 / MUTF-8 byte representation (`raw_wtf8_or_cesu8`, encoding `U+0000` as
//!   `C0 80` and unpaired surrogates `0xD800..=0xDFFF` as 3-byte CESU-8 units) so [`HbcString::to_utf16_units`]
//!   round-trips every legal JS string bit-for-bit.
//! - **Two's-complement `BigInt`s**: [`HbcBigInt`] decodes, encodes, and formats arbitrary-length
//!   signed little-endian two's-complement integers into exact base-10 strings without external
//!   bignum dependencies.
//!
//! # Strict vs. Forensic Decoding & Memory-Amplification Budgets
//!
//! - [`DecodeMode::Strict`] (the default of [`HbcFile::decode`]) enforces all header/section
//!   bounds, RLE string-kind sums, Jenkins identifier hashes, SHA-1 footer digests, `RegExp`
//!   streams, `DebugInfo` sub-table offsets, and linked branch targets.
//! - [`DecodeMode::Forensic`] ([`DecodeOptions::forensic`]) records non-fatal container corruption
//!   in [`HbcFile::diagnostics`] ([`DecodeDiagnostic`]) and falls back to
//!   [`isa::decode_unlinked`] per function when jump or switch-table linking fails.
//! - Both modes track cumulative decoded heap allocations against
//!   [`DecodeOptions::max_decoded_bytes`] (`16x` input size clamped to `32 MiB..=1.5 GiB` by
//!   default) to reject aliased overflow-string or RLE amplification bombs in `O(1)` memory.
//!
//! # Quick Start
//!
//! ```
//! use erek_hbc::{
//!     FunctionSpec, HbcBuilder, HbcFile, HbcOp, HbcVersion, Reg, disassemble_hbc,
//! };
//!
//! let mut builder = HbcBuilder::new(HbcVersion::V99);
//! let global_name = builder.add_string("global");
//! let hello = builder.add_string("hello hermes v99");
//! builder.add_function(FunctionSpec::new(
//!     global_name,
//!     1,
//!     2,
//!     vec![
//!         HbcOp::LoadConstString { dst: Reg(0), str_id: hello },
//!         HbcOp::Ret { value: Reg(0) },
//!     ],
//! ));
//!
//! let bytes = builder.build().unwrap();
//! let file = HbcFile::decode(&bytes).unwrap();
//! assert_eq!(file.functions.len(), 1);
//! assert_eq!(file.string_lossy(hello).as_deref(), Some("hello hermes v99"));
//! assert!(disassemble_hbc(&file).contains("LoadConstString"));
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

mod builder;
pub mod debug;
mod debug_encode;
mod decode;
mod error;
mod func_decode;
mod func_encode;
mod hasm;
mod hasm_inst;
mod header;
pub mod isa;
mod model;
pub mod regex;
mod sha1;
pub mod sld;
mod strings;

pub use builder::{FunctionSpec, HbcBuilder, LabelExceptionHandler};
pub use debug::HbcDebugInfo;
pub use error::{DecodeDiagnostic, DecodeMode, DecodeOptions, Error, HbcFormatError};
pub use func_encode::V1_PROPERTY_CACHING_DISABLED;
pub use hasm::{disassemble_function, disassemble_hbc, disassemble_hbc_to_writer};
pub use header::{
    BytecodeFileHeader, BytecodeOptions, HBC_DELTA_MAGIC, HBC_MAGIC, HEADER_SIZE, HbcSummary,
    V98Variant, inspect_summary, validate_footer_hash,
};
pub use isa::{
    BigIntId, FunctionId, HbcBuiltin, HbcOp, HbcVersion, IsaError, Label, Reg, RegExpId, ShapeId,
    StringId, call_arg_reg_for, call_this_reg_for,
};
pub use model::{
    CjsModuleEntry, ExceptionHandlerInfo, FuncKind, FunctionHeaderFlags, FunctionSourceEntry,
    HbcFile, HbcFunction, HbcRegExp, ProhibitInvoke, ShapeTableEntry,
};
pub use sld::SldValue;
pub use strings::{HbcBigInt, HbcString};
