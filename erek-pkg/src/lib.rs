//! Pure-Rust, zero-C in-memory container unpacker and magic-byte payload
//! sniffer for multi-platform application archives:
//!
//! - **OpenHarmony / HarmonyOS NEXT** (`.hap`, `.hsp`, `.hqf`, `.app`,
//!   including ArkTS 1.2 static `ets/modules_static.abc`, hybrid ArkTS 1.1 +
//!   1.2, and RNOH hybrid packages carrying both `ets/modules.abc` and
//!   `resources/rawfile/*`)
//! - **Android** (`.apk`, `.aab`)
//! - **iOS** (`.ipa`)
//! - **Generic PKZIP archives** (`.zip`)
//!
//! # 1. Design Constraints & Zero-Copy Fast Path
//!
//! - **Pure-Rust, zero-C / native dependencies**: depends solely on
//!   `miniz_oxide` (pure-Rust raw DEFLATE) and `thiserror`, with zero workspace
//!   dependencies, zero `serde`, `#![forbid(unsafe_code)]`, and zero call-stack
//!   recursion across all archive, container, and manifest parsers (keeping
//!   cross-compilation trivial across 64-bit, 32-bit, Windows MSVC, and musl
//!   targets, and executing safely on `256 KiB` stacks).
//! - **Zero-copy borrowed fast path & `O(1)` shared manifests**: top-level
//!   uncompressed ([`zip::METHOD_STORED`]) entries return
//!   [`EntryData::Borrowed`] slicing directly into the caller's `&[u8]` buffer,
//!   and [`zip::EntryMeta::name`] borrows valid UTF-8 central-directory names
//!   as `Cow::Borrowed(&str)`. Inflated ([`zip::METHOD_DEFLATE`]) entries and
//!   inner `.hap` / `.hsp` payloads unpacked from `.app` bundles return
//!   [`EntryData::Owned`]`(Arc<[u8]>)`, allowing container-level `module.json`,
//!   `config.json`, and `patch.json` manifests to be shared in `O(1)` across
//!   sibling modules.
//! - **Total on arbitrary `&[u8]`**: every offset, length, slice, and JSON
//!   token calculation uses checked arithmetic and explicit heap workstacks;
//!   malformed or adversarial inputs return typed [`Error`] values and never
//!   panic.
//!
//! # 2. OpenHarmony Container Formats & Enumeration Contract
//!
//! OpenHarmony packages are restricted 32-bit PKZIP archives produced by
//! upstream `developtools_packing_tool` (often carrying an appended APK/HAP
//! v2/v3 code-signing block between the last local file entry and the central
//! directory):
//!
//! | Kind | Extension | Manifest | `.abc` Entry Layouts |
//! | :--- | :--- | :--- | :--- |
//! | **Stage Ability / Shared Library** | `.hap`, `.hsp` | `module.json` | `ets/modules.abc` (dynamic ArkTS 1.0/1.1 / JS), `ets/modules_static.abc` (static ArkTS 1.2 `static_core`), hybrid 1.1 + 1.2 carrying both, or per-ability `ets/<Ability>/<Name>.abc` |
//! | **FA Legacy Ability** | `.hap` | `config.json` | `assets/js/<module>/*.abc` |
//! | **Quick Fix Patch** | `.hqf` | `patch.json` | `ets/*.abc` (including `0.0.0.3` quickfix payloads) |
//! | **App Pack Bundle** | `.app` | `pack.info` + nested `.hap` / `.hsp` | Nested `*.hap` / `*.hsp` archives unpacked iteratively in central-directory order (`MAX_CONTAINER_DEPTH = 2`: all `*.hap` / `*.hsp` entries in [`abc_modules`]; root-level `*.hap` / `*.hsp` in [`pkg_modules`]) |
//!
//! ## OpenHarmony `.abc` Enumeration ([`abc_modules`] / [`abc_modules_with_limits`])
//!
//! 1. Within a single module container ([`Container::Module`]),
//!    `ets/modules.abc` is emitted **first** (`rank 0`),
//!    `ets/modules_static.abc` **second** (`rank 1`), and all remaining `.abc`
//!    entries (allocation-free ASCII case-insensitive `.abc` suffix match)
//!    follow in central-directory order (`rank 2`, deterministic `N20`).
//! 2. Every extracted [`AbcModule`] carries its `entry_name`, `container_path`
//!    provenance chain (for `.app` bundles), [`EntryData`], [`Compression`]
//!    metadata, and associated `module_json` (`module.json` or `config.json`)
//!    plus `patch_json` (`patch.json`) when present.
//! 3. Inside [`Container::App`], [`abc_modules`] unpacks nested `*.hap` /
//!    `*.hsp` archives iteratively via an explicit heap workstack bounded by
//!    `MAX_CONTAINER_DEPTH = 2`; resource-only or native-only nested `.hap` /
//!    `.hsp` archives containing zero `.abc` entries are skipped cleanly
//!    ([`Error::NoAbcEntry`] is returned only when the entire container yields
//!    zero `.abc` modules across all nested packages, whereas structural
//!    corruption, inflation errors, or CRC mismatches propagate immediately).
//!
//! # 3. Magic-Byte Cross-Platform Extraction
//!
//! Mobile and hybrid application bundlers routinely store compiled bytecode
//! under source-like or opaque extensions (`assets/index.android.bundle`,
//! `Payload/*.app/main.jsbundle`, `resources/rawfile/bundle.harmony.js`,
//! `.dat`, `.png`, extensionless Expo hashes) or store plain UTF-8 JavaScript
//! source under `.bundle` / `.jsbundle` names in debug builds.
//!
//! [`pkg_modules`], [`pkg_modules_with_limits`], and [`unpack_and_partition`]
//! therefore discover payloads strictly from leading header magic bytes across
//! `.hap`, `.hsp`, `.hqf`, `.app`, `.apk`, `.aab`, `.ipa`, and `.zip` archives:
//!
//! - **12-byte streaming prefix peek**: peeks the first `12` uncompressed bytes
//!   of every candidate ZIP entry (`STORED` slice or bounded streaming
//!   `DEFLATE` prefix via `Box<InflateState>` in `O(1)` memory) to classify
//!   [`BytecodeKind::Abc`] ([`PANDA_MAGIC`]: `PANDA\0\0\0`) vs.
//!   [`BytecodeKind::Hbc`] / [`BytecodeKind::HbcDelta`] ([`HBC_MAGIC_U64`] /
//!   [`HBC_DELTA_MAGIC_U64`]) regardless of filename suffix.
//! - **Classification vs. extraction & partitioning**:
//!   - [`ContainerKind::from_archive`] classifies the archive ecosystem from
//!     central-directory markers, prioritizing explicit single-app/module
//!     markers (`HarmonyModule`, `AndroidAab`, `AndroidApk`, `IosIpa`) ahead of
//!     `HarmonyApp` (detected from root-level `pack.info` or root-level
//!     `*.hap` / `*.hsp` entries so subdirectory decoy `.hap` / `.hsp` files
//!     inside `.apk`, `.aab`, `.ipa`, or `.hap` packages never hijack
//!     classification).
//!   - [`pkg_modules`] and [`pkg_modules_with_limits`] extract magic-verified
//!     `.abc` and `.hbc` payloads across top-level entries and (for
//!     `HarmonyApp`) root-level nested `*.hap` / `*.hsp` archives
//!     (`MAX_CONTAINER_DEPTH = 2`), preserving top-level bytecode alongside
//!     nested packages and skipping plain UTF-8 JS source bundles and oversized
//!     non-bytecode media/native assets without tripping
//!     [`Error::EntryTooLarge`].
//!   - [`unpack_and_partition`] pairs [`pkg_modules`] with
//!     [`partition_modules`] into [`UnpackedPackage`], bundling the extracted
//!     `Vec<PkgModule>` with its deterministic VM/dialect [`ModulePartition`].
//!
//! # 4. ZIP Parsing & Security Invariants
//!
//! 1. **Signing-block-safe & DoS-bounded EOCD discovery**: [`ZipArchive::open`]
//!    scans backward across at most `65,535 + 22` bytes for position-consistent
//!    `PK\x05\x06` ([`zip::ZIP_EMPTY_EOCD_MAGIC`]) candidates
//!    (`pos + 22 + comment_len == len`), pre-filters non-empty central
//!    directories in `O(1)` by requiring `PK\x01\x02` at `cd_offset` and
//!    `count * 46 <= cd_size`, tolerates APK/HAP code-signing blocks before the
//!    central directory, and caps full central-directory walk attempts (`64`
//!    candidates) so crafted EOCD floods cannot trigger quadratic scans.
//! 2. **Authoritative local header offsets**: uses the central directory for
//!    entry discovery, compression method, expected CRC-32, and sizes, then
//!    validates each entry's `PK\x03\x04` ([`zip::ZIP_LOCAL_MAGIC`]) local
//!    header variable-length filename and extra-field lengths to compute the
//!    exact payload slice.
//! 3. **Integrity & decompression-bomb defenses**: rejects multi-disk
//!    ([`Error::MultiDisk`]), ZIP64 ([`Error::Zip64`]), encrypted
//!    ([`Error::Encrypted`]), and unsupported-method
//!    ([`Error::UnsupportedMethod`]) entries; enforces both per-entry
//!    ([`Limits::max_entry_bytes`]) and cumulative extraction
//!    ([`Limits::max_total_bytes`]) caps ([`Error::EntryTooLarge`]) alongside
//!    the RFC 1951 `1032×` DEFLATE compression-ratio pre-check (with a
//!    `+ 64`-byte small-stream header allowance) before allocating; verifies
//!    inflated byte length against the central directory ([`Error::Inflate`]);
//!    and verifies IEEE 802.3 CRC-32 ([`zip::crc32_ieee`]) on every full
//!    `STORED` and `DEFLATE` entry read ([`ZipArchive::read`],
//!    [`ZipArchive::read_with_limits`], [`ZipArchive::read_entry`], and
//!    [`ZipArchive::read_entry_with_limits`], returning
//!    [`Error::CrcMismatch`]).
//! 4. **In-memory Zip-Slip immunity & downstream path sanitization**:
//!    `erek-pkg` operates purely in memory on `&[u8]` slices and never touches
//!    the host filesystem; archive entry names are lookup keys and provenance
//!    labels only (while [`StoredZipBuilder::add_file`] additionally rejects
//!    empty, NUL, backslash, absolute, `.`, and `..` paths with
//!    [`Error::InvalidEntryPath`]). Downstream filesystem-writing consumers
//!    (such as `erek-cli`) must sanitize archive-derived module and entry names
//!    before constructing host output paths to prevent Zip-Slip traversal.
//!
//! # 5. Canonical OpenHarmony Input Contract & AOT/PGO Sidecar Boundary
//!
//! - **Canonical input contract**: OpenHarmony inspection, taint analysis, and
//!   decompilation consume solely **`.abc` bytecode** + **container manifests**
//!   (`module.json`, `config.json`, `patch.json`, summarized without `serde` or
//!   recursion via [`parse_manifest_summary`] / [`ManifestSummary`]) +
//!   **optional user-supplied `arkguard` `nameCache.json`** (plain JSON emitted
//!   only on the host build machine, never embedded inside shipping `.hap` /
//!   `.hsp` archives). Black-box taint analysis and decompilation never depend
//!   on `nameCache.json`; `--name-cache <path>` (`erek_model_ohos::NameCache`)
//!   provides opt-in gray-box symbol and filename restoration when available.
//! - **`.ap` (PGO profile) & `.an` / `.ai` (AOT native image) explicitly out of
//!   scope**: runtime AOT native images (`.an` / `.ai`) always accompany
//!   intact, unstripped `.abc` bytecode required by the ArkTS runtime for
//!   interpreter execution and deoptimization (`deopt`), while `ap/*.ap` PGO
//!   profile sidecars carry unstable internal compiler hints with no
//!   independent semantic content beyond `.abc`. All `.ap`, `.an`, and `.ai`
//!   entries and sidecars are ignored across `erek`.
//!
//! # Quick Start
//!
//! ```
//! use erek_pkg::{
//!     AbcDialectHint, BytecodeKind, HBC_MAGIC_U64, PANDA_MAGIC, StoredZipBuilder,
//!     UnpackedPackage, unpack_and_partition,
//! };
//!
//! let mut dynamic_abc = Vec::from(PANDA_MAGIC);
//! dynamic_abc.extend_from_slice(&0u32.to_le_bytes());
//! dynamic_abc.extend_from_slice(&[12, 0, 6, 0]);
//!
//! let mut guest_hbc = Vec::from(HBC_MAGIC_U64.to_le_bytes());
//! guest_hbc.extend_from_slice(&96u32.to_le_bytes());
//!
//! let mut builder = StoredZipBuilder::new();
//! builder
//!     .add_file("module.json", br#"{"module":{"name":"entry","type":"entry"}}"#)?
//!     .add_file("resources/rawfile/bundle.harmony.js", &guest_hbc)?
//!     .add_file("ets/modules.abc", &dynamic_abc)?;
//! let archive_bytes = builder.into_bytes()?;
//!
//! let UnpackedPackage { modules, partition } = unpack_and_partition(&archive_bytes)?;
//! assert_eq!(modules.len(), 2);
//! assert_eq!(modules[0].entry_name, "ets/modules.abc");
//! assert_eq!(modules[0].kind, BytecodeKind::Abc);
//! assert_eq!(modules[0].abc_dialect_hint(), Some(AbcDialectHint::DynamicModern));
//! assert_eq!(modules[1].entry_name, "resources/rawfile/bundle.harmony.js");
//! assert_eq!(modules[1].kind, BytecodeKind::Hbc);
//! assert!(partition.is_hybrid_abc_hbc());
//! # Ok::<(), erek_pkg::Error>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

mod container;
mod error;
mod magic;
mod manifest;
mod pkg;
mod writer;
pub mod zip;

pub use container::{
    AbcModule, Container, ModulePartition, UnpackedPackage, abc_modules, abc_modules_with_limits,
    partition_modules, unpack_and_partition,
};
pub use error::Error;
pub use magic::{
    AbcDialectHint, BytecodeKind, HBC_DELTA_MAGIC_U64, HBC_MAGIC_U64, PANDA_MAGIC, PayloadKind,
    classify_payload, detect_bytecode_kind, peek_abc_dialect, peek_abc_version, peek_hbc_version,
};
pub use manifest::{ManifestSummary, parse_manifest_summary};
pub use pkg::{ContainerKind, PkgModule, pkg_modules, pkg_modules_with_limits};
pub use writer::StoredZipBuilder;
pub use zip::{Compression, EntryData, Limits, ZipArchive};
