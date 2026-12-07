//! **EREK** (**E**CMAScript **R**everse **E**ngineering **K**it) — unified
//! zero-feature Safe Rust SDK facade for OpenHarmony ArkCompiler (`.abc`) and
//! Meta Hermes / React Native (`.hbc` `v84`–`v99`) bytecode inspection, SSA
//! intermediate representation, static taint analysis, rewriting, and
//! decompilation (`ADR-27`, `#125`).
//!
//! # Crate Re-Exports
//!
//! - [`pkg`] (`erek-pkg`) — hardened in-memory PKZIP / `.hap` / `.hsp` / `.app` /
//!   `.apk` / `.aab` / `.ipa` container unpacker, stored ZIP builder, and module partitioner.
//! - [`abc`] / [`abc_isa`] (`erek-abc`) — pure Safe Rust ArkCompiler (`.abc`) container
//!   reader/writer, `.pa` `pandasm` layer, and `isa` (`0.0.0.2` and `9.0.0.0`–`24.0.0.0`)
//!   bytecode codec.
//! - [`hbc`] / [`hbc_isa`] (`erek-hbc`) — pure Safe Rust Meta Hermes (`.hbc` `v84`–`v99`)
//!   container reader, `v99` `HbcBuilder`, `.hasm` disassembler, and `isa` codec.
//! - [`ir`] (`erek-ir`) — self-contained SSA IR, Semi-NCA dominators, `ssa_build`,
//!   `regalloc`, two-tier JS `Effects`, `query`, and SSA verifier.
//! - [`abc_ir`] (`erek-abc-ir`) — bidirectional `.abc` <-> `erek-ir` lift & lower bridge.
//! - [`hbc_ir`] (`erek-hbc-ir`) — bidirectional `.hbc` (`v84`–`v99` -> `v99`) <-> `erek-ir` bridge.
//! - [`opt`] (`erek-opt`) — fixed-point SSA optimization passes (`sccp`, `simplify_cfg`, `gvn`, `dce`, `inline`).
//! - [`decompile`] (`erek-decompile`) — structured JS / TS / ArkTS AST recovery & source emitter.
//! - [`analysis`] (`erek-analysis`) — interprocedural call graph, Rung 0/1/2 PTA, `ChannelRegistry`, and cross-VM bridge wiring.
//! - [`taint`] (`erek-taint`) — RHS/IFDS interprocedural taint engine and `CompositePlatform`.
//! - [`model_ohos`] (`erek-model-ohos`) — OpenHarmony / HarmonyOS NEXT (`@ohos.*` / `@kit.*` / ArkUI) semantic pack.
//! - [`model_rn`] (`erek-model-rn`) — React Native / Metro / Hermes semantic pack.
//!
//! # High-Level Terminal-Free SDK
//!
//! - [`input`] — magic-byte container/bytecode loading, case-folded module disambiguation, and safe path containment.
//! - [`lift`] — lazy `.abc` / `.hbc` decoding, forensic stubbing, and SSA lifting with eager backing-buffer release.
//! - [`preset`] — built-in `"ohos"` / `"rn"` / `"rnoh"` taint presets, shared [`preset::rnoh_composite_platform`], and `taint.toml` parser.
//! - [`observer`] — structured [`ForensicWarning`] / [`PhaseTiming`] [`PipelineObserver`] and caller-owned [`PoolConfig`].
//! - [`pipeline`] — terminal-free `info`, `dis`, `asm`, `decompile`, `analyze`, `taint`, and `rewrite` pipelines.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub use erek_abc as abc;
pub use erek_abc::isa as abc_isa;
pub use erek_abc_ir as abc_ir;
pub use erek_analysis as analysis;
pub use erek_decompile as decompile;
pub use erek_hbc as hbc;
pub use erek_hbc::isa as hbc_isa;
pub use erek_hbc_ir as hbc_ir;
pub use erek_ir as ir;
pub use erek_model_ohos as model_ohos;
pub use erek_model_rn as model_rn;
pub use erek_opt as opt;
pub use erek_pkg as pkg;
pub use erek_taint as taint;

pub mod error;
pub mod input;
pub mod lift;
pub mod observer;
pub mod pipeline;
pub mod preset;

pub use error::{ErekError, ErrorKind, Result};
pub use input::{ExtractedModule, InputModule, ModuleSelection, load_name_cache};
pub use model_ohos::{NameCache, NameCacheApplyStats, NameCacheError};
pub use observer::{
    CollectedDiagnostics, DEFAULT_WORKER_STACK_BYTES, ExecOptions, ForensicWarning, NoopObserver,
    PhaseTiming, PipelineObserver, PoolConfig,
};
pub use preset::TaintPreset;

/// Magic header bytes of an OpenHarmony / Panda `.abc` container (`"PANDA\0\0\0"`).
pub const ABC_MAGIC: [u8; 8] = pkg::PANDA_MAGIC;

/// Little-endian 64-bit magic value of an execution-form Meta Hermes `.hbc` bundle.
pub const HBC_MAGIC: u64 = pkg::HBC_MAGIC_U64;

/// Little-endian 64-bit magic value of a delta-form Meta Hermes `.hbc` bundle (`!HBC_MAGIC`).
pub const HBC_DELTA_MAGIC: u64 = pkg::HBC_DELTA_MAGIC_U64;

/// Detected binary payload or archive format from leading wire magic bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PayloadFormat {
    /// OpenHarmony ArkCompiler `.abc` bytecode container with its 4-byte format version
    /// (when at least 16 header bytes are present: `[8B magic][4B checksum][4B version]`).
    Abc {
        /// Parsed 4-byte `.abc` container format version, if the slice has `>= 16` bytes.
        version: Option<[u8; 4]>,
    },
    /// Execution-form Meta Hermes `.hbc` bytecode bundle with its `u32` `BYTECODE_VERSION`
    /// (when at least 12 header bytes are present: `[8B magic][4B version]`).
    Hbc {
        /// Parsed 32-bit Hermes `BYTECODE_VERSION`, if the slice has `>= 12` bytes.
        version: Option<u32>,
    },
    /// Delta-prepped Meta Hermes `.hbc` bytecode bundle (`~HBC_MAGIC`).
    HbcDelta {
        /// Parsed 32-bit Hermes `BYTECODE_VERSION`, if the slice has `>= 12` bytes.
        version: Option<u32>,
    },
    /// PKZIP application archive (`.hap`, `.hsp`, `.app`, `.hqf`, `.apk`, `.ipa`).
    ZipArchive,
    /// Unrecognized or truncated byte slice.
    Unknown,
}

/// Classify a raw byte slice by its wire magic header without trusting file extensions.
#[must_use]
pub fn classify_payload(bytes: &[u8]) -> PayloadFormat {
    match pkg::classify_payload(bytes) {
        pkg::PayloadKind::Bytecode(pkg::BytecodeKind::Abc) => PayloadFormat::Abc {
            version: pkg::peek_abc_version(bytes),
        },
        pkg::PayloadKind::Bytecode(pkg::BytecodeKind::Hbc) => PayloadFormat::Hbc {
            version: pkg::peek_hbc_version(bytes),
        },
        pkg::PayloadKind::Bytecode(pkg::BytecodeKind::HbcDelta) => PayloadFormat::HbcDelta {
            version: pkg::peek_hbc_version(bytes),
        },
        pkg::PayloadKind::Zip => PayloadFormat::ZipArchive,
        pkg::PayloadKind::Unknown => PayloadFormat::Unknown,
    }
}

fn load_single_module(bytes: &[u8], source_name: &str) -> Result<InputModule> {
    input::load_bytes(bytes, source_name, ModuleSelection::Single)?
        .into_iter()
        .next()
        .ok_or_else(|| ErekError::processing("no module loaded"))
}

/// Inspect a single-module `.abc`, `.hbc`, or single-module ZIP container in memory.
pub fn info_bytes(
    bytes: &[u8],
    source_name: &str,
    verify: bool,
) -> Result<pipeline::info::InfoReport> {
    let module = load_single_module(bytes, source_name)?;
    pipeline::info::report(&module, verify)
}

/// Disassemble a single-module `.abc`, `.hbc`, or single-module ZIP container to
/// `.pa` / `.hasm` text bytes in memory.
pub fn disassemble_bytes(bytes: &[u8], source_name: &str) -> Result<Vec<u8>> {
    let module = load_single_module(bytes, source_name)?;
    pipeline::dis::disassemble_owned(module, ExecOptions::default(), &mut NoopObserver)
}

/// Decompile a single-module `.abc`, `.hbc`, or single-module ZIP container to
/// JavaScript / TypeScript / ArkTS in memory.
pub fn decompile_bytes(
    bytes: &[u8],
    source_name: &str,
    opts: pipeline::decompile::DecompileOptions,
) -> Result<decompile::DecompiledModule> {
    decompile_bytes_with_name_cache(bytes, source_name, opts, None)
}

/// Decompile a single-module `.abc`, `.hbc`, or single-module ZIP container to
/// JavaScript / TypeScript / ArkTS in memory with optional OpenHarmony `arkguard`
/// [`NameCache`] symbol restoration.
pub fn decompile_bytes_with_name_cache(
    bytes: &[u8],
    source_name: &str,
    opts: pipeline::decompile::DecompileOptions,
    name_cache: Option<&NameCache>,
) -> Result<decompile::DecompiledModule> {
    let module = load_single_module(bytes, source_name)?;
    PoolConfig::run_with_jobs(None, || {
        pipeline::decompile::decompile_owned_with_name_cache(
            module,
            opts,
            name_cache,
            ExecOptions::default(),
            &mut NoopObserver,
        )
    })
}

/// Decompile a single-module `.abc`, `.hbc`, or single-module ZIP container into
/// an in-memory multi-file directory tree (`--split-modules`).
pub fn decompile_split_bytes(
    bytes: &[u8],
    source_name: &str,
    opts: pipeline::decompile::DecompileOptions,
) -> Result<decompile::SplitDecompiledModule> {
    decompile_split_bytes_with_name_cache(bytes, source_name, opts, None)
}

/// Decompile a single-module `.abc`, `.hbc`, or single-module ZIP container into
/// an in-memory multi-file directory tree with optional OpenHarmony `arkguard`
/// [`NameCache`] symbol and path restoration.
pub fn decompile_split_bytes_with_name_cache(
    bytes: &[u8],
    source_name: &str,
    opts: pipeline::decompile::DecompileOptions,
    name_cache: Option<&NameCache>,
) -> Result<decompile::SplitDecompiledModule> {
    let module = load_single_module(bytes, source_name)?;
    PoolConfig::run_with_jobs(None, || {
        pipeline::decompile::decompile_split_owned_with_name_cache(
            module,
            opts,
            name_cache,
            ExecOptions::default(),
            &mut NoopObserver,
        )
    })
}

/// Run structural call-graph / dominator / pointer analysis on a single-module
/// `.abc`, `.hbc`, or single-module ZIP container in memory.
pub fn analyze_bytes(
    bytes: &[u8],
    source_name: &str,
    opts: pipeline::analyze::AnalyzeOptions,
) -> Result<pipeline::analyze::AnalyzeReport> {
    analyze_bytes_with_name_cache(bytes, source_name, opts, None)
}

/// Run structural call-graph / dominator / pointer analysis on a single-module
/// `.abc`, `.hbc`, or single-module ZIP container in memory with optional
/// OpenHarmony `arkguard` [`NameCache`] function-name symbolication.
pub fn analyze_bytes_with_name_cache(
    bytes: &[u8],
    source_name: &str,
    opts: pipeline::analyze::AnalyzeOptions,
    name_cache: Option<&NameCache>,
) -> Result<pipeline::analyze::AnalyzeReport> {
    let module = load_single_module(bytes, source_name)?;
    PoolConfig::run_with_jobs(None, || {
        pipeline::analyze::report_owned_with_name_cache(
            module,
            opts,
            name_cache,
            ExecOptions::default(),
            &mut NoopObserver,
        )
    })
}

/// Run IFDS taint analysis on an `.abc`, `.hbc`, or multi-module ZIP container
/// (automatically linking multi-module and hybrid RNOH `.abc` + `.hbc` archives).
pub fn taint_bytes(
    bytes: &[u8],
    source_name: &str,
    config: &taint::TaintConfig,
) -> Result<pipeline::taint::TaintPipelineReport> {
    taint_bytes_with_name_cache(bytes, source_name, config, None)
}

/// Run IFDS taint analysis on an `.abc`, `.hbc`, or multi-module ZIP container
/// with optional OpenHarmony `arkguard` [`NameCache`] report symbolication.
pub fn taint_bytes_with_name_cache(
    bytes: &[u8],
    source_name: &str,
    config: &taint::TaintConfig,
    name_cache: Option<&NameCache>,
) -> Result<pipeline::taint::TaintPipelineReport> {
    let selection = if input::is_container(bytes) {
        ModuleSelection::All
    } else {
        ModuleSelection::Single
    };
    let modules = input::load_bytes(bytes, source_name, selection)?;
    PoolConfig::run_with_jobs(None, || {
        pipeline::taint::report_linked_owned_with_name_cache(
            modules,
            config,
            name_cache,
            ExecOptions::default(),
            &mut NoopObserver,
        )
    })
}

/// Rewrite a single-module `.abc`, `.hbc` (`v84`–`v99` -> `v99`), or single-module
/// ZIP container through `decode -> lift -> [opt] -> lower -> encode` in memory.
pub fn rewrite_bytes(
    bytes: &[u8],
    source_name: &str,
    opts: pipeline::rewrite::RewriteOptions,
) -> Result<pipeline::rewrite::RewrittenModule> {
    let module = load_single_module(bytes, source_name)?;
    PoolConfig::run_with_jobs(None, || {
        pipeline::rewrite::rewrite_owned(module, opts, &mut NoopObserver)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_abc_header_with_and_without_version() {
        let mut buf = Vec::from(ABC_MAGIC);
        assert_eq!(classify_payload(&buf), PayloadFormat::Abc { version: None });
        buf.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]); // checksum
        buf.extend_from_slice(&[12, 0, 6, 0]); // version 12.0.6.0
        assert_eq!(
            classify_payload(&buf),
            PayloadFormat::Abc {
                version: Some([12, 0, 6, 0])
            }
        );
    }

    #[test]
    fn classifies_hbc_execution_and_delta_headers() {
        let mut hbc = Vec::from(HBC_MAGIC.to_le_bytes());
        assert_eq!(classify_payload(&hbc), PayloadFormat::Hbc { version: None });
        hbc.extend_from_slice(&99u32.to_le_bytes());
        assert_eq!(
            classify_payload(&hbc),
            PayloadFormat::Hbc { version: Some(99) }
        );

        let mut delta = Vec::from(HBC_DELTA_MAGIC.to_le_bytes());
        delta.extend_from_slice(&96u32.to_le_bytes());
        assert_eq!(
            classify_payload(&delta),
            PayloadFormat::HbcDelta { version: Some(96) }
        );
    }

    #[test]
    fn classifies_zip_and_unknown_inputs() {
        assert_eq!(
            classify_payload(b"PK\x03\x04\x14\x00"),
            PayloadFormat::ZipArchive
        );
        assert_eq!(
            classify_payload(b"PK\x05\x06\x00\x00"),
            PayloadFormat::ZipArchive
        );
        assert_eq!(classify_payload(b""), PayloadFormat::Unknown);
        assert_eq!(classify_payload(b"console.log(1);"), PayloadFormat::Unknown);
    }
}
