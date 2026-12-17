//! High-level terminal-free SDK pipelines (`info`, `dis`, `asm`, `decompile`,
//! `analyze`, `taint`, `rewrite`) over `.abc`, `.hbc`, and mobile application
//! containers (`ADR-27`, `#125`, `#148`).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

pub mod analyze;
pub mod asm;
pub mod decompile;
pub mod dis;
pub mod info;
pub mod rewrite;
pub mod taint;

/// Summary of one file artifact written to disk by batch `write_all*` pipelines.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrittenArtifact {
    /// Sanitized logical module name.
    pub module: String,
    /// Destination path written on disk.
    pub path: PathBuf,
    /// Number of payload bytes written to `path`.
    pub bytes: usize,
}

/// Summary counters returned by `--split-modules` directory writers
/// ([`decompile::write_split`] / [`decompile::write_split_owned`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitWriteStats {
    /// Number of split source / JSON files written under the output directory.
    pub files: usize,
    /// Total UTF-8 bytes written across all split files.
    pub bytes: usize,
}
