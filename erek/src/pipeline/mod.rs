//! High-level terminal-free SDK pipelines (`info`, `dis`, `asm`, `decompile`,
//! `analyze`, `taint`, `rewrite`) over `.abc`, `.hbc`, and mobile application
//! containers (`ADR-27`, `#125`).

pub mod analyze;
pub mod asm;
pub mod decompile;
pub mod dis;
pub mod info;
pub mod rewrite;
pub mod taint;
