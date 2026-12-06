# `erek`

Unified **zero-feature**, 100% Safe Rust (`#![forbid(unsafe_code)]`) SDK facade for **EREK** (**E**CMAScript **R**everse **E**ngineering **K**it).

Adding `erek` as a single Cargo dependency exposes every layer of the EREK workspace (`pkg`, `abc`, `abc_isa`, `hbc`, `hbc_isa`, `ir`, `abc_ir`, `hbc_ir`, `opt`, `decompile`, `analysis`, `taint`, `model_ohos`, `model_rn`) alongside terminal-free high-level orchestration pipelines (`info`, `dis`, `asm`, `decompile`, `analyze`, `taint`, `rewrite`).

## Key Invariants

- **Zero Cargo feature flags**: Every format (`OpenHarmony .abc` + `Meta Hermes .hbc v84–v99`), container unpacker (`.hap`/`.hsp`/`.app`/`.hqf`/`.apk`/`.aab`/`.ipa`), IR pass, taint engine, and platform model pack (`ohos`, `rn`, hybrid `rnoh`) is enabled unconditionally.
- **Zero `stdout`/`stderr` writes & zero global allocator**: Library code never touches terminal streams, never sets `#[global_allocator]`, and never calls `ThreadPoolBuilder::build_global`. Pipeline entrypoints under `erek::pipeline` accept a `&mut dyn PipelineObserver` (`CollectedDiagnostics`) for structured forensic warnings and phase timings, and callers that want isolated `8 MiB`-stack worker pools run pipelines inside `PoolConfig::install`.
- **100% pure Safe Rust (`0` C/C++ dependencies)**: Builds cleanly with standard `cargo` on Linux, macOS, and Windows.

## Quick Start

```rust
use erek::pipeline::decompile::DecompileOptions;
use erek::{PoolConfig, decompile_bytes, preset, taint_bytes};

fn inspect_bundle(bytes: &[u8]) -> erek::Result<()> {
    PoolConfig::new().with_jobs(Some(4)).install(|| {
        let js = decompile_bytes(bytes, "bundle.abc", DecompileOptions::default())?;
        let report = taint_bytes(bytes, "bundle.abc", &preset::rnoh_preset())?;
        let _ = (js.text.len(), report.hits.len());
        Ok(())
    })
}
```
