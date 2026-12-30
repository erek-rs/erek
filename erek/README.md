# `erek`

## 1. Purpose & Layering Contract

`erek` is the unified **zero-feature**, 100% Safe Rust (`#![forbid(unsafe_code)]`) SDK facade for **EREK** (**E**CMAScript **R**everse **E**ngineering **K**it).

Adding `erek` as a single Cargo dependency exposes all 12 workspace library crates (`14` module aliases including `abc_isa` and `hbc_isa`: `pkg`, `abc`, `abc_isa`, `hbc`, `hbc_isa`, `ir`, `abc_ir`, `hbc_ir`, `opt`, `decompile`, `analysis`, `taint`, `model_ohos`, `model_rn`) alongside terminal-free one-shot pipelines (`erek::pipeline`) and the bounded-memory interactive inspection & taint session engine (`erek::session::Session`) backing both GUI (`Tauri 2`) and `erek mcp`.

## 2. Architecture / Module Map

| Module | Responsibility |
| :--- | :--- |
| `error` | Word-sized (`size_of::<usize>()`) `ErekError` preserving `ErrorKind` (`User` vs `Processing`), `ErrorStage`, `ErrorCode` (`ResourceLimit`, `AdmissionRejected`, `StaleHandle`, `UnknownHandle`, `Cancelled`, ...), `ErrorLocation`, typed `#[source]` causes, and wire-serializable `Diagnostic`. |
| `input` | Magic-byte container unpacking (`load`, `load_bytes`, `load_one`, `load_one_bytes`), zero-copy `Arc<[u8]>` handoff, Zip-Slip / NTFS reserved-name path containment (`safe_join`), and `load_name_cache`. |
| `lift` | Format-dispatching `.abc` / `.hbc` SSA lifters (`LiftRequest`, `CapacityPolicy`, `RecoveryPolicy`, `lift_module`) with eager raw-buffer release and optional `BytecodeProvenance` capture. |
| `observer` | Terminal-free `PipelineObserver`, `CollectedDiagnostics`, host-owned `PoolConfig` (`8 MiB` worker stacks), and `PoolExec` (`erek_ir::exec::Executor`). |
| `preset` | Built-in `TaintPreset` (`Ohos`, `Rn`, `Rnoh`) builders and `taint.toml` configuration parser. |
| `pipeline` | One-shot terminal-free pipelines (`info`, `dis`, `asm`, `decompile`, `analyze`, `taint`, `rewrite`) with `WrittenArtifact` / `SplitWriteStats` and unified `DecompileOptions` (`NameRestoration`), `AnalyzeOptions`, and `TaintOptions`. |
| `session` | `Send + Sync` bounded-memory `Session` (`AdmissionController`, packed `(nonce, seq)` `NonZeroU64` handles, zero-relift display `SymbolOverlay` vs derived semantic snapshots, 5-way `SelectionQuery` -> `ResolvedSelection`, `O(deg)` CSR `xrefs`, `inspect_function_ir`, `search`, `module_trees`, and sync/async cancellable taint jobs). |

## 3. Key Invariants

- **Zero Cargo feature flags & zero C/C++ dependencies**: Every format (`.abc` dynamic & static ArkTS 1.2 `0.0.0.6`–`0.1.0.7`, `.hbc` `v84`–`v99`), container unpacker, IR pass, taint engine, and platform model (`ohos`, `rn`, hybrid `rnoh`) is enabled unconditionally in pure Safe Rust.
- **Zero `stdout`/`stderr` writes, zero global allocator & zero global Rayon pool**: Library code never touches process streams, never sets `#[global_allocator]`, and never calls `ThreadPoolBuilder::build_global`.
- **Bounded resident memory & lock-free execution**: `Session` drops raw `.abc`/`.hbc` buffers and decoded containers immediately after SSA lifting, tracks resident and scratch allocations via RAII `MemoryReservation`s (`u64`), and never holds internal `Mutex`es across decode, lift, decompile, search, xref, or taint execution.

## 4. Quick Start

```rust
use erek::pipeline::decompile::DecompileOptions;
use erek::pipeline::taint::TaintOptions;
use erek::session::{OpenOptions, Session};
use erek::{PoolConfig, decompile_bytes, preset, taint_bytes};

fn inspect_bundle(bytes: &[u8]) -> erek::Result<()> {
    PoolConfig::new().with_jobs(Some(4)).install(|| {
        let js = decompile_bytes(bytes, "bundle.abc", DecompileOptions::default())?;
        let opts = TaintOptions::new(preset::rnoh_preset());
        let report = taint_bytes(bytes, "bundle.abc", &opts)?;
        let _ = (js.text.len(), report.hits.len());
        Ok(())
    })?;

    let session = Session::new();
    let snap = session.open_bytes(bytes, "bundle.abc", OpenOptions::new())?;
    session.close_snapshot(snap.snapshot)?;
    Ok(())
}
```

## 5. Verification

```sh
./scripts/run-capped.sh cargo test -p erek
./scripts/run-capped.sh cargo clippy -p erek --all-targets -- -D warnings
./scripts/run-capped.sh env RUSTDOCFLAGS="-D warnings" cargo doc -p erek --no-deps
```
