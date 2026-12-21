# erek-cli

Thin command-line shell (`erek`) over the unified [`erek`](../erek) Safe Rust SDK facade for OpenHarmony ArkCompiler dynamic & ArkTS 1.2 static (`.abc`, including `0.0.0.6`–`0.1.0.7` `static_core`) and Meta Hermes / React Native (`.hbc` `v84`–`v99`) bytecode (`ADR-27`, `#125`).

## 1. Purpose, Crate Boundary & Input Contract

`erek-cli` depends on **`erek` as its sole workspace dependency** (plus `clap`, `serde`, `serde_json`, and optional default-enabled `mimalloc`), delegating all container ingestion, decoding, SSA lifting, decompilation, rewriting, static analysis, IFDS taint pipelines, and interactive MCP session queries to `erek`:

- **Terminal-only shell ([`src/lib.rs`](src/lib.rs), [`src/main.rs`](src/main.rs), [`src/cli.rs`](src/cli.rs))**: parses CLI flags via `clap`, configures a dedicated `erek::PoolConfig` Rayon worker pool (`8 MiB` stacks), routes `erek::ForensicWarning` and `erek::PhaseTiming` telemetry strictly to `stderr` via `StderrObserver`, renders human-readable or `--json` reports to `stdout` (`BrokenPipe`-safe), and maps `erek::ErekError` (`ErrorKind::User` / `ErrorKind::Processing`) onto process exit codes (`1` / `2`).
- **Magic-byte format sniffing & zero-copy `Arc<[u8]>` loading ([`src/input.rs`](src/input.rs), [`src/hbc_bridge.rs`](src/hbc_bridge.rs) → `erek::input`, `erek::lift`)**: every bytecode-consuming subcommand (`info`, `dis`, `decompile`, `rewrite`, `analyze`, `taint`) accepts standalone dynamic & ArkTS 1.2 static `.abc` (`PANDA\0\0\0`, `0.0.0.6`–`0.1.0.7`) and `.hbc` (`v84`–`v99`, even under `.bundle`/`.jsbundle`/`.js` filenames) payloads alongside OpenHarmony (`.hap`, `.hsp`, `.app`, `.hqf`, including `ets/modules_static.abc` and hybrid `ets/modules.abc` + `ets/modules_static.abc`), Android (`.apk`, `.aab`), iOS (`.ipa`), and RNOH hybrid `.hap` (`ets/modules.abc` + `resources/rawfile/bundle.harmony.js`) ZIP containers (`PK\x03\x04` / `PK\x05\x06`). Inflated and nested entries convert to `InputModule.abc: Arc<[u8]>` (`InputModule::payload()`) in `O(1)` and release the raw backing buffer immediately once decoding/lifting completes.
- **Explicit multi-module disambiguation**: single-module archives (`.hap`, `.hsp`, `.apk`, `.aab`, `.ipa`, including static-only `ets/modules_static.abc` `.hap`s) run directly; multi-module `.app` bundles, multi-bundle Android archives, hybrid ArkTS 1.1+1.2 `.hap`s (`entry` + `entry__modules_static`), and RNOH hybrid `.hap`s never pick an arbitrary module silently and require `--module <NAME>` or `--all` (for example, an RNOH hybrid `.hap` yields `entry` for `ets/modules.abc` and `entry__bundle.harmony` for `resources/rawfile/bundle.harmony.js`).
- **Path-traversal & Windows device containment**: container-supplied module names and `--split-modules` paths are sanitized deterministically into inert portable path segments via `erek::input::{sanitize_module_name, safe_join}`, rejecting traversal segments, backslashes, control/Windows-forbidden chars, trailing dots/spaces, and Windows reserved device stems (`CON`, `AUX`, `COM0`..`COM9`, `LPT0`..`LPT9`, `CONIN$`, `CONOUT$`).

## 2. Global Flags & Subcommand Reference

Global flags accepted before or after any subcommand:

- `-j <N>` / `--jobs <N>`: configure the dedicated `erek::PoolConfig` `rayon::ThreadPool` (`8 MiB` worker stacks; `--jobs 0` exits `1`).
- `--timings`: emit concise per-phase wall-clock timings (`decode`, `lift`, `extract`/`info`/`dis`/`asm`/`decompile`/`rewrite`/`analyze`/`taint`) strictly to `stderr` while keeping `stdout` byte-identical (rejected on `erek mcp`).
- `--forensic`: best-effort forensic `.abc` and `.hbc` recovery (`ExecOptions { forensic: true }` on `dis`, `decompile`, `analyze`, `taint`, and `RecoveryPolicy::Forensic` on `mcp`), emitting structured `warning:` diagnostics to `stderr` (or recording `forensic_warnings` counts inside `erek mcp` snapshot summaries while keeping `stdout` 100% pure JSON-RPC frames) and recovering healthy functions past corrupted checksums/SHA-1 footers, debug tables, or damaged bodies; rejected with exit code `1` on writer/strict subcommands (`extract`, `info`, `asm`, `rewrite`).

| Subcommand | Synopsis | Delegated `erek` Pipeline & Key Flags |
|------------|----------|---------------------------------------|
| `extract` | `erek extract <container> [-o <dir>] [--force]` | `erek::input::extract_path` — unpacks `<module>.abc` or `<module>.hbc` (plus `<module>.module.json` when present) from `.hap`/`.hsp`/`.app`/`.hqf`/`.apk`/`.aab`/`.ipa`; preflight-rejects existing targets without `--force`. |
| `info` | `erek info [--verify] [--json] [--module <name> \| --all] <input>` | `erek::pipeline::info` — reports header version (`M.m.p.b`, including static `0.0.0.6`–`0.1.0.7`, or `hbc-v84`..`hbc-v99`), file type (`dynamic`/`static`/`invalid`/`hermes`), checksum / `footer_sha1`, entity & `hbc` table counts (including V1 `v98_variant`, `obj_shape_tables`, and `string_switch_imms`), and optional full decode + Adler-32/SHA-1/instruction verification (`--verify`). |
| `dis` | `erek dis [-o <path>] [--forensic] [--module <name> \| --all] <input>` | `erek::pipeline::dis` — disassembles dynamic & static (`.language eTS`) `.abc` to pandasm `.pa` raw bytes (`ADR-11`, byte-identical to `ark_disasm`) and `.hbc` (`v84`–`v99`) to deterministic `hbcdump`-style `.hasm` text (`--all -o <dir>` writes `<module>.pa` / `<module>.hasm`). |
| `asm` | `erek asm [-o <out.abc>] [--version <M.m.p.b>] [--check] <input.pa>` | `erek::pipeline::asm` — assembles dynamic (`.language ECMAScript`, defaulting to `24.0.0.0` or `--version 9.0.0.0`–`24.0.0.0`) and static ArkTS 1.2 (`.language eTS`, defaulting to `0.1.0.7` or `--version 0.0.0.6` / `0.1.0.7`) pandasm `.pa` text into `.abc` with optional format version override and `--check` re-decode self-check. |
| `decompile` | `erek decompile [-o <path>] [--split-modules] [--arkui] [--ts] [--line-anchors] [--call-entry] [--guard-comments] [--name-cache <path>] [--forensic] [--module <name> \| --all] <input>` | `erek::pipeline::decompile` — decompiles pre-opt SSA IR to JS/TS and typed ArkTS 1.2 `.ets` (`0.0.0.6`–`0.1.0.7`, `--all -o <dir>` emitting `<module>.js` for dynamic `.abc`/`.hbc` and `<module>.ets` for static `.abc`; omitting elided compiler guard comments unless `--guard-comments` is passed), reconstructing `--merge-abc`, static ArkTS 1.2 package trees (`.ets`), and React Native Metro `__d`/`_$$_REQUIRE`/`__r` `.hbc` (`OHOS_SPLIT_POLICY` / `RN_SPLIT_POLICY`) under `--split-modules`, OpenHarmony ArkUI `@Component` / `@ComponentV2 struct` views (`--arkui`, `.abc` only), and optional `arkguard` `nameCache.json` symbol & path restoration (`--name-cache`, `.abc` only). |
| `rewrite` | `erek rewrite [-o <path>] [--opt] [--check] [--module <name> \| --all] <input>` | `erek::pipeline::rewrite` — rewrites dynamic (`9.0.0.0`–`24.0.0.0`) and static ArkTS 1.2 (`0.0.0.6`–`0.1.0.7`) `.abc` containers through `decode_lazy → lift → verify → [opt] → rewrite_file_owned → encode` (including `--all -o <dir>` across hybrid 1.1 + 1.2 `.hap` packages) and `.hbc` (`v84`–`v99`) into Hermes V1 `v99` through `decode → lift → verify → [opt] → lower_to_hbc_v99` (`--all -o <dir>` emits `<module>.abc` / `<module>.hbc`) with optional `--opt` passes and `--check` self-verification. |
| `analyze` | `erek analyze [--callgraph] [--dominators] [--pta] [--alias-rung <0\|1\|2>] [--pta-budget <steps>] [--name-cache <path>] [--forensic] [--json] [--module <name> \| --all] <input>` | `erek::pipeline::analyze` — emits IR arena summaries, call-graph resolution histograms (across dynamic `.abc`, ArkTS 1.2 static `.abc`, and `.hbc`), Metro module recovery + `OHOS_*` / `RN_*` reactive & specifier linking, adaptive Rung-2 pointer-analysis telemetry (`--pta` / `--pta-budget`), per-site targets (`--callgraph`), RPO immediate-dominator trees (`--dominators`), and optional `nameCache.json` function symbolication (`--name-cache`, `.abc` only). |
| `taint` | `erek taint [--preset ohos\|rn\|rnoh] [--config <taint.toml>] [--link-modules] [--alias-rung <0\|1\|2>] [--pta-budget <steps>] [--ifds-budget <steps>] [--name-cache <path>] [--forensic] [--json] [--module <name> \| --all] <input>` | `erek::pipeline::taint` + `erek::preset` — runs zero-clone interprocedural IFDS taint analysis across dynamic `.abc`, ArkTS 1.2 static `.abc` (`ets/modules_static.abc`), hybrid 1.1 ↔ 1.2 `.hap`s (`--all --link-modules`), and `.hbc` with built-in OpenHarmony (`--preset ohos`), React Native / Metro (`--preset rn`), and composed hybrid RNOH cross-bridge (`--preset rnoh`, `CompositePlatform` + `link_bridge_modules` linking `ets/*.abc` ↔ `resources/rawfile/*.hbc`) platform models, custom TOML configs (`--config`), budget controls, cross-module linking (`--link-modules`), and optional `nameCache.json` report symbolication (`--name-cache`, `.abc` only). |
| `mcp` | `erek mcp [--soft-memory-budget-bytes <bytes>] [--max-concurrent-jobs <N>] [--max-batch-bytes <bytes>] [-j <N>] [--forensic]` | `erek::session::Session` ([`src/mcp/`](src/mcp/mod.rs)) — runs the bounded-memory JSON-RPC 2.0 MCP server (`2024-11-05` / `2025-03-26` / `2025-06-18`) over `stdin`/`stdout` with auto-detected `16 MiB`-capped newline-delimited & LSP `Content-Length` dual framing, pure JSON-RPC `stdout`, structured `Diagnostic` (`isError: true`) domain errors, and bounded-item + UTF-8 char-safe bounded-byte pagination across all 10 tools (`erek_open`, `erek_session`, `erek_tree`, `erek_search`, `erek_decompile`, `erek_inspect_ir`, `erek_xrefs`, `erek_taint_scan`, `erek_job`, `erek_taint_trace`). |

## 3. Exit Codes, Stdio Discipline & Global Allocator

Full architecture and stream contract in [`src/lib.rs`](src/lib.rs) crate-level rustdoc:

- **`0` — Success**: primary artifacts (`.pa`, `.hasm`, `.js`/`.ts`/`.ets`, `.abc`, `.hbc`, aligned text, or `--json` object/array) are written strictly to `stdout` or `-o <path>` with zero diagnostic chatter on `stdout` (`BrokenPipe` on `stdout` exits `0` cleanly; `--timings` and `--forensic` diagnostics go exclusively to `stderr`).
- **`1` — User / Invocation Error**: invalid CLI flags (`clap` parse errors remapped from `2` to `1`, `--jobs 0`, `--forensic` on unsupported subcommands, `--arkui` or `--name-cache` on `.hbc`, conflicting `--pta` / `--pta-budget` with `--alias-rung < 2`, or unsupported `asm --version`), unreadable inputs, undisambiguated multi-module containers, existing `extract` targets without `--force`, unparseable `.pa` text, invalid `nameCache.json`, or invalid `taint.toml` / `--preset` arguments (`stderr`).
- **`2` — Tool / Processing Error**: corrupt `.abc`/`.hbc`/ZIP inputs (in strict mode), delta-form Hermes bytecode (`~HBC_MAGIC`), `decode`/`lift`/`verify`/`lower`/`encode` failures, I/O write errors, or `--verify`/`--check` failures (`stderr`; writer commands are all-or-nothing and never emit partial files).
- **Binary-only `mimalloc` (`ADR-12`)**: `erek-cli` ([`src/main.rs`](src/main.rs)) is the **only** crate in the workspace that sets `#[global_allocator]` (`mimalloc::MiMalloc`), gated behind the default-enabled `mimalloc` Cargo feature so `--no-default-features` builds with the system allocator and zero C/C++ toolchain dependencies.

## 4. Quick Start & `taint.toml` Schema

```sh
# Inspect and verify an Android React Native .apk, iOS .ipa, or OpenHarmony .app as JSON
erek info --verify --json app-release.apk
erek info --all --verify --json hybrid-rnoh.hap

# Reconstruct a React Native Metro .hbc bundle (inside an .apk) into multi-file JS sources
erek -j 8 --timings decompile app-release.apk --split-modules -o out_rn_src/

# Disassemble both .abc (.pa) and .hbc (.hasm) payloads of an RNOH hybrid .hap
erek dis hybrid-rnoh.hap --all -o out_dis/

# Rewrite dynamic/static .abc (or hybrid 1.1+1.2 / RNOH .hap) and Legacy/V1 .hbc -> Hermes V1 v99
erek rewrite app-release.apk --opt --check -o index.android.v99.hbc
erek rewrite hybrid-arkts.hap --all --opt --check -o out_arkts_rewritten/
erek rewrite hybrid-rnoh.hap --all --opt --check -o out_rewritten/

# Run React Native, OpenHarmony (1.1, static 1.2, or hybrid 1.1+1.2), or RNOH cross-bridge taint analysis
erek taint app-release.apk --preset rn --json
erek taint static-entry.hap --preset ohos --json
erek taint hybrid-arkts.hap --all --link-modules --preset ohos --json
erek taint bundle.app --all --link-modules --preset ohos --json
erek taint hybrid-rnoh.hap --all --preset rnoh --json
```

`erek taint --config <taint.toml>` delegates to `erek::preset::parse_taint_toml` ([`src/taint_config.rs`](src/taint_config.rs)), parsing a strict (`#[serde(deny_unknown_fields)]`) TOML document into `erek::taint::TaintConfig` (combine with `--preset ohos` / `--preset rn` / `--preset rnoh` or `preset = "ohos" | "rn" | "rnoh"`):

```toml
# preset = "ohos"     # or "rn" / "rnoh"
builtin_summaries = true
seed_all_functions = true
follow_returns_past_seeds = true
native_identity = true
lifecycle_harness = true  # (aliases: ohos_lifecycle, rn_lifecycle)
max_field_chain = 5
alias_rung = 2            # 0 = local def-chain, 1 = demand alias, 2 = k=1 Andersen PTA
# pta_step_budget = 250000
# ifds_step_budget = 500000
```

## 5. Verification

```sh
./scripts/run-capped.sh cargo test -p erek-cli --locked
./scripts/run-capped.sh cargo test -p erek-cli --no-default-features --locked
./scripts/run-capped.sh cargo clippy -p erek-cli --no-deps --all-targets -- -D warnings
```
