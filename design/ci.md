# Continuous Integration & Verification Architecture

`erek` combines fast, zero-container local/cloud workspace verification (`scripts/test-local.sh` + `scripts/fetch-corpus.sh`) with a tiered GitHub Actions CI pipeline (`.github/workflows/ci.yml`), external automated oracle artifacts ([`erek-rs/erek-oracles`](https://github.com/erek-rs/erek-oracles)), and isolated private scale benchmarks (`erek-rs/erek-private-bench`).

---

## 1. Local & Cloud-Dev Zero-Container Workflow

Local and cloud developer machines **never** require or invoke Docker / OrbStack:

| Mode | Command | What Runs |
| :--- | :--- | :--- |
| **Hydrate** | `./scripts/fetch-corpus.sh {corpus\|wild\|both\|hbc\|hermes-cli\|hbc-all\|static\|static-cli\|static-all\|private}` | Downloads SHA-256-locked Release tarballs defined in [`oracles.lock.toml`](../oracles.lock.toml) directly over HTTPS with zero Docker |
| **Capped Exec** | `./scripts/run-capped.sh <cmd...>` | Enforces shared `erek.slice` (`MemoryHigh=28G`, `MemoryMax=32G`, `MemorySwapMax=0`) on shared Linux/PVE dev hosts |
| **Quick** | `./scripts/test-local.sh quick` | `cargo fmt --check`, `cargo clippy --workspace --all-targets`, and hermetic L1 workspace tests (`< 5s` incremental) |
| **Full (L1)** | `./scripts/test-local.sh full` | `fmt`, `clippy --all-targets`, `--no-default-features`, `cargo doc -D warnings`, `vendor-gen.py verify` (incl. Hermes ISA codegen check, pure Python, zero Ruby), and all synthetic L1 workspace tests (`< 10s`) |
| **Oracle (`.abc`)** | `./scripts/test-local.sh oracle` | Optional C++17 differential reader/writer/ISA oracle workspace (`oracles/abc-cpp`) + `7,435`-fixture corpus-wide C++ validation |
| **Oracle (`.hbc`)** | `./scripts/test-local.sh hbc-oracle` | Unified `tests/hbc-pipeline` against host-native Hermes CLI (`v84`/`v89`/`v96`/`v98`/`v99` `hermesc`, `hermes`, `hbcdump`): `hermes_file_oracle`, `hermes_lift_oracle`, `hermes_lower_oracle`, `6,833`-row `hbc_dream_gate`, and `hbc_v99_rewrite_vm_gate` (`7,706` `.hbc` fixtures, zero Docker) |
| **Oracle (`static_core`)** | `./scripts/test-local.sh static-oracle` | Isolated `tests/static-pipeline` against host-native OpenHarmony `static_core` `0.1.0.7` CLI (`ets2panda`, `ark`, `ark_disasm`, `ark_verifier` + `etsstdlib.abc`): `static_corpus_offline_gate`, `static_dream_gate`, `static_asm_gate`, `static_rewrite_gate` (incl. `11,470`-fn `etsstdlib.abc` rewrite & VM boot), and `static_hybrid_hap_taint_gate` (`#69`, `#137`, zero Docker; `.github/workflows/static-core-oracle.yml`) |
| **Corpus (L2)** | `./scripts/test-local.sh corpus` | Host-native `#[ignore]` corpus suites (`file-isa`, `hap-file`, fused `lift-analysis`, `lift-taint`, `merge-abc`, `lift-lower`, `lift-decompile` incl. `wild_gate_offline`, and `hbc-pipeline` offline gates) |
| **All** | `./scripts/test-local.sh all` | `full` + `corpus` |

---

## 2. External Oracles & Lock Discipline

- **`oracles.lock.toml`**: Single root lockfile pinning the `ghcr.io/erek-rs/oracle-abc@sha256:...` container digest and SHA-256 checksums of `ark-toolchain-ohos-*-linux-x64.tar.zst` (`toolchain-ohos-7.0`), `corpus-abc-*.tar.zst`, `wild-haps-*.tar.zst`, `hermes-cli-linux-x64-*.tar.zst` (`toolchain-hermes-v2`), `corpus-hbc-*.tar.zst` (`corpus-hbc-v2`), `static-core-cli-linux-x64-*.tar.zst` (`toolchain-static-v1`), and `corpus-static-*.tar.zst` (`corpus-static-v2`) published on `erek-rs/erek-oracles` GitHub Releases. Unpinned `:latest` tags are banned.
- **Co-located Probe Sources**: Taint probe JS sources (`tests/lift-taint/probes_src/`) and `yield*` fixtures (`tests/lift-decompile/yield_star_src/`) live in-repo alongside `probes_annotations.json`, verified in L1 by `probe_sources_match_annotations_lines`.
- **Private Commercial Benchmarks (`erek-rs/erek-private-bench`)**: Closed-source commercial bundles (`modules.abc`) live strictly in private Release assets and execute in private scheduled/dispatched workflows so proprietary symbols never appear in public CI logs, while `wild_haps_public_ohos_taint_scale_gate` enforces multi-megabyte `--merge-abc` PTA/IFDS scale on every public PR.

---

## 3. GitHub Actions CI Topology (`.github/workflows/ci.yml`)

All CI triggers are 100% automatic (`pull_request`, `push` to `main`, daily `schedule`, and `workflow_dispatch`) — **never** manual PR labels. Tier 1, Tier 2, and `corpus-build` launch concurrently at `t = 0` without false upstream serialization.

### Scope Detection (`1` instant job)
- **`changes`** (`< 5s`, zero Rust setup): Diffs PR paths against `.cargo/`, `vendor/`, `oracles/abc-cpp/`, `bindings/`, `erek-cli/`, `erek-abc-ir/`, `erek-hbc-ir/`, `Cargo.lock`, and `.github/workflows/ci.yml` to trigger `asan-ubsan` and `tsan` automatically whenever FFI, C++ oracle, Rayon lifter/lowerer, or dependency surfaces change (always `true` on `main`, nightly `schedule`, and `workflow_dispatch`).

### Tier 1 — Parallel Static, Packaging & MSRV Gates (`3` jobs at `t = 0`, every PR)
1. **`lint`**: `cargo fmt` (workspace + `oracles/abc-cpp`), `cargo clippy --workspace --all-targets --locked -D warnings`, `--no-default-features` workspace & `erek-model-ohos` / `erek-model-rn` capability-feature checks, `oracles/abc-cpp` clippy, `cargo doc -D warnings`, and `python3 scripts/vendor-gen.py verify` (ArkCompiler + Hermes ISA codegen).
2. **`deny`**: `cargo-deny` license & advisory audit.
3. **`release-readiness`**: MSRV `1.88` check (`default` + `--no-default-features`), `cargo package --locked --no-verify` across all **13 publishable library crates** (`erek-pkg`, `erek-abc`, `erek-hbc`, `erek-ir`, `erek-abc-ir`, `erek-hbc-ir`, `erek-opt`, `erek-decompile`, `erek-analysis`, `erek-taint`, `erek-model-ohos`, `erek-model-rn`, `erek`), `cargo build --profile dist -p erek-cli --locked` (`lto = "fat"`, `codegen-units = 1`), and `bindings/erek-py` `fmt` + `clippy` + `abi3-py39` wheel build + `pytest` suite (`bindings/erek-py/tests/test_erek_py.py`).

### Tier 2 — Cross-OS & 32-Bit Compatibility (`5` fast PR lanes at `t = 0` + `4` extended lanes)
- **PR Core (`build`, `cargo nextest`)**: `ubuntu-22.04-x64` (plus targeted `--doc`, `--no-default-features`, and `oracles/abc-cpp` L1 tests), `ubuntu-22.04-arm64`, `macos-arm64`, `windows-2022-x64` (MSVC), and `i686-unknown-linux-gnu` (32-bit pointer-width guard).
- **Extended (`build-extended`, automatic on `main` / nightly `schedule` / `workflow_dispatch`)**: `macos-15-intel`, `windows-11-arm64`, `i686-pc-windows-msvc`, and `armv7-unknown-linux-gnueabihf` (`qemu-arm`).

### Tier 3 — Compile-Once Corpus & VM Oracle Shards (`1` builder at `t = 0` + `5` shards, every PR)
- **`corpus-build`**: Compiles all release integration binaries **once** into `tier3.tar.zst` (`erek-workspace`) and `tier3-abc-cpp.tar.zst` (`abc-cpp-oracle`) via `cargo nextest archive --release --locked`.
- **`abc-offline`** *(HTTPS tarballs, zero Docker)*: `file-isa`, `hap-file`, and `abc-cpp-oracle` `7,435`-fixture C++17 reader/writer differential (`EREK_REQUIRE_FIXTURES=1`).
- **`abc-analysis`** *(HTTPS tarballs, zero Docker)*: Fused `lift-analysis` (incl. `81,609`-function `verify_module` + callgraph/DomTree), `lift-taint` compiled & OHOS probes, and `wild_haps_public_ohos_taint_scale_gate`.
- **`abc-vm`** *(Docker `oracle-abc`)*: `--merge-abc` e2e oracle (`12.0.6.0`–`24.0.0.0`), `v2lift`/`v2opt`/`v2inline` `ark_js_vm` behavioral equivalence (`1,536/1,536`), and `test262` VM rewrite oracle (`3,533` rows).
- **`abc-dream`** *(Docker `oracle-abc` + `.config/nextest.toml` group isolation)*: Core-25 `wild-gate` (incl. `wild_gate_full` `es2abc` recompile + `wild_gate_red_proof_es2abc_rejection`, `27/65,530` = `0.041%` fallbacks), `1,535/1,536` corpus dream gate, `3,528/3,533` `test262` dream gate, Stage A/B gates, and single-process batched Node syntax/runtime checks.
- **`hbc-oracle`** *(HTTPS `toolchain-hermes-v2` + `corpus-hbc-v2`, zero Docker)*: Unified `hbc-pipeline` executing `hermes_file_oracle`, `hermes_lift_oracle`, `hermes_lower_oracle`, `7,706`-fixture `hbc_corpus_offline_gate`, `hbc_v99_rewrite_vm_gate`, and `6,833`-row live `hermesc`/`hermes` `hbc_dream_gate` across `v84`, `v89`, `v96`, `v98`, and `v99`.

### Tier 4 — Automatic FFI Sanitizers & Scheduled/Main Coverage
- **`asan-ubsan` & `tsan`** *(automatic when `changes.outputs.ffi_changed == 'true'`, plus `main` / nightly / `workflow_dispatch`)*: Nightly Clang + Rust `-Zbuild-std` Address/UB sanitizers on `oracles/abc-cpp` C++17 FFI and `erek-cli`, plus ThreadSanitizer across `oracles/abc-cpp` FFI boundaries and multi-threaded Rayon pipelines (`erek-abc-ir`, `erek-hbc-ir`, `erek-cli`).
- **`coverage` (`3` parallel Codecov-flagged lanes on `main` / nightly / `workflow_dispatch`)**: `front` (`pkg` + `abc` + `hbc` + `abc-ir` + `hbc-ir`), `middle` (`ir` + `opt` + `analysis` + `taint` + `model-ohos` + `model-rn`), and `decompile-cli` (`decompile` + `cli` + `erek`), merging automatically via Codecov `flags`.

### Dependency Caching Policy
- `Swatinem/rust-cache@v2` is enabled on standard build lanes with **`save-if: ${{ github.ref == 'refs/heads/main' }}`** so `main` warms clean dependency caches while PRs read without evicting the 10 GB cache quota. Coverage and sanitizer jobs remain uncached.

---

## 4. Self-Cleaning Divergence Ledgers

The JSON ledgers in `scripts/` (`pandasm-dis-divergences.json`, `pandasm-asm-divergences.json`, `test262-vm-divergences.json`, `dream-gate-divergences.json`, `test262-dream-divergences.json`, `wild-dream-divergences.json`, `hbc-dream-divergences.json`, `static-dream-divergences.json`) fail CI in **both** directions: regressions fail as undocumented divergences, and fixed entries fail as stale rows until deleted.

---

## 5. Automated Cross-Platform Release Pipeline (`.github/workflows/release.yml`)

Tag pushes matching `v*` (plus manual dry-run `workflow_dispatch`) trigger `.github/workflows/release.yml`:
1. **`verify-version`**: Enforces exact version agreement across the Git tag (`vX.Y.Z`), `[workspace.package].version` + `[workspace.dependencies]` in `Cargo.toml`, `bindings/erek-py/Cargo.toml`, `bindings/erek-py/pyproject.toml`, and `oracles/abc-cpp/Cargo.toml`, verifies `vendor-gen.py verify`, and checks `cargo package --locked --no-verify` across all 13 publishable library crates.
2. **`cli-dist`**: Builds native `[profile.dist]` (`lto = "fat"`, `codegen-units = 1`, `mimalloc`) `erek` binaries across 6 targets (`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `x86_64-apple-darwin`, `aarch64-apple-darwin`, `x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc`), smoke-tests `erek --version`, and packages `.tar.gz` / `.zip` distribution archives bundling `LICENSE` and `README.md`.
3. **`python-wheels`**: Builds and smoke-tests `bindings/erek-py` PyO3 `abi3-py39` wheels across Linux (`manylinux` `x86_64` & `aarch64`), macOS (`x86_64` & `aarch64`), and Windows (`x64` & `arm64`).
4. **`github-release`**: Computes `SHA256SUMS.txt` over all CLI archives and Python wheels, uploads the consolidated release bundle, and on `refs/tags/v*` publishes the GitHub Release with generated release notes (`prerelease` auto-detected for `-*` pre-release tags; `permissions: contents: write` scoped strictly to this job).
5. **`publish-pypi` & `publish-crates-io` (Tokenless OIDC Trusted Publishing)**:
   - **`publish-pypi`** (`environment: pypi`, `permissions: { contents: read, id-token: write }`): Verifies `SHA256SUMS.txt` over all 6 `cp39-abi3` wheels and publishes to [`pypi.org/project/erek`](https://pypi.org/project/erek/) via `pypa/gh-action-pypi-publish@release/v1` (`skip-existing: true`, PEP 740 attestations; Trusted Publisher coordinates: `Owner = erek-rs`, `Repository = erek`, `Workflow = release.yml`, `Environment = pypi`).
   - **`publish-crates-io`** (`environment: crates-io`, `permissions: { contents: read, id-token: write }`): Exchanges a short-lived OIDC token via `rust-lang/crates-io-auth-action@v1` and idempotently publishes all 13 library crates in acyclic `normal ∪ dev` topological order (`erek-pkg` → `erek-abc` → `erek-hbc` → `erek-ir` → `erek-abc-ir` → `erek-decompile` → `erek-hbc-ir` → `erek-opt` → `erek-analysis` → `erek-taint` → `erek-model-ohos` → `erek-model-rn` → `erek`; Trusted Publisher coordinates: `Owner = erek-rs`, `Repository = erek`, `Workflow = release.yml`, `Environment = crates-io`).
   - Both OIDC publish jobs also accept manual `workflow_dispatch` backfill inputs (`publish_release_tag`, `publish_pypi`, `publish_crates_io`) to publish or retry an existing GitHub Release tag without rebuilding binaries.
