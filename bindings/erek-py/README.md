# `erek` — Python Bindings for EREK

**EREK** (**E**CMAScript **R**everse **E**ngineering **K**it) is a memory-safe, zero-recursion Rust framework for inspecting, disassembling, assembling, optimizing, rewriting, statically analyzing, and decompiling precompiled mobile JavaScript / TypeScript / ArkTS bytecodes (**OpenHarmony ArkCompiler `.abc`** dynamic & ArkTS 1.2 static `0.0.0.6`–`0.1.0.7`, and **Meta Hermes `.hbc` `v84`–`v99`**) and application packages (`.hap`, `.hsp`, `.app`, `.hqf`, `.apk`, `.aab`, `.ipa`, and hybrid RNOH bundles).

Built on PyO3 (`abi3-py39`), a single prebuilt wheel runs across Python `3.9+` on Linux, macOS, and Windows while releasing the Python GIL across multi-threaded Rayon pipelines.

## Installation

```bash
pip install erek
```

## Quick Start

```python
import erek

# 1. Classify raw payload bytes by wire magic (never relies on file extensions)
info = erek.classify_payload(b"PANDA\x00\x00\x00\x11\x22\x33\x44\x0c\x00\x06\x00" + b"\x00" * 44)
# -> {'kind': 'abc', 'version': '12.0.6.0'}

# 2. Extract magic-verified .abc and .hbc modules from any .hap/.app/.apk/.aab/.ipa archive
with open("entry.hap", "rb") as f:
    pkg_bytes = f.read()
for mod in erek.extract_pkg_modules(pkg_bytes):
    print(mod["container_path"], mod["entry_name"], mod["bytecode_kind"], len(mod["data"]))

# 3. Assemble dynamic (.language ECMAScript) or static ArkTS 1.2 (.language eTS) .pa bytes,
#    optimize & rewrite bytecode, decompile to JS/TS/ArkTS, or run IFDS taint analysis
abc_bytes = erek.assemble_pa(
    b".language eTS\n"
    b".record ETSGLOBAL <ets.abstract, access.record=public> {}\n"
    b".function i32 ETSGLOBAL.add() <static, access.function=public> {\n"
    b"    ldai 19\n"
    b"    sta v0\n"
    b"    ldai 23\n"
    b"    add2 v0\n"
    b"    return\n"
    b"}\n",
    check=True,
)
rewritten = erek.rewrite_bytes(abc_bytes, optimize=True, check=True)
decompiled = erek.decompile_bytes(rewritten["data"], "add.abc")
taint = erek.taint_bytes(pkg_bytes, "entry.hap", preset="ohos")
```

## Exported Functions

- **Low-level magic, archive & ISA primitives**: `classify_payload`, `inspect_zip_entries`, `extract_abc_modules`, `extract_pkg_modules`, `decode_abc_bytecode` (`legacy`, `static_isa`), `decode_hbc_bytecode`
- **GIL-releasing SDK pipelines**: `info_bytes`, `disassemble_bytes`, `assemble_pa`, `decompile_bytes` (`split_modules`, `arkui`, `ts`, `name_cache`, `guard_comments`), `analyze_bytes` (`callgraph`, `dominators`, `alias_rung`, `pta_budget`, `name_cache`), `taint_bytes` (`preset="ohos" | "rn" | "rnoh"`, `config_toml`, `alias_rung`, `pta_budget`, `ifds_budget`, `name_cache`), `rewrite_bytes` (`optimize`, `check`)

## Links

- **Repository**: <https://github.com/erek-rs/erek>
- **License**: Apache-2.0
