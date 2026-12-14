# ISA & Bytecode Layer (`erek-abc::isa`, `erek-hbc::isa`, `oracles/abc-cpp`)

The ISA layer provides safe, deterministic, table-driven decoding, encoding, operand inspection, and branch/entity relocation for both **OpenHarmony ArkCompiler (`.abc`: `erek_abc::isa`, dynamic & static `0.0.0.6`–`0.1.0.7`)** and **Meta Hermes (`.hbc`: `erek_hbc::isa`, `v84`–`v99`)** bytecode streams (`ADR-25`, `ADR-26` §2, `ADR-27`).

---

## 1. ArkCompiler `.abc` ISA (`erek_abc::isa`, `oracles/abc-cpp/erek-abc-isa-sys`)

- **Authoritative Upstream Source**: Dynamic opcode definitions, instruction formats, prefixes (`wide.*`, `deprecated.*`, `callruntime.*`, `throw.*`), `0.0.0.2` translator tables, and property/exception flags derive directly from `vendor/arkcompiler_runtime_core/isa/isa.yaml` and `file_format_version.h`, while static ArkTS 1.2 (`0.0.0.5`–`0.1.0.7`) opcodes and `ets.*` plugin extensions derive from `vendor/static_core/` via `python3 scripts/vendor-gen.py codegen` (`vendor-sync.md`).
- **Hermetic Pre-Generated Tables**: Pre-generated C++ headers (`vendor/generated/`, `oracles/abc-cpp/erek-abc-isa-sys/bridge/generated/`) and pure-Rust ISA codec/classification/version tables (`erek-abc/src/isa/generated/`) are checked into Git and verified byte-for-byte in Tier-1 CI (`vendor-verify`), requiring zero Ruby or `bindgen`/`libclang` during `cargo build`.
- **100% Pure-Rust Runtime + Isolated C++ Differential Oracle**:
  - `erek-abc` enforces `#![forbid(unsafe_code)]` with zero internal workspace dependencies, generating `const fn` instruction classification (`BytecodeFlags`, `ExceptionType`, `StaticBytecodeFlags`, `StaticExceptionType`), modern `24.0.0.0` `decode`, `0.0.0.2` `decode_legacy`, static `0.0.0.5`–`0.1.0.7` `decode_static` / `encode_static`, `.abc` `Version` queries, `(byte_offset, byte_width)` entity-ID slot lookup, and `classify_for_encode` format-selection & jump-inversion tables directly from vendored YAML specs.
  - `oracles/abc-cpp/erek-abc-isa-sys` (`isa_bridge.cpp`, isolated in the excluded `oracles/abc-cpp/` workspace) wraps upstream `file_format_version.cpp`, `BytecodeInst`, and `BytecodeEmitter` C99 entrypoints as an automated **differential test oracle** verifying bit-for-bit parity across all `0..=0xFFFF` opcode values.

---

## 2. Safe Rust API (`erek_abc::isa`)

- **`Bytecode` & `StaticBytecode` Enums**: Strongly typed `Copy + Eq + Hash` instruction representations (`Reg`, `Imm`, `EntityId`, `Label`) covering all modern dynamic opcodes (`9.0.0.0`–`24.0.0.0`) and all `308` static ArkTS 1.2 opcodes (`0.0.0.5`–`0.1.0.7`), with stack-allocated inline operand accessors (`entity_operands_inline`, `operands_inline`) for zero-allocation hot loops.
- **Modern, Legacy & Static Decoders (100% Safe Rust)**:
  - `erek_abc::isa::decode(&[u8])`: Pure-Rust table-driven decoder for modern `9.0.0.0`–`24.0.0.0` instruction streams, returning `(Bytecode, byte_offset)` pairs and resolving PC-relative jump offsets into instruction-index `Label`s via binary search.
  - `erek_abc::isa::decode_legacy(&[u8])`: Pure-Rust table-driven translator for legacy `0.0.0.2` (OpenHarmony 3.0/3.1) instruction streams (`src/isa/generated/legacy_table.rs`) into canonical `Bytecode` variants (`ADR-08`).
  - `erek_abc::isa::decode_static(&[u8])`: Pure-Rust table-driven decoder for static ArkTS 1.2 (`0.0.0.5`–`0.1.0.7`) instruction streams ([`static-core.md`](static-core.md) §2).
- **Linear Branch-Relaxation Encoder & Zero-Alloc Relocation (100% Safe Rust)**:
  - `erek_abc::isa::encode(&[Bytecode])` & `encode_static(&[StaticBytecode])`: Deterministic (`N20`), zero-FFI encoders using Fenwick-tree (`O(N + J log N)`) monotone branch relaxation. Automatically select minimal operand widths, widen jumps (`imm8` → `imm16` → `imm32`), and synthesize inverted-condition short jump + `jmp.32` trampolines when displacements exceed `±32 KiB`, returning exact logical instruction byte offsets in a single pass.
  - `erek_abc::isa::relocate_entity_id` & `relocate_static_entity_id`: Pure-Rust zero-allocation in-place patchers for `8`/`16`/`32`-bit entity-ID operands (`StringId`, `MethodId`, `LiteralArrayId`, `TypeId`, `FieldId`) after final `IndexSection` slots are assigned.

---

## 3. Hermes Legacy & V1 `.hbc` ISA (`erek_hbc::isa`, `v84`–`v99`)

- **Verbatim Upstream Defs + Overlay Verification (`vendor/hermes/v{84,85,89,90,94,96,98,99}/`)**: Generated via `python3 scripts/vendor-gen.py codegen` (`scripts/hermes_codegen.py`) from upstream MIT `BytecodeList.def`, `Builtins.def`, and `erek-hbc/spec/overlay.toml` (`#![forbid(unsafe_code)]`, zero workspace dependencies).
- **Width-Erased `HbcOp` (`202` variants), `RawMnemonic` (`#[repr(u16)]`, `264` mnemonics) & `HbcBuiltin` (`66` builtins)**: Decodes and encodes `v84`, `v85`, `v89`, `v90`, `v94`, `v96`, `v98`, and `v99` opcode streams (`raw_opcode: u8` side-band preserved for `.hasm` disassembly), including Hermes V1 lexical environments (`CreateFunctionEnvironment`, `CreateEnvironmentV98`, `CreateInnerEnvironment`, `LoadParentNoTraps`), shape-backed literals (`NewObjectWithBufferV98`), private brands (`PrivateIsIn`), fused conditional branches (`JmpBuiltinIs[Not]`, `JmpTypeOfIs`), and `SHLocals` caller frame layout (`CALLER_EXTRA_REGISTERS_AT_END_V98 = 7`, `call_this_reg_for`, `call_arg_reg_for`).
- **File-Aligned `SwitchImm` / `UIntSwitchImm` / `StringSwitchImm` & Fenwick Branch Relaxation**: Resolves `4`-byte file-aligned `SwitchImm` / `UIntSwitchImm` dense integer jump tables and `StringSwitchImm` `8`-byte `(StringId, i32)` jump tables via `CodeSlice { code, tail, base_align_mod4 }` (enforcing per-switch `MAX_SWITCH_CASES = 65,536` and per-function `MAX_FUNC_SWITCH_CASES = 262,144` DoS bounds) and relaxes `Addr8 ↔ Addr32` PC-relative jumps monotonically.
