# ISA & Format Version Compatibility

ArkCompiler `.abc` files carry a 4-byte format version tuple `M.m.p.b` in the container header. `erek` supports both dynamic ECMAScript/ArkTS 1.1 versions across OpenHarmony 3.2 through 7.0 (`0.0.0.2` and `9.0.0.0`–`24.0.0.0`) and static ArkTS 1.2 (`0.0.0.6`–`0.1.0.7`, plus `0.0.0.5` classification/inspection; `#36`, `#137`).

---

## 1. Dynamic ISA Stability (`9.0.0.0` – `24.0.0.0`)

Across modern dynamic versions (`9.0.0.0`, `11.0.2.0`, `12.0.2.0`, `12.0.6.0`, `13.0.1.0`, `24.0.0.0`):
1. **Additive Opcode Evolution**: Existing opcode byte assignments and operand layouts remain backward-compatible across `9.0.0.0` → `24.0.0.0`; newer SDK releases add prefixed extensions (e.g., `callruntime.*` sendable/lazy-module ops) without renumbering prior opcodes.
2. **Container Layout Differences Live in `erek-abc`**: Version differences between `9.0.0.0`/`12.x` and `13.x`/`24.0.0.0` reside in the `.abc` container header and record conventions (e.g., header literal-array index table removal in `13.0.1.0+`, `--merge-abc` per-record `moduleRecordIdx`/`scopeNames` fields, and es2panda `#*#` internal method name mangling in `12.0.6.0+`), handled transparently in `erek-abc` and `erek-abc-ir`.
3. **Output Version Selection**: `erek_abc::Builder::set_file_version` delegates directly to vendored `GetVersionByApi` / `api_version_map` so emitted `.abc` headers match upstream `es2abc` byte-for-byte.

---

## 2. Legacy Pre-Freeze Format (`0.0.0.2`)

Early OpenHarmony 3.2 / 4.0 system applications carry header version `0.0.0.2`, which predates the `9.0.0.0` opcode freeze and uses a distinct `ecma.*` prefixed opcode numbering plus a file-end global literal-array offset table:
- **Decode & Analysis**: `erek_abc::decode` automatically dispatches `0.0.0.2` methods through `erek_abc::isa::decode_legacy` and resolves global literal-array indices into `MethodBody::entity_offsets`, allowing `erek-abc-ir`, `erek-analysis`, `erek-taint`, `erek-decompile`, and `erek dis` to operate seamlessly across all legacy wild `.hap` packages (`ADR-08`).
- **Write Boundary**: Upstream `libpandafile`'s writer does not emit `0.0.0.2` containers; `erek_abc::encode` returns `Error::UnsupportedOutputVersion(0.0.0.2)` unless lowered onto a modern target version (`9.0.0.0`–`24.0.0.0`).

---

## 3. Static ArkTS 1.2 Format (`0.0.0.5`–`0.1.0.7`, `#36` & `#137`)

ArkTS 1.2 (`ets2panda` / `static_core`) emits statically typed Panda bytecode under `64B` (`0.0.0.5`, `0.0.0.6`) and `72B` (`0.1.0.7`, adding `export_table` metadata) headers ([`static-core.md`](static-core.md)):
- Uses typed register/accumulator instructions (`lda.str`, `ldai.64`, `call.short` / `call.virt`, `ets.*`, typed array/object ops) with `FrameAbi::for_static_arkts` (`H = 0` on `static` methods, `H = 1` on instance methods/constructors).
- Fully supported end-to-end across `0.0.0.6`–`0.1.0.7` (`decode`, `encode`, `.language eTS` `dis` & `asm`, `lift`, `verify_module`, fixed-width `erek-opt` folding, width-typed `erek-abc-ir` `lower`/`rewrite`, CHA/PTA `analyze`, `ESValue`/`ANI` 1.1↔1.2 `taint`, and typed `.ets` / `--arkui` `decompile`), while legacy pre-quickened `0.0.0.5` headers are classified in `erek info` and explicitly rejected for full decode/rewrite.
