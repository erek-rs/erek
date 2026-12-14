# erek-abc

100% pure Safe Rust (`#![forbid(unsafe_code)]`) ArkCompiler bytecode (`.abc`) ISA, container reader/writer, and `pandasm` `.pa` assembler/disassembler.

## Purpose & Layering Contract

`erek-abc` is a zero-workspace-dependency leaf crate (`ADR-27`, `#125`) with **zero internal workspace dependencies across `[dependencies]`, `[dev-dependencies]`, and `[build-dependencies]`**, and **zero C/C++ FFI dependencies** (differential C++ `libpandafile` / `ItemContainer` / `bytecode_emitter` oracle suites are isolated in [`../oracles/abc-cpp/`](../oracles/abc-cpp/) and run via `./scripts/test-local.sh oracle`), sitting below `erek-abc-ir`, `erek`, and `erek-cli`:

- **Bytecode ISA (`erek_abc::isa`)**: Pre-generated modern (`9.0.0.0`..`24.0.0.0`) and legacy (`0.0.0.2`) instruction decoders (`isa::decode`, `isa::decode_for`, `isa::decode_legacy`), deterministic Fenwick-tree branch-relaxing encoder with inverted-condition far-jump trampolines (`isa::encode`), zero-allocation in-place entity operand relocation (`isa::relocate_entity_id`), typed `Bytecode` / `insn::*` constructors, and `Version` / HarmonyOS API-level mapping tables.
- **Container Reader & Writer (`erek_abc`)**: Zero-copy `.abc` container reader (`decode`, `decode_arc`, `decode_lazy`, `decode_with_options`, `DecodeMode::{Strict, Forensic}`, low-RSS `inspect_summary`), Adler-32 header validator, bounded pure-Rust DWARF/LNP debug decoder and multi-row encoder, flat-arena `StringPool`, deterministic layout/index/deduplication writer (`ItemContainer` + lock-free `Send + Sync` `Builder` for dynamic `.abc` and `StaticAbcBuilder` for ArkTS 1.2 / `static_core` `0.0.0.6` / `0.1.0.7`), and offset-relocating semantic `File -> Vec<u8>` re-encoder (`encode`, `encode_with_options`) across both `Dialect::DynamicModern` and `Dialect::Static`.
- **Pandasm Text Disassembler & Assembler (`erek_abc::pandasm`)**: Streaming `ark_disasm`-compatible `.pa` text emitter (`pandasm::emit_file`, `pandasm::emit_file_to_writer`) and `.pa` text assembler (`pandasm::parse_file`, `pandasm::parse_file_with_version`) supporting both dynamic (`.language ECMAScript` / `JavaScript` / `TypeScript` / `ArkTS`) and static ArkTS 1.2 (`.language eTS` / `PandaAssembly` / `ECMAScript`) assembly.

## Architecture / Module Map

| Module | Public Surface | Responsibility |
|--------|----------------|----------------|
| `src/isa/` (`mod.rs`, `decoder.rs`, `legacy.rs`, `emitter.rs`, `relocation.rs`, `version.rs`, `generated/*`) | `isa::{decode, decode_for, decode_legacy, decode_static, encode, encode_static, relocate_entity_id, relocate_static_entity_id, static_entity_id_slot, DecodeError, EncodeError, RelocationError}` + root re-exports `Bytecode`, `BytecodeFlags`, `EntityId`, `EntityKind`, `ExceptionType`, `Imm`, `Label`, `MIN_PREFIX_OPCODE`, `ModernDecodeFault`, `Operand`, `Reg`, `StaticBytecode`, `StaticBytecodeFlags`, `StaticEntityKind`, `StaticExceptionType`, `StaticOperand`, `Version`, `insn`, `static_insn` | Pure Safe Rust dynamic (`9.0.0.0`..`24.0.0.0` + legacy `0.0.0.2`) and isolated ArkTS 1.2 / `static_core` (`0.0.0.5` / `0.0.0.6` / `0.1.0.7`) bytecode instruction codecs, Szymanski/Fenwick monotone branch relaxation, in-place entity patching, and format version tables |
| `src/lib.rs`, `src/model.rs` | `File`, `FileType`, `Class`, `Method`, `MethodBody`, `MethodCode`, `MethodSpan`, `MethodEntities`, `StaticMethodCode`, `StaticCodeStorage`, `StaticMethodSpan`, `StaticMethodEntities`, `StaticEntityRef`, `Field`, `FieldValue`, `EntityRef`, `MethodIdx`, `FieldIdx`, `LiteralArrayIdx`, `Annotation*` | Core owned container model (`File::dialect()`, `File::static_quickened_flag`, `File::static_exported_classes`, `File::static_export_metadata`, `File::is_static_region_only_class`), dual-mode eager vs. zero-copy dynamic and static method bodies (`MethodBody::bytecodes()`, `MethodBody::static_bytecodes()`, `MethodBody::static_entities()`, `MethodBody::insn_count()`), compact sorted entity tables, and lookup helpers |
| `src/file.rs`, `src/decode/` (`mod.rs`, `items.rs`, `summary.rs`) | `decode`, `decode_arc`, `decode_lazy`, `decode_with_options`, `DecodeMode`, `DecodeOptions`, `DecodeDiagnostic`, `DecodeDiagnostics`, `inspect_summary`, `inspect_summary_zeropadded`, `inspect_exported_classes`, `inspect_export_metadata`, `file_type`, `adler32_abc`, `validate_checksum`, `FileSummary`, `VerifySummary` | Pure Safe Rust `.abc` container reader across dynamic (`0.0.0.2`, `0.0.0.3`, `9.0.0.0`..`24.0.0.0`, 60B header) and static (`0.0.0.5` 64B header classification, `0.0.0.6` / `0.1.0.7` 72B decoding & unaligned export metadata), foreign item attachment, multi-`IndexHeader` region resolution, and SipHash-keyed `SummaryStrings` streaming inspection |
| `src/encode/` (`mod.rs`, `static_encode.rs`, `builder.rs`, `container.rs`) | `encode`, `encode_with_options`, `EncodeOptions`, `Builder`, `CodeEntity`, `CatchBlockDef`, `AnnotationElemDef`, `AnnotationElemDefEx`, `AnnotationElemValue`, `ModuleRecordDef` | Pure Safe Rust dynamic (`9.0.0.0`..`24.0.0.0`) and static (`0.0.0.6`..`0.1.0.7`, `#137`) `.abc` binary container writers: upstream-parity `ItemContainer` layout/index-splitting/deduplication/serialization engine (`MAX_INDEX_16 = 65,534`), lock-free `Send + Sync` handle-based `Builder`, and dialect-dispatched semantic `File -> Vec<u8>` re-encoder |
| `src/static_builder.rs` | `StaticAbcBuilder`, `static_builder::{StaticStringId, StaticClassId, StaticProtoId, StaticFieldId, StaticMethodId, StaticLiteralArrayId, StaticAnnotationId, StaticType, StaticFieldInit, StaticLiteralElem, StaticTypedArray, StaticAnnotationElem, StaticAnnotationValue, StaticCodeEntity, StaticCodeReloc, StaticMethodHandleTarget, StaticTryDef, StaticCatchDef, StaticMethodDebugDef, StaticDebugLocalDef}` | Programmatic Safe Rust static `.abc` (`0.0.0.5` / `0.0.0.6` / `0.1.0.7`) container writer with `CompareMUtf8ToMUtf8` `header.class_idx` & `export_table` sorting, `MethodCompByName` inline `MethodItem` ordering, single- and multi-region `IndexSection` partitioning (`MAX_INDEX_16`), lossless raw MUTF-8 strings, full annotation/literal-array coverage, and DWARF/LNP emission (`#69`, `#137`) |
| `src/pandasm/` (`mod.rs`, `static_emit.rs`, `static_parse.rs`, `static_insn_ctor.rs`, `insn_ctor.rs`, `parse/{mod.rs, scan.rs, build.rs}`, `generated/*`) | `emit_file`, `emit_file_to_writer`, `parse_file`, `parse_file_with_version`, `DEFAULT_VERSION`, `ParseError` | Pure Safe Rust dynamic (`ark_disasm`) and static (`static_core/ark_disasm` `.language eTS`, `#137`) `.pa` text disassembler and assembler (`parse_file` auto-targets `0.1.0.7` on `.language eTS`; iterative `{U...}` union & `T[]` mangling, `ets.annotation.*` state machine, `<static>` calls, and `id_shift` register padding) |
| `src/string_pool.rs` | `StringPool`, `StringId`, `StringPoolOverflow` | Flat-arena (`Arc<Arena>`) string pool storing contiguous UTF-8 text + sorted cold raw MUTF-8 lone-surrogate entries, with droppable SipHash-keyed `hashbrown::HashTable<u32>` dedup indices (`drop_index`, `has_index`, `lossy_ids`, `try_*`) |
| `src/literal.rs`, `src/module.rs`, `src/code.rs`, `src/debug.rs`, `src/types.rs`, `src/error.rs` | `LiteralArray`, `LiteralValue`, `ModuleData`, `ModuleRecord`, `TryBlock`, `CatchBlock`, `MethodDebugInfo`, `Dialect`, `Type`, `AccessFlags`, `FunctionKind`, `SourceLang`, `Error` | Tagged literal-array graphs, ECMAScript module records, instruction-boundary exception handlers, row-bounded DWARF/LNP debug tables, container dialect/flag types, and structured container errors |

## Key Invariants

- **100% Pure Safe Rust & Zero Workspace Dependencies (`#49`, `#108`, `#125`)**: Crate-wide `#![forbid(unsafe_code)]` and `#![cfg_attr(not(test), deny(clippy::unwrap_used))]`, depending solely on `thiserror`, `bitflags`, and `hashbrown`. `Builder` is an owned `Send + Sync` value type with zero process-global locks, matching upstream C++ `ItemContainer` byte-for-byte across versions `9.0.0.0`..`24.0.0.0`. `decode_lazy(Arc<[u8]>)` retains compact `MethodCode::Span(MethodSpan)` slices over the shared `Arc<[u8]>` without materializing whole-file `Vec<Bytecode>` allocations upfront.
- **`DecodeMode::{Strict, Forensic}`**: `Strict` mode fails loudly on any malformed header, item, string, bytecode, jump target, try/catch boundary, annotation, literal array, or debug table. `Forensic` mode (`decode_with_options`) records structured `DecodeDiagnostic` entries while recovering all intact classes and methods.
- **Offset-Decoupled Semantic Handles & Full Relocation (`#50`)**: Cross-entity references use dense semantic handles (`EntityRef`, `MethodIdx`, `FieldIdx`, `LiteralArrayIdx`, `CatchBlock::type_class: Option<StringId>`), with optional `source_offset: Option<u32>` provenance preserved solely for byte-exact `pandasm` disassembly. Every offset-bearing construct is relocated on `encode`.
- **Zero Recursion & `N20` Determinism**: Nested annotations, nested/cyclic literal-array graphs, and custom recursive traits use explicit heap workstacks (`256 KiB` stack budget), and ISA branch relaxation plus container layout/emission never iterate `HashMap`/`HashSet` to assign IDs or emit bytes.

Design references: [`../design/file-format.md`](../design/file-format.md), [`../design/static-core.md`](../design/static-core.md), [`../design/vendor-sync.md`](../design/vendor-sync.md), and [`../design/decisions.md`](../design/decisions.md).

## Quick Start

```rust,no_run
use erek_abc::{
    AccessFlags, Builder, EncodeOptions, SourceLang, Type, decode, encode_with_options, isa,
    pandasm,
};

// 1. Decode an existing .abc file, re-encode with full relocation, and round-trip pandasm text:
let raw = std::fs::read("input.abc")?;
let file = decode(&raw)?;
let rewritten = encode_with_options(&file, EncodeOptions::default())?;
let pa_text = pandasm::emit_file(&file, "input.abc");
let reparsed = pandasm::parse_file_with_version(&pa_text, file.version)?;
assert_eq!(file.classes.len(), reparsed.classes.len());

// 2. Encode instructions via `erek_abc::isa` and construct a minimal .abc file via `Builder`:
let (code_bytes, _) = isa::encode(&[isa::insn::Returnundefined::new()]).unwrap();
let mut b = Builder::new();
b.set_api(12, "beta1");
let cls = b.add_global_class();
b.class_set_source_lang(cls, SourceLang::EcmaScript);
let proto = b.create_proto(Type::Tagged, &[]);
let main_fn = b.class_add_method(
    cls,
    "func_main_0",
    proto,
    AccessFlags::PUBLIC | AccessFlags::STATIC,
    &code_bytes,
    0,
    0,
);
b.method_set_source_lang(main_fn, SourceLang::EcmaScript);
b.deduplicate();
let built_bytes = b.finalize()?;
assert_eq!(decode(&built_bytes)?.classes.len(), 1);
# let _ = rewritten;
# Ok::<(), erek_abc::Error>(())
```

## Verification

```sh
./scripts/run-capped.sh cargo fmt -p erek-abc -- --check
./scripts/run-capped.sh cargo clippy -p erek-abc --all-targets -- -D warnings
./scripts/run-capped.sh cargo test -p erek-abc
RUSTDOCFLAGS="-D warnings" ./scripts/run-capped.sh cargo doc --no-deps -p erek-abc
./scripts/test-local.sh corpus
./scripts/test-local.sh oracle
```
