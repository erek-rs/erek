# erek-abc

100% pure Safe Rust (`#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`) ArkCompiler bytecode (`.abc`) ISA, container reader/writer, and `pandasm` `.pa` assembler/disassembler.

## Purpose & Layering Contract

`erek-abc` is a zero-workspace-dependency leaf crate with **zero internal workspace dependencies across `[dependencies]`, `[dev-dependencies]`, and `[build-dependencies]`**, and **zero C/C++ FFI dependencies** (differential C++ `libpandafile` / `ItemContainer` / `bytecode_emitter` oracle suites are isolated in [`../oracles/abc-cpp/`](../oracles/abc-cpp/) and run via `./scripts/test-local.sh oracle`), sitting below `erek-abc-ir`, `erek`, and `erek-cli`:

- **Bytecode ISA (`erek_abc::isa`)**: Pre-generated modern (`9.0.0.0`..`24.0.0.0`), legacy (`0.0.0.2`), and static ArkTS 1.2 (`0.0.0.5`..`0.1.0.7`, `308` mnemonics) instruction decoders (`isa::decode`, `isa::decode_for`, `isa::decode_legacy`, `isa::decode_static`), deterministic Fenwick-tree branch-relaxing encoders returning `isa::EncodedCode` (`isa::encode`, `isa::encode_static`), zero-allocation in-place entity operand relocation (`isa::relocate_entity_id`, `isa::relocate_static_entity_id`), typed `Bytecode` / `StaticBytecode` & `insn::*` / `static_insn::*` constructors, and `Version` (`FromStr` / `ParseVersionError`) + HarmonyOS API-level mapping tables.
- **Container Reader & Writer (`erek_abc`, `erek_abc::model`, `erek_abc::builder`, `erek_abc::static_builder`)**: Zero-copy `.abc` container reader (`decode`, `decode_arc`, `decode_lazy`, `decode_with_options`, `DecodeMode::{Strict, Forensic}`, low-RSS `inspect_summary`), Adler-32 header validator, bounded pure-Rust DWARF/LNP debug decoder and multi-row encoder, flat-arena `StringPool`, deterministic layout/index/deduplication writer (`Builder` for dynamic `.abc` and `StaticAbcBuilder` for ArkTS 1.2 / `static_core` `0.0.0.5`..`0.1.0.7`), and offset-relocating semantic `File -> Vec<u8>` re-encoder (`encode`, `encode_with_options`) across both `Dialect::DynamicModern` and `Dialect::Static`.
- **Pandasm Text Disassembler & Assembler (`erek_abc::pandasm`)**: Streaming `ark_disasm`-byte-identical `.pa` text emitter (`pandasm::emit_file`, `pandasm::emit_file_to_writer`) and `O(N)` `.pa` text assembler (`pandasm::parse_file`, `pandasm::parse_file_with_version`) supporting both dynamic (`.language ECMAScript` / `JavaScript` / `TypeScript` / `ArkTS`) and static ArkTS 1.2 (`.language eTS` / `PandaAssembly` / `ECMAScript`) assembly.

## Architecture & Curated Module Surface

| Module | Public Surface | Responsibility |
|--------|----------------|----------------|
| Crate root (`erek_abc`) | 51 curated high-value entrypoints: `decode*`, `encode*`, `inspect_summary*`, `file_type`, `adler32_abc`, `validate_checksum`, `Builder`, `StaticAbcBuilder`, `DecodeOptions`, `DecodeMode`, `DecodeDiagnostic*`, `EncodeOptions`, `FileSummary`, `VerifySummary`, `Error`, `Version`, `ParseVersionError`, `StringPool`, `StringId`, `StringPoolOverflow`, `File`, `FileType`, `Dialect`, `Class`, `Method`, `MethodEntry`, `MethodIdx`, `MethodBody`, `MethodCode`, `MethodEntities`, `Field`, `FieldEntry`, `FieldIdx`, `FieldValue`, `EntityRef`, `StaticEntityRef`, `LiteralArray`, `LiteralArrayIdx`, `LiteralValue`, `TryBlock`, `CatchBlock`, `Type`, `AccessFlags`, `FunctionKind`, `SourceLang` | Ergonomic top-level container codec and core model types without glob or low-level handle pollution |
| `erek_abc::isa` | `Bytecode`, `StaticBytecode`, `insn`, `static_insn`, `EncodedCode`, `decode`, `decode_for`, `decode_legacy`, `decode_static`, `encode`, `encode_static`, `relocate_entity_id`, `relocate_static_entity_id`, `Version`, `ParseVersionError`, `Reg`, `Imm`, `Label`, `EntityId`, `EntityKind`, `StaticEntityKind`, `Operand`, `StaticOperand` | Dynamic and static bytecode instruction codecs, Szymanski/Fenwick monotone branch relaxation, far-jump trampolines, in-place entity patching, and format version tables |
| `erek_abc::model` | All core model types + `MethodEntry`, `FieldEntry`, `Annotations`, `Annotation`, `AnnotationElem`, `AnnotationValue`, `ParamAnnotations`, `MethodHandleType`, `ResolvedMethodHandle`, `MethodDebugInfo`, `LineEntry`, `ColumnEntry`, `LocalVarInfo`, `ParamInfo`, `ModuleData`, `ModuleRecord`, `ModuleRequestPhase`, `MethodSpan`, `StaticMethodCode`, `StaticCodeStorage`, `StaticMethodSpan`, `StaticMethodEntities`, `HasAccessFlags`, `inspect_exported_classes`, `inspect_export_metadata`, and the 7 vendor field-name constants | Complete owned container data model, dual-mode eager vs. zero-copy method spans, compact sorted entity tables, static export metadata inspection, and structural `Type::U32` field-blob variants |
| `erek_abc::builder` | `Builder`, `EncodeOptions`, `encode`, `encode_with_options`, `CodeEntity`, `CatchBlockDef`, `AnnotationElemDef`, `AnnotationElemDefEx`, `AnnotationElemValue`, `ModuleRecordDef`, and all 12 typed `*Handle` wrappers | Pure Safe Rust `Send + Sync` dynamic (`9.0.0.0`..`24.0.0.0`) `ItemContainer` layout/index-splitting (`MAX_INDEX_16 = 65,534`)/deduplication engine and dialect-dispatched `File -> Vec<u8>` re-encoder |
| `erek_abc::static_builder` | `StaticAbcBuilder`, `StaticStringId`, `StaticClassId`, `StaticProtoId`, `StaticFieldId`, `StaticMethodId`, `StaticLiteralArrayId`, `StaticAnnotationId`, `StaticType`, `StaticFieldInit`, `StaticLiteralElem`, `StaticTypedArray`, `StaticAnnotationElem`, `StaticAnnotationValue`, `StaticCodeEntity`, `StaticCodeReloc`, `StaticMethodHandleTarget`, `StaticTryDef`, `StaticCatchDef`, `StaticRawCatchDef`, `StaticMethodDebugDef`, `StaticDebugLocalDef` | Programmatic Safe Rust static `.abc` (`0.0.0.5` / `0.0.0.6` / `0.1.0.7`) container writer enforcing `CompareMUtf8ToMUtf8`, `MethodCompByName`, unaligned `0.1.0.7` export metadata, and multi-region `IndexSection` partitioning |
| `erek_abc::pandasm` | `emit_file`, `emit_file_to_writer`, `parse_file`, `parse_file_with_version`, `DEFAULT_VERSION`, `ParseError` | Pure Safe Rust dynamic (`ark_disasm`, including `sim::U32Set` GCC `libstdc++` `__prime_list` bucket simulation) and static (`.language eTS`) `.pa` text disassembler and assembler |
| `erek_abc::string_pool` | `StringPool`, `StringId`, `StringPoolOverflow`, `mutf8_decode_utf8`, `mutf8_encode_cow` | Flat-arena (`Arc<Arena>`) lossless MUTF-8 string pool with sorted cold lone-surrogate wire storage and droppable SipHash lookup tables |

## Key Invariants

- **100% Pure Safe Rust, `#![deny(missing_docs)]` & Zero Workspace Dependencies**: Crate-wide `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, and `#![cfg_attr(not(test), deny(clippy::unwrap_used))]`, depending solely on `thiserror`, `bitflags`, and `hashbrown`. All `.abc` wire-format specifications, dynamic/static version disambiguation rules, 4 `libarkfile` wire divergences, 5 structural `Type::U32` field-blob relocations, ISA taxonomies, and `ItemContainer` layout rules are documented directly in crate `rustdoc`.
- **`DecodeMode::{Strict, Forensic}`**: `Strict` mode fails loudly on any malformed header, item, string, bytecode, jump target, try/catch boundary, annotation, literal array, or debug table. `Forensic` mode (`decode_with_options`) records structured `DecodeDiagnostic` entries while recovering all intact classes and methods.
- **Offset-Decoupled Semantic Handles & Named Return Types**: Cross-entity references use dense semantic handles (`EntityRef`, `StaticEntityRef`, `MethodIdx`, `FieldIdx`, `LiteralArrayIdx`) and named lookup structs (`MethodEntry`, `FieldEntry`, `isa::EncodedCode`), while `Error::BytecodeEncode` preserves typed `#[source]` `isa::EncodeError` causes.
- **Zero Recursion & `N20` Determinism**: Nested annotations, nested/cyclic literal-array graphs, and custom recursive traits use explicit heap workstacks (`256 KiB` stack budget), and ISA branch relaxation plus container layout/emission never iterate `HashMap`/`HashSet` to assign IDs or emit bytes.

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
let encoded = isa::encode(&[isa::insn::Returnundefined::new()])?;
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
    &encoded.code,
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
./scripts/run-capped.sh cargo fmt -p erek-abc
./scripts/run-capped.sh cargo clippy -p erek-abc --all-targets -- -D warnings
./scripts/run-capped.sh cargo test -p erek-abc --lib --tests
./scripts/run-capped.sh cargo test -p erek-abc --doc
./scripts/run-capped.sh env RUSTDOCFLAGS="-D warnings" cargo doc -p erek-abc --no-deps
```
