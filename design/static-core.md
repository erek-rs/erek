# ArkTS 1.2 (`static_core`) Bytecode, Typed SSA IR & 1.1↔1.2 Interop Architecture

Authoritative specification for OpenHarmony / HarmonyOS **ArkTS 1.2 (`static_core`)** static `.abc` containers (`0.0.0.5`, `0.0.0.6`, `0.1.0.7`), isolated static ISA decoding (`StaticBytecode`), orthogonal static typed SSA IR operations (`Dialect::StaticArkTS`), typed decompilation, and hybrid dynamic 1.1 ↔ static 1.2 (`interop_js` / `ESValue` / `ANI`) analysis (`#36`, `#62`–`#69`).

---

## 1. Dual-Track Upstream Architecture & Pure-Rust Codegen Boundary

OpenHarmony's `arkcompiler_runtime_core` repository houses **two distinct VM and ISA stacks** sharing only the Panda `.abc` container lineage:

| Dimension | Dynamic Track (ArkTS 1.0/1.1, JS/TS) | Static Track (ArkTS 1.2 / eTS) |
| :--- | :--- | :--- |
| **Upstream Source Tree** | Root `isa/`, `libpandafile/` + `arkcompiler_ets_runtime` (`es2abc`) | `static_core/isa/`, `static_core/plugins/ets/`, `static_core/libarkfile/` (`ets2panda`) |
| **`.abc` Header Versions** | `0.0.0.2` (legacy `60B`), `0.0.0.3` (quickfix `60B`), `9.0.0.0`–`24.0.0.0` (`60B`) | `0.0.0.5` (`64B`, HarmonyOS 6.0), `0.0.0.6` (`72B`, HarmonyOS 6.1), `0.1.0.7` (`72B`, HarmonyOS 7.0) |
| **HAP Packaging Path** | `ets/modules.abc` | `ets/modules_static.abc` (`module.json`: `"arkTSMode": "static"`, `"staticDepModuleInfos"`) |
| **Frame Calling Convention** | `FrameAbi::DYNAMIC_DEFAULT` (`[func][new.target][this]` + explicit args, `H = 3`) | `FrameAbi::for_static_arkts(is_static)` (`H = 0` for `static`; `H = 1` `params[0] = this` for instance/ctor) |
| **Vendor Pinning (`vendor/`)** | `vendor/arkcompiler_runtime_core/` (`[files]` in `vendor/UPSTREAM.toml`) | `vendor/static_core/` (`[static_core]` + `[static_core.files]` in `vendor/UPSTREAM.toml`, **zero C/C++**) |
| **Generated Rust ISA** | `erek_abc::isa::Bytecode` (`bytecode.rs` via `scripts/panda_codegen.py`) | `erek_abc::isa::StaticBytecode` (`static_bytecode.rs` via `scripts/panda_static_codegen.py`) |

**Binding Firewall Invariant**: `erek` **never** vendors or compiles `static_core/libarkfile` C++ sources. Only the 9 read-only YAML/generator specification files under `vendor/static_core/` are pinned with SHA-256 verification in `vendor/UPSTREAM.toml`, generating 100% Safe Rust static ISA tables via `python3 scripts/vendor-gen.py {sync --static-core | codegen | verify}`.

---

## 2. Static `.abc` Container Wire Format (`0.0.0.5` → `0.0.0.6` → `0.1.0.7`)

### 2.1 Header Evolution (`64B` vs `72B`)

Unlike dynamic `60`-byte `.abc` headers (`class_idx_off` at `+0x20`), `static_core` inserts `quickened_flag: u32` at `+0x1c` (`0.0.0.5`+) and an export/metadata table pair `(num_export_table, export_table_off)` at `+0x28..+0x30` (`0.0.0.6`+):

| Offset | `0.0.0.5` (`64B`) | `0.0.0.6` (`72B`) | `0.1.0.7` (`72B`, `>= 0.0.0.7`) |
| :--- | :--- | :--- | :--- |
| `+0x00..+0x1c` | `magic[8]`, `checksum`, `version[4]`, `file_size`, `foreign_off`, `foreign_size` | Same | Same |
| `+0x1c` | `quickened_flag: u32` | `quickened_flag: u32` | `quickened_flag: u32` |
| `+0x20..+0x28` | `num_classes`, `class_idx_off` | `num_classes`, `class_idx_off` | `num_classes`, `class_idx_off` |
| `+0x28..+0x30` | *(absent — `num_lnps` starts at `+0x28`)* | `num_export_table` (**entry count**, `N × 4B` `*/ETSGLOBAL;` class offsets), `export_table_off` | `num_export_table` (**byte size**; `[0..4]` = `has_metadata` flag `0`/`1`; if `0`, `[4..size]` = `u32` export class offsets; if `1`, `[4..8]` = `meta_len`, `[8..size-meta_len]` = `u32` export class offsets where `(size - 8 - meta_len) % 4 == 0`, `[size-meta_len..size]` = 1-byte-aligned metadata blob of exact length `meta_len`), `export_table_off` |
| `tail` (`16B`+`8B`) | `num_lnps`, `lnp_idx_off`, `num_literalarrays`, `literalarray_idx_off`, `num_indexes`, `index_section_off` | Same at `+0x30..+0x48` | Same at `+0x30..+0x48` (note: `literalarray_idx_off` and `index_section_off` follow `export_table_off + num_export_table` directly without 4-byte padding when `meta_len % 4 != 0`) |

> **Version Disambiguation & `MIN_VERSION` (`0.0.0.6`)**: `0.0.0.3` (`60B` header) is **dynamic** quickfix bytecode, never static. `erek_abc::Dialect::is_static_version` and `erek_pkg::peek_abc_dialect` classify `[0, 0, 0, 5]`, `[0, 0, 0, 6]`, and `[0, 1, 0, 7]` as `Dialect::Static` (`FileType::Static`) and never fall back to the `60B` dynamic header parser when a static header fails validation. Matching upstream `static_core/libarkfile/file.cpp` (`MIN_VERSION = 0.0.0.6`, `STATIC_MIN_VERSION_BYTES = [0, 0, 0, 6]` in `static_core/isa/isa.yaml`), full static container/bytecode decoding (`decode` / `inspect_summary`) accepts `[0, 0, 0, 6]..=[0, 1, 0, 7]` and rejects pre-`0.0.0.6` (`0.0.0.5`) files with a typed `Error::UnsupportedVersion`, because upstream `0.0.0.5` reused the same header version across two incompatible `0xFF` (`ets.*`) sub-opcode tables (`OpenHarmony-v5.1` `ets.launch.*` vs. `OpenHarmony-v6.0` `ets.*.name`).

### 2.2 Four Wire-Level Divergences vs. Dynamic `libpandafile`

`erek-abc` routes container decoding explicitly on `Dialect::Static` to respect four wire divergences in `static_core/libarkfile`:

1. **Swapped `TypeId::TAGGED` / `TypeId::REFERENCE` (`types.yaml`)**:
   - Dynamic `libpandafile`: `REFERENCE = 0x0d`, `TAGGED = 0x0e` (field encoding: `0x0b = Reference`, `0x0c = Tagged`).
   - Static `libarkfile`: **`TAGGED (any) = 0x0d`**, **`REFERENCE = 0x0e`** (field encoding `code - 2`: `0x00..=0x0a` = `u1..u64`, **`0x0b = Tagged`**, `0x0c` or `>= header_size` = `Reference(class_descriptor)`). Both `Proto` shorty nibbles and `FieldItem::type_idx` must use the static `TypeId` mapping under `Dialect::Static`.
2. **`SourceLanguage::ETS = 5` (`ets_plugin_options.yaml`)**:
   - Static ArkTS 1.2 records and methods encode `ClassTag::SOURCE_LANG = 5` (`SourceLang::ArkTs`, disassembled as `.language eTS`), whereas dynamic `libpandafile` assigns `ARKTS = 4` (`0..=4`).
3. **`MethodItem::access_flags` Bits `8..15` (`modifiers.h`)**:
   - Dynamic `libpandafile` overloads method `access_flags[8..15]` as an 8-bit `FunctionKind`.
   - Static `libarkfile` uses standard Panda access-flag bits across `0x0001..=0x8000` (`ACC_NATIVE = 0x0100`, `ACC_INTERFACE = 0x0200`, `ACC_ABSTRACT = 0x0400`, `ACC_STRICT = 0x0800`, `ACC_SYNTHETIC = 0x1000`, `ACC_ANNOTATION = 0x2000`, `ACC_ENUM = 0x4000`). Under `Dialect::Static`, `Method::function_kind` is `FunctionKind::None` and `access_flags` retains the full `ACC_*` bitmask; dynamic `es2abc` U32-offset field heuristics (`moduleRecordIdx`, `scopeNames`, `jsonFileContent`) are never applied.
4. **Static `FieldValue` & `LiteralTag` (`field_data_accessor.cpp`, `literal_data_accessor.h`)**:
   - `FieldTag::INT_VALUE (0x01)` encodes a signed **`SLEB128`** integer; `FieldTag::VALUE (0x02)` encodes `4B` inline for `<= 32`-bit scalars, `String` (`Lstd/core/String;`), or `LiteralArray` offsets, and a `4B` file offset pointing to an `8B` little-endian `u64`/`f64` value for `I64` / `U64` / `F64` fields.
   - Static `LiteralTag` inserts `BIGINT = 0x06` (`8B`), shifting `METHOD..ARRAY_STRING` to `0x07..=0x16`, `ASYNCGENERATORMETHOD = 0x17`, `ASYNCMETHOD = 0x18`, `LITERALARRAY = 0x19` (`NULLVALUE = 0xff`). Static homogeneous typed arrays (`ARRAY_U1..ARRAY_STRING`) store `[len_elems: u32, tag: u8, raw_elements...]`.

---

## 3. Static ISA & Entity Resolution (`StaticBytecode`, `#64`)

### 3.1 Opcode & Prefix Taxonomy (`308` Mnemonics, `337` Encodings, `45` Formats)

Combined from `static_core/isa/isa.yaml` + `static_core/plugins/ets/isa/isa.yaml`:
- **Unprefixed core (`0x00..=0xc4`, `197` encodings / `168` mnemonics)**: `32`/`64`/`obj`/`dyn` register moves (`mov*`, `movi*`, `fmovi.64`, `lda*`, `sta*`, `ldai*`, `fldai*`, `lda.str`, `lda.type`, `lda.const`, `lda.null`, `mov.null`), 2-address accumulator & 3-address register-destination (`*2v`, `*iv`) `i32`/`i64`/`f64` arithmetic, `inci`, `cmp.64`/`fcmpg.64`/`fcmpl.64`, signed/reference conditional & unconditional jumps (`jmp`, `jeq*`, `jne*`, `jlt*`, `jle*`, `jgt*`, `jge*`), OOP/array ops (`newobj`, `initobj*`, `newarr`, `lenarr`, `ldobj*`, `stobj*`, `ldstatic*`, `ststatic*`, `ldarr*`, `starr*`, `fldarr*`, `fstarr*`, `checkcast`, `checkcast.nonnull`, `isinstance`), static/virtual calls (`call*`, `call.acc*`, `call.virt*`, `call.virt.acc*`), `throw`, and `return*`.
- **Prefixed groups (`2`-byte opcode `(sub << 8) | prefix`)**:
  - `0xeb` (`any`, `18` ops): dynamic `any` interop operations (`any.ldbyname*`, `any.stbyname*`, `any.ldbyidx`, `any.stbyidx`, `any.ldbyval`, `any.stbyval`, `any.isinstance`, `any.call*`).
  - `0xec` (`f32`, `25` ops): IEEE-754 `f32` arithmetic, comparisons, and `f32`↔int/`f64` conversions.
  - `0xed` (`cast`, `25` ops): fixed-width narrowing/widening/sign/float conversions (`i32toi64`, `i32toi8`, `u32tof64`, `i64toi32`, `*tou1`, …).
  - `0xee` (`unsigned`, `10` ops): unsigned `u32`/`u64` division, remainder, and `ucmp*`.
  - `0xef` (`bit`, `40` ops): bitwise `and*`, `or*`, `xor*`, `not*`, `shl*`, `shr*`, `ashr*`.
  - `0xff` (`ets`, `22` ops): ArkTS 1.2 runtime extensions (`ets.ldobj.name*`, `ets.stobj.name*`, `ets.call.name*`, `ets.ldnullvalue`, `ets.movnullvalue`, `ets.isnullvalue`, `ets.equals`, `ets.strictequals`, `ets.typeof`, `ets.istrue`, `ets.nullcheck`, and stackless async coroutine primitives `ets.async.{await,dispatch,unpack,resolve,reject}`).

### 3.2 Five Static Entity Index Domains (`StaticEntityKind` → `StaticEntityRef`)

Per `static_core/assembler/templates/ins_emit.h.erb` and `disassembler.cpp`:

| `StaticEntityKind` | ISA Properties | Raw Operand Semantics | Resolved `erek_abc::StaticEntityRef` |
| :--- | :--- | :--- | :--- |
| `TypeId` | `type_id` | `u16` index into method's `RegionHeader::class_idx` | `StaticEntityRef::Type { ty, descriptor, source_offset }` |
| `MethodId` | `method_id`, `static_method_id` | `u16` index into method's `RegionHeader::method_idx` | `StaticEntityRef::Method(MethodIdx)` (including `is_external: true` methods attached to their foreign `Class` in `File::classes`) or forensic `ExternalMethod` fallback |
| `FieldId` | `field_id`, `static_field_id` | `u16` index into method's `RegionHeader::field_idx` (zero-extended in `id_32` `ets.{ld,st}obj.name*`) | `StaticEntityRef::Field(FieldIdx)` (including `is_external: true` fields attached to their foreign `Class` in `File::classes`) or forensic `ExternalField` fallback |
| `StringId` | `string_id` | `u32` file offset of MUTF-8 `StringItem` | `StaticEntityRef::String { id, source_offset }` |
| `LiteralarrayId` | `literalarray_id` | `u32`/`u16` index into header `literalarray_idx` table | `StaticEntityRef::LiteralArray(LiteralArrayIdx)` |

Note on **`id_shift` Call Argument Trimming**: non-range `call` / `call.virt` / `initobj` / `ets.call.name` formats carry `2` (`*.short`) or `4` register slots in the wire format, padding unused trailing slots with `v0`. Using the target method's `Proto` (`N = proto.arg_types.len()` for `static` and `initobj*`, `N = proto.arg_types.len() + 1` including receiver `this` for instance/virtual calls), both `pandasm_static` (`bc_ins_to_pandasm_ins.cpp.erb:85-106`) and `erek-abc-ir` slice only the active leading `N` argument registers. For `call.acc*` / `call.virt.acc*`, the trailing immediate `imm` specifies the `0`-based argument position where `acc` is spliced into the register list.

---

## 4. Orthogonal Static Typed SSA IR (`erek-ir`, `#65`)

Dynamic ECMAScript operators (`Op::BinaryOp`, `Op::UnaryOp`, `Op::Compare`) carry JS coercion/`valueOf`/Proxy side effects and **must never be overloaded** with static fixed-width semantics. Under `Dialect::StaticArkTS`:

1. **Binding `Ty::Static` & OOP `ClassData`**:
   - `Value::ty` (`Ty::Static(StaticTy)` or `Ty::Any` for `tagged`/`any`) carries **binding execution semantics**. Array types (`[I`, `[Lstd/core/String;`) resolve to `ClassData` entries in `Module::classes` (`StaticTy::Reference(ClassId)`), preserving `StaticTy: Copy` with zero recursive type wrappers.
   - `ClassData`, `FieldData`, and `FunctionData` record `Modifiers::EXTERNAL` (for `etsstdlib.abc` / SDK foreign declarations), `Modifiers::SYNTHETIC` (`ACC_SYNTHETIC`), `ClassData::{super_class, interfaces, fields}`, and `Modifiers::{PUBLIC, PRIVATE, PROTECTED, STATIC, FINAL, ABSTRACT, INTERFACE, ENUM, ANNOTATION, READONLY, NATIVE, VARARGS, VOLATILE}`.
2. **Orthogonal Static `Op` Variants**:
   - **Typed Scalar Compute & Conversions**:
     - `StaticUnary { op: StaticUnOp, ty: StaticScalarTy, src: ValueId }` (`Neg`, `BitNot`, `FNeg`)
     - `StaticBinary { op: StaticBinOp, ty: StaticScalarTy, lhs: ValueId, rhs: ValueId }` (`Add`, `Sub`, `Mul`, `Div`, `UDiv`, `Rem`, `URem`, `Shl`, `Shr`, `Ashr`, `BitAnd`, `BitOr`, `BitXor`, `Cmp`, `UCmp`, `FCmpg`, `FCmpl`)
     - `StaticCompare { op: StaticCmpOp, ty: StaticCmpTy, lhs: ValueId, rhs: ValueId }` (`Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge` over `I32`/`I64`/`U32`/`U64`/`F32`/`F64`/`Ref`)
     - `StaticCast { from: StaticScalarTy, to: StaticScalarTy, src: ValueId }`
   - **OOP Type Checks & Heap Allocation**:
     - `CheckCast { val: ValueId, target: ClassId, non_null: bool }`
     - `StaticInstanceOf { val: ValueId, target: ClassId }`
     - `LoadType { class: ClassId }` (`lda.type`)
     - `NewObject { class: ClassId }` (`newobj`; `initobj*` decomposes deterministically at lift into `obj = NewObject { class }` followed by `CallStatic { callee: ctor, args: [obj, ...] }`)
     - `NewArray { array_class: ClassId, len: ValueId }` (`newarr`), `ArrayLen { arr: ValueId }` (`lenarr`)
   - **Typed Field & Array Memory**:
     - `LoadField { obj: ValueId, class: ClassId, field: FieldId }`, `StoreField { obj: ValueId, class: ClassId, field: FieldId, val: ValueId }`
     - `LoadStaticField { class: ClassId, field: FieldId }`, `StoreStaticField { class: ClassId, field: FieldId, val: ValueId }`
     - `LoadElem { arr: ValueId, idx: ValueId, elem_ty: StaticElemTy }`, `StoreElem { arr: ValueId, idx: ValueId, val: ValueId, elem_ty: StaticElemTy }`
   - **Static/Virtual Dispatch, ETS Dynamic-Name & Stackless Async**:
     - `CallStatic { callee: FuncId, args: Box<[ValueId]> }`
     - `CallVirt { callee: FuncId, receiver: ValueId, args: Box<[ValueId]> }`
     - `EtsLoadByName { obj: ValueId, field: Sym }`, `EtsStoreByName { obj: ValueId, field: Sym, val: ValueId }`, `EtsCallByName { receiver: ValueId, method: Sym, args: Box<[ValueId]> }` (`ets.{ldobj,stobj,call}.name*`)
     - `EtsNullCheck { val: ValueId }`, `EtsEquals { strict: bool, lhs: ValueId, rhs: ValueId }`, `EtsTypeOf { val: ValueId }`, `EtsIsTrue { val: ValueId }`, `EtsNullValue` / `EtsIsNullValue { val: ValueId }`
     - `EtsAsyncOp { kind: EtsAsyncKind, arg: Option<ValueId> }` (`Await`, `Dispatch`, `Unpack`, `Resolve`, `Reject`)
3. **Exact `Effects` (`erek-ir/src/effects.rs`)**:
   - Integer `Div`/`UDiv`/`Rem`/`URem` carry `THROWS` (`ArithmeticError` on zero divisor, refined to `Effects::PURE` by `effects_in` on proven non-zero constant divisors); all other `StaticUnary` / `StaticBinary` / `StaticCompare` / `StaticCast` / `LoadType` / `StaticInstanceOf` / `EtsEquals` / `EtsTypeOf` / `EtsIsTrue` / `EtsNullValue` / `EtsIsNullValue` ops are `Effects::PURE`.
   - `ArrayLen` / `LoadField` / `LoadElem` read `HEAP` + `THROWS` (null/bounds); `StoreField` / `StoreElem` read+write `HEAP` + `THROWS`; `NewArray` allocates (`ALLOC(Array)` + `THROWS`); `CheckCast` / `EtsNullCheck` carry `THROWS`.
   - **First-Use `<cctor>` Class Initialization Soundness**: In `static_core`, `newobj`, `ldstatic*`, and `ststatic*` trigger the target class's `<cctor>` static initializer on first use. Both `Op::effects()` and `Op::effects_in(module)` model `NewObject`, `LoadStaticField`, and `StoreStaticField` conservatively with `may_call: CallEffect::UnknownCallee`, `reads: MemClasses::ALL`, `writes: MemClasses::ALL`, and `may_throw: true` (`allocs: AllocKind::Object` on `NewObject`, `allocs: AllocKind::Unknown` on `LoadStaticField` / `StoreStaticField`), matching lazy `LoadModuleVar` so value numbering and instruction scheduling never reorder across potential `<cctor>` side effects.

---

## 5. ArkTS 1.1 ↔ 1.2 Interop (`interop_js` / `ESValue`), `ANI` & Typed Decompilation

1. **Static CHA/PTA & `CallVirt` Resolution (`erek-analysis`, `#67`)**:
   - `ClassHierarchyIndex` indexes `ClassData::{super_class, interfaces}` to resolve `Op::CallStatic` directly and `Op::CallVirt` via exact Class Hierarchy Analysis + `Rung 1/2` receiver allocation narrowing (`Op::NewObject` / `Op::CheckCast`), keeping external/unsealed interface targets conservative (`CallTargets::UnknownCallees`).
2. **Cross-Dialect `interop_js` / `ESValue` & Shared Storage Bridges (`erek-analysis`, `erek-taint`, `erek-model-ohos`, `#67`)**:
   - Mixed `Dialect::DynamicEcma` (`ets/modules.abc`) and `Dialect::StaticArkTS` (`ets/modules_static.abc`) modules merge into one whole-package `Module` + `ModuleLinkTable`.
   - Cross-VM transfer summaries connect `Lstd/interop/ESValue;` (`load`, `wrap`, `unwrap`, `getProperty`, `setProperty`, `invoke`, `invokeMethod`), `Lstd/interop/js/JSRuntime;` (`loadModule`, `getGlobal`, `invoke`, `newJSValue*`), `Lstd/interop/js/DynamicFunction;` (`invoke0`..`invokeN`), `Lstd/interop/js/{PromiseInterop,InteropTransferHelper};`, and ArkUI interop stores (`Larkui/stateManagement/interop/interopStorage/InteropStorageBase;`, `InteropAppStorageV2;`) across the 1.1↔1.2 boundary.
   - `Modifiers::NATIVE` ANI methods and external `@ohos.*` / `@kit.*` / `Lstd/core/*` / `Lescompat/*` descriptors bind directly against the `vendor/ohos-sdk/` summary catalog (`#130`), while static `UIAbility` / `ExtensionAbility` subclasses and `Larkui/annotations/index/*`-annotated components register automatically in the OHOS lifecycle harness.
3. **Typed ArkTS 1.2 Decompilation (`erek-decompile`, `erek-model-ohos`, `#68`)**:
   - Routed strictly on `Dialect::StaticArkTS`: emits typed `class` / `interface` declarations, typed fields, typed parameters/return signatures, and typed `catch (e: T)` clauses, plus isolated static folds for `ets2panda` synthesized lambda classes (`%%lambda-lambda_invoke-*` / `LambdaObject-*` → `(...) => ...`), `%%get-*` / `%%set-*` accessors, `Larkruntime/annotation/Async;` / `ets.async.*` coroutines, and annotation-driven static ArkUI 1.2 components.

---

## 6. Reproducible `static_core` Toolchain, Corpus & Isolated Oracle Gate (`#69`)

- **Reproducible Relocatable Toolchain & Offline Corpus (`erek-rs/erek-oracles`)**:
  - `static_core/build_static_oracles.py` (pinned in `static_core/toolchains.lock.toml` to `OpenHarmony-v7.0-Release` `arkcompiler_runtime_core` + `arkcompiler_ets_frontend`) packages a zero-Docker relocatable Linux x64 CLI bundle (`toolchain-static-v1` / `static-core-cli-linux-x64-v1.tar.zst`: `ets2panda`, `ark`, `ark_disasm`, `ark_asm`, `ark_verifier`, `etsstdlib.abc`, and relocatable `bin/arktsconfig.json`) alongside `corpus-static-v2.tar.zst` (`324` verified `0.1.0.7` ArkTS 1.2 fixtures = `24` curated + `300` upstream `ets2panda/test/runtime/ets` fixtures, `etsstdlib.abc`, and `4` real `es2abc` + `ets2panda` hybrid `.hap` bundles), locked by SHA-256 in `[static]` of [`oracles.lock.toml`](../oracles.lock.toml) and hydrated via `./scripts/fetch-corpus.sh {static|static-cli|static-all}`.
- **Isolated CI Workflow & Self-Cleaning Dream Ledger (`.github/workflows/static-core-oracle.yml`, `tests/static-pipeline`)**:
  - Runs independently of `.github/workflows/ci.yml`'s dynamic ArkTS 1.1 jobs (`./scripts/test-local.sh static-oracle`), gating: (1) byte-identical `pandasm` disassembly parity against `static_core` `ark_disasm`, (2) `lift_file` + `verify_module` (`0` errors) across all static fixtures and `etsstdlib.abc`, (3) `decompile` → `ets2panda` recompile → `ark_verifier` → `ark` VM stdout/exit-code equivalence governed by the self-cleaning `scripts/static-dream-divergences.json` ledger (with L1 red-test guards), (4) bidirectional 1.1 ↔ 1.2 `ESValue` cross-dialect taint witness verification on real hybrid `.hap` archives, (5) static `.pa` `emit_file` → `parse_file_with_version` → `encode` → `ark_verifier` → `ark` VM equivalence (`#137`), and (6) `erek rewrite` (`optimize: false` and `optimize: true`, `check: true`) across all static fixtures and `etsstdlib.abc` verified by `ark_verifier` and `ark` VM equivalence (`#137`).

---

## 7. Static Container Encoding, `.pa` Assembly & Typed SSA Bytecode Rewriting (`Phase B`, `#137`)

1. **Static `.abc` Container Writer & `libarkfile` Ordering Invariants (`erek-abc`)**:
   - `File` preserves `quickened_flag`, `exported_classes` (distinguishing absent vs. explicit empty export tables), `export_metadata` (`0.1.0.7` `has_metadata = 1` unpadded blob), and foreign-class `in_header_class_idx` visibility across `decode` ↔ `encode` for `0.0.0.6` and `0.1.0.7` (`0.0.0.5` rejected per `MIN_VERSION = 0.0.0.6`).
   - Both `StaticAbcBuilder::finalize` and `encode` enforce `static_core/libarkfile` lookup invariants: `header.class_idx` and `export_table` entries sort by `CompareMUtf8ToMUtf8` (`File::GetClassId` binary search), inline defined `ClassItem::methods` sort by `MethodCompByName` (`(utf16_len, mutf8_bytes)` without perturbing `RegionHeader::method_idx` handles), and `IndexSection` partitions into multiple `ClassItem`-bounded `IndexHeader` regions whenever region-indexed items exceed a single `u16` index table.
2. **Static `pandasm` `.pa` Parser (`erek-abc::pandasm::parse_file*`, `erek asm`)**:
   - Auto-detects `.language eTS` (defaulting versionless `parse_file` calls to `0.1.0.7` and accepting explicit `0.0.0.6`/`0.1.0.7` via `parse_file_with_version`), parsing `.array` (homogeneous typed and heterogeneous tagged), `.record` (including `{U...}` canonical union descriptors, array ranks, and `ets.annotation.*` attributes including empty `{}` `'H'` arrays), `.function` (`_ctor_`/`_cctor_`, `v`-reg/`a`-param frame sizing), all `308` `StaticBytecode` mnemonics (`call* <static>`, `id_shift` `v0` padding), and `.catch`/`.catchall`.
3. **Fixed-Width Static Constant & Branch Folding (`erek-opt`)**:
   - Evaluates `Op::StaticUnary`, `Op::StaticBinary` (two's-complement wrapping arithmetic, width-masked shifts `& 0x1f`/`& 0x3f`, 3-way comparisons, and non-zero `Div`/`UDiv`/`Rem`/`URem` while preserving zero-divisor `ArithmeticError` throws), `Op::StaticCompare` (folding constant conditions into `Op::CondBranch`), and all 35 `Op::StaticCast` conversions in `Peephole` and `Sccp`.
4. **Typed SSA Register Allocation, Instruction Selection & Rewriting (`erek-abc-ir::lower`, `erek`)**:
   - Reuses `erek_ir::regalloc::DomColorer` + `N21` `HandlerStorePlan` with frame parameters pinned at `v[num_vregs .. num_vregs + num_args]`, low `u4` (`<= 15`) / `u8` (`<= 255`) scratch slots at `v0..vK` for `newarr` / `starr*` and `>= 256` `lda*`/`sta*` routing, consecutive `.range` argument windows (`<= 255`) whenever `total_args > 4` or any argument register `>= 16`, and width-exact moves (`mov`, `mov.64`, `mov.obj`, `mov.dyn`).
   - Fuses single-use `Op::StaticCompare` + `Op::CondBranch` into `jeq*`/`jne*`/`jlt*`/`jle*`/`jgt*`/`jge*` (with standalone `u1` materialization fallback) and handler-safe adjacent `Op::NewObject` + `Op::CallStatic(<ctor>)` pairs into `initobj*`, exposing full `Dialect::Static` support through `rewrite_file_owned`, standalone `lower_module`, `erek rewrite` (including hybrid 1.1+1.2 `.hap` packages), and `bindings/erek-py`.
