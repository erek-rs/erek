//! Pure Safe Rust ArkCompiler bytecode instruction set codecs, branch
//! relaxation, entity relocation, and format version tables.
//!
//! This module operates in 100% safe, FFI-free Rust (`#![forbid(unsafe_code)]`)
//! using hermetic pure-Rust tables pre-generated into `src/isa/generated/` from
//! `vendor/arkcompiler_runtime_core/isa/isa.yaml`, `file_format_version.h`, and
//! `vendor/static_core/` (`isa/isa.yaml` + `plugins/ets/isa/isa.yaml`) via
//! `python3 scripts/vendor-gen.py codegen`. Exhaustive differential C++17
//! `BytecodeInst` / `BytecodeEmitter` parity across all `0..=0xFFFF` opcode
//! values is verified separately by `abc-cpp-oracle` (backed by
//! `erek-abc-isa-sys` in `oracles/abc-cpp/`).
//!
//! # Dynamic ECMAScript / ArkTS 1.0–1.1 ISA ([`Bytecode`], [`insn`])
//!
//! - [`Bytecode`] (`Copy + Eq + Hash`) covers all unprefixed dynamic opcodes
//!   and 2-byte prefixed groups (`wide.*`, `deprecated.*`, `callruntime.*`,
//!   `throw.*`, beginning at [`MIN_PREFIX_OPCODE`]) across format versions
//!   `9.0.0.0`–`24.0.0.0`, exposing `const fn` [`BytecodeFlags`] /
//!   [`ExceptionType`] classification and stack-allocated inline operand
//!   accessors (`operands_inline`, `entity_operands_inline`) for zero-allocation
//!   hot loops.
//! - [`decode`] parses modern (`9.0.0.0`–`24.0.0.0`) instruction streams into
//!   `(Bytecode, byte_offset)` pairs, resolving PC-relative jump displacements
//!   into instruction-index [`Label`]s via binary search.
//! - [`decode_legacy`] translates legacy `0.0.0.2` (OpenHarmony 3.0/3.1
//!   pre-freeze `ecma.*`) instruction streams into canonical [`Bytecode`]
//!   variants; [`decode_for`] dispatches between [`decode_legacy`] and
//!   [`decode`] by container [`Version`].
//!
//! # Static ArkTS 1.2 / `static_core` ISA ([`StaticBytecode`], [`static_insn`])
//!
//! [`StaticBytecode`] (`Copy + Eq + Hash`) models all **`308` mnemonics**
//! (`337` encodings across `45` formats) of the `static_core` + `ets` ISA
//! (`0.0.0.6`–`0.1.0.7`), decoded by [`decode_static`] and encoded by
//! [`encode_static`]:
//!
//! - **Unprefixed core (`0x00..=0xc4`, `197` encodings / `168` mnemonics)**:
//!   `32`/`64`/`obj`/`dyn` register moves (`mov*`, `movi*`, `fmovi.64`, `lda*`,
//!   `sta*`, `ldai*`, `fldai*`, `lda.str`, `lda.type`, `lda.const`, `lda.null`,
//!   `mov.null`), 2-address accumulator & 3-address register-destination
//!   (`*2v`, `*iv`) `i32`/`i64`/`f64` arithmetic, `inci`, `cmp.64` /
//!   `fcmpg.64` / `fcmpl.64`, signed & reference branches (`jmp`, `jeq*`,
//!   `jne*`, `jlt*`, `jle*`, `jgt*`, `jge*`), OOP & array ops (`newobj`,
//!   `initobj*`, `newarr`, `lenarr`, `ldobj*`, `stobj*`, `ldstatic*`,
//!   `ststatic*`, `ldarr*`, `starr*`, `fldarr*`, `fstarr*`, `checkcast`,
//!   `checkcast.nonnull`, `isinstance`), static & virtual calls (`call*`,
//!   `call.acc*`, `call.virt*`, `call.virt.acc*`), `throw`, and `return*`.
//! - **Six 2-byte prefixed opcode groups (`(sub << 8) | prefix`)**:
//!   - `0xeb` (`any`, `18` ops): dynamic `any` interop (`any.ldbyname*`,
//!     `any.stbyname*`, `any.ldbyidx`, `any.stbyidx`, `any.ldbyval`,
//!     `any.stbyval`, `any.isinstance`, `any.call*`).
//!   - `0xec` (`f32`, `25` ops): IEEE-754 `f32` arithmetic, comparisons, and
//!     `f32`↔int/`f64` conversions.
//!   - `0xed` (`cast`, `25` ops): fixed-width narrowing, widening, sign, and
//!     float conversions (`i32toi64`, `i32toi8`, `u32tof64`, `i64toi32`,
//!     `*tou1`, …).
//!   - `0xee` (`unsigned`, `10` ops): unsigned `u32`/`u64` division, remainder,
//!     and `ucmp*`.
//!   - `0xef` (`bit`, `40` ops): bitwise `and*`, `or*`, `xor*`, `not*`, `shl*`,
//!     `shr*`, `ashr*`.
//!   - `0xff` (`ets`, `22` ops): ArkTS 1.2 runtime extensions
//!     (`ets.ldobj.name*`, `ets.stobj.name*`, `ets.call.name*`,
//!     `ets.ldnullvalue`, `ets.movnullvalue`, `ets.isnullvalue`, `ets.equals`,
//!     `ets.strictequals`, `ets.typeof`, `ets.istrue`, `ets.nullcheck`, and
//!     stackless coroutine ops `ets.async.{await,dispatch,unpack,resolve,reject}`).
//! - **`id_shift` `Proto` Call Argument Trimming**: non-range `call`,
//!   `call.virt`, `initobj`, and `ets.call.name` formats carry `2` (`*.short`)
//!   or `4` wire register slots, padding unused trailing slots with `v0`.
//!   Consumers slice only the leading `N` active register slots using the
//!   callee `Proto` (`N = proto.arg_types.len()` for `static` calls and
//!   `initobj*`; `N = proto.arg_types.len() + 1` including receiver `this` for
//!   instance/virtual calls). For `call.acc*` and `call.virt.acc*`, the
//!   trailing immediate specifies the 0-based argument index where `acc` is
//!   spliced into the register list.
//!
//! # Monotone Fenwick Branch Relaxation & In-Place Entity Relocation
//!
//! - [`encode`] and [`encode_static`] assemble [`Bytecode`] / [`StaticBytecode`]
//!   slices deterministically (`N20`) into [`EncodedCode`] (`{ code, inst_offsets }`)
//!   using Szymanski monotone narrow-to-wide relaxation backed by a 1-indexed
//!   Fenwick prefix-sum tree (`O(N + P * J log N)`). Non-jump instructions select
//!   their narrowest valid encoding width, while jumps widen monotonically
//!   (`imm8` → `imm16` → `imm32`). Far branches (`> ±32 KiB`) emit native
//!   32-bit `imm32` encodings directly when available (`jmp`, `jeqz`, `jnez`),
//!   and synthesize an inverted-condition short branch skipping a 5-byte
//!   `jmp.32` trampoline only for conditional jumps that lack a native `imm32`
//!   form (appending a 1-byte `nop` fallthrough pad if the widened conditional
//!   jump is the final instruction) while keeping
//!   `inst_offsets.len() == instructions.len()`.
//! - [`relocate_entity_id`] and [`relocate_static_entity_id`] patch an
//!   instruction's `n`-th `8`/`16`/`32`-bit entity-ID operand in place with
//!   zero heap allocation once container `IndexSection` slots are assigned.
//!
//! # Quick Start
//!
//! ```
//! use erek_abc::isa::{
//!     Bytecode, EntityId, EntityKind, Label, Version, decode, encode, insn, relocate_entity_id,
//! };
//!
//! let program: Vec<Bytecode> = vec![
//!     insn::LdaStr::new(EntityId(1)),
//!     insn::Jmp::new(Label(3)),
//!     insn::Ldundefined::new(),
//!     insn::Return::new(),
//! ];
//!
//! let mut encoded = encode(&program).unwrap();
//! assert_eq!(encoded.inst_offsets.len(), program.len());
//!
//! relocate_entity_id(
//!     &mut encoded.code[encoded.inst_offsets[0] as usize..],
//!     0,
//!     EntityId(42),
//! )
//! .unwrap();
//!
//! let decoded = decode(&encoded.code).unwrap();
//! assert_eq!(
//!     decoded[0].0.entity_operands(),
//!     vec![(EntityKind::StringId, EntityId(42))]
//! );
//! assert_eq!(decoded[1].0, Bytecode::Jmp(Label(3)));
//! assert!(Version::new(12, 0, 6, 0).is_in_supported_range());
//! ```

#[allow(
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case,
    dead_code,
    unused_parens,
    clippy::all,
    clippy::allow_attributes_without_reason,
    reason = "pre-generated pure-Rust ISA and version tables emitted by scripts/vendor-gen.py"
)]
mod generated {
    include!("generated/bytecode.rs");
    include!("generated/version_table.rs");
    pub(crate) mod legacy_table {
        include!("generated/legacy_table.rs");
    }
    pub(crate) mod static_generated {
        include!("generated/static_bytecode.rs");
    }
}

pub use generated::static_generated::{
    STATIC_ETS_CCTOR_NAME, STATIC_ETS_CTOR_NAME, STATIC_ETS_DIRECTIVE_NAME,
    STATIC_ETS_STRING_CLASS_DESCRIPTOR, STATIC_JMP_IMM32_OPCODE, STATIC_MIN_VERSION_BYTES,
    STATIC_NOP_OPCODE, STATIC_SOURCE_LANG_ETS, STATIC_VERSION_BYTES, StaticBytecode,
    StaticBytecodeFlags, StaticEntityKind, StaticExceptionType, StaticOperand,
    static_entity_id_slot, static_insn,
};
pub(crate) use generated::static_generated::{
    STATIC_TYPE_ID_F32, STATIC_TYPE_ID_F64, STATIC_TYPE_ID_I8, STATIC_TYPE_ID_I16,
    STATIC_TYPE_ID_I32, STATIC_TYPE_ID_I64, STATIC_TYPE_ID_REFERENCE, STATIC_TYPE_ID_TAGGED,
    STATIC_TYPE_ID_U1, STATIC_TYPE_ID_U8, STATIC_TYPE_ID_U16, STATIC_TYPE_ID_U32,
    STATIC_TYPE_ID_U64, STATIC_TYPE_ID_VOID,
};
pub use generated::{
    Bytecode, BytecodeFlags, EntityId, EntityKind, ExceptionType, Imm, Label, MIN_PREFIX_OPCODE,
    ModernDecodeFault, ModernEntitySlotFault, Operand, Reg, insn,
};

mod decoder;
pub use decoder::{DecodeError, decode, decode_static};

mod legacy;
pub use legacy::decode_legacy;

mod emitter;
pub use emitter::{EncodeError, EncodedCode, encode, encode_static};

mod relocation;
pub use relocation::{RelocationError, relocate_entity_id, relocate_static_entity_id};

mod version;
pub use version::{ParseVersionError, Version};

/// Dispatch bytecode decoding by `.abc` container [`Version`] (`0.0.0.2` uses
/// [`decode_legacy`]; all modern versions use [`decode`]).
pub fn decode_for(version: Version, bytes: &[u8]) -> Result<Vec<(Bytecode, u32)>, DecodeError> {
    if version == Version::new(0, 0, 0, 2) {
        decode_legacy(bytes)
    } else {
        decode(bytes)
    }
}
