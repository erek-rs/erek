//! Pure Safe Rust API for the ArkCompiler bytecode instruction set.
//!
//! This module operates in 100% safe, FFI-free Rust (`#![forbid(unsafe_code)]`
//! at crate root) with zero C/C++ build or link dependencies across both
//! library and test targets; C++ differential oracle suites are isolated in
//! `oracles/abc-cpp/`.
//!
//! Core capabilities:
//!
//! - [`decode`] / [`decode_for`] — parse modern (`9.0.0.0`..`24.0.0.0`) or
//!   version-dispatched bytecode streams into `(Bytecode, byte_offset)` pairs
//!   with resolved jump targets.
//! - [`decode_legacy`] — translate legacy (`0.0.0.2`, OpenHarmony 3.0/3.1)
//!   bytecode streams into the same `(Bytecode, byte_offset)` representation.
//! - [`encode`] — assemble a slice of [`Bytecode`] instructions into raw bytes
//!   using deterministic Fenwick-tree branch relaxation, automatic narrowest
//!   format selection, and inverted-condition far-jump trampolines.
//! - [`relocate_entity_id`] — patch an instruction's `n`-th entity-ID operand
//!   in place with zero heap allocation.
//! - [`Version`] — query and compare `.abc` file format versions from the
//!   pre-generated version table.
//!
//! # Quick start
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
//! let (mut bytes, offsets) = encode(&program).unwrap();
//! assert_eq!(offsets.len(), program.len());
//!
//! relocate_entity_id(&mut bytes[offsets[0] as usize..], 0, EntityId(42)).unwrap();
//!
//! let decoded = decode(&bytes).unwrap();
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
pub use emitter::{EncodeError, encode, encode_static};

mod relocation;
pub use relocation::{RelocationError, relocate_entity_id, relocate_static_entity_id};

mod version;
pub use version::Version;

/// Dispatch bytecode decoding by `.abc` container [`Version`] (`0.0.0.2` uses
/// [`decode_legacy`]; all modern versions use [`decode`]).
pub fn decode_for(version: Version, bytes: &[u8]) -> Result<Vec<(Bytecode, u32)>, DecodeError> {
    if version == Version::new(0, 0, 0, 2) {
        decode_legacy(bytes)
    } else {
        decode(bytes)
    }
}
