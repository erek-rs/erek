//! Meta Hermes Bytecode (`.hbc` `v84`–`v99`) multi-version ISA tables, width-erased [`HbcOp`],
//! branch-linking decoder, Fenwick-tree branch-relaxing encoder, and stack-frame register layout.
//!
//! Operates in 100% pure Safe Rust (`#![forbid(unsafe_code)]`) with zero workspace, C, or C++
//! dependencies across both library and test targets:
//!
//! - **Pre-generated Multi-Version Tables**: [`HbcVersion`] (`V84, V85, V89, V90, V94, V96, V98, V99`),
//!   [`RawMnemonic`] (`264` wire mnemonics), [`OperandType`], [`HbcBuiltin`], [`HbcBuiltinKind`],
//!   and [`HbcRegexOpcode`], generated from SHA-256-locked upstream Hermes `.def` headers via
//!   `python3 scripts/vendor-gen.py`.
//! - **Width-Erased Semantic IR ([`HbcOp`])**: Single `202`-variant semantic instruction enum
//!   collapsing register-width (`Mov`/`MovLong`), pool-index-width (`*Short`/`*`/`*Long`/`*L`/
//!   `*LongIndex`), integer-width (`LoadConstUInt8`/`LoadConstInt`), and branch-displacement
//!   (`Addr8`/`Addr32`) wire encodings while preserving exact wire metadata in [`DecodedInst`]
//!   (`byte_offset`, `byte_len`, `raw_opcode`, `raw_mnemonic`). Instructions whose operand layout
//!   or runtime semantics changed in Hermes V1 (`v98`–`v99`) carry explicit `*V98` variants
//!   (`NewObjectWithBufferV98`, `CreateEnvironmentV98`, `GetEnvironmentV98`, `DelByValV98`).
//! - **Two-Pass Linked & Unlinked Decoders ([`decode`], [`decode_unlinked`])**: Resolves signed
//!   PC-relative `Addr8`/`Addr32` branches and 4-byte file-aligned `SwitchImm`, `UIntSwitchImm`,
//!   and `StringSwitchImm` tables via [`CodeSlice`] (`base_align_mod4 = (func_offset & 3) as u8`)
//!   without coupling the ISA layer to `.hbc` container headers, with `O(1)` pre-allocation
//!   bounds checks ([`MAX_SWITCH_CASES`], [`MAX_FUNC_SWITCH_CASES`]).
//! - **Deterministic Branch-Relaxing Assembler ([`encode`], [`EncodedCode`])**: Selects narrowest
//!   valid operand widths, relaxes `Addr8 -> Addr32` jumps deterministically (`N20`) in
//!   `O(N + P * J log N)` via a 1-indexed Fenwick tree, and emits 4-byte file-aligned dense `i32`
//!   jump tables (`SwitchImm` / `UIntSwitchImm`) immediately followed by 8-byte
//!   `(u32 string_id, i32 rel_offset)` `StringSwitchImm` tables.
//! - **Operand Roles & Stack Frame Layout**: [`HbcOpFlags`], [`HbcOp::may_throw`],
//!   [`HbcOp::for_each_reg_read`], [`HbcOp::for_each_reg_read_with_frame_for`],
//!   [`HbcOp::for_each_reg_write`], and version-aware caller frame-tail argument register helpers
//!   ([`call_this_reg_for`], [`call_arg_reg_for`], [`caller_extra_registers_at_end`]: `6` reserved
//!   frame-top metadata slots in Legacy `v84`–`v96` vs. `7` slots including `SHLocals` in Hermes
//!   V1 `v98`–`v99`).
//!
//! # Quick Start
//!
//! ```
//! use erek_hbc::isa::{
//!     CodeSlice, HbcOp, HbcVersion, Label, RawMnemonic, Reg, StringId, decode, encode,
//! };
//!
//! let ops = vec![
//!     HbcOp::LoadParam { dst: Reg(0), param_idx: 1 },
//!     HbcOp::JmpTrue { target: Label(3), cond: Reg(0) },
//!     HbcOp::LoadConstString { dst: Reg(0), str_id: StringId(7) },
//!     HbcOp::Ret { value: Reg(0) },
//! ];
//!
//! let enc = encode(HbcVersion::V96, &ops, 0).unwrap();
//! let dec = decode(
//!     HbcVersion::V96,
//!     CodeSlice::new(&enc.code, &enc.jump_tables, 0),
//! )
//! .unwrap();
//! assert_eq!(dec.len(), 4);
//! assert_eq!(dec[1].raw_mnemonic, RawMnemonic::JmpTrue);
//! assert_eq!(dec.iter().map(|i| i.op.clone()).collect::<Vec<_>>(), ops);
//! ```

mod decode;
mod encode;
mod error;
#[allow(
    clippy::all,
    clippy::allow_attributes_without_reason,
    reason = "pre-generated pure-Rust Hermes ISA tables emitted by scripts/vendor-gen.py"
)]
mod generated;
mod meta;
mod op;
mod pack;
mod regs;
mod switch;
mod unlinked;

pub use decode::decode;
pub use encode::{EncodedCode, encode};
pub use error::IsaError;
pub use generated::{
    HbcBuiltin, HbcBuiltinKind, HbcRegexOpcode, HbcVersion, OperandType, RawMnemonic,
};
pub use meta::{HbcOpFlags, RawOpcodeMeta};
pub use op::{BigIntId, DecodedInst, FunctionId, HbcOp, Label, Reg, RegExpId, ShapeId, StringId};
pub use regs::{
    CALLEE_EXTRA_REGISTERS_AT_START, CALLER_EXTRA_REGISTERS_AT_END,
    CALLER_EXTRA_REGISTERS_AT_END_V98, call_arg_reg, call_arg_reg_for, call_this_reg,
    call_this_reg_for, caller_extra_registers_at_end,
};
pub use switch::{
    CodeSlice, MAX_FUNC_SWITCH_CASES, MAX_SWITCH_CASES, aligned_switch_table_offset,
    jump_table_padding_len,
};
pub use unlinked::{MAX_RAW_OPERANDS, RawOperand, UnlinkedInst, decode_unlinked};
