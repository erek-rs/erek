//! Hermetic L1 tests for the isolated ArkTS 1.2 / `static_core` ISA codec
//! ([`StaticBytecode`], [`decode_static`], [`encode_static`],
//! [`relocate_static_entity_id`]).

use erek_abc::isa::{
    DecodeError, EncodeError, EntityId, Imm, Label, ModernEntitySlotFault, Reg, RelocationError,
    STATIC_ETS_CCTOR_NAME, STATIC_ETS_CTOR_NAME, STATIC_ETS_DIRECTIVE_NAME,
    STATIC_ETS_STRING_CLASS_DESCRIPTOR, STATIC_JMP_IMM32_OPCODE, STATIC_MIN_VERSION_BYTES,
    STATIC_NOP_OPCODE, STATIC_SOURCE_LANG_ETS, STATIC_VERSION_BYTES, StaticBytecode,
    StaticBytecodeFlags, StaticEntityKind, StaticExceptionType, StaticOperand, decode_static,
    encode_static, relocate_static_entity_id, static_entity_id_slot, static_insn,
};

#[test]
fn static_isa_constants_and_reexports_match_upstream_spec() {
    assert_eq!(STATIC_MIN_VERSION_BYTES, [0, 0, 0, 6]);
    assert_eq!(STATIC_VERSION_BYTES, [0, 1, 0, 7]);
    assert_eq!(STATIC_SOURCE_LANG_ETS, 5);
    assert_eq!(STATIC_ETS_DIRECTIVE_NAME, "eTS");
    assert_eq!(STATIC_ETS_STRING_CLASS_DESCRIPTOR, "Lstd/core/String;");
    assert_eq!(STATIC_ETS_CTOR_NAME, "<ctor>");
    assert_eq!(STATIC_ETS_CCTOR_NAME, "<cctor>");
    assert_eq!(STATIC_JMP_IMM32_OPCODE, 0x24);
    assert_eq!(STATIC_NOP_OPCODE, 0x00);
}

#[test]
fn roundtrip_across_all_seven_static_opcode_groups_and_narrowest_widths() {
    let f32_bits = Imm(i64::from(1.5f32.to_bits() as i32));
    let f64_bits = Imm((-3.25f64).to_bits() as i64);

    let program = vec![
        // 1. Unprefixed core (`0x00..=0xc4`) + narrow/medium/wide register & immediate formats.
        static_insn::Nop::new(),
        static_insn::Mov::new(Reg(1), Reg(2)), // 4-bit nibbles (2B)
        static_insn::Mov::new(Reg(20), Reg(30)), // 8-bit regs (3B)
        static_insn::Mov::new(Reg(300), Reg(400)), // 16-bit regs (5B)
        static_insn::MovWide::new(Reg(3), Reg(4)),
        static_insn::MovObj::new(Reg(5), Reg(6)),
        static_insn::Movi::new(Reg(1), Imm(7)),
        static_insn::Movi::new(Reg(1), Imm(-5000)),
        static_insn::Movi::new(Reg(1), Imm(1_000_000)),
        static_insn::MoviWide::new(Reg(2), Imm(-9_000_000_000)),
        static_insn::FmoviWide::new(Reg(3), f64_bits),
        static_insn::MovNull::new(Reg(4)),
        static_insn::Ldai::new(Imm(42)),
        static_insn::Ldai::new(Imm(100_000)),
        static_insn::LdaiWide::new(Imm(0x1234_5678_9abc_def0)),
        static_insn::FldaiWide::new(f64_bits),
        static_insn::LdaStr::new(EntityId(0x1122_3344)),
        static_insn::LdaConst::new(Reg(7), EntityId(9)),
        static_insn::LdaType::new(EntityId(14)),
        static_insn::LdaNull::new(),
        static_insn::Add2::new(Reg(2)),
        static_insn::Add2v::new(Reg(1), Reg(2)),
        static_insn::Addiv::new(Reg(1), Reg(2), Imm(15)),
        static_insn::Div::new(Reg(3), Reg(4)),
        static_insn::Newobj::new(Reg(5), EntityId(13)),
        static_insn::Newarr::new(Reg(6), Reg(1), EntityId(15)),
        static_insn::Lenarr::new(Reg(6)),
        static_insn::Checkcast::new(EntityId(13)),
        static_insn::CheckcastNonnull::new(EntityId(13)),
        static_insn::Isinstance::new(EntityId(13)),
        static_insn::Ldobj::new(Reg(5), EntityId(2)),
        static_insn::StobjObj::new(Reg(5), EntityId(3)),
        static_insn::LdstaticWide::new(EntityId(4)),
        // 2. `any` (`0xeb`) dynamic interop group.
        StaticBytecode::AnyLdbyname(Reg(1), EntityId(0x200), Imm(1)),
        StaticBytecode::AnyStbynameV(Reg(2), Reg(1), EntityId(0x204), Imm(2)),
        StaticBytecode::AnyLdbyidx(Reg(1), Imm(3)),
        StaticBytecode::AnyIsinstance(Reg(2), Imm(4)),
        StaticBytecode::AnyCall0(Reg(1), Imm(5)),
        // 3. `f32` (`0xec`) IEEE-754 single-precision group.
        StaticBytecode::Fmovi(Reg(2), f32_bits),
        StaticBytecode::Fldai(f32_bits),
        StaticBytecode::Fadd2(Reg(2)),
        StaticBytecode::Fmul2v(Reg(3), Reg(2)),
        StaticBytecode::Fcmpl(Reg(2)),
        StaticBytecode::F32tof64,
        StaticBytecode::F64tof32,
        // 4. `cast` (`0xed`) fixed-width scalar conversion group.
        StaticBytecode::I32toi64,
        StaticBytecode::I32toi8,
        StaticBytecode::U32tof64,
        StaticBytecode::I64toi32,
        StaticBytecode::I32tou1,
        // 5. `unsigned` (`0xee`) unsigned integer arithmetic/comparison group.
        StaticBytecode::Ucmp(Reg(2)),
        StaticBytecode::UcmpWide(Reg(3)),
        StaticBytecode::Divu2(Reg(2)),
        StaticBytecode::Modu2vWide(Reg(4), Reg(3)),
        // 6. `bit` (`0xef`) bitwise shift/boolean group.
        StaticBytecode::Not,
        StaticBytecode::NotWide,
        StaticBytecode::And2(Reg(2)),
        StaticBytecode::Or2vWide(Reg(3), Reg(4)),
        StaticBytecode::Xor(Reg(1), Reg(2)),
        StaticBytecode::Ashr2(Reg(1)),
        StaticBytecode::Xori(Imm(-3)),
        // 7. `ets` (`0xff`) ArkTS 1.2 runtime & stackless coroutine group.
        StaticBytecode::EtsLdobjName(Reg(5), EntityId(7)),
        StaticBytecode::EtsStobjNameObj(Reg(5), EntityId(8)),
        StaticBytecode::EtsCallNameShort(EntityId(10), Reg(5), Reg(1)),
        StaticBytecode::EtsLdnullvalue,
        StaticBytecode::EtsMovnullvalue(Reg(8)),
        StaticBytecode::EtsIsnullvalue,
        StaticBytecode::EtsEquals(Reg(5), Reg(8)),
        StaticBytecode::EtsStrictequals(Reg(5), Reg(8)),
        StaticBytecode::EtsTypeof(Reg(5)),
        StaticBytecode::EtsIstrue(Reg(5)),
        StaticBytecode::EtsNullcheck,
        StaticBytecode::EtsAsyncAwait(Reg(5)),
        StaticBytecode::EtsAsyncDispatch,
        StaticBytecode::EtsAsyncUnpack(Reg(5)),
        StaticBytecode::EtsAsyncResolve(Reg(5)),
        StaticBytecode::EtsAsyncReject(Reg(5)),
        // Control flow + returns.
        StaticBytecode::Jeqz(Label(79)),
        StaticBytecode::Jmp(Label(80)),
        StaticBytecode::ReturnVoid,
        StaticBytecode::Return,
    ];

    // Validate property flags & exception masks on representative variants.
    assert!(StaticBytecode::Div(Reg(1), Reg(2)).is_throw_ex(StaticExceptionType::X_ARITH));
    assert!(StaticBytecode::Checkcast(EntityId(1)).has_flag(StaticBytecodeFlags::TYPE_ID));
    assert!(StaticBytecode::Checkcast(EntityId(1)).is_throw_ex(StaticExceptionType::X_CAST));
    assert!(
        StaticBytecode::CallVirtShort(EntityId(1), Reg(0), Reg(1))
            .has_flag(StaticBytecodeFlags::CALL_VIRT | StaticBytecodeFlags::ID_SHIFT)
    );
    assert!(StaticBytecode::EtsAsyncAwait(Reg(0)).has_flag(StaticBytecodeFlags::SUSPEND));

    let erek_abc::isa::EncodedCode {
        code: bytes,
        inst_offsets: offsets,
    } = encode_static(&program).expect("encode_static");
    assert_eq!(offsets.len(), program.len());
    // Check narrowest format widths on leading `mov` instructions:
    // `nop` (1B) -> `mov v1,v2` (2B) -> `mov v20,v30` (3B) -> `mov v300,v400` (5B).
    assert_eq!(offsets[0], 0);
    assert_eq!(offsets[1], 1);
    assert_eq!(offsets[2], 3);
    assert_eq!(offsets[3], 6);
    assert_eq!(offsets[4], 11);

    let decoded = decode_static(&bytes).expect("decode_static");
    assert_eq!(decoded.len(), program.len());
    for (idx, ((got_bc, got_off), expected_bc)) in decoded.iter().zip(&program).enumerate() {
        assert_eq!(
            *got_off, offsets[idx],
            "instruction {idx} byte offset mismatch"
        );
        assert_eq!(got_bc, expected_bc, "instruction {idx} mismatch");
    }
}

#[test]
fn id_shift_operand_order_and_static_entity_relocation_across_all_five_domains() {
    let program = vec![
        StaticBytecode::CallShort(EntityId(3), Reg(7), Reg(0)),
        StaticBytecode::Call(EntityId(4), Reg(1), Reg(2), Reg(3), Reg(0)),
        StaticBytecode::CallAccShort(EntityId(5), Reg(9), Imm(1)),
        StaticBytecode::CallVirt(EntityId(6), Reg(10), Reg(11), Reg(0), Reg(0)),
        StaticBytecode::InitobjShort(EntityId(7), Reg(4), Reg(0)),
        StaticBytecode::EtsCallName(EntityId(8), Reg(5), Reg(6), Reg(0), Reg(0)),
        StaticBytecode::LdaStr(EntityId(0x100)),
        StaticBytecode::LdaType(EntityId(12)),
        StaticBytecode::Ldobj(Reg(2), EntityId(19)),
        StaticBytecode::EtsLdobjName(Reg(2), EntityId(21)),
        StaticBytecode::LdaConst(Reg(3), EntityId(2)),
        StaticBytecode::ReturnVoid,
    ];

    // Verify `id_shift` ISA operand order puts `StaticOperand::Entity(MethodId, _)` first.
    assert_eq!(
        program[0].operands(),
        vec![
            StaticOperand::Entity(StaticEntityKind::MethodId, 3),
            StaticOperand::Reg(7),
            StaticOperand::Reg(0),
        ]
    );
    assert_eq!(
        program[2].operands(),
        vec![
            StaticOperand::Entity(StaticEntityKind::MethodId, 5),
            StaticOperand::Reg(9),
            StaticOperand::Imm(1),
        ]
    );

    let erek_abc::isa::EncodedCode {
        code: mut bytes,
        inst_offsets: offsets,
    } = encode_static(&program).expect("encode_static");

    // Patch all 5 static entity domains in place using `relocate_static_entity_id`:
    // 1) MethodId (`u16` on `call.short`),
    // 2) StringId (`u32` on `lda.str`),
    // 3) TypeId (`u16` on `lda.type`),
    // 4) FieldId (`u16` on `ldobj` and `u32` zero-extended `id_32` on `ets.ldobj.name`),
    // 5) LiteralarrayId (`u32` on `lda.const`).
    assert_eq!(
        static_entity_id_slot(&bytes[offsets[0] as usize..], 0),
        Ok((2, 2))
    );
    assert_eq!(
        static_entity_id_slot(&bytes[offsets[6] as usize..], 0),
        Ok((1, 4))
    );
    assert_eq!(
        static_entity_id_slot(&bytes[offsets[9] as usize..], 0),
        Ok((3, 4))
    );

    relocate_static_entity_id(&mut bytes[offsets[0] as usize..], 0, EntityId(333)).unwrap();
    relocate_static_entity_id(&mut bytes[offsets[6] as usize..], 0, EntityId(0x00ab_cdef)).unwrap();
    relocate_static_entity_id(&mut bytes[offsets[7] as usize..], 0, EntityId(444)).unwrap();
    relocate_static_entity_id(&mut bytes[offsets[8] as usize..], 0, EntityId(555)).unwrap();
    relocate_static_entity_id(&mut bytes[offsets[9] as usize..], 0, EntityId(666)).unwrap();
    relocate_static_entity_id(&mut bytes[offsets[10] as usize..], 0, EntityId(77)).unwrap();

    // Missing second entity operand index or u16 overflow must fail honestly without mutating.
    assert_eq!(
        static_entity_id_slot(&bytes[offsets[0] as usize..], 1),
        Err(ModernEntitySlotFault::MissingOperand)
    );
    assert_eq!(
        relocate_static_entity_id(&mut bytes[offsets[0] as usize..], 0, EntityId(70_000)),
        Err(RelocationError::IdOutOfRange(70_000))
    );

    let decoded = decode_static(&bytes).expect("decode_static after relocation");
    assert_eq!(
        decoded[0].0,
        StaticBytecode::CallShort(EntityId(333), Reg(7), Reg(0))
    );
    assert_eq!(decoded[6].0, StaticBytecode::LdaStr(EntityId(0x00ab_cdef)));
    assert_eq!(decoded[7].0, StaticBytecode::LdaType(EntityId(444)));
    assert_eq!(decoded[8].0, StaticBytecode::Ldobj(Reg(2), EntityId(555)));
    assert_eq!(
        decoded[9].0,
        StaticBytecode::EtsLdobjName(Reg(2), EntityId(666))
    );
    assert_eq!(
        decoded[10].0,
        StaticBytecode::LdaConst(Reg(3), EntityId(77))
    );
}

#[test]
fn fenwick_branch_relaxation_across_imm8_imm16_imm32_and_far_conditional_trampolines() {
    // Build a > 40 KiB static instruction stream exercising:
    // - short `imm8` branch,
    // - medium `imm16` branch (> 127 bytes),
    // - wide `jmp imm32` (> 32,767 bytes),
    // - forward and backward > 32,767-byte conditional jumps (`jeqz`, `jne.obj`, `jlt`)
    //   requiring inverted conditional + `jmp imm32` (`0x24`) trampolines, AND
    // - a terminal > 32,767-byte backward conditional jump as the final instruction
    //   requiring the trailing `STATIC_NOP_OPCODE (0x00)` fallthrough target!
    let mut program = Vec::with_capacity(9_000);
    program.push(StaticBytecode::Jmp(Label(2))); // imm8
    program.push(StaticBytecode::Nop);
    // Target 2: conditional forward jump across > 40 KiB to `far_target`.
    let far_cond_idx = program.len();
    program.push(StaticBytecode::Jeqz(Label(0))); // patched below
    let medium_jmp_idx = program.len();
    program.push(StaticBytecode::Jmp(Label(0))); // patched to +60 insns (~300B -> imm16)

    // 8,500 × 5-byte `lda.str` instructions = 42,500 bytes (> 32,767 i16 max!).
    for i in 0..8_500u32 {
        program.push(StaticBytecode::LdaStr(EntityId(100 + (i % 16))));
    }
    let medium_target = (medium_jmp_idx + 60) as u32;
    program[medium_jmp_idx] = StaticBytecode::Jmp(Label(medium_target));

    let far_target = program.len() as u32;
    program[far_cond_idx] = StaticBytecode::Jeqz(Label(far_target));

    // Unconditional backward `jmp imm32` > 42 KiB + terminal backward conditional jump.
    program.push(StaticBytecode::JneObj(Reg(1), Label(2)));
    program.push(StaticBytecode::Jmp(Label(2)));
    program.push(StaticBytecode::Jlt(Reg(2), Label(0))); // final insn -> needs trailing `nop`!

    let erek_abc::isa::EncodedCode {
        code: bytes,
        inst_offsets: offsets,
    } = encode_static(&program).expect("encode_static >40 KiB");
    assert!(bytes.len() > 42_500);
    // Final byte must be `STATIC_NOP_OPCODE` synthesized for the terminal trampoline!
    assert_eq!(bytes.last().copied(), Some(STATIC_NOP_OPCODE));
    // First relaxed trampoline (`far_cond_idx`) emits an inverted `jnez` followed by `0x24` (`jmp imm32`).
    let tramp_off = offsets[far_cond_idx] as usize;
    assert_eq!(bytes[tramp_off + 2], STATIC_JMP_IMM32_OPCODE);

    let decoded = decode_static(&bytes).expect("decode_static relaxed >40 KiB stream");
    // 3 conditional jumps relaxed (+1 `jmp imm32` each) + 1 trailing `nop` = +4 instructions.
    assert_eq!(decoded.len(), program.len() + 4);
    assert_eq!(decoded.last().map(|(bc, _)| *bc), Some(StaticBytecode::Nop));
}

#[test]
fn unassigned_opcodes_truncations_and_invalid_jumps_report_exact_errors() {
    // 1. Unassigned 1-byte unprefixed opcodes (including `0xf0`, `0xc5`, `0xfe`) MUST
    //    return `DecodeError::InvalidOpcode(offset)`, never `Truncated`!
    for bad_op in [0xc5u8, 0xd0, 0xea, 0xf0, 0xf8, 0xfe] {
        assert_eq!(
            decode_static(&[bad_op]),
            Err(DecodeError::InvalidOpcode(0)),
            "1-byte unassigned opcode {bad_op:#04x} must report InvalidOpcode(0)"
        );
        assert_eq!(
            decode_static(&[STATIC_NOP_OPCODE, bad_op]),
            Err(DecodeError::InvalidOpcode(1)),
            "unassigned opcode {bad_op:#04x} after nop must report InvalidOpcode(1)"
        );
    }

    // 2. Bare 1-byte valid prefix opcodes (`0xeb..=0xef`, `0xff`) without sub-opcode byte
    //    must report `DecodeError::Truncated(offset)`.
    for prefix in [0xebu8, 0xec, 0xed, 0xee, 0xef, 0xff] {
        assert_eq!(
            decode_static(&[prefix]),
            Err(DecodeError::Truncated(0)),
            "bare prefix {prefix:#04x} must report Truncated(0)"
        );
    }

    // 3. 2-byte unassigned prefixed sub-opcode (`[prefix, 0xfe]`) must report `InvalidOpcode`.
    for prefix in [0xebu8, 0xec, 0xed, 0xee, 0xef, 0xff] {
        assert_eq!(
            decode_static(&[prefix, 0xfe]),
            Err(DecodeError::InvalidOpcode(0)),
            "unassigned sub-opcode [{prefix:#04x}, 0xfe] must report InvalidOpcode(0)"
        );
    }

    // 4. Truncated operand payload (`0x18` = `lda.str id32`, 5 bytes total).
    assert_eq!(
        decode_static(&[0x18, 0x01, 0x02]),
        Err(DecodeError::Truncated(0))
    );

    // 5. Out-of-bounds & mid-instruction jump byte displacements.
    // `0x22` = `jmp imm8`: `[0x22, 0x10]` jumps to byte 16 (past 2-byte buffer).
    assert_eq!(
        decode_static(&[0x22, 0x10]),
        Err(DecodeError::InvalidJumpTarget {
            offset: 0,
            target: 16,
        })
    );
    // Jump landing inside the middle of a 5-byte `lda.str` (`[0x18, 1, 0, 0, 0, 0x22, -3i8 as u8]`).
    assert_eq!(
        decode_static(&[0x18, 1, 0, 0, 0, 0x22, (-3i8) as u8]),
        Err(DecodeError::InvalidJumpTarget {
            offset: 5,
            target: 2,
        })
    );

    // 6. `encode_static` rejects out-of-bounds `Label`.
    assert_eq!(
        encode_static(&[StaticBytecode::Jmp(Label(5)), StaticBytecode::ReturnVoid]),
        Err(EncodeError::LabelOutOfBounds(5, 2))
    );
}
