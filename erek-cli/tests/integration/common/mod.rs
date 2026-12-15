//! Synthetic fixture builders for erek-cli tests.
//!
//! Zero binary fixtures: the mini ZIP writer below produces STORED-only
//! archives (the restricted container dialect erek-pkg reads), and
//! [`tiny_abc`] synthesizes a minimal valid .abc through
//! `erek_abc::Builder` (precedent: tests/lift-decompile/n74_*.rs).
#![allow(
    dead_code,
    reason = "shared fixture helpers are selectively used across integration test submodules"
)]

use std::path::PathBuf;

use erek::abc as erek_abc;
use erek_abc::{AccessFlags, Builder, Type};

// ---------------------------------------------------------------------------
// Mini ZIP writer (STORED entries only — ~50 lines by design)
// ---------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

fn w16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn w32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Build a STORED-only ZIP archive from (name, data) pairs.
pub fn zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut local_offsets = Vec::new();
    for (name, data) in entries {
        local_offsets.push(out.len() as u32);
        w32(&mut out, 0x0403_4b50); // local file header
        w16(&mut out, 20); // version needed
        w16(&mut out, 0); // flags
        w16(&mut out, 0); // method: STORED
        w16(&mut out, 0); // mod time
        w16(&mut out, 0); // mod date
        w32(&mut out, crc32(data));
        w32(&mut out, data.len() as u32); // compressed size
        w32(&mut out, data.len() as u32); // uncompressed size
        w16(&mut out, name.len() as u16);
        w16(&mut out, 0); // extra len
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
    }
    let cd_offset = out.len() as u32;
    for ((name, data), local) in entries.iter().zip(&local_offsets) {
        w32(&mut out, 0x0201_4b50); // central directory entry
        w16(&mut out, 20); // version made by
        w16(&mut out, 20); // version needed
        w16(&mut out, 0); // flags
        w16(&mut out, 0); // method: STORED
        w16(&mut out, 0); // mod time
        w16(&mut out, 0); // mod date
        w32(&mut out, crc32(data));
        w32(&mut out, data.len() as u32);
        w32(&mut out, data.len() as u32);
        w16(&mut out, name.len() as u16);
        w16(&mut out, 0); // extra len
        w16(&mut out, 0); // comment len
        w16(&mut out, 0); // disk start
        w16(&mut out, 0); // internal attrs
        w32(&mut out, 0); // external attrs
        w32(&mut out, *local);
        out.extend_from_slice(name.as_bytes());
    }
    let cd_size = out.len() as u32 - cd_offset;
    w32(&mut out, 0x0605_4b50); // end of central directory
    w16(&mut out, 0);
    w16(&mut out, 0);
    w16(&mut out, entries.len() as u16);
    w16(&mut out, entries.len() as u16);
    w32(&mut out, cd_size);
    w32(&mut out, cd_offset);
    w16(&mut out, 0); // comment len
    out
}

// ---------------------------------------------------------------------------
// Container builders
// ---------------------------------------------------------------------------

/// Stage-model module manifest carrying the given module name.
pub fn module_json(name: &str) -> Vec<u8> {
    format!(r#"{{"app":{{"bundleName":"com.example.t"}},"module":{{"name":"{name}"}}}}"#)
        .into_bytes()
}

/// A `.hap`-shaped archive: `module.json` + `ets/modules.abc`.
pub fn hap(module_name: &str, abc: &[u8]) -> Vec<u8> {
    zip(&[
        ("module.json", &module_json(module_name)),
        ("ets/modules.abc", abc),
    ])
}

/// A `.hap` without a manifest (name falls back to provenance).
pub fn hap_no_manifest(abc: &[u8]) -> Vec<u8> {
    zip(&[("ets/modules.abc", abc)])
}

/// An `.app`-shaped archive: nested haps as top-level entries.
pub fn app(nested: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let entries: Vec<(&str, &[u8])> = nested.iter().map(|(n, b)| (*n, b.as_slice())).collect();
    zip(&entries)
}

// ---------------------------------------------------------------------------
// Synthetic .abc
// ---------------------------------------------------------------------------

/// Minimal valid .abc: 12.x file, global class, one static method
/// `func_main_0() { return; }` (the real entry-point name, so the
/// decompiler's `--call-entry` path is exercisable).
pub fn tiny_abc() -> Vec<u8> {
    let mut b = Builder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    let proto = b.create_proto(Type::Void, &[]);
    let code = erek_abc::isa::encode(&[erek_abc::isa::Bytecode::Return])
        .unwrap()
        .code;
    b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 4, 0);
    b.deduplicate();
    b.finalize().expect("tiny_abc must finalize")
}

/// Minimal valid `0.1.0.7` static (`static_core` / ArkTS 1.2) `.abc`:
/// one defined class `LETSGLOBAL;` with one static method `main(): void { return.void; }`.
pub fn tiny_static_abc() -> Vec<u8> {
    use erek_abc::StaticAbcBuilder;
    use erek_abc::isa::StaticBytecode;
    use erek_abc::static_builder::StaticType;

    let mut b = StaticAbcBuilder::new();
    let cls = b.add_class("LETSGLOBAL;", AccessFlags::PUBLIC);
    let proto = b.add_proto(StaticType::Void, &[]);
    let main = b.add_method(
        cls,
        "main",
        proto,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(main, 0, 0, &[StaticBytecode::ReturnVoid])
        .expect("encode static body");
    b.finalize().expect("tiny_static_abc must finalize")
}

/// Decode-ok / lift-fail fixture: `f()` carrying `jeqnull` (`ADR-07`).
/// The fused compare-and-branch family has zero comparison semantics in
/// `isa.yaml` and FATALs in the C++ interpreter, so the lifter rejects it
/// loudly (`LiftError::UnsupportedFusedCompareBranch`). The file itself decodes
/// cleanly, so CLI commands reach their lift stage and must map the failure to
/// a tool error.
pub fn lift_fail_abc() -> Vec<u8> {
    use erek_abc::isa::{Bytecode, Label};
    let mut b = Builder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    let proto = b.create_proto(Type::Void, &[]);
    let code = erek_abc::isa::encode(&[
        Bytecode::Jeqnull(Label(0)), // 0: unsupported fused compare-branch
        Bytecode::Returnundefined,   // 1
    ])
    .unwrap()
    .code;
    b.class_add_method(cls, "f", proto, AccessFlags::STATIC, &code, 1, 0);
    b.deduplicate();
    b.finalize().expect("lift_fail_abc must finalize")
}

/// `func_main_0() { return 1 + 2; }` — a constant-foldable body, so the
/// erek-opt pipeline reports a change (the `optimized_changed` stat and
/// the dispatch layer's ", optimized" summary tag).
pub fn foldable_abc() -> Vec<u8> {
    use erek_abc::isa::{Bytecode, Imm, Reg};
    let mut b = Builder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    let proto = b.create_proto(Type::Void, &[]);
    let code = erek_abc::isa::encode(&[
        Bytecode::Ldai(Imm(1)),         // 0: acc = 1
        Bytecode::Sta(Reg(0)),          // 1: v0 = 1
        Bytecode::Ldai(Imm(2)),         // 2: acc = 2
        Bytecode::Add2(Imm(0), Reg(0)), // 3: acc = 2 + v0
        Bytecode::Return,               // 4: return acc
    ])
    .unwrap()
    .code;
    b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 4, 3);
    b.deduplicate();
    b.finalize().expect("foldable_abc must finalize")
}

/// Matching OpenHarmony `arkguard` `nameCache.json` for [`obfuscated_abc`].
pub const OBFUSCATED_NAME_CACHE_JSON: &str = r##"{
  "entryPackageInfo": "entry|1.0.0",
  "PropertyCache": {
    "secretToken": "a"
  },
  "entry/src/main/ets/pages/LoginPage.ets": {
    "obfName": "entry/src/main/ets/a/b.ets",
    "IdentifierCache": {
      "#sendCredentials:10:25": "g1"
    },
    "MemberMethodCache": {}
  }
}"##;

/// Synthetic obfuscated `--merge-abc` fixture (`L&com.example.app/entry/ets/a/b&;`)
/// containing `g1(obj) { obj.a = TAINT; print(obj); }` invoked from `func_main_0() { g1(BOX); }`.
pub fn obfuscated_abc() -> Vec<u8> {
    use erek_abc::SourceLang;
    use erek_abc::builder::CodeEntity;
    use erek_abc::isa::{Bytecode, EncodedCode, EntityId, Imm, Reg};

    let mut b = Builder::new();
    b.set_api(12, "");
    let rec = b.add_class("L&com.example.app/entry/ets/a/b&;");
    b.class_set_source_lang(rec, SourceLang::EcmaScript);
    let proto = b.create_proto(Type::Void, &[]);
    let placeholder = EntityId(u16::MAX as u32);

    // `num_vregs = 2, num_args = 4`: `Reg(5)` is formal parameter 0 (`obj`).
    let EncodedCode {
        code: g1_code,
        inst_offsets: g1_off,
    } = erek_abc::isa::encode(&[
        Bytecode::Tryldglobalbyname(Imm(0), placeholder), // 0: acc = TAINT
        Bytecode::Stobjbyname(Imm(1), placeholder, Reg(5)), // 1: obj.a = acc
        Bytecode::Tryldglobalbyname(Imm(2), placeholder), // 2: acc = print
        Bytecode::Callarg1(Imm(3), Reg(5)),               // 3: print(obj)
        Bytecode::Returnundefined,                        // 4
    ])
    .unwrap();
    let g1 = b.class_add_method(rec, "g1", proto, AccessFlags::STATIC, &g1_code, 2, 4);
    let s_taint = b.add_string("TAINT");
    let s_prop_a = b.add_string("a");
    let s_print = b.add_string("print");
    b.relocate_code_id(g1, g1_off[0], 0, CodeEntity::String(s_taint))
        .unwrap();
    b.relocate_code_id(g1, g1_off[1], 0, CodeEntity::String(s_prop_a))
        .unwrap();
    b.relocate_code_id(g1, g1_off[2], 0, CodeEntity::String(s_print))
        .unwrap();

    let EncodedCode {
        code: main_code,
        inst_offsets: main_off,
    } = erek_abc::isa::encode(&[
        Bytecode::Definefunc(Imm(0), placeholder, Imm(1)), // 0: acc = g1
        Bytecode::Sta(Reg(0)),                             // 1: v0 = g1
        Bytecode::Tryldglobalbyname(Imm(1), placeholder),  // 2: acc = BOX
        Bytecode::Sta(Reg(1)),                             // 3: v1 = BOX
        Bytecode::Lda(Reg(0)),                             // 4: acc = g1
        Bytecode::Callarg1(Imm(2), Reg(1)),                // 5: g1(BOX)
        Bytecode::Returnundefined,                         // 6
    ])
    .unwrap();
    let main = b.class_add_method(
        rec,
        "func_main_0",
        proto,
        AccessFlags::STATIC,
        &main_code,
        4,
        3,
    );
    let s_box = b.add_string("BOX");
    b.relocate_code_id(main, main_off[0], 0, CodeEntity::Method(g1))
        .unwrap();
    b.relocate_code_id(main, main_off[2], 0, CodeEntity::String(s_box))
        .unwrap();
    b.deduplicate();
    b.finalize().expect("obfuscated_abc must finalize")
}

/// Minimal valid Hermes `v96` `.hbc` bundle (`global() { return "hbc-ok"; }`).
pub fn tiny_hbc() -> Vec<u8> {
    use erek::hbc::{FunctionSpec, HbcBuilder};
    use erek::hbc_isa::{HbcOp, HbcVersion, Reg};

    let mut b = HbcBuilder::new(HbcVersion::V96);
    let global = b.add_string("global");
    let msg = b.add_string("hbc-ok");
    b.add_function(FunctionSpec::new(
        global,
        1,
        2,
        vec![
            HbcOp::LoadConstString {
                dst: Reg(0),
                str_id: msg,
            },
            HbcOp::Ret { value: Reg(0) },
        ],
    ));
    b.build().expect("tiny_hbc must build")
}

// ---------------------------------------------------------------------------
// Scratch directories
// ---------------------------------------------------------------------------

/// Fresh per-test scratch directory under the system temp dir.
pub fn tempdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("abcd-cli-test-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}
