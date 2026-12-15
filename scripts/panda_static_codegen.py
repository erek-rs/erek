#!/usr/bin/env python3
"""Pure-Python zero-recursion static_core + ETS ISA code generator (#36, #62, #64).

Consumes the read-only `vendor/static_core/` YAML/spec bundle (`static_core/isa/isa.yaml`,
`static_core/plugins/ets/isa/isa.yaml`, `static_core/libarkfile/types.yaml`, and
`static_core/plugins/ets/ets_plugin_options.yaml`) and generates deterministic pure-Rust
static bytecode tables (`erek-abc/src/isa/generated/static_bytecode.rs`) with zero Ruby,
zero C/C++, and zero recursion.
"""

from __future__ import annotations

import hashlib
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import panda_codegen


# SHA-256 drift locks on upstream Ruby `.rb` ISA combiners/models ported here.
PORTED_STATIC_TEMPLATE_SHA256: Dict[str, str] = {
    "static_core/isa/combine.rb": "7e03ab160048a78ee49b4cca6dda09b099918e90b7d25482f57c65fdce549fe6",
    "static_core/isa/isapi.rb": "cbc1c161278bc39dfcf9b8d50a5a899c654ed0d8d131168c86c19ab1dc67e730",
    "static_core/libarkfile/pandafile_isapi.rb": "449ea281213f85ef692d0e2ee04083f978aa259a8e0b6452beb1aa42d33f1f12",
}


STATIC_INVERT_JUMP_MNEMONIC: Dict[str, str] = {
    "jeq": "jne",
    "jne": "jeq",
    "jeq.obj": "jne.obj",
    "jne.obj": "jeq.obj",
    "jeqz": "jnez",
    "jnez": "jeqz",
    "jeqz.obj": "jnez.obj",
    "jnez.obj": "jeqz.obj",
    "jlt": "jge",
    "jge": "jlt",
    "jle": "jgt",
    "jgt": "jle",
    "jltz": "jgez",
    "jgez": "jltz",
    "jlez": "jgtz",
    "jgtz": "jlez",
}


def fail_static(msg: str) -> "NoReturn":  # type: ignore[name-defined]
    raise RuntimeError(f"panda_static_codegen: {msg}")


def verify_ported_static_template_hashes(static_vendor_dir: pathlib.Path) -> None:
    drifted: List[str] = []
    for rel, expected in sorted(PORTED_STATIC_TEMPLATE_SHA256.items()):
        fpath = static_vendor_dir / rel
        if not fpath.is_file():
            drifted.append(f"  - missing upstream static template: {rel}")
            continue
        got = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if got != expected:
            drifted.append(
                f"  - upstream static template changed: {rel} "
                f"(expected {expected[:12]}..., got {got[:12]}...)"
            )
    if drifted:
        fail_static(
            "upstream static_core `.rb` generator scripts drifted from "
            "`scripts/panda_static_codegen.py`;\n"
            "audit the upstream diff and update `panda_static_codegen.py` + "
            "`PORTED_STATIC_TEMPLATE_SHA256`:\n" + "\n".join(drifted)
        )


@dataclass(frozen=True)
class StaticFormatSlot:
    name: str
    width: int
    offset: int


class StaticFormat:
    def __init__(self, name: str) -> None:
        self.name = name
        self.prefixed = name.startswith("pref_")
        pretty = re.sub(r"^op_", "", name)
        pretty = re.sub(r"imm[0-9]?", "imm", pretty)
        pretty = re.sub(r"v[0-9]?", "v", pretty)
        pretty = re.sub(r"_([0-9]+)", r"\1", pretty)
        self.pretty = pretty

        bits_parts = [p for p in re.sub(r"[a-z]", "", pretty).split("_") if p]
        bits = sum(int(p) for p in bits_parts)
        if bits % 8 != 0:
            fail_static(f"incorrect static format bit width in {name}")
        self.size = (bits // 8) + (2 if self.prefixed else 1)

        self.encoding: Dict[str, StaticFormatSlot] = {}
        if not name.endswith("_none"):
            offset = 16 if self.prefixed else 8
            stripped = name
            if stripped.startswith("pref_"):
                stripped = stripped[5:]
            if stripped.startswith("op_"):
                stripped = stripped[3:]
            if stripped.startswith("none_"):
                stripped = stripped[5:]
            parts = stripped.split("_")
            if len(parts) % 2 != 0:
                fail_static(f"malformed static format {name}")
            for i in range(0, len(parts), 2):
                sname = parts[i]
                swidth = int(parts[i + 1])
                self.encoding[sname] = StaticFormatSlot(sname, swidth, offset)
                offset += swidth


@dataclass(frozen=True)
class StaticOperandSpec:
    raw_name: str
    name: str
    srcdst: str
    type: str
    width: int = 0
    offset: int = 0

    @property
    def is_reg(self) -> bool:
        return self.name == "v"

    @property
    def is_acc(self) -> bool:
        return self.name == "acc"

    @property
    def is_imm(self) -> bool:
        return self.name == "imm"

    @property
    def is_float_imm(self) -> bool:
        return self.is_imm and self.type in ("f32", "f64")

    @property
    def is_signed_imm(self) -> bool:
        return self.is_imm and self.type in ("i8", "i16", "i32", "i64")

    @property
    def is_unsigned_imm(self) -> bool:
        return self.is_imm and self.type in ("u1", "u2", "u4", "u8", "u16", "u32", "u64")

    @property
    def is_id(self) -> bool:
        return self.name in (
            "method_id",
            "type_id",
            "field_id",
            "string_id",
            "literalarray_id",
        )

    @property
    def is_dst(self) -> bool:
        return self.srcdst in ("inout", "out")

    @property
    def is_src(self) -> bool:
        return self.srcdst in ("inout", "in")


@dataclass(frozen=True)
class StaticPrefix:
    name: str
    description: str
    opcode_idx: int
    is_public: bool


def parse_static_acc_sig(sig: str) -> List[StaticOperandSpec]:
    res: List[StaticOperandSpec] = []
    if "->" in sig:
        m = re.search(r"inout:(\w+)->(\w+)", sig)
        if not m:
            fail_static(f"unexpected acc signature: {sig}")
        res.append(StaticOperandSpec("acc", "acc", "out", m.group(2)))
        res.append(StaticOperandSpec("acc", "acc", "in", m.group(1)))
    elif ":" in sig:
        m = re.search(r"(\w+):(\w+)", sig)
        if not m:
            fail_static(f"unexpected acc signature: {sig}")
        srcdst, ty = m.group(1), m.group(2)
        if srcdst == "inout":
            res.append(StaticOperandSpec("acc", "acc", "out", ty))
            res.append(StaticOperandSpec("acc", "acc", "in", ty))
        else:
            res.append(StaticOperandSpec("acc", "acc", srcdst, ty))
    elif sig != "none":
        fail_static(f"unexpected acc signature: {sig}")
    return res


def static_mnemonic_to_camel(mnemonic: str) -> str:
    return "".join(
        "Wide" if p == "64" else p.capitalize() for p in mnemonic.split(".")
    )


def static_entity_kind_variant(name: str) -> str:
    return "".join(p.capitalize() for p in name.split("_"))


class StaticInstruction:
    def __init__(
        self,
        raw: Dict[str, Any],
        opcode_byte: int,
        is_public: bool,
        fmt: StaticFormat,
        prefix: Optional[StaticPrefix],
    ) -> None:
        self.raw = raw
        self.sig: str = str(raw["sig"])
        self.acc: str = str(raw.get("acc", "none"))
        self.format = fmt
        self.prefix = prefix
        self.is_public = is_public
        self.opcode_byte = opcode_byte
        if prefix is not None:
            self.opcode_idx = (opcode_byte << 8) | prefix.opcode_idx
        else:
            self.opcode_idx = opcode_byte

        self.mnemonic = self.sig.split(" ")[0]
        self.stripped_mnemonic = self.mnemonic.split(".")[0]
        self.namespace: str = str(raw.get("namespace") or "core")
        self.exceptions: List[str] = list(raw.get("exceptions") or ["x_none"])

        self.operands: List[StaticOperandSpec] = []
        if " " in self.sig:
            _, ops_part = self.sig.split(" ", 1)
            for rop in ops_part.split(", "):
                raw_name, srcdst, otype = panda_codegen.parse_op_sig(rop)
                key = "id" if raw_name.endswith("id") else raw_name
                if key not in fmt.encoding:
                    fail_static(
                        f"operand key {key!r} missing in format {fmt.name} for {self.sig}"
                    )
                enc = fmt.encoding[key]
                norm_name = re.sub(r"[0-9]", "", raw_name)
                self.operands.append(
                    StaticOperandSpec(
                        raw_name=raw_name,
                        name=norm_name,
                        srcdst=srcdst,
                        type=otype,
                        width=enc.width,
                        offset=enc.offset,
                    )
                )

        acc_ops = parse_static_acc_sig(self.acc)
        for op in self.operands:
            if op.is_dst and op.is_src:
                acc_ops.append(
                    StaticOperandSpec(
                        op.raw_name, op.name, "out", op.type, op.width, op.offset
                    )
                )
                acc_ops.append(
                    StaticOperandSpec(
                        op.raw_name, op.name, "in", op.type, op.width, op.offset
                    )
                )
            else:
                acc_ops.append(op)
        self.acc_and_operands = acc_ops

        acc_read = any(o.is_acc and o.is_src for o in acc_ops)
        acc_write = any(o.is_acc and o.is_dst for o in acc_ops)
        acc_none = not any(o.is_acc for o in acc_ops)

        base_props = list(raw.get("properties") or [])
        real_props = [
            p for p in base_props if p not in ("acc_write", "acc_read", "acc_none")
        ]
        if acc_write:
            real_props.append("acc_write")
        if acc_read:
            real_props.append("acc_read")
        if acc_none:
            real_props.append("acc_none")
        self.real_properties = real_props

    @property
    def is_jump(self) -> bool:
        return "jump" in self.real_properties

    @property
    def is_conditional(self) -> bool:
        return "conditional" in self.real_properties

    @property
    def is_return(self) -> bool:
        return "return" in self.real_properties

    @property
    def is_unconditional_throw(self) -> bool:
        return self.mnemonic == "throw"

    @property
    def is_range(self) -> bool:
        return (
            "short_long_range" in self.real_properties
            and ".range" in self.mnemonic
        ) or self.mnemonic.endswith(".range")


class StaticIsaModel:
    def __init__(
        self,
        core_data: Dict[str, Any],
        ets_data: Dict[str, Any],
        types_data: Dict[str, Any],
        ets_opts_data: Dict[str, Any],
    ) -> None:
        # Merge core + ets plugin identically to static_core/isa/combine.rb
        merged: Dict[str, Any] = {}
        for k, v in core_data.items():
            if isinstance(v, list):
                merged[k] = list(v)
            elif isinstance(v, dict):
                merged[k] = dict(v)
            else:
                merged[k] = v

        for group in ets_data.get("groups", []):
            for ins in group.get("instructions", []):
                if not ins.get("prefix"):
                    fail_static(f"ETS plugin instruction missing prefix: {ins}")

        for attr, pval in ets_data.items():
            if attr not in merged:
                fail_static(f"unknown ETS plugin ISA attribute: {attr}")
            if isinstance(merged[attr], dict) and isinstance(pval, dict):
                merged[attr].update(pval)
            elif isinstance(merged[attr], list) and isinstance(pval, list):
                merged[attr].extend(pval)
            else:
                fail_static(f"cannot merge static ISA attribute: {attr}")

        self.version = str(merged["version"])
        self.min_version = str(merged["min_version"])
        self.properties: List[Dict[str, str]] = list(merged["properties"]) + [
            {"tag": "acc_none", "description": "Doesn't use accumulator register."},
            {
                "tag": "acc_read",
                "description": "Use accumulator as a first source operand.",
            },
            {
                "tag": "acc_write",
                "description": "Use accumulator as a destination operand.",
            },
        ]
        self.exceptions: List[Dict[str, str]] = list(merged["exceptions"])
        self.types_list: List[Dict[str, Any]] = list(types_data["types"])

        # Extract ETS language metadata from ets_plugin_options.yaml
        ets_list = ets_opts_data.get("ETS")
        if ets_list is None:
            # Top-level list item `- ETS:` in ets_plugin_options.yaml
            plugins_seq = ets_opts_data if isinstance(ets_opts_data, list) else []
            for entry in plugins_seq:
                if isinstance(entry, dict) and "ETS" in entry:
                    ets_list = entry["ETS"]
                    break
        if not isinstance(ets_list, dict):
            fail_static("could not locate ETS entry in ets_plugin_options.yaml")
        self.ets_lang_enum_id = int(ets_list["lang_enum_id"])
        self.ets_directive_name = str(ets_list["directive_name"])
        self.ets_string_descriptor = str(ets_list["string_class_descriptor"])
        self.ets_ctor_name = str(ets_list["ctor_name"])
        self.ets_cctor_name = str(ets_list["cctor_name"])

        # PrefixOpcodeAssigner: public first, private from 255 downward
        occupied_pref: set[int] = set()
        prefs_pub: List[StaticPrefix] = []
        prefs_priv: List[StaticPrefix] = []
        for rp in merged.get("prefixes", []):
            if rp.get("opcode_idx") is not None:
                op = int(rp["opcode_idx"])
                if op in occupied_pref:
                    fail_static(f"duplicate prefix opcode_idx {op}")
                occupied_pref.add(op)
                prefs_pub.append(
                    StaticPrefix(rp["name"], rp.get("description", ""), op, True)
                )
        for rp in merged.get("prefixes", []):
            if rp.get("opcode_idx") is None:
                candidates = [x for x in range(256) if x not in occupied_pref]
                if not candidates:
                    fail_static("exhausted prefix opcodes")
                op = max(candidates)
                occupied_pref.add(op)
                prefs_priv.append(
                    StaticPrefix(rp["name"], rp.get("description", ""), op, False)
                )
        self.prefixes: List[StaticPrefix] = sorted(
            prefs_pub + prefs_priv, key=lambda p: p.opcode_idx
        )
        self.prefix_by_name: Dict[str, StaticPrefix] = {
            p.name: p for p in self.prefixes
        }

        # Expand group -> instruction -> format instances
        expanded_raw: List[Dict[str, Any]] = []
        format_by_name: Dict[str, StaticFormat] = {}
        for g in merged.get("groups", []):
            g_base = {k: v for k, v in g.items() if k != "instructions"}
            for ins in g.get("instructions", []):
                combined = dict(g_base)
                for k, v in ins.items():
                    if (
                        k in combined
                        and isinstance(combined[k], list)
                        and isinstance(v, list)
                    ):
                        combined[k] = list(dict.fromkeys(combined[k] + v))
                    else:
                        combined[k] = v
                fmts = combined["format"]
                op_list = combined.get("opcode_idx")
                if op_list is not None and len(op_list) != len(fmts):
                    fail_static(
                        f"format and opcode_idx length mismatch in {combined.get('sig')}"
                    )
                for idx, fname in enumerate(fmts):
                    if fname not in format_by_name:
                        format_by_name[fname] = StaticFormat(fname)
                    inst_copy = dict(combined)
                    inst_copy["format"] = fname
                    inst_copy["opcode_idx"] = (
                        int(op_list[idx]) if op_list is not None else None
                    )
                    expanded_raw.append(inst_copy)

        # OpcodeAssigner: public first, then private from 0 upward per prefix bucket
        occ_by_bucket: Dict[str, set[int]] = {
            k: set() for k in list(self.prefix_by_name) + ["non_prefixed"]
        }
        insns_pub: List[StaticInstruction] = []
        insns_priv: List[StaticInstruction] = []

        for item in expanded_raw:
            if item["opcode_idx"] is not None:
                pname = item.get("prefix")
                bucket = pname or "non_prefixed"
                op = int(item["opcode_idx"])
                if op in occ_by_bucket[bucket]:
                    fail_static(f"duplicate static opcode {op:#x} in bucket {bucket}")
                occ_by_bucket[bucket].add(op)
                pref_obj = self.prefix_by_name[pname] if pname else None
                insns_pub.append(
                    StaticInstruction(
                        item, op, True, format_by_name[item["format"]], pref_obj
                    )
                )

        for item in expanded_raw:
            if item["opcode_idx"] is None:
                pname = item.get("prefix")
                bucket = pname or "non_prefixed"
                candidates = [x for x in range(256) if x not in occ_by_bucket[bucket]]
                if not candidates:
                    fail_static(f"exhausted opcodes in bucket {bucket}")
                op = min(candidates)
                occ_by_bucket[bucket].add(op)
                pref_obj = self.prefix_by_name[pname] if pname else None
                insns_priv.append(
                    StaticInstruction(
                        item, op, False, format_by_name[item["format"]], pref_obj
                    )
                )

        # Verify zero primary-byte collision between non-prefixed opcodes and prefix bytes
        for p in self.prefixes:
            if p.opcode_idx in occ_by_bucket["non_prefixed"]:
                fail_static(
                    f"prefix {p.name} ({p.opcode_idx:#x}) collides with non-prefixed opcode"
                )

        self.instructions: List[StaticInstruction] = sorted(
            insns_pub + insns_priv, key=lambda i: i.opcode_idx
        )
        self.mnemonic_groups: Dict[str, List[StaticInstruction]] = {}
        for ins in self.instructions:
            self.mnemonic_groups.setdefault(ins.mnemonic, []).append(ins)


def parse_top_level_list_yaml(path: pathlib.Path) -> Dict[str, Any]:
    """Parse `ets_plugin_options.yaml` whose root is an indented `- ETS:` list item."""
    raw = path.read_text(encoding="utf-8")
    wrapped = "plugins:\n" + raw
    # Reuse iterative parse_simple_yaml over an in-memory wrapper via temp string lines
    lines = wrapped.splitlines()
    # Write no disk state: parse via a deterministic synthetic wrapper object
    root_lines = "\n".join(lines) + "\n"

    class _MemPath:
        def __init__(self, name: str, text: str) -> None:
            self._name = name
            self._text = text

        def read_text(self, encoding: str = "utf-8") -> str:
            return self._text

        def __str__(self) -> str:
            return self._name

    parsed = panda_codegen.parse_simple_yaml(_MemPath(str(path), root_lines))  # type: ignore[arg-type]
    plugins = parsed.get("plugins")
    if not isinstance(plugins, list) or not plugins:
        fail_static(f"{path}: expected non-empty plugins list")
    first = plugins[0]
    if not isinstance(first, dict):
        fail_static(f"{path}: expected mapping inside first plugin item")
    return first


def decode_raw_bits_rs(op: StaticOperandSpec) -> str:
    off = op.offset
    w = op.width
    byte_off = off // 8
    bit_off = off % 8
    if w == 4:
        if bit_off not in (0, 4):
            fail_static(f"bad 4-bit offset {off}")
        return (
            f"b[{byte_off}] & 0x0f"
            if bit_off == 0
            else f"(b[{byte_off}] >> 4) & 0x0f"
        )
    if bit_off != 0:
        fail_static(f"unaligned {w}-bit offset {off}")
    if w == 8:
        return f"b[{byte_off}]"
    if w == 16:
        return f"u16::from_le_bytes([b[{byte_off}], b[{byte_off + 1}]])"
    if w == 32:
        return f"u32::from_le_bytes([b[{byte_off}], b[{byte_off + 1}], b[{byte_off + 2}], b[{byte_off + 3}]])"
    if w == 64:
        return (
            f"u64::from_le_bytes([b[{byte_off}], b[{byte_off + 1}], b[{byte_off + 2}], b[{byte_off + 3}], "
            f"b[{byte_off + 4}], b[{byte_off + 5}], b[{byte_off + 6}], b[{byte_off + 7}]])"
        )
    fail_static(f"unsupported operand width {w}")


def decode_operand_rs(op: StaticOperandSpec, is_jump: bool) -> str:
    raw = decode_raw_bits_rs(op)
    w = op.width
    if is_jump and op.is_imm:
        if w == 4:
            return f"(((({raw}) as i8) << 4) >> 4) as i64"
        if w in (8, 16, 32):
            return f"(({raw}) as i{w}) as i64"
        fail_static(f"unsupported static jump imm width {w}")
    if op.is_reg:
        return f"Reg(({raw}) as u16)"
    if op.is_id:
        return f"EntityId(({raw}) as u32)"
    if op.is_signed_imm or op.is_float_imm:
        if w == 4:
            return f"Imm((((({raw}) as i8) << 4) >> 4) as i64)"
        if w in (8, 16, 32):
            return f"Imm((({raw}) as i{w}) as i64)"
        if w == 64:
            return f"Imm(({raw}) as i64)"
        fail_static(f"unsupported static signed/float imm width {w}")
    if op.is_unsigned_imm:
        return f"Imm(({raw}) as i64)"
    fail_static(f"unknown static operand category {op.raw_name}:{op.type}")


def operand_fits_rs(var_expr: str, op: StaticOperandSpec, width: int) -> Optional[str]:
    if op.is_reg:
        return None if width >= 16 else f"{var_expr}.0 <= {(1 << width) - 1}"
    if op.is_id:
        return None if width >= 32 else f"{var_expr}.0 <= {(1 << width) - 1}"
    if op.is_unsigned_imm:
        return (
            None
            if width >= 64
            else f"{var_expr}.0 >= 0 && {var_expr}.0 <= {(1 << width) - 1}"
        )
    if op.is_signed_imm:
        if width >= 64:
            return None
        min_v = -(1 << (width - 1))
        max_v = (1 << (width - 1)) - 1
        return f"{var_expr}.0 >= {min_v} && {var_expr}.0 <= {max_v}"
    if op.is_float_imm:
        if width >= 64:
            return None
        if width == 32:
            return f"{var_expr}.0 >= i32::MIN as i64 && {var_expr}.0 <= i32::MAX as i64"
        fail_static(f"unsupported static float imm width {width}")
    fail_static(f"unknown static operand kind {op.raw_name}")


def pack_operand_rs(buf_ident: str, var_expr: str, op: StaticOperandSpec) -> str:
    off = op.offset
    w = op.width
    byte_off = off // 8
    bit_off = off % 8
    raw_val = f"{var_expr}.0"
    if w == 4:
        if bit_off not in (0, 4):
            fail_static(f"bad 4-bit offset {off}")
        shift_part = (
            f"({raw_val} as u8) & 0x0f"
            if bit_off == 0
            else f"(({raw_val} as u8) & 0x0f) << 4"
        )
        return f"{buf_ident}[{byte_off}] |= {shift_part};"
    if bit_off != 0:
        fail_static(f"unaligned {w}-bit offset {off}")
    if w == 8:
        return f"{buf_ident}[{byte_off}] = {raw_val} as u8;"
    if w in (16, 32, 64):
        bsize = w // 8
        return (
            f"{buf_ident}[{byte_off}..{byte_off + bsize}]"
            f".copy_from_slice(&({raw_val} as u{w}).to_le_bytes());"
        )
    fail_static(f"unsupported static pack width {w}")


def gen_static_bytecode_rs(isa: StaticIsaModel) -> str:
    prop_bit_by_tag = {f["tag"]: (1 << i) for i, f in enumerate(isa.properties)}
    exc_bit_by_tag = {f["tag"]: (1 << i) for i, f in enumerate(isa.exceptions)}
    if len(isa.properties) > 32:
        fail_static(f"StaticBytecodeFlags exceeds u32 ({len(isa.properties)} bits)")
    if len(isa.exceptions) > 32:
        fail_static(f"StaticExceptionType exceeds u32 ({len(isa.exceptions)} bits)")

    seen_vnames: Dict[str, str] = {}
    for mnemonic, group in isa.mnemonic_groups.items():
        vname = static_mnemonic_to_camel(mnemonic)
        if vname in seen_vnames:
            fail_static(
                f"CamelCase collision between {mnemonic!r} and {seen_vnames[vname]!r} -> {vname}"
            )
        seen_vnames[vname] = mnemonic
        first = group[0]
        for ins in group[1:]:
            if ins.real_properties != first.real_properties:
                fail_static(f"inconsistent properties in {mnemonic}")
            if ins.exceptions != first.exceptions:
                fail_static(f"inconsistent exceptions in {mnemonic}")
            if len(ins.operands) != len(first.operands):
                fail_static(f"inconsistent operand count in {mnemonic}")

    max_operands = max(
        (len(g[0].operands) for g in isa.mnemonic_groups.values()), default=1
    )
    max_id_operands = max(
        max(
            (
                sum(1 for op in g[0].operands if op.is_id)
                for g in isa.mnemonic_groups.values()
            ),
            default=1,
        ),
        1,
    )

    jmp_imm32_insn = next(
        (
            i
            for i in isa.mnemonic_groups["jmp"]
            if i.operands[0].width == 32 and not i.format.prefixed
        ),
        None,
    )
    if jmp_imm32_insn is None:
        fail_static("missing unprefixed jmp imm32 instruction in static_core isa.yaml")
    nop_insn = isa.mnemonic_groups["nop"][0]
    if nop_insn.format.prefixed:
        fail_static("missing unprefixed nop instruction in static_core isa.yaml")

    min_ver_bytes = ", ".join(isa.min_version.split("."))
    cur_ver_bytes = ", ".join(isa.version.split("."))
    prefix_pat = " | ".join(f"0x{p.opcode_idx:02x}" for p in isa.prefixes)

    lines: List[str] = [
        "// Autogenerated file -- DO NOT EDIT!",
        "// Generated from vendor/static_core/ via scripts/panda_static_codegen.py (`scripts/vendor-gen.py`).",
        "",
        "use super::{",
        "    EncodeInsnKind, EntityId, Imm, JumpEncodeMeta, Label, ModernDecodeFault,",
        "    ModernEntitySlotFault, Reg, WideJumpKind,",
        "};",
        "",
        "// ============================================================================",
        "// Static Container & Language Constants (`static_core` + `ets`)",
        "// ============================================================================",
        "",
        f"/// Minimum upstream `static_core` bytecode version (`{isa.min_version}`).",
        f"pub const STATIC_MIN_VERSION_BYTES: [u8; 4] = [{min_ver_bytes}];",
        "",
        f"/// Current pinned `static_core` bytecode version (`{isa.version}`).",
        f"pub const STATIC_VERSION_BYTES: [u8; 4] = [{cur_ver_bytes}];",
        "",
        "/// `SourceLanguage::ETS` wire discriminant in `static_core` `.abc` containers.",
        f"pub const STATIC_SOURCE_LANG_ETS: u8 = {isa.ets_lang_enum_id};",
        "",
        "/// `.language` directive emitted by `static_core/ark_disasm` for ArkTS 1.2 (`eTS`).",
        f'pub const STATIC_ETS_DIRECTIVE_NAME: &str = "{isa.ets_directive_name}";',
        "",
        "/// Standard string class descriptor in ArkTS 1.2 (`etsstdlib.abc`).",
        f'pub const STATIC_ETS_STRING_CLASS_DESCRIPTOR: &str = "{isa.ets_string_descriptor}";',
        "",
        "/// Instance constructor method name in `static_core` (`<ctor>`).",
        f'pub const STATIC_ETS_CTOR_NAME: &str = "{isa.ets_ctor_name}";',
        "",
        "/// Static class initializer method name in `static_core` (`<cctor>`).",
        f'pub const STATIC_ETS_CCTOR_NAME: &str = "{isa.ets_cctor_name}";',
        "",
        "/// Opcode byte for unconditional 32-bit static jump (`jmp imm32`).",
        f"pub const STATIC_JMP_IMM32_OPCODE: u8 = 0x{jmp_imm32_insn.opcode_idx:02x};",
        "",
        "/// Opcode byte for 1-byte static `nop` instruction.",
        f"pub const STATIC_NOP_OPCODE: u8 = 0x{nop_insn.opcode_idx:02x};",
        "",
    ]

    for t in isa.types_list:
        tname = str(t["name"]).upper()
        tcode = int(t["code"])
        lines.append(
            f"/// `static_core` `TypeId::{tname}` wire discriminant (`0x{tcode:02x}`)."
        )
        lines.append(
            f"pub const STATIC_TYPE_ID_{tname}: u8 = 0x{tcode:02x};"
        )
    lines.append("")

    for p in isa.prefixes:
        lines.append(
            f"/// Prefix byte for `{p.name}` static extension opcodes (`0x{p.opcode_idx:02x}`)."
        )
        lines.append(
            f"pub const STATIC_PREFIX_{p.name.upper()}: u8 = 0x{p.opcode_idx:02x};"
        )
    lines.extend(
        [
            "",
            "// ============================================================================",
            "// Static Property Flags & Exception Masks",
            "// ============================================================================",
            "",
            "bitflags::bitflags! {",
            "    /// Property flags for [`StaticBytecode::has_flag`].",
            "    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]",
            "    pub struct StaticBytecodeFlags: u32 {",
        ]
    )
    for idx, prop in enumerate(isa.properties):
        lines.append(f"        /// `{prop['tag']}` static instruction property flag.")
        lines.append(f"        const {prop['tag'].upper()} = 0x{1 << idx:x};")
    lines.extend(
        [
            "    }",
            "}",
            "",
            "bitflags::bitflags! {",
            "    /// Exception masks for [`StaticBytecode::is_throw_ex`].",
            "    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]",
            "    pub struct StaticExceptionType: u32 {",
        ]
    )
    for idx, exc in enumerate(isa.exceptions):
        lines.append(f"        /// `{exc['tag']}` static exception classification flag.")
        lines.append(f"        const {exc['tag'].upper()} = 0x{1 << idx:x};")
    lines.extend(
        [
            "    }",
            "}",
            "",
            "// ============================================================================",
            "// Static Entity & Operand Descriptors",
            "// ============================================================================",
            "",
            "/// Index domain of an entity-ID operand in `static_core` bytecode.",
            "#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]",
            "#[repr(u8)]",
            "pub enum StaticEntityKind {",
            "    /// 16-bit index into the enclosing method's `RegionHeader` `class_idx` table.",
            "    TypeId = 0,",
            "    /// 16-bit index into the enclosing method's `RegionHeader` `method_idx` table.",
            "    MethodId = 1,",
            "    /// 16-bit index into the enclosing method's `RegionHeader` `field_idx` table.",
            "    FieldId = 2,",
            "    /// 32-bit file byte offset of a MUTF-8 `StringItem`.",
            "    StringId = 3,",
            "    /// Index into the container header's `literalarray_idx` table.",
            "    LiteralarrayId = 4,",
            "}",
            "",
            "/// One decoded [`StaticBytecode`] operand in ISA signature order.",
            "#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]",
            "pub enum StaticOperand {",
            "    /// Virtual register (`v0..vN`; parameters start at `num_vregs`).",
            "    Reg(u16),",
            "    /// Signed/unsigned/float immediate value (raw bits sign/zero-extended to `i64`).",
            "    Imm(i64),",
            "    /// Constant-pool or region-header entity index/offset.",
            "    Entity(StaticEntityKind, u32),",
            "    /// Resolved target instruction index within the decoded method body.",
            "    Label(u32),",
            "}",
            "",
            "// ============================================================================",
            "// Isolated StaticBytecode Enum (`0.0.0.5` / `0.0.0.6` / `0.1.0.7` + `ets.*`)",
            "// ============================================================================",
            "",
            "/// Decoded ArkTS 1.2 / Panda `static_core` bytecode instruction.",
            "///",
            "/// Kept strictly isolated from dynamic [`super::Bytecode`] (`ADR-14`, `#64`)",
            "/// so dynamic and static pipelines never pollute each other with",
            "/// cross-dialect `unreachable!()` arms.",
            "#[derive(Clone, Copy, PartialEq, Eq, Hash)]",
            "pub enum StaticBytecode {",
        ]
    )

    for mnemonic, group in isa.mnemonic_groups.items():
        vname = static_mnemonic_to_camel(mnemonic)
        is_jump = group[0].is_jump
        ops = group[0].operands
        fields = [
            "Label"
            if (is_jump and op.is_imm)
            else ("Reg" if op.is_reg else ("EntityId" if op.is_id else "Imm"))
            for op in ops
        ]
        opcodes_hex = "/".join(f"0x{i.opcode_idx:04x}" for i in group)
        lines.append(f"    /// `{mnemonic}` (opcodes: {opcodes_hex})")
        if not fields:
            lines.append(f"    {vname},")
        else:
            lines.append(f"    {vname}({', '.join(fields)}),")

    lines.extend(
        [
            "}",
            "",
            "impl StaticBytecode {",
            "    /// Maximum number of explicit operands carried by any static instruction.",
            f"    pub const MAX_OPERANDS: usize = {max_operands};",
            "",
            "    /// Maximum number of entity-ID operands carried by any static instruction.",
            f"    pub const MAX_ENTITY_OPERANDS: usize = {max_id_operands};",
            "",
            "    /// Stack-allocated entity operands in ISA signature order (`(items, len)`).",
            "    #[inline]",
            "    pub const fn entity_operands_inline(",
            "        &self,",
            "    ) -> ([(StaticEntityKind, EntityId); Self::MAX_ENTITY_OPERANDS], usize) {",
            "        let dummy = (StaticEntityKind::MethodId, EntityId(0));",
            "        let mut out = [dummy; Self::MAX_ENTITY_OPERANDS];",
            "        match *self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        ops = group[0].operands
        id_pairs = [(op, idx) for idx, op in enumerate(ops) if op.is_id]
        if not id_pairs:
            continue
        pats = [f"id{idx}" if op.is_id else "_" for idx, op in enumerate(ops)]
        vname = static_mnemonic_to_camel(mnemonic)
        lines.append(f"            Self::{vname}({', '.join(pats)}) => {{")
        for slot_i, (op, orig_i) in enumerate(id_pairs):
            ek = static_entity_kind_variant(op.name)
            lines.append(
                f"                out[{slot_i}] = (StaticEntityKind::{ek}, id{orig_i});"
            )
        lines.append(f"                (out, {len(id_pairs)})")
        lines.append("            }")
    lines.extend(
        [
            "            _ => (out, 0),",
            "        }",
            "    }",
            "",
            "    /// Entity operands in ISA signature order.",
            "    pub fn entity_operands(&self) -> Vec<(StaticEntityKind, EntityId)> {",
            "        let (arr, n) = self.entity_operands_inline();",
            "        arr[..n].to_vec()",
            "    }",
            "",
            "    /// Stack-allocated operands in ISA signature order (`(items, len)`).",
            "    #[inline]",
            "    pub const fn operands_inline(&self) -> ([StaticOperand; Self::MAX_OPERANDS], usize) {",
            "        let mut out = [StaticOperand::Imm(0); Self::MAX_OPERANDS];",
            "        match *self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        vname = static_mnemonic_to_camel(mnemonic)
        is_jump = group[0].is_jump
        ops = group[0].operands
        if not ops:
            continue
        pats = [f"a{idx}" for idx in range(len(ops))]
        lines.append(f"            Self::{vname}({', '.join(pats)}) => {{")
        for idx, op in enumerate(ops):
            if is_jump and op.is_imm:
                expr = f"StaticOperand::Label(a{idx}.0)"
            elif op.is_reg:
                expr = f"StaticOperand::Reg(a{idx}.0)"
            elif op.is_id:
                ek = static_entity_kind_variant(op.name)
                expr = f"StaticOperand::Entity(StaticEntityKind::{ek}, a{idx}.0)"
            else:
                expr = f"StaticOperand::Imm(a{idx}.0)"
            lines.append(f"                out[{idx}] = {expr};")
        lines.append(f"                (out, {len(ops)})")
        lines.append("            }")
    lines.extend(
        [
            "            _ => (out, 0),",
            "        }",
            "    }",
            "",
            "    /// All explicit operands in ISA signature order.",
            "    pub fn operands(&self) -> Vec<StaticOperand> {",
            "        let (arr, n) = self.operands_inline();",
            "        arr[..n].to_vec()",
            "    }",
            "",
            "    /// Representative 16-bit opcode (`(sub << 8) | prefix`, or `primary`) for largest format.",
            "    #[inline]",
            "    pub const fn representative_opcode(&self) -> u16 {",
            "        match self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        vname = static_mnemonic_to_camel(mnemonic)
        largest = group[0]
        for cand in group[1:]:
            if cand.format.size > largest.format.size:
                largest = cand
        suf = "" if not group[0].operands else "(..)"
        lines.append(f"            Self::{vname}{suf} => 0x{largest.opcode_idx:04x},")
    lines.extend(
        [
            "        }",
            "    }",
            "",
            '    /// Canonical `static_core` mnemonic (e.g. `"ldobj.obj"`, `"ets.ldobj.name"`).',
            "    #[inline]",
            "    pub const fn mnemonic(&self) -> &'static str {",
            "        match self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        vname = static_mnemonic_to_camel(mnemonic)
        suf = "" if not group[0].operands else "(..)"
        lines.append(f'            Self::{vname}{suf} => "{mnemonic}",')
    lines.extend(
        [
            "        }",
            "    }",
            "",
            "    /// Full static ISA property bitmask for this instruction.",
            "    #[inline]",
            "    pub const fn flags(&self) -> StaticBytecodeFlags {",
            "        let bits = match self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        vname = static_mnemonic_to_camel(mnemonic)
        f_bits = 0
        for p in group[0].real_properties:
            f_bits |= prop_bit_by_tag[p]
        suf = "" if not group[0].operands else "(..)"
        lines.append(f"            Self::{vname}{suf} => 0x{f_bits:x},")
    lines.extend(
        [
            "        };",
            "        StaticBytecodeFlags::from_bits_retain(bits)",
            "    }",
            "",
            "    /// Full static ISA exception bitmask for this instruction.",
            "    #[inline]",
            "    pub const fn exception_mask(&self) -> StaticExceptionType {",
            "        let bits = match self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        vname = static_mnemonic_to_camel(mnemonic)
        e_bits = 0
        for e in group[0].exceptions:
            e_bits |= exc_bit_by_tag[e]
        suf = "" if not group[0].operands else "(..)"
        lines.append(f"            Self::{vname}{suf} => 0x{e_bits:x},")
    lines.extend(
        [
            "        };",
            "        StaticExceptionType::from_bits_retain(bits)",
            "    }",
            "",
            "    /// Check if this instruction carries `flag`.",
            "    #[inline]",
            "    pub const fn has_flag(&self, flag: StaticBytecodeFlags) -> bool {",
            "        self.flags().contains(flag)",
            "    }",
            "",
            "    /// Check if this instruction may throw any exception listed in `mask`.",
            "    #[inline]",
            "    pub const fn is_throw_ex(&self, mask: StaticExceptionType) -> bool {",
            "        self.exception_mask().contains(mask)",
            "    }",
            "",
            "    /// Check if this instruction is a jump.",
            "    #[inline]",
            "    pub const fn is_jump(&self) -> bool {",
            "        self.has_flag(StaticBytecodeFlags::JUMP)",
            "    }",
            "",
            "    /// Check if this instruction is a conditional jump.",
            "    #[inline]",
            "    pub const fn is_conditional_jump(&self) -> bool {",
            "        self.has_flag(StaticBytecodeFlags::JUMP)",
            "            && self.has_flag(StaticBytecodeFlags::CONDITIONAL)",
            "    }",
            "",
            "    /// Check if this instruction is a call (`call*`, `call.virt*`, `initobj*`, `ets.call.name*`, `any.call*`).",
            "    #[inline]",
            "    pub const fn is_call(&self) -> bool {",
            "        self.has_flag(StaticBytecodeFlags::CALL)",
            "            || self.has_flag(StaticBytecodeFlags::ANY_CALL)",
            "    }",
            "",
            "    /// Check if this instruction uses virtual dispatch (`call.virt*`).",
            "    #[inline]",
            "    pub const fn is_call_virt(&self) -> bool {",
            "        self.has_flag(StaticBytecodeFlags::CALL_VIRT)",
            "    }",
            "",
            "    /// Check if this instruction is an `initobj*` allocate-and-construct call.",
            "    #[inline]",
            "    pub const fn is_initobj(&self) -> bool {",
            "        self.has_flag(StaticBytecodeFlags::INIT_OBJ)",
            "    }",
            "",
            "    /// Check if this instruction is a range-register call (`*.range`).",
            "    #[inline]",
            "    pub const fn is_range(&self) -> bool {",
            "        match self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        if group[0].is_range:
            vname = static_mnemonic_to_camel(mnemonic)
            suf = "" if not group[0].operands else "(..)"
            lines.append(f"            Self::{vname}{suf} => true,")
    lines.extend(
        [
            "            _ => false,",
            "        }",
            "    }",
            "",
            "    /// Check if this instruction can throw an exception at runtime.",
            "    #[inline]",
            "    pub const fn can_throw(&self) -> bool {",
            "        match self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        if group[0].exceptions != ["x_none"]:
            vname = static_mnemonic_to_camel(mnemonic)
            suf = "" if not group[0].operands else "(..)"
            lines.append(f"            Self::{vname}{suf} => true,")
    lines.extend(
        [
            "            _ => false,",
            "        }",
            "    }",
            "",
            "    /// Check if this instruction returns from the current method.",
            "    #[inline]",
            "    pub const fn is_return(&self) -> bool {",
            "        self.has_flag(StaticBytecodeFlags::RETURN)",
            "    }",
            "",
            "    /// Check if this instruction is a return or unconditional `throw`.",
            "    #[inline]",
            "    pub const fn is_return_or_throw(&self) -> bool {",
            "        match self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        if group[0].is_return or group[0].is_unconditional_throw:
            vname = static_mnemonic_to_camel(mnemonic)
            suf = "" if not group[0].operands else "(..)"
            lines.append(f"            Self::{vname}{suf} => true,")
    lines.extend(
        [
            "            _ => false,",
            "        }",
            "    }",
            "",
            "    /// Check if this instruction is a basic-block terminator.",
            "    #[inline]",
            "    pub const fn is_terminator(&self) -> bool {",
            "        self.is_return_or_throw() || self.is_jump()",
            "    }",
            "",
            "    /// Check if this instruction is an async suspension point (`ets.async.await`).",
            "    #[inline]",
            "    pub const fn is_suspend(&self) -> bool {",
            "        self.has_flag(StaticBytecodeFlags::SUSPEND)",
            "    }",
            "",
            "    /// Update the resolved jump target [`Label`].",
            "    #[inline]",
            "    pub fn set_label(&mut self, label: Label) {",
            "        match self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        if not group[0].is_jump:
            continue
        ops = group[0].operands
        lbl_idx = next((idx for idx, op in enumerate(ops) if op.is_imm), None)
        if lbl_idx is None:
            continue
        pats = ["l" if idx == lbl_idx else "_" for idx in range(len(ops))]
        vname = static_mnemonic_to_camel(mnemonic)
        lines.append(f"            Self::{vname}({', '.join(pats)}) => *l = label,")
    lines.extend(
        [
            "            _ => {}",
            "        }",
            "    }",
            "",
            "    /// Jump target [`Label`] if this instruction is a jump, `None` otherwise.",
            "    #[inline]",
            "    pub const fn jump_label(&self) -> Option<Label> {",
            "        match *self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        if not group[0].is_jump:
            continue
        ops = group[0].operands
        lbl_idx = next((idx for idx, op in enumerate(ops) if op.is_imm), None)
        if lbl_idx is None:
            continue
        pats = ["l" if idx == lbl_idx else "_" for idx in range(len(ops))]
        vname = static_mnemonic_to_camel(mnemonic)
        lines.append(f"            Self::{vname}({', '.join(pats)}) => Some(l),")
    lines.extend(
        [
            "            _ => None,",
            "        }",
            "    }",
            "}",
            "",
            "// ============================================================================",
            "// Pure-Rust Table-Driven Static ISA Decoder & L1 Builder Encoder",
            "// ============================================================================",
            "",
            "/// Read a 1- or 2-byte `static_core` opcode at `bytes[0..]`.",
            "///",
            "/// Only assigned prefix bytes (`0xeb..=0xef`, `0xff`) consume a secondary",
            "/// opcode byte; unassigned primary opcodes fail immediately with",
            "/// [`ModernDecodeFault::InvalidOpcode`] even on a 1-byte slice.",
            "#[inline]",
            "fn read_static_opcode(bytes: &[u8]) -> Result<u16, ModernDecodeFault> {",
            "    let Some(&b0) = bytes.first() else {",
            "        return Err(ModernDecodeFault::Truncated);",
            "    };",
            f"    if matches!(b0, {prefix_pat}) {{",
            "        let Some(&b1) = bytes.get(1) else {",
            "            return Err(ModernDecodeFault::Truncated);",
            "        };",
            "        Ok(((b1 as u16) << 8) | (b0 as u16))",
            "    } else {",
            "        Ok(b0 as u16)",
            "    }",
            "}",
            "",
            "/// Look up the `(byte_offset, byte_width)` of the `ordinal`-th entity-ID operand",
            "/// in the `static_core` instruction starting at `bytes`.",
            "pub fn static_entity_id_slot(",
            "    bytes: &[u8],",
            "    ordinal: u32,",
            ") -> Result<(usize, u8), ModernEntitySlotFault> {",
            "    let opcode = read_static_opcode(bytes).map_err(|_| ModernEntitySlotFault::InvalidInstruction)?;",
            "    match opcode {",
        ]
    )
    for insn in isa.instructions:
        size = insn.format.size
        id_ops = [op for op in insn.operands if op.is_id]
        lines.extend(
            [
                f"        0x{insn.opcode_idx:04x} => {{",
                f"            if bytes.len() < {size} {{",
                "                return Err(ModernEntitySlotFault::InvalidInstruction);",
                "            }",
            ]
        )
        if not id_ops:
            lines.append("            let _ = ordinal;")
            lines.append("            Err(ModernEntitySlotFault::MissingOperand)")
        else:
            lines.append("            match ordinal {")
            for idx, op in enumerate(id_ops):
                if op.offset % 8 != 0 or op.width not in (8, 16, 32):
                    fail_static(f"unaligned entity id in {insn.sig}")
                lines.append(
                    f"                {idx} => Ok(({op.offset // 8}, {op.width // 8})),"
                )
            lines.append("                _ => Err(ModernEntitySlotFault::MissingOperand),")
            lines.append("            }")
        lines.append("        }")
    lines.extend(
        [
            "        _ => Err(ModernEntitySlotFault::InvalidInstruction),",
            "    }",
            "}",
            "",
            "impl StaticBytecode {",
            "    /// Decode one `static_core` (`0.0.0.5` / `0.0.0.6` / `0.1.0.7` + `ets.*`)",
            "    /// instruction from the start of `bytes`.",
            "    ///",
            "    /// Returns `(instruction, byte_len, raw_jump_offset)` where jump operands",
            "    /// hold placeholder `Label(0)` and `raw_jump_offset` carries the signed",
            "    /// byte displacement relative to the start of the instruction.",
            "    pub(crate) fn decode_one(bytes: &[u8]) -> Result<(Self, usize, Option<i64>), ModernDecodeFault> {",
            "        let opcode = read_static_opcode(bytes)?;",
            "        match opcode {",
        ]
    )
    for insn in isa.instructions:
        vname = static_mnemonic_to_camel(insn.mnemonic)
        size = insn.format.size
        is_jump = insn.is_jump
        ops = insn.operands
        lines.extend(
            [
                f"            0x{insn.opcode_idx:04x} => {{",
                f"                let Some(b) = bytes.get(..{size}) else {{",
                "                    return Err(ModernDecodeFault::Truncated);",
                "                };",
            ]
        )
        if not ops:
            lines.append("                let _ = b;")
            lines.append(f"                Ok((Self::{vname}, {size}, None))")
        else:
            field_exprs: List[str] = []
            jump_expr: Optional[str] = None
            for op in ops:
                if is_jump and op.is_imm:
                    jump_expr = decode_operand_rs(op, True)
                    field_exprs.append("Label(0)")
                else:
                    field_exprs.append(decode_operand_rs(op, False))
            if is_jump and jump_expr is not None:
                lines.append(f"                let raw_imm = {jump_expr};")
                lines.append(
                    f"                Ok((Self::{vname}({', '.join(field_exprs)}), {size}, Some(raw_imm)))"
                )
            else:
                lines.append(
                    f"                Ok((Self::{vname}({', '.join(field_exprs)}), {size}, None))"
                )
        lines.append("            }")
    lines.extend(
        [
            "            _ => Err(ModernDecodeFault::InvalidOpcode),",
            "        }",
            "    }",
            "",
            "    /// Pack non-jump static instructions into their narrowest legal ISA format",
            "    /// and classify jump instructions for deterministic branch relaxation.",
            '    #[allow(clippy::too_many_lines, reason = "generated per-mnemonic static encoder")]',
            "    pub(crate) fn classify_for_encode(&self) -> Result<EncodeInsnKind, ()> {",
            "        match *self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        vname = static_mnemonic_to_camel(mnemonic)
        first = group[0]
        ops = first.operands
        sorted_group = sorted(group, key=lambda ins: ins.format.size)
        if first.is_jump:
            for ins in sorted_group:
                if ins.format.prefixed:
                    fail_static(f"prefixed static jump unsupported: {ins.sig}")
            ins8 = next(
                (
                    ins
                    for ins in sorted_group
                    if next(op for op in ins.operands if op.is_imm).width == 8
                ),
                None,
            )
            ins16 = next(
                (
                    ins
                    for ins in sorted_group
                    if next(op for op in ins.operands if op.is_imm).width == 16
                ),
                None,
            )
            ins32 = next(
                (
                    ins
                    for ins in sorted_group
                    if next(op for op in ins.operands if op.is_imm).width == 32
                ),
                None,
            )
            if ins8 is None or ins16 is None:
                fail_static(f"missing imm8/imm16 jump in static {mnemonic}")
            if ins32 is not None:
                wide_expr = f"WideJumpKind::NativeImm32(0x{ins32.opcode_idx:02x})"
            else:
                inv_mnem = STATIC_INVERT_JUMP_MNEMONIC.get(mnemonic)
                if inv_mnem is None:
                    fail_static(f"no inverted mnemonic for static jump {mnemonic}")
                inv_ins8 = next(
                    (
                        ins
                        for ins in isa.mnemonic_groups[inv_mnem]
                        if next(op for op in ins.operands if op.is_imm).width == 8
                    ),
                    None,
                )
                if inv_ins8 is None or inv_ins8.format.prefixed:
                    fail_static(f"missing imm8 inverted jump for static {inv_mnem}")
                if len(ops) == 1:
                    wide_expr = f"WideJumpKind::InvertImm8(0x{inv_ins8.opcode_idx:02x})"
                elif len(ops) == 2 and ops[0].is_reg and ops[0].width == 8:
                    wide_expr = (
                        f"WideJumpKind::InvertV8Imm8(0x{inv_ins8.opcode_idx:02x})"
                    )
                else:
                    fail_static(f"unexpected static jump signature for {mnemonic}")
            if len(ops) == 1 and ops[0].is_imm:
                lines.extend(
                    [
                        f"            Self::{vname}(target) => Ok(EncodeInsnKind::Jump(JumpEncodeMeta {{",
                        "                target,",
                        "                reg: None,",
                        f"                op_imm8: 0x{ins8.opcode_idx:02x},",
                        f"                op_imm16: 0x{ins16.opcode_idx:02x},",
                        f"                wide: {wide_expr},",
                        "            })),",
                    ]
                )
            elif len(ops) == 2 and ops[0].is_reg and ops[1].is_imm:
                lines.extend(
                    [
                        f"            Self::{vname}(reg, target) => {{",
                        "                if reg.0 > 0xff {",
                        "                    return Err(());",
                        "                }",
                        "                Ok(EncodeInsnKind::Jump(JumpEncodeMeta {",
                        "                    target,",
                        "                    reg: Some(reg.0 as u8),",
                        f"                    op_imm8: 0x{ins8.opcode_idx:02x},",
                        f"                    op_imm16: 0x{ins16.opcode_idx:02x},",
                        f"                    wide: {wide_expr},",
                        "                }))",
                        "            }",
                    ]
                )
            else:
                fail_static(f"unsupported static jump operand layout in {mnemonic}")
        elif not ops:
            ins = sorted_group[0]
            lines.extend(
                [
                    f"            Self::{vname} => {{",
                    "                let mut bytes = [0u8; 16];",
                    f"                bytes[0] = 0x{ins.opcode_idx & 0xff:02x};",
                ]
            )
            if ins.format.prefixed:
                lines.append(
                    f"                bytes[1] = 0x{(ins.opcode_idx >> 8) & 0xff:02x};"
                )
            lines.extend(
                [
                    "                Ok(EncodeInsnKind::Fixed {",
                    "                    bytes,",
                    f"                    len: {ins.format.size},",
                    "                })",
                    "            }",
                ]
            )
        else:
            pat_vars = [f"a{idx}" for idx in range(len(ops))]
            widest_checks: List[str] = []
            for idx, op in enumerate(ops):
                max_w = max(ins.operands[idx].width for ins in sorted_group)
                cond = operand_fits_rs(f"a{idx}", op, max_w)
                if cond:
                    widest_checks.append(cond)
            lines.append(f"            Self::{vname}({', '.join(pat_vars)}) => {{")
            if widest_checks:
                lines.extend(
                    [
                        f"                if !({' && '.join(widest_checks)}) {{",
                        "                    return Err(());",
                        "                }",
                    ]
                )
            for ins in sorted_group[:-1]:
                fit_conds: List[str] = []
                for idx, op in enumerate(ins.operands):
                    max_w = max(g_ins.operands[idx].width for g_ins in sorted_group)
                    if op.width == max_w:
                        continue
                    cond = operand_fits_rs(f"a{idx}", op, op.width)
                    if cond:
                        fit_conds.append(cond)
                cond_s = "true" if not fit_conds else " && ".join(fit_conds)
                lines.extend(
                    [
                        f"                if {cond_s} {{",
                        "                    let mut bytes = [0u8; 16];",
                        f"                    bytes[0] = 0x{ins.opcode_idx & 0xff:02x};",
                    ]
                )
                if ins.format.prefixed:
                    lines.append(
                        f"                    bytes[1] = 0x{(ins.opcode_idx >> 8) & 0xff:02x};"
                    )
                for idx, op in enumerate(ins.operands):
                    lines.append(
                        f"                    {pack_operand_rs('bytes', f'a{idx}', op)}"
                    )
                lines.extend(
                    [
                        "                    return Ok(EncodeInsnKind::Fixed {",
                        "                        bytes,",
                        f"                        len: {ins.format.size},",
                        "                    });",
                        "                }",
                    ]
                )
            ins = sorted_group[-1]
            lines.extend(
                [
                    "                let mut bytes = [0u8; 16];",
                    f"                bytes[0] = 0x{ins.opcode_idx & 0xff:02x};",
                ]
            )
            if ins.format.prefixed:
                lines.append(
                    f"                bytes[1] = 0x{(ins.opcode_idx >> 8) & 0xff:02x};"
                )
            for idx, op in enumerate(ins.operands):
                lines.append(
                    f"                {pack_operand_rs('bytes', f'a{idx}', op)}"
                )
            lines.extend(
                [
                    "                Ok(EncodeInsnKind::Fixed {",
                    "                    bytes,",
                    f"                    len: {ins.format.size},",
                    "                })",
                    "            }",
                ]
            )
    lines.extend(
        [
            "        }",
            "    }",
            "}",
            "",
            "// ============================================================================",
            "// Display / Debug & Per-Mnemonic Static Constructors",
            "// ============================================================================",
            "",
            "impl core::fmt::Display for StaticBytecode {",
            "    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {",
            '        write!(f, "{}", self.mnemonic())?;',
            "        match self {",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        vname = static_mnemonic_to_camel(mnemonic)
        is_jump = group[0].is_jump
        ops = group[0].operands
        if not ops:
            lines.append(f"            Self::{vname} => Ok(()),")
        else:
            pat_vars = [f"a{idx}" for idx in range(len(ops))]
            fmt_parts: List[str] = []
            for idx, op in enumerate(ops):
                vn = f"a{idx}"
                if is_jump and op.is_imm:
                    fmt_parts.append(f'write!(f, " label_{{}}", {vn}.0)')
                elif op.is_reg:
                    fmt_parts.append(f'write!(f, " v{{}}", {vn}.0)')
                elif op.is_id:
                    fmt_parts.append(f'write!(f, " id:{{}}", {vn}.0)')
                else:
                    fmt_parts.append(f'write!(f, " {{}}", {vn}.0)')
            lines.append(f"            Self::{vname}({', '.join(pat_vars)}) => {{")
            for part in fmt_parts[:-1]:
                lines.append(f"                {part}?;")
            lines.append(f"                {fmt_parts[-1]}")
            lines.append("            }")
    lines.extend(
        [
            "        }",
            "    }",
            "}",
            "",
            "impl core::fmt::Debug for StaticBytecode {",
            "    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {",
            '        write!(f, "StaticBytecode({self})")',
            "    }",
            "}",
            "",
            "/// Per-mnemonic constructor types returning [`StaticBytecode`] values.",
            "pub mod static_insn {",
            "    use super::*;",
            "",
        ]
    )
    for mnemonic, group in isa.mnemonic_groups.items():
        vname = static_mnemonic_to_camel(mnemonic)
        is_jump = group[0].is_jump
        ops = group[0].operands
        params = [
            f"a{idx}: Label"
            if (is_jump and op.is_imm)
            else (
                f"a{idx}: Reg"
                if op.is_reg
                else (f"a{idx}: EntityId" if op.is_id else f"a{idx}: Imm")
            )
            for idx, op in enumerate(ops)
        ]
        args_list = ", ".join(f"a{idx}" for idx in range(len(ops)))
        lines.append(
            f"    /// Constructor namespace for `{mnemonic}` ([`StaticBytecode::{vname}`])."
        )
        lines.append(f"    pub struct {vname};")
        lines.append(f"    impl {vname} {{")
        if not params:
            lines.extend(
                [
                    f"        /// Construct [`StaticBytecode::{vname}`] (`{mnemonic}`).",
                    "        #[inline]",
                    "        pub const fn new() -> StaticBytecode {",
                    f"            StaticBytecode::{vname}",
                    "        }",
                ]
            )
        else:
            lines.extend(
                [
                    f"        /// Construct [`StaticBytecode::{vname}`] (`{mnemonic}`).",
                    "        #[inline]",
                    f"        pub const fn new({', '.join(params)}) -> StaticBytecode {{",
                    f"            StaticBytecode::{vname}({args_list})",
                    "        }",
                ]
            )
        lines.append("    }")
        lines.append("")
    lines.extend(["}", ""])
    return "\n".join(lines)


def load_static_isa_model(static_vendor_dir: pathlib.Path) -> StaticIsaModel:
    verify_ported_static_template_hashes(static_vendor_dir)
    core_yaml = static_vendor_dir / "static_core" / "isa" / "isa.yaml"
    ets_yaml = (
        static_vendor_dir / "static_core" / "plugins" / "ets" / "isa" / "isa.yaml"
    )
    types_yaml = static_vendor_dir / "static_core" / "libarkfile" / "types.yaml"
    ets_opts_yaml = (
        static_vendor_dir
        / "static_core"
        / "plugins"
        / "ets"
        / "ets_plugin_options.yaml"
    )
    for req in (core_yaml, ets_yaml, types_yaml, ets_opts_yaml):
        if not req.is_file():
            fail_static(f"missing required static_core spec file: {req}")

    core_data = panda_codegen.parse_simple_yaml(core_yaml)
    ets_data = panda_codegen.parse_simple_yaml(ets_yaml)
    types_data = panda_codegen.parse_simple_yaml(types_yaml)
    ets_opts_data = parse_top_level_list_yaml(ets_opts_yaml)
    return StaticIsaModel(core_data, ets_data, types_data, ets_opts_data)


def generate_static_isa_rust(
    static_vendor_dir: pathlib.Path,
    isa_src_gen_dir: pathlib.Path,
) -> pathlib.Path:
    model = load_static_isa_model(static_vendor_dir)
    isa_src_gen_dir.mkdir(parents=True, exist_ok=True)
    out_path = isa_src_gen_dir / "static_bytecode.rs"
    out_path.write_text(gen_static_bytecode_rs(model), encoding="utf-8")
    return out_path
