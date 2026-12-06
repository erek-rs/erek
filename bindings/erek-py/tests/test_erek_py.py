"""Hermetic L1 test suite for the `erek` (`bindings/erek-py`) PyO3 extension."""

from __future__ import annotations

import io
import zipfile

import erek
import pytest

ABC_HDR_V12 = b"PANDA\x00\x00\x00\x11\x22\x33\x44" + bytes([12, 0, 6, 0])
HBC_MAGIC_U64 = 0x1F1903C103BC1FC6
HBC_HDR_V96 = HBC_MAGIC_U64.to_bytes(8, "little") + (96).to_bytes(4, "little")
HBC_HDR_V99 = HBC_MAGIC_U64.to_bytes(8, "little") + (99).to_bytes(4, "little")
HBC_DELTA_HDR_V96 = (
    ((~HBC_MAGIC_U64) & ((1 << 64) - 1)).to_bytes(8, "little")
    + (96).to_bytes(4, "little")
)

FOLDABLE_PA = b"""# source binary: fold.abc

# ====================
# LITERALS

# ====================
# RECORDS

# ====================
# METHODS

.language ECMAScript
.function any func_main_0(any a0, any a1, any a2) <static> {
\tldai 0x13
\tsta v0
\tldai 0x17
\tadd2 0x0, v0
\treturn
}

# ====================
# STRING

"""

TAINT_PA = b"""# source binary: flow.abc

# ====================
# LITERALS

# ====================
# RECORDS

# ====================
# METHODS

.language ECMAScript
.function any func_main_0(any a0, any a1, any a2) <static> {
\ttryldglobalbyname 0x0, "SRC"
\tsta v0
\ttryldglobalbyname 0x1, "SINK"
\tcallarg1 0x2, v0
\treturnundefined
}

# ====================
# STRING

[offset:0x40, name_value:SRC]
[offset:0x50, name_value:SINK]
"""


def _make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, payload in entries.items():
            zf.writestr(name, payload)
    return buf.getvalue()


def test_version_and_classify_payload() -> None:
    assert erek.__version__ == "0.1.0a1"
    assert erek.classify_payload(b"PANDA\x00\x00\x00") == {
        "kind": "abc",
        "version": None,
    }
    assert erek.classify_payload(ABC_HDR_V12 + b"\x00" * 44) == {
        "kind": "abc",
        "version": "12.0.6.0",
    }
    assert erek.classify_payload(HBC_HDR_V96) == {"kind": "hbc", "version": 96}
    assert erek.classify_payload(HBC_HDR_V99) == {"kind": "hbc", "version": 99}
    assert erek.classify_payload(HBC_DELTA_HDR_V96) == {
        "kind": "hbc_delta",
        "version": 96,
    }

    zip_bytes = _make_zip({"module.json": b'{"module":{"name":"entry"}}'})
    assert erek.classify_payload(zip_bytes) == {"kind": "zip", "version": None}
    assert erek.classify_payload(b"not-a-container") == {
        "kind": "unknown",
        "version": None,
    }


def test_zip_inspection_and_module_extraction() -> None:
    fake_abc = ABC_HDR_V12 + b"\x00" * 64
    fake_hbc = HBC_HDR_V96 + b"\x00" * 116
    rnoh_hap = _make_zip(
        {
            "module.json": b'{"module":{"name":"entry","type":"entry"}}',
            "ets/modules.abc": fake_abc,
            "resources/rawfile/bundle.harmony.js": fake_hbc,
        }
    )

    entries = erek.inspect_zip_entries(rnoh_hap)
    assert [e["name"] for e in entries] == [
        "module.json",
        "ets/modules.abc",
        "resources/rawfile/bundle.harmony.js",
    ]

    abc_mods = erek.extract_abc_modules(rnoh_hap)
    assert len(abc_mods) == 1
    assert abc_mods[0]["entry_name"] == "ets/modules.abc"
    assert abc_mods[0]["data"] == fake_abc

    pkg_mods = erek.extract_pkg_modules(rnoh_hap)
    assert len(pkg_mods) == 2
    by_kind = {m["bytecode_kind"]: m for m in pkg_mods}
    assert by_kind["abc"]["container_kind"] == "harmony_module"
    assert by_kind["hbc"]["entry_name"] == "resources/rawfile/bundle.harmony.js"

    apk_bytes = _make_zip(
        {
            "AndroidManifest.xml": b"<manifest/>",
            "assets/index.android.bundle": fake_hbc,
        }
    )
    apk_mods = erek.extract_pkg_modules(apk_bytes)
    assert len(apk_mods) == 1
    assert apk_mods[0]["bytecode_kind"] == "hbc"
    assert apk_mods[0]["container_kind"] == "android_apk"
    assert apk_mods[0]["entry_name"] == "assets/index.android.bundle"

    with pytest.raises(ValueError):
        erek.inspect_zip_entries(b"corrupt-zip")


def test_abc_and_hbc_isa_decoders() -> None:
    ops = erek.decode_abc_bytecode(bytes([0x62, 0x2A, 0x00, 0x00, 0x00, 0x64, 0x65]))
    assert [op["mnemonic"] for op in ops] == ["ldai", "return", "returnundefined"]
    assert [op["offset"] for op in ops] == [0, 5, 6]

    legacy_ops = erek.decode_abc_bytecode(bytes([0x00]), legacy=True)
    assert len(legacy_ops) == 1
    assert legacy_ops[0]["mnemonic"] == "nop"

    with pytest.raises(ValueError):
        erek.decode_abc_bytecode(bytes([0x62, 0x2A]))  # truncated 4-byte imm

    hbc96_mov = erek.decode_hbc_bytecode(bytes([0x08, 0x00, 0x01, 0x00]))
    assert [i["mnemonic"] for i in hbc96_mov] == ["Mov", "Unreachable"]

    hbc96 = erek.decode_hbc_bytecode(bytes([0x7A, 0x00, 0x5C, 0x00]), version=96)
    assert [i["mnemonic"] for i in hbc96] == ["LoadConstZero", "Ret"]

    hbc99 = erek.decode_hbc_bytecode(bytes([0x97, 0x00, 0x76, 0x00, 0x00]), version=99)
    assert [i["mnemonic"] for i in hbc99] == ["LoadConstZero", "Ret", "Unreachable"]

    with pytest.raises(ValueError):
        erek.decode_hbc_bytecode(bytes([0x00]), version=77)


def test_high_level_sdk_pipelines_end_to_end() -> None:
    abc = erek.assemble_pa(FOLDABLE_PA, source_name="fold.pa", version="12.0.6.0", check=True)
    assert erek.classify_payload(abc) == {"kind": "abc", "version": "12.0.6.0"}

    info = erek.info_bytes(abc, source_name="fold.abc", verify=True)
    assert info["format_version"] == "12.0.6.0"
    assert info["verify"]["verdict"] == "ok"
    assert info["counts"]["methods_with_body"] == 1

    pa_out = erek.disassemble_bytes(abc, source_name="fold.abc")
    assert b"func_main_0" in pa_out

    js_text = erek.decompile_bytes(abc, source_name="fold.abc")
    assert isinstance(js_text, str)
    assert "func_main_0" in js_text

    split_map = erek.decompile_bytes(abc, source_name="fold.abc", split_modules=True)
    assert isinstance(split_map, dict)
    assert len(split_map) >= 1

    an = erek.analyze_bytes(
        abc,
        source_name="fold.abc",
        callgraph=True,
        dominators=True,
        alias_rung=2,
        jobs=2,
    )
    assert an["summary"]["functions"] == 1
    assert an["summary"]["entry"] == "func_main_0"
    assert an["pta"] is not None
    assert an["callgraph"] is not None
    assert an["dominators"] is not None

    rw = erek.rewrite_bytes(abc, source_name="fold.abc", optimize=True, check=True, jobs=2)
    assert rw["kind"] == "abc"
    assert rw["stats"]["optimized_changed"] is True
    assert "42" in erek.decompile_bytes(rw["data"], source_name="fold.abc")


def test_high_level_taint_bytes_and_error_handling() -> None:
    flow_abc = erek.assemble_pa(TAINT_PA, source_name="flow.pa", check=True)
    hap = _make_zip(
        {
            "module.json": b'{"module":{"name":"entry","type":"entry"}}',
            "ets/modules.abc": flow_abc,
        }
    )
    toml_rules = """
    [[sources]]
    kind = "global_load"
    name = "SRC"

    [[sinks]]
    kind = "call"
    name = "SINK"
    """
    rep = erek.taint_bytes(
        hap,
        source_name="flow.hap",
        preset="ohos",
        config_toml=toml_rules,
        module="entry",
        jobs=2,
    )
    assert len(rep["hits"]) == 1
    assert rep["hits"][0]["sink"] == "SINK"

    assert erek.info_bytes(hap, source_name="flow.hap", module="entry")["module"] == "entry"

    with pytest.raises(ValueError):
        erek.taint_bytes(flow_abc)  # neither preset nor config_toml
    with pytest.raises(ValueError):
        erek.taint_bytes(flow_abc, preset="nonexistent")
    with pytest.raises(ValueError):
        erek.taint_bytes(flow_abc, preset="ohos", alias_rung=1, pta_budget=10)
