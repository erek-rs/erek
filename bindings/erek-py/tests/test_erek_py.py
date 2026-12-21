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
    assert erek.__version__ == "0.1.0"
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

    static_ops = erek.decode_abc_bytecode(bytes([0x00, 0x92]), static_isa=True)
    assert [op["mnemonic"] for op in static_ops] == ["nop", "return.void"]
    with pytest.raises(ValueError):
        erek.decode_abc_bytecode(bytes([0x00]), legacy=True, static_isa=True)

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


def test_name_cache_decompile_analyze_taint_and_validation() -> None:
    obf_pa = b"""# source binary: obf.abc

# ====================
# LITERALS

# ====================
# RECORDS

.record &com.example.app/entry/ets/a/b& {
}

# ====================
# METHODS

.language ECMAScript
.function any &com.example.app/entry/ets/a/b&.g1(any a0, any a1, any a2) <static> {
\ttryldglobalbyname 0x0, "SRC"
\tsta v0
\tcreateemptyobject
\tsta v1
\tlda v0
\tstobjbyname 0x1, "a", v1
\tlda v1
\tldobjbyname 0x2, "a"
\tsta v2
\ttryldglobalbyname 0x3, "SINK"
\tcallarg1 0x4, v2
\treturnundefined
}

.language ECMAScript
.function any &com.example.app/entry/ets/a/b&.func_main_0(any a0, any a1, any a2) <static> {
\tdefinefunc 0x0, &com.example.app/entry/ets/a/b&.g1:(any,any,any), 0x0
\tcallarg0 0x1
\treturnundefined
}

# ====================
# STRING

[offset:0x40, name_value:SRC]
[offset:0x50, name_value:SINK]
[offset:0x60, name_value:a]
"""
    abc = erek.assemble_pa(obf_pa, source_name="obf.pa", check=True)
    nc_json = """{
        "entryPackageInfo": "entry|1.0.0",
        "PropertyCache": {
            "secretToken": "a"
        },
        "entry/src/main/ets/pages/LoginPage.ets": {
            "obfName": "entry/src/main/ets/a/b.ets",
            "IdentifierCache": {
                "#sendCredentials": "g1"
            },
            "MemberMethodCache": {}
        }
    }"""

    js_text = erek.decompile_bytes(abc, source_name="modules.abc", name_cache=nc_json)
    assert "sendCredentials" in js_text
    assert "secretToken" in js_text

    split_map = erek.decompile_bytes(
        abc,
        source_name="modules.abc",
        split_modules=True,
        name_cache=nc_json.encode("utf-8"),
    )
    assert any(path.endswith("pages/LoginPage.js") for path in split_map)

    an = erek.analyze_bytes(
        abc,
        source_name="modules.abc",
        callgraph=True,
        dominators=True,
        alias_rung=1,
        name_cache=nc_json,
    )
    assert any(
        "LoginPage.ets:sendCredentials" in f["function"]
        for f in an["callgraph"]["functions"]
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
        abc,
        source_name="modules.abc",
        config_toml=toml_rules,
        name_cache=nc_json,
    )
    assert len(rep["hits"]) == 1
    assert "LoginPage.ets" in rep["hits"][0]["seed"]["function_name"]

    with pytest.raises(TypeError):
        erek.decompile_bytes(abc, name_cache=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError) as bad_utf8:
        erek.decompile_bytes(abc, name_cache="\ud800")
    assert bad_utf8.value.erek_kind == "user"
    assert bad_utf8.value.erek_stage == "config"
    assert bad_utf8.value.erek_code == "invalid_config"

    with pytest.raises(ValueError) as bad_json:
        erek.decompile_bytes(abc, name_cache="{bad json")
    assert bad_json.value.erek_kind == "user"
    assert bad_json.value.erek_stage == "config"
    assert bad_json.value.erek_code == "invalid_config"

    with pytest.raises(ValueError) as bad_hbc_nc:
        erek.decompile_bytes(HBC_HDR_V96 + b"\x00" * 116, source_name="app.hbc", name_cache=nc_json)
    assert bad_hbc_nc.value.erek_kind == "user"
    assert bad_hbc_nc.value.erek_code == "invalid_argument"

    with pytest.raises(ValueError) as bad_zip:
        erek.inspect_zip_entries(b"corrupt-zip")
    assert bad_zip.value.erek_kind == "processing"
    assert bad_zip.value.erek_stage == "container"
    assert bad_zip.value.erek_code == "container_format"


def test_decompile_guard_comments_flag() -> None:
    tdz_pa = b"""# source binary: tdz.abc

# ====================
# LITERALS

# ====================
# RECORDS

# ====================
# METHODS

.language ECMAScript
.function any func_main_0(any a0, any a1, any a2) <static> {
\tldai 0x2a
\tthrow.undefinedifholewithname "x"
\treturn
}

# ====================
# STRING

[offset:0x40, name_value:x]
"""
    abc = erek.assemble_pa(tdz_pa, source_name="tdz.pa", check=True)
    clean_js = erek.decompile_bytes(abc, source_name="tdz.abc")
    assert "/* elided ThrowUndefinedIfHoleWithName" not in clean_js
    diag_js = erek.decompile_bytes(abc, source_name="tdz.abc", guard_comments=True)
    assert "/* elided ThrowUndefinedIfHoleWithName" in diag_js


def test_static_arkts_assemble_and_rewrite_end_to_end() -> None:
    static_pa = b""".language eTS

.record demo.ETSGLOBAL <ets.abstract, access.record=public> {
}

.function i32 demo.ETSGLOBAL.compute() <static, access.function=public> {
\tmovi v0, 0x13
\tldai 0x17
\tadd2 v0
\treturn
}
"""
    abc_0107 = erek.assemble_pa(static_pa, source_name="static_fold.pa", check=True)
    assert erek.classify_payload(abc_0107) == {"kind": "abc", "version": "0.1.0.7"}

    abc_0006 = erek.assemble_pa(
        static_pa, source_name="static_fold.pa", version="0.0.0.6", check=True
    )
    assert erek.classify_payload(abc_0006) == {"kind": "abc", "version": "0.0.0.6"}

    info = erek.info_bytes(abc_0107, source_name="static_fold.abc", verify=True)
    assert info["format_version"] == "0.1.0.7"
    assert info["verify"]["verdict"] == "ok"

    rw = erek.rewrite_bytes(
        abc_0107, source_name="static_fold.abc", optimize=True, check=True, jobs=2
    )
    assert rw["kind"] == "abc"
    assert rw["stats"]["optimized_changed"] is True
    assert rw["stats"]["output_instructions"] < rw["stats"]["input_instructions"]
    assert "42" in erek.decompile_bytes(rw["data"], source_name="static_fold.abc")

    # Verify the bindings/erek-py/README.md Quick Start snippet verbatim:
    readme_abc = erek.assemble_pa(
        b".language eTS\n"
        b".record ETSGLOBAL <ets.abstract, access.record=public> {}\n"
        b".function i32 ETSGLOBAL.add() <static, access.function=public> {\n"
        b"    ldai 19\n"
        b"    sta v0\n"
        b"    ldai 23\n"
        b"    add2 v0\n"
        b"    return\n"
        b"}\n",
        check=True,
    )
    readme_rw = erek.rewrite_bytes(readme_abc, optimize=True, check=True)
    assert "42" in erek.decompile_bytes(readme_rw["data"], "add.abc")



