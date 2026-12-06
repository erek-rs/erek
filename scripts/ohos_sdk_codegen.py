#!/usr/bin/env python3
"""Zero-recursion pure-Python OpenHarmony SDK (`interface_sdk-js`) surface extractor & Rust codegen.

Subcommands:
  sync     Scan an upstream `openharmony/interface_sdk-js` checkout (or clone at
           `OpenHarmony-v7.0-Release`), write `vendor/ohos-sdk/LICENSE`,
           `vendor/ohos-sdk/surface.json`, and `vendor/ohos-sdk/UPSTREAM.toml`
           with per-file SHA-256 digests, and run `codegen`.
  codegen  Generate `erek-model-ohos/src/generated/` offline from
           `vendor/ohos-sdk/surface.json` + `vendor/ohos-sdk/semantics.toml`.
  verify   Verify `vendor/ohos-sdk/UPSTREAM.toml`, `surface.json`, `LICENSE`,
           `semantics.toml`, and byte-identical `erek-model-ohos/src/generated/`.

All algorithms are strictly iterative (zero direct or mutual function-call
recursion), enforced by `tests/zero_recursion_gate.rs`, and emit deterministic
(`N20`) sorted output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OHOS_SDK_DIR = REPO_ROOT / "vendor" / "ohos-sdk"
DEFAULT_GEN_DIR = REPO_ROOT / "erek-model-ohos" / "src" / "generated"

DEFAULT_UPSTREAM_REPO = "https://github.com/openharmony/interface_sdk-js.git"
DEFAULT_UPSTREAM_TAG = "OpenHarmony-v7.0-Release"
DEFAULT_UPSTREAM_COMMIT = "3de42ffeecdcc26d28995e2503bac4b9ef757792"

DIALECT_DYNAMIC = 1
DIALECT_STATIC = 2
DIALECT_BOTH = 3

PRIMITIVE_TYPE_NAMES: Set[str] = {
    "void",
    "undefined",
    "null",
    "boolean",
    "bool",
    "number",
    "int",
    "long",
    "double",
    "float",
    "byte",
    "short",
    "bigint",
    "string",
    "String",
    "symbol",
    "never",
    "any",
    "unknown",
    "Object",
    "object",
    "RecordData",
}

BLOCK_DECL_RE = re.compile(
    r"^(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:const\s+|abstract\s+)?(?:namespace|module|class|interface|enum|struct)\b"
)


def _fail(msg: str) -> "NoReturn":  # type: ignore[name-defined]
    raise RuntimeError(f"ohos_sdk_codegen error: {msg}")


def _rust_str(s: str) -> str:
    """Format `s` as an exact Rust string literal (validating escapes, never JSON `\\uXXXX`)."""
    out: List[str] = ['"']
    for ch in s:
        cp = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif 0x20 <= cp <= 0x7E:
            out.append(ch)
        else:
            out.append(f"\\u{{{cp:x}}}")
    out.append('"')
    return "".join(out)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Iterative `.d.ts` / `.d.ets` comment, conditional-directive & JSDoc scanner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LogicalStmt:
    text: str
    dialect: int
    permissions: Tuple[str, ...]
    open_braces: int
    close_braces: int


def _classify_directive_mask(comment_body: str) -> Optional[Tuple[str, int]]:
    s = comment_body.strip().lower()
    if not s.startswith("**"):
        return None
    inner = s.lstrip("*").strip()
    if inner.startswith("endif"):
        return ("endif", DIALECT_BOTH)
    if inner.startswith("if "):
        cond = inner[3:].strip()
        if "arkts" not in cond:
            return None
        has_dyn = ("dynamic" in cond) or ("1.1" in cond)
        has_sta = ("static" in cond) or ("1.2" in cond)
        if has_dyn and has_sta:
            return ("if", DIALECT_BOTH)
        if has_sta:
            return ("if", DIALECT_STATIC)
        if has_dyn:
            return ("if", DIALECT_DYNAMIC)
    return None


def _extract_permissions_from_jsdoc(comment_body: str) -> Tuple[str, ...]:
    perms: List[str] = []
    for m in re.finditer(r"@permission\s+([^\n\r*]+)", comment_body):
        raw = m.group(1).strip()
        for tok in re.findall(r"ohos\.permission\.[A-Za-z0-9_]+", raw):
            if tok not in perms:
                perms.append(tok)
    return tuple(perms)


def _scan_kit_statements(src: str, file_dialect: int) -> List[Tuple[str, int]]:
    """Scan `kits/@kit.*.d.ts` splitting strictly on top-level `;` while keeping `{ ... }` clauses intact."""
    n = len(src)
    i = 0
    cond_stack: List[int] = [file_dialect]
    buf: List[str] = []
    brace_depth = 0
    out: List[Tuple[str, int]] = []

    while i < n:
        ch = src[i]
        if ch in ("'", '"', "`"):
            q = ch
            buf.append(ch)
            i += 1
            while i < n:
                c2 = src[i]
                buf.append(c2)
                i += 1
                if c2 == "\\" and i < n:
                    buf.append(src[i])
                    i += 1
                elif c2 == q:
                    break
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            if end == -1:
                break
            directive = _classify_directive_mask(src[i + 2 : end])
            if directive is not None:
                kind, mask = directive
                if kind == "if":
                    cond_stack.append(cond_stack[-1] & mask)
                elif kind == "endif" and len(cond_stack) > 1:
                    cond_stack.pop()
            buf.append(" ")
            i = end + 2
            continue
        if ch == "{":
            brace_depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch == "}":
            if brace_depth > 0:
                brace_depth -= 1
            buf.append(ch)
            i += 1
            continue
        if ch == ";" and brace_depth == 0:
            text = " ".join("".join(buf).split()).strip()
            buf.clear()
            if text:
                out.append((text, cond_stack[-1]))
            i += 1
            continue
        buf.append(ch)
        i += 1

    tail = " ".join("".join(buf).split()).strip()
    if tail:
        out.append((tail, cond_stack[-1]))
    return out


def _scan_dts_statements(src: str, file_dialect: int) -> List[LogicalStmt]:
    """Iteratively strip comments, track `/*** if arkts ... */`, and split declarations.

    Distinguishes declaration block braces (`namespace`, `class`, `interface`, `enum`)
    from inline braces (`import { ... }`, `export { ... }`, `: { read: number }`).
    """
    n = len(src)
    i = 0
    cond_stack: List[int] = [file_dialect]
    pending_perms: List[str] = []
    buf: List[str] = []
    paren_depth = 0
    bracket_depth = 0
    inline_brace_depth = 0
    stmts: List[LogicalStmt] = []

    while i < n:
        ch = src[i]
        if ch in ("'", '"', "`"):
            quote = ch
            buf.append(ch)
            i += 1
            while i < n:
                c2 = src[i]
                buf.append(c2)
                i += 1
                if c2 == "\\" and i < n:
                    buf.append(src[i])
                    i += 1
                elif c2 == quote:
                    break
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            end = src.find("*/", i + 2)
            if end == -1:
                break
            body = src[i + 2 : end]
            directive = _classify_directive_mask(body)
            if directive is not None:
                kind, mask = directive
                if kind == "if":
                    cond_stack.append(cond_stack[-1] & mask)
                elif kind == "endif" and len(cond_stack) > 1:
                    cond_stack.pop()
            elif body.startswith("*"):
                for p in _extract_permissions_from_jsdoc(body):
                    if p not in pending_perms:
                        pending_perms.append(p)
            buf.append(" ")
            i = end + 2
            continue

        if ch == "(":
            paren_depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch == ")":
            if paren_depth > 0:
                paren_depth -= 1
            buf.append(ch)
            i += 1
            continue
        if ch == "[":
            bracket_depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch == "]":
            if bracket_depth > 0:
                bracket_depth -= 1
            buf.append(ch)
            i += 1
            continue

        if paren_depth == 0 and bracket_depth == 0:
            if ch == "{":
                if inline_brace_depth > 0:
                    inline_brace_depth += 1
                    buf.append(ch)
                    i += 1
                    continue
                head_preview = " ".join("".join(buf).split()).strip()
                if not BLOCK_DECL_RE.match(head_preview):
                    inline_brace_depth = 1
                    buf.append(ch)
                    i += 1
                    continue
                buf.clear()
                stmts.append(
                    LogicalStmt(
                        text=head_preview,
                        dialect=cond_stack[-1],
                        permissions=tuple(pending_perms),
                        open_braces=1,
                        close_braces=0,
                    )
                )
                pending_perms.clear()
                i += 1
                continue

            if ch == "}":
                if inline_brace_depth > 0:
                    inline_brace_depth -= 1
                    buf.append(ch)
                    i += 1
                    continue
                text = " ".join("".join(buf).split()).strip()
                buf.clear()
                if text:
                    stmts.append(
                        LogicalStmt(
                            text=text,
                            dialect=cond_stack[-1],
                            permissions=tuple(pending_perms),
                            open_braces=0,
                            close_braces=0,
                        )
                    )
                    pending_perms.clear()
                stmts.append(
                    LogicalStmt(
                        text="",
                        dialect=cond_stack[-1],
                        permissions=(),
                        open_braces=0,
                        close_braces=1,
                    )
                )
                i += 1
                continue

            if ch == ";" and inline_brace_depth == 0:
                text = " ".join("".join(buf).split()).strip()
                buf.clear()
                if text:
                    stmts.append(
                        LogicalStmt(
                            text=text,
                            dialect=cond_stack[-1],
                            permissions=tuple(pending_perms),
                            open_braces=0,
                            close_braces=0,
                        )
                    )
                pending_perms.clear()
                i += 1
                continue

            if ch == "\n" and inline_brace_depth == 0:
                cur = " ".join("".join(buf).split()).strip()
                if cur and not cur.endswith((",", "|", "&", "=", ":", "extends", "implements")):
                    j = i + 1
                    while j < n and src[j] in (" ", "\t", "\r"):
                        j += 1
                    next_ch = src[j] if j < n else ""
                    if next_ch not in ("{", "|", "&", "?", "."):
                        buf.clear()
                        stmts.append(
                            LogicalStmt(
                                text=cur,
                                dialect=cond_stack[-1],
                                permissions=tuple(pending_perms),
                                open_braces=0,
                                close_braces=0,
                            )
                        )
                        pending_perms.clear()
                        i += 1
                        continue

        buf.append(ch)
        i += 1

    tail = " ".join("".join(buf).split()).strip()
    if tail:
        stmts.append(
            LogicalStmt(
                text=tail,
                dialect=cond_stack[-1],
                permissions=tuple(pending_perms),
                open_braces=0,
                close_braces=0,
            )
        )
    return stmts


def _split_top_level_commas(text: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    p_depth = 0
    a_depth = 0
    b_depth = 0
    c_depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ("'", '"'):
            q = ch
            cur.append(ch)
            i += 1
            while i < n:
                c2 = text[i]
                cur.append(c2)
                i += 1
                if c2 == "\\" and i < n:
                    cur.append(text[i])
                    i += 1
                elif c2 == q:
                    break
            continue
        if ch == "=" and i + 1 < n and text[i + 1] == ">":
            cur.append("=>")
            i += 2
            continue
        if ch == "(":
            p_depth += 1
        elif ch == ")" and p_depth > 0:
            p_depth -= 1
        elif ch == "<":
            a_depth += 1
        elif ch == ">" and a_depth > 0:
            a_depth -= 1
        elif ch == "[":
            b_depth += 1
        elif ch == "]" and b_depth > 0:
            b_depth -= 1
        elif ch == "{":
            c_depth += 1
        elif ch == "}" and c_depth > 0:
            c_depth -= 1
        elif ch == "," and p_depth == 0 and a_depth == 0 and b_depth == 0 and c_depth == 0:
            item = "".join(cur).strip()
            if item:
                out.append(item)
            cur.clear()
            i += 1
            continue
        cur.append(ch)
        i += 1
    last = "".join(cur).strip()
    if last:
        out.append(last)
    return out


def _find_matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ("'", '"'):
            q = ch
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                elif text[i] == q:
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _strip_outer_generics(ident: str) -> str:
    idx = ident.find("<")
    return ident[:idx].strip() if idx != -1 else ident.strip()


def _extract_first_generic_arg(ty_str: str) -> Optional[str]:
    lt = ty_str.find("<")
    if lt == -1:
        return None
    depth = 0
    i = lt
    n = len(ty_str)
    start = lt + 1
    while i < n:
        ch = ty_str[i]
        if ch == "=" and i + 1 < n and ty_str[i + 1] == ">":
            i += 2
            continue
        if ch == "<":
            depth += 1
        elif ch == "," and depth == 1:
            return ty_str[start:i].strip()
        elif ch == ">":
            depth -= 1
            if depth == 0:
                return ty_str[start:i].strip()
        i += 1
    return None


def _normalize_import_spec(raw_spec: str, current_rel: str) -> str:
    s = raw_spec.strip()
    if s.endswith(".d.ts"):
        s = s[:-5]
    elif s.endswith(".d.ets"):
        s = s[:-6]
    if s.startswith(("@ohos.", "@arkts.", "@kit.", "@hms.", "@system.")):
        return s
    cur_parent = pathlib.PurePosixPath(current_rel).parent
    joined = pathlib.PurePosixPath(cur_parent / s)
    parts: List[str] = []
    for part in joined.parts:
        if part == ".":
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    norm_rel = "/".join(parts)
    base = parts[-1] if parts else s
    if base.startswith(("@ohos.", "@arkts.", "@kit.")):
        return base
    return norm_rel


# ---------------------------------------------------------------------------
# Kit, Module & ArkUI Component Parsers (Iterative)
# ---------------------------------------------------------------------------


def _parse_kit_file(rel_path: str, src: str) -> Dict[Tuple[str, str], Tuple[str, int]]:
    """Return `(kit_spec, exported_name) -> (canonical_target, dialect_mask)`."""
    fname = pathlib.PurePosixPath(rel_path).name
    is_static_only = fname.endswith(".static.d.ets")
    kit_spec = fname
    for suf in (".static.d.ets", ".d.ets", ".d.ts"):
        if kit_spec.endswith(suf):
            kit_spec = kit_spec[: -len(suf)]
            break
    file_dialect = DIALECT_STATIC if is_static_only else DIALECT_BOTH
    stmts = _scan_kit_statements(src, file_dialect)

    imports_dyn: Dict[str, str] = {}
    imports_sta: Dict[str, str] = {}
    exports: Dict[Tuple[str, str], Tuple[str, int]] = {}

    for txt, dmask in stmts:
        if not txt or dmask == 0:
            continue
        if txt.startswith("import "):
            body = txt[len("import ") :].strip()
            if body.startswith("type "):
                body = body[len("type ") :].strip()
            m_from = re.search(r"\bfrom\s+['\"]([^'\"]+)['\"]$", body)
            if not m_from:
                continue
            spec = _normalize_import_spec(m_from.group(1), rel_path)
            clause = body[: m_from.start()].strip()
            pairs: List[Tuple[str, str]] = []
            if clause.startswith("* as "):
                pairs.append((clause[len("* as ") :].strip(), spec))
            elif "{" in clause:
                bo = clause.find("{")
                bc = clause.rfind("}")
                before = clause[:bo].strip().rstrip(",").strip()
                if before:
                    pairs.append((before, spec))
                if bc > bo:
                    for item in _split_top_level_commas(clause[bo + 1 : bc]):
                        it = item.strip()
                        if it.startswith("type "):
                            it = it[len("type ") :].strip()
                        orig, alias = (
                            [x.strip() for x in it.split(" as ", 1)]
                            if " as " in it
                            else (it, it)
                        )
                        if orig == "default":
                            pairs.append((alias, spec))
                        elif orig:
                            tgt = (
                                "UIAbilityContext"
                                if spec.endswith("/UIAbilityContext") and orig == "UIAbilityContext"
                                else f"{spec}.{orig}"
                            )
                            pairs.append((alias, tgt))
            elif clause:
                pairs.append((clause, spec))

            for local, tgt in pairs:
                if dmask & DIALECT_DYNAMIC:
                    imports_dyn[local] = tgt
                if dmask & DIALECT_STATIC:
                    imports_sta[local] = tgt

        elif txt.startswith("export "):
            body = txt[len("export ") :].strip()
            if body.startswith("type "):
                body = body[len("type ") :].strip()
            m_re = re.match(r"^\{([^}]*)\}\s*from\s+['\"]([^'\"]+)['\"]$", body)
            if m_re:
                spec = _normalize_import_spec(m_re.group(2), rel_path)
                for item in _split_top_level_commas(m_re.group(1)):
                    it = item.strip()
                    if it.startswith("type "):
                        it = it[len("type ") :].strip()
                    orig, alias = (
                        [x.strip() for x in it.split(" as ", 1)]
                        if " as " in it
                        else (it, it)
                    )
                    target = spec if orig == "default" else f"{spec}.{orig}"
                    prev = exports.get((kit_spec, alias))
                    exports[(kit_spec, alias)] = (
                        target,
                        (prev[1] | dmask) if prev else dmask,
                    )
                continue
            m_ex = re.match(r"^\{([^}]*)\}$", body)
            if m_ex:
                for item in _split_top_level_commas(m_ex.group(1)):
                    it = item.strip()
                    if it.startswith("type "):
                        it = it[len("type ") :].strip()
                    local, exported = (
                        [x.strip() for x in it.split(" as ", 1)]
                        if " as " in it
                        else (it, it)
                    )
                    eff_mask = 0
                    chosen_target: Optional[str] = None
                    if (dmask & DIALECT_DYNAMIC) and local in imports_dyn:
                        chosen_target = imports_dyn[local]
                        eff_mask |= DIALECT_DYNAMIC
                    if (dmask & DIALECT_STATIC) and local in imports_sta:
                        if chosen_target is None:
                            chosen_target = imports_sta[local]
                        eff_mask |= DIALECT_STATIC
                    if chosen_target is not None and eff_mask != 0:
                        if chosen_target.startswith("api/application/"):
                            cls_name = chosen_target.rsplit("/", 1)[-1]
                            chosen_target = (
                                "UIAbilityContext"
                                if cls_name == "UIAbilityContext"
                                else f"@ohos.app.ability.common.{cls_name}"
                            )
                        prev = exports.get((kit_spec, exported))
                        exports[(kit_spec, exported)] = (
                            prev[0] if prev else chosen_target,
                            (prev[1] | eff_mask) if prev else eff_mask,
                        )
    return exports


@dataclass(frozen=True)
class ScopeFrame:
    kind: str  # "root", "namespace", "class", "other"
    name: str
    extends: Tuple[str, ...]


@dataclass
class ParsedCallable:
    qual_name: str
    owner_type: Optional[str]
    member_name: str
    is_static: bool
    is_ctor: bool
    arity: int
    min_arity: int
    max_arity: int
    first_param_name: str
    has_rest: bool
    ret_raw: str
    returns_promise: bool
    unwrapped_ret_type: str
    cb_param_idx: Optional[int]
    cb_kind: Optional[str]
    cb_payload_type: Optional[str]
    permissions: Tuple[str, ...]


@dataclass
class ParsedProperty:
    owner_type: str
    prop_name: str
    prop_type: str


def _classify_param_callback(param_decl: str) -> Optional[Tuple[str, Optional[str]]]:
    colon = param_decl.find(":")
    if colon == -1:
        return None
    ty = param_decl[colon + 1 :].strip()
    for wrap in ("Optional<", "Readonly<"):
        if ty.startswith(wrap) and ty.endswith(">"):
            ty = ty[len(wrap) : -1].strip()
    parts = [p.strip() for p in ty.split("|") if p.strip() not in ("undefined", "null")]
    if not parts:
        return None
    primary = parts[0]
    if primary.startswith("AsyncCallback<") or ".AsyncCallback<" in primary:
        return ("async", _extract_first_generic_arg(primary))
    if primary.startswith("Callback<") or ".Callback<" in primary:
        return ("sync", _extract_first_generic_arg(primary))
    if "=>" in primary or primary in ("Function", "VoidCallback", "ErrorCallback"):
        return ("sync", None)
    base_ident = _strip_outer_generics(primary).rsplit(".", 1)[-1]
    if base_ident.endswith(("Callback", "Handler", "Listener", "CbFn", "Cb")):
        return ("sync", None)
    return None


def _clean_primary_type(raw_ty: str) -> Tuple[bool, str]:
    t = raw_ty.strip()
    is_prom = False
    if t.startswith("Promise<"):
        inner = _extract_first_generic_arg(t)
        if inner is not None:
            is_prom = True
            t = inner.strip()
    arms = [a.strip() for a in t.split("|") if a.strip() not in ("undefined", "null")]
    chosen = arms[0] if arms else t
    return (is_prom, _strip_outer_generics(chosen))


def _resolve_type_in_module(
    base_ty: str,
    mod_spec: str,
    imports_map: Dict[str, str],
    local_types: Set[str],
    default_export_ident: Optional[str],
) -> Optional[str]:
    if not base_ty or base_ty in PRIMITIVE_TYPE_NAMES:
        return None
    if base_ty.endswith("[]") or base_ty in (
        "Array",
        "ReadonlyArray",
        "IterableIterator",
        "Uint8Array",
        "ArrayBuffer",
    ):
        return None
    if "." in base_ty:
        lhs, rhs = base_ty.split(".", 1)
        if lhs in imports_map:
            imp_target = imports_map[lhs]
            if imp_target.startswith("api/application/"):
                cls_name = imp_target.rsplit("/", 1)[-1]
                return (
                    "UIAbilityContext"
                    if cls_name == "UIAbilityContext"
                    else f"@ohos.app.ability.common.{cls_name}"
                )
            return f"{imp_target}.{rhs}"
        if lhs == default_export_ident:
            return f"{mod_spec}.{rhs}"
    if base_ty in imports_map:
        imp_target = imports_map[base_ty]
        if imp_target.startswith("api/application/"):
            cls_name = imp_target.rsplit("/", 1)[-1]
            return (
                "UIAbilityContext"
                if cls_name == "UIAbilityContext"
                else f"@ohos.app.ability.common.{cls_name}"
            )
        return imp_target
    if base_ty in local_types:
        if mod_spec.startswith("api/application/"):
            return (
                "UIAbilityContext"
                if base_ty == "UIAbilityContext"
                else f"@ohos.app.ability.common.{base_ty}"
            )
        if base_ty == default_export_ident:
            return mod_spec
        return f"{mod_spec}.{base_ty}"
    return None


@dataclass
class ModuleExtract:
    mod_spec: str
    local_classes: Set[str]
    method_bearing_types: Set[str]
    type_extends: Dict[str, Tuple[str, ...]]
    callables: List[ParsedCallable]
    properties: List[ParsedProperty]


def _qualify_namespace_prefix(
    mod_spec: str,
    scope_stack: List[ScopeFrame],
    default_export_ident: Optional[str],
) -> str:
    ns_parts = [f.name for f in scope_stack if f.kind == "namespace" and f.name]
    if ns_parts and ns_parts[0] == default_export_ident:
        ns_parts = ns_parts[1:]
    if mod_spec.startswith("api/application/"):
        cls_stem = mod_spec.rsplit("/", 1)[-1]
        base = (
            "UIAbilityContext"
            if cls_stem == "UIAbilityContext"
            else f"@ohos.app.ability.common.{cls_stem}"
        )
        return ".".join([base, *ns_parts]) if ns_parts else base
    return ".".join([mod_spec, *ns_parts]) if ns_parts else mod_spec


def _qualify_module_member(
    mod_spec: str,
    scope_stack: List[ScopeFrame],
    member: str,
    default_export_ident: Optional[str],
) -> str:
    prefix = _qualify_namespace_prefix(mod_spec, scope_stack, default_export_ident)
    return f"{prefix}.{member}"


def _qualify_owner_type(
    mod_spec: str,
    scope_stack: List[ScopeFrame],
    default_export_ident: Optional[str],
) -> str:
    cls_frames = [f.name for f in scope_stack if f.kind == "class" and f.name]
    if not cls_frames:
        return ""
    cname = cls_frames[-1]
    if mod_spec.startswith("api/application/"):
        return (
            "UIAbilityContext"
            if cname == "UIAbilityContext"
            else f"@ohos.app.ability.common.{cname}"
        )
    prefix = _qualify_namespace_prefix(mod_spec, scope_stack, default_export_ident)
    if cname == default_export_ident and prefix == mod_spec:
        return mod_spec
    return f"{prefix}.{cname}"


def _build_callable_from_sig(
    txt: str,
    open_paren_idx: int,
    qual_name: str,
    owner_type: Optional[str],
    member_name: str,
    is_static: bool,
    is_ctor: bool,
    mod_spec: str,
    imports_map: Dict[str, str],
    local_types: Set[str],
    default_export_ident: Optional[str],
    permissions: Tuple[str, ...],
) -> Optional[ParsedCallable]:
    close_p = _find_matching_paren(txt, open_paren_idx)
    if close_p == -1:
        return None
    params_raw = txt[open_paren_idx + 1 : close_p].strip()
    after = txt[close_p + 1 :].strip()
    ret_raw = "void"
    if after.startswith(":"):
        ret_raw = after[1:].strip()
    raw_params = _split_top_level_commas(params_raw) if params_raw else []
    params = [p.strip() for p in raw_params if not re.match(r"^this\s*:", p.strip())]
    has_rest = any(p.startswith("...") for p in params)
    min_arity = 0
    for p in params:
        if p.startswith("..."):
            continue
        head = p.split(":", 1)[0].strip()
        if head.endswith("?") or "=" in p:
            continue
        min_arity += 1
    max_arity = 99 if has_rest else len(params)
    first_param_name = ""
    if params:
        fp_head = params[0].lstrip(".").split(":", 1)[0].strip().rstrip("?").strip()
        m_fp = re.match(r"^([A-Za-z_$][A-Za-z0-9_$]*)", fp_head)
        if m_fp:
            first_param_name = m_fp.group(1)

    cb_idx: Optional[int] = None
    cb_kind: Optional[str] = None
    cb_payload: Optional[str] = None
    for idx, p in enumerate(params):
        cb_info = _classify_param_callback(p)
        if cb_info is not None:
            cb_idx = idx
            cb_kind, raw_payload = cb_info
            if raw_payload:
                _, clean_pl = _clean_primary_type(raw_payload)
                cb_payload = (
                    _resolve_type_in_module(
                        clean_pl, mod_spec, imports_map, local_types, default_export_ident
                    )
                    or clean_pl
                )

    is_prom, clean_ret = _clean_primary_type(ret_raw)
    resolved_ret = (
        _resolve_type_in_module(
            clean_ret, mod_spec, imports_map, local_types, default_export_ident
        )
        or clean_ret
    )
    return ParsedCallable(
        qual_name=qual_name,
        owner_type=owner_type,
        member_name=member_name,
        is_static=is_static,
        is_ctor=is_ctor,
        arity=len(params),
        min_arity=min_arity,
        max_arity=max_arity,
        first_param_name=first_param_name,
        has_rest=has_rest,
        ret_raw=ret_raw,
        returns_promise=is_prom,
        unwrapped_ret_type=resolved_ret,
        cb_param_idx=cb_idx,
        cb_kind=cb_kind,
        cb_payload_type=cb_payload,
        permissions=permissions,
    )


def _parse_sdk_module_file(rel_path: str, src: str) -> Optional[ModuleExtract]:
    fname = pathlib.PurePosixPath(rel_path).name
    if fname.endswith(".static.d.ets"):
        return None
    if rel_path.startswith("api/application/"):
        cls_stem = fname[:-5] if fname.endswith(".d.ts") else fname.rsplit(".", 1)[0]
        mod_spec = f"api/application/{cls_stem}"
    else:
        mod_spec = fname
        for suf in (".d.ets", ".d.ts"):
            if mod_spec.endswith(suf):
                mod_spec = mod_spec[: -len(suf)]
                break

    stmts = _scan_dts_statements(src, DIALECT_BOTH)
    imports_map: Dict[str, str] = {}
    default_export_ident: Optional[str] = None
    local_types: Set[str] = set()

    for st in stmts:
        txt = st.text
        if not txt or not (st.dialect & DIALECT_DYNAMIC):
            continue
        if txt.startswith("import "):
            body = txt[len("import ") :].strip()
            if body.startswith("type "):
                body = body[len("type ") :].strip()
            m_from = re.search(r"\bfrom\s+['\"]([^'\"]+)['\"]$", body)
            if m_from:
                spec = _normalize_import_spec(m_from.group(1), rel_path)
                clause = body[: m_from.start()].strip()
                if clause.startswith("* as "):
                    imports_map[clause[5:].strip()] = spec
                elif "{" in clause:
                    bo = clause.find("{")
                    bc = clause.rfind("}")
                    before = clause[:bo].strip().rstrip(",").strip()
                    if before:
                        imports_map[before] = spec
                    if bc > bo:
                        for item in _split_top_level_commas(clause[bo + 1 : bc]):
                            it = item.strip()
                            if it.startswith("type "):
                                it = it[5:].strip()
                            orig, alias = (
                                [x.strip() for x in it.split(" as ", 1)]
                                if " as " in it
                                else (it, it)
                            )
                            imports_map[alias] = spec if orig == "default" else f"{spec}.{orig}"
                elif clause:
                    imports_map[clause] = spec
        elif st.open_braces == 1:
            m_ty = re.match(
                r"^(?:export\s+)?(default\s+)?(?:declare\s+)?(?:abstract\s+)?(?:class|interface)\s+([A-Za-z_][A-Za-z0-9_]*)",
                txt,
            )
            if m_ty:
                local_types.add(m_ty.group(2))
                if m_ty.group(1):
                    default_export_ident = m_ty.group(2)
            else:
                m_def_ns = re.match(
                    r"^export\s+default\s+(?:declare\s+)?namespace\s+([A-Za-z_][A-Za-z0-9_]*)",
                    txt,
                )
                if m_def_ns:
                    default_export_ident = m_def_ns.group(1)
        elif txt.startswith("export default "):
            ident = txt[len("export default ") :].strip()
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", ident):
                default_export_ident = ident

    scope_stack: List[ScopeFrame] = [ScopeFrame("root", "", ())]
    callables: List[ParsedCallable] = []
    properties: List[ParsedProperty] = []
    method_bearing_types: Set[str] = set()
    type_extends: Dict[str, Tuple[str, ...]] = {}

    for st in stmts:
        txt = st.text
        active = bool(st.dialect & DIALECT_DYNAMIC)
        if st.open_braces == 1:
            frame = ScopeFrame("other", "", ())
            if active and txt:
                m_ns = re.match(
                    r"^(?:export\s+)?(?:default\s+)?(?:declare\s+)?namespace\s+([A-Za-z_][A-Za-z0-9_]*)",
                    txt,
                )
                m_cls = re.match(
                    r"^(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(class|interface)\s+([A-Za-z_][A-Za-z0-9_]*)(?:<[^>]*>)?(?:\s+extends\s+([^{]+?))?(?:\s+implements\s+[^{]+)?$",
                    txt,
                )
                if m_ns:
                    frame = ScopeFrame("namespace", m_ns.group(1), ())
                elif m_cls:
                    cname = m_cls.group(2)
                    ext_raw = m_cls.group(3) or ""
                    ext_list: List[str] = []
                    if ext_raw:
                        for part in _split_top_level_commas(ext_raw):
                            resolved = _resolve_type_in_module(
                                _strip_outer_generics(part),
                                mod_spec,
                                imports_map,
                                local_types,
                                default_export_ident,
                            )
                            if resolved:
                                ext_list.append(resolved)
                    frame = ScopeFrame("class", cname, tuple(ext_list))
            scope_stack.append(frame)
            if frame.kind == "class":
                qual_cls = _qualify_owner_type(mod_spec, scope_stack, default_export_ident)
                if qual_cls and frame.extends:
                    type_extends[qual_cls] = frame.extends
            continue

        if st.close_braces == 1:
            if len(scope_stack) > 1:
                scope_stack.pop()
            continue

        if not active or not txt:
            continue

        top = scope_stack[-1]
        if top.kind in ("root", "namespace"):
            m_fn = re.match(
                r"^(?:export\s+)?(?:default\s+)?(?:declare\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)(?:<[^(]*>)?\s*\(",
                txt,
            )
            if m_fn:
                fn_name = m_fn.group(1)
                open_p = txt.find("(", m_fn.end() - 1)
                parsed = _build_callable_from_sig(
                    txt=txt,
                    open_paren_idx=open_p,
                    qual_name=_qualify_module_member(
                        mod_spec, scope_stack, fn_name, default_export_ident
                    ),
                    owner_type=None,
                    member_name=fn_name,
                    is_static=True,
                    is_ctor=False,
                    mod_spec=mod_spec,
                    imports_map=imports_map,
                    local_types=local_types,
                    default_export_ident=default_export_ident,
                    permissions=st.permissions,
                )
                if parsed is not None:
                    callables.append(parsed)
        elif top.kind == "class":
            owner_qual = _qualify_owner_type(mod_spec, scope_stack, default_export_ident)
            if not owner_qual:
                continue
            if txt.startswith("constructor") and "(" in txt:
                open_p = txt.find("(")
                parsed = _build_callable_from_sig(
                    txt=txt,
                    open_paren_idx=open_p,
                    qual_name=owner_qual,
                    owner_type=owner_qual,
                    member_name="constructor",
                    is_static=False,
                    is_ctor=True,
                    mod_spec=mod_spec,
                    imports_map=imports_map,
                    local_types=local_types,
                    default_export_ident=default_export_ident,
                    permissions=st.permissions,
                )
                if parsed is not None:
                    parsed.unwrapped_ret_type = owner_qual
                    callables.append(parsed)
                continue

            m_get = re.match(
                r"^(?:readonly\s+)?get\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)\s*:\s*(.+)$",
                txt,
            )
            if m_get:
                prop_name = m_get.group(1)
                _, base_ty = _clean_primary_type(m_get.group(2))
                resolved = _resolve_type_in_module(
                    base_ty, mod_spec, imports_map, local_types, default_export_ident
                )
                if resolved:
                    properties.append(ParsedProperty(owner_qual, prop_name, resolved))
                continue

            if re.match(r"^set\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", txt):
                continue

            m_meth = re.match(
                r"^(static\s+)?([A-Za-z_$][A-Za-z0-9_$]*)(?:<[^(]*>)?\s*\(",
                txt,
            )
            if m_meth:
                is_stat = bool(m_meth.group(1))
                mname = m_meth.group(2)
                method_bearing_types.add(owner_qual)
                open_p = txt.find("(", m_meth.end() - 1)
                parsed = _build_callable_from_sig(
                    txt=txt,
                    open_paren_idx=open_p,
                    qual_name=f"{owner_qual}.{mname}",
                    owner_type=owner_qual,
                    member_name=mname,
                    is_static=is_stat,
                    is_ctor=False,
                    mod_spec=mod_spec,
                    imports_map=imports_map,
                    local_types=local_types,
                    default_export_ident=default_export_ident,
                    permissions=st.permissions,
                )
                if parsed is not None:
                    callables.append(parsed)
                continue

            m_prop = re.match(
                r"^(?:readonly\s+)?([A-Za-z_][A-Za-z0-9_]*)\??\s*:\s*([^=()]+)$",
                txt,
            )
            if m_prop:
                pname = m_prop.group(1)
                _, base_ty = _clean_primary_type(m_prop.group(2))
                resolved = _resolve_type_in_module(
                    base_ty, mod_spec, imports_map, local_types, default_export_ident
                )
                if resolved:
                    properties.append(ParsedProperty(owner_qual, pname, resolved))

    return ModuleExtract(
        mod_spec=mod_spec,
        local_classes=local_types,
        method_bearing_types=method_bearing_types,
        type_extends=type_extends,
        callables=callables,
        properties=properties,
    )


def _parse_arkui_component_file(
    rel_path: str, src: str
) -> Tuple[Set[str], List[Tuple[str, str, int]]]:
    stmts = _scan_dts_statements(src, DIALECT_BOTH)
    pop_comps: Set[str] = set()
    events: List[Tuple[str, str, int]] = []
    current_comp: Optional[str] = None
    brace_depth = 0
    comp_depth = 0

    for st in stmts:
        txt = st.text
        if st.open_braces == 1:
            brace_depth += 1
            if current_comp is None and (st.dialect & DIALECT_DYNAMIC):
                m_attr = re.match(
                    r"^(?:export\s+)?(?:declare\s+)?class\s+([A-Za-z0-9_]+?)(?:Attribute|Method)\b",
                    txt,
                )
                if m_attr:
                    raw_c = m_attr.group(1)
                    if raw_c in ("Common", "ScrollableCommon"):
                        current_comp = "__Common__"
                    else:
                        current_comp = raw_c
                        pop_comps.add(raw_c)
                    comp_depth = brace_depth
            continue
        if st.close_braces == 1:
            if current_comp is not None and brace_depth == comp_depth:
                current_comp = None
            if brace_depth > 0:
                brace_depth -= 1
            continue
        if current_comp is not None and (st.dialect & DIALECT_DYNAMIC) and txt:
            m_ev = re.match(r"^(on[A-Z][A-Za-z0-9_]*)\s*\(", txt)
            if m_ev:
                ev_name = m_ev.group(1)
                open_p = txt.find("(")
                close_p = _find_matching_paren(txt, open_p)
                if close_p != -1:
                    params = _split_top_level_commas(txt[open_p + 1 : close_p])
                    cb_idx: Optional[int] = None
                    for idx, p in enumerate(params):
                        if _classify_param_callback(p) is not None:
                            cb_idx = idx
                            break
                    if cb_idx is not None:
                        events.append((current_comp, ev_name, cb_idx))
    return (pop_comps, events)


# ---------------------------------------------------------------------------
# Whole-SDK Surface Extraction (`sync`)
# ---------------------------------------------------------------------------


def _retained_owner_keys(semantics: dict, factory_callees: Set[str]) -> Set[str]:
    keep: Set[str] = set()
    for targets in semantics.get("archetypes", {}).values():
        for t in targets:
            keep.add(t)
            keep.add(f"{t}.Buffer")
            keep.add(f"{t}.FastBuffer")
            keep.add(f"{t}.Blob")
    for fc in factory_callees:
        if "." in fc:
            keep.add(fc.rsplit(".", 1)[0])
    return keep


def extract_sdk_surface(
    sdk_root: pathlib.Path, semantics: dict
) -> Tuple[Dict[str, str], dict]:
    """Scan `interface_sdk-js` iteratively and return `(upstream_sha_map, surface_dict)`."""
    upstream_files: Dict[str, str] = {}
    lic_path = sdk_root / "LICENSE"
    if not lic_path.is_file():
        _fail(f"missing LICENSE in {sdk_root}")
    upstream_files["LICENSE"] = _sha256_file(lic_path)

    kit_files = sorted(
        p
        for p in (sdk_root / "kits").glob("@kit.*")
        if p.is_file() and p.name.endswith((".d.ts", ".d.ets"))
    )
    arkts_files = sorted(
        p
        for p in (sdk_root / "arkts").glob("@arkts.*")
        if p.is_file() and p.name.endswith((".d.ts", ".d.ets"))
    )
    api_ohos_files = sorted(
        p
        for p in (sdk_root / "api").glob("@ohos.*")
        if p.is_file() and p.name.endswith((".d.ts", ".d.ets"))
    )
    api_app_files = sorted(
        p
        for p in (sdk_root / "api" / "application").glob("*")
        if p.is_file() and p.name.endswith((".d.ts", ".d.ets"))
    )
    arkui_comp_files = sorted(
        p
        for p in (sdk_root / "api" / "@internal" / "component" / "ets").glob("*")
        if p.is_file() and p.name.endswith((".d.ts", ".d.ets"))
    )

    for p in [*kit_files, *arkts_files, *api_ohos_files, *api_app_files, *arkui_comp_files]:
        rel = p.relative_to(sdk_root).as_posix()
        upstream_files[rel] = _sha256_file(p)

    kit_exports: Dict[Tuple[str, str], Tuple[str, int]] = {}
    for p in kit_files:
        rel = p.relative_to(sdk_root).as_posix()
        parsed_k = _parse_kit_file(rel, p.read_text(encoding="utf-8-sig", errors="replace"))
        for k, (tgt, mask) in parsed_k.items():
            prev = kit_exports.get(k)
            kit_exports[k] = (prev[0] if prev else tgt, (prev[1] | mask) if prev else mask)

    known_modules: Set[str] = set()
    all_method_types: Set[str] = {"UIAbilityContext"}
    type_extends: Dict[str, Tuple[str, ...]] = {}
    all_callables: List[ParsedCallable] = []
    all_properties: List[ParsedProperty] = []

    for p in [*arkts_files, *api_ohos_files, *api_app_files]:
        rel = p.relative_to(sdk_root).as_posix()
        ext = _parse_sdk_module_file(rel, p.read_text(encoding="utf-8-sig", errors="replace"))
        if ext is None:
            continue
        if ext.mod_spec.startswith(("@ohos.", "@arkts.")):
            known_modules.add(ext.mod_spec)
        all_method_types.update(ext.method_bearing_types)
        for t, bases in ext.type_extends.items():
            type_extends[t] = bases
        all_callables.extend(ext.callables)
        all_properties.extend(ext.properties)

    changed = True
    while changed:
        changed = False
        for child, bases in sorted(type_extends.items()):
            if child not in all_method_types and any(b in all_method_types for b in bases):
                all_method_types.add(child)
                changed = True

    props_by_owner: Dict[str, Dict[str, str]] = {}
    for prop in all_properties:
        props_by_owner.setdefault(prop.owner_type, {}).setdefault(prop.prop_name, prop.prop_type)

    inherited_props: Dict[Tuple[str, str], str] = {}
    for owner in sorted(set(props_by_owner) | set(type_extends)):
        visited: Set[str] = set()
        queue: List[str] = [owner]
        qi = 0
        while qi < len(queue):
            cur = queue[qi]
            qi += 1
            if cur in visited:
                continue
            visited.add(cur)
            for pname, pty in sorted(props_by_owner.get(cur, {}).items()):
                inherited_props.setdefault((owner, pname), pty)
            for b in type_extends.get(cur, ()):
                if b not in visited:
                    queue.append(b)

    for (owner, pname), pty in list(inherited_props.items()):
        if owner == "UIAbilityContext":
            inherited_props.setdefault(("@ohos.app.ability.UIAbilityContext", pname), pty)

    # Flatten inherited non-static instance methods across `type_extends` (iterative BFS with
    # `visited` cycle guard, preserving subclass overrides).
    inst_methods_by_owner: Dict[str, Dict[str, List[ParsedCallable]]] = {}
    for c in all_callables:
        if c.owner_type is not None and not c.is_ctor and not c.is_static:
            inst_methods_by_owner.setdefault(c.owner_type, {}).setdefault(
                c.member_name, []
            ).append(c)

    inherited_callables: List[ParsedCallable] = []
    for owner in sorted(set(inst_methods_by_owner) | set(type_extends)):
        seen_members: Set[str] = set(inst_methods_by_owner.get(owner, {}).keys())
        visited_m: Set[str] = set()
        queue_m: List[str] = [owner]
        qm = 0
        while qm < len(queue_m):
            cur = queue_m[qm]
            qm += 1
            if cur in visited_m:
                continue
            visited_m.add(cur)
            if cur != owner:
                for mname, mlist in sorted(inst_methods_by_owner.get(cur, {}).items()):
                    if mname in seen_members:
                        continue
                    seen_members.add(mname)
                    for mc in mlist:
                        inherited_callables.append(
                            ParsedCallable(
                                qual_name=f"{owner}.{mname}",
                                owner_type=owner,
                                member_name=mname,
                                is_static=False,
                                is_ctor=False,
                                arity=mc.arity,
                                min_arity=mc.min_arity,
                                max_arity=mc.max_arity,
                                first_param_name=mc.first_param_name,
                                has_rest=mc.has_rest,
                                ret_raw=mc.ret_raw,
                                returns_promise=mc.returns_promise,
                                unwrapped_ret_type=mc.unwrapped_ret_type,
                                cb_param_idx=mc.cb_param_idx,
                                cb_kind=mc.cb_kind,
                                cb_payload_type=mc.cb_payload_type,
                                permissions=mc.permissions,
                            )
                        )
            for b in type_extends.get(cur, ()):
                if b not in visited_m:
                    queue_m.append(b)

    effective_callables: List[ParsedCallable] = [*all_callables, *inherited_callables]

    factory_returns: Dict[str, Tuple[str, Optional[int]]] = {}
    promise_callees: Set[str] = set()
    owner_methods: Dict[str, Dict[str, dict]] = {}
    non_ctor_by_qual: Dict[str, List[ParsedCallable]] = {}

    for c in effective_callables:
        if c.returns_promise and not c.is_ctor:
            promise_callees.add(c.qual_name)
        if not c.is_ctor:
            non_ctor_by_qual.setdefault(c.qual_name, []).append(c)

        bucket_key = c.owner_type if c.owner_type else c.qual_name.rsplit(".", 1)[0]
        m_entry = owner_methods.setdefault(bucket_key, {}).setdefault(
            c.member_name,
            {
                "q": c.qual_name,
                "ctor": c.is_ctor,
                "acb": [],
                "scb": [],
                "ncb": [],
                "ins1": False,
                "ret_prim": True,
            },
        )
        if c.cb_param_idx is not None:
            pair = [c.arity, c.cb_param_idx]
            target_list = m_entry["acb"] if c.cb_kind == "async" else m_entry["scb"]
            if pair not in target_list:
                target_list.append(pair)
        else:
            for ar in range(c.min_arity, min(c.max_arity, 12) + 1):
                if ar not in m_entry["ncb"]:
                    m_entry["ncb"].append(ar)
            if (
                c.member_name == "insert"
                and c.first_param_name in ("index", "idx")
                and c.max_arity >= 2
            ):
                m_entry["ins1"] = True
            if c.unwrapped_ret_type not in (
                "void",
                "boolean",
                "bool",
                "number",
                "int",
                "long",
                "double",
                "float",
                "byte",
                "short",
                "bigint",
                "",
            ):
                m_entry["ret_prim"] = False

    for q, clist in sorted(non_ctor_by_qual.items()):
        ret_cands = sorted(
            {
                c.unwrapped_ret_type
                for c in clist
                if c.unwrapped_ret_type in all_method_types
                and (c.is_static or c.unwrapped_ret_type != c.owner_type)
            }
        )
        cb_cands = sorted(
            {
                (c.cb_payload_type, 1 if c.cb_kind == "async" else 0)
                for c in clist
                if c.cb_payload_type and c.cb_payload_type in all_method_types
            }
        )
        member_nm = clist[0].member_name
        if len(ret_cands) == 1:
            rty = ret_cands[0]
            matching_cb = sorted({cf for pl, cf in cb_cands if pl == rty})
            cb_f = matching_cb[0] if len(matching_cb) == 1 else None
            factory_returns[q] = (rty, cb_f)
        elif len(ret_cands) == 0 and cb_cands and member_nm not in ("off",):
            pl_types = sorted({pl for pl, _ in cb_cands})
            cb_formals = sorted({cf for _, cf in cb_cands})
            if len(pl_types) == 1 and len(cb_formals) == 1:
                factory_returns[q] = (pl_types[0], cb_formals[0])
        elif len(ret_cands) == 0 and not cb_cands:
            if any(
                not c.returns_promise
                and (c.unwrapped_ret_type == "Array" or c.unwrapped_ret_type.endswith("[]"))
                for c in clist
            ):
                factory_returns[q] = ("Array.prototype", None)

    for q in list(promise_callees):
        if q.startswith("UIAbilityContext."):
            promise_callees.add(f"@ohos.app.ability.UIAbilityContext.{q.split('.', 1)[1]}")
    for q, val in list(factory_returns.items()):
        if q.startswith("UIAbilityContext."):
            factory_returns.setdefault(
                f"@ohos.app.ability.UIAbilityContext.{q.split('.', 1)[1]}", val
            )

    property_returns: Dict[str, str] = {}
    for (owner, pname), pty in sorted(inherited_props.items()):
        if pty in all_method_types:
            property_returns[f"{owner}.{pname}"] = pty

    arkui_pops: Set[str] = {
        "If",
        "ForEach",
        "LazyForEach",
        "Repeat",
        "ViewPU",
        "ViewV2",
        "__Common__",
    }
    arkui_events: Dict[Tuple[str, str], Set[int]] = {}
    common_events: Dict[str, Set[int]] = {}
    for p in arkui_comp_files:
        rel = p.relative_to(sdk_root).as_posix()
        pops, evs = _parse_arkui_component_file(
            rel, p.read_text(encoding="utf-8-sig", errors="replace")
        )
        arkui_pops.update(pops)
        for comp, ev, cb_i in evs:
            arkui_events.setdefault((comp, ev), set()).add(cb_i)
            if comp == "__Common__":
                common_events.setdefault(ev, set()).add(cb_i)

    inherited_ui_events = (
        "onClick",
        "onTouch",
        "onAppear",
        "onDisAppear",
        "onAreaChange",
        "onHover",
    )
    for comp in sorted(arkui_pops):
        if comp in ("If", "ForEach", "LazyForEach", "Repeat", "ViewPU", "ViewV2", "__Common__"):
            continue
        for ev in inherited_ui_events:
            if ev in common_events:
                arkui_events.setdefault((comp, ev), set()).update(common_events[ev])

    # Retain only archetype-targeted owners + factory callback spawners to keep `surface.json` compact
    keep_owners = _retained_owner_keys(semantics, set(factory_returns))
    factory_callee_set = set(factory_returns)
    compact_owners: Dict[str, Dict[str, dict]] = {}
    for owner in sorted(owner_methods):
        if owner not in keep_owners:
            continue
        filtered_members: Dict[str, dict] = {}
        is_archetype_owner = any(
            owner == t or owner.startswith(f"{t}.")
            for t_list in semantics.get("archetypes", {}).values()
            for t in t_list
        )
        for mname, info in sorted(owner_methods[owner].items()):
            if not is_archetype_owner and info["q"] not in factory_callee_set:
                continue
            entry: dict = {"q": info["q"]}
            if info["ctor"]:
                entry["ctor"] = True
            if info["acb"]:
                entry["acb"] = sorted(info["acb"])
            if info["scb"]:
                entry["scb"] = sorted(info["scb"])
            if info["ncb"] and (info["acb"] or info["scb"]):
                entry["ncb"] = sorted(info["ncb"])
            if info["ins1"]:
                entry["ins1"] = True
            if mname == "remove" and not info["ret_prim"]:
                entry["nprim"] = True
            filtered_members[mname] = entry
        if filtered_members:
            compact_owners[owner] = filtered_members

    surface = {
        "schema_version": 1,
        "known_modules": sorted(known_modules),
        "kit_exports": [
            [kit, bind, tgt, mask]
            for (kit, bind), (tgt, mask) in sorted(kit_exports.items())
        ],
        "factory_returns": [
            [callee, ret_ty, cb_f]
            for callee, (ret_ty, cb_f) in sorted(factory_returns.items())
        ],
        "property_returns": [
            [prop, rty] for prop, rty in sorted(property_returns.items())
        ],
        "promise_callees": sorted(promise_callees),
        "arkui_pop_components": sorted(arkui_pops),
        "arkui_events": [
            [f"{comp}.{ev}", 0 if 0 in cbs else sorted(cbs)[0]]
            for (comp, ev), cbs in sorted(arkui_events.items())
        ],
        "owners": compact_owners,
    }
    return (upstream_files, surface)


# ---------------------------------------------------------------------------
# Archetype Expansion & Rust Code Generation (`codegen`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenSummary:
    name: str
    arity: Optional[int]
    doc: str
    flows: Tuple[Tuple[str, str, bool], ...]
    clears: Tuple[str, ...]
    exclusive: bool = False
    returns_primitive: bool = False
    json_stringify_like: bool = False
    callback_param: Optional[int] = None
    spawn_always: bool = False
    gap_enters: Tuple[Tuple[str, int], ...] = ()
    gap_return_any_index: bool = False
    prop_callbacks: Tuple[Tuple[int, str], ...] = ()


def _ep_rust(ep: str) -> str:
    if ep == "base":
        return "SdkEndpointSpec::Base"
    if ep == "return":
        return "SdkEndpointSpec::Return"
    if ep == "field_any_index":
        return "SdkEndpointSpec::FieldAnyIndex"
    if ep == "return_field_any_index":
        return "SdkEndpointSpec::ReturnFieldAnyIndex"
    if ep.startswith("param:"):
        return f"SdkEndpointSpec::Param({int(ep.split(':', 1)[1])})"
    if ep.startswith("any_param_from:"):
        return f"SdkEndpointSpec::AnyParamFrom({int(ep.split(':', 1)[1])})"
    _fail(f"unsupported endpoint spec: {ep}")


def _validate_semantics_name(
    name: str, known_modules: Set[str], allowed_legacy_prefixes: Tuple[str, ...]
) -> None:
    if not name.startswith(("@ohos.", "@arkts.")):
        return
    if name.startswith(allowed_legacy_prefixes):
        return
    if name in known_modules:
        return
    parts = name.split(".")
    for end in range(2, len(parts)):
        if ".".join(parts[:end]) in known_modules:
            return
    _fail(
        f"semantics.toml references `{name}` whose module prefix is missing from vendor/ohos-sdk/surface.json"
    )


def _expand_archetype_summaries(surface: dict, semantics: dict) -> List[GenSummary]:
    owners: Dict[str, Dict[str, dict]] = surface["owners"]
    known_modules: Set[str] = set(surface["known_modules"])
    archetypes: Dict[str, List[str]] = semantics.get("archetypes", {})
    out: Dict[Tuple[str, Optional[int]], GenSummary] = {}
    legacy_prefixes: Tuple[str, ...] = (
        "@ohos.app.ability.UIAbilityContext.",
        "@ohos.data.storage.",
        "@ohos.net.fetch.",
        "@ohos.telephony.radio.",
        "@ohos.telephony.sim.",
        "@ohos.account.appAccount.",
        "@ohos.settings.",
    )

    def put(g: GenSummary) -> None:
        out[(g.name, g.arity)] = g

    def require_owner(target: str) -> Dict[str, dict]:
        methods = owners.get(target)
        if methods:
            return methods
        _fail(
            f"semantics.toml references `{target}` missing or empty in vendor/ohos-sdk/surface.json"
        )

    for cls in archetypes.get("collection_list", []):
        methods = require_owner(cls)
        for mname, info in sorted(methods.items()):
            q = info["q"]
            if info.get("ctor"):
                put(GenSummary(q, None, f"{cls} constructor", (("any_param_from:0", "return", False),), ()))
            elif mname == "insert":
                elem_ep = "param:1" if info.get("ins1") else "param:0"
                put(GenSummary(q, None, f"{q}; element -> container", ((elem_ep, "field_any_index", True),), ()))
            elif mname in ("add", "append", "push", "addFirst", "addLast", "insertFront", "insertEnd", "fill"):
                put(GenSummary(q, None, f"{q}; element -> container", (("param:0", "field_any_index", True),), ()))
            elif mname == "set":
                put(GenSummary(q, None, f"{q}; value -> container", (("param:1", "field_any_index", True),), ()))
            elif mname in (
                "get", "getFirst", "getLast", "pop", "popFirst", "popLast", "shift",
                "removeByIndex", "at", "getFirstElement", "getLastElement",
            ):
                put(GenSummary(q, None, f"{q}; container element -> return", (("field_any_index", "return", False), ("base", "return", False)), ()))
            elif mname == "remove" and info.get("nprim"):
                put(GenSummary(q, None, f"{q}; removed element -> return", (("field_any_index", "return", False), ("base", "return", False)), ()))
            elif mname in ("convertToArray", "toArray", "values", "entries", "$_iterator", "subArrayList", "slice", "subarray", "clone"):
                put(GenSummary(q, None, f"{q}; elements -> result elements", (("field_any_index", "return_field_any_index", False), ("base", "return", False)), ()))
            elif mname == "concat":
                put(GenSummary(q, None, f"{q}; concat preserves elements", (("field_any_index", "return_field_any_index", False), ("base", "return", False), ("any_param_from:0", "return", False)), ()))
            elif mname in ("join", "toString", "toLocaleString"):
                put(GenSummary(q, None, f"{q}; elements -> string", (("field_any_index", "return", False), ("base", "return", False)), (), returns_primitive=True))
            elif mname in ("forEach", "some", "every", "findIndex"):
                put(GenSummary(q, None, f"{q}; element callback", (), (), returns_primitive=(mname != "forEach"), callback_param=0, spawn_always=True, gap_enters=(("field_any_index", 0), ("base", 0))))
            elif mname == "find":
                put(GenSummary(q, None, f"{q}; element callback + return", (("field_any_index", "return", False), ("base", "return", False)), (), callback_param=0, spawn_always=True, gap_enters=(("field_any_index", 0), ("base", 0))))
            elif mname == "filter":
                put(GenSummary(q, None, f"{q}; filtered elements", (("field_any_index", "return_field_any_index", False), ("base", "return", False)), (), callback_param=0, spawn_always=True, gap_enters=(("field_any_index", 0), ("base", 0))))
            elif mname == "map":
                put(GenSummary(q, None, f"{q}; mapped elements", (), (), callback_param=0, spawn_always=True, gap_enters=(("field_any_index", 0), ("base", 0)), gap_return_any_index=True))
            elif mname == "replaceAllElements":
                put(GenSummary(q, None, f"{q}; in-place transform callback", (), (), callback_param=0, spawn_always=True, gap_enters=(("field_any_index", 0), ("base", 0))))
            elif mname == "clear":
                put(GenSummary(q, None, f"{q}; clear container", (), ("base", "field_any_index")))
            elif mname in ("has", "isEmpty", "includes", "indexOf", "lastIndexOf", "getIndexOf", "getLastIndexOf", "getCapacity", "remove"):
                put(GenSummary(q, None, f"{q}; primitive query", (), (), returns_primitive=True))

    for cls in archetypes.get("collection_set", []):
        methods = require_owner(cls)
        for mname, info in sorted(methods.items()):
            q = info["q"]
            if info.get("ctor"):
                put(GenSummary(q, None, f"{cls} constructor", (("any_param_from:0", "return", False),), ()))
            elif mname in ("add", "addAll"):
                put(GenSummary(q, None, f"{q}; element -> set", (("param:0", "field_any_index", True),), ()))
            elif mname in ("popFirst", "popLast", "getValueAt", "removeAt") or (
                mname == "remove" and info.get("nprim")
            ):
                put(GenSummary(q, None, f"{q}; set element -> return", (("field_any_index", "return", False), ("base", "return", False)), ()))
            elif mname in ("values", "entries", "toArray", "$_iterator"):
                put(GenSummary(q, None, f"{q}; set elements -> iterator/array", (("field_any_index", "return_field_any_index", False), ("base", "return", False)), ()))
            elif mname == "forEach":
                put(GenSummary(q, None, f"{q}; set element callback", (), (), callback_param=0, spawn_always=True, gap_enters=(("field_any_index", 0), ("base", 0))))
            elif mname == "clear":
                put(GenSummary(q, None, f"{q}; clear set", (), ("base", "field_any_index")))
            elif mname in ("has", "hasAll", "isEmpty", "getIndexOf", "remove"):
                put(GenSummary(q, None, f"{q}; primitive query", (), (), returns_primitive=True))

    for cls in archetypes.get("collection_map", []):
        methods = require_owner(cls)
        for mname, info in sorted(methods.items()):
            q = info["q"]
            if info.get("ctor"):
                put(GenSummary(q, None, f"{cls} constructor", (("any_param_from:0", "return", False),), ()))
            elif mname in ("set", "put", "append", "replace", "setValueAt", "add"):
                put(GenSummary(q, None, f"{q}; value -> map", (("param:1", "field_any_index", True),), ()))
            elif mname == "setAll":
                put(GenSummary(q, None, f"{q}; source map -> target map", (("param:0", "base", False), ("param:0", "field_any_index", True)), ()))
            elif mname in ("get", "getAll", "getValueAt", "remove", "removeAt", "getFirstValue", "getLastValue"):
                put(GenSummary(q, None, f"{q}; map value -> return", (("field_any_index", "return", False), ("base", "return", False)), ()))
            elif mname in ("values", "entries", "$_iterator", "clone"):
                put(GenSummary(q, None, f"{q}; map values -> iterator", (("field_any_index", "return_field_any_index", False), ("base", "return", False)), ()))
            elif mname == "toString":
                put(GenSummary(q, None, f"{q}; map -> string", (("field_any_index", "return", False), ("base", "return", False)), (), returns_primitive=True))
            elif mname == "forEach":
                put(GenSummary(q, None, f"{q}; map value callback", (), (), callback_param=0, spawn_always=True, gap_enters=(("field_any_index", 0), ("base", 0))))
            elif mname == "clear":
                put(GenSummary(q, None, f"{q}; clear map", (), ("base", "field_any_index")))
            elif mname in ("has", "hasKey", "hasValue", "hasAll", "contains", "isEmpty", "getIndexOfKey", "getIndexOfValue", "getCapacity", "delete"):
                put(GenSummary(q, None, f"{q}; primitive check/delete", (), (), returns_primitive=True))

    for cls in archetypes.get("stateless_codec", []):
        methods = require_owner(cls)
        for mname, info in sorted(methods.items()):
            q = info["q"]
            ncb_set = set(info.get("ncb", []))
            if info.get("ctor") or mname == "create":
                continue
            if mname == "encodeInto":
                put(GenSummary(q, 2, f"{q}(input, dest); UTF-8 bytes -> dest", (("param:0", "param:1", False),), ()))
                put(GenSummary(q, None, f"{q}(input); string -> Uint8Array", (("param:0", "return", False),), ()))
                continue
            if mname == "encodeIntoUint8Array":
                put(GenSummary(q, None, f"{q}(input, dest); UTF-8 bytes -> dest", (("param:0", "param:1", False),), ()))
                continue
            if mname in (
                "encode", "encodeSync", "encodeToString", "encodeToStringSync",
                "decode", "decodeSync", "decodeToString", "decodeWithStream",
                "write", "end",
                "convert", "convertToJSObject", "fastConvertToJSObject", "largeConvertToJSObject",
            ):
                is_str_ret = mname in ("encodeToString", "encodeToStringSync", "decodeToString", "decodeWithStream", "write", "end")
                base_flows = (("param:0", "return", False),)
                put(GenSummary(q, None, f"{q}; stateless codec param:0 -> return", base_flows, (), returns_primitive=is_str_ret))
                for arity, cb_idx in info.get("acb", []):
                    cb_flows = base_flows if arity in ncb_set else ()
                    put(GenSummary(q, arity, f"{q}; stateless codec param:0 -> AsyncCallback", cb_flows, (), returns_primitive=(is_str_ret and bool(cb_flows)), callback_param=cb_idx, spawn_always=True, gap_enters=(("param:0", 1),)))

    for cls in archetypes.get("uri_url_object", []):
        methods = require_owner(cls)
        for mname, info in sorted(methods.items()):
            q = info["q"]
            if info.get("ctor") or mname in ("parseURL", "createFromParts"):
                put(GenSummary(q, None, f"{q}; input -> URI/URL instance", (("any_param_from:0", "return", False),), ()))
            elif mname in ("getQueryValue", "toString", "toJSON", "getLastSegment"):
                put(GenSummary(q, None, f"{q}; base -> string", (("base", "return", False),), (), returns_primitive=True))
            elif mname in ("getQueryValues", "getSegment", "getQueryNames", "normalize"):
                put(GenSummary(q, None, f"{q}; base -> derived URI/segments", (("base", "return", False),), ()))
            elif mname == "addQueryValue":
                put(GenSummary(q, None, f"{q}; base + query value -> URI", (("base", "return", False), ("param:1", "return", False)), ()))
            elif mname in ("addSegment", "addEncodedSegment"):
                put(GenSummary(q, None, f"{q}; base + path segment -> URI", (("base", "return", False), ("param:0", "return", False)), ()))
            elif mname in ("equals", "equalsTo", "checkIsAbsolute", "checkHierarchical", "checkOpaque", "checkRelative", "getBooleanQueryValue"):
                put(GenSummary(q, None, f"{q}; boolean check", (), (), returns_primitive=True))

    for mod in archetypes.get("buffer_module", []):
        require_owner(mod)
        for mname, info in sorted(owners.get(mod, {}).items()):
            q = info["q"]
            if mname in ("from", "concat", "transcode"):
                put(GenSummary(q, None, f"{q}; source -> Buffer", (("param:0", "return", False),), ()))
            elif mname == "alloc":
                put(GenSummary(q, None, f"{q}; fill -> Buffer", (("param:1", "return", False),), ()))
            elif mname in ("isBuffer", "isEncoding", "byteLength", "compare"):
                put(GenSummary(q, None, f"{q}; primitive buffer metadata", (), (), returns_primitive=True))
        for buf_cls in (f"{mod}.Buffer", f"{mod}.FastBuffer", f"{mod}.Blob"):
            for mname, info in sorted(owners.get(buf_cls, {}).items()):
                q = info["q"]
                if info.get("ctor"):
                    put(GenSummary(q, None, f"{buf_cls} constructor", (("param:0", "return", False),), ()))
                elif mname == "toString":
                    put(GenSummary(q, None, f"{q}; buffer -> string", (("base", "return", False),), (), returns_primitive=True))
                elif mname in ("subarray", "slice", "toJSON", "arrayBuffer", "text"):
                    put(GenSummary(q, None, f"{q}; buffer -> derived view", (("base", "return", False),), ()))
                elif mname in ("write", "fill"):
                    put(GenSummary(q, None, f"{q}; payload -> buffer", (("param:0", "base", False),), ()))
                elif mname == "copy":
                    put(GenSummary(q, None, f"{q}; base buffer -> target buffer", (("base", "param:0", False),), ()))
                elif mname in ("equals", "compare", "includes", "indexOf", "lastIndexOf"):
                    put(GenSummary(q, None, f"{q}; primitive check", (), (), returns_primitive=True))

    for cls in archetypes.get("stateful_crypto", []):
        methods = require_owner(cls)
        for mname, info in sorted(methods.items()):
            q = info["q"]
            ncb_set = set(info.get("ncb", []))
            if mname in ("update", "updateSync"):
                base_flows = (("param:0", "base", False), ("param:0", "return", False))
                put(GenSummary(q, None, f"{q}; input -> crypto state + output", base_flows, ()))
                for arity, cb_idx in info.get("acb", []):
                    cb_flows = base_flows if arity in ncb_set else (("param:0", "base", False),)
                    put(GenSummary(q, arity, f"{q}; input -> crypto state + AsyncCallback", cb_flows, (), callback_param=cb_idx, spawn_always=True, gap_enters=(("param:0", 1),)))
            elif mname in ("doFinal", "doFinalSync", "digest", "digestSync"):
                base_flows = (("base", "return", False), ("param:0", "return", False))
                put(GenSummary(q, None, f"{q}; crypto state/input -> output", base_flows, ()))
                for arity, cb_idx in info.get("acb", []):
                    enters: List[Tuple[str, int]] = [("base", 1)]
                    if arity >= 2:
                        enters.append(("param:0", 1))
                    cb_flows = base_flows if arity in ncb_set else ()
                    put(GenSummary(q, arity, f"{q}; crypto state/input -> AsyncCallback", cb_flows, (), callback_param=cb_idx, spawn_always=True, gap_enters=tuple(enters)))

    for cls in archetypes.get("keyed_store", []):
        methods = require_owner(cls)
        for mname, info in sorted(methods.items()):
            q = info["q"]
            ncb_set = set(info.get("ncb", []))
            if mname in ("put", "putSync"):
                put(GenSummary(q, None, f"{q}; value -> store", (("param:1", "field_any_index", True),), ()))
                for arity, cb_idx in info.get("acb", []):
                    put(GenSummary(q, arity, f"{q}; value -> store + AsyncCallback", (("param:1", "field_any_index", True),), (), callback_param=cb_idx, spawn_always=True))
            elif mname in ("get", "getSync", "getAll", "getAllSync"):
                base_flows = (("field_any_index", "return", False), ("base", "return", False))
                put(GenSummary(q, None, f"{q}; store -> return", base_flows, ()))
                for arity, cb_idx in info.get("acb", []):
                    cb_flows = base_flows if arity in ncb_set else ()
                    put(GenSummary(q, arity, f"{q}; store -> AsyncCallback formal 1", cb_flows, (), callback_param=cb_idx, spawn_always=True, gap_enters=(("field_any_index", 1), ("base", 1))))
            elif mname in ("clear", "clearSync"):
                put(GenSummary(q, None, f"{q}; clear store", (), ("base", "field_any_index")))
            elif mname in ("has", "hasSync"):
                put(GenSummary(q, None, f"{q}; boolean key check", (), (), returns_primitive=True))

    # Factory callback spawners (`getRdbStore(..., cb)`, `getPreferences(..., cb)`, etc.)
    factory_callee_set = {row[0] for row in surface["factory_returns"]}
    passthrough_flows = (("base", "return", False), ("any_param_from:0", "return", False))
    for owner_map in owners.values():
        for info in owner_map.values():
            q = info["q"]
            if q in factory_callee_set:
                ncb_set = set(info.get("ncb", []))
                for arity, cb_idx in info.get("acb", []):
                    if (q, arity) not in out:
                        cb_flows = passthrough_flows if arity in ncb_set else ()
                        put(GenSummary(q, arity, f"{q}; factory AsyncCallback spawn", cb_flows, (), callback_param=cb_idx, spawn_always=True))
                for arity, cb_idx in info.get("scb", []):
                    if (q, arity) not in out:
                        cb_flows = passthrough_flows if arity in ncb_set else ()
                        put(GenSummary(q, arity, f"{q}; factory Callback spawn", cb_flows, (), callback_param=cb_idx, spawn_always=True))

    # Explicit summaries (`semantics.toml`) + surface validation
    for ex in semantics.get("explicit_summaries", []):
        name = ex["name"]
        _validate_semantics_name(name, known_modules, legacy_prefixes)
        arity = ex.get("arity")
        flows = tuple((f[0], f[1], False) for f in ex.get("flows", []))
        clears = tuple(ex.get("clears", []))
        spawn_cb = ex.get("spawn_callback")
        gap_enters = tuple((ge[0], int(ge[1])) for ge in ex.get("gap_enters", []))
        prop_cbs = tuple((int(pc[0]), str(pc[1])) for pc in ex.get("prop_callbacks", []))
        put(
            GenSummary(
                name=name,
                arity=int(arity) if arity is not None else None,
                doc=ex["doc"],
                flows=flows,
                clears=clears,
                exclusive=bool(ex.get("exclusive", False)),
                returns_primitive=bool(ex.get("returns_primitive", False)),
                json_stringify_like=bool(ex.get("json_stringify_like", False)),
                callback_param=int(spawn_cb) if spawn_cb is not None else None,
                spawn_always=(spawn_cb is not None),
                gap_enters=gap_enters,
                gap_return_any_index=bool(ex.get("gap_return_any_index", False)),
                prop_callbacks=prop_cbs,
            )
        )

    for s in semantics.get("sources", {}).get("call_return", []):
        _validate_semantics_name(s, known_modules, legacy_prefixes)
    for cbs in semantics.get("sources", {}).get("callback_param", []):
        _validate_semantics_name(cbs["name"], known_modules, legacy_prefixes)
    for snk in semantics.get("sinks", {}).get("call", []):
        _validate_semantics_name(snk, known_modules, legacy_prefixes)

    return sorted(
        out.values(),
        key=lambda g: (g.name, 0 if g.arity is not None else 1, g.arity if g.arity is not None else 0),
    )


def _format_summary_expr(gs: GenSummary) -> str:
    a_lit = f"Some({gs.arity})" if gs.arity is not None else "None"
    n_lit = _rust_str(gs.name)
    d_lit = _rust_str(gs.doc)
    # Fast compact constructors for common shapes
    if (
        not gs.clears
        and not gs.exclusive
        and not gs.json_stringify_like
        and not gs.gap_return_any_index
        and not gs.prop_callbacks
    ):
        if not gs.flows and gs.callback_param is None and not gs.returns_primitive:
            return f"SdkSummarySpec::void({n_lit}, {a_lit}, {d_lit})"
        if not gs.flows and gs.callback_param is None and gs.returns_primitive:
            return f"SdkSummarySpec::primitive({n_lit}, {a_lit}, {d_lit})"
        if not gs.flows and gs.callback_param is not None and gs.spawn_always and not gs.gap_enters and not gs.returns_primitive:
            return f"SdkSummarySpec::spawn_cb({n_lit}, {a_lit}, {d_lit}, {gs.callback_param})"
        if gs.flows and gs.callback_param is None:
            fl = ", ".join(
                f"SdkFlowSpec::new({_ep_rust(fr)}, {_ep_rust(to)}, {'true' if al else 'false'})"
                for fr, to, al in gs.flows
            )
            return f"SdkSummarySpec::flows({n_lit}, {a_lit}, {d_lit}, &[{fl}], {'true' if gs.returns_primitive else 'false'})"

    cb_lit = f"Some({gs.callback_param})" if gs.callback_param is not None else "None"
    fl_lit = (
        "&["
        + ", ".join(
            f"SdkFlowSpec::new({_ep_rust(fr)}, {_ep_rust(to)}, {'true' if al else 'false'})"
            for fr, to, al in gs.flows
        )
        + "]"
        if gs.flows
        else "&[]"
    )
    cl_lit = "&[" + ", ".join(_ep_rust(c) for c in gs.clears) + "]" if gs.clears else "&[]"
    ge_lit = (
        "&["
        + ", ".join(
            f"SdkGapEnterSpec::new({_ep_rust(fr)}, {fm})" for fr, fm in gs.gap_enters
        )
        + "]"
        if gs.gap_enters
        else "&[]"
    )
    pc_lit = (
        "&[" + ", ".join(f"({idx}, {_rust_str(pn)})" for idx, pn in gs.prop_callbacks) + "]"
        if gs.prop_callbacks
        else "&[]"
    )
    return (
        f"SdkSummarySpec {{ name: {n_lit}, arity: {a_lit}, doc: {d_lit}, flows: {fl_lit}, "
        f"clears: {cl_lit}, exclusive: {'true' if gs.exclusive else 'false'}, "
        f"returns_primitive: {'true' if gs.returns_primitive else 'false'}, "
        f"json_stringify_like: {'true' if gs.json_stringify_like else 'false'}, "
        f"callback_param: {cb_lit}, spawn_always: {'true' if gs.spawn_always else 'false'}, "
        f"gap_enters: {ge_lit}, gap_return_any_index: {'true' if gs.gap_return_any_index else 'false'}, "
        f"prop_callbacks: {pc_lit} }}"
    )


def generate_ohos_sdk_rust(ohos_sdk_dir: pathlib.Path, out_dir: pathlib.Path) -> None:
    surface_path = ohos_sdk_dir / "surface.json"
    semantics_path = ohos_sdk_dir / "semantics.toml"
    if not surface_path.is_file():
        _fail(f"missing {surface_path}")
    if not semantics_path.is_file():
        _fail(f"missing {semantics_path}")

    surface = json.loads(surface_path.read_text(encoding="utf-8"))
    semantics = tomllib.loads(semantics_path.read_text(encoding="utf-8"))

    dyn_kits: Dict[Tuple[str, str], str] = {}
    sta_only_kits: Dict[Tuple[str, str], str] = {}
    for kit_s, bind_s, tgt_s, mask in surface["kit_exports"]:
        key = (kit_s, bind_s)
        if mask & DIALECT_DYNAMIC:
            dyn_kits[key] = tgt_s
        elif mask & DIALECT_STATIC:
            sta_only_kits[key] = tgt_s

    for raw_k, tgt in sorted(semantics.get("kit_extra_aliases", {}).items()):
        kit_part, bind_part = raw_k.rsplit(".", 1)
        dyn_kits[(kit_part, bind_part)] = tgt

    hms_sec = semantics.get("hms", {})
    for raw_k, tgt in sorted(hms_sec.get("kit_aliases", {}).items()):
        kit_part, bind_part = raw_k.rsplit(".", 1)
        dyn_kits[(kit_part, bind_part)] = tgt

    factories: Dict[str, Tuple[str, Optional[int]]] = {
        callee: (ret_ty, cb_f) for callee, ret_ty, cb_f in surface["factory_returns"]
    }
    for callee, rty in sorted(semantics.get("extra_factory_returns", {}).items()):
        prev = factories.get(callee)
        factories[callee] = (rty, prev[1] if prev else None)
    for callee, (rty, cb_f) in list(factories.items()):
        if rty in ("@ohos.app.ability.common.UIAbilityContext", "@ohos.app.ability.UIAbilityContext"):
            factories[callee] = ("UIAbilityContext", cb_f)

    prop_returns: Dict[str, str] = {
        prop: rty for prop, rty in surface["property_returns"]
    }
    for (kit_s, bind_s), tgt_s in sorted(dyn_kits.items()):
        prop_returns.setdefault(f"{kit_s}.{bind_s}", tgt_s)

    promise_callees = sorted(
        set(surface["promise_callees"]) | set(hms_sec.get("promise_callees", []))
    )
    arkui_pop_voids = sorted(f"{c}.pop" for c in surface["arkui_pop_components"])
    arkui_events: List[Tuple[str, int]] = sorted(
        (ev_callee, int(cb_i)) for ev_callee, cb_i in surface["arkui_events"]
    )

    gen_summaries = _expand_archetype_summaries(surface, semantics)
    cb_leaves: Set[str] = set()
    for gs in gen_summaries:
        if gs.callback_param is not None:
            cb_leaves.add(gs.name)
            cb_leaves.add(gs.name.rsplit(".", 1)[-1])
    for ev_callee, _ in arkui_events:
        cb_leaves.add(ev_callee)
        cb_leaves.add(ev_callee.rsplit(".", 1)[-1])

    call_sources: List[str] = list(semantics.get("sources", {}).get("call_return", []))
    cb_sources: List[dict] = list(semantics.get("sources", {}).get("callback_param", []))
    call_sinks: List[str] = list(semantics.get("sinks", {}).get("call", []))
    known_modules: List[str] = sorted(surface["known_modules"])

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mod.rs").write_text(
        "// Auto-generated by scripts/ohos_sdk_codegen.py — do not edit manually.\n"
        "#![allow(missing_docs)]\n\n"
        "pub mod sdk_tables;\n",
        encoding="utf-8",
    )

    lines: List[str] = [
        "// Auto-generated by scripts/ohos_sdk_codegen.py — do not edit manually.",
        "#![allow(missing_docs, clippy::too_many_lines)]",
        "",
        "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
        "pub enum SdkEndpointSpec {",
        "    Base,",
        "    Return,",
        "    Param(u16),",
        "    AnyParamFrom(u16),",
        "    FieldAnyIndex,",
        "    ReturnFieldAnyIndex,",
        "}",
        "",
        "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
        "pub struct SdkFlowSpec {",
        "    pub from: SdkEndpointSpec,",
        "    pub to: SdkEndpointSpec,",
        "    pub is_alias: bool,",
        "}",
        "",
        "impl SdkFlowSpec {",
        "    pub const fn new(from: SdkEndpointSpec, to: SdkEndpointSpec, is_alias: bool) -> Self {",
        "        Self { from, to, is_alias }",
        "    }",
        "}",
        "",
        "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
        "pub struct SdkGapEnterSpec {",
        "    pub from: SdkEndpointSpec,",
        "    pub formal: u16,",
        "}",
        "",
        "impl SdkGapEnterSpec {",
        "    pub const fn new(from: SdkEndpointSpec, formal: u16) -> Self {",
        "        Self { from, formal }",
        "    }",
        "}",
        "",
        "#[derive(Clone, Copy, Debug, PartialEq, Eq)]",
        "pub struct SdkSummarySpec {",
        "    pub name: &'static str,",
        "    pub arity: Option<u8>,",
        "    pub doc: &'static str,",
        "    pub flows: &'static [SdkFlowSpec],",
        "    pub clears: &'static [SdkEndpointSpec],",
        "    pub exclusive: bool,",
        "    pub returns_primitive: bool,",
        "    pub json_stringify_like: bool,",
        "    pub callback_param: Option<u16>,",
        "    pub spawn_always: bool,",
        "    pub gap_enters: &'static [SdkGapEnterSpec],",
        "    pub gap_return_any_index: bool,",
        "    pub prop_callbacks: &'static [(u16, &'static str)],",
        "}",
        "",
        "impl SdkSummarySpec {",
        "    pub const fn void(name: &'static str, arity: Option<u8>, doc: &'static str) -> Self {",
        "        Self {",
        "            name, arity, doc, flows: &[], clears: &[], exclusive: false,",
        "            returns_primitive: false, json_stringify_like: false, callback_param: None,",
        "            spawn_always: false, gap_enters: &[], gap_return_any_index: false, prop_callbacks: &[],",
        "        }",
        "    }",
        "    pub const fn primitive(name: &'static str, arity: Option<u8>, doc: &'static str) -> Self {",
        "        Self {",
        "            name, arity, doc, flows: &[], clears: &[], exclusive: false,",
        "            returns_primitive: true, json_stringify_like: false, callback_param: None,",
        "            spawn_always: false, gap_enters: &[], gap_return_any_index: false, prop_callbacks: &[],",
        "        }",
        "    }",
        "    pub const fn spawn_cb(name: &'static str, arity: Option<u8>, doc: &'static str, cb: u16) -> Self {",
        "        Self {",
        "            name, arity, doc, flows: &[], clears: &[], exclusive: false,",
        "            returns_primitive: false, json_stringify_like: false, callback_param: Some(cb),",
        "            spawn_always: true, gap_enters: &[], gap_return_any_index: false, prop_callbacks: &[],",
        "        }",
        "    }",
        "    pub const fn flows(name: &'static str, arity: Option<u8>, doc: &'static str, flows: &'static [SdkFlowSpec], returns_primitive: bool) -> Self {",
        "        Self {",
        "            name, arity, doc, flows, clears: &[], exclusive: false,",
        "            returns_primitive, json_stringify_like: false, callback_param: None,",
        "            spawn_always: false, gap_enters: &[], gap_return_any_index: false, prop_callbacks: &[],",
        "        }",
        "    }",
        "}",
        "",
        "pub const SDK_KNOWN_MODULES: &[&str] = &[",
    ]
    for m in known_modules:
        lines.append(f"    {_rust_str(m)},")
    lines.append("];\n")

    lines.append("pub const KIT_ALIASES: &[(&str, &str, &str)] = &[")
    for (kit_s, bind_s), tgt_s in sorted(dyn_kits.items()):
        lines.append(f"    ({_rust_str(kit_s)}, {_rust_str(bind_s)}, {_rust_str(tgt_s)}),")
    lines.append("];\n")

    lines.append("pub const STATIC_ONLY_KIT_ALIASES: &[(&str, &str, &str)] = &[")
    for (kit_s, bind_s), tgt_s in sorted(sta_only_kits.items()):
        lines.append(f"    ({_rust_str(kit_s)}, {_rust_str(bind_s)}, {_rust_str(tgt_s)}),")
    lines.append("];\n")

    lines.append("pub const SDK_FACTORY_RETURNS: &[(&str, &str, Option<u8>)] = &[")
    for callee, (rty, cb_f) in sorted(factories.items()):
        cb_lit = f"Some({cb_f})" if cb_f is not None else "None"
        lines.append(f"    ({_rust_str(callee)}, {_rust_str(rty)}, {cb_lit}),")
    lines.append("];\n")

    lines.append("pub const SDK_PROPERTY_RETURNS: &[(&str, &str)] = &[")
    for prop, rty in sorted(prop_returns.items()):
        lines.append(f"    ({_rust_str(prop)}, {_rust_str(rty)}),")
    lines.append("];\n")

    lines.append("pub const SDK_PROMISE_CALLEES: &[&str] = &[")
    for pc in promise_callees:
        lines.append(f"    {_rust_str(pc)},")
    lines.append("];\n")

    lines.append("pub const ARKUI_POP_VOID_CALLEES: &[&str] = &[")
    for pv in arkui_pop_voids:
        lines.append(f"    {_rust_str(pv)},")
    lines.append("];\n")

    lines.append("pub const ARKUI_EVENT_CALLBACKS: &[(&str, u8)] = &[")
    for ev_callee, cb_i in arkui_events:
        lines.append(f"    ({_rust_str(ev_callee)}, {cb_i}),")
    lines.append("];\n")

    lines.append("pub const SDK_CALL_SOURCES: &[&str] = &[")
    for s in call_sources:
        lines.append(f"    {_rust_str(s)},")
    lines.append("];\n")

    lines.append("pub const SDK_CALLBACK_PARAM_SOURCES: &[(&str, usize, &[u16])] = &[")
    for cbs in cb_sources:
        tps = ", ".join(str(int(x)) for x in cbs["tainted_params"])
        lines.append(
            f"    ({_rust_str(cbs['name'])}, {int(cbs['callback_arg'])}, &[{tps}]),"
        )
    lines.append("];\n")

    lines.append("pub const SDK_CALL_SINKS: &[&str] = &[")
    for snk in call_sinks:
        lines.append(f"    {_rust_str(snk)},")
    lines.append("];\n")

    lines.append("pub const SDK_CALLBACK_LEAVES: &[&str] = &[")
    for lf in sorted(cb_leaves):
        lines.append(f"    {_rust_str(lf)},")
    lines.append("];\n")

    lines.append("pub const SDK_SUMMARY_SPECS: &[SdkSummarySpec] = &[")
    for gs in gen_summaries:
        lines.append(f"    {_format_summary_expr(gs)},")
    lines.append("];\n")

    sdk_tables_path = out_dir / "sdk_tables.rs"
    sdk_tables_path.write_text("\n".join(lines), encoding="utf-8")
    try:
        subprocess.run(
            ["rustfmt", "--edition", "2024", str(out_dir / "mod.rs"), str(sdk_tables_path)],
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        _fail(f"rustfmt failed on generated OHOS SDK tables: {exc}")


# ---------------------------------------------------------------------------
# Snapshot Manifest Writing & Verification
# ---------------------------------------------------------------------------


def _write_ohos_sdk_upstream_toml(
    dest: pathlib.Path,
    repo: str,
    tag: str,
    commit: str,
    artifacts: Dict[str, str],
    upstream_files: Dict[str, str],
) -> None:
    lines = [
        "# Auto-generated by scripts/ohos_sdk_codegen.py — do not edit manually.",
        f'repository = "{repo}"',
        f'tag = "{tag}"',
        f'commit = "{commit}"',
        'license = "Apache-2.0"',
        "",
        "[artifacts]",
    ]
    for k in sorted(artifacts):
        lines.append(f'"{k}" = "{artifacts[k]}"')
    lines.append("")
    lines.append("[upstream_files]")
    for k in sorted(upstream_files):
        lines.append(f'"{k}" = "{upstream_files[k]}"')
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_ohos_sdk_snapshot(ohos_sdk_dir: pathlib.Path) -> Tuple[int, int]:
    manifest_path = ohos_sdk_dir / "UPSTREAM.toml"
    if not manifest_path.is_file():
        _fail(f"missing {manifest_path}")
    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts: dict = data.get("artifacts", {})
    upstream_files: dict = data.get("upstream_files", {})
    if not artifacts or not upstream_files:
        _fail(f"{manifest_path}: empty [artifacts] or [upstream_files]")

    for rel, want_sha in sorted(artifacts.items()):
        p = ohos_sdk_dir / rel
        if not p.is_file():
            _fail(f"missing committed OHOS SDK artifact {p}")
        got_sha = _sha256_file(p)
        if got_sha != want_sha:
            _fail(f"SHA-256 mismatch for {p}: expected {want_sha}, got {got_sha}")

    for rel, want_sha in sorted(upstream_files.items()):
        if not re.match(r"^[0-9a-f]{64}$", str(want_sha)):
            _fail(f"invalid SHA-256 in {manifest_path} for {rel}: {want_sha}")

    surface = json.loads((ohos_sdk_dir / "surface.json").read_text(encoding="utf-8"))
    semantics = tomllib.loads((ohos_sdk_dir / "semantics.toml").read_text(encoding="utf-8"))
    gen_summaries = _expand_archetype_summaries(surface, semantics)
    total_summaries = len(gen_summaries) + len(surface["arkui_events"])
    return (len(upstream_files), total_summaries)


def _sync_from_checkout(
    sdk_root: pathlib.Path,
    repo: str,
    tag: str,
    commit: str,
    ohos_sdk_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> None:
    ohos_sdk_dir.mkdir(parents=True, exist_ok=True)
    semantics_path = ohos_sdk_dir / "semantics.toml"
    if not semantics_path.is_file():
        _fail(f"missing {semantics_path}")
    semantics = tomllib.loads(semantics_path.read_text(encoding="utf-8"))
    shutil.copyfile(sdk_root / "LICENSE", ohos_sdk_dir / "LICENSE")
    upstream_files, surface = extract_sdk_surface(sdk_root, semantics)
    surface_bytes = (
        json.dumps(surface, separators=(",", ":"), sort_keys=True) + "\n"
    ).encode("utf-8")
    (ohos_sdk_dir / "surface.json").write_bytes(surface_bytes)
    artifacts = {
        "LICENSE": _sha256_file(ohos_sdk_dir / "LICENSE"),
        "surface.json": _sha256_bytes(surface_bytes),
    }
    _write_ohos_sdk_upstream_toml(
        ohos_sdk_dir / "UPSTREAM.toml",
        repo=repo,
        tag=tag,
        commit=commit,
        artifacts=artifacts,
        upstream_files=upstream_files,
    )
    generate_ohos_sdk_rust(ohos_sdk_dir, out_dir)


def sync_ohos_sdk(
    repo: str = DEFAULT_UPSTREAM_REPO,
    tag: str = "",
    commit: str = "",
    from_local: str = "",
    ohos_sdk_dir: pathlib.Path = DEFAULT_OHOS_SDK_DIR,
    out_dir: pathlib.Path = DEFAULT_GEN_DIR,
) -> Tuple[int, int]:
    if from_local:
        local_dir = pathlib.Path(from_local).resolve()
        resolved = subprocess.run(
            ["git", "-C", str(local_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if commit and resolved != commit:
            _fail(f"expected commit {commit} in {local_dir}, got {resolved}")
        eff_tag = tag
        if not eff_tag:
            desc = subprocess.run(
                ["git", "-C", str(local_dir), "describe", "--tags", "--exact-match", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            eff_tag = (
                desc.stdout.strip()
                if desc.returncode == 0 and desc.stdout.strip()
                else (DEFAULT_UPSTREAM_TAG if resolved == DEFAULT_UPSTREAM_COMMIT else "")
            )
        _sync_from_checkout(
            local_dir,
            repo,
            eff_tag,
            resolved,
            ohos_sdk_dir,
            out_dir,
        )
    else:
        eff_tag = tag or DEFAULT_UPSTREAM_TAG
        eff_commit = commit if tag else (commit or DEFAULT_UPSTREAM_COMMIT)
        with tempfile.TemporaryDirectory(prefix="erek-ohos-sdk-sync-") as tmp:
            clone_dir = pathlib.Path(tmp) / "interface_sdk-js"
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--quiet",
                    "--depth",
                    "1",
                    "--branch",
                    eff_tag,
                    "--single-branch",
                    repo,
                    str(clone_dir),
                ],
                check=True,
            )
            resolved = subprocess.run(
                ["git", "-C", str(clone_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            if eff_commit and resolved != eff_commit:
                _fail(f"expected commit {eff_commit} for {eff_tag}, got {resolved}")
            _sync_from_checkout(
                clone_dir,
                repo,
                eff_tag,
                resolved,
                ohos_sdk_dir,
                out_dir,
            )
    return verify_ohos_sdk_snapshot(ohos_sdk_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync", help="Extract OHOS SDK surface and run codegen")
    p_sync.add_argument("--repo", default=DEFAULT_UPSTREAM_REPO)
    p_sync.add_argument("--tag", default="")
    p_sync.add_argument("--commit", default="")
    p_sync.add_argument("--from-local", default="")

    sub.add_parser("codegen", help="Regenerate erek-model-ohos/src/generated from vendor/ohos-sdk")
    sub.add_parser("verify", help="Verify vendor/ohos-sdk snapshot and semantics")

    args = parser.parse_args()
    try:
        if args.cmd == "sync":
            u_cnt, s_cnt = sync_ohos_sdk(
                repo=args.repo,
                tag=args.tag,
                commit=args.commit,
                from_local=args.from_local,
            )
            print(
                f"OHOS SDK sync+codegen complete: {u_cnt} upstream .d.ts/.d.ets files locked, {s_cnt} summaries generated."
            )
        elif args.cmd == "codegen":
            generate_ohos_sdk_rust(DEFAULT_OHOS_SDK_DIR, DEFAULT_GEN_DIR)
            print("OHOS SDK codegen complete.")
        elif args.cmd == "verify":
            u_cnt, s_cnt = verify_ohos_sdk_snapshot(DEFAULT_OHOS_SDK_DIR)
            with tempfile.TemporaryDirectory(prefix="erek-ohos-sdk-verify-") as tmp:
                tmp_gen = pathlib.Path(tmp) / "generated"
                generate_ohos_sdk_rust(DEFAULT_OHOS_SDK_DIR, tmp_gen)
                for fn in ("mod.rs", "sdk_tables.rs"):
                    want = (tmp_gen / fn).read_bytes()
                    got_path = DEFAULT_GEN_DIR / fn
                    if not got_path.is_file() or got_path.read_bytes() != want:
                        _fail(
                            f"erek-model-ohos/src/generated/{fn} is out of sync (run `python3 scripts/vendor-gen.py codegen`)"
                        )
            print(
                f"OHOS SDK snapshot verified: {u_cnt} upstream files locked, {s_cnt} summaries byte-identical."
            )
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
