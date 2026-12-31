#!/usr/bin/env python3
"""Generate Five-Pillar Human Review Packets for Stage 2 crate audits (#174, A0).

Powered by the iterative `syn` workspace structural analyzer in
`tests/public_api_surface_gate.rs` so Review Packets and CI structural gates
share a single AST source of truth. Zero recursion across all functions.

Usage:
    ./scripts/run-capped.sh python3 scripts/review-packet.py <crate> [-o packet.md]
    ./scripts/run-capped.sh python3 scripts/review-packet.py --all -o target/review-packets
    ./scripts/run-capped.sh python3 scripts/review-packet.py --list
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ORDERED_CRATES: tuple[str, ...] = (
    "erek-pkg",
    "erek-hbc",
    "erek-abc",
    "erek-ir",
    "erek-abc-ir",
    "erek-hbc-ir",
    "erek-opt",
    "erek-analysis",
    "erek-taint",
    "erek-decompile",
    "erek-model-ohos",
    "erek-model-rn",
    "erek",
    "erek-cli",
)


def capped_cmd(repo_root: Path, argv: list[str]) -> list[str]:
    wrapper = repo_root / "scripts" / "run-capped.sh"
    if os.name == "posix" and wrapper.is_file():
        return [str(wrapper), *argv]
    return argv


def load_cargo_metadata(repo_root: Path) -> dict[str, dict[str, Any]]:
    proc = subprocess.run(
        capped_cmd(
            repo_root,
            ["cargo", "metadata", "--no-deps", "--locked", "--format-version", "1"],
        ),
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    pkgs: dict[str, dict[str, Any]] = {}
    for pkg in meta.get("packages", []):
        name = pkg.get("name", "")
        if name and name != "erek-workspace":
            pkgs[name] = pkg
    return pkgs


def extract_syn_audit_json(repo_root: Path, crate_arg: str) -> Any:
    with tempfile.TemporaryDirectory(prefix="erek-review-packet-") as tmp:
        out_json = Path(tmp) / "audit.json"
        env = dict(os.environ)
        env["EREK_REVIEW_PACKET_CRATE"] = crate_arg
        env["EREK_REVIEW_PACKET_OUT"] = str(out_json)
        proc = subprocess.run(
            capped_cmd(
                repo_root,
                [
                    "cargo",
                    "test",
                    "--quiet",
                    "--locked",
                    "--test",
                    "public_api_surface_gate",
                    "emit_review_packet_json",
                    "--",
                    "--ignored",
                    "--exact",
                ],
            ),
            cwd=repo_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            if proc.stdout:
                sys.stderr.write(proc.stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)
            raise subprocess.CalledProcessError(
                proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr
            )
        return json.loads(out_json.read_text(encoding="utf-8"))


def md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_crate_packet(
    report: dict[str, Any],
    pkg_meta: dict[str, Any],
    workspace_names: set[str],
) -> str:
    cname = report["crate_name"]
    lines: list[str] = []
    lines.append(f"# Human Review Packet: `{cname}`")
    lines.append("")

    # 1. Responsibility, Dependency Ring & Footprint Summary
    lines.append("## 1. Responsibility, Dependency Ring & Footprint")
    lines.append("")
    summary_paras = report.get("root_doc_summary", [])
    if summary_paras:
        for para in summary_paras:
            lines.append(f"> {para}")
        lines.append("")

    runtime_ws: list[str] = []
    runtime_ext: list[str] = []
    dev_deps: list[str] = []
    for dep in pkg_meta.get("dependencies", []):
        dname = dep.get("name", "")
        dkind = dep.get("kind") or "normal"
        opt_suffix = " *(optional)*" if dep.get("optional") else ""
        label = f"`{dname}`{opt_suffix}"
        if dkind == "dev":
            dev_deps.append(label)
        elif dname in workspace_names:
            runtime_ws.append(label)
        else:
            runtime_ext.append(label)

    features = pkg_meta.get("features", {})
    feat_parts = [f"`{k}` -> `{v}`" for k, v in sorted(features.items())]

    lines.append("| Metric | Value |")
    lines.append("| :--- | :--- |")
    lines.append(
        f"| **Publishable Library / Neutral Root** | "
        f"`publishable={report['publishable_lib']}`, `neutral_root={report['neutral_root']}` |"
    )
    lines.append(
        f"| **Handwritten Source Footprint** | "
        f"`{report['handwritten_files']}` `.rs` files, `{report['handwritten_prod_lines']}` non-test lines |"
    )
    lines.append(
        f"| **Runtime Workspace Dependencies** | {', '.join(sorted(set(runtime_ws))) or '*(none — leaf crate)*'} |"
    )
    lines.append(
        f"| **Runtime External Dependencies** | {', '.join(sorted(set(runtime_ext))) or '*(none)*'} |"
    )
    lines.append(
        f"| **Cargo Features** | {', '.join(feat_parts) or '*(zero features)*'} |"
    )
    lines.append(
        f"| **Dev Dependencies** | {', '.join(sorted(set(dev_deps))) or '*(none)*'} |"
    )
    lines.append("")

    # 2. Transitive Reachable `pub` Surface Inventory
    pc = report["pub_counts"]
    lines.append("## 2. Transitive Reachable `pub` Surface Inventory (Pillar 1 & 5)")
    lines.append("")
    lines.append(
        f"- **Counts**: `{pc['pub_mods']}` `pub mod`, `{pc['pub_types']}` `pub` types, "
        f"`{pc['pub_traits']}` `pub` traits, `{pc['pub_fns']}` `pub` functions/methods, "
        f"`{pc['pub_type_aliases']}` `pub type` aliases, `{pc['pub_values']}` `pub` consts/statics/macros, "
        f"`{pc['pub_ext_reexports']}` external/generated re-exports."
    )
    lines.append("")

    pub_items = report.get("pub_items", [])
    if pub_items:
        lines.append("| Kind | Public Path | Location | Signature / Declaration |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for row in pub_items:
            lines.append(
                f"| `{row['kind']}` | `{md_escape(row['public_path'])}` | "
                f"`{row['file']}:{row['line']}` | `{md_escape(row['detail'])}` |"
            )
        lines.append("")

    # 3. Pillar 2 Inventory: Errors, Status/Degradations & Raw Sentinels
    lines.append("## 3. Errors, Degradations & Raw Sentinels (Pillar 2)")
    lines.append("")
    err_types = [
        t for t in report.get("error_and_status_types", []) if t["category"] == "error"
    ]
    deg_types = [
        t
        for t in report.get("error_and_status_types", [])
        if t["category"] != "error"
    ]
    lines.append(f"### 3.1 Error Types (`{len(err_types)}`)")
    lines.append("")
    if err_types:
        for et in err_types:
            lines.append(
                f"- **`{et['vis']} {et['kind']} {et['name']}`** (`{et['file']}:{et['line']}`): "
                f"{', '.join(f'`{md_escape(v)}`' for v in et['variants_or_fields']) or '*(unit)*'}"
            )
    else:
        lines.append("- *(none)*")
    lines.append("")

    lines.append(f"### 3.2 Completion, Outcome & Budget Types (`{len(deg_types)}`)")
    lines.append("")
    if deg_types:
        for dt in deg_types:
            lines.append(
                f"- **`{dt['vis']} {dt['kind']} {dt['name']}`** (`{dt['file']}:{dt['line']}`): "
                f"{', '.join(f'`{md_escape(v)}`' for v in dt['variants_or_fields']) or '*(unit)*'}"
            )
    else:
        lines.append("- *(none)*")
    lines.append("")

    sentinels = report.get("raw_sentinels", [])
    lines.append(
        f"### 3.3 Raw `u32::MAX` / `u16::MAX` / `0xFFFF*` Sentinel Sites (`{len(sentinels)}`)"
    )
    lines.append("")
    if sentinels:
        by_file: dict[str, list[str]] = {}
        for s in sentinels:
            by_file.setdefault(s["file"], []).append(
                f"`:{s['line']}` `{s['token']}` in `{s['enclosing_item']}`"
            )
        for fpath, entries in sorted(by_file.items()):
            preview = ", ".join(entries[:10])
            extra = f" *(+{len(entries) - 10} more)*" if len(entries) > 10 else ""
            lines.append(f"- `{fpath}` (`{len(entries)}`): {preview}{extra}")
    else:
        lines.append("- *(zero raw sentinel literals in non-test `src/`)*")
    lines.append("")

    # 4. Hard Ratchet Violations (Pillar 2 & 4)
    d_viols = report.get("type_depth_violations", [])
    t_viols = report.get("tuple_violations", [])
    b_loops = report.get("bounded_loops", [])
    lines.append("## 4. Hard Ratchet Baseline Debt (Pillar 2 & 4)")
    lines.append("")
    lines.append(
        f"- **Alias-expanded `D(T) > 3` positions**: `{len(d_viols)}`"
    )
    lines.append(
        f"- **Boundary & field multi/`bool` tuples**: `{len(t_viols)}`"
    )
    lines.append(
        f"- **Non-test `for _ in 0..N` range loops**: `{len(b_loops)}`"
    )
    lines.append("")

    if d_viols:
        lines.append("### 4.1 `D(T) > 3` Type Nesting Sites")
        lines.append("")
        lines.append("| Depth | Location | Item Position | Written Type |")
        lines.append("| ---: | :--- | :--- | :--- |")
        for v in d_viols:
            item_pos = v["key"].split(" :: ", 1)[-1]
            lines.append(
                f"| **`{v['depth']}`** | `{v['file']}:{v['line']}` | "
                f"`{md_escape(item_pos)}` | `{md_escape(v['written_ty'])}` |"
            )
        lines.append("")

    if t_viols:
        lines.append("### 4.2 Boundary & Struct/Enum Field Multi/`bool` Tuples")
        lines.append("")
        lines.append("| Kind | Location | Item Position | Written Type |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for v in t_viols:
            item_pos = v["key"].split(" :: ", 1)[-1]
            lines.append(
                f"| `{v['tuple_reason']}` | `{v['file']}:{v['line']}` | "
                f"`{md_escape(item_pos)}` | `{md_escape(v['written_ty'])}` |"
            )
        lines.append("")

    if b_loops:
        lines.append("### 4.3 Non-Test `for _ in 0..N` Range Loops")
        lines.append("")
        for lp in b_loops:
            item_pos = lp["key"].split(" :: ", 1)[-1]
            lines.append(
                f"- `{lp['file']}:{lp['line']}` (`{md_escape(item_pos)}`): `{md_escape(lp['header'])}`"
            )
        lines.append("")

    # 5. Human Review Trigger Hotspots (Pillar 3 & 5)
    large_structs = report.get("large_structs", [])
    same_key = report.get("same_key_structs", [])
    many_params = report.get("many_param_fns", [])
    all_long = report.get("long_fns", [])
    non_opcode_long = [fn for fn in all_long if not fn["is_opcode_table"]]
    opcode_long = [fn for fn in all_long if fn["is_opcode_table"]]

    lines.append("## 5. Human Review Trigger Hotspots (Pillar 3 & 5)")
    lines.append("")
    lines.append(
        f"- **Structs `> 20` fields**: `{len(large_structs)}`"
    )
    lines.append(
        f"- **Structs with `>= 5` same-key collections**: `{len(same_key)}`"
    )
    lines.append(
        f"- **Functions `> 7` parameters**: `{len(many_params)}`"
    )
    lines.append(
        f"- **Functions `> 300` lines (non-opcode-table)**: `{len(non_opcode_long)}` "
        f"*(plus `{len(opcode_long)}` in registered opcode/dispatch files)*"
    )
    lines.append("")

    if large_structs:
        lines.append("### 5.1 Structs `> 20` Fields")
        lines.append("")
        for st in large_structs:
            lines.append(
                f"- **`{st['field_count']}` fields** — `{st['vis']} struct {st['name']}` (`{st['file']}:{st['line']}`)"
            )
        lines.append("")

    if same_key:
        lines.append("### 5.2 Structs With `>= 5` Same-Key Collections")
        lines.append("")
        for sk in same_key:
            samples = ", ".join(f"`{f}`" for f in sk["sample_fields"])
            lines.append(
                f"- **`{sk['collection_count']}` collections keyed by `{sk['key_ty']}`** — "
                f"`{sk['vis']} struct {sk['struct_name']}` (`{sk['file']}:{sk['line']}`): {samples}"
            )
        lines.append("")

    if many_params:
        lines.append("### 5.3 Functions `> 7` Parameters")
        lines.append("")
        for fn in many_params:
            lines.append(
                f"- **`{fn['param_count']}` params** — `{fn['vis']} fn {fn['name']}` (`{fn['file']}:{fn['line']}`)"
            )
        lines.append("")

    if non_opcode_long:
        lines.append("### 5.4 Functions `> 300` Lines (Non-Opcode-Table)")
        lines.append("")
        for fn in non_opcode_long:
            lines.append(
                f"- **`{fn['line_count']}` lines** — `{fn['vis']} fn {fn['name']}` "
                f"(`{fn['file']}:{fn['start_line']}-{fn['end_line']}`)"
            )
        lines.append("")

    if opcode_long:
        lines.append("### 5.5 Registered Opcode/Dispatch Table Functions `> 300` Lines")
        lines.append("")
        for fn in opcode_long:
            lines.append(
                f"- `{fn['line_count']}` lines — `{fn['vis']} fn {fn['name']}` "
                f"(`{fn['file']}:{fn['start_line']}-{fn['end_line']}`)"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "crate",
        nargs="?",
        default=None,
        help="Workspace crate name (e.g. `erek-pkg`, `erek-analysis`)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate Review Packets for all 14 workspace crates (requires `-o <dir>`)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List workspace crates in Stage 2 dependency-ring audit order",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output Markdown file path (or output directory when `--all` is set)",
    )
    args = parser.parse_args()

    if args.list:
        for idx, cname in enumerate(ORDERED_CRATES, 1):
            print(f"{idx:2d}. {cname}")
        return 0

    repo_root = Path(__file__).resolve().parent.parent
    pkgs = load_cargo_metadata(repo_root)
    ws_names = set(pkgs.keys())

    if args.all:
        if not args.output:
            print("error: `--all` requires `-o <output_dir>`", file=sys.stderr)
            return 2
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        all_reports: dict[str, dict[str, Any]] = extract_syn_audit_json(repo_root, "all")
        for cname in ORDERED_CRATES:
            rep = all_reports[cname]
            md = render_crate_packet(rep, pkgs[cname], ws_names)
            dest = out_dir / f"{cname}.md"
            dest.write_text(md, encoding="utf-8")
            print(f"wrote {dest}")
        return 0

    if not args.crate:
        parser.print_help(sys.stderr)
        return 2

    if args.crate not in pkgs:
        print(
            f"error: unknown crate `{args.crate}` (valid: {', '.join(ORDERED_CRATES)})",
            file=sys.stderr,
        )
        return 2

    rep = extract_syn_audit_json(repo_root, args.crate)
    md = render_crate_packet(rep, pkgs[args.crate], ws_names)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"wrote {out_path}")
    else:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
