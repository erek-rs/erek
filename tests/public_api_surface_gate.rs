//! Mechanical Public API Surface, Rustdoc & Type-Simplicity Conformance Gate (`#148`).
//!
//! Enforces human-reviewable public crate surfaces across all workspace member
//! crates (verified 1-to-1 against `cargo metadata`) with two-way self-cleaning
//! legacy allowlists (an unlisted violation fails CI immediately; a fixed legacy
//! item also fails CI until deleted from its allowlist):
//!
//! 1. **Crate-root safety & `docs.rs` lints**: every workspace crate declares
//!    top-level `#![forbid(unsafe_code)]` and non-test `deny(clippy::unwrap_used)`,
//!    and every publishable library crate declares top-level `#![deny(missing_docs)]`.
//! 2. **Zero root glob re-exports & zero platform leakage**: `src/lib.rs` never
//!    uses `pub use ...::*;`, and engine-neutral crates never re-export
//!    `erek-model-*` symbols (including `crate::model_*::...` or grouped
//!    `pub use {model_ohos::..., ...};`) into their root namespace.
//! 3. **Curated root `pub mod` inventory & exact ratcheted root export counts**:
//!    newly added internal modules cannot accidentally become `pub mod` at crate
//!    root, and root `pub` export counts are pinned two-way so every reduction
//!    across Waves 1–5 immediately ratchets the ceiling downward.
//! 4. **Ban new multi-element (`>= 3`) or `bool`-discriminant tuple returns on
//!    handwritten `pub fn`s** (including `pub unsafe fn`, `pub extern fn`, and
//!    `-> impl Iterator<Item = (...)>`, keyed by enclosing `mod` / `impl` scope
//!    so same-named methods in one file never collide).

#![forbid(unsafe_code)]

#[path = "public_api_surface_gate/structural_audit.rs"]
mod structural_audit;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) struct CrateSurfaceSpec {
    pub(crate) name: &'static str,
    pub(crate) publishable_lib: bool,
    pub(crate) neutral_root: bool,
    pub(crate) approved_pub_mods: &'static [&'static str],
    /// Exact ratcheted root export count (`pub use` leaf paths + root `pub` items).
    /// Note: on `erek-abc`, Wave 1 replaces the legacy `pub use model::*;` entry
    /// with a curated `model` export set and updates this baseline deliberately.
    pub(crate) exact_root_exports: usize,
}

pub(crate) const CRATE_SPECS: &[CrateSurfaceSpec] = &[
    CrateSurfaceSpec {
        name: "erek-pkg",
        publishable_lib: true,
        neutral_root: true,
        approved_pub_mods: &["zip"],
        exact_root_exports: 31,
    },
    CrateSurfaceSpec {
        name: "erek-abc",
        publishable_lib: true,
        neutral_root: true,
        approved_pub_mods: &[
            "builder",
            "isa",
            "model",
            "pandasm",
            "static_builder",
            "string_pool",
        ],
        exact_root_exports: 51,
    },
    CrateSurfaceSpec {
        name: "erek-hbc",
        publishable_lib: true,
        neutral_root: true,
        approved_pub_mods: &["debug", "isa", "regex", "sld"],
        exact_root_exports: 48,
    },
    CrateSurfaceSpec {
        name: "erek-ir",
        publishable_lib: true,
        neutral_root: true,
        approved_pub_mods: &[
            "build",
            "cfg",
            "collections",
            "consts",
            "dom",
            "effects",
            "exec",
            "frame",
            "function",
            "graph",
            "id",
            "module",
            "op",
            "parallel_copy",
            "provenance",
            "query",
            "regalloc",
            "remap",
            "scc",
            "ssa_build",
            "symbol",
            "ty",
            "usedef",
            "verify",
        ],
        exact_root_exports: 103,
    },
    CrateSurfaceSpec {
        name: "erek-abc-ir",
        publishable_lib: true,
        neutral_root: true,
        approved_pub_mods: &["lift", "lower"],
        exact_root_exports: 22,
    },
    CrateSurfaceSpec {
        name: "erek-hbc-ir",
        publishable_lib: true,
        neutral_root: true,
        approved_pub_mods: &["lift", "lower"],
        exact_root_exports: 15,
    },
    CrateSurfaceSpec {
        name: "erek-opt",
        publishable_lib: true,
        neutral_root: true,
        approved_pub_mods: &[
            "const_eval",
            "copyprop",
            "dce",
            "inline",
            "peephole",
            "sccp",
        ],
        exact_root_exports: 5,
    },
    CrateSurfaceSpec {
        name: "erek-analysis",
        publishable_lib: true,
        neutral_root: true,
        approved_pub_mods: &[
            "bridge",
            "builtins",
            "callgraph",
            "control",
            "dataflow",
            "execution",
            "frame",
            "lifecycle",
            "module_link",
        ],
        exact_root_exports: 6,
    },
    CrateSurfaceSpec {
        name: "erek-taint",
        publishable_lib: true,
        neutral_root: true,
        approved_pub_mods: &[
            "driver",
            "fact",
            "gap",
            "names",
            "oracle",
            "platform",
            "problem",
            "prototype",
            "reactive",
            "summary",
        ],
        exact_root_exports: 56,
    },
    CrateSurfaceSpec {
        name: "erek-decompile",
        publishable_lib: true,
        neutral_root: true,
        approved_pub_mods: &[
            "anchor",
            "dump",
            "emit",
            "fitness",
            "recover",
            "split",
            "structure",
            "sugar",
        ],
        exact_root_exports: 35,
    },
    CrateSurfaceSpec {
        name: "erek-model-ohos",
        publishable_lib: true,
        neutral_root: false,
        approved_pub_mods: &[
            "bridge",
            "decompile",
            "generated",
            "lifecycle",
            "name_cache",
            "ohmurl",
            "reactive",
            "taint",
        ],
        exact_root_exports: 33,
    },
    CrateSurfaceSpec {
        name: "erek-model-rn",
        publishable_lib: true,
        neutral_root: false,
        approved_pub_mods: &[
            "bridge",
            "decompile",
            "lifecycle",
            "metro",
            "reactive",
            "specifier",
            "taint",
        ],
        exact_root_exports: 42,
    },
    CrateSurfaceSpec {
        name: "erek",
        publishable_lib: true,
        neutral_root: true,
        approved_pub_mods: &[
            "error", "input", "lift", "observer", "pipeline", "preset", "session",
        ],
        exact_root_exports: 42,
    },
    CrateSurfaceSpec {
        name: "erek-cli",
        publishable_lib: false,
        neutral_root: true,
        approved_pub_mods: &[
            "analyze",
            "asm",
            "cli",
            "decompile",
            "dis",
            "extract",
            "hbc_bridge",
            "info",
            "input",
            "mcp",
            "rewrite",
            "taint",
            "taint_config",
        ],
        exact_root_exports: 10,
    },
];

/// Self-cleaning Wave 1 target: publishable library crates not yet declaring
/// `#![deny(missing_docs)]`.
const LEGACY_MISSING_DOCS_ALLOWLIST: &[&str] = &[];

/// Self-cleaning Wave 1 target: expanded root glob re-export paths (`pub use ...::*;`).
const LEGACY_ROOT_GLOB_ALLOWLIST: &[(&str, &str)] = &[];

/// Self-cleaning Wave 5A target: expanded platform-model symbol paths re-exported
/// directly into a neutral crate's root namespace.
const LEGACY_NEUTRAL_ROOT_MODEL_REEXPORTS: &[(&str, &str)] = &[];

/// Self-cleaning Waves 1–5 ledger of existing handwritten `pub fn`s returning a
/// `>= 3`-element tuple or a `bool`-carrying tuple `(..., bool ...)`, keyed by
/// `(relative_file_path, scope_qualified_fn_name)` (`#148`).
const LEGACY_TUPLE_RETURN_LEDGER: &[(&str, &str)] = &[];

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn cargo_bin() -> String {
    std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned())
}

/// Replace all comments (`//...`, nested `/*...*/`) and string/char/byte-char
/// literal bodies with spaces while preserving newlines and structural tokens.
/// Zero recursion.
fn scrub_comments_and_literals(src: &str) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];
        if b == b'\n' {
            out.push('\n');
            i += 1;
            continue;
        }
        // Line comment
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Nested block comment
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < len && depth > 0 {
                if bytes[i] == b'\n' {
                    out.push('\n');
                    i += 1;
                } else if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    let ch = src[i..].chars().next().expect("valid UTF-8");
                    i += ch.len_utf8();
                }
            }
            out.push(' ');
            continue;
        }
        // Byte character literal `b'...'` (must precede raw-string check)
        if b == b'b'
            && i + 1 < len
            && bytes[i + 1] == b'\''
            && (i == 0 || !is_ident_char_before(src, i))
            && let Some(end) = consume_char_literal(src, i + 1)
        {
            out.push(' ');
            i = end;
            continue;
        }
        // Character literal `'x'`, `'\''`, `'🦀'` (distinguished from `'lifetime`)
        if b == b'\''
            && let Some(end) = consume_char_literal(src, i)
        {
            out.push(' ');
            i = end;
            continue;
        }
        // Raw string literal: r"...", r#"..."#, br#"..."#, cr#"..."#
        let raw_prefix_len = if b == b'r' && (i == 0 || !is_ident_char_before(src, i)) {
            if i + 1 < len && bytes[i + 1] == b'#' && i + 2 < len && is_ident_start_at(src, i + 2) {
                // Raw identifier `r#ident`, NOT a raw string literal!
                None
            } else {
                Some(1usize)
            }
        } else if (b == b'b' || b == b'c')
            && i + 1 < len
            && bytes[i + 1] == b'r'
            && (i == 0 || !is_ident_char_before(src, i))
        {
            Some(2usize)
        } else {
            None
        };
        if let Some(plen) = raw_prefix_len {
            let mut j = i + plen;
            let mut hashes = 0usize;
            while j < len && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < len && bytes[j] == b'"' {
                out.push('"');
                j += 1;
                while j < len {
                    if bytes[j] == b'\n' {
                        out.push('\n');
                        j += 1;
                        continue;
                    }
                    if bytes[j] == b'"' && j + hashes < len {
                        let mut ok = true;
                        for k in 0..hashes {
                            if bytes[j + 1 + k] != b'#' {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            j += 1 + hashes;
                            break;
                        }
                    }
                    let ch = src[j..].chars().next().expect("valid UTF-8");
                    j += ch.len_utf8();
                }
                out.push('"');
                i = j;
                continue;
            }
        }
        // Byte string `b"..."` / C string `c"..."` / normal string `"..."`
        if (b == b'b' || b == b'c')
            && i + 1 < len
            && bytes[i + 1] == b'"'
            && (i == 0 || !is_ident_char_before(src, i))
        {
            out.push('"');
            i += 2;
            while i < len {
                if bytes[i] == b'\n' {
                    out.push('\n');
                    i += 1;
                } else if bytes[i] == b'\\' {
                    if i + 1 < len {
                        let esc = src[i + 1..].chars().next().expect("valid UTF-8");
                        if esc == '\n' {
                            out.push('\n');
                        }
                        i += 1 + esc.len_utf8();
                    } else {
                        i += 1;
                    }
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    let ch = src[i..].chars().next().expect("valid UTF-8");
                    i += ch.len_utf8();
                }
            }
            out.push('"');
            continue;
        }
        if b == b'"' {
            out.push('"');
            i += 1;
            while i < len {
                if bytes[i] == b'\n' {
                    out.push('\n');
                    i += 1;
                } else if bytes[i] == b'\\' {
                    if i + 1 < len {
                        let esc = src[i + 1..].chars().next().expect("valid UTF-8");
                        if esc == '\n' {
                            out.push('\n');
                        }
                        i += 1 + esc.len_utf8();
                    } else {
                        i += 1;
                    }
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    let ch = src[i..].chars().next().expect("valid UTF-8");
                    i += ch.len_utf8();
                }
            }
            out.push('"');
            continue;
        }

        let ch = src[i..].chars().next().expect("valid UTF-8");
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// If `src[quote_idx..]` begins a valid character literal (`'x'`, `'🦀'`, `'\''`,
/// `'\x7f'`, `'\u{1F980}'`) rather than a lifetime (`'a`, `'static`), return the
/// byte offset immediately after the closing `'`.
fn consume_char_literal(src: &str, quote_idx: usize) -> Option<usize> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    if quote_idx + 2 >= len || bytes[quote_idx] != b'\'' {
        return None;
    }
    if bytes[quote_idx + 1] == b'\\' {
        // Skip `\` and the escaped character (even if it is `'` or `\`), then find
        // the closing `'` on the same line.
        let esc_ch = src[quote_idx + 2..].chars().next()?;
        if esc_ch == '\n' {
            return None;
        }
        let mut j = quote_idx + 2 + esc_ch.len_utf8();
        while j < len && bytes[j] != b'\n' {
            if bytes[j] == b'\'' {
                return Some(j + 1);
            }
            let c = src[j..].chars().next()?;
            j += c.len_utf8();
        }
        None
    } else {
        let ch = src[quote_idx + 1..].chars().next()?;
        if ch == '\'' || ch == '\n' {
            return None;
        }
        let close = quote_idx + 1 + ch.len_utf8();
        if close < len && bytes[close] == b'\'' {
            Some(close + 1)
        } else {
            None
        }
    }
}

fn is_ident_char(ch: char) -> bool {
    ch == '_' || ch.is_alphanumeric()
}

fn is_ident_char_before(src: &str, byte_idx: usize) -> bool {
    src[..byte_idx]
        .chars()
        .next_back()
        .is_some_and(is_ident_char)
}

fn is_ident_start_at(src: &str, byte_idx: usize) -> bool {
    src[byte_idx..].chars().next().is_some_and(is_ident_char)
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Iteratively expand a Rust `use` tree (`a::{b::{c, d,}, e}`) into normalized
/// leaf paths (`["a::b::c", "a::b::d", "a::e"]`). Zero recursion.
fn expand_use_tree_iterative(use_body: &str) -> Vec<String> {
    let mut leaves = Vec::new();
    let mut stack: Vec<(String, &str)> = vec![(String::new(), use_body.trim())];

    while let Some((prefix, cur)) = stack.pop() {
        let trimmed = cur.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Locate top-level `{ ... }` in `trimmed`
        let bytes = trimmed.as_bytes();
        let mut open_brace = None;
        let mut close_brace = None;
        let mut depth = 0usize;
        for (idx, &b) in bytes.iter().enumerate() {
            if b == b'{' {
                if depth == 0 {
                    open_brace = Some(idx);
                }
                depth += 1;
            } else if b == b'}' {
                depth = depth.saturating_sub(1);
                if depth == 0 && open_brace.is_some() {
                    close_brace = Some(idx);
                    break;
                }
            }
        }

        if let (Some(l), Some(r)) = (open_brace, close_brace) {
            let head = collapse_ws(trimmed[..l].trim()).replace(" :: ", "::");
            let combined_prefix = if prefix.is_empty() {
                head
            } else if head.is_empty() {
                prefix
            } else {
                format!(
                    "{}::{}",
                    prefix.trim_end_matches(':'),
                    head.trim_start_matches(':')
                )
            };

            let inner = &trimmed[l + 1..r];
            let ib = inner.as_bytes();
            let mut sub_depth = 0usize;
            let mut seg_start = 0usize;
            let mut children: Vec<&str> = Vec::new();
            for (idx, &b) in ib.iter().enumerate() {
                match b {
                    b'{' => sub_depth += 1,
                    b'}' => sub_depth = sub_depth.saturating_sub(1),
                    b',' if sub_depth == 0 => {
                        let part = inner[seg_start..idx].trim();
                        if !part.is_empty() {
                            children.push(part);
                        }
                        seg_start = idx + 1;
                    }
                    _ => {}
                }
            }
            let tail = inner[seg_start..].trim();
            if !tail.is_empty() {
                children.push(tail);
            }

            for child in children.into_iter().rev() {
                stack.push((combined_prefix.clone(), child));
            }
        } else {
            let leaf = collapse_ws(trimmed)
                .replace(" ::", "::")
                .replace(":: ", "::");
            if leaf == "self" && !prefix.is_empty() {
                leaves.push(prefix.trim_end_matches(':').to_owned());
            } else if prefix.is_empty() {
                leaves.push(leaf);
            } else {
                leaves.push(format!(
                    "{}::{}",
                    prefix.trim_end_matches(':'),
                    leaf.trim_start_matches(':')
                ));
            }
        }
    }

    leaves
}

fn is_platform_model_symbol_path(path: &str) -> Option<String> {
    let trimmed = path.trim();
    // Ignore crate-namespace alias (`erek_model_ohos as model_ohos`), which has no `::` tail
    // after the crate name; flag any symbol reach (`...::Symbol` or `...::*`).
    let main_path = trimmed.split(" as ").next().unwrap_or(trimmed).trim();
    let raw_segs: Vec<&str> = main_path
        .split("::")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let norm_segs: Vec<&str> = raw_segs
        .into_iter()
        .map(|seg| seg.strip_prefix("r#").unwrap_or(seg))
        .collect();

    let mut idx = 0usize;
    while idx < norm_segs.len() && matches!(norm_segs[idx], "crate" | "self" | "super") {
        idx += 1;
    }
    let tail = &norm_segs[idx..];
    if tail.len() >= 2
        && matches!(
            tail[0],
            "model_ohos" | "erek_model_ohos" | "model_rn" | "erek_model_rn"
        )
    {
        Some(tail.join("::"))
    } else {
        None
    }
}

struct RootSurface {
    has_forbid_unsafe: bool,
    has_deny_missing_docs: bool,
    has_deny_unwrap: bool,
    pub_mods: Vec<String>,
    glob_reexports: Vec<String>,
    model_reexports: Vec<String>,
    root_export_count: usize,
}

fn parse_crate_root_surface(raw_src: &str) -> RootSurface {
    let clean = strip_cfg_test_items(&scrub_comments_and_literals(raw_src));
    let bytes = clean.as_bytes();
    let len = bytes.len();

    let mut has_forbid_unsafe = false;
    let mut has_deny_missing_docs = false;
    let mut has_deny_unwrap = false;

    // 1. Scan crate-level inner attributes `#![...]` strictly at brace depth 0.
    let mut brace_depth = 0usize;
    let mut idx = 0usize;
    while idx < len {
        match bytes[idx] {
            b'{' => {
                brace_depth += 1;
                idx += 1;
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                idx += 1;
            }
            b'#' if brace_depth == 0 && idx + 1 < len && bytes[idx + 1] == b'!' => {
                let mut j = idx + 2;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < len && bytes[j] == b'[' {
                    let mut bdepth = 1usize;
                    let content_start = j + 1;
                    j += 1;
                    while j < len && bdepth > 0 {
                        if bytes[j] == b'[' {
                            bdepth += 1;
                        } else if bytes[j] == b']' {
                            bdepth -= 1;
                        }
                        j += 1;
                    }
                    let attr = collapse_ws(&clean[content_start..j - 1]).replace(' ', "");
                    if attr == "forbid(unsafe_code)" {
                        has_forbid_unsafe = true;
                    }
                    if attr == "deny(missing_docs)" {
                        has_deny_missing_docs = true;
                    }
                    if attr == "deny(clippy::unwrap_used)"
                        || attr == "cfg_attr(not(test),deny(clippy::unwrap_used))"
                    {
                        has_deny_unwrap = true;
                    }
                    idx = j;
                    continue;
                }
                idx += 1;
            }
            _ => idx += 1,
        }
    }

    // 2. Split top-level items at depth 0 (`{}` depth == 0).
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut statements: Vec<&str> = Vec::new();
    let mut i = 0usize;
    while i < len {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let mut next = i + 1;
                    while next < len && bytes[next].is_ascii_whitespace() {
                        next += 1;
                    }
                    if next >= len || bytes[next] != b';' {
                        statements.push(&clean[start..=i]);
                        start = i + 1;
                    }
                }
            }
            b';' if depth == 0 => {
                statements.push(&clean[start..=i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }

    let mut pub_mods = Vec::new();
    let mut glob_reexports = Vec::new();
    let mut model_reexports = Vec::new();
    let mut root_export_count = 0usize;

    for raw_stmt in statements {
        let mut s = raw_stmt.trim();
        // Strip leading outer/inner attributes `#[...]` / `#![...]` at depth 0
        while s.starts_with('#') {
            if let Some(open) = s.find('[') {
                let sb = s.as_bytes();
                let mut bdepth = 0usize;
                let mut end_idx = None;
                for (k, &ch) in sb.iter().enumerate().skip(open) {
                    if ch == b'[' {
                        bdepth += 1;
                    } else if ch == b']' {
                        bdepth -= 1;
                        if bdepth == 0 {
                            end_idx = Some(k);
                            break;
                        }
                    }
                }
                if let Some(k) = end_idx {
                    s = s[k + 1..].trim_start();
                    continue;
                }
            }
            break;
        }

        // Ignore `pub(crate)`, `pub(super)`, `pub(in ...)`
        if !s.starts_with("pub ") && !s.starts_with("pub\n") && !s.starts_with("pub\t") {
            continue;
        }
        let norm = collapse_ws(s);
        let mut after_pub = norm.strip_prefix("pub ").unwrap_or("").trim_start();

        if let Some(rest) = after_pub.strip_prefix("mod ") {
            let mod_name = read_ident_token(rest);
            if !mod_name.is_empty() {
                pub_mods.push(mod_name);
            }
            continue;
        }

        if let Some(rest) = after_pub.strip_prefix("use ") {
            let body = rest.trim_end_matches(';').trim();
            let expanded = expand_use_tree_iterative(body);
            for path in &expanded {
                if path.ends_with("::*") || path == "*" {
                    glob_reexports.push(path.clone());
                }
                if let Some(leak) = is_platform_model_symbol_path(path) {
                    model_reexports.push(leak);
                }
            }
            root_export_count += expanded.len();
            continue;
        }

        if after_pub.starts_with("extern crate ") {
            root_export_count += 1;
            continue;
        }

        // Strip function qualifiers (`const`, `async`, `unsafe`, `extern "..."`)
        loop {
            if let Some(r) = after_pub.strip_prefix("const ") {
                if !r.starts_with("fn ") && !r.starts_with("unsafe ") && !r.starts_with("extern ") {
                    break;
                }
                after_pub = r.trim_start();
            } else if let Some(r) = after_pub.strip_prefix("async ") {
                after_pub = r.trim_start();
            } else if let Some(r) = after_pub.strip_prefix("unsafe ") {
                after_pub = r.trim_start();
            } else if let Some(r) = after_pub.strip_prefix("extern ") {
                let r = r.trim_start();
                if let Some(after_q) = r.strip_prefix('"') {
                    if let Some(end_q) = after_q.find('"') {
                        after_pub = after_q[end_q + 1..].trim_start();
                    } else {
                        break;
                    }
                } else {
                    after_pub = r;
                }
            } else {
                break;
            }
        }

        let is_direct_item = after_pub.starts_with("fn ")
            || after_pub.starts_with("struct ")
            || after_pub.starts_with("enum ")
            || after_pub.starts_with("union ")
            || after_pub.starts_with("trait ")
            || after_pub.starts_with("type ")
            || after_pub.starts_with("const ")
            || after_pub.starts_with("static ");
        if is_direct_item {
            root_export_count += 1;
        }
    }

    pub_mods.sort();
    pub_mods.dedup();
    RootSurface {
        has_forbid_unsafe,
        has_deny_missing_docs,
        has_deny_unwrap,
        pub_mods,
        glob_reexports,
        model_reexports,
        root_export_count,
    }
}

fn read_ident_token(s: &str) -> String {
    let trimmed = s.trim_start();
    let (prefix, rest) = if let Some(r) = trimmed.strip_prefix("r#") {
        ("r#", r)
    } else {
        ("", trimmed)
    };
    let core: String = rest.chars().take_while(|&c| is_ident_char(c)).collect();
    if core.is_empty() {
        String::new()
    } else {
        format!("{prefix}{core}")
    }
}

/// Strip any item annotated with `#[cfg(test)]` (whether `mod`, `fn`, `impl`,
/// `struct`, or `use`) from a comment-scrubbed Rust source string. Zero recursion.
fn strip_cfg_test_items(clean_src: &str) -> String {
    let bytes = clean_src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        if bytes[i] == b'#'
            && (i + 1 >= len || bytes[i + 1] != b'!')
            && let Some((attr_end, is_cfg_test)) = parse_outer_attr_group(clean_src, i)
            && is_cfg_test
        {
            // Skip the annotated item or struct/enum field:
            // - field/variant inside `{ ... }`: terminates at `,` (consume `,`) or
            //   enclosing `}` (leave `}` intact so the enclosing item closes normally!).
            // - standalone item: terminates at `;` or after its `{ ... }` body.
            let mut k = attr_end;
            let mut paren = 0usize;
            let mut angle = 0usize;
            while k < len {
                match bytes[k] {
                    b'(' => paren += 1,
                    b')' => paren = paren.saturating_sub(1),
                    b'<' => angle += 1,
                    b'>' if k == 0 || bytes[k - 1] != b'-' => {
                        angle = angle.saturating_sub(1);
                    }
                    b',' if paren == 0 && angle == 0 => {
                        k += 1;
                        break;
                    }
                    b'}' if paren == 0 && angle == 0 => {
                        // Leave enclosing `}` unconsumed!
                        break;
                    }
                    b';' if paren == 0 && angle == 0 => {
                        k += 1;
                        break;
                    }
                    b'{' if paren == 0 && angle == 0 => {
                        let mut bdepth = 1usize;
                        k += 1;
                        while k < len && bdepth > 0 {
                            if bytes[k] == b'{' {
                                bdepth += 1;
                            } else if bytes[k] == b'}' {
                                bdepth -= 1;
                            }
                            k += 1;
                        }
                        let mut after = k;
                        while after < len && bytes[after].is_ascii_whitespace() {
                            after += 1;
                        }
                        if after < len && bytes[after] == b';' {
                            k = after + 1;
                        }
                        break;
                    }
                    _ => {}
                }
                let ch = clean_src[k..].chars().next().expect("valid UTF-8");
                k += ch.len_utf8();
            }
            i = k;
            continue;
        }

        let ch = clean_src[i..].chars().next().expect("valid UTF-8");
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Parse consecutive outer attributes `#[...]` starting at `start`; return
/// `(end_offset_after_attrs, saw_cfg_test)`.
fn parse_outer_attr_group(src: &str, start: usize) -> Option<(usize, bool)> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut j = start;
    let mut saw_any = false;
    let mut saw_cfg_test = false;

    while j < len && bytes[j] == b'#' {
        if j + 1 < len && bytes[j + 1] == b'!' {
            break;
        }
        let mut k = j + 1;
        while k < len && bytes[k].is_ascii_whitespace() {
            k += 1;
        }
        if k >= len || bytes[k] != b'[' {
            break;
        }
        let content_start = k + 1;
        let mut depth = 1usize;
        k += 1;
        while k < len && depth > 0 {
            if bytes[k] == b'[' {
                depth += 1;
            } else if bytes[k] == b']' {
                depth -= 1;
            }
            k += 1;
        }
        if depth != 0 {
            return None;
        }
        saw_any = true;
        let attr_norm = collapse_ws(&src[content_start..k - 1]).replace(' ', "");
        if attr_norm == "cfg(test)" {
            saw_cfg_test = true;
        }
        j = k;
        while j < len && bytes[j].is_ascii_whitespace() {
            j += 1;
        }
    }

    saw_any.then_some((j, saw_cfg_test))
}

fn is_word_at(src: &str, pos: usize, word: &str) -> bool {
    let end = pos + word.len();
    if src.get(pos..end) != Some(word) {
        return false;
    }
    let prev_ok = pos == 0 || !is_ident_char_before(src, pos);
    let next_ok = end == src.len() || !is_ident_start_at(src, end);
    prev_ok && next_ok
}

/// Inspect a cleaned Rust return-type slice (between `->` and `{` / `;` / `where`)
/// and return `true` if any non-`Fn*` tuple `(T1, T2, ...)` (including inside
/// `impl Iterator<Item = (A, B, C)>`) has `>= 3` top-level elements or `>= 2`
/// elements where one element is bare `bool`. Zero recursion.
fn return_type_has_tuple_soup(ret_ty: &str) -> bool {
    let s = collapse_ws(ret_ty);
    let bytes = s.as_bytes();
    let len = bytes.len();

    // Iterative stack of open `(` frames: `(is_fn_trait_args, comma_count, elem_start, has_bare_bool)`
    let mut stack: Vec<(bool, usize, usize, bool)> = Vec::new();
    let mut angle_depths: Vec<usize> = Vec::new();
    let mut cur_angle = 0usize;
    let mut i = 0usize;

    while i < len {
        match bytes[i] {
            b'<' => cur_angle += 1,
            b'>' => {
                if i == 0 || bytes[i - 1] != b'-' {
                    cur_angle = cur_angle.saturating_sub(1);
                }
            }
            b'(' => {
                let prefix = s[..i].trim_end();
                let is_fn_args = ends_with_word(prefix, "Fn")
                    || ends_with_word(prefix, "FnMut")
                    || ends_with_word(prefix, "FnOnce")
                    || ends_with_word(prefix, "fn");
                angle_depths.push(cur_angle);
                cur_angle = 0;
                stack.push((is_fn_args, 0, i + 1, false));
            }
            b',' => {
                if cur_angle == 0
                    && let Some(frame) = stack.last_mut()
                {
                    let seg = s[frame.2..i].trim();
                    if seg == "bool" {
                        frame.3 = true;
                    }
                    if !seg.is_empty() {
                        frame.1 += 1;
                    }
                    frame.2 = i + 1;
                }
            }
            b')' => {
                if let Some((is_fn_args, commas, elem_start, mut has_bool)) = stack.pop() {
                    let last_seg = s[elem_start..i].trim();
                    if last_seg == "bool" {
                        has_bool = true;
                    }
                    let elem_count = if commas == 0 {
                        usize::from(!last_seg.is_empty())
                    } else {
                        commas + usize::from(!last_seg.is_empty())
                    };
                    if !is_fn_args && (elem_count >= 3 || (elem_count >= 2 && has_bool)) {
                        return true;
                    }
                }
                cur_angle = angle_depths.pop().unwrap_or(0);
            }
            _ => {}
        }
        i += 1;
    }
    false
}

fn ends_with_word(prefix: &str, word: &str) -> bool {
    if let Some(before) = prefix.strip_suffix(word) {
        before.chars().next_back().is_none_or(|c| !is_ident_char(c))
    } else {
        false
    }
}

/// Extract a concise scope label for an `impl ... {` header (e.g.
/// `impl<'a> Foo<'a>` -> `"Foo"`, `impl Trait for Foo<T>` -> `"<Foo as Trait>"`).
fn summarize_impl_target(header: &str) -> String {
    let collapsed = collapse_ws(header);
    let main_part = collapsed.split(" where ").next().unwrap_or(&collapsed);
    if let Some((trait_part, self_part)) = main_part.split_once(" for ") {
        let trait_name = strip_generics_and_lifetimes(trait_part);
        let self_name = strip_generics_and_lifetimes(self_part);
        if trait_name.is_empty() {
            self_name
        } else {
            format!("<{self_name} as {trait_name}>")
        }
    } else {
        strip_generics_and_lifetimes(main_part)
    }
}

fn strip_generics_and_lifetimes(raw: &str) -> String {
    let mut out = String::new();
    let bytes = raw.as_bytes();
    let mut angle = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => {
                angle += 1;
                i += 1;
            }
            b'>' if i == 0 || bytes[i - 1] != b'-' => {
                angle = angle.saturating_sub(1);
                i += 1;
            }
            _ => {
                let ch = raw[i..].chars().next().expect("valid UTF-8");
                if angle == 0 {
                    out.push(ch);
                }
                i += ch.len_utf8();
            }
        }
    }
    let cleaned = collapse_ws(&out);
    cleaned
        .trim_start_matches("unsafe ")
        .trim()
        .rsplit("::")
        .next()
        .unwrap_or(&cleaned)
        .trim()
        .to_owned()
}

/// Extract `(scope_qualified_fn_name, return_type)` for every `pub` function in a
/// comment-scrubbed, `#[cfg(test)]`-stripped Rust source file. Tracks enclosing
/// `mod` and `impl` blocks iteratively so identically named methods in one file
/// never collide. Zero recursion.
fn scan_pub_fn_tuple_returns(src: &str) -> Vec<(String, String)> {
    let clean = strip_cfg_test_items(&scrub_comments_and_literals(src));
    let bytes = clean.as_bytes();
    let len = bytes.len();
    let mut hits = Vec::new();

    // `(brace_depth_on_entry, scope_label)`
    let mut scope_stack: Vec<(usize, String)> = Vec::new();
    let mut brace_depth = 0usize;
    let mut pending_scope: Option<String> = None;
    let mut i = 0usize;

    while i < len {
        match bytes[i] {
            b'{' => {
                brace_depth += 1;
                if let Some(label) = pending_scope.take() {
                    scope_stack.push((brace_depth, label));
                }
                i += 1;
                continue;
            }
            b'}' => {
                while scope_stack.last().is_some_and(|(d, _)| *d == brace_depth) {
                    scope_stack.pop();
                }
                brace_depth = brace_depth.saturating_sub(1);
                pending_scope = None;
                i += 1;
                continue;
            }
            b';' => {
                pending_scope = None;
                i += 1;
                continue;
            }
            _ => {}
        }

        // Track inline `mod <name> {`
        if is_word_at(&clean, i, "mod") {
            let mut j = i + 3;
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let mod_name = read_ident_token(&clean[j..]);
            if !mod_name.is_empty() {
                j += mod_name.len();
                pending_scope = Some(mod_name);
                i = j;
                continue;
            }
        }

        // Track `impl ... {` (but NOT `-> impl Trait`!)
        if is_word_at(&clean, i, "impl") {
            let before = clean[..i].trim_end();
            if !before.ends_with("->")
                && !before.ends_with(':')
                && !before.ends_with('(')
                && !before.ends_with(',')
                && !before.ends_with('<')
            {
                let mut j = i + 4;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                // Skip optional `impl<...>` generic params
                if j < len && bytes[j] == b'<' {
                    let mut g = 1usize;
                    j += 1;
                    while j < len && g > 0 {
                        if bytes[j] == b'<' {
                            g += 1;
                        } else if bytes[j] == b'>' && (j == 0 || bytes[j - 1] != b'-') {
                            g -= 1;
                        }
                        j += 1;
                    }
                }
                let hdr_start = j;
                let mut angle = 0usize;
                let mut paren = 0usize;
                while j < len {
                    if angle == 0 && paren == 0 && (bytes[j] == b'{' || bytes[j] == b';') {
                        break;
                    }
                    match bytes[j] {
                        b'<' => angle += 1,
                        b'>' if j == 0 || bytes[j - 1] != b'-' => {
                            angle = angle.saturating_sub(1);
                        }
                        b'(' => paren += 1,
                        b')' => paren = paren.saturating_sub(1),
                        _ => {}
                    }
                    j += 1;
                }
                if j < len && bytes[j] == b'{' {
                    let label = summarize_impl_target(&clean[hdr_start..j]);
                    if !label.is_empty() {
                        pending_scope = Some(label);
                    }
                }
                i = j;
                continue;
            }
        }

        // Match `pub` not followed by `(` (`pub(crate)` etc.)
        if is_word_at(&clean, i, "pub") {
            let mut j = i + 3;
            while j < len && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < len && bytes[j] == b'(' {
                i = j + 1;
                continue;
            }
            // Optional qualifiers: `const`, `async`, `unsafe`, `extern "..."`
            loop {
                if is_word_at(&clean, j, "const") || is_word_at(&clean, j, "async") {
                    j += 5;
                } else if is_word_at(&clean, j, "unsafe") {
                    j += 6;
                } else if is_word_at(&clean, j, "extern") {
                    j += 6;
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < len && bytes[j] == b'"' {
                        j += 1;
                        while j < len && bytes[j] != b'"' {
                            j += 1;
                        }
                        if j < len {
                            j += 1;
                        }
                    }
                } else {
                    break;
                }
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
            }

            if is_word_at(&clean, j, "fn") {
                j += 2;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let fn_name = read_ident_token(&clean[j..]);
                if !fn_name.is_empty() {
                    j += fn_name.len();
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < len && bytes[j] == b'<' {
                        let mut gdepth = 1usize;
                        j += 1;
                        while j < len && gdepth > 0 {
                            if bytes[j] == b'<' {
                                gdepth += 1;
                            } else if bytes[j] == b'>' && (j == 0 || bytes[j - 1] != b'-') {
                                gdepth -= 1;
                            }
                            j += 1;
                        }
                    }
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < len && bytes[j] == b'(' {
                        let mut pdepth = 1usize;
                        j += 1;
                        while j < len && pdepth > 0 {
                            if bytes[j] == b'(' {
                                pdepth += 1;
                            } else if bytes[j] == b')' {
                                pdepth -= 1;
                            }
                            j += 1;
                        }
                        while j < len && bytes[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        if j + 1 < len && bytes[j] == b'-' && bytes[j + 1] == b'>' {
                            j += 2;
                            let ret_start = j;
                            let mut angle = 0usize;
                            let mut paren = 0usize;
                            while j < len {
                                if paren == 0 && angle == 0 {
                                    if bytes[j] == b'{' || bytes[j] == b';' {
                                        break;
                                    }
                                    if is_word_at(&clean, j, "where") {
                                        break;
                                    }
                                }
                                match bytes[j] {
                                    b'(' => paren += 1,
                                    b')' => paren = paren.saturating_sub(1),
                                    b'<' => angle += 1,
                                    b'>' if j == 0 || bytes[j - 1] != b'-' => {
                                        angle = angle.saturating_sub(1);
                                    }
                                    _ => {}
                                }
                                j += 1;
                            }
                            let ret_ty = collapse_ws(&clean[ret_start..j]);
                            if return_type_has_tuple_soup(&ret_ty) {
                                let qualified = if scope_stack.is_empty() {
                                    fn_name
                                } else {
                                    let prefix = scope_stack
                                        .iter()
                                        .map(|(_, s)| s.as_str())
                                        .collect::<Vec<_>>()
                                        .join("::");
                                    format!("{prefix}::{fn_name}")
                                };
                                hits.push((qualified, ret_ty));
                            }
                        }
                    }
                }
                i = j;
                continue;
            }
        }

        let ch = clean[i..].chars().next().expect("valid UTF-8");
        i += ch.len_utf8();
    }

    hits
}

/// Iteratively collect handwritten production `.rs` files under `<crate>/src`,
/// failing loudly on I/O errors and guarding against symlink cycles.
fn collect_handwritten_src_files(crate_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut visited_dirs: BTreeSet<PathBuf> = BTreeSet::new();
    let src_root = crate_dir.join("src");
    let canon_root = fs::canonicalize(&src_root)
        .unwrap_or_else(|e| panic!("failed to canonicalize {}: {e}", src_root.display()));
    visited_dirs.insert(canon_root);

    let mut stack = vec![src_root];
    while let Some(dir) = stack.pop() {
        let rd = fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("failed to read directory {}: {e}", dir.display()));
        let mut children: Vec<PathBuf> = rd
            .map(|entry| {
                entry
                    .unwrap_or_else(|e| {
                        panic!("directory entry error under {}: {e}", dir.display())
                    })
                    .path()
            })
            .collect();
        children.sort();
        for child in children.into_iter().rev() {
            let meta = fs::symlink_metadata(&child)
                .unwrap_or_else(|e| panic!("failed to stat {}: {e}", child.display()));
            if meta.file_type().is_symlink() {
                panic!("unexpected symlink inside crate src/: {}", child.display());
            }
            let Some(name) = child.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if meta.is_dir() {
                if matches!(name, "generated" | "tests") {
                    continue;
                }
                let canon = fs::canonicalize(&child)
                    .unwrap_or_else(|e| panic!("failed to canonicalize {}: {e}", child.display()));
                if visited_dirs.insert(canon) {
                    stack.push(child);
                }
            } else if child.extension().and_then(|e| e.to_str()) == Some("rs") {
                if matches!(name, "tests.rs" | "testutil.rs") {
                    continue;
                }
                out.push(child);
            }
        }
    }
    out
}

#[test]
fn crate_specs_match_cargo_metadata_workspace_members() {
    let root = workspace_root();
    let out = Command::new(cargo_bin())
        .current_dir(&root)
        .args(["metadata", "--no-deps", "--locked", "--format-version", "1"])
        .output()
        .expect("run cargo metadata --no-deps --locked");
    assert!(
        out.status.success(),
        "cargo metadata failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let meta: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("parse cargo metadata JSON");
    let packages = meta["packages"].as_array().expect("packages array");

    let actual_members: BTreeSet<String> = packages
        .iter()
        .filter_map(|p| p["name"].as_str())
        .filter(|&name| name != "erek-workspace")
        .map(str::to_owned)
        .collect();
    let spec_members: BTreeSet<String> = CRATE_SPECS.iter().map(|s| s.name.to_owned()).collect();
    assert_eq!(
        CRATE_SPECS.len(),
        spec_members.len(),
        "CRATE_SPECS contains duplicate crate entries"
    );
    assert_eq!(
        spec_members, actual_members,
        "CRATE_SPECS in tests/public_api_surface_gate.rs must match Cargo workspace members 1-to-1"
    );
}

#[test]
fn published_library_crates_enforce_crate_level_safety_and_rustdoc_lints() {
    let root = workspace_root();
    let mut violations = Vec::new();
    let mut missing_docs_observed = BTreeSet::new();

    for spec in CRATE_SPECS {
        let lib_path = root.join(spec.name).join("src/lib.rs");
        let src = fs::read_to_string(&lib_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", lib_path.display()));
        let surface = parse_crate_root_surface(&src);

        if !surface.has_forbid_unsafe {
            violations.push(format!(
                "[{}] missing crate-level `#![forbid(unsafe_code)]` in src/lib.rs",
                spec.name
            ));
        }
        if !surface.has_deny_unwrap {
            violations.push(format!(
                "[{}] missing crate-level `#![cfg_attr(not(test), deny(clippy::unwrap_used))]` in src/lib.rs",
                spec.name
            ));
        }
        if spec.publishable_lib && !surface.has_deny_missing_docs {
            missing_docs_observed.insert(spec.name);
        }
    }

    let expected_missing_docs: BTreeSet<&str> =
        LEGACY_MISSING_DOCS_ALLOWLIST.iter().copied().collect();
    for &crate_name in missing_docs_observed.difference(&expected_missing_docs) {
        violations.push(format!(
            "[{crate_name}] publishable library crate is missing crate-level `#![deny(missing_docs)]` in src/lib.rs"
        ));
    }
    for &stale in expected_missing_docs.difference(&missing_docs_observed) {
        violations.push(format!(
            "[{stale}] now declares `#![deny(missing_docs)]` — remove stale entry from LEGACY_MISSING_DOCS_ALLOWLIST"
        ));
    }

    assert!(
        violations.is_empty(),
        "Crate-root safety/rustdoc lint violations ({}):\n  {}",
        violations.len(),
        violations.join("\n  ")
    );
}

#[test]
fn crate_roots_forbid_glob_reexports_and_platform_leakage() {
    let root = workspace_root();
    let mut observed_globs: BTreeSet<(String, String)> = BTreeSet::new();
    let mut observed_model_leaks: BTreeSet<(String, String)> = BTreeSet::new();

    for spec in CRATE_SPECS {
        let lib_path = root.join(spec.name).join("src/lib.rs");
        let src = fs::read_to_string(&lib_path).expect("read src/lib.rs");
        let surface = parse_crate_root_surface(&src);

        for g in surface.glob_reexports {
            observed_globs.insert((spec.name.to_owned(), g));
        }
        if spec.neutral_root {
            for leak in surface.model_reexports {
                observed_model_leaks.insert((spec.name.to_owned(), leak));
            }
        }
    }

    let expected_globs: BTreeSet<(String, String)> = LEGACY_ROOT_GLOB_ALLOWLIST
        .iter()
        .map(|(c, s)| ((*c).to_owned(), (*s).to_owned()))
        .collect();
    let expected_leaks: BTreeSet<(String, String)> = LEGACY_NEUTRAL_ROOT_MODEL_REEXPORTS
        .iter()
        .map(|(c, s)| ((*c).to_owned(), (*s).to_owned()))
        .collect();

    let mut violations = Vec::new();
    for (c, g) in observed_globs.difference(&expected_globs) {
        violations.push(format!(
            "[{c}] forbidden root glob re-export `{g}` in src/lib.rs"
        ));
    }
    for (c, g) in expected_globs.difference(&observed_globs) {
        violations.push(format!(
            "[{c}] stale LEGACY_ROOT_GLOB_ALLOWLIST entry `{g}` — remove it!"
        ));
    }
    for (c, l) in observed_model_leaks.difference(&expected_leaks) {
        violations.push(format!(
            "[{c}] neutral crate root must not re-export platform-model symbol `{l}`"
        ));
    }
    for (c, l) in expected_leaks.difference(&observed_model_leaks) {
        violations.push(format!(
            "[{c}] stale LEGACY_NEUTRAL_ROOT_MODEL_REEXPORTS entry `{l}` — remove it!"
        ));
    }

    assert!(
        violations.is_empty(),
        "Root glob / platform-leakage violations ({}):\n  {}",
        violations.len(),
        violations.join("\n  ")
    );
}

#[test]
fn crate_roots_obey_approved_pub_mod_lists_and_ratcheted_export_counts() {
    let root = workspace_root();
    let mut violations = Vec::new();

    for spec in CRATE_SPECS {
        let lib_path = root.join(spec.name).join("src/lib.rs");
        let src = fs::read_to_string(&lib_path).expect("read src/lib.rs");
        let surface = parse_crate_root_surface(&src);

        let observed_mods: BTreeSet<&str> = surface.pub_mods.iter().map(String::as_str).collect();
        let approved_mods: BTreeSet<&str> = spec.approved_pub_mods.iter().copied().collect();

        for &extra in observed_mods.difference(&approved_mods) {
            violations.push(format!(
                "[{}] unapproved new `pub mod {extra};` in src/lib.rs (keep internal pass modules `pub(crate)` or update CRATE_SPECS intentionally)",
                spec.name
            ));
        }
        for &stale in approved_mods.difference(&observed_mods) {
            violations.push(format!(
                "[{}] `pub mod {stale};` was internalized — ratchet `approved_pub_mods` down in tests/public_api_surface_gate.rs!",
                spec.name
            ));
        }

        if surface.root_export_count > spec.exact_root_exports {
            violations.push(format!(
                "[{}] root `pub` export count grew from {} to {} (prefer domain submodules / options structs over expanding crate root)",
                spec.name, spec.exact_root_exports, surface.root_export_count
            ));
        } else if surface.root_export_count < spec.exact_root_exports {
            violations.push(format!(
                "[{}] root `pub` export count shrank from {} to {} — ratchet `exact_root_exports` down in tests/public_api_surface_gate.rs!",
                spec.name, spec.exact_root_exports, surface.root_export_count
            ));
        }
    }

    assert!(
        violations.is_empty(),
        "Root `pub mod` / export count violations ({}):\n  {}",
        violations.len(),
        violations.join("\n  ")
    );
}

#[test]
fn public_function_returns_avoid_multi_tuple_and_boolean_tuple_soup() {
    let root = workspace_root();
    let mut observed: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();

    for spec in CRATE_SPECS {
        let crate_dir = root.join(spec.name);
        for file in collect_handwritten_src_files(&crate_dir) {
            let rel = file
                .strip_prefix(&root)
                .expect("under workspace root")
                .to_string_lossy()
                .replace('\\', "/");
            let src = fs::read_to_string(&file).expect("read .rs source");
            for (qualified_fn, ret_ty) in scan_pub_fn_tuple_returns(&src) {
                observed
                    .entry((rel.clone(), qualified_fn))
                    .or_default()
                    .push(ret_ty);
            }
        }
    }

    let mut violations = Vec::new();
    for ((rel, qfn), tys) in &observed {
        if tys.len() > 1 {
            violations.push(format!(
                "{rel} :: duplicate scope-qualified tuple-returning function key `{qfn}` ({} occurrences: {tys:?})",
                tys.len()
            ));
        }
    }

    let expected: BTreeSet<(String, String)> = LEGACY_TUPLE_RETURN_LEDGER
        .iter()
        .map(|(p, f)| ((*p).to_owned(), (*f).to_owned()))
        .collect();
    let observed_keys: BTreeSet<(String, String)> = observed.keys().cloned().collect();

    for key in observed_keys.difference(&expected) {
        let ret = &observed[key][0];
        violations.push(format!(
            "{} :: `pub fn {} -> {ret}` introduces a `>= 3`-element or `bool`-carrying tuple return (define a named struct/enum instead)",
            key.0, key.1
        ));
    }
    for stale in expected.difference(&observed_keys) {
        violations.push(format!(
            "{} :: `{}` no longer returns a multi/bool tuple — remove stale entry from LEGACY_TUPLE_RETURN_LEDGER!",
            stale.0, stale.1
        ));
    }

    assert!(
        violations.is_empty(),
        "Public function tuple-return hygiene violations ({}):\n  {}",
        violations.len(),
        violations.join("\n  ")
    );
}

#[test]
fn scanner_handles_review_edge_cases_accurately() {
    // 1. Opaque `impl Iterator<Item = (...)>` vs `Fn(...) -> bool`
    assert!(!return_type_has_tuple_soup(
        "Result<(InstId, ValueId), Error>"
    ));
    assert!(!return_type_has_tuple_soup(
        "Box<dyn Fn(u32, bool, u32) -> bool>"
    ));
    assert!(!return_type_has_tuple_soup(
        "impl FnMut(u32, bool, u32) -> bool"
    ));
    assert!(return_type_has_tuple_soup("Option<(Sym, bool)>"));
    assert!(return_type_has_tuple_soup(
        "impl Iterator<Item = (u32, u32, u32)> + '_"
    ));
    assert!(return_type_has_tuple_soup(
        "impl Iterator<Item = (Sym, bool)>"
    ));
    assert!(return_type_has_tuple_soup(
        "Result<Vec<(String, PathBuf, usize)>, Error>"
    ));

    // 2. Grouped & crate-prefixed use-tree expansion and exact leaf counting
    let expanded = expand_use_tree_iterative("a::{b::{c, d,}, e}");
    assert_eq!(expanded, vec!["a::b::c", "a::b::d", "a::e"]);

    let leak_root = r#"
        #![forbid(unsafe_code)]
        #![deny(missing_docs)]
        #![cfg_attr(not(test), deny(clippy::unwrap_used))]
        pub use crate::model_ohos::NameCache;
        pub use crate::r#model_ohos::NameCacheError as RawAlias;
        pub use {model_rn::RnPreset, input::InputModule};
        pub use erek_model_ohos as model_ohos;
    "#;
    let surf = parse_crate_root_surface(leak_root);
    assert!(surf.has_forbid_unsafe && surf.has_deny_missing_docs && surf.has_deny_unwrap);
    assert_eq!(
        surf.model_reexports,
        vec![
            "model_ohos::NameCache",
            "model_ohos::NameCacheError",
            "model_rn::RnPreset",
        ]
    );
    assert_eq!(surf.root_export_count, 5);

    // 3. Reject nested `#![forbid(unsafe_code)]` and `cfg_attr(test, ...)`
    let spoofed_lints = r#"
        #![cfg_attr(test, deny(clippy::unwrap_used))]
        mod inner {
            #![forbid(unsafe_code)]
            #![deny(missing_docs)]
        }
    "#;
    let spoof_surf = parse_crate_root_surface(spoofed_lints);
    assert!(!spoof_surf.has_forbid_unsafe);
    assert!(!spoof_surf.has_deny_missing_docs);
    assert!(!spoof_surf.has_deny_unwrap);

    // 4. Escaped byte/char quotes, multibyte chars, `#[cfg(test)] pub fn`,
    //    `pub unsafe extern "C" fn`, and two `impl` blocks with identical fn names
    let sample = r#"
        //! Doc mentioning `pub use fake::*;` and `pub fn ghost() -> (u8, u8, u8)`
        const B1: u8 = b'\'';
        const C1: char = '\'';
        const C2: char = '🦀';
        const α: u8 = 0;
        const S: &str = "pub fn in_str() -> (u8, bool)";

        struct WithCfgField {
            #[cfg(test)]
            x: u8,
        }
        pub fn after_field_cfg() -> (u8, bool) { (α, false) }

        struct WithTrailingCfgField {
            #[cfg(test)]
            only_in_test: u8
        }
        pub fn after_uncomma_field_cfg() -> (u8, u8, u8) { (1, 2, 3) }

        struct Alpha;
        struct Beta;

        impl Alpha {
            pub fn into_parts<'a>(&'a self) -> (u32, u32, u32) { (1, 2, 3) }
        }

        impl Beta {
            pub fn into_parts(self) -> (u8, bool) { (0, false) }
        }

        pub unsafe extern "C" fn ffi_triple() -> (u32, u32, u32) { (0, 0, 0) }

        #[cfg(test)]
        pub fn test_only_fn_helper() -> (u8, u8, u8) { (1, 2, 3) }

        #[cfg(test)]
        mod tests {
            pub fn test_mod_helper() -> (u8, bool) { (1, true) }
        }
    "#;
    let hits = scan_pub_fn_tuple_returns(sample);
    let keys: Vec<&str> = hits.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        keys,
        vec![
            "after_field_cfg",
            "after_uncomma_field_cfg",
            "Alpha::into_parts",
            "Beta::into_parts",
            "ffi_triple",
        ]
    );
}

#[test]
fn docs_rs_first_architecture_bans_standalone_design_tree_and_legacy_ledgers() {
    let root = workspace_root();
    let design_dir_name = concat!("des", "ign");

    assert!(
        !root.join(design_dir_name).exists(),
        "`{design_dir_name}/` standalone Markdown tree is retired (`#148` docs.rs-first architecture); \
         subsystem specifications, invariants, and ADRs belong inside crate `//!` / `///` rustdoc \
         and `AGENTS.md`."
    );
    for spec in CRATE_SPECS {
        let nested = root.join(spec.name).join(design_dir_name);
        assert!(
            !nested.exists(),
            "nested `{}/{design_dir_name}/` standalone design tree is banned (`#148`)",
            spec.name
        );
    }

    assert!(
        LEGACY_MISSING_DOCS_ALLOWLIST.is_empty(),
        "LEGACY_MISSING_DOCS_ALLOWLIST must remain permanently empty after #148"
    );
    assert!(
        LEGACY_ROOT_GLOB_ALLOWLIST.is_empty(),
        "LEGACY_ROOT_GLOB_ALLOWLIST must remain permanently empty after #148"
    );
    assert!(
        LEGACY_NEUTRAL_ROOT_MODEL_REEXPORTS.is_empty(),
        "LEGACY_NEUTRAL_ROOT_MODEL_REEXPORTS must remain permanently empty after #148"
    );
    assert!(
        LEGACY_TUPLE_RETURN_LEDGER.is_empty(),
        "LEGACY_TUPLE_RETURN_LEDGER must remain permanently empty after #148"
    );

    // Collect tracked source/doc/config/script files via `git ls-files -z` when running inside
    // a Git checkout (ignoring untracked `.claude/`, `.pytest_cache/`, or local scratch files),
    // with a symlink-safe, dotfile-skipping iterative fallback for packaged archive trees.
    let candidate_files: Vec<PathBuf> = if root.join(".git").exists()
        && let Ok(out) = Command::new("git")
            .args(["ls-files", "-z"])
            .current_dir(&root)
            .output()
        && out.status.success()
    {
        let mut tracked = Vec::new();
        for raw in out.stdout.split(|&b| b == 0) {
            if raw.is_empty() {
                continue;
            }
            if let Ok(rel_str) = std::str::from_utf8(raw) {
                let p = root.join(rel_str);
                if p.is_file() {
                    tracked.push(p);
                }
            }
        }
        tracked.sort();
        tracked
    } else {
        let mut found = Vec::new();
        let mut stack = vec![root.clone()];
        let mut visited = BTreeSet::new();
        while let Some(dir) = stack.pop() {
            if let Ok(canon) = fs::canonicalize(&dir)
                && !visited.insert(canon)
            {
                continue;
            }
            let entries = fs::read_dir(&dir).unwrap_or_else(|e| {
                panic!("failed reading directory {}: {e}", dir.display());
            });
            let mut children = Vec::new();
            for entry_res in entries {
                let entry = entry_res.unwrap_or_else(|e| {
                    panic!("failed reading entry in {}: {e}", dir.display());
                });
                children.push(entry.path());
            }
            children.sort();
            for path in children {
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if (name.starts_with('.') && name != ".github")
                    || matches!(
                        name,
                        "target" | "exports" | "vendor" | "node_modules" | "__pycache__"
                    )
                {
                    continue;
                }
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                let ft = meta.file_type();
                if ft.is_symlink() {
                    continue;
                }
                if ft.is_dir() {
                    stack.push(path);
                } else if ft.is_file() {
                    found.push(path);
                }
            }
        }
        found.sort();
        found
    };

    let mut allowed_markdown_paths: BTreeSet<String> = [
        "AGENTS.md",
        "README.md",
        "bindings/erek-py/README.md",
        "oracles/abc-cpp/abc-cpp-oracle/README.md",
        "oracles/abc-cpp/erek-abc-file-sys/README.md",
        "oracles/abc-cpp/erek-abc-isa-sys/README.md",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    for spec in CRATE_SPECS {
        allowed_markdown_paths.insert(format!("{}/README.md", spec.name));
    }

    let retired_design_prefix = concat!("des", "ign/");
    let mut markdown_violations = Vec::new();
    let mut violations = Vec::new();

    for path in candidate_files {
        let rel = path.strip_prefix(&root).unwrap_or(&path);
        if rel.starts_with("vendor") {
            continue;
        }
        if rel
            .parent()
            .is_some_and(|p| p.components().any(|c| c.as_os_str() == design_dir_name))
        {
            markdown_violations.push(format!(
                "{}: nested `{design_dir_name}/` directory is banned (`#148`)",
                rel.display()
            ));
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        let ext_lower = ext.to_ascii_lowercase();
        let rel_slash = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        if matches!(ext_lower.as_str(), "md" | "markdown" | "mdx")
            && !allowed_markdown_paths.contains(&rel_slash)
        {
            markdown_violations.push(format!(
                "{rel_slash} (only root `README.md`, `AGENTS.md`, and crate `README.md`s are permitted)"
            ));
        }
        if !matches!(
            ext_lower.as_str(),
            "md" | "markdown" | "mdx" | "rs" | "py" | "sh" | "yml" | "yaml" | "toml" | "json"
        ) {
            continue;
        }
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        for (line_idx, line) in text.lines().enumerate() {
            if line_references_retired_design_doc(line) {
                violations.push(format!(
                    "{}:{}: {}",
                    rel.display(),
                    line_idx + 1,
                    line.trim()
                ));
            }
        }
    }

    assert!(
        markdown_violations.is_empty(),
        "tracked Markdown files outside the `#148` docs.rs-first allowlist found:\n{}",
        markdown_violations.join("\n")
    );
    assert!(
        violations.is_empty(),
        "tracked repository files must not reference retired `{retired_design_prefix}` or legacy design docs:\n{}",
        violations.join("\n")
    );
}

fn line_references_retired_design_doc(line: &str) -> bool {
    let retired_design_prefix = concat!("des", "ign/");
    let retired_cli_plan = concat!("cli-", "plan.md");
    let retired_analysis_strategy = concat!("analysis-", "strategy.md");
    if line.contains(retired_cli_plan) || line.contains(retired_analysis_strategy) {
        return true;
    }
    let mut search_from = 0usize;
    while let Some(rel_idx) = line[search_from..].find(retired_design_prefix) {
        let hit = search_from + rel_idx;
        let prev_char = line[..hit].chars().next_back();
        let word_joined =
            prev_char.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
        let token_start = line[..hit]
            .char_indices()
            .rfind(|&(_, c)| c.is_whitespace() || matches!(c, '(' | '[' | '"' | '\'' | '`'))
            .map_or(0, |(idx, c)| idx + c.len_utf8());
        let token_prefix = &line[token_start..hit];
        let is_external_url =
            token_prefix.starts_with("http://") || token_prefix.starts_with("https://");
        if !word_joined && !is_external_url {
            return true;
        }
        search_from = hit + retired_design_prefix.len();
    }
    false
}

#[test]
fn retired_design_scanner_handles_multibyte_unicode_whitespace_safely() {
    let retired_path = concat!("des", "ign/overview.md");
    let ext_url = concat!("https://example.com/", "des", "ign/overview.md");
    // Multibyte UTF-8 whitespace: U+00A0 (2 bytes), U+2003 (3 bytes), U+3000 (3 bytes).
    assert!(line_references_retired_design_doc(&format!(
        "请参见\u{3000}{retired_path}"
    )));
    assert!(line_references_retired_design_doc(&format!(
        "see\u{00A0}({retired_path})"
    )));
    assert!(!line_references_retired_design_doc(&format!(
        "external:\u{3000}{ext_url}\u{2003}ok"
    )));
    assert!(!line_references_retired_design_doc(&format!(
        "co-{retired_path}"
    )));
}

#[test]
fn syn_structural_ledger_enforces_type_depth_boundary_tuples_and_transitive_pub_surface() {
    structural_audit::assert_structural_baseline_conformance();
}

#[test]
fn syn_type_depth_and_cfg_test_evaluator_handles_aliases_and_edge_cases() {
    // 1. Standalone `D(T)` formula & tuple checks (`#174` Pillar 4).
    let d0 = structural_audit::eval_standalone_type_str("FuncBuilder<'a>");
    assert_eq!(d0.depth, 0);
    assert!(d0.banned_tuple_reason.is_none());

    let d0_ref = structural_audit::eval_standalone_type_str("&'a mut (Module)");
    assert_eq!(d0_ref.depth, 0);

    let d1_cow = structural_audit::eval_standalone_type_str("Cow<'a, str>");
    assert_eq!(d1_cow.depth, 1);

    let d2_into = structural_audit::eval_standalone_type_str("impl Into<Vec<ValueId>>");
    assert_eq!(d2_into.depth, 2);
    assert!(d2_into.banned_tuple_reason.is_none());

    let d2_fn = structural_audit::eval_standalone_type_str("Box<dyn Fn(u32, bool, u32) -> bool>");
    assert_eq!(d2_fn.depth, 2);
    assert!(
        d2_fn.banned_tuple_reason.is_none(),
        "Fn(...) argument lists are not tuples"
    );

    let d5_variadic = structural_audit::eval_standalone_type_str(
        "DetHashMap<FuncId, Box<[(InstId, Option<u16>)]>>",
    );
    assert_eq!(d5_variadic.depth, 5);
    assert!(d5_variadic.banned_tuple_reason.is_none());

    let d2_bool_tup = structural_audit::eval_standalone_type_str("Option<(Sym, bool)>");
    assert_eq!(d2_bool_tup.depth, 2);
    assert!(d2_bool_tup.banned_tuple_reason.is_some());

    let d2_tri_tup = structural_audit::eval_standalone_type_str("Vec<(u32, u32, u32)>");
    assert_eq!(d2_tri_tup.depth, 2);
    assert!(d2_tri_tup.banned_tuple_reason.is_some());

    // 2. `#[cfg(test)]` vs `#[cfg(not(test))]` vs `#[cfg(all(test, unix))]`.
    let fn_test: syn::ItemFn = syn::parse_str("#[cfg(test)] fn t() {}").expect("parse");
    let fn_all_test: syn::ItemFn =
        syn::parse_str("#[cfg(all(unix, test))] fn t() {}").expect("parse");
    let fn_not_test: syn::ItemFn = syn::parse_str("#[cfg(not(test))] fn t() {}").expect("parse");
    assert!(structural_audit::has_cfg_test_attr(&fn_test.attrs));
    assert!(structural_audit::has_cfg_test_attr(&fn_all_test.attrs));
    assert!(!structural_audit::has_cfg_test_attr(&fn_not_test.attrs));

    // 3. Verify workspace audit populates all 14 crates, counts declarative-macro IDs/ops,
    //    and excludes external `#[cfg(test)] mod <file>;` trees from production baselines.
    let audit = structural_audit::workspace_audit();
    assert_eq!(audit.crates.len(), CRATE_SPECS.len());
    let ir_rep = audit.crates.get("erek-ir").expect("erek-ir report");
    assert!(
        ir_rep
            .pub_items
            .iter()
            .any(|r| r.public_path == "id::InstId" || r.public_path == "InstId"),
        "declarative-macro `define_id!(InstId)` must be counted in erek-ir transitive pub inventory"
    );
    let hbc_rep = audit.crates.get("erek-hbc").expect("erek-hbc report");
    assert!(
        hbc_rep
            .pub_items
            .iter()
            .any(|r| r.public_path.ends_with("HbcOp")),
        "declarative-macro `define_hbc_op!` (`HbcOp`) must be counted in erek-hbc transitive pub inventory"
    );
    let analysis_rep = audit
        .crates
        .get("erek-analysis")
        .expect("erek-analysis report");
    assert!(
        analysis_rep.pub_counts.pub_types >= 50 && analysis_rep.pub_counts.pub_fns >= 200,
        "transitive pub inventory on erek-analysis must uncover submodule pub types/fns beyond its 6 root exports, got {:?}",
        analysis_rep.pub_counts
    );
    assert!(
        !analysis_rep
            .pub_items
            .iter()
            .any(|r| r.public_path.ends_with("mark_const_pool_funcs")),
        "`pub(crate)` items inside `pub use dataflow::heap;` must never leak into transitive pub inventory"
    );
    assert!(
        !audit
            .observed_baseline
            .bounded_range_loops
            .keys()
            .any(|k| k.contains("sparse_tests.rs") || k.contains("param_flow_tests.rs")),
        "external `#[cfg(test)] mod` files must be excluded from production structural baselines"
    );

    // 4. Synthetic multi-module regression suite covering all Round-1 edge cases:
    //    - `#[cfg(test)] #[path = "ext_test_only.rs"] mod tests;` exclusion
    //    - self-nested `Deep<Deep<u32>>` (`D = 4`) & defaulted type parameter `DefMap<u32>` (`D = 4`)
    //    - reverse-declared 1-field wrapper chain `Outer(Inner)` before `Inner(Vec<Option<u32>>)` (`D = 4`)
    //    - `type Flag = bool; (u32, Flag)` bool-tuple through alias
    //    - `std::result::Result<(), (u32, u32, bool)>` not hijacked by crate-local `type Result<T>`
    //    - local 2-field `struct State` not hijacked by sibling `mod a`'s `type State`
    //    - generic trait bound `<I: Iterator<Item = (u32, u32, bool)>>` & external `impl Iterator` associated type
    //    - distinct `<X as From<A>>` vs `<X as From<B>>` impl keys
    //    - nested `pub mod` under `pub use imp::api;` + `pub(crate)` exclusion + same-name `Config` in two mods
    //    - `diff_structural_baselines` catching tuple-reason changes and schema mismatches
    let synth = structural_audit::audit_synthetic_temp_crate(&[
        (
            "synth-crate/src/lib.rs",
            r#"
            //! # synth-crate — synthetic multi-module fixture
            //!
            //! Verifies multi-module `syn` structural analysis invariants.
            mod a;
            pub mod b;
            mod imp;
            pub use imp::api;
            use crate::imp::aliased_mod as local_mod;
            pub use local_mod::ViaLocalAlias;

            #[cfg(test)]
            #[path = "ext_test_only.rs"]
            mod ext_tests;

            type Deep<T> = Vec<Option<T>>;
            type DefMap<K, V = Vec<Option<u32>>> = std::collections::HashMap<K, V>;
            type Flag = bool;

            struct Outer(Vec<Inner>);
            struct Inner(Vec<Option<u8>>);

            pub fn nested_self_alias() -> Deep<Deep<u32>> { Vec::new() }
            pub fn defaulted_alias() -> Option<DefMap<u32>> { None }
            pub fn reverse_wrapper_order(x: Option<Outer>) -> usize { let _ = x; 0 }
            pub(crate) fn bool_alias_tuple() -> (u32, Flag) { (0, false) }
            pub(crate) fn bound_tuple<I: Iterator<Item = (u32, u32, bool)>>(it: I) -> usize {
                let _ = it;
                0
            }

            pub struct PubIter;
            impl Iterator for PubIter {
                type Item = (u32, u32, u32);
                fn next(&mut self) -> Option<Self::Item> { None }
            }

            pub struct Conv;
            impl From<u8> for Conv {
                fn from(_: u8) -> Self { Self }
            }
            impl From<u16> for Conv {
                fn from(_: u16) -> Self { Self }
            }
            "#,
        ),
        (
            "synth-crate/src/a.rs",
            r#"
            pub(crate) type Result<T> = std::result::Result<T, u32>;
            pub(crate) type State = std::collections::HashMap<u32, Vec<Option<u32>>>;
            pub struct Config;
            impl Config {
                pub fn only_on_private_a_config() {}
            }
            "#,
        ),
        (
            "synth-crate/src/b.rs",
            r#"
            pub struct State {
                pub x: u32,
                pub y: u32,
            }
            pub struct Config;
            impl Config {
                pub fn new_b() -> Self { Self }
            }
            pub fn nominal_not_hijacked() -> Option<Vec<State>> { None }
            pub(crate) fn std_result_not_hijacked() -> std::result::Result<(), (u32, u32, bool)> {
                Ok(())
            }
            "#,
        ),
        (
            "synth-crate/src/imp.rs",
            r#"
            pub mod api {
                pub(crate) fn secret_internal() {}
                pub mod v2 {
                    pub struct NestedExport;
                    pub fn nested_api() {}
                }
            }
            pub mod aliased_mod {
                pub struct ViaLocalAlias;
            }
            "#,
        ),
        (
            "synth-crate/src/ext_test_only.rs",
            r#"
            pub fn test_helper_not_prod() -> (u32, u32, u32, bool) {
                for _ in 0..5 {}
                (1, 2, 3, true)
            }
            "#,
        ),
    ]);

    let srep = synth.crates.get("synth-crate").expect("synth-crate report");
    assert_eq!(
        srep.handwritten_files, 4,
        "ext_test_only.rs must be excluded"
    );
    assert!(
        srep.root_doc_summary.len() >= 2,
        "doc summary must capture paragraph past `# Heading`: {:?}",
        srep.root_doc_summary
    );

    let d_keys: BTreeMap<&str, usize> = synth
        .observed_baseline
        .type_depth_gt_3
        .iter()
        .map(|(k, &d)| (k.as_str(), d))
        .collect();
    assert_eq!(
        d_keys.get("synth-crate/src/lib.rs :: fn nested_self_alias -> return"),
        Some(&4)
    );
    assert_eq!(
        d_keys.get("synth-crate/src/lib.rs :: fn defaulted_alias -> return"),
        Some(&4)
    );
    assert_eq!(
        d_keys.get("synth-crate/src/lib.rs :: fn reverse_wrapper_order(param #0 x)"),
        Some(&4)
    );
    assert!(
        !d_keys.contains_key("synth-crate/src/b.rs :: fn b::nominal_not_hijacked -> return"),
        "local 2-field nominal struct State must not be hijacked by mod a's type alias"
    );

    let t_keys = &synth.observed_baseline.boundary_tuple_violations;
    assert!(t_keys.contains_key("synth-crate/src/lib.rs :: fn bool_alias_tuple -> return"));
    assert!(t_keys.contains_key("synth-crate/src/lib.rs :: fn bound_tuple<I>[bound #0]"));
    assert!(t_keys.contains_key("synth-crate/src/lib.rs :: impl type <PubIter as Iterator>::Item"));
    assert!(
        t_keys.contains_key("synth-crate/src/b.rs :: fn b::std_result_not_hijacked -> return"),
        "std::result::Result must not be hijacked by mod a's 1-arg Result<T>"
    );
    assert!(
        !t_keys.keys().any(|k| k.contains("ext_test_only.rs")),
        "external #[cfg(test)] file tuples must never appear"
    );
    assert!(
        synth.observed_baseline.bounded_range_loops.is_empty(),
        "external #[cfg(test)] file loops must never appear: {:?}",
        synth.observed_baseline.bounded_range_loops
    );

    let pub_paths: BTreeSet<&str> = srep
        .pub_items
        .iter()
        .map(|r| r.public_path.as_str())
        .collect();
    assert!(pub_paths.contains("api::v2::NestedExport"));
    assert!(pub_paths.contains("api::v2::nested_api"));
    assert!(pub_paths.contains("ViaLocalAlias"));
    assert!(pub_paths.contains("b::Config::new_b"));
    assert!(
        !pub_paths.contains("api::secret_internal"),
        "pub(crate) item must not leak via pub use imp::api"
    );
    assert!(
        !pub_paths
            .iter()
            .any(|p| p.ends_with("only_on_private_a_config")),
        "private mod a::Config::only_on_private_a_config must not collide onto pub b::Config"
    );

    // Verify `diff_structural_baselines` rejects tuple-reason drift and schema drift.
    let mut mutated = synth.observed_baseline.clone();
    let first_tup_key = mutated
        .boundary_tuple_violations
        .keys()
        .next()
        .expect("tuple key")
        .clone();
    mutated
        .boundary_tuple_violations
        .insert(first_tup_key, "9-element tuple".to_owned());
    let diffs =
        structural_audit::diff_structural_baselines(&mutated, &synth.observed_baseline, None);
    assert!(
        diffs.iter().any(|d| d.contains("tuple shape changed")),
        "expected tuple shape change violation, got {diffs:?}"
    );
}

#[test]
#[ignore = "on-demand review packet JSON emitter invoked by scripts/review-packet.py"]
fn emit_review_packet_json() {
    structural_audit::emit_review_packet_json_from_env();
}
