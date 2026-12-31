//! Mechanical Workspace Dependency-Ring Conformance Gate (`#107`, `ADR-25.3`).
//!
//! Enforces the `AGENTS.md` §2 and `ADR-25` crate dependency ring across every
//! member of the root Cargo workspace via `cargo metadata`:
//! 1. Every workspace member's `normal` and `build` internal workspace
//!    dependencies must be a subset of its layer allowlist (any unknown new
//!    workspace crate fails closed until added explicitly here).
//! 2. Zero-dependency leaf crates (`erek-ir`, `erek-abc`, `erek-hbc`,
//!    `erek-pkg`) carry zero internal workspace dependencies across `normal`,
//!    `build`, AND `dev` edges (`erek-opt` enforces its strict `normal` +
//!    `build` allowlist `&["erek-ir"]` while permitting container / pipeline
//!    `[dev-dependencies]`).
//! 3. Zero `erek-abc*` <-> `erek-hbc*` cross-pillar dependencies.
//! 4. Zero upward edges from core/model crates into `erek` or `erek-cli`, and
//!    `erek-cli` depends solely on `erek` across `normal`, `dev`, and `build`.
//! 5. Only `erek-cli` may depend on `mimalloc` (`ADR-12`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn cargo_bin() -> String {
    std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned())
}

fn allowed_runtime_workspace_deps(pkg: &str) -> Option<&'static [&'static str]> {
    Some(match pkg {
        // Layer 1: Container & ISA Base (Zero-Dep Leaves)
        "erek-abc" | "erek-hbc" | "erek-pkg" => &[],

        // Layer 2: Semantic SSA IR (Zero-Dep Leaf)
        "erek-ir" => &[],

        // Layer 3: IR Passes & Analysis
        "erek-opt" => &["erek-ir"],
        "erek-analysis" => &["erek-ir"],
        "erek-taint" => &["erek-ir", "erek-analysis"],
        "erek-decompile" => &["erek-ir"],

        // Layer 4: Bidirectional Format <-> IR Bridges
        "erek-abc-ir" => &["erek-abc", "erek-ir"],
        "erek-hbc-ir" => &["erek-hbc", "erek-ir"],

        // Layer 4b: Platform Model Packs (zero cross-model coupling; ADR-27)
        "erek-model-ohos" => &["erek-ir", "erek-analysis", "erek-taint", "erek-decompile"],
        "erek-model-rn" => &["erek-ir", "erek-analysis", "erek-taint", "erek-decompile"],

        // Layer 5: Unified Zero-Feature Rust SDK Facade, Thin CLI & Root Harness (ADR-27, #125)
        "erek" => &[
            "erek-pkg",
            "erek-abc",
            "erek-hbc",
            "erek-ir",
            "erek-abc-ir",
            "erek-hbc-ir",
            "erek-opt",
            "erek-decompile",
            "erek-analysis",
            "erek-taint",
            "erek-model-ohos",
            "erek-model-rn",
        ],
        "erek-cli" => &["erek"],
        "erek-workspace" => &[],

        _ => return None,
    })
}

#[test]
fn workspace_crates_obey_layered_dependency_ring_and_allocator_policy() {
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
    let packages = meta["packages"]
        .as_array()
        .expect("metadata.packages array");

    let mut workspace_names = BTreeSet::new();
    for pkg in packages {
        let name = pkg["name"].as_str().expect("package name");
        workspace_names.insert(name.to_owned());
    }

    let mut violations: Vec<String> = Vec::new();
    let mut seen_pkgs: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();

    for pkg in packages {
        let name = pkg["name"].as_str().expect("package name");
        let deps = pkg["dependencies"]
            .as_array()
            .expect("package.dependencies array");

        let allowed_opt = allowed_runtime_workspace_deps(name);
        if allowed_opt.is_none() {
            violations.push(format!(
                "[{name}] unlisted workspace crate; register its dependency ring in tests/dependency_ring_gate.rs"
            ));
        }

        let mut internal_edges: Vec<(String, String)> = Vec::new();
        for dep in deps {
            let dep_name = dep["name"].as_str().expect("dep name");
            let kind = dep["kind"].as_str().unwrap_or("normal");

            // ADR-12: Only `erek-cli` may depend on `mimalloc`.
            if (dep_name == "mimalloc" || dep_name == "libmimalloc-sys") && name != "erek-cli" {
                violations.push(format!(
                    "[{name}] forbidden allocator dependency `{dep_name}` ({kind}); only `erek-cli` may set #[global_allocator]"
                ));
            }

            // ADR-27 & #166 Part A: Layer-0/2 foundational leaves remain `rayon`-free across
            // all dependency kinds, and serial analysis/opt/taint/model packs remain
            // `rayon`-free on runtime/build dependencies.
            if matches!(name, "erek-ir" | "erek-abc" | "erek-hbc" | "erek-pkg")
                && (dep_name == "rayon" || dep_name == "rayon-core")
            {
                violations.push(format!(
                    "[{name}] zero-dependency leaf crate must not depend on `{dep_name}` ({kind})"
                ));
            }
            if kind != "dev"
                && matches!(
                    name,
                    "erek-opt"
                        | "erek-analysis"
                        | "erek-taint"
                        | "erek-model-ohos"
                        | "erek-model-rn"
                )
                && (dep_name == "rayon" || dep_name == "rayon-core")
            {
                violations.push(format!(
                    "[{name}] serial IR pass / analysis / model crate must not depend on `{dep_name}` ({kind})"
                ));
            }

            if !workspace_names.contains(dep_name) {
                continue;
            }
            internal_edges.push((dep_name.to_owned(), kind.to_owned()));

            // Zero `erek-abc*` <-> `erek-hbc*` cross-pillar edges across ALL dependency kinds.
            let is_abc = name == "erek-abc" || name.starts_with("erek-abc-");
            let is_hbc = name == "erek-hbc" || name.starts_with("erek-hbc-");
            let dep_abc = dep_name == "erek-abc" || dep_name.starts_with("erek-abc-");
            let dep_hbc = dep_name == "erek-hbc" || dep_name.starts_with("erek-hbc-");
            if (is_abc && dep_hbc) || (is_hbc && dep_abc) {
                violations.push(format!(
                    "[{name}] forbidden cross-pillar dependency on `{dep_name}` ({kind})"
                ));
            }

            // Zero upward edges into `erek`, `erek-cli`, or `erek-workspace`.
            if (dep_name == "erek-cli" || dep_name == "erek-workspace") && name != "erek-workspace"
            {
                violations.push(format!(
                    "[{name}] forbidden upward dependency on `{dep_name}` ({kind})"
                ));
            }
            if dep_name == "erek" && !matches!(name, "erek-cli" | "erek-workspace") {
                violations.push(format!(
                    "[{name}] forbidden upward dependency on SDK facade `erek` ({kind})"
                ));
            }

            // ADR-27 (#125): `erek-cli` depends solely on `erek` across ALL edge kinds (`normal`, `dev`, `build`).
            if name == "erek-cli" && dep_name != "erek" {
                violations.push(format!(
                    "[erek-cli] must depend solely on `erek`, found direct workspace dependency `{dep_name}` ({kind})"
                ));
            }

            // Core crates must never depend on `erek-model-*` across any edge kind.
            if matches!(
                name,
                "erek-ir" | "erek-opt" | "erek-analysis" | "erek-taint" | "erek-decompile"
            ) && dep_name.starts_with("erek-model-")
            {
                violations.push(format!(
                    "[{name}] core crate must not depend on model pack `{dep_name}` ({kind})"
                ));
            }

            // ADR-27: Model packs (`erek-model-*`) must stay strictly orthogonal —
            // zero `erek-model-a` -> `erek-model-b` cross-model edges across ANY kind.
            if name.starts_with("erek-model-")
                && dep_name.starts_with("erek-model-")
                && name != dep_name
            {
                violations.push(format!(
                    "[{name}] model pack must not depend on sibling model pack `{dep_name}` ({kind})"
                ));
            }

            // Strict dev-dependency purity for foundational leaf crates (`erek-ir`, `erek-abc`, `erek-hbc`, `erek-pkg`).
            if matches!(name, "erek-ir" | "erek-abc" | "erek-hbc" | "erek-pkg") {
                violations.push(format!(
                    "[{name}] zero-dependency leaf crate must not depend on workspace crate `{dep_name}` ({kind})"
                ));
            }

            if kind == "dev" {
                continue;
            }

            // Normal + Build ring check.
            if let Some(allowed) = allowed_opt
                && !allowed.contains(&dep_name)
            {
                violations.push(format!(
                    "[{name}] forbidden {kind} dependency `{dep_name}` (allowed: {allowed:?})"
                ));
            }
        }
        seen_pkgs.insert(name.to_owned(), internal_edges);
    }

    assert!(
        seen_pkgs.contains_key("erek-ir") && seen_pkgs.contains_key("erek-cli"),
        "expected core workspace members in cargo metadata, got: {:?}",
        seen_pkgs.keys().collect::<Vec<_>>()
    );
    assert!(
        violations.is_empty(),
        "Workspace dependency-ring violations ({}):\n  {}",
        violations.len(),
        violations.join("\n  ")
    );
}

fn is_all_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn has_historical_ticket_filename(stem: &str) -> bool {
    if stem.contains("blind_review") {
        return true;
    }
    let tokens: Vec<&str> = stem.split('_').filter(|t| !t.is_empty()).collect();
    for (idx, &tok) in tokens.iter().enumerate() {
        // Standalone chronological / ticket tokens (`issue`, `round`, `wave`),
        // or `<prefix>_<digits>` (`phase_05`, `pass_3`, `stage_3`), without
        // false-positiving on domain words like `module_record_phase_field`
        // or `two_phase_tests` or `known_issues`.
        if matches!(tok, "issue" | "round" | "wave") {
            return true;
        }
        if matches!(tok, "pass" | "phase" | "stage" | "r" | "w" | "n")
            && tokens
                .get(idx + 1)
                .copied()
                .is_some_and(is_all_ascii_digits)
        {
            return true;
        }
        // Prefix + numeric suffix tokens (`issue94`, `round5`, `wave42`, `pass3`,
        // `phase05`, `stage3`, `r3`, `w8`, `n55`, `n71`, `n100`, `v02`).
        for prefix in [
            "issue", "round", "wave", "pass", "phase", "stage", "r", "w", "n", "v0",
        ] {
            if let Some(rest) = tok.strip_prefix(prefix)
                && is_all_ascii_digits(rest)
            {
                return true;
            }
        }
    }
    false
}

/// Mechanical Workspace Test Hygiene Gate (`#122`):
/// 1. Every member crate (`erek`, `erek-*`) has **at most one** integration test
///    target (`tests/integration/main.rs`) — zero extra top-level `tests/*.rs` binaries.
/// 2. Member crates contain **zero** `#[ignore` attributes — all disk-corpus and
///    external-CLI oracle suites live exclusively in `erek-workspace` (`tests/**`)
///    or `oracles/abc-cpp/**`.
/// 3. Zero chronological / ticket / wave / round `.rs` filenames across member
///    crates and root `tests/`.
#[test]
fn workspace_crates_obey_test_hygiene_and_domain_naming_policy() {
    let root = workspace_root();
    let out = Command::new(cargo_bin())
        .current_dir(&root)
        .args(["metadata", "--no-deps", "--locked", "--format-version", "1"])
        .output()
        .expect("run cargo metadata --no-deps --locked");
    assert!(out.status.success(), "cargo metadata failed");
    let meta: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("parse cargo metadata JSON");
    let packages = meta["packages"].as_array().expect("packages array");

    let mut violations: Vec<String> = Vec::new();

    for pkg in packages {
        let name = pkg["name"].as_str().expect("package name");
        let manifest_path = Path::new(pkg["manifest_path"].as_str().expect("manifest_path"));
        let crate_dir = manifest_path.parent().expect("crate dir");

        if name != "erek-workspace" {
            // 1. At most 1 `test` target (`integration`) in `cargo metadata`.
            let test_targets: Vec<&str> = pkg["targets"]
                .as_array()
                .expect("targets array")
                .iter()
                .filter(|t| {
                    t["kind"]
                        .as_array()
                        .is_some_and(|kinds| kinds.iter().any(|k| k.as_str() == Some("test")))
                })
                .map(|t| t["name"].as_str().unwrap_or("?"))
                .collect();
            if test_targets.len() > 1
                || (test_targets.len() == 1 && test_targets[0] != "integration")
            {
                violations.push(format!(
                    "[{name}] member crate must have at most 1 integration test binary named `integration` (`tests/integration/main.rs`), found: {test_targets:?}"
                ));
            }
        }

        // Iterative walk of `src/` and `tests/` for this package.
        let mut workstack: Vec<PathBuf> = Vec::new();
        if name == "erek-workspace" {
            workstack.push(crate_dir.join("tests"));
        } else {
            for sub in ["src", "tests"] {
                let p = crate_dir.join(sub);
                if p.is_dir() {
                    workstack.push(p);
                }
            }
        }

        while let Some(dir) = workstack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
            entries.sort();
            for path in entries {
                if path.is_dir() {
                    if let Some(dir_name) = path.file_name().and_then(|s| s.to_str())
                        && has_historical_ticket_filename(dir_name)
                    {
                        violations.push(format!(
                            "[{name}] historical/ticket directory name forbidden: {}",
                            path.strip_prefix(&root).unwrap_or(&path).display()
                        ));
                    }
                    workstack.push(path);
                    continue;
                }
                if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                    continue;
                }
                let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                if has_historical_ticket_filename(stem) {
                    violations.push(format!(
                        "[{name}] historical/ticket test/module filename forbidden: {}",
                        path.strip_prefix(&root).unwrap_or(&path).display()
                    ));
                }

                // 2. Zero `#[ignore` inside member crates (`erek`, `erek-*`).
                if name != "erek-workspace" {
                    let content = std::fs::read_to_string(&path).expect("read .rs file");
                    for (lineno, line) in content.lines().enumerate() {
                        let code = line.split("//").next().unwrap_or("");
                        let has_ignore = code.contains("#[ignore")
                            || (code.contains("cfg_attr(") && code.contains("ignore"));
                        if has_ignore {
                            violations.push(format!(
                                "[{name}] forbidden `#[ignore]` in member crate at {}:{} (move corpus/CLI suites to root `tests/`)",
                                path.strip_prefix(&root).unwrap_or(&path).display(),
                                lineno + 1
                            ));
                        }
                    }
                }
            }
        }
    }

    assert!(
        violations.is_empty(),
        "Workspace test-hygiene violations ({}):\n  {}",
        violations.len(),
        violations.join("\n  ")
    );
}

/// Two-way self-cleaning allowlist of every `impl ... DetKey for <Type>` outside
/// `erek-ir/src/collections/hash.rs` (`#166`, Systemic Pillar `S3`).
///
/// Every entry must be an internal dense arena ID, bit-packed solver token, or
/// fixed-arity structural key over internal IDs — **never** carrying external
/// strings (`String`, `&str`, `Box<str>`, `Arc<str>`), arbitrary byte buffers,
/// `erek_ir::Const`, or untrusted wire 64/128-bit literals.
const APPROVED_CROSS_MODULE_DET_KEY_IMPLS: &[(&str, &str)] = &[
    // `erek-ir` internal static-type DAG memo keys
    ("erek-ir/src/ty/static_index.rs", "MemoNode"),
    ("erek-ir/src/ty/static_index.rs", "RightUnionId"),
    // `erek-analysis` internal dense / structural solver keys
    (
        "erek-analysis/src/callgraph/class_hierarchy.rs",
        "ClassSymKey",
    ),
    (
        "erek-analysis/src/callgraph/closed_dispatch/param_flow.rs",
        "EmitSourceKey",
    ),
    (
        "erek-analysis/src/callgraph/closed_dispatch/param_flow.rs",
        "PackedAtKey",
    ),
    (
        "erek-analysis/src/callgraph/closed_dispatch/param_flow.rs",
        "StorePostingKey",
    ),
    (
        "erek-analysis/src/callgraph/closed_dispatch/param_flow.rs",
        "SubsiteBatchSig",
    ),
    ("erek-analysis/src/dataflow/const_strings.rs", "AccessorKey"),
    ("erek-analysis/src/dataflow/ifds/summaries.rs", "CallSiteId"),
    ("erek-analysis/src/dataflow/ifds/summaries.rs", "ExitKey"),
    ("erek-analysis/src/dataflow/lex_env.rs", "ChainId"),
    ("erek-analysis/src/dataflow/lex_env.rs", "StaticEnvKey"),
    ("erek-analysis/src/dataflow/pta/mod.rs", "LexKindKey"),
    ("erek-analysis/src/dataflow/pta/mod.rs", "Obj"),
    ("erek-analysis/src/dataflow/pta/mod.rs", "ObjLoc"),
    ("erek-analysis/src/dataflow/pta/mod.rs", "PackedCtx"),
    ("erek-analysis/src/dataflow/pta/mod.rs", "Ptr"),
    ("erek-analysis/src/dataflow/pta/mod.rs", "Slot"),
    ("erek-analysis/src/module_link.rs", "ModuleSlotRef"),
    // `erek-taint` internal channel / cone / corridor keys
    ("erek-taint/src/problem/channel.rs", "ProjKey"),
    ("erek-taint/src/problem/channel.rs", "ProjRootSetKey"),
    ("erek-taint/src/problem/channel_index.rs", "AllowedRootsKey"),
    (
        "erek-taint/src/problem/channel_subsumption.rs",
        "ChannelBaseKey",
    ),
    (
        "erek-taint/src/problem/channel_subsumption.rs",
        "StickyDeliveryKey",
    ),
    ("erek-taint/src/problem/cones.rs", "ConeLeafKey"),
    ("erek-taint/src/problem/corridor.rs", "HeapConeKey"),
    ("erek-taint/src/problem/corridor.rs", "StateMemoKey"),
];

fn strip_comments_and_string_literals(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    let mut block_depth = 0usize;
    while i < bytes.len() {
        if block_depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
            } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
            continue;
        }
        // Raw string literal `r###"..."###` or `br###"..."###`
        if bytes[i] == b'r' || (bytes[i] == b'b' && i + 1 < bytes.len() && bytes[i + 1] == b'r') {
            let mut j = if bytes[i] == b'b' { i + 2 } else { i + 1 };
            let mut hashes = 0usize;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                j += 1;
                while j < bytes.len() {
                    if bytes[j] == b'\n' {
                        out.push('\n');
                    }
                    if bytes[j] == b'"'
                        && j + hashes < bytes.len()
                        && bytes[j + 1..=j + hashes].iter().all(|&b| b == b'#')
                    {
                        j += hashes + 1;
                        break;
                    }
                    j += 1;
                }
                out.push_str("\"\"");
                i = j;
                continue;
            }
        }
        // Character or byte-character literal (`'"'`, `'\''`, `b'"'`, `'\x7f'`, `'\u{...}'`)
        // distinguished from lifetime labels (`'a`, `'static`).
        if bytes[i] == b'\'' || (bytes[i] == b'b' && i + 1 < bytes.len() && bytes[i + 1] == b'\'') {
            let quote_idx = if bytes[i] == b'b' { i + 1 } else { i };
            if quote_idx + 2 < bytes.len() {
                if bytes[quote_idx + 1] == b'\\' {
                    let mut k = quote_idx + 2;
                    while k < bytes.len() && k <= quote_idx + 12 && bytes[k] != b'\n' {
                        if bytes[k] == b'\'' {
                            out.push_str("' '");
                            i = k + 1;
                            break;
                        }
                        k += 1;
                    }
                    if i > quote_idx {
                        continue;
                    }
                } else if bytes[quote_idx + 2] == b'\'' {
                    out.push_str("' '");
                    i = quote_idx + 3;
                    continue;
                }
            }
        }
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                // Character or byte-character literal (`'"'`, `'\''`, `b'"'`, `'\x7f'`, `'\u{...}'`)
                // distinguished from lifetime labels (`'a`, `'static`).
                if bytes[i] == b'\''
                    || (bytes[i] == b'b' && i + 1 < bytes.len() && bytes[i + 1] == b'\'')
                {
                    let quote_idx = if bytes[i] == b'b' { i + 1 } else { i };
                    if quote_idx + 2 < bytes.len() {
                        if bytes[quote_idx + 1] == b'\\' {
                            let mut k = quote_idx + 2;
                            while k < bytes.len() && k <= quote_idx + 12 && bytes[k] != b'\n' {
                                if bytes[k] == b'\'' {
                                    out.push_str("' '");
                                    i = k + 1;
                                    break;
                                }
                                k += 1;
                            }
                            if i > quote_idx {
                                continue;
                            }
                        } else if bytes[quote_idx + 2] == b'\'' {
                            out.push_str("' '");
                            i = quote_idx + 3;
                            continue;
                        }
                    }
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push_str("\"\"");
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn collect_det_key_impl_targets(clean_src: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut rest = clean_src;
    while let Some(pos) = rest.find("impl") {
        let before_ok = pos == 0
            || !rest.as_bytes()[pos - 1].is_ascii_alphanumeric()
                && rest.as_bytes()[pos - 1] != b'_';
        let after = &rest[pos + 4..];
        let after_ok = after
            .as_bytes()
            .first()
            .is_some_and(|&b| b.is_ascii_whitespace() || b == b'<');
        if before_ok
            && after_ok
            && let Some(brace_rel) = after.find('{')
        {
            let header = &after[..brace_rel];
            if !header.contains(';')
                && let Some(for_pos) = header.find(" for ")
            {
                let trait_part = header[..for_pos].trim();
                let is_det_key_trait = trait_part == "DetKey"
                    || trait_part.ends_with("::DetKey")
                    || trait_part
                        .split_whitespace()
                        .last()
                        .is_some_and(|last| last == "DetKey" || last.ends_with("::DetKey"));
                if is_det_key_trait {
                    let rhs = header[for_pos + 5..].trim();
                    let target = rhs.split("where").next().unwrap_or(rhs).trim();
                    let collapsed = target.split_whitespace().collect::<Vec<_>>().join(" ");
                    found.push(collapsed);
                }
            }
        }
        rest = after;
    }
    found
}

#[test]
fn workspace_det_key_impls_obey_ratcheted_hash_dos_allowlist() {
    let root = workspace_root();
    let out = Command::new(cargo_bin())
        .current_dir(&root)
        .args(["metadata", "--no-deps", "--locked", "--format-version", "1"])
        .output()
        .expect("run cargo metadata --no-deps --locked");
    assert!(out.status.success(), "cargo metadata failed");
    let meta: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("parse cargo metadata JSON");
    let packages = meta["packages"].as_array().expect("packages array");

    let canonical_hash_rs = "erek-ir/src/collections/hash.rs";
    let hash_src = strip_comments_and_string_literals(
        &std::fs::read_to_string(root.join(canonical_hash_rs)).expect("read hash.rs"),
    );

    // Ensure `hash.rs` never adds `DetKey` for external strings, slices, `Const`, or 64/128-bit wire ints.
    for forbidden in [
        "String", "str", "Cow", "Vec", "Box", "Arc", "Rc", "Const", "u64", "i64", "u128", "i128",
    ] {
        // Check `impl_det_key!(...)` list and explicit `impl ... DetKey for ...` headers.
        if let Some(macro_pos) = hash_src.find("impl_det_key!(")
            && let Some(end_pos) = hash_src[macro_pos..].find(");")
        {
            let body = &hash_src[macro_pos..macro_pos + end_pos];
            let has_token = body
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(|tok| tok == forbidden);
            assert!(
                !has_token,
                "`{canonical_hash_rs}` must never implement `DetKey` for Hash-DoS-sensitive `{forbidden}`"
            );
        }
        for target in collect_det_key_impl_targets(&hash_src) {
            let has_token = target
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(|tok| tok == forbidden);
            assert!(
                !has_token && !target.contains('['),
                "`{canonical_hash_rs}` must never implement `DetKey` for `{target}` (forbidden `{forbidden}` or slice/array)"
            );
        }
    }

    let mut discovered: BTreeSet<(String, String)> = BTreeSet::new();
    let mut raw_det_hasher_files: BTreeSet<String> = BTreeSet::new();
    let mut build_hasher_default_sites: Vec<String> = Vec::new();
    let mut raw_det_build_hasher_sites: Vec<String> = Vec::new();
    for pkg in packages {
        let name = pkg["name"].as_str().expect("package name");
        let manifest_path = Path::new(pkg["manifest_path"].as_str().expect("manifest_path"));
        let crate_dir = manifest_path.parent().expect("crate dir");

        let mut workstack: Vec<PathBuf> = Vec::new();
        if name == "erek-workspace" {
            workstack.push(crate_dir.join("tests"));
        } else {
            for sub in ["src", "tests"] {
                let p = crate_dir.join(sub);
                if p.is_dir() {
                    workstack.push(p);
                }
            }
        }

        while let Some(dir) = workstack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
            entries.sort();
            for path in entries {
                if path.is_dir() {
                    workstack.push(path);
                    continue;
                }
                if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                    continue;
                }
                let rel = path
                    .strip_prefix(&root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                let raw = std::fs::read_to_string(&path).expect("read .rs");
                if !raw.contains("DetKey")
                    && !raw.contains("DetIntHasher")
                    && !raw.contains("DetBuildHasher")
                    && !raw.contains("BuildHasherDefault")
                {
                    continue;
                }
                let clean = strip_comments_and_string_literals(&raw);
                let has_ident = |ident: &str| {
                    clean
                        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .any(|tok| tok == ident)
                };
                if has_ident("BuildHasherDefault") {
                    build_hasher_default_sites.push(rel.clone());
                }
                if rel != canonical_hash_rs
                    && rel != "erek-ir/src/collections/mod.rs"
                    && has_ident("DetBuildHasher")
                {
                    raw_det_build_hasher_sites.push(rel.clone());
                }
                if rel != canonical_hash_rs
                    && rel != "erek-ir/src/collections/mod.rs"
                    && has_ident("DetIntHasher")
                {
                    raw_det_hasher_files.insert(rel.clone());
                }
                if rel == canonical_hash_rs {
                    continue;
                }
                for target in collect_det_key_impl_targets(&clean) {
                    discovered.insert((rel.clone(), target));
                }
            }
        }
    }

    assert!(
        build_hasher_default_sites.is_empty(),
        "`BuildHasherDefault` is forbidden in workspace crates (use `DetBuildHasher<K: DetKey>` for internal IDs or `RandomState` `std::collections::HashMap` for unrestricted/external domains): {build_hasher_default_sites:?}"
    );
    assert!(
        raw_det_build_hasher_sites.is_empty(),
        "Direct `DetBuildHasher` references outside `erek-ir/src/collections/` are forbidden (use `DetHashMap<K, V>` / `DetHashSet<K>` aliases so key type `K` and hasher key `<K>` cannot diverge): {raw_det_build_hasher_sites:?}"
    );

    let approved_raw_hasher: BTreeSet<String> = ["erek-analysis/src/callgraph/class_hierarchy.rs"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    assert_eq!(
        raw_det_hasher_files, approved_raw_hasher,
        "Direct `DetIntHasher` usage outside `erek-ir/src/collections/` is restricted two-way to deterministic module-shape digests (`#166`)"
    );

    let approved: BTreeSet<(String, String)> = APPROVED_CROSS_MODULE_DET_KEY_IMPLS
        .iter()
        .map(|&(p, t)| (p.to_owned(), t.to_owned()))
        .collect();

    let unlisted: Vec<_> = discovered.difference(&approved).collect();
    let stale: Vec<_> = approved.difference(&discovered).collect();
    assert!(
        unlisted.is_empty() && stale.is_empty(),
        "Cross-module `impl DetKey` ratchet mismatch (`#166` Hash-DoS gate):\n  unlisted (audit fields for external strings/bytes/64-bit wire literals before allowlisting): {unlisted:?}\n  stale allowlist entries (delete from APPROVED_CROSS_MODULE_DET_KEY_IMPLS): {stale:?}"
    );
}
