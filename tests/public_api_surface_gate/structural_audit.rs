//! Iterative `syn`-based workspace structural analyzer, two-way ratchet ledger,
//! and Five-Pillar Human Review Packet data extractor (`#174`, `#175`).
//!
//! Every AST traversal (`syn::File`, `syn::Item`, `syn::Type`, `syn::Generics`,
//! `syn::UseTree`, `syn::Block`, `syn::Stmt`, `syn::Expr`, `syn::Pat`,
//! `proc_macro2::TokenStream`) executes over explicit heap workstacks
//! (`Vec<Frame>`) in a strictly upward-calling DAG with **zero** direct or
//! mutual function recursion and **zero** `HashMap`/`HashSet` iteration (`N20`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use proc_macro2::{Delimiter, TokenStream, TokenTree};
use quote::ToTokens;
use serde::{Deserialize, Serialize};
use syn::spanned::Spanned;
use syn::{
    Attribute, Block, Expr, Fields, FnArg, GenericArgument, GenericParam, Generics, ImplItem, Item,
    Lit, Meta, Pat, PathArguments, ReturnType, Signature, Stmt, TraitItem, Type, TypeParamBound,
    UseTree, Visibility, WherePredicate,
};

use crate::{CRATE_SPECS, collect_handwritten_src_files, workspace_root};

pub const BASELINE_REL_PATH: &str = "scripts/structural-baseline.json";
const OBSERVED_OUT_REL_PATH: &str = "target/structural-audit/observed-baseline.json";

/// Registered exhaustive opcode/instruction dispatch files (`AGENTS.md` §3.5)
/// separated from general `> 300`-line algorithmic hotspots in Review Packets.
fn is_registered_opcode_table_path(rel_path: &str) -> bool {
    const EXACT_PATHS: &[&str] = &[
        "erek-ir/src/op.rs",
        "erek-ir/src/op/display.rs",
        "erek-ir/src/effects.rs",
        "erek-ir/src/remap.rs",
        "erek-ir/src/verify.rs",
        "erek-abc-ir/src/lift/translate.rs",
        "erek-abc-ir/src/lower/isel.rs",
        "erek-hbc-ir/src/lift/translate.rs",
    ];
    const PREFIXES: &[&str] = &[
        "erek-abc/src/isa/",
        "erek-hbc/src/isa/",
        "erek-abc-ir/src/lift/static_lift/",
        "erek-abc-ir/src/lower/static_lower/",
        "erek-hbc-ir/src/lower/isel/",
    ];
    EXACT_PATHS.contains(&rel_path) || PREFIXES.iter().any(|p| rel_path.starts_with(p))
}

fn is_zero_depth_marker_ident(ident: &str) -> bool {
    matches!(
        ident,
        "PhantomData" | "DetBuildHasher" | "BuildHasherDefault" | "RandomState"
    )
}

fn is_keyed_collection_ident(ident: &str) -> bool {
    matches!(
        ident,
        "HashMap" | "BTreeMap" | "DetHashMap" | "HashSet" | "BTreeSet" | "DetHashSet" | "Worklist"
    )
}

fn is_transparent_field_wrapper_ident(ident: &str) -> bool {
    matches!(
        ident,
        "Option" | "Box" | "Arc" | "Rc" | "RefCell" | "Cell" | "Mutex" | "RwLock" | "OnceLock"
    )
}

fn is_std_or_core_root_ident(ident: &str) -> bool {
    matches!(ident, "std" | "core" | "alloc")
}

// ============================================================================
// Serialized Self-Cleaning Structural Baseline (`scripts/structural-baseline.json`)
// ============================================================================

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransitivePubCounts {
    pub pub_mods: usize,
    pub pub_types: usize,
    pub pub_traits: usize,
    pub pub_fns: usize,
    pub pub_type_aliases: usize,
    pub pub_values: usize,
    pub pub_ext_reexports: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralBaseline {
    pub schema_version: u32,
    /// Per-crate transitive reachable `pub` surface counts (two-way ratcheted).
    pub transitive_pub_counts: BTreeMap<String, TransitivePubCounts>,
    /// Non-local type positions with alias-expanded `D(T) > 3`: `location_key -> depth`.
    pub type_depth_gt_3: BTreeMap<String, usize>,
    /// Module-boundary (`pub`/`pub(crate)`/`pub(super)`) signatures, trait bounds, and
    /// `struct`/`enum`/`union` fields containing `>= 3`-element tuples or `bool`-carrying
    /// tuples: `location_key -> summary`.
    pub boundary_tuple_violations: BTreeMap<String, String>,
    /// Handwritten non-test functions/items containing `for _ in 0..N` range loops:
    /// `location_key -> count`.
    pub bounded_range_loops: BTreeMap<String, usize>,
}

// ============================================================================
// Detailed Per-Crate Audit Report (powers CI gates & `scripts/review-packet.py`)
// ============================================================================

#[derive(Clone, Debug, Serialize)]
pub struct PubSurfaceRow {
    pub kind: &'static str,
    pub public_path: String,
    pub file: String,
    pub line: usize,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct TypeDepthViolation {
    pub key: String,
    pub file: String,
    pub line: usize,
    pub depth: usize,
    pub written_ty: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct TupleViolation {
    pub key: String,
    pub file: String,
    pub line: usize,
    pub tuple_reason: String,
    pub written_ty: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct BoundedLoopSite {
    pub key: String,
    pub file: String,
    pub line: usize,
    pub header: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct LargeStructTrigger {
    pub name: String,
    pub vis: String,
    pub file: String,
    pub line: usize,
    pub field_count: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ManyParamFnTrigger {
    pub name: String,
    pub vis: String,
    pub file: String,
    pub line: usize,
    pub param_count: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct LongFnTrigger {
    pub name: String,
    pub vis: String,
    pub file: String,
    pub start_line: usize,
    pub end_line: usize,
    pub line_count: usize,
    pub is_opcode_table: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct SameKeyCollectionTrigger {
    pub struct_name: String,
    pub vis: String,
    pub file: String,
    pub line: usize,
    pub key_ty: String,
    pub collection_count: usize,
    pub sample_fields: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ErrorOrStatusTypeInfo {
    pub category: &'static str,
    pub kind: &'static str,
    pub name: String,
    pub vis: String,
    pub file: String,
    pub line: usize,
    pub variants_or_fields: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SentinelSite {
    pub file: String,
    pub line: usize,
    pub enclosing_item: String,
    pub token: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct CrateAuditReport {
    pub crate_name: String,
    pub publishable_lib: bool,
    pub neutral_root: bool,
    pub handwritten_files: usize,
    pub handwritten_prod_lines: usize,
    pub root_doc_summary: Vec<String>,
    pub pub_counts: TransitivePubCounts,
    pub pub_items: Vec<PubSurfaceRow>,
    pub type_depth_violations: Vec<TypeDepthViolation>,
    pub tuple_violations: Vec<TupleViolation>,
    pub bounded_loops: Vec<BoundedLoopSite>,
    pub large_structs: Vec<LargeStructTrigger>,
    pub many_param_fns: Vec<ManyParamFnTrigger>,
    pub long_fns: Vec<LongFnTrigger>,
    pub same_key_structs: Vec<SameKeyCollectionTrigger>,
    pub error_and_status_types: Vec<ErrorOrStatusTypeInfo>,
    pub raw_sentinels: Vec<SentinelSite>,
}

pub struct WorkspaceAudit {
    pub crates: BTreeMap<String, CrateAuditReport>,
    pub observed_baseline: StructuralBaseline,
}

static WORKSPACE_AUDIT: OnceLock<WorkspaceAudit> = OnceLock::new();

// ============================================================================
// Iterative `#[cfg(test)]` & Attribute Helpers (Zero Recursion)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum CfgComb {
    Top,
    All,
    Any,
}

fn split_top_level_comma_arms(ts: TokenStream) -> Vec<Vec<TokenTree>> {
    let mut arms = Vec::new();
    let mut cur = Vec::new();
    for tt in ts {
        if let TokenTree::Punct(p) = &tt
            && p.as_char() == ','
        {
            if !cur.is_empty() {
                arms.push(std::mem::take(&mut cur));
            }
            continue;
        }
        cur.push(tt);
    }
    if !cur.is_empty() {
        arms.push(cur);
    }
    arms
}

fn cfg_tokens_require_test(root_ts: TokenStream) -> bool {
    enum Step {
        EvalArm {
            tokens: Vec<TokenTree>,
            parent: usize,
        },
        FinishGroup {
            node_idx: usize,
        },
    }
    struct GroupNode {
        comb: CfgComb,
        parent: Option<usize>,
        arm_results: Vec<bool>,
    }

    let mut nodes = vec![GroupNode {
        comb: CfgComb::Top,
        parent: None,
        arm_results: Vec::new(),
    }];
    let mut stack = Vec::new();
    let root_arms = split_top_level_comma_arms(root_ts);
    stack.push(Step::FinishGroup { node_idx: 0 });
    for arm in root_arms.into_iter().rev() {
        stack.push(Step::EvalArm {
            tokens: arm,
            parent: 0,
        });
    }

    let mut root_result = false;
    while let Some(step) = stack.pop() {
        match step {
            Step::EvalArm { tokens, parent } => {
                if tokens.len() == 1
                    && let TokenTree::Ident(id) = &tokens[0]
                {
                    nodes[parent].arm_results.push(id == "test");
                    continue;
                }
                if tokens.len() == 2
                    && let (TokenTree::Ident(id), TokenTree::Group(g)) = (&tokens[0], &tokens[1])
                    && g.delimiter() == Delimiter::Parenthesis
                {
                    if id == "not" {
                        nodes[parent].arm_results.push(false);
                        continue;
                    }
                    let comb = if id == "all" {
                        Some(CfgComb::All)
                    } else if id == "any" {
                        Some(CfgComb::Any)
                    } else {
                        None
                    };
                    if let Some(c) = comb {
                        let child_idx = nodes.len();
                        nodes.push(GroupNode {
                            comb: c,
                            parent: Some(parent),
                            arm_results: Vec::new(),
                        });
                        let sub_arms = split_top_level_comma_arms(g.stream());
                        stack.push(Step::FinishGroup {
                            node_idx: child_idx,
                        });
                        for arm in sub_arms.into_iter().rev() {
                            stack.push(Step::EvalArm {
                                tokens: arm,
                                parent: child_idx,
                            });
                        }
                        continue;
                    }
                }
                nodes[parent].arm_results.push(false);
            }
            Step::FinishGroup { node_idx } => {
                let val = match nodes[node_idx].comb {
                    CfgComb::Top | CfgComb::All => nodes[node_idx].arm_results.iter().any(|&b| b),
                    CfgComb::Any => {
                        !nodes[node_idx].arm_results.is_empty()
                            && nodes[node_idx].arm_results.iter().all(|&b| b)
                    }
                };
                if let Some(p) = nodes[node_idx].parent {
                    nodes[p].arm_results.push(val);
                } else {
                    root_result = val;
                }
            }
        }
    }
    root_result
}

/// Evaluate whether `attrs` contains a `#[cfg(...)]` or `#![cfg(...)]` predicate
/// that requires `test` (e.g. `#[cfg(test)]` or `#[cfg(all(test, ...))]`, while
/// returning `false` for `#[cfg(not(test))]` and `#![cfg_attr(not(test), ...)]`).
pub fn has_cfg_test_attr(attrs: &[Attribute]) -> bool {
    for attr in attrs {
        if !attr.path().is_ident("cfg") {
            continue;
        }
        let Meta::List(ml) = &attr.meta else {
            continue;
        };
        if cfg_tokens_require_test(ml.tokens.clone()) {
            return true;
        }
    }
    false
}

fn has_macro_export_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| a.path().is_ident("macro_export"))
}

fn extract_path_attr(attrs: &[Attribute]) -> Option<String> {
    for attr in attrs {
        if !attr.path().is_ident("path") {
            continue;
        }
        if let Meta::NameValue(nv) = &attr.meta
            && let Expr::Lit(el) = &nv.value
            && let Lit::Str(ls) = &el.lit
        {
            return Some(ls.value());
        }
    }
    None
}

fn vis_label(vis: &Visibility) -> &'static str {
    match vis {
        Visibility::Public(_) => "pub",
        Visibility::Restricted(r) => {
            if r.path.is_ident("crate") {
                "pub(crate)"
            } else if r.path.is_ident("super") {
                "pub(super)"
            } else if r.path.is_ident("self") {
                "priv"
            } else {
                "pub(in ...)"
            }
        }
        Visibility::Inherited => "priv",
    }
}

fn is_boundary_vis(vis: &Visibility) -> bool {
    match vis {
        Visibility::Public(_) => true,
        Visibility::Restricted(r) => !r.path.is_ident("self"),
        Visibility::Inherited => false,
    }
}

fn strip_raw_ident(s: &str) -> &str {
    s.strip_prefix("r#").unwrap_or(s)
}

fn clean_ident(id: &syn::Ident) -> String {
    strip_raw_ident(&id.to_string()).to_owned()
}

// ============================================================================
// Iterative Token Formatting, Sentinel & Declarative-Macro Scanners
// ============================================================================

fn tokens_to_compact_string(ts: TokenStream) -> String {
    enum TokStep {
        Stream(proc_macro2::token_stream::IntoIter),
        CloseChar(char),
    }
    let mut out = String::new();
    let mut stack = vec![TokStep::Stream(ts.into_iter())];
    let mut prev_was_ident_or_lit = false;
    let mut pending_joint_punct = false;

    while let Some(step) = stack.last_mut() {
        match step {
            TokStep::CloseChar(c) => {
                let ch = *c;
                stack.pop();
                out.push(ch);
                prev_was_ident_or_lit = false;
                pending_joint_punct = false;
            }
            TokStep::Stream(iter) => {
                let Some(tt) = iter.next() else {
                    stack.pop();
                    continue;
                };
                match tt {
                    TokenTree::Group(g) => {
                        let (open, close) = match g.delimiter() {
                            Delimiter::Parenthesis => (Some('('), Some(')')),
                            Delimiter::Brace => (Some('{'), Some('}')),
                            Delimiter::Bracket => (Some('['), Some(']')),
                            Delimiter::None => (None, None),
                        };
                        if let Some(o) = open {
                            out.push(o);
                        }
                        prev_was_ident_or_lit = false;
                        pending_joint_punct = false;
                        if let Some(c) = close {
                            stack.push(TokStep::CloseChar(c));
                        }
                        stack.push(TokStep::Stream(g.stream().into_iter()));
                    }
                    TokenTree::Ident(id) => {
                        if prev_was_ident_or_lit {
                            out.push(' ');
                        }
                        out.push_str(&id.to_string());
                        prev_was_ident_or_lit = true;
                        pending_joint_punct = false;
                    }
                    TokenTree::Literal(lit) => {
                        if prev_was_ident_or_lit {
                            out.push(' ');
                        }
                        out.push_str(&lit.to_string());
                        prev_was_ident_or_lit = true;
                        pending_joint_punct = false;
                    }
                    TokenTree::Punct(p) => {
                        let ch = p.as_char();
                        if !pending_joint_punct && matches!(ch, '=' | '|') && !out.ends_with(' ') {
                            out.push(' ');
                        }
                        out.push(ch);
                        if p.spacing() == proc_macro2::Spacing::Joint {
                            pending_joint_punct = true;
                            prev_was_ident_or_lit = false;
                        } else {
                            pending_joint_punct = false;
                            if matches!(ch, ',' | ';' | ':' | '=') {
                                out.push(' ');
                                prev_was_ident_or_lit = false;
                            } else if ch == '\'' {
                                prev_was_ident_or_lit = false;
                            } else {
                                prev_was_ident_or_lit = matches!(ch, '>' | '+');
                            }
                        }
                    }
                }
            }
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn format_type(ty: &Type) -> String {
    tokens_to_compact_string(ty.to_token_stream())
}

fn format_pat(pat: &Pat) -> String {
    tokens_to_compact_string(pat.to_token_stream())
}

fn format_sig(sig: &Signature) -> String {
    tokens_to_compact_string(sig.to_token_stream())
}

fn tokens_mention_ident(ts: TokenStream, target_ident: &str) -> bool {
    let mut stack = vec![ts.into_iter()];
    while let Some(iter) = stack.last_mut() {
        let Some(tt) = iter.next() else {
            stack.pop();
            continue;
        };
        match tt {
            TokenTree::Group(g) => stack.push(g.stream().into_iter()),
            TokenTree::Ident(id) if strip_raw_ident(&id.to_string()) == target_ident => {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Iteratively scan a macro body `TokenStream` (e.g. `vec![u32::MAX; n]`) for
/// `u32::MAX` / `u16::MAX` / `usize::MAX` / `u64::MAX` / `0xFFFF*` sentinels.
fn scan_tokens_for_sentinels(ts: TokenStream) -> Vec<(usize, String)> {
    let mut hits = Vec::new();
    let mut stack: Vec<Vec<TokenTree>> = vec![ts.into_iter().collect()];

    while let Some(toks) = stack.pop() {
        let mut i = 0usize;
        while i < toks.len() {
            match &toks[i] {
                TokenTree::Group(g) => {
                    stack.push(g.stream().into_iter().collect());
                    i += 1;
                }
                TokenTree::Ident(id0) => {
                    let id0_s = id0.to_string();
                    let s0 = strip_raw_ident(&id0_s);
                    if matches!(s0, "u32" | "u16" | "usize" | "u64")
                        && i + 3 < toks.len()
                        && let (TokenTree::Punct(p1), TokenTree::Punct(p2), TokenTree::Ident(id1)) =
                            (&toks[i + 1], &toks[i + 2], &toks[i + 3])
                        && p1.as_char() == ':'
                        && p2.as_char() == ':'
                        && id1 == "MAX"
                    {
                        hits.push((id0.span().start().line, format!("{s0}::MAX")));
                        i += 4;
                        continue;
                    }
                    i += 1;
                }
                TokenTree::Literal(lit) => {
                    let raw = lit.to_string();
                    let lower = raw.to_ascii_lowercase();
                    if let Some(hex_body) = lower.strip_prefix("0x") {
                        let digits: String = hex_body
                            .chars()
                            .take_while(|c| c.is_ascii_hexdigit() || *c == '_')
                            .filter(|&c| c != '_')
                            .collect();
                        if matches!(digits.as_str(), "ffff" | "ffffffff") {
                            hits.push((lit.span().start().line, raw));
                        }
                    }
                    i += 1;
                }
                _ => i += 1,
            }
        }
    }
    hits
}

/// Summary of `pub struct` / `pub enum` and inherent `pub fn` items emitted by a
/// local `macro_rules!` definition (e.g. `define_id!`, `define_hbc_op!`).
#[derive(Clone, Debug, Default)]
struct MacroRulesTemplate {
    creates_parametric_pub_type: bool,
    fixed_pub_types: Vec<(&'static str, String)>, // ("struct"|"enum", FixedName)
    inherent_pub_fns: Vec<String>,
}

fn extract_macro_rules_template_info(ts: TokenStream) -> MacroRulesTemplate {
    let mut info = MacroRulesTemplate::default();
    let mut stack: Vec<(bool, Vec<TokenTree>)> = vec![(false, ts.into_iter().collect())];

    while let Some((inside_impl, toks)) = stack.pop() {
        let mut i = 0usize;
        while i < toks.len() {
            if let TokenTree::Ident(id) = &toks[i]
                && id == "impl"
            {
                // Next brace group in this arm is an `impl` body.
                let mut j = i + 1;
                while j < toks.len() {
                    if let TokenTree::Group(g) = &toks[j]
                        && g.delimiter() == Delimiter::Brace
                    {
                        stack.push((true, g.stream().into_iter().collect()));
                        i = j + 1;
                        break;
                    }
                    j += 1;
                }
                if j >= toks.len() {
                    i += 1;
                }
                continue;
            }
            if let TokenTree::Group(g) = &toks[i] {
                stack.push((inside_impl, g.stream().into_iter().collect()));
                i += 1;
                continue;
            }
            if let TokenTree::Ident(id) = &toks[i]
                && id == "pub"
                && i + 1 < toks.len()
            {
                // Skip optional `(crate)` etc. — only unrestricted `pub` counts as `pub`.
                if let TokenTree::Group(g) = &toks[i + 1]
                    && g.delimiter() == Delimiter::Parenthesis
                {
                    i += 2;
                    continue;
                }
                let mut k = i + 1;
                while k < toks.len() {
                    if let TokenTree::Ident(kw) = &toks[k]
                        && matches!(kw.to_string().as_str(), "const" | "async" | "unsafe")
                    {
                        k += 1;
                        continue;
                    }
                    break;
                }
                if k < toks.len()
                    && let TokenTree::Ident(kw) = &toks[k]
                {
                    let kw_s = kw.to_string();
                    if matches!(kw_s.as_str(), "struct" | "enum") && k + 1 < toks.len() {
                        let kind_lbl = if kw_s == "struct" { "struct" } else { "enum" };
                        match &toks[k + 1] {
                            TokenTree::Punct(p) if p.as_char() == '$' => {
                                info.creates_parametric_pub_type = true;
                            }
                            TokenTree::Ident(type_id) => {
                                let tname = clean_ident(type_id);
                                if !info.fixed_pub_types.iter().any(|(_, n)| *n == tname) {
                                    info.fixed_pub_types.push((kind_lbl, tname));
                                }
                            }
                            _ => {}
                        }
                    } else if inside_impl
                        && kw_s == "fn"
                        && k + 1 < toks.len()
                        && let TokenTree::Ident(fn_id) = &toks[k + 1]
                    {
                        let fname = clean_ident(fn_id);
                        if !info.inherent_pub_fns.contains(&fname) {
                            info.inherent_pub_fns.push(fname);
                        }
                    }
                }
            }
            i += 1;
        }
    }
    info
}

/// Extract `pub` / boundary `struct` declarations inside `bitflags! { ... }`.
fn extract_bitflags_structs(ts: TokenStream) -> Vec<(String, bool, bool, usize)> {
    let mut out = Vec::new();
    let toks: Vec<TokenTree> = ts.into_iter().collect();
    let mut i = 0usize;
    while i < toks.len() {
        // Skip outer attributes `#[...]`
        if let TokenTree::Punct(p) = &toks[i]
            && p.as_char() == '#'
        {
            i += 1;
            if i < toks.len()
                && let TokenTree::Group(_) = &toks[i]
            {
                i += 1;
            }
            continue;
        }
        let mut vis_pub = false;
        let mut vis_boundary = false;
        if let TokenTree::Ident(id) = &toks[i]
            && id == "pub"
        {
            i += 1;
            if i < toks.len()
                && let TokenTree::Group(g) = &toks[i]
                && g.delimiter() == Delimiter::Parenthesis
            {
                let inner = tokens_to_compact_string(g.stream());
                vis_boundary = inner != "self";
                i += 1;
            } else {
                vis_pub = true;
                vis_boundary = true;
            }
        }
        if i + 1 < toks.len()
            && let (TokenTree::Ident(kw), TokenTree::Ident(name_id)) = (&toks[i], &toks[i + 1])
            && kw == "struct"
        {
            out.push((
                clean_ident(name_id),
                vis_pub,
                vis_boundary,
                name_id.span().start().line,
            ));
            i += 2;
            // Advance past `{ ... }` body of this bitflags struct.
            while i < toks.len() {
                if let TokenTree::Group(g) = &toks[i]
                    && g.delimiter() == Delimiter::Brace
                {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    out
}

fn first_leading_ident_after_attrs(ts: TokenStream) -> Option<(String, usize)> {
    let toks: Vec<TokenTree> = ts.into_iter().collect();
    let mut i = 0usize;
    while i < toks.len() {
        if let TokenTree::Punct(p) = &toks[i]
            && p.as_char() == '#'
        {
            i += 1;
            if i < toks.len()
                && let TokenTree::Group(_) = &toks[i]
            {
                i += 1;
            }
            continue;
        }
        if let TokenTree::Ident(id) = &toks[i] {
            return Some((clean_ident(id), id.span().start().line));
        }
        break;
    }
    None
}

// ============================================================================
// Iterative `UseTree` & Module File Helpers
// ============================================================================

#[derive(Clone, Debug)]
struct ExpandedUse {
    vis_is_pub: bool,
    segments: Vec<String>,
    bound_name: Option<String>,
    is_glob: bool,
    line: usize,
}

fn expand_use_item_iterative(vis: &Visibility, tree: &UseTree, line: usize) -> Vec<ExpandedUse> {
    let vis_is_pub = matches!(vis, Visibility::Public(_));
    let mut out = Vec::new();
    let mut stack: Vec<(Vec<String>, &UseTree)> = vec![(Vec::new(), tree)];

    while let Some((mut prefix, cur)) = stack.pop() {
        match cur {
            UseTree::Path(up) => {
                prefix.push(clean_ident(&up.ident));
                stack.push((prefix, &up.tree));
            }
            UseTree::Name(un) => {
                let name = clean_ident(&un.ident);
                if name == "self" {
                    let bound = prefix.last().cloned();
                    out.push(ExpandedUse {
                        vis_is_pub,
                        segments: prefix,
                        bound_name: bound,
                        is_glob: false,
                        line,
                    });
                } else {
                    prefix.push(name.clone());
                    out.push(ExpandedUse {
                        vis_is_pub,
                        segments: prefix,
                        bound_name: Some(name),
                        is_glob: false,
                        line,
                    });
                }
            }
            UseTree::Rename(ur) => {
                let orig = clean_ident(&ur.ident);
                if orig != "self" {
                    prefix.push(orig);
                }
                let alias = clean_ident(&ur.rename);
                let bound = (alias != "_").then_some(alias);
                out.push(ExpandedUse {
                    vis_is_pub,
                    segments: prefix,
                    bound_name: bound,
                    is_glob: false,
                    line,
                });
            }
            UseTree::Glob(_) => {
                out.push(ExpandedUse {
                    vis_is_pub,
                    segments: prefix,
                    bound_name: None,
                    is_glob: true,
                    line,
                });
            }
            UseTree::Group(ug) => {
                for child in ug.items.iter().rev() {
                    stack.push((prefix.clone(), child));
                }
            }
        }
    }
    out
}

fn extract_type_params_with_defaults(generics: &Generics) -> Vec<(String, Option<Type>)> {
    let mut out = Vec::new();
    for gp in &generics.params {
        if let GenericParam::Type(tp) = gp {
            out.push((clean_ident(&tp.ident), tp.default.clone()));
        }
    }
    out
}

fn resolve_child_mod_file(
    current_file: &Path,
    is_crate_root: bool,
    inline_ancestors: &[String],
    mod_ident: &str,
    path_attr: Option<&str>,
) -> Option<PathBuf> {
    let parent_dir = current_file.parent()?;
    let stem = current_file.file_stem()?.to_str()?;
    let mut base_dir = if is_crate_root || stem == "mod" {
        parent_dir.to_path_buf()
    } else {
        parent_dir.join(stem)
    };
    for anc in inline_ancestors {
        base_dir.push(anc);
    }
    if let Some(custom) = path_attr {
        let p = if is_crate_root || stem == "mod" || !inline_ancestors.is_empty() {
            base_dir.join(custom)
        } else {
            parent_dir.join(custom)
        };
        return p.is_file().then_some(p);
    }
    let flat = base_dir.join(format!("{mod_ident}.rs"));
    if flat.is_file() {
        return Some(flat);
    }
    let nested = base_dir.join(mod_ident).join("mod.rs");
    if nested.is_file() {
        return Some(nested);
    }
    None
}

fn is_excluded_src_path(root: &Path, path: &Path) -> bool {
    let rel = path.strip_prefix(root).unwrap_or(path);
    for comp in rel.components() {
        if let Some(s) = comp.as_os_str().to_str()
            && matches!(s, "generated" | "tests" | "tests.rs" | "testutil.rs")
        {
            return true;
        }
    }
    false
}

/// Iteratively mark `root_test_file` and every submodule file nested under it
/// in `cfg_test_files` so external `#[cfg(test)] mod foo;` trees are never
/// resurrected as `__unlinked__` production files.
fn mark_cfg_test_file_subtree(
    root: &Path,
    root_test_file: PathBuf,
    parsed_files_cache: &BTreeMap<PathBuf, (String, syn::File)>,
    cfg_test_files: &mut BTreeSet<PathBuf>,
) {
    let mut stack: Vec<(PathBuf, Vec<String>, Vec<Item>)> = Vec::new();
    if !cfg_test_files.insert(root_test_file.clone()) {
        return;
    }
    if let Some((_, ast)) = parsed_files_cache.get(&root_test_file) {
        stack.push((root_test_file, Vec::new(), ast.items.clone()));
    } else if let Ok(src) = fs::read_to_string(&root_test_file)
        && let Ok(ast) = syn::parse_file(&src)
    {
        stack.push((root_test_file, Vec::new(), ast.items));
    }

    while let Some((cur_file, inline_anc, items)) = stack.pop() {
        for item in items {
            let Item::Mod(m) = item else {
                continue;
            };
            let child_name = clean_ident(&m.ident);
            if let Some((_, inner_items)) = m.content {
                let mut next_anc = inline_anc.clone();
                next_anc.push(child_name);
                stack.push((cur_file.clone(), next_anc, inner_items));
            } else {
                let path_attr = extract_path_attr(&m.attrs);
                if let Some(child_file) = resolve_child_mod_file(
                    &cur_file,
                    false,
                    &inline_anc,
                    &child_name,
                    path_attr.as_deref(),
                ) && !is_excluded_src_path(root, &child_file)
                    && cfg_test_files.insert(child_file.clone())
                {
                    if let Some((_, ast)) = parsed_files_cache.get(&child_file) {
                        stack.push((child_file, Vec::new(), ast.items.clone()));
                    } else if let Ok(src) = fs::read_to_string(&child_file)
                        && let Ok(ast) = syn::parse_file(&src)
                    {
                        stack.push((child_file, Vec::new(), ast.items));
                    }
                }
            }
        }
    }
}

fn extract_leading_doc_summary(raw_lib_rs: &str) -> Vec<String> {
    let mut summary = Vec::new();
    let mut saw_body_para = false;
    for line in raw_lib_rs.lines() {
        let trimmed = line.trim();
        if let Some(doc) = trimmed.strip_prefix("//!") {
            let text = doc.trim();
            if text.is_empty() {
                if saw_body_para {
                    break;
                }
                continue;
            }
            if text.starts_with('#') {
                if summary.is_empty() {
                    summary.push(text.trim_start_matches('#').trim().to_owned());
                } else if saw_body_para {
                    break;
                }
                continue;
            }
            saw_body_para = true;
            summary.push(text.to_owned());
            if summary.len() >= 7 {
                break;
            }
        } else if !trimmed.is_empty() {
            break;
        }
    }
    summary
}

fn item_attrs(item: &Item) -> &[Attribute] {
    match item {
        Item::Const(x) => &x.attrs,
        Item::Enum(x) => &x.attrs,
        Item::ExternCrate(x) => &x.attrs,
        Item::Fn(x) => &x.attrs,
        Item::ForeignMod(x) => &x.attrs,
        Item::Impl(x) => &x.attrs,
        Item::Macro(x) => &x.attrs,
        Item::Mod(x) => &x.attrs,
        Item::Static(x) => &x.attrs,
        Item::Struct(x) => &x.attrs,
        Item::Trait(x) => &x.attrs,
        Item::TraitAlias(x) => &x.attrs,
        Item::Type(x) => &x.attrs,
        Item::Union(x) => &x.attrs,
        Item::Use(x) => &x.attrs,
        _ => &[],
    }
}

fn count_non_cfg_test_lines(src: &str, parsed: &syn::File) -> usize {
    if has_cfg_test_attr(&parsed.attrs) {
        return 0;
    }
    let total_lines = src.lines().count();
    let mut skipped_lines = 0usize;
    let mut stack: Vec<&[Item]> = vec![&parsed.items];
    while let Some(items) = stack.pop() {
        for item in items {
            if has_cfg_test_attr(item_attrs(item)) {
                let sp = item.span();
                let s = sp.start().line;
                let e = sp.end().line;
                if e >= s {
                    skipped_lines = skipped_lines.saturating_add(e - s + 1);
                }
                continue;
            }
            if let Item::Mod(m) = item
                && let Some((_, inner)) = &m.content
            {
                stack.push(inner);
            }
        }
    }
    total_lines.saturating_sub(skipped_lines)
}

fn extract_type_path_segments(mut ty: &Type) -> Option<Vec<String>> {
    loop {
        match ty {
            Type::Paren(p) => ty = &p.elem,
            Type::Group(g) => ty = &g.elem,
            Type::Reference(r) => ty = &r.elem,
            Type::Path(tp) if tp.qself.is_none() => {
                return Some(
                    tp.path
                        .segments
                        .iter()
                        .map(|s| clean_ident(&s.ident))
                        .collect(),
                );
            }
            _ => return None,
        }
    }
}

fn summarize_impl_scope(imp: &syn::ItemImpl) -> String {
    let self_str = format_type(&imp.self_ty);
    if let Some((bang, tr_path, _)) = &imp.trait_ {
        let bang_s = if bang.is_some() { "!" } else { "" };
        let tr_str = tokens_to_compact_string(tr_path.to_token_stream());
        format!("<{self_str} as {bang_s}{tr_str}>")
    } else {
        self_str
    }
}

// ============================================================================
// Parsed Crate & Workspace Index Structures
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DefKind {
    Type,
    Trait,
    Fn,
    TypeAlias,
    Value,
}

impl DefKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Type => "type",
            Self::Trait => "trait",
            Self::Fn => "fn",
            Self::TypeAlias => "type_alias",
            Self::Value => "value",
        }
    }
}

#[derive(Clone, Debug)]
struct DefinedItem {
    kind: DefKind,
    name: String,
    vis_is_pub: bool,
    vis_is_boundary: bool,
    file: String,
    line: usize,
    detail: String,
}

#[derive(Clone, Debug)]
struct RawInherentPubItem {
    impl_mod_path: Vec<String>,
    self_path_segs: Vec<String>,
    kind: DefKind,
    member_name: String,
    file: String,
    line: usize,
    detail: String,
}

#[derive(Clone)]
struct AliasDef {
    crate_name: String,
    mod_path: Vec<String>,
    type_params: Vec<(String, Option<Type>)>,
    target: Type,
    is_one_field_struct_candidate: bool,
}

#[derive(Clone, Debug)]
struct ModuleScope {
    file_rel: String,
    is_pub_mod_reachable: bool,
    pub_child_mods: BTreeMap<String, usize>,
    defs: Vec<DefinedItem>,
    uses: Vec<ExpandedUse>,
    import_map: BTreeMap<String, Vec<String>>,
    glob_imports: Vec<Vec<String>>,
}

#[derive(Default)]
struct CrateAstData {
    modules: BTreeMap<Vec<String>, ModuleScope>,
    inherent_pub_items: Vec<RawInherentPubItem>,
    aliases_by_mod: BTreeMap<(Vec<String>, String), usize>,
    defined_traits: BTreeSet<(Vec<String>, String)>,
    macro_templates: BTreeMap<String, MacroRulesTemplate>,
}

struct GlobalAliasPool {
    defs: Vec<AliasDef>,
    active_alias: Vec<bool>,
    by_crate: BTreeMap<String, CrateAstData>,
}

// ============================================================================
// Scoped Lexical Alias, Nominal Type & Trait Resolution (Zero Unscoped Hijack)
// ============================================================================

fn step_relative_mod_prefix(from_mod: &[String], prefix_segs: &[String]) -> Vec<String> {
    let mut cur: Vec<String> = from_mod.to_vec();
    let mut idx = 0usize;
    if prefix_segs.first().is_some_and(|s| s == "crate") {
        cur.clear();
        idx = 1;
    } else if prefix_segs.first().is_some_and(|s| s == "self") {
        idx = 1;
    } else {
        while idx < prefix_segs.len() && prefix_segs[idx] == "super" {
            cur.pop();
            idx += 1;
        }
    }
    for seg in &prefix_segs[idx..] {
        cur.push(seg.clone());
    }
    cur
}

fn lookup_scoped_alias_in_pool(
    pool: &GlobalAliasPool,
    start_crate: &str,
    start_mod: &[String],
    start_segs: &[String],
    require_active: bool,
) -> Option<usize> {
    if start_segs.is_empty() {
        return None;
    }
    let check_active = |idx: usize| -> Option<usize> {
        if !require_active || pool.active_alias[idx] {
            Some(idx)
        } else {
            None
        }
    };

    let mut cur_crate = start_crate.to_owned();
    let mut cur_mod: Vec<String> = start_mod.to_vec();
    let mut segs: Vec<String> = start_segs.to_vec();
    let mut visited: BTreeSet<(String, Vec<String>, Vec<String>)> = BTreeSet::new();

    for _ in 0..16 {
        if segs.is_empty() || !visited.insert((cur_crate.clone(), cur_mod.clone(), segs.clone())) {
            return None;
        }
        let cdata = pool.by_crate.get(&cur_crate)?;

        if segs.len() == 1 {
            let name = &segs[0];
            if let Some(&aidx) = cdata.aliases_by_mod.get(&(cur_mod.clone(), name.clone())) {
                return check_active(aidx);
            }
            if let Some(ms) = cdata.modules.get(&cur_mod) {
                // Local non-alias nominal definition (`struct` / `enum` / `trait`) shadows imports.
                if ms
                    .defs
                    .iter()
                    .any(|d| d.name == *name && d.kind != DefKind::TypeAlias)
                {
                    return None;
                }
                if let Some(imp_segs) = ms.import_map.get(name) {
                    segs = imp_segs.clone();
                    continue;
                }
                for g_segs in &ms.glob_imports {
                    let g_mod = step_relative_mod_prefix(&cur_mod, g_segs);
                    if let Some(&aidx) = cdata.aliases_by_mod.get(&(g_mod.clone(), name.clone())) {
                        return check_active(aidx);
                    }
                    if let Some(gms) = cdata.modules.get(&g_mod)
                        && gms
                            .defs
                            .iter()
                            .any(|d| d.name == *name && d.kind != DefKind::TypeAlias)
                    {
                        return None;
                    }
                }
            }
            return None;
        }

        // Multi-segment path (`p0::...::Name`).
        let first = &segs[0];
        if is_std_or_core_root_ident(first) {
            return None;
        }

        let is_rel_kw = matches!(first.as_str(), "crate" | "self" | "super");
        let is_direct_child_mod = !is_rel_kw && {
            let mut child_cand = cur_mod.clone();
            child_cand.push(first.clone());
            cdata.modules.contains_key(&child_cand)
        };

        // Expand locally imported module/crate alias (`use crate::foo::bar as b; b::MyType`
        // or `use std::io; io::Result<u32>`).
        if !is_rel_kw
            && !is_direct_child_mod
            && let Some(ms) = cdata.modules.get(&cur_mod)
            && let Some(imp_prefix) = ms.import_map.get(first)
        {
            let mut spliced = imp_prefix.clone();
            spliced.extend_from_slice(&segs[1..]);
            segs = spliced;
            continue;
        }

        // Cross-crate workspace path (`erek_ir::collections::...`).
        let cand_crate = first.replace('_', "-");
        if !is_rel_kw && cand_crate != cur_crate && pool.by_crate.contains_key(&cand_crate) {
            cur_crate = cand_crate;
            cur_mod.clear();
            let mut next_segs = Vec::with_capacity(segs.len());
            next_segs.push("crate".to_owned());
            next_segs.extend_from_slice(&segs[1..]);
            segs = next_segs;
            continue;
        }

        let is_top_mod = !is_rel_kw && cdata.modules.contains_key(&vec![first.clone()]);
        if !is_rel_kw && !is_direct_child_mod && !is_top_mod {
            // External third-party crate (`serde_json::Result`, `hashbrown::HashMap`, `syn::Result`).
            return None;
        }

        let target_mod = step_relative_mod_prefix(&cur_mod, &segs[..segs.len() - 1]);
        let item_name = segs.last()?.clone();
        if let Some(&aidx) = cdata
            .aliases_by_mod
            .get(&(target_mod.clone(), item_name.clone()))
        {
            return check_active(aidx);
        }
        let tms = cdata.modules.get(&target_mod)?;
        if tms
            .defs
            .iter()
            .any(|d| d.name == item_name && d.kind != DefKind::TypeAlias)
        {
            return None;
        }
        if let Some(hop_segs) = tms.import_map.get(&item_name) {
            cur_mod = target_mod;
            segs = hop_segs.clone();
            continue;
        }
        for g_segs in &tms.glob_imports {
            let g_mod = step_relative_mod_prefix(&target_mod, g_segs);
            if let Some(&aidx) = cdata.aliases_by_mod.get(&(g_mod, item_name.clone())) {
                return check_active(aidx);
            }
        }
        return None;
    }
    None
}

/// Resolve a nominal `struct`/`enum`/`union` or `trait` path inside `cdata`
/// starting at `start_mod`, returning `(canonical_def_mod_path, item_name, def)`.
fn resolve_nominal_def_in_crate(
    cdata: &CrateAstData,
    crate_name: &str,
    start_mod: &[String],
    start_segs: &[String],
    target_kind: DefKind,
) -> Option<(Vec<String>, String, DefinedItem)> {
    let mut cur_mod = start_mod.to_vec();
    let mut segs = start_segs.to_vec();
    let mut visited: BTreeSet<(Vec<String>, Vec<String>)> = BTreeSet::new();

    for _ in 0..16 {
        if segs.is_empty() || !visited.insert((cur_mod.clone(), segs.clone())) {
            return None;
        }
        if segs.len() == 1 {
            let name = &segs[0];
            if let Some(ms) = cdata.modules.get(&cur_mod) {
                if let Some(d) = ms
                    .defs
                    .iter()
                    .find(|d| d.kind == target_kind && d.name == *name)
                {
                    return Some((cur_mod, name.clone(), d.clone()));
                }
                if let Some(imp) = ms.import_map.get(name) {
                    segs = imp.clone();
                    continue;
                }
                for g_segs in &ms.glob_imports {
                    let g_mod = step_relative_mod_prefix(&cur_mod, g_segs);
                    if let Some(gms) = cdata.modules.get(&g_mod)
                        && let Some(d) = gms
                            .defs
                            .iter()
                            .find(|d| d.kind == target_kind && d.name == *name)
                    {
                        return Some((g_mod, name.clone(), d.clone()));
                    }
                }
            }
            return None;
        }

        let first = &segs[0];
        if is_std_or_core_root_ident(first) {
            return None;
        }
        let is_rel_kw = matches!(first.as_str(), "crate" | "self" | "super");
        let is_direct_child_mod = !is_rel_kw && {
            let mut c = cur_mod.clone();
            c.push(first.clone());
            cdata.modules.contains_key(&c)
        };
        if !is_rel_kw
            && !is_direct_child_mod
            && let Some(ms) = cdata.modules.get(&cur_mod)
            && let Some(imp_prefix) = ms.import_map.get(first)
        {
            let mut spliced = imp_prefix.clone();
            spliced.extend_from_slice(&segs[1..]);
            segs = spliced;
            continue;
        }
        if !is_rel_kw && first.replace('_', "-") == crate_name {
            cur_mod.clear();
            let mut next_segs = vec!["crate".to_owned()];
            next_segs.extend_from_slice(&segs[1..]);
            segs = next_segs;
            continue;
        }
        let is_top_mod = !is_rel_kw && cdata.modules.contains_key(&vec![first.clone()]);
        if !is_rel_kw && !is_direct_child_mod && !is_top_mod {
            return None;
        }

        let target_mod = step_relative_mod_prefix(&cur_mod, &segs[..segs.len() - 1]);
        let item_name = segs.last()?.clone();
        let tms = cdata.modules.get(&target_mod)?;
        if let Some(d) = tms
            .defs
            .iter()
            .find(|d| d.kind == target_kind && d.name == item_name)
        {
            return Some((target_mod, item_name, d.clone()));
        }
        if let Some(hop) = tms.import_map.get(&item_name) {
            cur_mod = target_mod;
            segs = hop.clone();
            continue;
        }
        for g_segs in &tms.glob_imports {
            let g_mod = step_relative_mod_prefix(&target_mod, g_segs);
            if let Some(gms) = cdata.modules.get(&g_mod)
                && let Some(d) = gms
                    .defs
                    .iter()
                    .find(|d| d.kind == target_kind && d.name == item_name)
            {
                return Some((g_mod, item_name, d.clone()));
            }
        }
        return None;
    }
    None
}

// ============================================================================
// Iterative Alias-Expanded `FlatTy` Depth & Tuple Analyzer (Zero Recursion)
// ============================================================================

enum FlatTy {
    Leaf,
    Bool,
    Passthrough(usize),
    MaxGroup(Vec<usize>),
    Constructor(Vec<usize>),
    Tuple(Vec<usize>),
}

pub struct TypeEvalResult {
    pub depth: usize,
    pub banned_tuple_reason: Option<String>,
}

#[derive(Clone)]
struct BoundType {
    ty: Type,
    crate_name: String,
    mod_path: Vec<String>,
    outer_env: Vec<(String, usize)>,
    outer_active_aliases: Vec<usize>,
}

struct TypeWorkItem {
    slot: usize,
    ty: Type,
    crate_name: String,
    mod_path: Vec<String>,
    env: Vec<(String, usize)>,
    active_aliases: Vec<usize>,
}

struct TraitBoundsPushCtx<'a> {
    crate_name: &'a str,
    mod_path: &'a [String],
    env: &'a [(String, usize)],
    active_aliases: &'a [usize],
}

fn push_trait_bounds_work(
    slot: usize,
    bounds: Vec<TypeParamBound>,
    ctx: &TraitBoundsPushCtx<'_>,
    nodes: &mut Vec<FlatTy>,
    out_work: &mut Vec<TypeWorkItem>,
) {
    let mut bound_slots = Vec::new();
    let mut sub_work = Vec::new();
    for b in bounds {
        let TypeParamBound::Trait(tb) = b else {
            continue;
        };
        let mut type_args = Vec::new();
        let mut is_parenthesized_fn = false;
        for seg in tb.path.segments {
            match seg.arguments {
                PathArguments::AngleBracketed(ab) => {
                    for ga in ab.args {
                        match ga {
                            GenericArgument::Type(t) => type_args.push(t),
                            GenericArgument::AssocType(at) => type_args.push(at.ty),
                            _ => {}
                        }
                    }
                }
                PathArguments::Parenthesized(pa) => {
                    is_parenthesized_fn = true;
                    for t in pa.inputs {
                        type_args.push(t);
                    }
                    if let ReturnType::Type(_, rty) = pa.output {
                        type_args.push(*rty);
                    }
                }
                PathArguments::None => {}
            }
        }
        if type_args.is_empty() && !is_parenthesized_fn {
            continue;
        }
        let b_slot = nodes.len();
        nodes.push(FlatTy::Leaf);
        bound_slots.push(b_slot);

        let mut arg_slots = Vec::new();
        for arg_ty in type_args {
            let c_slot = nodes.len();
            nodes.push(FlatTy::Leaf);
            arg_slots.push(c_slot);
            sub_work.push(TypeWorkItem {
                slot: c_slot,
                ty: arg_ty,
                crate_name: ctx.crate_name.to_owned(),
                mod_path: ctx.mod_path.to_vec(),
                env: ctx.env.to_vec(),
                active_aliases: ctx.active_aliases.to_vec(),
            });
        }
        if arg_slots.is_empty() {
            let dummy = nodes.len();
            nodes.push(FlatTy::Leaf);
            arg_slots.push(dummy);
        }
        nodes[b_slot] = FlatTy::Constructor(arg_slots);
    }
    nodes[slot] = FlatTy::MaxGroup(bound_slots);
    for w in sub_work.into_iter().rev() {
        out_work.push(w);
    }
}

fn evaluate_type_iterative(
    root_ty: &Type,
    crate_name: &str,
    mod_path: &[String],
    pool: &GlobalAliasPool,
    require_active_wrappers: bool,
) -> TypeEvalResult {
    let mut nodes: Vec<FlatTy> = vec![FlatTy::Leaf];
    let mut bound_arena: Vec<BoundType> = Vec::new();
    let mut stack = vec![TypeWorkItem {
        slot: 0,
        ty: root_ty.clone(),
        crate_name: crate_name.to_owned(),
        mod_path: mod_path.to_vec(),
        env: Vec::new(),
        active_aliases: Vec::new(),
    }];

    while let Some(item) = stack.pop() {
        let slot = item.slot;
        match item.ty {
            Type::Reference(r) => {
                let child = nodes.len();
                nodes.push(FlatTy::Leaf);
                nodes[slot] = FlatTy::Passthrough(child);
                stack.push(TypeWorkItem {
                    slot: child,
                    ty: *r.elem,
                    ..item
                });
            }
            Type::Paren(p) => {
                let child = nodes.len();
                nodes.push(FlatTy::Leaf);
                nodes[slot] = FlatTy::Passthrough(child);
                stack.push(TypeWorkItem {
                    slot: child,
                    ty: *p.elem,
                    ..item
                });
            }
            Type::Group(g) => {
                let child = nodes.len();
                nodes.push(FlatTy::Leaf);
                nodes[slot] = FlatTy::Passthrough(child);
                stack.push(TypeWorkItem {
                    slot: child,
                    ty: *g.elem,
                    ..item
                });
            }
            Type::Ptr(p) => {
                let child = nodes.len();
                nodes.push(FlatTy::Leaf);
                nodes[slot] = FlatTy::Passthrough(child);
                stack.push(TypeWorkItem {
                    slot: child,
                    ty: *p.elem,
                    ..item
                });
            }
            Type::Slice(s) => {
                let child = nodes.len();
                nodes.push(FlatTy::Leaf);
                nodes[slot] = FlatTy::Constructor(vec![child]);
                stack.push(TypeWorkItem {
                    slot: child,
                    ty: *s.elem,
                    ..item
                });
            }
            Type::Array(a) => {
                let child = nodes.len();
                nodes.push(FlatTy::Leaf);
                nodes[slot] = FlatTy::Constructor(vec![child]);
                stack.push(TypeWorkItem {
                    slot: child,
                    ty: *a.elem,
                    ..item
                });
            }
            Type::Tuple(t) => {
                if t.elems.is_empty() {
                    nodes[slot] = FlatTy::Tuple(Vec::new());
                } else {
                    let mut tuple_children = Vec::with_capacity(t.elems.len());
                    let mut sub_work = Vec::with_capacity(t.elems.len());
                    for elem in t.elems {
                        let child = nodes.len();
                        nodes.push(FlatTy::Leaf);
                        tuple_children.push(child);
                        sub_work.push(TypeWorkItem {
                            slot: child,
                            ty: elem,
                            crate_name: item.crate_name.clone(),
                            mod_path: item.mod_path.clone(),
                            env: item.env.clone(),
                            active_aliases: item.active_aliases.clone(),
                        });
                    }
                    nodes[slot] = FlatTy::Tuple(tuple_children);
                    for w in sub_work.into_iter().rev() {
                        stack.push(w);
                    }
                }
            }
            Type::BareFn(bf) => {
                let mut children = Vec::new();
                let mut sub_work = Vec::new();
                for arg in bf.inputs {
                    let child = nodes.len();
                    nodes.push(FlatTy::Leaf);
                    children.push(child);
                    sub_work.push(TypeWorkItem {
                        slot: child,
                        ty: arg.ty,
                        crate_name: item.crate_name.clone(),
                        mod_path: item.mod_path.clone(),
                        env: item.env.clone(),
                        active_aliases: item.active_aliases.clone(),
                    });
                }
                if let ReturnType::Type(_, rty) = bf.output {
                    let child = nodes.len();
                    nodes.push(FlatTy::Leaf);
                    children.push(child);
                    sub_work.push(TypeWorkItem {
                        slot: child,
                        ty: *rty,
                        crate_name: item.crate_name.clone(),
                        mod_path: item.mod_path.clone(),
                        env: item.env.clone(),
                        active_aliases: item.active_aliases.clone(),
                    });
                }
                if children.is_empty() {
                    let dummy = nodes.len();
                    nodes.push(FlatTy::Leaf);
                    children.push(dummy);
                }
                nodes[slot] = FlatTy::Constructor(children);
                for w in sub_work.into_iter().rev() {
                    stack.push(w);
                }
            }
            Type::ImplTrait(it) => {
                let ctx = TraitBoundsPushCtx {
                    crate_name: &item.crate_name,
                    mod_path: &item.mod_path,
                    env: &item.env,
                    active_aliases: &item.active_aliases,
                };
                push_trait_bounds_work(
                    slot,
                    it.bounds.into_iter().collect(),
                    &ctx,
                    &mut nodes,
                    &mut stack,
                );
            }
            Type::TraitObject(to) => {
                let ctx = TraitBoundsPushCtx {
                    crate_name: &item.crate_name,
                    mod_path: &item.mod_path,
                    env: &item.env,
                    active_aliases: &item.active_aliases,
                };
                push_trait_bounds_work(
                    slot,
                    to.bounds.into_iter().collect(),
                    &ctx,
                    &mut nodes,
                    &mut stack,
                );
            }
            Type::Path(tp) => {
                // 1. Generic parameter substitution (restoring caller's `outer_active_aliases`
                //    so nested `Alias<Alias<T>>` expands both layers accurately!).
                if tp.qself.is_none()
                    && tp.path.leading_colon.is_none()
                    && tp.path.segments.len() == 1
                    && matches!(tp.path.segments[0].arguments, PathArguments::None)
                {
                    let ident = clean_ident(&tp.path.segments[0].ident);
                    if let Some(&(_, bidx)) = item.env.iter().find(|(k, _)| *k == ident) {
                        let bound = bound_arena[bidx].clone();
                        let child = nodes.len();
                        nodes.push(FlatTy::Leaf);
                        nodes[slot] = FlatTy::Passthrough(child);
                        stack.push(TypeWorkItem {
                            slot: child,
                            ty: bound.ty,
                            crate_name: bound.crate_name,
                            mod_path: bound.mod_path,
                            env: bound.outer_env,
                            active_aliases: bound.outer_active_aliases,
                        });
                        continue;
                    }
                    if ident == "bool" {
                        nodes[slot] = FlatTy::Bool;
                        continue;
                    }
                }

                let Some(last_seg) = tp.path.segments.last() else {
                    nodes[slot] = FlatTy::Leaf;
                    continue;
                };
                let last_ident = clean_ident(&last_seg.ident);
                if is_zero_depth_marker_ident(&last_ident) {
                    nodes[slot] = FlatTy::Leaf;
                    continue;
                }

                let mut last_seg_type_args: Vec<Type> = Vec::new();
                match &last_seg.arguments {
                    PathArguments::AngleBracketed(ab) => {
                        for ga in &ab.args {
                            match ga {
                                GenericArgument::Type(t) => last_seg_type_args.push(t.clone()),
                                GenericArgument::AssocType(at) => {
                                    last_seg_type_args.push(at.ty.clone())
                                }
                                _ => {}
                            }
                        }
                    }
                    PathArguments::Parenthesized(pa) => {
                        for t in &pa.inputs {
                            last_seg_type_args.push(t.clone());
                        }
                        if let ReturnType::Type(_, rty) = &pa.output {
                            last_seg_type_args.push((**rty).clone());
                        }
                    }
                    PathArguments::None => {}
                }

                if matches!(last_ident.as_str(), "DetHashMap" | "DetHashSet")
                    && tp.qself.is_none()
                    && !last_seg_type_args.is_empty()
                {
                    let mut children = Vec::with_capacity(last_seg_type_args.len());
                    let mut sub_work = Vec::with_capacity(last_seg_type_args.len());
                    for arg_ty in last_seg_type_args {
                        let child = nodes.len();
                        nodes.push(FlatTy::Leaf);
                        children.push(child);
                        sub_work.push(TypeWorkItem {
                            slot: child,
                            ty: arg_ty,
                            crate_name: item.crate_name.clone(),
                            mod_path: item.mod_path.clone(),
                            env: item.env.clone(),
                            active_aliases: item.active_aliases.clone(),
                        });
                    }
                    nodes[slot] = FlatTy::Constructor(children);
                    for w in sub_work.into_iter().rev() {
                        stack.push(w);
                    }
                    continue;
                }

                // 2. Scoped `type` alias / transparent 1-field nested-container expansion.
                if tp.qself.is_none() && item.active_aliases.len() < 32 {
                    let segs: Vec<String> = tp
                        .path
                        .segments
                        .iter()
                        .map(|s| clean_ident(&s.ident))
                        .collect();
                    if let Some(aidx) = lookup_scoped_alias_in_pool(
                        pool,
                        &item.crate_name,
                        &item.mod_path,
                        &segs,
                        require_active_wrappers,
                    ) && !item.active_aliases.contains(&aidx)
                    {
                        let adef = &pool.defs[aidx];
                        let mut next_active = item.active_aliases.clone();
                        next_active.push(aidx);

                        let mut new_env = Vec::new();
                        for (p_idx, (p_name, default_opt)) in adef.type_params.iter().enumerate() {
                            if let Some(arg_ty) = last_seg_type_args.get(p_idx) {
                                let bidx = bound_arena.len();
                                bound_arena.push(BoundType {
                                    ty: arg_ty.clone(),
                                    crate_name: item.crate_name.clone(),
                                    mod_path: item.mod_path.clone(),
                                    outer_env: item.env.clone(),
                                    outer_active_aliases: item.active_aliases.clone(),
                                });
                                new_env.push((p_name.clone(), bidx));
                            } else if let Some(def_ty) = default_opt {
                                let bidx = bound_arena.len();
                                bound_arena.push(BoundType {
                                    ty: def_ty.clone(),
                                    crate_name: adef.crate_name.clone(),
                                    mod_path: adef.mod_path.clone(),
                                    outer_env: new_env.clone(),
                                    outer_active_aliases: next_active.clone(),
                                });
                                new_env.push((p_name.clone(), bidx));
                            }
                        }

                        let child = nodes.len();
                        nodes.push(FlatTy::Leaf);
                        nodes[slot] = FlatTy::Passthrough(child);
                        stack.push(TypeWorkItem {
                            slot: child,
                            ty: adef.target.clone(),
                            crate_name: adef.crate_name.clone(),
                            mod_path: adef.mod_path.clone(),
                            env: new_env,
                            active_aliases: next_active,
                        });
                        continue;
                    }
                }

                // 3. General `Path` type constructor.
                let mut all_type_args: Vec<Type> = Vec::new();
                if let Some(qs) = tp.qself {
                    all_type_args.push(*qs.ty);
                }
                for seg in tp.path.segments {
                    match seg.arguments {
                        PathArguments::AngleBracketed(ab) => {
                            for ga in ab.args {
                                match ga {
                                    GenericArgument::Type(t) => all_type_args.push(t),
                                    GenericArgument::AssocType(at) => all_type_args.push(at.ty),
                                    _ => {}
                                }
                            }
                        }
                        PathArguments::Parenthesized(pa) => {
                            for t in pa.inputs {
                                all_type_args.push(t);
                            }
                            if let ReturnType::Type(_, rty) = pa.output {
                                all_type_args.push(*rty);
                            }
                        }
                        PathArguments::None => {}
                    }
                }

                if all_type_args.is_empty() {
                    nodes[slot] = FlatTy::Leaf;
                } else {
                    let mut children = Vec::with_capacity(all_type_args.len());
                    let mut sub_work = Vec::with_capacity(all_type_args.len());
                    for arg_ty in all_type_args {
                        let child = nodes.len();
                        nodes.push(FlatTy::Leaf);
                        children.push(child);
                        sub_work.push(TypeWorkItem {
                            slot: child,
                            ty: arg_ty,
                            crate_name: item.crate_name.clone(),
                            mod_path: item.mod_path.clone(),
                            env: item.env.clone(),
                            active_aliases: item.active_aliases.clone(),
                        });
                    }
                    nodes[slot] = FlatTy::Constructor(children);
                    for w in sub_work.into_iter().rev() {
                        stack.push(w);
                    }
                }
            }
            _ => {
                nodes[slot] = FlatTy::Leaf;
            }
        }
    }

    // Reverse topological fold propagating both `depths` and `is_bool` (through `&T`, `(T)`,
    // generic params, and `type` aliases, while nominal `struct Flag(bool)` stays `Leaf`).
    let mut depths = vec![0usize; nodes.len()];
    let mut is_bool = vec![false; nodes.len()];
    let mut banned_tuple_reason: Option<String> = None;

    for idx in (0..nodes.len()).rev() {
        match &nodes[idx] {
            FlatTy::Leaf => {
                depths[idx] = 0;
            }
            FlatTy::Bool => {
                depths[idx] = 0;
                is_bool[idx] = true;
            }
            FlatTy::Passthrough(c) => {
                depths[idx] = depths[*c];
                is_bool[idx] = is_bool[*c];
            }
            FlatTy::MaxGroup(cs) => {
                depths[idx] = cs.iter().map(|&c| depths[c]).max().unwrap_or(0);
            }
            FlatTy::Constructor(cs) => {
                depths[idx] = if cs.is_empty() {
                    0
                } else {
                    1 + cs.iter().map(|&c| depths[c]).max().unwrap_or(0)
                };
            }
            FlatTy::Tuple(elems) => {
                if elems.is_empty() {
                    depths[idx] = 0;
                } else {
                    let elem_reason = if elems.len() >= 3 {
                        Some(format!("{}-element tuple", elems.len()))
                    } else if elems.len() >= 2 && elems.iter().any(|&c| is_bool[c]) {
                        Some(format!("{}-element bool-carrying tuple", elems.len()))
                    } else {
                        None
                    };
                    if let Some(r) = elem_reason {
                        // Keep the widest/most severe tuple violation on this type site.
                        let replace = match &banned_tuple_reason {
                            None => true,
                            Some(prev) => r > *prev,
                        };
                        if replace {
                            banned_tuple_reason = Some(r);
                        }
                    }
                    depths[idx] = 1 + elems.iter().map(|&c| depths[c]).max().unwrap_or(0);
                }
            }
        }
    }

    TypeEvalResult {
        depth: depths[0],
        banned_tuple_reason,
    }
}

#[cfg(test)]
pub fn eval_standalone_type_str(src_ty: &str) -> TypeEvalResult {
    let parsed: Type = syn::parse_str(src_ty).expect("parse type string");
    let empty_pool = GlobalAliasPool {
        defs: Vec::new(),
        active_alias: Vec::new(),
        by_crate: BTreeMap::new(),
    };
    evaluate_type_iterative(&parsed, "test-crate", &[], &empty_pool, true)
}

fn extract_collection_key_type(
    root_ty: &Type,
    crate_name: &str,
    mod_path: &[String],
    pool: &GlobalAliasPool,
) -> Option<String> {
    let mut cur = root_ty.clone();
    let mut cur_crate = crate_name.to_owned();
    let mut cur_mod = mod_path.to_vec();
    let mut visited_aliases = Vec::new();

    for _ in 0..16 {
        match cur {
            Type::Paren(p) => cur = *p.elem,
            Type::Group(g) => cur = *g.elem,
            Type::Reference(r) => cur = *r.elem,
            Type::Path(tp) if tp.qself.is_none() => {
                let last_seg = tp.path.segments.last()?;
                let last_ident = clean_ident(&last_seg.ident);
                let mut type_args = Vec::new();
                if let PathArguments::AngleBracketed(ab) = &last_seg.arguments {
                    for ga in &ab.args {
                        if let GenericArgument::Type(t) = ga {
                            type_args.push(t.clone());
                        }
                    }
                }
                if is_keyed_collection_ident(&last_ident) {
                    return type_args.first().map(format_type);
                }
                if is_transparent_field_wrapper_ident(&last_ident) && type_args.len() == 1 {
                    cur = type_args.into_iter().next()?;
                    continue;
                }
                let segs: Vec<String> = tp
                    .path
                    .segments
                    .iter()
                    .map(|s| clean_ident(&s.ident))
                    .collect();
                if let Some(aidx) =
                    lookup_scoped_alias_in_pool(pool, &cur_crate, &cur_mod, &segs, true)
                    && !visited_aliases.contains(&aidx)
                {
                    visited_aliases.push(aidx);
                    let adef = &pool.defs[aidx];
                    if adef.type_params.is_empty() {
                        cur = adef.target.clone();
                        cur_crate = adef.crate_name.clone();
                        cur_mod = adef.mod_path.clone();
                        continue;
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

// ============================================================================
// Iterative Function/Expr Body Scanner (`for _ in 0..N`, Sentinels, Nested Items)
// ============================================================================

struct BodyScanHits<'a> {
    bounded_loops: Vec<(usize, String)>,
    sentinels: Vec<(usize, String)>,
    nested_items: Vec<&'a Item>,
}

fn unused_wildcard_pat(mut pat: &Pat, body: &Block) -> Option<String> {
    loop {
        match pat {
            Pat::Paren(p) => pat = &p.pat,
            Pat::Type(pt) => pat = &pt.pat,
            Pat::Wild(_) => return Some("_".to_owned()),
            Pat::Ident(pi) => {
                let id = clean_ident(&pi.ident);
                if id.starts_with('_') && !tokens_mention_ident(body.to_token_stream(), &id) {
                    return Some(id);
                }
                return None;
            }
            _ => return None,
        }
    }
}

fn is_bounded_range_iter_expr(mut expr: &Expr) -> Option<String> {
    loop {
        match expr {
            Expr::Paren(p) => expr = &p.expr,
            Expr::Group(g) => expr = &g.expr,
            Expr::MethodCall(mc) if mc.args.is_empty() && clean_ident(&mc.method) == "rev" => {
                expr = &mc.receiver;
            }
            Expr::Range(r) if r.start.is_some() && r.end.is_some() => {
                return Some(tokens_to_compact_string(r.to_token_stream()));
            }
            _ => return None,
        }
    }
}

fn classify_sentinel_expr(expr: &Expr) -> Option<(usize, String)> {
    match expr {
        Expr::Path(ep) if ep.qself.is_none() && ep.path.segments.len() == 2 => {
            let s0 = clean_ident(&ep.path.segments[0].ident);
            let s1 = clean_ident(&ep.path.segments[1].ident);
            if s1 == "MAX" && matches!(s0.as_str(), "u32" | "u16" | "usize" | "u64") {
                return Some((ep.span().start().line, format!("{s0}::MAX")));
            }
            None
        }
        Expr::Lit(el) => {
            if let Lit::Int(li) = &el.lit {
                let raw = li.token().to_string();
                let lower = raw.to_ascii_lowercase();
                let hex_digits: String = lower
                    .strip_prefix("0x")
                    .unwrap_or("")
                    .chars()
                    .take_while(|c| c.is_ascii_hexdigit() || *c == '_')
                    .filter(|&c| c != '_')
                    .collect();
                if matches!(hex_digits.as_str(), "ffff" | "ffffffff") {
                    return Some((li.span().start().line, raw));
                }
            }
            None
        }
        _ => None,
    }
}

fn scan_expr_or_block_iterative<'a>(
    root_block: Option<&'a Block>,
    root_expr: Option<&'a Expr>,
) -> BodyScanHits<'a> {
    enum Node<'a> {
        Block(&'a Block),
        Stmt(&'a Stmt),
        Expr(&'a Expr),
    }

    let mut hits = BodyScanHits {
        bounded_loops: Vec::new(),
        sentinels: Vec::new(),
        nested_items: Vec::new(),
    };
    let mut stack: Vec<Node<'a>> = Vec::new();
    if let Some(b) = root_block {
        stack.push(Node::Block(b));
    }
    if let Some(e) = root_expr {
        stack.push(Node::Expr(e));
    }

    while let Some(node) = stack.pop() {
        match node {
            Node::Block(b) => {
                for st in b.stmts.iter().rev() {
                    stack.push(Node::Stmt(st));
                }
            }
            Node::Stmt(st) => match st {
                Stmt::Local(loc) => {
                    if has_cfg_test_attr(&loc.attrs) {
                        continue;
                    }
                    if let Some(init) = &loc.init {
                        if let Some((_, div)) = &init.diverge {
                            stack.push(Node::Expr(div));
                        }
                        stack.push(Node::Expr(&init.expr));
                    }
                }
                Stmt::Item(it) => {
                    if !has_cfg_test_attr(item_attrs(it)) {
                        hits.nested_items.push(it);
                    }
                }
                Stmt::Expr(e, _) => stack.push(Node::Expr(e)),
                Stmt::Macro(sm) => {
                    if !has_cfg_test_attr(&sm.attrs) {
                        hits.sentinels
                            .extend(scan_tokens_for_sentinels(sm.mac.tokens.clone()));
                    }
                }
            },
            Node::Expr(expr) => {
                if let Some(s) = classify_sentinel_expr(expr) {
                    hits.sentinels.push(s);
                }
                match expr {
                    Expr::Macro(em) => {
                        if !has_cfg_test_attr(&em.attrs) {
                            hits.sentinels
                                .extend(scan_tokens_for_sentinels(em.mac.tokens.clone()));
                        }
                    }
                    Expr::ForLoop(fl) => {
                        if has_cfg_test_attr(&fl.attrs) {
                            continue;
                        }
                        if let (Some(pat_s), Some(rng_s)) = (
                            unused_wildcard_pat(&fl.pat, &fl.body),
                            is_bounded_range_iter_expr(&fl.expr),
                        ) {
                            hits.bounded_loops.push((
                                fl.for_token.span.start().line,
                                format!("for {pat_s} in {rng_s}"),
                            ));
                        }
                        stack.push(Node::Block(&fl.body));
                        stack.push(Node::Expr(&fl.expr));
                    }
                    Expr::Array(x) => {
                        for e in x.elems.iter().rev() {
                            stack.push(Node::Expr(e));
                        }
                    }
                    Expr::Assign(x) => {
                        stack.push(Node::Expr(&x.right));
                        stack.push(Node::Expr(&x.left));
                    }
                    Expr::Async(x) => stack.push(Node::Block(&x.block)),
                    Expr::Await(x) => stack.push(Node::Expr(&x.base)),
                    Expr::Binary(x) => {
                        stack.push(Node::Expr(&x.right));
                        stack.push(Node::Expr(&x.left));
                    }
                    Expr::Block(x) => {
                        if !has_cfg_test_attr(&x.attrs) {
                            stack.push(Node::Block(&x.block));
                        }
                    }
                    Expr::Break(x) => {
                        if let Some(e) = &x.expr {
                            stack.push(Node::Expr(e));
                        }
                    }
                    Expr::Call(x) => {
                        for a in x.args.iter().rev() {
                            stack.push(Node::Expr(a));
                        }
                        stack.push(Node::Expr(&x.func));
                    }
                    Expr::Cast(x) => stack.push(Node::Expr(&x.expr)),
                    Expr::Closure(x) => stack.push(Node::Expr(&x.body)),
                    Expr::Const(x) => stack.push(Node::Block(&x.block)),
                    Expr::Field(x) => stack.push(Node::Expr(&x.base)),
                    Expr::Group(x) => stack.push(Node::Expr(&x.expr)),
                    Expr::If(x) => {
                        if let Some((_, eb)) = &x.else_branch {
                            stack.push(Node::Expr(eb));
                        }
                        stack.push(Node::Block(&x.then_branch));
                        stack.push(Node::Expr(&x.cond));
                    }
                    Expr::Index(x) => {
                        stack.push(Node::Expr(&x.index));
                        stack.push(Node::Expr(&x.expr));
                    }
                    Expr::Let(x) => stack.push(Node::Expr(&x.expr)),
                    Expr::Loop(x) => stack.push(Node::Block(&x.body)),
                    Expr::Match(x) => {
                        for arm in x.arms.iter().rev() {
                            if has_cfg_test_attr(&arm.attrs) {
                                continue;
                            }
                            stack.push(Node::Expr(&arm.body));
                            if let Some((_, g)) = &arm.guard {
                                stack.push(Node::Expr(g));
                            }
                        }
                        stack.push(Node::Expr(&x.expr));
                    }
                    Expr::MethodCall(x) => {
                        for a in x.args.iter().rev() {
                            stack.push(Node::Expr(a));
                        }
                        stack.push(Node::Expr(&x.receiver));
                    }
                    Expr::Paren(x) => stack.push(Node::Expr(&x.expr)),
                    Expr::Range(x) => {
                        if let Some(e) = &x.end {
                            stack.push(Node::Expr(e));
                        }
                        if let Some(s) = &x.start {
                            stack.push(Node::Expr(s));
                        }
                    }
                    Expr::RawAddr(x) => stack.push(Node::Expr(&x.expr)),
                    Expr::Reference(x) => stack.push(Node::Expr(&x.expr)),
                    Expr::Repeat(x) => {
                        stack.push(Node::Expr(&x.len));
                        stack.push(Node::Expr(&x.expr));
                    }
                    Expr::Return(x) => {
                        if let Some(e) = &x.expr {
                            stack.push(Node::Expr(e));
                        }
                    }
                    Expr::Struct(x) => {
                        if let Some(r) = &x.rest {
                            stack.push(Node::Expr(r));
                        }
                        for f in x.fields.iter().rev() {
                            stack.push(Node::Expr(&f.expr));
                        }
                    }
                    Expr::Try(x) => stack.push(Node::Expr(&x.expr)),
                    Expr::TryBlock(x) => stack.push(Node::Block(&x.block)),
                    Expr::Tuple(x) => {
                        for e in x.elems.iter().rev() {
                            stack.push(Node::Expr(e));
                        }
                    }
                    Expr::Unary(x) => stack.push(Node::Expr(&x.expr)),
                    Expr::Unsafe(x) => stack.push(Node::Block(&x.block)),
                    Expr::While(x) => {
                        stack.push(Node::Block(&x.body));
                        stack.push(Node::Expr(&x.cond));
                    }
                    Expr::Yield(x) => {
                        if let Some(e) = &x.expr {
                            stack.push(Node::Expr(e));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    hits
}

// ============================================================================
// Transitive Reachable `pub` Surface Resolver
// ============================================================================

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct UseVisitKey {
    exporting_pub_prefix: Vec<String>,
    cur_mod: Vec<String>,
    segs: Vec<String>,
    exported_name: Option<String>,
    is_glob: bool,
}

fn resolve_use_segments_in_crate(
    from_mod: &[String],
    segs: &[String],
) -> Option<(Vec<String>, Option<String>)> {
    if segs.is_empty() {
        return None;
    }
    let mut cur: Vec<String> = from_mod.to_vec();
    let mut idx = 0usize;
    if segs[0] == "crate" {
        cur.clear();
        idx = 1;
    } else if segs[0] == "self" {
        idx = 1;
    } else if segs[0] == "super" {
        while idx < segs.len() && segs[idx] == "super" {
            cur.pop();
            idx += 1;
        }
    }
    if idx >= segs.len() {
        return Some((cur, None));
    }
    let tail = &segs[idx..];
    if tail.len() == 1 {
        Some((cur, Some(tail[0].clone())))
    } else {
        for s in &tail[..tail.len() - 1] {
            cur.push(s.clone());
        }
        Some((cur, tail.last().cloned()))
    }
}

fn resolve_transitive_pub_surface(
    crate_name: &str,
    cdata: &CrateAstData,
) -> (TransitivePubCounts, Vec<PubSurfaceRow>) {
    let mut reachable_defs: BTreeMap<(Vec<String>, DefKind, String), (String, DefinedItem)> =
        BTreeMap::new();
    let mut reachable_mods: BTreeMap<Vec<String>, (String, usize)> = BTreeMap::new();
    let mut ext_reexports: BTreeMap<String, (String, usize, String)> = BTreeMap::new();

    for (mod_path, mscope) in &cdata.modules {
        if mscope.is_pub_mod_reachable {
            for (child, &line) in &mscope.pub_child_mods {
                let mut child_path = mod_path.clone();
                child_path.push(child.clone());
                reachable_mods.insert(child_path, (mscope.file_rel.clone(), line));
            }
            for def in &mscope.defs {
                if def.vis_is_pub {
                    let pub_path = if mod_path.is_empty() {
                        def.name.clone()
                    } else {
                        format!("{}::{}", mod_path.join("::"), def.name)
                    };
                    reachable_defs
                        .entry((mod_path.clone(), def.kind, def.name.clone()))
                        .or_insert_with(|| (pub_path, def.clone()));
                }
            }
        } else {
            for def in &mscope.defs {
                if def.vis_is_pub && def.detail.starts_with("#[macro_export]") {
                    reachable_defs
                        .entry((mod_path.clone(), def.kind, def.name.clone()))
                        .or_insert_with(|| (def.name.clone(), def.clone()));
                }
            }
        }
    }

    struct UseResolveTask {
        exporting_pub_prefix: Vec<String>,
        cur_mod: Vec<String>,
        segs: Vec<String>,
        exported_name: Option<String>,
        is_glob: bool,
        origin_file: String,
        origin_line: usize,
    }

    let mut queue: Vec<UseResolveTask> = Vec::new();
    for (mod_path, mscope) in &cdata.modules {
        if !mscope.is_pub_mod_reachable {
            continue;
        }
        for u in &mscope.uses {
            if !u.vis_is_pub {
                continue;
            }
            queue.push(UseResolveTask {
                exporting_pub_prefix: mod_path.clone(),
                cur_mod: mod_path.clone(),
                segs: u.segments.clone(),
                exported_name: u.bound_name.clone(),
                is_glob: u.is_glob,
                origin_file: mscope.file_rel.clone(),
                origin_line: u.line,
            });
        }
    }

    let mut visited_tasks: BTreeSet<UseVisitKey> = BTreeSet::new();

    while let Some(task) = queue.pop() {
        let visit_key = UseVisitKey {
            exporting_pub_prefix: task.exporting_pub_prefix.clone(),
            cur_mod: task.cur_mod.clone(),
            segs: task.segs.clone(),
            exported_name: task.exported_name.clone(),
            is_glob: task.is_glob,
        };
        if !visited_tasks.insert(visit_key) {
            continue;
        }

        // Expand locally imported module alias (`use crate::b::sub; pub use sub::Foo;`).
        if task.segs.len() >= 2 {
            let first = &task.segs[0];
            let is_local_kw = matches!(first.as_str(), "crate" | "self" | "super");
            let is_child_mod = !is_local_kw && {
                let mut cand = task.cur_mod.clone();
                cand.push(first.clone());
                cdata.modules.contains_key(&cand)
            };
            if !is_local_kw
                && !is_child_mod
                && let Some(ms) = cdata.modules.get(&task.cur_mod)
                && let Some(imp_prefix) = ms.import_map.get(first)
            {
                let mut spliced = imp_prefix.clone();
                spliced.extend_from_slice(&task.segs[1..]);
                queue.push(UseResolveTask {
                    segs: spliced,
                    ..task
                });
                continue;
            }
        }

        if let Some(first) = task.segs.first() {
            let norm_first = first.replace('_', "-");
            let is_local_kw = matches!(first.as_str(), "crate" | "self" | "super");
            let is_child_mod_or_local = !is_local_kw
                && cdata.modules.get(&task.cur_mod).is_some_and(|ms| {
                    let mut cand_child = task.cur_mod.clone();
                    cand_child.push(first.clone());
                    cdata.modules.contains_key(&cand_child)
                        || ms.defs.iter().any(|d| d.name == *first)
                        || ms.import_map.contains_key(first)
                });
            let is_top_mod = !is_local_kw && cdata.modules.contains_key(&vec![first.clone()]);

            if !is_local_kw && !is_child_mod_or_local && !is_top_mod && norm_first != crate_name {
                let leaf_label = if task.is_glob {
                    format!("{}::*", task.segs.join("::"))
                } else {
                    task.exported_name
                        .clone()
                        .unwrap_or_else(|| task.segs.join("::"))
                };
                let pub_path = if task.exporting_pub_prefix.is_empty() {
                    leaf_label
                } else {
                    format!("{}::{leaf_label}", task.exporting_pub_prefix.join("::"))
                };
                ext_reexports.entry(pub_path).or_insert_with(|| {
                    (
                        task.origin_file.clone(),
                        task.origin_line,
                        format!("pub use {}", task.segs.join("::")),
                    )
                });
                continue;
            }
        }

        let Some((target_mod, item_opt)) = resolve_use_segments_in_crate(&task.cur_mod, &task.segs)
        else {
            continue;
        };

        if task.is_glob {
            let mut glob_mod = target_mod;
            if let Some(last) = item_opt {
                glob_mod.push(last);
            }
            if glob_mod.iter().any(|s| s == "generated") {
                let pub_path = if task.exporting_pub_prefix.is_empty() {
                    "generated::*".to_owned()
                } else {
                    format!("{}::generated::*", task.exporting_pub_prefix.join("::"))
                };
                ext_reexports.entry(pub_path).or_insert_with(|| {
                    (
                        task.origin_file.clone(),
                        task.origin_line,
                        format!("pub use {}::*", glob_mod.join("::")),
                    )
                });
                continue;
            }
            if let Some(ms) = cdata.modules.get(&glob_mod) {
                // Only `pub` items inside a glob-exported or module-reexported scope become
                // publicly reachable — never `pub(crate)` or `pub(super)`!
                for def in &ms.defs {
                    if def.vis_is_pub {
                        let pub_path = if task.exporting_pub_prefix.is_empty() {
                            def.name.clone()
                        } else {
                            format!("{}::{}", task.exporting_pub_prefix.join("::"), def.name)
                        };
                        reachable_defs
                            .entry((glob_mod.clone(), def.kind, def.name.clone()))
                            .or_insert_with(|| (pub_path, def.clone()));
                    }
                }
                // Follow nested `pub mod` children inside re-exported modules (`pub use imp::api;`).
                for (child_mod, &line) in &ms.pub_child_mods {
                    let mut exp_child_prefix = task.exporting_pub_prefix.clone();
                    exp_child_prefix.push(child_mod.clone());
                    reachable_mods
                        .entry(exp_child_prefix.clone())
                        .or_insert((ms.file_rel.clone(), line));
                    let mut target_child_mod = glob_mod.clone();
                    target_child_mod.push(child_mod.clone());
                    queue.push(UseResolveTask {
                        exporting_pub_prefix: exp_child_prefix,
                        cur_mod: target_child_mod,
                        segs: vec!["self".to_owned()],
                        exported_name: None,
                        is_glob: true,
                        origin_file: ms.file_rel.clone(),
                        origin_line: line,
                    });
                }
                for sub_u in &ms.uses {
                    if sub_u.vis_is_pub {
                        queue.push(UseResolveTask {
                            exporting_pub_prefix: task.exporting_pub_prefix.clone(),
                            cur_mod: glob_mod.clone(),
                            segs: sub_u.segments.clone(),
                            exported_name: sub_u.bound_name.clone(),
                            is_glob: sub_u.is_glob,
                            origin_file: task.origin_file.clone(),
                            origin_line: task.origin_line,
                        });
                    }
                }
            }
            continue;
        }

        let Some(target_item) = item_opt else {
            if cdata.modules.contains_key(&target_mod)
                && let Some(alias) = &task.exported_name
            {
                let mut exp_path = task.exporting_pub_prefix.clone();
                exp_path.push(alias.clone());
                reachable_mods
                    .entry(exp_path.clone())
                    .or_insert((task.origin_file.clone(), task.origin_line));
                queue.push(UseResolveTask {
                    exporting_pub_prefix: exp_path,
                    cur_mod: target_mod,
                    segs: vec!["self".to_owned()],
                    exported_name: None,
                    is_glob: true,
                    origin_file: task.origin_file,
                    origin_line: task.origin_line,
                });
            }
            continue;
        };

        if target_mod.iter().any(|s| s == "generated") {
            let exported = task.exported_name.unwrap_or_else(|| target_item.clone());
            let pub_path = if task.exporting_pub_prefix.is_empty() {
                exported
            } else {
                format!("{}::{exported}", task.exporting_pub_prefix.join("::"))
            };
            ext_reexports.entry(pub_path).or_insert_with(|| {
                (
                    task.origin_file,
                    task.origin_line,
                    format!("pub use {}::{target_item}", target_mod.join("::")),
                )
            });
            continue;
        }

        let mut matched_as_mod = false;
        let mut child_mod_cand = target_mod.clone();
        child_mod_cand.push(target_item.clone());
        if cdata.modules.contains_key(&child_mod_cand) {
            matched_as_mod = true;
            let exported = task
                .exported_name
                .clone()
                .unwrap_or_else(|| target_item.clone());
            let mut exp_mod = task.exporting_pub_prefix.clone();
            exp_mod.push(exported);
            reachable_mods
                .entry(exp_mod.clone())
                .or_insert((task.origin_file.clone(), task.origin_line));
            queue.push(UseResolveTask {
                exporting_pub_prefix: exp_mod,
                cur_mod: child_mod_cand,
                segs: vec!["self".to_owned()],
                exported_name: None,
                is_glob: true,
                origin_file: task.origin_file.clone(),
                origin_line: task.origin_line,
            });
        }

        if let Some(ms) = cdata.modules.get(&target_mod) {
            let exported = task
                .exported_name
                .clone()
                .unwrap_or_else(|| target_item.clone());
            let pub_path = if task.exporting_pub_prefix.is_empty() {
                exported.clone()
            } else {
                format!("{}::{exported}", task.exporting_pub_prefix.join("::"))
            };
            let mut matched_def = false;
            for def in &ms.defs {
                if def.name == target_item {
                    matched_def = true;
                    reachable_defs
                        .entry((target_mod.clone(), def.kind, def.name.clone()))
                        .or_insert_with(|| (pub_path.clone(), def.clone()));
                }
            }
            if !matched_def && !matched_as_mod {
                if let Some(hop_segs) = ms.import_map.get(&target_item) {
                    queue.push(UseResolveTask {
                        exporting_pub_prefix: task.exporting_pub_prefix,
                        cur_mod: target_mod,
                        segs: hop_segs.clone(),
                        exported_name: Some(exported),
                        is_glob: false,
                        origin_file: task.origin_file,
                        origin_line: task.origin_line,
                    });
                } else {
                    // Check glob imports inside `target_mod`; if still unresolved (e.g. unusual
                    // macro-generated item), record in `ext_reexports` so zero `pub use` vanishes!
                    let mut queued_glob = false;
                    for g_segs in &ms.glob_imports {
                        let g_mod = step_relative_mod_prefix(&target_mod, g_segs);
                        if g_mod.iter().any(|s| s == "generated")
                            || cdata.modules.contains_key(&g_mod)
                        {
                            queued_glob = true;
                            let mut next_segs = vec!["crate".to_owned()];
                            next_segs.extend(g_mod);
                            next_segs.push(target_item.clone());
                            queue.push(UseResolveTask {
                                exporting_pub_prefix: task.exporting_pub_prefix.clone(),
                                cur_mod: target_mod.clone(),
                                segs: next_segs,
                                exported_name: Some(exported.clone()),
                                is_glob: false,
                                origin_file: task.origin_file.clone(),
                                origin_line: task.origin_line,
                            });
                        }
                    }
                    if !queued_glob {
                        ext_reexports.entry(pub_path).or_insert_with(|| {
                            (
                                task.origin_file,
                                task.origin_line,
                                format!("pub use {}::{target_item}", target_mod.join("::")),
                            )
                        });
                    }
                }
            }
        }
    }

    // Canonical `(def_mod_path, type_name) -> public_path` map for inherent `pub` items.
    let mut reachable_types_by_def: BTreeMap<(Vec<String>, String), String> = BTreeMap::new();
    for ((def_mod, kind, name), (pub_path, _)) in &reachable_defs {
        if *kind == DefKind::Type {
            reachable_types_by_def
                .entry((def_mod.clone(), name.clone()))
                .or_insert_with(|| pub_path.clone());
        }
    }

    let mut rows: Vec<PubSurfaceRow> = Vec::new();
    let mut counts = TransitivePubCounts {
        pub_mods: reachable_mods.len(),
        pub_ext_reexports: ext_reexports.len(),
        ..TransitivePubCounts::default()
    };

    for (mod_path, (file, line)) in &reachable_mods {
        rows.push(PubSurfaceRow {
            kind: "mod",
            public_path: mod_path.join("::"),
            file: file.clone(),
            line: *line,
            detail: format!("pub mod {}", mod_path.last().map_or("", String::as_str)),
        });
    }

    for (pub_path, def) in reachable_defs.values() {
        match def.kind {
            DefKind::Type => counts.pub_types += 1,
            DefKind::Trait => counts.pub_traits += 1,
            DefKind::Fn => counts.pub_fns += 1,
            DefKind::TypeAlias => counts.pub_type_aliases += 1,
            DefKind::Value => counts.pub_values += 1,
        }
        rows.push(PubSurfaceRow {
            kind: def.kind.label(),
            public_path: pub_path.clone(),
            file: def.file.clone(),
            line: def.line,
            detail: def.detail.clone(),
        });
    }

    let mut seen_inherent: BTreeSet<(Vec<String>, String, DefKind, String)> = BTreeSet::new();
    for inh in &cdata.inherent_pub_items {
        let Some((def_mod, type_name, _)) = resolve_nominal_def_in_crate(
            cdata,
            crate_name,
            &inh.impl_mod_path,
            &inh.self_path_segs,
            DefKind::Type,
        ) else {
            continue;
        };
        if let Some(owner_pub_path) =
            reachable_types_by_def.get(&(def_mod.clone(), type_name.clone()))
            && seen_inherent.insert((def_mod, type_name, inh.kind, inh.member_name.clone()))
        {
            match inh.kind {
                DefKind::Fn => counts.pub_fns += 1,
                DefKind::TypeAlias => counts.pub_type_aliases += 1,
                DefKind::Value => counts.pub_values += 1,
                DefKind::Type | DefKind::Trait => {}
            }
            rows.push(PubSurfaceRow {
                kind: match inh.kind {
                    DefKind::Fn => "method",
                    _ => inh.kind.label(),
                },
                public_path: format!("{owner_pub_path}::{}", inh.member_name),
                file: inh.file.clone(),
                line: inh.line,
                detail: inh.detail.clone(),
            });
        }
    }

    for (pub_path, (file, line, detail)) in &ext_reexports {
        rows.push(PubSurfaceRow {
            kind: "reexport",
            public_path: pub_path.clone(),
            file: file.clone(),
            line: *line,
            detail: detail.clone(),
        });
    }

    rows.sort_by(|a, b| {
        a.public_path
            .cmp(&b.public_path)
            .then(a.kind.cmp(b.kind))
            .then(a.file.cmp(&b.file))
            .then(a.line.cmp(&b.line))
    });

    (counts, rows)
}

// ============================================================================
// Item, Generics, Signature & Review Trigger Scanning
// ============================================================================

fn classify_error_or_status_name(name: &str) -> Option<&'static str> {
    if name.contains("Error") || name.ends_with("Err") {
        Some("error")
    } else if name.contains("Status")
        || name.contains("Completion")
        || name.contains("Outcome")
        || name.contains("Quality")
        || name.contains("Diagnostic")
        || name.contains("Fallback")
        || name.contains("Budget")
    {
        Some("degradation_or_status")
    } else {
        None
    }
}

struct TypeSiteCheck<'a> {
    crate_name: &'a str,
    mod_path: &'a [String],
    file_rel: &'a str,
    key: String,
    line: usize,
    ty: &'a Type,
    check_boundary_tuple: bool,
}

fn record_type_site_check(
    site: TypeSiteCheck<'_>,
    pool: &GlobalAliasPool,
    report: &mut CrateAuditReport,
    baseline: &mut StructuralBaseline,
) {
    let eval = evaluate_type_iterative(site.ty, site.crate_name, site.mod_path, pool, true);
    if eval.depth > 3 {
        let written = format_type(site.ty);
        let prev = baseline
            .type_depth_gt_3
            .entry(site.key.clone())
            .or_insert(0);
        if eval.depth > *prev {
            *prev = eval.depth;
        }
        report.type_depth_violations.push(TypeDepthViolation {
            key: site.key.clone(),
            file: site.file_rel.to_owned(),
            line: site.line,
            depth: eval.depth,
            written_ty: written,
        });
    }
    if site.check_boundary_tuple
        && let Some(reason) = eval.banned_tuple_reason
    {
        let written = format_type(site.ty);
        baseline
            .boundary_tuple_violations
            .entry(site.key.clone())
            .or_insert_with(|| reason.clone());
        report.tuple_violations.push(TupleViolation {
            key: site.key,
            file: site.file_rel.to_owned(),
            line: site.line,
            tuple_reason: reason,
            written_ty: written,
        });
    }
}

struct ItemScanEnv<'a> {
    crate_name: &'a str,
    mod_path: &'a [String],
    file_rel: &'a str,
    pool: &'a GlobalAliasPool,
}

fn scan_trait_bound_types(
    env: &ItemScanEnv<'_>,
    key_prefix: &str,
    bounds: &syn::punctuated::Punctuated<TypeParamBound, syn::Token![+]>,
    check_boundary_tuple: bool,
    report: &mut CrateAuditReport,
    baseline: &mut StructuralBaseline,
) {
    for (bidx, b) in bounds.iter().enumerate() {
        let TypeParamBound::Trait(tb) = b else {
            continue;
        };
        let synth_ty: Type = syn::parse_quote!(dyn #tb);
        record_type_site_check(
            TypeSiteCheck {
                crate_name: env.crate_name,
                mod_path: env.mod_path,
                file_rel: env.file_rel,
                key: format!("{key_prefix}[bound #{bidx}]"),
                line: tb.span().start().line,
                ty: &synth_ty,
                check_boundary_tuple,
            },
            env.pool,
            report,
            baseline,
        );
    }
}

fn scan_generics_types(
    env: &ItemScanEnv<'_>,
    item_key_prefix: &str,
    generics: &Generics,
    check_boundary_tuple: bool,
    report: &mut CrateAuditReport,
    baseline: &mut StructuralBaseline,
) {
    for gp in &generics.params {
        if let GenericParam::Type(tp) = gp {
            let pname = clean_ident(&tp.ident);
            if !tp.bounds.is_empty() {
                scan_trait_bound_types(
                    env,
                    &format!("{item_key_prefix}<{pname}>"),
                    &tp.bounds,
                    check_boundary_tuple,
                    report,
                    baseline,
                );
            }
            if let Some(def_ty) = &tp.default {
                record_type_site_check(
                    TypeSiteCheck {
                        crate_name: env.crate_name,
                        mod_path: env.mod_path,
                        file_rel: env.file_rel,
                        key: format!("{item_key_prefix}<{pname} default>"),
                        line: def_ty.span().start().line,
                        ty: def_ty,
                        check_boundary_tuple,
                    },
                    env.pool,
                    report,
                    baseline,
                );
            }
        }
    }
    if let Some(wc) = &generics.where_clause {
        for (widx, pred) in wc.predicates.iter().enumerate() {
            if let WherePredicate::Type(pt) = pred {
                record_type_site_check(
                    TypeSiteCheck {
                        crate_name: env.crate_name,
                        mod_path: env.mod_path,
                        file_rel: env.file_rel,
                        key: format!("{item_key_prefix}[where #{widx} target]"),
                        line: pt.bounded_ty.span().start().line,
                        ty: &pt.bounded_ty,
                        check_boundary_tuple,
                    },
                    env.pool,
                    report,
                    baseline,
                );
                scan_trait_bound_types(
                    env,
                    &format!("{item_key_prefix}[where #{widx}]"),
                    &pt.bounds,
                    check_boundary_tuple,
                    report,
                    baseline,
                );
            }
        }
    }
}

fn scan_signature_types(
    env: &ItemScanEnv<'_>,
    fn_key_prefix: &str,
    sig: &Signature,
    is_boundary_fn: bool,
    report: &mut CrateAuditReport,
    baseline: &mut StructuralBaseline,
) {
    scan_generics_types(
        env,
        fn_key_prefix,
        &sig.generics,
        is_boundary_fn,
        report,
        baseline,
    );
    for (idx, arg) in sig.inputs.iter().enumerate() {
        match arg {
            FnArg::Receiver(rcv) => {
                if rcv.colon_token.is_some() {
                    record_type_site_check(
                        TypeSiteCheck {
                            crate_name: env.crate_name,
                            mod_path: env.mod_path,
                            file_rel: env.file_rel,
                            key: format!("{fn_key_prefix}(param #{idx} self)"),
                            line: rcv.ty.span().start().line,
                            ty: &rcv.ty,
                            check_boundary_tuple: is_boundary_fn,
                        },
                        env.pool,
                        report,
                        baseline,
                    );
                }
            }
            FnArg::Typed(pt) => {
                let pat_s = format_pat(&pt.pat);
                record_type_site_check(
                    TypeSiteCheck {
                        crate_name: env.crate_name,
                        mod_path: env.mod_path,
                        file_rel: env.file_rel,
                        key: format!("{fn_key_prefix}(param #{idx} {pat_s})"),
                        line: pt.ty.span().start().line,
                        ty: &pt.ty,
                        check_boundary_tuple: is_boundary_fn,
                    },
                    env.pool,
                    report,
                    baseline,
                );
            }
        }
    }
    if let ReturnType::Type(_, rty) = &sig.output {
        record_type_site_check(
            TypeSiteCheck {
                crate_name: env.crate_name,
                mod_path: env.mod_path,
                file_rel: env.file_rel,
                key: format!("{fn_key_prefix} -> return"),
                line: rty.span().start().line,
                ty: rty,
                check_boundary_tuple: is_boundary_fn,
            },
            env.pool,
            report,
            baseline,
        );
    }
}

fn record_body_hits(
    file_rel: &str,
    enclosing_label: &str,
    hits: &BodyScanHits<'_>,
    rep: &mut CrateAuditReport,
    baseline: &mut StructuralBaseline,
) {
    if !hits.bounded_loops.is_empty() {
        let loop_key = format!("{file_rel} :: {enclosing_label}");
        *baseline
            .bounded_range_loops
            .entry(loop_key.clone())
            .or_insert(0) += hits.bounded_loops.len();
        for (line, header) in &hits.bounded_loops {
            rep.bounded_loops.push(BoundedLoopSite {
                key: loop_key.clone(),
                file: file_rel.to_owned(),
                line: *line,
                header: header.clone(),
            });
        }
    }
    for (line, tok) in &hits.sentinels {
        rep.raw_sentinels.push(SentinelSite {
            file: file_rel.to_owned(),
            line: *line,
            enclosing_item: enclosing_label.to_owned(),
            token: tok.clone(),
        });
    }
}

struct FnScanSpec<'s, 'ast> {
    file_rel: &'s str,
    is_opcode_file: bool,
    qual_fn: &'s str,
    vis_s: &'s str,
    sig: &'s Signature,
    body_opt: Option<&'ast Block>,
    span: proc_macro2::Span,
}

fn record_fn_triggers_and_body<'ast>(
    spec: FnScanSpec<'_, 'ast>,
    rep: &mut CrateAuditReport,
    baseline: &mut StructuralBaseline,
    item_stack: &mut Vec<(String, &'ast Item)>,
) {
    let sig_line = spec.sig.fn_token.span.start().line;
    if spec.sig.inputs.len() > 7 {
        rep.many_param_fns.push(ManyParamFnTrigger {
            name: spec.qual_fn.to_owned(),
            vis: spec.vis_s.to_owned(),
            file: spec.file_rel.to_owned(),
            line: sig_line,
            param_count: spec.sig.inputs.len(),
        });
    }
    if let Some(body) = spec.body_opt {
        let s_line = sig_line;
        let e_line = spec.span.end().line;
        if e_line >= s_line {
            let line_count = e_line - s_line + 1;
            if line_count > 300 {
                rep.long_fns.push(LongFnTrigger {
                    name: spec.qual_fn.to_owned(),
                    vis: spec.vis_s.to_owned(),
                    file: spec.file_rel.to_owned(),
                    start_line: s_line,
                    end_line: e_line,
                    line_count,
                    is_opcode_table: spec.is_opcode_file,
                });
            }
        }
        let hits = scan_expr_or_block_iterative(Some(body), None);
        record_body_hits(
            spec.file_rel,
            &format!("fn {}", spec.qual_fn),
            &hits,
            rep,
            baseline,
        );
        for nested in hits.nested_items.into_iter().rev() {
            item_stack.push((format!("{}::", spec.qual_fn), nested));
        }
    }
}

// ============================================================================
// Core Two-Pass Workspace & Synthetic Crate Audit Engine
// ============================================================================

#[derive(Clone)]
struct ParsedModuleItems {
    crate_name: String,
    mod_path: Vec<String>,
    file_rel: String,
    items: Vec<Item>,
}

pub struct CrateInputSource {
    pub crate_name: String,
    pub publishable_lib: bool,
    pub neutral_root: bool,
    pub root_dir: PathBuf,
    pub lib_rs_path: PathBuf,
    pub files: BTreeMap<PathBuf, String>,
}

fn audit_crate_sources(inputs: Vec<CrateInputSource>) -> WorkspaceAudit {
    let mut pool = GlobalAliasPool {
        defs: Vec::new(),
        active_alias: Vec::new(),
        by_crate: BTreeMap::new(),
    };
    let mut parsed_modules: Vec<ParsedModuleItems> = Vec::new();
    let mut crate_reports: BTreeMap<String, CrateAuditReport> = BTreeMap::new();

    for cin in &inputs {
        let raw_lib = cin
            .files
            .get(&cin.lib_rs_path)
            .unwrap_or_else(|| panic!("missing lib.rs at {}", cin.lib_rs_path.display()));
        let root_doc_summary = extract_leading_doc_summary(raw_lib);

        let mut parsed_files_cache: BTreeMap<PathBuf, (String, syn::File)> = BTreeMap::new();
        let mut cfg_test_files: BTreeSet<PathBuf> = BTreeSet::new();
        let mut cdata = CrateAstData::default();

        for (fpath, src) in &cin.files {
            let ast = syn::parse_file(src)
                .unwrap_or_else(|e| panic!("syn failed parsing {}: {e}", fpath.display()));
            if has_cfg_test_attr(&ast.attrs) {
                cfg_test_files.insert(fpath.clone());
            }
            // Pre-index crate-local `macro_rules!` templates so macro invocations appearing
            // earlier or later in the crate (`define_id!`, `define_hbc_op!`) resolve cleanly.
            let mut mstack: Vec<&[Item]> = vec![&ast.items];
            while let Some(slice) = mstack.pop() {
                for it in slice {
                    if has_cfg_test_attr(item_attrs(it)) {
                        continue;
                    }
                    match it {
                        Item::Macro(mac) => {
                            if let Some(id) = &mac.ident {
                                let mname = clean_ident(id);
                                let info =
                                    extract_macro_rules_template_info(mac.mac.tokens.clone());
                                if info.creates_parametric_pub_type
                                    || !info.fixed_pub_types.is_empty()
                                {
                                    cdata.macro_templates.insert(mname, info);
                                }
                            }
                        }
                        Item::Mod(m) => {
                            if let Some((_, inner)) = &m.content {
                                mstack.push(inner);
                            }
                        }
                        _ => {}
                    }
                }
            }
            parsed_files_cache.insert(fpath.clone(), (src.clone(), ast));
        }

        struct ModQueueEntry {
            mod_path: Vec<String>,
            file_path: PathBuf,
            is_crate_root: bool,
            inline_ancestors: Vec<String>,
            items: Vec<Item>,
            is_pub_mod_reachable: bool,
        }

        let mut visited_files: BTreeSet<PathBuf> = BTreeSet::new();
        let mut mod_queue: Vec<ModQueueEntry> = Vec::new();
        if !cfg_test_files.contains(&cin.lib_rs_path)
            && let Some((_, root_ast)) = parsed_files_cache.get(&cin.lib_rs_path)
        {
            visited_files.insert(cin.lib_rs_path.clone());
            mod_queue.push(ModQueueEntry {
                mod_path: Vec::new(),
                file_path: cin.lib_rs_path.clone(),
                is_crate_root: true,
                inline_ancestors: Vec::new(),
                items: root_ast.items.clone(),
                is_pub_mod_reachable: true,
            });
        }

        while let Some(entry) = mod_queue.pop() {
            let file_rel = entry
                .file_path
                .strip_prefix(&cin.root_dir)
                .unwrap_or(&entry.file_path)
                .to_string_lossy()
                .replace('\\', "/");

            let mut mscope = ModuleScope {
                file_rel: file_rel.clone(),
                is_pub_mod_reachable: entry.is_pub_mod_reachable,
                pub_child_mods: BTreeMap::new(),
                defs: Vec::new(),
                uses: Vec::new(),
                import_map: BTreeMap::new(),
                glob_imports: Vec::new(),
            };

            let mut child_mods_to_push: Vec<ModQueueEntry> = Vec::new();

            for item in &entry.items {
                if let Item::Mod(m) = item {
                    let child_name = clean_ident(&m.ident);
                    let is_test_mod = has_cfg_test_attr(&m.attrs)
                        || matches!(child_name.as_str(), "tests" | "testutil");
                    if is_test_mod {
                        if m.content.is_none() {
                            let path_attr = extract_path_attr(&m.attrs);
                            if let Some(test_file) = resolve_child_mod_file(
                                &entry.file_path,
                                entry.is_crate_root,
                                &entry.inline_ancestors,
                                &child_name,
                                path_attr.as_deref(),
                            ) {
                                mark_cfg_test_file_subtree(
                                    &cin.root_dir,
                                    test_file,
                                    &parsed_files_cache,
                                    &mut cfg_test_files,
                                );
                            }
                        }
                        continue;
                    }

                    let child_is_pub = matches!(m.vis, Visibility::Public(_));
                    if child_is_pub {
                        mscope
                            .pub_child_mods
                            .insert(child_name.clone(), m.mod_token.span.start().line);
                    }
                    let child_reachable = entry.is_pub_mod_reachable && child_is_pub;
                    let mut child_mod_path = entry.mod_path.clone();
                    child_mod_path.push(child_name.clone());

                    if let Some((_, inline_items)) = &m.content {
                        let mut next_inline = entry.inline_ancestors.clone();
                        next_inline.push(child_name);
                        child_mods_to_push.push(ModQueueEntry {
                            mod_path: child_mod_path,
                            file_path: entry.file_path.clone(),
                            is_crate_root: entry.is_crate_root,
                            inline_ancestors: next_inline,
                            items: inline_items.clone(),
                            is_pub_mod_reachable: child_reachable,
                        });
                    } else {
                        let path_attr = extract_path_attr(&m.attrs);
                        if let Some(child_file) = resolve_child_mod_file(
                            &entry.file_path,
                            entry.is_crate_root,
                            &entry.inline_ancestors,
                            &child_name,
                            path_attr.as_deref(),
                        ) && !is_excluded_src_path(&cin.root_dir, &child_file)
                            && !cfg_test_files.contains(&child_file)
                            && visited_files.insert(child_file.clone())
                        {
                            let child_ast =
                                if let Some((_, ast)) = parsed_files_cache.get(&child_file) {
                                    ast.items.clone()
                                } else {
                                    let s = fs::read_to_string(&child_file).expect("read child");
                                    let a = syn::parse_file(&s).expect("parse child");
                                    if has_cfg_test_attr(&a.attrs) {
                                        cfg_test_files.insert(child_file);
                                        continue;
                                    }
                                    let it = a.items.clone();
                                    parsed_files_cache.insert(child_file.clone(), (s, a));
                                    it
                                };
                            child_mods_to_push.push(ModQueueEntry {
                                mod_path: child_mod_path,
                                file_path: child_file,
                                is_crate_root: false,
                                inline_ancestors: Vec::new(),
                                items: child_ast,
                                is_pub_mod_reachable: child_reachable,
                            });
                        }
                    }
                    continue;
                }

                if has_cfg_test_attr(item_attrs(item)) {
                    continue;
                }

                match item {
                    Item::Use(u) => {
                        let expanded = expand_use_item_iterative(
                            &u.vis,
                            &u.tree,
                            u.use_token.span.start().line,
                        );
                        for eu in expanded {
                            if eu.is_glob {
                                mscope.glob_imports.push(eu.segments.clone());
                            } else if let Some(bound) = &eu.bound_name {
                                mscope.import_map.insert(bound.clone(), eu.segments.clone());
                            }
                            mscope.uses.push(eu);
                        }
                    }
                    Item::Struct(s) => {
                        let name = clean_ident(&s.ident);
                        mscope.defs.push(DefinedItem {
                            kind: DefKind::Type,
                            name: name.clone(),
                            vis_is_pub: matches!(s.vis, Visibility::Public(_)),
                            vis_is_boundary: is_boundary_vis(&s.vis),
                            file: file_rel.clone(),
                            line: s.struct_token.span.start().line,
                            detail: format!("struct {name} ({} fields)", s.fields.len()),
                        });
                        let non_test_fields: Vec<&syn::Field> = s
                            .fields
                            .iter()
                            .filter(|f| !has_cfg_test_attr(&f.attrs))
                            .collect();
                        if non_test_fields.len() == 1 {
                            let aidx = pool.defs.len();
                            pool.defs.push(AliasDef {
                                crate_name: cin.crate_name.clone(),
                                mod_path: entry.mod_path.clone(),
                                type_params: extract_type_params_with_defaults(&s.generics),
                                target: non_test_fields[0].ty.clone(),
                                is_one_field_struct_candidate: true,
                            });
                            pool.active_alias.push(false);
                            cdata
                                .aliases_by_mod
                                .insert((entry.mod_path.clone(), name), aidx);
                        }
                    }
                    Item::Enum(e) => {
                        let name = clean_ident(&e.ident);
                        mscope.defs.push(DefinedItem {
                            kind: DefKind::Type,
                            name: name.clone(),
                            vis_is_pub: matches!(e.vis, Visibility::Public(_)),
                            vis_is_boundary: is_boundary_vis(&e.vis),
                            file: file_rel.clone(),
                            line: e.enum_token.span.start().line,
                            detail: format!("enum {name} ({} variants)", e.variants.len()),
                        });
                    }
                    Item::Union(u) => {
                        let name = clean_ident(&u.ident);
                        mscope.defs.push(DefinedItem {
                            kind: DefKind::Type,
                            name: name.clone(),
                            vis_is_pub: matches!(u.vis, Visibility::Public(_)),
                            vis_is_boundary: is_boundary_vis(&u.vis),
                            file: file_rel.clone(),
                            line: u.union_token.span.start().line,
                            detail: format!("union {name}"),
                        });
                    }
                    Item::Trait(t) => {
                        let name = clean_ident(&t.ident);
                        cdata
                            .defined_traits
                            .insert((entry.mod_path.clone(), name.clone()));
                        mscope.defs.push(DefinedItem {
                            kind: DefKind::Trait,
                            name: name.clone(),
                            vis_is_pub: matches!(t.vis, Visibility::Public(_)),
                            vis_is_boundary: is_boundary_vis(&t.vis),
                            file: file_rel.clone(),
                            line: t.trait_token.span.start().line,
                            detail: format!("trait {name}"),
                        });
                    }
                    Item::TraitAlias(ta) => {
                        let name = clean_ident(&ta.ident);
                        cdata
                            .defined_traits
                            .insert((entry.mod_path.clone(), name.clone()));
                        mscope.defs.push(DefinedItem {
                            kind: DefKind::Trait,
                            name: name.clone(),
                            vis_is_pub: matches!(ta.vis, Visibility::Public(_)),
                            vis_is_boundary: is_boundary_vis(&ta.vis),
                            file: file_rel.clone(),
                            line: ta.trait_token.span.start().line,
                            detail: format!("trait {name}"),
                        });
                    }
                    Item::Type(ty_item) => {
                        let name = clean_ident(&ty_item.ident);
                        mscope.defs.push(DefinedItem {
                            kind: DefKind::TypeAlias,
                            name: name.clone(),
                            vis_is_pub: matches!(ty_item.vis, Visibility::Public(_)),
                            vis_is_boundary: is_boundary_vis(&ty_item.vis),
                            file: file_rel.clone(),
                            line: ty_item.type_token.span.start().line,
                            detail: format!("type {name} = {}", format_type(&ty_item.ty)),
                        });
                        let aidx = pool.defs.len();
                        pool.defs.push(AliasDef {
                            crate_name: cin.crate_name.clone(),
                            mod_path: entry.mod_path.clone(),
                            type_params: extract_type_params_with_defaults(&ty_item.generics),
                            target: (*ty_item.ty).clone(),
                            is_one_field_struct_candidate: false,
                        });
                        pool.active_alias.push(true);
                        cdata
                            .aliases_by_mod
                            .insert((entry.mod_path.clone(), name), aidx);
                    }
                    Item::Fn(f) => {
                        let name = clean_ident(&f.sig.ident);
                        mscope.defs.push(DefinedItem {
                            kind: DefKind::Fn,
                            name,
                            vis_is_pub: matches!(f.vis, Visibility::Public(_)),
                            vis_is_boundary: is_boundary_vis(&f.vis),
                            file: file_rel.clone(),
                            line: f.sig.fn_token.span.start().line,
                            detail: format_sig(&f.sig),
                        });
                    }
                    Item::Const(c) => {
                        let name = clean_ident(&c.ident);
                        if name != "_" {
                            mscope.defs.push(DefinedItem {
                                kind: DefKind::Value,
                                name: name.clone(),
                                vis_is_pub: matches!(c.vis, Visibility::Public(_)),
                                vis_is_boundary: is_boundary_vis(&c.vis),
                                file: file_rel.clone(),
                                line: c.const_token.span.start().line,
                                detail: format!("const {name}: {}", format_type(&c.ty)),
                            });
                        }
                    }
                    Item::Static(st) => {
                        let name = clean_ident(&st.ident);
                        mscope.defs.push(DefinedItem {
                            kind: DefKind::Value,
                            name: name.clone(),
                            vis_is_pub: matches!(st.vis, Visibility::Public(_)),
                            vis_is_boundary: is_boundary_vis(&st.vis),
                            file: file_rel.clone(),
                            line: st.static_token.span.start().line,
                            detail: format!("static {name}: {}", format_type(&st.ty)),
                        });
                    }
                    Item::Macro(mac) => {
                        if let Some(id) = &mac.ident {
                            if has_macro_export_attr(&mac.attrs) {
                                let name = clean_ident(id);
                                mscope.defs.push(DefinedItem {
                                    kind: DefKind::Value,
                                    name: name.clone(),
                                    vis_is_pub: true,
                                    vis_is_boundary: true,
                                    file: file_rel.clone(),
                                    line: id.span().start().line,
                                    detail: format!("#[macro_export] macro_rules! {name}"),
                                });
                            }
                        } else if let Some(mseg) = mac.mac.path.segments.last() {
                            let mname = clean_ident(&mseg.ident);
                            let inv_line = mseg.ident.span().start().line;
                            if mname == "bitflags" {
                                for (bf_name, bf_pub, bf_bnd, bf_line) in
                                    extract_bitflags_structs(mac.mac.tokens.clone())
                                {
                                    mscope.defs.push(DefinedItem {
                                        kind: DefKind::Type,
                                        name: bf_name.clone(),
                                        vis_is_pub: bf_pub,
                                        vis_is_boundary: bf_bnd,
                                        file: file_rel.clone(),
                                        line: bf_line,
                                        detail: format!("bitflags struct {bf_name}"),
                                    });
                                }
                            } else if let Some(tmpl) = cdata.macro_templates.get(&mname).cloned() {
                                for (kw_lbl, fixed_name) in &tmpl.fixed_pub_types {
                                    mscope.defs.push(DefinedItem {
                                        kind: DefKind::Type,
                                        name: fixed_name.clone(),
                                        vis_is_pub: true,
                                        vis_is_boundary: true,
                                        file: file_rel.clone(),
                                        line: inv_line,
                                        detail: format!("{kw_lbl} {fixed_name} (via {mname}!)"),
                                    });
                                    for fn_name in &tmpl.inherent_pub_fns {
                                        cdata.inherent_pub_items.push(RawInherentPubItem {
                                            impl_mod_path: entry.mod_path.clone(),
                                            self_path_segs: vec![fixed_name.clone()],
                                            kind: DefKind::Fn,
                                            member_name: fn_name.clone(),
                                            file: file_rel.clone(),
                                            line: inv_line,
                                            detail: format!("fn {fn_name}(...) (via {mname}!)"),
                                        });
                                    }
                                }
                                if tmpl.creates_parametric_pub_type
                                    && let Some((gen_name, gen_line)) =
                                        first_leading_ident_after_attrs(mac.mac.tokens.clone())
                                {
                                    mscope.defs.push(DefinedItem {
                                        kind: DefKind::Type,
                                        name: gen_name.clone(),
                                        vis_is_pub: true,
                                        vis_is_boundary: true,
                                        file: file_rel.clone(),
                                        line: gen_line,
                                        detail: format!("struct {gen_name} (via {mname}!)"),
                                    });
                                    for fn_name in &tmpl.inherent_pub_fns {
                                        cdata.inherent_pub_items.push(RawInherentPubItem {
                                            impl_mod_path: entry.mod_path.clone(),
                                            self_path_segs: vec![gen_name.clone()],
                                            kind: DefKind::Fn,
                                            member_name: fn_name.clone(),
                                            file: file_rel.clone(),
                                            line: gen_line,
                                            detail: format!("fn {fn_name}(...) (via {mname}!)"),
                                        });
                                    }
                                }
                            }
                        }
                    }
                    Item::Impl(imp) if imp.trait_.is_none() => {
                        if let Some(self_segs) = extract_type_path_segments(&imp.self_ty) {
                            for ii in &imp.items {
                                match ii {
                                    ImplItem::Fn(m)
                                        if !has_cfg_test_attr(&m.attrs)
                                            && matches!(m.vis, Visibility::Public(_)) =>
                                    {
                                        cdata.inherent_pub_items.push(RawInherentPubItem {
                                            impl_mod_path: entry.mod_path.clone(),
                                            self_path_segs: self_segs.clone(),
                                            kind: DefKind::Fn,
                                            member_name: clean_ident(&m.sig.ident),
                                            file: file_rel.clone(),
                                            line: m.sig.fn_token.span.start().line,
                                            detail: format_sig(&m.sig),
                                        });
                                    }
                                    ImplItem::Const(c)
                                        if !has_cfg_test_attr(&c.attrs)
                                            && matches!(c.vis, Visibility::Public(_)) =>
                                    {
                                        let mname = clean_ident(&c.ident);
                                        cdata.inherent_pub_items.push(RawInherentPubItem {
                                            impl_mod_path: entry.mod_path.clone(),
                                            self_path_segs: self_segs.clone(),
                                            kind: DefKind::Value,
                                            member_name: mname.clone(),
                                            file: file_rel.clone(),
                                            line: c.const_token.span.start().line,
                                            detail: format!(
                                                "const {mname}: {}",
                                                format_type(&c.ty)
                                            ),
                                        });
                                    }
                                    ImplItem::Type(t)
                                        if !has_cfg_test_attr(&t.attrs)
                                            && matches!(t.vis, Visibility::Public(_)) =>
                                    {
                                        let mname = clean_ident(&t.ident);
                                        cdata.inherent_pub_items.push(RawInherentPubItem {
                                            impl_mod_path: entry.mod_path.clone(),
                                            self_path_segs: self_segs.clone(),
                                            kind: DefKind::TypeAlias,
                                            member_name: mname.clone(),
                                            file: file_rel.clone(),
                                            line: t.type_token.span.start().line,
                                            detail: format!(
                                                "type {mname} = {}",
                                                format_type(&t.ty)
                                            ),
                                        });
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            parsed_modules.push(ParsedModuleItems {
                crate_name: cin.crate_name.clone(),
                mod_path: entry.mod_path.clone(),
                file_rel,
                items: entry.items,
            });
            cdata.modules.insert(entry.mod_path, mscope);

            for child in child_mods_to_push.into_iter().rev() {
                mod_queue.push(child);
            }
        }

        // Count production file/line footprint strictly over non-`#[cfg(test)]` files, and
        // include any genuinely unlinked production fragment (excluding `cfg_test_files`!).
        let mut prod_file_count = 0usize;
        let mut total_prod_lines = 0usize;
        for (fpath, (src, ast)) in &parsed_files_cache {
            if cfg_test_files.contains(fpath) {
                continue;
            }
            prod_file_count += 1;
            total_prod_lines += count_non_cfg_test_lines(src, ast);
            if !visited_files.contains(fpath) {
                let file_rel = fpath
                    .strip_prefix(&cin.root_dir)
                    .unwrap_or(fpath)
                    .to_string_lossy()
                    .replace('\\', "/");
                let synth_mod = vec![format!("__unlinked__{file_rel}")];
                parsed_modules.push(ParsedModuleItems {
                    crate_name: cin.crate_name.clone(),
                    mod_path: synth_mod,
                    file_rel,
                    items: ast.items.clone(),
                });
            }
        }

        crate_reports.insert(
            cin.crate_name.clone(),
            CrateAuditReport {
                crate_name: cin.crate_name.clone(),
                publishable_lib: cin.publishable_lib,
                neutral_root: cin.neutral_root,
                handwritten_files: prod_file_count,
                handwritten_prod_lines: total_prod_lines,
                root_doc_summary,
                pub_counts: TransitivePubCounts::default(),
                pub_items: Vec::new(),
                type_depth_violations: Vec::new(),
                tuple_violations: Vec::new(),
                bounded_loops: Vec::new(),
                large_structs: Vec::new(),
                many_param_fns: Vec::new(),
                long_fns: Vec::new(),
                same_key_structs: Vec::new(),
                error_and_status_types: Vec::new(),
                raw_sentinels: Vec::new(),
            },
        );
        pool.by_crate.insert(cin.crate_name.clone(), cdata);
    }

    // Pass 1b: Monotone fixed-point activation for 1-field transparent nested-container
    // structs (`D >= 2`), completely independent of declaration order across files/crates.
    loop {
        let mut changed = false;
        for idx in 0..pool.defs.len() {
            if !pool.defs[idx].is_one_field_struct_candidate || pool.active_alias[idx] {
                continue;
            }
            let target = pool.defs[idx].target.clone();
            let cname = pool.defs[idx].crate_name.clone();
            let mpath = pool.defs[idx].mod_path.clone();
            let eval = evaluate_type_iterative(&target, &cname, &mpath, &pool, true);
            if eval.depth >= 2 {
                pool.active_alias[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Pass 2: Compute transitive reachable `pub` inventories & scan all items, generics,
    // signatures, bodies, sentinels, and Review Triggers iteratively.
    let mut observed_baseline = StructuralBaseline {
        schema_version: 1,
        ..StructuralBaseline::default()
    };

    for cin in &inputs {
        let cdata = pool.by_crate.get(&cin.crate_name).expect("crate AST data");
        let (counts, rows) = resolve_transitive_pub_surface(&cin.crate_name, cdata);
        observed_baseline
            .transitive_pub_counts
            .insert(cin.crate_name.clone(), counts.clone());
        let rep = crate_reports
            .get_mut(&cin.crate_name)
            .expect("crate report");
        rep.pub_counts = counts;
        rep.pub_items = rows;
    }

    for pmod in &parsed_modules {
        let rep = crate_reports
            .get_mut(&pmod.crate_name)
            .expect("crate report");
        let cdata = pool.by_crate.get(&pmod.crate_name).expect("crate AST data");
        let is_opcode_file = is_registered_opcode_table_path(&pmod.file_rel);
        let env = ItemScanEnv {
            crate_name: &pmod.crate_name,
            mod_path: &pmod.mod_path,
            file_rel: &pmod.file_rel,
            pool: &pool,
        };

        let base_prefix = if pmod.mod_path.is_empty()
            || pmod
                .mod_path
                .first()
                .is_some_and(|s| s.starts_with("__unlinked__"))
        {
            String::new()
        } else {
            format!("{}::", pmod.mod_path.join("::"))
        };

        let mut item_stack: Vec<(String, &Item)> = pmod
            .items
            .iter()
            .rev()
            .map(|it| (base_prefix.clone(), it))
            .collect();

        while let Some((scope_prefix, item)) = item_stack.pop() {
            if has_cfg_test_attr(item_attrs(item)) {
                continue;
            }
            match item {
                Item::Struct(s) => {
                    let sname = clean_ident(&s.ident);
                    let qual_name = format!("{scope_prefix}{sname}");
                    let vis_s = vis_label(&s.vis).to_owned();
                    let is_bnd = is_boundary_vis(&s.vis);
                    let line = s.struct_token.span.start().line;
                    scan_generics_types(
                        &env,
                        &format!("{} :: struct {qual_name}", pmod.file_rel),
                        &s.generics,
                        is_bnd,
                        rep,
                        &mut observed_baseline,
                    );

                    let non_test_fields: Vec<(usize, &syn::Field)> = s
                        .fields
                        .iter()
                        .enumerate()
                        .filter(|(_, f)| !has_cfg_test_attr(&f.attrs))
                        .collect();

                    if non_test_fields.len() > 20 {
                        rep.large_structs.push(LargeStructTrigger {
                            name: qual_name.clone(),
                            vis: vis_s.clone(),
                            file: pmod.file_rel.clone(),
                            line,
                            field_count: non_test_fields.len(),
                        });
                    }

                    if let Some(cat) = classify_error_or_status_name(&sname) {
                        let summary_fields: Vec<String> = non_test_fields
                            .iter()
                            .take(16)
                            .map(|(idx, f)| {
                                let fname = f
                                    .ident
                                    .as_ref()
                                    .map_or_else(|| idx.to_string(), clean_ident);
                                format!("{fname}: {}", format_type(&f.ty))
                            })
                            .collect();
                        rep.error_and_status_types.push(ErrorOrStatusTypeInfo {
                            category: cat,
                            kind: "struct",
                            name: qual_name.clone(),
                            vis: vis_s.clone(),
                            file: pmod.file_rel.clone(),
                            line,
                            variants_or_fields: summary_fields,
                        });
                    }

                    let mut key_buckets: BTreeMap<String, Vec<String>> = BTreeMap::new();
                    for (idx, f) in &non_test_fields {
                        let fname = f
                            .ident
                            .as_ref()
                            .map_or_else(|| idx.to_string(), clean_ident);
                        record_type_site_check(
                            TypeSiteCheck {
                                crate_name: &pmod.crate_name,
                                mod_path: &pmod.mod_path,
                                file_rel: &pmod.file_rel,
                                key: format!("{} :: struct {qual_name}.{fname}", pmod.file_rel),
                                line: f.ty.span().start().line,
                                ty: &f.ty,
                                check_boundary_tuple: true,
                            },
                            &pool,
                            rep,
                            &mut observed_baseline,
                        );
                        if let Some(kty) = extract_collection_key_type(
                            &f.ty,
                            &pmod.crate_name,
                            &pmod.mod_path,
                            &pool,
                        ) {
                            key_buckets.entry(kty).or_default().push(fname);
                        }
                    }

                    for (kty, fnames) in key_buckets {
                        if fnames.len() >= 5 {
                            rep.same_key_structs.push(SameKeyCollectionTrigger {
                                struct_name: qual_name.clone(),
                                vis: vis_s.clone(),
                                file: pmod.file_rel.clone(),
                                line,
                                key_ty: kty,
                                collection_count: fnames.len(),
                                sample_fields: fnames.into_iter().take(8).collect(),
                            });
                        }
                    }
                }
                Item::Enum(e) => {
                    let ename = clean_ident(&e.ident);
                    let qual_name = format!("{scope_prefix}{ename}");
                    let vis_s = vis_label(&e.vis).to_owned();
                    let line = e.enum_token.span.start().line;
                    scan_generics_types(
                        &env,
                        &format!("{} :: enum {qual_name}", pmod.file_rel),
                        &e.generics,
                        is_boundary_vis(&e.vis),
                        rep,
                        &mut observed_baseline,
                    );

                    let non_test_variants: Vec<&syn::Variant> = e
                        .variants
                        .iter()
                        .filter(|v| !has_cfg_test_attr(&v.attrs))
                        .collect();

                    if let Some(cat) = classify_error_or_status_name(&ename) {
                        let summary_vars: Vec<String> = non_test_variants
                            .iter()
                            .take(24)
                            .map(|v| {
                                let vname = clean_ident(&v.ident);
                                match &v.fields {
                                    Fields::Unit => vname,
                                    Fields::Unnamed(u) => {
                                        let tys: Vec<String> =
                                            u.unnamed.iter().map(|f| format_type(&f.ty)).collect();
                                        format!("{vname}({})", tys.join(", "))
                                    }
                                    Fields::Named(n) => {
                                        let fs: Vec<String> = n
                                            .named
                                            .iter()
                                            .map(|f| {
                                                let fnm = f
                                                    .ident
                                                    .as_ref()
                                                    .map_or_else(String::new, clean_ident);
                                                format!("{fnm}: {}", format_type(&f.ty))
                                            })
                                            .collect();
                                        format!("{vname} {{ {} }}", fs.join(", "))
                                    }
                                }
                            })
                            .collect();
                        rep.error_and_status_types.push(ErrorOrStatusTypeInfo {
                            category: cat,
                            kind: "enum",
                            name: qual_name.clone(),
                            vis: vis_s,
                            file: pmod.file_rel.clone(),
                            line,
                            variants_or_fields: summary_vars,
                        });
                    }

                    for v in non_test_variants {
                        let vname = clean_ident(&v.ident);
                        for (idx, f) in v.fields.iter().enumerate() {
                            if has_cfg_test_attr(&f.attrs) {
                                continue;
                            }
                            let fname = f
                                .ident
                                .as_ref()
                                .map_or_else(|| idx.to_string(), clean_ident);
                            record_type_site_check(
                                TypeSiteCheck {
                                    crate_name: &pmod.crate_name,
                                    mod_path: &pmod.mod_path,
                                    file_rel: &pmod.file_rel,
                                    key: format!(
                                        "{} :: enum {qual_name}::{vname}.{fname}",
                                        pmod.file_rel
                                    ),
                                    line: f.ty.span().start().line,
                                    ty: &f.ty,
                                    check_boundary_tuple: true,
                                },
                                &pool,
                                rep,
                                &mut observed_baseline,
                            );
                        }
                    }
                }
                Item::Union(u) => {
                    let uname = clean_ident(&u.ident);
                    let qual_name = format!("{scope_prefix}{uname}");
                    scan_generics_types(
                        &env,
                        &format!("{} :: union {qual_name}", pmod.file_rel),
                        &u.generics,
                        is_boundary_vis(&u.vis),
                        rep,
                        &mut observed_baseline,
                    );
                    for f in &u.fields.named {
                        if has_cfg_test_attr(&f.attrs) {
                            continue;
                        }
                        let fname = f.ident.as_ref().map_or_else(String::new, clean_ident);
                        record_type_site_check(
                            TypeSiteCheck {
                                crate_name: &pmod.crate_name,
                                mod_path: &pmod.mod_path,
                                file_rel: &pmod.file_rel,
                                key: format!("{} :: union {qual_name}.{fname}", pmod.file_rel),
                                line: f.ty.span().start().line,
                                ty: &f.ty,
                                check_boundary_tuple: true,
                            },
                            &pool,
                            rep,
                            &mut observed_baseline,
                        );
                    }
                }
                Item::Type(ty_item) => {
                    let tname = clean_ident(&ty_item.ident);
                    let qual_name = format!("{scope_prefix}{tname}");
                    let is_bnd = is_boundary_vis(&ty_item.vis);
                    let key = format!("{} :: type {qual_name}", pmod.file_rel);
                    scan_generics_types(
                        &env,
                        &key,
                        &ty_item.generics,
                        is_bnd,
                        rep,
                        &mut observed_baseline,
                    );
                    record_type_site_check(
                        TypeSiteCheck {
                            crate_name: &pmod.crate_name,
                            mod_path: &pmod.mod_path,
                            file_rel: &pmod.file_rel,
                            key,
                            line: ty_item.ty.span().start().line,
                            ty: &ty_item.ty,
                            check_boundary_tuple: is_bnd,
                        },
                        &pool,
                        rep,
                        &mut observed_baseline,
                    );
                }
                Item::Const(c) => {
                    let cname = clean_ident(&c.ident);
                    let qual_name = format!("{scope_prefix}{cname}");
                    record_type_site_check(
                        TypeSiteCheck {
                            crate_name: &pmod.crate_name,
                            mod_path: &pmod.mod_path,
                            file_rel: &pmod.file_rel,
                            key: format!("{} :: const {qual_name}", pmod.file_rel),
                            line: c.ty.span().start().line,
                            ty: &c.ty,
                            check_boundary_tuple: is_boundary_vis(&c.vis),
                        },
                        &pool,
                        rep,
                        &mut observed_baseline,
                    );
                    let hits = scan_expr_or_block_iterative(None, Some(&c.expr));
                    record_body_hits(
                        &pmod.file_rel,
                        &format!("const {qual_name}"),
                        &hits,
                        rep,
                        &mut observed_baseline,
                    );
                    for nested in hits.nested_items.into_iter().rev() {
                        item_stack.push((format!("{qual_name}::"), nested));
                    }
                }
                Item::Static(st) => {
                    let sname = clean_ident(&st.ident);
                    let qual_name = format!("{scope_prefix}{sname}");
                    record_type_site_check(
                        TypeSiteCheck {
                            crate_name: &pmod.crate_name,
                            mod_path: &pmod.mod_path,
                            file_rel: &pmod.file_rel,
                            key: format!("{} :: static {qual_name}", pmod.file_rel),
                            line: st.ty.span().start().line,
                            ty: &st.ty,
                            check_boundary_tuple: is_boundary_vis(&st.vis),
                        },
                        &pool,
                        rep,
                        &mut observed_baseline,
                    );
                    let hits = scan_expr_or_block_iterative(None, Some(&st.expr));
                    record_body_hits(
                        &pmod.file_rel,
                        &format!("static {qual_name}"),
                        &hits,
                        rep,
                        &mut observed_baseline,
                    );
                    for nested in hits.nested_items.into_iter().rev() {
                        item_stack.push((format!("{qual_name}::"), nested));
                    }
                }
                Item::Fn(f) => {
                    let fname = clean_ident(&f.sig.ident);
                    let qual_name = format!("{scope_prefix}{fname}");
                    let fn_key = format!("{} :: fn {qual_name}", pmod.file_rel);
                    let vis_s = vis_label(&f.vis).to_owned();
                    scan_signature_types(
                        &env,
                        &fn_key,
                        &f.sig,
                        is_boundary_vis(&f.vis),
                        rep,
                        &mut observed_baseline,
                    );
                    record_fn_triggers_and_body(
                        FnScanSpec {
                            file_rel: &pmod.file_rel,
                            is_opcode_file,
                            qual_fn: &qual_name,
                            vis_s: &vis_s,
                            sig: &f.sig,
                            body_opt: Some(&f.block),
                            span: f.span(),
                        },
                        rep,
                        &mut observed_baseline,
                        &mut item_stack,
                    );
                }
                Item::Trait(tr) => {
                    let tname = clean_ident(&tr.ident);
                    let qual_trait = format!("{scope_prefix}{tname}");
                    let trait_is_boundary = is_boundary_vis(&tr.vis);
                    let trait_vis_s = vis_label(&tr.vis).to_owned();
                    let trait_key = format!("{} :: trait {qual_trait}", pmod.file_rel);
                    scan_generics_types(
                        &env,
                        &trait_key,
                        &tr.generics,
                        trait_is_boundary,
                        rep,
                        &mut observed_baseline,
                    );
                    if !tr.supertraits.is_empty() {
                        scan_trait_bound_types(
                            &env,
                            &format!("{trait_key}:super"),
                            &tr.supertraits,
                            trait_is_boundary,
                            rep,
                            &mut observed_baseline,
                        );
                    }
                    for ti in &tr.items {
                        match ti {
                            TraitItem::Fn(tf) if !has_cfg_test_attr(&tf.attrs) => {
                                let mname = clean_ident(&tf.sig.ident);
                                let qual_m = format!("{qual_trait}::{mname}");
                                let fn_key = format!("{} :: trait fn {qual_m}", pmod.file_rel);
                                scan_signature_types(
                                    &env,
                                    &fn_key,
                                    &tf.sig,
                                    trait_is_boundary,
                                    rep,
                                    &mut observed_baseline,
                                );
                                record_fn_triggers_and_body(
                                    FnScanSpec {
                                        file_rel: &pmod.file_rel,
                                        is_opcode_file,
                                        qual_fn: &qual_m,
                                        vis_s: &trait_vis_s,
                                        sig: &tf.sig,
                                        body_opt: tf.default.as_ref(),
                                        span: tf.span(),
                                    },
                                    rep,
                                    &mut observed_baseline,
                                    &mut item_stack,
                                );
                            }
                            TraitItem::Type(tt) if !has_cfg_test_attr(&tt.attrs) => {
                                let mname = clean_ident(&tt.ident);
                                let tkey = format!(
                                    "{} :: trait type {qual_trait}::{mname}",
                                    pmod.file_rel
                                );
                                scan_generics_types(
                                    &env,
                                    &tkey,
                                    &tt.generics,
                                    trait_is_boundary,
                                    rep,
                                    &mut observed_baseline,
                                );
                                if !tt.bounds.is_empty() {
                                    scan_trait_bound_types(
                                        &env,
                                        &tkey,
                                        &tt.bounds,
                                        trait_is_boundary,
                                        rep,
                                        &mut observed_baseline,
                                    );
                                }
                                if let Some((_, default_ty)) = &tt.default {
                                    record_type_site_check(
                                        TypeSiteCheck {
                                            crate_name: &pmod.crate_name,
                                            mod_path: &pmod.mod_path,
                                            file_rel: &pmod.file_rel,
                                            key: tkey,
                                            line: default_ty.span().start().line,
                                            ty: default_ty,
                                            check_boundary_tuple: trait_is_boundary,
                                        },
                                        &pool,
                                        rep,
                                        &mut observed_baseline,
                                    );
                                }
                            }
                            TraitItem::Const(tc) if !has_cfg_test_attr(&tc.attrs) => {
                                let mname = clean_ident(&tc.ident);
                                record_type_site_check(
                                    TypeSiteCheck {
                                        crate_name: &pmod.crate_name,
                                        mod_path: &pmod.mod_path,
                                        file_rel: &pmod.file_rel,
                                        key: format!(
                                            "{} :: trait const {qual_trait}::{mname}",
                                            pmod.file_rel
                                        ),
                                        line: tc.ty.span().start().line,
                                        ty: &tc.ty,
                                        check_boundary_tuple: trait_is_boundary,
                                    },
                                    &pool,
                                    rep,
                                    &mut observed_baseline,
                                );
                                if let Some((_, expr)) = &tc.default {
                                    let hits = scan_expr_or_block_iterative(None, Some(expr));
                                    record_body_hits(
                                        &pmod.file_rel,
                                        &format!("trait const {qual_trait}::{mname}"),
                                        &hits,
                                        rep,
                                        &mut observed_baseline,
                                    );
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Item::Impl(imp) => {
                    let impl_label = summarize_impl_scope(imp);
                    let qual_impl = format!("{scope_prefix}{impl_label}");
                    let is_trait_impl = imp.trait_.is_some();

                    let self_is_boundary = extract_type_path_segments(&imp.self_ty)
                        .and_then(|segs| {
                            resolve_nominal_def_in_crate(
                                cdata,
                                &pmod.crate_name,
                                &pmod.mod_path,
                                &segs,
                                DefKind::Type,
                            )
                        })
                        .is_none_or(|(_, _, def)| def.vis_is_boundary);

                    let is_internal_trait_impl =
                        imp.trait_.as_ref().is_some_and(|(_, tr_path, _)| {
                            let segs: Vec<String> = tr_path
                                .segments
                                .iter()
                                .map(|s| clean_ident(&s.ident))
                                .collect();
                            resolve_nominal_def_in_crate(
                                cdata,
                                &pmod.crate_name,
                                &pmod.mod_path,
                                &segs,
                                DefKind::Trait,
                            )
                            .is_some_and(|(dmod, dname, _)| {
                                cdata.defined_traits.contains(&(dmod, dname))
                            })
                        });

                    // External/std trait impls (`impl Iterator for PubIter { type Item = ... }`)
                    // on boundary types are checked for boundary tuples; internal trait impls
                    // are governed by their in-crate `trait` declaration.
                    let trait_impl_check_tuple =
                        is_trait_impl && !is_internal_trait_impl && self_is_boundary;

                    scan_generics_types(
                        &env,
                        &format!("{} :: impl {qual_impl}", pmod.file_rel),
                        &imp.generics,
                        if is_trait_impl {
                            trait_impl_check_tuple
                        } else {
                            self_is_boundary
                        },
                        rep,
                        &mut observed_baseline,
                    );

                    for ii in &imp.items {
                        match ii {
                            ImplItem::Fn(m) if !has_cfg_test_attr(&m.attrs) => {
                                let mname = clean_ident(&m.sig.ident);
                                let qual_m = format!("{qual_impl}::{mname}");
                                let fn_key = format!("{} :: fn {qual_m}", pmod.file_rel);
                                let vis_s = if is_trait_impl {
                                    "trait_impl".to_owned()
                                } else {
                                    vis_label(&m.vis).to_owned()
                                };
                                let check_tuple = if is_trait_impl {
                                    trait_impl_check_tuple
                                } else {
                                    is_boundary_vis(&m.vis)
                                };
                                scan_signature_types(
                                    &env,
                                    &fn_key,
                                    &m.sig,
                                    check_tuple,
                                    rep,
                                    &mut observed_baseline,
                                );
                                record_fn_triggers_and_body(
                                    FnScanSpec {
                                        file_rel: &pmod.file_rel,
                                        is_opcode_file,
                                        qual_fn: &qual_m,
                                        vis_s: &vis_s,
                                        sig: &m.sig,
                                        body_opt: Some(&m.block),
                                        span: m.span(),
                                    },
                                    rep,
                                    &mut observed_baseline,
                                    &mut item_stack,
                                );
                            }
                            ImplItem::Type(it) if !has_cfg_test_attr(&it.attrs) => {
                                let mname = clean_ident(&it.ident);
                                let check_tuple = if is_trait_impl {
                                    trait_impl_check_tuple
                                } else {
                                    is_boundary_vis(&it.vis)
                                };
                                let tkey =
                                    format!("{} :: impl type {qual_impl}::{mname}", pmod.file_rel);
                                scan_generics_types(
                                    &env,
                                    &tkey,
                                    &it.generics,
                                    check_tuple,
                                    rep,
                                    &mut observed_baseline,
                                );
                                record_type_site_check(
                                    TypeSiteCheck {
                                        crate_name: &pmod.crate_name,
                                        mod_path: &pmod.mod_path,
                                        file_rel: &pmod.file_rel,
                                        key: tkey,
                                        line: it.ty.span().start().line,
                                        ty: &it.ty,
                                        check_boundary_tuple: check_tuple,
                                    },
                                    &pool,
                                    rep,
                                    &mut observed_baseline,
                                );
                            }
                            ImplItem::Const(ic) if !has_cfg_test_attr(&ic.attrs) => {
                                let mname = clean_ident(&ic.ident);
                                let check_tuple = if is_trait_impl {
                                    trait_impl_check_tuple
                                } else {
                                    is_boundary_vis(&ic.vis)
                                };
                                record_type_site_check(
                                    TypeSiteCheck {
                                        crate_name: &pmod.crate_name,
                                        mod_path: &pmod.mod_path,
                                        file_rel: &pmod.file_rel,
                                        key: format!(
                                            "{} :: impl const {qual_impl}::{mname}",
                                            pmod.file_rel
                                        ),
                                        line: ic.ty.span().start().line,
                                        ty: &ic.ty,
                                        check_boundary_tuple: check_tuple,
                                    },
                                    &pool,
                                    rep,
                                    &mut observed_baseline,
                                );
                                let hits = scan_expr_or_block_iterative(None, Some(&ic.expr));
                                record_body_hits(
                                    &pmod.file_rel,
                                    &format!("impl const {qual_impl}::{mname}"),
                                    &hits,
                                    rep,
                                    &mut observed_baseline,
                                );
                                for nested in hits.nested_items.into_iter().rev() {
                                    item_stack.push((format!("{qual_impl}::{mname}::"), nested));
                                }
                            }
                            ImplItem::Macro(im) if !has_cfg_test_attr(&im.attrs) => {
                                let mname =
                                    im.mac.path.segments.last().map_or_else(
                                        || "macro".to_owned(),
                                        |s| clean_ident(&s.ident),
                                    );
                                for (line, tok) in scan_tokens_for_sentinels(im.mac.tokens.clone())
                                {
                                    rep.raw_sentinels.push(SentinelSite {
                                        file: pmod.file_rel.clone(),
                                        line,
                                        enclosing_item: format!("{qual_impl}::{mname}!"),
                                        token: tok,
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Item::Macro(mac) if mac.ident.is_none() => {
                    let mname = mac
                        .mac
                        .path
                        .segments
                        .last()
                        .map_or_else(|| "macro".to_owned(), |s| clean_ident(&s.ident));
                    let sents = scan_tokens_for_sentinels(mac.mac.tokens.clone());
                    for (line, tok) in sents {
                        rep.raw_sentinels.push(SentinelSite {
                            file: pmod.file_rel.clone(),
                            line,
                            enclosing_item: format!("{scope_prefix}{mname}!"),
                            token: tok,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    for rep in crate_reports.values_mut() {
        rep.type_depth_violations.sort_by(|a, b| {
            b.depth
                .cmp(&a.depth)
                .then(a.file.cmp(&b.file))
                .then(a.line.cmp(&b.line))
                .then(a.key.cmp(&b.key))
        });
        rep.tuple_violations.sort_by(|a, b| {
            a.file
                .cmp(&b.file)
                .then(a.line.cmp(&b.line))
                .then(a.key.cmp(&b.key))
        });
        rep.bounded_loops.sort_by(|a, b| {
            a.file
                .cmp(&b.file)
                .then(a.line.cmp(&b.line))
                .then(a.key.cmp(&b.key))
        });
        rep.large_structs.sort_by(|a, b| {
            b.field_count
                .cmp(&a.field_count)
                .then(a.file.cmp(&b.file))
                .then(a.line.cmp(&b.line))
        });
        rep.many_param_fns.sort_by(|a, b| {
            b.param_count
                .cmp(&a.param_count)
                .then(a.file.cmp(&b.file))
                .then(a.line.cmp(&b.line))
        });
        rep.long_fns.sort_by(|a, b| {
            b.line_count
                .cmp(&a.line_count)
                .then(a.file.cmp(&b.file))
                .then(a.start_line.cmp(&b.start_line))
        });
        rep.same_key_structs.sort_by(|a, b| {
            b.collection_count
                .cmp(&a.collection_count)
                .then(a.file.cmp(&b.file))
                .then(a.line.cmp(&b.line))
                .then(a.key_ty.cmp(&b.key_ty))
        });
        rep.error_and_status_types.sort_by(|a, b| {
            a.category
                .cmp(b.category)
                .then(a.file.cmp(&b.file))
                .then(a.line.cmp(&b.line))
                .then(a.name.cmp(&b.name))
        });
        rep.raw_sentinels
            .sort_by(|a, b| a.file.cmp(&b.file).then(a.line.cmp(&b.line)));
    }

    WorkspaceAudit {
        crates: crate_reports,
        observed_baseline,
    }
}

fn build_workspace_audit() -> WorkspaceAudit {
    let root = workspace_root();
    let mut inputs = Vec::with_capacity(CRATE_SPECS.len());
    for spec in CRATE_SPECS {
        let crate_dir = root.join(spec.name);
        let lib_rs = crate_dir.join("src/lib.rs");
        let mut files = BTreeMap::new();
        for fpath in collect_handwritten_src_files(&crate_dir) {
            let src = fs::read_to_string(&fpath)
                .unwrap_or_else(|e| panic!("failed reading {}: {e}", fpath.display()));
            files.insert(fpath, src);
        }
        inputs.push(CrateInputSource {
            crate_name: spec.name.to_owned(),
            publishable_lib: spec.publishable_lib,
            neutral_root: spec.neutral_root,
            root_dir: root.clone(),
            lib_rs_path: lib_rs,
            files,
        });
    }
    audit_crate_sources(inputs)
}

pub fn workspace_audit() -> &'static WorkspaceAudit {
    WORKSPACE_AUDIT.get_or_init(build_workspace_audit)
}

#[cfg(test)]
pub fn audit_synthetic_temp_crate(rel_files: &[(&str, &str)]) -> WorkspaceAudit {
    let tmp_dir = std::env::temp_dir().join(format!(
        "erek-syn-audit-test-{}-{}",
        std::process::id(),
        rel_files.len()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    let mut files = BTreeMap::new();
    for (rel, content) in rel_files {
        let p = tmp_dir.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create temp parent dir");
        }
        fs::write(&p, content).expect("write temp .rs");
        files.insert(p, (*content).to_owned());
    }
    let lib_rs = tmp_dir.join("synth-crate/src/lib.rs");
    let res = audit_crate_sources(vec![CrateInputSource {
        crate_name: "synth-crate".to_owned(),
        publishable_lib: true,
        neutral_root: true,
        root_dir: tmp_dir.clone(),
        lib_rs_path: lib_rs,
        files,
    }]);
    let _ = fs::remove_dir_all(&tmp_dir);
    res
}

// ============================================================================
// Two-Way Ledger Assertion & Review Packet JSON Dump
// ============================================================================

fn write_observed_snapshot(root: &Path, observed: &StructuralBaseline) -> PathBuf {
    let out_path = root.join(OBSERVED_OUT_REL_PATH);
    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let json = serde_json::to_string_pretty(observed).expect("serialize StructuralBaseline");
    fs::write(&out_path, format!("{json}\n")).expect("write observed structural baseline");
    out_path
}

pub fn diff_structural_baselines(
    obs: &StructuralBaseline,
    expected: &StructuralBaseline,
    audit_opt: Option<&WorkspaceAudit>,
) -> Vec<String> {
    if obs == expected {
        return Vec::new();
    }

    let mut violations: Vec<String> = Vec::new();
    if obs.schema_version != expected.schema_version {
        violations.push(format!(
            "[schema_version] expected {}, observed {} in {BASELINE_REL_PATH}",
            expected.schema_version, obs.schema_version
        ));
    }

    let all_crates: BTreeSet<&String> = obs
        .transitive_pub_counts
        .keys()
        .chain(expected.transitive_pub_counts.keys())
        .collect();
    for cname in all_crates {
        match (
            obs.transitive_pub_counts.get(cname),
            expected.transitive_pub_counts.get(cname),
        ) {
            (Some(o), Some(e)) if o != e => {
                for (field, ov, ev) in [
                    ("pub_mods", o.pub_mods, e.pub_mods),
                    ("pub_types", o.pub_types, e.pub_types),
                    ("pub_traits", o.pub_traits, e.pub_traits),
                    ("pub_fns", o.pub_fns, e.pub_fns),
                    ("pub_type_aliases", o.pub_type_aliases, e.pub_type_aliases),
                    ("pub_values", o.pub_values, e.pub_values),
                    (
                        "pub_ext_reexports",
                        o.pub_ext_reexports,
                        e.pub_ext_reexports,
                    ),
                ] {
                    if ov > ev {
                        violations.push(format!(
                            "[{cname}] transitive `{field}` grew from {ev} to {ov} (keep internal helpers `pub(crate)` or update {BASELINE_REL_PATH} intentionally)"
                        ));
                    } else if ov < ev {
                        violations.push(format!(
                            "[{cname}] transitive `{field}` shrank from {ev} to {ov} — ratchet `{field}` down in {BASELINE_REL_PATH}!"
                        ));
                    }
                }
            }
            (Some(_), None) => violations.push(format!(
                "[{cname}] missing from `transitive_pub_counts` in {BASELINE_REL_PATH}"
            )),
            (None, Some(_)) => violations.push(format!(
                "[{cname}] stale crate entry in `transitive_pub_counts` in {BASELINE_REL_PATH}"
            )),
            _ => {}
        }
    }

    let mut depth_loc: BTreeMap<&str, (&str, usize, &str)> = BTreeMap::new();
    let mut tuple_loc: BTreeMap<&str, (&str, usize, &str)> = BTreeMap::new();
    let mut loop_loc: BTreeMap<&str, (&str, usize, &str)> = BTreeMap::new();
    if let Some(audit) = audit_opt {
        for rep in audit.crates.values() {
            for v in &rep.type_depth_violations {
                depth_loc.entry(v.key.as_str()).or_insert((
                    v.file.as_str(),
                    v.line,
                    v.written_ty.as_str(),
                ));
            }
            for v in &rep.tuple_violations {
                tuple_loc.entry(v.key.as_str()).or_insert((
                    v.file.as_str(),
                    v.line,
                    v.written_ty.as_str(),
                ));
            }
            for v in &rep.bounded_loops {
                loop_loc.entry(v.key.as_str()).or_insert((
                    v.file.as_str(),
                    v.line,
                    v.header.as_str(),
                ));
            }
        }
    }

    for (k, &od) in &obs.type_depth_gt_3 {
        match expected.type_depth_gt_3.get(k) {
            None => {
                let loc = depth_loc
                    .get(k.as_str())
                    .map_or_else(String::new, |(f, l, ty)| format!(" at {f}:{l} (`{ty}`)"));
                violations.push(format!(
                    "[D(T) > 3] new nesting violation (D = {od} > 3) on `{k}`{loc}"
                ));
            }
            Some(&ed) if od > ed => {
                let loc = depth_loc
                    .get(k.as_str())
                    .map_or_else(String::new, |(f, l, ty)| format!(" at {f}:{l} (`{ty}`)"));
                violations.push(format!(
                    "[D(T) > 3] nesting depth regressed from D = {ed} to D = {od} on `{k}`{loc}"
                ));
            }
            Some(&ed) if od < ed => {
                violations.push(format!(
                    "[D(T) > 3] nesting depth improved from D = {ed} to D = {od} on `{k}` — ratchet `{BASELINE_REL_PATH}` down!"
                ));
            }
            _ => {}
        }
    }
    for k in expected.type_depth_gt_3.keys() {
        if !obs.type_depth_gt_3.contains_key(k) {
            violations.push(format!(
                "[D(T) > 3] stale fixed entry `{k}` (`D <= 3` now) — delete from `{BASELINE_REL_PATH}`!"
            ));
        }
    }

    for (k, oreason) in &obs.boundary_tuple_violations {
        match expected.boundary_tuple_violations.get(k) {
            None => {
                let loc = tuple_loc
                    .get(k.as_str())
                    .map_or_else(String::new, |(f, l, ty)| format!(" at {f}:{l} (`{ty}`)"));
                violations.push(format!(
                    "[boundary-tuple] new {oreason} on `{k}`{loc} (define a named struct/enum instead)"
                ));
            }
            Some(ereason) if oreason != ereason => {
                let loc = tuple_loc
                    .get(k.as_str())
                    .map_or_else(String::new, |(f, l, ty)| format!(" at {f}:{l} (`{ty}`)"));
                violations.push(format!(
                    "[boundary-tuple] tuple shape changed from `{ereason}` to `{oreason}` on `{k}`{loc}"
                ));
            }
            _ => {}
        }
    }
    for k in expected.boundary_tuple_violations.keys() {
        if !obs.boundary_tuple_violations.contains_key(k) {
            violations.push(format!(
                "[boundary-tuple] stale fixed entry `{k}` — delete from `{BASELINE_REL_PATH}`!"
            ));
        }
    }

    for (k, &oc) in &obs.bounded_range_loops {
        match expected.bounded_range_loops.get(k) {
            None => {
                let loc = loop_loc
                    .get(k.as_str())
                    .map_or_else(String::new, |(f, l, hdr)| format!(" at {f}:{l} (`{hdr}`)"));
                violations.push(format!(
                    "[bounded-range-loop] new `for _ in 0..N` loop (count={oc}) in `{k}`{loc}"
                ));
            }
            Some(&ec) if oc > ec => {
                let loc = loop_loc
                    .get(k.as_str())
                    .map_or_else(String::new, |(f, l, hdr)| format!(" at {f}:{l} (`{hdr}`)"));
                violations.push(format!(
                    "[bounded-range-loop] `for _ in 0..N` count grew from {ec} to {oc} in `{k}`{loc}"
                ));
            }
            Some(&ec) if oc < ec => {
                violations.push(format!(
                    "[bounded-range-loop] `for _ in 0..N` count shrank from {ec} to {oc} in `{k}` — ratchet `{BASELINE_REL_PATH}` down!"
                ));
            }
            _ => {}
        }
    }
    for k in expected.bounded_range_loops.keys() {
        if !obs.bounded_range_loops.contains_key(k) {
            violations.push(format!(
                "[bounded-range-loop] stale fixed entry `{k}` — delete from `{BASELINE_REL_PATH}`!"
            ));
        }
    }

    if violations.is_empty() {
        violations.push(format!(
            "structural baseline differed from `{BASELINE_REL_PATH}`"
        ));
    }
    violations
}

pub fn assert_structural_baseline_conformance() {
    let root = workspace_root();
    let audit = workspace_audit();
    let baseline_path = root.join(BASELINE_REL_PATH);

    if std::env::var_os("EREK_WRITE_STRUCTURAL_BASELINE").is_some_and(|v| v == "1") {
        let json = serde_json::to_string_pretty(&audit.observed_baseline)
            .expect("serialize StructuralBaseline");
        fs::write(&baseline_path, format!("{json}\n"))
            .unwrap_or_else(|e| panic!("failed writing {}: {e}", baseline_path.display()));
        return;
    }

    let raw = fs::read_to_string(&baseline_path).unwrap_or_else(|e| {
        let obs = write_observed_snapshot(&root, &audit.observed_baseline);
        panic!(
            "missing {} ({e}); observed snapshot written to {}",
            baseline_path.display(),
            obs.display()
        )
    });
    let expected: StructuralBaseline = serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed parsing {}: {e}", baseline_path.display()));

    let violations = diff_structural_baselines(&audit.observed_baseline, &expected, Some(audit));
    if violations.is_empty() {
        return;
    }

    let snapshot_path = write_observed_snapshot(&root, &audit.observed_baseline);
    panic!(
        "Five-Pillar syn structural baseline violations ({}, observed snapshot written to {}):\n  {}",
        violations.len(),
        snapshot_path.display(),
        violations.join("\n  ")
    );
}

pub fn emit_review_packet_json_from_env() {
    let (Some(crate_name), Some(out_os)) = (
        std::env::var("EREK_REVIEW_PACKET_CRATE")
            .ok()
            .filter(|s| !s.is_empty()),
        std::env::var_os("EREK_REVIEW_PACKET_OUT").filter(|s| !s.is_empty()),
    ) else {
        eprintln!(
            "skipping emit_review_packet_json: EREK_REVIEW_PACKET_CRATE / EREK_REVIEW_PACKET_OUT unset"
        );
        return;
    };
    let out_path = PathBuf::from(out_os);
    let audit = workspace_audit();
    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if crate_name == "all" {
        let json = serde_json::to_string_pretty(&audit.crates).expect("serialize all crates");
        fs::write(&out_path, format!("{json}\n")).expect("write all crates JSON");
    } else {
        let rep = audit.crates.get(&crate_name).unwrap_or_else(|| {
            panic!(
                "unknown workspace crate `{crate_name}`; valid crates: {:?}",
                audit.crates.keys().collect::<Vec<_>>()
            )
        });
        let json = serde_json::to_string_pretty(rep).expect("serialize CrateAuditReport");
        fs::write(&out_path, format!("{json}\n")).expect("write CrateAuditReport JSON");
    }
}
