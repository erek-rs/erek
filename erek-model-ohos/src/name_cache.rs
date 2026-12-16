//! OpenHarmony `arkguard` / `ArkObfuscator` `nameCache.json` parser, deterministic
//! IR de-obfuscation pass, and unconditional zero-mutation [`erek_ir::SymbolOverlay`]
//! builder (`#70`, `#148`).
//!
//! Supports gray-box restoration of obfuscated ArkTS / JS modules when the
//! build-produced `nameCache.json` artifact (`IdentifierCache`,
//! `MemberMethodCache`, `PropertyCache`, and obfuscated file/record keys) is
//! available, in two complementary modes:
//!
//! - **Zero-mutation display & `--split-modules` overlay**
//!   ([`NameCache::to_symbol_overlay`] and class-masked
//!   [`NameCache::to_symbol_overlay_for_classes`], available unconditionally
//!   even under `--no-default-features`): builds an immutable
//!   [`erek_ir::SymbolOverlay`] covering matched OHOS [`ClassId`] records,
//!   symbolicated function display & unambiguous leaf names, unambiguous global
//!   `PropertyCache` entries, and forward-rewritten record path tables without
//!   mutating [`Module`] or interning into [`Module::sym`]. In hybrid bundles
//!   (such as RNOH `.abc` + `.hbc` merged modules), passing `eligible_classes`
//!   ensures foreign uncovered classes receive `None` for function names and
//!   skip `PropertyCache` rewrites.
//! - **In-place semantic IR restoration** ([`NameCache::apply_to_module`]):
//!   rewrites [`Module`] identifiers, lexical bindings, properties, and
//!   ESM import/export names while preserving strict `N20` determinism
//!   (`BTreeMap` / `BTreeSet` everywhere), append-only constant-pool safety
//!   (never mutating pooled string literals or JSON assets in place), and
//!   honest skipping of many-to-one obfuscation collisions.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use erek_ir::consts::{Const, ConstView, ObjectEntry};
use erek_ir::function::FunctionData;
use erek_ir::id::{ClassId, ConstId, FuncId, InstId, Sym, ValueId};
use erek_ir::module::{
    ClassRole, EsModule, ExportDecl, FuncRole, FunctionKind, ImportDecl, Module,
};
use erek_ir::op::{Op, PropKey, SuperKey};
use erek_ir::{Value, ValueDef};
use serde_json::Value as JsonValue;

use crate::ohmurl::OhmUrl;

/// Error returned when parsing a malformed or schema-invalid `arkguard`
/// `nameCache.json` payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NameCacheError {
    message: String,
}

impl NameCacheError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Human-readable error message describing why `nameCache.json` was rejected.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for NameCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for NameCacheError {}

/// Summary counters produced by [`NameCache::apply_to_module`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NameCacheApplyStats {
    /// Number of [`erek_ir::ClassData`] records matched to a per-file entry in [`NameCache`].
    pub matched_records: usize,
    /// Number of [`erek_ir::FunctionData`] leaf names restored.
    pub restored_functions: usize,
    /// Number of lexical-scope, parameter, local-debug, and TDZ-guard bindings restored.
    pub restored_locals: usize,
    /// Number of property accesses, stores, super-property keys, and object-literal keys restored.
    pub restored_properties: usize,
    /// Number of `ImportDecl` and `ExportDecl` binding entries restored.
    pub restored_exports_imports: usize,
    /// Number of obfuscated occurrences left untouched due to `> 1` distinct candidate originals.
    pub ambiguous_skipped: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ScopedCacheItem {
    scopes: Vec<String>,
    orig: String,
    obf: String,
    lines: Option<(u32, u32)>,
}

impl ScopedCacheItem {
    fn is_top_level(&self) -> bool {
        self.scopes.is_empty()
    }

    fn overlaps_lines(&self, span: (u32, u32)) -> bool {
        let Some((s, e)) = self.lines else {
            return false;
        };
        span.0 <= e && s <= span.1
    }

    fn matches_enclosing_scope(&self, scope_names: &BTreeSet<String>) -> bool {
        let Some(last_scope) = self.scopes.last() else {
            return false;
        };
        scope_names.contains(last_scope)
            || scope_names.contains(strip_arkguard_dup_suffix(last_scope))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct FileCacheEntry {
    orig_path: String,
    obf_name: Option<String>,
    identifiers: Vec<ScopedCacheItem>,
    member_methods: Vec<ScopedCacheItem>,
    ident_by_obf: BTreeMap<String, Vec<usize>>,
    method_by_obf: BTreeMap<String, Vec<usize>>,
    top_ident_origs_by_obf: BTreeMap<String, BTreeSet<String>>,
}

/// Parsed OpenHarmony `arkguard` `nameCache.json` symbolication and IR
/// restoration table.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NameCache {
    compile_sdk_version: Option<String>,
    entry_package_info: Option<String>,
    entry_pkg_prefix: Option<String>,
    prop_candidates: BTreeMap<String, BTreeSet<String>>,
    resolved_props: BTreeMap<String, String>,
    file_seg_candidates: BTreeMap<String, BTreeSet<String>>,
    resolved_file_segs: BTreeMap<String, String>,
    files: Vec<FileCacheEntry>,
    path_index: BTreeMap<String, Option<usize>>,
}

impl NameCache {
    /// Parse an `arkguard` `nameCache.json` document from a UTF-8 JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, NameCacheError> {
        let root: JsonValue = serde_json::from_str(json)
            .map_err(|e| NameCacheError::new(format!("invalid nameCache JSON: {e}")))?;
        Self::from_json_value(root)
    }

    /// Parse an `arkguard` `nameCache.json` document from a raw UTF-8 byte slice.
    pub fn from_json_slice(bytes: &[u8]) -> Result<Self, NameCacheError> {
        let root: JsonValue = serde_json::from_slice(bytes)
            .map_err(|e| NameCacheError::new(format!("invalid nameCache JSON: {e}")))?;
        Self::from_json_value(root)
    }

    /// Return `true` when this cache carries no per-file entries, property
    /// mappings, or filename mappings.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
            && self.prop_candidates.is_empty()
            && self.file_seg_candidates.is_empty()
    }

    /// Return `"compileSdkVersion"` from `nameCache.json`, when present and non-null.
    #[must_use]
    pub fn compile_sdk_version(&self) -> Option<&str> {
        self.compile_sdk_version.as_deref()
    }

    /// Return `"entryPackageInfo"` from `nameCache.json`, when present and non-null.
    #[must_use]
    pub fn entry_package_info(&self) -> Option<&str> {
        self.entry_package_info.as_deref()
    }

    /// Symbolicate an obfuscated property or method key via global
    /// `"PropertyCache"` iff it maps unambiguously to a single distinct non-empty
    /// original name (`orig != obf_prop`).
    #[must_use]
    pub fn symbolicate_property(&self, obf_prop: &str) -> Option<&str> {
        if is_reserved_prop_name(obf_prop) {
            return None;
        }
        self.resolved_props.get(obf_prop).map(String::as_str)
    }

    /// Return a dense `ClassId::index() -> bool` mask indicating which classes
    /// in `module` are covered by this [`NameCache`] for property symbolication:
    /// - `false` for all classes when `self.is_empty()`;
    /// - `true` for all classes when `self.files.is_empty()` (standalone
    ///   `PropertyCache` / `FileNameCache` without per-file entries);
    /// - otherwise `true` for classes matched by `match_class_to_file` (or all
    ///   classes when `is_standalone_module(module)` and at least one class matched,
    ///   and all `false` when zero classes matched).
    #[must_use]
    pub fn covered_classes(&self, module: &Module) -> Vec<bool> {
        let len = module.classes.len();
        if self.is_empty() {
            return vec![false; len];
        }
        if self.files.is_empty() {
            return vec![true; len];
        }
        let mut covered = vec![false; len];
        let mut any_matched = false;
        for (ci, slot) in covered.iter_mut().enumerate() {
            if self
                .match_class_to_file(module, ClassId::new(ci as u32))
                .is_some()
            {
                *slot = true;
                any_matched = true;
            }
        }
        if any_matched && is_standalone_module(module) {
            covered.fill(true);
        }
        covered
    }
}

impl NameCache {
    fn from_json_value(root: JsonValue) -> Result<Self, NameCacheError> {
        let JsonValue::Object(raw_root) = root else {
            return Err(NameCacheError::new(
                "nameCache.json root must be a JSON object",
            ));
        };

        let sorted_root: BTreeMap<String, JsonValue> = raw_root.into_iter().collect();
        let mut cache = Self::default();

        for (top_key, top_val) in sorted_root {
            match top_key.as_str() {
                "compileSdkVersion" => match top_val {
                    JsonValue::String(s) => cache.compile_sdk_version = Some(s),
                    JsonValue::Null => cache.compile_sdk_version = None,
                    _ => {
                        return Err(NameCacheError::new(
                            "compileSdkVersion must be a string or null",
                        ));
                    }
                },
                "entryPackageInfo" => match top_val {
                    JsonValue::String(s) => {
                        let pkg = s
                            .split('|')
                            .next()
                            .map(normalize_rel_path)
                            .filter(|p| !p.is_empty());
                        cache.entry_pkg_prefix = pkg;
                        cache.entry_package_info = Some(s);
                    }
                    JsonValue::Null => {
                        cache.entry_package_info = None;
                        cache.entry_pkg_prefix = None;
                    }
                    _ => {
                        return Err(NameCacheError::new(
                            "entryPackageInfo must be a string or null",
                        ));
                    }
                },
                "PropertyCache" => {
                    let pairs = parse_string_object(&top_val, "PropertyCache")?;
                    for (orig, obf) in pairs {
                        if !orig.is_empty() && !obf.is_empty() {
                            cache.prop_candidates.entry(obf).or_default().insert(orig);
                        }
                    }
                }
                "FileNameCache" => {
                    let pairs = parse_string_object(&top_val, "FileNameCache")?;
                    for (orig, obf) in pairs {
                        let orig_norm = normalize_rel_path(&orig);
                        let obf_norm = normalize_rel_path(&obf);
                        let orig_stem = strip_source_ext(&orig_norm).to_string();
                        let obf_stem = strip_source_ext(&obf_norm).to_string();
                        if !orig_stem.is_empty() && !obf_stem.is_empty() {
                            cache
                                .file_seg_candidates
                                .entry(obf_stem)
                                .or_default()
                                .insert(orig_stem);
                        }
                    }
                }
                _ => match top_val {
                    JsonValue::Object(file_map) => {
                        let entry = parse_file_entry(&top_key, file_map)?;
                        cache.files.push(entry);
                    }
                    JsonValue::String(_) | JsonValue::Null => {}
                    JsonValue::Array(_) | JsonValue::Bool(_) | JsonValue::Number(_) => {
                        return Err(NameCacheError::new(format!(
                            "unexpected non-object top-level entry {top_key:?}"
                        )));
                    }
                },
            }
        }

        cache
            .files
            .sort_by(|a, b| (&a.orig_path, &a.obf_name).cmp(&(&b.orig_path, &b.obf_name)));

        // Also feed aligned per-segment stems from `obfName` <-> `orig_path` into
        // `file_seg_candidates` (recording identity pairs too so collisions never
        // overwrite un-obfuscated segment names).
        for file in &cache.files {
            if let Some(obf_path) = &file.obf_name {
                let orig_segs: Vec<&str> = file.orig_path.split('/').collect();
                let obf_segs: Vec<&str> = obf_path.split('/').collect();
                if orig_segs.len() == obf_segs.len() {
                    for (o_seg, b_seg) in orig_segs.iter().zip(obf_segs.iter()) {
                        let o_stem = strip_source_ext(o_seg);
                        let b_stem = strip_source_ext(b_seg);
                        if !o_stem.is_empty() && !b_stem.is_empty() {
                            cache
                                .file_seg_candidates
                                .entry(b_stem.to_string())
                                .or_default()
                                .insert(o_stem.to_string());
                        }
                    }
                }
            }
        }

        for (obf, origs) in &cache.prop_candidates {
            if origs.len() == 1
                && let Some(orig) = origs.iter().next()
                && orig != obf
                && !orig.is_empty()
            {
                cache.resolved_props.insert(obf.clone(), orig.clone());
            }
        }
        for (obf, origs) in &cache.file_seg_candidates {
            if origs.len() == 1
                && let Some(orig) = origs.iter().next()
                && orig != obf
                && !orig.is_empty()
            {
                cache.resolved_file_segs.insert(obf.clone(), orig.clone());
            }
        }

        cache.rebuild_path_index();
        Ok(cache)
    }

    fn effective_entry_pkg(&self) -> Option<&str> {
        if let Some(pkg) = self.entry_pkg_prefix.as_deref() {
            return Some(pkg);
        }
        let mut shared: Option<&str> = None;
        for file in &self.files {
            for cand in [Some(file.orig_path.as_str()), file.obf_name.as_deref()]
                .into_iter()
                .flatten()
            {
                if let Some(m) = extract_module_prefix(cand) {
                    match shared {
                        None => shared = Some(m),
                        Some(prev) if prev == m => {}
                        Some(_) => return None,
                    }
                }
            }
        }
        shared
    }

    fn rebuild_path_index(&mut self) {
        let mut index: BTreeMap<String, Option<usize>> = BTreeMap::new();
        let entry_pkg = self.effective_entry_pkg();
        for (idx, file) in self.files.iter().enumerate() {
            for key in expand_path_variants(&file.orig_path, entry_pkg) {
                insert_non_colliding(&mut index, key, idx);
            }
            if let Some(obf) = &file.obf_name {
                for key in expand_path_variants(obf, entry_pkg) {
                    insert_non_colliding(&mut index, key, idx);
                }
            }
        }
        self.path_index = index;
    }

    fn build_record_path_tables(&self) -> (BTreeMap<String, String>, BTreeMap<String, String>) {
        let mut obf_index: BTreeMap<String, Option<usize>> = BTreeMap::new();
        let entry_pkg = self.effective_entry_pkg();
        let mut forward_file_segs: BTreeMap<&str, &str> = BTreeMap::new();
        for (obf_s, orig_s) in &self.resolved_file_segs {
            forward_file_segs.insert(orig_s.as_str(), obf_s.as_str());
        }

        for (idx, file) in self.files.iter().enumerate() {
            if let Some(obf) = &file.obf_name
                && obf != &file.orig_path
            {
                for key in expand_path_variants(obf, entry_pkg) {
                    insert_non_colliding(&mut obf_index, key, idx);
                }
            } else if !forward_file_segs.is_empty()
                && let Some(synth_obf) =
                    rewrite_segments_forward(&file.orig_path, &forward_file_segs)
            {
                for key in expand_path_variants(&synth_obf, entry_pkg) {
                    insert_non_colliding(&mut obf_index, key, idx);
                }
            }
        }

        let mut exact_paths = BTreeMap::new();
        for (key, slot) in obf_index {
            if let Some(idx) = slot {
                let orig = &self.files[idx].orig_path;
                if &key != orig && key != strip_source_ext(orig) {
                    exact_paths.insert(key, orig.clone());
                }
            }
        }

        (exact_paths, self.resolved_file_segs.clone())
    }

    /// Build an immutable, zero-mutation [`erek_ir::SymbolOverlay`] covering all
    /// matched records in `module` (`#148`).
    #[must_use]
    pub fn to_symbol_overlay(&self, module: &Module) -> erek_ir::SymbolOverlay {
        self.to_symbol_overlay_for_classes(module, None)
    }

    /// Build an immutable, zero-mutation [`erek_ir::SymbolOverlay`] for `module`,
    /// optionally intersecting class coverage with `eligible_classes` (for example,
    /// restricting symbolication to OpenHarmony `.abc` classes inside a hybrid
    /// RNOH merged module while leaving React Native `.hbc` classes untouched; `#148`).
    ///
    /// When zero classes in `module` remain covered after intersecting
    /// `eligible_classes`, returns an overlay with empty `properties`,
    /// `exact_record_paths`, and `record_segment_fallbacks` (`overlay.is_empty()`).
    #[must_use]
    pub fn to_symbol_overlay_for_classes(
        &self,
        module: &Module,
        eligible_classes: Option<&[bool]>,
    ) -> erek_ir::SymbolOverlay {
        let mut covered = self.covered_classes(module);
        if let Some(elig) = eligible_classes {
            for (idx, slot) in covered.iter_mut().enumerate() {
                *slot &= elig.get(idx).copied().unwrap_or(false);
            }
        }

        let mut functions =
            vec![erek_ir::symbol::FunctionSymbolOverride::default(); module.functions.len()];
        if !covered.contains(&true) {
            return erek_ir::SymbolOverlay::from_parts(erek_ir::symbol::SymbolOverlayParts {
                covered_classes: covered,
                functions,
                properties: BTreeMap::new(),
                exact_record_paths: BTreeMap::new(),
                record_segment_fallbacks: BTreeMap::new(),
            });
        }

        if !self.is_empty() && !module.functions.is_empty() {
            let is_standalone = is_standalone_module(module);
            let st = build_module_structure(module, is_standalone, false);

            let mut class_file_map: BTreeMap<ClassId, usize> = BTreeMap::new();
            for ci in 0..module.classes.len() {
                let cid = ClassId::new(ci as u32);
                if let Some(fidx) = self.match_class_to_file(module, cid) {
                    class_file_map.insert(cid, fidx);
                }
            }
            let restored_funcs = self.resolve_func_table(module, &st, &class_file_map, None);
            for (fi, fd) in module.functions.iter().enumerate() {
                if !covered.get(fd.class_id.index()).copied().unwrap_or(false) {
                    continue;
                }
                let fid = FuncId::new(fi as u32);
                let display = self.symbolicate_function_with_tables(
                    module,
                    fid,
                    &st,
                    &class_file_map,
                    &restored_funcs,
                );
                let leaf = restored_funcs.get(&fid).cloned();
                functions[fi] = erek_ir::symbol::FunctionSymbolOverride::new(display, leaf);
            }
        }

        let (exact_record_paths, record_segment_fallbacks) = self.build_record_path_tables();
        erek_ir::SymbolOverlay::from_parts(erek_ir::symbol::SymbolOverlayParts {
            covered_classes: covered,
            functions,
            properties: self.resolved_props.clone(),
            exact_record_paths,
            record_segment_fallbacks,
        })
    }

    /// Build a container-neutral `RecordPathMap` for `erek-decompile`
    /// `--split-modules` logical file path and relative-import restoration.
    #[cfg(feature = "decompile")]
    #[must_use]
    pub fn to_record_path_map(&self) -> erek_decompile::RecordPathMap {
        let (exact_paths, segment_fallbacks) = self.build_record_path_tables();
        erek_decompile::RecordPathMap {
            exact_paths,
            segment_fallbacks,
        }
    }
}

fn parse_string_object(
    val: &JsonValue,
    section: &str,
) -> Result<BTreeMap<String, String>, NameCacheError> {
    let JsonValue::Object(map) = val else {
        return Err(NameCacheError::new(format!(
            "{section} must be a JSON object of string values"
        )));
    };
    let mut out = BTreeMap::new();
    for (k, v) in map {
        let JsonValue::String(s) = v else {
            return Err(NameCacheError::new(format!(
                "{section} entry {k:?} must have a string value"
            )));
        };
        out.insert(k.clone(), s.clone());
    }
    Ok(out)
}

fn parse_file_entry(
    raw_orig_path: &str,
    raw_map: serde_json::Map<String, JsonValue>,
) -> Result<FileCacheEntry, NameCacheError> {
    let orig_path = normalize_rel_path(raw_orig_path);
    if orig_path.is_empty() {
        return Err(NameCacheError::new("file entry path must not be empty"));
    }
    let sorted_map: BTreeMap<String, JsonValue> = raw_map.into_iter().collect();
    let mut entry = FileCacheEntry {
        orig_path,
        ..FileCacheEntry::default()
    };

    for (field, val) in sorted_map {
        match field.as_str() {
            "obfName" => match val {
                JsonValue::String(s) => {
                    let norm = normalize_rel_path(&s);
                    if !norm.is_empty() {
                        entry.obf_name = Some(norm);
                    }
                }
                JsonValue::Null => entry.obf_name = None,
                _ => {
                    return Err(NameCacheError::new(format!(
                        "obfName in {raw_orig_path:?} must be a string or null"
                    )));
                }
            },
            "IdentifierCache" => {
                let pairs = parse_string_object(&val, "IdentifierCache")?;
                populate_scoped_items(
                    pairs,
                    &mut entry.identifiers,
                    &mut entry.ident_by_obf,
                    Some(&mut entry.top_ident_origs_by_obf),
                );
            }
            "MemberMethodCache" => {
                let pairs = parse_string_object(&val, "MemberMethodCache")?;
                populate_scoped_items(
                    pairs,
                    &mut entry.member_methods,
                    &mut entry.method_by_obf,
                    None,
                );
            }
            _ => match val {
                JsonValue::String(_) | JsonValue::Null => {}
                _ => {
                    return Err(NameCacheError::new(format!(
                        "invalid field {field:?} in file entry {raw_orig_path:?}"
                    )));
                }
            },
        }
    }

    Ok(entry)
}

fn populate_scoped_items(
    pairs: BTreeMap<String, String>,
    items: &mut Vec<ScopedCacheItem>,
    by_obf: &mut BTreeMap<String, Vec<usize>>,
    mut top_origs: Option<&mut BTreeMap<String, BTreeSet<String>>>,
) {
    for (raw_key, obf) in pairs {
        if obf.is_empty() {
            continue;
        }
        let Some((scopes, orig, lines)) = parse_scoped_key(&raw_key) else {
            continue;
        };
        let idx = items.len();
        if scopes.is_empty()
            && let Some(top_map) = top_origs.as_deref_mut()
        {
            top_map.entry(obf.clone()).or_default().insert(orig.clone());
        }
        by_obf.entry(obf.clone()).or_default().push(idx);
        items.push(ScopedCacheItem {
            scopes,
            orig,
            obf,
            lines,
        });
    }
}

type ParsedScopedKey = (Vec<String>, String, Option<(u32, u32)>);

fn parse_scoped_key(raw_key: &str) -> Option<ParsedScopedKey> {
    let (scoped_part, lines) = split_trailing_line_range(raw_key);
    let trimmed = scoped_part.strip_prefix('#').unwrap_or(scoped_part);
    if trimmed.is_empty() {
        return None;
    }
    let raw_segs: Vec<&str> = trimmed.split('#').collect();
    let raw_leaf = raw_segs.last().copied().unwrap_or("");
    let orig = strip_arkguard_dup_suffix(raw_leaf);
    if is_skipped_orig_ident(orig) {
        return None;
    }
    let scopes: Vec<String> = raw_segs[..raw_segs.len().saturating_sub(1)]
        .iter()
        .copied()
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    Some((scopes, orig.to_string(), lines))
}

fn split_trailing_line_range(raw: &str) -> (&str, Option<(u32, u32)>) {
    if let Some((before_end, end_str)) = raw.rsplit_once(':')
        && !end_str.is_empty()
        && end_str.bytes().all(|b| b.is_ascii_digit())
        && let Ok(end_line) = end_str.parse::<u32>()
        && let Some((before_start, start_str)) = before_end.rsplit_once(':')
        && !start_str.is_empty()
        && start_str.bytes().all(|b| b.is_ascii_digit())
        && let Ok(start_line) = start_str.parse::<u32>()
    {
        return (
            before_start,
            Some((start_line.min(end_line), start_line.max(end_line))),
        );
    }
    (raw, None)
}

fn strip_arkguard_dup_suffix(s: &str) -> &str {
    if let Some((prefix, suffix)) = s.rsplit_once('$')
        && !prefix.is_empty()
        && !suffix.is_empty()
        && suffix.bytes().all(|b| b.is_ascii_digit())
    {
        return prefix;
    }
    s
}

fn is_skipped_orig_ident(s: &str) -> bool {
    s.is_empty() || s.starts_with("__function") || s.starts_with("__anonymous")
}

fn is_reserved_prop_name(s: &str) -> bool {
    matches!(
        s,
        "" | "prototype" | "constructor" | "__proto__" | "default"
    )
}

fn normalize_rel_path(raw: &str) -> String {
    let replaced = if raw.contains('\\') {
        raw.replace('\\', "/")
    } else {
        raw.to_string()
    };
    let mut s = replaced.trim();
    loop {
        if let Some(rest) = s.strip_prefix("./") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix('/') {
            s = rest;
        } else {
            break;
        }
    }
    s.to_string()
}

fn strip_source_ext(path: &str) -> &str {
    for ext in [
        ".d.ets", ".d.ts", ".ets", ".tsx", ".ts", ".mjs", ".cjs", ".jsx", ".js", ".json",
    ] {
        if path.len() > ext.len()
            && let Some(stem) = path.strip_suffix(ext)
        {
            return stem;
        }
    }
    path
}

fn strip_es2abc_dup_caret(s: &str) -> Option<&str> {
    let (prefix, suffix) = s.rsplit_once('^')?;
    if !prefix.is_empty() && !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
        Some(prefix)
    } else {
        None
    }
}

fn extract_module_prefix(path: &str) -> Option<&str> {
    if let Some((mod_name, _)) = path.split_once("/src/main/")
        && !mod_name.is_empty()
        && !mod_name.contains('/')
    {
        return Some(mod_name);
    }
    if let Some((mod_name, rest)) = path.split_once('/')
        && !mod_name.is_empty()
        && mod_name != "src"
        && mod_name != "ets"
        && rest.starts_with("ets/")
    {
        return Some(mod_name);
    }
    None
}

fn expand_path_variants(raw_path: &str, entry_pkg: Option<&str>) -> Vec<String> {
    let p = normalize_rel_path(raw_path);
    if p.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut push_pair = |cand: String| {
        if cand.is_empty() {
            return;
        }
        let no_ext = strip_source_ext(&cand).to_string();
        if seen.insert(cand.clone()) {
            out.push(cand);
        }
        if !no_ext.is_empty() && seen.insert(no_ext.clone()) {
            out.push(no_ext);
        }
    };

    push_pair(p.clone());

    if let Some((mod_name, rest)) = p.split_once("/src/main/")
        && !mod_name.is_empty()
        && !mod_name.contains('/')
    {
        push_pair(format!("{mod_name}/{rest}"));
    } else if let Some((mod_name, rest)) = p.split_once('/')
        && !mod_name.is_empty()
        && mod_name != "src"
        && mod_name != "ets"
        && rest.starts_with("ets/")
    {
        push_pair(format!("{mod_name}/src/main/{rest}"));
    }

    if let Some(pkg) = entry_pkg.filter(|s| !s.is_empty()) {
        if let Some(after_sm) = p.strip_prefix("src/main/") {
            push_pair(format!("{pkg}/{p}"));
            push_pair(format!("{pkg}/{after_sm}"));
        } else if p.starts_with("ets/") {
            push_pair(format!("{pkg}/{p}"));
            push_pair(format!("{pkg}/src/main/{p}"));
        } else if !p.starts_with(&format!("{pkg}/"))
            && !p.contains("/src/main/")
            && !p.contains("/ets/")
            && !p.starts_with("oh_modules/")
            && !p.starts_with("pkg_modules/")
        {
            push_pair(format!("{pkg}/src/main/ets/{p}"));
            push_pair(format!("{pkg}/ets/{p}"));
        }
    }

    if let Some((mod_prefix, after_sme)) = p.split_once("/src/main/ets/") {
        if !mod_prefix.contains('/') && entry_pkg.is_some_and(|pkg| pkg == mod_prefix) {
            push_pair(format!("src/main/ets/{after_sme}"));
            push_pair(format!("ets/{after_sme}"));
        }
    } else if let Some(after_sme) = p.strip_prefix("src/main/ets/") {
        push_pair(format!("ets/{after_sme}"));
    } else if let Some(after_ets) = p.strip_prefix("ets/") {
        push_pair(format!("src/main/ets/{after_ets}"));
    } else if let Some((mod_prefix, after_ets)) = p.split_once("/ets/")
        && !mod_prefix.contains('/')
        && entry_pkg.is_some_and(|pkg| pkg == mod_prefix)
    {
        push_pair(format!("src/main/ets/{after_ets}"));
        push_pair(format!("ets/{after_ets}"));
    }

    out
}

fn insert_non_colliding(index: &mut BTreeMap<String, Option<usize>>, key: String, file_idx: usize) {
    match index.get_mut(&key) {
        None => {
            index.insert(key, Some(file_idx));
        }
        Some(Some(existing)) if *existing == file_idx => {}
        Some(slot) => {
            *slot = None;
        }
    }
}

fn split_ets_root_prefix(path: &str) -> (&str, &str) {
    if let Some((before, after)) = path.split_once("/src/main/ets/") {
        let prefix_len = before.len() + "/src/main/ets/".len();
        return (&path[..prefix_len], after);
    }
    if let Some(after) = path.strip_prefix("src/main/ets/") {
        return ("src/main/ets/", after);
    }
    if let Some((before, after)) = path.split_once("/ets/") {
        let prefix_len = before.len() + "/ets/".len();
        return (&path[..prefix_len], after);
    }
    if let Some(after) = path.strip_prefix("ets/") {
        return ("ets/", after);
    }
    ("", path)
}

fn rewrite_segments_forward(path: &str, forward_segs: &BTreeMap<&str, &str>) -> Option<String> {
    let (prefix, rel_tail) = split_ets_root_prefix(path);
    let mut changed = false;
    let mut out = Vec::new();
    for seg in rel_tail.split('/') {
        let stem = strip_source_ext(seg);
        let suffix = &seg[stem.len()..];
        if !stem.is_empty()
            && let Some(&obf_stem) = forward_segs.get(stem)
            && obf_stem != stem
        {
            changed = true;
            out.push(format!("{obf_stem}{suffix}"));
        } else {
            out.push(seg.to_string());
        }
    }
    changed.then(|| format!("{prefix}{}", out.join("/")))
}

fn rewrite_segments_reverse(path: &str, rev_segs: &BTreeMap<String, String>) -> Option<String> {
    if rev_segs.is_empty() {
        return None;
    }
    let (prefix, rel_tail) = split_ets_root_prefix(path);
    let mut changed = false;
    let mut out = Vec::new();
    for seg in rel_tail.split('/') {
        let stem = strip_source_ext(seg);
        let suffix = &seg[stem.len()..];
        if !stem.is_empty()
            && let Some(orig_stem) = rev_segs.get(stem)
            && orig_stem != stem
        {
            changed = true;
            out.push(format!("{orig_stem}{suffix}"));
        } else {
            out.push(seg.to_string());
        }
    }
    changed.then(|| format!("{prefix}{}", out.join("/")))
}

const SYNTHETIC_RECORD_DESCRIPTORS: &[&str] = &[
    "L_ESModuleRecord;",
    "L_ESScopeNamesRecord;",
    "L_ModuleRequestPhaseRecord;",
    "L_ESSlotNumberAnnotation;",
    "L_ESConcurrentModuleRequestsAnnotation;",
];

fn tail_from_module_root(path: &str) -> Option<String> {
    if path.starts_with("pkg_modules/")
        || path.contains("/pkg_modules/")
        || path.starts_with("oh_modules/")
        || path.contains("/oh_modules/")
    {
        return None;
    }
    if let Some((prefix, after_sm)) = path.split_once("/src/main/") {
        let mod_seg = prefix.rsplit('/').next().unwrap_or("");
        if !mod_seg.is_empty() {
            return Some(format!("{mod_seg}/src/main/{after_sm}"));
        }
    }
    if let Some((prefix, after_ets)) = path.split_once("/ets/") {
        let mut rsegs = prefix.rsplit('/');
        let last = rsegs.next().unwrap_or("");
        let mod_seg = if let Some(prev) = rsegs.next()
            && last.starts_with(&format!("{prev}@"))
        {
            prev
        } else {
            last
        };
        if !mod_seg.is_empty() && mod_seg != "main" && mod_seg != "src" {
            return Some(format!("{mod_seg}/ets/{after_ets}"));
        }
    }
    None
}

impl NameCache {
    fn extract_lookup_candidates(&self, raw: &str) -> Vec<String> {
        if raw.is_empty() || SYNTHETIC_RECORD_DESCRIPTORS.contains(&raw) {
            return Vec::new();
        }
        let stripped = OhmUrl::strip_descriptor(raw);
        if stripped.is_empty() || stripped == "_GLOBAL" || OhmUrl::is_sdk_specifier(stripped) {
            return Vec::new();
        }

        let mut seeds = Vec::new();
        if let Some(u) = OhmUrl::parse(stripped) {
            if u.is_external_sdk() {
                return Vec::new();
            }
            let imp = normalize_rel_path(u.import_path);
            if !u.bundle_name.is_empty()
                && let Some(without_bundle) = imp.strip_prefix(&format!("{}/", u.bundle_name))
            {
                seeds.push(without_bundle.to_string());
            } else if u.bundle_name.is_empty()
                && let Some((first, rest)) = imp.split_once('/')
                && first.contains('.')
                && rest.contains('/')
            {
                seeds.push(rest.to_string());
                if let Some((mod_seg, after_mod)) = rest.split_once('/')
                    && let Some((ver_seg, after_ver)) = after_mod.split_once('/')
                    && ver_seg.starts_with(&format!("{mod_seg}@"))
                {
                    seeds.push(format!("{mod_seg}/{after_ver}"));
                }
            }
            if !u.module_name.is_empty()
                && !imp.starts_with(&format!("{}/", u.module_name))
                && (u.bundle_name.is_empty() || !imp.starts_with(&format!("{}/", u.bundle_name)))
            {
                seeds.push(format!("{}/{imp}", u.module_name));
            }
            if let Some(mod_tail) = tail_from_module_root(&imp) {
                seeds.push(mod_tail);
            }
            seeds.push(imp);
        } else {
            let norm = normalize_rel_path(stripped);
            if let Some((first, rest)) = norm.split_once('/')
                && first.contains('.')
                && !rest.is_empty()
            {
                seeds.push(rest.to_string());
            }
            if let Some(mod_tail) = tail_from_module_root(&norm) {
                seeds.push(mod_tail);
            }
            seeds.push(norm);
        }

        let entry_pkg = self.effective_entry_pkg();
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for seed in &seeds {
            for k in expand_path_variants(seed, entry_pkg) {
                if seen.insert(k.clone()) {
                    out.push(k);
                }
            }
            if let Some(restored_seed) = rewrite_segments_reverse(seed, &self.resolved_file_segs) {
                for k in expand_path_variants(&restored_seed, entry_pkg) {
                    if seen.insert(k.clone()) {
                        out.push(k);
                    }
                }
            }
        }
        out
    }

    fn match_class_to_file(&self, module: &Module, cid: ClassId) -> Option<usize> {
        let cls = module.class(cid)?;
        let desc = module.sym.resolve(cls.descriptor).unwrap_or("");
        if cls.role == ClassRole::Metadata || SYNTHETIC_RECORD_DESCRIPTORS.contains(&desc) {
            return None;
        }

        let mut raw_sources: Vec<&str> = vec![desc];
        if let Some(mr) = module.class_module_record(cid)
            && let Some(mr_name) = module.sym.resolve(mr.name)
        {
            raw_sources.push(mr_name);
        }
        if let Some(sf) = cls.source_file
            && let Some(sf_str) = module.sym.resolve(sf)
        {
            raw_sources.push(sf_str);
        }
        for &fid in &cls.methods {
            if let Some(fd) = module.func(fid)
                && let Some(dbg) = &fd.debug
                && let Some(sf) = dbg.source_file
                && let Some(sf_str) = module.sym.resolve(sf)
            {
                raw_sources.push(sf_str);
            }
        }

        for src in raw_sources {
            for cand in self.extract_lookup_candidates(src) {
                if let Some(Some(file_idx)) = self.path_index.get(&cand) {
                    return Some(*file_idx);
                }
            }
        }
        None
    }
}

#[derive(Default)]
struct ModuleStructure {
    class_ctors: BTreeSet<FuncId>,
    member_owner: BTreeMap<FuncId, FuncId>,
    proto_store_func: BTreeMap<InstId, FuncId>,
    define_method_func: BTreeMap<InstId, FuncId>,
    define_func_parent: BTreeMap<FuncId, FuncId>,
    func_lines: Vec<Option<(u32, u32)>>,
    sdk_values: BTreeSet<ValueId>,
    sdk_heritage_funcs: BTreeSet<FuncId>,
    value_use_counts: BTreeMap<ValueId, usize>,
}

fn esm_for_class(module: &Module, cid: ClassId) -> Option<&EsModule> {
    module.class_es_module(cid)
}

fn is_sdk_import_load(module: &Module, cid: ClassId, is_standalone: bool, op: &Op) -> bool {
    let (imports, requests) = if let Some(esm) = esm_for_class(module, cid) {
        (esm.imports.as_slice(), esm.module_requests.as_slice())
    } else if is_standalone {
        (module.imports.as_slice(), module.module_requests.as_slice())
    } else {
        return false;
    };

    match op {
        Op::GetModuleNamespace { index } => requests
            .get(*index as usize)
            .and_then(|r| module.sym.resolve(r.specifier))
            .is_some_and(OhmUrl::is_sdk_specifier),
        Op::LoadModuleVar { index, kind } if !kind.is_local() => {
            let mut reg_idx = 0u32;
            for imp in imports {
                if let ImportDecl::Regular { module_request, .. } = imp {
                    if reg_idx == *index {
                        return module
                            .sym
                            .resolve(*module_request)
                            .is_some_and(OhmUrl::is_sdk_specifier);
                    }
                    reg_idx += 1;
                }
            }
            false
        }
        _ => false,
    }
}

fn build_module_structure(
    module: &Module,
    is_standalone: bool,
    need_inst_uses: bool,
) -> ModuleStructure {
    let mut st = ModuleStructure {
        func_lines: vec![None; module.functions.len()],
        ..ModuleStructure::default()
    };

    let mut method_buf = Vec::new();
    for (fi, fd) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        let mut min_l = u32::MAX;
        let mut max_l = 0u32;
        if let Some(dbg) = &fd.debug {
            for le in &dbg.line_table {
                if le.line > 0 {
                    min_l = min_l.min(le.line);
                    max_l = max_l.max(le.line);
                }
            }
        }

        let mut val_to_ctor: BTreeMap<ValueId, FuncId> = BTreeMap::new();
        let mut val_to_proto: BTreeMap<ValueId, FuncId> = BTreeMap::new();
        let mut val_to_df: BTreeMap<ValueId, FuncId> = BTreeMap::new();
        let mut val_to_closure: BTreeMap<ValueId, FuncId> = BTreeMap::new();
        let mut sdk_lex_slots: BTreeSet<u16> = BTreeSet::new();
        let mut sdk_prop_callees: BTreeSet<ValueId> = BTreeSet::new();

        for &bid in &fd.blocks {
            let Some(blk) = module.block(bid) else {
                continue;
            };
            for &iid in &blk.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(loc) = inst.loc
                    && loc.line > 0
                {
                    min_l = min_l.min(loc.line);
                    max_l = max_l.max(loc.line);
                }
                if need_inst_uses {
                    inst.op.for_each_operand(|op_v| {
                        *st.value_use_counts.entry(op_v).or_insert(0) += 1;
                    });
                }

                if let Some(res) = inst.result {
                    if need_inst_uses
                        && is_sdk_import_load(module, fd.class_id, is_standalone, &inst.op)
                    {
                        st.sdk_values.insert(res);
                    }
                    match &inst.op {
                        Op::Mov { src } => {
                            if need_inst_uses {
                                if st.sdk_values.contains(src) {
                                    st.sdk_values.insert(res);
                                }
                                if sdk_prop_callees.contains(src) {
                                    sdk_prop_callees.insert(res);
                                }
                            }
                            if let Some(&c) = val_to_ctor.get(src) {
                                val_to_ctor.insert(res, c);
                            }
                            if let Some(&p) = val_to_proto.get(src) {
                                val_to_proto.insert(res, p);
                            }
                            if let Some(&d) = val_to_df.get(src) {
                                val_to_df.insert(res, d);
                            }
                            if let Some(&cl) = val_to_closure.get(src) {
                                val_to_closure.insert(res, cl);
                            }
                        }
                        Op::Phi { entries }
                            if need_inst_uses
                                && !entries.is_empty()
                                && entries.iter().all(|e| st.sdk_values.contains(&e.value)) =>
                        {
                            st.sdk_values.insert(res);
                        }
                        Op::GetLexVar { level: 0, slot, .. }
                            if need_inst_uses && sdk_lex_slots.contains(slot) =>
                        {
                            st.sdk_values.insert(res);
                        }
                        Op::DefineClass(dc) | Op::DefineSendableClass(dc) => {
                            st.class_ctors.insert(dc.ctor);
                            val_to_ctor.insert(res, dc.ctor);
                            method_buf.clear();
                            module
                                .consts
                                .collect_method_refs(dc.members, &mut method_buf);
                            let is_sdk_sub = need_inst_uses
                                && dc.heritage.is_some_and(|h| st.sdk_values.contains(&h));
                            if is_sdk_sub {
                                st.sdk_heritage_funcs.insert(dc.ctor);
                            }
                            for &mf in &method_buf {
                                st.member_owner.insert(mf, dc.ctor);
                                if is_sdk_sub {
                                    st.sdk_heritage_funcs.insert(mf);
                                }
                            }
                        }
                        Op::LoadProp { object, name } => {
                            if need_inst_uses && st.sdk_values.contains(object) {
                                st.sdk_values.insert(res);
                                sdk_prop_callees.insert(res);
                            }
                            if module.sym.resolve(*name) == Some("prototype")
                                && let Some(&ctor) = val_to_ctor.get(object)
                            {
                                val_to_proto.insert(res, ctor);
                            }
                        }
                        Op::Call { callee, .. }
                            if need_inst_uses && sdk_prop_callees.contains(callee) =>
                        {
                            st.sdk_values.insert(res);
                        }
                        Op::DefineFunc { body, .. } => {
                            st.define_func_parent.entry(*body).or_insert(fid);
                            val_to_df.insert(res, *body);
                        }
                        Op::AllocClosure { func } => {
                            if let Some(&body) = val_to_df.get(func) {
                                val_to_closure.insert(res, body);
                            }
                        }
                        _ => {}
                    }
                }

                match &inst.op {
                    Op::PutLexVar {
                        level: 0,
                        slot,
                        value,
                        ..
                    } if need_inst_uses && st.sdk_values.contains(value) => {
                        sdk_lex_slots.insert(*slot);
                    }
                    Op::DefineMethod { object, func, .. } => {
                        let mfid = val_to_closure.get(func).or_else(|| val_to_df.get(func));
                        if let Some(&mf) = mfid {
                            st.define_method_func.insert(iid, mf);
                            if let Some(&ctor) = val_to_proto.get(object) {
                                st.member_owner.insert(mf, ctor);
                                if st.sdk_heritage_funcs.contains(&ctor) {
                                    st.sdk_heritage_funcs.insert(mf);
                                }
                            }
                        }
                    }
                    Op::DefineGetterSetterByValue {
                        obj,
                        getter,
                        setter,
                        ..
                    } => {
                        if let Some(&ctor) = val_to_proto.get(obj).or_else(|| val_to_ctor.get(obj))
                        {
                            let is_sdk_sub = st.sdk_heritage_funcs.contains(&ctor);
                            for acc_v in [getter, setter] {
                                if let Some(&mf) =
                                    val_to_closure.get(acc_v).or_else(|| val_to_df.get(acc_v))
                                {
                                    st.member_owner.insert(mf, ctor);
                                    if is_sdk_sub {
                                        st.sdk_heritage_funcs.insert(mf);
                                    }
                                }
                            }
                        }
                    }
                    Op::StoreProp { object, value, .. }
                    | Op::StoreOwnPropName { object, value, .. } => {
                        if let Some(&ctor) = val_to_proto.get(object)
                            && let Some(&mf) =
                                val_to_closure.get(value).or_else(|| val_to_df.get(value))
                        {
                            st.member_owner.insert(mf, ctor);
                            st.proto_store_func.insert(iid, mf);
                            if st.sdk_heritage_funcs.contains(&ctor) {
                                st.sdk_heritage_funcs.insert(mf);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if min_l <= max_l {
            st.func_lines[fi] = Some((min_l, max_l));
        }
    }

    st
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolveOutcome<'a> {
    Unchanged,
    Restored(&'a str),
    Ambiguous,
}

fn split_func_mangle(raw_name: &str) -> (&str, &str) {
    match raw_name.rfind('#') {
        Some(idx) => (&raw_name[..=idx], &raw_name[idx + 1..]),
        None => ("", raw_name),
    }
}

fn is_skipped_func(fd: &FunctionData, raw_name: &str, leaf: &str) -> bool {
    fd.is_external
        || fd.role == FuncRole::SyntheticHarness
        || fd.role == FuncRole::ModuleInit
        || fd.role == FuncRole::ClassStaticInit
        || raw_name == "func_main_0"
        || leaf == "func_main_0"
        || raw_name == "<cctor>"
        || leaf == "<cctor>"
        || leaf.starts_with('^')
        || is_reserved_prop_name(leaf)
        || is_skipped_orig_ident(leaf)
}

fn is_class_member_func(
    fd: &FunctionData,
    fid: FuncId,
    mangle_prefix: &str,
    st: &ModuleStructure,
) -> bool {
    if fd.kind == FunctionKind::Constructor || st.class_ctors.contains(&fid) {
        return false;
    }
    if st.member_owner.contains_key(&fid) {
        return true;
    }
    if st.define_func_parent.contains_key(&fid)
        || matches!(fd.kind, FunctionKind::Arrow | FunctionKind::AsyncArrow)
    {
        return false;
    }
    matches!(fd.kind, FunctionKind::Getter | FunctionKind::Setter)
        || mangle_prefix.contains('>')
        || mangle_prefix.contains('<')
}

fn finalize_distinct_origs<'a>(distinct: &BTreeSet<&'a str>, obf: &str) -> ResolveOutcome<'a> {
    match distinct.len() {
        0 => ResolveOutcome::Unchanged,
        1 => {
            let Some(&orig) = distinct.iter().next() else {
                return ResolveOutcome::Unchanged;
            };
            if orig == obf || orig.is_empty() {
                ResolveOutcome::Unchanged
            } else {
                ResolveOutcome::Restored(orig)
            }
        }
        _ => ResolveOutcome::Ambiguous,
    }
}

impl NameCache {
    fn resolve_prop_outcome(&self, obf_prop: &str) -> ResolveOutcome<'_> {
        if is_reserved_prop_name(obf_prop) {
            return ResolveOutcome::Unchanged;
        }
        let Some(origs) = self.prop_candidates.get(obf_prop) else {
            return ResolveOutcome::Unchanged;
        };
        match origs.len() {
            0 => ResolveOutcome::Unchanged,
            1 => {
                let Some(orig) = origs.iter().next() else {
                    return ResolveOutcome::Unchanged;
                };
                if orig == obf_prop || orig.is_empty() {
                    ResolveOutcome::Unchanged
                } else {
                    ResolveOutcome::Restored(orig.as_str())
                }
            }
            _ => ResolveOutcome::Ambiguous,
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "tiered resolution threads role flags, line span, and enclosing scope names"
    )]
    fn resolve_func_leaf<'a>(
        &'a self,
        file_opt: Option<&'a FileCacheEntry>,
        leaf: &str,
        is_ctor: bool,
        is_member: bool,
        is_top_fn: bool,
        fn_lines: Option<(u32, u32)>,
        enclosing_scopes: &BTreeSet<String>,
    ) -> ResolveOutcome<'a> {
        let exact = self.resolve_func_leaf_exact(
            file_opt,
            leaf,
            is_ctor,
            is_member,
            is_top_fn,
            fn_lines,
            enclosing_scopes,
        );
        if exact != ResolveOutcome::Unchanged {
            return exact;
        }
        if let Some(stripped) = strip_es2abc_dup_caret(leaf) {
            return self.resolve_func_leaf_exact(
                file_opt,
                stripped,
                is_ctor,
                is_member,
                is_top_fn,
                fn_lines,
                enclosing_scopes,
            );
        }
        ResolveOutcome::Unchanged
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "tiered resolution threads role flags, line span, and enclosing scope names"
    )]
    fn resolve_func_leaf_exact<'a>(
        &'a self,
        file_opt: Option<&'a FileCacheEntry>,
        leaf: &str,
        is_ctor: bool,
        is_member: bool,
        is_top_fn: bool,
        fn_lines: Option<(u32, u32)>,
        enclosing_scopes: &BTreeSet<String>,
    ) -> ResolveOutcome<'a> {
        if is_reserved_prop_name(leaf) || is_skipped_orig_ident(leaf) || leaf.starts_with('^') {
            return ResolveOutcome::Unchanged;
        }

        if let Some(file) = file_opt {
            let mut cands: Vec<&'a ScopedCacheItem> = Vec::new();
            if is_ctor {
                if let Some(indices) = file.ident_by_obf.get(leaf) {
                    for &i in indices {
                        let item = &file.identifiers[i];
                        if item.is_top_level() == is_top_fn {
                            cands.push(item);
                        }
                    }
                }
                if let Some(indices) = file.method_by_obf.get(leaf) {
                    for &i in indices {
                        let item = &file.member_methods[i];
                        if item.scopes.last().is_some_and(|s| s == &item.orig) {
                            cands.push(item);
                        }
                    }
                }
            } else if is_member {
                if let Some(indices) = file.method_by_obf.get(leaf) {
                    let top_set = file.top_ident_origs_by_obf.get(leaf);
                    for &i in indices {
                        let item = &file.member_methods[i];
                        let is_ctor_self = item.scopes.last().is_some_and(|s| s == &item.orig)
                            && top_set.is_some_and(|ts| ts.contains(&item.orig));
                        if !is_ctor_self {
                            cands.push(item);
                        }
                    }
                }
            } else if let Some(indices) = file.ident_by_obf.get(leaf) {
                for &i in indices {
                    let item = &file.identifiers[i];
                    if item.is_top_level() == is_top_fn {
                        cands.push(item);
                    }
                }
            }

            // Tier 1: (min_line, max_line) overlap
            if let Some(span) = fn_lines {
                let mut line_hits: Vec<&'a ScopedCacheItem> = cands
                    .iter()
                    .copied()
                    .filter(|it| it.overlaps_lines(span))
                    .collect();
                if !line_hits.is_empty() {
                    if !enclosing_scopes.is_empty() {
                        let scoped: Vec<&'a ScopedCacheItem> = line_hits
                            .iter()
                            .copied()
                            .filter(|it| it.matches_enclosing_scope(enclosing_scopes))
                            .collect();
                        if !scoped.is_empty() {
                            line_hits = scoped;
                        }
                    } else if is_ctor || (!is_member && is_top_fn) {
                        let top_only: Vec<&'a ScopedCacheItem> = line_hits
                            .iter()
                            .copied()
                            .filter(|it| it.is_top_level())
                            .collect();
                        if !top_only.is_empty() {
                            line_hits = top_only;
                        }
                    }
                    let mut distinct: BTreeSet<&'a str> = BTreeSet::new();
                    for it in &line_hits {
                        distinct.insert(it.orig.as_str());
                    }
                    if distinct.len() > 1 {
                        // Prefer tightest enclosing span when outer and inner scopes overlap.
                        if let Some(min_width) = line_hits
                            .iter()
                            .filter_map(|it| it.lines.map(|(s, e)| e.saturating_sub(s)))
                            .min()
                        {
                            let tight: BTreeSet<&'a str> = line_hits
                                .iter()
                                .filter(|it| {
                                    it.lines.map(|(s, e)| e.saturating_sub(s)) == Some(min_width)
                                })
                                .map(|it| it.orig.as_str())
                                .collect();
                            if !tight.is_empty() {
                                distinct = tight;
                            }
                        }
                    }
                    return finalize_distinct_origs(&distinct, leaf);
                }
            }

            // Tier 2: Role / scope match among candidates without conflicting line spans
            let mut role_hits: Vec<&'a ScopedCacheItem> = cands
                .iter()
                .copied()
                .filter(|it| fn_lines.is_none() || it.lines.is_none())
                .collect();
            if !role_hits.is_empty() {
                if !enclosing_scopes.is_empty() {
                    let scoped: Vec<&'a ScopedCacheItem> = role_hits
                        .iter()
                        .copied()
                        .filter(|it| it.matches_enclosing_scope(enclosing_scopes))
                        .collect();
                    if !scoped.is_empty() {
                        role_hits = scoped;
                    }
                } else if is_ctor || (!is_member && is_top_fn) {
                    let top_only: Vec<&'a ScopedCacheItem> = role_hits
                        .iter()
                        .copied()
                        .filter(|it| it.is_top_level())
                        .collect();
                    if !top_only.is_empty() {
                        role_hits = top_only;
                    }
                }
                let distinct: BTreeSet<&'a str> =
                    role_hits.iter().map(|it| it.orig.as_str()).collect();
                if !distinct.is_empty() {
                    return finalize_distinct_origs(&distinct, leaf);
                }
            }
        }

        // Tier 3: Unambiguous global PropertyCache fallback for class methods
        // (restricted to matched records when per-file cache entries exist).
        if is_member && (file_opt.is_some() || self.files.is_empty()) {
            return self.resolve_prop_outcome(leaf);
        }

        ResolveOutcome::Unchanged
    }
}

fn is_standalone_module(module: &Module) -> bool {
    let mut non_meta = 0usize;
    let mut has_global = false;
    for cls in &module.classes {
        let desc = module.sym.resolve(cls.descriptor).unwrap_or("");
        if cls.role == ClassRole::Metadata || SYNTHETIC_RECORD_DESCRIPTORS.contains(&desc) {
            continue;
        }
        non_meta += 1;
        if cls.role == ClassRole::Global || desc == "L_GLOBAL;" {
            has_global = true;
        }
    }
    has_global && non_meta == 1
}

impl NameCache {
    fn resolve_local_ident<'a>(
        &'a self,
        file: &'a FileCacheEntry,
        obf: &str,
        is_module_top: bool,
        span: Option<(u32, u32)>,
        fn_scopes: &BTreeSet<String>,
        allow_top_fallback: bool,
    ) -> ResolveOutcome<'a> {
        if matches!(
            obf,
            "" | "this" | "new.target" | "arguments" | "4funcObj" | "default"
        ) {
            return ResolveOutcome::Unchanged;
        }
        let Some(indices) = file.ident_by_obf.get(obf) else {
            return ResolveOutcome::Unchanged;
        };
        let all_items: Vec<&'a ScopedCacheItem> =
            indices.iter().map(|&i| &file.identifiers[i]).collect();

        if is_module_top {
            if let Some(sp) = span {
                let mut hits: Vec<&'a ScopedCacheItem> = all_items
                    .iter()
                    .copied()
                    .filter(|it| it.overlaps_lines(sp))
                    .collect();
                let top_hits: Vec<&'a ScopedCacheItem> = hits
                    .iter()
                    .copied()
                    .filter(|it| it.is_top_level())
                    .collect();
                if !top_hits.is_empty() {
                    hits = top_hits;
                }
                if !hits.is_empty() {
                    let distinct: BTreeSet<&'a str> =
                        hits.iter().map(|it| it.orig.as_str()).collect();
                    return finalize_distinct_origs(&distinct, obf);
                }
            }
            let top_hits: Vec<&'a ScopedCacheItem> = all_items
                .iter()
                .copied()
                .filter(|it| it.is_top_level() && (span.is_none() || it.lines.is_none()))
                .collect();
            let distinct: BTreeSet<&'a str> = top_hits.iter().map(|it| it.orig.as_str()).collect();
            return finalize_distinct_origs(&distinct, obf);
        }

        let scoped_items: Vec<&'a ScopedCacheItem> = all_items
            .iter()
            .copied()
            .filter(|it| !it.is_top_level())
            .collect();

        if let Some(sp) = span {
            let mut line_hits: Vec<&'a ScopedCacheItem> = scoped_items
                .iter()
                .copied()
                .filter(|it| it.overlaps_lines(sp))
                .collect();
            if !line_hits.is_empty() {
                if !fn_scopes.is_empty() {
                    let matched: Vec<&'a ScopedCacheItem> = line_hits
                        .iter()
                        .copied()
                        .filter(|it| it.matches_enclosing_scope(fn_scopes))
                        .collect();
                    if !matched.is_empty() {
                        line_hits = matched;
                    }
                }
                let mut distinct: BTreeSet<&'a str> =
                    line_hits.iter().map(|it| it.orig.as_str()).collect();
                if distinct.len() > 1
                    && let Some(min_w) = line_hits
                        .iter()
                        .filter_map(|it| it.lines.map(|(s, e)| e.saturating_sub(s)))
                        .min()
                {
                    distinct = line_hits
                        .iter()
                        .filter(|it| it.lines.map(|(s, e)| e.saturating_sub(s)) == Some(min_w))
                        .map(|it| it.orig.as_str())
                        .collect();
                }
                return finalize_distinct_origs(&distinct, obf);
            }
        }

        if !fn_scopes.is_empty() {
            let scope_hits: Vec<&'a ScopedCacheItem> = scoped_items
                .iter()
                .copied()
                .filter(|it| {
                    it.matches_enclosing_scope(fn_scopes) && (span.is_none() || it.lines.is_none())
                })
                .collect();
            if !scope_hits.is_empty() {
                let distinct: BTreeSet<&'a str> =
                    scope_hits.iter().map(|it| it.orig.as_str()).collect();
                return finalize_distinct_origs(&distinct, obf);
            }
        }

        if allow_top_fallback && let Some(origs) = file.top_ident_origs_by_obf.get(obf) {
            let distinct: BTreeSet<&'a str> = origs.iter().map(String::as_str).collect();
            return finalize_distinct_origs(&distinct, obf);
        }

        ResolveOutcome::Unchanged
    }

    fn resolve_top_ident<'a>(&'a self, file: &'a FileCacheEntry, obf: &str) -> ResolveOutcome<'a> {
        let Some(origs) = file.top_ident_origs_by_obf.get(obf) else {
            return ResolveOutcome::Unchanged;
        };
        let distinct: BTreeSet<&'a str> = origs.iter().map(String::as_str).collect();
        finalize_distinct_origs(&distinct, obf)
    }

    fn resolve_func_table(
        &self,
        module: &Module,
        st: &ModuleStructure,
        class_file_map: &BTreeMap<ClassId, usize>,
        mut stats: Option<&mut NameCacheApplyStats>,
    ) -> BTreeMap<FuncId, String> {
        let mut restored_func_leaf: BTreeMap<FuncId, String> = BTreeMap::new();
        let mut ctor_scopes: BTreeMap<FuncId, BTreeSet<String>> = BTreeMap::new();

        // Pass 1: resolve class constructors first so member methods know their
        // restored owning class name.
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            let is_ctor = fd.kind == FunctionKind::Constructor || st.class_ctors.contains(&fid);
            if !is_ctor {
                continue;
            }
            let raw_name = module.sym.resolve(fd.name).unwrap_or("");
            let (_, leaf) = split_func_mangle(raw_name);
            let mut cset = BTreeSet::new();
            if !leaf.is_empty() {
                cset.insert(leaf.to_string());
            }
            if !is_skipped_func(fd, raw_name, leaf) {
                let file_opt = class_file_map.get(&fd.class_id).map(|&i| &self.files[i]);
                let is_top_fn = st
                    .define_func_parent
                    .get(&fid)
                    .is_none_or(|&p| module.func(p).is_some_and(|pfd| pfd.role.is_module_init()));
                match self.resolve_func_leaf(
                    file_opt,
                    leaf,
                    true,
                    false,
                    is_top_fn,
                    st.func_lines[fi],
                    &BTreeSet::new(),
                ) {
                    ResolveOutcome::Restored(orig) => {
                        cset.insert(orig.to_string());
                        restored_func_leaf.insert(fid, orig.to_string());
                    }
                    ResolveOutcome::Ambiguous => {
                        if let Some(s) = stats.as_deref_mut() {
                            s.ambiguous_skipped += 1;
                        }
                    }
                    ResolveOutcome::Unchanged => {}
                }
            }
            ctor_scopes.insert(fid, cset);
        }

        // Pass 2: resolve class member methods and standalone/closure functions.
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            if fd.kind == FunctionKind::Constructor || st.class_ctors.contains(&fid) {
                continue;
            }
            let raw_name = module.sym.resolve(fd.name).unwrap_or("");
            let (mangle_prefix, leaf) = split_func_mangle(raw_name);
            if is_skipped_func(fd, raw_name, leaf) {
                continue;
            }
            let file_opt = class_file_map.get(&fd.class_id).map(|&i| &self.files[i]);
            let is_member = is_class_member_func(fd, fid, mangle_prefix, st);
            let mut enc = BTreeSet::new();
            if let Some(&ctor_fid) = st.member_owner.get(&fid)
                && let Some(cs) = ctor_scopes.get(&ctor_fid)
            {
                enc.extend(cs.iter().cloned());
            } else if let Some(&parent_fid) = st.define_func_parent.get(&fid)
                && let Some(pfd) = module.func(parent_fid)
                && !pfd.role.is_module_init()
            {
                let p_raw = module.sym.resolve(pfd.name).unwrap_or("");
                let (_, p_leaf) = split_func_mangle(p_raw);
                if p_leaf != "func_main_0" && !p_leaf.is_empty() {
                    enc.insert(p_leaf.to_string());
                    if let Some(stripped) = strip_es2abc_dup_caret(p_leaf) {
                        enc.insert(stripped.to_string());
                    }
                }
                if let Some(p_restored) = restored_func_leaf.get(&parent_fid) {
                    enc.insert(p_restored.clone());
                }
            }
            let is_top_fn = enc.is_empty();
            match self.resolve_func_leaf(
                file_opt,
                leaf,
                false,
                is_member,
                is_top_fn,
                st.func_lines[fi],
                &enc,
            ) {
                ResolveOutcome::Restored(orig) => {
                    restored_func_leaf.insert(fid, orig.to_string());
                }
                ResolveOutcome::Ambiguous => {
                    if let Some(s) = stats.as_deref_mut() {
                        s.ambiguous_skipped += 1;
                    }
                }
                ResolveOutcome::Unchanged => {}
            }
        }

        restored_func_leaf
    }
}

impl NameCache {
    /// Symbolicate a function [`FuncId`] in `module` to its restored
    /// `<orig_path>:<ClassName>[.<methodName>]` (or `<orig_path>:<funcName>`)
    /// display label without mutating `module`.
    ///
    /// Returns `None` when `self.is_empty()`, `fid` is out of bounds, external,
    /// a synthetic harness, or has neither a matched file entry nor an
    /// unambiguous `PropertyCache` method mapping.
    #[must_use]
    pub fn symbolicate_function(&self, module: &Module, fid: FuncId) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let fd = module.func(fid)?;
        if fd.is_external || fd.role == FuncRole::SyntheticHarness {
            return None;
        }
        let is_standalone = is_standalone_module(module);
        let st = build_module_structure(module, is_standalone, false);

        let mut class_file_map: BTreeMap<ClassId, usize> = BTreeMap::new();
        for ci in 0..module.classes.len() {
            let cid = ClassId::new(ci as u32);
            if let Some(fidx) = self.match_class_to_file(module, cid) {
                class_file_map.insert(cid, fidx);
            }
        }
        let restored_funcs = self.resolve_func_table(module, &st, &class_file_map, None);
        self.symbolicate_function_with_tables(module, fid, &st, &class_file_map, &restored_funcs)
    }

    /// Batch-symbolicate every [`FuncId`] (`0..module.functions.len()`) in
    /// `module` in `O(F + I)` time by computing module structure and resolved
    /// function tables once.
    #[must_use]
    pub fn symbolicate_module_functions(&self, module: &Module) -> Vec<Option<String>> {
        if self.is_empty() || module.functions.is_empty() {
            return vec![None; module.functions.len()];
        }
        let is_standalone = is_standalone_module(module);
        let st = build_module_structure(module, is_standalone, false);

        let mut class_file_map: BTreeMap<ClassId, usize> = BTreeMap::new();
        for ci in 0..module.classes.len() {
            let cid = ClassId::new(ci as u32);
            if let Some(fidx) = self.match_class_to_file(module, cid) {
                class_file_map.insert(cid, fidx);
            }
        }
        let restored_funcs = self.resolve_func_table(module, &st, &class_file_map, None);
        (0..module.functions.len())
            .map(|fi| {
                self.symbolicate_function_with_tables(
                    module,
                    FuncId::new(fi as u32),
                    &st,
                    &class_file_map,
                    &restored_funcs,
                )
            })
            .collect()
    }

    fn symbolicate_function_with_tables(
        &self,
        module: &Module,
        fid: FuncId,
        st: &ModuleStructure,
        class_file_map: &BTreeMap<ClassId, usize>,
        restored_funcs: &BTreeMap<FuncId, String>,
    ) -> Option<String> {
        let fd = module.func(fid)?;
        if fd.is_external || fd.role == FuncRole::SyntheticHarness {
            return None;
        }
        let raw_name = module.sym.resolve(fd.name).unwrap_or("");
        let (mangle_prefix, leaf) = split_func_mangle(raw_name);
        let is_ctor = fd.kind == FunctionKind::Constructor || st.class_ctors.contains(&fid);
        let is_member = is_class_member_func(fd, fid, mangle_prefix, st);
        let self_restored = restored_funcs.get(&fid).map(String::as_str);

        let owner_cls_label = |ctor_fid: FuncId| -> Option<String> {
            if let Some(r) = restored_funcs.get(&ctor_fid) {
                return Some(r.clone());
            }
            let cfd = module.func(ctor_fid)?;
            let (_, cleaf) = split_func_mangle(module.sym.resolve(cfd.name).unwrap_or(""));
            (!cleaf.is_empty()).then(|| cleaf.to_string())
        };

        if let Some(&file_idx) = class_file_map.get(&fd.class_id) {
            let orig_path = &self.files[file_idx].orig_path;
            if fd.role.is_module_init() || raw_name == "func_main_0" || leaf == "func_main_0" {
                return Some(format!("{orig_path}:func_main_0"));
            }
            if is_ctor {
                let cname = self_restored.unwrap_or(leaf);
                return Some(format!("{orig_path}:{cname}"));
            }
            if is_member {
                let mname = self_restored.unwrap_or(leaf);
                if let Some(&ctor_fid) = st.member_owner.get(&fid)
                    && let Some(cname) = owner_cls_label(ctor_fid)
                {
                    return Some(format!("{orig_path}:{cname}.{mname}"));
                }
                return Some(format!("{orig_path}:{mname}"));
            }

            // Walk DefineFunc parent chain iteratively with cycle guard for closures
            // (e.g. ViewPU / ViewV2 observeComponentCreation2 lambdas).
            let mut visited = BTreeSet::new();
            visited.insert(fid);
            let mut cur = fid;
            let mut host_method: Option<FuncId> = None;
            while let Some(&p) = st.define_func_parent.get(&cur) {
                if !visited.insert(p) {
                    break;
                }
                if let Some(pfd) = module.func(p)
                    && !pfd.role.is_module_init()
                    && module.sym.resolve(pfd.name) != Some("func_main_0")
                {
                    host_method = Some(p);
                }
                cur = p;
            }

            if let Some(hfid) = host_method
                && let Some(hfd) = module.func(hfid)
            {
                let h_raw = module.sym.resolve(hfd.name).unwrap_or("");
                let (_, h_leaf) = split_func_mangle(h_raw);
                let h_name = restored_funcs
                    .get(&hfid)
                    .map(String::as_str)
                    .unwrap_or(h_leaf);
                let prefix = if let Some(&ctor_fid) = st.member_owner.get(&hfid)
                    && let Some(cname) = owner_cls_label(ctor_fid)
                {
                    format!("{orig_path}:{cname}.{h_name}")
                } else {
                    format!("{orig_path}:{h_name}")
                };
                if let Some(rl) = self_restored {
                    return Some(format!("{prefix}#{rl}"));
                }
                return Some(prefix);
            }

            let fname = self_restored.unwrap_or(leaf);
            return Some(format!("{orig_path}:{fname}"));
        }

        if let Some(rl) = self_restored {
            return Some(rl.to_string());
        }
        None
    }

    fn resolve_target_file_top_ident<'a>(
        &'a self,
        cur_file: Option<&FileCacheEntry>,
        raw_specifier: &str,
        obf: &str,
    ) -> Option<ResolveOutcome<'a>> {
        let trimmed = raw_specifier.trim();
        let is_rel = trimmed.starts_with("./")
            || trimmed.starts_with("../")
            || trimmed.starts_with(".\\")
            || trimmed.starts_with("..\\");
        let resolved_rel = if is_rel {
            let cf = cur_file?;
            let base = cf.obf_name.as_deref().unwrap_or(&cf.orig_path);
            Some(resolve_relative_specifier(base, trimmed)?)
        } else {
            None
        };
        let lookup_spec = resolved_rel.as_deref().unwrap_or(trimmed);
        for cand in self.extract_lookup_candidates(lookup_spec) {
            if let Some(Some(fidx)) = self.path_index.get(&cand) {
                return Some(self.resolve_top_ident(&self.files[*fidx], obf));
            }
        }
        None
    }

    fn restore_esm_decls(
        &self,
        sym_table: &mut erek_ir::SymbolTable,
        cur_file: Option<&FileCacheEntry>,
        imports: &mut [ImportDecl],
        exports: &mut [ExportDecl],
        stats: &mut NameCacheApplyStats,
    ) {
        for imp in imports.iter_mut() {
            match imp {
                ImportDecl::Regular {
                    local_name,
                    import_name,
                    module_request,
                } => {
                    let req_str = sym_table.resolve(*module_request).unwrap_or("").to_string();
                    let is_sdk = OhmUrl::is_sdk_specifier(&req_str);
                    let old_local = sym_table.resolve(*local_name).unwrap_or("").to_string();
                    let old_imp = sym_table.resolve(*import_name).unwrap_or("").to_string();
                    let mut changed = false;
                    let mut new_imp_str: Option<String> = None;

                    if !is_sdk && !is_reserved_prop_name(&old_imp) {
                        let imp_out = match self
                            .resolve_target_file_top_ident(cur_file, &req_str, &old_imp)
                        {
                            Some(ResolveOutcome::Unchanged) => self.resolve_prop_outcome(&old_imp),
                            Some(out) => out,
                            None if self.files.is_empty() => self.resolve_prop_outcome(&old_imp),
                            None => ResolveOutcome::Unchanged,
                        };
                        match imp_out {
                            ResolveOutcome::Restored(orig) => {
                                *import_name = sym_table.intern(orig);
                                new_imp_str = Some(orig.to_string());
                                changed = true;
                            }
                            ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                            ResolveOutcome::Unchanged => {}
                        }
                    }

                    if !old_local.is_empty() && old_local != "default" {
                        let local_out = cur_file
                            .map(|f| self.resolve_top_ident(f, &old_local))
                            .unwrap_or(ResolveOutcome::Unchanged);
                        match local_out {
                            ResolveOutcome::Restored(orig) => {
                                *local_name = sym_table.intern(orig);
                                changed = true;
                            }
                            ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                            ResolveOutcome::Unchanged => {
                                if !is_sdk
                                    && old_local == old_imp
                                    && let Some(ni) = &new_imp_str
                                {
                                    *local_name = sym_table.intern(ni);
                                    changed = true;
                                }
                            }
                        }
                    }
                    if changed {
                        stats.restored_exports_imports += 1;
                    }
                }
                ImportDecl::Namespace { local_name, .. } => {
                    let old_local = sym_table.resolve(*local_name).unwrap_or("").to_string();
                    if let Some(f) = cur_file
                        && !old_local.is_empty()
                    {
                        match self.resolve_top_ident(f, &old_local) {
                            ResolveOutcome::Restored(orig) => {
                                *local_name = sym_table.intern(orig);
                                stats.restored_exports_imports += 1;
                            }
                            ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                            ResolveOutcome::Unchanged => {}
                        }
                    }
                }
            }
        }

        for exp in exports.iter_mut() {
            match exp {
                ExportDecl::Local {
                    local_name,
                    export_name,
                } => {
                    let old_local = sym_table.resolve(*local_name).unwrap_or("").to_string();
                    let old_exp = sym_table.resolve(*export_name).unwrap_or("").to_string();
                    let mut changed = false;
                    let mut restored_local: Option<String> = None;

                    if !is_reserved_prop_name(&old_local) {
                        let l_out = cur_file
                            .map(|f| self.resolve_top_ident(f, &old_local))
                            .filter(|&o| o != ResolveOutcome::Unchanged)
                            .unwrap_or_else(|| self.resolve_prop_outcome(&old_local));
                        match l_out {
                            ResolveOutcome::Restored(orig) => {
                                *local_name = sym_table.intern(orig);
                                restored_local = Some(orig.to_string());
                                changed = true;
                            }
                            ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                            ResolveOutcome::Unchanged => {}
                        }
                    }
                    if !is_reserved_prop_name(&old_exp) {
                        let e_out = cur_file
                            .map(|f| self.resolve_top_ident(f, &old_exp))
                            .filter(|&o| o != ResolveOutcome::Unchanged)
                            .unwrap_or_else(|| self.resolve_prop_outcome(&old_exp));
                        match e_out {
                            ResolveOutcome::Restored(orig) => {
                                *export_name = sym_table.intern(orig);
                                changed = true;
                            }
                            ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                            ResolveOutcome::Unchanged => {
                                if old_exp == old_local
                                    && let Some(rl) = &restored_local
                                {
                                    *export_name = sym_table.intern(rl);
                                    changed = true;
                                }
                            }
                        }
                    }
                    if changed {
                        stats.restored_exports_imports += 1;
                    }
                }
                ExportDecl::Indirect {
                    export_name,
                    import_name,
                    module_request,
                } => {
                    let req_str = sym_table.resolve(*module_request).unwrap_or("").to_string();
                    let is_sdk = OhmUrl::is_sdk_specifier(&req_str);
                    let old_imp = sym_table.resolve(*import_name).unwrap_or("").to_string();
                    let old_exp = sym_table.resolve(*export_name).unwrap_or("").to_string();
                    let mut changed = false;

                    if !is_sdk && !is_reserved_prop_name(&old_imp) {
                        let i_out = match self
                            .resolve_target_file_top_ident(cur_file, &req_str, &old_imp)
                        {
                            Some(ResolveOutcome::Unchanged) => self.resolve_prop_outcome(&old_imp),
                            Some(out) => out,
                            None if self.files.is_empty() => self.resolve_prop_outcome(&old_imp),
                            None => ResolveOutcome::Unchanged,
                        };
                        match i_out {
                            ResolveOutcome::Restored(orig) => {
                                *import_name = sym_table.intern(orig);
                                changed = true;
                            }
                            ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                            ResolveOutcome::Unchanged => {}
                        }
                    }
                    if !is_reserved_prop_name(&old_exp) {
                        let e_out = cur_file
                            .map(|f| self.resolve_top_ident(f, &old_exp))
                            .filter(|&o| o != ResolveOutcome::Unchanged)
                            .unwrap_or_else(|| self.resolve_prop_outcome(&old_exp));
                        match e_out {
                            ResolveOutcome::Restored(orig) => {
                                *export_name = sym_table.intern(orig);
                                changed = true;
                            }
                            ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                            ResolveOutcome::Unchanged => {}
                        }
                    }
                    if changed {
                        stats.restored_exports_imports += 1;
                    }
                }
                ExportDecl::Star { .. } => {}
            }
        }
    }
}

fn resolve_relative_specifier(base_file: &str, rel_spec: &str) -> Option<String> {
    let norm_base = normalize_rel_path(base_file);
    let parent_dir = norm_base.rsplit_once('/').map_or("", |(dir, _)| dir);
    let mut stack: Vec<&str> = if parent_dir.is_empty() {
        Vec::new()
    } else {
        parent_dir.split('/').filter(|s| !s.is_empty()).collect()
    };
    let rel_posix = if rel_spec.contains('\\') {
        std::borrow::Cow::Owned(rel_spec.replace('\\', "/"))
    } else {
        std::borrow::Cow::Borrowed(rel_spec)
    };
    for seg in rel_posix.trim().split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                stack.pop()?;
            }
            part => stack.push(part),
        }
    }
    (!stack.is_empty()).then(|| stack.join("/"))
}

struct FuncLocalSpanIndex {
    n: usize,
    pos_of_inst: BTreeMap<InstId, usize>,
    seg: Vec<(u32, u32)>,
}

impl FuncLocalSpanIndex {
    fn build(module: &Module, blk_ids: &[erek_ir::id::BlockId]) -> Self {
        let mut pos_of_inst = BTreeMap::new();
        let mut leaves: Vec<(u32, u32)> = Vec::new();
        for &bid in blk_ids {
            let Some(blk) = module.block(bid) else {
                continue;
            };
            for &iid in &blk.insts {
                let idx = leaves.len();
                pos_of_inst.entry(iid).or_insert(idx);
                let span = module
                    .inst(iid)
                    .and_then(|inst| inst.loc)
                    .filter(|loc| loc.line > 0)
                    .map_or((u32::MAX, 0), |loc| (loc.line, loc.line));
                leaves.push(span);
            }
        }
        let n = leaves.len();
        let mut seg = vec![(u32::MAX, 0); n.saturating_mul(2)];
        for (i, &leaf) in leaves.iter().enumerate() {
            seg[n + i] = leaf;
        }
        for i in (1..n).rev() {
            let l = seg[i * 2];
            let r = seg[i * 2 + 1];
            seg[i] = (l.0.min(r.0), l.1.max(r.1));
        }
        Self {
            n,
            pos_of_inst,
            seg,
        }
    }

    fn query(&self, start: InstId, end: InstId) -> Option<(u32, u32)> {
        if self.n == 0 {
            return None;
        }
        let &s_pos = self.pos_of_inst.get(&start)?;
        let e_pos = match self.pos_of_inst.get(&end) {
            Some(&ep) if ep < s_pos => return None,
            Some(&ep) => ep,
            None => self.n - 1,
        };
        let mut l = s_pos + self.n;
        let mut r = e_pos + self.n;
        let mut min_l = u32::MAX;
        let mut max_l = 0u32;
        while l <= r {
            if !l.is_multiple_of(2) {
                min_l = min_l.min(self.seg[l].0);
                max_l = max_l.max(self.seg[l].1);
                l += 1;
            }
            if r.is_multiple_of(2) {
                min_l = min_l.min(self.seg[r].0);
                max_l = max_l.max(self.seg[r].1);
                if r == 0 {
                    break;
                }
                r -= 1;
            }
            l /= 2;
            r /= 2;
        }
        (min_l <= max_l).then_some((min_l, max_l))
    }
}

fn rewrite_class_members_const(
    members_cid: ConstId,
    restored_funcs: &BTreeMap<FuncId, String>,
    module: &mut Module,
) -> Option<ConstId> {
    enum MembersShape {
        Array(Vec<ConstId>),
        Object(Vec<ObjectEntry>),
    }
    let shape = match module.consts.get(members_cid)? {
        ConstView::ArrayLiteral(items) => MembersShape::Array(items.to_vec()),
        ConstView::ObjectLiteral(entries) => MembersShape::Object(entries.to_vec()),
        _ => return None,
    };
    match shape {
        MembersShape::Array(mut new_items) => {
            let mut changed = false;
            let mut pending_str_idx: Option<usize> = None;
            for idx in 0..new_items.len() {
                let cid = new_items[idx];
                match module.consts.get(cid) {
                    Some(ConstView::String(_)) => {
                        pending_str_idx = Some(idx);
                    }
                    Some(ConstView::MethodRef { func, .. }) => {
                        if let Some(sidx) = pending_str_idx.take()
                            && let Some(new_leaf) = restored_funcs.get(&func)
                            && let Some(ConstView::String(old_sym)) =
                                module.consts.get(new_items[sidx])
                        {
                            let old_s = module.sym.resolve(old_sym).unwrap_or("");
                            if !is_reserved_prop_name(old_s) && old_s != new_leaf {
                                let new_sym = module.sym.intern(new_leaf);
                                new_items[sidx] = module.consts.push(Const::String(new_sym));
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
            changed.then(|| module.consts.push_array(&new_items))
        }
        MembersShape::Object(mut new_entries) => {
            let mut changed = false;
            for entry in &mut new_entries {
                if let Some(ConstView::MethodRef { func, .. }) = module.consts.get(entry.value)
                    && let Some(new_leaf) = restored_funcs.get(&func)
                    && let Some(ConstView::String(old_sym)) = module.consts.get(entry.key)
                {
                    let old_s = module.sym.resolve(old_sym).unwrap_or("");
                    if !is_reserved_prop_name(old_s) && old_s != new_leaf {
                        let new_sym = module.sym.intern(new_leaf);
                        entry.key = module.consts.push(Const::String(new_sym));
                        changed = true;
                    }
                }
            }
            changed.then(|| module.consts.push_object(&new_entries))
        }
    }
}

impl NameCache {
    #[allow(
        clippy::too_many_arguments,
        reason = "scope-names constant rewriter passes context span, scopes, module, and stats"
    )]
    fn rewrite_scope_names_const(
        &self,
        sn_cid: ConstId,
        file: &FileCacheEntry,
        is_mod_top: bool,
        span: Option<(u32, u32)>,
        fn_scopes: &BTreeSet<String>,
        allow_top_fallback: bool,
        module: &mut Module,
        stats: &mut NameCacheApplyStats,
    ) -> Option<ConstId> {
        let ConstView::ArrayLiteral(items) = module.consts.get(sn_cid)? else {
            return None;
        };
        let mut new_items = items.to_vec();
        let mut changed = false;
        for item_slot in &mut new_items {
            let item_cid = *item_slot;
            match module.consts.get(item_cid) {
                Some(ConstView::String(old_sym)) => {
                    let old_s = module.sym.resolve(old_sym).unwrap_or("").to_string();
                    match self.resolve_local_ident(
                        file,
                        &old_s,
                        is_mod_top,
                        span,
                        fn_scopes,
                        allow_top_fallback,
                    ) {
                        ResolveOutcome::Restored(orig) => {
                            let new_sym = module.sym.intern(orig);
                            *item_slot = module.consts.push(Const::String(new_sym));
                            stats.restored_locals += 1;
                            changed = true;
                        }
                        ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                        ResolveOutcome::Unchanged => {}
                    }
                }
                Some(ConstView::ArrayLiteral(inner)) => {
                    let mut new_inner = inner.to_vec();
                    let mut inner_changed = false;
                    for inner_slot in &mut new_inner {
                        if let Some(ConstView::String(old_sym)) = module.consts.get(*inner_slot) {
                            let old_s = module.sym.resolve(old_sym).unwrap_or("").to_string();
                            match self.resolve_local_ident(
                                file,
                                &old_s,
                                is_mod_top,
                                span,
                                fn_scopes,
                                allow_top_fallback,
                            ) {
                                ResolveOutcome::Restored(orig) => {
                                    let new_sym = module.sym.intern(orig);
                                    *inner_slot = module.consts.push(Const::String(new_sym));
                                    stats.restored_locals += 1;
                                    inner_changed = true;
                                }
                                ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                                ResolveOutcome::Unchanged => {}
                            }
                        }
                    }
                    if inner_changed {
                        *item_slot = module.consts.push_array(&new_inner);
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        changed.then(|| module.consts.push_array(&new_items))
    }

    fn rewrite_alloc_object_shape(
        &self,
        shape_cid: ConstId,
        module: &mut Module,
        stats: &mut NameCacheApplyStats,
    ) -> Option<ConstId> {
        let ConstView::ObjectLiteral(entries) = module.consts.get(shape_cid)? else {
            return None;
        };
        let mut new_entries = entries.to_vec();
        let mut changed = false;
        for entry in &mut new_entries {
            if let Some(ConstView::String(old_sym)) = module.consts.get(entry.key) {
                let old_k = module.sym.resolve(old_sym).unwrap_or("").to_string();
                match self.resolve_prop_outcome(&old_k) {
                    ResolveOutcome::Restored(orig) => {
                        let new_sym = module.sym.intern(orig);
                        entry.key = module.consts.push(Const::String(new_sym));
                        stats.restored_properties += 1;
                        changed = true;
                    }
                    ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                    ResolveOutcome::Unchanged => {}
                }
            }
        }
        changed.then(|| module.consts.push_object(&new_entries))
    }
}

impl NameCache {
    fn apply_prop_sym(
        &self,
        sym_slot: &mut Sym,
        sym_table: &mut erek_ir::SymbolTable,
        stats: &mut NameCacheApplyStats,
    ) {
        let old = sym_table.resolve(*sym_slot).unwrap_or("").to_string();
        match self.resolve_prop_outcome(&old) {
            ResolveOutcome::Restored(orig) => {
                *sym_slot = sym_table.intern(orig);
                stats.restored_properties += 1;
            }
            ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
            ResolveOutcome::Unchanged => {}
        }
    }

    /// Apply this [`NameCache`] deterministically to `module`, restoring
    /// obfuscated function, class, lexical-scope, parameter/local debug,
    /// import/export binding, and property names in place while appending any
    /// updated array/object shapes via `module.consts.push(...)` without ever
    /// mutating existing constant-pool entries.
    pub fn apply_to_module(&self, module: &mut Module) -> NameCacheApplyStats {
        let mut stats = NameCacheApplyStats::default();
        if self.is_empty() {
            return stats;
        }

        let mut class_file_map: BTreeMap<ClassId, usize> = BTreeMap::new();
        for ci in 0..module.classes.len() {
            let cid = ClassId::new(ci as u32);
            if let Some(fidx) = self.match_class_to_file(module, cid) {
                class_file_map.insert(cid, fidx);
            }
        }
        stats.matched_records = class_file_map.len();
        if !self.files.is_empty() && class_file_map.is_empty() {
            return stats;
        }

        let is_standalone = is_standalone_module(module);
        let st = build_module_structure(module, is_standalone, true);

        let mut record_scope_remap: BTreeMap<(ClassId, ConstId), ConstId> = BTreeMap::new();
        for (&cid, &fidx) in &class_file_map {
            let is_glob = {
                let cls = &module.classes[cid.index()];
                let desc = module.sym.resolve(cls.descriptor).unwrap_or("");
                cls.role == ClassRole::Global || desc == "L_GLOBAL;"
            };
            if is_standalone && is_glob {
                let new_sf = module.sym.intern(&self.files[fidx].orig_path);
                module.classes[cid.index()].source_file = Some(new_sf);
            }
            if let Some(old_sn) = module.classes[cid.index()].scope_names
                && let Some(new_sn) = self.rewrite_scope_names_const(
                    old_sn,
                    &self.files[fidx],
                    true,
                    None,
                    &BTreeSet::new(),
                    true,
                    module,
                    &mut stats,
                )
            {
                module.classes[cid.index()].scope_names = Some(new_sn);
                record_scope_remap.insert((cid, old_sn), new_sn);
            }
        }

        // Restore per-record and standalone ImportDecl / ExportDecl bindings.
        for ci in 0..module.classes.len() {
            let cid = ClassId::new(ci as u32);
            let cur_file = class_file_map.get(&cid).map(|&i| &self.files[i]);
            if !self.files.is_empty() && cur_file.is_none() {
                continue;
            }
            if let Some(mid) = module.classes[ci].module_record {
                let Module {
                    sym,
                    module_records,
                    ..
                } = module;
                if let Some(esm) = module_records
                    .get_mut(mid.index())
                    .and_then(|mr| mr.as_esm_mut())
                {
                    self.restore_esm_decls(
                        sym,
                        cur_file,
                        &mut esm.imports,
                        &mut esm.exports,
                        &mut stats,
                    );
                }
            }
        }
        if is_standalone && (!module.imports.is_empty() || !module.exports.is_empty()) {
            let glob_file = class_file_map.values().next().map(|&i| &self.files[i]);
            let Module {
                sym,
                imports,
                exports,
                ..
            } = module;
            self.restore_esm_decls(sym, glob_file, imports, exports, &mut stats);
        }

        // Resolve function leaf names before mutating function bodies so
        // DefineClass.members / DefineMethod / prototype stores update in lockstep.
        let restored_funcs =
            self.resolve_func_table(module, &st, &class_file_map, Some(&mut stats));
        let mut orig_func_leaves: Vec<String> = Vec::with_capacity(module.functions.len());
        for fd in &module.functions {
            let raw = module.sym.resolve(fd.name).unwrap_or("");
            let (_, leaf) = split_func_mangle(raw);
            orig_func_leaves.push(leaf.to_string());
        }
        for (&fid, new_leaf) in &restored_funcs {
            let raw = module
                .sym
                .resolve(module.functions[fid.index()].name)
                .unwrap_or("")
                .to_string();
            let (prefix, _) = split_func_mangle(&raw);
            let new_full = format!("{prefix}{new_leaf}");
            let new_sym = module.sym.intern(&new_full);
            module.functions[fid.index()].name = new_sym;
            stats.restored_functions += 1;
        }

        // Restore debug locals/params and instruction operands per function.
        for fi in 0..module.functions.len() {
            let fid = FuncId::new(fi as u32);
            let (fd_cid, is_mod_top, skip_body, blk_ids) = {
                let fd = &module.functions[fi];
                let raw = module.sym.resolve(fd.name).unwrap_or("");
                let (_, leaf) = split_func_mangle(raw);
                let skip = fd.is_external
                    || fd.role == FuncRole::SyntheticHarness
                    || fd.role == FuncRole::ClassStaticInit
                    || raw == "<cctor>"
                    || leaf == "<cctor>";
                let mod_top =
                    fd.role.is_module_init() || raw == "func_main_0" || leaf == "func_main_0";
                (fd.class_id, mod_top, skip, fd.blocks.clone())
            };
            if skip_body {
                continue;
            }
            let record_covered = self.files.is_empty()
                || class_file_map.contains_key(&fd_cid)
                || (is_standalone && !class_file_map.is_empty());
            if !record_covered {
                continue;
            }

            let mut fn_scopes = BTreeSet::new();
            let mut in_sdk_subclass = st.sdk_heritage_funcs.contains(&fid);
            let mut cur = fid;
            let mut visited = BTreeSet::new();
            while visited.insert(cur) {
                if st.sdk_heritage_funcs.contains(&cur) {
                    in_sdk_subclass = true;
                }
                let old_l = &orig_func_leaves[cur.index()];
                if !old_l.is_empty() && old_l != "func_main_0" && !old_l.starts_with('^') {
                    fn_scopes.insert(old_l.clone());
                    if let Some(stripped) = strip_es2abc_dup_caret(old_l) {
                        fn_scopes.insert(stripped.to_string());
                    }
                }
                if let Some(rl) = restored_funcs.get(&cur) {
                    fn_scopes.insert(rl.clone());
                }
                if let Some(&ctor_fid) = st.member_owner.get(&cur) {
                    let c_old = &orig_func_leaves[ctor_fid.index()];
                    if !c_old.is_empty() && c_old != "func_main_0" && !c_old.starts_with('^') {
                        fn_scopes.insert(c_old.clone());
                    }
                    if let Some(c_rl) = restored_funcs.get(&ctor_fid) {
                        fn_scopes.insert(c_rl.clone());
                    }
                }
                let Some(&p) = st
                    .define_func_parent
                    .get(&cur)
                    .or_else(|| st.member_owner.get(&cur))
                else {
                    break;
                };
                cur = p;
            }

            if let Some(&fidx) = class_file_map.get(&fd_cid) {
                let file = &self.files[fidx];
                let fn_span = st.func_lines[fi];
                if let Some(dbg) = module.functions[fi].debug.take() {
                    let mut dbg = dbg;
                    if let Some(old_sn) = dbg.scope_names
                        && let Some(&new_sn) = record_scope_remap.get(&(fd_cid, old_sn))
                    {
                        dbg.scope_names = Some(new_sn);
                    }
                    for psym in &mut dbg.param_names {
                        let old_p = module.sym.resolve(*psym).unwrap_or("").to_string();
                        match self.resolve_local_ident(
                            file, &old_p, is_mod_top, fn_span, &fn_scopes, false,
                        ) {
                            ResolveOutcome::Restored(orig) => {
                                *psym = module.sym.intern(orig);
                                stats.restored_locals += 1;
                            }
                            ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                            ResolveOutcome::Unchanged => {}
                        }
                    }
                    let local_spans = dbg
                        .local_names
                        .iter()
                        .any(|ln| ln.scope.is_some())
                        .then(|| FuncLocalSpanIndex::build(module, &blk_ids));
                    for ln in &mut dbg.local_names {
                        let old_l = module.sym.resolve(ln.name).unwrap_or("").to_string();
                        let l_span = ln
                            .scope
                            .and_then(|sc| {
                                local_spans
                                    .as_ref()
                                    .and_then(|idx| idx.query(sc.start, sc.end))
                            })
                            .or(fn_span);
                        match self.resolve_local_ident(
                            file, &old_l, is_mod_top, l_span, &fn_scopes, is_mod_top,
                        ) {
                            ResolveOutcome::Restored(orig) => {
                                ln.name = module.sym.intern(orig);
                                stats.restored_locals += 1;
                            }
                            ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                            ResolveOutcome::Unchanged => {}
                        }
                    }
                    module.functions[fi].debug = Some(dbg);
                }
            }

            let mut inst_ids = Vec::new();
            for bid in blk_ids {
                if let Some(blk) = module.block(bid) {
                    inst_ids.extend_from_slice(&blk.insts);
                }
            }
            for iid in inst_ids {
                self.apply_to_inst(
                    iid,
                    fd_cid,
                    is_mod_top,
                    in_sdk_subclass,
                    st.func_lines[fi],
                    &fn_scopes,
                    &class_file_map,
                    &restored_funcs,
                    &st,
                    module,
                    &mut stats,
                );
            }
        }

        stats
    }
}

impl NameCache {
    #[allow(
        clippy::too_many_arguments,
        reason = "per-instruction rewriter threads function context, pre-pass structure, module, and stats"
    )]
    fn apply_to_inst(
        &self,
        iid: InstId,
        fd_cid: ClassId,
        is_mod_top: bool,
        in_sdk_subclass: bool,
        fn_span: Option<(u32, u32)>,
        fn_scopes: &BTreeSet<String>,
        class_file_map: &BTreeMap<ClassId, usize>,
        restored_funcs: &BTreeMap<FuncId, String>,
        st: &ModuleStructure,
        module: &mut Module,
        stats: &mut NameCacheApplyStats,
    ) {
        let Some((op_snapshot, inst_loc)) =
            module.inst(iid).map(|inst| (inst.op.clone(), inst.loc))
        else {
            return;
        };
        let inst_span = inst_loc
            .filter(|l| l.line > 0)
            .map(|l| (l.line, l.line))
            .or(fn_span);

        match op_snapshot {
            Op::DefineClass(dc) => {
                if let Some(new_members) =
                    rewrite_class_members_const(dc.members, restored_funcs, module)
                    && let Some(inst) = module.inst_mut(iid)
                    && let Op::DefineClass(dc_mut) = &mut inst.op
                {
                    dc_mut.members = new_members;
                }
            }
            Op::DefineSendableClass(dc) => {
                if let Some(new_members) =
                    rewrite_class_members_const(dc.members, restored_funcs, module)
                    && let Some(inst) = module.inst_mut(iid)
                    && let Op::DefineSendableClass(dc_mut) = &mut inst.op
                {
                    dc_mut.members = new_members;
                }
            }
            Op::DefineMethod { mut name, .. } => {
                if let Some(&mf) = st.define_method_func.get(&iid)
                    && let Some(new_leaf) = restored_funcs.get(&mf)
                {
                    let old_s = module.sym.resolve(name).unwrap_or("");
                    if !is_reserved_prop_name(old_s) && old_s != new_leaf {
                        name = module.sym.intern(new_leaf);
                        if let Some(inst) = module.inst_mut(iid)
                            && let Op::DefineMethod { name: n_mut, .. } = &mut inst.op
                        {
                            *n_mut = name;
                        }
                        stats.restored_properties += 1;
                    }
                } else {
                    let prev = name;
                    self.apply_prop_sym(&mut name, &mut module.sym, stats);
                    if name != prev
                        && let Some(inst) = module.inst_mut(iid)
                        && let Op::DefineMethod { name: n_mut, .. } = &mut inst.op
                    {
                        *n_mut = name;
                    }
                }
            }
            Op::NewLexEnvWithName { scope_names, .. } => {
                if let Some(&fidx) = class_file_map.get(&fd_cid)
                    && let Some(new_sn) = self.rewrite_scope_names_const(
                        scope_names,
                        &self.files[fidx],
                        is_mod_top,
                        inst_span,
                        fn_scopes,
                        is_mod_top,
                        module,
                        stats,
                    )
                    && let Some(inst) = module.inst_mut(iid)
                    && let Op::NewLexEnvWithName {
                        scope_names: sn_mut,
                        ..
                    } = &mut inst.op
                {
                    *sn_mut = new_sn;
                }
            }
            Op::ThrowUndefinedIfHole { name, .. } => {
                if let Some(&fidx) = class_file_map.get(&fd_cid) {
                    self.apply_local_value_key(
                        iid,
                        name,
                        &self.files[fidx],
                        is_mod_top,
                        inst_span,
                        fn_scopes,
                        st,
                        module,
                        stats,
                    );
                }
            }
            Op::ThrowUndefinedIfHoleWithName { name, .. } => {
                if let Some(&fidx) = class_file_map.get(&fd_cid) {
                    let old_n = module.sym.resolve(name).unwrap_or("").to_string();
                    match self.resolve_local_ident(
                        &self.files[fidx],
                        &old_n,
                        is_mod_top,
                        inst_span,
                        fn_scopes,
                        true,
                    ) {
                        ResolveOutcome::Restored(orig) => {
                            let new_sym = module.sym.intern(orig);
                            if let Some(inst) = module.inst_mut(iid)
                                && let Op::ThrowUndefinedIfHoleWithName { name: n_mut, .. } =
                                    &mut inst.op
                            {
                                *n_mut = new_sym;
                            }
                            stats.restored_locals += 1;
                        }
                        ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
                        ResolveOutcome::Unchanged => {}
                    }
                }
            }
            Op::LoadProp { object, mut name } => {
                if !st.sdk_values.contains(&object) {
                    let prev = name;
                    self.apply_prop_sym(&mut name, &mut module.sym, stats);
                    if name != prev
                        && let Some(inst) = module.inst_mut(iid)
                        && let Op::LoadProp { name: n_mut, .. } = &mut inst.op
                    {
                        *n_mut = name;
                    }
                }
            }
            Op::StoreProp {
                object, mut name, ..
            } => {
                if let Some(&mf) = st.proto_store_func.get(&iid)
                    && let Some(new_leaf) = restored_funcs.get(&mf)
                {
                    let old_s = module.sym.resolve(name).unwrap_or("");
                    if !is_reserved_prop_name(old_s) && old_s != new_leaf {
                        name = module.sym.intern(new_leaf);
                        if let Some(inst) = module.inst_mut(iid)
                            && let Op::StoreProp { name: n_mut, .. } = &mut inst.op
                        {
                            *n_mut = name;
                        }
                        stats.restored_properties += 1;
                    }
                } else if !st.sdk_values.contains(&object) {
                    let prev = name;
                    self.apply_prop_sym(&mut name, &mut module.sym, stats);
                    if name != prev
                        && let Some(inst) = module.inst_mut(iid)
                        && let Op::StoreProp { name: n_mut, .. } = &mut inst.op
                    {
                        *n_mut = name;
                    }
                }
            }
            Op::StoreOwnPropName {
                object, mut name, ..
            } => {
                if let Some(&mf) = st.proto_store_func.get(&iid)
                    && let Some(new_leaf) = restored_funcs.get(&mf)
                {
                    let old_s = module.sym.resolve(name).unwrap_or("");
                    if !is_reserved_prop_name(old_s) && old_s != new_leaf {
                        name = module.sym.intern(new_leaf);
                        if let Some(inst) = module.inst_mut(iid)
                            && let Op::StoreOwnPropName { name: n_mut, .. } = &mut inst.op
                        {
                            *n_mut = name;
                        }
                        stats.restored_properties += 1;
                    }
                } else if !st.sdk_values.contains(&object) {
                    let prev = name;
                    self.apply_prop_sym(&mut name, &mut module.sym, stats);
                    if name != prev
                        && let Some(inst) = module.inst_mut(iid)
                        && let Op::StoreOwnPropName { name: n_mut, .. } = &mut inst.op
                    {
                        *n_mut = name;
                    }
                }
            }
            Op::TestProp {
                object,
                key: PropKey::Name(mut name),
            } => {
                if !st.sdk_values.contains(&object) {
                    let prev = name;
                    self.apply_prop_sym(&mut name, &mut module.sym, stats);
                    if name != prev
                        && let Some(inst) = module.inst_mut(iid)
                        && let Op::TestProp {
                            key: PropKey::Name(n_mut),
                            ..
                        } = &mut inst.op
                    {
                        *n_mut = name;
                    }
                }
            }
            Op::LoadSuper {
                key: SuperKey::Name(mut name),
                ..
            } => {
                if !in_sdk_subclass {
                    let prev = name;
                    self.apply_prop_sym(&mut name, &mut module.sym, stats);
                    if name != prev
                        && let Some(inst) = module.inst_mut(iid)
                        && let Op::LoadSuper {
                            key: SuperKey::Name(n_mut),
                            ..
                        } = &mut inst.op
                    {
                        *n_mut = name;
                    }
                }
            }
            Op::StoreSuper {
                key: SuperKey::Name(mut name),
                ..
            } => {
                if !in_sdk_subclass {
                    let prev = name;
                    self.apply_prop_sym(&mut name, &mut module.sym, stats);
                    if name != prev
                        && let Some(inst) = module.inst_mut(iid)
                        && let Op::StoreSuper {
                            key: SuperKey::Name(n_mut),
                            ..
                        } = &mut inst.op
                    {
                        *n_mut = name;
                    }
                }
            }
            Op::DeleteProp { object, key } => {
                if !st.sdk_values.contains(&object) {
                    self.apply_prop_value_key(iid, key, st, module, stats);
                }
            }
            Op::DefineGetterSetterByValue { obj, key, .. } => {
                if !st.sdk_values.contains(&obj) {
                    self.apply_prop_value_key(iid, key, st, module, stats);
                }
            }
            Op::AllocObject { shape } => {
                if let Some(new_shape) = self.rewrite_alloc_object_shape(shape, module, stats)
                    && let Some(inst) = module.inst_mut(iid)
                    && let Op::AllocObject { shape: sh_mut } = &mut inst.op
                {
                    *sh_mut = new_shape;
                }
            }
            _ => {}
        }
    }

    fn apply_prop_value_key(
        &self,
        use_iid: InstId,
        key_vid: ValueId,
        st: &ModuleStructure,
        module: &mut Module,
        stats: &mut NameCacheApplyStats,
    ) {
        let Some((old_s, ty, load_iid)) = read_string_value_operand(module, key_vid, st) else {
            return;
        };
        match self.resolve_prop_outcome(&old_s) {
            ResolveOutcome::Restored(orig) => {
                let new_sym = module.sym.intern(orig);
                let new_cid = module.consts.push(Const::String(new_sym));
                if let Some(liid) = load_iid {
                    if let Some(load_inst) = module.inst_mut(liid) {
                        load_inst.op = Op::LoadConst(new_cid);
                    }
                } else {
                    let new_vid = ValueId::new(module.values.len() as u32);
                    module.values.push(Value {
                        def: ValueDef::Const(new_cid),
                        ty,
                    });
                    if let Some(inst) = module.inst_mut(use_iid) {
                        match &mut inst.op {
                            Op::DeleteProp { key, .. }
                            | Op::DefineGetterSetterByValue { key, .. } => *key = new_vid,
                            _ => {}
                        }
                    }
                }
                stats.restored_properties += 1;
            }
            ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
            ResolveOutcome::Unchanged => {}
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "TDZ value-key rewriter threads function lexical scope context, module, and stats"
    )]
    fn apply_local_value_key(
        &self,
        use_iid: InstId,
        name_vid: ValueId,
        file: &FileCacheEntry,
        is_mod_top: bool,
        inst_span: Option<(u32, u32)>,
        fn_scopes: &BTreeSet<String>,
        st: &ModuleStructure,
        module: &mut Module,
        stats: &mut NameCacheApplyStats,
    ) {
        let Some((old_n, ty, load_iid)) = read_string_value_operand(module, name_vid, st) else {
            return;
        };
        match self.resolve_local_ident(file, &old_n, is_mod_top, inst_span, fn_scopes, true) {
            ResolveOutcome::Restored(orig) => {
                let new_sym = module.sym.intern(orig);
                let new_cid = module.consts.push(Const::String(new_sym));
                if let Some(liid) = load_iid {
                    if let Some(load_inst) = module.inst_mut(liid) {
                        load_inst.op = Op::LoadConst(new_cid);
                    }
                } else {
                    let new_vid = ValueId::new(module.values.len() as u32);
                    module.values.push(Value {
                        def: ValueDef::Const(new_cid),
                        ty,
                    });
                    if let Some(inst) = module.inst_mut(use_iid)
                        && let Op::ThrowUndefinedIfHole { name, .. } = &mut inst.op
                    {
                        *name = new_vid;
                    }
                }
                stats.restored_locals += 1;
            }
            ResolveOutcome::Ambiguous => stats.ambiguous_skipped += 1,
            ResolveOutcome::Unchanged => {}
        }
    }
}

fn read_string_value_operand(
    module: &Module,
    vid: ValueId,
    st: &ModuleStructure,
) -> Option<(String, erek_ir::ty::Ty, Option<InstId>)> {
    let val = module.value(vid)?;
    match val.def {
        ValueDef::Const(cid) => {
            let ConstView::String(sym) = module.consts.get(cid)? else {
                return None;
            };
            Some((
                module.sym.resolve(sym).unwrap_or("").to_string(),
                val.ty.clone(),
                None,
            ))
        }
        ValueDef::Inst(load_iid) if st.value_use_counts.get(&vid) == Some(&1) => {
            let Op::LoadConst(cid) = &module.inst(load_iid)?.op else {
                return None;
            };
            let ConstView::String(sym) = module.consts.get(*cid)? else {
                return None;
            };
            Some((
                module.sym.resolve(sym).unwrap_or("").to_string(),
                val.ty.clone(),
                Some(load_iid),
            ))
        }
        _ => None,
    }
}
