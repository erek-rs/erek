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
use serde::Deserializer as _;
use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};

use crate::ohmurl::OhmUrl;

/// Error returned when parsing a malformed, schema-invalid, or over-budget
/// `arkguard` `nameCache.json` payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NameCacheError {
    message: String,
    memory_limit: bool,
}

impl NameCacheError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            memory_limit: false,
        }
    }

    fn memory_limit(max_heap_bytes: u64) -> Self {
        Self {
            message: format!(
                "nameCache estimated heap footprint exceeds max_heap_bytes limit ({max_heap_bytes} B)"
            ),
            memory_limit: true,
        }
    }

    /// Human-readable error message describing why `nameCache.json` was rejected.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Return `true` iff parsing or path-index expansion aborted because the
    /// estimated [`NameCache`] heap footprint exceeded `max_heap_bytes`.
    #[must_use]
    pub const fn is_memory_limit(&self) -> bool {
        self.memory_limit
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
    path_index: BTreeMap<PathKey, Option<usize>>,
}

impl NameCache {
    /// Parse an `arkguard` `nameCache.json` document from a UTF-8 JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, NameCacheError> {
        Self::from_json_str_with_max_heap_bytes(json, u64::MAX)
    }

    /// Parse an `arkguard` `nameCache.json` document from a raw UTF-8 byte slice.
    pub fn from_json_slice(bytes: &[u8]) -> Result<Self, NameCacheError> {
        Self::from_json_slice_with_max_heap_bytes(bytes, u64::MAX)
    }

    /// Parse an `arkguard` `nameCache.json` document from a UTF-8 JSON string while
    /// enforcing an upper bound `max_heap_bytes` on the estimated [`NameCache`]
    /// heap footprint throughout streaming deserialization and record-path expansion.
    ///
    /// Aborts early with [`NameCacheError::is_memory_limit`] set to `true` whenever
    /// incremental structures or the final [`NameCache::approx_heap_bytes`] exceed
    /// `max_heap_bytes`.
    pub fn from_json_str_with_max_heap_bytes(
        json: &str,
        max_heap_bytes: u64,
    ) -> Result<Self, NameCacheError> {
        let mut de = serde_json::Deserializer::from_str(json);
        Self::from_streaming_deserializer(&mut de, max_heap_bytes)
    }

    /// Parse an `arkguard` `nameCache.json` document from a raw UTF-8 byte slice
    /// while enforcing an upper bound `max_heap_bytes` on the estimated
    /// [`NameCache`] heap footprint throughout streaming deserialization and
    /// record-path expansion.
    ///
    /// Aborts early with [`NameCacheError::is_memory_limit`] set to `true` whenever
    /// incremental structures or the final [`NameCache::approx_heap_bytes`] exceed
    /// `max_heap_bytes`.
    pub fn from_json_slice_with_max_heap_bytes(
        bytes: &[u8],
        max_heap_bytes: u64,
    ) -> Result<Self, NameCacheError> {
        let mut de = serde_json::Deserializer::from_slice(bytes);
        Self::from_streaming_deserializer(&mut de, max_heap_bytes)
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

    /// Approximate dynamically allocated heap footprint of this [`NameCache`] in bytes.
    ///
    /// Returns `0` for an empty [`NameCache::default()`] (or `{}`) and sums the
    /// allocated capacities of all internal metadata strings, `PropertyCache`
    /// candidate and resolved maps, `FileNameCache` segment candidate and
    /// resolved maps, per-file `IdentifierCache` and `MemberMethodCache` entries
    /// and obfuscated-name lookup indices, and the expanded record-path index
    /// using 32-bit-safe saturating `u64` arithmetic.
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let Self {
            compile_sdk_version,
            entry_package_info,
            entry_pkg_prefix,
            prop_candidates,
            resolved_props,
            file_seg_candidates,
            resolved_file_segs,
            files,
            path_index,
        } = self;

        opt_string_heap_bytes(compile_sdk_version)
            .saturating_add(opt_string_heap_bytes(entry_package_info))
            .saturating_add(opt_string_heap_bytes(entry_pkg_prefix))
            .saturating_add(btreemap_heap_bytes(
                prop_candidates,
                string_heap_bytes,
                string_btreeset_heap_bytes,
            ))
            .saturating_add(btreemap_heap_bytes(
                resolved_props,
                string_heap_bytes,
                string_heap_bytes,
            ))
            .saturating_add(btreemap_heap_bytes(
                file_seg_candidates,
                string_heap_bytes,
                string_btreeset_heap_bytes,
            ))
            .saturating_add(btreemap_heap_bytes(
                resolved_file_segs,
                string_heap_bytes,
                string_heap_bytes,
            ))
            .saturating_add(vec_heap_bytes(files, file_cache_entry_heap_bytes))
            .saturating_add(btreemap_heap_bytes(path_index, path_key_heap_bytes, |_| 0))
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
    fn from_streaming_deserializer<'de, R: serde_json::de::Read<'de>>(
        de: &mut serde_json::Deserializer<R>,
        max_heap_bytes: u64,
    ) -> Result<Self, NameCacheError> {
        let mut state = StreamParseState {
            cache: Self::default(),
            budget: BudgetTracker::new(max_heap_bytes),
            abort_err: None,
        };

        if let Err(serde_err) = de.deserialize_any(RootVisitor { state: &mut state }) {
            if let Some(err) = state.abort_err.take() {
                return Err(err);
            }
            return Err(NameCacheError::new(format!(
                "invalid nameCache JSON: {serde_err}"
            )));
        }
        if let Err(serde_err) = de.end() {
            return Err(NameCacheError::new(format!(
                "invalid nameCache JSON: {serde_err}"
            )));
        }

        let StreamParseState {
            mut cache,
            mut budget,
            abort_err: _,
        } = state;

        cache.finalize_parsed(&mut budget, max_heap_bytes)?;
        debug_assert_eq!(
            budget.used,
            cache.approx_heap_bytes(),
            "BudgetTracker must match NameCache::approx_heap_bytes() exactly"
        );
        Ok(cache)
    }

    fn finalize_parsed(
        &mut self,
        budget: &mut BudgetTracker,
        max_heap_bytes: u64,
    ) -> Result<(), NameCacheError> {
        self.files.sort_unstable_by(|a, b| {
            (&a.orig_path, &a.obf_name)
                .cmp(&(&b.orig_path, &b.obf_name))
                .then_with(|| compare_file_entries_tiebreak(a, b))
        });

        // Feed aligned per-segment stems from `obfName` <-> `orig_path` into
        // `file_seg_candidates` (recording identity pairs too so collisions never
        // overwrite un-obfuscated segment names).
        for file in &self.files {
            if let Some(obf_path) = &file.obf_name
                && file.orig_path.bytes().filter(|&b| b == b'/').count()
                    == obf_path.bytes().filter(|&b| b == b'/').count()
            {
                for (o_seg, b_seg) in file.orig_path.split('/').zip(obf_path.split('/')) {
                    let o_stem = strip_source_ext(o_seg);
                    let b_stem = strip_source_ext(b_seg);
                    if !o_stem.is_empty() && !b_stem.is_empty() {
                        insert_btreemap_btreeset_str_bounded(
                            &mut self.file_seg_candidates,
                            b_stem,
                            o_stem,
                            budget,
                        )?;
                    }
                }
            }
        }

        for (obf, origs) in &self.prop_candidates {
            if origs.len() == 1
                && let Some(orig) = origs.iter().next()
                && orig != obf
                && !orig.is_empty()
            {
                insert_btreemap_plain_str_bounded(
                    &mut self.resolved_props,
                    obf.as_str(),
                    orig.as_str(),
                    budget,
                )?;
            }
        }
        for (obf, origs) in &self.file_seg_candidates {
            if origs.len() == 1
                && let Some(orig) = origs.iter().next()
                && orig != obf
                && !orig.is_empty()
            {
                insert_btreemap_plain_str_bounded(
                    &mut self.resolved_file_segs,
                    obf.as_str(),
                    orig.as_str(),
                    budget,
                )?;
            }
        }

        self.rebuild_path_index_bounded(budget)?;

        if self.approx_heap_bytes() > max_heap_bytes {
            return Err(NameCacheError::memory_limit(max_heap_bytes));
        }
        Ok(())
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

    fn rebuild_path_index_bounded(
        &mut self,
        budget: &mut BudgetTracker,
    ) -> Result<(), NameCacheError> {
        let mut index: BTreeMap<PathKey, Option<usize>> = BTreeMap::new();
        let entry_pkg = self.effective_entry_pkg();
        for (idx, file) in self.files.iter().enumerate() {
            expand_path_variants_bounded(&file.orig_path, entry_pkg, budget, |parts, budget| {
                insert_path_parts_non_colliding_bounded(&mut index, parts, idx, budget)
            })?;
            if let Some(obf) = &file.obf_name {
                expand_path_variants_bounded(obf, entry_pkg, budget, |parts, budget| {
                    insert_path_parts_non_colliding_bounded(&mut index, parts, idx, budget)
                })?;
            }
        }
        self.path_index = index;
        Ok(())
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

const TRANSIENT_JSON_TOKEN_HEADROOM: u64 = 1024;

#[derive(Clone, Copy, Debug)]
struct BudgetTracker {
    used: u64,
    limit: u64,
}

impl BudgetTracker {
    const fn new(limit: u64) -> Self {
        Self { used: 0, limit }
    }

    #[inline]
    const fn remaining(&self) -> u64 {
        self.limit.saturating_sub(self.used)
    }

    #[inline]
    fn ensure_can_add(&self, delta: u64) -> Result<(), NameCacheError> {
        match self.used.checked_add(delta) {
            Some(next) if next <= self.limit => Ok(()),
            _ => Err(NameCacheError::memory_limit(self.limit)),
        }
    }

    #[inline]
    fn ensure_transient_token(&self, token_bytes: u64) -> Result<(), NameCacheError> {
        let cap = self
            .remaining()
            .saturating_add(TRANSIENT_JSON_TOKEN_HEADROOM);
        if token_bytes <= cap {
            Ok(())
        } else {
            Err(NameCacheError::memory_limit(self.limit))
        }
    }

    #[inline]
    fn try_add(&mut self, delta: u64) -> Result<(), NameCacheError> {
        self.ensure_can_add(delta)?;
        self.used = self.used.saturating_add(delta);
        Ok(())
    }

    #[inline]
    fn sub(&mut self, delta: u64) {
        self.used = self.used.saturating_sub(delta);
    }
}

#[inline]
const fn btreeset_slot_bytes<T>() -> u64 {
    (std::mem::size_of::<T>() as u64).saturating_add(std::mem::size_of::<usize>() as u64)
}

#[inline]
fn btreeset_node_bytes<T>(len: usize) -> u64 {
    if len == 0 {
        0
    } else {
        (len.max(11) as u64).saturating_mul(btreeset_slot_bytes::<T>())
    }
}

#[inline]
fn btreeset_insert_new_node_delta<T>(old_len: usize) -> u64 {
    btreeset_node_bytes::<T>(old_len.saturating_add(1))
        .saturating_sub(btreeset_node_bytes::<T>(old_len))
}

#[inline]
const fn btreemap_entry_bytes<K, V>() -> u64 {
    (std::mem::size_of::<K>() as u64)
        .saturating_add(std::mem::size_of::<V>() as u64)
        .saturating_add(std::mem::size_of::<usize>() as u64)
}

#[inline]
fn btreemap_node_bytes<K, V>(len: usize) -> u64 {
    if len == 0 {
        0
    } else {
        (len.max(11) as u64).saturating_mul(btreemap_entry_bytes::<K, V>())
    }
}

#[inline]
fn btreemap_insert_new_node_delta<K, V>(old_len: usize) -> u64 {
    btreemap_node_bytes::<K, V>(old_len.saturating_add(1))
        .saturating_sub(btreemap_node_bytes::<K, V>(old_len))
}

fn push_vec_bounded<T>(
    v: &mut Vec<T>,
    elem: T,
    elem_bytes: u64,
    budget: &mut BudgetTracker,
) -> Result<(), NameCacheError> {
    let elem_size = std::mem::size_of::<T>() as u64;
    let old_cap = v.capacity();
    if v.len() == old_cap && elem_size > 0 {
        let grow = if old_cap < 4 { 4 - old_cap } else { old_cap };
        let planned_buf_delta = (grow as u64).saturating_mul(elem_size);
        budget.ensure_can_add(planned_buf_delta.saturating_add(elem_bytes))?;
        v.try_reserve_exact(grow)
            .map_err(|_| NameCacheError::memory_limit(budget.limit))?;
        let actual_buf_delta = ((v.capacity() - old_cap) as u64).saturating_mul(elem_size);
        budget.try_add(actual_buf_delta.saturating_add(elem_bytes))?;
    } else {
        budget.try_add(elem_bytes)?;
    }
    v.push(elem);
    Ok(())
}

fn insert_btreemap_btreeset_owned_bounded(
    map: &mut BTreeMap<String, BTreeSet<String>>,
    key: String,
    val: String,
    budget: &mut BudgetTracker,
) -> Result<(), NameCacheError> {
    if let Some(set) = map.get_mut(&key) {
        if set.contains(&val) {
            return Ok(());
        }
        let delta = btreeset_insert_new_node_delta::<String>(set.len())
            .saturating_add(string_heap_bytes(&val));
        budget.try_add(delta)?;
        set.insert(val);
        Ok(())
    } else {
        let map_delta = btreemap_insert_new_node_delta::<String, BTreeSet<String>>(map.len());
        let set_delta =
            btreeset_insert_new_node_delta::<String>(0).saturating_add(string_heap_bytes(&val));
        let delta = map_delta
            .saturating_add(string_heap_bytes(&key))
            .saturating_add(set_delta);
        budget.try_add(delta)?;
        let mut set = BTreeSet::new();
        set.insert(val);
        map.insert(key, set);
        Ok(())
    }
}

fn insert_btreemap_btreeset_str_bounded(
    map: &mut BTreeMap<String, BTreeSet<String>>,
    key: &str,
    val: &str,
    budget: &mut BudgetTracker,
) -> Result<(), NameCacheError> {
    if let Some(set) = map.get_mut(key) {
        if set.contains(val) {
            return Ok(());
        }
        let set_node_delta = btreeset_insert_new_node_delta::<String>(set.len());
        budget.ensure_can_add(set_node_delta.saturating_add(val.len() as u64))?;
        let owned_val = val.to_owned();
        let actual_delta = set_node_delta.saturating_add(string_heap_bytes(&owned_val));
        budget.try_add(actual_delta)?;
        set.insert(owned_val);
        Ok(())
    } else {
        let map_delta = btreemap_insert_new_node_delta::<String, BTreeSet<String>>(map.len());
        let set_node_delta = btreeset_insert_new_node_delta::<String>(0);
        let min_delta = map_delta
            .saturating_add(set_node_delta)
            .saturating_add(key.len() as u64)
            .saturating_add(val.len() as u64);
        budget.ensure_can_add(min_delta)?;
        let owned_key = key.to_owned();
        let owned_val = val.to_owned();
        let actual_delta = map_delta
            .saturating_add(set_node_delta)
            .saturating_add(string_heap_bytes(&owned_key))
            .saturating_add(string_heap_bytes(&owned_val));
        budget.try_add(actual_delta)?;
        let mut set = BTreeSet::new();
        set.insert(owned_val);
        map.insert(owned_key, set);
        Ok(())
    }
}

fn insert_btreemap_plain_str_bounded(
    map: &mut BTreeMap<String, String>,
    key: &str,
    val: &str,
    budget: &mut BudgetTracker,
) -> Result<(), NameCacheError> {
    if let Some(existing) = map.get_mut(key) {
        let old_cap = string_heap_bytes(existing);
        if (val.len() as u64) > old_cap {
            budget.ensure_can_add((val.len() as u64) - old_cap)?;
        }
        let owned_val = val.to_owned();
        let new_cap = string_heap_bytes(&owned_val);
        if new_cap >= old_cap {
            budget.try_add(new_cap - old_cap)?;
        } else {
            budget.sub(old_cap - new_cap);
        }
        *existing = owned_val;
        Ok(())
    } else {
        let node_delta = btreemap_insert_new_node_delta::<String, String>(map.len());
        let min_delta = node_delta
            .saturating_add(key.len() as u64)
            .saturating_add(val.len() as u64);
        budget.ensure_can_add(min_delta)?;
        let owned_key = key.to_owned();
        let owned_val = val.to_owned();
        let actual_delta = node_delta
            .saturating_add(string_heap_bytes(&owned_key))
            .saturating_add(string_heap_bytes(&owned_val));
        budget.try_add(actual_delta)?;
        map.insert(owned_key, owned_val);
        Ok(())
    }
}

fn insert_by_obf_bounded(
    by_obf: &mut BTreeMap<String, Vec<usize>>,
    obf: &str,
    idx: usize,
    budget: &mut BudgetTracker,
) -> Result<(), NameCacheError> {
    if let Some(indices) = by_obf.get_mut(obf) {
        push_vec_bounded(indices, idx, 0, budget)
    } else {
        let node_delta = btreemap_insert_new_node_delta::<String, Vec<usize>>(by_obf.len());
        let min_delta = node_delta
            .saturating_add(obf.len() as u64)
            .saturating_add(std::mem::size_of::<usize>() as u64);
        budget.ensure_can_add(min_delta)?;
        let key = obf.to_owned();
        let val = vec![idx];
        let actual_delta = node_delta
            .saturating_add(string_heap_bytes(&key))
            .saturating_add(vec_plain_heap_bytes(&val));
        budget.try_add(actual_delta)?;
        by_obf.insert(key, val);
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct PathKey(String);

#[inline]
fn path_key_heap_bytes(key: &PathKey) -> u64 {
    string_heap_bytes(&key.0)
}

#[derive(Clone, Copy, Debug)]
struct PathParts<'a>([&'a str; 3]);

impl<'a> PathParts<'a> {
    #[inline]
    fn len(self) -> usize {
        self.0[0].len() + self.0[1].len() + self.0[2].len()
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.len() == 0
    }

    fn strip_suffix(mut self, suffix: &str) -> Option<Self> {
        let mut rem = suffix;
        let mut idx = 3;
        while idx > 0 && !rem.is_empty() {
            idx -= 1;
            let seg = self.0[idx];
            if seg.is_empty() {
                continue;
            }
            if seg.len() >= rem.len() {
                let stripped = seg.strip_suffix(rem)?;
                self.0[idx] = stripped;
                return Some(self);
            }
            let tail_part = &rem[rem.len() - seg.len()..];
            if seg != tail_part {
                return None;
            }
            self.0[idx] = "";
            rem = &rem[..rem.len() - seg.len()];
        }
        rem.is_empty().then_some(self)
    }

    fn strip_source_ext(self) -> Self {
        let total = self.len();
        for ext in [
            ".d.ets", ".d.ts", ".ets", ".tsx", ".ts", ".mjs", ".cjs", ".jsx", ".js", ".json",
        ] {
            if total > ext.len()
                && let Some(stem) = self.strip_suffix(ext)
            {
                return stem;
            }
        }
        self
    }

    fn to_owned_string(self) -> String {
        let mut out = String::with_capacity(self.len());
        out.push_str(self.0[0]);
        out.push_str(self.0[1]);
        out.push_str(self.0[2]);
        out
    }
}

trait PathLookup {
    fn path_segments(&self) -> [&str; 3];
}

impl PathLookup for PathKey {
    #[inline]
    fn path_segments(&self) -> [&str; 3] {
        [self.0.as_str(), "", ""]
    }
}

impl PathLookup for PathParts<'_> {
    #[inline]
    fn path_segments(&self) -> [&str; 3] {
        self.0
    }
}

fn cmp_path_segments(lhs: [&str; 3], rhs: [&str; 3]) -> std::cmp::Ordering {
    let mut li = 0usize;
    let mut loff = 0usize;
    let mut ri = 0usize;
    let mut roff = 0usize;

    loop {
        while li < 3 && loff >= lhs[li].len() {
            li += 1;
            loff = 0;
        }
        while ri < 3 && roff >= rhs[ri].len() {
            ri += 1;
            roff = 0;
        }
        if li >= 3 || ri >= 3 {
            return (li < 3).cmp(&(ri < 3));
        }
        let lrem = &lhs[li].as_bytes()[loff..];
        let rrem = &rhs[ri].as_bytes()[roff..];
        let step = lrem.len().min(rrem.len());
        let ord = lrem[..step].cmp(&rrem[..step]);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
        loff += step;
        roff += step;
    }
}

impl PartialEq for PathParts<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && cmp_path_segments(self.0, other.0) == std::cmp::Ordering::Equal
    }
}

impl Eq for PathParts<'_> {}

impl PartialEq for dyn PathLookup + '_ {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        cmp_path_segments(self.path_segments(), other.path_segments()) == std::cmp::Ordering::Equal
    }
}

impl Eq for dyn PathLookup + '_ {}

impl PartialOrd for dyn PathLookup + '_ {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for dyn PathLookup + '_ {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        cmp_path_segments(self.path_segments(), other.path_segments())
    }
}

impl std::borrow::Borrow<str> for PathKey {
    #[inline]
    fn borrow(&self) -> &str {
        self.0.as_str()
    }
}

impl std::borrow::Borrow<String> for PathKey {
    #[inline]
    fn borrow(&self) -> &String {
        &self.0
    }
}

impl<'a> std::borrow::Borrow<dyn PathLookup + 'a> for PathKey {
    #[inline]
    fn borrow(&self) -> &(dyn PathLookup + 'a) {
        self
    }
}

fn insert_path_parts_non_colliding_bounded(
    index: &mut BTreeMap<PathKey, Option<usize>>,
    parts: PathParts<'_>,
    file_idx: usize,
    budget: &mut BudgetTracker,
) -> Result<(), NameCacheError> {
    match index.get_mut(&parts as &dyn PathLookup) {
        None => {
            let node_delta = btreemap_insert_new_node_delta::<PathKey, Option<usize>>(index.len());
            let min_delta = node_delta.saturating_add(parts.len() as u64);
            budget.ensure_can_add(min_delta)?;
            let key = parts.to_owned_string();
            let actual_delta = node_delta.saturating_add(string_heap_bytes(&key));
            budget.try_add(actual_delta)?;
            index.insert(PathKey(key), Some(file_idx));
        }
        Some(Some(existing)) if *existing == file_idx => {}
        Some(slot) => {
            *slot = None;
        }
    }
    Ok(())
}

fn compare_scoped_items(a: &[ScopedCacheItem], b: &[ScopedCacheItem]) -> std::cmp::Ordering {
    for (lhs, rhs) in a.iter().zip(b.iter()) {
        let ord = (&lhs.scopes, &lhs.orig, &lhs.obf, &lhs.lines).cmp(&(
            &rhs.scopes,
            &rhs.orig,
            &rhs.obf,
            &rhs.lines,
        ));
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    a.len().cmp(&b.len())
}

fn compare_file_entries_tiebreak(a: &FileCacheEntry, b: &FileCacheEntry) -> std::cmp::Ordering {
    compare_scoped_items(&a.identifiers, &b.identifiers)
        .then_with(|| compare_scoped_items(&a.member_methods, &b.member_methods))
}

struct StreamParseState {
    cache: NameCache,
    budget: BudgetTracker,
    abort_err: Option<NameCacheError>,
}

impl StreamParseState {
    fn abort<T, E: de::Error>(&mut self, err: NameCacheError) -> Result<T, E> {
        self.abort_err = Some(err);
        Err(E::custom("nameCache parse aborted"))
    }
}

enum RootKey {
    CompileSdkVersion,
    EntryPackageInfo,
    PropertyCache,
    FileNameCache,
    Other(String),
}

struct RootKeySeed<'a> {
    state: &'a mut StreamParseState,
}

impl<'de> DeserializeSeed<'de> for RootKeySeed<'_> {
    type Value = RootKey;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for RootKeySeed<'_> {
    type Value = RootKey;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a top-level nameCache JSON key")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        match v {
            "compileSdkVersion" => Ok(RootKey::CompileSdkVersion),
            "entryPackageInfo" => Ok(RootKey::EntryPackageInfo),
            "PropertyCache" => Ok(RootKey::PropertyCache),
            "FileNameCache" => Ok(RootKey::FileNameCache),
            _ => {
                if let Err(err) = self.state.budget.ensure_transient_token(v.len() as u64) {
                    return self.state.abort(err);
                }
                Ok(RootKey::Other(v.to_owned()))
            }
        }
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        match v.as_str() {
            "compileSdkVersion" => Ok(RootKey::CompileSdkVersion),
            "entryPackageInfo" => Ok(RootKey::EntryPackageInfo),
            "PropertyCache" => Ok(RootKey::PropertyCache),
            "FileNameCache" => Ok(RootKey::FileNameCache),
            _ => {
                if let Err(err) = self
                    .state
                    .budget
                    .ensure_transient_token(string_heap_bytes(&v))
                {
                    return self.state.abort(err);
                }
                Ok(RootKey::Other(v))
            }
        }
    }
}

enum FileFieldKey {
    ObfName,
    IdentifierCache,
    MemberMethodCache,
    Other(String),
}

struct FileFieldKeySeed<'a> {
    state: &'a mut StreamParseState,
}

impl<'de> DeserializeSeed<'de> for FileFieldKeySeed<'_> {
    type Value = FileFieldKey;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for FileFieldKeySeed<'_> {
    type Value = FileFieldKey;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a file entry field name")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        match v {
            "obfName" => Ok(FileFieldKey::ObfName),
            "IdentifierCache" => Ok(FileFieldKey::IdentifierCache),
            "MemberMethodCache" => Ok(FileFieldKey::MemberMethodCache),
            _ => {
                if let Err(err) = self.state.budget.ensure_transient_token(v.len() as u64) {
                    return self.state.abort(err);
                }
                Ok(FileFieldKey::Other(v.to_owned()))
            }
        }
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        match v.as_str() {
            "obfName" => Ok(FileFieldKey::ObfName),
            "IdentifierCache" => Ok(FileFieldKey::IdentifierCache),
            "MemberMethodCache" => Ok(FileFieldKey::MemberMethodCache),
            _ => {
                if let Err(err) = self
                    .state
                    .budget
                    .ensure_transient_token(string_heap_bytes(&v))
                {
                    return self.state.abort(err);
                }
                Ok(FileFieldKey::Other(v))
            }
        }
    }
}

struct MapKeySeed<'a> {
    state: &'a mut StreamParseState,
}

impl<'de> DeserializeSeed<'de> for MapKeySeed<'_> {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_str(self)
    }
}

impl<'de> Visitor<'de> for MapKeySeed<'_> {
    type Value = String;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a string map key")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        if let Err(err) = self.state.budget.ensure_transient_token(v.len() as u64) {
            return self.state.abort(err);
        }
        Ok(v.to_owned())
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        if let Err(err) = self
            .state
            .budget
            .ensure_transient_token(string_heap_bytes(&v))
        {
            return self.state.abort(err);
        }
        Ok(v)
    }
}

#[derive(Clone, Copy)]
enum NullableContext<'a> {
    CompileSdkVersion,
    EntryPackageInfo,
    ObfName(&'a str),
}

impl NullableContext<'_> {
    fn error_message(self) -> String {
        match self {
            Self::CompileSdkVersion => "compileSdkVersion must be a string or null".to_owned(),
            Self::EntryPackageInfo => "entryPackageInfo must be a string or null".to_owned(),
            Self::ObfName(raw_orig_path) => {
                format!("obfName in {raw_orig_path:?} must be a string or null")
            }
        }
    }
}

struct NullableStringSeed<'a> {
    ctx: NullableContext<'a>,
    state: &'a mut StreamParseState,
}

impl NullableStringSeed<'_> {
    fn reject<E: de::Error>(self) -> Result<Option<String>, E> {
        let msg = self.ctx.error_message();
        self.state.abort(NameCacheError::new(msg))
    }
}

impl<'de> DeserializeSeed<'de> for NullableStringSeed<'_> {
    type Value = Option<String>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for NullableStringSeed<'_> {
    type Value = Option<String>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a string or null")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        if let Err(err) = self.state.budget.ensure_transient_token(v.len() as u64) {
            return self.state.abort(err);
        }
        Ok(Some(v.to_owned()))
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        if let Err(err) = self
            .state
            .budget
            .ensure_transient_token(string_heap_bytes(&v))
        {
            return self.state.abort(err);
        }
        Ok(Some(v))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_i128<E: de::Error>(self, _: i128) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_u128<E: de::Error>(self, _: u128) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_bytes<E: de::Error>(self, _: &[u8]) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        self.reject()
    }

    fn visit_map<A: MapAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        self.reject()
    }
}

struct StringValueSeed<'a> {
    section: &'static str,
    key: &'a str,
    state: &'a mut StreamParseState,
}

impl StringValueSeed<'_> {
    fn reject<E: de::Error>(self) -> Result<String, E> {
        let msg = format!(
            "{} entry {:?} must have a string value",
            self.section, self.key
        );
        self.state.abort(NameCacheError::new(msg))
    }
}

impl<'de> DeserializeSeed<'de> for StringValueSeed<'_> {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for StringValueSeed<'_> {
    type Value = String;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a string value")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        if let Err(err) = self.state.budget.ensure_transient_token(v.len() as u64) {
            return self.state.abort(err);
        }
        Ok(v.to_owned())
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        if let Err(err) = self
            .state
            .budget
            .ensure_transient_token(string_heap_bytes(&v))
        {
            return self.state.abort(err);
        }
        Ok(v)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_i128<E: de::Error>(self, _: i128) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_u128<E: de::Error>(self, _: u128) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_bytes<E: de::Error>(self, _: &[u8]) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        self.reject()
    }

    fn visit_map<A: MapAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        self.reject()
    }
}

#[derive(Clone, Copy)]
enum CandidateSectionKind {
    PropertyCache,
    FileNameCache,
}

impl CandidateSectionKind {
    const fn section_name(self) -> &'static str {
        match self {
            Self::PropertyCache => "PropertyCache",
            Self::FileNameCache => "FileNameCache",
        }
    }
}

struct CandidateMapSeed<'a> {
    kind: CandidateSectionKind,
    state: &'a mut StreamParseState,
}

impl CandidateMapSeed<'_> {
    fn reject<E: de::Error>(self) -> Result<(), E> {
        let msg = format!(
            "{} must be a JSON object of string values",
            self.kind.section_name()
        );
        self.state.abort(NameCacheError::new(msg))
    }
}

impl<'de> DeserializeSeed<'de> for CandidateMapSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for CandidateMapSeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object of string values")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let section = self.kind.section_name();
        match self.kind {
            CandidateSectionKind::PropertyCache => {
                if !self.state.cache.prop_candidates.is_empty() {
                    let prev = btreemap_heap_bytes(
                        &self.state.cache.prop_candidates,
                        string_heap_bytes,
                        string_btreeset_heap_bytes,
                    );
                    self.state.budget.sub(prev);
                    self.state.cache.prop_candidates.clear();
                }
                while let Some(orig) = map.next_key_seed(MapKeySeed {
                    state: &mut *self.state,
                })? {
                    let obf = map.next_value_seed(StringValueSeed {
                        section,
                        key: &orig,
                        state: &mut *self.state,
                    })?;
                    if !orig.is_empty()
                        && !obf.is_empty()
                        && let Err(err) = insert_btreemap_btreeset_owned_bounded(
                            &mut self.state.cache.prop_candidates,
                            obf,
                            orig,
                            &mut self.state.budget,
                        )
                    {
                        return self.state.abort(err);
                    }
                }
            }
            CandidateSectionKind::FileNameCache => {
                if !self.state.cache.file_seg_candidates.is_empty() {
                    let prev = btreemap_heap_bytes(
                        &self.state.cache.file_seg_candidates,
                        string_heap_bytes,
                        string_btreeset_heap_bytes,
                    );
                    self.state.budget.sub(prev);
                    self.state.cache.file_seg_candidates.clear();
                }
                while let Some(orig) = map.next_key_seed(MapKeySeed {
                    state: &mut *self.state,
                })? {
                    let obf = map.next_value_seed(StringValueSeed {
                        section,
                        key: &orig,
                        state: &mut *self.state,
                    })?;
                    let orig_norm = normalize_rel_path_cow(&orig);
                    let obf_norm = normalize_rel_path_cow(&obf);
                    let orig_stem = strip_source_ext(&orig_norm);
                    let obf_stem = strip_source_ext(&obf_norm);
                    if !orig_stem.is_empty()
                        && !obf_stem.is_empty()
                        && let Err(err) = insert_btreemap_btreeset_str_bounded(
                            &mut self.state.cache.file_seg_candidates,
                            obf_stem,
                            orig_stem,
                            &mut self.state.budget,
                        )
                    {
                        return self.state.abort(err);
                    }
                }
            }
        }
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_i128<E: de::Error>(self, _: i128) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_u128<E: de::Error>(self, _: u128) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_string<E: de::Error>(self, _: String) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_bytes<E: de::Error>(self, _: &[u8]) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        self.reject()
    }
}

struct ScopedPairsSeed<'a> {
    section: &'static str,
    state: &'a mut StreamParseState,
}

impl ScopedPairsSeed<'_> {
    fn reject<E: de::Error>(self) -> Result<(BTreeMap<String, String>, u64), E> {
        let msg = format!("{} must be a JSON object of string values", self.section);
        self.state.abort(NameCacheError::new(msg))
    }
}

impl<'de> DeserializeSeed<'de> for ScopedPairsSeed<'_> {
    type Value = (BTreeMap<String, String>, u64);

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for ScopedPairsSeed<'_> {
    type Value = (BTreeMap<String, String>, u64);

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object of string values")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut pairs: BTreeMap<String, String> = BTreeMap::new();
        let mut pairs_charged = 0u64;

        while let Some(raw_key) = map.next_key_seed(MapKeySeed {
            state: &mut *self.state,
        })? {
            let obf = map.next_value_seed(StringValueSeed {
                section: self.section,
                key: &raw_key,
                state: &mut *self.state,
            })?;
            if obf.is_empty() {
                let old_nodes = btreemap_node_bytes::<String, String>(pairs.len());
                if let Some((removed_k, removed_v)) = pairs.remove_entry(&raw_key) {
                    let new_nodes = btreemap_node_bytes::<String, String>(pairs.len());
                    let released = (old_nodes - new_nodes)
                        .saturating_add(string_heap_bytes(&removed_k))
                        .saturating_add(string_heap_bytes(&removed_v));
                    pairs_charged = pairs_charged.saturating_sub(released);
                    self.state.budget.sub(released);
                }
                continue;
            }
            if !is_valid_scoped_key(&raw_key) {
                continue;
            }

            if let Some(existing_obf) = pairs.get_mut(&raw_key) {
                let old_cap = string_heap_bytes(existing_obf);
                let new_cap = string_heap_bytes(&obf);
                if new_cap >= old_cap {
                    let diff = new_cap - old_cap;
                    if let Err(err) = self.state.budget.try_add(diff) {
                        self.state.budget.sub(pairs_charged);
                        return self.state.abort(err);
                    }
                    pairs_charged = pairs_charged.saturating_add(diff);
                } else {
                    let diff = old_cap - new_cap;
                    pairs_charged = pairs_charged.saturating_sub(diff);
                    self.state.budget.sub(diff);
                }
                *existing_obf = obf;
            } else {
                let node_delta = btreemap_insert_new_node_delta::<String, String>(pairs.len());
                let delta = node_delta
                    .saturating_add(string_heap_bytes(&raw_key))
                    .saturating_add(string_heap_bytes(&obf));
                if let Err(err) = self.state.budget.try_add(delta) {
                    self.state.budget.sub(pairs_charged);
                    return self.state.abort(err);
                }
                pairs_charged = pairs_charged.saturating_add(delta);
                pairs.insert(raw_key, obf);
            }
        }

        Ok((pairs, pairs_charged))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_i128<E: de::Error>(self, _: i128) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_u128<E: de::Error>(self, _: u128) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_string<E: de::Error>(self, _: String) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_bytes<E: de::Error>(self, _: &[u8]) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        self.reject()
    }
}

struct UnknownFileFieldSeed<'a> {
    raw_orig_path: &'a str,
    field: &'a str,
    state: &'a mut StreamParseState,
}

impl UnknownFileFieldSeed<'_> {
    fn reject<E: de::Error>(self) -> Result<(), E> {
        let msg = format!(
            "invalid field {:?} in file entry {:?}",
            self.field, self.raw_orig_path
        );
        self.state.abort(NameCacheError::new(msg))
    }
}

impl<'de> DeserializeSeed<'de> for UnknownFileFieldSeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for UnknownFileFieldSeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a string or null metadata field")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        if let Err(err) = self.state.budget.ensure_transient_token(v.len() as u64) {
            return self.state.abort(err);
        }
        Ok(())
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        if let Err(err) = self
            .state
            .budget
            .ensure_transient_token(string_heap_bytes(&v))
        {
            return self.state.abort(err);
        }
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_i128<E: de::Error>(self, _: i128) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_u128<E: de::Error>(self, _: u128) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_bytes<E: de::Error>(self, _: &[u8]) -> Result<Self::Value, E> {
        self.reject()
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        self.reject()
    }

    fn visit_map<A: MapAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        self.reject()
    }
}

struct TopEntrySeed<'a> {
    top_key: &'a str,
    state: &'a mut StreamParseState,
}

impl TopEntrySeed<'_> {
    fn reject_non_object<E: de::Error>(self) -> Result<(), E> {
        let msg = format!("unexpected non-object top-level entry {:?}", self.top_key);
        self.state.abort(NameCacheError::new(msg))
    }
}

impl<'de> DeserializeSeed<'de> for TopEntrySeed<'_> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for TopEntrySeed<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a file entry object, string, or null")
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
        if let Err(err) = self.state.budget.ensure_transient_token(v.len() as u64) {
            return self.state.abort(err);
        }
        Ok(())
    }

    fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
        if let Err(err) = self
            .state
            .budget
            .ensure_transient_token(string_heap_bytes(&v))
        {
            return self.state.abort(err);
        }
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(())
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_i128<E: de::Error>(self, _: i128) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_u128<E: de::Error>(self, _: u128) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_bytes<E: de::Error>(self, _: &[u8]) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        self.reject_non_object()
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let orig_cow = normalize_rel_path_cow(self.top_key);
        if orig_cow.is_empty() {
            return self
                .state
                .abort(NameCacheError::new("file entry path must not be empty"));
        }
        if let Err(err) = self.state.budget.ensure_can_add(orig_cow.len() as u64) {
            return self.state.abort(err);
        }
        let orig_path = orig_cow.into_owned();
        let orig_path_bytes = string_heap_bytes(&orig_path);
        if let Err(err) = self.state.budget.try_add(orig_path_bytes) {
            return self.state.abort(err);
        }

        let mut entry = FileCacheEntry {
            orig_path,
            ..FileCacheEntry::default()
        };

        while let Some(field_key) = map.next_key_seed(FileFieldKeySeed {
            state: &mut *self.state,
        })? {
            match field_key {
                FileFieldKey::ObfName => {
                    let prev_obf_bytes = opt_string_heap_bytes(&entry.obf_name);
                    self.state.budget.sub(prev_obf_bytes);
                    entry.obf_name = None;

                    let maybe_s = map.next_value_seed(NullableStringSeed {
                        ctx: NullableContext::ObfName(self.top_key),
                        state: &mut *self.state,
                    })?;
                    if let Some(s) = maybe_s {
                        let norm_cow = normalize_rel_path_cow(&s);
                        if !norm_cow.is_empty() {
                            if matches!(norm_cow, std::borrow::Cow::Borrowed(b) if b.len() == s.len())
                            {
                                if let Err(err) = self.state.budget.try_add(string_heap_bytes(&s)) {
                                    return self.state.abort(err);
                                }
                                entry.obf_name = Some(s);
                            } else {
                                if let Err(err) =
                                    self.state.budget.ensure_can_add(norm_cow.len() as u64)
                                {
                                    return self.state.abort(err);
                                }
                                let norm = norm_cow.into_owned();
                                drop(s);
                                if let Err(err) =
                                    self.state.budget.try_add(string_heap_bytes(&norm))
                                {
                                    return self.state.abort(err);
                                }
                                entry.obf_name = Some(norm);
                            }
                        }
                    }
                }
                FileFieldKey::IdentifierCache => {
                    if !entry.identifiers.is_empty() {
                        let old_bytes =
                            vec_heap_bytes(&entry.identifiers, scoped_cache_item_heap_bytes)
                                .saturating_add(btreemap_heap_bytes(
                                    &entry.ident_by_obf,
                                    string_heap_bytes,
                                    vec_plain_heap_bytes,
                                ))
                                .saturating_add(btreemap_heap_bytes(
                                    &entry.top_ident_origs_by_obf,
                                    string_heap_bytes,
                                    string_btreeset_heap_bytes,
                                ));
                        self.state.budget.sub(old_bytes);
                        entry.identifiers = Vec::new();
                        entry.ident_by_obf.clear();
                        entry.top_ident_origs_by_obf.clear();
                    }
                    let (pairs, pairs_charged) = map.next_value_seed(ScopedPairsSeed {
                        section: "IdentifierCache",
                        state: &mut *self.state,
                    })?;
                    if let Err(err) = populate_scoped_items_bounded(
                        pairs,
                        pairs_charged,
                        &mut entry.identifiers,
                        &mut entry.ident_by_obf,
                        Some(&mut entry.top_ident_origs_by_obf),
                        &mut self.state.budget,
                    ) {
                        return self.state.abort(err);
                    }
                }
                FileFieldKey::MemberMethodCache => {
                    if !entry.member_methods.is_empty() {
                        let old_bytes =
                            vec_heap_bytes(&entry.member_methods, scoped_cache_item_heap_bytes)
                                .saturating_add(btreemap_heap_bytes(
                                    &entry.method_by_obf,
                                    string_heap_bytes,
                                    vec_plain_heap_bytes,
                                ));
                        self.state.budget.sub(old_bytes);
                        entry.member_methods = Vec::new();
                        entry.method_by_obf.clear();
                    }
                    let (pairs, pairs_charged) = map.next_value_seed(ScopedPairsSeed {
                        section: "MemberMethodCache",
                        state: &mut *self.state,
                    })?;
                    if let Err(err) = populate_scoped_items_bounded(
                        pairs,
                        pairs_charged,
                        &mut entry.member_methods,
                        &mut entry.method_by_obf,
                        None,
                        &mut self.state.budget,
                    ) {
                        return self.state.abort(err);
                    }
                }
                FileFieldKey::Other(field) => {
                    map.next_value_seed(UnknownFileFieldSeed {
                        raw_orig_path: self.top_key,
                        field: &field,
                        state: &mut *self.state,
                    })?;
                }
            }
        }

        // `entry`'s internal heap bytes are already charged in `self.state.budget`;
        // charge only the outer `Vec<FileCacheEntry>` slot growth here.
        if let Err(err) = push_vec_bounded(
            &mut self.state.cache.files,
            entry,
            0,
            &mut self.state.budget,
        ) {
            return self.state.abort(err);
        }
        Ok(())
    }
}

struct RootVisitor<'a> {
    state: &'a mut StreamParseState,
}

impl RootVisitor<'_> {
    fn reject_non_object<E: de::Error>(self) -> Result<(), E> {
        self.state.abort(NameCacheError::new(
            "nameCache.json root must be a JSON object",
        ))
    }
}

impl<'de> Visitor<'de> for RootVisitor<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a nameCache.json root object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        while let Some(root_key) = map.next_key_seed(RootKeySeed {
            state: &mut *self.state,
        })? {
            match root_key {
                RootKey::CompileSdkVersion => {
                    let prev = opt_string_heap_bytes(&self.state.cache.compile_sdk_version);
                    self.state.budget.sub(prev);
                    self.state.cache.compile_sdk_version = None;

                    let val = map.next_value_seed(NullableStringSeed {
                        ctx: NullableContext::CompileSdkVersion,
                        state: &mut *self.state,
                    })?;
                    if let Some(s) = val {
                        if let Err(err) = self.state.budget.try_add(string_heap_bytes(&s)) {
                            return self.state.abort(err);
                        }
                        self.state.cache.compile_sdk_version = Some(s);
                    }
                }
                RootKey::EntryPackageInfo => {
                    let prev = opt_string_heap_bytes(&self.state.cache.entry_package_info)
                        .saturating_add(opt_string_heap_bytes(&self.state.cache.entry_pkg_prefix));
                    self.state.budget.sub(prev);
                    self.state.cache.entry_package_info = None;
                    self.state.cache.entry_pkg_prefix = None;

                    let val = map.next_value_seed(NullableStringSeed {
                        ctx: NullableContext::EntryPackageInfo,
                        state: &mut *self.state,
                    })?;
                    if let Some(s) = val {
                        let s_bytes = string_heap_bytes(&s);
                        if let Err(err) = self.state.budget.try_add(s_bytes) {
                            return self.state.abort(err);
                        }
                        let raw_pkg = s.split('|').next().unwrap_or("");
                        if raw_pkg.contains('\\')
                            && let Err(err) = self
                                .state
                                .budget
                                .ensure_transient_token(raw_pkg.len() as u64)
                        {
                            return self.state.abort(err);
                        }
                        let pkg_cow = normalize_rel_path_cow(raw_pkg);
                        let pkg = if pkg_cow.is_empty() {
                            None
                        } else {
                            if let Err(err) = self.state.budget.ensure_can_add(pkg_cow.len() as u64)
                            {
                                return self.state.abort(err);
                            }
                            let owned_pkg = pkg_cow.into_owned();
                            if let Err(err) =
                                self.state.budget.try_add(string_heap_bytes(&owned_pkg))
                            {
                                return self.state.abort(err);
                            }
                            Some(owned_pkg)
                        };
                        self.state.cache.entry_pkg_prefix = pkg;
                        self.state.cache.entry_package_info = Some(s);
                    }
                }
                RootKey::PropertyCache => {
                    map.next_value_seed(CandidateMapSeed {
                        kind: CandidateSectionKind::PropertyCache,
                        state: &mut *self.state,
                    })?;
                }
                RootKey::FileNameCache => {
                    map.next_value_seed(CandidateMapSeed {
                        kind: CandidateSectionKind::FileNameCache,
                        state: &mut *self.state,
                    })?;
                }
                RootKey::Other(top_key) => {
                    map.next_value_seed(TopEntrySeed {
                        top_key: &top_key,
                        state: &mut *self.state,
                    })?;
                }
            }
        }
        Ok(())
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_i128<E: de::Error>(self, _: i128) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_u128<E: de::Error>(self, _: u128) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_string<E: de::Error>(self, _: String) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_bytes<E: de::Error>(self, _: &[u8]) -> Result<Self::Value, E> {
        self.reject_non_object()
    }

    fn visit_seq<A: SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        self.reject_non_object()
    }
}

fn populate_scoped_items_bounded(
    mut pairs: BTreeMap<String, String>,
    mut remaining_pairs_charged: u64,
    items: &mut Vec<ScopedCacheItem>,
    by_obf: &mut BTreeMap<String, Vec<usize>>,
    mut top_origs: Option<&mut BTreeMap<String, BTreeSet<String>>>,
    budget: &mut BudgetTracker,
) -> Result<(), NameCacheError> {
    let mut cur_node_bytes = btreemap_node_bytes::<String, String>(pairs.len());

    while let Some((raw_key, obf)) = pairs.pop_first() {
        let next_node_bytes = btreemap_node_bytes::<String, String>(pairs.len());
        let node_released = cur_node_bytes - next_node_bytes;
        cur_node_bytes = next_node_bytes;
        remaining_pairs_charged = remaining_pairs_charged.saturating_sub(node_released);
        budget.sub(node_released);

        let raw_key_bytes = string_heap_bytes(&raw_key);
        let obf_bytes = string_heap_bytes(&obf);
        let pair_str_bytes = raw_key_bytes.saturating_add(obf_bytes);

        if obf.is_empty() {
            remaining_pairs_charged = remaining_pairs_charged.saturating_sub(pair_str_bytes);
            budget.sub(pair_str_bytes);
            continue;
        }

        // Preflight and allocate `scopes` + `orig` while `raw_key` and `obf`
        // remain charged in `budget`.
        let parsed = match parse_scoped_key_bounded(&raw_key, budget) {
            Ok(Some(parsed)) => parsed,
            Ok(None) => {
                remaining_pairs_charged = remaining_pairs_charged.saturating_sub(pair_str_bytes);
                budget.sub(pair_str_bytes);
                continue;
            }
            Err(err) => {
                budget.sub(remaining_pairs_charged);
                return Err(err);
            }
        };

        drop(raw_key);
        remaining_pairs_charged = remaining_pairs_charged.saturating_sub(pair_str_bytes);
        budget.sub(raw_key_bytes);

        let (scopes, orig, lines) = parsed;
        let idx = items.len();
        if scopes.is_empty()
            && let Some(top_map) = top_origs.as_deref_mut()
            && let Err(err) =
                insert_btreemap_btreeset_str_bounded(top_map, obf.as_str(), orig.as_str(), budget)
        {
            let item_charged = vec_heap_bytes(&scopes, string_heap_bytes)
                .saturating_add(string_heap_bytes(&orig))
                .saturating_add(obf_bytes);
            budget.sub(remaining_pairs_charged.saturating_add(item_charged));
            return Err(err);
        }
        if let Err(err) = insert_by_obf_bounded(by_obf, obf.as_str(), idx, budget) {
            let item_charged = vec_heap_bytes(&scopes, string_heap_bytes)
                .saturating_add(string_heap_bytes(&orig))
                .saturating_add(obf_bytes);
            budget.sub(remaining_pairs_charged.saturating_add(item_charged));
            return Err(err);
        }
        let item = ScopedCacheItem {
            scopes,
            orig,
            obf,
            lines,
        };
        let item_charged = scoped_cache_item_heap_bytes(&item);
        if let Err(err) = push_vec_bounded(items, item, 0, budget) {
            budget.sub(remaining_pairs_charged.saturating_add(item_charged));
            return Err(err);
        }
    }

    if remaining_pairs_charged > 0 {
        budget.sub(remaining_pairs_charged);
    }
    Ok(())
}

type ParsedScopedKey = (Vec<String>, String, Option<(u32, u32)>);

fn is_valid_scoped_key(raw_key: &str) -> bool {
    let (scoped_part, _) = split_trailing_line_range(raw_key);
    let trimmed = scoped_part.strip_prefix('#').unwrap_or(scoped_part);
    if trimmed.is_empty() {
        return false;
    }
    let raw_leaf = trimmed.rsplit('#').next().unwrap_or("");
    let orig = strip_arkguard_dup_suffix(raw_leaf);
    !is_skipped_orig_ident(orig)
}

fn parse_scoped_key_bounded(
    raw_key: &str,
    budget: &mut BudgetTracker,
) -> Result<Option<ParsedScopedKey>, NameCacheError> {
    let (scoped_part, lines) = split_trailing_line_range(raw_key);
    let trimmed = scoped_part.strip_prefix('#').unwrap_or(scoped_part);
    if trimmed.is_empty() {
        return Ok(None);
    }
    let (scopes_prefix, raw_leaf) = match trimmed.rsplit_once('#') {
        Some((prefix, leaf)) => (Some(prefix), leaf),
        None => (None, trimmed),
    };
    let orig_str = strip_arkguard_dup_suffix(raw_leaf);
    if is_skipped_orig_ident(orig_str) {
        return Ok(None);
    }

    let mut scope_count = 0usize;
    let mut scope_str_bytes = 0u64;
    if let Some(prefix) = scopes_prefix {
        for seg in prefix.split('#') {
            if !seg.is_empty() {
                scope_count += 1;
                scope_str_bytes = scope_str_bytes.saturating_add(seg.len() as u64);
            }
        }
    }

    let scopes_vec_bytes =
        (scope_count as u64).saturating_mul(std::mem::size_of::<String>() as u64);
    let pre_charge = scopes_vec_bytes
        .saturating_add(scope_str_bytes)
        .saturating_add(orig_str.len() as u64);
    budget.ensure_can_add(pre_charge)?;

    let mut scopes = Vec::new();
    if scope_count > 0 {
        scopes
            .try_reserve_exact(scope_count)
            .map_err(|_| NameCacheError::memory_limit(budget.limit))?;
        if let Some(prefix) = scopes_prefix {
            for seg in prefix.split('#') {
                if !seg.is_empty() {
                    scopes.push(String::from(seg));
                }
            }
        }
    }
    let orig = String::from(orig_str);
    let actual_charge =
        vec_heap_bytes(&scopes, string_heap_bytes).saturating_add(string_heap_bytes(&orig));
    budget.try_add(actual_charge)?;

    Ok(Some((scopes, orig, lines)))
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

fn strip_leading_rel_slashes(mut s: &str) -> &str {
    s = s.trim();
    loop {
        if let Some(rest) = s.strip_prefix("./") {
            s = rest;
        } else if let Some(rest) = s.strip_prefix('/') {
            s = rest;
        } else {
            break;
        }
    }
    s
}

fn normalize_rel_path_cow(raw: &str) -> std::borrow::Cow<'_, str> {
    if raw.contains('\\') {
        let replaced = raw.replace('\\', "/");
        let stripped = strip_leading_rel_slashes(&replaced);
        if stripped.len() == replaced.len() {
            std::borrow::Cow::Owned(replaced)
        } else {
            std::borrow::Cow::Owned(stripped.to_owned())
        }
    } else {
        std::borrow::Cow::Borrowed(strip_leading_rel_slashes(raw))
    }
}

fn normalize_rel_path(raw: &str) -> String {
    normalize_rel_path_cow(raw).into_owned()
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

#[inline]
fn has_dir_prefix(path: &str, dir: &str) -> bool {
    path.strip_prefix(dir)
        .is_some_and(|rest| rest.starts_with('/'))
}

fn for_each_path_variant_parts<'a, E>(
    norm_path: &'a str,
    entry_pkg: Option<&'a str>,
    mut visit: impl FnMut(PathParts<'a>) -> Result<(), E>,
) -> Result<(), E> {
    if norm_path.is_empty() {
        return Ok(());
    }
    let mut seen = [PathParts(["", "", ""]); 16];
    let mut seen_len = 0usize;
    let mut push_pair = |cand: PathParts<'a>| -> Result<(), E> {
        if cand.is_empty() {
            return Ok(());
        }
        let no_ext = cand.strip_source_ext();
        if !seen[..seen_len].contains(&cand) {
            if let Some(slot) = seen.get_mut(seen_len) {
                *slot = cand;
                seen_len += 1;
            }
            visit(cand)?;
        }
        if !no_ext.is_empty() && !seen[..seen_len].contains(&no_ext) {
            if let Some(slot) = seen.get_mut(seen_len) {
                *slot = no_ext;
                seen_len += 1;
            }
            visit(no_ext)?;
        }
        Ok(())
    };

    push_pair(PathParts([norm_path, "", ""]))?;

    if let Some((mod_name, rest)) = norm_path.split_once("/src/main/")
        && !mod_name.is_empty()
        && !mod_name.contains('/')
    {
        push_pair(PathParts([mod_name, "/", rest]))?;
    } else if let Some((mod_name, rest)) = norm_path.split_once('/')
        && !mod_name.is_empty()
        && mod_name != "src"
        && mod_name != "ets"
        && rest.starts_with("ets/")
    {
        push_pair(PathParts([mod_name, "/src/main/", rest]))?;
    }

    if let Some(pkg) = entry_pkg.filter(|s| !s.is_empty()) {
        if let Some(after_sm) = norm_path.strip_prefix("src/main/") {
            push_pair(PathParts([pkg, "/", norm_path]))?;
            push_pair(PathParts([pkg, "/", after_sm]))?;
        } else if norm_path.starts_with("ets/") {
            push_pair(PathParts([pkg, "/", norm_path]))?;
            push_pair(PathParts([pkg, "/src/main/", norm_path]))?;
        } else if !has_dir_prefix(norm_path, pkg)
            && !norm_path.contains("/src/main/")
            && !norm_path.contains("/ets/")
            && !norm_path.starts_with("oh_modules/")
            && !norm_path.starts_with("pkg_modules/")
        {
            push_pair(PathParts([pkg, "/src/main/ets/", norm_path]))?;
            push_pair(PathParts([pkg, "/ets/", norm_path]))?;
        }
    }

    if let Some((mod_prefix, after_sme)) = norm_path.split_once("/src/main/ets/") {
        if !mod_prefix.contains('/') && entry_pkg.is_some_and(|pkg| pkg == mod_prefix) {
            push_pair(PathParts(["src/main/ets/", after_sme, ""]))?;
            push_pair(PathParts(["ets/", after_sme, ""]))?;
        }
    } else if let Some(after_sme) = norm_path.strip_prefix("src/main/ets/") {
        push_pair(PathParts(["ets/", after_sme, ""]))?;
    } else if let Some(after_ets) = norm_path.strip_prefix("ets/") {
        push_pair(PathParts(["src/main/ets/", after_ets, ""]))?;
    } else if let Some((mod_prefix, after_ets)) = norm_path.split_once("/ets/")
        && !mod_prefix.contains('/')
        && entry_pkg.is_some_and(|pkg| pkg == mod_prefix)
    {
        push_pair(PathParts(["src/main/ets/", after_ets, ""]))?;
        push_pair(PathParts(["ets/", after_ets, ""]))?;
    }

    Ok(())
}

fn expand_path_variants_bounded(
    raw_path: &str,
    entry_pkg: Option<&str>,
    budget: &mut BudgetTracker,
    mut on_variant: impl FnMut(PathParts<'_>, &mut BudgetTracker) -> Result<(), NameCacheError>,
) -> Result<(), NameCacheError> {
    if raw_path.contains('\\') {
        budget.ensure_transient_token(raw_path.len() as u64)?;
    }
    let norm = normalize_rel_path_cow(raw_path);
    for_each_path_variant_parts(norm.as_ref(), entry_pkg, |parts| on_variant(parts, budget))
}

fn expand_path_variants(raw_path: &str, entry_pkg: Option<&str>) -> Vec<String> {
    let norm = normalize_rel_path_cow(raw_path);
    let mut out = Vec::new();
    let Ok(()) = for_each_path_variant_parts::<std::convert::Infallible>(
        norm.as_ref(),
        entry_pkg,
        |parts| {
            out.push(parts.to_owned_string());
            Ok(())
        },
    );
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
                if let Some(Some(file_idx)) = self.path_index.get(cand.as_str()) {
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

#[inline]
fn string_heap_bytes(s: &String) -> u64 {
    s.capacity() as u64
}

#[inline]
fn opt_string_heap_bytes(s: &Option<String>) -> u64 {
    s.as_ref().map_or(0, string_heap_bytes)
}

#[inline]
fn vec_plain_heap_bytes<T>(v: &Vec<T>) -> u64 {
    (v.capacity() as u64).saturating_mul(std::mem::size_of::<T>() as u64)
}

fn vec_heap_bytes<T>(v: &Vec<T>, mut elem_extra: impl FnMut(&T) -> u64) -> u64 {
    let mut acc = vec_plain_heap_bytes(v);
    for item in v {
        acc = acc.saturating_add(elem_extra(item));
    }
    acc
}

fn btreeset_heap_bytes<T>(set: &BTreeSet<T>, mut elem_extra: impl FnMut(&T) -> u64) -> u64 {
    if set.is_empty() {
        return 0;
    }
    let slot_bytes =
        (std::mem::size_of::<T>() as u64).saturating_add(std::mem::size_of::<usize>() as u64);
    let mut acc = (set.len().max(11) as u64).saturating_mul(slot_bytes);
    for item in set {
        acc = acc.saturating_add(elem_extra(item));
    }
    acc
}

#[inline]
fn string_btreeset_heap_bytes(set: &BTreeSet<String>) -> u64 {
    btreeset_heap_bytes(set, string_heap_bytes)
}

fn btreemap_heap_bytes<K, V>(
    map: &BTreeMap<K, V>,
    mut key_extra: impl FnMut(&K) -> u64,
    mut val_extra: impl FnMut(&V) -> u64,
) -> u64 {
    if map.is_empty() {
        return 0;
    }
    let entry_bytes = (std::mem::size_of::<K>() as u64)
        .saturating_add(std::mem::size_of::<V>() as u64)
        .saturating_add(std::mem::size_of::<usize>() as u64);
    let mut acc = (map.len().max(11) as u64).saturating_mul(entry_bytes);
    for (k, v) in map {
        acc = acc
            .saturating_add(key_extra(k))
            .saturating_add(val_extra(v));
    }
    acc
}

fn scoped_cache_item_heap_bytes(item: &ScopedCacheItem) -> u64 {
    let ScopedCacheItem {
        scopes,
        orig,
        obf,
        lines: _,
    } = item;

    vec_heap_bytes(scopes, string_heap_bytes)
        .saturating_add(string_heap_bytes(orig))
        .saturating_add(string_heap_bytes(obf))
}

fn file_cache_entry_heap_bytes(entry: &FileCacheEntry) -> u64 {
    let FileCacheEntry {
        orig_path,
        obf_name,
        identifiers,
        member_methods,
        ident_by_obf,
        method_by_obf,
        top_ident_origs_by_obf,
    } = entry;

    string_heap_bytes(orig_path)
        .saturating_add(opt_string_heap_bytes(obf_name))
        .saturating_add(vec_heap_bytes(identifiers, scoped_cache_item_heap_bytes))
        .saturating_add(vec_heap_bytes(member_methods, scoped_cache_item_heap_bytes))
        .saturating_add(btreemap_heap_bytes(
            ident_by_obf,
            string_heap_bytes,
            vec_plain_heap_bytes,
        ))
        .saturating_add(btreemap_heap_bytes(
            method_by_obf,
            string_heap_bytes,
            vec_plain_heap_bytes,
        ))
        .saturating_add(btreemap_heap_bytes(
            top_ident_origs_by_obf,
            string_heap_bytes,
            string_btreeset_heap_bytes,
        ))
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use super::NameCache;

    fn build_synthetic_name_cache_json(count: usize) -> String {
        let mut json = String::new();
        json.push_str(
            r#"{"compileSdkVersion":"5.0.0.71","entryPackageInfo":"entry|1.0.0","PropertyCache":{"#,
        );
        for i in 0..count {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(json, r#""secretProperty_{i}":"p{i}""#);
        }
        json.push_str(r#"},"FileNameCache":{"#);
        for i in 0..count {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(json, r#""OriginalSegment_{i}.ets":"s{i}.ets""#);
        }
        json.push('}');
        for i in 0..count {
            let _ = write!(
                json,
                r##","entry/src/main/ets/Service_{i}.ets":{{"obfName":"entry/src/main/ets/f{i}.ets","IdentifierCache":{{"#topLevelHelper_{i}":"h{i}","#Service_{i}#fetchToken_{i}#localPayload_{i}:10:42":"l{i}"}},"MemberMethodCache":{{"#Service_{i}#fetchToken_{i}:10:42":"m{i}"}}}}"##
            );
        }
        json.push('}');
        json
    }

    #[test]
    fn approx_heap_bytes_is_zero_when_empty_and_accounts_for_metadata() {
        assert_eq!(NameCache::default().approx_heap_bytes(), 0);

        let parsed_empty =
            NameCache::from_json_str_with_max_heap_bytes("{}", 0).expect("empty object fits in 0");
        assert_eq!(parsed_empty.approx_heap_bytes(), 0);

        let null_meta = NameCache::from_json_str_with_max_heap_bytes(
            r#"{"compileSdkVersion": null, "entryPackageInfo": null, "extraMeta": null}"#,
            0,
        )
        .expect("null metadata fits in 0 retained heap bytes");
        assert_eq!(null_meta.approx_heap_bytes(), 0);

        let meta_only = NameCache::from_json_str(
            r#"{"compileSdkVersion": "5.0.0.71", "entryPackageInfo": "entry|1.0.0"}"#,
        )
        .expect("metadata-only nameCache must parse");
        assert!(meta_only.is_empty());
        assert!(
            meta_only.approx_heap_bytes() >= ("5.0.0.71".len() + "entry|1.0.0".len()) as u64,
            "metadata strings must contribute to approx_heap_bytes"
        );
    }

    #[test]
    fn approx_heap_bytes_grows_monotonically_and_enforces_exact_budget_boundary() {
        let mut prev = NameCache::default().approx_heap_bytes();
        assert_eq!(prev, 0);

        for count in [1usize, 2, 5, 12, 24] {
            let json = build_synthetic_name_cache_json(count);
            let cache = NameCache::from_json_str(&json).expect("populated nameCache must parse");
            let cur = cache.approx_heap_bytes();
            assert!(
                cur > prev,
                "expected approx_heap_bytes to grow monotonically at count={count}: {cur} <= {prev}"
            );

            let at_exact = NameCache::from_json_slice_with_max_heap_bytes(json.as_bytes(), cur)
                .expect("exact approx_heap_bytes ceiling must succeed");
            assert_eq!(at_exact, cache);
            assert_eq!(at_exact.approx_heap_bytes(), cur);

            let under_by_one =
                NameCache::from_json_slice_with_max_heap_bytes(json.as_bytes(), cur - 1)
                    .expect_err("1 byte below approx_heap_bytes must fail");
            assert!(
                under_by_one.is_memory_limit(),
                "expected memory-limit error, got: {under_by_one}"
            );

            prev = cur;
        }
    }

    #[test]
    fn streaming_parser_rejects_trailing_tokens_and_invalid_utf8_with_non_memory_error() {
        let ok_ws = NameCache::from_json_str_with_max_heap_bytes(" \n\t {} \r\n ", 0)
            .expect("surrounding whitespace must succeed");
        assert!(ok_ws.is_empty());

        for trailing in ["{} trailing", "{} {}", "{} 123", "{},"] {
            let err_s = NameCache::from_json_str_with_max_heap_bytes(trailing, 64 * 1024)
                .expect_err("trailing non-whitespace token must fail");
            assert!(!err_s.is_memory_limit());
            assert!(
                err_s.message().starts_with("invalid nameCache JSON:"),
                "unexpected trailing-token error: {}",
                err_s.message()
            );

            let err_b =
                NameCache::from_json_slice_with_max_heap_bytes(trailing.as_bytes(), 64 * 1024)
                    .expect_err("trailing non-whitespace token slice must fail");
            assert!(!err_b.is_memory_limit());
        }

        let bad_utf8 = b"{\"compileSdkVersion\":\"\xff\xfe\"}";
        let utf8_err = NameCache::from_json_slice_with_max_heap_bytes(bad_utf8, 64 * 1024)
            .expect_err("invalid UTF-8 slice must fail");
        assert!(!utf8_err.is_memory_limit());
        assert!(utf8_err.message().starts_with("invalid nameCache JSON:"));
    }
}
