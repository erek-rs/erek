//! Multi-module `--merge-abc` directory-tree splitter (`--split-modules`, #26).
//!
//! Partitions a lifted [`erek_ir::Module`] by its owning record classes
//! ([`erek_ir::ClassData`]) into safe relative file paths (`.js` / `.ts` /
//! custom extension and `.json`), resolving per-record ES module slots
//! (`RegularImport`, `NamespaceImport`, and `LocalExport`) without cross-record
//! slot collisions and rewriting internal bundle specifiers into navigable
//! POSIX relative imports via [`SplitPathPolicy`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::convert::Infallible;

use erek_ir::consts::ConstView;
use erek_ir::id::{ClassId, FuncId};
use erek_ir::module::{ClassData, EsModule, ExportDecl, Module};
use erek_ir::op::{ModuleVarKind, Op};
use rayon::prelude::*;

use crate::anchor::{AnchorOverflowError, SourceAnchor};
use crate::consts::{render_pool_string, render_sym_string, sym_str};
use crate::emit::{
    BatchLimits, DecompileExtension, DecompileStats, EmitOptions, Emitter, ExportLocalIndex,
    ExtFuncMemo, ORPHAN_SCAN_BATCH, OrphanScopeTable, PreparedFunc, accumulate_decompile_stats,
    collect_orphans_for_funcs, collect_root_init_decls, compute_extension_module_scan,
    consumed_functions_cached, emit_esm_imports, func_may_have_orphan_lexenv,
    index_has_fallback_module_slot, module_facing_name, next_bounded_top_batch_split_cached,
    precompute_func_inst_weights, prepare_func_ex_with_static_names, run_batch_extension_hooks,
    try_extend_batch_funcs_split_cached,
};
use crate::legalize::sanitize;
use crate::names::{DecompileIndex, module_slot_fallback};
use crate::recover::recover_func_ex_with_static_names;
use crate::split_records::{
    SplitRequireContext, build_module_id_map, collect_module_record_entries,
};

/// Pluggable path-peeling, external-SDK filtering, and intra-bundle specifier
/// resolution policy for `--split-modules`.
///
/// Platform model crates supply container-specific URI peeling, external-SDK
/// stub filtering, and internal bundle lookup hooks through this table while
/// keeping `erek-decompile` container- and bundler-neutral.
#[derive(Clone, Copy, Debug)]
pub struct SplitPathPolicy {
    /// Strip surrounding class-descriptor delimiters (default: peels outer
    /// `L...;`).
    pub strip_descriptor: fn(&str) -> &str,
    /// Return `true` when a stripped descriptor designates an external
    /// platform/SDK stub rather than a bundled user source file (default:
    /// `false`).
    pub is_external_sdk: fn(&str) -> bool,
    /// Peel any container/bundle scheme prefix down to the logical relative
    /// path (default: peels outer `L...;`).
    pub peel_logical_path: fn(&str) -> &str,
    /// Append policy-specific alias lookup keys for `record_name` into `out`
    /// (default: no-op).
    pub extra_record_keys: fn(record_name: &str, out: &mut Vec<String>),
    /// Parse a non-relative import specifier (`raw_spec`) as an internal
    /// bundle reference and return ordered lookup candidate keys into the
    /// planned record table, or `None` when `raw_spec` is external/opaque
    /// (default: `None`).
    pub internal_bundle_lookup_keys: fn(raw_spec: &str) -> Option<Vec<String>>,
}

fn default_strip_descriptor(raw: &str) -> &str {
    raw.strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(raw)
}

fn default_is_external_sdk(_raw: &str) -> bool {
    false
}

fn default_peel_logical_path(raw: &str) -> &str {
    default_strip_descriptor(raw)
}

fn default_extra_record_keys(_record_name: &str, _out: &mut Vec<String>) {}

fn default_internal_bundle_lookup_keys(_raw_spec: &str) -> Option<Vec<String>> {
    None
}

impl SplitPathPolicy {
    /// Standard container-neutral split policy: strips outer `L...;`
    /// descriptors, treats no descriptor as an external SDK stub, and performs
    /// only relative `./` / `../` JSON specifier completion.
    pub const STANDARD: Self = Self {
        strip_descriptor: default_strip_descriptor,
        is_external_sdk: default_is_external_sdk,
        peel_logical_path: default_peel_logical_path,
        extra_record_keys: default_extra_record_keys,
        internal_bundle_lookup_keys: default_internal_bundle_lookup_keys,
    };
}

impl Default for SplitPathPolicy {
    fn default() -> Self {
        Self::STANDARD
    }
}

/// Container-neutral logical record-path restoration table for `--split-modules`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecordPathMap {
    /// Exact normalized path lookup keys (POSIX `/`-separated, with or without
    /// source extension) -> restored logical path.
    pub exact_paths: BTreeMap<String, String>,
    /// Optional per-segment fallback map (`obf_segment -> orig_segment`) applied
    /// segment-by-segment when `exact_paths` has no match for a record.
    pub segment_fallbacks: BTreeMap<String, String>,
}

impl RecordPathMap {
    /// Create an empty [`RecordPathMap`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a [`RecordPathMap`] from an [`erek_ir::SymbolOverlay`]'s
    /// [`erek_ir::SymbolOverlay::exact_record_paths`] and
    /// [`erek_ir::SymbolOverlay::record_segment_fallbacks`] tables (`#148`).
    #[must_use]
    pub fn from_symbol_overlay(overlay: &erek_ir::SymbolOverlay) -> Self {
        let exact_paths = overlay
            .exact_record_paths()
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let segment_fallbacks = overlay
            .record_segment_fallbacks()
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Self {
            exact_paths,
            segment_fallbacks,
        }
    }

    /// Return `true` when both `exact_paths` and `segment_fallbacks` are empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.exact_paths.is_empty() && self.segment_fallbacks.is_empty()
    }

    /// Restore a logical path for `(record_name, peeled_logical)` using exact
    /// path lookup first and per-segment stem fallbacks second.
    #[must_use]
    pub fn restore_logical_path(&self, record_name: &str, peeled_logical: &str) -> Option<String> {
        let norm_record = normalize_lookup_path(record_name);
        let norm_peeled = normalize_lookup_path(peeled_logical);
        for key in [
            norm_record.as_str(),
            strip_known_ext(&norm_record),
            norm_peeled.as_str(),
            strip_known_ext(&norm_peeled),
        ] {
            if !key.is_empty()
                && let Some(restored) = self.exact_paths.get(key)
            {
                return Some(restored.clone());
            }
        }
        if !self.segment_fallbacks.is_empty() && !norm_peeled.is_empty() {
            let mut changed = false;
            let mut out_segs = Vec::new();
            for seg in norm_peeled.split('/') {
                let stem = strip_known_ext(seg);
                let suffix = &seg[stem.len()..];
                if !stem.is_empty()
                    && let Some(restored) = self.segment_fallbacks.get(stem)
                    && restored != stem
                {
                    changed = true;
                    out_segs.push(format!("{restored}{suffix}"));
                } else {
                    out_segs.push(seg.to_string());
                }
            }
            if changed {
                return Some(out_segs.join("/"));
            }
        }
        None
    }
}

fn normalize_lookup_path(raw: &str) -> String {
    let posix = if raw.contains('\\') {
        std::borrow::Cow::Owned(raw.replace('\\', "/"))
    } else {
        std::borrow::Cow::Borrowed(raw)
    };
    let mut s: &str = &posix;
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

/// Kind of a split output file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitFileKind {
    /// An ECMAScript module record (`import` / `export` metadata present).
    Module,
    /// A script/CommonJS record without ES module metadata.
    Script,
    /// A `--merge-abc` JSON asset record (`jsonFileContent` field).
    Json,
}

/// Lightweight metadata for one planned output file in
/// [`crate::PreparedDecompile::split_plan`] (`#148`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedSplitFile {
    /// Safe POSIX-separated relative output path (e.g. `"pages/Index.js"` or
    /// `"cfg.json"`), guaranteed free of `..`, leading `/`, drive prefixes,
    /// and Windows reserved device names.
    pub rel_path: String,
    /// Kind of this split record (`Module`, `Script`, or `Json`).
    pub kind: SplitFileKind,
    /// Owning [`ClassId`] in `Module::classes`.
    pub class_id: ClassId,
}

/// One file produced by [`decompile_module_split`] or [`decompile_module_split_each`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitFile {
    /// Safe POSIX-separated relative output path (e.g. `"pages/Index.js"` or
    /// `"cfg.json"`), guaranteed free of `..`, leading `/`, drive prefixes,
    /// and Windows reserved device names.
    pub rel_path: String,
    /// Canonical record name inside the `.abc` container (descriptor stripped
    /// of surrounding `L...;`, with `/` separators normalized as in `.abc`
    /// record names).
    pub record_name: String,
    /// Kind of this record (`Module`, `Script`, or `Json`).
    pub kind: SplitFileKind,
    /// Emitted source or JSON payload.
    pub text: String,
    /// Per-file decompile statistics (zeroed for `Json` records).
    pub stats: DecompileStats,
    /// Three-way source anchors relative to [`Self::text`], sorted by
    /// `(text_span.start, text_span.end)` when [`EmitOptions::capture_anchors`]
    /// is `true` (empty otherwise).
    pub anchors: Vec<SourceAnchor>,
}

/// Multi-file decompile output for a `--merge-abc` (or single-record) [`Module`].
#[derive(Clone, Debug)]
pub struct SplitDecompiledModule {
    /// Emitted files in deterministic class-table order.
    pub files: Vec<SplitFile>,
    /// Aggregate decompile statistics summed across all emitted files.
    pub stats: DecompileStats,
}

/// Synthetic/compiler metadata record descriptors that never correspond to
/// user source files in `--merge-abc` bundles.
const SYNTHETIC_DESCRIPTORS: &[&str] = &[
    "L_ESModuleRecord;",
    "L_ESScopeNamesRecord;",
    "L_ModuleRequestPhaseRecord;",
    "L_ESSlotNumberAnnotation;",
    "L_ESConcurrentModuleRequestsAnnotation;",
];

/// Windows reserved device basenames (case-insensitive) that must not be
/// emitted raw onto portable filesystems.
const WINDOWS_RESERVED: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "COM0", "COM1", "COM2", "COM3", "COM4",
    "COM5", "COM6", "COM7", "COM8", "COM9", "LPT0", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6",
    "LPT7", "LPT8", "LPT9",
];

/// Normalize a class descriptor or record identifier into a safe relative file
/// path with extension `ext` (or `"json"` when `is_json` is `true`) using
/// [`SplitPathPolicy::STANDARD`].
///
/// Returns `None` for compiler-internal metadata records (`L_ESModuleRecord;`,
/// `L_ESSlotNumberAnnotation;`, etc.).
#[must_use]
pub fn normalize_record_path(descriptor: &str, is_json: bool, ext: &str) -> Option<String> {
    normalize_record_path_with_policy(descriptor, is_json, ext, &SplitPathPolicy::STANDARD)
}

/// Normalize a class descriptor or record identifier into a safe relative file
/// path with extension `ext` (or `"json"` when `is_json` is `true`) under
/// `policy`.
///
/// Returns `None` for compiler-internal metadata records (`L_ESModuleRecord;`,
/// `L_ESSlotNumberAnnotation;`, etc.) and any descriptor rejected by
/// `policy.is_external_sdk`.
#[must_use]
pub fn normalize_record_path_with_policy(
    descriptor: &str,
    is_json: bool,
    ext: &str,
    policy: &SplitPathPolicy,
) -> Option<String> {
    if SYNTHETIC_DESCRIPTORS.contains(&descriptor) {
        return None;
    }
    let raw = (policy.strip_descriptor)(descriptor);
    if raw.is_empty() {
        return None;
    }
    if (policy.is_external_sdk)(raw) {
        return None;
    }

    let logical = (policy.peel_logical_path)(raw);
    Some(sanitize_logical_path_to_rel(logical, is_json, ext))
}

pub(crate) fn sanitize_static_split_rel_path(logical: &str, ext: &str) -> String {
    sanitize_logical_path_to_rel(logical, false, ext)
}

pub(crate) fn disambiguate_split_rel_path(base: String, used: &mut BTreeSet<String>) -> String {
    disambiguate_path(base, used)
}

fn sanitize_logical_path_to_rel(logical: &str, is_json: bool, ext: &str) -> String {
    let mut segments = Vec::new();
    for part in logical.split(['/', '\\']) {
        let trimmed = part.trim();
        if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
            continue;
        }
        let clean = sanitize_path_segment(trimmed);
        if !clean.is_empty() && clean != "." && clean != ".." {
            segments.push(clean);
        }
    }
    if segments.is_empty() {
        segments.push("index".to_string());
    }

    let target_ext = if is_json { "json" } else { ext };
    if let Some(last) = segments.last_mut() {
        // Strip existing matching source extension before appending `target_ext`.
        for known in [
            ".d.ets", ".d.ts", ".ets", ".tsx", ".ts", ".mjs", ".cjs", ".jsx", ".js", ".json",
        ] {
            if last.len() > known.len() && last.ends_with(known) {
                last.truncate(last.len() - known.len());
                break;
            }
        }
        let trimmed = last.trim_end_matches(['.', ' ']).to_string();
        *last = if trimmed.is_empty() {
            "_".to_string()
        } else {
            escape_windows_reserved_segment(&trimmed)
        };
        last.push('.');
        last.push_str(target_ext);
    }
    for seg in segments.iter_mut().rev().skip(1) {
        *seg = escape_windows_reserved_segment(seg);
    }
    segments.join("/")
}

fn sanitize_path_segment(seg: &str) -> String {
    let mut out = String::with_capacity(seg.len());
    for ch in seg.chars() {
        if ch.is_control() || matches!(ch, '<' | '>' | ':' | '"' | '|' | '?' | '*' | '\0') {
            out.push('_');
        } else {
            out.push(ch);
        }
    }
    let trimmed = out.trim_end_matches(['.', ' ']);
    trimmed.to_string()
}

/// Escape Windows reserved device names on the stem BEFORE the first `.`
/// (`aux.config` -> `aux_.config`, `CONIN$` -> `CONIN$_`), and strip any
/// trailing dots/spaces before `.` so segments are portable across NTFS/APFS/ext4.
fn escape_windows_reserved_segment(seg: &str) -> String {
    let (raw_stem, rest) = match seg.find('.') {
        Some(dot) => (&seg[..dot], &seg[dot..]),
        None => (seg, ""),
    };
    if raw_stem.is_empty() {
        return seg.to_string();
    }
    let stem = raw_stem.trim_end_matches(['.', ' ']);
    if stem.is_empty() {
        return format!("_{rest}");
    }
    if WINDOWS_RESERVED
        .iter()
        .any(|&r| stem.eq_ignore_ascii_case(r))
    {
        format!("{stem}_{rest}")
    } else if stem.len() != raw_stem.len() {
        format!("{stem}{rest}")
    } else {
        seg.to_string()
    }
}

/// Whether `cls` carries a `--merge-abc` `jsonFileContent` string field.
fn has_json_content(module: &Module, cls: &ClassData) -> bool {
    cls.fields.iter().any(|f| {
        sym_str(module, f.name) == "jsonFileContent"
            && f.initial_value
                .and_then(|cid| module.consts.get(cid))
                .is_some_and(|c| matches!(c, ConstView::String(_)))
    })
}

/// Extract the JSON payload from a `--merge-abc` JSON record class
/// (`jsonFileContent` field carrying a `Const::String`).
fn json_content_of(module: &Module, cls: &ClassData) -> Option<String> {
    for f in &cls.fields {
        if sym_str(module, f.name) == "jsonFileContent"
            && let Some(cid) = f.initial_value
            && let Some(ConstView::String(sym)) = module.consts.get(cid)
        {
            let mut s = sym_str(module, sym);
            if !s.is_empty() && !s.ends_with('\n') {
                s.push('\n');
            }
            return Some(s);
        }
    }
    None
}

/// Partition and decompile `module` into a multi-file directory tree.
///
/// - On multi-record bundles, emits one source (`.js`/`.ts`/extension) or
///   `.json` file per bundled record class, isolating per-record `EsModule`
///   slot bindings and rewriting internal bundle specifiers configured by
///   [`EmitOptions::split_policy`] into relative POSIX imports.
/// - On standalone single-module containers (`L_GLOBAL;`), emits a single
///   file named after `L_GLOBAL;`'s `source_file` (or `index.<ext>`).
///
/// When [`EmitOptions::capture_anchors`] is `true` and an emitted
/// [`SplitFile::text`] exceeds `u32::MAX` UTF-8 bytes, that file's
/// [`SplitFile::anchors`] degrades cleanly to empty while preserving `text` and
/// `stats`; use [`try_decompile_module_split`] to receive a typed
/// [`AnchorOverflowError`] instead.
pub fn decompile_module_split(module: &Module, opts: &EmitOptions) -> SplitDecompiledModule {
    let mut files = Vec::new();
    let stats = match decompile_module_split_each(module, opts, |sf| -> Result<(), Infallible> {
        files.push(sf);
        Ok(())
    }) {
        Ok(stats) => stats,
        Err(never) => match never {},
    };
    SplitDecompiledModule { files, stats }
}

/// Fallibly partition and decompile `module` into a multi-file directory tree,
/// returning [`AnchorOverflowError`] if [`EmitOptions::capture_anchors`] is
/// `true` and any emitted [`SplitFile::text`] exceeds `u32::MAX` UTF-8 bytes
/// (`#148`).
pub fn try_decompile_module_split(
    module: &Module,
    options: &EmitOptions,
) -> Result<SplitDecompiledModule, AnchorOverflowError> {
    try_decompile_module_split_with_prebuilt(module, options, None, None, None, None, None, None)
}

#[allow(
    clippy::too_many_arguments,
    reason = "prebuilt split runner threads module, options, shared index, weights, dynamic/static plans, static names, and extension scan"
)]
pub(crate) fn try_decompile_module_split_with_prebuilt(
    module: &Module,
    options: &EmitOptions,
    prebuilt_index: Option<&DecompileIndex>,
    prebuilt_weights: Option<&[u32]>,
    prebuilt_dynamic_plan: Option<&DynamicSplitPlan>,
    prebuilt_static_plan: Option<&crate::emit::static_arkts::StaticSplitPlan>,
    prebuilt_static_names: Option<&std::sync::Arc<crate::static_folds::StaticNameTable>>,
    prebuilt_ext_scan: Option<&std::sync::Arc<dyn std::any::Any + Send + Sync>>,
) -> Result<SplitDecompiledModule, AnchorOverflowError> {
    let mut files = Vec::new();
    let mut overflow: Option<AnchorOverflowError> = None;
    let stats = match decompile_module_split_each_capturing(
        module,
        options,
        prebuilt_index,
        prebuilt_weights,
        prebuilt_dynamic_plan,
        prebuilt_static_plan,
        prebuilt_static_names,
        prebuilt_ext_scan,
        BatchLimits::default(),
        |sf| -> Result<(), Infallible> {
            files.push(sf);
            Ok(())
        },
        Some(&mut overflow),
    ) {
        Ok(stats) => stats,
        Err(never) => match never {},
    };
    if let Some(err) = overflow {
        return Err(err);
    }
    Ok(SplitDecompiledModule { files, stats })
}

/// Test-only helper exposing [`decompile_module_split`] with custom [`BatchLimits`].
#[cfg(test)]
pub(crate) fn split_with_limits(
    module: &Module,
    opts: &EmitOptions,
    limits: BatchLimits,
) -> SplitDecompiledModule {
    let mut files = Vec::new();
    let stats = match decompile_module_split_each_with_limits(
        module,
        opts,
        limits,
        |sf| -> Result<(), Infallible> {
            files.push(sf);
            Ok(())
        },
    ) {
        Ok(stats) => stats,
        Err(never) => match never {},
    };
    SplitDecompiledModule { files, stats }
}

/// Partition and stream each emitted [`SplitFile`] of `module` in deterministic
/// class-table order to `on_file` without buffering all function ASTs or all
/// [`SplitFile`] payloads in memory.
///
/// Records are prepared in adaptive parallel batches capped at `65,536`
/// deduplicated transitive instructions (`MAX_BATCH_PREPARED_INSTS`) and `512`
/// transitive functions (`MAX_BATCH_PREPARED_FUNCS`), delivered one-by-one to
/// `on_file` in exact `planned` order, and their ASTs are dropped before
/// starting the next batch. Behavior, file contents, and [`DecompileStats`] are
/// 100% shared and byte-identical with [`decompile_module_split`].
pub fn decompile_module_split_each<F, E>(
    module: &Module,
    opts: &EmitOptions,
    on_file: F,
) -> Result<DecompileStats, E>
where
    F: FnMut(SplitFile) -> Result<(), E>,
{
    decompile_module_split_each_with_limits(module, opts, BatchLimits::default(), on_file)
}

/// Lightweight `Send + Sync` dynamic split plan cached inside
/// [`crate::PreparedDecompile`] (`0` resident ASTs).
#[derive(Clone)]
pub(crate) struct DynamicSplitPlan {
    pub(crate) planned_public: Vec<PlannedSplitFile>,
    pub(crate) planned: Vec<PlannedRecord>,
    pub(crate) spec_to_idx: HashMap<String, usize>,
    pub(crate) id_to_planned_idx: BTreeMap<u32, usize>,
    pub(crate) path_map: Option<RecordPathMap>,
    pub(crate) record_entries: BTreeSet<FuncId>,
    pub(crate) consumed: std::sync::Arc<BTreeSet<FuncId>>,
    pub(crate) consumed_shared_with_snapshot: bool,
    pub(crate) class_all_funcs: HashMap<ClassId, Vec<FuncId>>,
    pub(crate) class_funcs: HashMap<ClassId, Vec<FuncId>>,
    pub(crate) unwrapped_inits: BTreeSet<FuncId>,
    pub(crate) orphan_scope_table: OrphanScopeTable,
    pub(crate) is_standalone: bool,
    pub(crate) active_ext: String,
    pub(crate) has_fallback_slot: bool,
}

impl DynamicSplitPlan {
    pub(crate) fn dynamic_split_plan_approx_heap_bytes(&self) -> u64 {
        use crate::emit::prepared::{
            arc_box_heap_bytes, btreemap_heap_bytes, btreeset_heap_bytes, hashmap_heap_bytes,
            string_heap_bytes, vec_heap_bytes, vec_plain_heap_bytes,
        };

        let path_map_bytes = self.path_map.as_ref().map_or(0, |pm| {
            btreemap_heap_bytes(&pm.exact_paths, string_heap_bytes, string_heap_bytes)
                .saturating_add(btreemap_heap_bytes(
                    &pm.segment_fallbacks,
                    string_heap_bytes,
                    string_heap_bytes,
                ))
        });
        let consumed_bytes = if self.consumed_shared_with_snapshot {
            0
        } else {
            arc_box_heap_bytes::<BTreeSet<FuncId>>()
                .saturating_add(btreeset_heap_bytes(&self.consumed, |_| 0))
        };

        (std::mem::size_of::<Self>() as u64)
            .saturating_add(vec_heap_bytes(&self.planned_public, |p| {
                string_heap_bytes(&p.rel_path)
            }))
            .saturating_add(vec_heap_bytes(&self.planned, |p| {
                string_heap_bytes(&p.rel_path)
                    .saturating_add(string_heap_bytes(&p.orig_rel_path))
                    .saturating_add(string_heap_bytes(&p.record_name))
            }))
            .saturating_add(hashmap_heap_bytes(
                &self.spec_to_idx,
                string_heap_bytes,
                |_| 0,
            ))
            .saturating_add(btreemap_heap_bytes(&self.id_to_planned_idx, |_| 0, |_| 0))
            .saturating_add(path_map_bytes)
            .saturating_add(btreeset_heap_bytes(&self.record_entries, |_| 0))
            .saturating_add(consumed_bytes)
            .saturating_add(hashmap_heap_bytes(
                &self.class_all_funcs,
                |_| 0,
                vec_plain_heap_bytes,
            ))
            .saturating_add(hashmap_heap_bytes(
                &self.class_funcs,
                |_| 0,
                vec_plain_heap_bytes,
            ))
            .saturating_add(btreeset_heap_bytes(&self.unwrapped_inits, |_| 0))
            .saturating_add(self.orphan_scope_table.orphan_scope_approx_heap_bytes())
            .saturating_add(string_heap_bytes(&self.active_ext))
    }
}

pub(crate) fn build_dynamic_split_plan(
    module: &Module,
    index: &DecompileIndex,
    opts: &EmitOptions,
) -> DynamicSplitPlan {
    build_dynamic_split_plan_with_consumed(module, index, None, opts)
}

pub(crate) fn build_dynamic_split_plan_with_consumed(
    module: &Module,
    index: &DecompileIndex,
    prebuilt_consumed: Option<&std::sync::Arc<BTreeSet<FuncId>>>,
    opts: &EmitOptions,
) -> DynamicSplitPlan {
    let policy = opts
        .split_policy
        .as_ref()
        .unwrap_or(&SplitPathPolicy::STANDARD);
    let ext = opts
        .extension
        .as_deref()
        .and_then(DecompileExtension::default_split_ext)
        .unwrap_or(if opts.ts { "ts" } else { "js" });

    let record_entries = index
        .split_record_entries
        .clone()
        .unwrap_or_else(|| collect_module_record_entries(module));
    let consumed_cow: std::borrow::Cow<'_, BTreeSet<FuncId>> = match prebuilt_consumed {
        Some(base) if record_entries.iter().all(|fid| !base.contains(fid)) => {
            std::borrow::Cow::Borrowed(base.as_ref())
        }
        Some(base) => {
            let mut filtered = (**base).clone();
            for fid in &record_entries {
                filtered.remove(fid);
            }
            std::borrow::Cow::Owned(filtered)
        }
        None => {
            let mut fresh = consumed_functions_cached(module, &index.const_method_refs);
            for fid in &record_entries {
                fresh.remove(fid);
            }
            std::borrow::Cow::Owned(fresh)
        }
    };
    let (consumed, consumed_shared_with_snapshot) = match (prebuilt_consumed, consumed_cow) {
        (Some(base), std::borrow::Cow::Borrowed(_)) => (std::sync::Arc::clone(base), true),
        (_, cow) => (std::sync::Arc::new(cow.into_owned()), false),
    };
    let has_fallback_slot = index_has_fallback_module_slot(index);

    // Group all functions and top-level unconsumed functions by `ClassId`.
    let mut class_all_funcs: HashMap<ClassId, Vec<FuncId>> = HashMap::new();
    let mut class_funcs: HashMap<ClassId, Vec<FuncId>> = HashMap::new();
    let mut unwrapped_inits: BTreeSet<FuncId> = BTreeSet::new();
    let ext_unwraps_init = !opts.call_entry && opts.has_sugar_extension();
    for (fi, fdata) in module.functions.iter().enumerate() {
        let fid = FuncId::new(fi as u32);
        class_all_funcs.entry(fdata.class_id).or_default().push(fid);
        if !consumed.contains(&fid) {
            class_funcs.entry(fdata.class_id).or_default().push(fid);
            if ext_unwraps_init
                && (fdata.role.is_module_init() || sym_str(module, fdata.name) == "func_main_0")
            {
                unwrapped_inits.insert(fid);
            }
        }
    }
    let orphan_scope_table = OrphanScopeTable::build_with_shared_consumed(
        module,
        index,
        std::sync::Arc::clone(&consumed),
        &unwrapped_inits,
    );

    let is_standalone = is_standalone_single_module(module, &class_all_funcs);
    let active_overlay = opts.active_overlay();
    let derived_overlay_map = if opts.record_path_map.is_none() {
        active_overlay
            .filter(|ov| {
                !ov.exact_record_paths().is_empty() || !ov.record_segment_fallbacks().is_empty()
            })
            .map(RecordPathMap::from_symbol_overlay)
    } else {
        None
    };
    let path_map = opts
        .record_path_map
        .as_deref()
        .cloned()
        .or(derived_overlay_map)
        .filter(|m| !m.is_empty());
    let overlay_gates_classes = opts.record_path_map.is_none()
        && active_overlay.is_some_and(|ov| !ov.covered_classes().is_empty());

    let mut planned: Vec<PlannedRecord> = Vec::new();
    let mut planned_public: Vec<PlannedSplitFile> = Vec::new();
    let mut used_paths: BTreeSet<String> = BTreeSet::new();

    for (ci, cls) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        let desc = sym_str(module, cls.descriptor);
        if cls.role.is_metadata() || SYNTHETIC_DESCRIPTORS.contains(&desc.as_str()) {
            continue;
        }
        let is_global_cls = cls.role.is_global() || desc == "L_GLOBAL;";
        let is_json = has_json_content(module, cls);
        let has_funcs = class_funcs.get(&cid).is_some_and(|v| !v.is_empty());
        let has_esm = module.class_es_module(cid).is_some()
            || (is_standalone
                && is_global_cls
                && (!module.imports.is_empty()
                    || !module.exports.is_empty()
                    || !module.module_requests.is_empty()));
        if !is_json && !has_funcs && !has_esm {
            continue;
        }

        let apply_path_map =
            !overlay_gates_classes || active_overlay.is_none_or(|ov| ov.is_class_covered(cid));
        let class_path_map = apply_path_map.then_some(path_map.as_ref()).flatten();

        let record_name = (policy.strip_descriptor)(&desc).to_string();
        let (orig_rel_path, base_path) = if is_standalone && is_global_cls {
            let sf_str = cls.source_file.map(|sf| sym_str(module, sf));
            let orig = sf_str
                .as_deref()
                .and_then(|sf| normalize_record_path_with_policy(sf, false, ext, policy))
                .unwrap_or_else(|| format!("index.{ext}"));
            let base = if let (Some(map), Some(sf_s)) = (class_path_map, sf_str.as_deref()) {
                let peeled = (policy.peel_logical_path)((policy.strip_descriptor)(sf_s));
                if let Some(restored) = map.restore_logical_path(sf_s, peeled) {
                    sanitize_logical_path_to_rel(&restored, false, ext)
                } else {
                    orig.clone()
                }
            } else {
                orig.clone()
            };
            (orig, base)
        } else {
            let Some(orig) = normalize_record_path_with_policy(&desc, is_json, ext, policy) else {
                continue;
            };
            let base = if let Some(map) = class_path_map {
                let peeled = (policy.peel_logical_path)(&record_name);
                if let Some(restored) = map.restore_logical_path(&record_name, peeled) {
                    sanitize_logical_path_to_rel(&restored, is_json, ext)
                } else {
                    orig.clone()
                }
            } else {
                orig.clone()
            };
            (orig, base)
        };

        let rel_path = disambiguate_path(base_path, &mut used_paths);
        let kind = if is_json {
            SplitFileKind::Json
        } else if has_esm {
            SplitFileKind::Module
        } else {
            SplitFileKind::Script
        };
        planned_public.push(PlannedSplitFile {
            rel_path: rel_path.clone(),
            kind,
            class_id: cid,
        });
        planned.push(PlannedRecord {
            cid,
            rel_path,
            orig_rel_path,
            record_name,
            kind,
            apply_path_map,
        });
    }

    let mut spec_to_idx: HashMap<String, usize> = HashMap::new();
    for (idx, p) in planned.iter().enumerate() {
        for key in candidate_record_keys(
            &p.record_name,
            &p.orig_rel_path,
            &p.orig_rel_path,
            ext,
            policy,
        ) {
            spec_to_idx.entry(key).or_insert(idx);
        }
    }
    for (idx, p) in planned.iter().enumerate() {
        for key in candidate_record_keys(&p.record_name, &p.orig_rel_path, &p.rel_path, ext, policy)
        {
            spec_to_idx.entry(key).or_insert(idx);
        }
    }
    let id_to_planned_idx = build_module_id_map(module, &planned);

    DynamicSplitPlan {
        planned_public,
        planned,
        spec_to_idx,
        id_to_planned_idx,
        path_map,
        record_entries,
        consumed,
        consumed_shared_with_snapshot,
        class_all_funcs,
        class_funcs,
        unwrapped_inits,
        orphan_scope_table,
        is_standalone,
        active_ext: ext.to_string(),
        has_fallback_slot,
    }
}

/// Render a single planned entry `entry_index` from `split_plan` on demand
/// (`#148` `PreparedDecompile::decompile_split_entry`), keeping zero other
/// records' ASTs resident.
#[allow(
    clippy::too_many_arguments,
    reason = "on-demand dynamic split renderer threads module, shared index, weights, split plan, optional prebuilt static name table and extension scan, entry index, options, and batch limits"
)]
pub(crate) fn render_dynamic_split_entry(
    module: &Module,
    index: &DecompileIndex,
    inst_weights: &[u32],
    split_plan: &DynamicSplitPlan,
    prebuilt_static_names: Option<&std::sync::Arc<crate::static_folds::StaticNameTable>>,
    prebuilt_ext_scan: Option<&std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    entry_index: usize,
    opts: &EmitOptions,
    limits: BatchLimits,
) -> Result<Option<SplitFile>, AnchorOverflowError> {
    let Some(plan) = split_plan.planned.get(entry_index) else {
        return Ok(None);
    };
    if plan.kind == SplitFileKind::Json {
        let json_text =
            json_content_of(module, &module.classes[plan.cid.index()]).unwrap_or_default();
        return Ok(Some(SplitFile {
            rel_path: plan.rel_path.clone(),
            record_name: plan.record_name.clone(),
            kind: SplitFileKind::Json,
            text: json_text,
            stats: DecompileStats::default(),
            anchors: Vec::new(),
        }));
    }
    let mixed_static_names: Option<std::sync::Arc<crate::static_folds::StaticNameTable>> =
        match prebuilt_static_names {
            Some(sn) => Some(std::sync::Arc::clone(sn)),
            None if crate::static_folds::StaticNameTable::module_has_any_static_func(module) => {
                Some(std::sync::Arc::new(
                    crate::static_folds::StaticNameTable::build(
                        module,
                        Some(&index.static_lambdas),
                        opts.active_overlay(),
                        None,
                        opts.is_forensic(),
                        crate::static_folds::StaticGlobalGrouping::PerClass,
                    ),
                ))
            }
            None => None,
        };
    let sn_ref = mixed_static_names.as_deref();
    let ext_module_scan: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> =
        match prebuilt_ext_scan {
            Some(scan) => Some(std::sync::Arc::clone(scan)),
            None => compute_extension_module_scan(module, opts),
        };

    let policy = opts
        .split_policy
        .as_ref()
        .unwrap_or(&SplitPathPolicy::STANDARD);
    let ext = split_plan.active_ext.as_str();
    let tfs = split_plan
        .class_funcs
        .get(&plan.cid)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut visited_fids: BTreeSet<FuncId> = BTreeSet::new();
    let mut batch_inst_weight = 0usize;
    let mut single_oversized = false;
    if tfs.len() <= 1 {
        let _ = try_extend_batch_funcs_split_cached(
            module,
            &index.const_method_refs,
            inst_weights,
            tfs,
            &mut visited_fids,
            &mut batch_inst_weight,
            None,
            &split_plan.record_entries,
        );
    } else if !try_extend_batch_funcs_split_cached(
        module,
        &index.const_method_refs,
        inst_weights,
        tfs,
        &mut visited_fids,
        &mut batch_inst_weight,
        Some(limits),
        &split_plan.record_entries,
    ) {
        single_oversized = true;
    }

    let mut batch_prepared: BTreeMap<FuncId, PreparedFunc> = BTreeMap::new();
    let mut batch_ts_enums: BTreeMap<FuncId, crate::ts_enum::TsEnumDecl> = BTreeMap::new();
    let mut batch_ext_func_memo = ExtFuncMemo::default();
    let mut batch_ext_plans: BTreeMap<FuncId, Box<dyn std::any::Any + Send + Sync>> =
        BTreeMap::new();
    let mut orphans: BTreeSet<String> = BTreeSet::new();

    if single_oversized {
        if let Some(all_fids) = split_plan.class_all_funcs.get(&plan.cid) {
            let rec_inits: Vec<FuncId> = all_fids
                .iter()
                .copied()
                .filter(|f| {
                    split_plan.unwrapped_inits.contains(f)
                        || ((opts.ts || opts.has_sugar_extension())
                            && !split_plan.consumed.contains(f)
                            && module.func(*f).is_some_and(|fd| {
                                fd.role.is_module_init()
                                    || sym_str(module, fd.name) == "func_main_0"
                            }))
                })
                .collect();
            let mut covered = BTreeSet::new();
            if !rec_inits.is_empty() {
                let mut w = 0usize;
                let _ = try_extend_batch_funcs_split_cached(
                    module,
                    &index.const_method_refs,
                    inst_weights,
                    &rec_inits,
                    &mut covered,
                    &mut w,
                    None,
                    &split_plan.record_entries,
                );
                let mut init_prep: BTreeMap<FuncId, PreparedFunc> = covered
                    .par_iter()
                    .map(|&fid| {
                        (
                            fid,
                            prepare_func_ex_with_static_names(
                                module,
                                Some(index),
                                fid,
                                !split_plan.consumed.contains(&fid),
                                opts,
                                sn_ref,
                                Some(true),
                            ),
                        )
                    })
                    .collect();
                crate::folds::desugar_hbc_v1_coroutines(module, Some(index), &mut init_prep);
                crate::folds::desugar_lexical_this_and_new_target(
                    module,
                    Some(index),
                    &index.const_method_refs,
                    &mut init_prep,
                );
                if opts.ts || opts.has_sugar_extension() {
                    batch_ts_enums.extend(crate::ts_enum::desugar_ts_enums_in_batch(
                        module,
                        Some(&index.desugar_summary),
                        &index.const_method_refs,
                        &mut init_prep,
                    ));
                }
                run_batch_extension_hooks(
                    module,
                    opts,
                    ext_module_scan.as_deref(),
                    &init_prep,
                    &mut batch_ext_func_memo,
                    &mut batch_ext_plans,
                );
                let mut init_decls: HashMap<FuncId, HashSet<String>> = HashMap::new();
                for &ifid in &rec_inits {
                    if split_plan.unwrapped_inits.contains(&ifid)
                        && let Some(p) = init_prep.get(&ifid)
                    {
                        init_decls.insert(ifid, collect_root_init_decls(p));
                    }
                }
                let empty = HashSet::new();
                for (&fid, p) in &init_prep {
                    if module.func(fid).map(|fd| fd.class_id) == Some(plan.cid) {
                        let root = split_plan
                            .orphan_scope_table
                            .top_emitted_ancestor(module, index, fid);
                        let rd = init_decls.get(&root).unwrap_or(&empty);
                        orphans.extend(
                            split_plan
                                .orphan_scope_table
                                .orphans_in_prepared_func(module, index, p, rd),
                        );
                    }
                }
                batch_prepared = init_prep;
            }
            let rem_fids: Vec<FuncId> = all_fids
                .iter()
                .copied()
                .filter(|f| !covered.contains(f))
                .collect();
            orphans.extend(collect_orphans_for_funcs(
                module,
                index,
                &split_plan.orphan_scope_table,
                &rem_fids,
                split_plan.has_fallback_slot,
            ));
        }
    } else {
        let emit_fids: Vec<FuncId> = visited_fids.iter().copied().collect();
        let mut extra_orphan_fids: Vec<FuncId> = Vec::new();
        if let Some(all_fids) = split_plan.class_all_funcs.get(&plan.cid) {
            for &fid in all_fids {
                if !visited_fids.contains(&fid)
                    && func_may_have_orphan_lexenv(module, fid, index, split_plan.has_fallback_slot)
                {
                    extra_orphan_fids.push(fid);
                }
            }
        }
        let prepared_items: Vec<(FuncId, PreparedFunc)> = emit_fids
            .into_par_iter()
            .map(|fid| {
                let top_level = !split_plan.consumed.contains(&fid);
                (
                    fid,
                    prepare_func_ex_with_static_names(
                        module,
                        Some(index),
                        fid,
                        top_level,
                        opts,
                        sn_ref,
                        Some(true),
                    ),
                )
            })
            .collect();
        batch_prepared.extend(prepared_items);
        crate::folds::desugar_hbc_v1_coroutines(module, Some(index), &mut batch_prepared);
        crate::folds::desugar_lexical_this_and_new_target(
            module,
            Some(index),
            &index.const_method_refs,
            &mut batch_prepared,
        );
        if opts.ts || opts.has_sugar_extension() {
            batch_ts_enums.extend(crate::ts_enum::desugar_ts_enums_in_batch(
                module,
                Some(&index.desugar_summary),
                &index.const_method_refs,
                &mut batch_prepared,
            ));
        }
        run_batch_extension_hooks(
            module,
            opts,
            ext_module_scan.as_deref(),
            &batch_prepared,
            &mut batch_ext_func_memo,
            &mut batch_ext_plans,
        );

        let mut init_decls: HashMap<FuncId, HashSet<String>> = HashMap::new();
        if !split_plan.unwrapped_inits.is_empty() {
            for (&ifid, p) in &batch_prepared {
                if split_plan.unwrapped_inits.contains(&ifid) {
                    init_decls.insert(ifid, collect_root_init_decls(p));
                }
            }
        }
        let empty_decls = HashSet::new();
        for (&fid, pre) in &batch_prepared {
            if module.func(fid).map(|fd| fd.class_id) != Some(plan.cid) {
                continue;
            }
            let root = split_plan
                .orphan_scope_table
                .top_emitted_ancestor(module, index, fid);
            let rd = init_decls.get(&root).unwrap_or(&empty_decls);
            orphans.extend(
                split_plan
                    .orphan_scope_table
                    .orphans_in_prepared_func(module, index, pre, rd),
            );
        }
        for chunk in extra_orphan_fids.chunks(ORPHAN_SCAN_BATCH) {
            let extra: Vec<BTreeSet<String>> = chunk
                .par_iter()
                .filter_map(|&fid| {
                    if module.func(fid)?.class_id != plan.cid {
                        return None;
                    }
                    let (rf, _) = recover_func_ex_with_static_names(
                        module,
                        fid,
                        Some(index),
                        opts.active_overlay(),
                        sn_ref,
                        Some(true),
                        false,
                    );
                    let os = split_plan
                        .orphan_scope_table
                        .orphans_in_recovered_func(module, index, &rf);
                    (!os.is_empty()).then_some(os)
                })
                .collect();
            for os in extra {
                orphans.extend(os);
            }
        }
    }

    let cls = &module.classes[plan.cid.index()];
    let fallback_esm;
    let esm: Option<&EsModule> = if let Some(e) = module.class_es_module(plan.cid) {
        Some(e)
    } else if split_plan.is_standalone
        && (!module.imports.is_empty()
            || !module.exports.is_empty()
            || !module.module_requests.is_empty())
    {
        fallback_esm = EsModule {
            imports: module.imports.clone(),
            exports: module.exports.clone(),
            module_requests: module.module_requests.clone(),
        };
        Some(&fallback_esm)
    } else {
        None
    };

    let record_funcs: &[FuncId] = if !cls.methods.is_empty() {
        &cls.methods
    } else {
        split_plan
            .class_all_funcs
            .get(&plan.cid)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    };

    let mut em = Emitter::new_internal(module, Some(index), opts, module.dialect);
    em.static_names = mixed_static_names;
    em.ext_module_scan = ext_module_scan;
    em.ext_func_memo = batch_ext_func_memo;
    em.ext_plans = batch_ext_plans;
    em.prepared = batch_prepared;
    em.split_mode_override = Some(true);
    em.ts_enums = batch_ts_enums;
    em.split_rewrite = Some(SplitRequireContext {
        module,
        my_idx: entry_index,
        my_rel_path: &plan.rel_path,
        planned: &split_plan.planned,
        id_to_planned_idx: &split_plan.id_to_planned_idx,
        spec_to_idx: &split_plan.spec_to_idx,
        active_ext: ext,
        policy,
        path_map: split_plan.path_map.as_ref(),
    });

    let text = emit_single_record(
        &mut em,
        plan.cid,
        &plan.rel_path,
        esm,
        record_funcs,
        tfs,
        orphans,
        &split_plan.consumed,
        &split_plan.record_entries,
        inst_weights,
        limits,
        single_oversized,
        &split_plan.planned,
        &split_plan.spec_to_idx,
        entry_index,
        ext,
        policy,
        split_plan.path_map.as_ref(),
    );
    em.prepared.clear();
    em.ts_enums.clear();
    em.ext_plans.clear();
    em.sugar_components.clear();
    let anchors = crate::anchor::finalize_anchors(
        text.len(),
        opts.capture_anchors,
        em.anchor_overflow,
        em.anchors,
    )?;
    Ok(Some(SplitFile {
        rel_path: plan.rel_path.clone(),
        record_name: plan.record_name.clone(),
        kind: plan.kind,
        text,
        stats: em.stats,
        anchors,
    }))
}

pub(crate) fn decompile_module_split_each_with_limits<F, E>(
    module: &Module,
    opts: &EmitOptions,
    limits: BatchLimits,
    on_file: F,
) -> Result<DecompileStats, E>
where
    F: FnMut(SplitFile) -> Result<(), E>,
{
    decompile_module_split_each_capturing(
        module, opts, None, None, None, None, None, None, limits, on_file, None,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal split runner supports both fresh streaming runs and prebuilt PreparedDecompile snapshots"
)]
pub(crate) fn decompile_module_split_each_capturing<F, E>(
    module: &Module,
    opts: &EmitOptions,
    prebuilt_index: Option<&DecompileIndex>,
    prebuilt_weights: Option<&[u32]>,
    prebuilt_dynamic_plan: Option<&DynamicSplitPlan>,
    prebuilt_static_plan: Option<&crate::emit::static_arkts::StaticSplitPlan>,
    prebuilt_static_names: Option<&std::sync::Arc<crate::static_folds::StaticNameTable>>,
    prebuilt_ext_scan: Option<&std::sync::Arc<dyn std::any::Any + Send + Sync>>,
    limits: BatchLimits,
    mut on_file: F,
    mut on_overflow: Option<&mut Option<AnchorOverflowError>>,
) -> Result<DecompileStats, E>
where
    F: FnMut(SplitFile) -> Result<(), E>,
{
    if module.dialect == erek_ir::Dialect::StaticArkTS {
        return crate::emit::static_arkts::decompile_static_module_split_each_with_names(
            module,
            opts,
            prebuilt_index,
            prebuilt_static_plan,
            prebuilt_static_names,
            prebuilt_ext_scan,
            limits,
            on_file,
            on_overflow,
        );
    }
    let policy = opts
        .split_policy
        .as_ref()
        .unwrap_or(&SplitPathPolicy::STANDARD);

    let owned_index;
    let index = match prebuilt_index {
        Some(idx) => idx,
        None => {
            owned_index = DecompileIndex::build_split(module);
            &owned_index
        }
    };
    let owned_weights;
    let inst_weights = match prebuilt_weights {
        Some(w) => w,
        None => {
            owned_weights = precompute_func_inst_weights(module);
            &owned_weights
        }
    };
    let owned_plan;
    let split_plan = match prebuilt_dynamic_plan {
        Some(p) => p,
        None => {
            owned_plan = build_dynamic_split_plan(module, index, opts);
            &owned_plan
        }
    };
    let mixed_static_names: Option<std::sync::Arc<crate::static_folds::StaticNameTable>> =
        match prebuilt_static_names {
            Some(sn) => Some(std::sync::Arc::clone(sn)),
            None if crate::static_folds::StaticNameTable::module_has_any_static_func(module) => {
                Some(std::sync::Arc::new(
                    crate::static_folds::StaticNameTable::build(
                        module,
                        Some(&index.static_lambdas),
                        opts.active_overlay(),
                        None,
                        opts.is_forensic(),
                        crate::static_folds::StaticGlobalGrouping::PerClass,
                    ),
                ))
            }
            None => None,
        };
    let sn_ref = mixed_static_names.as_deref();
    let ext_module_scan: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>> =
        match prebuilt_ext_scan {
            Some(scan) => Some(std::sync::Arc::clone(scan)),
            None => compute_extension_module_scan(module, opts),
        };

    let ext = split_plan.active_ext.as_str();
    let planned = &split_plan.planned;
    let spec_to_idx = &split_plan.spec_to_idx;
    let id_to_planned_idx = &split_plan.id_to_planned_idx;
    let plan_path_map = split_plan.path_map.as_ref();
    let record_entries = &split_plan.record_entries;
    let consumed = &split_plan.consumed;
    let class_all_funcs = &split_plan.class_all_funcs;
    let class_funcs = &split_plan.class_funcs;
    let unwrapped_inits = &split_plan.unwrapped_inits;
    let orphan_scope_table = &split_plan.orphan_scope_table;
    let is_standalone = split_plan.is_standalone;
    let has_fallback_slot = split_plan.has_fallback_slot;

    let max_records_per_batch = limits.max_funcs.max(1);
    let mut total_stats = DecompileStats::default();
    let mut batch_start = 0usize;

    while batch_start < planned.len() {
        let mut visited_fids: BTreeSet<FuncId> = BTreeSet::new();
        let mut batch_inst_weight = 0usize;
        let mut single_oversized = false;
        let mut batch_end = batch_start;

        while batch_end < planned.len() && batch_end - batch_start < max_records_per_batch {
            let plan = &planned[batch_end];
            if plan.kind == SplitFileKind::Json {
                batch_end += 1;
                continue;
            }
            let tfs = class_funcs.get(&plan.cid).map(Vec::as_slice).unwrap_or(&[]);
            if batch_end == batch_start {
                if tfs.len() <= 1 {
                    let _ = try_extend_batch_funcs_split_cached(
                        module,
                        &index.const_method_refs,
                        inst_weights,
                        tfs,
                        &mut visited_fids,
                        &mut batch_inst_weight,
                        None,
                        record_entries,
                    );
                } else if !try_extend_batch_funcs_split_cached(
                    module,
                    &index.const_method_refs,
                    inst_weights,
                    tfs,
                    &mut visited_fids,
                    &mut batch_inst_weight,
                    Some(limits),
                    record_entries,
                ) {
                    single_oversized = true;
                    batch_end = batch_start + 1;
                    break;
                }
                batch_end = batch_start + 1;
                if visited_fids.len() >= limits.max_funcs || batch_inst_weight >= limits.max_insts {
                    break;
                }
            } else {
                if !try_extend_batch_funcs_split_cached(
                    module,
                    &index.const_method_refs,
                    inst_weights,
                    tfs,
                    &mut visited_fids,
                    &mut batch_inst_weight,
                    Some(limits),
                    record_entries,
                ) {
                    break;
                }
                batch_end += 1;
                if visited_fids.len() >= limits.max_funcs || batch_inst_weight >= limits.max_insts {
                    break;
                }
            }
        }

        let batch_plans = &planned[batch_start..batch_end];
        let mut batch_prepared: BTreeMap<FuncId, PreparedFunc> = BTreeMap::new();
        let mut batch_ts_enums: BTreeMap<FuncId, crate::ts_enum::TsEnumDecl> = BTreeMap::new();
        let mut batch_ext_func_memo = ExtFuncMemo::default();
        let mut batch_ext_plans: BTreeMap<FuncId, Box<dyn std::any::Any + Send + Sync>> =
            BTreeMap::new();
        let mut batch_orphans: HashMap<ClassId, BTreeSet<String>> = HashMap::new();

        if single_oversized {
            let cid = batch_plans[0].cid;
            if let Some(all_fids) = class_all_funcs.get(&cid) {
                let rec_inits: Vec<FuncId> = all_fids
                    .iter()
                    .copied()
                    .filter(|f| {
                        unwrapped_inits.contains(f)
                            || ((opts.ts || opts.has_sugar_extension())
                                && !consumed.contains(f)
                                && module.func(*f).is_some_and(|fd| {
                                    fd.role.is_module_init()
                                        || sym_str(module, fd.name) == "func_main_0"
                                }))
                    })
                    .collect();
                let mut orphans = BTreeSet::new();
                let mut covered = BTreeSet::new();
                if !rec_inits.is_empty() {
                    let mut w = 0usize;
                    let _ = try_extend_batch_funcs_split_cached(
                        module,
                        &index.const_method_refs,
                        inst_weights,
                        &rec_inits,
                        &mut covered,
                        &mut w,
                        None,
                        record_entries,
                    );
                    let mut init_prep: BTreeMap<FuncId, PreparedFunc> = covered
                        .par_iter()
                        .map(|&fid| {
                            (
                                fid,
                                prepare_func_ex_with_static_names(
                                    module,
                                    Some(index),
                                    fid,
                                    !consumed.contains(&fid),
                                    opts,
                                    sn_ref,
                                    Some(true),
                                ),
                            )
                        })
                        .collect();
                    crate::folds::desugar_hbc_v1_coroutines(module, Some(index), &mut init_prep);
                    crate::folds::desugar_lexical_this_and_new_target(
                        module,
                        Some(index),
                        &index.const_method_refs,
                        &mut init_prep,
                    );
                    if opts.ts || opts.has_sugar_extension() {
                        batch_ts_enums.extend(crate::ts_enum::desugar_ts_enums_in_batch(
                            module,
                            Some(&index.desugar_summary),
                            &index.const_method_refs,
                            &mut init_prep,
                        ));
                    }
                    run_batch_extension_hooks(
                        module,
                        opts,
                        ext_module_scan.as_deref(),
                        &init_prep,
                        &mut batch_ext_func_memo,
                        &mut batch_ext_plans,
                    );
                    let mut init_decls: HashMap<FuncId, HashSet<String>> = HashMap::new();
                    for &ifid in &rec_inits {
                        if unwrapped_inits.contains(&ifid)
                            && let Some(p) = init_prep.get(&ifid)
                        {
                            init_decls.insert(ifid, collect_root_init_decls(p));
                        }
                    }
                    let empty = HashSet::new();
                    for (&fid, p) in &init_prep {
                        if module.func(fid).map(|fd| fd.class_id) == Some(cid) {
                            let root = orphan_scope_table.top_emitted_ancestor(module, index, fid);
                            let rd = init_decls.get(&root).unwrap_or(&empty);
                            orphans.extend(
                                orphan_scope_table.orphans_in_prepared_func(module, index, p, rd),
                            );
                        }
                    }
                    batch_prepared = init_prep;
                }
                let rem_fids: Vec<FuncId> = all_fids
                    .iter()
                    .copied()
                    .filter(|f| !covered.contains(f))
                    .collect();
                orphans.extend(collect_orphans_for_funcs(
                    module,
                    index,
                    orphan_scope_table,
                    &rem_fids,
                    has_fallback_slot,
                ));
                if !orphans.is_empty() {
                    batch_orphans.insert(cid, orphans);
                }
            }
        } else {
            let batch_cids: HashSet<ClassId> = batch_plans
                .iter()
                .filter(|p| p.kind != SplitFileKind::Json)
                .map(|p| p.cid)
                .collect();
            let emit_fids: Vec<FuncId> = visited_fids.iter().copied().collect();

            let mut extra_orphan_fids: Vec<FuncId> = Vec::new();
            for plan in batch_plans {
                if plan.kind == SplitFileKind::Json {
                    continue;
                }
                if let Some(all_fids) = class_all_funcs.get(&plan.cid) {
                    for &fid in all_fids {
                        if !visited_fids.contains(&fid)
                            && func_may_have_orphan_lexenv(module, fid, index, has_fallback_slot)
                        {
                            extra_orphan_fids.push(fid);
                        }
                    }
                }
            }

            let prepared_items: Vec<(FuncId, PreparedFunc)> = emit_fids
                .into_par_iter()
                .map(|fid| {
                    let top_level = !consumed.contains(&fid);
                    (
                        fid,
                        prepare_func_ex_with_static_names(
                            module,
                            Some(index),
                            fid,
                            top_level,
                            opts,
                            sn_ref,
                            Some(true),
                        ),
                    )
                })
                .collect();

            batch_prepared.extend(prepared_items);
            crate::folds::desugar_hbc_v1_coroutines(module, Some(index), &mut batch_prepared);
            crate::folds::desugar_lexical_this_and_new_target(
                module,
                Some(index),
                &index.const_method_refs,
                &mut batch_prepared,
            );
            if opts.ts || opts.has_sugar_extension() {
                batch_ts_enums.extend(crate::ts_enum::desugar_ts_enums_in_batch(
                    module,
                    Some(&index.desugar_summary),
                    &index.const_method_refs,
                    &mut batch_prepared,
                ));
            }
            run_batch_extension_hooks(
                module,
                opts,
                ext_module_scan.as_deref(),
                &batch_prepared,
                &mut batch_ext_func_memo,
                &mut batch_ext_plans,
            );

            let mut init_decls: HashMap<FuncId, HashSet<String>> = HashMap::new();
            if !unwrapped_inits.is_empty() {
                for (&ifid, p) in &batch_prepared {
                    if unwrapped_inits.contains(&ifid) {
                        init_decls.insert(ifid, collect_root_init_decls(p));
                    }
                }
            }
            let empty_decls = HashSet::new();
            for (&fid, pre) in &batch_prepared {
                let Some(cid) = module.func(fid).map(|fd| fd.class_id) else {
                    continue;
                };
                if !batch_cids.contains(&cid) {
                    continue;
                }
                let root = orphan_scope_table.top_emitted_ancestor(module, index, fid);
                let rd = init_decls.get(&root).unwrap_or(&empty_decls);
                let orphans = orphan_scope_table.orphans_in_prepared_func(module, index, pre, rd);
                if !orphans.is_empty() {
                    batch_orphans.entry(cid).or_default().extend(orphans);
                }
            }

            for chunk in extra_orphan_fids.chunks(ORPHAN_SCAN_BATCH) {
                let extra: Vec<(ClassId, BTreeSet<String>)> = chunk
                    .par_iter()
                    .filter_map(|&fid| {
                        let cid = module.func(fid)?.class_id;
                        let (rf, _) = recover_func_ex_with_static_names(
                            module,
                            fid,
                            Some(index),
                            opts.active_overlay(),
                            sn_ref,
                            Some(true),
                            false,
                        );
                        let orphans =
                            orphan_scope_table.orphans_in_recovered_func(module, index, &rf);
                        (!orphans.is_empty()).then_some((cid, orphans))
                    })
                    .collect();
                for (cid, orphans) in extra {
                    batch_orphans.entry(cid).or_default().extend(orphans);
                }
            }
        }

        for (offset, plan) in batch_plans.iter().enumerate() {
            let my_idx = batch_start + offset;
            if plan.kind == SplitFileKind::Json {
                let json_text =
                    json_content_of(module, &module.classes[plan.cid.index()]).unwrap_or_default();
                on_file(SplitFile {
                    rel_path: plan.rel_path.clone(),
                    record_name: plan.record_name.clone(),
                    kind: SplitFileKind::Json,
                    text: json_text,
                    stats: DecompileStats::default(),
                    anchors: Vec::new(),
                })?;
                continue;
            }

            let cls = &module.classes[plan.cid.index()];
            let fallback_esm;
            let esm: Option<&EsModule> = if let Some(e) = module.class_es_module(plan.cid) {
                Some(e)
            } else if is_standalone
                && (!module.imports.is_empty()
                    || !module.exports.is_empty()
                    || !module.module_requests.is_empty())
            {
                fallback_esm = EsModule {
                    imports: module.imports.clone(),
                    exports: module.exports.clone(),
                    module_requests: module.module_requests.clone(),
                };
                Some(&fallback_esm)
            } else {
                None
            };

            let record_funcs: &[FuncId] = if !cls.methods.is_empty() {
                &cls.methods
            } else {
                class_all_funcs
                    .get(&plan.cid)
                    .map(Vec::as_slice)
                    .unwrap_or(&[])
            };
            let top_funcs = class_funcs.get(&plan.cid).map(Vec::as_slice).unwrap_or(&[]);
            let orphans = batch_orphans.remove(&plan.cid).unwrap_or_default();

            let mut em = Emitter::new_internal(module, Some(index), opts, module.dialect);
            em.static_names = mixed_static_names.clone();
            em.ext_module_scan = ext_module_scan.clone();
            em.prepared = std::mem::take(&mut batch_prepared);
            em.split_mode_override = Some(true);
            em.ts_enums = std::mem::take(&mut batch_ts_enums);
            em.ext_func_memo = std::mem::take(&mut batch_ext_func_memo);
            em.ext_plans = std::mem::take(&mut batch_ext_plans);
            em.split_rewrite = Some(SplitRequireContext {
                module,
                my_idx,
                my_rel_path: &plan.rel_path,
                planned,
                id_to_planned_idx,
                spec_to_idx,
                active_ext: ext,
                policy,
                path_map: plan_path_map,
            });

            let text = emit_single_record(
                &mut em,
                plan.cid,
                &plan.rel_path,
                esm,
                record_funcs,
                top_funcs,
                orphans,
                consumed,
                record_entries,
                inst_weights,
                limits,
                single_oversized,
                planned,
                spec_to_idx,
                my_idx,
                ext,
                policy,
                plan_path_map,
            );
            batch_prepared = std::mem::take(&mut em.prepared);
            batch_ts_enums = std::mem::take(&mut em.ts_enums);
            batch_ext_func_memo = std::mem::take(&mut em.ext_func_memo);
            batch_ext_plans = std::mem::take(&mut em.ext_plans);
            let file_stats = em.stats;
            let anchors = match crate::anchor::finalize_anchors(
                text.len(),
                opts.capture_anchors,
                em.anchor_overflow,
                em.anchors,
            ) {
                Ok(a) => a,
                Err(err) => {
                    if let Some(slot) = on_overflow.as_deref_mut() {
                        if slot.is_none() {
                            *slot = Some(err);
                        }
                        return Ok(total_stats);
                    }
                    Vec::new()
                }
            };
            accumulate_decompile_stats(&mut total_stats, &file_stats);
            on_file(SplitFile {
                rel_path: plan.rel_path.clone(),
                record_name: plan.record_name.clone(),
                kind: plan.kind,
                text,
                stats: file_stats,
                anchors,
            })?;
        }

        // `batch_prepared`, `batch_ts_enums`, `batch_ext_func_memo`, and `batch_orphans` drop here before the next batch.
        batch_prepared.clear();
        batch_ts_enums.clear();
        batch_ext_plans.clear();
        batch_start = batch_end;
    }

    Ok(total_stats)
}

fn is_standalone_single_module(
    module: &Module,
    class_all_funcs: &HashMap<ClassId, Vec<FuncId>>,
) -> bool {
    let mut non_synth = 0usize;
    let mut has_global = false;
    for (ci, cls) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        let desc = sym_str(module, cls.descriptor);
        if cls.role.is_metadata() || SYNTHETIC_DESCRIPTORS.contains(&desc.as_str()) {
            continue;
        }
        let has_any_funcs =
            !cls.methods.is_empty() || class_all_funcs.get(&cid).is_some_and(|v| !v.is_empty());
        if !has_any_funcs
            && !cls.role.is_module_record()
            && module.class_module_record(cid).is_none()
            && module.class_es_module(cid).is_none()
            && !has_json_content(module, cls)
        {
            continue;
        }
        non_synth += 1;
        if cls.role.is_global() || desc == "L_GLOBAL;" {
            has_global = true;
        }
    }
    non_synth == 1 && has_global
}

fn disambiguate_path(base: String, used: &mut BTreeSet<String>) -> String {
    if used.insert(base.to_ascii_lowercase()) {
        return base;
    }
    let (stem, ext) = match base.rfind('.') {
        Some(dot) => (&base[..dot], &base[dot..]),
        None => (base.as_str(), ""),
    };
    let mut n = 1usize;
    loop {
        let cand = format!("{stem}${n}{ext}");
        if used.insert(cand.to_ascii_lowercase()) {
            return cand;
        }
        n += 1;
    }
}

fn candidate_record_keys(
    record_name: &str,
    orig_rel_path: &str,
    rel_path: &str,
    active_ext: &str,
    policy: &SplitPathPolicy,
) -> Vec<String> {
    let mut keys = vec![record_name.to_string()];
    let orig_no_ext = strip_ext_with_active(orig_rel_path, active_ext);
    keys.push(orig_no_ext.to_string());
    let no_ext = strip_ext_with_active(rel_path, active_ext);
    if no_ext != orig_no_ext {
        keys.push(no_ext.to_string());
    }
    if let Some((left, right)) = record_name.split_once('@') {
        keys.push(format!("{left}/{right}"));
    }
    let peeled = (policy.peel_logical_path)(record_name);
    if peeled != record_name {
        keys.push(peeled.to_string());
    }
    (policy.extra_record_keys)(record_name, &mut keys);
    keys
}

/// Strip a known source/JSON file suffix (`.d.ets`, `.d.ts`, `.ets`, `.tsx`,
/// `.ts`, `.mjs`, `.cjs`, `.jsx`, `.js`, `.json`) when present, returning
/// `path` unchanged otherwise.
#[must_use]
pub fn strip_known_ext(path: &str) -> &str {
    for ext in [
        ".d.ets", ".d.ts", ".ets", ".tsx", ".ts", ".mjs", ".cjs", ".jsx", ".js", ".json",
    ] {
        if let Some(s) = path.strip_suffix(ext) {
            return s;
        }
    }
    path
}

fn strip_ext_with_active<'a>(path: &'a str, active_ext: &str) -> &'a str {
    if !active_ext.is_empty()
        && let Some(stem) = path.strip_suffix(active_ext)
        && let Some(without_dot) = stem.strip_suffix('.')
    {
        return without_dot;
    }
    strip_known_ext(path)
}

#[derive(Clone, Debug)]
pub(crate) struct PlannedRecord {
    pub(crate) cid: ClassId,
    pub(crate) rel_path: String,
    pub(crate) orig_rel_path: String,
    pub(crate) record_name: String,
    pub(crate) kind: SplitFileKind,
    pub(crate) apply_path_map: bool,
}

#[allow(
    clippy::too_many_arguments,
    reason = "per-record split emitter threads record metadata, ESM tables, function slices, batch limits, specifier maps, and split policy"
)]
fn emit_single_record(
    em: &mut Emitter<'_>,
    cid: ClassId,
    my_rel_path: &str,
    esm: Option<&EsModule>,
    record_funcs: &[FuncId],
    top_funcs: &[FuncId],
    orphan_names: BTreeSet<String>,
    consumed: &BTreeSet<FuncId>,
    record_entries: &BTreeSet<FuncId>,
    inst_weights: &[u32],
    limits: BatchLimits,
    chunk_top_funcs: bool,
    planned: &[PlannedRecord],
    spec_to_idx: &HashMap<String, usize>,
    my_idx: usize,
    active_ext: &str,
    policy: &SplitPathPolicy,
    path_map: Option<&RecordPathMap>,
) -> String {
    let module = em.module;
    let opts = em.opts;
    let mut out = String::new();
    let suppress_preamble = opts
        .extension
        .as_deref()
        .is_some_and(DecompileExtension::suppress_split_preamble);
    if !suppress_preamble {
        out.push_str("// Decompiled by erek-decompile (erek) — Stage B + emission v1.\n");
        out.push_str("// Fallback honesty: `/* fallback Op … */` marks unrecoverable ops; `/* elided … */` marks deliberately dropped compiler guards.\n");
        if opts.ts {
            out.push_str("// TypeScript mode: annotations come from IR signatures (≤11-format files only, format fact #A7); functions without signatures keep bare parameter lists.\n");
        }
    }

    let resolve_spec = |spec_sym: erek_ir::Sym| -> String {
        let raw = sym_str(module, spec_sym);
        if let Some(rewritten) = rewrite_specifier(
            &raw,
            my_rel_path,
            planned,
            spec_to_idx,
            my_idx,
            active_ext,
            policy,
            path_map,
        ) {
            render_pool_string(module, &rewritten)
        } else {
            render_sym_string(module, spec_sym)
        }
    };

    let record_env = em
        .index
        .and_then(|idx| idx.per_class_env.as_ref())
        .and_then(|m| m.get(&cid));

    // 1. Imports (plus side-effect-only module requests in exact `module_requests` order).
    if let Some(esm) = esm {
        emit_esm_imports(
            module,
            &esm.imports,
            &esm.exports,
            &esm.module_requests,
            record_env.map(|env| env.import_locals.as_slice()),
            &mut em.fn_names,
            &resolve_spec,
            &mut out,
        );
    }

    // 2. Global store hoists scoped strictly to this record's functions.
    let is_hermes_abi = module
        .functions
        .first()
        .is_some_and(|f| f.frame_abi == erek_ir::FrameAbi::HERMES_DEFAULT);
    let mut globals = BTreeSet::new();
    let mut record_globals = BTreeSet::new();
    let mut local_slots = BTreeSet::new();
    for &fid in record_funcs {
        let Some(fd) = module.func(fid) else {
            continue;
        };
        for &bid in &fd.blocks {
            let Some(block) = module.block(bid) else {
                continue;
            };
            for &iid in &block.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::TryStoreGlobal { name, .. } => {
                        let n = sanitize(&sym_str(module, *name));
                        em.fn_names.reserve(&n);
                        if is_hermes_abi {
                            globals.insert(n);
                        }
                    }
                    Op::StoreGlobal { name, .. } => {
                        let n = sanitize(&sym_str(module, *name));
                        em.fn_names.reserve(&n);
                        if !is_hermes_abi {
                            globals.insert(n);
                        }
                    }
                    Op::StoreGlobalRecord { name, .. } => {
                        let n = sanitize(&sym_str(module, *name));
                        if record_globals.insert(n.clone()) {
                            em.fn_names.reserve(&n);
                        }
                    }
                    Op::LoadModuleVar {
                        index,
                        kind: ModuleVarKind::Local | ModuleVarKind::SendableLocal,
                    }
                    | Op::StoreModuleVar { index, .. } => {
                        local_slots.insert(*index);
                    }
                    _ => {}
                }
            }
        }
    }
    for g in &globals {
        em.module_predecls.insert(g.clone());
        out.push_str(&format!("var {g};\n"));
    }
    for g in record_globals.difference(&globals) {
        em.module_predecls.insert(g.clone());
        out.push_str(&format!("let {g};\n"));
    }

    // 3. Per-record local module-slot predeclarations (never duplicating `import` locals,
    //    hoisted module-stored `enum`s, or top-level extension declarations!).
    let mut suppressed_lets = BTreeSet::new();
    let ext_unwraps_init = !opts.call_entry && opts.has_sugar_extension();
    if opts.ts || opts.has_sugar_extension() {
        let ts_enums = std::mem::take(&mut em.ts_enums);
        for &f in top_funcs {
            if module.func(f).is_some_and(|fd| {
                fd.role.is_module_init() || sym_str(module, fd.name) == "func_main_0"
            }) {
                if !em.prepared.contains_key(&f) {
                    let _ = em.peek_prepared(f, true);
                }
                let rewritten_pre: Option<PreparedFunc> =
                    match (&em.split_rewrite, em.prepared.get(&f)) {
                        (Some(ctx), Some(p))
                            if p.top_level
                                && crate::split_records::nodes_have_require_call(&p.body) =>
                        {
                            let mut owned = p.clone();
                            crate::split_records::rewrite_split_prepared_func(ctx, &mut owned);
                            Some(owned)
                        }
                        (_, Some(p)) if p.top_level => None,
                        _ => Some(em.peek_prepared(f, true).into_owned()),
                    };
                let pre_ref: Option<&PreparedFunc> =
                    rewritten_pre.as_ref().or_else(|| em.prepared.get(&f));
                if let Some(pre) = pre_ref {
                    if ext_unwraps_init && let Some(ext) = opts.extension.as_deref() {
                        if let Some(plan) = em.ext_plans.get(&f) {
                            suppressed_lets
                                .extend(ext.planned_suppressed_let_names(plan.as_ref(), pre));
                        } else {
                            suppressed_lets.extend(ext.main_suppressed_let_names(pre));
                        }
                        suppressed_lets.extend(crate::ts_enum::collect_emitted_enum_names(
                            &pre.body, &ts_enums,
                        ));
                    } else {
                        suppressed_lets.extend(
                            crate::ts_enum::collect_root_module_stored_enum_names(
                                &pre.body, &ts_enums,
                            ),
                        );
                    }
                }
            }
        }
        em.ts_enums = ts_enums;
    }
    for sname in &suppressed_lets {
        em.fn_names.reserve(sname);
    }

    let mut declared_locals = suppressed_lets;
    for s in &local_slots {
        let name = record_env
            .and_then(|env| env.local_slots.get(s))
            .cloned()
            .unwrap_or_else(|| module_slot_fallback(*s));
        em.fn_names.reserve(&name);
        if declared_locals.insert(name.clone()) {
            em.module_predecls.insert(name.clone());
            out.push_str(&format!("let {name};\n"));
        }
    }

    // Also ensure any `ExportDecl::Local` binding not touched by bytecode instructions
    // has a declaration if no top-level function will declare it.
    let export_index = esm.map(|e| ExportLocalIndex::build(module, &e.exports, record_env));
    if let (Some(esm), Some(exp_idx)) = (esm, &export_index) {
        let top_fn_names: HashSet<String> = top_funcs
            .iter()
            .filter_map(|&f| module.func(f).map(|fd| (f, fd)))
            .map(|(f, fd)| {
                let raw = crate::names::overlay_func_leaf_name(opts.active_overlay(), f)
                    .unwrap_or_else(|| sym_str(module, fd.name));
                let unmangled = crate::legalize::unmangle_es2abc_name(&raw)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&raw);
                sanitize(unmangled)
            })
            .collect();
        for exp in &esm.exports {
            if let ExportDecl::Local { local_name, .. } = exp {
                let local = exp_idx.resolve(&sym_str(module, *local_name));
                if !declared_locals.contains(&local)
                    && !globals.contains(&local)
                    && !record_globals.contains(&local)
                    && !top_fn_names.contains(&local)
                    && declared_locals.insert(local.clone())
                {
                    em.fn_names.reserve(&local);
                    em.module_predecls.insert(local.clone());
                    out.push_str(&format!("let {local};\n"));
                }
            }
        }
    }

    // 4. Orphan lexical-slot predeclarations scoped to this record.
    for name in orphan_names {
        em.fn_names.reserve(&name);
        if !declared_locals.contains(&name)
            && !globals.contains(&name)
            && !record_globals.contains(&name)
        {
            em.module_predecls.insert(name.clone());
            out.push_str(&format!("let {name}; /* orphan lexenv slot (G1) */\n"));
        }
    }

    // 5. Top-level functions of this record.
    let mut entry_call: Option<String> = None;
    if chunk_top_funcs {
        let mut pre_prepared_inits = std::mem::take(&mut em.prepared);
        let mut pre_prepared_enums = std::mem::take(&mut em.ts_enums);
        let mut pre_prepared_plans = std::mem::take(&mut em.ext_plans);
        let owned_cache;
        let method_refs = match em.index {
            Some(idx) => &idx.const_method_refs,
            None => {
                owned_cache = crate::consts::ConstMethodRefCache::build(module);
                &owned_cache
            }
        };
        let mut cursor = 0usize;
        while cursor < top_funcs.len() {
            let (take, batch_fids) = next_bounded_top_batch_split_cached(
                module,
                method_refs,
                inst_weights,
                &top_funcs[cursor..],
                limits,
                record_entries,
            );
            let chunk = &top_funcs[cursor..cursor + take];
            cursor += take;
            let mut reused_batch: BTreeMap<FuncId, PreparedFunc> = BTreeMap::new();
            let mut reused_plans: BTreeMap<FuncId, Box<dyn std::any::Any + Send + Sync>> =
                BTreeMap::new();
            let mut to_prepare: Vec<FuncId> = Vec::with_capacity(batch_fids.len());
            for fid in batch_fids {
                let top_level = !consumed.contains(&fid);
                if let Some(pre) = pre_prepared_inits.remove(&fid) {
                    if pre.top_level == top_level {
                        reused_batch.insert(fid, pre);
                        if let Some(ed) = pre_prepared_enums.remove(&fid) {
                            em.ts_enums.insert(fid, ed);
                        }
                        if let Some(p) = pre_prepared_plans.remove(&fid) {
                            reused_plans.insert(fid, p);
                        }
                        continue;
                    }
                    pre_prepared_inits.insert(fid, pre);
                }
                to_prepare.push(fid);
            }
            if !to_prepare.is_empty() {
                let em_index = em.index;
                let em_sn = em.static_names.as_deref();
                let prepared_batch: Vec<(FuncId, PreparedFunc)> = to_prepare
                    .into_par_iter()
                    .map(|fid| {
                        let top_level = !consumed.contains(&fid);
                        (
                            fid,
                            prepare_func_ex_with_static_names(
                                module,
                                em_index,
                                fid,
                                top_level,
                                opts,
                                em_sn,
                                Some(true),
                            ),
                        )
                    })
                    .collect();
                reused_batch.extend(prepared_batch);
            }
            em.prepared = reused_batch;
            crate::folds::desugar_hbc_v1_coroutines(module, em.index, &mut em.prepared);
            crate::folds::desugar_lexical_this_and_new_target(
                module,
                em.index,
                method_refs,
                &mut em.prepared,
            );
            if opts.ts || opts.has_sugar_extension() {
                em.ts_enums
                    .extend(crate::ts_enum::desugar_ts_enums_in_batch(
                        module,
                        em.index.map(|ix| &ix.desugar_summary),
                        method_refs,
                        &mut em.prepared,
                    ));
            }
            run_batch_extension_hooks(
                module,
                opts,
                em.ext_module_scan.as_deref(),
                &em.prepared,
                &mut em.ext_func_memo,
                &mut em.ext_plans,
            );
            for (pfid, pplan) in reused_plans {
                em.ext_plans.entry(pfid).or_insert(pplan);
            }

            for &f in chunk {
                em.run_extension_precompute(f);
                let is_module_init = module.func(f).is_some_and(|fd| {
                    fd.role.is_module_init() || sym_str(module, fd.name) == "func_main_0"
                });
                if !opts.call_entry
                    && is_module_init
                    && opts.has_sugar_extension()
                    && em.try_emit_extension_module_init(f, &mut out)
                {
                    em.sugar_components.clear();
                    continue;
                }
                let emitted = em.emit_top_level_function(f, &mut out);
                if opts.call_entry && is_module_init {
                    entry_call = Some(emitted.emitted_name);
                }
                if opts.has_sugar_extension() {
                    em.sugar_components.clear();
                }
            }
            em.prepared.clear();
            em.ts_enums.clear();
            em.ext_plans.clear();
            em.sugar_components.clear();
        }
    } else {
        for &f in top_funcs {
            em.run_extension_precompute(f);
            let is_module_init = module.func(f).is_some_and(|fd| {
                fd.role.is_module_init() || sym_str(module, fd.name) == "func_main_0"
            });
            if !opts.call_entry
                && is_module_init
                && opts.has_sugar_extension()
                && em.try_emit_extension_module_init(f, &mut out)
            {
                em.sugar_components.clear();
                continue;
            }
            let emitted = em.emit_top_level_function(f, &mut out);
            if opts.call_entry && is_module_init {
                entry_call = Some(emitted.emitted_name);
            }
            if opts.has_sugar_extension() {
                em.sugar_components.clear();
            }
        }
    }
    if let Some(name) = entry_call {
        out.push_str(&format!("{name}.call(this);\n"));
    }

    // 6. Exports.
    if let (Some(esm), Some(exp_idx)) = (esm, &export_index) {
        for exp in &esm.exports {
            match exp {
                ExportDecl::Local {
                    local_name,
                    export_name,
                } => {
                    let local = exp_idx.resolve(&sym_str(module, *local_name));
                    let export = module_facing_name(module, &sym_str(module, *export_name));
                    if local == export {
                        out.push_str(&format!("export {{ {local} }};\n"));
                    } else {
                        out.push_str(&format!("export {{ {local} as {export} }};\n"));
                    }
                }
                ExportDecl::Indirect {
                    export_name,
                    import_name,
                    module_request,
                } => {
                    let import = module_facing_name(module, &sym_str(module, *import_name));
                    let export = module_facing_name(module, &sym_str(module, *export_name));
                    let spec = resolve_spec(*module_request);
                    out.push_str(&format!("export {{ {import} as {export} }} from {spec};\n"));
                }
                ExportDecl::Star { module_request } => {
                    let spec = resolve_spec(*module_request);
                    out.push_str(&format!("export * from {spec};\n"));
                }
            }
        }
    }

    out
}

/// Rewrite internal bundle specifiers (via `policy.internal_bundle_lookup_keys`),
/// relative imports across restored [`RecordPathMap`] directories (including
/// un-bundled targets when the importer is covered/moved), or extensionless JSON
/// relative imports (`./cfg` → `./cfg.json`) when the target record exists in
/// `planned`.
#[allow(
    clippy::too_many_arguments,
    reason = "specifier rewriter threads raw specifier, caller path, planned record table, lookup index, extension, policy, and class-scoped path map"
)]
pub(crate) fn rewrite_specifier(
    raw: &str,
    from_rel_path: &str,
    planned: &[PlannedRecord],
    spec_to_idx: &HashMap<String, usize>,
    my_idx: usize,
    active_ext: &str,
    policy: &SplitPathPolicy,
    path_map: Option<&RecordPathMap>,
) -> Option<String> {
    if raw.starts_with("./") || raw.starts_with("../") {
        let my_orig_rel_path = planned
            .get(my_idx)
            .map_or(from_rel_path, |p| p.orig_rel_path.as_str());
        let allow_path_map = planned.get(my_idx).is_none_or(|p| p.apply_path_map);
        let resolved = resolve_posix_relative(my_orig_rel_path, raw)?;
        let stripped = strip_ext_with_active(&resolved, active_ext);
        let target_idx = spec_to_idx
            .get(stripped)
            .or_else(|| spec_to_idx.get(resolved.as_str()))
            .copied();
        if let Some(target_idx) = target_idx
            && target_idx != my_idx
            && let Some(target) = planned.get(target_idx)
        {
            if from_rel_path != my_orig_rel_path || target.rel_path != target.orig_rel_path {
                let target_rel = if target.kind == SplitFileKind::Json {
                    target.rel_path.clone()
                } else {
                    strip_ext_with_active(&target.rel_path, active_ext).to_string()
                };
                return Some(relative_posix_path(from_rel_path, &target_rel));
            } else if target.kind == SplitFileKind::Json && !raw.ends_with(".json") {
                return Some(format!("{raw}.json"));
            }
        } else if target_idx.is_none() && allow_path_map {
            if let Some(restored) =
                path_map.and_then(|m| m.restore_logical_path(&resolved, &resolved))
            {
                let is_json = raw.ends_with(".json") || restored.ends_with(".json");
                let sanitized = sanitize_logical_path_to_rel(&restored, is_json, active_ext);
                let target_rel = if !is_json && strip_known_ext(raw) == raw {
                    strip_ext_with_active(&sanitized, active_ext).to_string()
                } else {
                    sanitized
                };
                let rewritten = relative_posix_path(from_rel_path, &target_rel);
                if rewritten != raw {
                    return Some(rewritten);
                }
            } else if from_rel_path != my_orig_rel_path {
                return Some(relative_posix_path(from_rel_path, &resolved));
            }
        }
        return None;
    }

    let lookup_candidates = (policy.internal_bundle_lookup_keys)(raw)?;
    let target_idx = lookup_candidates
        .iter()
        .find_map(|k| spec_to_idx.get(k.as_str()).copied())
        .or_else(|| {
            lookup_candidates.iter().find_map(|k| {
                spec_to_idx
                    .get(strip_ext_with_active(k, active_ext))
                    .copied()
            })
        })?;
    if target_idx == my_idx {
        return None;
    }
    let target = &planned[target_idx];
    let target_rel = if target.kind == SplitFileKind::Json {
        target.rel_path.clone()
    } else {
        strip_ext_with_active(&target.rel_path, active_ext).to_string()
    };
    Some(relative_posix_path(from_rel_path, &target_rel))
}

fn resolve_posix_relative(from_file: &str, rel_spec: &str) -> Option<String> {
    let mut parts: Vec<&str> = from_file.split('/').collect();
    parts.pop(); // directory of `from_file`
    for seg in rel_spec.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            other => parts.push(other),
        }
    }
    Some(parts.join("/"))
}

pub(crate) fn relative_module_specifier(from_file: &str, to_target: &str) -> String {
    relative_posix_path(from_file, to_target)
}

fn relative_posix_path(from_file: &str, to_target: &str) -> String {
    let from_dir: Vec<&str> = {
        let mut v: Vec<&str> = from_file.split('/').collect();
        v.pop();
        v
    };
    let to_parts: Vec<&str> = to_target.split('/').collect();
    let to_dir = &to_parts[..to_parts.len().saturating_sub(1)];
    let to_leaf = to_parts.last().copied().unwrap_or("");
    let common = from_dir
        .iter()
        .zip(to_dir.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let ups = from_dir.len() - common;
    let mut out = Vec::new();
    if ups == 0 {
        out.push(".".to_string());
    } else {
        for _ in 0..ups {
            out.push("..".to_string());
        }
    }
    for &seg in &to_dir[common..] {
        out.push(seg.to_string());
    }
    if !to_leaf.is_empty() {
        out.push(to_leaf.to_string());
    }
    out.join("/")
}

#[cfg(test)]
mod tests {
    use super::*;
    use erek_ir::ValueDef;
    use erek_ir::consts::Const;
    use erek_ir::function::{Block, FunctionData, Inst, Value};
    use erek_ir::id::{BlockId, ValueId};
    use erek_ir::module::FunctionKind;
    use erek_ir::module::{Dialect, FieldData, ImportDecl, Modifiers, ModuleRequest, SourceLang};
    use erek_ir::op::{BinOp, LexEnvKind};
    use erek_ir::ty::Ty;

    fn add_cls(m: &mut Module, desc: &str) -> ClassId {
        let cid = ClassId::new(m.classes.len() as u32);
        let sym = m.sym.intern(desc);
        m.classes.push(ClassData::new(sym, sym));
        cid
    }

    fn add_fn_to_cls(m: &mut Module, cid: ClassId, name: &str, kind: FunctionKind) -> FuncId {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, sym, kind);
        fd.modifiers |= Modifiers::STATIC;
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        m.func_mut(fid).unwrap().blocks.push(bid);
        for _ in 0..3 {
            add_param(m, fid);
        }
        fid
    }

    fn add_param(m: &mut Module, fid: FuncId) -> ValueId {
        let idx = m.func(fid).unwrap().params.len() as u16;
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(idx),
            ty: Ty::Any,
        });
        m.func_mut(fid).unwrap().params.push(vid);
        vid
    }

    fn entry_of(m: &Module, fid: FuncId) -> BlockId {
        m.func(fid).unwrap().blocks[0]
    }

    fn emit_val(m: &mut Module, b: BlockId, op: Op) -> ValueId {
        let iid = erek_ir::InstId::new(m.insts.len() as u32);
        let vid = ValueId::new(m.values.len() as u32);
        m.insts.push(Inst {
            op,
            result: Some(vid),
            block: b,
            loc: None,
        });
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.block_mut(b).unwrap().insts.push(iid);
        vid
    }

    fn emit_void(m: &mut Module, b: BlockId, op: Op) {
        let iid = erek_ir::InstId::new(m.insts.len() as u32);
        m.insts.push(Inst {
            op,
            result: None,
            block: b,
            loc: None,
        });
        m.block_mut(b).unwrap().insts.push(iid);
    }

    fn set_es_module(m: &mut Module, cid: ClassId, esm: EsModule) {
        let name = m.classes[cid.index()].descriptor;
        let _ = m.add_module_record(erek_ir::ModuleRecord {
            name,
            owner_class: Some(cid),
            entry_func: None,
            kind: erek_ir::ModuleRecordKind::Esm(esm),
        });
    }

    #[derive(Debug)]
    struct MockSplitExt;

    impl DecompileExtension for MockSplitExt {
        fn default_split_ext(&self) -> Option<&'static str> {
            Some("ui")
        }

        fn suppress_split_preamble(&self) -> bool {
            true
        }

        fn retain_inline_prepared(&self) -> bool {
            true
        }
    }

    fn mock_peel_path(raw: &str) -> &str {
        raw.strip_prefix("pkg://").unwrap_or(raw)
    }

    fn mock_is_sdk(raw: &str) -> bool {
        raw.starts_with("sdk:")
    }

    fn mock_extra_keys(record_name: &str, out: &mut Vec<String>) {
        if let Some(tail) = record_name.strip_prefix("com.demo/app/") {
            out.push(format!("alias/{tail}"));
        }
    }

    fn mock_bundle_lookup(raw_spec: &str) -> Option<Vec<String>> {
        let rest = raw_spec.strip_prefix("pkg://")?;
        Some(vec![rest.to_string(), strip_known_ext(rest).to_string()])
    }

    const MOCK_POLICY: SplitPathPolicy = SplitPathPolicy {
        strip_descriptor: default_strip_descriptor,
        is_external_sdk: mock_is_sdk,
        peel_logical_path: mock_peel_path,
        extra_record_keys: mock_extra_keys,
        internal_bundle_lookup_keys: mock_bundle_lookup,
    };

    #[test]
    fn split_path_policy_standard_and_custom_hooks() {
        assert_eq!(
            normalize_record_path("Lcom/demo/util/Math;", false, "js"),
            Some("com/demo/util/Math.js".to_string())
        );
        assert_eq!(
            normalize_record_path("L_ESModuleRecord;", false, "js"),
            None
        );
        assert_eq!(
            normalize_record_path_with_policy("Lsdk:runtime.net;", false, "js", &MOCK_POLICY),
            None
        );
        assert_eq!(
            normalize_record_path_with_policy(
                "Lpkg://com.demo/app/src/Main;",
                false,
                "ui",
                &MOCK_POLICY,
            ),
            Some("com.demo/app/src/Main.ui".to_string())
        );
    }

    #[test]
    fn split_with_limits_matches_byte_for_byte_across_budgets_and_oversized_records() {
        let mut m = Module::with_dialect(Dialect::DynamicEcma);
        let _synth = add_cls(&mut m, "L_ESModuleRecord;");
        let _sdk_stub = add_cls(&mut m, "Lsdk:platform.core;");

        // Shared inline closure referenced across multiple records and functions.
        let cid_shared_owner = add_cls(&mut m, "Lcom.demo/app/src/util/Shared;");
        let s_shared = m.sym.intern("sharedAdd");
        set_es_module(
            &mut m,
            cid_shared_owner,
            EsModule {
                module_requests: vec![],
                imports: vec![],
                exports: vec![ExportDecl::Local {
                    local_name: s_shared,
                    export_name: s_shared,
                }],
            },
        );
        let f_shared_cb = add_fn_to_cls(
            &mut m,
            cid_shared_owner,
            "sharedAdd",
            FunctionKind::Function,
        );
        {
            let x = add_param(&mut m, f_shared_cb);
            let b = entry_of(&m, f_shared_cb);
            let lex = emit_val(
                &mut m,
                b,
                Op::GetLexVar {
                    env: erek_ir::EnvBase::Current,
                    level: 2,
                    slot: 1,
                    kind: LexEnvKind::Plain,
                },
            );
            let sum = emit_val(
                &mut m,
                b,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: lex,
                    rhs: x,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(sum) });
        }
        let f_shared_main = add_fn_to_cls(
            &mut m,
            cid_shared_owner,
            "func_main_0",
            FunctionKind::Function,
        );
        {
            let b = entry_of(&m, f_shared_main);
            let df = emit_val(
                &mut m,
                b,
                Op::DefineFunc {
                    body: f_shared_cb,
                    env: erek_ir::EnvBase::Current,
                    captures: vec![],
                    length: 1,
                },
            );
            let cl = emit_val(&mut m, b, Op::AllocClosure { func: df });
            emit_void(
                &mut m,
                b,
                Op::StoreModuleVar {
                    index: 0,
                    value: cl,
                },
            );
            emit_void(&mut m, b, Op::Return { value: None });
        }

        // JSON asset record.
        let cid_json = add_cls(&mut m, "Lcom.demo/app/src/config;");
        {
            let jf_name = m.sym.intern("jsonFileContent");
            let jf_val = m.sym.intern("{\"env\":\"prod\"}");
            let jf_cid = m.consts.push(Const::String(jf_val));
            m.classes[cid_json.index()].fields.push(FieldData {
                name: jf_name,
                ty: Ty::Any,
                modifiers: Modifiers::NONE,
                initial_value: Some(jf_cid),
                annotations: Vec::new(),
            });
        }

        // Record with multiple top-level functions whose combined instruction weight (> 100)
        // exceeds `max_insts = 32` (exercises `single_oversized = true` + `chunk_top_funcs`).
        let cid_heavy_record = add_cls(&mut m, "Lcom.demo/app/src/service/HeavyRecord;");
        m.classes[cid_heavy_record.index()].source_lang = SourceLang::TypeScript;
        for m_idx in 0..8 {
            let fn_name = if m_idx == 7 {
                "func_main_0".to_string()
            } else {
                format!("service_op_{m_idx}")
            };
            let fid = add_fn_to_cls(&mut m, cid_heavy_record, &fn_name, FunctionKind::Function);
            let mut acc = add_param(&mut m, fid);
            let b = entry_of(&m, fid);
            for step in 0..8 {
                let c = m.consts.push(Const::number((m_idx * 10 + step) as f64));
                let v = emit_val(&mut m, b, Op::LoadConst(c));
                acc = emit_val(
                    &mut m,
                    b,
                    Op::BinaryOp {
                        op: BinOp::Add,
                        lhs: acc,
                        rhs: v,
                    },
                );
            }
            if m_idx % 3 == 0 {
                let df = emit_val(
                    &mut m,
                    b,
                    Op::DefineFunc {
                        body: f_shared_cb,
                        env: erek_ir::EnvBase::Current,
                        captures: vec![],
                        length: 1,
                    },
                );
                let cl = emit_val(&mut m, b, Op::AllocClosure { func: df });
                acc = emit_val(
                    &mut m,
                    b,
                    Op::BinaryOp {
                        op: BinOp::Add,
                        lhs: acc,
                        rhs: cl,
                    },
                );
            }
            emit_void(&mut m, b, Op::Return { value: Some(acc) });
        }

        // Record with an oversized SINGLE top-level function (> 80 instructions) + cross-record
        // custom-scheme & JSON imports.
        let cid_giant_fn = add_cls(&mut m, "Lcom.demo/app/src/Entry;");
        let req_shared = m.sym.intern("pkg://alias/src/util/Shared");
        let req_cfg = m.sym.intern("./config");
        let s_cfg = m.sym.intern("cfg");
        let s_def = m.sym.intern("default");
        let s_out = m.sym.intern("boot");
        set_es_module(
            &mut m,
            cid_giant_fn,
            EsModule {
                module_requests: vec![
                    ModuleRequest {
                        specifier: req_shared,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: req_cfg,
                        lazy: false,
                    },
                ],
                imports: vec![
                    ImportDecl::Regular {
                        local_name: s_shared,
                        import_name: s_shared,
                        module_request: req_shared,
                    },
                    ImportDecl::Regular {
                        local_name: s_cfg,
                        import_name: s_def,
                        module_request: req_cfg,
                    },
                ],
                exports: vec![ExportDecl::Local {
                    local_name: s_out,
                    export_name: s_out,
                }],
            },
        );
        let f_entry = add_fn_to_cls(&mut m, cid_giant_fn, "func_main_0", FunctionKind::Function);
        {
            let b = entry_of(&m, f_entry);
            let mut acc = emit_val(
                &mut m,
                b,
                Op::LoadModuleVar {
                    index: 0,
                    kind: ModuleVarKind::External,
                },
            );
            let cfg_v = emit_val(
                &mut m,
                b,
                Op::LoadModuleVar {
                    index: 1,
                    kind: ModuleVarKind::External,
                },
            );
            acc = emit_val(
                &mut m,
                b,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: acc,
                    rhs: cfg_v,
                },
            );
            for k in 0..40 {
                let c = m.consts.push(Const::number(k as f64));
                let v = emit_val(&mut m, b, Op::LoadConst(c));
                acc = emit_val(
                    &mut m,
                    b,
                    Op::BinaryOp {
                        op: BinOp::Add,
                        lhs: acc,
                        rhs: v,
                    },
                );
            }
            emit_void(
                &mut m,
                b,
                Op::StoreModuleVar {
                    index: 0,
                    value: acc,
                },
            );
            emit_void(&mut m, b, Op::Return { value: None });
        }

        let budgets = [
            BatchLimits {
                max_insts: 1,
                max_funcs: 1,
            },
            BatchLimits {
                max_insts: 32,
                max_funcs: 2,
            },
            BatchLimits {
                max_insts: 48,
                max_funcs: 3,
            },
            BatchLimits::default(),
        ];

        for opts in [
            EmitOptions::default(),
            EmitOptions {
                ts: true,
                call_entry: true,
                ..EmitOptions::default()
            },
            EmitOptions {
                extension: Some(std::sync::Arc::new(MockSplitExt)),
                split_policy: Some(MOCK_POLICY),
                ..EmitOptions::default()
            },
        ] {
            let baseline = decompile_module_split(&m, &opts);
            assert_eq!(baseline.files.len(), 4);
            if opts.has_sugar_extension() {
                assert_eq!(baseline.files[3].rel_path, "com.demo/app/src/Entry.ui");
                assert!(
                    !baseline.files[3]
                        .text
                        .starts_with("// Decompiled by erek-decompile"),
                    "suppress_split_preamble must omit preamble:\n{}",
                    baseline.files[3].text
                );
                assert!(
                    baseline.files[3]
                        .text
                        .contains("import { sharedAdd } from \"./util/Shared\";"),
                    "custom policy must rewrite internal specifier:\n{}",
                    baseline.files[3].text
                );
            }
            for lim in budgets {
                let got = split_with_limits(&m, &opts, lim);
                assert_eq!(got.files, baseline.files, "files mismatch at {lim:?}");
                assert_eq!(got.stats, baseline.stats, "stats mismatch at {lim:?}");
            }
        }
    }

    #[test]
    fn module_record_entries_stay_out_of_global_split_batch() {
        let mut m = Module::with_dialect(Dialect::DynamicEcma);
        let cid_global = add_cls(&mut m, "L_GLOBAL;");
        m.classes[cid_global.index()].role = erek_ir::ClassRole::Global;
        let cid_mod = add_cls(&mut m, "Lsrc/mod.js;");
        m.classes[cid_mod.index()].role = erek_ir::ClassRole::ModuleRecord;

        let f_global = add_fn_to_cls(&mut m, cid_global, "boot", FunctionKind::Function);
        let f_mod = add_fn_to_cls(&mut m, cid_mod, "factory", FunctionKind::Function);
        let name = m.classes[cid_mod.index()].descriptor;
        let _ = m.add_module_record(erek_ir::ModuleRecord {
            name,
            owner_class: Some(cid_mod),
            entry_func: Some(f_mod),
            kind: erek_ir::ModuleRecordKind::Metro { module_id: 0 },
        });

        let bg = entry_of(&m, f_global);
        let df = emit_val(
            &mut m,
            bg,
            Op::DefineFunc {
                body: f_mod,
                env: erek_ir::EnvBase::Current,
                captures: vec![],
                length: 0,
            },
        );
        emit_void(&mut m, bg, Op::Return { value: Some(df) });
        let bm = entry_of(&m, f_mod);
        emit_void(&mut m, bm, Op::Return { value: None });

        let stop_at = collect_module_record_entries(&m);
        assert_eq!(stop_at, BTreeSet::from([f_mod]));

        let method_refs = crate::consts::ConstMethodRefCache::build(&m);
        let weights = precompute_func_inst_weights(&m);
        let mut visited = BTreeSet::new();
        let mut w = 0usize;
        assert!(try_extend_batch_funcs_split_cached(
            &m,
            &method_refs,
            &weights,
            &[f_global],
            &mut visited,
            &mut w,
            None,
            &stop_at,
        ));
        assert_eq!(
            visited,
            BTreeSet::from([f_global]),
            "global batch must not pull foreign ModuleRecord entry ASTs"
        );

        let opts = EmitOptions::default();
        let full = decompile_module_split(&m, &opts);
        let tiny = split_with_limits(
            &m,
            &opts,
            BatchLimits {
                max_insts: 1,
                max_funcs: 1,
            },
        );
        assert_eq!(full.files, tiny.files);
        assert_eq!(full.files.len(), 2);
    }

    #[test]
    fn record_path_map_exact_and_segment_fallbacks() {
        let mut map = RecordPathMap::new();
        assert!(map.is_empty());

        map.exact_paths.insert(
            "pkg://com.demo/app/r1".to_string(),
            "exact/ByRecordStem.ts".to_string(),
        );
        map.exact_paths.insert(
            "com.demo/app/a1/b2".to_string(),
            "pages/auth/Login.ts".to_string(),
        );
        map.segment_fallbacks
            .insert("a1".to_string(), "fallback_dir".to_string());
        map.segment_fallbacks
            .insert("c3".to_string(), "services".to_string());
        map.segment_fallbacks
            .insert("d4".to_string(), "http".to_string());
        map.segment_fallbacks
            .insert("same".to_string(), "same".to_string());
        assert!(!map.is_empty());

        // `norm_record` stripped stem matches before `norm_peeled` or `segment_fallbacks`.
        assert_eq!(
            map.restore_logical_path("pkg://com.demo/app/r1.ts", "com.demo/app/a1/r1.ts"),
            Some("exact/ByRecordStem.ts".to_string())
        );
        // Backslashes and leading `./` or `/` normalize cleanly; `exact_paths` beats fallbacks.
        assert_eq!(
            map.restore_logical_path("\\pkg://other/miss", ".//com.demo\\app\\a1\\b2.ets"),
            Some("pages/auth/Login.ts".to_string())
        );
        // `segment_fallbacks` replaces obfuscated stems segment-by-segment and preserves suffix.
        assert_eq!(
            map.restore_logical_path("pkg://com.demo/app/c3/d4.ts", "./src/c3/d4.ts"),
            Some("src/services/http.ts".to_string())
        );
        // Unchanged or identity-mapped segments return `None`.
        assert_eq!(
            map.restore_logical_path("src/same/keep.ts", "src/same/keep.ts"),
            None
        );
    }

    #[test]
    fn record_path_map_rewrites_bundle_relative_and_json_imports_across_renamed_dirs() {
        let mut m = Module::with_dialect(Dialect::DynamicEcma);

        // 0: `pkg://com.demo/app/c3/d4` -> restored via `segment_fallbacks` to `src/services/http.ui`
        let cid_http = add_cls(&mut m, "Lpkg://com.demo/app/c3/d4;");
        let s_fetch = m.sym.intern("fetchData");
        set_es_module(
            &mut m,
            cid_http,
            EsModule {
                module_requests: vec![],
                imports: vec![],
                exports: vec![ExportDecl::Local {
                    local_name: s_fetch,
                    export_name: s_fetch,
                }],
            },
        );
        let f_http = add_fn_to_cls(&mut m, cid_http, "fetchData", FunctionKind::Function);
        {
            let b = entry_of(&m, f_http);
            emit_void(&mut m, b, Op::Return { value: None });
        }

        // 1: `pkg://com.demo/app/e5/f6` -> restored via `exact_paths` to `src/pages/shared/Button.ui`
        let cid_btn = add_cls(&mut m, "Lpkg://com.demo/app/e5/f6;");
        let s_btn = m.sym.intern("Button");
        set_es_module(
            &mut m,
            cid_btn,
            EsModule {
                module_requests: vec![],
                imports: vec![],
                exports: vec![ExportDecl::Local {
                    local_name: s_btn,
                    export_name: s_btn,
                }],
            },
        );
        let f_btn = add_fn_to_cls(&mut m, cid_btn, "Button", FunctionKind::Function);
        {
            let b = entry_of(&m, f_btn);
            emit_void(&mut m, b, Op::Return { value: None });
        }

        // 2: JSON asset `pkg://com.demo/app/a1/g7` -> restored via `exact_paths` to `src/config/theme.json`
        let cid_json = add_cls(&mut m, "Lpkg://com.demo/app/a1/g7;");
        {
            let jf_name = m.sym.intern("jsonFileContent");
            let jf_val = m.sym.intern("{\"dark\":true}");
            let jf_cid = m.consts.push(Const::String(jf_val));
            m.classes[cid_json.index()].fields.push(FieldData {
                name: jf_name,
                ty: Ty::Any,
                modifiers: Modifiers::NONE,
                initial_value: Some(jf_cid),
                annotations: Vec::new(),
            });
        }

        // 3: `pkg://com.demo/app/a1/b2` -> restored via `exact_paths` to `src/pages/auth/Login.ui`
        //    Imports:
        //    - internal bundle `pkg://com.demo/app/c3/d4` -> `../../services/http`
        //    - parent-relative `../e5/f6` (from orig `com.demo/app/a1/b2.ui`) -> `../shared/Button`
        //    - sibling JSON `./g7` (from orig `com.demo/app/a1/b2.ui`) -> `../../config/theme.json`
        let cid_login = add_cls(&mut m, "Lpkg://com.demo/app/a1/b2;");
        let req_http = m.sym.intern("pkg://com.demo/app/c3/d4");
        let req_btn = m.sym.intern("../e5/f6");
        let req_cfg = m.sym.intern("./g7");
        let s_cfg = m.sym.intern("themeCfg");
        let s_def = m.sym.intern("default");
        set_es_module(
            &mut m,
            cid_login,
            EsModule {
                module_requests: vec![
                    ModuleRequest {
                        specifier: req_http,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: req_btn,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: req_cfg,
                        lazy: false,
                    },
                ],
                imports: vec![
                    ImportDecl::Regular {
                        local_name: s_fetch,
                        import_name: s_fetch,
                        module_request: req_http,
                    },
                    ImportDecl::Regular {
                        local_name: s_btn,
                        import_name: s_btn,
                        module_request: req_btn,
                    },
                    ImportDecl::Regular {
                        local_name: s_cfg,
                        import_name: s_def,
                        module_request: req_cfg,
                    },
                ],
                exports: vec![],
            },
        );
        let f_login = add_fn_to_cls(&mut m, cid_login, "func_main_0", FunctionKind::Function);
        {
            let b = entry_of(&m, f_login);
            emit_void(&mut m, b, Op::Return { value: None });
        }

        let mut path_map = RecordPathMap::new();
        path_map.exact_paths.insert(
            "com.demo/app/e5/f6".to_string(),
            "src/pages/shared/Button.ts".to_string(),
        );
        path_map.exact_paths.insert(
            "com.demo/app/a1/g7".to_string(),
            "src/config/theme.json".to_string(),
        );
        path_map.exact_paths.insert(
            "com.demo/app/a1/b2".to_string(),
            "src/pages/auth/Login.ts".to_string(),
        );
        path_map
            .segment_fallbacks
            .insert("com.demo".to_string(), "src".to_string());
        path_map
            .segment_fallbacks
            .insert("c3".to_string(), "services".to_string());
        path_map
            .segment_fallbacks
            .insert("d4".to_string(), "http".to_string());

        // Note: for `com.demo/app/c3/d4`, segment_fallbacks yields `src/app/services/http`.
        let opts = EmitOptions {
            extension: Some(std::sync::Arc::new(MockSplitExt)),
            split_policy: Some(MOCK_POLICY),
            record_path_map: Some(std::sync::Arc::new(path_map)),
            ..EmitOptions::default()
        };
        let out = decompile_module_split(&m, &opts);
        assert_eq!(out.files.len(), 4);

        assert_eq!(out.files[0].rel_path, "src/app/services/http.ui");
        assert_eq!(out.files[0].record_name, "pkg://com.demo/app/c3/d4");

        assert_eq!(out.files[1].rel_path, "src/pages/shared/Button.ui");
        assert_eq!(out.files[1].record_name, "pkg://com.demo/app/e5/f6");

        assert_eq!(out.files[2].rel_path, "src/config/theme.json");
        assert_eq!(out.files[2].record_name, "pkg://com.demo/app/a1/g7");
        assert_eq!(out.files[2].kind, SplitFileKind::Json);

        assert_eq!(out.files[3].rel_path, "src/pages/auth/Login.ui");
        assert_eq!(out.files[3].record_name, "pkg://com.demo/app/a1/b2");
        assert!(
            out.files[3]
                .text
                .contains("import { fetchData } from \"../../app/services/http\";"),
            "bundle specifier must rewrite to restored path:\n{}",
            out.files[3].text
        );
        assert!(
            out.files[3]
                .text
                .contains("import { Button } from \"../shared/Button\";"),
            "../ relative specifier must rewrite from orig path to restored path:\n{}",
            out.files[3].text
        );
        assert!(
            out.files[3]
                .text
                .contains("import themeCfg from \"../../config/theme.json\";"),
            "./ JSON specifier must rewrite across renamed directories with .json:\n{}",
            out.files[3].text
        );
    }

    #[test]
    fn record_path_map_collision_disambiguation_and_traversal_neutralization() {
        let mut m = Module::with_dialect(Dialect::DynamicEcma);

        // Two distinct obfuscated records colliding onto `pages/Home.ts`, plus a cycle-like
        // rename (`a1/x` -> `pages/Home`, `pages/Home` -> `pages/LegacyHome`) and traversal /
        // Windows reserved device restoration (`../../etc/passwd.ts` and `../CON/aux.ts`).
        let cid_first = add_cls(&mut m, "La1/x;");
        let f_first = add_fn_to_cls(&mut m, cid_first, "func_main_0", FunctionKind::Function);
        let b_first = entry_of(&m, f_first);
        emit_void(&mut m, b_first, Op::Return { value: None });

        let cid_second = add_cls(&mut m, "La2/y;");
        let s_dup = m.sym.intern("dupSym");
        set_es_module(
            &mut m,
            cid_second,
            EsModule {
                module_requests: vec![],
                imports: vec![],
                exports: vec![ExportDecl::Local {
                    local_name: s_dup,
                    export_name: s_dup,
                }],
            },
        );
        let f_second = add_fn_to_cls(&mut m, cid_second, "dupSym", FunctionKind::Function);
        let b_second = entry_of(&m, f_second);
        emit_void(&mut m, b_second, Op::Return { value: None });

        let cid_orig_home = add_cls(&mut m, "Lpages/Home;");
        let s_legacy = m.sym.intern("legacySym");
        set_es_module(
            &mut m,
            cid_orig_home,
            EsModule {
                module_requests: vec![],
                imports: vec![],
                exports: vec![ExportDecl::Local {
                    local_name: s_legacy,
                    export_name: s_legacy,
                }],
            },
        );
        let f_orig_home = add_fn_to_cls(&mut m, cid_orig_home, "legacySym", FunctionKind::Function);
        let b_orig_home = entry_of(&m, f_orig_home);
        emit_void(&mut m, b_orig_home, Op::Return { value: None });

        let cid_trav = add_cls(&mut m, "La3/z;");
        let req_second = m.sym.intern("../a2/y");
        let req_orig_home = m.sym.intern("../pages/Home");
        set_es_module(
            &mut m,
            cid_trav,
            EsModule {
                module_requests: vec![
                    ModuleRequest {
                        specifier: req_second,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: req_orig_home,
                        lazy: false,
                    },
                ],
                imports: vec![
                    ImportDecl::Regular {
                        local_name: s_dup,
                        import_name: s_dup,
                        module_request: req_second,
                    },
                    ImportDecl::Regular {
                        local_name: s_legacy,
                        import_name: s_legacy,
                        module_request: req_orig_home,
                    },
                ],
                exports: vec![],
            },
        );
        let f_trav = add_fn_to_cls(&mut m, cid_trav, "func_main_0", FunctionKind::Function);
        let b_trav = entry_of(&m, f_trav);
        emit_void(&mut m, b_trav, Op::Return { value: None });

        let cid_win = add_cls(&mut m, "La4/w;");
        let f_win = add_fn_to_cls(&mut m, cid_win, "func_main_0", FunctionKind::Function);
        let b_win = entry_of(&m, f_win);
        emit_void(&mut m, b_win, Op::Return { value: None });

        let mut path_map = RecordPathMap::new();
        path_map
            .exact_paths
            .insert("a1/x".to_string(), "pages/Home.ts".to_string());
        path_map
            .exact_paths
            .insert("a2/y".to_string(), "pages/Home.ts".to_string());
        path_map
            .exact_paths
            .insert("pages/Home".to_string(), "pages/LegacyHome.ts".to_string());
        path_map
            .exact_paths
            .insert("a3/z".to_string(), "../../etc/passwd.ts".to_string());
        path_map
            .exact_paths
            .insert("a4/w".to_string(), "../CON/aux.ts".to_string());

        let opts = EmitOptions {
            ts: true,
            record_path_map: Some(std::sync::Arc::new(path_map)),
            ..EmitOptions::default()
        };
        let out = decompile_module_split(&m, &opts);
        assert_eq!(out.files.len(), 5);

        assert_eq!(out.files[0].rel_path, "pages/Home.ts");
        assert_eq!(out.files[0].record_name, "a1/x");

        assert_eq!(out.files[1].rel_path, "pages/Home$1.ts");
        assert_eq!(out.files[1].record_name, "a2/y");

        assert_eq!(out.files[2].rel_path, "pages/LegacyHome.ts");
        assert_eq!(out.files[2].record_name, "pages/Home");

        assert_eq!(out.files[3].rel_path, "etc/passwd.ts");
        assert_eq!(out.files[3].record_name, "a3/z");
        assert!(
            out.files[3]
                .text
                .contains("import { dupSym } from \"../pages/Home$1\";"),
            "import to collided record must target disambiguated path:\n{}",
            out.files[3].text
        );
        assert!(
            out.files[3]
                .text
                .contains("import { legacySym } from \"../pages/LegacyHome\";"),
            "restored path `pages/Home` must not shadow original `pages/Home` record:\n{}",
            out.files[3].text
        );

        assert_eq!(out.files[4].rel_path, "CON_/aux_.ts");
        assert_eq!(out.files[4].record_name, "a4/w");

        // Also verify standalone `L_GLOBAL;` `source_file` restoration + Windows reserved stem.
        let mut single = Module::with_dialect(Dialect::DynamicEcma);
        let cg = add_cls(&mut single, "L_GLOBAL;");
        single.classes[cg.index()].role = erek_ir::ClassRole::Global;
        single.classes[cg.index()].source_file = Some(single.sym.intern("obf/s1.ts"));
        let fg = add_fn_to_cls(&mut single, cg, "func_main_0", FunctionKind::Function);
        let bg_single = entry_of(&single, fg);
        emit_void(&mut single, bg_single, Op::Return { value: None });

        let mut single_map = RecordPathMap::new();
        single_map
            .exact_paths
            .insert("obf/s1".to_string(), "../../CON.ts".to_string());
        let single_out = decompile_module_split(
            &single,
            &EmitOptions {
                ts: true,
                record_path_map: Some(std::sync::Arc::new(single_map)),
                ..EmitOptions::default()
            },
        );
        assert_eq!(single_out.files.len(), 1);
        assert_eq!(single_out.files[0].rel_path, "CON_.ts");
        assert_eq!(single_out.files[0].record_name, "_GLOBAL");
    }

    #[derive(Debug)]
    struct EtsSplitExt;

    impl DecompileExtension for EtsSplitExt {
        fn default_split_ext(&self) -> Option<&'static str> {
            Some("ets")
        }
    }

    #[test]
    fn relative_posix_path_leaf_stem_matches_parent_dir_segment() {
        assert_eq!(
            relative_posix_path("common/utils/x.ets", "common/utils"),
            "../utils"
        );
        assert_eq!(
            relative_posix_path("common/x.ets", "common/utils"),
            "./utils"
        );
        assert_eq!(
            relative_posix_path("Index.ets", "common/utils"),
            "./common/utils"
        );
        assert_eq!(
            relative_posix_path("pages/Index.ets", "cfg.json"),
            "../cfg.json"
        );

        let mut m = Module::with_dialect(Dialect::DynamicEcma);
        let cid_utils = add_cls(&mut m, "Lpkg://common/utils;");
        let s_helper = m.sym.intern("helper");
        set_es_module(
            &mut m,
            cid_utils,
            EsModule {
                module_requests: vec![],
                imports: vec![],
                exports: vec![ExportDecl::Local {
                    local_name: s_helper,
                    export_name: s_helper,
                }],
            },
        );
        let f_utils = add_fn_to_cls(&mut m, cid_utils, "helper", FunctionKind::Function);
        let b_utils = entry_of(&m, f_utils);
        emit_void(&mut m, b_utils, Op::Return { value: None });

        let cid_x = add_cls(&mut m, "Lpkg://common/utils/x;");
        let req_utils = m.sym.intern("pkg://common/utils");
        set_es_module(
            &mut m,
            cid_x,
            EsModule {
                module_requests: vec![ModuleRequest {
                    specifier: req_utils,
                    lazy: false,
                }],
                imports: vec![ImportDecl::Regular {
                    local_name: s_helper,
                    import_name: s_helper,
                    module_request: req_utils,
                }],
                exports: vec![],
            },
        );
        let f_x = add_fn_to_cls(&mut m, cid_x, "func_main_0", FunctionKind::Function);
        let b_x = entry_of(&m, f_x);
        emit_void(&mut m, b_x, Op::Return { value: None });

        let opts = EmitOptions {
            extension: Some(std::sync::Arc::new(EtsSplitExt)),
            split_policy: Some(MOCK_POLICY),
            ..EmitOptions::default()
        };
        let out = decompile_module_split(&m, &opts);
        assert_eq!(out.files.len(), 2);
        assert_eq!(out.files[0].rel_path, "common/utils.ets");
        assert_eq!(out.files[1].rel_path, "common/utils/x.ets");
        assert!(
            out.files[1]
                .text
                .contains("import { helper } from \"../utils\";"),
            "expected `../utils`, got:\n{}",
            out.files[1].text
        );
    }

    #[test]
    fn moved_record_rewrites_unbundled_relative_import_while_unmoved_keeps_verbatim() {
        let mut m = Module::with_dialect(Dialect::DynamicEcma);
        let s_def = m.sym.intern("default");

        let cid_moved = add_cls(&mut m, "La/b.ts;");
        let req_logo = m.sym.intern("./assets/logo");
        let s_logo = m.sym.intern("logo");
        set_es_module(
            &mut m,
            cid_moved,
            EsModule {
                module_requests: vec![ModuleRequest {
                    specifier: req_logo,
                    lazy: false,
                }],
                imports: vec![ImportDecl::Regular {
                    local_name: s_logo,
                    import_name: s_def,
                    module_request: req_logo,
                }],
                exports: vec![],
            },
        );
        let f_moved = add_fn_to_cls(&mut m, cid_moved, "func_main_0", FunctionKind::Function);
        let b_moved = entry_of(&m, f_moved);
        emit_void(&mut m, b_moved, Op::Return { value: None });

        let cid_unmoved = add_cls(&mut m, "Lc/d.ts;");
        let req_icon = m.sym.intern("./assets/icon");
        let s_icon = m.sym.intern("icon");
        set_es_module(
            &mut m,
            cid_unmoved,
            EsModule {
                module_requests: vec![ModuleRequest {
                    specifier: req_icon,
                    lazy: false,
                }],
                imports: vec![ImportDecl::Regular {
                    local_name: s_icon,
                    import_name: s_def,
                    module_request: req_icon,
                }],
                exports: vec![],
            },
        );
        let f_unmoved = add_fn_to_cls(&mut m, cid_unmoved, "func_main_0", FunctionKind::Function);
        let b_unmoved = entry_of(&m, f_unmoved);
        emit_void(&mut m, b_unmoved, Op::Return { value: None });

        let mut path_map = RecordPathMap::new();
        path_map
            .exact_paths
            .insert("a/b".to_string(), "src/main/ets/pages/Home.ets".to_string());
        let opts = EmitOptions {
            extension: Some(std::sync::Arc::new(EtsSplitExt)),
            record_path_map: Some(std::sync::Arc::new(path_map)),
            ..EmitOptions::default()
        };
        let out = decompile_module_split(&m, &opts);
        assert_eq!(out.files.len(), 2);
        assert_eq!(out.files[0].rel_path, "src/main/ets/pages/Home.ets");
        assert!(
            out.files[0]
                .text
                .contains("import logo from \"../../../../a/assets/logo\";"),
            "moved record must rewrite un-bundled relative import:\n{}",
            out.files[0].text
        );
        assert_eq!(out.files[1].rel_path, "c/d.ets");
        assert!(
            out.files[1]
                .text
                .contains("import icon from \"./assets/icon\";"),
            "unmoved record must preserve un-bundled relative import:\n{}",
            out.files[1].text
        );
    }

    #[test]
    fn dynamic_import_bundle_and_relative_specifiers_rewrite_in_split_mode() {
        let mut m = Module::with_dialect(Dialect::DynamicEcma);

        let cid_http = add_cls(&mut m, "Lpkg://com.demo/app/c3/d4;");
        m.classes[cid_http.index()].role = erek_ir::ClassRole::ModuleRecord;
        let f_http = add_fn_to_cls(&mut m, cid_http, "fetchData", FunctionKind::Function);
        let b_http = entry_of(&m, f_http);
        emit_void(&mut m, b_http, Op::Return { value: None });
        let http_desc = m.classes[cid_http.index()].descriptor;
        let _ = m.add_module_record(erek_ir::ModuleRecord {
            name: http_desc,
            owner_class: Some(cid_http),
            entry_func: Some(f_http),
            kind: erek_ir::ModuleRecordKind::Metro { module_id: 0 },
        });

        let cid_btn = add_cls(&mut m, "Lpkg://com.demo/app/e5/f6;");
        let f_btn = add_fn_to_cls(&mut m, cid_btn, "Button", FunctionKind::Function);
        let b_btn = entry_of(&m, f_btn);
        emit_void(&mut m, b_btn, Op::Return { value: None });

        let cid_entry = add_cls(&mut m, "Lpkg://com.demo/app/a1/b2;");
        let req_http = m.sym.intern("pkg://com.demo/app/c3/d4");
        let s_fetch = m.sym.intern("fetchData");
        set_es_module(
            &mut m,
            cid_entry,
            EsModule {
                module_requests: vec![ModuleRequest {
                    specifier: req_http,
                    lazy: false,
                }],
                imports: vec![ImportDecl::Regular {
                    local_name: s_fetch,
                    import_name: s_fetch,
                    module_request: req_http,
                }],
                exports: vec![],
            },
        );
        let f_entry = add_fn_to_cls(&mut m, cid_entry, "func_main_0", FunctionKind::Function);
        {
            let b = entry_of(&m, f_entry);
            let c_bundle = m.consts.push(Const::String(req_http));
            let v_bundle = emit_val(&mut m, b, Op::LoadConst(c_bundle));
            let p1 = emit_val(
                &mut m,
                b,
                Op::DynamicImport {
                    specifier: v_bundle,
                },
            );
            let sym_rel = m.sym.intern("../e5/f6");
            let c_rel = m.consts.push(Const::String(sym_rel));
            let v_rel = emit_val(&mut m, b, Op::LoadConst(c_rel));
            let p2 = emit_val(&mut m, b, Op::DynamicImport { specifier: v_rel });
            let p3 = emit_val(&mut m, b, Op::DynamicImport { specifier: v_rel });
            let c_num = m.consts.push(Const::Int32(0));
            let v_num = emit_val(&mut m, b, Op::LoadConst(c_num));
            let p4 = emit_val(&mut m, b, Op::DynamicImport { specifier: v_num });
            let s12 = emit_val(
                &mut m,
                b,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: p1,
                    rhs: p2,
                },
            );
            let s34 = emit_val(
                &mut m,
                b,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: p3,
                    rhs: p4,
                },
            );
            let all = emit_val(
                &mut m,
                b,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: s12,
                    rhs: s34,
                },
            );
            emit_void(&mut m, b, Op::Return { value: Some(all) });
        }

        let mut path_map = RecordPathMap::new();
        path_map.exact_paths.insert(
            "com.demo/app/c3/d4".to_string(),
            "src/services/http.ts".to_string(),
        );
        path_map.exact_paths.insert(
            "com.demo/app/e5/f6".to_string(),
            "src/pages/shared/Button.ts".to_string(),
        );
        path_map.exact_paths.insert(
            "com.demo/app/a1/b2".to_string(),
            "src/pages/auth/Login.ts".to_string(),
        );
        let opts = EmitOptions {
            extension: Some(std::sync::Arc::new(MockSplitExt)),
            split_policy: Some(MOCK_POLICY),
            record_path_map: Some(std::sync::Arc::new(path_map)),
            ..EmitOptions::default()
        };
        let out = decompile_module_split(&m, &opts);
        let entry_text = &out.files[2].text;
        assert!(
            entry_text.contains("import { fetchData } from \"../../services/http\";"),
            "{entry_text}"
        );
        assert!(
            entry_text.contains("import(\"../../services/http\")"),
            "{entry_text}"
        );
        assert!(
            entry_text.contains("import(\"../shared/Button\")"),
            "{entry_text}"
        );
        assert!(
            !entry_text.contains("../e5/f6"),
            "dead temp must be swept:\n{entry_text}"
        );
        assert!(
            entry_text.contains("import(0.0)"),
            "numeric import() must not map Metro IDs:\n{entry_text}"
        );
    }
}
