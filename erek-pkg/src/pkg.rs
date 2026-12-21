//! Unified multi-platform application archive unpacking (`PkgModule`,
//! `ContainerKind`, `pkg_modules`, `pkg_modules_with_limits`).
//!
//! Supports OpenHarmony (`.hap`, `.hsp`, `.hqf`, `.app`, including RNOH hybrid
//! packages carrying both `ets/modules.abc` and `resources/rawfile/*.js`/`.hbc`),
//! Android (`.apk`, `.aab`), iOS (`.ipa`), and generic ZIP archives.
//!
//! Discovery is strictly magic-byte driven (`ADR-26` §3): every file entry with
//! `uncompressed_size >= 8` has its leading `12` uncompressed bytes peeked via
//! [`ZipArchive::peek_entry_prefix_with_working_budget`] (`O(1)` memory, zero
//! extension or directory allowlists) before calling `read_checked_bounded`, so
//! multi-hundred-MiB media/native assets never trigger [`Error::EntryTooLarge`]
//! and disguised bytecode entries (such as `assets/logo.png` or `bundle.dat`)
//! are still extracted and CRC-verified under [`Limits`].

use std::sync::Arc;

use crate::Error;
use crate::container::{
    CONFIG_JSON, MODULE_JSON, PATCH_JSON, harmony_entry_rank, has_ascii_ext_ignore_case,
    is_nested_module_name,
};
use crate::error::{charge_working_budget, ensure_working_budget, working_budget_exceeded};
use crate::magic::{AbcDialectHint, BytecodeKind, detect_bytecode_kind, peek_abc_dialect};
use crate::manifest::{ManifestSummary, parse_manifest_summary};
use crate::zip::{
    ARC_SLICE_OVERHEAD_BYTES, Compression, EntryData, EntryMeta, Limits, ZipArchive,
    exact_utf8_lossy_len, fold_central_directory_zero_alloc,
};

/// Canonical primary React Native bundle path inside an Android `.apk`.
const ANDROID_APK_MAIN_BUNDLE: &str = "assets/index.android.bundle";

/// Canonical primary React Native bundle path inside an Android `.aab`.
const ANDROID_AAB_BASE_BUNDLE: &str = "base/assets/index.android.bundle";

/// Minimum uncompressed byte size required to hold an 8-byte `.abc` or `.hbc`
/// magic header.
const MIN_BYTECODE_MAGIC_LEN: u64 = 8;

/// Uncompressed prefix byte count inspected before full inflation (`8`-byte
/// magic + `4`-byte version/checksum).
const MAGIC_PEEK_BYTES: usize = 12;

/// Application container ecosystem classified from central-directory structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContainerKind {
    /// OpenHarmony / HarmonyOS module package (`.hap`, `.hsp`, `.hqf`):
    /// carries `module.json`, `config.json`, `patch.json`, or `ets/**` entries.
    HarmonyModule,
    /// OpenHarmony / HarmonyOS App Pack bundle (`.app`): carries `pack.info` or
    /// root-level nested `*.hap` / `*.hsp` module archives without single-app
    /// markers.
    HarmonyApp,
    /// Android application package (`.apk`): carries root
    /// `AndroidManifest.xml` or `classes*.dex`.
    AndroidApk,
    /// Android App Bundle (`.aab`): carries `BundleConfig.pb` or
    /// `<module>/manifest/AndroidManifest.xml`.
    AndroidAab,
    /// iOS application archive (`.ipa`): carries `Payload/*.app/**` entries.
    IosIpa,
    /// Any other ZIP archive containing magic-verified `.abc` or `.hbc`
    /// entries.
    GenericZip,
}

#[derive(Clone, Copy, Default)]
struct ContainerKindClassifier {
    has_harmony_module: bool,
    has_aab: bool,
    has_apk: bool,
    has_ipa: bool,
    has_pack_info: bool,
    has_root_nested_harmony: bool,
}

impl ContainerKindClassifier {
    fn observe(&mut self, name: &[u8]) {
        if name == MODULE_JSON.as_bytes()
            || name == CONFIG_JSON.as_bytes()
            || name == PATCH_JSON.as_bytes()
            || name.starts_with(b"ets/")
        {
            self.has_harmony_module = true;
        }
        if name == b"BundleConfig.pb" || is_aab_manifest_path_bytes(name) {
            self.has_aab = true;
        }
        if name == b"AndroidManifest.xml" || is_root_classes_dex_bytes(name) {
            self.has_apk = true;
        }
        if is_ipa_payload_app_path_bytes(name) {
            self.has_ipa = true;
        }
        if name == b"pack.info" {
            self.has_pack_info = true;
        }
        if is_root_nested_module_name_bytes(name) {
            self.has_root_nested_harmony = true;
        }
    }

    const fn finish(self) -> ContainerKind {
        if self.has_harmony_module {
            ContainerKind::HarmonyModule
        } else if self.has_aab {
            ContainerKind::AndroidAab
        } else if self.has_apk {
            ContainerKind::AndroidApk
        } else if self.has_ipa {
            ContainerKind::IosIpa
        } else if self.has_pack_info || self.has_root_nested_harmony {
            ContainerKind::HarmonyApp
        } else {
            ContainerKind::GenericZip
        }
    }
}

impl ContainerKind {
    /// Classify an already-open [`ZipArchive`] from its central-directory entry
    /// names without inspecting outer file extensions.
    ///
    /// Explicit single-app/module markers (`HarmonyModule`, `AndroidAab`,
    /// `AndroidApk`, `IosIpa`) take precedence over `HarmonyApp` (`pack.info`
    /// or root-level `*.hap` / `*.hsp`) so embedded or decoy `.hap` / `.hsp`
    /// files inside an `.apk`, `.aab`, `.ipa`, or `.hap` never hijack container
    /// classification.
    #[must_use]
    pub fn from_archive(archive: &ZipArchive<'_>) -> Self {
        let mut classifier = ContainerKindClassifier::default();
        for entry in archive.entries() {
            classifier.observe(entry.name.as_bytes());
        }
        classifier.finish()
    }
}

/// One magic-verified bytecode payload (`.abc` or `.hbc`) unpacked from an
/// application archive, paired with container provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PkgModule<'a> {
    /// Magic-verified bytecode format (`Abc`, `Hbc`, or `HbcDelta`).
    pub kind: BytecodeKind,
    /// Application archive ecosystem the payload was unpacked from.
    pub container_kind: ContainerKind,
    /// Uncompressed bytecode payload (`Borrowed` zero-copy slice for top-level
    /// `STORED` entries, `Owned(Arc<[u8]>)` for `DEFLATE` or nested `.app`
    /// entries).
    pub data: EntryData<'a>,
    /// Archive entry name inside the immediate container (for example
    /// `ets/modules.abc`, `resources/rawfile/bundle.harmony.js`,
    /// `assets/index.android.bundle`, or `Payload/DemoApp.app/main.jsbundle`).
    pub entry_name: String,
    /// How the payload was stored in its immediate archive (`Stored` with
    /// alignment-hint `data_offset`, or `Deflated`).
    pub compression: Compression,
    /// Raw OpenHarmony `module.json` (Stage) or `config.json` (FA) bytes when
    /// present in a Harmony module container, shared in `O(1)` across sibling
    /// payloads.
    pub module_json: Option<EntryData<'a>>,
    /// Raw OpenHarmony `patch.json` bytes when present in a `.hqf` container.
    pub patch_json: Option<EntryData<'a>>,
    /// Provenance chain of nested `.hap` / `.hsp` archives inside an `.app`
    /// bundle, from outermost to innermost (empty for flat archives).
    pub container_path: Vec<String>,
}

impl PkgModule<'_> {
    /// Peek the [`AbcDialectHint`] when this payload is [`BytecodeKind::Abc`]
    /// and carries at least 16 header bytes (`8`-byte magic, `4`-byte checksum,
    /// and `4`-byte version), returning `None` for `.hbc` payloads or
    /// truncated `< 16`-byte `.abc` prefixes.
    #[must_use]
    pub fn abc_dialect_hint(&self) -> Option<AbcDialectHint> {
        if !self.kind.is_abc() {
            return None;
        }
        peek_abc_dialect(self.data.as_slice())
    }

    /// Parse [`ManifestSummary`] from this module's `module_json` payload
    /// (`module.json` or `config.json`), returning `None` when absent or
    /// malformed.
    #[must_use]
    pub fn manifest_summary(&self) -> Option<ManifestSummary> {
        let raw = self.module_json.as_ref()?;
        parse_manifest_summary(raw.as_slice())
    }

    /// Validate the outer PKZIP central directory with **zero heap allocations**
    /// and return an initial working-memory reservation estimate (in bytes)
    /// covering the outer central-directory metadata table, uncompressed entry
    /// sizes, and `per_module_overhead` per candidate entry.
    pub fn estimate_working_bytes(bytes: &[u8], per_module_overhead: u64) -> Result<u64, Error> {
        #[derive(Default)]
        struct EstimateAcc {
            lossy_name_bytes: u64,
            cd_uncompressed_sum: u64,
            entry_count: u64,
            classifier: ContainerKindClassifier,
        }

        let (count, acc) = fold_central_directory_zero_alloc(
            bytes,
            |_| EstimateAcc::default(),
            |acc, rec| {
                if std::str::from_utf8(rec.name_bytes).is_err() {
                    acc.lossy_name_bytes = acc
                        .lossy_name_bytes
                        .saturating_add(exact_utf8_lossy_len(rec.name_bytes) as u64);
                }
                acc.classifier.observe(rec.name_bytes);
                acc.cd_uncompressed_sum = acc
                    .cd_uncompressed_sum
                    .saturating_add(rec.uncompressed_size);
                if !rec.name_bytes.is_empty() && !rec.name_bytes.ends_with(b"/") {
                    acc.entry_count = acc.entry_count.saturating_add(1);
                }
            },
        )?;

        let outer_cd_heap_bytes = (count as u64)
            .saturating_mul(std::mem::size_of::<EntryMeta<'_>>() as u64)
            .saturating_add(acc.lossy_name_bytes);
        let outer_kind = acc.classifier.finish();
        let est = if outer_kind == ContainerKind::HarmonyApp {
            outer_cd_heap_bytes
                .saturating_add(acc.cd_uncompressed_sum.saturating_mul(3))
                .saturating_add(4096)
                .saturating_add(per_module_overhead)
                .max(256)
        } else {
            outer_cd_heap_bytes
                .saturating_add(acc.cd_uncompressed_sum)
                .saturating_add(acc.entry_count.max(1).saturating_mul(per_module_overhead))
                .max(256)
        };
        Ok(est)
    }
}

impl<'a> PkgModule<'a> {
    /// Extract every magic-verified `.abc` and `.hbc` bytecode payload under
    /// payload [`Limits`] while enforcing an upper bound `max_working_bytes`
    /// on peak and retained heap allocations (central-directory entry tables,
    /// candidate lists, DEFLATE state, owned payload/manifest buffers, entry
    /// names, and cloned nested `container_path` chains) *before* allocating.
    ///
    /// Returns [`Error::WorkingMemoryLimit`] when peak or retained heap usage
    /// would exceed `max_working_bytes`, or [`Error::EntryTooLarge`] when an
    /// entry exceeds payload [`Limits`].
    pub fn extract_bounded(
        bytes: &'a [u8],
        limits: Limits,
        max_working_bytes: u64,
    ) -> Result<Vec<PkgModule<'a>>, Error> {
        let mut state = ExtractionState {
            limits,
            remaining_total: limits.max_total_bytes,
            working_bytes: 0,
            max_working_bytes,
            out: Vec::new(),
        };
        let (outer, _) = ZipArchive::open_with_working_budget(
            bytes,
            &mut state.working_bytes,
            state.max_working_bytes,
        )?;
        let outer_kind = ContainerKind::from_archive(&outer);

        match outer_kind {
            ContainerKind::HarmonyApp => {
                // 1. Extract any direct top-level magic-verified bytecode entries
                //    present alongside nested `.hap` / `.hsp` archives.
                extract_flat_pkg_modules_bounded(
                    ArchiveSource::Outer(&outer),
                    ContainerKind::HarmonyApp,
                    ContainerKind::HarmonyApp,
                    &[],
                    &mut state,
                )?;

                // 2. Unpack root-level nested `*.hap` / `*.hsp` modules directly at
                //    depth 2 (`MAX_CONTAINER_DEPTH = 2`, zero recursion), releasing
                //    each nested archive buffer and central-directory table before
                //    unpacking the next sibling.
                for meta in outer
                    .entries()
                    .filter(|e| is_root_nested_module_name(&e.name))
                {
                    let (nested_bytes, nested_owned_charge) =
                        read_checked_bounded(&outer, meta, &mut state)?;
                    let (inner_archive, inner_cd_bytes) = ZipArchive::open_with_working_budget(
                        nested_bytes.as_slice(),
                        &mut state.working_bytes,
                        state.max_working_bytes,
                    )?;
                    let nested_path = [meta.name.as_ref()];
                    extract_flat_pkg_modules_bounded(
                        ArchiveSource::Nested(&inner_archive),
                        ContainerKind::HarmonyApp,
                        ContainerKind::HarmonyModule,
                        &nested_path,
                        &mut state,
                    )?;
                    drop(inner_archive);
                    drop(nested_bytes);
                    state.working_bytes = state
                        .working_bytes
                        .saturating_sub(inner_cd_bytes)
                        .saturating_sub(nested_owned_charge);
                }
            }
            flat_kind => {
                extract_flat_pkg_modules_bounded(
                    ArchiveSource::Outer(&outer),
                    flat_kind,
                    flat_kind,
                    &[],
                    &mut state,
                )?;
            }
        }

        if state.out.is_empty() {
            return Err(Error::NoBytecodeEntry);
        }
        Ok(state.out)
    }
}

#[inline]
fn has_ascii_ext_ignore_case_bytes(name: &[u8], ext: &[u8]) -> bool {
    name.len() >= ext.len() && name[name.len() - ext.len()..].eq_ignore_ascii_case(ext)
}

/// Root-level nested module entry (`entry.hap`, `shared.hsp`) inside an `.app`
/// archive; subdirectory paths such as `assets/decoy.hsp` or `sub/feature.hsp`
/// are excluded.
fn is_root_nested_module_name(name: &str) -> bool {
    !name.contains('/') && is_nested_module_name(name)
}

fn is_root_nested_module_name_bytes(name: &[u8]) -> bool {
    !name.contains(&b'/')
        && (has_ascii_ext_ignore_case_bytes(name, b".hap")
            || has_ascii_ext_ignore_case_bytes(name, b".hsp"))
}

fn is_aab_manifest_path_bytes(name: &[u8]) -> bool {
    let Some(module_seg) = name.strip_suffix(b"/manifest/AndroidManifest.xml") else {
        return false;
    };
    !module_seg.is_empty() && !module_seg.contains(&b'/')
}

fn is_root_classes_dex_bytes(name: &[u8]) -> bool {
    let Some(mid) = name
        .strip_prefix(b"classes")
        .and_then(|s| s.strip_suffix(b".dex"))
    else {
        return false;
    };
    mid.is_empty() || mid.iter().all(u8::is_ascii_digit)
}

fn is_ipa_payload_app_path_bytes(name: &[u8]) -> bool {
    let Some(rest) = name.strip_prefix(b"Payload/") else {
        return false;
    };
    let app_seg = rest.split(|&b| b == b'/').next().unwrap_or(&[]);
    app_seg.len() > 4 && has_ascii_ext_ignore_case_bytes(app_seg, b".app")
}

fn is_ios_main_jsbundle(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("Payload/") else {
        return false;
    };
    let Some(app_seg) = rest.strip_suffix("/main.jsbundle") else {
        return false;
    };
    !app_seg.contains('/') && app_seg.len() > 4 && has_ascii_ext_ignore_case(app_seg, b".app")
}

fn is_peek_candidate(meta: &EntryMeta<'_>, layout_kind: ContainerKind) -> bool {
    let name = meta.name.as_ref();
    if meta.uncompressed_size < MIN_BYTECODE_MAGIC_LEN || name.is_empty() || name.ends_with('/') {
        return false;
    }
    if matches!(name, MODULE_JSON | CONFIG_JSON | PATCH_JSON | "pack.info") {
        return false;
    }
    // Root-level `*.hap` / `*.hsp` inside a `HarmonyApp` are unpacked as nested
    // module archives in the dedicated depth-2 pass below.
    if layout_kind == ContainerKind::HarmonyApp && is_root_nested_module_name(name) {
        return false;
    }
    true
}

fn entry_sort_rank(name: &str, layout_kind: ContainerKind) -> u8 {
    match layout_kind {
        ContainerKind::HarmonyModule | ContainerKind::HarmonyApp => harmony_entry_rank(name),
        ContainerKind::AndroidApk => u8::from(name != ANDROID_APK_MAIN_BUNDLE),
        ContainerKind::AndroidAab => u8::from(name != ANDROID_AAB_BASE_BUNDLE),
        ContainerKind::IosIpa => u8::from(!is_ios_main_jsbundle(name)),
        ContainerKind::GenericZip => 0,
    }
}

struct ExtractionState<'a> {
    limits: Limits,
    remaining_total: u64,
    working_bytes: u64,
    max_working_bytes: u64,
    out: Vec<PkgModule<'a>>,
}

/// Archive borrow source distinguishing top-level zero-copy borrows (`Outer`)
/// from nested `.hap` / `.hsp` archives whose extracted payloads must be
/// `Arc`-owned (`Nested`) so the transient nested archive buffer can drop at
/// the end of its iteration.
#[derive(Clone, Copy)]
enum ArchiveSource<'o, 'a, 'i> {
    Outer(&'o ZipArchive<'a>),
    Nested(&'i ZipArchive<'i>),
}

impl<'o, 'a, 'i> ArchiveSource<'o, 'a, 'i> {
    fn archive(&self) -> &ZipArchive<'_> {
        match *self {
            Self::Outer(a) => a,
            Self::Nested(a) => a,
        }
    }

    fn read_entry_for_output(
        &self,
        meta: &EntryMeta<'_>,
        state: &mut ExtractionState<'a>,
    ) -> Result<EntryData<'a>, Error> {
        match *self {
            Self::Outer(archive) => {
                let (data, _) = read_checked_bounded(archive, meta, state)?;
                Ok(data)
            }
            Self::Nested(archive) => {
                let (data, already_charged) = read_checked_bounded(archive, meta, state)?;
                match data {
                    EntryData::Owned(arc) => {
                        debug_assert!(already_charged > 0);
                        Ok(EntryData::Owned(arc))
                    }
                    EntryData::Borrowed(slice) => {
                        debug_assert_eq!(already_charged, 0);
                        let arc_bytes =
                            (slice.len() as u64).saturating_add(ARC_SLICE_OVERHEAD_BYTES);
                        charge_working_budget(
                            &mut state.working_bytes,
                            arc_bytes,
                            state.max_working_bytes,
                        )?;
                        Ok(EntryData::Owned(Arc::from(slice)))
                    }
                }
            }
        }
    }

    fn read_optional_for_output(
        &self,
        name: &str,
        state: &mut ExtractionState<'a>,
    ) -> Result<Option<EntryData<'a>>, Error> {
        let Some(meta) = self.archive().entry(name) else {
            return Ok(None);
        };
        Ok(Some(self.read_entry_for_output(meta, state)?))
    }
}

fn read_checked_bounded<'a>(
    archive: &ZipArchive<'a>,
    meta: &EntryMeta<'_>,
    state: &mut ExtractionState<'_>,
) -> Result<(EntryData<'a>, u64), Error> {
    let step_limits = Limits {
        max_entry_bytes: state.limits.max_entry_bytes,
        max_total_bytes: state.remaining_total,
    };
    let (data, charged) = archive.read_entry_with_working_budget(
        meta,
        step_limits,
        &mut state.working_bytes,
        state.max_working_bytes,
    )?;
    state.remaining_total = state
        .remaining_total
        .saturating_sub(data.as_slice().len() as u64);
    Ok((data, charged))
}

fn extract_flat_pkg_modules_bounded<'a>(
    source: ArchiveSource<'_, 'a, '_>,
    reported_kind: ContainerKind,
    layout_kind: ContainerKind,
    container_path: &[&str],
    state: &mut ExtractionState<'a>,
) -> Result<(), Error> {
    let archive = source.archive();
    let mut rank_counts = [0usize; 3];
    for e in archive.entries() {
        if is_peek_candidate(e, layout_kind) {
            let r = usize::from(entry_sort_rank(&e.name, layout_kind));
            rank_counts[r] += 1;
        }
    }
    let candidate_count = rank_counts[0] + rank_counts[1] + rank_counts[2];
    if candidate_count == 0 {
        return Ok(());
    }

    let ref_size = std::mem::size_of::<&EntryMeta<'_>>() as u64;
    let preflight_candidates_bytes = (candidate_count as u64).saturating_mul(ref_size);
    ensure_working_budget(
        state.working_bytes,
        preflight_candidates_bytes,
        state.max_working_bytes,
    )?;
    let mut candidates: Vec<&EntryMeta<'_>> = Vec::new();
    candidates
        .try_reserve_exact(candidate_count)
        .map_err(|_| working_budget_exceeded(state.max_working_bytes))?;
    let candidates_bytes = (candidates.capacity() as u64).saturating_mul(ref_size);
    charge_working_budget(
        &mut state.working_bytes,
        candidates_bytes,
        state.max_working_bytes,
    )?;

    // Deterministic `N20` bucket ordering without merge-sort scratch heap:
    // canonical primary bundle(s) first (`ets/modules.abc` rank 0,
    // `ets/modules_static.abc` rank 1 for Harmony), remaining entries in
    // central-directory order.
    for target_rank in 0u8..=2 {
        if rank_counts[usize::from(target_rank)] == 0 {
            continue;
        }
        for e in archive.entries() {
            if is_peek_candidate(e, layout_kind)
                && entry_sort_rank(&e.name, layout_kind) == target_rank
            {
                candidates.push(e);
            }
        }
    }

    let attach_harmony_manifests = matches!(
        layout_kind,
        ContainerKind::HarmonyModule | ContainerKind::HarmonyApp
    );
    let mut cached_manifests: Option<(Option<EntryData<'a>>, Option<EntryData<'a>>)> = None;

    for meta in candidates {
        let prefix = archive.peek_entry_prefix_with_working_budget(
            meta,
            MAGIC_PEEK_BYTES,
            state.working_bytes,
            state.max_working_bytes,
        )?;
        let Some(kind) = detect_bytecode_kind(&prefix) else {
            continue;
        };
        drop(prefix);

        let data = source.read_entry_for_output(meta, state)?;
        let compression = archive.entry_compression_with_working_budget(
            meta,
            state.working_bytes,
            state.max_working_bytes,
        )?;
        let (module_json, patch_json) = if attach_harmony_manifests {
            if let Some(pair) = &cached_manifests {
                pair.clone()
            } else {
                let m_json = match source.read_optional_for_output(MODULE_JSON, state)? {
                    Some(json) => Some(json),
                    None => source.read_optional_for_output(CONFIG_JSON, state)?,
                };
                let p_json = source.read_optional_for_output(PATCH_JSON, state)?;
                cached_manifests = Some((m_json.clone(), p_json.clone()));
                (m_json, p_json)
            }
        } else {
            (None, None)
        };

        let entry_name_bytes = meta.name.len() as u64;
        let path_vec_bytes =
            (container_path.len() as u64).saturating_mul(std::mem::size_of::<String>() as u64);
        let path_str_bytes = container_path
            .iter()
            .map(|s| s.len() as u64)
            .fold(0u64, u64::saturating_add);
        let meta_clone_bytes = entry_name_bytes
            .saturating_add(path_vec_bytes)
            .saturating_add(path_str_bytes);

        if state.out.len() == state.out.capacity() {
            let elem_size = std::mem::size_of::<PkgModule<'a>>() as u64;
            let old_cap = state.out.capacity();
            let old_cap_bytes = (old_cap as u64).saturating_mul(elem_size);
            let after_meta = ensure_working_budget(
                state.working_bytes,
                meta_clone_bytes,
                state.max_working_bytes,
            )?;
            // `state.working_bytes` already includes `old_cap_bytes`. Bound
            // `new_cap_bytes` so BOTH the transient `old_cap + new_cap`
            // `realloc` overlap (`working_bytes + new_cap_bytes`) AND the
            // post-`realloc` retained footprint (`after_meta + delta`) fit
            // within `state.max_working_bytes`.
            let max_new_cap_for_overlap = state.max_working_bytes - state.working_bytes;
            let max_new_cap_for_retained =
                (state.max_working_bytes - after_meta).saturating_add(old_cap_bytes);
            let max_new_cap = max_new_cap_for_overlap.min(max_new_cap_for_retained) / elem_size;
            if max_new_cap <= old_cap as u64 {
                return Err(working_budget_exceeded(state.max_working_bytes));
            }
            let desired_new_cap = if old_cap == 0 {
                4usize
            } else {
                old_cap.saturating_mul(2)
            };
            let target_new_cap = usize::try_from(max_new_cap)
                .map_or(desired_new_cap, |m| desired_new_cap.min(m))
                .max(old_cap + 1);
            let clamped_add = target_new_cap - old_cap;
            let preflight_new_cap_bytes = (target_new_cap as u64).saturating_mul(elem_size);
            ensure_working_budget(
                state.working_bytes,
                preflight_new_cap_bytes,
                state.max_working_bytes,
            )?;
            state
                .out
                .try_reserve_exact(clamped_add)
                .map_err(|_| working_budget_exceeded(state.max_working_bytes))?;
            let actual_delta_bytes =
                ((state.out.capacity() - old_cap) as u64).saturating_mul(elem_size);
            charge_working_budget(
                &mut state.working_bytes,
                actual_delta_bytes,
                state.max_working_bytes,
            )?;
        }
        charge_working_budget(
            &mut state.working_bytes,
            meta_clone_bytes,
            state.max_working_bytes,
        )?;

        let mut entry_name = String::new();
        if !meta.name.is_empty() {
            entry_name
                .try_reserve_exact(meta.name.len())
                .map_err(|_| working_budget_exceeded(state.max_working_bytes))?;
            entry_name.push_str(meta.name.as_ref());
        }
        let mut cloned_path = Vec::new();
        if !container_path.is_empty() {
            cloned_path
                .try_reserve_exact(container_path.len())
                .map_err(|_| working_budget_exceeded(state.max_working_bytes))?;
            for &seg in container_path {
                let mut owned_seg = String::new();
                if !seg.is_empty() {
                    owned_seg
                        .try_reserve_exact(seg.len())
                        .map_err(|_| working_budget_exceeded(state.max_working_bytes))?;
                    owned_seg.push_str(seg);
                }
                cloned_path.push(owned_seg);
            }
        }

        state.out.push(PkgModule {
            kind,
            container_kind: reported_kind,
            data,
            entry_name,
            compression,
            module_json,
            patch_json,
            container_path: cloned_path,
        });
    }

    state.working_bytes = state.working_bytes.saturating_sub(candidates_bytes);
    Ok(())
}

/// Extract every magic-verified `.abc` and `.hbc` bytecode payload from an
/// in-memory application archive (`.hap`, `.hsp`, `.hqf`, `.app`, `.apk`,
/// `.aab`, `.ipa`, or `.zip`) under [`Limits::DEFAULT`].
///
/// Entries are discovered strictly by 12-byte magic-prefix peeking
/// ([`detect_bytecode_kind`]), never by filename suffix: plain UTF-8 JavaScript
/// source bundles and non-bytecode media/native assets are skipped without full
/// inflation, and [`Error::NoBytecodeEntry`] is returned when the archive
/// yields zero magic-verified bytecode payloads.
pub fn pkg_modules(bytes: &[u8]) -> Result<Vec<PkgModule<'_>>, Error> {
    pkg_modules_with_limits(bytes, Limits::DEFAULT)
}

/// Extract every magic-verified `.abc` and `.hbc` bytecode payload from an
/// in-memory application archive under custom resource [`Limits`].
///
/// Peeks the first 12 uncompressed bytes of each candidate entry before full
/// inflation, then enforces `limits.max_entry_bytes` and cumulative
/// `limits.max_total_bytes` + IEEE 802.3 CRC-32 checks on every magic-verified
/// bytecode payload, Harmony manifest, and root-level nested `.hap` / `.hsp`
/// inside `.app` bundles (`MAX_CONTAINER_DEPTH = 2`, zero recursion, `N20`
/// deterministic ordering).
pub fn pkg_modules_with_limits(bytes: &[u8], limits: Limits) -> Result<Vec<PkgModule<'_>>, Error> {
    PkgModule::extract_bounded(bytes, limits, u64::MAX)
}
