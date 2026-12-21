//! Terminal-free magic-byte container/bytecode ingestion and safe path
//! containment (`ADR-27`, `#125`, `#148`).
//!
//! Accepts bare `.abc` / `.hbc` payloads (including `.bundle` / `.jsbundle` / `.js`
//! Hermes bundles) and multi-platform PKZIP containers (`.hap` / `.hsp` / `.app` /
//! `.hqf` / `.apk` / `.aab` / `.ipa`), enforcing deterministic case-folded collision
//! disambiguation and explicit [`ModuleSelection`] on multi-module archives.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};

/// Local file header signature of a non-empty ZIP container.
const ZIP_LOCAL_MAGIC: &[u8; 4] = b"PK\x03\x04";
/// End-of-central-directory signature at offset `0` of an empty ZIP container.
const ZIP_EMPTY_MAGIC: &[u8; 4] = b"PK\x05\x06";

/// Selection rule governing how a multi-module container resolves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ModuleSelection<'a> {
    /// Resolve only when the input yields exactly one module; otherwise fail with
    /// [`crate::ErrorKind::User`] listing all available module names.
    #[default]
    Single,
    /// Select the single module whose disambiguated `name` equals the given string.
    Named(&'a str),
    /// Return every module in deterministic archive order.
    All,
}

/// One loaded bytecode module with container provenance and optional manifest JSON.
#[derive(Clone, Debug)]
pub struct InputModule {
    /// Sanitized, case-insensitively disambiguated module name.
    pub name: String,
    /// Magic-verified bytecode format (`Abc`, `Hbc`, or `HbcDelta`).
    pub kind: erek_pkg::BytecodeKind,
    /// Raw bytecode payload (`Arc<[u8]>` for `O(1)` zero-copy sharing; named `abc`
    /// for API compatibility across `.abc` and `.hbc` payloads).
    pub abc: Arc<[u8]>,
    /// Raw `module.json` / `config.json` bytes (`Arc<[u8]>` shared in `O(1)`
    /// across sibling modules unpacked from the same container), when present.
    pub module_json: Option<Arc<[u8]>>,
    /// Human-readable provenance chain (e.g. `app.app::entry.hap::ets/modules.abc`).
    pub provenance: String,
}

impl InputModule {
    /// Borrow the raw bytecode payload (`&self.abc`).
    #[must_use]
    #[inline]
    pub fn payload(&self) -> &Arc<[u8]> {
        &self.abc
    }
}

/// Metadata for one module written to disk by [`extract_path`] or [`extract_bytes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedModule {
    /// Sanitized module name (see [`InputModule::name`]).
    pub name: String,
    /// Byte size of the extracted bytecode payload (`.abc` or `.hbc`).
    pub abc_size: usize,
    /// Output path where the bytecode payload was written.
    pub abc_path: PathBuf,
    /// Output path where the module manifest JSON was written, if present.
    pub json_path: Option<PathBuf>,
    /// Provenance chain from the outermost container.
    pub provenance: String,
}

/// Return `true` when `bytes` begins with a PKZIP magic header (`PK\x03\x04` or `PK\x05\x06`).
#[must_use]
pub fn is_container(bytes: &[u8]) -> bool {
    bytes.starts_with(ZIP_LOCAL_MAGIC) || bytes.starts_with(ZIP_EMPTY_MAGIC)
}

fn input_read_err(path: &Path, err: std::io::Error) -> ErekError {
    ErekError::new(
        ErrorStage::Input,
        ErrorCode::InputIo,
        format!("cannot read {}: {err}", path.display()),
    )
    .with_source(err)
}

/// Read `path` into a single allocation carrying a trailing 16-byte `[0u8; 16]`
/// sentinel (`logical_len = buf.len() - 16`), suitable for zero-copy inspection
/// via [`erek_abc::inspect_summary_zeropadded`].
pub fn read_padded_file(path: &Path) -> Result<Vec<u8>> {
    use std::io::Read;

    let mut file = std::fs::File::open(path).map_err(|e| input_read_err(path, e))?;
    let len = usize::try_from(file.metadata().map_err(|e| input_read_err(path, e))?.len())
        .map_err(|_| {
            ErekError::new(
                ErrorStage::Input,
                ErrorCode::ResourceLimit,
                format!(
                    "cannot read {}: file size exceeds addressable memory",
                    path.display()
                ),
            )
        })?;
    let cap = len.checked_add(16).ok_or_else(|| {
        ErekError::new(
            ErrorStage::Input,
            ErrorCode::ResourceLimit,
            format!(
                "cannot read {}: padded size exceeds addressable memory",
                path.display()
            ),
        )
    })?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(cap).map_err(|e| {
        ErekError::new(
            ErrorStage::Input,
            ErrorCode::ResourceLimit,
            format!(
                "cannot allocate {cap} bytes to read {}: {e}",
                path.display()
            ),
        )
        .with_source(e)
    })?;
    file.read_to_end(&mut buf)
        .map_err(|e| input_read_err(path, e))?;
    buf.try_reserve_exact(16).map_err(|e| {
        ErekError::new(
            ErrorStage::Input,
            ErrorCode::ResourceLimit,
            format!(
                "cannot allocate trailing sentinel to read {}: {e}",
                path.display()
            ),
        )
        .with_source(e)
    })?;
    buf.extend_from_slice(&[0u8; 16]);
    Ok(buf)
}

/// Read `path` into memory while charging every buffered byte (including
/// transient `old_cap + new_cap` moving-reallocation overlap on growing files
/// and `shrink_to_fit`) to `admission` before allocation, releasing transient
/// overlap surplus once each resize completes.
pub(crate) fn read_file_bounded_by_admission(
    path: &Path,
    admission: &crate::session::AdmissionController,
    stage: ErrorStage,
    purpose: &str,
) -> Result<(Vec<u8>, crate::session::MemoryReservation)> {
    let mut file = std::fs::File::open(path).map_err(|e| input_read_err(path, e))?;
    let meta_len = file.metadata().map_err(|e| input_read_err(path, e))?.len();
    read_stream_bounded_by_admission(&mut file, meta_len, path, admission, stage, purpose)
}

fn read_stream_bounded_by_admission(
    reader: &mut dyn std::io::Read,
    meta_len: u64,
    path: &Path,
    admission: &crate::session::AdmissionController,
    stage: ErrorStage,
    purpose: &str,
) -> Result<(Vec<u8>, crate::session::MemoryReservation)> {
    let mut guard = admission.try_reserve(meta_len.max(1), stage, purpose)?;
    let Ok(init_cap) = usize::try_from(meta_len) else {
        drop(guard);
        return Err(ErekError::new(
            ErrorStage::Input,
            ErrorCode::ResourceLimit,
            format!(
                "cannot read {}: file size {meta_len} exceeds addressable memory",
                path.display()
            ),
        ));
    };
    let mut buf = Vec::new();
    if init_cap > 0 {
        if let Err(e) = buf.try_reserve_exact(init_cap) {
            drop(guard);
            return Err(ErekError::new(
                ErrorStage::Input,
                ErrorCode::ResourceLimit,
                format!(
                    "cannot allocate {init_cap} bytes to read {}: {e}",
                    path.display()
                ),
            )
            .with_source(e));
        }
        let actual_init_cap = (buf.capacity() as u64).max(1);
        if actual_init_cap > guard.bytes() {
            guard.try_resize(actual_init_cap, stage, purpose)?;
        } else {
            guard.shrink_to(actual_init_cap);
        }
    }
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                drop(buf);
                drop(guard);
                return Err(input_read_err(path, e));
            }
        };
        let next_len = match buf.len().checked_add(n) {
            Some(len) => len,
            None => {
                drop(buf);
                drop(guard);
                return Err(ErekError::new(
                    ErrorStage::Input,
                    ErrorCode::ResourceLimit,
                    format!(
                        "cannot read {}: file size exceeds addressable memory",
                        path.display()
                    ),
                ));
            }
        };
        if next_len > buf.capacity() {
            // A moving reallocation from `old_cap` to `target_cap` can hold
            // both buffers (`old_cap + target_cap`) simultaneously before the
            // allocator frees `old_cap`. Reserve the overlap up front, then
            // shrink `guard` back to `buf.capacity()` right after resizing.
            let old_cap = buf.capacity() as u64;
            let doubled = buf
                .capacity()
                .saturating_mul(2)
                .max(next_len)
                .max(64 * 1024);
            let doubled_peak = old_cap.saturating_add(doubled as u64).max(1);
            let exact_peak = old_cap.saturating_add(next_len as u64).max(1);
            let target_cap = if guard.try_resize(doubled_peak, stage, purpose).is_ok() {
                doubled
            } else {
                guard.try_resize(exact_peak, stage, purpose)?;
                next_len
            };
            let additional = target_cap - buf.len();
            if let Err(e) = buf.try_reserve_exact(additional) {
                drop(buf);
                drop(guard);
                return Err(ErekError::new(
                    ErrorStage::Input,
                    ErrorCode::ResourceLimit,
                    format!(
                        "cannot allocate buffer while reading {}: {e}",
                        path.display()
                    ),
                )
                .with_source(e));
            }
            let actual_cap = (buf.capacity() as u64).max(1);
            if actual_cap > guard.bytes() {
                guard.try_resize(actual_cap, stage, purpose)?;
            } else {
                guard.shrink_to(actual_cap);
            }
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    if buf.capacity().saturating_sub(buf.len()) > 4096 {
        let shrink_peak = (buf.capacity() as u64)
            .saturating_add(buf.len() as u64)
            .max(1);
        if guard.try_resize(shrink_peak, stage, purpose).is_ok() {
            buf.shrink_to_fit();
        }
    }
    let final_bytes = (buf.capacity() as u64).max(1);
    if final_bytes > guard.bytes() {
        guard.try_resize(final_bytes, stage, purpose)?;
    } else {
        guard.shrink_to(final_bytes);
    }
    Ok((buf, guard))
}

/// Approximate resident heap footprint of an [`InputModule`] prior to lifting
/// (excluding shared `module_json` buffers when accounted separately).
#[inline]
pub(crate) fn approx_input_module_unshared_bytes(m: &InputModule) -> u64 {
    (std::mem::size_of::<InputModule>() as u64)
        .saturating_add(m.abc.len() as u64)
        .saturating_add(m.name.capacity() as u64)
        .saturating_add(m.provenance.capacity() as u64)
        .max(1)
}

/// Approximate deduplicated resident heap footprint of a slice of [`InputModule`]s,
/// counting each distinct `Arc<[u8]>` `module_json` buffer once across sibling modules.
pub(crate) fn approx_input_modules_bytes(modules: &[InputModule]) -> u64 {
    let mut seen_json: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut total = 0u64;
    for m in modules {
        total = total.saturating_add(approx_input_module_unshared_bytes(m));
        if let Some(mj) = &m.module_json
            && seen_json.insert((mj.as_ptr() as usize, mj.len()))
        {
            total = total.saturating_add(mj.len() as u64);
        }
    }
    total.max(1)
}

/// Read and parse an OpenHarmony `arkguard` `nameCache.json` file from `path`
/// into an [`erek_model_ohos::NameCache`], mapping unreadable paths and invalid
/// JSON/schema payloads to [`crate::ErrorKind::User`] while preserving typed
/// [`std::io::Error`] / [`erek_model_ohos::NameCacheError`] causes.
pub fn load_name_cache(path: &Path) -> Result<erek_model_ohos::NameCache> {
    let bytes = std::fs::read(path).map_err(|e| input_read_err(path, e))?;
    erek_model_ohos::NameCache::from_json_slice(&bytes).map_err(|e| {
        ErekError::new(
            ErrorStage::Config,
            ErrorCode::InvalidConfig,
            format!("{}: {e}", path.display()),
        )
        .with_source(e)
    })
}

fn has_ascii_suffix_ignore_case(s: &str, suffix: &str) -> bool {
    s.len() >= suffix.len()
        && s.as_bytes()[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
}

/// Classify a standalone (non-ZIP) input buffer by magic bytes first, falling
/// back to case-insensitive `source_name` suffixes when magic bytes do not match.
pub fn resolve_bare_bytecode_kind(
    bytes: &[u8],
    source_name: &str,
) -> Result<erek_pkg::BytecodeKind> {
    if let Some(kind) = erek_pkg::detect_bytecode_kind(bytes) {
        return Ok(kind);
    }
    if has_ascii_suffix_ignore_case(source_name, ".hbc")
        || has_ascii_suffix_ignore_case(source_name, ".hbc.bin")
    {
        return Ok(erek_pkg::BytecodeKind::Hbc);
    }
    if [".bundle", ".jsbundle", ".js", ".mjs", ".cjs"]
        .iter()
        .any(|ext| has_ascii_suffix_ignore_case(source_name, ext))
    {
        return Err(ErekError::new(
            ErrorStage::Decode,
            ErrorCode::Decode,
            format!(
                "{source_name} is not precompiled Hermes (.hbc) or Panda (.abc) bytecode (appears to be plain-text JavaScript source)"
            ),
        ));
    }
    Ok(erek_pkg::BytecodeKind::Abc)
}

/// Read `path` from disk and resolve it to [`InputModule`]s per `selection`.
pub fn load(path: &Path, selection: ModuleSelection<'_>) -> Result<Vec<InputModule>> {
    let bytes = std::fs::read(path).map_err(|e| input_read_err(path, e))?;
    let source_name = path.display().to_string();
    let modules = if is_container(&bytes) {
        let mods = container_modules_selected(
            &bytes,
            &source_name,
            selection,
            erek_pkg::Limits::default(),
            false,
            None,
        )?;
        drop(bytes);
        return Ok(mods);
    } else {
        let kind = resolve_bare_bytecode_kind(&bytes, &source_name)?;
        vec![InputModule {
            name: file_stem(&source_name),
            kind,
            abc: Arc::from(bytes),
            module_json: None,
            provenance: source_name.clone(),
        }]
    };
    select(modules, &source_name, selection)
}

/// Read `path` from disk and resolve it to **exactly one** [`InputModule`] per
/// `selection`, rejecting multi-module selections with [`ErrorCode::ModuleSelection`].
pub fn load_one(path: &Path, selection: ModuleSelection<'_>) -> Result<InputModule> {
    let source_name = path.display().to_string();
    let modules = load(path, selection)?;
    into_single_module(modules, &source_name)
}

/// In-memory twin of [`load`]. `source_name` supplies provenance and bare-bytecode naming.
pub fn load_bytes(
    bytes: &[u8],
    source_name: &str,
    selection: ModuleSelection<'_>,
) -> Result<Vec<InputModule>> {
    load_bytes_with_pkg_limits(
        bytes,
        source_name,
        selection,
        erek_pkg::Limits::default(),
        false,
    )
}

pub(crate) fn load_bytes_with_pkg_limits(
    bytes: &[u8],
    source_name: &str,
    selection: ModuleSelection<'_>,
    limits: erek_pkg::Limits,
    admission_capped: bool,
) -> Result<Vec<InputModule>> {
    if is_container(bytes) {
        return container_modules_selected(
            bytes,
            source_name,
            selection,
            limits,
            admission_capped,
            None,
        );
    }
    let kind = resolve_bare_bytecode_kind(bytes, source_name)?;
    let modules = vec![InputModule {
        name: file_stem(source_name),
        kind,
        abc: Arc::from(bytes),
        module_json: None,
        provenance: source_name.to_string(),
    }];
    select(modules, source_name, selection)
}

pub(crate) fn wrap_borrowed_bare_module(
    bytes: &[u8],
    source_name: &str,
    selection: ModuleSelection<'_>,
) -> Result<Vec<InputModule>> {
    let kind = resolve_bare_bytecode_kind(bytes, source_name)?;
    let modules = vec![InputModule {
        name: file_stem(source_name),
        kind,
        abc: Arc::from(bytes),
        module_json: None,
        provenance: source_name.to_string(),
    }];
    select(modules, source_name, selection)
}

pub(crate) fn wrap_owned_bare_module(
    bytes: Vec<u8>,
    source_name: &str,
    selection: ModuleSelection<'_>,
) -> Result<Vec<InputModule>> {
    let kind = resolve_bare_bytecode_kind(&bytes, source_name)?;
    let modules = vec![InputModule {
        name: file_stem(source_name),
        kind,
        abc: Arc::from(bytes),
        module_json: None,
        provenance: source_name.to_string(),
    }];
    select(modules, source_name, selection)
}

/// Unpack a PKZIP container while pre-reserving the uncompressed extraction
/// footprint against `admission` from the central directory *before* inflating
/// any payload bytes, eliminating concurrent TOCTOU over-allocation (`#148` W5-B3).
///
/// Uses a fast full-archive reservation when the archive's central-directory
/// uncompressed total fits within `admission`, and falls back to an
/// admission-backed doubling loop when an archive also carries large
/// non-bytecode media/native assets (which `erek_pkg::pkg_modules_with_limits`
/// skips in `O(1)` via 12-byte magic peeks before checking [`erek_pkg::Limits`]).
pub(crate) fn unpack_container_bounded_by_admission(
    bytes: &[u8],
    source_name: &str,
    selection: ModuleSelection<'_>,
    admission: &crate::session::AdmissionController,
    stage: ErrorStage,
) -> Result<(Vec<InputModule>, crate::session::MemoryReservation)> {
    let map_pkg_err = |e: erek_pkg::Error| {
        ErekError::new(
            ErrorStage::Container,
            ErrorCode::ContainerFormat,
            format!("failed to read container {source_name}: {e}"),
        )
        .with_source(e)
    };

    let def_lim = erek_pkg::Limits::default();
    let unpack_label = format!("unpack:{source_name}");
    let pending_label = format!("pending_inputs:{source_name}");

    let per_mod_overhead = (512u64).saturating_add((source_name.len() as u64).saturating_mul(2));
    let max_budget_cap = def_lim.max_total_bytes.saturating_add(per_mod_overhead);
    // Validate the outer PKZIP central directory and estimate initial working
    // memory with zero heap allocations before reserving from `admission`.
    let raw_est = erek_pkg::PkgModule::estimate_working_bytes(bytes, per_mod_overhead)
        .map_err(map_pkg_err)?;
    let fast_target = raw_est.max(256).min(max_budget_cap);
    let min_start = (4096u64).min(fast_target);

    let mut inflate_guard = match admission.try_reserve(fast_target, stage, &unpack_label) {
        Ok(guard) => guard,
        Err(_) => {
            let mid_start = min_start.max(64 * 1024).min(fast_target);
            match admission.try_reserve(mid_start, stage, &unpack_label) {
                Ok(guard) => guard,
                Err(_) => admission.try_reserve(min_start, stage, &unpack_label)?,
            }
        }
    };

    loop {
        let slack = per_mod_overhead.min(inflate_guard.bytes() / 4);
        let cap = def_lim
            .max_total_bytes
            .min(inflate_guard.bytes().saturating_sub(slack))
            .max(1);
        let limits = erek_pkg::Limits {
            max_entry_bytes: def_lim.max_entry_bytes.min(cap),
            max_total_bytes: cap,
        };
        let admission_capped = cap < def_lim.max_total_bytes;
        match container_modules_selected(
            bytes,
            source_name,
            selection,
            limits,
            admission_capped,
            Some(inflate_guard.bytes()),
        ) {
            Ok(inputs) => {
                let expanded_bytes = approx_input_modules_bytes(&inputs);
                inflate_guard.try_resize(expanded_bytes, stage, &pending_label)?;
                return Ok((inputs, inflate_guard));
            }
            Err(err) if err.is_admission_rejected() => {
                let next_guard = inflate_guard
                    .bytes()
                    .saturating_mul(2)
                    .max(inflate_guard.bytes().saturating_add(4096));
                inflate_guard.try_resize(next_guard, stage, &unpack_label)?;
            }
            Err(err) => return Err(err),
        }
    }
}

/// In-memory twin of [`load_one`], resolving `bytes` to **exactly one**
/// [`InputModule`] per `selection`.
pub fn load_one_bytes(
    bytes: &[u8],
    source_name: &str,
    selection: ModuleSelection<'_>,
) -> Result<InputModule> {
    let modules = load_bytes(bytes, source_name, selection)?;
    into_single_module(modules, source_name)
}

fn into_single_module(mut modules: Vec<InputModule>, source_name: &str) -> Result<InputModule> {
    if modules.len() == 1 {
        return modules
            .pop()
            .ok_or_else(|| ErekError::processing("no module loaded"));
    }
    if modules.is_empty() {
        return Err(ErekError::new(
            ErrorStage::Container,
            ErrorCode::ContainerFormat,
            format!("{source_name} contains no bytecode modules"),
        ));
    }
    let names: Vec<&str> = modules.iter().map(|m| m.name.as_str()).collect();
    Err(ErekError::new(
        ErrorStage::Input,
        ErrorCode::ModuleSelection,
        format!(
            "{source_name} contains {} modules; select a single module with ModuleSelection::Named; available modules: {}",
            modules.len(),
            names.join(", "),
        ),
    ))
}

/// Extract every bytecode module of a ZIP container, rejecting bare `.abc` / `.hbc` buffers.
pub fn load_container_modules(bytes: &[u8], source_name: &str) -> Result<Vec<InputModule>> {
    if !is_container(bytes) {
        return Err(ErekError::new(
            ErrorStage::Input,
            ErrorCode::InvalidArgument,
            format!(
                "{source_name} is not a container (expected .hap/.hsp/.app/.hqf/.apk/.aab/.ipa; \
                 use `erek info`/`erek decompile` for bare .abc/.hbc files)"
            ),
        ));
    }
    container_modules(bytes, source_name)
}

/// Extract every module of the container at `path` into `out_dir`.
///
/// Existing output files are never overwritten unless `force` is `true`; preflight
/// collision checks run before any byte is written.
pub fn extract_path(path: &Path, out_dir: &Path, force: bool) -> Result<Vec<ExtractedModule>> {
    let bytes = std::fs::read(path).map_err(|e| input_read_err(path, e))?;
    extract_bytes(&bytes, &path.display().to_string(), out_dir, force)
}

/// In-memory twin of [`extract_path`].
pub fn extract_bytes(
    bytes: &[u8],
    source_name: &str,
    out_dir: &Path,
    force: bool,
) -> Result<Vec<ExtractedModule>> {
    let modules = load_container_modules(bytes, source_name)?;
    plan_and_write_extract(&modules, out_dir, force)
}

fn plan_and_write_extract(
    modules: &[InputModule],
    out_dir: &Path,
    force: bool,
) -> Result<Vec<ExtractedModule>> {
    let mut planned: Vec<ExtractedModule> = Vec::with_capacity(modules.len());
    for m in modules {
        let ext = match m.kind {
            erek_pkg::BytecodeKind::Hbc | erek_pkg::BytecodeKind::HbcDelta => "hbc",
            erek_pkg::BytecodeKind::Abc => "abc",
        };
        let abc_path = out_dir.join(format!("{}.{ext}", m.name));
        let json_path = m
            .module_json
            .as_ref()
            .map(|_| out_dir.join(format!("{}.module.json", m.name)));
        planned.push(ExtractedModule {
            name: m.name.clone(),
            abc_size: m.abc.len(),
            abc_path,
            json_path,
            provenance: m.provenance.clone(),
        });
    }

    if !force {
        for p in &planned {
            for path in std::iter::once(&p.abc_path).chain(p.json_path.iter()) {
                if std::fs::symlink_metadata(path).is_ok() {
                    return Err(ErekError::new(
                        ErrorStage::Input,
                        ErrorCode::InvalidArgument,
                        format!(
                            "{} already exists (pass --force to overwrite)",
                            path.display()
                        ),
                    ));
                }
            }
        }
    }

    std::fs::create_dir_all(out_dir).map_err(|e| {
        ErekError::new(
            ErrorStage::Io,
            ErrorCode::OutputIo,
            format!("cannot create output directory {}: {e}", out_dir.display()),
        )
        .with_source(e)
    })?;
    for (m, p) in modules.iter().zip(&planned) {
        write_extracted_file(&p.abc_path, &m.abc, force)?;
        if let (Some(json), Some(json_path)) = (&m.module_json, &p.json_path) {
            write_extracted_file(json_path, json, force)?;
        }
    }
    Ok(planned)
}

fn write_extracted_file(path: &Path, bytes: &[u8], force: bool) -> Result<()> {
    use std::io::Write;

    if force {
        return std::fs::write(path, bytes).map_err(|e| {
            ErekError::new(
                ErrorStage::Io,
                ErrorCode::OutputIo,
                format!("cannot write {}: {e}", path.display()),
            )
            .with_source(e)
        });
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                ErekError::new(
                    ErrorStage::Input,
                    ErrorCode::InvalidArgument,
                    format!(
                        "{} already exists (pass --force to overwrite)",
                        path.display()
                    ),
                )
                .with_source(e)
            } else {
                ErekError::new(
                    ErrorStage::Io,
                    ErrorCode::OutputIo,
                    format!("cannot write {}: {e}", path.display()),
                )
                .with_source(e)
            }
        })?;
    file.write_all(bytes)
        .and_then(|()| file.flush())
        .map_err(|e| {
            ErekError::new(
                ErrorStage::Io,
                ErrorCode::OutputIo,
                format!("cannot write {}: {e}", path.display()),
            )
            .with_source(e)
        })
}

fn container_modules(bytes: &[u8], source_name: &str) -> Result<Vec<InputModule>> {
    container_modules_selected(
        bytes,
        source_name,
        ModuleSelection::All,
        erek_pkg::Limits::default(),
        false,
        None,
    )
}

struct StagedPkgModule<'a> {
    name: String,
    kind: erek_pkg::BytecodeKind,
    data: erek_pkg::EntryData<'a>,
    module_json: Option<erek_pkg::EntryData<'a>>,
    provenance: String,
}

struct CappedFmtWriter<'a> {
    out: &'a mut String,
    max_bytes: usize,
    truncated: bool,
}

impl std::fmt::Write for CappedFmtWriter<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        if self.truncated {
            return Ok(());
        }
        let rem = self.max_bytes.saturating_sub(self.out.len());
        if s.len() <= rem {
            self.out.push_str(s);
        } else {
            let mut end = rem;
            while end > 0 && !s.is_char_boundary(end) {
                end -= 1;
            }
            self.out.push_str(&s[..end]);
            self.truncated = true;
        }
        Ok(())
    }
}

fn push_truncated_str(out: &mut String, s: &str, max_bytes: usize) {
    if s.len() <= max_bytes {
        out.push_str(s);
    } else {
        let cap = max_bytes.saturating_sub(3);
        let mut end = cap;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        out.push_str(&s[..end]);
        out.push_str("...");
    }
}

fn approx_pkg_error_heap_bytes(err: &erek_pkg::Error) -> u64 {
    match err {
        erek_pkg::Error::EntryTooLarge { name }
        | erek_pkg::Error::UnsupportedMethod { name, .. }
        | erek_pkg::Error::Encrypted { name }
        | erek_pkg::Error::CrcMismatch { name, .. }
        | erek_pkg::Error::EntryNotFound(name)
        | erek_pkg::Error::InvalidEntryPath { name, .. } => name.capacity() as u64,
        erek_pkg::Error::Inflate { name, reason } => {
            (name.capacity() as u64).saturating_add(reason.capacity() as u64)
        }
        erek_pkg::Error::NotZip
        | erek_pkg::Error::Truncated { .. }
        | erek_pkg::Error::BadCentralDirectory(_)
        | erek_pkg::Error::MultiDisk
        | erek_pkg::Error::Zip64
        | erek_pkg::Error::NoAbcEntry
        | erek_pkg::Error::NoBytecodeEntry
        | erek_pkg::Error::WorkingMemoryLimit { .. } => 0,
    }
}

/// Peak diagnostic allocation (in bytes) when [`select_by_name`] rejects a
/// non-`All` [`ModuleSelection`]: `1,792`-byte single-buffer message +
/// `Box<ErrorData>` + 1-element `StagedPkgModule` / [`InputModule`] `Vec` +
/// alignment slack.
pub(crate) const SELECTION_DIAG_PEAK_BYTES: u64 = (1792
    + crate::error::ERROR_BOX_HEAP_BYTES
    + std::mem::size_of::<StagedPkgModule<'static>>()
    + 32) as u64;
const _: () =
    assert!(std::mem::size_of::<StagedPkgModule<'static>>() >= std::mem::size_of::<InputModule>());

fn wrap_bounded_pkg_err(
    err: erek_pkg::Error,
    source_name: &str,
    retryable_budget_err: bool,
    remaining_working_bytes: Option<u64>,
) -> ErekError {
    use std::fmt::Write as _;

    const MSG_CAP: usize = 384;
    const SOURCE_ARC_BYTES: usize =
        2 * std::mem::size_of::<usize>() + std::mem::size_of::<erek_pkg::Error>();
    const WRAPPER_OVERHEAD: u64 =
        (MSG_CAP + crate::error::ERROR_BOX_HEAP_BYTES + SOURCE_ARC_BYTES) as u64;
    const FALLBACK_MSG: &str = "memory admission rejected while unpacking container";
    const FALLBACK_MIN_BYTES: u64 =
        (crate::error::ERROR_BOX_HEAP_BYTES + FALLBACK_MSG.len()) as u64;

    if let Some(limit) = remaining_working_bytes {
        let total_needed = approx_pkg_error_heap_bytes(&err).saturating_add(WRAPPER_OVERHEAD);
        if total_needed > limit {
            // Reclassifying an over-budget wrapper as `AdmissionRejected` lets
            // `unpack_container_bounded_by_admission`'s retry loop enlarge
            // `inflate_guard` until the true `ContainerFormat` error fits (or
            // fail admission cleanly if the session budget cannot hold it).
            // When `limit < FALLBACK_MIN_BYTES`, returning `ErekError` still
            // allocates one `Box<ErrorData>` (`ERROR_BOX_HEAP_BYTES`, covered
            // by `unpack_container_bounded_by_admission`'s `>= 256 B` floor)
            // with a zero-allocation `String::new()` message.
            drop(err);
            let msg = if limit >= FALLBACK_MIN_BYTES {
                String::from(FALLBACK_MSG)
            } else {
                String::new()
            };
            return ErekError::new(ErrorStage::Session, ErrorCode::AdmissionRejected, msg);
        }
    }

    let mut msg = String::with_capacity(MSG_CAP);
    if retryable_budget_err {
        msg.push_str("memory admission rejected while unpacking container ");
    } else {
        msg.push_str("failed to read container ");
    }
    push_truncated_str(&mut msg, source_name, 128);
    msg.push_str(": ");
    let body_budget = MSG_CAP.saturating_sub(msg.len()).saturating_sub(3);
    let max_bytes = msg.len() + body_budget;
    let mut writer = CappedFmtWriter {
        out: &mut msg,
        max_bytes,
        truncated: false,
    };
    let _ = write!(writer, "{err}");
    let was_truncated = writer.truncated;
    if was_truncated {
        msg.push_str("...");
    }

    let (stage, code) = if retryable_budget_err {
        (ErrorStage::Session, ErrorCode::AdmissionRejected)
    } else {
        (ErrorStage::Container, ErrorCode::ContainerFormat)
    };
    ErekError::new(stage, code, msg).with_source(err)
}

fn container_modules_selected(
    bytes: &[u8],
    source_name: &str,
    selection: ModuleSelection<'_>,
    limits: erek_pkg::Limits,
    admission_capped: bool,
    max_working_bytes: Option<u64>,
) -> Result<Vec<InputModule>> {
    let admission_rejected = |live_used: u64, needed: u64, limit: u64| -> ErekError {
        use std::fmt::Write as _;
        const REJECT_MSG_CAP: usize = 256;
        const REJECT_MIN_REM: u64 = (REJECT_MSG_CAP + crate::error::ERROR_BOX_HEAP_BYTES) as u64;
        if limit.saturating_sub(live_used) < REJECT_MIN_REM {
            return ErekError::new(
                ErrorStage::Session,
                ErrorCode::AdmissionRejected,
                String::new(),
            );
        }
        let mut msg = String::with_capacity(REJECT_MSG_CAP);
        msg.push_str("memory admission rejected while unpacking container ");
        push_truncated_str(&mut msg, source_name, 96);
        let _ = write!(
            msg,
            ": working footprint {needed} exceeds reserved {limit} bytes"
        );
        ErekError::new(ErrorStage::Session, ErrorCode::AdmissionRejected, msg)
    };
    let ensure_working_budget = |used: u64, transient_add: u64| -> Result<()> {
        let needed = used.saturating_add(transient_add);
        if let Some(limit) = max_working_bytes
            && needed > limit
        {
            return Err(admission_rejected(used, needed, limit));
        }
        Ok(())
    };
    let charge_working_budget = |used: &mut u64, add: u64| -> Result<()> {
        ensure_working_budget(*used, add)?;
        *used = used.saturating_add(add);
        Ok(())
    };

    let working_bounded = max_working_bytes.is_some();
    let modules =
        erek_pkg::PkgModule::extract_bounded(bytes, limits, max_working_bytes.unwrap_or(u64::MAX))
            .map_err(|e| {
                let retryable_budget_err = (working_bounded
                    && matches!(e, erek_pkg::Error::WorkingMemoryLimit { .. }))
                    || (admission_capped && matches!(e, erek_pkg::Error::EntryTooLarge { .. }));
                wrap_bounded_pkg_err(e, source_name, retryable_budget_err, max_working_bytes)
            })?;

    let btree_insert_charge =
        |current_len: usize| -> u64 { if current_len == 0 { 512 } else { 128 } };

    // Seed `working_bytes` in one zero-allocation pass across all retained
    // `PkgModule` metadata and unique `EntryData::Owned` buffers (`m.data` is
    // allocated per entry, while container-level `module_json` / `patch_json`
    // `Arc<[u8]>`s are shared across contiguous siblings from the same archive).
    let mut working_bytes = (modules.capacity() as u64)
        .saturating_mul(std::mem::size_of::<erek_pkg::PkgModule<'_>>() as u64)
        .max(1);
    let mut last_data_key: Option<(usize, usize)> = None;
    let mut last_mod_json_key: Option<(usize, usize)> = None;
    let mut last_patch_json_key: Option<(usize, usize)> = None;
    for m in &modules {
        working_bytes = working_bytes
            .saturating_add(m.entry_name.capacity() as u64)
            .saturating_add(
                (m.container_path.capacity() as u64)
                    .saturating_mul(std::mem::size_of::<String>() as u64),
            )
            .saturating_add(
                m.container_path
                    .iter()
                    .map(|s| s.capacity() as u64)
                    .fold(0u64, u64::saturating_add),
            );
        if let erek_pkg::EntryData::Owned(ref arc) = m.data {
            let key = (arc.as_ptr() as usize, arc.len());
            if last_data_key != Some(key) {
                working_bytes = working_bytes.saturating_add((arc.len() as u64).saturating_add(24));
                last_data_key = Some(key);
            }
        }
        if let Some(erek_pkg::EntryData::Owned(ref arc)) = m.module_json {
            let key = (arc.as_ptr() as usize, arc.len());
            if last_mod_json_key != Some(key) {
                working_bytes = working_bytes.saturating_add((arc.len() as u64).saturating_add(24));
                last_mod_json_key = Some(key);
            }
        }
        if let Some(erek_pkg::EntryData::Owned(ref arc)) = m.patch_json {
            let key = (arc.as_ptr() as usize, arc.len());
            if last_patch_json_key != Some(key) {
                working_bytes = working_bytes.saturating_add((arc.len() as u64).saturating_add(24));
                last_patch_json_key = Some(key);
            }
        }
    }
    ensure_working_budget(working_bytes, 0)?;

    let module_count = modules.len();
    charge_working_budget(
        &mut working_bytes,
        (module_count as u64).saturating_mul(std::mem::size_of::<StagedPkgModule<'_>>() as u64),
    )?;
    let mut manifest_name_cache: std::collections::BTreeMap<(usize, usize), Option<String>> =
        std::collections::BTreeMap::new();
    let mut manifest_cache_bytes = 0u64;
    let mut staged = Vec::with_capacity(module_count);
    let mut used_keys: BTreeSet<String> = BTreeSet::new();
    let mut used_keys_bytes = 0u64;
    let mut next_collision_suffix: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    let mut collision_cursor_bytes = 0u64;

    for m in modules {
        let m_transient_meta_bytes = (m.entry_name.capacity() as u64)
            .saturating_add(
                (m.container_path.capacity() as u64)
                    .saturating_mul(std::mem::size_of::<String>() as u64),
            )
            .saturating_add(
                m.container_path
                    .iter()
                    .map(|s| s.capacity() as u64)
                    .fold(0u64, u64::saturating_add),
            );
        let kind = m.kind;
        let raw_base: &str = match m.container_kind {
            erek_pkg::ContainerKind::HarmonyModule | erek_pkg::ContainerKind::HarmonyApp => {
                let cached_name = match m.module_json.as_ref() {
                    Some(ed) => {
                        let slice = ed.as_slice();
                        let key = (slice.as_ptr() as usize, slice.len());
                        if let Some(existing) = manifest_name_cache.get(&key) {
                            existing.as_deref()
                        } else {
                            // Charge the B-tree node BEFORE parsing so `rem` reflects
                            // the exact post-node headroom and `parsed` is never live
                            // across a failing post-parse `charge_working_budget`.
                            let node_bytes = btree_insert_charge(manifest_name_cache.len());
                            charge_working_budget(&mut working_bytes, node_bytes)?;
                            manifest_cache_bytes = manifest_cache_bytes.saturating_add(node_bytes);
                            let rem = max_working_bytes
                                .map_or(u64::MAX, |lim| lim.saturating_sub(working_bytes));
                            let parsed =
                                erek_pkg::ManifestSummary::parse_module_name_bounded(slice, rem)
                                    .map_err(|e| {
                                        wrap_bounded_pkg_err(
                                            e,
                                            source_name,
                                            true,
                                            max_working_bytes.map(|_| rem),
                                        )
                                    })?
                                    .filter(|s| !s.is_empty());
                            let parsed_cap = parsed.as_ref().map_or(0u64, |s| s.capacity() as u64);
                            if let Some(limit) = max_working_bytes {
                                let needed = working_bytes.saturating_add(parsed_cap);
                                if needed > limit {
                                    drop(parsed);
                                    return Err(admission_rejected(working_bytes, needed, limit));
                                }
                            }
                            working_bytes = working_bytes.saturating_add(parsed_cap);
                            manifest_cache_bytes = manifest_cache_bytes.saturating_add(parsed_cap);
                            manifest_name_cache.insert(key, parsed);
                            manifest_name_cache.get(&key).and_then(|opt| opt.as_deref())
                        }
                    }
                    None => None,
                };
                if let Some(name) = cached_name {
                    name
                } else if let Some(entry) = m.container_path.last() {
                    file_stem_str(entry)
                } else {
                    file_stem_str(source_name)
                }
            }
            erek_pkg::ContainerKind::AndroidApk
            | erek_pkg::ContainerKind::AndroidAab
            | erek_pkg::ContainerKind::IosIpa
            | erek_pkg::ContainerKind::GenericZip => {
                let entry_stem = file_stem_str(&m.entry_name);
                if entry_stem.is_empty() {
                    file_stem_str(source_name)
                } else {
                    entry_stem
                }
            }
        };

        // Preflight peak transient candidate strings (`base`, `stem`, `first_cand`,
        // `first_lower`, `cand`, `cand_lower`, and `sanitize_module_name` scratch)
        // before allocating; only retained strings/cursor entries permanently advance `working_bytes`.
        let cand_bound = (raw_base.len() as u64)
            .saturating_add(m.entry_name.len() as u64)
            .saturating_add(32);
        ensure_working_budget(
            working_bytes,
            cand_bound.saturating_mul(8).saturating_add(256),
        )?;

        let (name, name_lower) = {
            let base = sanitize_module_name(raw_base);
            let base_lower = base.to_ascii_lowercase();
            if !used_keys.contains(&base_lower) {
                (base, base_lower)
            } else {
                drop(base_lower);
                let stem = sanitize_module_name(file_stem_str(&m.entry_name));
                let first_cand = build_collision_candidate(&base, &stem, None);
                let first_lower = first_cand.to_ascii_lowercase();
                if !used_keys.contains(&first_lower) {
                    (first_cand, first_lower)
                } else {
                    drop(first_cand);
                    let cursor = if let Some(c) = next_collision_suffix.get_mut(&first_lower) {
                        drop(first_lower);
                        c
                    } else {
                        let cursor_entry_bytes = (first_lower.capacity() as u64)
                            .saturating_add(btree_insert_charge(next_collision_suffix.len()));
                        if let Some(limit) = max_working_bytes {
                            let needed = working_bytes.saturating_add(cursor_entry_bytes);
                            if needed > limit {
                                drop(first_lower);
                                drop(stem);
                                drop(base);
                                return Err(admission_rejected(working_bytes, needed, limit));
                            }
                        }
                        working_bytes = working_bytes.saturating_add(cursor_entry_bytes);
                        collision_cursor_bytes =
                            collision_cursor_bytes.saturating_add(cursor_entry_bytes);
                        next_collision_suffix.entry(first_lower).or_insert(2)
                    };
                    loop {
                        let n = *cursor;
                        *cursor = n.saturating_add(1);
                        let cand = build_collision_candidate(&base, &stem, Some(n));
                        let cand_lower = cand.to_ascii_lowercase();
                        if !used_keys.contains(&cand_lower) {
                            break (cand, cand_lower);
                        }
                    }
                }
            }
        };
        debug_assert!(is_safe_path_segment(&name));

        let prov_len = source_name
            .len()
            .saturating_add(
                m.container_path
                    .iter()
                    .map(|h| h.len().saturating_add(2))
                    .fold(0usize, usize::saturating_add),
            )
            .saturating_add(2)
            .saturating_add(m.entry_name.len());
        let used_entry_bytes =
            (name_lower.capacity() as u64).saturating_add(btree_insert_charge(used_keys.len()));
        let retained_stage_bytes = (name.capacity() as u64)
            .saturating_add(used_entry_bytes)
            .saturating_add(prov_len as u64);
        if let Some(limit) = max_working_bytes {
            let needed = working_bytes.saturating_add(retained_stage_bytes);
            if needed > limit {
                drop(name);
                drop(name_lower);
                return Err(admission_rejected(working_bytes, needed, limit));
            }
        }
        working_bytes = working_bytes.saturating_add(retained_stage_bytes);
        used_keys_bytes = used_keys_bytes.saturating_add(used_entry_bytes);

        used_keys.insert(name_lower);
        let mut provenance = String::with_capacity(prov_len);
        provenance.push_str(source_name);
        for hop in &m.container_path {
            provenance.push_str("::");
            provenance.push_str(hop);
        }
        provenance.push_str("::");
        provenance.push_str(&m.entry_name);
        staged.push(StagedPkgModule {
            name,
            kind,
            data: m.data,
            module_json: m.module_json,
            provenance,
        });
        // `m.entry_name` and `m.container_path` drop at end of iteration.
        working_bytes = working_bytes.saturating_sub(m_transient_meta_bytes);
    }

    drop(used_keys);
    drop(next_collision_suffix);
    drop(manifest_name_cache);
    working_bytes = working_bytes.saturating_sub(
        used_keys_bytes
            .saturating_add(collision_cursor_bytes)
            .saturating_add(manifest_cache_bytes),
    );

    // Apply `ModuleSelection` BEFORE materializing `EntryData::Borrowed` slices
    // into owned `Arc<[u8]>` buffers, and deduplicate shared `module_json`
    // payloads in `O(log M)` across sibling modules (`#148` W5-B3).
    // `select_by_name` formats failure diagnostics into one exact-capacity
    // `<= 1,792`-byte buffer (`source_name <= 128 B`, `want <= 64 B` (`61 B` +
    // `"..."` when truncated) prior to `{:?}` Debug-escaping which can expand
    // control characters up to 6x (`<= 386 B`), and `<= 16` module names
    // `<= 64 B` each -> `<= 1,644 B` worst-case).
    if !matches!(selection, ModuleSelection::All) {
        ensure_working_budget(working_bytes, SELECTION_DIAG_PEAK_BYTES)?;
    }
    let selected = select_by_name(staged, source_name, selection, |m| m.name.as_str())?;
    let mut borrowed_manifests: std::collections::BTreeMap<(usize, usize), Arc<[u8]>> =
        std::collections::BTreeMap::new();
    charge_working_budget(
        &mut working_bytes,
        (selected.len() as u64).saturating_mul(std::mem::size_of::<InputModule>() as u64),
    )?;
    let mut out = Vec::with_capacity(selected.len());
    for m in selected {
        let module_json = match m.module_json {
            Some(erek_pkg::EntryData::Owned(arc)) => Some(arc),
            Some(erek_pkg::EntryData::Borrowed(slice)) => {
                let key = (slice.as_ptr() as usize, slice.len());
                if let Some(existing) = borrowed_manifests.get(&key) {
                    Some(Arc::clone(existing))
                } else {
                    let node_bytes = btree_insert_charge(borrowed_manifests.len());
                    charge_working_budget(
                        &mut working_bytes,
                        (slice.len() as u64)
                            .saturating_add(24)
                            .saturating_add(node_bytes),
                    )?;
                    let arc: Arc<[u8]> = Arc::from(slice);
                    borrowed_manifests.insert(key, Arc::clone(&arc));
                    Some(arc)
                }
            }
            None => None,
        };
        let abc = match m.data {
            erek_pkg::EntryData::Owned(arc) => arc,
            erek_pkg::EntryData::Borrowed(slice) => {
                charge_working_budget(&mut working_bytes, (slice.len() as u64).saturating_add(32))?;
                Arc::from(slice)
            }
        };
        out.push(InputModule {
            name: m.name,
            kind: m.kind,
            abc,
            module_json,
            provenance: m.provenance,
        });
    }
    Ok(out)
}

fn file_stem_str(path: &str) -> &str {
    let base = path.rsplit(['/', '\\']).next().unwrap_or(path);
    match base.rsplit_once('.') {
        Some((stem, _ext)) if !stem.is_empty() => stem,
        _ => base,
    }
}

/// Extract the file stem of the final path component (`dir/entry.hap` -> `entry`).
#[must_use]
pub fn file_stem(path: &str) -> String {
    file_stem_str(path).to_string()
}

fn is_windows_reserved_device(stem: &str) -> bool {
    let b = stem.as_bytes();
    match b.len() {
        3 => {
            b.eq_ignore_ascii_case(b"CON")
                || b.eq_ignore_ascii_case(b"PRN")
                || b.eq_ignore_ascii_case(b"AUX")
                || b.eq_ignore_ascii_case(b"NUL")
        }
        4 => {
            (b[..3].eq_ignore_ascii_case(b"COM") || b[..3].eq_ignore_ascii_case(b"LPT"))
                && b[3].is_ascii_digit()
        }
        6 => b.eq_ignore_ascii_case(b"CONIN$"),
        7 => b.eq_ignore_ascii_case(b"CONOUT$"),
        _ => false,
    }
}

/// Portable single path-segment validator rejecting empty/dot/traversal segments,
/// path separators, ASCII/Unicode controls, Windows-forbidden characters, trailing
/// dots/spaces, and Windows reserved device names (`CON`, `NUL`, `COM0..9`, `LPT0..9`).
#[must_use]
pub fn is_safe_path_segment(seg: &str) -> bool {
    if seg.is_empty() || seg == "." || seg == ".." || seg.ends_with('.') || seg.ends_with(' ') {
        return false;
    }
    if seg.chars().any(|c| {
        c <= '\x1f'
            || c == '\x7f'
            || c.is_control()
            || matches!(c, '/' | '\\' | '<' | '>' | ':' | '"' | '|' | '?' | '*')
    }) {
        return false;
    }
    let stem = seg.split('.').next().unwrap_or(seg);
    !is_windows_reserved_device(stem)
}

/// Deterministically sanitize an arbitrary container-supplied module name into
/// a valid single path segment satisfying [`is_safe_path_segment`].
#[must_use]
pub fn sanitize_module_name(raw: &str) -> String {
    if is_safe_path_segment(raw) {
        return raw.to_string();
    }
    let mut cleaned = String::with_capacity(raw.len().max(7));
    for c in raw.chars() {
        if c <= '\x1f'
            || c == '\x7f'
            || c.is_control()
            || matches!(c, '/' | '\\' | '<' | '>' | ':' | '"' | '|' | '?' | '*')
        {
            cleaned.push('_');
        } else {
            cleaned.push(c);
        }
    }
    let trimmed = cleaned.trim_end_matches(['.', ' ']);
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return "_module".to_string();
    }
    let stem = trimmed.split('.').next().unwrap_or(trimmed);
    if is_windows_reserved_device(stem) {
        format!("_{trimmed}")
    } else {
        trimmed.to_string()
    }
}

/// Join a POSIX-style relative split-module path (`a/b/c.js`) onto `root`,
/// validating every segment with [`is_safe_path_segment`] across all host OSes.
pub fn safe_join(root: &Path, rel: &str) -> Result<PathBuf> {
    if rel.is_empty() {
        return Err(ErekError::new(
            ErrorStage::Io,
            ErrorCode::OutputIo,
            format!("refusing unsafe split output path {rel:?}"),
        ));
    }
    let mut out = root.to_path_buf();
    for seg in rel.split('/') {
        if !is_safe_path_segment(seg) {
            return Err(ErekError::new(
                ErrorStage::Io,
                ErrorCode::OutputIo,
                format!("refusing unsafe split output path {rel:?}"),
            ));
        }
        out.push(seg);
    }
    Ok(out)
}

fn build_collision_candidate(base: &str, stem: &str, suffix: Option<usize>) -> String {
    use std::fmt::Write as _;

    let mut raw = String::with_capacity(base.len().saturating_add(stem.len()).saturating_add(24));
    raw.push_str(base);
    raw.push_str("__");
    raw.push_str(stem);
    if let Some(n) = suffix {
        let _ = write!(raw, "{n}");
    }
    if is_safe_path_segment(&raw) {
        raw
    } else {
        sanitize_module_name(&raw)
    }
}

fn select(
    modules: Vec<InputModule>,
    source_name: &str,
    selection: ModuleSelection<'_>,
) -> Result<Vec<InputModule>> {
    select_by_name(modules, source_name, selection, |m| m.name.as_str())
}

fn select_by_name<T>(
    mut modules: Vec<T>,
    source_name: &str,
    selection: ModuleSelection<'_>,
    name_of: impl Fn(&T) -> &str,
) -> Result<Vec<T>> {
    use std::fmt::Write as _;

    const MAX_LISTED_MODULES: usize = 16;
    const MAX_LISTED_NAME_BYTES: usize = 64;
    const DIAG_CAP: usize = 1792;

    let append_listing = |out: &mut String, mods: &[T]| {
        out.push_str("; available modules: ");
        for (idx, item) in mods.iter().take(MAX_LISTED_MODULES).enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            push_truncated_str(out, name_of(item), MAX_LISTED_NAME_BYTES);
        }
        if mods.len() > MAX_LISTED_MODULES {
            let _ = write!(out, ", ... (+{} more)", mods.len() - MAX_LISTED_MODULES);
        }
    };
    match selection {
        ModuleSelection::All => Ok(modules),
        ModuleSelection::Named(want) => match modules.iter().position(|m| name_of(m) == want) {
            Some(i) => Ok(vec![modules.swap_remove(i)]),
            None => {
                let mut msg = String::with_capacity(DIAG_CAP);
                push_truncated_str(&mut msg, source_name, 128);
                msg.push_str(" has no module named ");
                if want.len() <= MAX_LISTED_NAME_BYTES {
                    let _ = write!(msg, "{want:?}");
                } else {
                    let mut end = MAX_LISTED_NAME_BYTES - 3;
                    while end > 0 && !want.is_char_boundary(end) {
                        end -= 1;
                    }
                    let _ = write!(msg, "{:?}...", &want[..end]);
                }
                append_listing(&mut msg, &modules);
                drop(modules);
                Err(ErekError::new(
                    ErrorStage::Input,
                    ErrorCode::ModuleSelection,
                    msg,
                ))
            }
        },
        ModuleSelection::Single => {
            if modules.len() == 1 {
                return Ok(modules);
            }
            let mut msg = String::with_capacity(DIAG_CAP);
            push_truncated_str(&mut msg, source_name, 128);
            let _ = write!(
                msg,
                " contains {} modules; pass --module <name> or --all",
                modules.len()
            );
            append_listing(&mut msg, &modules);
            drop(modules);
            Err(ErekError::new(
                ErrorStage::Input,
                ErrorCode::ModuleSelection,
                msg,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    fn safe_module_name(name: &str) -> Option<String> {
        is_safe_path_segment(name).then(|| name.to_string())
    }

    #[test]
    fn container_sniff_magic() {
        assert!(is_container(b"PK\x03\x04rest"));
        assert!(is_container(b"PK\x05\x06\x00\x00"));
        assert!(!is_container(b"PK\x03"));
        assert!(!is_container(b"PK\x05"));
        assert!(!is_container(b"PLEX"));
        assert!(!is_container(b""));
    }

    #[test]
    fn bare_abc_is_single_module_and_load_one_bytes_resolves() {
        let m = load_one_bytes(b"\x00\x01", "foo/modules.abc", ModuleSelection::Single).unwrap();
        assert_eq!(m.kind, erek_pkg::BytecodeKind::Abc);
        assert_eq!(m.name, "modules");
        assert_eq!(m.abc.as_ref(), b"\x00\x01");
        assert_eq!(m.provenance, "foo/modules.abc");
    }

    #[test]
    fn resolve_bare_bytecode_kind_handles_corrupt_hbc_and_plaintext_js_suffixes() {
        let hbc_magic = erek_pkg::HBC_MAGIC_U64.to_le_bytes();
        for name in ["index.android.bundle", "app.js", "main.jsbundle", "odd.abc"] {
            assert_eq!(
                resolve_bare_bytecode_kind(&hbc_magic, name).unwrap(),
                erek_pkg::BytecodeKind::Hbc
            );
        }
        assert_eq!(
            resolve_bare_bytecode_kind(b"PANDA\x00\x00\x00", "weird.js").unwrap(),
            erek_pkg::BytecodeKind::Abc
        );

        for name in [
            "corrupt.hbc",
            "TRUNC.HBC",
            "bundle.hbc.bin",
            "BUNDLE.HBC.BIN",
            "🎉.hbc",
            "模块.hbc.bin",
        ] {
            assert_eq!(
                resolve_bare_bytecode_kind(b"bad", name).unwrap(),
                erek_pkg::BytecodeKind::Hbc,
                "name={name}"
            );
            let m = load_one_bytes(b"bad", name, ModuleSelection::Single).unwrap();
            assert_eq!(m.kind, erek_pkg::BytecodeKind::Hbc, "name={name}");
        }

        let js_src = b"var __BUNDLE_START_TIME__ = Date.now(); console.log('plain');\n";
        for name in [
            "index.android.bundle",
            "INDEX.IOS.BUNDLE",
            "main.jsbundle",
            "MAIN.JSBUNDLE",
            "app.js",
            "APP.JS",
            "esm.mjs",
            "ESM.MJS",
            "common.cjs",
            "COMMON.CJS",
            "🎉a.js",
        ] {
            let err = load_one_bytes(js_src, name, ModuleSelection::Single).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Processing, "name={name}: {err}");
            assert_eq!(err.code(), ErrorCode::Decode, "name={name}: {err}");
            assert!(
                err.to_string().contains(
                    "is not precompiled Hermes (.hbc) or Panda (.abc) bytecode (appears to be plain-text JavaScript source)"
                ),
                "name={name}: {err}"
            );
        }

        for name in ["bad.abc", "🎉a", "unknown.bin"] {
            assert_eq!(
                resolve_bare_bytecode_kind(b"bad", name).unwrap(),
                erek_pkg::BytecodeKind::Abc,
                "name={name}"
            );
        }
    }

    #[test]
    fn file_stem_and_manifest_name_and_safe_segment_validation() {
        assert_eq!(file_stem("entry.hap"), "entry");
        assert_eq!(file_stem("a/b/phone.hsp"), "phone");
        assert_eq!(file_stem("noext"), "noext");
        assert_eq!(file_stem(".abc"), ".abc");

        let stage = br#"{"app":{},"module":{"name":"entry"}}"#;
        assert_eq!(
            erek_pkg::ManifestSummary::parse_module_name_bounded(stage, u64::MAX)
                .unwrap()
                .as_deref(),
            Some("entry")
        );
        assert_eq!(
            erek_pkg::ManifestSummary::parse_module_name_bounded(b"{}", u64::MAX).unwrap(),
            None
        );
        assert_eq!(
            erek_pkg::ManifestSummary::parse_module_name_bounded(b"not json", u64::MAX).unwrap(),
            None
        );

        for bad in [
            "../evil",
            "../../tmp/x",
            "/abs/path",
            "a\\b",
            "C:\\x",
            ".",
            "..",
            "",
            "with\nnewline",
            "del\x7fchar",
            "nul\x00byte",
            "a<b",
            "a>b",
            "a:b",
            "a\"b",
            "a|b",
            "a?b",
            "a*b",
            "trailing.",
            "trailing ",
            "CON",
            "con.txt",
            "PRN",
            "AUX",
            "NUL",
            "COM0",
            "com1.txt",
            "LPT9",
            "CONIN$",
            "CONOUT$",
        ] {
            assert_eq!(safe_module_name(bad), None, "must reject {bad:?}");
        }
        assert_eq!(safe_module_name("entry").as_deref(), Some("entry"));
        assert_eq!(safe_module_name("com10").as_deref(), Some("com10"));
        assert_eq!(safe_module_name("模块").as_deref(), Some("模块"));
    }

    #[test]
    fn wrap_bounded_pkg_err_enforces_exact_structural_wrapper_boundary() {
        let exact_wrapper_overhead = (384
            + crate::error::ERROR_BOX_HEAP_BYTES
            + 2 * std::mem::size_of::<usize>()
            + std::mem::size_of::<erek_pkg::Error>()) as u64;

        let make_err = || {
            let mut name = String::new();
            name.reserve_exact(1024);
            name.push_str(&"x".repeat(1024));
            assert_eq!(name.capacity(), 1024);
            erek_pkg::Error::Encrypted { name }
        };
        let exact_needed = 1024u64 + exact_wrapper_overhead;

        // 1 byte below exact combined footprint (`name` + `ArcInner<Error>` +
        // `Box<ErrorData>` + `384 B` message buffer) drops `err` and returns
        // retryable `AdmissionRejected` without retaining `#[source]`.
        let below = wrap_bounded_pkg_err(make_err(), "t.hap", false, Some(exact_needed - 1));
        assert_eq!(below.code(), ErrorCode::AdmissionRejected);
        assert!(std::error::Error::source(&below).is_none());

        // Exact boundary fits and returns `ContainerFormat` with `#[source]` intact.
        let at_exact = wrap_bounded_pkg_err(make_err(), "t.hap", false, Some(exact_needed));
        assert_eq!(at_exact.code(), ErrorCode::ContainerFormat);
        assert!(std::error::Error::source(&at_exact).is_some());
        assert!(at_exact.message().len() <= 384);

        // Zero remaining budget during manifest failure (`rem == 0`) drops `err`
        // and avoids allocating even the fallback message string.
        let zero_rem = wrap_bounded_pkg_err(
            erek_pkg::Error::WorkingMemoryLimit { limit: 128 },
            "t.hap",
            true,
            Some(0),
        );
        assert_eq!(zero_rem.code(), ErrorCode::AdmissionRejected);
        assert!(zero_rem.message().is_empty());
        assert!(std::error::Error::source(&zero_rem).is_none());

        // Manifest-cache boundary: compute the exact pre-manifest `working_bytes`
        // (`probe_mods.capacity() * size_of::<PkgModule>() + entry_name.capacity() +
        // 1 * size_of::<StagedPkgModule>() + 512 B` initial B-tree node) for a
        // 1-module STORED `.hap` with a `1,024 B` manifest `"name"`, and verify:
        //  (a) `rem == 824 B` (`>= WRAPPER_OVERHEAD`, `< 1,024 B` manifest name)
        //      reaches `ManifestSummary::parse_module_name_bounded(slice, 824)`
        //      and preserves `WorkingMemoryLimit { limit: 824 }` in `#[source]`;
        //  (b) `rem == 400 B` (`< WRAPPER_OVERHEAD`, `< 1,024 B` manifest name)
        //      also rejects inside `parse_module_name_bounded(slice, 400)` and
        //      drops `#[source]` in `wrap_bounded_pkg_err` without overshooting.
        let mut zip = erek_pkg::StoredZipBuilder::new();
        let manifest = format!(
            r#"{{"module":{{"name":"{}","type":"entry"}}}}"#,
            "m".repeat(1024)
        );
        zip.add_file("module.json", manifest.as_bytes()).unwrap();
        zip.add_file(
            "ets/modules.abc",
            b"PANDA\x00\x00\x00\x00\x00\x00\x00\x0c\x00\x06\x00",
        )
        .unwrap();
        let hap = zip.finish().unwrap();
        let probe_mods =
            erek_pkg::PkgModule::extract_bounded(&hap, erek_pkg::Limits::default(), u64::MAX)
                .unwrap();
        assert_eq!(probe_mods.len(), 1);
        let pre_parse_working = (probe_mods.capacity()
            * std::mem::size_of::<erek_pkg::PkgModule<'_>>()
            + probe_mods[0].entry_name.capacity()
            + std::mem::size_of::<StagedPkgModule<'_>>()
            + 512) as u64;
        drop(probe_mods);

        let err_with_src = container_modules_selected(
            &hap,
            "tight_manifest.hap",
            ModuleSelection::All,
            erek_pkg::Limits::default(),
            true,
            Some(pre_parse_working + 824),
        )
        .expect_err("rem=824 must reject 1024 B manifest name inside parse_module_name_bounded");
        assert_eq!(err_with_src.code(), ErrorCode::AdmissionRejected);
        let src = std::error::Error::source(&err_with_src)
            .expect("rem=824 >= WRAPPER_OVERHEAD must retain #[source]")
            .downcast_ref::<erek_pkg::Error>()
            .expect("source must be erek_pkg::Error");
        assert_eq!(*src, erek_pkg::Error::WorkingMemoryLimit { limit: 824 });

        let err_dropped_src = container_modules_selected(
            &hap,
            "tight_manifest.hap",
            ModuleSelection::All,
            erek_pkg::Limits::default(),
            true,
            Some(pre_parse_working + 400),
        )
        .expect_err("rem=400 < WRAPPER_OVERHEAD must drop #[source] cleanly");
        assert_eq!(err_dropped_src.code(), ErrorCode::AdmissionRejected);
        assert!(std::error::Error::source(&err_dropped_src).is_none());
    }

    #[test]
    fn read_stream_bounded_by_admission_preflights_realloc_and_shrink_overlap() {
        let payload_128k = vec![0xABu8; 128 * 1024];
        let dummy_path = Path::new("growing_input.abc");

        // 1. Growing stream (`meta_len = 64 KiB`, actual stream `128 KiB`):
        //    moving reallocation from `64 KiB -> 128 KiB` peaks at `192 KiB`.
        //    A `160 KiB` budget (`>= 128 KiB`, `< 192 KiB` overlap) must reject
        //    before reallocating, leaving `0` reserved bytes.
        let tight_adm = crate::session::AdmissionController::new(160 * 1024);
        let mut cursor = std::io::Cursor::new(&payload_128k);
        let err = read_stream_bounded_by_admission(
            &mut cursor,
            64 * 1024,
            dummy_path,
            &tight_adm,
            ErrorStage::Session,
            "test_grow",
        )
        .expect_err("160 KiB budget must reject 64 KiB + 128 KiB = 192 KiB realloc overlap");
        assert_eq!(err.code(), ErrorCode::AdmissionRejected);
        assert_eq!(tight_adm.snapshot().reserved_bytes, 0);

        //    A `192 KiB` budget covers the `64 KiB + 128 KiB` overlap and then
        //    releases the `64 KiB` surplus so only `128 KiB` remains reserved.
        let fit_adm = crate::session::AdmissionController::new(192 * 1024);
        let mut cursor = std::io::Cursor::new(&payload_128k);
        let (read_buf, guard) = read_stream_bounded_by_admission(
            &mut cursor,
            64 * 1024,
            dummy_path,
            &fit_adm,
            ErrorStage::Session,
            "test_grow",
        )
        .expect("192 KiB budget covers 64 KiB -> 128 KiB realloc overlap");
        assert_eq!(read_buf.len(), 128 * 1024);
        assert_eq!(guard.bytes(), 128 * 1024);
        assert_eq!(fit_adm.snapshot().reserved_bytes, 128 * 1024);
        assert_eq!(fit_adm.snapshot().peak_reserved_bytes, 192 * 1024);
        drop((read_buf, guard));
        assert_eq!(fit_adm.snapshot().reserved_bytes, 0);

        // 2. `shrink_to_fit()` overlap (`meta_len = 0`, actual stream `70 KiB` ->
        //    grows `0 -> 64 KiB -> 128 KiB`, peak `192 KiB`, trailing slack `58 KiB`):
        //    - Under `192 KiB` (`< 128 KiB + 70 KiB = 198 KiB` shrink overlap),
        //      `shrink_to_fit()` is skipped cleanly rather than overshooting.
        let payload_70k = vec![0xCDu8; 70 * 1024];
        let no_shrink_adm = crate::session::AdmissionController::new(192 * 1024);
        let mut cursor = std::io::Cursor::new(&payload_70k);
        let (buf_no_shrink, guard_no_shrink) = read_stream_bounded_by_admission(
            &mut cursor,
            0,
            dummy_path,
            &no_shrink_adm,
            ErrorStage::Session,
            "test_no_shrink",
        )
        .expect("192 KiB budget succeeds by skipping moving shrink_to_fit");
        assert_eq!(buf_no_shrink.len(), 70 * 1024);
        assert_eq!(guard_no_shrink.bytes(), buf_no_shrink.capacity() as u64);
        assert!(no_shrink_adm.snapshot().peak_reserved_bytes <= 192 * 1024);
        drop((buf_no_shrink, guard_no_shrink));

        //    - Under `200 KiB` (`>= 198 KiB` shrink overlap), `shrink_to_fit()`
        //      runs and shrinks the final reservation down to `70 KiB`.
        let shrink_adm = crate::session::AdmissionController::new(200 * 1024);
        let mut cursor = std::io::Cursor::new(&payload_70k);
        let (buf_shrunk, guard_shrunk) = read_stream_bounded_by_admission(
            &mut cursor,
            0,
            dummy_path,
            &shrink_adm,
            ErrorStage::Session,
            "test_shrink",
        )
        .expect("200 KiB budget covers moving shrink_to_fit overlap");
        assert_eq!(buf_shrunk.len(), 70 * 1024);
        assert_eq!(guard_shrunk.bytes(), 70 * 1024);
        assert_eq!(shrink_adm.snapshot().reserved_bytes, 70 * 1024);
        drop((buf_shrunk, guard_shrunk));
        assert_eq!(shrink_adm.snapshot().reserved_bytes, 0);
    }
}
