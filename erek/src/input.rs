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
    /// Raw `module.json` / `config.json` bytes, when carried by the container.
    pub module_json: Option<Vec<u8>>,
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
                ErrorCode::InputIo,
                format!("cannot read {}: file too large", path.display()),
            )
        })?;
    let cap = len.checked_add(16).ok_or_else(|| {
        ErekError::new(
            ErrorStage::Input,
            ErrorCode::InputIo,
            format!("cannot read {}: file too large", path.display()),
        )
    })?;
    let mut buf = Vec::with_capacity(cap);
    file.read_to_end(&mut buf)
        .map_err(|e| input_read_err(path, e))?;
    buf.extend_from_slice(&[0u8; 16]);
    Ok(buf)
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
        let mods = container_modules(&bytes, &source_name)?;
        drop(bytes);
        mods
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
    let modules = if is_container(bytes) {
        container_modules(bytes, source_name)?
    } else {
        let kind = resolve_bare_bytecode_kind(bytes, source_name)?;
        vec![InputModule {
            name: file_stem(source_name),
            kind,
            abc: Arc::from(bytes),
            module_json: None,
            provenance: source_name.to_string(),
        }]
    };
    select(modules, source_name, selection)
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
    let modules = erek_pkg::pkg_modules(bytes).map_err(|e| {
        ErekError::new(
            ErrorStage::Container,
            ErrorCode::ContainerFormat,
            format!("failed to read container {source_name}: {e}"),
        )
        .with_source(e)
    })?;
    let mut out = Vec::with_capacity(modules.len());
    let mut used_keys: BTreeSet<String> = BTreeSet::new();
    for m in modules {
        let summary = m.manifest_summary();
        let kind = m.kind;
        let abc = m.data.into_arc();
        let module_json = m.module_json.as_ref().map(|d| d.as_slice().to_vec());
        let raw_base = match m.container_kind {
            erek_pkg::ContainerKind::HarmonyModule | erek_pkg::ContainerKind::HarmonyApp => {
                resolve_module_name(
                    summary.as_ref().and_then(|s| s.module_name.as_deref()),
                    module_json.as_deref(),
                    &m.container_path,
                    source_name,
                )
            }
            erek_pkg::ContainerKind::AndroidApk
            | erek_pkg::ContainerKind::AndroidAab
            | erek_pkg::ContainerKind::IosIpa
            | erek_pkg::ContainerKind::GenericZip => {
                let entry_stem = file_stem(&m.entry_name);
                if entry_stem.is_empty() {
                    file_stem(source_name)
                } else {
                    entry_stem
                }
            }
        };
        let base = sanitize_module_name(&raw_base);
        let name = if used_keys.contains(&base.to_ascii_lowercase()) {
            let stem = sanitize_module_name(&file_stem(&m.entry_name));
            let mut candidate = sanitize_module_name(&format!("{base}__{stem}"));
            let mut n = 2;
            while used_keys.contains(&candidate.to_ascii_lowercase()) {
                candidate = sanitize_module_name(&format!("{base}__{stem}{n}"));
                n += 1;
            }
            candidate
        } else {
            base
        };
        debug_assert!(is_safe_path_segment(&name));
        used_keys.insert(name.to_ascii_lowercase());
        let mut provenance = source_name.to_string();
        for hop in &m.container_path {
            provenance.push_str("::");
            provenance.push_str(hop);
        }
        provenance.push_str("::");
        provenance.push_str(&m.entry_name);
        out.push(InputModule {
            name,
            kind,
            abc,
            module_json,
            provenance,
        });
    }
    Ok(out)
}

fn resolve_module_name(
    summary_name: Option<&str>,
    module_json: Option<&[u8]>,
    container_path: &[String],
    source_name: &str,
) -> String {
    if let Some(name) = summary_name
        && !name.is_empty()
    {
        return name.to_string();
    }
    if let Some(json) = module_json
        && let Some(name) = module_json_name(json)
    {
        return name;
    }
    if let Some(entry) = container_path.last() {
        return file_stem(entry);
    }
    file_stem(source_name)
}

fn module_json_name(json: &[u8]) -> Option<String> {
    erek_pkg::parse_manifest_summary(json)?
        .module_name
        .filter(|s| !s.is_empty())
}

/// Extract the file stem of the final path component (`dir/entry.hap` -> `entry`).
#[must_use]
pub fn file_stem(path: &str) -> String {
    let base = path.rsplit(['/', '\\']).next().unwrap_or(path);
    match base.rsplit_once('.') {
        Some((stem, _ext)) if !stem.is_empty() => stem.to_string(),
        _ => base.to_string(),
    }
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

fn select(
    mut modules: Vec<InputModule>,
    source_name: &str,
    selection: ModuleSelection<'_>,
) -> Result<Vec<InputModule>> {
    let listing = |mods: &[InputModule]| {
        let names: Vec<&str> = mods.iter().map(|m| m.name.as_str()).collect();
        format!("; available modules: {}", names.join(", "))
    };
    match selection {
        ModuleSelection::All => Ok(modules),
        ModuleSelection::Named(want) => match modules.iter().position(|m| m.name == want) {
            Some(i) => Ok(vec![modules.swap_remove(i)]),
            None => Err(ErekError::new(
                ErrorStage::Input,
                ErrorCode::ModuleSelection,
                format!(
                    "{source_name} has no module named {want:?}{}",
                    listing(&modules)
                ),
            )),
        },
        ModuleSelection::Single => {
            if modules.len() == 1 {
                return Ok(modules);
            }
            Err(ErekError::new(
                ErrorStage::Input,
                ErrorCode::ModuleSelection,
                format!(
                    "{source_name} contains {} modules; pass --module <name> or --all{}",
                    modules.len(),
                    listing(&modules),
                ),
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
        assert_eq!(module_json_name(stage).as_deref(), Some("entry"));
        assert_eq!(module_json_name(b"{}"), None);
        assert_eq!(module_json_name(b"not json"), None);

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
}
