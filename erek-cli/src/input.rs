//! Shared CLI input layer delegating to [`erek::input`] (`ADR-27`, `#125`, `#148`).

use std::path::Path;

pub use erek::input::{
    InputModule, ModuleSelection, file_stem, is_container, is_safe_path_segment,
    sanitize_module_name,
};

use crate::CliError;

/// Read `path` into a single allocation carrying a trailing 16-byte `[0u8; 16]`
/// sentinel (`logical_len = buf.len() - 16`), suitable for zero-copy inspection
/// via [`erek::abc::inspect_summary_zeropadded`].
pub fn read_padded_file(path: &Path) -> Result<Vec<u8>, CliError> {
    Ok(erek::input::read_padded_file(path)?)
}

/// Classify a standalone (non-ZIP) input buffer by magic bytes first, falling
/// back to case-insensitive `source_name` suffixes when magic bytes do not match.
pub fn resolve_bare_bytecode_kind(
    bytes: &[u8],
    source_name: &str,
) -> Result<erek::pkg::BytecodeKind, CliError> {
    Ok(erek::input::resolve_bare_bytecode_kind(bytes, source_name)?)
}

/// Read `path` and resolve it to module(s) per `selection`.
pub fn load(path: &Path, selection: ModuleSelection<'_>) -> Result<Vec<InputModule>, CliError> {
    Ok(erek::input::load(path, selection)?)
}

/// Read `path` from disk and resolve it to **exactly one** [`InputModule`] per
/// `selection`, rejecting multi-module selections with [`CliError::User`].
pub fn load_one(path: &Path, selection: ModuleSelection<'_>) -> Result<InputModule, CliError> {
    Ok(erek::input::load_one(path, selection)?)
}

/// In-memory twin of [`load`]. `source_name` is used for provenance and the
/// bare-bytecode module-name fallback.
pub fn load_bytes(
    bytes: &[u8],
    source_name: &str,
    selection: ModuleSelection<'_>,
) -> Result<Vec<InputModule>, CliError> {
    Ok(erek::input::load_bytes(bytes, source_name, selection)?)
}

/// In-memory twin of [`load_one`], resolving `bytes` to **exactly one**
/// [`InputModule`] per `selection`.
pub fn load_one_bytes(
    bytes: &[u8],
    source_name: &str,
    selection: ModuleSelection<'_>,
) -> Result<InputModule, CliError> {
    Ok(erek::input::load_one_bytes(bytes, source_name, selection)?)
}

/// Extract every module of a container, rejecting bare `.abc` / `.hbc` buffers.
pub fn load_container_modules(
    bytes: &[u8],
    source_name: &str,
) -> Result<Vec<InputModule>, CliError> {
    Ok(erek::input::load_container_modules(bytes, source_name)?)
}

/// Read and parse an OpenHarmony `arkguard` `nameCache.json` symbol/path
/// restoration mapping. Unreadable paths and invalid JSON/schema map to
/// [`CliError::User`] (exit code 1).
pub fn load_name_cache(path: &Path) -> Result<erek::model_ohos::NameCache, CliError> {
    Ok(erek::input::load_name_cache(path)?)
}

#[cfg(test)]
mod tests {
    use erek::pkg as erek_pkg;

    use super::*;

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
    fn bare_abc_is_single_module() {
        let mods = load_bytes(b"\x00\x01", "foo/modules.abc", ModuleSelection::Single).unwrap();
        assert_eq!(mods.len(), 1);
        assert_eq!(mods[0].kind, erek_pkg::BytecodeKind::Abc);
        assert_eq!(mods[0].name, "modules");
        assert_eq!(mods[0].abc.as_ref(), b"\x00\x01");
        assert_eq!(mods[0].provenance, "foo/modules.abc");

        let one = load_one_bytes(b"\x00\x01", "foo/modules.abc", ModuleSelection::Single).unwrap();
        assert_eq!(one.kind, erek_pkg::BytecodeKind::Abc);
        assert_eq!(one.name, "modules");
        assert_eq!(one.abc.as_ref(), b"\x00\x01");
    }

    #[test]
    fn resolve_bare_bytecode_kind_maps_plaintext_js_to_tool_error() {
        let js_src = b"var __BUNDLE_START_TIME__ = Date.now(); console.log('plain');\n";
        let err = load_bytes(js_src, "index.android.bundle", ModuleSelection::Single).unwrap_err();
        assert_eq!(err.exit_code(), 2, "{err}");
        assert!(
            err.to_string().contains(
                "is not precompiled Hermes (.hbc) or Panda (.abc) bytecode (appears to be plain-text JavaScript source)"
            ),
            "{err}"
        );
    }

    #[test]
    fn safe_module_name_rejects_path_injection() {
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
            "CON",
            "con.txt",
            "COM1.txt",
            "LPT9",
            "CONIN$",
            "CONOUT$",
        ] {
            assert_eq!(safe_module_name(bad), None, "must reject {bad:?}");
        }
        assert_eq!(safe_module_name("entry").as_deref(), Some("entry"));
        assert_eq!(safe_module_name("模块").as_deref(), Some("模块"));
    }
}
