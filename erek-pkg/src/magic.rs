//! Magic-byte payload classification and header version peeking for ArkCompiler
//! (`.abc`), Meta Hermes (`.hbc` / delta `.hbc`), and PKZIP containers.
//!
//! Mobile and hybrid application bundlers routinely store compiled bytecode
//! under misleading source-like extensions (`index.android.bundle`,
//! `main.jsbundle`, `resources/rawfile/bundle.harmony.js`) or pack plain UTF-8
//! JavaScript source under `.bundle` / `.jsbundle` names in debug builds.
//! Classification in `erek-pkg` is therefore driven strictly by header magic
//! bytes, never by filename suffix alone (`ADR-26` §3).

/// 8-byte ArkCompiler Panda `.abc` file header magic (`"PANDA\0\0\0"`).
pub const PANDA_MAGIC: [u8; 8] = *b"PANDA\x00\x00\x00";

/// 64-bit little-endian Meta Hermes `.hbc` header magic
/// (`[0xC6, 0x1F, 0xBC, 0x03, 0xC1, 0x03, 0x19, 0x1F]`).
pub const HBC_MAGIC_U64: u64 = 0x1F19_03C1_03BC_1FC6;

/// 64-bit little-endian Meta Hermes delta-optimizing `.hbc` header magic
/// (`!HBC_MAGIC_U64 == 0xE0E6_FC3E_FC43_E039`, bytes
/// `[0x39, 0xE0, 0x43, 0xFC, 0x3E, 0xFC, 0xE6, 0xE0]`, upstream `DELTA_MAGIC`).
pub const HBC_DELTA_MAGIC_U64: u64 = !HBC_MAGIC_U64;

/// 4-byte PKZIP local file header signature (`"PK\x03\x04"`).
pub const ZIP_LOCAL_MAGIC: [u8; 4] = *b"PK\x03\x04";

/// 4-byte PKZIP empty-archive end-of-central-directory signature (`"PK\x05\x06"`).
pub const ZIP_EMPTY_EOCD_MAGIC: [u8; 4] = *b"PK\x05\x06";

/// 4-byte PKZIP spanned/split archive signature (`"PK\x07\x08"`).
pub const ZIP_SPANNED_MAGIC: [u8; 4] = *b"PK\x07\x08";

/// Magic-verified VM bytecode format carried by a payload or archive entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BytecodeKind {
    /// OpenHarmony / HarmonyOS ArkCompiler Panda `.abc` bytecode (`PANDA\0\0\0`).
    Abc,
    /// Meta Hermes `.hbc` bytecode (`HBC_MAGIC_U64`).
    Hbc,
    /// Meta Hermes delta-optimizing `.hbc` bytecode (`HBC_DELTA_MAGIC_U64`).
    HbcDelta,
}

impl BytecodeKind {
    /// Returns `true` when this payload is ArkCompiler `.abc` bytecode.
    #[must_use]
    pub const fn is_abc(self) -> bool {
        matches!(self, Self::Abc)
    }

    /// Returns `true` when this payload is Hermes `.hbc` bytecode (standard or
    /// delta-optimizing).
    #[must_use]
    pub const fn is_hbc(self) -> bool {
        matches!(self, Self::Hbc | Self::HbcDelta)
    }
}

/// Header-version dialect hint for a magic-verified ArkCompiler Panda `.abc`
/// payload (`design/static-core.md` §1–§2.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AbcDialectHint {
    /// Legacy dynamic ArkTS / JS `0.0.0.2` (`60B` header).
    DynamicLegacy,
    /// Modern dynamic ArkTS 1.0/1.1 / JS `.abc` (`60B` header, including
    /// `0.0.0.3` quickfix and `9.0.0.0`..=`24.0.0.0`).
    DynamicModern,
    /// Static ArkTS 1.2 (`static_core` / eTS) `.abc` (`0.0.0.5` `64B`,
    /// `0.0.0.6` `72B`, or `0.1.0.7` `72B`).
    Static,
}

impl AbcDialectHint {
    /// Returns `true` when this `.abc` header version belongs to the static
    /// ArkTS 1.2 (`static_core`) track (`0.0.0.5`, `0.0.0.6`, `0.1.0.7`).
    #[must_use]
    pub const fn is_static(self) -> bool {
        matches!(self, Self::Static)
    }

    /// Returns `true` when this `.abc` header version belongs to the dynamic
    /// ArkTS 1.0/1.1 / JS track ([`Self::DynamicLegacy`] or
    /// [`Self::DynamicModern`]).
    #[must_use]
    pub const fn is_dynamic(self) -> bool {
        matches!(self, Self::DynamicLegacy | Self::DynamicModern)
    }
}

/// Top-level binary format sniffed from leading magic bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PayloadKind {
    /// Standalone `.abc` or `.hbc` bytecode image.
    Bytecode(BytecodeKind),
    /// PKZIP container archive (`.hap`, `.hsp`, `.hqf`, `.app`, `.apk`, `.aab`,
    /// `.ipa`, or `.zip`).
    Zip,
    /// Any non-bytecode, non-ZIP byte stream (such as plain UTF-8 JavaScript
    /// source bundles, JSON manifests, or short/unrecognized inputs).
    Unknown,
}

/// Sniff the VM bytecode format of `bytes` strictly from its 8-byte header
/// magic.
///
/// Plain UTF-8 JavaScript bundles (`index.android.bundle`, `main.jsbundle`,
/// `bundle.harmony.js`) and slices shorter than 8 bytes return `None`.
#[must_use]
pub fn detect_bytecode_kind(bytes: &[u8]) -> Option<BytecodeKind> {
    let head: [u8; 8] = bytes.get(..8)?.try_into().ok()?;
    if head == PANDA_MAGIC {
        return Some(BytecodeKind::Abc);
    }
    let magic = u64::from_le_bytes(head);
    if magic == HBC_MAGIC_U64 {
        return Some(BytecodeKind::Hbc);
    }
    if magic == HBC_DELTA_MAGIC_U64 {
        return Some(BytecodeKind::HbcDelta);
    }
    None
}

/// Classify raw input `bytes` into a standalone bytecode payload, a PKZIP
/// container, or [`PayloadKind::Unknown`].
#[must_use]
pub fn classify_payload(bytes: &[u8]) -> PayloadKind {
    if let Some(kind) = detect_bytecode_kind(bytes) {
        return PayloadKind::Bytecode(kind);
    }
    if let Some(prefix) = bytes.get(..4)
        && (prefix == ZIP_LOCAL_MAGIC
            || prefix == ZIP_EMPTY_EOCD_MAGIC
            || prefix == ZIP_SPANNED_MAGIC)
    {
        return PayloadKind::Zip;
    }
    PayloadKind::Unknown
}

/// Peek the 32-bit little-endian Hermes bytecode format version at byte offset
/// `8..12` when `bytes` begins with [`HBC_MAGIC_U64`] or
/// [`HBC_DELTA_MAGIC_U64`].
#[must_use]
pub fn peek_hbc_version(bytes: &[u8]) -> Option<u32> {
    if !detect_bytecode_kind(bytes)?.is_hbc() {
        return None;
    }
    let raw: [u8; 4] = bytes.get(8..12)?.try_into().ok()?;
    Some(u32::from_le_bytes(raw))
}

/// Peek the 4-byte Panda `.abc` format version tuple at byte offset `12..16`
/// (immediately following the 8-byte magic and 4-byte Adler-32 checksum) when
/// `bytes` begins with [`PANDA_MAGIC`].
#[must_use]
pub fn peek_abc_version(bytes: &[u8]) -> Option<[u8; 4]> {
    if !detect_bytecode_kind(bytes)?.is_abc() {
        return None;
    }
    bytes.get(12..16)?.try_into().ok()
}

/// Peek the ArkCompiler `.abc` track dialect ([`AbcDialectHint`]) from the
/// 4-byte format version at byte offset `12..16` when `bytes` begins with
/// [`PANDA_MAGIC`].
///
/// - `[0, 0, 0, 5]`, `[0, 0, 0, 6]`, `[0, 1, 0, 7]` -> [`AbcDialectHint::Static`]
/// - `[0, 0, 0, 2]` -> [`AbcDialectHint::DynamicLegacy`]
/// - Any other valid `PANDA\0\0\0` `.abc` version (including `[0, 0, 0, 3]`
///   quickfix and `9.0.0.0`..=`24.0.0.0`) -> [`AbcDialectHint::DynamicModern`]
#[must_use]
pub fn peek_abc_dialect(bytes: &[u8]) -> Option<AbcDialectHint> {
    match peek_abc_version(bytes)? {
        [0, 0, 0, 5] | [0, 0, 0, 6] | [0, 1, 0, 7] => Some(AbcDialectHint::Static),
        [0, 0, 0, 2] => Some(AbcDialectHint::DynamicLegacy),
        _ => Some(AbcDialectHint::DynamicModern),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AbcDialectHint, BytecodeKind, HBC_DELTA_MAGIC_U64, HBC_MAGIC_U64, PANDA_MAGIC, PayloadKind,
        ZIP_EMPTY_EOCD_MAGIC, ZIP_LOCAL_MAGIC, ZIP_SPANNED_MAGIC, classify_payload,
        detect_bytecode_kind, peek_abc_dialect, peek_abc_version, peek_hbc_version,
    };

    #[test]
    fn hbc_magic_constants_match_wire_little_endian_bytes() {
        assert_eq!(
            HBC_MAGIC_U64.to_le_bytes(),
            [0xC6, 0x1F, 0xBC, 0x03, 0xC1, 0x03, 0x19, 0x1F]
        );
        assert_eq!(HBC_DELTA_MAGIC_U64, 0xE0E6_FC3E_FC43_E039);
        assert_eq!(
            HBC_DELTA_MAGIC_U64.to_le_bytes(),
            [0x39, 0xE0, 0x43, 0xFC, 0x3E, 0xFC, 0xE6, 0xE0]
        );
    }

    #[test]
    fn detect_and_peek_roundtrip_minimal_headers() {
        let mut abc = Vec::from(PANDA_MAGIC);
        abc.extend_from_slice(&0x1122_3344u32.to_le_bytes());
        abc.extend_from_slice(&[12, 0, 6, 0]);
        assert_eq!(detect_bytecode_kind(&abc), Some(BytecodeKind::Abc));
        assert!(BytecodeKind::Abc.is_abc());
        assert!(!BytecodeKind::Abc.is_hbc());
        assert_eq!(peek_abc_version(&abc), Some([12, 0, 6, 0]));
        assert_eq!(peek_abc_dialect(&abc), Some(AbcDialectHint::DynamicModern));
        assert!(AbcDialectHint::DynamicModern.is_dynamic());
        assert!(!AbcDialectHint::DynamicModern.is_static());
        assert_eq!(peek_hbc_version(&abc), None);

        for static_ver in [[0, 0, 0, 5], [0, 0, 0, 6], [0, 1, 0, 7]] {
            let mut s = Vec::from(PANDA_MAGIC);
            s.extend_from_slice(&0u32.to_le_bytes());
            s.extend_from_slice(&static_ver);
            assert_eq!(peek_abc_dialect(&s), Some(AbcDialectHint::Static));
            assert!(AbcDialectHint::Static.is_static());
            assert!(!AbcDialectHint::Static.is_dynamic());
        }

        let mut legacy = Vec::from(PANDA_MAGIC);
        legacy.extend_from_slice(&0u32.to_le_bytes());
        legacy.extend_from_slice(&[0, 0, 0, 2]);
        assert_eq!(
            peek_abc_dialect(&legacy),
            Some(AbcDialectHint::DynamicLegacy)
        );
        assert!(AbcDialectHint::DynamicLegacy.is_dynamic());

        let mut quickfix = Vec::from(PANDA_MAGIC);
        quickfix.extend_from_slice(&0u32.to_le_bytes());
        quickfix.extend_from_slice(&[0, 0, 0, 3]);
        assert_eq!(
            peek_abc_dialect(&quickfix),
            Some(AbcDialectHint::DynamicModern)
        );

        let mut hbc = Vec::from(HBC_MAGIC_U64.to_le_bytes());
        hbc.extend_from_slice(&96u32.to_le_bytes());
        assert_eq!(detect_bytecode_kind(&hbc), Some(BytecodeKind::Hbc));
        assert!(BytecodeKind::Hbc.is_hbc());
        assert!(!BytecodeKind::Hbc.is_abc());
        assert_eq!(peek_hbc_version(&hbc), Some(96));
        assert_eq!(peek_abc_version(&hbc), None);
        assert_eq!(peek_abc_dialect(&hbc), None);

        assert_eq!(classify_payload(&ZIP_LOCAL_MAGIC), PayloadKind::Zip);
        assert_eq!(classify_payload(&ZIP_EMPTY_EOCD_MAGIC), PayloadKind::Zip);
        assert_eq!(classify_payload(&ZIP_SPANNED_MAGIC), PayloadKind::Zip);
        assert_eq!(
            classify_payload(b"var __BUNDLE_START_TIME__=Date.now();"),
            PayloadKind::Unknown
        );
    }
}
