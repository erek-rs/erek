//! Low-level PKZIP central-directory reader, magic signatures, method
//! constants, and IEEE 802.3 CRC-32 checksum helper (`erek_pkg::zip`).
//!
//! Targets the single-volume, unencrypted 32-bit PKZIP container dialect used
//! by OpenHarmony (`.hap`, `.hsp`, `.hqf`, `.app`), Android (`.apk`, `.aab`),
//! and iOS (`.ipa`) application packages (`STORED = 0` and `DEFLATE = 8`):
//!
//! 1. Scan backwards at most `64 KiB + 22 B` for `PK\x05\x06` (evaluating at
//!    most `MAX_EOCD_CANDIDATES` position-consistent candidates); a candidate
//!    is only real if its comment length lands exactly on EOF, its central
//!    directory begins with `PK\x01\x02` when non-empty, *and* the central
//!    directory walks cleanly from start to end — so fake EOCD magics hidden in
//!    comments neither hijack the scan nor trigger quadratic walks.
//! 2. Walk central headers `PK\x01\x02`: zero-copy UTF-8 entry name, method,
//!    CRC-32, sizes, and local-header offset. The walk must consume the
//!    declared CD size exactly.
//! 3. Per entry: enforce [`Limits`] and the RFC 1951 `1032×` DEFLATE ratio
//!    bound before allocation, seek the local header `PK\x03\x04`, skip
//!    name+extra using the *local* header's lengths, read/inflate the payload,
//!    and verify the IEEE 802.3 CRC-32 against `meta.crc32`.
//!
//! Every offset/size computation goes through checked slice access; no
//! input byte pattern can panic the parser.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use crate::Error;
use crate::error::{charge_working_budget, ensure_working_budget, working_budget_exceeded};

/// Heap header + alignment allowance charged per distinct `Arc<[u8]>` payload
/// buffer under bounded-working-memory extraction.
pub(crate) const ARC_SLICE_OVERHEAD_BYTES: u64 = 24;

/// ZIP compression method: stored (no compression).
pub const METHOD_STORED: u16 = 0;
/// ZIP compression method: raw DEFLATE.
pub const METHOD_DEFLATE: u16 = 8;

/// 4-byte PKZIP local file header signature (`"PK\x03\x04"`).
pub const ZIP_LOCAL_MAGIC: [u8; 4] = *b"PK\x03\x04";
/// 4-byte PKZIP empty-archive end-of-central-directory signature (`"PK\x05\x06"`).
pub const ZIP_EMPTY_EOCD_MAGIC: [u8; 4] = *b"PK\x05\x06";
/// 4-byte PKZIP spanned/split archive signature (`"PK\x07\x08"`).
pub const ZIP_SPANNED_MAGIC: [u8; 4] = *b"PK\x07\x08";

const LOCAL_SIG: &[u8; 4] = &ZIP_LOCAL_MAGIC;
const CD_SIG: &[u8; 4] = b"PK\x01\x02";
const EOCD_SIG: &[u8; 4] = &ZIP_EMPTY_EOCD_MAGIC;
const ZIP64_LOCATOR_SIG: &[u8; 4] = b"PK\x06\x07";

const EOCD_LEN: usize = 22;
const CD_HEADER_LEN: usize = 46;
const LOCAL_HEADER_LEN: usize = 30;
const ZIP64_LOCATOR_LEN: usize = 20;
/// Longest legal EOCD comment; bounds the backward scan window.
const MAX_COMMENT_LEN: usize = 0xFFFF;
/// Maximum number of position-consistent EOCD candidates validated via
/// central-directory walks, preventing quadratic `O(W * N)` scans on crafted
/// comment floods.
const MAX_EOCD_CANDIDATES: usize = 64;

/// General-purpose flag bit 0: entry is encrypted.
const FLAG_ENCRYPTED: u16 = 0x1;

/// Theoretical maximum compression ratio of a valid RFC 1951 DEFLATE stream
/// (`258` max match length at `2` bits per match = `1032×`).
const MAX_DEFLATE_RATIO: u64 = 1032;
/// Small byte slack added to the `1032×` ratio ceiling for minimal block
/// headers on tiny streams.
const DEFLATE_RATIO_SLACK: u64 = 64;

/// Precomputed IEEE 802.3 reflected CRC-32 lookup table (polynomial
/// `0xEDB8_8320`).
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Compute the IEEE 802.3 CRC-32 checksum of `bytes` (polynomial `0xEDB8_8320`).
#[must_use]
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        let idx = ((crc as u8) ^ b) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

fn read_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    let s = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let s = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn sig_at(bytes: &[u8], offset: usize, sig: &[u8; 4]) -> bool {
    offset.checked_add(4).and_then(|end| bytes.get(offset..end)) == Some(&sig[..])
}

/// Compute the exact UTF-8 byte length that `String::from_utf8_lossy(raw)`
/// would materialize, with zero heap allocations.
#[inline]
pub(crate) fn exact_utf8_lossy_len(raw: &[u8]) -> usize {
    let mut len = 0usize;
    for chunk in raw.utf8_chunks() {
        len += chunk.valid().len();
        if !chunk.invalid().is_empty() {
            len += '\u{FFFD}'.len_utf8();
        }
    }
    len
}

/// Decode invalid-UTF-8 `raw` bytes into an exact-capacity `String`
/// (`owned.capacity() == exact_len == owned.len()`) matching
/// `String::from_utf8_lossy(raw)` byte-for-byte without transient capacity
/// doubling.
fn decode_utf8_lossy_exact(
    raw: &[u8],
    exact_len: usize,
    max_working_bytes: u64,
) -> Result<String, Error> {
    let mut owned = String::new();
    if exact_len > 0 {
        owned
            .try_reserve_exact(exact_len)
            .map_err(|_| working_budget_exceeded(max_working_bytes))?;
    }
    for chunk in raw.utf8_chunks() {
        owned.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            owned.push('\u{FFFD}');
        }
    }
    debug_assert_eq!(owned.len(), exact_len);
    Ok(owned)
}

fn err_name_bounded(
    raw_name: &str,
    working_bytes: u64,
    max_working_bytes: u64,
) -> Result<String, Error> {
    ensure_working_budget(working_bytes, raw_name.len() as u64, max_working_bytes)?;
    let mut out = String::new();
    if !raw_name.is_empty() {
        out.try_reserve_exact(raw_name.len())
            .map_err(|_| working_budget_exceeded(max_working_bytes))?;
        ensure_working_budget(working_bytes, out.capacity() as u64, max_working_bytes)?;
        out.push_str(raw_name);
    }
    Ok(out)
}

fn inflate_err_bounded(
    raw_name: &str,
    reason: &str,
    working_bytes: u64,
    max_working_bytes: u64,
) -> Error {
    let total_diag_bytes = (raw_name.len() as u64).saturating_add(reason.len() as u64);
    if ensure_working_budget(working_bytes, total_diag_bytes, max_working_bytes).is_err() {
        return working_budget_exceeded(max_working_bytes);
    }
    let Ok(name) = err_name_bounded(raw_name, working_bytes, max_working_bytes) else {
        return working_budget_exceeded(max_working_bytes);
    };
    let after_name = working_bytes.saturating_add(name.capacity() as u64);
    let Ok(reason_owned) = err_name_bounded(reason, after_name, max_working_bytes) else {
        return working_budget_exceeded(max_working_bytes);
    };
    Error::Inflate {
        name,
        reason: reason_owned,
    }
}

const fn mz_error_reason(err: miniz_oxide::MZError) -> &'static str {
    match err {
        miniz_oxide::MZError::ErrNo => "DEFLATE error: ErrNo",
        miniz_oxide::MZError::Stream => "DEFLATE error: Stream",
        miniz_oxide::MZError::Data => "DEFLATE error: Data",
        miniz_oxide::MZError::Mem => "DEFLATE error: Mem",
        miniz_oxide::MZError::Buf => "DEFLATE error: Buf",
        miniz_oxide::MZError::Version => "DEFLATE error: Version",
        miniz_oxide::MZError::Param => "DEFLATE error: Param",
        _ => "DEFLATE error: Unknown",
    }
}

struct StackReasonBuf {
    buf: [u8; 64],
    len: usize,
}

impl StackReasonBuf {
    const fn new() -> Self {
        Self {
            buf: [0u8; 64],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len]).unwrap_or("DEFLATE size mismatch")
    }
}

impl std::fmt::Write for StackReasonBuf {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let bytes = s.as_bytes();
        let next = self.len.checked_add(bytes.len()).ok_or(std::fmt::Error)?;
        if next > self.buf.len() {
            return Err(std::fmt::Error);
        }
        self.buf[self.len..next].copy_from_slice(bytes);
        self.len = next;
        Ok(())
    }
}

/// Decompress a raw RFC 1951 DEFLATE stream into an exact-sized `inflated`
/// buffer, dropping `Box<InflateState>` unconditionally on return before any
/// error diagnostic strings are allocated.
fn inflate_raw_exact(data: &[u8], inflated: &mut [u8]) -> Result<usize, &'static str> {
    let limit = inflated.len();
    let mut state =
        miniz_oxide::inflate::stream::InflateState::new_boxed(miniz_oxide::DataFormat::Raw);
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    loop {
        let flush = if in_pos < data.len() {
            miniz_oxide::MZFlush::None
        } else {
            miniz_oxide::MZFlush::Finish
        };
        let res = miniz_oxide::inflate::stream::inflate(
            &mut state,
            &data[in_pos..],
            &mut inflated[out_pos..],
            flush,
        );
        in_pos += res.bytes_consumed;
        out_pos += res.bytes_written;

        match res.status {
            Ok(miniz_oxide::MZStatus::StreamEnd) => return Ok(out_pos),
            Ok(miniz_oxide::MZStatus::NeedDict) => {
                return Err("unexpected DEFLATE dictionary requirement");
            }
            Ok(miniz_oxide::MZStatus::Ok) | Err(miniz_oxide::MZError::Buf) => {
                if out_pos == limit {
                    // Output buffer is full before `StreamEnd`: probe whether
                    // only a 0-byte end-of-block trailer remains or whether the
                    // stream emits > `limit` bytes.
                    let mut extra = [0u8; 1];
                    loop {
                        let probe = miniz_oxide::inflate::stream::inflate(
                            &mut state,
                            &data[in_pos..],
                            &mut extra,
                            miniz_oxide::MZFlush::Finish,
                        );
                        in_pos += probe.bytes_consumed;
                        if probe.bytes_written > 0 {
                            return Err("inflated data exceeds declared uncompressed size");
                        }
                        match probe.status {
                            Ok(miniz_oxide::MZStatus::StreamEnd) => return Ok(out_pos),
                            Ok(miniz_oxide::MZStatus::Ok) | Err(miniz_oxide::MZError::Buf)
                                if probe.bytes_consumed > 0 => {}
                            Ok(miniz_oxide::MZStatus::Ok | miniz_oxide::MZStatus::NeedDict)
                            | Err(miniz_oxide::MZError::Buf) => {
                                return Err("truncated or stalled DEFLATE stream");
                            }
                            Err(mz_err) => return Err(mz_error_reason(mz_err)),
                        }
                    }
                }
                if res.bytes_consumed == 0 && res.bytes_written == 0 {
                    return Err("truncated or stalled DEFLATE stream");
                }
            }
            Err(mz_err) => return Err(mz_error_reason(mz_err)),
        }
    }
}

#[derive(Clone, Copy)]
struct EocdSpan {
    cd_start: usize,
    cd_end: usize,
    count: usize,
}

/// Raw central-directory record fields borrowed directly from the archive slice
/// without heap allocation.
pub(crate) struct RawCdRecord<'a> {
    pub(crate) name_bytes: &'a [u8],
    pub(crate) method: u16,
    pub(crate) flags: u16,
    pub(crate) crc32: u32,
    pub(crate) compressed_size: u64,
    pub(crate) uncompressed_size: u64,
    pub(crate) local_header_offset: u64,
    pub(crate) next_cursor: usize,
}

fn scan_eocd_candidates<T, F>(bytes: &[u8], mut try_candidate: F) -> Result<T, Error>
where
    F: FnMut(usize) -> Result<T, Error>,
{
    if bytes.len() < EOCD_LEN {
        return Err(Error::NotZip);
    }
    let window_start = bytes.len().saturating_sub(EOCD_LEN + MAX_COMMENT_LEN);
    // First error from a position-consistent EOCD candidate, nearest to EOF:
    // that is the most plausible real EOCD, so its failure mode is the one
    // worth reporting when no candidate validates.
    let mut candidate_error: Option<Error> = None;
    let mut candidates_checked = 0usize;
    let mut pos = bytes.len() - EOCD_LEN;
    loop {
        if sig_at(bytes, pos, EOCD_SIG)
            && let Some(cl) = read_u16(bytes, pos + 20)
            && pos + EOCD_LEN + cl as usize == bytes.len()
        {
            candidates_checked += 1;
            match try_candidate(pos) {
                Ok(val) => return Ok(val),
                Err(err) => {
                    if candidate_error.is_none() {
                        candidate_error = Some(err);
                    }
                }
            }
            if candidates_checked >= MAX_EOCD_CANDIDATES {
                break;
            }
        }
        if pos == window_start {
            break;
        }
        pos -= 1;
    }
    Err(candidate_error.unwrap_or(Error::NotZip))
}

fn parse_eocd_at(bytes: &[u8], pos: usize) -> Result<EocdSpan, Error> {
    let disk_no = read_u16(bytes, pos + 4).ok_or(Error::NotZip)?;
    let cd_disk = read_u16(bytes, pos + 6).ok_or(Error::NotZip)?;
    if disk_no != 0 || cd_disk != 0 {
        return Err(Error::MultiDisk);
    }
    let count_on_disk = read_u16(bytes, pos + 8).ok_or(Error::NotZip)?;
    let count = read_u16(bytes, pos + 10).ok_or(Error::NotZip)?;
    let cd_size = read_u32(bytes, pos + 12).ok_or(Error::NotZip)?;
    let cd_offset = read_u32(bytes, pos + 16).ok_or(Error::NotZip)?;

    // ZIP64 sentinels: fail cleanly instead of mis-parsing 32-bit views of
    // 64-bit values.
    if count_on_disk == 0xFFFF || count == 0xFFFF || cd_size == u32::MAX || cd_offset == u32::MAX {
        return Err(Error::Zip64);
    }
    // A ZIP64 EOCD locator directly precedes the classic EOCD.
    if pos >= ZIP64_LOCATOR_LEN && sig_at(bytes, pos - ZIP64_LOCATOR_LEN, ZIP64_LOCATOR_SIG) {
        return Err(Error::Zip64);
    }
    if count_on_disk != count {
        return Err(Error::BadCentralDirectory(
            "per-disk and total entry counts differ",
        ));
    }

    let cd_start = cd_offset as usize;
    let cd_end =
        u64::from(cd_offset)
            .checked_add(u64::from(cd_size))
            .ok_or(Error::BadCentralDirectory(
                "central directory range overflows",
            ))?;
    if cd_end > pos as u64 {
        return Err(Error::BadCentralDirectory(
            "central directory overlaps or passes the EOCD",
        ));
    }

    let count_usize = count as usize;
    let cd_size_usize = cd_size as usize;
    if count_usize > 0 {
        // O(1) structural pre-checks before allocating or walking:
        // count records of at least 46 bytes must fit in cd_size, and the
        // first record must carry the PK\x01\x02 signature.
        if count_usize.saturating_mul(CD_HEADER_LEN) > cd_size_usize {
            return Err(Error::BadCentralDirectory(
                "central directory record overruns its declared size",
            ));
        }
        if !sig_at(bytes, cd_start, CD_SIG) {
            return Err(Error::BadCentralDirectory(
                "bad central file header signature",
            ));
        }
    }

    Ok(EocdSpan {
        cd_start,
        cd_end: cd_end as usize,
        count: count_usize,
    })
}

fn parse_cd_record(bytes: &[u8], cursor: usize, cd_end: usize) -> Result<RawCdRecord<'_>, Error> {
    let fixed_end = cursor
        .checked_add(CD_HEADER_LEN)
        .ok_or(Error::BadCentralDirectory(
            "central directory offset overflow",
        ))?;
    if fixed_end > cd_end {
        return Err(Error::BadCentralDirectory(
            "central directory record overruns its declared size",
        ));
    }
    if bytes.get(cursor..fixed_end).is_none() {
        return Err(Error::Truncated {
            context: "central directory record",
        });
    }
    if !sig_at(bytes, cursor, CD_SIG) {
        return Err(Error::BadCentralDirectory(
            "bad central file header signature",
        ));
    }
    // Offsets within the fixed 46-byte record; bounds checked above.
    let flags = read_u16(bytes, cursor + 8).ok_or(Error::Truncated {
        context: "central directory record",
    })?;
    let method = read_u16(bytes, cursor + 10).ok_or(Error::Truncated {
        context: "central directory record",
    })?;
    let crc32 = read_u32(bytes, cursor + 16).ok_or(Error::Truncated {
        context: "central directory record",
    })?;
    let compressed_size = read_u32(bytes, cursor + 20).ok_or(Error::Truncated {
        context: "central directory record",
    })?;
    let uncompressed_size = read_u32(bytes, cursor + 24).ok_or(Error::Truncated {
        context: "central directory record",
    })?;
    let name_len = read_u16(bytes, cursor + 28).ok_or(Error::Truncated {
        context: "central directory record",
    })? as usize;
    let extra_len = read_u16(bytes, cursor + 30).ok_or(Error::Truncated {
        context: "central directory record",
    })? as usize;
    let comment_len = read_u16(bytes, cursor + 32).ok_or(Error::Truncated {
        context: "central directory record",
    })? as usize;
    let local_header_offset = read_u32(bytes, cursor + 42).ok_or(Error::Truncated {
        context: "central directory record",
    })?;

    // ZIP64 sentinels at entry level: the real values would live in the extra
    // field, which this dialect does not support.
    if compressed_size == u32::MAX
        || uncompressed_size == u32::MAX
        || local_header_offset == u32::MAX
    {
        return Err(Error::Zip64);
    }

    let record_len = CD_HEADER_LEN
        .checked_add(name_len)
        .and_then(|n| n.checked_add(extra_len))
        .and_then(|n| n.checked_add(comment_len))
        .ok_or(Error::BadCentralDirectory(
            "central directory offset overflow",
        ))?;
    let record_end = cursor
        .checked_add(record_len)
        .ok_or(Error::BadCentralDirectory(
            "central directory offset overflow",
        ))?;
    if record_end > cd_end {
        return Err(Error::BadCentralDirectory(
            "central directory record overruns its declared size",
        ));
    }
    let name_bytes = bytes
        .get(cursor + CD_HEADER_LEN..cursor + CD_HEADER_LEN + name_len)
        .ok_or(Error::Truncated {
            context: "central directory entry name",
        })?;

    Ok(RawCdRecord {
        name_bytes,
        method,
        flags,
        crc32,
        compressed_size: u64::from(compressed_size),
        uncompressed_size: u64::from(uncompressed_size),
        local_header_offset: u64::from(local_header_offset),
        next_cursor: record_end,
    })
}

fn select_eocd_and_fold_zero_alloc<'a, S, Init, Fold>(
    bytes: &'a [u8],
    mut init: Init,
    mut fold_record: Fold,
) -> Result<(EocdSpan, S), Error>
where
    Init: FnMut(usize) -> S,
    Fold: FnMut(&mut S, &RawCdRecord<'a>),
{
    scan_eocd_candidates(bytes, |pos| {
        let span = parse_eocd_at(bytes, pos)?;
        let mut state = init(span.count);
        let mut cursor = span.cd_start;
        for _ in 0..span.count {
            let rec = parse_cd_record(bytes, cursor, span.cd_end)?;
            fold_record(&mut state, &rec);
            cursor = rec.next_cursor;
        }
        if cursor != span.cd_end {
            return Err(Error::BadCentralDirectory(
                "central directory size mismatch",
            ));
        }
        Ok((span, state))
    })
}

/// Validate the outer PKZIP central directory with **zero heap allocations**,
/// invoking `fold_record` on each validated central-directory entry of the
/// winning EOCD candidate (resetting `init()` across rejected EOCD candidates).
pub(crate) fn fold_central_directory_zero_alloc<'a, S, Init, Fold>(
    bytes: &'a [u8],
    init: Init,
    fold_record: Fold,
) -> Result<(usize, S), Error>
where
    Init: FnMut(usize) -> S,
    Fold: FnMut(&mut S, &RawCdRecord<'a>),
{
    let (span, state) = select_eocd_and_fold_zero_alloc(bytes, init, fold_record)?;
    Ok((span.count, state))
}

/// Resource limits enforced while reading and inflating container entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Maximum uncompressed size in bytes permitted for a single entry.
    pub max_entry_bytes: u64,
    /// Maximum cumulative extracted/inflated bytes permitted across a
    /// container operation (including nested `.hap` / `.hsp` archives inside
    /// an `.app` bundle).
    pub max_total_bytes: u64,
}

impl Limits {
    /// Default resource caps: `512 MiB` per entry and `2 GiB` cumulative total.
    pub const DEFAULT: Self = Self {
        max_entry_bytes: 512 * 1024 * 1024,
        max_total_bytes: 2 * 1024 * 1024 * 1024,
    };
}

impl Default for Limits {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Metadata for one central-directory entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryMeta<'a> {
    /// Entry name: zero-copy `Cow::Borrowed` slice into the archive buffer for
    /// valid UTF-8 names, falling back to lossy `Cow::Owned` only when raw
    /// central-directory name bytes are invalid UTF-8. Used strictly as an
    /// in-memory lookup key, never as a host filesystem path.
    pub name: Cow<'a, str>,
    /// Raw ZIP compression method number (`METHOD_STORED` /
    /// `METHOD_DEFLATE`).
    pub method: u16,
    /// Raw general-purpose bit flags.
    pub flags: u16,
    /// Expected IEEE 802.3 CRC-32 recorded in the central directory and
    /// verified on read.
    pub crc32: u32,
    /// Compressed size in bytes.
    pub compressed_size: u64,
    /// Uncompressed size in bytes.
    pub uncompressed_size: u64,
    /// Absolute offset of the entry's local file header.
    pub local_header_offset: u64,
}

/// How an entry's data is stored in the archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    /// STORED; `data_offset` is the absolute offset of the entry data within
    /// the archive (exposed as an alignment hint; not a container invariant).
    Stored {
        /// Absolute offset of the entry data within the archive bytes.
        data_offset: u64,
    },
    /// DEFLATE (raw deflate stream).
    Deflated,
}

/// Entry payload: borrowed for top-level STORED entries, reference-counted
/// owned bytes for DEFLATE or nested-container payloads.
///
/// [`PartialEq`] and [`Eq`] compare the underlying payload byte slice
/// (`self.as_slice() == other.as_slice()`) independent of whether either value
/// is [`Self::Borrowed`] or [`Self::Owned`], keeping [`crate::AbcModule`],
/// [`crate::PkgModule`], and [`crate::UnpackedPackage`] equality
/// representation-independent.
#[derive(Clone, Debug, Eq)]
pub enum EntryData<'a> {
    /// Zero-copy slice into the archive bytes (STORED entries).
    Borrowed(&'a [u8]),
    /// Reference-counted inflated data (DEFLATE entries), or owned data lifted
    /// out of a nested container and shared in `O(1)` across modules.
    Owned(Arc<[u8]>),
}

impl PartialEq for EntryData<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl EntryData<'_> {
    /// View the payload as a byte slice.
    pub fn as_slice(&self) -> &[u8] {
        match self {
            EntryData::Borrowed(s) => s,
            EntryData::Owned(a) => a,
        }
    }

    /// Consume into an owned `Vec<u8>`.
    pub fn into_owned(self) -> Vec<u8> {
        match self {
            EntryData::Borrowed(s) => s.to_vec(),
            EntryData::Owned(a) => a.as_ref().to_vec(),
        }
    }

    /// Consume into a reference-counted `Arc<[u8]>` in `O(1)` (zero copy) when
    /// already [`EntryData::Owned`], or copy once when [`EntryData::Borrowed`].
    #[must_use]
    pub fn into_arc(self) -> Arc<[u8]> {
        match self {
            EntryData::Borrowed(s) => Arc::from(s),
            EntryData::Owned(a) => a,
        }
    }

    /// Lift into an `'static` owned payload in `O(1)` when already [`EntryData::Owned`]
    /// (used for nested containers whose backing bytes do not outlive the
    /// caller's archive).
    pub(crate) fn into_static(self) -> EntryData<'static> {
        EntryData::Owned(self.into_arc())
    }
}

/// An in-memory ZIP archive: a parsed central-directory index over the
/// caller's byte slice.
#[derive(Clone, Debug)]
pub struct ZipArchive<'a> {
    data: &'a [u8],
    entries: Vec<EntryMeta<'a>>,
}

impl<'a> ZipArchive<'a> {
    /// Parse the central directory of a ZIP archive held in memory.
    ///
    /// Locates the EOCD by scanning backwards (at most 64 KiB plus the EOCD
    /// itself), evaluates at most `MAX_EOCD_CANDIDATES` position-consistent
    /// candidates, rejects fake EOCD magics hidden in the comment by validating
    /// CD offset/size/count/signature self-consistency, and tolerates
    /// signing-block bytes between the last entry and the central directory.
    pub fn open(bytes: &'a [u8]) -> Result<Self, Error> {
        let mut working_bytes = 0u64;
        let (archive, _) = Self::open_with_working_budget(bytes, &mut working_bytes, u64::MAX)?;
        Ok(archive)
    }

    /// Parse the central directory while preflighting and charging its retained
    /// heap footprint (`Vec<EntryMeta>` backing buffer + any lossy non-UTF-8
    /// `Cow::Owned` entry names) against `max_working_bytes` *before*
    /// allocating.
    ///
    /// Returns `(archive, cd_heap_bytes)` so transient inner `.hap` / `.hsp`
    /// central directories can release `cd_heap_bytes` when dropped.
    pub(crate) fn open_with_working_budget(
        bytes: &'a [u8],
        working_bytes: &mut u64,
        max_working_bytes: u64,
    ) -> Result<(Self, u64), Error> {
        let entry_meta_size = std::mem::size_of::<EntryMeta<'a>>() as u64;
        // Phase 1: Pure zero-heap structural EOCD selection (budget-independent
        // so fake EOCDs in comments neither mask `WorkingMemoryLimit` nor take
        // over under tight `max_working_bytes`).
        let (span, lossy_name_bytes) = select_eocd_and_fold_zero_alloc(
            bytes,
            |_| 0u64,
            |lossy_sum, rec| {
                if std::str::from_utf8(rec.name_bytes).is_err() {
                    *lossy_sum =
                        lossy_sum.saturating_add(exact_utf8_lossy_len(rec.name_bytes) as u64);
                }
            },
        )?;

        // Phase 2: Direct working-memory preflight & single-pass materialization.
        let expected_cd_bytes = (span.count as u64)
            .saturating_mul(entry_meta_size)
            .saturating_add(lossy_name_bytes);
        ensure_working_budget(*working_bytes, expected_cd_bytes, max_working_bytes)?;

        let mut entries = Vec::new();
        if span.count > 0 {
            entries
                .try_reserve_exact(span.count)
                .map_err(|_| working_budget_exceeded(max_working_bytes))?;
        }
        let mut cd_heap_bytes = (entries.capacity() as u64).saturating_mul(entry_meta_size);
        ensure_working_budget(
            *working_bytes,
            cd_heap_bytes.saturating_add(lossy_name_bytes),
            max_working_bytes,
        )?;

        let mut cursor = span.cd_start;
        for _ in 0..span.count {
            let rec = parse_cd_record(bytes, cursor, span.cd_end)?;
            let name = match std::str::from_utf8(rec.name_bytes) {
                Ok(valid) => Cow::Borrowed(valid),
                Err(_) => {
                    let exact_len = exact_utf8_lossy_len(rec.name_bytes);
                    ensure_working_budget(
                        *working_bytes,
                        cd_heap_bytes.saturating_add(exact_len as u64),
                        max_working_bytes,
                    )?;
                    let owned =
                        decode_utf8_lossy_exact(rec.name_bytes, exact_len, max_working_bytes)?;
                    cd_heap_bytes = cd_heap_bytes.saturating_add(owned.capacity() as u64);
                    ensure_working_budget(*working_bytes, cd_heap_bytes, max_working_bytes)?;
                    Cow::Owned(owned)
                }
            };
            entries.push(EntryMeta {
                name,
                method: rec.method,
                flags: rec.flags,
                crc32: rec.crc32,
                compressed_size: rec.compressed_size,
                uncompressed_size: rec.uncompressed_size,
                local_header_offset: rec.local_header_offset,
            });
            cursor = rec.next_cursor;
        }
        if cursor != span.cd_end {
            return Err(Error::BadCentralDirectory(
                "central directory size mismatch",
            ));
        }
        charge_working_budget(working_bytes, cd_heap_bytes, max_working_bytes)?;
        Ok((
            ZipArchive {
                data: bytes,
                entries,
            },
            cd_heap_bytes,
        ))
    }

    /// Number of central-directory entries in the archive.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the archive contains zero central-directory entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up a central-directory entry by zero-based archive ordinal.
    pub fn entry_at(&self, index: usize) -> Option<&EntryMeta<'a>> {
        self.entries.get(index)
    }

    /// Iterate over central-directory entries in archive order.
    pub fn entries(&self) -> impl Iterator<Item = &EntryMeta<'a>> {
        self.entries.iter()
    }

    /// Look up an entry by exact name.
    pub fn entry(&self, name: &str) -> Option<&EntryMeta<'a>> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Read (and inflate, if needed) an entry by name under [`Limits::DEFAULT`],
    /// verifying its IEEE 802.3 CRC-32 checksum.
    pub fn read(&self, name: &str) -> Result<EntryData<'a>, Error> {
        self.read_with_limits(name, Limits::DEFAULT)
    }

    /// Read (and inflate, if needed) an entry by name under custom [`Limits`],
    /// verifying its IEEE 802.3 CRC-32 checksum.
    pub fn read_with_limits(&self, name: &str, limits: Limits) -> Result<EntryData<'a>, Error> {
        let meta = self
            .entry(name)
            .ok_or_else(|| Error::EntryNotFound(name.to_string()))?;
        self.read_entry_with_limits(meta, limits)
    }

    /// Read (and inflate, if needed) an entry by metadata under
    /// [`Limits::DEFAULT`], verifying its IEEE 802.3 CRC-32 checksum.
    pub fn read_entry(&self, meta: &EntryMeta<'_>) -> Result<EntryData<'a>, Error> {
        self.read_entry_with_limits(meta, Limits::DEFAULT)
    }

    /// Read (and inflate, if needed) an entry by metadata under custom
    /// [`Limits`], verifying its IEEE 802.3 CRC-32 checksum against
    /// `meta.crc32`.
    pub fn read_entry_with_limits(
        &self,
        meta: &EntryMeta<'_>,
        limits: Limits,
    ) -> Result<EntryData<'a>, Error> {
        let mut working_bytes = 0u64;
        let (data, _) =
            self.read_entry_with_working_budget(meta, limits, &mut working_bytes, u64::MAX)?;
        Ok(data)
    }

    /// Read (and inflate, if needed) an entry under both payload [`Limits`] and
    /// a live `working_bytes` / `max_working_bytes` heap ceiling, preflighting
    /// `Box<InflateState>` and the inflated output buffer *before* allocating.
    ///
    /// Returns `(entry_data, retained_heap_bytes)` (`0` for
    /// [`EntryData::Borrowed`], `len + ARC_SLICE_OVERHEAD_BYTES` for
    /// [`EntryData::Owned`]).
    pub(crate) fn read_entry_with_working_budget(
        &self,
        meta: &EntryMeta<'_>,
        limits: Limits,
        working_bytes: &mut u64,
        max_working_bytes: u64,
    ) -> Result<(EntryData<'a>, u64), Error> {
        let cur_wb = *working_bytes;
        if meta.flags & FLAG_ENCRYPTED != 0 {
            return Err(Error::Encrypted {
                name: err_name_bounded(meta.name.as_ref(), cur_wb, max_working_bytes)?,
            });
        }
        if meta.method != METHOD_STORED && meta.method != METHOD_DEFLATE {
            return Err(Error::UnsupportedMethod {
                name: err_name_bounded(meta.name.as_ref(), cur_wb, max_working_bytes)?,
                method: meta.method,
            });
        }
        if meta.uncompressed_size > limits.max_entry_bytes
            || meta.uncompressed_size > limits.max_total_bytes
        {
            return Err(Error::EntryTooLarge {
                name: err_name_bounded(meta.name.as_ref(), cur_wb, max_working_bytes)?,
            });
        }

        let range = self.entry_data_range_with_working_budget(meta, cur_wb, max_working_bytes)?;
        let data = self.data.get(range).ok_or(Error::Truncated {
            context: "entry data",
        })?;

        match meta.method {
            METHOD_STORED => {
                if meta.compressed_size != meta.uncompressed_size {
                    return Err(Error::BadCentralDirectory(
                        "stored entry compressed and uncompressed sizes differ",
                    ));
                }
                let actual = crc32_ieee(data);
                if actual != meta.crc32 {
                    return Err(Error::CrcMismatch {
                        name: err_name_bounded(meta.name.as_ref(), cur_wb, max_working_bytes)?,
                        expected: meta.crc32,
                        actual,
                    });
                }
                Ok((EntryData::Borrowed(data), 0))
            }
            METHOD_DEFLATE => {
                if (meta.compressed_size == 0 && meta.uncompressed_size > 0)
                    || meta.uncompressed_size
                        > meta
                            .compressed_size
                            .saturating_mul(MAX_DEFLATE_RATIO)
                            .saturating_add(DEFLATE_RATIO_SLACK)
                {
                    return Err(inflate_err_bounded(
                        meta.name.as_ref(),
                        "exceeds RFC 1951 maximum DEFLATE ratio",
                        cur_wb,
                        max_working_bytes,
                    ));
                }
                let Ok(limit) = usize::try_from(meta.uncompressed_size) else {
                    return Err(Error::EntryTooLarge {
                        name: err_name_bounded(meta.name.as_ref(), cur_wb, max_working_bytes)?,
                    });
                };
                let inflate_state_bytes =
                    std::mem::size_of::<miniz_oxide::inflate::stream::InflateState>() as u64;
                let retained_arc_bytes = meta
                    .uncompressed_size
                    .saturating_add(ARC_SLICE_OVERHEAD_BYTES);
                // Phase 1 holds `Box<InflateState>` + exact `Vec<u8>` (`limit`);
                // after `drop(state)` inside `inflate_raw_exact`, Phase 2
                // (`Arc::from(inflated)`) briefly holds both `inflated` (`limit`)
                // and `Arc<[u8]>` (`limit + ARC_SLICE_OVERHEAD_BYTES`).
                let phase1_peak = meta.uncompressed_size.saturating_add(inflate_state_bytes);
                let phase2_peak = meta
                    .uncompressed_size
                    .saturating_mul(2)
                    .saturating_add(ARC_SLICE_OVERHEAD_BYTES);
                let peak_deflate_bytes = phase1_peak.max(phase2_peak);
                ensure_working_budget(cur_wb, peak_deflate_bytes, max_working_bytes)?;

                let mut inflated = Vec::new();
                if limit > 0 {
                    inflated
                        .try_reserve_exact(limit)
                        .map_err(|_| working_budget_exceeded(max_working_bytes))?;
                    inflated.resize(limit, 0);
                }

                match inflate_raw_exact(data, &mut inflated) {
                    Ok(out_pos) => {
                        if out_pos != limit {
                            drop(inflated);
                            let mut msg = StackReasonBuf::new();
                            let _ = std::fmt::Write::write_fmt(
                                &mut msg,
                                format_args!(
                                    "inflated size {out_pos} != CD {}",
                                    meta.uncompressed_size
                                ),
                            );
                            return Err(inflate_err_bounded(
                                meta.name.as_ref(),
                                msg.as_str(),
                                cur_wb,
                                max_working_bytes,
                            ));
                        }
                    }
                    Err(reason) => {
                        drop(inflated);
                        return Err(inflate_err_bounded(
                            meta.name.as_ref(),
                            reason,
                            cur_wb,
                            max_working_bytes,
                        ));
                    }
                }

                let actual = crc32_ieee(&inflated);
                if actual != meta.crc32 {
                    drop(inflated);
                    return Err(Error::CrcMismatch {
                        name: err_name_bounded(meta.name.as_ref(), cur_wb, max_working_bytes)?,
                        expected: meta.crc32,
                        actual,
                    });
                }
                charge_working_budget(working_bytes, retained_arc_bytes, max_working_bytes)?;
                Ok((EntryData::Owned(Arc::from(inflated)), retained_arc_bytes))
            }
            method => Err(Error::UnsupportedMethod {
                name: err_name_bounded(meta.name.as_ref(), cur_wb, max_working_bytes)?,
                method,
            }),
        }
    }

    /// Classify how the entry's data is stored; computes the absolute data
    /// offset for STORED entries by consulting the local file header.
    pub fn entry_compression(&self, meta: &EntryMeta<'_>) -> Result<Compression, Error> {
        self.entry_compression_with_working_budget(meta, 0, u64::MAX)
    }

    /// Bounded variant of [`Self::entry_compression`] preflighting any error
    /// diagnostic `String` allocations against `max_working_bytes`.
    pub(crate) fn entry_compression_with_working_budget(
        &self,
        meta: &EntryMeta<'_>,
        working_bytes: u64,
        max_working_bytes: u64,
    ) -> Result<Compression, Error> {
        match meta.method {
            METHOD_STORED => {
                let range = self.entry_data_range_with_working_budget(
                    meta,
                    working_bytes,
                    max_working_bytes,
                )?;
                Ok(Compression::Stored {
                    data_offset: range.start as u64,
                })
            }
            METHOD_DEFLATE => Ok(Compression::Deflated),
            method => Err(Error::UnsupportedMethod {
                name: err_name_bounded(meta.name.as_ref(), working_bytes, max_working_bytes)?,
                method,
            }),
        }
    }

    /// Read or stream-inflate up to `max_bytes` from the start of `meta`
    /// without allocating the full uncompressed entry, computing full-entry
    /// CRC-32, or charging [`Limits`].
    ///
    /// Used by `pkg_modules` to sniff 8–12 byte `.abc` / `.hbc` magic headers
    /// in `O(1)` heap memory (`Box<InflateState>`, safe on `256 KiB` stacks)
    /// without failing on oversized non-bytecode media/asset entries.
    pub(crate) fn peek_entry_prefix_with_working_budget(
        &self,
        meta: &EntryMeta<'_>,
        max_bytes: usize,
        working_bytes: u64,
        max_working_bytes: u64,
    ) -> Result<Vec<u8>, Error> {
        if meta.flags & FLAG_ENCRYPTED != 0 {
            return Err(Error::Encrypted {
                name: err_name_bounded(meta.name.as_ref(), working_bytes, max_working_bytes)?,
            });
        }
        if meta.method != METHOD_STORED && meta.method != METHOD_DEFLATE {
            return Err(Error::UnsupportedMethod {
                name: err_name_bounded(meta.name.as_ref(), working_bytes, max_working_bytes)?,
                method: meta.method,
            });
        }

        let range =
            self.entry_data_range_with_working_budget(meta, working_bytes, max_working_bytes)?;
        let data = self.data.get(range).ok_or(Error::Truncated {
            context: "entry data",
        })?;

        match meta.method {
            METHOD_STORED => {
                if meta.compressed_size != meta.uncompressed_size {
                    return Err(Error::BadCentralDirectory(
                        "stored entry compressed and uncompressed sizes differ",
                    ));
                }
                if meta.uncompressed_size == 0 || max_bytes == 0 {
                    return Ok(Vec::new());
                }
                let take = data.len().min(max_bytes);
                ensure_working_budget(working_bytes, take as u64, max_working_bytes)?;
                Ok(data[..take].to_vec())
            }
            METHOD_DEFLATE => {
                if meta.compressed_size == 0 && meta.uncompressed_size > 0 {
                    return Err(inflate_err_bounded(
                        meta.name.as_ref(),
                        "empty deflate stream for non-empty entry",
                        working_bytes,
                        max_working_bytes,
                    ));
                }
                if meta.uncompressed_size == 0 || max_bytes == 0 {
                    return Ok(Vec::new());
                }
                let target =
                    usize::try_from(meta.uncompressed_size).map_or(max_bytes, |u| u.min(max_bytes));
                let inflate_state_bytes =
                    std::mem::size_of::<miniz_oxide::inflate::stream::InflateState>() as u64;
                ensure_working_budget(
                    working_bytes,
                    (target as u64).saturating_add(inflate_state_bytes),
                    max_working_bytes,
                )?;
                let mut out = vec![0u8; target];
                let mut written = 0usize;
                let mut in_pos = 0usize;
                let mut state = miniz_oxide::inflate::stream::InflateState::new_boxed(
                    miniz_oxide::DataFormat::Raw,
                );
                const IN_CHUNK: usize = 4096;
                const MAX_SYNC_SCAN_BYTES: usize = 64 * 1024;

                while written < target {
                    if written == 0 && in_pos >= MAX_SYNC_SCAN_BYTES {
                        break;
                    }
                    let remaining_in = data.len().saturating_sub(in_pos);
                    let chunk_len = remaining_in.min(IN_CHUNK);
                    let chunk = &data[in_pos..in_pos + chunk_len];
                    let flush = if chunk.is_empty() {
                        miniz_oxide::MZFlush::Finish
                    } else {
                        miniz_oxide::MZFlush::None
                    };
                    let res = miniz_oxide::inflate::stream::inflate(
                        &mut state,
                        chunk,
                        &mut out[written..],
                        flush,
                    );
                    in_pos += res.bytes_consumed;
                    written += res.bytes_written;
                    if written >= target {
                        break;
                    }
                    match res.status {
                        Ok(miniz_oxide::MZStatus::StreamEnd) => break,
                        Ok(miniz_oxide::MZStatus::Ok | miniz_oxide::MZStatus::NeedDict) => {
                            if res.bytes_consumed == 0 && res.bytes_written == 0 {
                                drop(state);
                                drop(out);
                                return Err(inflate_err_bounded(
                                    meta.name.as_ref(),
                                    "deflate stream stalled before prefix completed",
                                    working_bytes,
                                    max_working_bytes,
                                ));
                            }
                        }
                        Err(err) => {
                            drop(state);
                            drop(out);
                            return Err(inflate_err_bounded(
                                meta.name.as_ref(),
                                mz_error_reason(err),
                                working_bytes,
                                max_working_bytes,
                            ));
                        }
                    }
                }
                drop(state);
                out.truncate(written);
                Ok(out)
            }
            method => Err(Error::UnsupportedMethod {
                name: err_name_bounded(meta.name.as_ref(), working_bytes, max_working_bytes)?,
                method,
            }),
        }
    }

    /// Compute the entry data range from the local file header (whose
    /// name/extra lengths are authoritative and may differ from the CD
    /// record). The range may extend past the input; callers bounds-check at
    /// slice time and report `Truncated`.
    fn entry_data_range_with_working_budget(
        &self,
        meta: &EntryMeta<'_>,
        working_bytes: u64,
        max_working_bytes: u64,
    ) -> Result<Range<usize>, Error> {
        let too_large = || -> Result<Range<usize>, Error> {
            Err(Error::EntryTooLarge {
                name: err_name_bounded(meta.name.as_ref(), working_bytes, max_working_bytes)?,
            })
        };
        let Ok(local) = usize::try_from(meta.local_header_offset) else {
            return too_large();
        };
        let Some(fixed_end) = local.checked_add(LOCAL_HEADER_LEN) else {
            return too_large();
        };
        let header = self.data.get(local..fixed_end).ok_or(Error::Truncated {
            context: "local file header",
        })?;
        if header.get(..4) != Some(&LOCAL_SIG[..]) {
            return Err(Error::BadCentralDirectory(
                "local file header signature mismatch",
            ));
        }
        let name_len = read_u16(header, 26).ok_or(Error::Truncated {
            context: "local file header",
        })? as usize;
        let extra_len = read_u16(header, 28).ok_or(Error::Truncated {
            context: "local file header",
        })? as usize;
        let Some(data_start) = fixed_end
            .checked_add(name_len)
            .and_then(|n| n.checked_add(extra_len))
        else {
            return too_large();
        };
        let Ok(compressed) = usize::try_from(meta.compressed_size) else {
            return too_large();
        };
        let Some(data_end) = data_start.checked_add(compressed) else {
            return too_large();
        };
        Ok(data_start..data_end)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{EntryData, crc32_ieee};

    #[test]
    fn crc32_ieee_matches_standard_vectors() {
        assert_eq!(crc32_ieee(b""), 0x0000_0000);
        assert_eq!(crc32_ieee(b"a"), 0xE8B7_BE43);
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn entry_data_into_arc_zero_copy_for_owned_and_copies_borrowed() {
        let owned_buf: Arc<[u8]> = Arc::from(&b"deflated abc payload"[..]);
        let ptr_before = owned_buf.as_ptr();
        let arc = EntryData::Owned(owned_buf).into_arc();
        assert!(std::ptr::eq(ptr_before, arc.as_ptr()));
        assert_eq!(Arc::strong_count(&arc), 1);
        assert_eq!(arc.as_ref(), b"deflated abc payload");

        let slice = &b"stored abc payload"[..];
        let borrowed_arc = EntryData::Borrowed(slice).into_arc();
        assert!(!std::ptr::eq(slice.as_ptr(), borrowed_arc.as_ptr()));
        assert_eq!(Arc::strong_count(&borrowed_arc), 1);
        assert_eq!(borrowed_arc.as_ref(), slice);
    }

    #[test]
    fn entry_data_partial_eq_compares_payload_bytes_across_borrowed_and_owned() {
        assert_eq!(
            EntryData::Borrowed(b"abc"),
            EntryData::Owned(Arc::from(&b"abc"[..]))
        );
        assert_eq!(
            EntryData::Owned(Arc::from(&b"abc"[..])),
            EntryData::Borrowed(b"abc")
        );
        assert_ne!(
            EntryData::Borrowed(b"abc"),
            EntryData::Owned(Arc::from(&b"abd"[..]))
        );
    }
}
