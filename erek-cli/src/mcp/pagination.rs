//! Bounded-item and UTF-8 char-safe bounded-byte pagination primitives for
//! `erek mcp` (`#148`).

use std::num::NonZeroUsize;

use serde::Serialize;

/// Default UTF-8 byte ceiling (`256 KiB`) per paginated MCP tool response.
pub const DEFAULT_MAX_BYTES: usize = 256 * 1024;

/// Minimum clamped `max_bytes` value (`1 KiB`).
pub const MIN_MAX_BYTES: usize = 1024;

/// Maximum clamped `max_bytes` value (`2 MiB`).
pub const MAX_MAX_BYTES: usize = 2 * 1024 * 1024;

/// Default item limit for general collection pagination (`200`).
pub(crate) const DEFAULT_PAGE_LIMIT: usize = 200;

/// Maximum item limit for general collection pagination (`2,000`).
pub(crate) const MAX_PAGE_LIMIT: usize = 2_000;

/// Default anchor limit for `erek_decompile` (`500`).
pub(crate) const DEFAULT_ANCHOR_LIMIT: usize = 500;

/// Maximum anchor limit for `erek_decompile` (`5,000`).
pub(crate) const MAX_ANCHOR_LIMIT: usize = 5_000;

/// Default basic-block limit for `erek_inspect_ir` (`64`).
pub(crate) const DEFAULT_BLOCK_LIMIT: usize = 64;

/// Maximum basic-block limit for `erek_inspect_ir` (`512`).
pub(crate) const MAX_BLOCK_LIMIT: usize = 512;

/// Default instruction limit per page for `erek_inspect_ir` (`2,000`).
pub(crate) const DEFAULT_INST_LIMIT: usize = 2_000;

/// Maximum instruction limit per page for `erek_inspect_ir` (`10,000`).
pub(crate) const MAX_INST_LIMIT: usize = 10_000;

/// Default initial finding page limit for `erek_taint_scan` / `erek_job` (`100`).
pub(crate) const DEFAULT_FINDING_LIMIT: usize = 100;

/// Maximum finding page limit for `erek_taint_scan` / `erek_job` (`2,000`).
pub(crate) const MAX_FINDING_LIMIT: usize = 2_000;

/// Maximum UTF-8 byte length of an individual `StringConst` search hit preview.
pub(crate) const MAX_STRING_PREVIEW_BYTES: usize = 256;

/// Clamp caller-supplied `max_bytes` to `[1024, 2 MiB]`, defaulting to `256 KiB`.
#[must_use]
#[inline]
pub(crate) fn clamp_max_bytes(raw: Option<usize>) -> usize {
    raw.unwrap_or(DEFAULT_MAX_BYTES)
        .clamp(MIN_MAX_BYTES, MAX_MAX_BYTES)
}

/// Clamp caller-supplied `limit` (where `0` is explicitly permitted, such as
/// `anchor_limit: 0`) to `[0, max_limit]`, defaulting to `default_limit`.
#[must_use]
#[inline]
pub(crate) fn clamp_limit(raw: Option<usize>, default_limit: usize, max_limit: usize) -> usize {
    raw.unwrap_or(default_limit).min(max_limit)
}

/// Clamp a strictly positive (`NonZeroUsize`, `>= 1`) item limit to
/// `[1, max_limit]`, defaulting to `default_limit`.
#[must_use]
#[inline]
pub(crate) fn clamp_nonzero_limit(
    raw: Option<NonZeroUsize>,
    default_limit: usize,
    max_limit: usize,
) -> usize {
    raw.map_or(default_limit, NonZeroUsize::get).min(max_limit)
}

/// Largest valid UTF-8 char boundary in `s` that is `<= index` (MSRV `1.88`-safe).
#[must_use]
#[inline]
pub(crate) fn floor_char_boundary(s: &str, index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    let mut i = index;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Smallest valid UTF-8 char boundary in `s` that is `>= index` (MSRV `1.88`-safe).
#[must_use]
#[inline]
pub(crate) fn ceil_char_boundary(s: &str, index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    let mut i = index;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Exact number of UTF-8 bytes emitted by `serde_json` for a single `char`
/// inside a JSON string literal (excluding the outer `"` quotes).
#[must_use]
#[inline]
const fn json_escaped_char_len(ch: char) -> usize {
    match ch {
        '"' | '\\' | '\x08' | '\x0c' | '\n' | '\r' | '\t' => 2,
        '\x00'..='\x1f' => 6,
        _ => ch.len_utf8(),
    }
}

/// UTF-8 char-safe text window page returned by `erek_decompile`.
#[derive(Clone, Debug)]
pub(crate) struct Utf8TextPage {
    pub text_slice: String,
    pub text_byte_offset: usize,
    pub text_byte_len: usize,
    pub total_text_bytes: usize,
    pub next_byte_offset: Option<usize>,
    pub text_truncated: bool,
}

/// Extract a UTF-8 char-boundary-aligned window from `text` starting at
/// `floor_char_boundary(text, requested_offset)` whose JSON-escaped string body
/// (excluding the surrounding `""` already counted in the shell envelope) takes
/// at most `max_json_content_bytes` UTF-8 bytes, while always guaranteeing at
/// least 1 Unicode scalar value of forward progress when `requested_offset < text.len()`.
#[must_use]
pub(crate) fn slice_utf8_window_json_bounded(
    text: &str,
    requested_offset: usize,
    max_json_content_bytes: usize,
) -> Utf8TextPage {
    let total = text.len();
    if requested_offset >= total {
        return Utf8TextPage {
            text_slice: String::new(),
            text_byte_offset: total,
            text_byte_len: 0,
            total_text_bytes: total,
            next_byte_offset: None,
            text_truncated: false,
        };
    }
    let start = floor_char_boundary(text, requested_offset);
    let mut used_json_bytes = 0usize;
    let mut end = start;
    for (rel_off, ch) in text[start..].char_indices() {
        let ch_json = json_escaped_char_len(ch);
        if used_json_bytes.saturating_add(ch_json) > max_json_content_bytes {
            if rel_off == 0 {
                end = start + ch.len_utf8();
            }
            break;
        }
        used_json_bytes += ch_json;
        end = start + rel_off + ch.len_utf8();
    }
    let slice = text[start..end].to_owned();
    let len = slice.len();
    let has_more = end < total;
    Utf8TextPage {
        text_slice: slice,
        text_byte_offset: start,
        text_byte_len: len,
        total_text_bytes: total,
        next_byte_offset: has_more.then_some(end),
        text_truncated: has_more,
    }
}

/// Build a bounded UTF-8 char-safe preview of a potentially huge string literal
/// (e.g. a `1 MiB` constant-pool string in `erek_search`), keeping any matched
/// substring visible inside the preview window.
#[must_use]
pub(crate) fn bound_string_preview(
    s: &str,
    needle: &str,
    max_preview_bytes: usize,
) -> (String, bool) {
    let cap = max_preview_bytes.max(16);
    if s.len() <= cap {
        return (s.to_owned(), false);
    }
    let match_pos = if needle.is_empty() {
        None
    } else if let Some(pos) = s.find(needle) {
        Some(pos)
    } else if needle.is_ascii() && s.is_ascii() {
        s.as_bytes()
            .windows(needle.len())
            .position(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
    } else if !needle.is_ascii() {
        let needle_lower = needle.to_lowercase();
        if !needle_lower.is_empty() {
            // Map lowercased match position conservatively only when byte lengths align,
            // falling back to prefix preview otherwise.
            let s_lower = s.to_lowercase();
            if s_lower.len() == s.len() {
                s_lower.find(&needle_lower)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let ellipsis_bytes = "…".len(); // 3 UTF-8 bytes
    if let Some(pos) = match_pos
        && pos.saturating_add(needle.len().min(cap / 2)) > cap.saturating_sub(ellipsis_bytes)
    {
        let usable = cap.saturating_sub(ellipsis_bytes * 2).max(8);
        let lead = if needle.len() >= usable {
            0
        } else {
            (usable - needle.len()) / 2
        };
        let win_start = ceil_char_boundary(s, pos.saturating_sub(lead));
        let win_end = floor_char_boundary(s, win_start.saturating_add(usable).min(s.len()));
        let mut out = String::with_capacity(win_end.saturating_sub(win_start) + ellipsis_bytes * 2);
        if win_start > 0 {
            out.push('…');
        }
        out.push_str(&s[win_start..win_end]);
        if win_end < s.len() {
            out.push('…');
        }
        return (out, true);
    }

    let cut = floor_char_boundary(s, cap.saturating_sub(ellipsis_bytes));
    let mut out = String::with_capacity(cut + ellipsis_bytes);
    out.push_str(&s[..cut]);
    out.push('…');
    (out, true)
}

struct ByteCounter(usize);

impl std::io::Write for ByteCounter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0 = self.0.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Measure the exact compact JSON UTF-8 byte length of `value` with zero heap
/// allocations.
#[must_use]
pub(crate) fn json_byte_len<T: Serialize>(value: &T) -> usize {
    let mut counter = ByteCounter(0);
    let _ = serde_json::to_writer(&mut counter, value);
    counter.0
}

/// Paginated sub-slice bounded simultaneously by item count and serialized JSON
/// byte budget.
#[derive(Clone, Debug)]
pub(crate) struct PaginatedItems<T> {
    pub items: Vec<T>,
    pub offset: usize,
    pub total: usize,
    pub next_offset: Option<usize>,
    pub truncated: bool,
}

/// Slice `items[offset..]` respecting both `limit` and `byte_budget` while
/// guaranteeing at least 1 item of forward progress whenever `offset < items.len()`
/// and `limit > 0`.
///
/// When `limit == 0`, returns `items: []`, `next_offset: None`, and
/// `truncated: offset < items.len()` (never emitting a `next_offset == Some(offset)`
/// infinite-loop cursor).
#[must_use]
pub(crate) fn paginate_slice<T: Clone + Serialize>(
    items: &[T],
    offset: usize,
    limit: usize,
    byte_budget: usize,
) -> PaginatedItems<T> {
    let total = items.len();
    if offset >= total {
        return PaginatedItems {
            items: Vec::new(),
            offset: total,
            total,
            next_offset: None,
            truncated: false,
        };
    }
    if limit == 0 {
        return PaginatedItems {
            items: Vec::new(),
            offset,
            total,
            next_offset: None,
            truncated: true,
        };
    }

    let end_cap = offset.saturating_add(limit).min(total);
    let mut out = Vec::with_capacity((end_cap - offset).min(64));
    let mut used = 2usize; // `[` and `]`
    let mut idx = offset;
    while idx < end_cap {
        let item_bytes = json_byte_len(&items[idx]);
        let sep = usize::from(!out.is_empty());
        let next_used = used.saturating_add(sep).saturating_add(item_bytes);
        if next_used > byte_budget && !out.is_empty() {
            break;
        }
        out.push(items[idx].clone());
        used = next_used;
        idx += 1;
        if used >= byte_budget {
            break;
        }
    }
    let has_more = idx < total;
    PaginatedItems {
        items: out,
        offset,
        total,
        next_offset: has_more.then_some(idx),
        truncated: has_more,
    }
}

/// Pack items from `items[..limit.min(items.len())]` strictly within
/// `byte_budget` without forcing an oversized first element (used for auxiliary
/// lists like `PaginatedSelection.matching_anchors` where `primary_anchor` is
/// already preserved).
#[must_use]
pub(crate) fn pack_prefix_strict_budget<T: Clone + Serialize>(
    items: &[T],
    limit: usize,
    byte_budget: usize,
) -> (Vec<T>, bool) {
    let total = items.len();
    if total == 0 {
        return (Vec::new(), false);
    }
    if limit == 0 || byte_budget <= 2 {
        return (Vec::new(), true);
    }
    let end_cap = limit.min(total);
    let mut out = Vec::with_capacity(end_cap.min(32));
    let mut used = 2usize;
    let mut idx = 0usize;
    while idx < end_cap {
        let item_bytes = json_byte_len(&items[idx]);
        let sep = usize::from(!out.is_empty());
        let next_used = used.saturating_add(sep).saturating_add(item_bytes);
        if next_used > byte_budget {
            break;
        }
        out.push(items[idx].clone());
        used = next_used;
        idx += 1;
    }
    let truncated = out.len() < total;
    (out, truncated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bound_string_preview_handles_end_match_huge_needle_unicode_and_case_insensitivity() {
        // 1. Match near the very end of a long multi-byte UTF-8 string stays visible and <= cap.
        let s_end = format!("{}TAIL_TOKEN_🚀", "前缀α_".repeat(80));
        let (p_end, cut_end) = bound_string_preview(&s_end, "TAIL_TOKEN_🚀", 64);
        assert!(cut_end);
        assert!(p_end.len() <= 64, "len={}: {p_end:?}", p_end.len());
        assert!(p_end.contains("TAIL_TOKEN_🚀"), "{p_end:?}");

        // 2. Needle longer than `cap / 2` (> 32 bytes when cap = 64) starts right at match without clipping start.
        let long_needle = "LONG_NEEDLE_0123456789_ABCDEFGHIJKLMNOP";
        let s_long_needle = format!("{}{long_needle}{}", "x".repeat(200), "y".repeat(200));
        let (p_ln, cut_ln) = bound_string_preview(&s_long_needle, long_needle, 64);
        assert!(cut_ln);
        assert!(p_ln.len() <= 64, "len={}", p_ln.len());
        assert!(p_ln.contains("LONG_NEEDLE_0123456789"), "{p_ln:?}");

        // 3. ASCII case-insensitive match deep in an ASCII string centers on match.
        let s_ci = format!("{}SecretApiKeyValue{}", "a".repeat(300), "b".repeat(300));
        let (p_ci, cut_ci) = bound_string_preview(&s_ci, "secretapikeyvalue", 64);
        assert!(cut_ci);
        assert!(p_ci.len() <= 64);
        assert!(p_ci.contains("SecretApiKeyValue"), "{p_ci:?}");

        // 4. Non-ASCII needle & non-ASCII haystack slices cleanly on UTF-8 char boundaries.
        let s_uni = format!(
            "{}目标鸿蒙密钥🚀{}",
            "甲乙丙".repeat(60),
            "丁戊己".repeat(60)
        );
        let (p_uni, cut_uni) = bound_string_preview(&s_uni, "目标鸿蒙密钥🚀", 64);
        assert!(cut_uni);
        assert!(p_uni.len() <= 64);
        assert!(p_uni.contains("目标鸿蒙密钥🚀"), "{p_uni:?}");
    }

    #[test]
    fn paginate_slice_single_oversized_item_progress_exact_boundary_and_zero_limit() {
        let items = vec![
            "alpha_oversized_first_element".to_owned(),
            "beta".to_owned(),
            "gamma".to_owned(),
        ];

        // Single oversized item at `offset` still advances by 1 (`next_offset = Some(1)`).
        let p_over = paginate_slice(&items, 0, 10, 8);
        assert_eq!(p_over.items, vec!["alpha_oversized_first_element"]);
        assert_eq!(p_over.next_offset, Some(1));
        assert!(p_over.truncated);

        // Exact byte-budget boundary fits `[ "beta", "gamma" ]` (2 + 6 + 1 + 7 = 16 bytes).
        let exact_budget = json_byte_len(&vec!["beta", "gamma"]);
        let p_exact = paginate_slice(&items, 1, 10, exact_budget);
        assert_eq!(p_exact.items, vec!["beta", "gamma"]);
        assert_eq!(p_exact.next_offset, None);
        assert!(!p_exact.truncated);

        // 1 byte below exact boundary drops `"gamma"` to next page.
        let p_minus_one = paginate_slice(&items, 1, 10, exact_budget - 1);
        assert_eq!(p_minus_one.items, vec!["beta"]);
        assert_eq!(p_minus_one.next_offset, Some(2));
        assert!(p_minus_one.truncated);

        // `limit == 0` returns `next_offset: None` (no infinite-loop cursor) with `truncated: true`.
        let p_zero = paginate_slice(&items, 0, 0, 1024);
        assert!(p_zero.items.is_empty());
        assert_eq!(p_zero.next_offset, None);
        assert!(p_zero.truncated);
    }

    #[test]
    fn slice_utf8_window_json_bounded_accounts_for_escapes_and_emoji_exactly() {
        let text = "line1\n\"quoted\"\\\x07\t你好🚀🎉end\n".repeat(12);
        let budget = 45usize;
        let mut cur = 0usize;
        let mut rebuilt = String::new();
        let mut pages = 0usize;

        loop {
            let page = slice_utf8_window_json_bounded(&text, cur, budget);
            // Escaped JSON string length excluding outer `""` must never exceed `budget`.
            let escaped_content_bytes = json_byte_len(&page.text_slice).saturating_sub(2);
            assert!(
                escaped_content_bytes <= budget,
                "escaped_content_bytes={escaped_content_bytes} > budget={budget} for {:?}",
                page.text_slice
            );
            rebuilt.push_str(&page.text_slice);
            pages += 1;
            match page.next_byte_offset {
                Some(next) => {
                    assert!(next > cur);
                    assert!(page.text_truncated);
                    cur = next;
                }
                None => {
                    assert!(!page.text_truncated);
                    break;
                }
            }
        }
        assert!(pages > 5);
        assert_eq!(rebuilt, text);

        // Zero budget still guarantees 1 codepoint (`'🚀'`, 4 UTF-8 bytes) of progress!
        let tiny = slice_utf8_window_json_bounded("🚀!", 0, 0);
        assert_eq!(tiny.text_slice, "🚀");
        assert_eq!(tiny.next_byte_offset, Some(4));
        assert!(tiny.text_truncated);
    }
}
