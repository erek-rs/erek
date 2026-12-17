//! Auto-detected bounded dual framing (`\n`-delimited JSON-RPC and LSP
//! `Content-Length: <N>\r\n\r\n<body>`) for `erek mcp` (`#148`).
//!
//! Enforces [`MAX_INCOMING_FRAME_BYTES`] (`16 MiB`) prior to allocation on both
//! framing styles and caps header line count and header line byte length:
//! - Oversized `\n`-delimited lines drain cleanly to the next newline and emit
//!   an in-stream JSON-RPC `-32700` error frame without dropping open session
//!   snapshots.
//! - Malformed or oversized `Content-Length` headers/bodies terminate `serve_io`
//!   with [`CliError::Tool`] (exit code `2`) because stream framing
//!   synchronization cannot be recovered past an invalid length-prefixed header.
//! - `BrokenPipe` on `writer` is treated as clean completion (`Ok(())`, exit `0`).

use std::io::{BufRead, ErrorKind, Write};
use std::num::IntErrorKind;

use crate::CliError;

/// Hard upper bound (`16 MiB`) on any single incoming JSON-RPC request frame.
pub const MAX_INCOMING_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of header lines permitted in a single `Content-Length` block.
const MAX_HEADER_LINES: usize = 16;

/// Maximum UTF-8/ASCII bytes permitted in a single header line.
const MAX_HEADER_LINE_BYTES: usize = 8 * 1024;

/// Initial scratch capacity (`4 KiB`) for incoming line/header buffering.
pub(crate) const INITIAL_SCRATCH_CAP: usize = 4096;

/// Maximum scratch capacity (`64 KiB`) retained across frames after a large read.
const SCRATCH_RETAIN_CAP: usize = 64 * 1024;

/// Maximum initial `Vec` reservation (`64 KiB`) before streaming a declared
/// `Content-Length` payload so unbacked headers never trigger multi-MiB upfront
/// allocations before bytes actually arrive on the pipe.
const INITIAL_BODY_RESERVE_CAP: usize = 64 * 1024;

/// Maximum JSON `{` / `[` nesting depth accepted before `serde_json` parsing so
/// adversarial frames remain safe even on `256 KiB` stacks.
pub(crate) const MAX_JSON_NESTING_DEPTH: usize = 64;

/// Wire framing style auto-detected per incoming message and echoed on reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameStyle {
    /// MCP newline-delimited JSON-RPC (`<compact-json>\n`).
    Line,
    /// LSP-style `Content-Length: <N>\r\n\r\n<body-bytes>`.
    ContentLength,
}

/// Result of reading the next incoming frame from the transport stream.
#[derive(Debug)]
pub(crate) enum IncomingFrame {
    /// Clean EOF reached before any frame bytes began.
    Eof,
    /// A `\n`-delimited line exceeded [`MAX_INCOMING_FRAME_BYTES`] and was
    /// drained through `\n` (or EOF) without allocating so `serve_io` can reply
    /// with a JSON-RPC error frame and keep the session alive.
    OversizedLine,
    /// Complete bounded request payload paired with its detected framing mode.
    Message { style: FrameStyle, payload: Vec<u8> },
}

/// Outcome of writing an outgoing JSON-RPC response frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WriteOutcome {
    /// Frame written and flushed.
    Written,
    /// Downstream peer closed the read end of `stdout` (`EPIPE` / `BrokenPipe`).
    BrokenPipe,
}

enum BoundedLine {
    Eof,
    Line,
    TooLong,
}

fn drain_until_newline_or_eof<R: BufRead>(reader: &mut R, context: &str) -> Result<(), CliError> {
    loop {
        let available = match reader.fill_buf() {
            Ok(slice) => slice,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(CliError::Tool(format!("failed reading {context}: {e}"))),
        };
        if available.is_empty() {
            return Ok(());
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            reader.consume(nl_pos + 1);
            return Ok(());
        }
        let chunk_len = available.len();
        reader.consume(chunk_len);
    }
}

/// Read up to `max_bytes` (excluding the terminating `\n`) into `buf`.
/// When a line exceeds `max_bytes`, drains through `\n` (or EOF) without growing
/// `buf` past the cap and returns [`BoundedLine::TooLong`].
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
    buf: &mut Vec<u8>,
    context: &str,
) -> Result<BoundedLine, CliError> {
    buf.clear();
    loop {
        let available = match reader.fill_buf() {
            Ok(slice) => slice,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(CliError::Tool(format!("failed reading {context}: {e}"))),
        };
        if available.is_empty() {
            return if buf.is_empty() {
                Ok(BoundedLine::Eof)
            } else {
                Ok(BoundedLine::Line)
            };
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let line_len = buf.len().saturating_add(nl_pos);
            if line_len > max_bytes {
                reader.consume(nl_pos + 1);
                buf.clear();
                return Ok(BoundedLine::TooLong);
            }
            buf.extend_from_slice(&available[..=nl_pos]);
            reader.consume(nl_pos + 1);
            return Ok(BoundedLine::Line);
        }
        let chunk_len = available.len();
        if buf.len().saturating_add(chunk_len) > max_bytes {
            reader.consume(chunk_len);
            buf.clear();
            drain_until_newline_or_eof(reader, context)?;
            return Ok(BoundedLine::TooLong);
        }
        buf.extend_from_slice(available);
        reader.consume(chunk_len);
    }
}

fn maybe_shrink_scratch(scratch: &mut Vec<u8>) {
    if scratch.capacity() > SCRATCH_RETAIN_CAP {
        *scratch = Vec::with_capacity(INITIAL_SCRATCH_CAP);
    } else {
        scratch.clear();
    }
}

fn trim_crlf_len(line: &[u8]) -> usize {
    let mut end = line.len();
    if end > 0 && line[end - 1] == b'\n' {
        end -= 1;
    }
    if end > 0 && line[end - 1] == b'\r' {
        end -= 1;
    }
    end
}

fn trim_crlf(line: &[u8]) -> &[u8] {
    &line[..trim_crlf_len(line)]
}

fn trim_ascii_ws(bytes: &[u8]) -> &[u8] {
    let mut start = 0usize;
    let mut end = bytes.len();
    while start < end && bytes[start].is_ascii_whitespace() {
        start += 1;
    }
    while end > start && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    &bytes[start..end]
}

fn starts_with_ignore_ascii_case(haystack: &[u8], prefix: &[u8]) -> bool {
    haystack.len() >= prefix.len() && haystack[..prefix.len()].eq_ignore_ascii_case(prefix)
}

fn is_header_start(trimmed_line: &[u8]) -> bool {
    starts_with_ignore_ascii_case(trimmed_line, b"content-length:")
        || starts_with_ignore_ascii_case(trimmed_line, b"content-type:")
}

fn parse_header_line(raw_line: &[u8], content_length: &mut Option<usize>) -> Result<(), CliError> {
    if raw_line.len() > MAX_HEADER_LINE_BYTES {
        return Err(CliError::Tool(format!(
            "MCP header line exceeds maximum length ({MAX_HEADER_LINE_BYTES} bytes)"
        )));
    }
    let Some(colon) = raw_line.iter().position(|&b| b == b':') else {
        return Err(CliError::Tool(
            "malformed MCP header line (missing ':')".to_string(),
        ));
    };
    let name = trim_ascii_ws(&raw_line[..colon]);
    if name.is_empty()
        || !name
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_')
    {
        return Err(CliError::Tool(
            "malformed MCP header line (invalid header field name)".to_string(),
        ));
    }
    let value = trim_ascii_ws(&raw_line[colon + 1..]);
    if name.eq_ignore_ascii_case(b"content-length") {
        if content_length.is_some() {
            return Err(CliError::Tool(
                "duplicate Content-Length header in MCP frame".to_string(),
            ));
        }
        if value.is_empty() || !value.iter().all(u8::is_ascii_digit) {
            let shown = String::from_utf8_lossy(value);
            return Err(CliError::Tool(format!(
                "invalid Content-Length header value {shown:?}"
            )));
        }
        let text = std::str::from_utf8(value)
            .map_err(|_| CliError::Tool("non-UTF-8 Content-Length header value".to_string()))?;
        let parsed = match text.parse::<u128>() {
            Ok(v) => v,
            Err(e) if *e.kind() == IntErrorKind::PosOverflow => u128::MAX,
            Err(_) => {
                return Err(CliError::Tool(format!(
                    "invalid Content-Length header value {text:?}"
                )));
            }
        };
        if parsed > MAX_INCOMING_FRAME_BYTES as u128 {
            return Err(CliError::Tool(format!(
                "Content-Length {text} exceeds maximum incoming frame size ({MAX_INCOMING_FRAME_BYTES} bytes)"
            )));
        }
        *content_length = Some(parsed as usize);
    }
    Ok(())
}

/// Read the next auto-detected frame from `reader`, skipping blank lines
/// between frames and enforcing [`MAX_INCOMING_FRAME_BYTES`].
pub(crate) fn read_frame<R: BufRead>(
    reader: &mut R,
    scratch: &mut Vec<u8>,
) -> Result<IncomingFrame, CliError> {
    loop {
        match read_bounded_line(
            reader,
            MAX_INCOMING_FRAME_BYTES,
            scratch,
            "incoming MCP frame",
        )? {
            BoundedLine::Eof => {
                maybe_shrink_scratch(scratch);
                return Ok(IncomingFrame::Eof);
            }
            BoundedLine::TooLong => {
                maybe_shrink_scratch(scratch);
                return Ok(IncomingFrame::OversizedLine);
            }
            BoundedLine::Line => {}
        }

        let trimmed_len = trim_crlf_len(scratch);
        let no_crlf = &scratch[..trimmed_len];
        let trimmed = trim_ascii_ws(no_crlf);
        if trimmed.is_empty() {
            maybe_shrink_scratch(scratch);
            continue;
        }

        if !is_header_start(trimmed) {
            scratch.truncate(trimmed_len);
            let payload = std::mem::replace(scratch, Vec::with_capacity(INITIAL_SCRATCH_CAP));
            return Ok(IncomingFrame::Message {
                style: FrameStyle::Line,
                payload,
            });
        }

        let mut content_length: Option<usize> = None;
        parse_header_line(no_crlf, &mut content_length)?;

        let mut header_count = 1usize;
        loop {
            match read_bounded_line(reader, MAX_HEADER_LINE_BYTES, scratch, "MCP header line")? {
                BoundedLine::Eof => {
                    maybe_shrink_scratch(scratch);
                    return Err(CliError::Tool(
                        "unexpected EOF inside MCP Content-Length header block".to_string(),
                    ));
                }
                BoundedLine::TooLong => {
                    maybe_shrink_scratch(scratch);
                    return Err(CliError::Tool(format!(
                        "MCP header line exceeds maximum length ({MAX_HEADER_LINE_BYTES} bytes)"
                    )));
                }
                BoundedLine::Line => {}
            }
            let hdr_line = trim_crlf(scratch);
            if hdr_line.is_empty() {
                break;
            }
            header_count += 1;
            if header_count > MAX_HEADER_LINES {
                maybe_shrink_scratch(scratch);
                return Err(CliError::Tool(format!(
                    "MCP header block exceeds maximum header count ({MAX_HEADER_LINES})"
                )));
            }
            parse_header_line(hdr_line, &mut content_length)?;
        }
        maybe_shrink_scratch(scratch);

        let body_len = content_length.ok_or_else(|| {
            CliError::Tool("missing Content-Length header in MCP frame".to_string())
        })?;

        let mut payload = Vec::with_capacity(body_len.min(INITIAL_BODY_RESERVE_CAP));
        while payload.len() < body_len {
            let available = match reader.fill_buf() {
                Ok(slice) => slice,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(CliError::Tool(format!(
                        "failed reading MCP frame body: {e}"
                    )));
                }
            };
            if available.is_empty() {
                return Err(CliError::Tool(format!(
                    "unexpected EOF reading MCP frame body (expected {body_len} bytes, got {})",
                    payload.len()
                )));
            }
            let take = (body_len - payload.len()).min(available.len());
            payload.extend_from_slice(&available[..take]);
            reader.consume(take);
        }

        return Ok(IncomingFrame::Message {
            style: FrameStyle::ContentLength,
            payload,
        });
    }
}

/// Write a single JSON-RPC response message in `style` (`\n`-delimited or
/// `Content-Length`), flushing `writer` immediately.
pub(crate) fn write_frame<W: Write>(
    writer: &mut W,
    style: FrameStyle,
    response: &serde_json::Value,
) -> Result<WriteOutcome, CliError> {
    let body = serde_json::to_vec(response)
        .map_err(|e| CliError::Tool(format!("failed serializing MCP response: {e}")))?;
    let io_res = match style {
        FrameStyle::Line => writer
            .write_all(&body)
            .and_then(|()| writer.write_all(b"\n"))
            .and_then(|()| writer.flush()),
        FrameStyle::ContentLength => write!(writer, "Content-Length: {}\r\n\r\n", body.len())
            .and_then(|()| writer.write_all(&body))
            .and_then(|()| writer.flush()),
    };
    match io_res {
        Ok(()) => Ok(WriteOutcome::Written),
        Err(e) if e.kind() == ErrorKind::BrokenPipe => Ok(WriteOutcome::BrokenPipe),
        Err(e) => Err(CliError::Tool(format!("failed writing MCP response: {e}"))),
    }
}

/// Linear, zero-recursion structural pre-check ensuring `{` / `[` nesting never
/// exceeds `max_depth` before invoking `serde_json::from_slice`.
pub(crate) fn check_json_nesting_depth(bytes: &[u8], max_depth: usize) -> bool {
    let mut in_string = false;
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' {
                i = i.saturating_add(2);
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth += 1;
                if depth > max_depth {
                    return false;
                }
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
        i += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn check_json_nesting_depth_exact_boundary_and_escaped_strings() {
        let mut ok_64 = Vec::new();
        ok_64.extend(std::iter::repeat_n(b'[', 64));
        ok_64.extend_from_slice(br#""\\\"[[[{{{}}}]]]\\\"""#);
        ok_64.extend(std::iter::repeat_n(b']', 64));
        assert!(check_json_nesting_depth(&ok_64, MAX_JSON_NESTING_DEPTH));

        let mut too_deep_65 = Vec::new();
        too_deep_65.extend(std::iter::repeat_n(b'{', 65));
        too_deep_65.extend(std::iter::repeat_n(b'}', 65));
        assert!(!check_json_nesting_depth(
            &too_deep_65,
            MAX_JSON_NESTING_DEPTH
        ));
    }

    #[test]
    fn content_length_rejects_plus_sign_non_digits_and_1tib_across_architectures() {
        for bad in [
            "Content-Length: +5\r\n\r\nhello",
            "Content-Length: -1\r\n\r\n",
            "Content-Length: \r\n\r\n",
            "Content-Length: 12abc\r\n\r\n",
        ] {
            let mut scratch = Vec::new();
            let err = read_frame(&mut Cursor::new(bad.as_bytes()), &mut scratch).unwrap_err();
            assert!(
                err.to_string().contains("invalid Content-Length"),
                "bad={bad:?} -> {err}"
            );
        }

        // `1 TiB` (`2^40`) and `> u128::MAX` both produce `"exceeds maximum incoming frame size"`
        // identically on 32-bit `i686` and 64-bit targets.
        for huge in [
            format!("Content-Length: {}\r\n\r\n{{}}", 1_099_511_627_776u64),
            "Content-Length: 999999999999999999999999999999999999999999\r\n\r\n{}".to_owned(),
        ] {
            let mut scratch = Vec::new();
            let err = read_frame(&mut Cursor::new(huge.as_bytes()), &mut scratch).unwrap_err();
            assert!(
                err.to_string()
                    .contains("exceeds maximum incoming frame size"),
                "huge={huge:?} -> {err}"
            );
        }
    }

    #[test]
    fn oversized_newline_frame_drains_and_recovers_next_frame_without_retaining_16mib() {
        let mut stream = vec![b'x'; MAX_INCOMING_FRAME_BYTES + 4096];
        stream.push(b'\n');
        stream.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}\n");

        let mut reader = Cursor::new(stream);
        let mut scratch = Vec::with_capacity(INITIAL_SCRATCH_CAP);

        let first = read_frame(&mut reader, &mut scratch).expect("oversized line recovers");
        assert!(matches!(first, IncomingFrame::OversizedLine));
        assert!(scratch.capacity() <= SCRATCH_RETAIN_CAP);

        let second = read_frame(&mut reader, &mut scratch).expect("next valid line");
        match second {
            IncomingFrame::Message { style, payload } => {
                assert_eq!(style, FrameStyle::Line);
                assert_eq!(
                    payload,
                    b"{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}"
                );
            }
            other => panic!("expected recovered Message, got {other:?}"),
        }
        assert!(matches!(
            read_frame(&mut reader, &mut scratch).unwrap(),
            IncomingFrame::Eof
        ));
    }
}
