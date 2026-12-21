//! Zero-`serde`, zero-recursion summary parser for OpenHarmony Stage
//! (`module.json`) and FA (`config.json`) module manifests.
//!
//! The scanner validates full RFC 8259 JSON syntax (plus an optional leading
//! UTF-8 BOM) using an explicit `Vec<Frame>` heap workstack (`O(1)` call stack,
//! zero panics), materializing only the keys and string values needed to
//! populate [`ManifestSummary`].

use std::borrow::Cow;

use crate::Error;
use crate::error::{charge_working_budget, ensure_working_budget, working_budget_exceeded};

/// Summary metadata extracted from a Stage `module.json` or FA `config.json`
/// manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestSummary {
    /// Logical module name (`module.name` in Stage `module.json`, or
    /// `module.distro.moduleName` in FA `config.json`).
    pub module_name: Option<String>,
    /// Module kind (`module.type` in Stage `module.json`, or
    /// `module.distro.moduleType` in FA `config.json`, such as `"entry"`,
    /// `"feature"`, `"shared"`, or `"har"`).
    pub module_type: Option<String>,
    /// `true` for a Stage-model `module.json` (`module` object without
    /// `module.distro`); `false` when `module.distro` (FA `config.json`) is
    /// present.
    pub is_stage_model: bool,
    /// Stage-model ArkTS execution/language mode (`module.arkTSMode`, such as
    /// `"static"`, `"dynamic"`, or `"hybrid"`). Always `None` for FA
    /// `config.json` manifests.
    pub arkts_mode: Option<String>,
    /// Stage-model module entry path (`module.srcEntry`, such as
    /// `"./ets/entryability/EntryAbility.ets"`). Always `None` for FA
    /// `config.json` manifests.
    pub src_entry: Option<String>,
    /// Stage-model static dependency module names collected from
    /// `module.staticDepModuleInfos` in deterministic encounter order
    /// (accepting direct string elements as well as `"moduleName"` string
    /// fields on object elements). Always empty for FA `config.json`
    /// manifests.
    pub static_dep_modules: Vec<String>,
}

impl ManifestSummary {
    /// Validate full RFC 8259 JSON syntax of a Stage `module.json` or FA
    /// `config.json` manifest and extract only its logical `module_name`
    /// while capping peak parser heap usage (`Frame` stack + string decode
    /// buffers) at `max_working_bytes` *before* allocating.
    ///
    /// Non-name fields (such as `module.staticDepModuleInfos` dependency
    /// arrays, `srcEntry`, `type`, and `arkTSMode`) are validated in place
    /// without materializing `String` or `Vec<String>` allocations.
    /// Returns `Ok(None)` when `raw` is malformed JSON or carries no
    /// non-empty module name, and `Err(Error::WorkingMemoryLimit { .. })` if
    /// parsing would exceed `max_working_bytes`.
    pub fn parse_module_name_bounded(
        raw: &[u8],
        max_working_bytes: u64,
    ) -> Result<Option<String>, Error> {
        Ok(scan_manifest(raw, true, max_working_bytes)?.and_then(|s| s.module_name))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjRole {
    Root,
    Module,
    Distro,
    StaticDepItem,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrayRole {
    StaticDepInfos,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FieldTarget {
    None,
    RootModule,
    ModuleName,
    ModuleType,
    ModuleArktsMode,
    ModuleSrcEntry,
    ModuleStaticDepInfos,
    ModuleDistro,
    DistroModuleName,
    DistroModuleType,
    StaticDepElement,
    StaticDepModuleName,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjStep {
    Start,
    NeedKey,
    NeedValue(FieldTarget),
    AfterValue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrayStep {
    Start,
    NeedValue,
    AfterValue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Frame {
    Object { role: ObjRole, step: ObjStep },
    Array { role: ArrayRole, step: ArrayStep },
}

fn skip_ws(raw: &[u8], mut pos: usize) -> usize {
    while let Some(&b) = raw.get(pos) {
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
            pos += 1;
        } else {
            break;
        }
    }
    pos
}

fn classify_field(role: ObjRole, key: &str) -> FieldTarget {
    match (role, key) {
        (ObjRole::Root, "module") => FieldTarget::RootModule,
        (ObjRole::Module, "name") => FieldTarget::ModuleName,
        (ObjRole::Module, "type") => FieldTarget::ModuleType,
        (ObjRole::Module, "arkTSMode") => FieldTarget::ModuleArktsMode,
        (ObjRole::Module, "srcEntry") => FieldTarget::ModuleSrcEntry,
        (ObjRole::Module, "staticDepModuleInfos") => FieldTarget::ModuleStaticDepInfos,
        (ObjRole::Module, "distro") => FieldTarget::ModuleDistro,
        (ObjRole::Distro, "moduleName") => FieldTarget::DistroModuleName,
        (ObjRole::Distro, "moduleType") => FieldTarget::DistroModuleType,
        (ObjRole::StaticDepItem, "moduleName") => FieldTarget::StaticDepModuleName,
        _ => FieldTarget::None,
    }
}

fn parse_hex4(raw: &[u8], pos: &mut usize) -> Option<u16> {
    let end = pos.checked_add(4)?;
    let digits = raw.get(*pos..end)?;
    let mut val = 0u16;
    for &d in digits {
        let nibble = match d {
            b'0'..=b'9' => d - b'0',
            b'a'..=b'f' => d - b'a' + 10,
            b'A'..=b'F' => d - b'A' + 10,
            _ => return None,
        };
        val = (val << 4) | u16::from(nibble);
    }
    *pos = end;
    Some(val)
}

fn decode_json_escape(raw: &[u8], pos: &mut usize) -> Option<char> {
    *pos += 1;
    let esc = *raw.get(*pos)?;
    *pos += 1;
    match esc {
        b'"' => Some('"'),
        b'\\' => Some('\\'),
        b'/' => Some('/'),
        b'b' => Some('\u{0008}'),
        b'f' => Some('\u{000C}'),
        b'n' => Some('\n'),
        b'r' => Some('\r'),
        b't' => Some('\t'),
        b'u' => {
            let u1 = parse_hex4(raw, pos)?;
            if (0xD800..=0xDBFF).contains(&u1) {
                let pair_sig_end = pos.checked_add(2)?;
                if raw.get(*pos..pair_sig_end) != Some(b"\\u") {
                    return None;
                }
                *pos = pair_sig_end;
                let u2 = parse_hex4(raw, pos)?;
                if !(0xDC00..=0xDFFF).contains(&u2) {
                    return None;
                }
                let cp = 0x10000 + (((u32::from(u1) - 0xD800) << 10) | (u32::from(u2) - 0xDC00));
                char::from_u32(cp)
            } else if (0xDC00..=0xDFFF).contains(&u1) {
                None
            } else {
                char::from_u32(u32::from(u1))
            }
        }
        _ => None,
    }
}

/// Validate an object key string in place and classify its [`FieldTarget`]
/// without heap allocation (longest matched key `"staticDepModuleInfos"` is
/// `20` UTF-8 bytes, decoded on a fixed `24`-byte stack buffer when escaped).
fn parse_key_target(
    text: &str,
    pos: &mut usize,
    role: ObjRole,
    name_only: bool,
) -> Option<FieldTarget> {
    const MAX_MATCHED_KEY_LEN: usize = 24;

    let raw = text.as_bytes();
    if raw.get(*pos) != Some(&b'"') {
        return None;
    }
    *pos += 1;
    let start = *pos;
    let mut run_start = start;
    let need_key = matches!(role, ObjRole::Root | ObjRole::Module | ObjRole::Distro)
        || (!name_only && role == ObjRole::StaticDepItem);
    let mut key_buf = [0u8; MAX_MATCHED_KEY_LEN];
    let mut key_len = 0usize;
    let mut has_escape = false;
    let mut key_overflow = false;

    while let Some(&b) = raw.get(*pos) {
        if b == b'"' {
            let end = *pos;
            *pos += 1;
            if !need_key {
                return Some(FieldTarget::None);
            }
            if !has_escape {
                return Some(classify_field(role, text.get(start..end)?));
            }
            let tail = text.get(run_start..end)?.as_bytes();
            if !key_overflow && key_len + tail.len() <= MAX_MATCHED_KEY_LEN {
                key_buf[key_len..key_len + tail.len()].copy_from_slice(tail);
                key_len += tail.len();
                let decoded_key = std::str::from_utf8(&key_buf[..key_len]).ok()?;
                return Some(classify_field(role, decoded_key));
            }
            return Some(FieldTarget::None);
        }
        if b < 0x20 {
            return None;
        }
        if b == b'\\' {
            let esc_pos = *pos;
            if need_key {
                has_escape = true;
                let prefix = text.get(run_start..esc_pos)?.as_bytes();
                if !key_overflow && key_len + prefix.len() <= MAX_MATCHED_KEY_LEN {
                    key_buf[key_len..key_len + prefix.len()].copy_from_slice(prefix);
                    key_len += prefix.len();
                } else {
                    key_overflow = true;
                }
            }
            let decoded = decode_json_escape(raw, pos)?;
            if need_key && !key_overflow {
                let mut ch_buf = [0u8; 4];
                let enc = decoded.encode_utf8(&mut ch_buf).as_bytes();
                if key_len + enc.len() <= MAX_MATCHED_KEY_LEN {
                    key_buf[key_len..key_len + enc.len()].copy_from_slice(enc);
                    key_len += enc.len();
                } else {
                    key_overflow = true;
                }
            }
            run_start = *pos;
            continue;
        }
        *pos += 1;
    }
    None
}

fn push_str_bounded(
    buf: &mut String,
    buf_charged: &mut u64,
    s: &str,
    base_working_bytes: u64,
    max_working_bytes: u64,
) -> Result<(), Error> {
    if s.is_empty() {
        return Ok(());
    }
    let rem_cap = buf.capacity() - buf.len();
    if rem_cap < s.len() {
        let needed_total_len = buf
            .len()
            .checked_add(s.len())
            .ok_or_else(|| working_budget_exceeded(max_working_bytes))?;
        // `current_working` includes `buf`'s existing `old_cap` (`*buf_charged`),
        // so preflighting `new_cap_bytes` on top of `current_working` covers the
        // transient `old_cap + new_cap` overlap during `realloc`.
        let current_working =
            ensure_working_budget(base_working_bytes, *buf_charged, max_working_bytes)?;
        ensure_working_budget(current_working, needed_total_len as u64, max_working_bytes)?;
        let avail_for_new_buf = max_working_bytes - current_working;
        let doubled = needed_total_len
            .max(buf.capacity().saturating_mul(2))
            .max(16);
        let target_cap = if (doubled as u64) > avail_for_new_buf {
            usize::try_from(avail_for_new_buf).unwrap_or(needed_total_len)
        } else {
            doubled
        };
        let add_exact = target_cap - buf.len();
        let new_cap_bytes = (buf.len() + add_exact) as u64;
        ensure_working_budget(current_working, new_cap_bytes, max_working_bytes)?;
        buf.try_reserve_exact(add_exact)
            .map_err(|_| working_budget_exceeded(max_working_bytes))?;
        let new_cap = buf.capacity() as u64;
        ensure_working_budget(base_working_bytes, new_cap, max_working_bytes)?;
        *buf_charged = new_cap;
    }
    buf.push_str(s);
    Ok(())
}

fn parse_string<'a>(
    text: &'a str,
    pos: &mut usize,
    need_value: bool,
    base_working_bytes: u64,
    max_working_bytes: u64,
) -> Result<Option<Cow<'a, str>>, Error> {
    let raw = text.as_bytes();
    if raw.get(*pos) != Some(&b'"') {
        return Ok(None);
    }
    *pos += 1;
    let start = *pos;
    let mut run_start = start;
    let mut owned: Option<String> = None;
    let mut owned_charged = 0u64;

    while let Some(&b) = raw.get(*pos) {
        if b == b'"' {
            let end = *pos;
            *pos += 1;
            if !need_value {
                return Ok(Some(Cow::Borrowed("")));
            }
            return match owned {
                Some(mut buf) => {
                    let Some(tail) = text.get(run_start..end) else {
                        return Ok(None);
                    };
                    push_str_bounded(
                        &mut buf,
                        &mut owned_charged,
                        tail,
                        base_working_bytes,
                        max_working_bytes,
                    )?;
                    Ok(Some(Cow::Owned(buf)))
                }
                None => Ok(text.get(start..end).map(Cow::Borrowed)),
            };
        }
        if b < 0x20 {
            return Ok(None);
        }
        if b == b'\\' {
            let esc_pos = *pos;
            if need_value {
                let Some(prefix) = text.get(run_start..esc_pos) else {
                    return Ok(None);
                };
                let buf = owned.get_or_insert_with(String::new);
                push_str_bounded(
                    buf,
                    &mut owned_charged,
                    prefix,
                    base_working_bytes,
                    max_working_bytes,
                )?;
            }
            let Some(decoded) = decode_json_escape(raw, pos) else {
                return Ok(None);
            };
            if let Some(buf) = &mut owned {
                let mut ch_buf = [0u8; 4];
                let enc = decoded.encode_utf8(&mut ch_buf);
                push_str_bounded(
                    buf,
                    &mut owned_charged,
                    enc,
                    base_working_bytes,
                    max_working_bytes,
                )?;
            }
            run_start = *pos;
            continue;
        }
        *pos += 1;
    }
    Ok(None)
}

fn parse_number(raw: &[u8], pos: &mut usize) -> Option<()> {
    let mut i = *pos;
    if raw.get(i) == Some(&b'-') {
        i += 1;
    }
    match raw.get(i)? {
        b'0' => {
            i += 1;
            if raw.get(i).is_some_and(u8::is_ascii_digit) {
                return None;
            }
        }
        b'1'..=b'9' => {
            i += 1;
            while raw.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
        }
        _ => return None,
    }
    if raw.get(i) == Some(&b'.') {
        i += 1;
        if !raw.get(i).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        while raw.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
    }
    if matches!(raw.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(raw.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        if !raw.get(i).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        while raw.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
    }
    *pos = i;
    Some(())
}

fn push_frame_bounded(
    stack: &mut Vec<Frame>,
    frame: Frame,
    working_bytes: &mut u64,
    max_working_bytes: u64,
) -> Result<(), Error> {
    if stack.len() == stack.capacity() {
        let frame_size = std::mem::size_of::<Frame>() as u64;
        if *working_bytes > max_working_bytes {
            return Err(working_budget_exceeded(max_working_bytes));
        }
        let old_cap = stack.capacity();
        // `*working_bytes` already includes `old_cap * frame_size`; preflight
        // `new_cap * frame_size` on top of `*working_bytes` to cover `realloc`
        // overlap, then commit only `delta = (new_cap - old_cap) * frame_size`.
        let max_new_cap = (max_working_bytes - *working_bytes) / frame_size;
        if max_new_cap <= old_cap as u64 {
            return Err(working_budget_exceeded(max_working_bytes));
        }
        let desired_new_cap = if old_cap == 0 {
            8usize
        } else {
            old_cap.saturating_mul(2)
        };
        let target_new_cap = usize::try_from(max_new_cap)
            .map_or(desired_new_cap, |m| desired_new_cap.min(m))
            .max(old_cap + 1);
        let clamped_add = target_new_cap - old_cap;
        let preflight_new_cap_bytes = (target_new_cap as u64).saturating_mul(frame_size);
        ensure_working_budget(*working_bytes, preflight_new_cap_bytes, max_working_bytes)?;
        stack
            .try_reserve_exact(clamped_add)
            .map_err(|_| working_budget_exceeded(max_working_bytes))?;
        let actual_delta_bytes = ((stack.capacity() - old_cap) as u64).saturating_mul(frame_size);
        charge_working_budget(working_bytes, actual_delta_bytes, max_working_bytes)?;
    }
    stack.push(frame);
    Ok(())
}

#[inline]
fn clear_string_slot(slot: &mut Option<String>, working_bytes: &mut u64) {
    if let Some(prev) = slot.take() {
        *working_bytes = working_bytes.saturating_sub(prev.capacity() as u64);
    }
}

fn materialize_non_empty_bounded(
    val: Cow<'_, str>,
    working_bytes: &mut u64,
    max_working_bytes: u64,
) -> Result<Option<String>, Error> {
    if val.is_empty() {
        return Ok(None);
    }
    match val {
        Cow::Owned(buf) => {
            charge_working_budget(working_bytes, buf.capacity() as u64, max_working_bytes)?;
            Ok(Some(buf))
        }
        Cow::Borrowed(s) => {
            ensure_working_budget(*working_bytes, s.len() as u64, max_working_bytes)?;
            let mut owned = String::new();
            owned
                .try_reserve_exact(s.len())
                .map_err(|_| working_budget_exceeded(max_working_bytes))?;
            charge_working_budget(working_bytes, owned.capacity() as u64, max_working_bytes)?;
            owned.push_str(s);
            Ok(Some(owned))
        }
    }
}

fn assign_string_slot_bounded(
    slot: &mut Option<String>,
    val: Cow<'_, str>,
    working_bytes: &mut u64,
    max_working_bytes: u64,
) -> Result<(), Error> {
    clear_string_slot(slot, working_bytes);
    *slot = materialize_non_empty_bounded(val, working_bytes, max_working_bytes)?;
    Ok(())
}

fn push_dep_bounded(
    deps: &mut Vec<String>,
    dep: String,
    working_bytes: &mut u64,
    max_working_bytes: u64,
) -> Result<(), Error> {
    if deps.len() == deps.capacity() {
        let elem_size = std::mem::size_of::<String>() as u64;
        if *working_bytes > max_working_bytes {
            return Err(working_budget_exceeded(max_working_bytes));
        }
        let old_cap = deps.capacity();
        let max_new_cap = (max_working_bytes - *working_bytes) / elem_size;
        if max_new_cap <= old_cap as u64 {
            return Err(working_budget_exceeded(max_working_bytes));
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
        ensure_working_budget(
            *working_bytes,
            (target_new_cap as u64).saturating_mul(elem_size),
            max_working_bytes,
        )?;
        deps.try_reserve_exact(clamped_add)
            .map_err(|_| working_budget_exceeded(max_working_bytes))?;
        let actual_delta = ((deps.capacity() - old_cap) as u64).saturating_mul(elem_size);
        charge_working_budget(working_bytes, actual_delta, max_working_bytes)?;
    }
    deps.push(dep);
    Ok(())
}

/// Parse [`ManifestSummary`] from raw Stage `module.json` or FA `config.json`
/// bytes without recursion or `serde`.
///
/// Handles an optional UTF-8 BOM (`\xEF\xBB\xBF`), full RFC 8259 string escapes
/// (including `\uXXXX` and UTF-16 surrogate pairs), and FA vs. Stage field
/// precedence:
///
/// - When `module.distro` is present as a JSON object (FA `config.json`),
///   `module.distro.{moduleName, moduleType}` take precedence over FA's
///   `AbilityPackage` `module.name`, and `is_stage_model` is `false`.
/// - Otherwise, when `module` is present as a JSON object without `distro`
///   (Stage `module.json`), `module.{name, type, arkTSMode, srcEntry,
///   staticDepModuleInfos}` are extracted and `is_stage_model` is `true`.
/// - Returns `None` on malformed JSON, non-UTF-8 bytes, or JSON documents
///   lacking a top-level `"module"` object.
pub fn parse_manifest_summary(bytes: &[u8]) -> Option<ManifestSummary> {
    scan_manifest(bytes, false, u64::MAX).ok().flatten()
}

fn scan_manifest(
    bytes: &[u8],
    name_only: bool,
    max_working_bytes: u64,
) -> Result<Option<ManifestSummary>, Error> {
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let Ok(text) = std::str::from_utf8(bytes) else {
        return Ok(None);
    };
    let raw = text.as_bytes();

    let mut pos = skip_ws(raw, 0);
    if raw.get(pos) != Some(&b'{') {
        return Ok(None);
    }
    pos += 1;

    let mut working_bytes = 0u64;
    let mut stack = Vec::new();
    push_frame_bounded(
        &mut stack,
        Frame::Object {
            role: ObjRole::Root,
            step: ObjStep::Start,
        },
        &mut working_bytes,
        max_working_bytes,
    )?;

    let mut saw_module_obj = false;
    let mut invalid_module_field = false;
    let mut saw_distro_obj = false;
    let mut stage_name: Option<String> = None;
    let mut stage_type: Option<String> = None;
    let mut stage_arkts_mode: Option<String> = None;
    let mut stage_src_entry: Option<String> = None;
    let mut stage_static_dep_modules: Vec<String> = Vec::new();
    let mut current_dep_item_name: Option<String> = None;
    let mut distro_name: Option<String> = None;
    let mut distro_type: Option<String> = None;

    while !stack.is_empty() {
        pos = skip_ws(raw, pos);
        let Some(&b) = raw.get(pos) else {
            return Ok(None);
        };

        let Some(top) = stack.last_mut() else {
            return Ok(None);
        };
        let target = match top {
            Frame::Object {
                role,
                step: step @ (ObjStep::Start | ObjStep::NeedKey),
            } => {
                if *step == ObjStep::Start && b == b'}' {
                    let popped_role = *role;
                    pos += 1;
                    stack.pop();
                    if popped_role == ObjRole::StaticDepItem {
                        clear_string_slot(&mut current_dep_item_name, &mut working_bytes);
                    }
                    continue;
                }
                if b != b'"' {
                    return Ok(None);
                }
                let role_copy = *role;
                let Some(target) = parse_key_target(text, &mut pos, role_copy, name_only) else {
                    return Ok(None);
                };
                pos = skip_ws(raw, pos);
                if raw.get(pos) != Some(&b':') {
                    return Ok(None);
                }
                pos += 1;
                if let Some(Frame::Object { step: s, .. }) = stack.last_mut() {
                    *s = ObjStep::NeedValue(target);
                }
                continue;
            }
            Frame::Object {
                step: step @ ObjStep::NeedValue(_),
                ..
            } => {
                let ObjStep::NeedValue(target) = *step else {
                    return Ok(None);
                };
                *step = ObjStep::AfterValue;
                target
            }
            Frame::Object {
                role,
                step: ObjStep::AfterValue,
            } => {
                if b == b'}' {
                    let popped_role = *role;
                    pos += 1;
                    stack.pop();
                    if !name_only
                        && popped_role == ObjRole::StaticDepItem
                        && let Some(dep) = current_dep_item_name.take()
                    {
                        push_dep_bounded(
                            &mut stage_static_dep_modules,
                            dep,
                            &mut working_bytes,
                            max_working_bytes,
                        )?;
                    }
                } else if b == b',' {
                    pos += 1;
                    let role_copy = *role;
                    if let Some(top_frame) = stack.last_mut() {
                        *top_frame = Frame::Object {
                            role: role_copy,
                            step: ObjStep::NeedKey,
                        };
                    }
                } else {
                    return Ok(None);
                }
                continue;
            }
            Frame::Array {
                role,
                step: step @ ArrayStep::Start,
            } => {
                if b == b']' {
                    pos += 1;
                    stack.pop();
                    continue;
                }
                let elem_target = if !name_only && *role == ArrayRole::StaticDepInfos {
                    FieldTarget::StaticDepElement
                } else {
                    FieldTarget::None
                };
                *step = ArrayStep::AfterValue;
                elem_target
            }
            Frame::Array {
                role,
                step: step @ ArrayStep::NeedValue,
            } => {
                let elem_target = if !name_only && *role == ArrayRole::StaticDepInfos {
                    FieldTarget::StaticDepElement
                } else {
                    FieldTarget::None
                };
                *step = ArrayStep::AfterValue;
                elem_target
            }
            Frame::Array {
                step: step @ ArrayStep::AfterValue,
                ..
            } => {
                if b == b']' {
                    pos += 1;
                    stack.pop();
                } else if b == b',' {
                    pos += 1;
                    *step = ArrayStep::NeedValue;
                } else {
                    return Ok(None);
                }
                continue;
            }
        };

        if !name_only && target == FieldTarget::ModuleStaticDepInfos {
            for prev_dep in stage_static_dep_modules.drain(..) {
                working_bytes = working_bytes.saturating_sub(prev_dep.capacity() as u64);
            }
        }
        if b != b'"' {
            match target {
                FieldTarget::ModuleName => clear_string_slot(&mut stage_name, &mut working_bytes),
                FieldTarget::DistroModuleName => {
                    clear_string_slot(&mut distro_name, &mut working_bytes);
                }
                FieldTarget::ModuleType if !name_only => {
                    clear_string_slot(&mut stage_type, &mut working_bytes);
                }
                FieldTarget::ModuleArktsMode if !name_only => {
                    clear_string_slot(&mut stage_arkts_mode, &mut working_bytes);
                }
                FieldTarget::ModuleSrcEntry if !name_only => {
                    clear_string_slot(&mut stage_src_entry, &mut working_bytes);
                }
                FieldTarget::DistroModuleType if !name_only => {
                    clear_string_slot(&mut distro_type, &mut working_bytes);
                }
                FieldTarget::StaticDepModuleName if !name_only => {
                    clear_string_slot(&mut current_dep_item_name, &mut working_bytes);
                }
                _ => {}
            }
        }

        match b {
            b'{' => {
                pos += 1;
                let child_role = match target {
                    FieldTarget::RootModule => {
                        saw_module_obj = true;
                        ObjRole::Module
                    }
                    FieldTarget::ModuleDistro => {
                        saw_distro_obj = true;
                        ObjRole::Distro
                    }
                    FieldTarget::StaticDepElement if !name_only => {
                        clear_string_slot(&mut current_dep_item_name, &mut working_bytes);
                        ObjRole::StaticDepItem
                    }
                    _ => ObjRole::Other,
                };
                push_frame_bounded(
                    &mut stack,
                    Frame::Object {
                        role: child_role,
                        step: ObjStep::Start,
                    },
                    &mut working_bytes,
                    max_working_bytes,
                )?;
            }
            b'[' => {
                if target == FieldTarget::RootModule {
                    invalid_module_field = true;
                }
                pos += 1;
                let array_role = if !name_only && target == FieldTarget::ModuleStaticDepInfos {
                    ArrayRole::StaticDepInfos
                } else {
                    ArrayRole::Other
                };
                push_frame_bounded(
                    &mut stack,
                    Frame::Array {
                        role: array_role,
                        step: ArrayStep::Start,
                    },
                    &mut working_bytes,
                    max_working_bytes,
                )?;
            }
            b'"' => {
                if target == FieldTarget::RootModule {
                    invalid_module_field = true;
                }
                let need_val = if name_only {
                    matches!(
                        target,
                        FieldTarget::ModuleName | FieldTarget::DistroModuleName
                    )
                } else {
                    matches!(
                        target,
                        FieldTarget::ModuleName
                            | FieldTarget::ModuleType
                            | FieldTarget::ModuleArktsMode
                            | FieldTarget::ModuleSrcEntry
                            | FieldTarget::DistroModuleName
                            | FieldTarget::DistroModuleType
                            | FieldTarget::StaticDepElement
                            | FieldTarget::StaticDepModuleName
                    )
                };
                let Some(val) =
                    parse_string(text, &mut pos, need_val, working_bytes, max_working_bytes)?
                else {
                    return Ok(None);
                };
                if need_val {
                    match target {
                        FieldTarget::ModuleName => assign_string_slot_bounded(
                            &mut stage_name,
                            val,
                            &mut working_bytes,
                            max_working_bytes,
                        )?,
                        FieldTarget::DistroModuleName => assign_string_slot_bounded(
                            &mut distro_name,
                            val,
                            &mut working_bytes,
                            max_working_bytes,
                        )?,
                        FieldTarget::ModuleType => assign_string_slot_bounded(
                            &mut stage_type,
                            val,
                            &mut working_bytes,
                            max_working_bytes,
                        )?,
                        FieldTarget::ModuleArktsMode => assign_string_slot_bounded(
                            &mut stage_arkts_mode,
                            val,
                            &mut working_bytes,
                            max_working_bytes,
                        )?,
                        FieldTarget::ModuleSrcEntry => assign_string_slot_bounded(
                            &mut stage_src_entry,
                            val,
                            &mut working_bytes,
                            max_working_bytes,
                        )?,
                        FieldTarget::DistroModuleType => assign_string_slot_bounded(
                            &mut distro_type,
                            val,
                            &mut working_bytes,
                            max_working_bytes,
                        )?,
                        FieldTarget::StaticDepElement => {
                            if let Some(dep) = materialize_non_empty_bounded(
                                val,
                                &mut working_bytes,
                                max_working_bytes,
                            )? {
                                push_dep_bounded(
                                    &mut stage_static_dep_modules,
                                    dep,
                                    &mut working_bytes,
                                    max_working_bytes,
                                )?;
                            }
                        }
                        FieldTarget::StaticDepModuleName => assign_string_slot_bounded(
                            &mut current_dep_item_name,
                            val,
                            &mut working_bytes,
                            max_working_bytes,
                        )?,
                        _ => {}
                    }
                }
            }
            b't' => {
                if target == FieldTarget::RootModule {
                    invalid_module_field = true;
                }
                let Some(end) = pos.checked_add(4) else {
                    return Ok(None);
                };
                if raw.get(pos..end) != Some(b"true") {
                    return Ok(None);
                }
                pos = end;
            }
            b'f' => {
                if target == FieldTarget::RootModule {
                    invalid_module_field = true;
                }
                let Some(end) = pos.checked_add(5) else {
                    return Ok(None);
                };
                if raw.get(pos..end) != Some(b"false") {
                    return Ok(None);
                }
                pos = end;
            }
            b'n' => {
                if target == FieldTarget::RootModule {
                    invalid_module_field = true;
                }
                let Some(end) = pos.checked_add(4) else {
                    return Ok(None);
                };
                if raw.get(pos..end) != Some(b"null") {
                    return Ok(None);
                }
                pos = end;
            }
            b'-' | b'0'..=b'9' => {
                if target == FieldTarget::RootModule {
                    invalid_module_field = true;
                }
                if parse_number(raw, &mut pos).is_none() {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        }
    }

    pos = skip_ws(raw, pos);
    if pos != raw.len() || !saw_module_obj || invalid_module_field {
        return Ok(None);
    }

    if saw_distro_obj {
        Ok(Some(ManifestSummary {
            module_name: distro_name,
            module_type: distro_type,
            is_stage_model: false,
            arkts_mode: None,
            src_entry: None,
            static_dep_modules: Vec::new(),
        }))
    } else {
        Ok(Some(ManifestSummary {
            module_name: stage_name,
            module_type: stage_type,
            is_stage_model: true,
            arkts_mode: stage_arkts_mode,
            src_entry: stage_src_entry,
            static_dep_modules: stage_static_dep_modules,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{ManifestSummary, parse_manifest_summary};

    #[test]
    fn parses_arkts_1_2_stage_fields_and_mixed_static_dep_module_infos() {
        let json = br#"{
            "module": {
                "name": "entry_static",
                "type": "entry",
                "arkTSMode": "static",
                "srcEntry": "./ets/entryability/EntryAbility.ets",
                "staticDepModuleInfos": [
                    "har_direct_str",
                    {"moduleName": "hsp_shared_static", "versionCode": 1000000},
                    {"extra": {"moduleName": "nested_ignored"}, "moduleName": "hsp_tail"},
                    {"versionCode": 2}
                ],
                "abilities": [
                    {"name": "EntryAbility", "srcEntry": "./ets/ignored/Ability.ets"}
                ]
            }
        }"#;

        assert_eq!(
            parse_manifest_summary(json),
            Some(ManifestSummary {
                module_name: Some("entry_static".to_string()),
                module_type: Some("entry".to_string()),
                is_stage_model: true,
                arkts_mode: Some("static".to_string()),
                src_entry: Some("./ets/entryability/EntryAbility.ets".to_string()),
                static_dep_modules: vec![
                    "har_direct_str".to_string(),
                    "hsp_shared_static".to_string(),
                    "hsp_tail".to_string(),
                ],
            })
        );
    }
}
