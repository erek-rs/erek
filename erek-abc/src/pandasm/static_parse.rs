//! Static ArkTS 1.2 / `static_core` `pandasm` (`.pa`) text parser (`#137`).
//!
//! Inverse of [`super::static_emit`]: parses `.language eTS` / `PandaAssembly` /
//! `ECMAScript`, homogeneous & tagged `.array` blocks, `.record` declarations
//! (including iterative `{U...}` canonical union & `T[]` array mangling, record &
//! field attributes, sequential `ets.annotation.*` state-machine attributes with
//! nested `id_*` DAGs and untyped empty `'H'` `0x48` arrays, and scalar/string/
//! inline-array field initializers), and `.function` declarations (all 308
//! [`StaticBytecode`] mnemonics, `<static>` call modifiers, `id_shift` trailing
//! register padding, `v<N>` / `a<K>` register sizing, and `.catch` / `.catchall`
//! handler grouping) into an owned [`File`] model with zero recursion and zero
//! panics on arbitrary malformed bytes.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::annotation::{AnnotationElem, AnnotationValue};
use crate::code::{CatchBlock, TryBlock};
use crate::isa::{
    STATIC_ETS_CCTOR_NAME, STATIC_ETS_CTOR_NAME, STATIC_MIN_VERSION_BYTES, STATIC_VERSION_BYTES,
    StaticBytecode, StaticEntityKind, StaticOperand, Version,
};
use crate::literal::{LiteralArrayIdx, LiteralValue};
use crate::model::{
    Annotation, Annotations, Class, Field, FieldIdx, FieldValue, File, LiteralArray, Method,
    MethodBody, MethodCode, MethodIdx, ParamAnnotations, StaticCodeStorage, StaticEntityRef,
    StaticMethodCode, StaticMethodEntities,
};
use crate::types::{
    AccessFlags, AnnotationValueType as AVT, Dialect, FileType, FunctionKind, SourceLang, Type,
};
use crate::{StringId, StringPool};

use super::parse::{ParseError, RawOperand};
use super::static_insn_ctor::{construct_static_insn, dummy_static_insn};

const MAX_EXPLICIT_ARRAY_INDEX: u32 = 1_000_000;

type ParsedMethodSigParts = (Option<StringId>, Vec<u8>, Vec<Type>);
type StagedEntitySlot = ((StaticEntityKind, u32), StagedEntityTarget);
type FieldInitAndAttrs<'a> = (Option<&'a [u8]>, Option<&'a [u8]>);

/// Peek the leading `.language <token>` directive at the top of `text`
/// (ignoring blank lines and `#` comment lines), returning `(1-based line, token)`.
pub(crate) fn peek_language_directive(text: &[u8]) -> Option<(usize, &[u8])> {
    for (idx, raw_line) in text.split(|&b| b == b'\n').enumerate() {
        let line_no = idx + 1;
        let stripped = strip_comment_outside_quotes(raw_line);
        let trimmed = trim_ascii(stripped);
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix(b".language")
            && rest.first().is_some_and(u8::is_ascii_whitespace)
        {
            let lang = trim_ascii(rest);
            return Some((line_no, lang));
        }
        return None;
    }
    None
}

/// Entry point for parsing static `pandasm` text into a `FileType::Static` [`File`].
pub(crate) fn parse_static_file(text: &[u8], version: Version) -> Result<File, ParseError> {
    if !Dialect::is_static_version(version) {
        return Err(ParseError {
            line: 1,
            message: format!("version {version} is not a static .abc version"),
        });
    }
    let vbytes = *version.as_bytes();
    if vbytes < STATIC_MIN_VERSION_BYTES || vbytes > STATIC_VERSION_BYTES {
        return Err(ParseError {
            line: 1,
            message: format!(
                "unsupported static .abc version {version}; static pandasm requires 0.0.0.6..=0.1.0.7"
            ),
        });
    }

    let mut parser = StaticPaParser::new(version);
    parser.parse_all(text)?;
    parser.finish()
}

// ---------------------------------------------------------------------------
// Staged AST Structures (Flat / Index-Based — Zero Recursive Types)
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum RecordScalarTok {
    Quoted(StringId),
    Unquoted(Vec<u8>),
}

#[derive(Clone)]
enum StagedLitItem {
    Ready(LiteralValue),
    MethodRef {
        kind: StagedLitMethodKind,
        sig: Vec<u8>,
        line: usize,
    },
    ArrayRef {
        key: Vec<u8>,
        line: usize,
    },
    RecordScalar {
        record_mangled: Vec<u8>,
        tok: RecordScalarTok,
        stream_hex: bool,
        line: usize,
    },
}

#[derive(Clone, Copy)]
enum StagedLitMethodKind {
    Method,
    GeneratorMethod,
    AsyncGeneratorMethod,
    AsyncMethod,
    Getter,
    Setter,
}

struct StagedLiteralArray {
    explicit_idx: Option<u32>,
    key: Vec<u8>,
    items: Vec<StagedLitItem>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnnBucketKind {
    CompileTime,
    Runtime,
    CompileTimeType,
    RuntimeType,
}

struct RawParsedElem {
    name: Vec<u8>,
    elem_type: Option<Vec<u8>>,
    component_type: Option<Vec<u8>>,
    raw_values: Vec<Vec<u8>>,
    line: usize,
}

struct RawParsedAnn {
    bucket: AnnBucketKind,
    class_name: Vec<u8>,
    id: Option<Vec<u8>>,
    elements: Vec<RawParsedElem>,
    line: usize,
}

#[derive(Clone)]
enum StagedAnnScalar {
    Ready(AnnotationValue),
    MethodSig {
        sig: Vec<u8>,
        has_static_mod: bool,
        line: usize,
    },
    EnumField {
        full_field: Vec<u8>,
        line: usize,
    },
    ChildAnn(usize),
    LitArrayKey {
        key: Vec<u8>,
        line: usize,
    },
}

#[derive(Clone)]
enum StagedAnnVal {
    Scalar(StagedAnnScalar),
    Array {
        tag: u8,
        items: Vec<StagedAnnScalar>,
    },
}

struct StagedAnnNode {
    bucket: AnnBucketKind,
    class_desc: StringId,
    elements: Vec<(StringId, StagedAnnVal)>,
    is_root: bool,
}

#[derive(Default)]
struct StagedAnnGroup {
    nodes: Vec<StagedAnnNode>,
}

#[derive(Clone)]
enum StagedFieldInit {
    Ready(FieldValue),
    ArrayKey { key: Vec<u8>, line: usize },
}

struct StagedField {
    name: StringId,
    field_type: Type,
    access_flags: AccessFlags,
    is_external: bool,
    init: Option<StagedFieldInit>,
    anns: StagedAnnGroup,
}

#[derive(Clone)]
enum StagedEntityTarget {
    String(StringId),
    Type {
        ty: Type,
        desc: StringId,
    },
    Field {
        owner_desc: StringId,
        field_name: StringId,
        is_static_op: bool,
        line: usize,
    },
    Method {
        sig: Vec<u8>,
        has_static_mod: bool,
        is_initobj: bool,
        is_virt: bool,
        line: usize,
    },
    LiteralArray {
        key: Vec<u8>,
        line: usize,
    },
}

struct StagedMethodBody {
    num_vregs: u32,
    num_args: u32,
    insns: Vec<StaticBytecode>,
    entity_slots: Vec<((StaticEntityKind, u32), StagedEntityTarget)>,
    try_blocks: Vec<TryBlock>,
}

struct StagedMethod {
    name: StringId,
    pandasm_short_name: Vec<u8>,
    return_type: Type,
    /// `ProtoItem` argument types (excluding `this` on instance methods).
    arg_types: Vec<Type>,
    /// Full `.pa` parameter types (including leading `this` on instance methods).
    pandasm_param_types: Vec<Type>,
    access_flags: AccessFlags,
    is_external: bool,
    source_lang: SourceLang,
    anns: StagedAnnGroup,
    body: Option<StagedMethodBody>,
}

struct StagedClass {
    is_external: bool,
    explicitly_declared: bool,
    access_flags: AccessFlags,
    super_class: Option<StringId>,
    interfaces: Vec<StringId>,
    source_lang: SourceLang,
    anns: StagedAnnGroup,
    fields: Vec<StagedField>,
    methods: Vec<StagedMethod>,
}

enum UnresolvedRegOrOp {
    VReg(u16),
    AReg(u16, usize),
    PadZeroReg,
    Imm(i64),
    Entity(u32),
    LabelName(Vec<u8>, usize),
    LabelIndex(u32),
}

// ---------------------------------------------------------------------------
// Static `.pa` Parser State
// ---------------------------------------------------------------------------

struct StaticPaParser {
    version: Version,
    file_lang: SourceLang,
    saw_language: bool,
    strings: StringPool,
    classes: BTreeMap<StringId, StagedClass>,
    literal_arrays: Vec<StagedLiteralArray>,
}

impl StaticPaParser {
    fn new(version: Version) -> Self {
        Self {
            version,
            file_lang: SourceLang::PandaAssembly,
            saw_language: false,
            strings: StringPool::new(),
            classes: BTreeMap::new(),
            literal_arrays: Vec::new(),
        }
    }

    fn intern_bytes(&mut self, raw: &[u8]) -> StringId {
        self.strings.intern_mutf8(raw)
    }

    fn intern_str(&mut self, s: &str) -> StringId {
        self.strings.get_or_intern(s)
    }

    /// Ensure a class exists in `self.classes`. If undeclared so far, create it
    /// as `is_external = true` (which `.record <name>` without `<external>` can
    /// later upgrade to `is_external = false`).
    fn ensure_class(&mut self, desc: StringId) -> &mut StagedClass {
        let default_lang = self.file_lang;
        self.classes.entry(desc).or_insert_with(|| StagedClass {
            is_external: true,
            explicitly_declared: false,
            access_flags: AccessFlags::empty(),
            super_class: None,
            interfaces: Vec::new(),
            source_lang: default_lang,
            anns: StagedAnnGroup::default(),
            fields: Vec::new(),
            methods: Vec::new(),
        })
    }

    /// Mangle a demangled static pandasm type (`void`, `i32`, `pkg.Foo`,
    /// `i32[][]`, `{Ustd.core.String,std.core.Null}[]`, `_GLOBAL`) into
    /// `(Type, descriptor_sid)` iteratively (zero recursion) and auto-register
    /// reference classes as external if not yet declared.
    fn resolve_type(
        &mut self,
        demangled: &[u8],
        allow_void: bool,
        line: usize,
    ) -> Result<(Type, StringId), ParseError> {
        let mangled = mangle_static_type_descriptor(demangled, line)?;
        if mangled == b"V" && !allow_void {
            return Err(ParseError {
                line,
                message: "`void` type is only valid as a function return type".into(),
            });
        }
        let desc_sid = self.intern_bytes(&mangled);
        let ty = match mangled.as_slice() {
            b"V" => Type::Void,
            b"Z" => Type::Bool,
            b"B" => Type::I8,
            b"H" => Type::U8,
            b"S" => Type::I16,
            b"C" => Type::U16,
            b"I" => Type::I32,
            b"U" => Type::U32,
            b"F" => Type::F32,
            b"D" => Type::F64,
            b"J" => Type::I64,
            b"Q" => Type::U64,
            b"A" => Type::Tagged,
            _ => {
                self.ensure_class(desc_sid);
                Type::Reference(desc_sid)
            }
        };
        Ok((ty, desc_sid))
    }

    fn resolve_record_descriptor(
        &mut self,
        rec_name: &[u8],
        line: usize,
    ) -> Result<StringId, ParseError> {
        let mangled = mangle_static_record_name(rec_name, line)?;
        let sid = self.intern_bytes(&mangled);
        self.ensure_class(sid);
        Ok(sid)
    }

    fn parse_all(&mut self, text: &[u8]) -> Result<(), ParseError> {
        let raw_lines: Vec<&[u8]> = text.split(|&b| b == b'\n').collect();
        let mut idx = 0usize;

        while idx < raw_lines.len() {
            let line_no = idx + 1;
            let stripped = strip_comment_outside_quotes(raw_lines[idx]);
            let trimmed = trim_ascii(stripped);
            if trimmed.is_empty() {
                idx += 1;
                continue;
            }

            if let Some(rest) = trimmed.strip_prefix(b".language")
                && rest.first().is_some_and(u8::is_ascii_whitespace)
            {
                self.parse_language_line(trim_ascii(rest), line_no)?;
                idx += 1;
                continue;
            }

            if let Some(rest) = trimmed.strip_prefix(b".array")
                && rest.first().is_some_and(u8::is_ascii_whitespace)
            {
                idx = self.parse_array_block(&raw_lines, idx)?;
                continue;
            }

            if let Some(rest) = trimmed.strip_prefix(b".record")
                && rest.first().is_some_and(u8::is_ascii_whitespace)
            {
                let _ = rest;
                idx = self.parse_record_block(&raw_lines, idx)?;
                continue;
            }

            if let Some(rest) = trimmed.strip_prefix(b".function")
                && rest.first().is_some_and(u8::is_ascii_whitespace)
            {
                let _ = rest;
                idx = self.parse_function_block(&raw_lines, idx)?;
                continue;
            }

            return Err(ParseError {
                line: line_no,
                message: format!(
                    "unexpected top-level directive `{}`",
                    String::from_utf8_lossy(trimmed)
                ),
            });
        }
        Ok(())
    }

    fn parse_language_line(&mut self, lang_tok: &[u8], line: usize) -> Result<(), ParseError> {
        let new_lang = match lang_tok {
            b"eTS" => SourceLang::ArkTs,
            b"PandaAssembly" => SourceLang::PandaAssembly,
            b"ECMAScript" => SourceLang::EcmaScript,
            b"JavaScript" | b"TypeScript" | b"ArkTS" => {
                return Err(ParseError {
                    line,
                    message: format!(
                        "dynamic `.language {}` cannot target static .abc version {} (expected `eTS`, `PandaAssembly`, or `ECMAScript`)",
                        String::from_utf8_lossy(lang_tok),
                        self.version
                    ),
                });
            }
            _ => {
                return Err(ParseError {
                    line,
                    message: format!(
                        "unknown static `.language {}` (expected `eTS`, `PandaAssembly`, or `ECMAScript`)",
                        String::from_utf8_lossy(lang_tok)
                    ),
                });
            }
        };
        if self.saw_language && self.file_lang != new_lang {
            return Err(ParseError {
                line,
                message: "conflicting `.language` directives in static pandasm file".into(),
            });
        }
        self.file_lang = new_lang;
        self.saw_language = true;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // 1. `.array` Parsing
    // -----------------------------------------------------------------------

    fn parse_array_block(
        &mut self,
        raw_lines: &[&[u8]],
        start_idx: usize,
    ) -> Result<usize, ParseError> {
        let start_line = start_idx + 1;
        // Collect lines until the matching closing `}` outside quotes.
        let mut combined: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut idx = start_idx;
        let mut brace_depth = 0i32;
        let mut saw_open_brace = false;

        while idx < raw_lines.len() {
            let lno = idx + 1;
            let clean = trim_ascii(strip_comment_outside_quotes(raw_lines[idx]));
            let delta = count_braces_outside_quotes(clean);
            if clean.contains(&b'{') {
                saw_open_brace = true;
            }
            brace_depth += delta;
            combined.push((lno, clean.to_vec()));
            idx += 1;
            if saw_open_brace && brace_depth <= 0 {
                break;
            }
        }

        if !saw_open_brace || brace_depth != 0 {
            return Err(ParseError {
                line: start_line,
                message: "unclosed `.array` block (missing `}`)".into(),
            });
        }

        // Flatten header before first `{`, and body inside `{ ... }`.
        let first_line_bytes = &combined[0].1;
        let Some(open_pos) = find_byte_outside_quotes(first_line_bytes, b'{') else {
            return Err(ParseError {
                line: start_line,
                message: "`.array` header must open `{` on the `.array` line".into(),
            });
        };
        let header = trim_ascii(&first_line_bytes[b".array".len()..open_pos]);
        let header_tokens = split_ws_tokens(header);
        if header_tokens.is_empty() {
            return Err(ParseError {
                line: start_line,
                message: "missing array name in `.array`".into(),
            });
        }
        let array_key = header_tokens[0].to_vec();
        let explicit_idx = parse_array_numeric_key(&array_key, start_line)?;

        // Gather body lines/bytes between `{` and final `}`.
        let mut body_lines: Vec<(usize, Vec<u8>)> = Vec::new();
        if combined.len() == 1 {
            let after_open = &first_line_bytes[open_pos + 1..];
            let Some(close_rel) = rfind_byte_outside_quotes(after_open, b'}') else {
                return Err(ParseError {
                    line: start_line,
                    message: "missing closing `}` in `.array`".into(),
                });
            };
            let inner = trim_ascii(&after_open[..close_rel]);
            if !inner.is_empty() {
                body_lines.push((start_line, inner.to_vec()));
            }
        } else {
            let first_rem = trim_ascii(&first_line_bytes[open_pos + 1..]);
            if !first_rem.is_empty() {
                body_lines.push((start_line, first_rem.to_vec()));
            }
            for &(lno, ref lbytes) in &combined[1..combined.len() - 1] {
                if !lbytes.is_empty() {
                    body_lines.push((lno, lbytes.clone()));
                }
            }
            let (last_lno, ref last_bytes) = combined[combined.len() - 1];
            let Some(close_pos) = rfind_byte_outside_quotes(last_bytes, b'}') else {
                return Err(ParseError {
                    line: last_lno,
                    message: "missing closing `}` in `.array`".into(),
                });
            };
            let before_close = trim_ascii(&last_bytes[..close_pos]);
            if !before_close.is_empty() {
                body_lines.push((last_lno, before_close.to_vec()));
            }
        }

        let items = match header_tokens.as_slice() {
            [_name] => self.parse_tagged_array_body(&body_lines)?,
            [_name, elem_ty, len_tok] => {
                let declared_len: usize = std::str::from_utf8(len_tok)
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| ParseError {
                        line: start_line,
                        message: format!(
                            "invalid `.array` length `{}`",
                            String::from_utf8_lossy(len_tok)
                        ),
                    })?;
                if is_homogeneous_array_elem_type(elem_ty)
                    || static_prim_mangled_code(elem_ty).is_some()
                {
                    let val = self.parse_homogeneous_array_body(
                        elem_ty,
                        declared_len,
                        &body_lines,
                        start_line,
                    )?;
                    vec![StagedLitItem::Ready(val)]
                } else {
                    self.parse_record_ref_homogeneous_array_body(
                        elem_ty,
                        declared_len,
                        &body_lines,
                        start_line,
                    )?
                }
            }
            _ => {
                return Err(ParseError {
                    line: start_line,
                    message: "invalid `.array` header (expected `.array <name> {` or `.array <name> <type> <len> {`)"
                        .into(),
                });
            }
        };

        self.literal_arrays.push(StagedLiteralArray {
            explicit_idx,
            key: array_key,
            items,
        });
        Ok(idx)
    }

    fn parse_homogeneous_array_body(
        &mut self,
        elem_ty: &[u8],
        declared_len: usize,
        body_lines: &[(usize, Vec<u8>)],
        header_line: usize,
    ) -> Result<LiteralValue, ParseError> {
        let mut flat = Vec::new();
        for (i, (_, lbytes)) in body_lines.iter().enumerate() {
            if i > 0 {
                flat.push(b' ');
            }
            flat.extend_from_slice(lbytes);
        }
        let body = trim_ascii(&flat);

        if matches!(elem_ty, b"std.core.String" | b"panda.String" | b"string") {
            let raw_strs = extract_quoted_string_sequence(body, declared_len, header_line)?;
            if raw_strs.len() != declared_len {
                return Err(ParseError {
                    line: header_line,
                    message: format!(
                        "`.array` declared {declared_len} string elements, found {}",
                        raw_strs.len()
                    ),
                });
            }
            let mut sids = Vec::with_capacity(declared_len);
            for s in raw_strs {
                sids.push(self.intern_bytes(&s));
            }
            return Ok(LiteralValue::ArrayString(sids));
        }

        let toks: Vec<&[u8]> = body
            .split(|b: &u8| b.is_ascii_whitespace() || *b == b',')
            .filter(|t| !t.is_empty())
            .collect();
        if toks.len() != declared_len {
            return Err(ParseError {
                line: header_line,
                message: format!(
                    "`.array` declared {declared_len} elements of `{}`, found {}",
                    String::from_utf8_lossy(elem_ty),
                    toks.len()
                ),
            });
        }

        match elem_ty {
            b"u1" => {
                let mut v = Vec::with_capacity(declared_len);
                for t in toks {
                    v.push(parse_bool_tok(t, header_line)?);
                }
                Ok(LiteralValue::ArrayU1(v))
            }
            b"u8" => {
                let mut v = Vec::with_capacity(declared_len);
                for t in toks {
                    v.push(parse_int_in_range(t, 0, i128::from(u8::MAX), header_line)? as u8);
                }
                Ok(LiteralValue::ArrayU8(v))
            }
            b"i8" => {
                let mut v = Vec::with_capacity(declared_len);
                for t in toks {
                    v.push(
                        parse_signed_or_hex_i64(t, 8, header_line)?
                            .try_into()
                            .map_err(|_| ParseError {
                                line: header_line,
                                message: "i8 array element out of range".into(),
                            })?,
                    );
                }
                Ok(LiteralValue::ArrayI8(v))
            }
            b"u16" => {
                let mut v = Vec::with_capacity(declared_len);
                for t in toks {
                    v.push(parse_int_in_range(t, 0, i128::from(u16::MAX), header_line)? as u16);
                }
                Ok(LiteralValue::ArrayU16(v))
            }
            b"i16" => {
                let mut v = Vec::with_capacity(declared_len);
                for t in toks {
                    v.push(
                        parse_signed_or_hex_i64(t, 16, header_line)?
                            .try_into()
                            .map_err(|_| ParseError {
                                line: header_line,
                                message: "i16 array element out of range".into(),
                            })?,
                    );
                }
                Ok(LiteralValue::ArrayI16(v))
            }
            b"u32" => {
                let mut v = Vec::with_capacity(declared_len);
                for t in toks {
                    v.push(parse_int_in_range(t, 0, i128::from(u32::MAX), header_line)? as u32);
                }
                Ok(LiteralValue::ArrayU32(v))
            }
            b"i32" => {
                let mut v = Vec::with_capacity(declared_len);
                for t in toks {
                    v.push(
                        parse_signed_or_hex_i64(t, 32, header_line)?
                            .try_into()
                            .map_err(|_| ParseError {
                                line: header_line,
                                message: "i32 array element out of range".into(),
                            })?,
                    );
                }
                Ok(LiteralValue::ArrayI32(v))
            }
            b"u64" => {
                let mut v = Vec::with_capacity(declared_len);
                for t in toks {
                    v.push(parse_u64_tok(t, header_line)?);
                }
                Ok(LiteralValue::ArrayU64(v))
            }
            b"i64" => {
                let mut v = Vec::with_capacity(declared_len);
                for t in toks {
                    v.push(parse_signed_or_hex_i64(t, 64, header_line)?);
                }
                Ok(LiteralValue::ArrayI64(v))
            }
            b"f32" => {
                let mut v = Vec::with_capacity(declared_len);
                for t in toks {
                    v.push(parse_f64_tok(t, header_line)? as f32);
                }
                Ok(LiteralValue::ArrayF32(v))
            }
            b"f64" => {
                let mut v = Vec::with_capacity(declared_len);
                for t in toks {
                    v.push(parse_f64_tok(t, header_line)?);
                }
                Ok(LiteralValue::ArrayF64(v))
            }
            _ => Err(ParseError {
                line: header_line,
                message: format!(
                    "unsupported homogeneous `.array` element type `{}`",
                    String::from_utf8_lossy(elem_ty)
                ),
            }),
        }
    }

    fn parse_record_ref_homogeneous_array_body(
        &mut self,
        elem_ty: &[u8],
        declared_len: usize,
        body_lines: &[(usize, Vec<u8>)],
        header_line: usize,
    ) -> Result<Vec<StagedLitItem>, ParseError> {
        let record_mangled = mangle_static_record_name(elem_ty, header_line)?;
        let mut flat = Vec::new();
        for (i, (_, lbytes)) in body_lines.iter().enumerate() {
            if i > 0 {
                flat.push(b' ');
            }
            flat.extend_from_slice(lbytes);
        }
        let body = trim_ascii(&flat);
        if body.starts_with(b"\"") {
            let raw_strs = extract_quoted_string_sequence(body, declared_len, header_line)?;
            if raw_strs.len() != declared_len {
                return Err(ParseError {
                    line: header_line,
                    message: format!(
                        "`.array` declared {declared_len} elements of `{}`, found {}",
                        String::from_utf8_lossy(elem_ty),
                        raw_strs.len()
                    ),
                });
            }
            let mut out = Vec::with_capacity(declared_len);
            for s in raw_strs {
                let sid = self.intern_bytes(&s);
                out.push(StagedLitItem::RecordScalar {
                    record_mangled: record_mangled.clone(),
                    tok: RecordScalarTok::Quoted(sid),
                    stream_hex: false,
                    line: header_line,
                });
            }
            return Ok(out);
        }

        let toks: Vec<&[u8]> = body
            .split(|b: &u8| b.is_ascii_whitespace() || *b == b',')
            .filter(|t| !t.is_empty())
            .collect();
        if toks.len() != declared_len {
            return Err(ParseError {
                line: header_line,
                message: format!(
                    "`.array` declared {declared_len} elements of `{}`, found {}",
                    String::from_utf8_lossy(elem_ty),
                    toks.len()
                ),
            });
        }
        // Top-level `.array` blocks never inherit `.record` sticky-hex stream state.
        self.parse_record_ref_array_items(elem_ty, &toks, false, header_line)
    }

    fn parse_record_ref_array_items(
        &mut self,
        elem_ty: &[u8],
        parts: &[&[u8]],
        stream_hex: bool,
        line: usize,
    ) -> Result<Vec<StagedLitItem>, ParseError> {
        let record_mangled = mangle_static_record_name(elem_ty, line)?;
        let mut out = Vec::with_capacity(parts.len());
        for &raw_p in parts {
            let p = trim_ascii(raw_p);
            let tok = if p.starts_with(b"\"") {
                let s = unescape_outer_quoted_string(p, line)?;
                RecordScalarTok::Quoted(self.intern_bytes(&s))
            } else {
                RecordScalarTok::Unquoted(p.to_vec())
            };
            out.push(StagedLitItem::RecordScalar {
                record_mangled: record_mangled.clone(),
                tok,
                stream_hex,
                line,
            });
        }
        Ok(out)
    }

    fn parse_tagged_array_body(
        &mut self,
        body_lines: &[(usize, Vec<u8>)],
    ) -> Result<Vec<StagedLitItem>, ParseError> {
        let mut items = Vec::with_capacity(body_lines.len());
        for &(line, ref raw) in body_lines {
            let trimmed = trim_ascii(raw.strip_suffix(b",").unwrap_or(raw));
            if trimmed.is_empty() {
                continue;
            }
            let Some((tag, val_part)) = split_first_ws(trimmed) else {
                return Err(ParseError {
                    line,
                    message: format!(
                        "malformed tagged `.array` entry `{}`",
                        String::from_utf8_lossy(trimmed)
                    ),
                });
            };
            let val = trim_ascii(val_part);
            let item = match tag {
                b"u1" => StagedLitItem::Ready(LiteralValue::Bool(parse_bool_tok(val, line)?)),
                b"i32" | b"u32" => {
                    let n = parse_i32_or_u32_bits(val, line)?;
                    StagedLitItem::Ready(LiteralValue::Integer(n))
                }
                b"i64" | b"u64" => {
                    let n = parse_signed_or_hex_i64(val, 64, line)?;
                    StagedLitItem::Ready(LiteralValue::BigInt(n))
                }
                b"f32" => {
                    let f = parse_f64_tok(val, line)? as f32;
                    StagedLitItem::Ready(LiteralValue::Float(f))
                }
                b"f64" => {
                    let d = parse_f64_tok(val, line)?;
                    StagedLitItem::Ready(LiteralValue::Double(d))
                }
                b"std.core.String" | b"panda.String" | b"string" => {
                    let unescaped = unescape_outer_quoted_string(val, line)?;
                    let sid = self.intern_bytes(&unescaped);
                    StagedLitItem::Ready(LiteralValue::String(sid))
                }
                b"method" => StagedLitItem::MethodRef {
                    kind: StagedLitMethodKind::Method,
                    sig: val.to_vec(),
                    line,
                },
                b"generator_method" => StagedLitItem::MethodRef {
                    kind: StagedLitMethodKind::GeneratorMethod,
                    sig: val.to_vec(),
                    line,
                },
                b"async_generator_method" => StagedLitItem::MethodRef {
                    kind: StagedLitMethodKind::AsyncGeneratorMethod,
                    sig: val.to_vec(),
                    line,
                },
                b"async_method" => StagedLitItem::MethodRef {
                    kind: StagedLitMethodKind::AsyncMethod,
                    sig: val.to_vec(),
                    line,
                },
                b"getter" => StagedLitItem::MethodRef {
                    kind: StagedLitMethodKind::Getter,
                    sig: val.to_vec(),
                    line,
                },
                b"setter" => StagedLitItem::MethodRef {
                    kind: StagedLitMethodKind::Setter,
                    sig: val.to_vec(),
                    line,
                },
                b"accessor" => {
                    let a = parse_signed_or_hex_i64(val, 8, line)? as i8 as u8;
                    StagedLitItem::Ready(LiteralValue::Accessor(a))
                }
                b"method_affiliate" => {
                    let a = parse_int_in_range(val, 0, i128::from(u16::MAX), line)? as u16;
                    StagedLitItem::Ready(LiteralValue::MethodAffiliate(a))
                }
                b"nullvalue" => {
                    let n = parse_signed_or_hex_i64(val, 8, line)? as i8 as u8;
                    StagedLitItem::Ready(LiteralValue::NullValue(n))
                }
                b"lit_offset" => StagedLitItem::ArrayRef {
                    key: val.to_vec(),
                    line,
                },
                b"builtin_type" => {
                    let b = parse_int_in_range(val, 0, i128::from(u8::MAX), line)? as u8;
                    StagedLitItem::Ready(LiteralValue::BuiltinTypeIndex(b))
                }
                _ => {
                    return Err(ParseError {
                        line,
                        message: format!(
                            "unknown tagged `.array` element tag `{}`",
                            String::from_utf8_lossy(tag)
                        ),
                    });
                }
            };
            items.push(item);
        }
        Ok(items)
    }

    // -----------------------------------------------------------------------
    // 2. `.record` & Field Parsing
    // -----------------------------------------------------------------------

    fn parse_record_block(
        &mut self,
        raw_lines: &[&[u8]],
        start_idx: usize,
    ) -> Result<usize, ParseError> {
        let header_line = start_idx + 1;
        let first_clean = trim_ascii(strip_comment_outside_quotes(raw_lines[start_idx]));
        let rest = trim_ascii(&first_clean[b".record".len()..]);
        if rest.is_empty() {
            return Err(ParseError {
                line: header_line,
                message: "missing record name in `.record`".into(),
            });
        }

        // Split `<name> [<attrs>] [{]` where `<name>` may contain `{U...}[]`!
        let (rec_name, after_name) = split_type_or_name_prefix(rest, header_line)?;
        let (attrs_opt, trailing_after_attrs) =
            extract_optional_angle_attrs(trim_ascii(after_name), header_line)?;
        let trailing = trim_ascii(trailing_after_attrs);

        let (has_body, inline_close) = match trailing {
            b"" => (false, false),
            b"{" => (true, false),
            _ if trailing.starts_with(b"{") && trailing.ends_with(b"}") => {
                let inner = trim_ascii(&trailing[1..trailing.len() - 1]);
                if !inner.is_empty() {
                    return Err(ParseError {
                        line: header_line,
                        message: "inline `.record` fields must be placed on separate lines".into(),
                    });
                }
                (true, true)
            }
            _ => {
                return Err(ParseError {
                    line: header_line,
                    message: format!(
                        "unexpected tokens `{}` after `.record` header",
                        String::from_utf8_lossy(trailing)
                    ),
                });
            }
        };

        let desc_sid = self.resolve_record_descriptor(rec_name, header_line)?;

        let mut is_external = false;
        let mut flags = AccessFlags::empty();
        let mut super_class: Option<StringId> = None;
        let mut interfaces: Vec<StringId> = Vec::new();
        let mut ann_sm = AnnAttrStateMachine::default();

        if let Some(attr_bytes) = attrs_opt {
            for attr in split_angle_attr_items(attr_bytes, header_line)? {
                if ann_sm.try_consume(attr, header_line)? {
                    continue;
                }
                match attr {
                    b"external" => is_external = true,
                    b"ets.annotation" => flags |= AccessFlags::ANNOTATION,
                    b"ets.enum" => flags |= AccessFlags::ENUM,
                    b"ets.abstract" | b"abstract" => flags |= AccessFlags::ABSTRACT,
                    b"ets.interface" | b"interface" => flags |= AccessFlags::INTERFACE,
                    b"ets.synthetic" | b"synthetic" => flags |= AccessFlags::SYNTHETIC,
                    b"final" => flags |= AccessFlags::FINAL,
                    b"access.record=public" => flags |= AccessFlags::PUBLIC,
                    b"access.record=protected" => flags |= AccessFlags::PROTECTED,
                    b"access.record=private" => flags |= AccessFlags::PRIVATE,
                    _ if attr.starts_with(b"ets.extends=") => {
                        let sup_name = trim_ascii(&attr[b"ets.extends=".len()..]);
                        super_class = Some(self.resolve_record_descriptor(sup_name, header_line)?);
                    }
                    _ if attr.starts_with(b"ets.implements=") => {
                        let iface_name = trim_ascii(&attr[b"ets.implements=".len()..]);
                        interfaces.push(self.resolve_record_descriptor(iface_name, header_line)?);
                    }
                    _ => {
                        return Err(ParseError {
                            line: header_line,
                            message: format!(
                                "unknown `.record` attribute `{}`",
                                String::from_utf8_lossy(attr)
                            ),
                        });
                    }
                }
            }
        }
        let anns = self.lower_raw_annotations(ann_sm.finish(header_line)?)?;
        let record_lang = self.file_lang;

        {
            let cls = self.ensure_class(desc_sid);
            if cls.explicitly_declared {
                return Err(ParseError {
                    line: header_line,
                    message: format!(
                        "duplicate `.record {}` declaration",
                        String::from_utf8_lossy(rec_name)
                    ),
                });
            }
            cls.explicitly_declared = true;
            cls.is_external = is_external;
            cls.access_flags = flags;
            cls.super_class = super_class;
            cls.interfaces = interfaces;
            cls.source_lang = record_lang;
            cls.anns = anns;
        }

        if !has_body || inline_close {
            return Ok(start_idx + 1);
        }

        let mut idx = start_idx + 1;
        let mut closed = false;
        let mut field_stream_hex = false;
        while idx < raw_lines.len() {
            let lno = idx + 1;
            let clean = trim_ascii(strip_comment_outside_quotes(raw_lines[idx]));
            idx += 1;
            if clean.is_empty() {
                continue;
            }
            if clean == b"}" {
                closed = true;
                break;
            }
            let fld =
                self.parse_record_field_line(clean, is_external, &mut field_stream_hex, lno)?;
            if let Some(cls) = self.classes.get_mut(&desc_sid) {
                cls.fields.push(fld);
            }
        }

        if !closed {
            return Err(ParseError {
                line: header_line,
                message: format!(
                    "unclosed `.record {}` body (missing `}}`)",
                    String::from_utf8_lossy(rec_name)
                ),
            });
        }
        Ok(idx)
    }

    fn parse_record_field_line(
        &mut self,
        line_bytes: &[u8],
        owner_is_external: bool,
        field_stream_hex: &mut bool,
        line: usize,
    ) -> Result<StagedField, ParseError> {
        let (ty_tok, after_ty) = split_type_or_name_prefix(line_bytes, line)?;
        let rem = trim_ascii(after_ty);
        if rem.is_empty() {
            return Err(ParseError {
                line,
                message: "missing field name in `.record` body".into(),
            });
        }

        // Field name runs up to whitespace, `=`, or a `<attrs>` list.
        let mut name_end = rem.len();
        let mut angle_depth = 0i32;
        for (idx, &b) in rem.iter().enumerate() {
            if angle_depth > 0 {
                if b == b'<' {
                    angle_depth += 1;
                } else if b == b'>' {
                    angle_depth -= 1;
                }
            } else if b.is_ascii_whitespace() || b == b'=' {
                name_end = idx;
                break;
            } else if b == b'<' {
                if idx > 0 && is_known_attr_prefix(&rem[idx + 1..]) {
                    name_end = idx;
                    break;
                }
                angle_depth += 1;
            }
        }
        if name_end == 0 {
            return Err(ParseError {
                line,
                message: "empty field name in `.record` body".into(),
            });
        }
        let fname_tok = &rem[..name_end];
        let after_fname = trim_ascii(&rem[name_end..]);

        // Split optional `= <val>` and optional `<attrs>` at the end of the line.
        let (val_opt, attrs_opt) = split_field_init_and_attrs(after_fname, line)?;

        let (field_type, _) = self.resolve_type(ty_tok, false, line)?;
        let name_sid = self.intern_bytes(fname_tok);

        let mut flags = AccessFlags::empty();
        let mut is_external = owner_is_external;
        let mut ann_sm = AnnAttrStateMachine::default();

        if let Some(attr_bytes) = attrs_opt {
            for attr in split_angle_attr_items(attr_bytes, line)? {
                if ann_sm.try_consume(attr, line)? {
                    continue;
                }
                match attr {
                    b"final" => flags |= AccessFlags::FINAL,
                    b"static" => flags |= AccessFlags::STATIC,
                    b"external" => is_external = true,
                    b"volatile" => flags |= AccessFlags::VOLATILE,
                    b"ets.synthetic" | b"synthetic" => flags |= AccessFlags::SYNTHETIC,
                    b"access.field=public" => flags |= AccessFlags::PUBLIC,
                    b"access.field=protected" => flags |= AccessFlags::PROTECTED,
                    b"access.field=private" => flags |= AccessFlags::PRIVATE,
                    _ => {
                        return Err(ParseError {
                            line,
                            message: format!(
                                "unknown field attribute `{}`",
                                String::from_utf8_lossy(attr)
                            ),
                        });
                    }
                }
            }
        }
        if owner_is_external && !is_external {
            is_external = true;
        }
        let anns = self.lower_raw_annotations(ann_sm.finish(line)?)?;

        let init = match val_opt {
            None => None,
            Some(vbytes) => Some(self.parse_field_init_value(
                &field_type,
                ty_tok,
                vbytes,
                field_stream_hex,
                line,
            )?),
        };

        Ok(StagedField {
            name: name_sid,
            field_type,
            access_flags: flags,
            is_external,
            init,
            anns,
        })
    }

    fn parse_field_init_value(
        &mut self,
        field_type: &Type,
        ty_tok: &[u8],
        vbytes: &[u8],
        field_stream_hex: &mut bool,
        line: usize,
    ) -> Result<StagedFieldInit, ParseError> {
        let val = trim_ascii(vbytes);
        match field_type {
            Type::Bool => {
                let b = parse_bool_tok(val, line)?;
                Ok(StagedFieldInit::Ready(FieldValue::I32(i32::from(b))))
            }
            Type::I8 => {
                *field_stream_hex = true;
                let n = parse_signed_or_hex_i64(val, 32, line)? as i8;
                Ok(StagedFieldInit::Ready(FieldValue::I32(i32::from(n))))
            }
            Type::U8 => {
                *field_stream_hex = true;
                let n = parse_signed_or_hex_i64(val, 32, line)? as u8;
                Ok(StagedFieldInit::Ready(FieldValue::I32(i32::from(n))))
            }
            Type::I16 => {
                let n = parse_signed_or_hex_i64(val, 32, line)? as i16;
                Ok(StagedFieldInit::Ready(FieldValue::I32(i32::from(n))))
            }
            Type::U16 => {
                let n = parse_signed_or_hex_i64(val, 32, line)? as u16;
                Ok(StagedFieldInit::Ready(FieldValue::I32(i32::from(n))))
            }
            Type::I32 | Type::Tagged => {
                let n = parse_i32_or_u32_bits_with_hex_mode(val, *field_stream_hex, line)? as i32;
                Ok(StagedFieldInit::Ready(FieldValue::I32(n)))
            }
            Type::U32 => {
                *field_stream_hex = true;
                let n = parse_i32_or_u32_bits(val, line)? as i32;
                Ok(StagedFieldInit::Ready(FieldValue::I32(n)))
            }
            Type::I64 | Type::U64 => {
                let n = parse_signed_or_hex_i64(val, 64, line)?;
                Ok(StagedFieldInit::Ready(FieldValue::I64(n)))
            }
            Type::F32 => {
                let f = parse_f64_tok(val, line)? as f32;
                Ok(StagedFieldInit::Ready(FieldValue::F32(f)))
            }
            Type::F64 => {
                let d = parse_f64_tok(val, line)?;
                Ok(StagedFieldInit::Ready(FieldValue::F64(d)))
            }
            Type::Reference(_) => {
                if val.starts_with(b"\"") {
                    let s = unescape_outer_quoted_string(val, line)?;
                    let sid = self.intern_bytes(&s);
                    return Ok(StagedFieldInit::Ready(FieldValue::String(sid)));
                }
                if val.starts_with(b"[") && val.ends_with(b"]") {
                    let syn_key =
                        self.parse_inline_bracket_array_key(ty_tok, val, *field_stream_hex, line)?;
                    return Ok(StagedFieldInit::ArrayKey { key: syn_key, line });
                }
                if val.starts_with(b"array_") {
                    return Ok(StagedFieldInit::ArrayKey {
                        key: val.to_vec(),
                        line,
                    });
                }
                let raw_i32 =
                    parse_i32_or_u32_bits_with_hex_mode(val, *field_stream_hex, line)? as i32;
                Ok(StagedFieldInit::Ready(FieldValue::I32(raw_i32)))
            }
            Type::Void => Err(ParseError {
                line,
                message: "field cannot have `void` type".into(),
            }),
        }
    }

    fn parse_inline_bracket_array_key(
        &mut self,
        ty_tok: &[u8],
        val: &[u8],
        stream_hex: bool,
        line: usize,
    ) -> Result<Vec<u8>, ParseError> {
        struct InlineArrNode {
            elem_ty: Vec<u8>,
            inner: Vec<u8>,
            child_indices: Vec<usize>,
        }

        let Some(root_elem_ty) = ty_tok.strip_suffix(b"[]") else {
            return Err(ParseError {
                line,
                message: format!(
                    "inline `[...]` array initializer requires an array field type, got `{}`",
                    String::from_utf8_lossy(ty_tok)
                ),
            });
        };
        let mut nodes = vec![InlineArrNode {
            elem_ty: root_elem_ty.to_vec(),
            inner: trim_ascii(&val[1..val.len() - 1]).to_vec(),
            child_indices: Vec::new(),
        }];

        // Pass 1: expand nested `[...]` dimensions iteratively in BFS order (0 recursion).
        let mut idx = 0usize;
        while idx < nodes.len() {
            if let Some(sub_ty) = nodes[idx].elem_ty.strip_suffix(b"[]") {
                let sub_ty_owned = sub_ty.to_vec();
                let inner_copy = nodes[idx].inner.clone();
                if !inner_copy.is_empty() {
                    let parts = split_comma_outside_quotes_and_braces(&inner_copy, line)?;
                    let mut children = Vec::with_capacity(parts.len());
                    for part in parts {
                        let p = trim_ascii(part);
                        if p.len() < 2 || !p.starts_with(b"[") || !p.ends_with(b"]") {
                            return Err(ParseError {
                                line,
                                message: format!(
                                    "expected nested `[...]` element for `{}` array initializer",
                                    String::from_utf8_lossy(ty_tok)
                                ),
                            });
                        }
                        let c_idx = nodes.len();
                        nodes.push(InlineArrNode {
                            elem_ty: sub_ty_owned.clone(),
                            inner: trim_ascii(&p[1..p.len() - 1]).to_vec(),
                            child_indices: Vec::new(),
                        });
                        children.push(c_idx);
                    }
                    nodes[idx].child_indices = children;
                }
            }
            idx += 1;
        }

        // Pass 2: materialize synthetic literal arrays bottom-up so children precede parents.
        let mut node_keys: Vec<Vec<u8>> = vec![Vec::new(); nodes.len()];
        for n_idx in (0..nodes.len()).rev() {
            let items = if nodes[n_idx].elem_ty.ends_with(b"[]") {
                nodes[n_idx]
                    .child_indices
                    .iter()
                    .map(|&c_idx| StagedLitItem::ArrayRef {
                        key: node_keys[c_idx].clone(),
                        line,
                    })
                    .collect()
            } else {
                self.parse_1d_inline_bracket_items(
                    &nodes[n_idx].elem_ty,
                    &nodes[n_idx].inner,
                    stream_hex,
                    line,
                )?
            };
            let syn_key = format!("__inline_field_arr_{}", self.literal_arrays.len()).into_bytes();
            self.literal_arrays.push(StagedLiteralArray {
                explicit_idx: None,
                key: syn_key.clone(),
                items,
            });
            node_keys[n_idx] = syn_key;
        }
        Ok(node_keys.swap_remove(0))
    }

    fn parse_1d_inline_bracket_items(
        &mut self,
        elem_ty: &[u8],
        inner: &[u8],
        stream_hex: bool,
        line: usize,
    ) -> Result<Vec<StagedLitItem>, ParseError> {
        if matches!(elem_ty, b"std.core.String" | b"panda.String" | b"string") {
            if inner.is_empty() {
                return Ok(vec![StagedLitItem::Ready(LiteralValue::ArrayString(
                    Vec::new(),
                ))]);
            }
            let parts = split_comma_outside_quotes_and_braces(inner, line)?;
            let mut sids = Vec::with_capacity(parts.len());
            for p in parts {
                let s = unescape_outer_quoted_string(trim_ascii(p), line)?;
                sids.push(self.intern_bytes(&s));
            }
            return Ok(vec![StagedLitItem::Ready(LiteralValue::ArrayString(sids))]);
        }

        let parts = if inner.is_empty() {
            Vec::new()
        } else {
            split_comma_outside_quotes_and_braces(inner, line)?
        };

        // Boxed `ets2panda` wrapper array defaults (`@interface` fields) are stored
        // as tagged `LiteralArray`s (`LiteralValue::Bool` / `Integer` / `BigInt` /
        // `Float` / `Double`).
        match elem_ty {
            b"std.core.Boolean" => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    out.push(StagedLitItem::Ready(LiteralValue::Bool(parse_bool_tok(
                        p, line,
                    )?)));
                }
                return Ok(out);
            }
            b"std.core.Byte" => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    let v = parse_signed_int_with_hex_mode(p, 8, stream_hex, line)? as i8;
                    out.push(StagedLitItem::Ready(LiteralValue::Integer(
                        i32::from(v) as u32
                    )));
                }
                return Ok(out);
            }
            b"std.core.Short" => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    let v = parse_signed_int_with_hex_mode(p, 16, stream_hex, line)? as i16;
                    out.push(StagedLitItem::Ready(LiteralValue::Integer(
                        i32::from(v) as u32
                    )));
                }
                return Ok(out);
            }
            b"std.core.Char" => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    let v = parse_unsigned_int_with_hex_mode(p, 16, stream_hex, line)? as u16;
                    out.push(StagedLitItem::Ready(LiteralValue::Integer(u32::from(v))));
                }
                return Ok(out);
            }
            b"std.core.Int" => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    let v = parse_i32_or_u32_bits_with_hex_mode(p, stream_hex, line)?;
                    out.push(StagedLitItem::Ready(LiteralValue::Integer(v)));
                }
                return Ok(out);
            }
            b"std.core.Long" => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    let v = parse_i64_or_u64_bits_with_hex_mode(p, stream_hex, line)?;
                    out.push(StagedLitItem::Ready(LiteralValue::BigInt(v)));
                }
                return Ok(out);
            }
            b"std.core.Float" => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    let v = parse_f64_tok(p, line)? as f32;
                    out.push(StagedLitItem::Ready(LiteralValue::Float(v)));
                }
                return Ok(out);
            }
            b"std.core.Double" => {
                let mut out = Vec::with_capacity(parts.len());
                for p in parts {
                    let v = parse_f64_tok(p, line)?;
                    out.push(StagedLitItem::Ready(LiteralValue::Double(v)));
                }
                return Ok(out);
            }
            _ => {}
        }

        if !is_homogeneous_array_elem_type(elem_ty) && static_prim_mangled_code(elem_ty).is_none() {
            return self.parse_record_ref_array_items(elem_ty, &parts, stream_hex, line);
        }

        let body_line = (line, inner.to_vec());
        let slice = if inner.is_empty() {
            &[][..]
        } else {
            std::slice::from_ref(&body_line)
        };
        let hom = self.parse_homogeneous_array_body(elem_ty, parts.len(), slice, line)?;
        Ok(vec![StagedLitItem::Ready(hom)])
    }

    // -----------------------------------------------------------------------
    // 3. `.function` & Static Bytecode Body Parsing
    // -----------------------------------------------------------------------

    fn parse_function_block(
        &mut self,
        raw_lines: &[&[u8]],
        start_idx: usize,
    ) -> Result<usize, ParseError> {
        let header_line = start_idx + 1;
        let first_clean = trim_ascii(strip_comment_outside_quotes(raw_lines[start_idx]));
        let rest = trim_ascii(&first_clean[b".function".len()..]);
        if rest.is_empty() {
            return Err(ParseError {
                line: header_line,
                message: "missing return type and name in `.function`".into(),
            });
        }

        let (ret_tok, after_ret) = split_type_or_name_prefix(rest, header_line)?;
        let after_ret = trim_ascii(after_ret);
        let Some(open_paren) = find_byte_outside_quotes(after_ret, b'(') else {
            return Err(ParseError {
                line: header_line,
                message: "missing `(` in `.function` signature".into(),
            });
        };
        let full_name = trim_ascii(&after_ret[..open_paren]);
        if full_name.is_empty() {
            return Err(ParseError {
                line: header_line,
                message: "empty function name in `.function`".into(),
            });
        }
        let from_paren = &after_ret[open_paren + 1..];
        let Some(close_paren) = find_byte_outside_quotes(from_paren, b')') else {
            return Err(ParseError {
                line: header_line,
                message: "missing `)` in `.function` parameter list".into(),
            });
        };
        let params_raw = trim_ascii(&from_paren[..close_paren]);
        let after_paren = trim_ascii(&from_paren[close_paren + 1..]);

        let (attrs_opt, trailing_after_attrs) =
            extract_optional_angle_attrs(after_paren, header_line)?;
        let trailing = trim_ascii(trailing_after_attrs);

        let (has_body, inline_close) = match trailing {
            b"" => (false, false),
            b"{" => (true, false),
            _ if trailing.starts_with(b"{") && trailing.ends_with(b"}") => {
                let inner = trim_ascii(&trailing[1..trailing.len() - 1]);
                if !inner.is_empty() {
                    return Err(ParseError {
                        line: header_line,
                        message: "inline `.function` instructions must be on separate lines".into(),
                    });
                }
                (true, true)
            }
            _ => {
                return Err(ParseError {
                    line: header_line,
                    message: format!(
                        "unexpected tokens `{}` after `.function` header",
                        String::from_utf8_lossy(trailing)
                    ),
                });
            }
        };

        // Parse attributes first so `is_static` / `ctor` / `cctor` / `external` are known.
        let mut flags = AccessFlags::empty();
        let mut is_external = false;
        let mut has_ctor_attr = false;
        let mut has_cctor_attr = false;
        let mut ann_sm = AnnAttrStateMachine::default();

        if let Some(attr_bytes) = attrs_opt {
            for attr in split_angle_attr_items(attr_bytes, header_line)? {
                if ann_sm.try_consume(attr, header_line)? {
                    continue;
                }
                match attr {
                    b"static" => flags |= AccessFlags::STATIC,
                    b"external" => is_external = true,
                    b"native" => flags |= AccessFlags::NATIVE,
                    b"noimpl" | b"ets.abstract" | b"abstract" => flags |= AccessFlags::ABSTRACT,
                    b"ctor" => {
                        has_ctor_attr = true;
                        flags |= AccessFlags::CONSTRUCTOR;
                    }
                    b"cctor" => {
                        has_cctor_attr = true;
                        flags |= AccessFlags::CONSTRUCTOR;
                    }
                    b"final" => flags |= AccessFlags::FINAL,
                    b"ets.synthetic" | b"synthetic" => flags |= AccessFlags::SYNTHETIC,
                    b"varargs" => flags |= AccessFlags::VARARGS,
                    b"synchronized" => flags |= AccessFlags::SYNCHRONIZED,
                    b"access.function=public" => flags |= AccessFlags::PUBLIC,
                    b"access.function=protected" => flags |= AccessFlags::PROTECTED,
                    b"access.function=private" => flags |= AccessFlags::PRIVATE,
                    _ => {
                        return Err(ParseError {
                            line: header_line,
                            message: format!(
                                "unknown `.function` attribute `{}`",
                                String::from_utf8_lossy(attr)
                            ),
                        });
                    }
                }
            }
        }
        let anns = self.lower_raw_annotations(ann_sm.finish(header_line)?)?;

        let (return_type, _) = self.resolve_type(ret_tok, true, header_line)?;

        // Parse parameter list `(<param_ty> a0, <param_ty> a1, ...)`.
        let mut pandasm_param_types = Vec::new();
        if !params_raw.is_empty() {
            let param_items = split_comma_outside_quotes_and_braces(params_raw, header_line)?;
            for (expected_idx, p_item) in param_items.into_iter().enumerate() {
                let p_trimmed = trim_ascii(p_item);
                let (pty_tok, after_pty) = split_type_or_name_prefix(p_trimmed, header_line)?;
                let pname_tok = trim_ascii(after_pty);
                if !pname_tok.is_empty() {
                    let Some(k_str) = pname_tok
                        .strip_prefix(b"a")
                        .and_then(|s| std::str::from_utf8(s).ok())
                    else {
                        return Err(ParseError {
                            line: header_line,
                            message: format!(
                                "invalid parameter register `{}` (expected `a{expected_idx}`)",
                                String::from_utf8_lossy(pname_tok)
                            ),
                        });
                    };
                    let parsed_k = k_str.parse::<usize>().map_err(|_| ParseError {
                        line: header_line,
                        message: format!(
                            "invalid parameter register `{}`",
                            String::from_utf8_lossy(pname_tok)
                        ),
                    })?;
                    if parsed_k != expected_idx {
                        return Err(ParseError {
                            line: header_line,
                            message: format!(
                                "parameter register `a{parsed_k}` out of sequence (expected `a{expected_idx}`)"
                            ),
                        });
                    }
                }
                let (pty, _) = self.resolve_type(pty_tok, false, header_line)?;
                pandasm_param_types.push(pty);
            }
        }

        let is_static = flags.contains(AccessFlags::STATIC);
        let (owner_desc_sid, raw_member_name) = self.split_function_owner_and_name(
            full_name,
            is_static,
            &pandasm_param_types,
            header_line,
        )?;

        if !is_static && pandasm_param_types.is_empty() {
            return Err(ParseError {
                line: header_line,
                message: format!(
                    "non-static `.function {}` must declare receiver parameter `a0`",
                    String::from_utf8_lossy(full_name)
                ),
            });
        }
        let arg_types = if is_static {
            pandasm_param_types.clone()
        } else {
            pandasm_param_types[1..].to_vec()
        };

        let (canonical_name_bytes, pandasm_short_name) = if has_ctor_attr
            || raw_member_name == b"_ctor_"
            || raw_member_name == b"<ctor>"
        {
            flags |= AccessFlags::CONSTRUCTOR;
            (STATIC_ETS_CTOR_NAME.as_bytes().to_vec(), b"_ctor_".to_vec())
        } else if has_cctor_attr || raw_member_name == b"_cctor_" || raw_member_name == b"<cctor>" {
            flags |= AccessFlags::CONSTRUCTOR;
            (
                STATIC_ETS_CCTOR_NAME.as_bytes().to_vec(),
                b"_cctor_".to_vec(),
            )
        } else {
            (raw_member_name.to_vec(), raw_member_name.to_vec())
        };
        let method_name_sid = self.intern_bytes(&canonical_name_bytes);

        let mut body_lines: Vec<(usize, &[u8])> = Vec::new();
        let next_idx = if !has_body || inline_close {
            start_idx + 1
        } else {
            let mut cur = start_idx + 1;
            let mut closed = false;
            while cur < raw_lines.len() {
                let lno = cur + 1;
                let clean = trim_ascii(strip_comment_outside_quotes(raw_lines[cur]));
                cur += 1;
                if clean.is_empty() {
                    continue;
                }
                if clean == b"}" {
                    closed = true;
                    break;
                }
                body_lines.push((lno, clean));
            }
            if !closed {
                return Err(ParseError {
                    line: header_line,
                    message: format!(
                        "unclosed `.function {}` body (missing `}}`)",
                        String::from_utf8_lossy(full_name)
                    ),
                });
            }
            cur
        };

        let body = if has_body {
            if is_external {
                return Err(ParseError {
                    line: header_line,
                    message: "external `.function` cannot define a body".into(),
                });
            }
            Some(self.parse_function_body(
                &body_lines,
                pandasm_param_types.len() as u32,
                header_line,
            )?)
        } else {
            None
        };

        let fn_lang = self.file_lang;
        let is_global_owner = self.strings.resolve(owner_desc_sid) == Some("L_GLOBAL;");
        let owner_cls = self.ensure_class(owner_desc_sid);
        if !is_external
            && owner_cls.is_external
            && !owner_cls.explicitly_declared
            && is_global_owner
        {
            // If a defined method is declared on `_GLOBAL` (`L_GLOBAL;`) without
            // an explicit `.record _GLOBAL`, synthesize `_GLOBAL` as a defined
            // PUBLIC class matching `ark_asm`.
            owner_cls.is_external = false;
            owner_cls.access_flags |= AccessFlags::PUBLIC;
        }
        let owner_cls = self.ensure_class(owner_desc_sid);
        if !is_external && owner_cls.is_external {
            return Err(ParseError {
                line: header_line,
                message: format!(
                    "defined `.function {}` cannot belong to `<external>` record",
                    String::from_utf8_lossy(full_name)
                ),
            });
        }
        owner_cls.methods.push(StagedMethod {
            name: method_name_sid,
            pandasm_short_name,
            return_type,
            arg_types,
            pandasm_param_types,
            access_flags: flags,
            is_external,
            source_lang: fn_lang,
            anns,
            body,
        });

        Ok(next_idx)
    }

    fn split_function_owner_and_name<'a>(
        &mut self,
        full_name: &'a [u8],
        is_static: bool,
        pandasm_param_types: &[Type],
        line: usize,
    ) -> Result<(StringId, &'a [u8]), ParseError> {
        if let Some(dot_pos) = rfind_dot_at_brace_depth_zero(full_name) {
            let owner_part = trim_ascii(&full_name[..dot_pos]);
            let member_part = trim_ascii(&full_name[dot_pos + 1..]);
            if owner_part.is_empty() || member_part.is_empty() {
                return Err(ParseError {
                    line,
                    message: format!(
                        "malformed function name `{}`",
                        String::from_utf8_lossy(full_name)
                    ),
                });
            }
            let owner_sid = self.resolve_record_descriptor(owner_part, line)?;
            return Ok((owner_sid, member_part));
        }

        // Bare function name without `.` at brace depth 0:
        // - For instance methods (`!is_static`) on system array/union types,
        //   `a0` (`pandasm_param_types[0]`) is the owning receiver type.
        // - For static functions, the owner is `L_GLOBAL;`.
        if !is_static && let Some(Type::Reference(recv_sid)) = pandasm_param_types.first() {
            return Ok((*recv_sid, full_name));
        }
        let global_sid = self.intern_str("L_GLOBAL;");
        self.ensure_class(global_sid);
        Ok((global_sid, full_name))
    }

    fn parse_function_body(
        &mut self,
        body_lines: &[(usize, &[u8])],
        num_args: u32,
        fn_line: usize,
    ) -> Result<StagedMethodBody, ParseError> {
        struct PendingInsn<'a> {
            line: usize,
            mnemonic: &'a str,
            ops: Vec<UnresolvedRegOrOp>,
        }
        struct PendingCatch<'a> {
            line: usize,
            exc_type: Option<StringId>,
            try_begin: &'a [u8],
            try_end: &'a [u8],
            catch_begin: &'a [u8],
            catch_end: Option<&'a [u8]>,
        }

        let mut labels: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut pending_insns: Vec<PendingInsn<'_>> = Vec::new();
        let mut pending_catches: Vec<PendingCatch<'_>> = Vec::new();
        let mut entity_slots: Vec<((StaticEntityKind, u32), StagedEntityTarget)> = Vec::new();
        let mut next_raw_entity_id: [u32; 5] = [0; 5];
        let mut max_vreg_seen: Option<u16> = None;

        for &(line, mut cur) in body_lines {
            // Strip any leading labels (`foo: bar: ldai 1` or standalone `label:` / `:`).
            loop {
                if cur == b":" {
                    if labels
                        .insert(Vec::new(), pending_insns.len() as u32)
                        .is_some()
                    {
                        return Err(ParseError {
                            line,
                            message: "duplicate unnamed `:` label in function body".into(),
                        });
                    }
                    cur = b"";
                    break;
                }
                if let Some(colon_pos) = find_leading_label_colon(cur) {
                    let lbl = trim_ascii(&cur[..colon_pos]);
                    if lbl.is_empty() {
                        return Err(ParseError {
                            line,
                            message: "empty label prefix before instruction".into(),
                        });
                    }
                    if labels
                        .insert(lbl.to_vec(), pending_insns.len() as u32)
                        .is_some()
                    {
                        return Err(ParseError {
                            line,
                            message: format!(
                                "duplicate label `{}` in function body",
                                String::from_utf8_lossy(lbl)
                            ),
                        });
                    }
                    cur = trim_ascii(&cur[colon_pos + 1..]);
                    if cur.is_empty() {
                        break;
                    }
                } else {
                    break;
                }
            }

            if cur.is_empty() {
                continue;
            }

            if let Some(rest) = cur.strip_prefix(b".catchall")
                && rest.first().is_some_and(u8::is_ascii_whitespace)
            {
                let parts = split_comma_outside_quotes_and_braces(trim_ascii(rest), line)?;
                if parts.len() != 3 && parts.len() != 4 {
                    return Err(ParseError {
                        line,
                        message: "`.catchall` expects 3 or 4 labels (`try_begin, try_end, catch_begin [, catch_end]`)".into(),
                    });
                }
                pending_catches.push(PendingCatch {
                    line,
                    exc_type: None,
                    try_begin: trim_ascii(parts[0]),
                    try_end: trim_ascii(parts[1]),
                    catch_begin: trim_ascii(parts[2]),
                    catch_end: parts
                        .get(3)
                        .map(|s| trim_ascii(s))
                        .filter(|s| !s.is_empty()),
                });
                continue;
            }

            if let Some(rest) = cur.strip_prefix(b".catch")
                && rest.first().is_some_and(u8::is_ascii_whitespace)
            {
                let parts = split_comma_outside_quotes_and_braces(trim_ascii(rest), line)?;
                if parts.len() != 4 && parts.len() != 5 {
                    return Err(ParseError {
                        line,
                        message: "`.catch` expects 4 or 5 arguments (`<ExceptionType>, try_begin, try_end, catch_begin [, catch_end]`)".into(),
                    });
                }
                let exc_sid = self.resolve_record_descriptor(trim_ascii(parts[0]), line)?;
                pending_catches.push(PendingCatch {
                    line,
                    exc_type: Some(exc_sid),
                    try_begin: trim_ascii(parts[1]),
                    try_end: trim_ascii(parts[2]),
                    catch_begin: trim_ascii(parts[3]),
                    catch_end: parts
                        .get(4)
                        .map(|s| trim_ascii(s))
                        .filter(|s| !s.is_empty()),
                });
                continue;
            }

            // Parse `<mnemonic> [<static>] [<op0>, <op1>, ...]`.
            let (mnem_bytes, after_mnem) = match split_first_ws(cur) {
                Some(pair) => pair,
                None => (cur, &b""[..]),
            };
            let mnemonic = std::str::from_utf8(mnem_bytes).map_err(|_| ParseError {
                line,
                message: "non-ASCII instruction mnemonic".into(),
            })?;
            let Some(dummy) = dummy_static_insn(mnemonic) else {
                return Err(ParseError {
                    line,
                    message: format!("unknown static bytecode instruction `{mnemonic}`"),
                });
            };

            let mut operands_str = trim_ascii(after_mnem);
            let mut has_static_mod = false;
            if let Some(after_mod) = operands_str.strip_prefix(b"<static>")
                && (after_mod.is_empty() || after_mod[0].is_ascii_whitespace())
            {
                if !dummy.is_call() || dummy.is_call_virt() || dummy.is_initobj() {
                    return Err(ParseError {
                        line,
                        message: format!("`<static>` modifier is not valid on `{mnemonic}`"),
                    });
                }
                has_static_mod = true;
                operands_str = trim_ascii(after_mod);
            }

            let (expected_arr, expected_len) = dummy.operands_inline();
            let expected = &expected_arr[..expected_len];

            // Split operand tokens carefully: `lda.str "..."` has a single string
            // operand that may contain unescaped commas or quotes (`ark_disasm`).
            let raw_tokens: Vec<&[u8]> = if operands_str.is_empty() {
                Vec::new()
            } else if expected.len() == 1
                && matches!(
                    expected[0],
                    StaticOperand::Entity(StaticEntityKind::StringId, _)
                )
            {
                vec![operands_str]
            } else {
                split_insn_operands(operands_str, line)?
            };

            let staged_ops = self.stage_insn_operands(
                mnemonic,
                &dummy,
                expected,
                &raw_tokens,
                has_static_mod,
                &mut max_vreg_seen,
                &mut next_raw_entity_id,
                &mut entity_slots,
                line,
            )?;

            pending_insns.push(PendingInsn {
                line,
                mnemonic,
                ops: staged_ops,
            });
        }

        let num_vregs = match max_vreg_seen {
            Some(max_v) => u32::from(max_v) + 1,
            None => 0,
        };
        let insn_count = pending_insns.len() as u32;

        let mut insns = Vec::with_capacity(pending_insns.len());
        let mut raw_ops_buf: Vec<RawOperand> = Vec::with_capacity(StaticBytecode::MAX_OPERANDS);

        for pending in pending_insns {
            raw_ops_buf.clear();
            for op in pending.ops {
                let raw = match op {
                    UnresolvedRegOrOp::VReg(v) => RawOperand::R(v),
                    UnresolvedRegOrOp::AReg(k, line) => {
                        if u32::from(k) >= num_args {
                            return Err(ParseError {
                                line,
                                message: format!(
                                    "argument register `a{k}` out of range for function with {num_args} parameters"
                                ),
                            });
                        }
                        let slot = num_vregs
                            .checked_add(u32::from(k))
                            .and_then(|s| u16::try_from(s).ok())
                            .ok_or_else(|| ParseError {
                                line,
                                message: format!("register `a{k}` overflowed 16-bit frame index"),
                            })?;
                        RawOperand::R(slot)
                    }
                    UnresolvedRegOrOp::PadZeroReg => RawOperand::R(0),
                    UnresolvedRegOrOp::Imm(v) => RawOperand::I(v),
                    UnresolvedRegOrOp::Entity(eid) => RawOperand::E(eid),
                    UnresolvedRegOrOp::LabelIndex(target) => {
                        if target > insn_count {
                            return Err(ParseError {
                                line: pending.line,
                                message: format!(
                                    "jump target index {target} out of bounds for {insn_count} instructions"
                                ),
                            });
                        }
                        RawOperand::L(target)
                    }
                    UnresolvedRegOrOp::LabelName(name, line) => {
                        let Some(&target) = labels.get(&name) else {
                            return Err(ParseError {
                                line,
                                message: format!(
                                    "undefined jump label `{}`",
                                    String::from_utf8_lossy(&name)
                                ),
                            });
                        };
                        RawOperand::L(target)
                    }
                };
                raw_ops_buf.push(raw);
            }
            let bc = construct_static_insn(pending.mnemonic, &raw_ops_buf).ok_or_else(|| {
                ParseError {
                    line: pending.line,
                    message: format!(
                        "invalid operand shape for instruction `{}`",
                        pending.mnemonic
                    ),
                }
            })?;
            insns.push(bc);
        }

        // Validate wire encodability (register width & immediate width bounds, e.g.
        // 4-bit / 8-bit register constraints or 8-bit immediate bounds) upfront so
        // malformed `.pa` reports an exact 1-based `ParseError`!
        for (i, bc) in insns.iter().enumerate() {
            if crate::isa::encode_static(std::slice::from_ref(bc)).is_err() {
                // Note: jump targets to other instruction indices fail single-insn
                // encode when `Label(target > 1)`; skip single-insn probe on jumps
                // and validate full body below.
                if !bc.is_jump() {
                    let line = body_lines.get(i).map_or(fn_line, |&(l, _)| l);
                    return Err(ParseError {
                        line,
                        message: format!(
                            "operands out of wire range for static instruction `{}`",
                            bc.mnemonic()
                        ),
                    });
                }
            }
        }
        if !insns.is_empty() && crate::isa::encode_static(&insns).is_err() {
            return Err(ParseError {
                line: fn_line,
                message: "static function body failed bytecode encoding (register or jump range out of bounds)".into(),
            });
        }

        // Resolve `.catch` / `.catchall` and group contiguous identical `(try_begin, len)`
        // blocks into `TryBlock`s.
        let resolve_catch_lbl = |tok: &[u8], line: usize| -> Result<u32, ParseError> {
            let key = if tok == b":" { &b""[..] } else { tok };
            if let Some(&pos) = labels.get(key) {
                return Ok(pos);
            }
            Err(ParseError {
                line,
                message: format!(
                    "undefined label `{}` in `.catch` / `.catchall`",
                    String::from_utf8_lossy(tok)
                ),
            })
        };

        let mut try_blocks: Vec<TryBlock> = Vec::new();
        for pc in pending_catches {
            let tb_start = resolve_catch_lbl(pc.try_begin, pc.line)?;
            let tb_end = resolve_catch_lbl(pc.try_end, pc.line)?;
            if tb_end < tb_start || tb_end > insn_count {
                return Err(ParseError {
                    line: pc.line,
                    message: "invalid `.catch` try range (`try_end < try_begin` or out of bounds)"
                        .into(),
                });
            }
            let tb_len = tb_end - tb_start;
            let cb_start = resolve_catch_lbl(pc.catch_begin, pc.line)?;
            if cb_start > insn_count {
                return Err(ParseError {
                    line: pc.line,
                    message: "`.catch` handler start out of bounds".into(),
                });
            }
            let cb_len = match pc.catch_end {
                Some(end_tok) => {
                    let cb_end = resolve_catch_lbl(end_tok, pc.line)?;
                    if cb_end < cb_start || cb_end > insn_count {
                        return Err(ParseError {
                            line: pc.line,
                            message: "invalid `.catch` handler end range".into(),
                        });
                    }
                    cb_end - cb_start
                }
                None => 0,
            };
            let cb = CatchBlock {
                type_class: pc.exc_type,
                handler: cb_start,
                len: cb_len,
            };
            if let Some(last_tb) = try_blocks.last_mut()
                && last_tb.start == tb_start
                && last_tb.len == tb_len
            {
                last_tb.catches.push(cb);
            } else {
                try_blocks.push(TryBlock {
                    start: tb_start,
                    len: tb_len,
                    catches: vec![cb],
                });
            }
        }

        Ok(StagedMethodBody {
            num_vregs,
            num_args,
            insns,
            entity_slots,
            try_blocks,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "opcode-driven operand staging threads register tracker and entity slot table"
    )]
    fn stage_insn_operands(
        &mut self,
        mnemonic: &str,
        dummy: &StaticBytecode,
        expected: &[StaticOperand],
        raw_tokens: &[&[u8]],
        has_static_mod: bool,
        max_vreg_seen: &mut Option<u16>,
        next_raw_entity_id: &mut [u32; 5],
        entity_slots: &mut Vec<((StaticEntityKind, u32), StagedEntityTarget)>,
        line: usize,
    ) -> Result<Vec<UnresolvedRegOrOp>, ParseError> {
        // Check the 12 `id_shift` variable-register call variants!
        if let Some((max_regs, has_trailing_acc_imm)) = id_shift_call_shape(mnemonic) {
            let min_toks = 1 + usize::from(has_trailing_acc_imm);
            let max_toks = 1 + max_regs + usize::from(has_trailing_acc_imm);
            if raw_tokens.len() < min_toks || raw_tokens.len() > max_toks {
                return Err(ParseError {
                    line,
                    message: format!(
                        "`{mnemonic}` expects {min_toks}..={max_toks} operands, got {}",
                        raw_tokens.len()
                    ),
                });
            }
            let mut out = Vec::with_capacity(max_toks);
            out.push(self.stage_single_operand(
                mnemonic,
                dummy,
                StaticOperand::Entity(StaticEntityKind::MethodId, 0),
                raw_tokens[0],
                has_static_mod,
                max_vreg_seen,
                next_raw_entity_id,
                entity_slots,
                line,
            )?);
            let reg_end = raw_tokens.len() - usize::from(has_trailing_acc_imm);
            let provided_regs = reg_end - 1;
            for &rtok in &raw_tokens[1..reg_end] {
                out.push(parse_reg_operand(rtok, max_vreg_seen, line)?);
            }
            for _ in provided_regs..max_regs {
                out.push(UnresolvedRegOrOp::PadZeroReg);
            }
            if has_trailing_acc_imm {
                let imm_tok = raw_tokens[raw_tokens.len() - 1];
                let imm_val = parse_insn_immediate(mnemonic, imm_tok, line)?;
                out.push(UnresolvedRegOrOp::Imm(imm_val));
            }
            return Ok(out);
        }

        if raw_tokens.len() != expected.len() {
            return Err(ParseError {
                line,
                message: format!(
                    "`{mnemonic}` expects {} operand(s), got {}",
                    expected.len(),
                    raw_tokens.len()
                ),
            });
        }

        let mut out = Vec::with_capacity(expected.len());
        for (&exp, &tok) in expected.iter().zip(raw_tokens) {
            out.push(self.stage_single_operand(
                mnemonic,
                dummy,
                exp,
                tok,
                has_static_mod,
                max_vreg_seen,
                next_raw_entity_id,
                entity_slots,
                line,
            )?);
        }
        Ok(out)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "single-operand stager resolves typed entities against parser pools"
    )]
    fn stage_single_operand(
        &mut self,
        mnemonic: &str,
        dummy: &StaticBytecode,
        expected: StaticOperand,
        tok: &[u8],
        has_static_mod: bool,
        max_vreg_seen: &mut Option<u16>,
        next_raw_entity_id: &mut [u32; 5],
        entity_slots: &mut Vec<((StaticEntityKind, u32), StagedEntityTarget)>,
        line: usize,
    ) -> Result<UnresolvedRegOrOp, ParseError> {
        match expected {
            StaticOperand::Reg(_) => parse_reg_operand(tok, max_vreg_seen, line),
            StaticOperand::Imm(_) => Ok(UnresolvedRegOrOp::Imm(parse_insn_immediate(
                mnemonic, tok, line,
            )?)),
            StaticOperand::Label(_) => {
                if let Ok(s) = std::str::from_utf8(tok)
                    && let Ok(n) = s.parse::<u32>()
                {
                    return Ok(UnresolvedRegOrOp::LabelIndex(n));
                }
                Ok(UnresolvedRegOrOp::LabelName(tok.to_vec(), line))
            }
            StaticOperand::Entity(kind, _) => {
                let slot_counter = &mut next_raw_entity_id[kind as usize];
                let raw_id = *slot_counter;
                *slot_counter = slot_counter.saturating_add(1);

                let target = match kind {
                    StaticEntityKind::StringId => {
                        let bytes = unescape_outer_quoted_string(tok, line)?;
                        StagedEntityTarget::String(self.intern_bytes(&bytes))
                    }
                    StaticEntityKind::TypeId => {
                        let (ty, desc) = self.resolve_type(tok, false, line)?;
                        StagedEntityTarget::Type { ty, desc }
                    }
                    StaticEntityKind::FieldId => {
                        let (owner_desc, fname) = self.split_field_operand(tok, line)?;
                        let (_, is_static_op) = classify_field_opcode(dummy);
                        StagedEntityTarget::Field {
                            owner_desc,
                            field_name: fname,
                            is_static_op,
                            line,
                        }
                    }
                    StaticEntityKind::MethodId => StagedEntityTarget::Method {
                        sig: tok.to_vec(),
                        has_static_mod,
                        is_initobj: dummy.is_initobj(),
                        is_virt: dummy.is_call_virt(),
                        line,
                    },
                    StaticEntityKind::LiteralarrayId => StagedEntityTarget::LiteralArray {
                        key: tok.to_vec(),
                        line,
                    },
                };
                entity_slots.push(((kind, raw_id), target));
                Ok(UnresolvedRegOrOp::Entity(raw_id))
            }
        }
    }

    fn split_field_operand(
        &mut self,
        tok: &[u8],
        line: usize,
    ) -> Result<(StringId, StringId), ParseError> {
        if let Some(dot_pos) = rfind_dot_at_brace_depth_zero(tok) {
            let owner_part = trim_ascii(&tok[..dot_pos]);
            let field_part = trim_ascii(&tok[dot_pos + 1..]);
            if owner_part.is_empty() || field_part.is_empty() {
                return Err(ParseError {
                    line,
                    message: format!(
                        "malformed field reference `{}`",
                        String::from_utf8_lossy(tok)
                    ),
                });
            }
            let owner_sid = self.resolve_record_descriptor(owner_part, line)?;
            let field_sid = self.intern_bytes(field_part);
            return Ok((owner_sid, field_sid));
        }
        let global_sid = self.intern_str("L_GLOBAL;");
        self.ensure_class(global_sid);
        let field_sid = self.intern_bytes(tok);
        Ok((global_sid, field_sid))
    }

    // -----------------------------------------------------------------------
    // 4. Sequential `ets.annotation.*` Lowering (Iterative, Zero Recursion)
    // -----------------------------------------------------------------------

    fn lower_raw_annotations(
        &mut self,
        raw_anns: Vec<RawParsedAnn>,
    ) -> Result<StagedAnnGroup, ParseError> {
        if raw_anns.is_empty() {
            return Ok(StagedAnnGroup::default());
        }

        // First convert each `RawParsedAnn` into a `StagedAnnNode` while recording
        // available `id -> Vec<node_idx>` definitions in left-to-right order so
        // nested `id_*` references resolve to the nearest preceding definition
        // (matching `static_emit.rs` post-order emission) or forward definition.
        let mut id_defs: HashMap<Vec<u8>, Vec<usize>> = HashMap::new();
        for (i, raw) in raw_anns.iter().enumerate() {
            if let Some(ref id) = raw.id {
                id_defs.entry(id.clone()).or_default().push(i);
            }
        }

        let mut nodes: Vec<StagedAnnNode> = Vec::with_capacity(raw_anns.len());
        let mut child_referenced = vec![false; raw_anns.len()];

        for (node_idx, raw) in raw_anns.iter().enumerate() {
            let class_desc = self.resolve_record_descriptor(&raw.class_name, raw.line)?;
            let mut elems = Vec::with_capacity(raw.elements.len());
            for elem in &raw.elements {
                let name_sid = self.intern_bytes(&elem.name);
                let val =
                    self.lower_raw_ann_elem(elem, node_idx, &id_defs, &mut child_referenced)?;
                elems.push((name_sid, val));
            }
            nodes.push(StagedAnnNode {
                bucket: raw.bucket,
                class_desc,
                elements: elems,
                is_root: true,
            });
        }

        for (i, &is_child) in child_referenced.iter().enumerate() {
            if is_child {
                nodes[i].is_root = false;
            }
        }

        // Iterative cycle check over `StagedAnnNode` -> `ChildAnn` edges!
        let mut color = vec![0u8; nodes.len()];
        let mut dfs: Vec<(usize, bool)> = Vec::new();
        for root in 0..nodes.len() {
            if color[root] != 0 {
                continue;
            }
            dfs.push((root, false));
            while let Some((u, leaving)) = dfs.pop() {
                if leaving {
                    color[u] = 2;
                    continue;
                }
                if color[u] == 2 {
                    continue;
                }
                if color[u] == 1 {
                    return Err(ParseError {
                        line: raw_anns[u].line,
                        message: "cyclic nested `ets.annotation.id` reference".into(),
                    });
                }
                color[u] = 1;
                dfs.push((u, true));
                for (_, val) in &nodes[u].elements {
                    match val {
                        StagedAnnVal::Scalar(StagedAnnScalar::ChildAnn(c)) => {
                            if color[*c] == 1 {
                                return Err(ParseError {
                                    line: raw_anns[u].line,
                                    message: "cyclic nested `ets.annotation.id` reference".into(),
                                });
                            }
                            if color[*c] == 0 {
                                dfs.push((*c, false));
                            }
                        }
                        StagedAnnVal::Array { items, .. } => {
                            for item in items {
                                if let StagedAnnScalar::ChildAnn(c) = item {
                                    if color[*c] == 1 {
                                        return Err(ParseError {
                                            line: raw_anns[u].line,
                                            message: "cyclic nested `ets.annotation.id` reference"
                                                .into(),
                                        });
                                    }
                                    if color[*c] == 0 {
                                        dfs.push((*c, false));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        Ok(StagedAnnGroup { nodes })
    }

    fn lower_raw_ann_elem(
        &mut self,
        elem: &RawParsedElem,
        owner_node_idx: usize,
        id_defs: &HashMap<Vec<u8>, Vec<usize>>,
        child_referenced: &mut [bool],
    ) -> Result<StagedAnnVal, ParseError> {
        let line = elem.line;
        let etype = elem
            .elem_type
            .as_deref()
            .unwrap_or(if elem.component_type.is_some() {
                b"array"
            } else {
                b"string"
            });

        if etype == b"array" {
            let items_raw = extract_ann_array_raw_items(&elem.raw_values, line)?;
            let comp_opt = elem.component_type.as_deref();
            if comp_opt.is_none() && items_raw.is_empty() {
                // Untyped empty `'H'` (`0x48` `AVT::Array`) annotation array!
                return Ok(StagedAnnVal::Array {
                    tag: AVT::Array as u8,
                    items: Vec::new(),
                });
            }
            let comp = match comp_opt {
                Some(c) => c,
                None => infer_ann_array_component_type(&items_raw, id_defs),
            };
            let tag = ann_array_tag_from_component(comp, line)?;
            let mut lowered_items = Vec::with_capacity(items_raw.len());
            for item_bytes in items_raw {
                lowered_items.push(self.lower_raw_ann_scalar(
                    comp,
                    &item_bytes,
                    owner_node_idx,
                    id_defs,
                    child_referenced,
                    line,
                )?);
            }
            return Ok(StagedAnnVal::Array {
                tag,
                items: lowered_items,
            });
        }

        let single_raw = elem.raw_values.last().map_or(&b""[..], |v| v.as_slice());
        Ok(StagedAnnVal::Scalar(self.lower_raw_ann_scalar(
            etype,
            single_raw,
            owner_node_idx,
            id_defs,
            child_referenced,
            line,
        )?))
    }

    fn lower_raw_ann_scalar(
        &mut self,
        ty_name: &[u8],
        raw_val: &[u8],
        owner_node_idx: usize,
        id_defs: &HashMap<Vec<u8>, Vec<usize>>,
        child_referenced: &mut [bool],
        line: usize,
    ) -> Result<StagedAnnScalar, ParseError> {
        let val = trim_ascii(raw_val);
        match ty_name {
            b"u1" => Ok(StagedAnnScalar::Ready(AnnotationValue::Bool(
                parse_bool_tok(val, line)?,
            ))),
            b"i8" => Ok(StagedAnnScalar::Ready(AnnotationValue::I8(
                parse_signed_or_hex_i64(val, 8, line)? as i8,
            ))),
            b"u8" => Ok(StagedAnnScalar::Ready(AnnotationValue::U8(
                parse_int_in_range(val, 0, i128::from(u8::MAX), line)? as u8,
            ))),
            b"i16" => Ok(StagedAnnScalar::Ready(AnnotationValue::I16(
                parse_signed_or_hex_i64(val, 16, line)? as i16,
            ))),
            b"u16" => Ok(StagedAnnScalar::Ready(AnnotationValue::U16(
                parse_int_in_range(val, 0, i128::from(u16::MAX), line)? as u16,
            ))),
            b"i32" => Ok(StagedAnnScalar::Ready(AnnotationValue::I32(
                parse_i32_or_u32_bits(val, line)? as i32,
            ))),
            b"u32" => Ok(StagedAnnScalar::Ready(AnnotationValue::U32(
                parse_i32_or_u32_bits(val, line)?,
            ))),
            b"i64" => Ok(StagedAnnScalar::Ready(AnnotationValue::I64(
                parse_signed_or_hex_i64(val, 64, line)?,
            ))),
            b"u64" => Ok(StagedAnnScalar::Ready(AnnotationValue::U64(parse_u64_tok(
                val, line,
            )?))),
            b"f32" => Ok(StagedAnnScalar::Ready(AnnotationValue::F32(
                parse_f64_tok(val, line)? as f32,
            ))),
            b"f64" => Ok(StagedAnnScalar::Ready(AnnotationValue::F64(parse_f64_tok(
                val, line,
            )?))),
            b"string" => {
                if val.is_empty() {
                    return Ok(StagedAnnScalar::Ready(AnnotationValue::StringNullptr));
                }
                let s = if val.starts_with(b"\"") {
                    unescape_outer_quoted_string(val, line)?
                } else {
                    val.to_vec()
                };
                let sid = self.intern_bytes(&s);
                Ok(StagedAnnScalar::Ready(AnnotationValue::String(sid)))
            }
            b"void" => Ok(StagedAnnScalar::Ready(AnnotationValue::Void)),
            b"record" => {
                let desc_sid = self.resolve_record_descriptor(val, line)?;
                Ok(StagedAnnScalar::Ready(AnnotationValue::Record(desc_sid)))
            }
            b"method" => {
                let (has_static_mod, clean_sig) = if let Some(rest) = val.strip_prefix(b"<static>")
                    && rest.first().is_some_and(u8::is_ascii_whitespace)
                {
                    (true, trim_ascii(rest))
                } else {
                    (false, val)
                };
                Ok(StagedAnnScalar::MethodSig {
                    sig: clean_sig.to_vec(),
                    has_static_mod,
                    line,
                })
            }
            b"enum" => Ok(StagedAnnScalar::EnumField {
                full_field: val.to_vec(),
                line,
            }),
            b"annotation" => {
                let Some(candidates) = id_defs.get(val) else {
                    return Err(ParseError {
                        line,
                        message: format!(
                            "unresolved nested `ets.annotation.id` `{}`",
                            String::from_utf8_lossy(val)
                        ),
                    });
                };
                let target_idx = candidates
                    .iter()
                    .copied()
                    .rev()
                    .find(|&idx| idx < owner_node_idx)
                    .or_else(|| {
                        candidates
                            .iter()
                            .copied()
                            .find(|&idx| idx != owner_node_idx)
                    })
                    .ok_or_else(|| ParseError {
                        line,
                        message: format!(
                            "self-referential `ets.annotation.id` `{}`",
                            String::from_utf8_lossy(val)
                        ),
                    })?;
                child_referenced[target_idx] = true;
                Ok(StagedAnnScalar::ChildAnn(target_idx))
            }
            b"lit_offset" => {
                if val.is_empty() {
                    Ok(StagedAnnScalar::Ready(AnnotationValue::LiteralArray(
                        Vec::new(),
                    )))
                } else {
                    Ok(StagedAnnScalar::LitArrayKey {
                        key: val.to_vec(),
                        line,
                    })
                }
            }
            _ => Err(ParseError {
                line,
                message: format!(
                    "unsupported `ets.annotation.element.type` `{}`",
                    String::from_utf8_lossy(ty_name)
                ),
            }),
        }
    }

    // -----------------------------------------------------------------------
    // 5. Post-Pass Linking & `File` Materialization
    // -----------------------------------------------------------------------

    fn finish(mut self) -> Result<File, ParseError> {
        // 5a. Ensure any undeclared method/field referenced in bytecode, `.array`,
        //     or annotations is auto-registered on its external (or declared) owner
        //     class BEFORE freezing dense `MethodIdx` and `FieldIdx` tables!
        let mut all_method_refs: Vec<PendingMethodRef> = Vec::new();
        let mut all_field_refs: Vec<PendingFieldRef> = Vec::new();

        for la in &self.literal_arrays {
            for item in &la.items {
                if let StagedLitItem::MethodRef { sig, line, .. } = item {
                    all_method_refs.push(PendingMethodRef {
                        sig: sig.clone(),
                        has_static_mod: false,
                        is_initobj: false,
                        is_virt: false,
                        line: *line,
                    });
                }
            }
        }

        let class_keys: Vec<StringId> = self.classes.keys().copied().collect();
        for &cid in &class_keys {
            let cls = &self.classes[&cid];
            collect_ann_refs(&cls.anns, &mut all_method_refs, &mut Vec::new());
            for fld in &cls.fields {
                collect_ann_refs(&fld.anns, &mut all_method_refs, &mut Vec::new());
            }
            let mut enum_refs = Vec::new();
            collect_ann_refs(&cls.anns, &mut Vec::new(), &mut enum_refs);
            for fld in &cls.fields {
                collect_ann_refs(&fld.anns, &mut Vec::new(), &mut enum_refs);
            }
            for mth in &cls.methods {
                collect_ann_refs(&mth.anns, &mut all_method_refs, &mut enum_refs);
                if let Some(body) = &mth.body {
                    for (insn_bc, ((kind, _), target)) in
                        find_entity_insns(&body.insns, &body.entity_slots)
                    {
                        match (kind, target) {
                            (
                                StaticEntityKind::MethodId,
                                StagedEntityTarget::Method {
                                    sig,
                                    has_static_mod,
                                    is_initobj,
                                    is_virt,
                                    line,
                                },
                            ) => {
                                all_method_refs.push(PendingMethodRef {
                                    sig: sig.clone(),
                                    has_static_mod: *has_static_mod,
                                    is_initobj: *is_initobj,
                                    is_virt: *is_virt,
                                    line: *line,
                                });
                            }
                            (
                                StaticEntityKind::FieldId,
                                StagedEntityTarget::Field {
                                    owner_desc,
                                    field_name,
                                    is_static_op,
                                    line,
                                },
                            ) => {
                                let (width, _) = classify_field_opcode(insn_bc);
                                all_field_refs.push(PendingFieldRef {
                                    owner_desc: *owner_desc,
                                    field_name: *field_name,
                                    width,
                                    is_static_op: *is_static_op,
                                    line: *line,
                                });
                            }
                            _ => {}
                        }
                    }
                }
            }
            for (full_enum, line) in enum_refs {
                let (owner_desc, fname) = self.split_field_operand(&full_enum, line)?;
                all_field_refs.push(PendingFieldRef {
                    owner_desc,
                    field_name: fname,
                    width: StaticBytecodeFieldWidth::Obj(owner_desc),
                    is_static_op: true,
                    line,
                });
            }
        }

        for r in all_field_refs {
            self.ensure_field_exists(r.owner_desc, r.field_name, r.width, r.is_static_op, r.line)?;
        }
        for r in all_method_refs {
            self.ensure_method_exists(&r.sig, r.has_static_mod, r.is_initobj, r.is_virt, r.line)?;
        }

        // 5b. Assign dense `LiteralArrayIdx` slots preserving explicit `array_<idx>` numbers!
        let mut lit_key_to_idx: HashMap<Vec<u8>, LiteralArrayIdx> = HashMap::new();
        let mut max_explicit: Option<u32> = None;
        for la in &self.literal_arrays {
            if let Some(eidx) = la.explicit_idx {
                max_explicit = Some(max_explicit.map_or(eidx, |m| m.max(eidx)));
            }
        }
        let mut next_auto_idx = max_explicit.map_or(0, |m| m + 1);
        let mut assigned_indices = Vec::with_capacity(self.literal_arrays.len());
        for la in &self.literal_arrays {
            let idx = match la.explicit_idx {
                Some(i) => i,
                None => {
                    let i = next_auto_idx;
                    next_auto_idx += 1;
                    i
                }
            };
            if lit_key_to_idx
                .insert(la.key.clone(), LiteralArrayIdx(idx))
                .is_some()
            {
                return Err(ParseError {
                    line: 1,
                    message: format!(
                        "duplicate `.array {}` declaration",
                        String::from_utf8_lossy(&la.key)
                    ),
                });
            }
            assigned_indices.push(idx);
        }

        // 5b-2. Under `.language eTS`, if any defined record declares a `<native>`
        //       coroutine wrapper `foo` paired with a defined `%%async-foo` method
        //       of identical `is_static` and parameter types, pre-register the
        //       external `Larkruntime/annotation/Async;` annotation class before
        //       freezing class/method indices.
        let async_ann_pair =
            if self.file_lang == SourceLang::ArkTs && self.has_ets_async_wrapper_pair() {
                let cls_sid = self.intern_str("Larkruntime/annotation/Async;");
                let val_sid = self.intern_str("value");
                self.ensure_class(cls_sid);
                Some((cls_sid, val_sid))
            } else {
                None
            };

        // 5c. Build frozen `(owner_desc, local_idx) -> MethodIdx / FieldIdx` tables!
        let mut method_idx_map: HashMap<(StringId, usize), MethodIdx> = HashMap::new();
        let mut field_idx_map: HashMap<(StringId, usize), FieldIdx> = HashMap::new();
        let mut flat_m = 0u32;
        let mut flat_f = 0u32;
        for (&cid, cls) in &self.classes {
            for f_local in 0..cls.fields.len() {
                field_idx_map.insert((cid, f_local), FieldIdx(flat_f));
                flat_f += 1;
            }
            for m_local in 0..cls.methods.len() {
                method_idx_map.insert((cid, m_local), MethodIdx(flat_m));
                flat_m += 1;
            }
        }

        // 5d. Materialize `file.literal_arrays`!
        let explicit_bound = max_explicit.map_or(0, |m| (m as usize) + 1);
        let total_lits = assigned_indices
            .iter()
            .copied()
            .max()
            .map_or(0, |m| (m as usize) + 1);
        let mut out_lits = vec![LiteralArray::new(Vec::new()); total_lits];
        let mut inline_slots: Vec<u32> = Vec::new();
        let mut pending_hex_lit_refs: Vec<PendingHexLitRef> = Vec::new();
        let staged_lits = std::mem::take(&mut self.literal_arrays);
        for (la, slot_u32) in staged_lits.into_iter().zip(assigned_indices) {
            if la.key.starts_with(b"__inline_field_arr_") {
                inline_slots.push(slot_u32);
            }
            let mut vals = Vec::with_capacity(la.items.len());
            for item in la.items {
                match item {
                    StagedLitItem::Ready(v) => vals.push(v),
                    StagedLitItem::ArrayRef { key, line } => {
                        if let Some(&target_idx) = lit_key_to_idx.get(&key) {
                            vals.push(LiteralValue::LiteralArray(target_idx));
                        } else if let Some(hex_off) = parse_hex_u32_lit_offset(&key) {
                            let val_pos = vals.len();
                            vals.push(LiteralValue::Integer(0));
                            pending_hex_lit_refs.push(PendingHexLitRef {
                                parent_slot: slot_u32 as usize,
                                value_pos: val_pos,
                                hex_offset: hex_off,
                                line,
                            });
                        } else {
                            return Err(ParseError {
                                line,
                                message: format!(
                                    "undefined literal array `{}`",
                                    String::from_utf8_lossy(&key)
                                ),
                            });
                        }
                    }
                    StagedLitItem::MethodRef { kind, sig, line } => {
                        let (owner_sid, m_local) = self.lookup_method_by_sig(&sig, None, line)?;
                        let midx = method_idx_map[&(owner_sid, m_local)];
                        let v = match kind {
                            StagedLitMethodKind::Method => LiteralValue::Method(midx),
                            StagedLitMethodKind::GeneratorMethod => {
                                LiteralValue::GeneratorMethod(midx)
                            }
                            StagedLitMethodKind::AsyncGeneratorMethod => {
                                LiteralValue::AsyncGeneratorMethod(midx)
                            }
                            StagedLitMethodKind::AsyncMethod => LiteralValue::AsyncMethod(midx),
                            StagedLitMethodKind::Getter => LiteralValue::Getter(midx),
                            StagedLitMethodKind::Setter => LiteralValue::Setter(midx),
                        };
                        vals.push(v);
                    }
                    StagedLitItem::RecordScalar {
                        record_mangled,
                        tok,
                        stream_hex,
                        line,
                    } => {
                        vals.push(self.materialize_record_scalar(
                            &record_mangled,
                            &tok,
                            stream_hex,
                            line,
                        )?);
                    }
                }
            }
            out_lits[slot_u32 as usize] = LiteralArray::new(vals);
        }

        if !pending_hex_lit_refs.is_empty() {
            self.resolve_pending_hex_lit_offsets(
                &mut out_lits,
                explicit_bound,
                &inline_slots,
                &pending_hex_lit_refs,
                &mut lit_key_to_idx,
                async_ann_pair,
            )?;
        }

        // Deduplicate inline field literal arrays against identical existing `.array` entries
        // so `.record` fields printed via `dump_inline_literal_array` reuse the existing
        // `LiteralArrayIdx` instead of growing duplicate `.array` blocks on round-trip!
        let mut inline_remap: HashMap<u32, LiteralArrayIdx> = HashMap::new();
        for slot_u32 in inline_slots {
            // Rewrite any child nested array references already remapped earlier.
            for v in &mut out_lits[slot_u32 as usize].values {
                if let LiteralValue::LiteralArray(child_idx) = v
                    && let Some(&mapped) = inline_remap.get(&child_idx.0)
                {
                    *child_idx = mapped;
                }
            }
            let candidate_vals = &out_lits[slot_u32 as usize].values;
            let found_pos = (0..explicit_bound)
                .find(|&pos| inline_literal_array_matches(&out_lits[pos].values, candidate_vals))
                .or_else(|| {
                    (explicit_bound..(slot_u32 as usize)).find(|&pos| {
                        !inline_remap.contains_key(&(pos as u32))
                            && inline_literal_array_matches(&out_lits[pos].values, candidate_vals)
                    })
                });
            if let Some(existing_pos) = found_pos {
                inline_remap.insert(slot_u32, LiteralArrayIdx(existing_pos as u32));
            }
        }
        if !inline_remap.is_empty() {
            // Trim trailing remapped synthetic arrays from the end of `out_lits`.
            while out_lits.len() > explicit_bound {
                let last_u32 = (out_lits.len() - 1) as u32;
                if inline_remap.contains_key(&last_u32) {
                    out_lits.pop();
                } else {
                    break;
                }
            }
        }

        // 5e. Materialize `Class`, `Field`, `Method`, `Annotations`, and `StaticMethodCode`!
        let staged_classes = std::mem::take(&mut self.classes);
        // First build a lightweight snapshot of classes/fields/methods for signature lookups
        // while we consume `staged_classes` — put `self.classes` back temporarily as lookup-only
        // by cloning only metadata needed, or resolve before consuming!
        self.classes = staged_classes;

        let cids_in_order: Vec<StringId> = self.classes.keys().copied().collect();
        let mut final_classes: BTreeMap<StringId, Class> = BTreeMap::new();

        for cid in cids_in_order {
            let cls_anns = self.materialize_ann_group(
                &self.classes[&cid].anns,
                &method_idx_map,
                &field_idx_map,
                &lit_key_to_idx,
                &out_lits,
            )?;

            let num_fields = self.classes[&cid].fields.len();
            let mut final_fields = Vec::with_capacity(num_fields);
            for f_i in 0..num_fields {
                let f_anns = self.materialize_ann_group(
                    &self.classes[&cid].fields[f_i].anns,
                    &method_idx_map,
                    &field_idx_map,
                    &lit_key_to_idx,
                    &out_lits,
                )?;
                let fld_ref = &self.classes[&cid].fields[f_i];
                let initial_value = match &fld_ref.init {
                    None => None,
                    Some(StagedFieldInit::Ready(fv)) => Some(fv.clone()),
                    Some(StagedFieldInit::ArrayKey { key, line }) => {
                        let raw_idx =
                            lit_key_to_idx.get(key).copied().ok_or_else(|| ParseError {
                                line: *line,
                                message: format!(
                                    "undefined field array initializer `{}`",
                                    String::from_utf8_lossy(key)
                                ),
                            })?;
                        let final_idx = inline_remap.get(&raw_idx.0).copied().unwrap_or(raw_idx);
                        Some(FieldValue::literal_array_ref(final_idx))
                    }
                };
                let fld_ref = &self.classes[&cid].fields[f_i];
                final_fields.push(Field {
                    name: fld_ref.name,
                    offset: 0,
                    field_type: fld_ref.field_type,
                    access_flags: fld_ref.access_flags,
                    is_external: fld_ref.is_external,
                    initial_value,
                    annotations: f_anns,
                });
            }

            let num_methods = self.classes[&cid].methods.len();
            let mut final_methods = Vec::with_capacity(num_methods);
            for m_i in 0..num_methods {
                let m_anns = self.materialize_ann_group(
                    &self.classes[&cid].methods[m_i].anns,
                    &method_idx_map,
                    &field_idx_map,
                    &lit_key_to_idx,
                    &out_lits,
                )?;
                let body_opt = match &self.classes[&cid].methods[m_i].body {
                    None => None,
                    Some(sbody) => {
                        let mut ent_pairs = Vec::with_capacity(sbody.entity_slots.len());
                        for &(key, ref target) in &sbody.entity_slots {
                            let eref = match target {
                                StagedEntityTarget::String(sid) => StaticEntityRef::string(*sid),
                                StagedEntityTarget::Type { ty, desc } => {
                                    StaticEntityRef::ty(*ty, *desc)
                                }
                                StagedEntityTarget::Field {
                                    owner_desc,
                                    field_name,
                                    is_static_op,
                                    line,
                                } => {
                                    let f_local = self
                                        .lookup_field_local(
                                            *owner_desc,
                                            *field_name,
                                            Some(*is_static_op),
                                        )
                                        .ok_or_else(|| ParseError {
                                            line: *line,
                                            message: "unresolved field reference".into(),
                                        })?;
                                    StaticEntityRef::Field(field_idx_map[&(*owner_desc, f_local)])
                                }
                                StagedEntityTarget::Method {
                                    sig,
                                    has_static_mod,
                                    is_initobj,
                                    is_virt,
                                    line,
                                } => {
                                    let static_pref = if *has_static_mod {
                                        Some(true)
                                    } else if *is_initobj || *is_virt {
                                        Some(false)
                                    } else {
                                        None
                                    };
                                    let (m_owner, m_local) =
                                        self.lookup_method_by_sig(sig, static_pref, *line)?;
                                    StaticEntityRef::Method(method_idx_map[&(m_owner, m_local)])
                                }
                                StagedEntityTarget::LiteralArray { key, line } => {
                                    let la_idx =
                                        lit_key_to_idx.get(key).copied().ok_or_else(|| {
                                            ParseError {
                                                line: *line,
                                                message: format!(
                                                    "undefined literal array `{}`",
                                                    String::from_utf8_lossy(key)
                                                ),
                                            }
                                        })?;
                                    StaticEntityRef::LiteralArray(la_idx)
                                }
                            };
                            ent_pairs.push((key, eref));
                        }
                        Some(MethodBody {
                            num_vregs: sbody.num_vregs,
                            num_args: sbody.num_args,
                            code: MethodCode::Static(StaticMethodCode {
                                storage: StaticCodeStorage::Decoded(sbody.insns.clone()),
                                entities: StaticMethodEntities::from_iter(ent_pairs),
                            }),
                            entities: Default::default(),
                            try_blocks: sbody.try_blocks.clone(),
                            ic_size: None,
                        })
                    }
                };

                let m_ref = &self.classes[&cid].methods[m_i];
                final_methods.push(Method {
                    name: m_ref.name,
                    offset: 0,
                    access_flags: m_ref.access_flags,
                    is_external: m_ref.is_external,
                    function_kind: FunctionKind::None,
                    source_lang: m_ref.source_lang,
                    return_type: Some(m_ref.return_type),
                    arg_types: m_ref.arg_types.clone(),
                    body: body_opt,
                    annotations: m_anns,
                    param_annotations: ParamAnnotations::default(),
                    debug: None,
                });
            }

            // Recover `@arkruntime.annotation.Async(value = C.%%async-foo)` on bodiless
            // `<native>` coroutine wrapper methods in `.language eTS` when `ark_disasm`
            // omitted `MethodTag::ANNOTATION`.
            if let Some((async_ann_cls_sid, value_sid)) = async_ann_pair
                && !self.classes[&cid].is_external
            {
                let mut patches: Vec<(usize, StringId, MethodIdx)> = Vec::new();
                for m_i in 0..final_methods.len() {
                    let fm = &final_methods[m_i];
                    if fm.is_external
                        || fm.body.is_some()
                        || !fm.access_flags.contains(AccessFlags::NATIVE)
                        || fm
                            .annotations
                            .compile_time
                            .iter()
                            .any(|a| a.class_descriptor == async_ann_cls_sid)
                    {
                        continue;
                    }
                    let Some(name_bytes) = self.strings.to_mutf8_bytes(fm.name) else {
                        continue;
                    };
                    if name_bytes.starts_with(b"%%async-") {
                        continue;
                    }
                    let mut target_async = Vec::with_capacity(8 + name_bytes.len());
                    target_async.extend_from_slice(b"%%async-");
                    target_async.extend_from_slice(&name_bytes);
                    let want_static = fm.access_flags.contains(AccessFlags::STATIC);
                    let want_params = &self.classes[&cid].methods[m_i].pandasm_param_types;

                    if let Some(async_m_i) = (0..final_methods.len()).find(|&cand_i| {
                        let cand = &final_methods[cand_i];
                        !cand.is_external
                            && cand.access_flags.contains(AccessFlags::STATIC) == want_static
                            && &self.classes[&cid].methods[cand_i].pandasm_param_types
                                == want_params
                            && self.strings.to_mutf8_bytes(cand.name).as_deref()
                                == Some(target_async.as_slice())
                    }) {
                        patches.push((
                            m_i,
                            final_methods[async_m_i].name,
                            method_idx_map[&(cid, async_m_i)],
                        ));
                    }
                }
                for (m_i, async_name_sid, async_midx) in patches {
                    final_methods[m_i]
                        .annotations
                        .compile_time
                        .push(Annotation {
                            class_descriptor: async_ann_cls_sid,
                            elements: vec![AnnotationElem {
                                name: value_sid,
                                value: AnnotationValue::Method {
                                    name: async_name_sid,
                                    method: Some(async_midx),
                                    offset: 0,
                                },
                            }],
                        });
                }
            }

            let cls_ref = &self.classes[&cid];
            final_classes.insert(
                cid,
                Class {
                    descriptor: cid,
                    name: cid,
                    access_flags: cls_ref.access_flags,
                    is_external: cls_ref.is_external,
                    super_class: cls_ref.super_class,
                    interfaces: cls_ref.interfaces.clone(),
                    source_lang: cls_ref.source_lang,
                    source_file: None,
                    fields: final_fields,
                    methods: final_methods,
                    annotations: cls_anns,
                },
            );
        }

        Ok(File {
            version: self.version,
            checksum: 0,
            size: 0,
            file_type: FileType::Static,
            strings: self.strings,
            classes: final_classes,
            literal_arrays: out_lits,
            literal_array_header_offsets: Vec::new(),
        })
    }

    fn infer_record_array_backing_type(&self, raw_desc: &[u8]) -> Option<Type> {
        match raw_desc {
            b"Lstd/core/Boolean;" => return Some(Type::Bool),
            b"Lstd/core/Byte;" => return Some(Type::I8),
            b"Lstd/core/Short;" => return Some(Type::I16),
            b"Lstd/core/Char;" => return Some(Type::U16),
            b"Lstd/core/Int;" => return Some(Type::I32),
            b"Lstd/core/Long;" => return Some(Type::I64),
            b"Lstd/core/Float;" => return Some(Type::F32),
            b"Lstd/core/Double;" => return Some(Type::F64),
            b"Lstd/core/String;" | b"Lpanda/String;" => {
                // Any non-primitive `Type::Reference` sentinel selects quoted-string elements.
                return Some(Type::Reference(StringId::new(0)));
            }
            _ => {}
        }

        let record_desc = self.lookup_sid_bytes(raw_desc)?;
        let cls = self.classes.get(&record_desc)?;
        // 1. ArkTS 1.2 `BaseEnum<T>` / boxed value `fromValue(T)` or `valueOf() -> T`.
        for m in &cls.methods {
            if m.pandasm_short_name == b"fromValue"
                && m.access_flags.contains(AccessFlags::STATIC)
                && m.arg_types.len() == 1
            {
                return Some(m.arg_types[0]);
            }
        }
        for m in &cls.methods {
            if m.pandasm_short_name == b"valueOf"
                && !m.access_flags.contains(AccessFlags::STATIC)
                && m.arg_types.is_empty()
                && m.return_type != Type::Void
            {
                return Some(m.return_type);
            }
        }

        // 2. Non-static `#value` / `value` field, or a unique non-static backing field
        //    (e.g. `i32 #ordinal`, `i64 #ordinal`, `f64 val`).
        let mut unique_non_static: Option<Type> = None;
        let mut non_static_count = 0usize;
        let mut ordinal_ty: Option<Type> = None;
        for f in &cls.fields {
            if f.access_flags.contains(AccessFlags::STATIC) {
                continue;
            }
            non_static_count += 1;
            if non_static_count == 1 {
                unique_non_static = Some(f.field_type);
            } else {
                unique_non_static = None;
            }
            if let Some(fname) = self.strings.to_mutf8_bytes(f.name) {
                let short = super::file_name_by_path(&fname);
                if short == b"#value" || short == b"value" {
                    return Some(f.field_type);
                }
                if short == b"#ordinal" {
                    ordinal_ty = Some(f.field_type);
                }
            }
        }
        if let Some(ty) = unique_non_static {
            return Some(ty);
        }

        // 3. Explicit `<ets.enum>` or `ets.extends=std.core.BaseEnum` / `std.core.Enum`.
        let is_enum_super = cls.super_class.is_some_and(|sup| {
            self.strings
                .to_mutf8_bytes(sup)
                .is_some_and(|b| &*b == b"Lstd/core/BaseEnum;" || &*b == b"Lstd/core/Enum;")
        });
        if cls.access_flags.contains(AccessFlags::ENUM) || is_enum_super {
            return Some(ordinal_ty.unwrap_or(Type::I32));
        }

        None
    }

    fn materialize_record_scalar(
        &self,
        record_mangled: &[u8],
        tok: &RecordScalarTok,
        stream_hex: bool,
        line: usize,
    ) -> Result<LiteralValue, ParseError> {
        let backing = self.infer_record_array_backing_type(record_mangled);
        match (backing, tok) {
            (None | Some(Type::Reference(_)), RecordScalarTok::Quoted(sid)) => {
                Ok(LiteralValue::String(*sid))
            }
            (Some(prim), RecordScalarTok::Quoted(_)) => Err(ParseError {
                line,
                message: format!(
                    "expected `{prim:?}` scalar element for record array, found string literal"
                ),
            }),
            (Some(Type::Reference(_)), RecordScalarTok::Unquoted(raw)) => Err(ParseError {
                line,
                message: format!(
                    "expected double-quoted string element for string-backed record array, got `{}`",
                    String::from_utf8_lossy(raw)
                ),
            }),
            (Some(Type::Bool), RecordScalarTok::Unquoted(raw)) => {
                Ok(LiteralValue::Bool(parse_bool_tok(raw, line)?))
            }
            (Some(Type::I8), RecordScalarTok::Unquoted(raw)) => {
                let v = parse_signed_int_with_hex_mode(raw, 8, stream_hex, line)? as i8;
                Ok(LiteralValue::Integer(i32::from(v) as u32))
            }
            (Some(Type::U8), RecordScalarTok::Unquoted(raw)) => {
                let v = parse_unsigned_int_with_hex_mode(raw, 8, stream_hex, line)? as u8;
                Ok(LiteralValue::Integer(u32::from(v)))
            }
            (Some(Type::I16), RecordScalarTok::Unquoted(raw)) => {
                let v = parse_signed_int_with_hex_mode(raw, 16, stream_hex, line)? as i16;
                Ok(LiteralValue::Integer(i32::from(v) as u32))
            }
            (Some(Type::U16), RecordScalarTok::Unquoted(raw)) => {
                let v = parse_unsigned_int_with_hex_mode(raw, 16, stream_hex, line)? as u16;
                Ok(LiteralValue::Integer(u32::from(v)))
            }
            (Some(Type::I32 | Type::U32 | Type::Tagged), RecordScalarTok::Unquoted(raw)) => {
                let v = parse_i32_or_u32_bits_with_hex_mode(raw, stream_hex, line)?;
                Ok(LiteralValue::Integer(v))
            }
            (Some(Type::I64 | Type::U64), RecordScalarTok::Unquoted(raw)) => {
                let v = parse_i64_or_u64_bits_with_hex_mode(raw, stream_hex, line)?;
                Ok(LiteralValue::BigInt(v))
            }
            (Some(Type::F32), RecordScalarTok::Unquoted(raw)) => {
                Ok(LiteralValue::Float(parse_f64_tok(raw, line)? as f32))
            }
            (Some(Type::F64), RecordScalarTok::Unquoted(raw)) => {
                Ok(LiteralValue::Double(parse_f64_tok(raw, line)?))
            }
            (Some(Type::Void), _) => Err(ParseError {
                line,
                message: "`void` cannot be a record array backing type".into(),
            }),
            (None, RecordScalarTok::Unquoted(raw)) => {
                // Opaque/external record without a known backing field: classify
                // strictly by explicit token syntax without `.record` sticky-hex bleed.
                if is_explicit_float_token(raw) {
                    Ok(LiteralValue::Double(parse_f64_tok(raw, line)?))
                } else if let Ok(v) = parse_i32_or_u32_bits(raw, line) {
                    Ok(LiteralValue::Integer(v))
                } else {
                    Ok(LiteralValue::BigInt(parse_signed_or_hex_i64(
                        raw, 64, line,
                    )?))
                }
            }
        }
    }

    fn resolve_pending_hex_lit_offsets(
        &self,
        out_lits: &mut [LiteralArray],
        explicit_bound: usize,
        inline_slots: &[u32],
        pending_hex_lit_refs: &[PendingHexLitRef],
        lit_key_to_idx: &mut HashMap<Vec<u8>, LiteralArrayIdx>,
        async_ann_pair: Option<(StringId, StringId)>,
    ) -> Result<(), ParseError> {
        let bound = explicit_bound.min(out_lits.len());
        if bound == 0 {
            let first = pending_hex_lit_refs[0];
            return Err(ParseError {
                line: first.line,
                message: format!("undefined literal array `0x{:x}`", first.hex_offset),
            });
        }

        let wire_lens: Vec<u32> = out_lits[..bound]
            .iter()
            .map(|la| static_literal_array_unaligned_wire_len(&la.values))
            .collect();

        // 1. Direct `O(items)` `StaticAbcBuilder` offset calculation (zero `crate::encode`):
        //    computes the exact 4-byte-aligned `LiteralArrayItem` offsets emitted by
        //    `StaticAbcBuilder::finalize` for `0..bound`.
        if let Some(builder_map) = self.compute_builder_lit_offset_map(
            out_lits,
            bound,
            inline_slots,
            &wire_lens,
            lit_key_to_idx,
            async_ann_pair,
        ) && pending_hex_lit_refs
            .iter()
            .all(|r| builder_map.contains_key(&r.hex_offset))
        {
            for &r in pending_hex_lit_refs {
                let target_idx = builder_map[&r.hex_offset];
                out_lits[r.parent_slot].values[r.value_pos] =
                    LiteralValue::LiteralArray(target_idx);
                lit_key_to_idx.insert(format!("0x{:x}", r.hex_offset).into_bytes(), target_idx);
            }
            return Ok(());
        }

        // 2. `es2panda` / `AsmEmitter` wire-length-verified contiguous post-order
        //    subtree walk (`O(lit_arrays)`, zero heuristic thresholds):
        //    only accepts `lit_offset 0x<hex>` bindings when `array_p` has `>= 2`
        //    distinct child offsets and every child offset matches the exact
        //    contiguous post-order unaligned `wire_lens` delta from `p_slot - 1`.
        let mut refs_by_parent: BTreeMap<usize, Vec<(usize, u32, usize)>> = BTreeMap::new();
        for &r in pending_hex_lit_refs {
            refs_by_parent.entry(r.parent_slot).or_default().push((
                r.value_pos,
                r.hex_offset,
                r.line,
            ));
        }

        // `subtree_start[j]` records the earliest literal-array index in `array_j`'s
        // verified contiguous post-order subtree (initially `j` for leaf arrays).
        let mut subtree_start: Vec<usize> = (0..bound).collect();
        let mut verified_hex_to_idx: HashMap<u32, LiteralArrayIdx> = HashMap::new();
        let mut verified_idx_to_hex: HashMap<LiteralArrayIdx, u32> = HashMap::new();
        for (p_slot, entries) in refs_by_parent {
            let first_err_line = entries[0].2;
            let first_err_off = entries[0].1;
            if p_slot == 0 || p_slot >= bound {
                return Err(ParseError {
                    line: first_err_line,
                    message: format!("undefined literal array `0x{first_err_off:x}`"),
                });
            }

            let mut unique_offs: Vec<(u32, usize)> = Vec::with_capacity(entries.len());
            for &(_, hex_off, line) in &entries {
                if !unique_offs.iter().any(|&(o, _)| o == hex_off) {
                    unique_offs.push((hex_off, line));
                }
            }
            unique_offs.sort_by_key(|&(o, _)| o);

            // Require at least 2 distinct sibling offsets so the anchor at `p_slot - 1`
            // is strictly verified against actual `wire_lens` deltas (never guessing
            // `p_slot - 1` on an unverified single offset).
            if unique_offs.len() < 2 {
                return Err(ParseError {
                    line: unique_offs[0].1,
                    message: format!("undefined literal array `0x{:x}`", unique_offs[0].0),
                });
            }

            let (last_off, last_line) = unique_offs[unique_offs.len() - 1];
            if last_off < 72 {
                return Err(ParseError {
                    line: last_line,
                    message: format!("undefined literal array `0x{last_off:x}`"),
                });
            }

            let mut local_map: HashMap<u32, LiteralArrayIdx> =
                HashMap::with_capacity(unique_offs.len());
            let mut expected_child = p_slot - 1;
            let mut expected_off = last_off;
            local_map.insert(expected_off, LiteralArrayIdx(expected_child as u32));

            for &(cand_off, cand_line) in unique_offs[..unique_offs.len() - 1].iter().rev() {
                let child_sub_start = subtree_start[expected_child];
                let Some(prev_child) = child_sub_start.checked_sub(1) else {
                    return Err(ParseError {
                        line: cand_line,
                        message: format!("undefined literal array `0x{cand_off:x}`"),
                    });
                };
                let mut span_bytes = 0u32;
                for &w in &wire_lens[prev_child..expected_child] {
                    span_bytes = span_bytes.checked_add(w).ok_or_else(|| ParseError {
                        line: cand_line,
                        message: format!("undefined literal array `0x{cand_off:x}`"),
                    })?;
                }
                let Some(prev_expected_off) = expected_off.checked_sub(span_bytes) else {
                    return Err(ParseError {
                        line: cand_line,
                        message: format!("undefined literal array `0x{cand_off:x}`"),
                    });
                };
                if prev_expected_off < 72 || cand_off != prev_expected_off {
                    return Err(ParseError {
                        line: cand_line,
                        message: format!("undefined literal array `0x{cand_off:x}`"),
                    });
                }
                expected_child = prev_child;
                expected_off = prev_expected_off;
                local_map.insert(expected_off, LiteralArrayIdx(expected_child as u32));
            }

            subtree_start[p_slot] = subtree_start[expected_child];
            for (val_pos, hex_off, line) in entries {
                let target_idx = local_map.get(&hex_off).copied().ok_or_else(|| ParseError {
                    line,
                    message: format!("undefined literal array `0x{hex_off:x}`"),
                })?;
                if verified_hex_to_idx
                    .get(&hex_off)
                    .is_some_and(|&prev| prev != target_idx)
                    || verified_idx_to_hex
                        .get(&target_idx)
                        .is_some_and(|&prev_off| prev_off != hex_off)
                {
                    return Err(ParseError {
                        line,
                        message: format!("conflicting literal array offset `0x{hex_off:x}`"),
                    });
                }
                verified_hex_to_idx.insert(hex_off, target_idx);
                verified_idx_to_hex.insert(target_idx, hex_off);
                out_lits[p_slot].values[val_pos] = LiteralValue::LiteralArray(target_idx);
                lit_key_to_idx.insert(format!("0x{hex_off:x}").into_bytes(), target_idx);
            }
        }
        Ok(())
    }

    fn compute_builder_lit_offset_map(
        &self,
        out_lits: &[LiteralArray],
        bound: usize,
        inline_slots: &[u32],
        wire_lens: &[u32],
        lit_key_to_idx: &HashMap<Vec<u8>, LiteralArrayIdx>,
        async_ann_pair: Option<(StringId, StringId)>,
    ) -> Option<HashMap<u32, LiteralArrayIdx>> {
        const PRIMITIVE_CLASS_IDX_COUNT: usize = 12;
        const MAX_INDEX_16: usize = 65_534;
        const HEADER_AND_GUARD_BYTES: u32 = 72 + 4;

        let mut seen_sid = vec![false; self.strings.len()];
        let mut strings_bytes = 0u32;
        let mut mark_sid = |sid: StringId| -> Option<()> {
            let slot = seen_sid.get_mut(sid.index())?;
            if !*slot {
                *slot = true;
                let raw = self.strings.to_mutf8_bytes(sid)?;
                strings_bytes = strings_bytes.checked_add(mutf8_item_wire_len(&raw)?)?;
            }
            Some(())
        };

        let mark_lit_strings =
            |vals: &[LiteralValue], mark: &mut dyn FnMut(StringId) -> Option<()>| -> Option<()> {
                if vals.len() == 1
                    && let LiteralValue::ArrayString(sids) = &vals[0]
                {
                    for &sid in sids {
                        mark(sid)?;
                    }
                    return Some(());
                }
                for v in vals {
                    if let LiteralValue::String(sid) | LiteralValue::EtsImplements(sid) = v {
                        mark(*sid)?;
                    }
                }
                Some(())
            };

        let mark_ann_group =
            |group: &StagedAnnGroup, mark: &mut dyn FnMut(StringId) -> Option<()>| -> Option<()> {
                if group.nodes.is_empty() {
                    return Some(());
                }
                let mut visited = vec![false; group.nodes.len()];
                let mut stack: Vec<usize> = Vec::new();
                for (i, node) in group.nodes.iter().enumerate() {
                    if node.is_root {
                        visited[i] = true;
                        stack.push(i);
                    }
                }
                while let Some(u) = stack.pop() {
                    for (ename, sval) in &group.nodes[u].elements {
                        mark(*ename)?;
                        match sval {
                            StagedAnnVal::Scalar(sc) => match sc {
                                StagedAnnScalar::Ready(AnnotationValue::String(sid)) => {
                                    mark(*sid)?;
                                }
                                StagedAnnScalar::ChildAnn(c) => {
                                    if let Some(v) = visited.get_mut(*c)
                                        && !*v
                                    {
                                        *v = true;
                                        stack.push(*c);
                                    }
                                }
                                StagedAnnScalar::LitArrayKey { key, .. } => {
                                    if let Some(&la_idx) = lit_key_to_idx.get(key)
                                        && let Some(la) = out_lits.get(la_idx.index())
                                    {
                                        mark_lit_strings(&la.values, mark)?;
                                    }
                                }
                                _ => {}
                            },
                            StagedAnnVal::Array { items, .. } => {
                                for item in items {
                                    match item {
                                        StagedAnnScalar::Ready(AnnotationValue::String(sid)) => {
                                            mark(*sid)?;
                                        }
                                        StagedAnnScalar::ChildAnn(c) => {
                                            if let Some(v) = visited.get_mut(*c)
                                                && !*v
                                            {
                                                *v = true;
                                                stack.push(*c);
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                }
                Some(())
            };

        let mut class_ord: HashMap<StringId, u32> = HashMap::with_capacity(self.classes.len());
        let mut foreign_bytes = 0u32;
        let mut total_methods = 0usize;
        let mut total_fields = 0usize;
        let mut seen_protos: HashSet<(Type, &[Type])> = HashSet::new();
        let mut proto_list: Vec<(Type, &[Type])> = Vec::new();

        for (ord_idx, (&cid, cls)) in self.classes.iter().enumerate() {
            class_ord.insert(cid, ord_idx as u32);
            if cls.is_external {
                let raw = self.strings.to_mutf8_bytes(cid)?;
                foreign_bytes = foreign_bytes.checked_add(mutf8_item_wire_len(&raw)?)?;
            }
            for mth in &cls.methods {
                total_methods += 1;
                mark_sid(mth.name)?;
                let pkey = (mth.return_type, mth.arg_types.as_slice());
                if seen_protos.insert(pkey) {
                    proto_list.push(pkey);
                }
            }
        }

        if PRIMITIVE_CLASS_IDX_COUNT + self.classes.len() > MAX_INDEX_16
            || total_methods > MAX_INDEX_16
            || proto_list.len() > MAX_INDEX_16
        {
            return None;
        }

        for la in &out_lits[..bound] {
            mark_lit_strings(&la.values, &mut mark_sid)?;
        }
        for &slot_u32 in inline_slots {
            let slot = slot_u32 as usize;
            if let Some(cand) = out_lits.get(slot)
                && !out_lits[..bound]
                    .iter()
                    .any(|ex| inline_literal_array_matches(&ex.values, &cand.values))
            {
                mark_lit_strings(&cand.values, &mut mark_sid)?;
            }
        }

        for cls in self.classes.values() {
            for fld in &cls.fields {
                total_fields += 1;
                mark_sid(fld.name)?;
                if fld.is_external {
                    foreign_bytes =
                        foreign_bytes.checked_add(8 + uleb128_wire_len(fld.access_flags.bits()))?;
                } else if let Some(StagedFieldInit::Ready(FieldValue::String(sid))) = &fld.init {
                    mark_sid(*sid)?;
                }
            }
            for mth in &cls.methods {
                if mth.is_external {
                    foreign_bytes =
                        foreign_bytes.checked_add(8 + uleb128_wire_len(mth.access_flags.bits()))?;
                }
            }
        }
        if total_fields > MAX_INDEX_16 {
            return None;
        }

        for cls in self.classes.values() {
            mark_ann_group(&cls.anns, &mut mark_sid)?;
            for fld in &cls.fields {
                mark_ann_group(&fld.anns, &mut mark_sid)?;
            }
            for mth in &cls.methods {
                mark_ann_group(&mth.anns, &mut mark_sid)?;
                if !mth.is_external
                    && let Some(sbody) = &mth.body
                {
                    for (_, target) in &sbody.entity_slots {
                        if let StagedEntityTarget::String(sid) = target {
                            mark_sid(*sid)?;
                        }
                    }
                }
            }
        }

        if let Some((async_ann_cls_sid, value_sid)) = async_ann_pair {
            let attaches_synthetic = self.classes.values().any(|cls| {
                !cls.is_external
                    && cls.methods.iter().any(|m| {
                        !m.is_external
                            && m.body.is_none()
                            && m.access_flags.contains(AccessFlags::NATIVE)
                            && !m
                                .anns
                                .nodes
                                .iter()
                                .any(|n| n.is_root && n.class_desc == async_ann_cls_sid)
                            && self.strings.to_mutf8_bytes(m.name).is_some_and(|nb| {
                                !nb.starts_with(b"%%async-") && {
                                    let mut target = Vec::with_capacity(8 + nb.len());
                                    target.extend_from_slice(b"%%async-");
                                    target.extend_from_slice(&nb);
                                    let want_st = m.access_flags.contains(AccessFlags::STATIC);
                                    cls.methods.iter().any(|cand| {
                                        !cand.is_external
                                            && cand.access_flags.contains(AccessFlags::STATIC)
                                                == want_st
                                            && cand.pandasm_param_types == m.pandasm_param_types
                                            && self.strings.to_mutf8_bytes(cand.name).as_deref()
                                                == Some(target.as_slice())
                                    })
                                }
                            })
                    })
            });
            if attaches_synthetic {
                mark_sid(value_sid)?;
            }
        }

        let mut off = HEADER_AND_GUARD_BYTES
            .checked_add(strings_bytes)?
            .checked_add(foreign_bytes)?;

        // `ProtoItem` section (2-byte aligned).
        for (ret_ty, arg_tys) in proto_list {
            off = (off + 1) & !1;
            let shorties_len = 1 + arg_tys.len();
            let shorty_words = (shorties_len / 4) + 1;
            let ref_count = usize::from(matches!(ret_ty, Type::Reference(_)))
                + arg_tys
                    .iter()
                    .filter(|t| matches!(t, Type::Reference(_)))
                    .count();
            let proto_bytes = ((shorty_words + ref_count) * 2) as u32;
            off = off.checked_add(proto_bytes)?;
        }

        // `CodeItem` section (1-byte aligned; parsed `.pa` methods carry no `DebugInfoItem`).
        for cls in self.classes.values() {
            for mth in &cls.methods {
                if mth.is_external {
                    continue;
                }
                let Some(sbody) = &mth.body else {
                    continue;
                };
                let encoded = crate::isa::encode_static(&sbody.insns).ok()?;
                let code_bytes = encoded.code;
                let insn_offsets = encoded.inst_offsets;
                let code_len = code_bytes.len() as u32;
                let hdr_bytes = uleb128_wire_len(sbody.num_vregs)
                    + uleb128_wire_len(sbody.num_args)
                    + uleb128_wire_len(code_len)
                    + uleb128_wire_len(sbody.try_blocks.len() as u32);
                off = off.checked_add(hdr_bytes)?.checked_add(code_len)?;

                let pc_at = |insn_idx: u32| -> Option<u32> {
                    let idx = insn_idx as usize;
                    if idx < insn_offsets.len() {
                        Some(insn_offsets[idx])
                    } else if idx == insn_offsets.len() {
                        Some(code_len)
                    } else {
                        None
                    }
                };
                for tb in &sbody.try_blocks {
                    let start_pc = pc_at(tb.start)?;
                    let end_pc = pc_at(tb.start.checked_add(tb.len)?)?;
                    let span_pc = end_pc.checked_sub(start_pc)?;
                    off = off.checked_add(
                        uleb128_wire_len(start_pc)
                            + uleb128_wire_len(span_pc)
                            + uleb128_wire_len(tb.catches.len() as u32),
                    )?;
                    for cb in &tb.catches {
                        let raw_type_idx = match cb.type_class {
                            None => 0,
                            Some(tc_sid) => (PRIMITIVE_CLASS_IDX_COUNT as u32)
                                .checked_add(*class_ord.get(&tc_sid)?)?
                                .checked_add(1)?,
                        };
                        let h_pc = pc_at(cb.handler)?;
                        let h_end_pc = pc_at(cb.handler.checked_add(cb.len)?)?;
                        let h_span = h_end_pc.checked_sub(h_pc)?;
                        off = off.checked_add(
                            uleb128_wire_len(raw_type_idx)
                                + uleb128_wire_len(h_pc)
                                + uleb128_wire_len(h_span),
                        )?;
                    }
                }
            }
        }

        let mut map = HashMap::with_capacity(bound);
        for (i, &wlen) in wire_lens.iter().enumerate() {
            off = (off + 3) & !3;
            map.insert(off, LiteralArrayIdx(i as u32));
            off = off.checked_add(wlen)?;
        }
        Some(map)
    }

    fn has_ets_async_wrapper_pair(&self) -> bool {
        for cls in self.classes.values() {
            if cls.is_external {
                continue;
            }
            for m in &cls.methods {
                if m.is_external
                    || m.body.is_some()
                    || !m.access_flags.contains(AccessFlags::NATIVE)
                {
                    continue;
                }
                let Some(name_bytes) = self.strings.to_mutf8_bytes(m.name) else {
                    continue;
                };
                if name_bytes.starts_with(b"%%async-") {
                    continue;
                }
                let mut target_async = Vec::with_capacity(8 + name_bytes.len());
                target_async.extend_from_slice(b"%%async-");
                target_async.extend_from_slice(&name_bytes);
                let want_static = m.access_flags.contains(AccessFlags::STATIC);
                if cls.methods.iter().any(|cand| {
                    !cand.is_external
                        && cand.access_flags.contains(AccessFlags::STATIC) == want_static
                        && cand.pandasm_param_types == m.pandasm_param_types
                        && self.strings.to_mutf8_bytes(cand.name).as_deref()
                            == Some(target_async.as_slice())
                }) {
                    return true;
                }
            }
        }
        false
    }

    fn lookup_field_local(
        &self,
        owner_desc: StringId,
        field_name: StringId,
        static_pref: Option<bool>,
    ) -> Option<usize> {
        let cls = self.classes.get(&owner_desc)?;
        let target_bytes = self.strings.to_mutf8_bytes(field_name)?;
        cls.fields.iter().position(|f| {
            let is_st = f.access_flags.contains(AccessFlags::STATIC);
            (static_pref.is_none() || static_pref == Some(is_st))
                && (f.name == field_name
                    || self
                        .strings
                        .to_mutf8_bytes(f.name)
                        .is_some_and(|b| super::file_name_by_path(&b) == &*target_bytes))
        })
    }

    fn ensure_field_exists(
        &mut self,
        owner_desc: StringId,
        field_name: StringId,
        width: StaticBytecodeFieldWidth,
        is_static_op: bool,
        line: usize,
    ) -> Result<(), ParseError> {
        if self
            .lookup_field_local(owner_desc, field_name, Some(is_static_op))
            .is_some()
        {
            return Ok(());
        }
        let obj_sid = self.intern_str("Lstd/core/Object;");
        self.ensure_class(obj_sid);
        let inferred_ty = match width {
            StaticBytecodeFieldWidth::Bits32 => Type::I32,
            StaticBytecodeFieldWidth::Bits64 => Type::I64,
            StaticBytecodeFieldWidth::Obj(hint) => Type::Reference(hint),
            StaticBytecodeFieldWidth::AnyObj => Type::Reference(obj_sid),
        };
        let cls = self.ensure_class(owner_desc);
        if !cls.is_external {
            return Err(ParseError {
                line,
                message: format!(
                    "undeclared field `{}` on defined record `{}`",
                    self.strings.resolve(field_name).unwrap_or("?"),
                    self.strings.resolve(owner_desc).unwrap_or("?")
                ),
            });
        }
        let mut flags = AccessFlags::empty();
        if is_static_op {
            flags |= AccessFlags::STATIC;
        }
        cls.fields.push(StagedField {
            name: field_name,
            field_type: inferred_ty,
            access_flags: flags,
            is_external: true,
            init: None,
            anns: StagedAnnGroup::default(),
        });
        Ok(())
    }

    fn parse_method_sig_parts(
        &mut self,
        sig: &[u8],
        line: usize,
    ) -> Result<ParsedMethodSigParts, ParseError> {
        let Some(colon_pos) = find_colon_paren_at_depth_zero(sig) else {
            return Err(ParseError {
                line,
                message: format!(
                    "malformed method signature `{}` (expected `Owner.name:(args)`)",
                    String::from_utf8_lossy(sig)
                ),
            });
        };
        let full_name = trim_ascii(&sig[..colon_pos]);
        let args_part = trim_ascii(&sig[colon_pos + 1..]);
        if !args_part.starts_with(b"(") || !args_part.ends_with(b")") {
            return Err(ParseError {
                line,
                message: format!(
                    "malformed parameter list in method signature `{}`",
                    String::from_utf8_lossy(sig)
                ),
            });
        }
        let inner = trim_ascii(&args_part[1..args_part.len() - 1]);
        let mut sig_types = Vec::new();
        if !inner.is_empty() {
            for p in split_comma_outside_quotes_and_braces(inner, line)? {
                let (ty, _) = self.resolve_type(trim_ascii(p), false, line)?;
                sig_types.push(ty);
            }
        }

        if let Some(dot_pos) = rfind_dot_at_brace_depth_zero(full_name) {
            let owner_part = trim_ascii(&full_name[..dot_pos]);
            let member_part = trim_ascii(&full_name[dot_pos + 1..]);
            let owner_sid = self.resolve_record_descriptor(owner_part, line)?;
            Ok((Some(owner_sid), member_part.to_vec(), sig_types))
        } else {
            Ok((None, full_name.to_vec(), sig_types))
        }
    }

    fn lookup_method_by_sig(
        &self,
        sig: &[u8],
        static_pref: Option<bool>,
        line: usize,
    ) -> Result<(StringId, usize), ParseError> {
        let Some(colon_pos) = find_colon_paren_at_depth_zero(sig) else {
            return Err(ParseError {
                line,
                message: format!(
                    "malformed method signature `{}`",
                    String::from_utf8_lossy(sig)
                ),
            });
        };
        let full_name = trim_ascii(&sig[..colon_pos]);
        let args_part = trim_ascii(&sig[colon_pos + 1..]);
        let inner = trim_ascii(&args_part[1..args_part.len() - 1]);
        let mut sig_types = Vec::new();
        if !inner.is_empty() {
            for p in split_comma_outside_quotes_and_braces(inner, line)? {
                let mangled = mangle_static_type_descriptor(trim_ascii(p), line)?;
                let ty = self.lookup_existing_type(&mangled, line)?;
                sig_types.push(ty);
            }
        }

        let candidates_owners: Vec<(StringId, &[u8])> = if let Some(dot_pos) =
            rfind_dot_at_brace_depth_zero(full_name)
        {
            let owner_mangled = mangle_static_record_name(trim_ascii(&full_name[..dot_pos]), line)?;
            let Some(owner_sid) = self.lookup_sid_bytes(&owner_mangled) else {
                return Err(ParseError {
                    line,
                    message: format!("unknown owner record in `{}`", String::from_utf8_lossy(sig)),
                });
            };
            vec![(owner_sid, trim_ascii(&full_name[dot_pos + 1..]))]
        } else {
            let mut owners = Vec::new();
            if let Some(Type::Reference(recv_sid)) = sig_types.first() {
                owners.push((*recv_sid, full_name));
            }
            if let Some(g_sid) = self.strings.get("L_GLOBAL;") {
                owners.push((g_sid, full_name));
            }
            owners
        };

        let mut fallback_match: Option<(StringId, usize)> = None;
        for (owner_sid, short_name) in candidates_owners {
            let Some(cls) = self.classes.get(&owner_sid) else {
                continue;
            };
            for (m_idx, m) in cls.methods.iter().enumerate() {
                if m.pandasm_short_name == short_name && m.pandasm_param_types == sig_types {
                    let is_st = m.access_flags.contains(AccessFlags::STATIC);
                    if static_pref.is_none() || static_pref == Some(is_st) {
                        return Ok((owner_sid, m_idx));
                    }
                    fallback_match.get_or_insert((owner_sid, m_idx));
                }
            }
        }

        fallback_match.ok_or_else(|| ParseError {
            line,
            message: format!(
                "unresolved method signature `{}`",
                String::from_utf8_lossy(sig)
            ),
        })
    }

    fn lookup_sid_bytes(&self, raw: &[u8]) -> Option<StringId> {
        if let Ok(s) = std::str::from_utf8(raw)
            && let Some(id) = self.strings.get(s)
        {
            return Some(id);
        }
        self.strings.get_raw_mutf8(raw)
    }

    fn lookup_existing_type(&self, mangled: &[u8], line: usize) -> Result<Type, ParseError> {
        Ok(match mangled {
            b"V" => Type::Void,
            b"Z" => Type::Bool,
            b"B" => Type::I8,
            b"H" => Type::U8,
            b"S" => Type::I16,
            b"C" => Type::U16,
            b"I" => Type::I32,
            b"U" => Type::U32,
            b"F" => Type::F32,
            b"D" => Type::F64,
            b"J" => Type::I64,
            b"Q" => Type::U64,
            b"A" => Type::Tagged,
            _ => {
                let sid = self.lookup_sid_bytes(mangled).ok_or_else(|| ParseError {
                    line,
                    message: format!(
                        "unknown reference type `{}`",
                        String::from_utf8_lossy(mangled)
                    ),
                })?;
                Type::Reference(sid)
            }
        })
    }

    fn ensure_method_exists(
        &mut self,
        sig: &[u8],
        has_static_mod: bool,
        is_initobj: bool,
        is_virt: bool,
        line: usize,
    ) -> Result<(), ParseError> {
        let (owner_opt, short_name, sig_types) = self.parse_method_sig_parts(sig, line)?;
        let static_pref = if has_static_mod {
            Some(true)
        } else if is_initobj || is_virt {
            Some(false)
        } else {
            None
        };
        if self.lookup_method_by_sig(sig, static_pref, line).is_ok() {
            return Ok(());
        }

        // Infer whether the undeclared external method is static or instance!
        let is_ctor = is_initobj || short_name == b"_ctor_" || short_name == b"<ctor>";
        let is_cctor = short_name == b"_cctor_" || short_name == b"<cctor>";
        let (owner_sid, is_static) = match owner_opt {
            Some(osid) => {
                let st = if has_static_mod || is_cctor {
                    true
                } else if is_ctor || is_virt {
                    false
                } else {
                    sig_types.first() != Some(&Type::Reference(osid))
                };
                (osid, st)
            }
            None => {
                if !has_static_mod && let Some(Type::Reference(recv_sid)) = sig_types.first() {
                    (*recv_sid, false)
                } else {
                    let g = self.intern_str("L_GLOBAL;");
                    self.ensure_class(g);
                    (g, true)
                }
            }
        };

        let arg_types = if is_static {
            sig_types.clone()
        } else if sig_types.is_empty() {
            Vec::new()
        } else {
            sig_types[1..].to_vec()
        };

        let (canonical_bytes, pandasm_short) = if is_ctor {
            (STATIC_ETS_CTOR_NAME.as_bytes().to_vec(), b"_ctor_".to_vec())
        } else if is_cctor {
            (
                STATIC_ETS_CCTOR_NAME.as_bytes().to_vec(),
                b"_cctor_".to_vec(),
            )
        } else {
            (short_name.clone(), short_name)
        };
        let name_sid = self.intern_bytes(&canonical_bytes);
        let fn_lang = self.file_lang;
        let cls = self.ensure_class(owner_sid);
        if !cls.is_external {
            return Err(ParseError {
                line,
                message: format!(
                    "call to undeclared method `{}` on defined record",
                    String::from_utf8_lossy(sig)
                ),
            });
        }
        let mut flags = AccessFlags::empty();
        if is_static {
            flags |= AccessFlags::STATIC;
        }
        if is_ctor || is_cctor {
            flags |= AccessFlags::CONSTRUCTOR;
        }
        cls.methods.push(StagedMethod {
            name: name_sid,
            pandasm_short_name: pandasm_short,
            return_type: Type::Void,
            arg_types,
            pandasm_param_types: sig_types,
            access_flags: flags,
            is_external: true,
            source_lang: fn_lang,
            anns: StagedAnnGroup::default(),
            body: None,
        });
        Ok(())
    }

    /// Iteratively materialize a DAG of `StagedAnnNode`s into `Annotations`
    /// without recursion (topological bottom-up evaluation).
    fn materialize_ann_group(
        &self,
        group: &StagedAnnGroup,
        method_idx_map: &HashMap<(StringId, usize), MethodIdx>,
        field_idx_map: &HashMap<(StringId, usize), FieldIdx>,
        lit_key_to_idx: &HashMap<Vec<u8>, LiteralArrayIdx>,
        out_lits: &[LiteralArray],
    ) -> Result<Annotations, ParseError> {
        if group.nodes.is_empty() {
            return Ok(Annotations::default());
        }

        // Compute iterative post-order over the verified acyclic `group.nodes` DAG.
        let n = group.nodes.len();
        let mut state = vec![0u8; n];
        let mut post_order = Vec::with_capacity(n);
        let mut stack: Vec<(usize, bool)> = Vec::new();
        for start in 0..n {
            if state[start] != 0 {
                continue;
            }
            stack.push((start, false));
            while let Some((u, done)) = stack.pop() {
                if done {
                    if state[u] != 2 {
                        state[u] = 2;
                        post_order.push(u);
                    }
                    continue;
                }
                if state[u] != 0 {
                    continue;
                }
                state[u] = 1;
                stack.push((u, true));
                for (_, val) in &group.nodes[u].elements {
                    match val {
                        StagedAnnVal::Scalar(StagedAnnScalar::ChildAnn(c)) if state[*c] == 0 => {
                            stack.push((*c, false));
                        }
                        StagedAnnVal::Array { items, .. } => {
                            for item in items {
                                if let StagedAnnScalar::ChildAnn(c) = item
                                    && state[*c] == 0
                                {
                                    stack.push((*c, false));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut built: Vec<Option<Annotation>> = (0..n).map(|_| None).collect();
        for &u in &post_order {
            let node = &group.nodes[u];
            let mut elems = Vec::with_capacity(node.elements.len());
            for (ename, sval) in &node.elements {
                let aval = self.materialize_staged_ann_val(
                    sval,
                    &built,
                    method_idx_map,
                    field_idx_map,
                    lit_key_to_idx,
                    out_lits,
                )?;
                elems.push(AnnotationElem {
                    name: *ename,
                    value: aval,
                });
            }
            built[u] = Some(Annotation {
                class_descriptor: node.class_desc,
                elements: elems,
            });
        }

        let mut out = Annotations::default();
        for (u, node) in group.nodes.iter().enumerate() {
            if !node.is_root {
                continue;
            }
            if let Some(ann) = built[u].take() {
                match node.bucket {
                    AnnBucketKind::CompileTime => out.compile_time.push(ann),
                    AnnBucketKind::Runtime => out.runtime.push(ann),
                    AnnBucketKind::CompileTimeType => out.compile_time_type.push(ann),
                    AnnBucketKind::RuntimeType => out.runtime_type.push(ann),
                }
            }
        }
        Ok(out)
    }

    fn materialize_staged_ann_val(
        &self,
        sval: &StagedAnnVal,
        built: &[Option<Annotation>],
        method_idx_map: &HashMap<(StringId, usize), MethodIdx>,
        field_idx_map: &HashMap<(StringId, usize), FieldIdx>,
        lit_key_to_idx: &HashMap<Vec<u8>, LiteralArrayIdx>,
        out_lits: &[LiteralArray],
    ) -> Result<AnnotationValue, ParseError> {
        match sval {
            StagedAnnVal::Scalar(sc) => self.materialize_staged_ann_scalar(
                sc,
                built,
                method_idx_map,
                field_idx_map,
                lit_key_to_idx,
                out_lits,
            ),
            StagedAnnVal::Array { tag, items } => {
                let mut vals = Vec::with_capacity(items.len());
                for item in items {
                    vals.push(self.materialize_staged_ann_scalar(
                        item,
                        built,
                        method_idx_map,
                        field_idx_map,
                        lit_key_to_idx,
                        out_lits,
                    )?);
                }
                Ok(AnnotationValue::Array {
                    tag: *tag,
                    values: vals,
                })
            }
        }
    }

    fn materialize_staged_ann_scalar(
        &self,
        sc: &StagedAnnScalar,
        built: &[Option<Annotation>],
        method_idx_map: &HashMap<(StringId, usize), MethodIdx>,
        field_idx_map: &HashMap<(StringId, usize), FieldIdx>,
        lit_key_to_idx: &HashMap<Vec<u8>, LiteralArrayIdx>,
        out_lits: &[LiteralArray],
    ) -> Result<AnnotationValue, ParseError> {
        match sc {
            StagedAnnScalar::Ready(v) => Ok(v.clone()),
            StagedAnnScalar::MethodSig {
                sig,
                has_static_mod,
                line,
            } => {
                let (owner_sid, m_local) =
                    self.lookup_method_by_sig(sig, Some(*has_static_mod), *line)?;
                let midx = method_idx_map[&(owner_sid, m_local)];
                let mname = self.classes[&owner_sid].methods[m_local].name;
                Ok(AnnotationValue::Method {
                    name: mname,
                    method: Some(midx),
                    offset: 0,
                })
            }
            StagedAnnScalar::EnumField { full_field, line } => {
                let Some(dot_pos) = rfind_dot_at_brace_depth_zero(full_field) else {
                    return Err(ParseError {
                        line: *line,
                        message: format!(
                            "malformed enum field `{}` in annotation",
                            String::from_utf8_lossy(full_field)
                        ),
                    });
                };
                let owner_mangled =
                    mangle_static_record_name(trim_ascii(&full_field[..dot_pos]), *line)?;
                let fname_raw = trim_ascii(&full_field[dot_pos + 1..]);
                let owner_sid =
                    self.lookup_sid_bytes(&owner_mangled)
                        .ok_or_else(|| ParseError {
                            line: *line,
                            message: "unknown enum record in annotation".into(),
                        })?;
                let fname_sid = self.lookup_sid_bytes(fname_raw).ok_or_else(|| ParseError {
                    line: *line,
                    message: "unknown enum field in annotation".into(),
                })?;
                let f_local = self
                    .lookup_field_local(owner_sid, fname_sid, Some(true))
                    .or_else(|| self.lookup_field_local(owner_sid, fname_sid, None))
                    .ok_or_else(|| ParseError {
                        line: *line,
                        message: "unresolved enum field in annotation".into(),
                    })?;
                let fidx = field_idx_map[&(owner_sid, f_local)];
                Ok(AnnotationValue::Enum {
                    name: fname_sid,
                    field: Some(fidx),
                    offset: 0,
                })
            }
            StagedAnnScalar::ChildAnn(c) => {
                let child = built[*c].as_ref().ok_or_else(|| ParseError {
                    line: 1,
                    message: "internal: missing topological child annotation".into(),
                })?;
                Ok(AnnotationValue::Annotation(Box::new(child.clone())))
            }
            StagedAnnScalar::LitArrayKey { key, line } => {
                let la_idx = lit_key_to_idx.get(key).copied().ok_or_else(|| ParseError {
                    line: *line,
                    message: format!(
                        "undefined literal array `{}` in annotation",
                        String::from_utf8_lossy(key)
                    ),
                })?;
                Ok(AnnotationValue::LiteralArray(
                    out_lits[la_idx.index()].values.clone(),
                ))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sequential `ets.annotation.*` Attribute State Machine
// ---------------------------------------------------------------------------

#[derive(Default)]
struct AnnAttrStateMachine {
    pending_bucket: Option<AnnBucketKind>,
    open_ann: Option<RawParsedAnn>,
    open_elem: Option<RawParsedElem>,
    completed: Vec<RawParsedAnn>,
}

impl AnnAttrStateMachine {
    fn flush_elem(&mut self) {
        if let Some(elem) = self.open_elem.take()
            && let Some(ann) = self.open_ann.as_mut()
        {
            ann.elements.push(elem);
        }
    }

    fn flush_ann(&mut self) {
        self.flush_elem();
        if let Some(ann) = self.open_ann.take() {
            self.completed.push(ann);
        }
    }

    fn try_consume(&mut self, attr: &[u8], line: usize) -> Result<bool, ParseError> {
        if let Some(val) = attr.strip_prefix(b"ets.annotation.type=") {
            self.flush_ann();
            let b = match trim_ascii(val) {
                b"runtime" => AnnBucketKind::Runtime,
                b"class" => AnnBucketKind::CompileTime,
                b"runtime_type" => AnnBucketKind::RuntimeType,
                b"type" => AnnBucketKind::CompileTimeType,
                other => {
                    return Err(ParseError {
                        line,
                        message: format!(
                            "unknown `ets.annotation.type={}`",
                            String::from_utf8_lossy(other)
                        ),
                    });
                }
            };
            self.pending_bucket = Some(b);
            return Ok(true);
        }
        if let Some(val) = attr.strip_prefix(b"ets.annotation.class=") {
            self.flush_ann();
            let cls_name = trim_ascii(val);
            if cls_name.is_empty() {
                return Err(ParseError {
                    line,
                    message: "empty `ets.annotation.class=` attribute".into(),
                });
            }
            self.open_ann = Some(RawParsedAnn {
                bucket: self
                    .pending_bucket
                    .take()
                    .unwrap_or(AnnBucketKind::CompileTime),
                class_name: cls_name.to_vec(),
                id: None,
                elements: Vec::new(),
                line,
            });
            return Ok(true);
        }
        if let Some(val) = attr.strip_prefix(b"ets.annotation.id=") {
            let Some(ann) = self.open_ann.as_mut() else {
                return Err(ParseError {
                    line,
                    message: "`ets.annotation.id=` without preceding `ets.annotation.class=`"
                        .into(),
                });
            };
            ann.id = Some(trim_ascii(val).to_vec());
            return Ok(true);
        }
        if let Some(val) = attr.strip_prefix(b"ets.annotation.element.name=") {
            self.flush_elem();
            if self.open_ann.is_none() {
                return Err(ParseError {
                    line,
                    message:
                        "`ets.annotation.element.name=` without preceding `ets.annotation.class=`"
                            .into(),
                });
            }
            self.open_elem = Some(RawParsedElem {
                name: trim_ascii(val).to_vec(),
                elem_type: None,
                component_type: None,
                raw_values: Vec::new(),
                line,
            });
            return Ok(true);
        }
        if let Some(val) = attr.strip_prefix(b"ets.annotation.element.type=") {
            let Some(elem) = self.open_elem.as_mut() else {
                return Err(ParseError {
                    line,
                    message:
                        "`ets.annotation.element.type=` without `ets.annotation.element.name=`"
                            .into(),
                });
            };
            elem.elem_type = Some(trim_ascii(val).to_vec());
            return Ok(true);
        }
        if let Some(val) = attr.strip_prefix(b"ets.annotation.element.array.component.type=") {
            let Some(elem) = self.open_elem.as_mut() else {
                return Err(ParseError {
                    line,
                    message: "`ets.annotation.element.array.component.type=` without open element"
                        .into(),
                });
            };
            elem.component_type = Some(trim_ascii(val).to_vec());
            return Ok(true);
        }
        if let Some(val) = attr.strip_prefix(b"ets.annotation.element.value=") {
            let Some(elem) = self.open_elem.as_mut() else {
                return Err(ParseError {
                    line,
                    message:
                        "`ets.annotation.element.value=` without `ets.annotation.element.name=`"
                            .into(),
                });
            };
            elem.raw_values.push(trim_ascii(val).to_vec());
            return Ok(true);
        }
        Ok(false)
    }

    fn finish(mut self, line: usize) -> Result<Vec<RawParsedAnn>, ParseError> {
        if self.pending_bucket.is_some() && self.open_ann.is_none() {
            return Err(ParseError {
                line,
                message: "dangling `ets.annotation.type=` without `ets.annotation.class=`".into(),
            });
        }
        self.flush_ann();
        Ok(merge_repeated_raw_annotations(self.completed))
    }
}

/// Merge multi-element annotations where upstream `ark_disasm` repeats
/// `[ets.annotation.type=...,] ets.annotation.class=..., ets.annotation.id=id_<N>`
/// before every element of the same `AnnotationItem` (including across
/// interleaved nested child `id_*` definitions), while preserving zero-element
/// annotations, single-header multi-element annotations, and duplicate
/// attachments of the same `id_<N>` on one owner.
fn merge_repeated_raw_annotations(raw_anns: Vec<RawParsedAnn>) -> Vec<RawParsedAnn> {
    let mut merged: Vec<RawParsedAnn> = Vec::with_capacity(raw_anns.len());
    for raw in raw_anns {
        if !raw.elements.is_empty()
            && let Some(ref raw_id) = raw.id
            && !raw_id.is_empty()
            && let Some(existing) = merged.iter_mut().rev().find(|prev| {
                prev.bucket == raw.bucket
                    && prev.class_name == raw.class_name
                    && prev.id.as_deref() == Some(raw_id.as_slice())
                    && !prev.elements.is_empty()
                    && raw
                        .elements
                        .iter()
                        .all(|ne| !prev.elements.iter().any(|pe| pe.name == ne.name))
            })
        {
            existing.elements.extend(raw.elements);
            continue;
        }
        merged.push(raw);
    }
    merged
}

// ---------------------------------------------------------------------------
// Iterative Static Type & Union Mangling (`O(N)`, Zero Recursion)
// ---------------------------------------------------------------------------

fn static_prim_mangled_code(name: &[u8]) -> Option<u8> {
    match name {
        b"void" => Some(b'V'),
        b"u1" => Some(b'Z'),
        b"i8" => Some(b'B'),
        b"u8" => Some(b'H'),
        b"i16" => Some(b'S'),
        b"u16" => Some(b'C'),
        b"i32" => Some(b'I'),
        b"u32" => Some(b'U'),
        b"f32" => Some(b'F'),
        b"f64" => Some(b'D'),
        b"i64" => Some(b'J'),
        b"u64" => Some(b'Q'),
        b"any" => Some(b'A'),
        _ => None,
    }
}

fn mangle_static_record_name(rec_name: &[u8], line: usize) -> Result<Vec<u8>, ParseError> {
    let mangled = mangle_static_type_descriptor(rec_name, line)?;
    if mangled.len() == 1 && static_prim_mangled_code(rec_name).is_some() {
        return Err(ParseError {
            line,
            message: format!(
                "primitive type `{}` cannot be used as a record descriptor",
                String::from_utf8_lossy(rec_name)
            ),
        });
    }
    Ok(mangled)
}

/// Iteratively mangle a demangled static `pandasm` type (`i32`, `pkg.Foo`,
/// `i32[][]`, `{Ustd.core.Null,std.core.String}[]`) into its canonical
/// `static_core` descriptor (`I`, `Lpkg/Foo;`, `[[I`,
/// `[{ULstd/core/Null;Lstd/core/String;}`) in `O(N)` time and `0` recursion.
pub(crate) fn mangle_static_type_descriptor(
    input: &[u8],
    line: usize,
) -> Result<Vec<u8>, ParseError> {
    struct UnionMangleFrame {
        close_pos: usize,
        after_pos: usize,
        members: usize,
    }

    let s = trim_ascii(input);
    if s.is_empty() {
        return Err(ParseError {
            line,
            message: "empty type name".into(),
        });
    }

    // Pass 1: match `{` -> `}` pairs in `O(N)` so union array ranks `{U...}[]`
    // can be emitted as `[` prefixes before `{U` without recursion or `Vec::insert`.
    let mut matching_close = vec![0usize; s.len()];
    let mut brace_stack: Vec<usize> = Vec::new();
    for (i, &b) in s.iter().enumerate() {
        if b == b'{' {
            brace_stack.push(i);
        } else if b == b'}' {
            let Some(open) = brace_stack.pop() else {
                return Err(ParseError {
                    line,
                    message: format!(
                        "unmatched `}}` in type descriptor `{}`",
                        String::from_utf8_lossy(s)
                    ),
                });
            };
            matching_close[open] = i;
        }
    }
    if !brace_stack.is_empty() {
        return Err(ParseError {
            line,
            message: format!(
                "unclosed `{{` in type descriptor `{}`",
                String::from_utf8_lossy(s)
            ),
        });
    }

    let mut out = Vec::with_capacity(s.len() + 4);
    let mut stack: Vec<UnionMangleFrame> = Vec::new();
    let mut pos = 0usize;
    let mut expect_member = true;

    loop {
        while pos < s.len() && s[pos].is_ascii_whitespace() {
            pos += 1;
        }

        if !expect_member {
            if let Some(top) = stack.last() {
                if pos == top.close_pos {
                    if top.members == 0 {
                        return Err(ParseError {
                            line,
                            message: "empty union `{U}` descriptor".into(),
                        });
                    }
                    let after = top.after_pos;
                    stack.pop();
                    out.push(b'}');
                    pos = after;
                    expect_member = false;
                    continue;
                }
                if s.get(pos) == Some(&b',') {
                    pos += 1;
                    expect_member = true;
                    continue;
                }
                return Err(ParseError {
                    line,
                    message: format!(
                        "expected `,` or `}}` in union descriptor `{}`",
                        String::from_utf8_lossy(s)
                    ),
                });
            }
            if pos == s.len() {
                break;
            }
            return Err(ParseError {
                line,
                message: format!(
                    "unexpected trailing characters in type descriptor `{}`",
                    String::from_utf8_lossy(s)
                ),
            });
        }

        // Expecting a type atom (either `{U...}[]*` or `<base>[]*`).
        if pos >= s.len() {
            return Err(ParseError {
                line,
                message: format!("truncated type descriptor `{}`", String::from_utf8_lossy(s)),
            });
        }

        if s[pos] == b'{' {
            if s.get(pos + 1) != Some(&b'U') {
                return Err(ParseError {
                    line,
                    message: format!(
                        "unsupported `{}` synthetic type (expected `{{U...}}`)",
                        String::from_utf8_lossy(&s[pos..])
                    ),
                });
            }
            let close_pos = matching_close[pos];
            let (rank, after_pos) = consume_array_brackets(s, close_pos + 1, line)?;
            if let Some(parent) = stack.last_mut() {
                parent.members += 1;
            }
            out.extend(std::iter::repeat_n(b'[', rank));
            out.extend_from_slice(b"{U");
            stack.push(UnionMangleFrame {
                close_pos,
                after_pos,
                members: 0,
            });
            pos += 2;
            expect_member = true;
            continue;
        }

        // Scan base atom up to `[` / `,` / `}` / whitespace.
        let start = pos;
        while pos < s.len()
            && s[pos] != b'['
            && s[pos] != b']'
            && s[pos] != b','
            && s[pos] != b'}'
            && s[pos] != b'{'
            && !s[pos].is_ascii_whitespace()
        {
            pos += 1;
        }
        let atom = &s[start..pos];
        if atom.is_empty() {
            return Err(ParseError {
                line,
                message: format!("empty type component in `{}`", String::from_utf8_lossy(s)),
            });
        }
        let (rank, after_brackets) = consume_array_brackets(s, pos, line)?;
        pos = after_brackets;

        if let Some(parent) = stack.last_mut() {
            parent.members += 1;
        }

        out.extend(std::iter::repeat_n(b'[', rank));
        if let Some(prim_b) = static_prim_mangled_code(atom) {
            if prim_b == b'V' && (rank > 0 || !stack.is_empty()) {
                return Err(ParseError {
                    line,
                    message: "`void` cannot be an array element or union member".into(),
                });
            }
            out.push(prim_b);
        } else if atom.starts_with(b"L") && atom.ends_with(b";") && atom.len() >= 3 {
            // Already-mangled `Lpkg/Foo;` descriptor.
            out.extend_from_slice(atom);
        } else {
            out.push(b'L');
            for &ch in atom {
                out.push(if ch == b'.' { b'/' } else { ch });
            }
            out.push(b';');
        }

        expect_member = false;
    }

    Ok(out)
}

fn consume_array_brackets(
    s: &[u8],
    mut pos: usize,
    line: usize,
) -> Result<(usize, usize), ParseError> {
    let mut rank = 0usize;
    while s.get(pos) == Some(&b'[') {
        if s.get(pos + 1) != Some(&b']') {
            return Err(ParseError {
                line,
                message: format!(
                    "malformed array suffix in type `{}` (expected `[]`)",
                    String::from_utf8_lossy(s)
                ),
            });
        }
        rank += 1;
        pos += 2;
    }
    if s.get(pos) == Some(&b']') {
        return Err(ParseError {
            line,
            message: format!("unmatched `]` in type `{}`", String::from_utf8_lossy(s)),
        });
    }
    Ok((rank, pos))
}

// ---------------------------------------------------------------------------
// Instruction, String, Attribute & Number Scanning Helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum StaticBytecodeFieldWidth {
    Bits32,
    Bits64,
    Obj(StringId),
    AnyObj,
}

fn classify_field_opcode(bc: &StaticBytecode) -> (StaticBytecodeFieldWidth, bool) {
    match bc {
        StaticBytecode::Ldstatic(_) | StaticBytecode::Ststatic(_) => {
            (StaticBytecodeFieldWidth::Bits32, true)
        }
        StaticBytecode::LdstaticWide(_) | StaticBytecode::StstaticWide(_) => {
            (StaticBytecodeFieldWidth::Bits64, true)
        }
        StaticBytecode::LdstaticObj(_) | StaticBytecode::StstaticObj(_) => {
            (StaticBytecodeFieldWidth::AnyObj, true)
        }
        StaticBytecode::LdobjWide(..)
        | StaticBytecode::StobjWide(..)
        | StaticBytecode::LdobjVWide(..)
        | StaticBytecode::StobjVWide(..)
        | StaticBytecode::EtsLdobjNameWide(..)
        | StaticBytecode::EtsStobjNameWide(..) => (StaticBytecodeFieldWidth::Bits64, false),
        StaticBytecode::LdobjObj(..)
        | StaticBytecode::StobjObj(..)
        | StaticBytecode::LdobjVObj(..)
        | StaticBytecode::StobjVObj(..)
        | StaticBytecode::EtsLdobjNameObj(..)
        | StaticBytecode::EtsStobjNameObj(..) => (StaticBytecodeFieldWidth::AnyObj, false),
        _ => (StaticBytecodeFieldWidth::Bits32, false),
    }
}

fn find_entity_insns<'a>(
    insns: &'a [StaticBytecode],
    entity_slots: &'a [StagedEntitySlot],
) -> Vec<(&'a StaticBytecode, &'a StagedEntitySlot)> {
    let mut by_key: HashMap<(StaticEntityKind, u32), usize> =
        HashMap::with_capacity(entity_slots.len());
    for (idx, (k, _)) in entity_slots.iter().enumerate() {
        by_key.insert(*k, idx);
    }
    let mut out = Vec::with_capacity(entity_slots.len());
    for bc in insns {
        let (ops, len) = bc.entity_operands_inline();
        for &(kind, eid) in &ops[..len] {
            if let Some(&s_idx) = by_key.get(&(kind, eid.0)) {
                out.push((bc, &entity_slots[s_idx]));
            }
        }
    }
    out
}

struct PendingMethodRef {
    sig: Vec<u8>,
    has_static_mod: bool,
    is_initobj: bool,
    is_virt: bool,
    line: usize,
}

struct PendingFieldRef {
    owner_desc: StringId,
    field_name: StringId,
    width: StaticBytecodeFieldWidth,
    is_static_op: bool,
    line: usize,
}

#[derive(Clone, Copy)]
struct PendingHexLitRef {
    parent_slot: usize,
    value_pos: usize,
    hex_offset: u32,
    line: usize,
}

fn collect_ann_refs(
    group: &StagedAnnGroup,
    method_refs: &mut Vec<PendingMethodRef>,
    enum_refs: &mut Vec<(Vec<u8>, usize)>,
) {
    for node in &group.nodes {
        for (_, val) in &node.elements {
            match val {
                StagedAnnVal::Scalar(StagedAnnScalar::MethodSig {
                    sig,
                    has_static_mod,
                    line,
                }) => {
                    method_refs.push(PendingMethodRef {
                        sig: sig.clone(),
                        has_static_mod: *has_static_mod,
                        is_initobj: false,
                        is_virt: false,
                        line: *line,
                    });
                }
                StagedAnnVal::Scalar(StagedAnnScalar::EnumField { full_field, line }) => {
                    enum_refs.push((full_field.clone(), *line));
                }
                StagedAnnVal::Array { items, .. } => {
                    for item in items {
                        match item {
                            StagedAnnScalar::MethodSig {
                                sig,
                                has_static_mod,
                                line,
                            } => {
                                method_refs.push(PendingMethodRef {
                                    sig: sig.clone(),
                                    has_static_mod: *has_static_mod,
                                    is_initobj: false,
                                    is_virt: false,
                                    line: *line,
                                });
                            }
                            StagedAnnScalar::EnumField { full_field, line } => {
                                enum_refs.push((full_field.clone(), *line));
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// Returns `(max_reg_slots, has_trailing_acc_imm)` for the 12 `id_shift`
/// static call instructions that omit unused trailing register operands in `.pa`.
fn id_shift_call_shape(mnemonic: &str) -> Option<(usize, bool)> {
    match mnemonic {
        "initobj.short" | "call.short" | "call.virt.short" | "ets.call.name.short" => {
            Some((2, false))
        }
        "initobj" | "call" | "call.virt" | "ets.call.name" => Some((4, false)),
        "call.acc.short" | "call.virt.acc.short" => Some((1, true)),
        "call.acc" | "call.virt.acc" => Some((3, true)),
        _ => None,
    }
}

fn parse_reg_operand(
    tok: &[u8],
    max_vreg_seen: &mut Option<u16>,
    line: usize,
) -> Result<UnresolvedRegOrOp, ParseError> {
    let t = trim_ascii(tok);
    if let Some(rest) = t.strip_prefix(b"v") {
        let idx = std::str::from_utf8(rest)
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| ParseError {
                line,
                message: format!("invalid virtual register `{}`", String::from_utf8_lossy(t)),
            })?;
        *max_vreg_seen = Some(max_vreg_seen.map_or(idx, |m| m.max(idx)));
        return Ok(UnresolvedRegOrOp::VReg(idx));
    }
    if let Some(rest) = t.strip_prefix(b"a") {
        let idx = std::str::from_utf8(rest)
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| ParseError {
                line,
                message: format!("invalid argument register `{}`", String::from_utf8_lossy(t)),
            })?;
        return Ok(UnresolvedRegOrOp::AReg(idx, line));
    }
    Err(ParseError {
        line,
        message: format!(
            "expected register (`v<N>` or `a<K>`), got `{}`",
            String::from_utf8_lossy(t)
        ),
    })
}

fn parse_insn_immediate(mnemonic: &str, tok: &[u8], line: usize) -> Result<i64, ParseError> {
    let t = trim_ascii(tok);
    let is_f32_imm = matches!(mnemonic, "fldai" | "fmovi");
    let is_f64_imm = matches!(mnemonic, "fldai.64" | "fmovi.64" | "fldai.dyn");
    let is_i64_imm = matches!(mnemonic, "ldai.64" | "movi.64");

    if is_f32_imm {
        if let Some(hex) = t.strip_prefix(b"0x").or_else(|| t.strip_prefix(b"0X")) {
            let raw_u64 = u64::from_str_radix(
                std::str::from_utf8(hex).map_err(|_| ParseError {
                    line,
                    message: "invalid hex immediate".into(),
                })?,
                16,
            )
            .map_err(|_| ParseError {
                line,
                message: format!("invalid hex immediate `{}`", String::from_utf8_lossy(t)),
            })?;
            return Ok(i64::from(raw_u64 as u32 as i32));
        }
        let f = parse_f64_tok(t, line)? as f32;
        return Ok(i64::from(f.to_bits() as i32));
    }

    if is_f64_imm {
        if let Some(hex) = t.strip_prefix(b"0x").or_else(|| t.strip_prefix(b"0X")) {
            let raw_u64 = u64::from_str_radix(
                std::str::from_utf8(hex).map_err(|_| ParseError {
                    line,
                    message: "invalid hex immediate".into(),
                })?,
                16,
            )
            .map_err(|_| ParseError {
                line,
                message: format!("invalid hex immediate `{}`", String::from_utf8_lossy(t)),
            })?;
            return Ok(raw_u64 as i64);
        }
        let d = parse_f64_tok(t, line)?;
        return Ok(d.to_bits() as i64);
    }

    if is_i64_imm {
        return parse_signed_or_hex_i64(t, 64, line);
    }

    // 8/16/32-bit integer immediates: support both 64-bit two's-complement
    // `0xffffffffffffffff` emitted by `ark_disasm` AND 32-bit `0xffffffff`!
    if let Some(hex) = t.strip_prefix(b"0x").or_else(|| t.strip_prefix(b"0X")) {
        let s = std::str::from_utf8(hex).map_err(|_| ParseError {
            line,
            message: "invalid hex immediate".into(),
        })?;
        let raw_u64 = u64::from_str_radix(s, 16).map_err(|_| ParseError {
            line,
            message: format!("invalid hex immediate `{}`", String::from_utf8_lossy(t)),
        })?;
        if raw_u64 > (i32::MAX as u64) && raw_u64 <= u64::from(u32::MAX) {
            return Ok(i64::from(raw_u64 as u32 as i32));
        }
        return Ok(raw_u64 as i64);
    }
    parse_signed_or_hex_i64(t, 64, line)
}

fn ann_array_tag_from_component(comp: &[u8], line: usize) -> Result<u8, ParseError> {
    Ok(match comp {
        b"u1" => AVT::ArrayU1 as u8,
        b"i8" => AVT::ArrayI8 as u8,
        b"u8" => AVT::ArrayU8 as u8,
        b"i16" => AVT::ArrayI16 as u8,
        b"u16" => AVT::ArrayU16 as u8,
        b"i32" => AVT::ArrayI32 as u8,
        b"u32" => AVT::ArrayU32 as u8,
        b"i64" => AVT::ArrayI64 as u8,
        b"u64" => AVT::ArrayU64 as u8,
        b"f32" => AVT::ArrayF32 as u8,
        b"f64" => AVT::ArrayF64 as u8,
        b"string" => AVT::ArrayString as u8,
        b"record" => AVT::ArrayRecord as u8,
        b"method" => AVT::ArrayMethod as u8,
        b"enum" => AVT::ArrayEnum as u8,
        b"annotation" => AVT::ArrayAnnotation as u8,
        _ => {
            return Err(ParseError {
                line,
                message: format!(
                    "unsupported `ets.annotation.element.array.component.type={}`",
                    String::from_utf8_lossy(comp)
                ),
            });
        }
    })
}

fn infer_ann_array_component_type<'a>(
    items: &[Vec<u8>],
    id_defs: &HashMap<Vec<u8>, Vec<usize>>,
) -> &'a [u8] {
    let Some(first) = items.first().map(|v| trim_ascii(v)) else {
        return b"i32";
    };
    if first.starts_with(b"\"") {
        return b"string";
    }
    if id_defs.contains_key(first) {
        return b"annotation";
    }
    if find_colon_paren_at_depth_zero(first).is_some() {
        return b"method";
    }
    if let Ok(s) = std::str::from_utf8(first) {
        if s.parse::<i64>().is_ok() {
            return b"i32";
        }
        if s.parse::<f64>().is_ok() {
            return b"f64";
        }
    }
    b"record"
}

fn extract_ann_array_raw_items(
    raw_values: &[Vec<u8>],
    line: usize,
) -> Result<Vec<Vec<u8>>, ParseError> {
    if raw_values.is_empty() {
        return Ok(Vec::new());
    }
    if raw_values.len() == 1 {
        let only = trim_ascii(&raw_values[0]);
        if only.is_empty() {
            return Ok(Vec::new());
        }
        // Brace-wrapped `{}` or `{v1, v2, ...}` (guarding `!only.starts_with(b"{U")`
        // so `{U...}` union record names are never mistaken for array braces!).
        if only.starts_with(b"{") && only.ends_with(b"}") && !only.starts_with(b"{U") {
            let inner = trim_ascii(&only[1..only.len() - 1]);
            if inner.is_empty() {
                return Ok(Vec::new());
            }
            let parts = split_comma_outside_quotes_and_braces(inner, line)?;
            return Ok(parts.into_iter().map(|p| trim_ascii(p).to_vec()).collect());
        }
    }
    Ok(raw_values.to_vec())
}

fn parse_array_numeric_key(key: &[u8], line: usize) -> Result<Option<u32>, ParseError> {
    let Some(num_bytes) = key.strip_prefix(b"array_") else {
        return Ok(None);
    };
    let Ok(num_str) = std::str::from_utf8(num_bytes) else {
        return Ok(None);
    };
    if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return Ok(None);
    }
    let idx = num_str.parse::<u32>().map_err(|_| ParseError {
        line,
        message: format!(
            "`.array {}` index overflowed u32",
            String::from_utf8_lossy(key)
        ),
    })?;
    if idx > MAX_EXPLICIT_ARRAY_INDEX {
        return Err(ParseError {
            line,
            message: format!(
                "`.array {}` index exceeds maximum {}",
                String::from_utf8_lossy(key),
                MAX_EXPLICIT_ARRAY_INDEX
            ),
        });
    }
    Ok(Some(idx))
}

#[inline]
fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = s {
        if first.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    while let [rest @ .., last] = s {
        if last.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    s
}

fn split_first_ws(s: &[u8]) -> Option<(&[u8], &[u8])> {
    let pos = s.iter().position(u8::is_ascii_whitespace)?;
    Some((&s[..pos], &s[pos + 1..]))
}

fn split_ws_tokens(s: &[u8]) -> Vec<&[u8]> {
    s.split(u8::is_ascii_whitespace)
        .filter(|t| !t.is_empty())
        .collect()
}

fn inline_literal_array_matches(existing: &[LiteralValue], candidate: &[LiteralValue]) -> bool {
    if existing == candidate {
        return true;
    }
    homogeneous_equals_tagged(existing, candidate) || homogeneous_equals_tagged(candidate, existing)
}

fn homogeneous_equals_tagged(hom_side: &[LiteralValue], tag_side: &[LiteralValue]) -> bool {
    let [single] = hom_side else {
        return false;
    };
    match single {
        LiteralValue::ArrayU1(v) => {
            v.len() == tag_side.len()
                && v.iter()
                    .zip(tag_side)
                    .all(|(&a, b)| matches!(b, LiteralValue::Bool(x) if *x == a))
        }
        LiteralValue::ArrayI8(v) => {
            v.len() == tag_side.len()
                && v.iter().zip(tag_side).all(
                    |(&a, b)| matches!(b, LiteralValue::Integer(x) if *x == (i32::from(a) as u32)),
                )
        }
        LiteralValue::ArrayU8(v) => {
            v.len() == tag_side.len()
                && v.iter()
                    .zip(tag_side)
                    .all(|(&a, b)| matches!(b, LiteralValue::Integer(x) if *x == u32::from(a)))
        }
        LiteralValue::ArrayI16(v) => {
            v.len() == tag_side.len()
                && v.iter().zip(tag_side).all(
                    |(&a, b)| matches!(b, LiteralValue::Integer(x) if *x == (i32::from(a) as u32)),
                )
        }
        LiteralValue::ArrayU16(v) => {
            v.len() == tag_side.len()
                && v.iter()
                    .zip(tag_side)
                    .all(|(&a, b)| matches!(b, LiteralValue::Integer(x) if *x == u32::from(a)))
        }
        LiteralValue::ArrayI32(v) => {
            v.len() == tag_side.len()
                && v.iter()
                    .zip(tag_side)
                    .all(|(&a, b)| matches!(b, LiteralValue::Integer(x) if *x == (a as u32)))
        }
        LiteralValue::ArrayU32(v) => {
            v.len() == tag_side.len()
                && v.iter()
                    .zip(tag_side)
                    .all(|(&a, b)| matches!(b, LiteralValue::Integer(x) if *x == a))
        }
        LiteralValue::ArrayI64(v) => {
            v.len() == tag_side.len()
                && v.iter()
                    .zip(tag_side)
                    .all(|(&a, b)| matches!(b, LiteralValue::BigInt(x) if *x == a))
        }
        LiteralValue::ArrayF32(v) => {
            v.len() == tag_side.len()
                && v.iter().zip(tag_side).all(
                    |(&a, b)| matches!(b, LiteralValue::Float(x) if x.to_bits() == a.to_bits()),
                )
        }
        LiteralValue::ArrayF64(v) => {
            v.len() == tag_side.len()
                && v.iter().zip(tag_side).all(
                    |(&a, b)| matches!(b, LiteralValue::Double(x) if x.to_bits() == a.to_bits()),
                )
        }
        LiteralValue::ArrayString(v) => {
            v.len() == tag_side.len()
                && v.iter()
                    .zip(tag_side)
                    .all(|(&a, b)| matches!(b, LiteralValue::String(x) if *x == a))
        }
        _ => false,
    }
}

fn trim_ascii_start(mut s: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = s {
        if first.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    s
}

fn is_closing_quote_before_comment(
    line: &[u8],
    quote_idx: usize,
    last_quote_idx: Option<usize>,
) -> bool {
    if last_quote_idx == Some(quote_idx) {
        return true;
    }
    let after = trim_ascii_start(&line[quote_idx + 1..]);
    if after.is_empty() {
        return true;
    }
    if after.starts_with(b"#")
        && after
            .get(1)
            .is_none_or(|&nb| nb.is_ascii_whitespace() || nb == b'#')
    {
        return true;
    }
    matches!(after[0], b',' | b'>' | b'}' | b']' | b'<' | b'"')
}

/// Strip `#` comment outside double-quoted `"..."` strings while preserving
/// `#`-prefixed identifiers (`#ordinal`, `#ItemsArray`, `Color.#ordinal`,
/// `#stdlib.%%union_prop-...`).
fn strip_comment_outside_quotes(raw_line: &[u8]) -> &[u8] {
    let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
    let trimmed_start = trim_ascii_start(line);
    if trimmed_start.is_empty() {
        return &b""[..];
    }
    if trimmed_start.starts_with(b"#") && !trimmed_start.starts_with(b"#stdlib.") {
        return &b""[..];
    }

    let last_quote_idx = line.iter().rposition(|&b| b == b'"');
    let mut in_quote = false;
    let mut i = line.len() - trimmed_start.len();
    while i < line.len() {
        let b = line[i];
        if in_quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' && is_closing_quote_before_comment(line, i, last_quote_idx) {
                in_quote = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_quote = true;
            i += 1;
            continue;
        }
        if b == b'#' && i > 0 {
            let prev = line[i - 1];
            let next = line.get(i + 1).copied();
            let prev_ok = prev.is_ascii_whitespace() || matches!(prev, b';' | b'{' | b'}' | b'>');
            let next_ok = match next {
                None => true,
                Some(nb) => nb.is_ascii_whitespace() || nb == b'#',
            };
            if prev_ok && next_ok {
                return &line[..i];
            }
        }
        i += 1;
    }
    line
}

fn count_braces_outside_quotes(line: &[u8]) -> i32 {
    let mut depth = 0i32;
    let mut in_quote = false;
    let mut i = 0usize;
    while i < line.len() {
        let b = line[i];
        if in_quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_quote = false;
            }
        } else if b == b'"' {
            in_quote = true;
        } else if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth -= 1;
        }
        i += 1;
    }
    depth
}

fn find_byte_outside_quotes(s: &[u8], target: u8) -> Option<usize> {
    let mut in_quote = false;
    let mut brace_depth = 0i32;
    let mut i = 0usize;
    while i < s.len() {
        let b = s[i];
        if in_quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_quote = false;
            }
        } else if b == b'"' {
            in_quote = true;
        } else if b == target && (target == b'{' || brace_depth == 0) {
            return Some(i);
        } else if b == b'{' {
            brace_depth += 1;
        } else if b == b'}' {
            brace_depth -= 1;
        }
        i += 1;
    }
    None
}

fn rfind_byte_outside_quotes(s: &[u8], target: u8) -> Option<usize> {
    s.iter().rposition(|&b| b == target)
}

fn rfind_dot_at_brace_depth_zero(s: &[u8]) -> Option<usize> {
    let mut brace_depth = 0i32;
    let mut angle_depth = 0i32;
    let mut last = None;
    for (i, &b) in s.iter().enumerate() {
        if b == b'{' {
            brace_depth += 1;
        } else if b == b'}' {
            brace_depth -= 1;
        } else if b == b'<' {
            angle_depth += 1;
        } else if b == b'>' && angle_depth > 0 {
            angle_depth -= 1;
        } else if b == b'.' && brace_depth == 0 && angle_depth == 0 {
            last = Some(i);
        }
    }
    last
}

fn find_colon_paren_at_depth_zero(s: &[u8]) -> Option<usize> {
    let mut brace_depth = 0i32;
    let mut angle_depth = 0i32;
    for (i, &b) in s.iter().enumerate() {
        if b == b'{' {
            brace_depth += 1;
        } else if b == b'}' {
            brace_depth -= 1;
        } else if b == b'<' {
            angle_depth += 1;
        } else if b == b'>' && angle_depth > 0 {
            angle_depth -= 1;
        } else if b == b':' && brace_depth == 0 && angle_depth == 0 && s.get(i + 1) == Some(&b'(') {
            return Some(i);
        }
    }
    None
}

fn find_leading_label_colon(s: &[u8]) -> Option<usize> {
    for (i, &b) in s.iter().enumerate() {
        if b == b':' {
            // Distinguish `label:` from `Owner.method:(args)`!
            if s.get(i + 1) == Some(&b'(') {
                return None;
            }
            return Some(i);
        }
        if b.is_ascii_whitespace() || b == b'"' || b == b'<' || b == b'{' {
            return None;
        }
    }
    None
}

/// Split a leading demangled type or record name (`i32`, `pkg.Foo`,
/// `{Ustd.core.Null, std.core.String}[]`,
/// `#stdlib.%%union_prop-Array<Double|String>|Array<String>`) from the rest of
/// the line, tracking `{...}` brace depth and identifier `<...>` angle-bracket
/// depth so embedded `<...>` generic fragments are never mistaken for `<attrs>`.
fn split_type_or_name_prefix(s: &[u8], line: usize) -> Result<(&[u8], &[u8]), ParseError> {
    let mut brace_depth = 0i32;
    let mut angle_depth = 0i32;
    let mut i = 0usize;
    while i < s.len() {
        let b = s[i];
        if b == b'{' && angle_depth == 0 {
            brace_depth += 1;
        } else if b == b'}' && angle_depth == 0 {
            brace_depth -= 1;
            if brace_depth < 0 {
                return Err(ParseError {
                    line,
                    message: format!("unmatched `}}` in `{}`", String::from_utf8_lossy(s)),
                });
            }
        } else if brace_depth == 0 {
            if angle_depth > 0 {
                if b == b'<' {
                    angle_depth += 1;
                } else if b == b'>' {
                    angle_depth -= 1;
                }
            } else if b.is_ascii_whitespace() {
                return Ok((&s[..i], &s[i..]));
            } else if b == b'<' {
                if i > 0 && is_known_attr_prefix(&s[i + 1..]) {
                    return Ok((&s[..i], &s[i..]));
                }
                angle_depth += 1;
            }
        }
        i += 1;
    }
    if brace_depth != 0 || angle_depth != 0 {
        return Err(ParseError {
            line,
            message: format!("unclosed `{{` or `<` in `{}`", String::from_utf8_lossy(s)),
        });
    }
    Ok((s, &b""[..]))
}

/// Extract optional `<attrs...>` block from the front of `s`, returning
/// `(Some(attr_inner), remaining_after_gt)` or `(None, s)`.
fn extract_optional_angle_attrs(
    s: &[u8],
    line: usize,
) -> Result<(Option<&[u8]>, &[u8]), ParseError> {
    if !s.starts_with(b"<") {
        return Ok((None, s));
    }
    let inner_and_tail = &s[1..];
    let mut in_quote = false;
    let mut angle_depth = 1i32;
    let mut i = 0usize;
    while i < inner_and_tail.len() {
        let b = inner_and_tail[i];
        if in_quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' && is_closing_attr_quote(inner_and_tail, i) {
                in_quote = false;
            }
        } else if b == b'"' {
            in_quote = true;
        } else if b == b'<' {
            angle_depth += 1;
        } else if b == b'>' {
            angle_depth -= 1;
            if angle_depth == 0 {
                return Ok((Some(&inner_and_tail[..i]), &inner_and_tail[i + 1..]));
            }
        }
        i += 1;
    }
    Err(ParseError {
        line,
        message: "unclosed `<...>` attribute list".into(),
    })
}

fn is_known_attr_prefix(s: &[u8]) -> bool {
    let t = trim_ascii(s);
    for kw in [
        b"ets.".as_slice(),
        b"access.".as_slice(),
        b"external".as_slice(),
        b"final".as_slice(),
        b"static".as_slice(),
        b"volatile".as_slice(),
        b"native".as_slice(),
        b"noimpl".as_slice(),
        b"varargs".as_slice(),
        b"ctor".as_slice(),
        b"cctor".as_slice(),
        b"abstract".as_slice(),
        b"interface".as_slice(),
        b"synthetic".as_slice(),
        b"synchronized".as_slice(),
    ] {
        if t.starts_with(kw) {
            return true;
        }
    }
    false
}

/// Heuristic + exact check for whether `"` at `quote_idx` closes a quoted
/// string inside `<attrs...>`: handles both `\"`-escaped quotes and `ark_disasm`
/// raw interior `"` quotes!
fn is_closing_attr_quote(s: &[u8], quote_idx: usize) -> bool {
    let after = trim_ascii_start(&s[quote_idx + 1..]);
    if after.is_empty() || after.starts_with(b">") || after.starts_with(b"}") {
        return true;
    }
    if let Some(after_comma) = after.strip_prefix(b",") {
        let next = trim_ascii_start(after_comma);
        if is_known_attr_prefix(next) || next.starts_with(b"\"") {
            return true;
        }
    }
    false
}

fn split_angle_attr_items(attrs: &[u8], line: usize) -> Result<Vec<&[u8]>, ParseError> {
    let mut out = Vec::new();
    let mut in_quote = false;
    let mut brace_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut angle_depth = 0i32;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < attrs.len() {
        let b = attrs[i];
        if in_quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' && is_closing_attr_quote(attrs, i) {
                in_quote = false;
            }
        } else if b == b'"' {
            in_quote = true;
        } else if b == b'{' {
            brace_depth += 1;
        } else if b == b'}' {
            brace_depth -= 1;
        } else if b == b'(' {
            paren_depth += 1;
        } else if b == b')' {
            paren_depth -= 1;
        } else if b == b'<' {
            angle_depth += 1;
        } else if b == b'>' {
            angle_depth -= 1;
        } else if b == b',' && brace_depth == 0 && paren_depth == 0 && angle_depth == 0 {
            let item = trim_ascii(&attrs[start..i]);
            if !item.is_empty() {
                out.push(item);
            }
            start = i + 1;
        }
        i += 1;
    }
    if in_quote || brace_depth != 0 || paren_depth != 0 || angle_depth != 0 {
        return Err(ParseError {
            line,
            message: "malformed `<...>` attribute list (unclosed quote, brace, paren, or angle)"
                .into(),
        });
    }
    let tail = trim_ascii(&attrs[start..]);
    if !tail.is_empty() {
        out.push(tail);
    }
    Ok(out)
}

fn split_field_init_and_attrs(s: &[u8], line: usize) -> Result<FieldInitAndAttrs<'_>, ParseError> {
    let s = trim_ascii(s);
    if s.is_empty() {
        return Ok((None, None));
    }
    if s.starts_with(b"<") {
        let (attrs, rem) = extract_optional_angle_attrs(s, line)?;
        if !trim_ascii(rem).is_empty() {
            return Err(ParseError {
                line,
                message: "unexpected trailing tokens after field `<...>` attributes".into(),
            });
        }
        return Ok((None, attrs));
    }
    let Some(after_eq) = s.strip_prefix(b"=") else {
        return Err(ParseError {
            line,
            message: format!(
                "expected `=` or `<attrs>` after field name, got `{}`",
                String::from_utf8_lossy(s)
            ),
        });
    };
    let val_and_attrs = trim_ascii(after_eq);
    if val_and_attrs.starts_with(b"\"") {
        // String initializer `= "..." [<attrs>]`: find closing `"` before optional `<...>`.
        let mut i = 1usize;
        let mut close_q = None;
        while i < val_and_attrs.len() {
            let b = val_and_attrs[i];
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                let after_q = trim_ascii_start(&val_and_attrs[i + 1..]);
                if after_q.is_empty() || after_q.starts_with(b"<") {
                    close_q = Some(i);
                    break;
                }
            }
            i += 1;
        }
        let Some(qpos) = close_q else {
            return Err(ParseError {
                line,
                message: "unterminated string literal in field initializer".into(),
            });
        };
        let val_slice = &val_and_attrs[..=qpos];
        let rest = trim_ascii(&val_and_attrs[qpos + 1..]);
        let (attrs, rem) = extract_optional_angle_attrs(rest, line)?;
        if !trim_ascii(rem).is_empty() {
            return Err(ParseError {
                line,
                message: "unexpected tokens after field attributes".into(),
            });
        }
        return Ok((Some(val_slice), attrs));
    }
    if val_and_attrs.starts_with(b"[") {
        // Inline array initializer `= [...] [<attrs>]`.
        let mut depth = 0i32;
        let mut in_q = false;
        let mut close_b = None;
        let mut i = 0usize;
        while i < val_and_attrs.len() {
            let b = val_and_attrs[i];
            if in_q {
                if b == b'\\' {
                    i += 2;
                    continue;
                }
                if b == b'"' {
                    let after_q = trim_ascii_start(&val_and_attrs[i + 1..]);
                    if after_q.starts_with(b",") || after_q.starts_with(b"]") {
                        in_q = false;
                    }
                }
            } else if b == b'"' {
                in_q = true;
            } else if b == b'[' {
                depth += 1;
            } else if b == b']' {
                depth -= 1;
                if depth == 0 {
                    close_b = Some(i);
                    break;
                }
            }
            i += 1;
        }
        let Some(bpos) = close_b else {
            return Err(ParseError {
                line,
                message: "unclosed `[...]` in field array initializer".into(),
            });
        };
        let val_slice = &val_and_attrs[..=bpos];
        let rest = trim_ascii(&val_and_attrs[bpos + 1..]);
        let (attrs, rem) = extract_optional_angle_attrs(rest, line)?;
        if !trim_ascii(rem).is_empty() {
            return Err(ParseError {
                line,
                message: "unexpected tokens after field attributes".into(),
            });
        }
        return Ok((Some(val_slice), attrs));
    }

    if let Some(lt_pos) = val_and_attrs.iter().position(|&b| b == b'<') {
        let val_slice = trim_ascii(&val_and_attrs[..lt_pos]);
        let (attrs, rem) = extract_optional_angle_attrs(&val_and_attrs[lt_pos..], line)?;
        if !trim_ascii(rem).is_empty() {
            return Err(ParseError {
                line,
                message: "unexpected tokens after field attributes".into(),
            });
        }
        Ok((Some(val_slice), attrs))
    } else {
        Ok((Some(val_and_attrs), None))
    }
}

fn split_comma_outside_quotes_and_braces(s: &[u8], line: usize) -> Result<Vec<&[u8]>, ParseError> {
    let mut out = Vec::new();
    let mut in_quote = false;
    let mut brace_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut bracket_depth = 0i32;
    let mut angle_depth = 0i32;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < s.len() {
        let b = s[i];
        if in_quote {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                let after = trim_ascii_start(&s[i + 1..]);
                if after.is_empty()
                    || after.starts_with(b",")
                    || after.starts_with(b"]")
                    || after.starts_with(b"}")
                    || after.starts_with(b")")
                {
                    in_quote = false;
                }
            }
        } else if b == b'"' {
            in_quote = true;
        } else if b == b'{' {
            brace_depth += 1;
        } else if b == b'}' {
            brace_depth -= 1;
        } else if b == b'(' {
            paren_depth += 1;
        } else if b == b')' {
            paren_depth -= 1;
        } else if b == b'[' {
            bracket_depth += 1;
        } else if b == b']' {
            bracket_depth -= 1;
        } else if b == b'<' {
            angle_depth += 1;
        } else if b == b'>' && angle_depth > 0 {
            angle_depth -= 1;
        } else if b == b','
            && brace_depth == 0
            && paren_depth == 0
            && bracket_depth == 0
            && angle_depth == 0
        {
            out.push(trim_ascii(&s[start..i]));
            start = i + 1;
        }
        i += 1;
    }
    if in_quote || brace_depth != 0 || paren_depth != 0 || bracket_depth != 0 || angle_depth != 0 {
        return Err(ParseError {
            line,
            message: format!("unbalanced delimiter in `{}`", String::from_utf8_lossy(s)),
        });
    }
    out.push(trim_ascii(&s[start..]));
    Ok(out)
}

fn split_insn_operands(s: &[u8], line: usize) -> Result<Vec<&[u8]>, ParseError> {
    split_comma_outside_quotes_and_braces(s, line)
}

fn extract_quoted_string_sequence(
    body: &[u8],
    expected_len: usize,
    line: usize,
) -> Result<Vec<Vec<u8>>, ParseError> {
    if expected_len == 0 && body.is_empty() {
        return Ok(Vec::new());
    }
    if expected_len == 1 && body.starts_with(b"\"") && body.ends_with(b"\"") && body.len() >= 2 {
        return Ok(vec![unescape_outer_quoted_string(body, line)?]);
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < body.len() {
        while pos < body.len() && (body[pos].is_ascii_whitespace() || body[pos] == b',') {
            pos += 1;
        }
        if pos >= body.len() {
            break;
        }
        if body[pos] != b'"' {
            return Err(ParseError {
                line,
                message: "expected `\"...\"` string element in `.array`".into(),
            });
        }
        let start = pos;
        pos += 1;
        let mut closed = false;
        while pos < body.len() {
            if body[pos] == b'\\' {
                pos += 2;
                continue;
            }
            if body[pos] == b'"' {
                let after = &body[pos + 1..];
                if after.is_empty() || after[0].is_ascii_whitespace() || after[0] == b',' {
                    let slice = &body[start..=pos];
                    out.push(unescape_outer_quoted_string(slice, line)?);
                    pos += 1;
                    closed = true;
                    break;
                }
            }
            pos += 1;
        }
        if !closed {
            return Err(ParseError {
                line,
                message: "unterminated string literal in `.array`".into(),
            });
        }
    }
    Ok(out)
}

fn unescape_outer_quoted_string(s: &[u8], line: usize) -> Result<Vec<u8>, ParseError> {
    let t = trim_ascii(s);
    if t.len() < 2 || !t.starts_with(b"\"") || !t.ends_with(b"\"") {
        return Err(ParseError {
            line,
            message: format!(
                "expected double-quoted string literal, got `{}`",
                String::from_utf8_lossy(t)
            ),
        });
    }
    let inner = &t[1..t.len() - 1];
    let mut out = Vec::with_capacity(inner.len());
    let mut i = 0usize;
    while i < inner.len() {
        let b = inner[i];
        if b != b'\\' {
            if b == 0 {
                out.extend_from_slice(&[0xc0, 0x80]);
            } else {
                out.push(b);
            }
            i += 1;
            continue;
        }
        let Some(&esc) = inner.get(i + 1) else {
            return Err(ParseError {
                line,
                message: "trailing `\\` in string literal".into(),
            });
        };
        match esc {
            b'a' => out.push(0x07),
            b'b' => out.push(0x08),
            b't' => out.push(b'\t'),
            b'n' => out.push(b'\n'),
            b'v' => out.push(0x0b),
            b'f' => out.push(0x0c),
            b'r' => out.push(b'\r'),
            b'\'' => out.push(b'\''),
            b'"' => out.push(b'"'),
            b'?' => out.push(b'?'),
            b'\\' => out.push(b'\\'),
            b'0' => out.extend_from_slice(&[0xc0, 0x80]),
            b'x' => {
                let Some(hex_slice) = inner.get(i + 2..i + 4) else {
                    return Err(ParseError {
                        line,
                        message: "truncated `\\xHH` escape in string literal".into(),
                    });
                };
                let hex_str = std::str::from_utf8(hex_slice).map_err(|_| ParseError {
                    line,
                    message: "invalid `\\xHH` escape in string literal".into(),
                })?;
                let byte = u8::from_str_radix(hex_str, 16).map_err(|_| ParseError {
                    line,
                    message: "invalid `\\xHH` hex digits in string literal".into(),
                })?;
                if byte == 0 {
                    out.extend_from_slice(&[0xc0, 0x80]);
                } else {
                    out.push(byte);
                }
                i += 4;
                continue;
            }
            other => {
                out.push(other);
            }
        }
        i += 2;
    }
    Ok(out)
}

fn parse_bool_tok(tok: &[u8], line: usize) -> Result<bool, ParseError> {
    match trim_ascii(tok) {
        b"0" | b"0x0" | b"false" => Ok(false),
        b"1" | b"0x1" | b"true" => Ok(true),
        other => Err(ParseError {
            line,
            message: format!(
                "invalid `u1` boolean value `{}` (expected `0`, `1`, `false`, or `true`)",
                String::from_utf8_lossy(other)
            ),
        }),
    }
}

fn parse_int_in_range(tok: &[u8], min: i128, max: i128, line: usize) -> Result<i128, ParseError> {
    let t = trim_ascii(tok);
    let s = std::str::from_utf8(t).map_err(|_| ParseError {
        line,
        message: "non-ASCII integer token".into(),
    })?;
    let val = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i128::from(u64::from_str_radix(hex, 16).map_err(|_| ParseError {
            line,
            message: format!("invalid hex integer `{s}`"),
        })?)
    } else if let Some(neg_hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        -i128::from(u64::from_str_radix(neg_hex, 16).map_err(|_| ParseError {
            line,
            message: format!("invalid hex integer `{s}`"),
        })?)
    } else {
        s.parse::<i128>().map_err(|_| ParseError {
            line,
            message: format!("invalid integer `{s}`"),
        })?
    };
    if val < min || val > max {
        return Err(ParseError {
            line,
            message: format!("integer `{s}` out of range ({min}..={max})"),
        });
    }
    Ok(val)
}

fn parse_u64_tok(tok: &[u8], line: usize) -> Result<u64, ParseError> {
    let t = trim_ascii(tok);
    let s = std::str::from_utf8(t).map_err(|_| ParseError {
        line,
        message: "non-ASCII u64 token".into(),
    })?;
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|_| ParseError {
            line,
            message: format!("invalid hex u64 `{s}`"),
        })
    } else {
        s.parse::<u64>().map_err(|_| ParseError {
            line,
            message: format!("invalid u64 `{s}`"),
        })
    }
}

fn is_homogeneous_array_elem_type(elem_ty: &[u8]) -> bool {
    matches!(
        elem_ty,
        b"u1"
            | b"u8"
            | b"i8"
            | b"u16"
            | b"i16"
            | b"u32"
            | b"i32"
            | b"u64"
            | b"i64"
            | b"f32"
            | b"f64"
            | b"std.core.String"
            | b"panda.String"
            | b"string"
    )
}

fn parse_hex_u32_lit_offset(key: &[u8]) -> Option<u32> {
    let hex = key
        .strip_prefix(b"0x")
        .or_else(|| key.strip_prefix(b"0X"))?;
    let s = std::str::from_utf8(hex).ok()?;
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u32::from_str_radix(s, 16).ok()
}

fn static_literal_array_unaligned_wire_len(values: &[LiteralValue]) -> u32 {
    if values.len() == 1 {
        match &values[0] {
            LiteralValue::ArrayU1(v) => return 9 + v.len() as u32,
            LiteralValue::ArrayU8(v) => return 9 + v.len() as u32,
            LiteralValue::ArrayI8(v) => return 9 + v.len() as u32,
            LiteralValue::ArrayU16(v) => return 9 + (v.len() as u32) * 2,
            LiteralValue::ArrayI16(v) => return 9 + (v.len() as u32) * 2,
            LiteralValue::ArrayU32(v) => return 9 + (v.len() as u32) * 4,
            LiteralValue::ArrayI32(v) => return 9 + (v.len() as u32) * 4,
            LiteralValue::ArrayF32(v) => return 9 + (v.len() as u32) * 4,
            LiteralValue::ArrayString(v) => return 9 + (v.len() as u32) * 4,
            LiteralValue::ArrayU64(v) => return 9 + (v.len() as u32) * 8,
            LiteralValue::ArrayI64(v) => return 9 + (v.len() as u32) * 8,
            LiteralValue::ArrayF64(v) => return 9 + (v.len() as u32) * 8,
            _ => {}
        }
    }
    let mut total = 4u32;
    for v in values {
        total = total.saturating_add(match v {
            LiteralValue::Integer8(_)
            | LiteralValue::Bool(_)
            | LiteralValue::Accessor(_)
            | LiteralValue::NullValue(_)
            | LiteralValue::BuiltinTypeIndex(_) => 2,
            LiteralValue::MethodAffiliate(_) => 3,
            LiteralValue::Double(_) | LiteralValue::BigInt(_) => 9,
            _ => 5,
        });
    }
    total
}

#[inline]
const fn uleb128_wire_len(mut val: u32) -> u32 {
    let mut len = 1u32;
    while val >= 0x80 {
        val >>= 7;
        len += 1;
    }
    len
}

fn mutf8_item_wire_len(bytes_without_nul: &[u8]) -> Option<u32> {
    const MAX_STRING_UTF16_LEN: u32 = 0x7fff_ffff;
    let is_ascii = u8::from(!bytes_without_nul.iter().any(|&b| b > 0x7f));
    let len = bytes_without_nul.len();
    let mut pos = 0usize;
    let mut utf16_units = 0u64;
    while pos < len {
        let d0 = bytes_without_nul[pos];
        if (d0 & 0x80) == 0 {
            utf16_units += 1;
            pos += 1;
        } else if (d0 & 0x20) == 0 {
            utf16_units += 1;
            pos += if len - pos < 2 { 1 } else { 2 };
        } else if (d0 & 0x10) == 0 {
            utf16_units += 1;
            pos += if len - pos < 3 { 1 } else { 3 };
        } else if len - pos < 4 {
            utf16_units += 1;
            pos += 1;
        } else {
            utf16_units += 2;
            pos += 4;
        }
    }
    let utf16_len = u32::try_from(utf16_units).ok()?;
    if utf16_len > MAX_STRING_UTF16_LEN {
        return None;
    }
    let prefix_len = uleb128_wire_len((utf16_len << 1) | u32::from(is_ascii));
    let body_len = u32::try_from(len).ok()?.checked_add(1)?;
    prefix_len.checked_add(body_len)
}

fn is_explicit_float_token(raw: &[u8]) -> bool {
    let t = trim_ascii(raw);
    if matches!(
        t,
        b"inf"
            | b"+inf"
            | b"-inf"
            | b"Infinity"
            | b"+Infinity"
            | b"-Infinity"
            | b"nan"
            | b"+nan"
            | b"-nan"
            | b"NaN"
            | b"+NaN"
            | b"-NaN"
    ) {
        return true;
    }
    if t.starts_with(b"0x")
        || t.starts_with(b"0X")
        || t.starts_with(b"-0x")
        || t.starts_with(b"-0X")
    {
        return false;
    }
    t.contains(&b'.') || t.contains(&b'e') || t.contains(&b'E')
}

fn parse_signed_int_with_hex_mode(
    tok: &[u8],
    bits: u32,
    stream_hex: bool,
    line: usize,
) -> Result<i64, ParseError> {
    let t = trim_ascii(tok);
    if stream_hex && !t.starts_with(b"0x") && !t.starts_with(b"0X") && !t.starts_with(b"-") {
        let s = std::str::from_utf8(t).map_err(|_| ParseError {
            line,
            message: "non-ASCII integer token".into(),
        })?;
        let raw = u64::from_str_radix(s, 16).map_err(|_| ParseError {
            line,
            message: format!("invalid hex integer `{s}`"),
        })?;
        return match bits {
            8 if raw <= u64::from(u8::MAX) => Ok(i64::from(raw as u8 as i8)),
            8 if (raw as u32 as i32) >= i32::from(i8::MIN)
                && (raw as u32 as i32) <= i32::from(i8::MAX)
                && raw <= u64::from(u32::MAX) =>
            {
                Ok(i64::from(raw as u8 as i8))
            }
            16 if raw <= u64::from(u16::MAX) => Ok(i64::from(raw as u16 as i16)),
            16 if (raw as u32 as i32) >= i32::from(i16::MIN)
                && (raw as u32 as i32) <= i32::from(i16::MAX)
                && raw <= u64::from(u32::MAX) =>
            {
                Ok(i64::from(raw as u16 as i16))
            }
            32 if raw <= u64::from(u32::MAX) => Ok(i64::from(raw as u32 as i32)),
            _ => Err(ParseError {
                line,
                message: format!("hex integer `{s}` out of {bits}-bit range"),
            }),
        };
    }
    parse_signed_or_hex_i64(t, bits, line)
}

fn parse_unsigned_int_with_hex_mode(
    tok: &[u8],
    bits: u32,
    stream_hex: bool,
    line: usize,
) -> Result<u64, ParseError> {
    let max_val: u64 = match bits {
        8 => u64::from(u8::MAX),
        16 => u64::from(u16::MAX),
        32 => u64::from(u32::MAX),
        _ => u64::MAX,
    };
    let t = trim_ascii(tok);
    if stream_hex && !t.starts_with(b"0x") && !t.starts_with(b"0X") && !t.starts_with(b"-") {
        let s = std::str::from_utf8(t).map_err(|_| ParseError {
            line,
            message: "non-ASCII integer token".into(),
        })?;
        let raw = u64::from_str_radix(s, 16).map_err(|_| ParseError {
            line,
            message: format!("invalid hex integer `{s}`"),
        })?;
        if raw > max_val {
            return Err(ParseError {
                line,
                message: format!("hex integer `{s}` out of {bits}-bit unsigned range"),
            });
        }
        return Ok(raw);
    }
    let v = parse_int_in_range(t, 0, i128::from(max_val), line)?;
    Ok(v as u64)
}

fn parse_i64_or_u64_bits_with_hex_mode(
    tok: &[u8],
    stream_hex: bool,
    line: usize,
) -> Result<i64, ParseError> {
    let t = trim_ascii(tok);
    if stream_hex && !t.starts_with(b"0x") && !t.starts_with(b"0X") && !t.starts_with(b"-") {
        let s = std::str::from_utf8(t).map_err(|_| ParseError {
            line,
            message: "non-ASCII 64-bit integer token".into(),
        })?;
        let raw = u64::from_str_radix(s, 16).map_err(|_| ParseError {
            line,
            message: format!("invalid hex 64-bit integer `{s}`"),
        })?;
        return Ok(raw as i64);
    }
    parse_signed_or_hex_i64(t, 64, line)
}

fn parse_i32_or_u32_bits_with_hex_mode(
    tok: &[u8],
    stream_hex: bool,
    line: usize,
) -> Result<u32, ParseError> {
    let t = trim_ascii(tok);
    if stream_hex && !t.starts_with(b"0x") && !t.starts_with(b"0X") && !t.starts_with(b"-") {
        let s = std::str::from_utf8(t).map_err(|_| ParseError {
            line,
            message: "non-ASCII 32-bit integer token".into(),
        })?;
        return u32::from_str_radix(s, 16).map_err(|_| ParseError {
            line,
            message: format!("invalid hex 32-bit integer `{s}`"),
        });
    }
    parse_i32_or_u32_bits(t, line)
}

fn parse_i32_or_u32_bits(tok: &[u8], line: usize) -> Result<u32, ParseError> {
    let t = trim_ascii(tok);
    let s = std::str::from_utf8(t).map_err(|_| ParseError {
        line,
        message: "non-ASCII 32-bit integer token".into(),
    })?;
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        let v = u64::from_str_radix(hex, 16).map_err(|_| ParseError {
            line,
            message: format!("invalid hex integer `{s}`"),
        })?;
        if v <= u64::from(u32::MAX) {
            return Ok(v as u32);
        }
        let as_i64 = v as i64;
        if as_i64 >= i64::from(i32::MIN) && as_i64 <= i64::from(i32::MAX) {
            return Ok(as_i64 as i32 as u32);
        }
        return Err(ParseError {
            line,
            message: format!("32-bit hex integer `{s}` out of range"),
        });
    }
    if let Some(neg_hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        let v = i64::from_str_radix(neg_hex, 16)
            .map(|x| -x)
            .map_err(|_| ParseError {
                line,
                message: format!("invalid hex integer `{s}`"),
            })?;
        let i = i32::try_from(v).map_err(|_| ParseError {
            line,
            message: format!("32-bit integer `{s}` out of range"),
        })?;
        return Ok(i as u32);
    }
    if s.starts_with('-') {
        let i = s.parse::<i32>().map_err(|_| ParseError {
            line,
            message: format!("32-bit signed integer `{s}` out of range"),
        })?;
        Ok(i as u32)
    } else {
        let u = s.parse::<u32>().map_err(|_| ParseError {
            line,
            message: format!("32-bit integer `{s}` out of range"),
        })?;
        Ok(u)
    }
}

fn parse_signed_or_hex_i64(tok: &[u8], bits: u32, line: usize) -> Result<i64, ParseError> {
    let t = trim_ascii(tok);
    let s = std::str::from_utf8(t).map_err(|_| ParseError {
        line,
        message: "non-ASCII integer token".into(),
    })?;
    let val: i64 = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        let raw = u64::from_str_radix(hex, 16).map_err(|_| ParseError {
            line,
            message: format!("invalid hex integer `{s}`"),
        })?;
        match bits {
            8 if raw <= u64::from(u8::MAX) => i64::from(raw as u8 as i8),
            16 if raw <= u64::from(u16::MAX) => i64::from(raw as u16 as i16),
            32 if raw <= u64::from(u32::MAX) => i64::from(raw as u32 as i32),
            _ => raw as i64,
        }
    } else if let Some(neg_hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        let mag = u64::from_str_radix(neg_hex, 16).map_err(|_| ParseError {
            line,
            message: format!("invalid hex integer `{s}`"),
        })?;
        (mag as i64).wrapping_neg()
    } else if let Ok(signed) = s.parse::<i64>() {
        signed
    } else if bits == 64
        && let Ok(unsigned) = s.parse::<u64>()
    {
        unsigned as i64
    } else {
        return Err(ParseError {
            line,
            message: format!("invalid integer `{s}`"),
        });
    };

    let (min_v, max_v) = match bits {
        8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
        16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
        32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
        _ => (i64::MIN, i64::MAX),
    };
    if val < min_v || val > max_v {
        return Err(ParseError {
            line,
            message: format!("integer `{s}` out of {bits}-bit signed range"),
        });
    }
    Ok(val)
}

fn parse_f64_tok(tok: &[u8], line: usize) -> Result<f64, ParseError> {
    let t = trim_ascii(tok);
    let s = std::str::from_utf8(t).map_err(|_| ParseError {
        line,
        message: "non-ASCII float literal".into(),
    })?;
    match s {
        "inf" | "+inf" | "Infinity" | "+Infinity" => Ok(f64::INFINITY),
        "-inf" | "-Infinity" => Ok(f64::NEG_INFINITY),
        "nan" | "+nan" | "NaN" => Ok(f64::from_bits(0x7ff8_0000_0000_0000)),
        "-nan" | "-NaN" => Ok(f64::from_bits(0xfff8_0000_0000_0000)),
        _ => {
            if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X"))
                && !s.contains('p')
                && !s.contains('P')
            {
                let bits = u64::from_str_radix(hex, 16).map_err(|_| ParseError {
                    line,
                    message: format!("invalid float hex bits `{s}`"),
                })?;
                return Ok(f64::from_bits(bits));
            }
            s.parse::<f64>().map_err(|_| ParseError {
                line,
                message: format!("invalid floating-point literal `{s}`"),
            })
        }
    }
}
