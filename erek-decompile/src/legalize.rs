//! The identifier legalizer: every emitted
//! identifier passes through here so that Stage-C output *parses* — the
//! d-P4 recompile gate depends on it.
//!
//! Rules:
//!
//! 1. **Valid JS identifier**: ASCII letters/`_`/`$` start, plus Unicode
//!    letters (approximated by [`char::is_alphabetic`]/`is_alphanumeric` —
//!    close enough to ID_Start/ID_Continue for corpus names, documented);
//!    anything else becomes `_`.
//! 2. **No reserved words** (full ES2022 keyword + future-reserved +
//!    strict-reserved set, plus `undefined`/`arguments`/`eval` which are
//!    legal but shadow-hostile): a trailing `_` is appended.
//!    2b. **No non-writable globals** (ECMA-262 §19.1 — the global object's
//!    VALUE properties with `[[Writable]]: false` are exactly `undefined`,
//!    `NaN`, `Infinity`; `undefined` is already in rule 2). A local
//!    declaration under one of these names is legal JS per spec (Node
//!    accepts `const NaN = …` in function scope) but es2abc resolves the
//!    identifier to the global RECORD and compiles the initializer as a
//!    STORE to the read-only global — `TypeError: Cannot assign to read
//!    only property` at runtime (N74, the test262
//!    read-only-global-name-collision class). So these names are never
//!    used as declared bindings; property ACCESSES (`Number.NaN`) are
//!    unaffected — [`is_legal_ident`] still accepts them.
//! 3. **Collision-disambiguated per scope**: a [`Legalizer`] owns a
//!    used-name set (one per function); collisions get `$1`, `$2`, …
//!    suffixes in first-come-first-served order (deterministic).
//!
//! Special forms (`this`, `super`, `new.target`, `globalThis`) never pass
//! through here — they are not declared names.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::ident_set_dag::IdentSetDag;

/// Whether `s` is a reserved (or shadow-hostile) word: ES2022 keywords,
/// future reserved words, strict-mode reserved words, and the
/// shadow-hostile-but-legal trio (`undefined`, `arguments`, `eval`).
#[inline]
#[must_use]
pub fn is_reserved(s: &str) -> bool {
    matches!(
        s,
        // Keywords (ECMA-262 §12.7.2) & future reserved.
        "await"
            | "break"
            | "case"
            | "catch"
            | "class"
            | "const"
            | "continue"
            | "debugger"
            | "default"
            | "delete"
            | "do"
            | "else"
            | "enum"
            | "export"
            | "extends"
            | "false"
            | "finally"
            | "for"
            | "function"
            | "if"
            | "import"
            | "in"
            | "instanceof"
            | "new"
            | "null"
            | "return"
            | "super"
            | "switch"
            | "this"
            | "throw"
            | "true"
            | "try"
            | "typeof"
            | "var"
            | "void"
            | "while"
            | "with"
            | "yield"
            // Strict-mode reserved.
            | "implements"
            | "interface"
            | "let"
            | "package"
            | "private"
            | "protected"
            | "public"
            | "static"
            // Legal but shadow-hostile.
            | "undefined"
            | "arguments"
            | "eval"
    )
}

/// Whether `s` names a non-writable, non-configurable global value property
/// (ECMA-262 §19.1: `Infinity`, `NaN`; `undefined` is already in
/// [`is_reserved`]) — legal to REFERENCE (`Number.NaN`, a bare `NaN` read),
/// never legal to DECLARE under es2abc (the binding's initializer compiles as
/// a store to the read-only global → runtime TypeError; N74).
#[inline]
#[must_use]
pub fn is_nonwritable_global(s: &str) -> bool {
    matches!(s, "Infinity" | "NaN")
}

/// Whether `s` is already a valid, non-reserved JS identifier.
pub fn is_legal_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !is_ident_start(first) {
        return false;
    }
    chars.all(is_ident_part) && !is_reserved(s)
}

/// Whether `s` is a valid JS IdentifierName, reserved words INCLUDED.
/// Module-facing names (`export { x as NAME }`, `import { NAME as x }`,
/// `export { NAME } from …`) are IdentifierNames, not bindings — `as
/// default` is THE default-export spelling, so the reserved-word rule of
/// [`is_legal_ident`] must NOT apply (d-P9: `export { Box as default_ }`
/// mangled the module's public interface).
pub fn is_ident_name(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !is_ident_start(first) {
        return false;
    }
    chars.all(is_ident_part)
}

fn is_ident_start(c: char) -> bool {
    c == '_' || c == '$' || c.is_ascii_alphabetic() || (c as u32) > 0x7F && c.is_alphabetic()
}

fn is_ident_part(c: char) -> bool {
    is_ident_start(c) || c.is_ascii_digit() || (c as u32) > 0x7F && c.is_alphanumeric()
}

/// Strip an `es2abc` / `es2panda` internal scope prefix (`#*#foo`,
/// `#*1a*#curried`, `#~@0=#View`, `#~C>#m`, `#~C<#s`, `#*#`, `#*#^f`)
/// (`es2panda/util/helpers.h`: `FUNC_NAME_SEPARATOR` `#`, `FUNCTION_TAG` `*`,
/// `CLASS_SCOPE_TAG` `~`).
///
/// Returns:
/// - `Some("")` when `raw` is an `es2abc`-mangled anonymous function, method,
///   or class (`#*#`, `#*@0*#`, `#*#^f`, `#~@0=#`, `#~C>#^1`);
/// - `Some(suffix)` when `raw` is an `es2abc`-mangled named function, method,
///   or class (`#*#foo` → `"foo"`, `#~@0=#View` → `"View"`);
/// - `None` when `raw` does not carry an `es2abc` `#*...#` / `#~...#` prefix.
#[must_use]
pub fn unmangle_es2abc_name(raw: &str) -> Option<&str> {
    if !raw.starts_with('#') {
        return None;
    }
    let rest = &raw[1..];
    if !(rest.starts_with('*') || rest.starts_with('~')) {
        return None;
    }
    let rel_last = rest.rfind('#')?;
    let suffix = &rest[rel_last + 1..];
    if suffix.is_empty() || suffix.starts_with('^') {
        Some("")
    } else {
        Some(suffix)
    }
}

/// Sanitize `raw` into a valid, non-reserved identifier shape (rules 1, 2,
/// and 2b, WITHOUT collision handling), borrowing `raw` directly with zero
/// heap allocation whenever `raw` is already a non-empty, valid, non-reserved,
/// writable-global JS identifier.
#[must_use]
pub fn sanitize_cow(raw: &str) -> Cow<'_, str> {
    let mut chars = raw.chars();
    let Some(first) = chars.next() else {
        return Cow::Borrowed("_");
    };
    if is_ident_start(first) && chars.all(is_ident_part) {
        if !is_reserved(raw) && !is_nonwritable_global(raw) {
            return Cow::Borrowed(raw);
        }
        let mut out = String::with_capacity(raw.len() + 1);
        out.push_str(raw);
        out.push('_');
        return Cow::Owned(out);
    }

    let mut out = String::with_capacity(raw.len() + 1);
    for (i, c) in raw.chars().enumerate() {
        let ok = if i == 0 {
            is_ident_start(c)
        } else {
            is_ident_part(c)
        };
        out.push(if ok { c } else { '_' });
    }
    if out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        out.insert(0, '_');
    }
    if is_reserved(&out) || is_nonwritable_global(&out) {
        out.push('_');
    }
    Cow::Owned(out)
}

/// Sanitize `raw` into a valid, non-reserved identifier shape (rule 1+2,
/// WITHOUT collision handling): invalid characters become `_`, an empty
/// result becomes `"_"`, a reserved word or non-writable global
/// (`is_nonwritable_global`, rule 2b) gets a trailing `_`.
#[inline]
#[must_use]
pub fn sanitize(raw: &str) -> String {
    sanitize_cow(raw).into_owned()
}

/// A per-function legalizer: sanitizes AND disambiguates against every
/// name previously minted in the same scope.
#[derive(Default, Debug)]
pub struct Legalizer {
    used: HashSet<String>,
    next_suffix: HashMap<String, u32>,
    reserved_trie: Option<(Arc<IdentSetDag>, u32)>,
}

#[inline]
fn is_name_used(
    used: &HashSet<String>,
    reserved_trie: &Option<(Arc<IdentSetDag>, u32)>,
    name: &str,
) -> bool {
    used.contains(name)
        || reserved_trie
            .as_ref()
            .is_some_and(|(dag, trie)| dag.contains_str(*trie, name))
}

impl Legalizer {
    /// A fresh legalizer (empty scope).
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn is_used(&self, name: &str) -> bool {
        is_name_used(&self.used, &self.reserved_trie, name)
    }

    /// Mint a legal, collision-free identifier from `raw`. Deterministic:
    /// the same sequence of calls yields the same names.
    pub fn mint(&mut self, raw: &str) -> String {
        let base = sanitize_cow(raw);
        if !self.is_used(base.as_ref()) {
            let owned = base.into_owned();
            self.used.insert(owned.clone());
            return owned;
        }
        if let Some(next) = self.next_suffix.get_mut(base.as_ref()) {
            loop {
                let n = *next;
                *next = n.saturating_add(1);
                let candidate = format!("{base}${n}");
                if !is_name_used(&self.used, &self.reserved_trie, &candidate) {
                    self.used.insert(candidate.clone());
                    return candidate;
                }
            }
        }
        let mut next_n = 1u32;
        loop {
            let n = next_n;
            next_n = n.saturating_add(1);
            let candidate = format!("{base}${n}");
            if !self.is_used(&candidate) {
                self.next_suffix.insert(base.into_owned(), next_n);
                self.used.insert(candidate.clone());
                return candidate;
            }
        }
    }

    /// Mint a legal, collision-free identifier from `raw` that also avoids
    /// every candidate rejected by `avoid`.
    pub(crate) fn mint_avoiding_pred(
        &mut self,
        raw: &str,
        mut avoid: impl FnMut(&str) -> bool,
    ) -> String {
        let base = sanitize_cow(raw);
        if !avoid(base.as_ref()) && !self.is_used(base.as_ref()) {
            let owned = base.into_owned();
            self.used.insert(owned.clone());
            return owned;
        }
        if let Some(next) = self.next_suffix.get_mut(base.as_ref()) {
            loop {
                let n = *next;
                *next = n.saturating_add(1);
                let candidate = format!("{base}${n}");
                if !avoid(&candidate) && !is_name_used(&self.used, &self.reserved_trie, &candidate)
                {
                    self.used.insert(candidate.clone());
                    return candidate;
                }
            }
        }
        let mut next_n = 1u32;
        loop {
            let n = next_n;
            next_n = n.saturating_add(1);
            let candidate = format!("{base}${n}");
            if !avoid(&candidate) && !self.is_used(&candidate) {
                self.next_suffix.insert(base.into_owned(), next_n);
                self.used.insert(candidate.clone());
                return candidate;
            }
        }
    }

    /// Mint a legal, collision-free identifier from `raw` that also avoids
    /// every name in `avoid` (used for synthetic fallback names so they
    /// never shadow referenced bare globals or outer bindings).
    #[inline]
    pub(crate) fn mint_avoiding(&mut self, raw: &str, avoid: &HashSet<String>) -> String {
        self.mint_avoiding_pred(raw, |cand| avoid.contains(cand))
    }

    /// Reserve a name WITHOUT minting it (e.g. `this` must never be
    /// handed out as a temp name).
    pub fn reserve(&mut self, name: &str) {
        if !self.is_used(name) {
            self.used.insert(name.to_string());
        }
    }

    /// Reserve every identifier in `trie` without copying strings (`O(1)`).
    #[inline]
    pub(crate) fn reserve_ident_trie(&mut self, dag: Arc<IdentSetDag>, trie: u32) {
        if trie != 0 {
            self.reserved_trie = Some((dag, trie));
        }
    }

    /// True if `name` has already been minted or reserved in this scope.
    #[inline]
    #[must_use]
    pub(crate) fn is_taken(&self, name: &str) -> bool {
        self.is_used(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_shapes() {
        assert_eq!(sanitize("foo"), "foo");
        assert_eq!(sanitize("class"), "class_");
        assert_eq!(sanitize("hello world"), "hello_world");
        assert_eq!(sanitize("2fast"), "_fast");
        assert_eq!(sanitize(""), "_");
        assert_eq!(sanitize("a-b.c"), "a_b_c");
        assert_eq!(sanitize("let"), "let_");
        assert_eq!(sanitize("yield"), "yield_");
        // N74: non-writable globals are renamed for BINDINGS …
        assert_eq!(sanitize("NaN"), "NaN_");
        assert_eq!(sanitize("Infinity"), "Infinity_");
        assert_eq!(sanitize("undefined"), "undefined_");
        assert_eq!(sanitize("NaN_"), "NaN_"); // idempotent
        assert_eq!(sanitize("NaN1"), "NaN1"); // prefix, not the name
        assert_eq!(sanitize("$ok"), "$ok");
        assert_eq!(sanitize("_ok_2"), "_ok_2");
        for ok_raw in ["foo", "$ok", "_ok_2", "NaN_", "NaN1", "αβγ"] {
            let cow = sanitize_cow(ok_raw);
            assert!(
                matches!(cow, Cow::Borrowed(s) if std::ptr::eq(s, ok_raw)),
                "expected zero-alloc Cow::Borrowed for {ok_raw:?}"
            );
        }
        assert!(matches!(sanitize_cow(""), Cow::Borrowed("_")));
        for mutated in ["class", "NaN", "Infinity", "undefined", "2fast", "a-b.c"] {
            assert!(matches!(sanitize_cow(mutated), Cow::Owned(_)));
            assert_eq!(sanitize_cow(mutated).as_ref(), sanitize(mutated));
        }
    }

    #[test]
    fn nonwritable_globals_stay_legal_idents() {
        // … but property access (`Number.NaN`) is not a binding:
        // `is_legal_ident`/`is_reserved` are unchanged so member/key
        // rendering keeps the dot form.
        assert!(is_legal_ident("NaN"));
        assert!(is_legal_ident("Infinity"));
        assert!(!is_reserved("NaN"));
        assert!(is_nonwritable_global("NaN"));
        assert!(is_nonwritable_global("Infinity"));
        assert!(!is_nonwritable_global("undefined")); // already RESERVED
        assert!(!is_nonwritable_global("NaN_"));
    }

    #[test]
    fn collision_disambiguation_is_deterministic() {
        let mut l = Legalizer::new();
        assert_eq!(l.mint("x"), "x");
        assert_eq!(l.mint("x"), "x$1");
        assert_eq!(l.mint("x$1"), "x$1$1"); // the shape itself is taken
        assert_eq!(l.mint("x"), "x$2");
        assert_eq!(l.mint("class"), "class_");
        assert_eq!(l.mint("class"), "class_$1");
    }

    #[test]
    fn legality_check() {
        assert!(is_legal_ident("foo"));
        assert!(!is_legal_ident("class"));
        assert!(!is_legal_ident("2x"));
        assert!(!is_legal_ident(""));
        assert!(!is_legal_ident("arguments"));
    }
}
