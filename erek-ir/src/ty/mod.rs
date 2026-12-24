//! The dialect-aware SSA type lattice (`Ty`, `DynPrim`, `StaticTy`) and
//! canonical [`crate::Dialect::StaticArkTS`] type, subtyping, and fixed-array
//! storage index ([`StaticTypeIndex`], [`ArrayVariance`], [`ArrayDimInfo`]).
//!
//! Dialect-aware type semantics:
//! - Under [`crate::Dialect::DynamicEcma`], JS/TS values lift to [`Ty::Any`] /
//!   [`Ty::DynPrim`]; [`Ty::Static`] acts as an optional declaration/refinement
//!   annotation and never alters dynamic ECMAScript coercion rules.
//! - Under [`crate::Dialect::StaticArkTS`] (`static_core` / ArkTS 1.2),
//!   [`crate::Value::ty`] carries **binding execution semantics**:
//!   `Ty::Static(StaticTy)` denotes fixed-width primitives, class/interface
//!   references, and array types, while [`Ty::Any`] denotes `any` / `tagged`
//!   values.
//! - Array descriptors (`[I`, `[Lstd/core/String;`, `[[D`, …) map directly to
//!   [`crate::ClassData`] entries in [`crate::Module::classes`] via
//!   [`StaticTy::Reference(ClassId)`](StaticTy::Reference), keeping
//!   [`StaticTy`] `Copy` with zero recursive type wrappers and zero file-pool
//!   indices (`N46`). [`StaticTypeIndex`] pre-indexes class descriptors,
//!   resolves structured [`crate::module::StaticClassType`] shapes, and answers
//!   cycle-safe nominal, union, and `ArrayVariance`-aware fixed-array subtyping
//!   queries without recursion.
//! - Zero-recursion [`crate::Dialect::StaticArkTS`] descriptor grammar
//!   validation and classification ([`is_composite_static_descriptor_prefix`],
//!   [`collect_static_descriptor_component_spans`],
//!   [`classify_static_descriptor_bytes`],
//!   [`parse_static_callable_arity_bytes`], [`parse_stdlib_nominal_role_bytes`])
//!   live alongside [`StaticTypeIndex`] in `erek-ir` so `erek-abc-ir` and
//!   downstream IR/analysis crates share one single grammar and classification
//!   truth, and so hermetic L1 IR fixtures in `erek-opt`, `erek-analysis`,
//!   `erek-taint`, and `erek-decompile` can construct typed descriptor classes
//!   directly without taking any `.abc` container or bridge dependency.
//!
//! `Signature` (a declaration, see [`crate::module::Signature`]) is kept
//! separate from `Ty` (a value's type).

mod static_index;

pub use static_index::{
    ArrayDimInfo, ArrayVariance, MAX_STATIC_DESCRIPTOR_NESTING, StaticTypeIndex,
    classify_static_descriptor_bytes, collect_static_descriptor_component_spans,
    is_composite_static_descriptor_prefix, parse_static_callable_arity_bytes,
    parse_stdlib_nominal_role_bytes,
};
pub(crate) use static_index::{
    canonicalize_static_class_type_by_desc, classify_module_effective_static_types,
};

use std::collections::HashSet;
use std::fmt;
use std::hash::{Hash, Hasher};

use crate::id::ClassId;

/// An SSA value's type.
///
/// Under [`crate::Dialect::DynamicEcma`], [`Ty::Any`] and [`Ty::DynPrim`] form
/// the dynamic value lattice while [`Ty::Static`] carries optional type
/// annotations. Under [`crate::Dialect::StaticArkTS`], [`crate::Value::ty`]
/// carries **binding execution semantics**: `Ty::Static(StaticTy)` for typed
/// primitives, class/interface references, and arrays (via
/// [`StaticTy::Reference`]), and [`Ty::Any`] for `any` / `tagged` values.
///
/// [`Ty::union`] constructs canonical unions: nested unions are flattened
/// iteratively on a heap stack, [`Ty::Never`] is dropped, [`Ty::Any`] absorbs
/// the union, duplicates are removed deterministically, empty unions collapse
/// to [`Ty::Never`], and singleton unions unwrap (`[t] -> t`).
///
/// `Drop`, `Clone`, `PartialEq`, `Eq`, `Hash`, and `Debug` are implemented
/// iteratively over explicit heap workstacks so even raw unnormalized nested
/// unions never overflow the call stack.
#[derive(Default)]
pub enum Ty {
    /// The full dynamic JS tagged type, or `any` / `tagged` under
    /// [`crate::Dialect::StaticArkTS`] (top of the value-type lattice).
    #[default]
    Any,
    /// Uninhabited bottom type (empty union identity; never-returning control).
    Never,
    /// A single dynamic primitive class.
    DynPrim(DynPrim),
    /// A static type (optional annotation under [`crate::Dialect::DynamicEcma`];
    /// **binding execution semantics** under [`crate::Dialect::StaticArkTS`]).
    Static(StaticTy),
    /// A finite set of possibilities.
    Union(Box<[Ty]>),
    /// Not yet computed / no information.
    Unknown,
}

impl Ty {
    /// Construct a canonicalized union type iteratively on a heap workstack:
    /// flattens nested [`Ty::Union`]s, drops [`Ty::Never`], short-circuits to
    /// [`Ty::Any`], deduplicates deterministically in encounter order (`N20`),
    /// returns [`Ty::Never`] when empty, and unwraps singletons (`[t] -> t`).
    #[must_use]
    pub fn union(members: impl Into<Box<[Ty]>>) -> Self {
        let root: Box<[Ty]> = members.into();
        if root.is_empty() {
            return Ty::Never;
        }
        let mut flat: Vec<Ty> = Vec::new();
        let mut seen_large: Option<HashSet<Ty>> = None;
        let mut stack: Vec<(Box<[Ty]>, usize)> = vec![(root, 0)];

        while let Some((slice, idx)) = stack.last_mut() {
            if *idx >= slice.len() {
                stack.pop();
                continue;
            }
            let i = *idx;
            *idx += 1;
            if let Ty::Union(sub) = &mut slice[i] {
                let taken = std::mem::take(sub);
                if !taken.is_empty() {
                    stack.push((taken, 0));
                }
                continue;
            }
            let elem = std::mem::replace(&mut slice[i], Ty::Never);
            match elem {
                Ty::Never | Ty::Union(_) => {}
                Ty::Any => return Ty::Any,
                leaf => {
                    let is_new = if let Some(set) = &mut seen_large {
                        set.insert(leaf.clone())
                    } else if flat.len() < 32 {
                        !flat.contains(&leaf)
                    } else {
                        let mut set: HashSet<Ty> = flat.iter().cloned().collect();
                        let inserted = set.insert(leaf.clone());
                        seen_large = Some(set);
                        inserted
                    };
                    if is_new {
                        flat.push(leaf);
                    }
                }
            }
        }

        match flat.len() {
            0 => Ty::Never,
            1 => flat.pop().unwrap_or(Ty::Never),
            _ => Ty::Union(flat.into_boxed_slice()),
        }
    }

    /// Heap bytes owned by boxed [`Ty::Union`] member slices, computed
    /// iteratively without recursion using 32-bit-safe saturating `u64`
    /// arithmetic.
    #[inline]
    #[must_use]
    pub(crate) fn heap_bytes(&self) -> u64 {
        let Ty::Union(root) = self else {
            return 0;
        };
        let mut bytes = (root.len() as u64).saturating_mul(std::mem::size_of::<Ty>() as u64);
        if !root.iter().any(|t| matches!(t, Ty::Union(_))) {
            return bytes;
        }
        let mut stack: Vec<&[Ty]> = vec![root];
        while let Some(slice) = stack.pop() {
            for item in slice {
                if let Ty::Union(sub) = item {
                    bytes = bytes.saturating_add(
                        (sub.len() as u64).saturating_mul(std::mem::size_of::<Ty>() as u64),
                    );
                    if !sub.is_empty() {
                        stack.push(sub);
                    }
                }
            }
        }
        bytes
    }
}

impl Drop for Ty {
    fn drop(&mut self) {
        let Ty::Union(children) = self else {
            return;
        };
        if !children.iter().any(|t| matches!(t, Ty::Union(_))) {
            return;
        }
        let mut stack: Vec<Box<[Ty]>> = Vec::new();
        for elem in children.iter_mut() {
            if let Ty::Union(nested) = elem {
                let taken = std::mem::take(nested);
                if !taken.is_empty() {
                    stack.push(taken);
                }
            }
        }
        while let Some(mut slice) = stack.pop() {
            for elem in slice.iter_mut() {
                if let Ty::Union(nested) = elem {
                    let taken = std::mem::take(nested);
                    if !taken.is_empty() {
                        stack.push(taken);
                    }
                }
            }
        }
    }
}

impl Clone for Ty {
    fn clone(&self) -> Self {
        match self {
            Ty::Any => Ty::Any,
            Ty::Never => Ty::Never,
            Ty::DynPrim(p) => Ty::DynPrim(*p),
            Ty::Static(s) => Ty::Static(*s),
            Ty::Unknown => Ty::Unknown,
            Ty::Union(root) => {
                if !root.iter().any(|t| matches!(t, Ty::Union(_))) {
                    let mut flat = Vec::with_capacity(root.len());
                    for item in root.iter() {
                        flat.push(match item {
                            Ty::Any => Ty::Any,
                            Ty::Never => Ty::Never,
                            Ty::DynPrim(p) => Ty::DynPrim(*p),
                            Ty::Static(s) => Ty::Static(*s),
                            Ty::Unknown => Ty::Unknown,
                            Ty::Union(_) => unreachable!(),
                        });
                    }
                    return Ty::Union(flat.into_boxed_slice());
                }
                let mut frames: Vec<(&[Ty], usize, Vec<Ty>)> =
                    vec![(root, 0, Vec::with_capacity(root.len()))];
                loop {
                    let Some((src, idx, built)) = frames.last_mut() else {
                        return Ty::Any;
                    };
                    if *idx < src.len() {
                        let i = *idx;
                        *idx += 1;
                        match &src[i] {
                            Ty::Any => built.push(Ty::Any),
                            Ty::Never => built.push(Ty::Never),
                            Ty::DynPrim(p) => built.push(Ty::DynPrim(*p)),
                            Ty::Static(s) => built.push(Ty::Static(*s)),
                            Ty::Unknown => built.push(Ty::Unknown),
                            Ty::Union(sub) => {
                                frames.push((sub, 0, Vec::with_capacity(sub.len())));
                            }
                        }
                    } else {
                        let Some((_, _, done)) = frames.pop() else {
                            return Ty::Any;
                        };
                        let node = Ty::Union(done.into_boxed_slice());
                        if let Some((_, _, parent_built)) = frames.last_mut() {
                            parent_built.push(node);
                        } else {
                            return node;
                        }
                    }
                }
            }
        }
    }
}

impl PartialEq for Ty {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Ty::Any, Ty::Any) | (Ty::Never, Ty::Never) | (Ty::Unknown, Ty::Unknown) => true,
            (Ty::DynPrim(a), Ty::DynPrim(b)) => a == b,
            (Ty::Static(a), Ty::Static(b)) => a == b,
            (Ty::Union(xs), Ty::Union(ys)) => {
                if xs.len() != ys.len() {
                    return false;
                }
                let mut stack: Vec<(&[Ty], &[Ty], usize)> = vec![(xs, ys, 0)];
                while let Some((a, b, idx)) = stack.last_mut() {
                    if *idx == a.len() {
                        stack.pop();
                        continue;
                    }
                    let i = *idx;
                    *idx += 1;
                    match (&a[i], &b[i]) {
                        (Ty::Any, Ty::Any)
                        | (Ty::Never, Ty::Never)
                        | (Ty::Unknown, Ty::Unknown) => {}
                        (Ty::DynPrim(x), Ty::DynPrim(y)) if x == y => {}
                        (Ty::Static(x), Ty::Static(y)) if x == y => {}
                        (Ty::Union(sa), Ty::Union(sb)) if sa.len() == sb.len() => {
                            if !sa.is_empty() {
                                stack.push((sa, sb, 0));
                            }
                        }
                        _ => return false,
                    }
                }
                true
            }
            _ => false,
        }
    }
}

impl Eq for Ty {}

impl Hash for Ty {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Ty::Any => 0u8.hash(state),
            Ty::DynPrim(p) => {
                1u8.hash(state);
                p.hash(state);
            }
            Ty::Static(s) => {
                2u8.hash(state);
                s.hash(state);
            }
            Ty::Unknown => 4u8.hash(state),
            Ty::Never => 5u8.hash(state),
            Ty::Union(xs) => {
                3u8.hash(state);
                xs.len().hash(state);
                let mut stack: Vec<(&[Ty], usize)> = vec![(xs, 0)];
                while let Some((slice, idx)) = stack.last_mut() {
                    if *idx == slice.len() {
                        stack.pop();
                        continue;
                    }
                    let i = *idx;
                    *idx += 1;
                    match &slice[i] {
                        Ty::Any => 0u8.hash(state),
                        Ty::DynPrim(p) => {
                            1u8.hash(state);
                            p.hash(state);
                        }
                        Ty::Static(s) => {
                            2u8.hash(state);
                            s.hash(state);
                        }
                        Ty::Unknown => 4u8.hash(state),
                        Ty::Never => 5u8.hash(state),
                        Ty::Union(sub) => {
                            3u8.hash(state);
                            sub.len().hash(state);
                            if !sub.is_empty() {
                                stack.push((sub, 0));
                            }
                        }
                    }
                }
            }
        }
    }
}

impl fmt::Debug for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ty::Any => f.write_str("Any"),
            Ty::Never => f.write_str("Never"),
            Ty::DynPrim(p) => f.debug_tuple("DynPrim").field(p).finish(),
            Ty::Static(s) => f.debug_tuple("Static").field(s).finish(),
            Ty::Unknown => f.write_str("Unknown"),
            Ty::Union(xs) => {
                f.write_str("Union([")?;
                let mut stack: Vec<(&[Ty], usize)> = vec![(xs, 0)];
                while let Some((slice, idx)) = stack.last_mut() {
                    if *idx == slice.len() {
                        stack.pop();
                        f.write_str("])")?;
                        continue;
                    }
                    let i = *idx;
                    *idx += 1;
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    match &slice[i] {
                        Ty::Any => f.write_str("Any")?,
                        Ty::Never => f.write_str("Never")?,
                        Ty::DynPrim(p) => f.debug_tuple("DynPrim").field(p).finish()?,
                        Ty::Static(s) => f.debug_tuple("Static").field(s).finish()?,
                        Ty::Unknown => f.write_str("Unknown")?,
                        Ty::Union(sub) => {
                            f.write_str("Union([")?;
                            stack.push((sub, 0));
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

/// The dynamic primitive classes of JavaScript.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DynPrim {
    /// `undefined`.
    Undefined,
    /// `null`.
    Null,
    /// A boolean.
    Bool,
    /// A number (f64).
    Number,
    /// A string.
    String,
    /// A symbol.
    Symbol,
    /// A BigInt.
    BigInt,
    /// Any object (incl. arrays, functions).
    Object,
}

/// A fixed-width primitive, class/array reference, or `void` static type.
///
/// Under [`crate::Dialect::StaticArkTS`], `Ty::Static(StaticTy)` on
/// [`crate::Value::ty`] carries **binding execution semantics**; there is
/// deliberately no `Tagged` variant because `any` / `tagged` values are
/// represented as [`Ty::Any`].
///
/// Array descriptors (`[I`, `[Lstd/core/String;`, …) resolve to
/// [`crate::ClassData`] entries in [`crate::Module::classes`] via
/// [`StaticTy::Reference(ClassId)`](Self::Reference), keeping `StaticTy` `Copy`
/// with zero recursive types (`N46`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticTy {
    /// 1-bit unsigned (`boolean` / `u1`).
    U1,
    /// 8-bit signed.
    I8,
    /// 8-bit unsigned.
    U8,
    /// 16-bit signed.
    I16,
    /// 16-bit unsigned.
    U16,
    /// 32-bit signed.
    I32,
    /// 32-bit unsigned.
    U32,
    /// 64-bit signed.
    I64,
    /// 64-bit unsigned.
    U64,
    /// 32-bit float.
    F32,
    /// 64-bit float.
    F64,
    /// A reference to a class, interface, or array descriptor (`[I`,
    /// `[Lstd/core/String;`, …) in [`crate::Module::classes`] — never a file
    /// pool index (`N46`).
    Reference(ClassId),
    /// No value (`void` return signatures).
    Void,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_ty_union_flattens_dedups_and_handles_lattice_bounds() {
        assert_eq!(Ty::union([]), Ty::Never);
        assert_eq!(
            Ty::union([Ty::Never, Ty::Union(Box::new([Ty::Never]))]),
            Ty::Never
        );
        assert_eq!(
            Ty::union([Ty::Never, Ty::DynPrim(DynPrim::Bool), Ty::Never]),
            Ty::DynPrim(DynPrim::Bool)
        );
        assert_eq!(
            Ty::union([Ty::DynPrim(DynPrim::Bool), Ty::DynPrim(DynPrim::Bool)]),
            Ty::DynPrim(DynPrim::Bool)
        );

        let nested = Ty::Union(Box::new([
            Ty::Never,
            Ty::DynPrim(DynPrim::String),
            Ty::DynPrim(DynPrim::Number),
        ]));
        let u = Ty::union([
            Ty::DynPrim(DynPrim::Number),
            nested,
            Ty::DynPrim(DynPrim::Bool),
            Ty::DynPrim(DynPrim::String),
        ]);
        assert_eq!(
            u,
            Ty::Union(Box::new([
                Ty::DynPrim(DynPrim::Number),
                Ty::DynPrim(DynPrim::String),
                Ty::DynPrim(DynPrim::Bool),
            ]))
        );

        // Short-circuit to `Ty::Any` even inside nested unions.
        assert_eq!(
            Ty::union([
                Ty::DynPrim(DynPrim::Number),
                Ty::Union(Box::new([Ty::Never, Ty::Any])),
                Ty::DynPrim(DynPrim::String),
            ]),
            Ty::Any
        );

        // Large >32-member union preserves encounter order while deduplicating.
        let mut refs: Vec<Ty> = (0..64)
            .map(|i| Ty::Static(StaticTy::Reference(ClassId::new(i))))
            .collect();
        refs.extend((0..64).map(|i| Ty::Static(StaticTy::Reference(ClassId::new(i)))));
        let big = Ty::union(refs);
        let Ty::Union(ref items) = big else {
            panic!("expected 64-element union");
        };
        assert_eq!(items.len(), 64);
        for (idx, item) in items.iter().enumerate() {
            assert_eq!(
                *item,
                Ty::Static(StaticTy::Reference(ClassId::new(idx as u32)))
            );
        }
    }
}
