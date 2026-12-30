//! Canonical static type-descriptor, nominal/structural subtyping, and
//! rest-array packing index for [`crate::Dialect::StaticArkTS`] (`#146`).

use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::rc::Rc;

use crate::collections::{DetHashMap, DetHashSet, HybridBitSet, det_hash_map_with_capacity};
use crate::id::{ClassId, Sym};
use crate::module::{
    ClassData, Modifiers, Module, StaticClassType, StaticFnThrowKind, StaticNominalRole,
};
use crate::op::{StaticElemTy, StaticScalarTy};
use crate::scc::tarjan_scc;
use crate::symbol::SymbolTable;
use crate::ty::{DynPrim, StaticTy, Ty};

/// Maximum structural bracket / brace nesting depth accepted when classifying
/// raw static type descriptors (`#146`).
pub const MAX_STATIC_DESCRIPTOR_NESTING: usize = 256;

/// Threshold of condensed nominal SCCs up to which [`StaticTypeIndex`]
/// precomputes flat `[u64]` ancestor bitsets (`<= 2048` SCCs -> `<= 32` words
/// per SCC, `<= 512 KiB` total, `O(1)` bit lookup).
const BITSET_SCC_LIMIT: usize = 2048;

const UNMAPPED_SCC: u32 = u32::MAX;

/// Minimum direct union member count at which [`RightUnionLookup`] materializes
/// an `O(1)` `DetHashSet<ClassId>` of direct canonical reference arms.
const DIRECT_UNION_HASH_THRESHOLD: usize = 8;

/// Maximum per-query `(MemoNode, MemoNode, var_tag)` entries cached for pure
/// non-union/non-array leaf pairs; shared union and fixed-array nodes are
/// always memoized (`O(|module.classes| + #inline_unions)`) so deep acyclic
/// diamond union DAGs evaluate in linear `O(V)` steps (`active` cycle tracking
/// always stays exact).
const MAX_QUERY_MEMO_ENTRIES: usize = 16_384;

const RUL_HAS_ANY: u8 = 1 << 0;
const RUL_HAS_VOID: u8 = 1 << 1;
const RUL_HAS_OBJECT_ROOT: u8 = 1 << 2;
const RUL_HAS_SUB_UNION: u8 = 1 << 3;
const RUL_HAS_FIXED_ARRAY: u8 = 1 << 4;
const RUL_HAS_NOMINAL_WITH_SUBTYPES: u8 = 1 << 5;
const RUL_HAS_LARGE_TRANSITIVE_ARMS: u8 = 1 << 6;

/// Variance policy for fixed-array element comparison (`#146`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArrayVariance {
    /// Exact runtime array storage identity — required for mutable
    /// [`crate::Op::StoreElem`] and rest-array bridge forwarding where
    /// `String[]` vs. `Object[]` is observable at runtime even when empty.
    Invariant,
    /// Covariant reference-element assignability (`Dog[] <: Animal[]`) while
    /// keeping primitive fixed arrays (`[I` vs. `[U`, `[B` vs. `[H`,
    /// `[S` vs. `[C`, `[J` vs. `[Q`) strictly invariant.
    Covariant,
}

/// Multi-dimensional fixed-array rank and terminal non-array leaf element type
/// returned by [`StaticTypeIndex::fixed_array_dims`] (`#146`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrayDimInfo {
    /// Number of outer [`StaticClassType::FixedArray`] dimensions (`>= 1`).
    pub dimensions: u32,
    /// Terminal element type after peeling all `dimensions` fixed-array layers.
    pub leaf_elem: Ty,
}

#[derive(Clone, Debug)]
enum NominalReachability {
    /// Dense flat `[u64]` ancestor matrix for `num_sccs <= 2048`.
    BitMatrix {
        words_per_scc: usize,
        bits: Box<[u64]>,
    },
    /// Linear-memory (`O(V + E)`) primary spanning-forest Euler intervals and
    /// topological `[min_anc, max_proper_anc]` pruning for `num_sccs > 2048`
    /// (paired with `StaticTypeIndex::{dag_offsets, dag_targets}`).
    LargeDag {
        tree_tin: Box<[u32]>,
        tree_tout: Box<[u32]>,
        min_anc: Box<[u32]>,
        max_proper_anc: Box<[u32]>,
    },
}

impl NominalReachability {
    fn approx_heap_bytes(&self) -> u64 {
        match self {
            Self::BitMatrix { bits, .. } => {
                (bits.len() as u64).saturating_mul(std::mem::size_of::<u64>() as u64)
            }
            Self::LargeDag {
                tree_tin,
                tree_tout,
                min_anc,
                max_proper_anc,
            } => {
                let u32_count = (tree_tin.len() as u64)
                    .saturating_add(tree_tout.len() as u64)
                    .saturating_add(min_anc.len() as u64)
                    .saturating_add(max_proper_anc.len() as u64);
                u32_count.saturating_mul(std::mem::size_of::<u32>() as u64)
            }
        }
    }

    /// Check whether `scc_sub` reaches `scc_sup` (`scc_sub > scc_sup` already checked).
    fn reaches_strict(
        &self,
        scc_sub: usize,
        scc_sup: usize,
        dag_offsets: &[u32],
        dag_targets: &[u32],
    ) -> bool {
        match self {
            Self::BitMatrix {
                words_per_scc,
                bits,
            } => {
                let row = scc_sub * (*words_per_scc);
                let word = bits.get(row + (scc_sup >> 6)).copied().unwrap_or(0);
                (word & (1u64 << (scc_sup & 63))) != 0
            }
            Self::LargeDag {
                tree_tin,
                tree_tout,
                min_anc,
                max_proper_anc,
            } => {
                let sup_u32 = scc_sup as u32;
                if sup_u32 < min_anc[scc_sub] || sup_u32 > max_proper_anc[scc_sub] {
                    return false;
                }
                let sup_tin = tree_tin[scc_sup];
                let sup_tout = tree_tout[scc_sup];
                let sub_tin = tree_tin[scc_sub];
                if sup_tin <= sub_tin && sub_tin <= sup_tout {
                    return true;
                }

                let start = dag_offsets[scc_sub] as usize;
                let end = dag_offsets[scc_sub + 1] as usize;
                if start == end {
                    return false;
                }

                // Seed from all direct parents `start..end` (including the primary
                // superclass at `start`, because an ancestor along the primary
                // superclass spine may itself implement secondary interfaces).
                let mut stack: Vec<u32> = Vec::new();
                let mut visited: DetHashSet<u32> = DetHashSet::default();
                for &p in &dag_targets[start..end] {
                    if p == sup_u32 {
                        return true;
                    }
                    let p_idx = p as usize;
                    if p > sup_u32 && sup_u32 >= min_anc[p_idx] && sup_u32 <= max_proper_anc[p_idx]
                    {
                        let p_tin = tree_tin[p_idx];
                        if sup_tin <= p_tin && p_tin <= sup_tout {
                            return true;
                        }
                        if visited.insert(p) {
                            stack.push(p);
                        }
                    }
                }

                while let Some(cur_u32) = stack.pop() {
                    let cur = cur_u32 as usize;
                    let cs = dag_offsets[cur] as usize;
                    let ce = dag_offsets[cur + 1] as usize;
                    for &next in &dag_targets[cs..ce] {
                        if next == sup_u32 {
                            return true;
                        }
                        let next_idx = next as usize;
                        if next > sup_u32
                            && sup_u32 >= min_anc[next_idx]
                            && sup_u32 <= max_proper_anc[next_idx]
                        {
                            let n_tin = tree_tin[next_idx];
                            if sup_tin <= n_tin && n_tin <= sup_tout {
                                return true;
                            }
                            if visited.insert(next) {
                                stack.push(next);
                            }
                        }
                    }
                }

                false
            }
        }
    }
}

/// Pre-indexed `O(1)` right-hand union summary (`O(C + E)` space across all
/// unions in a module), eliminating `O(N * M)` Cartesian scans on union-vs-union
/// subtyping queries.
#[derive(Clone, Debug, Default)]
struct RightUnionLookup {
    /// Transitive bitmask of scalar [`StaticTy`] arms (`scalar_slot(s)` in `0..11`).
    scalar_mask: u16,
    /// Transitive bitmask of [`DynPrim`] arms (`0..8`).
    dyn_prim_mask: u8,
    /// Transitive `RUL_*` summary flags.
    flags: u8,
    /// Direct canonical non-union `Reference(ClassId)` arms when `members.len() >= 8`.
    direct_classes: Option<DetHashSet<ClassId>>,
}

impl RightUnionLookup {
    fn approx_heap_bytes(&self) -> u64 {
        self.direct_classes.as_ref().map_or(0, |set| {
            (set.capacity() as u64).saturating_mul(std::mem::size_of::<ClassId>() as u64)
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct PeeledFixedArray {
    dims: NonZeroU32,
    leaf_array_cid: ClassId,
}

/// Pre-indexed [`crate::Dialect::StaticArkTS`] class-shape, nominal/structural
/// subtyping, and rest-array storage compatibility engine (`#146`).
///
/// Built once per [`Module`] in linear `O(C + E)` time and memory with zero
/// recursion:
/// - Pre-indexes `descriptor Sym -> canonical ClassId` (`N20` encounter order).
/// - Uses [`ClassData::static_type`](crate::ClassData::static_type) directly
///   when populated, and iteratively classifies fixed-array (`[I`, `[U`,
///   `[L...;`, …), union (`{U...}`), primitive-reflection, and standard
///   `std/core` / `escompat` descriptors via [`classify_static_descriptor_bytes`]
///   when `static_type` is the default `Nominal(Regular)`.
/// - Canonicalizes nested `FixedArray` and `PrimitiveReflect` representatives
///   bottom-up in height-bucketed `ClassId` order (`N20`) without merging
///   malformed `Ty::Unknown` / `Void` shapes, storing structural payloads,
///   peeled fixed-array handles, and right-union lookup summaries once per
///   canonical representative (`canon_class[cid.index()]`).
/// - Condenses nominal inheritance (`super_class` + `interfaces`) via
///   [`tarjan_scc`] into a cycle-safe DAG (`O(1)` bitset lookup up to `2,048`
///   nominal SCCs; linear-memory spanning-tree interval + pruned DAG search
///   beyond `2,048` SCCs).
#[derive(Clone, Debug)]
pub struct StaticTypeIndex {
    effective_types: Box<[StaticClassType]>,
    canon_class: Box<[ClassId]>,
    invalid_type_payload: Box<[bool]>,
    fixed_array_peeled: Box<[Option<PeeledFixedArray>]>,
    right_union_lookups: Box<[Option<RightUnionLookup>]>,
    desc_to_class: DetHashMap<Sym, ClassId>,
    object_root: Option<ClassId>,
    boxed_by_scalar: [Option<ClassId>; 11],
    class_to_scc: Box<[u32]>,
    nominal_reach: NominalReachability,
    dag_offsets: Box<[u32]>,
    dag_targets: Box<[u32]>,
    rev_scc_offsets: Box<[u32]>,
    rev_scc_targets: Box<[u32]>,
}

#[inline]
const fn scalar_slot(scalar: StaticScalarTy) -> usize {
    match scalar {
        StaticScalarTy::U1 => 0,
        StaticScalarTy::I8 => 1,
        StaticScalarTy::U8 => 2,
        StaticScalarTy::I16 => 3,
        StaticScalarTy::U16 => 4,
        StaticScalarTy::I32 => 5,
        StaticScalarTy::U32 => 6,
        StaticScalarTy::I64 => 7,
        StaticScalarTy::U64 => 8,
        StaticScalarTy::F32 => 9,
        StaticScalarTy::F64 => 10,
    }
}

#[inline]
const fn dyn_prim_slot(dp: DynPrim) -> usize {
    match dp {
        DynPrim::Undefined => 0,
        DynPrim::Null => 1,
        DynPrim::Bool => 2,
        DynPrim::Number => 3,
        DynPrim::String => 4,
        DynPrim::Symbol => 5,
        DynPrim::BigInt => 6,
        DynPrim::Object => 7,
    }
}

/// Canonical `0.1.0.7` `std.core.*` boxed wrapper descriptor for each scalar
/// primitive type (used to give `Lstd/core/Char;` deterministic priority over
/// synthetic `Lstd/core/UShort;` regardless of class registration order).
#[inline]
const fn canonical_boxed_descriptor(scalar: StaticScalarTy) -> &'static [u8] {
    match scalar {
        StaticScalarTy::U1 => b"Lstd/core/Boolean;",
        StaticScalarTy::I8 => b"Lstd/core/Byte;",
        StaticScalarTy::U8 => b"Lstd/core/UByte;",
        StaticScalarTy::I16 => b"Lstd/core/Short;",
        StaticScalarTy::U16 => b"Lstd/core/Char;",
        StaticScalarTy::I32 => b"Lstd/core/Int;",
        StaticScalarTy::U32 => b"Lstd/core/UInt;",
        StaticScalarTy::I64 => b"Lstd/core/Long;",
        StaticScalarTy::U64 => b"Lstd/core/ULong;",
        StaticScalarTy::F32 => b"Lstd/core/Float;",
        StaticScalarTy::F64 => b"Lstd/core/Double;",
    }
}

#[inline]
fn sym_exact_bytes(sym_table: &SymbolTable, sym: Sym) -> Option<&[u8]> {
    sym_table
        .as_str(sym)
        .map(str::as_bytes)
        .or_else(|| sym_table.raw_mutf8(sym))
}

#[inline]
fn decode_lossless_mutf8_to_utf8(raw: &[u8]) -> Option<String> {
    if std::str::from_utf8(raw).is_ok() {
        return None;
    }
    match crate::symbol::mutf8_decode_utf8(raw)? {
        std::borrow::Cow::Owned(s) => Some(s),
        std::borrow::Cow::Borrowed(_) => None,
    }
}

#[inline]
const fn single_char_non_void_ty(b: u8) -> Option<Ty> {
    match b {
        b'Z' => Some(Ty::Static(StaticTy::U1)),
        b'B' => Some(Ty::Static(StaticTy::I8)),
        b'H' => Some(Ty::Static(StaticTy::U8)),
        b'S' => Some(Ty::Static(StaticTy::I16)),
        b'C' => Some(Ty::Static(StaticTy::U16)),
        b'I' => Some(Ty::Static(StaticTy::I32)),
        b'U' => Some(Ty::Static(StaticTy::U32)),
        b'J' => Some(Ty::Static(StaticTy::I64)),
        b'Q' => Some(Ty::Static(StaticTy::U64)),
        b'F' => Some(Ty::Static(StaticTy::F32)),
        b'D' => Some(Ty::Static(StaticTy::F64)),
        b'A' => Some(Ty::Any),
        _ => None,
    }
}

#[inline]
fn parse_primitive_reflect_descriptor(bytes: &[u8]) -> Option<Ty> {
    match bytes {
        b"Z" | b"u1" => Some(Ty::Static(StaticTy::U1)),
        b"B" | b"i8" => Some(Ty::Static(StaticTy::I8)),
        b"H" | b"u8" => Some(Ty::Static(StaticTy::U8)),
        b"S" | b"i16" => Some(Ty::Static(StaticTy::I16)),
        b"C" | b"u16" => Some(Ty::Static(StaticTy::U16)),
        b"I" | b"i32" => Some(Ty::Static(StaticTy::I32)),
        b"U" | b"u32" => Some(Ty::Static(StaticTy::U32)),
        b"J" | b"i64" => Some(Ty::Static(StaticTy::I64)),
        b"Q" | b"u64" => Some(Ty::Static(StaticTy::U64)),
        b"F" | b"f32" => Some(Ty::Static(StaticTy::F32)),
        b"D" | b"f64" => Some(Ty::Static(StaticTy::F64)),
        b"V" | b"void" => Some(Ty::Static(StaticTy::Void)),
        b"A" | b"any" => Some(Ty::Any),
        _ => None,
    }
}

/// Parse a non-leading-zero decimal callable or lambda arity suffix in
/// `0..=16` (`b"0"`..=`b"16"`) from `bytes` (`#146`).
#[must_use]
#[inline]
pub const fn parse_static_callable_arity_bytes(bytes: &[u8]) -> Option<u8> {
    match bytes {
        [b'0'] => Some(0),
        [d @ b'1'..=b'9'] => Some(*d - b'0'),
        [b'1', d @ b'0'..=b'6'] => Some(10 + (*d - b'0')),
        _ => None,
    }
}

/// Classify a standard-library nominal descriptor (`Lstd/core/...;` /
/// `Lescompat/...;`) into its [`StaticNominalRole`] (`#146`).
///
/// Returns [`StaticNominalRole::Regular`] for non-stdlib or user descriptors.
#[must_use]
pub fn parse_stdlib_nominal_role_bytes(bytes: &[u8]) -> StaticNominalRole {
    match bytes {
        b"Lstd/core/Object;" => return StaticNominalRole::ObjectRoot,
        b"Lstd/core/Null;" => return StaticNominalRole::NullType,
        b"Lstd/core/Boolean;" => return StaticNominalRole::BoxedPrimitive(StaticTy::U1),
        b"Lstd/core/Byte;" => return StaticNominalRole::BoxedPrimitive(StaticTy::I8),
        b"Lstd/core/UByte;" => return StaticNominalRole::BoxedPrimitive(StaticTy::U8),
        b"Lstd/core/Short;" => return StaticNominalRole::BoxedPrimitive(StaticTy::I16),
        b"Lstd/core/Char;" | b"Lstd/core/UShort;" => {
            return StaticNominalRole::BoxedPrimitive(StaticTy::U16);
        }
        b"Lstd/core/Int;" => return StaticNominalRole::BoxedPrimitive(StaticTy::I32),
        b"Lstd/core/UInt;" => return StaticNominalRole::BoxedPrimitive(StaticTy::U32),
        b"Lstd/core/Long;" => return StaticNominalRole::BoxedPrimitive(StaticTy::I64),
        b"Lstd/core/ULong;" => return StaticNominalRole::BoxedPrimitive(StaticTy::U64),
        b"Lstd/core/Float;" => return StaticNominalRole::BoxedPrimitive(StaticTy::F32),
        b"Lstd/core/Double;" => return StaticNominalRole::BoxedPrimitive(StaticTy::F64),
        b"Lstd/core/String;" => return StaticNominalRole::StringType,
        b"Lstd/core/BigInt;" | b"Lescompat/BigInt;" => return StaticNominalRole::BigIntType,
        b"Lstd/core/Promise;" => return StaticNominalRole::Promise,
        b"Lstd/core/Array;" | b"Lescompat/Array;" => {
            return StaticNominalRole::ResizableArray { readonly: false };
        }
        b"Lstd/core/ReadonlyArray;" | b"Lescompat/ReadonlyArray;" => {
            return StaticNominalRole::ResizableArray { readonly: true };
        }
        b"Lstd/core/BaseEnum;" => return StaticNominalRole::BaseEnum,
        b"Lstd/core/LambdaObject;" | b"Lstd/core/LambdaValue;" => {
            return StaticNominalRole::LambdaBase {
                fixed_arity: None,
                has_rest: false,
            };
        }
        b"Lstd/core/LambdaN;" => {
            return StaticNominalRole::LambdaBase {
                fixed_arity: None,
                has_rest: true,
            };
        }
        b"Lstd/core/Function;" => {
            return StaticNominalRole::FunctionalInterface {
                fixed_arity: None,
                has_rest: false,
                throwing: StaticFnThrowKind::NonThrowing,
            };
        }
        b"Lstd/core/FunctionN;" => {
            return StaticNominalRole::FunctionalInterface {
                fixed_arity: None,
                has_rest: true,
                throwing: StaticFnThrowKind::NonThrowing,
            };
        }
        b"Lstd/core/ThrowingFunctionN;" => {
            return StaticNominalRole::FunctionalInterface {
                fixed_arity: None,
                has_rest: true,
                throwing: StaticFnThrowKind::Throwing,
            };
        }
        b"Lstd/core/RethrowingFunctionN;" => {
            return StaticNominalRole::FunctionalInterface {
                fixed_arity: None,
                has_rest: true,
                throwing: StaticFnThrowKind::Rethrowing,
            };
        }
        _ => {}
    }

    if let Some(inner) = bytes
        .strip_prefix(b"Lstd/core/")
        .and_then(|s| s.strip_suffix(b";"))
    {
        if let Some(rest) = inner.strip_prefix(b"LambdaR")
            && let Some(n) = parse_static_callable_arity_bytes(rest)
        {
            return StaticNominalRole::LambdaBase {
                fixed_arity: Some(n),
                has_rest: true,
            };
        }
        if let Some(rest) = inner.strip_prefix(b"Lambda")
            && let Some(n) = parse_static_callable_arity_bytes(rest)
        {
            return StaticNominalRole::LambdaBase {
                fixed_arity: Some(n),
                has_rest: false,
            };
        }
        for (prefix, has_rest, throwing) in [
            (
                &b"RethrowingFunctionR"[..],
                true,
                StaticFnThrowKind::Rethrowing,
            ),
            (
                &b"RethrowingFunction"[..],
                false,
                StaticFnThrowKind::Rethrowing,
            ),
            (&b"ThrowingFunctionR"[..], true, StaticFnThrowKind::Throwing),
            (&b"ThrowingFunction"[..], false, StaticFnThrowKind::Throwing),
            (&b"FunctionR"[..], true, StaticFnThrowKind::NonThrowing),
            (&b"Function"[..], false, StaticFnThrowKind::NonThrowing),
        ] {
            if let Some(rest) = inner.strip_prefix(prefix)
                && let Some(n) = parse_static_callable_arity_bytes(rest)
            {
                return StaticNominalRole::FunctionalInterface {
                    fixed_arity: Some(n),
                    has_rest,
                    throwing,
                };
            }
        }
    }

    StaticNominalRole::Regular
}

/// Return `true` iff `bytes` begins with a composite
/// [`crate::Dialect::StaticArkTS`] fixed-array (`[...`) or union (`{U...}` /
/// `L{U...};`) descriptor prefix (`#146`).
#[must_use]
#[inline]
pub const fn is_composite_static_descriptor_prefix(bytes: &[u8]) -> bool {
    matches!(
        bytes,
        [b'[', ..] | [b'{', b'U', ..] | [b'L', b'{', b'U', ..]
    )
}

#[inline]
fn is_valid_nominal_descriptor_token(slice: &[u8]) -> bool {
    slice.len() >= 3
        && slice[0] == b'L'
        && slice[slice.len() - 1] == b';'
        && !slice[1..slice.len() - 1]
            .iter()
            .any(|&b| b == b';' || b == b'{' || b == b'}' || b == b'[' || b.is_ascii_whitespace())
}

/// Match `{` -> `}` pairs in `bytes`, enforcing balanced braces and maximum
/// brace depth `<= max_brace_depth`.
fn precompute_bounded_brace_pairs(bytes: &[u8], max_brace_depth: usize) -> Option<Vec<usize>> {
    let mut matching_close = vec![0usize; bytes.len()];
    let mut brace_stack: Vec<usize> = Vec::new();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'{' {
            if brace_stack.len() >= max_brace_depth {
                return None;
            }
            brace_stack.push(i);
        } else if b == b'}' {
            let open = brace_stack.pop()?;
            matching_close[open] = i;
        }
    }
    brace_stack.is_empty().then_some(matching_close)
}

enum RootUnionArmToken {
    Prim(Ty),
    ClassSpan(usize, usize),
}

struct ValidatedCompositeDescriptor {
    component_spans: Vec<(usize, usize)>,
    root_union_arms: Vec<RootUnionArmToken>,
}

enum DescriptorScanTask {
    Descriptor {
        start: usize,
        end: usize,
        outer_depth: usize,
        register_self: bool,
    },
    UnionCursor {
        pos: usize,
        close_pos: usize,
        active_depth: usize,
        saw_member: bool,
        trailing_comma: bool,
        in_root_union: bool,
    },
}

/// Single unified zero-recursion stack-machine grammar validator and component
/// span collector for composite static descriptors (`[...`, `{U...}`,
/// `L{U...};`) with strict cumulative `[` + `{U`/`L{U` depth
/// `<= MAX_STATIC_DESCRIPTOR_NESTING` (`256`).
///
/// `static_core` `0.1.0.7` encodes union descriptors by direct member
/// concatenation (`{U<m1><m2>...}`); `,` is also accepted as an optional single
/// separator in programmatic descriptors, while ASCII whitespace inside
/// `{U...}` is strictly rejected:
/// - Rejects `[V` anywhere (root or nested inside arrays/unions);
/// - Rejects empty unions (`{U}`, `{U,}`, `L{U};`, `{UI{U,}}`) anywhere;
/// - Rejects ASCII whitespace, leading/trailing/consecutive `,` separators, and
///   any invalid tokens or stray characters inside unions or trailing after a
///   descriptor;
/// - Validates array members inside unions (`[...`, including nested `[{U...}`)
///   against the exact same cumulative depth bound and inner element grammar.
fn validate_composite_static_descriptor(
    bytes: &[u8],
    collect_spans: bool,
    collect_root_union_arms: bool,
) -> Option<ValidatedCompositeDescriptor> {
    let len = bytes.len();
    if !is_composite_static_descriptor_prefix(bytes) {
        return None;
    }
    let matching_close = precompute_bounded_brace_pairs(bytes, MAX_STATIC_DESCRIPTOR_NESTING)?;

    let mut component_spans: Vec<(usize, usize)> = Vec::new();
    let mut seen_span_slices: Option<HashSet<&[u8]>> = None;
    let mut record_component_span = |s: usize, e: usize| {
        if !collect_spans {
            return;
        }
        let slice = &bytes[s..e];
        let is_new = if let Some(set) = &mut seen_span_slices {
            set.insert(slice)
        } else if component_spans.len() < 16 {
            !component_spans
                .iter()
                .any(|&(ps, pe)| &bytes[ps..pe] == slice)
        } else {
            let mut set: HashSet<&[u8]> = component_spans
                .iter()
                .map(|&(ps, pe)| &bytes[ps..pe])
                .collect();
            let inserted = set.insert(slice);
            seen_span_slices = Some(set);
            inserted
        };
        if is_new {
            component_spans.push((s, e));
        }
    };

    let mut root_union_arms: Vec<RootUnionArmToken> = Vec::new();
    let root_is_union = bytes.starts_with(b"{U") || bytes.starts_with(b"L{U");
    let mut stack: Vec<DescriptorScanTask> = vec![DescriptorScanTask::Descriptor {
        start: 0,
        end: len,
        outer_depth: 0,
        register_self: false,
    }];

    while let Some(task) = stack.pop() {
        match task {
            DescriptorScanTask::Descriptor {
                start,
                end,
                outer_depth,
                register_self,
            } => {
                if start >= end {
                    return None;
                }
                let slice = &bytes[start..end];
                if bytes[start] == b'[' {
                    let new_depth = outer_depth.saturating_add(1);
                    if new_depth > MAX_STATIC_DESCRIPTOR_NESTING {
                        return None;
                    }
                    let comp_start = start + 1;
                    if comp_start >= end {
                        return None;
                    }
                    if register_self {
                        record_component_span(start, end);
                    }
                    if comp_start + 1 == end {
                        single_char_non_void_ty(bytes[comp_start])?;
                    } else {
                        stack.push(DescriptorScanTask::Descriptor {
                            start: comp_start,
                            end,
                            outer_depth: new_depth,
                            register_self: true,
                        });
                    }
                    continue;
                }

                if slice.starts_with(b"{U") || slice.starts_with(b"L{U") {
                    let new_depth = outer_depth.saturating_add(1);
                    if new_depth > MAX_STATIC_DESCRIPTOR_NESTING {
                        return None;
                    }
                    let (body_start, close_pos) = if slice.starts_with(b"{U") {
                        if end < start + 4 || matching_close[start] != end - 1 {
                            return None;
                        }
                        (start + 2, end - 1)
                    } else {
                        if end < start + 6
                            || bytes[end - 1] != b';'
                            || matching_close[start + 1] != end - 2
                        {
                            return None;
                        }
                        (start + 3, end - 2)
                    };
                    if register_self {
                        record_component_span(start, end);
                    }
                    stack.push(DescriptorScanTask::UnionCursor {
                        pos: body_start,
                        close_pos,
                        active_depth: new_depth,
                        saw_member: false,
                        trailing_comma: false,
                        in_root_union: !register_self && root_is_union,
                    });
                    continue;
                }

                if is_valid_nominal_descriptor_token(slice) {
                    if register_self {
                        record_component_span(start, end);
                    }
                    continue;
                }

                return None;
            }
            DescriptorScanTask::UnionCursor {
                mut pos,
                close_pos,
                active_depth,
                saw_member,
                mut trailing_comma,
                in_root_union,
            } => {
                if pos < close_pos && bytes[pos] == b',' {
                    if !saw_member || trailing_comma {
                        return None;
                    }
                    trailing_comma = true;
                    pos += 1;
                    if pos >= close_pos || bytes[pos] == b',' {
                        return None;
                    }
                }
                if pos >= close_pos {
                    if !saw_member || trailing_comma {
                        return None;
                    }
                    continue;
                }
                if bytes[pos].is_ascii_whitespace() {
                    return None;
                }
                let p = pos;

                // Inline nested `{U...}`: flatten directly without registering an intermediate stub.
                if p + 2 <= close_pos && &bytes[p..p + 2] == b"{U" {
                    let inner_close = matching_close[p];
                    if inner_close >= close_pos || inner_close < p + 3 {
                        return None;
                    }
                    let next_depth = active_depth.saturating_add(1);
                    if next_depth > MAX_STATIC_DESCRIPTOR_NESTING {
                        return None;
                    }
                    stack.push(DescriptorScanTask::UnionCursor {
                        pos: inner_close + 1,
                        close_pos,
                        active_depth,
                        saw_member: true,
                        trailing_comma: false,
                        in_root_union,
                    });
                    stack.push(DescriptorScanTask::UnionCursor {
                        pos: p + 2,
                        close_pos: inner_close,
                        active_depth: next_depth,
                        saw_member: false,
                        trailing_comma: false,
                        in_root_union,
                    });
                    continue;
                }

                // Inline nested `L{U...};`: flatten directly without registering an intermediate stub.
                if p + 3 <= close_pos && &bytes[p..p + 3] == b"L{U" {
                    let inner_close = matching_close[p + 1];
                    if inner_close + 1 >= close_pos
                        || bytes[inner_close + 1] != b';'
                        || inner_close < p + 4
                    {
                        return None;
                    }
                    let next_depth = active_depth.saturating_add(1);
                    if next_depth > MAX_STATIC_DESCRIPTOR_NESTING {
                        return None;
                    }
                    stack.push(DescriptorScanTask::UnionCursor {
                        pos: inner_close + 2,
                        close_pos,
                        active_depth,
                        saw_member: true,
                        trailing_comma: false,
                        in_root_union,
                    });
                    stack.push(DescriptorScanTask::UnionCursor {
                        pos: p + 3,
                        close_pos: inner_close,
                        active_depth: next_depth,
                        saw_member: false,
                        trailing_comma: false,
                        in_root_union,
                    });
                    continue;
                }

                // Fixed-array member `[...` (validated recursively-free on `stack` with exact depth!).
                if bytes[p] == b'[' {
                    let mut q = p + 1;
                    while q < close_pos && bytes[q] == b'[' {
                        q += 1;
                    }
                    if q >= close_pos {
                        return None;
                    }
                    let tok_end = if q + 2 <= close_pos && &bytes[q..q + 2] == b"{U" {
                        let c = matching_close[q];
                        if c >= close_pos || c < q + 3 {
                            return None;
                        }
                        c + 1
                    } else if q + 3 <= close_pos && &bytes[q..q + 3] == b"L{U" {
                        let c = matching_close[q + 1];
                        if c + 1 >= close_pos || bytes[c + 1] != b';' || c < q + 4 {
                            return None;
                        }
                        c + 2
                    } else if bytes[q] == b'L' && bytes.get(q + 1) != Some(&b'{') {
                        let rel_semi = bytes[q + 1..close_pos].iter().position(|&b| b == b';')?;
                        q + 1 + rel_semi + 1
                    } else if single_char_non_void_ty(bytes[q]).is_some() {
                        q + 1
                    } else {
                        return None;
                    };
                    if in_root_union && collect_root_union_arms {
                        root_union_arms.push(RootUnionArmToken::ClassSpan(p, tok_end));
                    }
                    stack.push(DescriptorScanTask::UnionCursor {
                        pos: tok_end,
                        close_pos,
                        active_depth,
                        saw_member: true,
                        trailing_comma: false,
                        in_root_union,
                    });
                    stack.push(DescriptorScanTask::Descriptor {
                        start: p,
                        end: tok_end,
                        outer_depth: active_depth,
                        register_self: true,
                    });
                    continue;
                }

                // Nominal reference `L...;`.
                if bytes[p] == b'L' && bytes.get(p + 1) != Some(&b'{') {
                    let rel_semi = bytes[p + 1..close_pos].iter().position(|&b| b == b';')?;
                    let tok_end = p + 1 + rel_semi + 1;
                    if !is_valid_nominal_descriptor_token(&bytes[p..tok_end]) {
                        return None;
                    }
                    record_component_span(p, tok_end);
                    if in_root_union && collect_root_union_arms {
                        root_union_arms.push(RootUnionArmToken::ClassSpan(p, tok_end));
                    }
                    stack.push(DescriptorScanTask::UnionCursor {
                        pos: tok_end,
                        close_pos,
                        active_depth,
                        saw_member: true,
                        trailing_comma: false,
                        in_root_union,
                    });
                    continue;
                }

                // Single-character non-void primitive / `any` member.
                if let Some(prim_ty) = single_char_non_void_ty(bytes[p]) {
                    if in_root_union && collect_root_union_arms {
                        root_union_arms.push(RootUnionArmToken::Prim(prim_ty));
                    }
                    stack.push(DescriptorScanTask::UnionCursor {
                        pos: p + 1,
                        close_pos,
                        active_depth,
                        saw_member: true,
                        trailing_comma: false,
                        in_root_union,
                    });
                    continue;
                }

                return None;
            }
        }
    }

    Some(ValidatedCompositeDescriptor {
        component_spans,
        root_union_arms,
    })
}

/// Validate a composite static type descriptor (`[...`, `{U...}`, or `L{U...};`)
/// in `O(|bytes|)` time with zero recursion and strict cumulative `[` + `{U`/`L{U`
/// nesting depth `<=` [`MAX_STATIC_DESCRIPTOR_NESTING`] (`256`), returning
/// deduplicated `(start, end)` byte spans in deterministic encounter order (`N20`)
/// for every non-primitive component class stub (`#146`).
///
/// `static_core` `0.1.0.7` encodes union descriptors by direct member
/// concatenation (`{U<m1><m2>...}`); `,` is also accepted as an optional single
/// separator in programmatic descriptors, while ASCII whitespace inside
/// `{U...}` is strictly rejected. Includes peeled sub-arrays (`[...`), direct
/// `[`-element unions (`{U...}` / `L{U...};`), and leaf `L...;` / `[...` union
/// members while flattening intermediate nested `{U...}` wrappers inside outer
/// unions without emitting intermediate wrapper spans. Returns `None` if
/// `bytes` is not a valid composite array or union descriptor within depth
/// `<= 256`.
#[must_use]
pub fn collect_static_descriptor_component_spans(bytes: &[u8]) -> Option<Vec<(usize, usize)>> {
    validate_composite_static_descriptor(bytes, true, false).map(|v| v.component_spans)
}

/// Resolve and deduplicate validated union member tokens into a boxed [`Ty`]
/// slice in deterministic encounter order (`N20`), rejecting self-references to
/// `self_cid` and unresolved `resolve_class` targets.
fn resolve_validated_union_members<F>(
    bytes: &[u8],
    tokens: &[RootUnionArmToken],
    self_cid: Option<ClassId>,
    mut resolve_class: F,
) -> Option<Box<[Ty]>>
where
    F: FnMut(&[u8]) -> Option<ClassId>,
{
    let mut out: Vec<Ty> = Vec::new();
    let mut seen_large: Option<HashSet<Ty>> = None;
    let mut push_dedup = |ty: Ty| {
        let is_new = if let Some(set) = &mut seen_large {
            set.insert(ty.clone())
        } else if out.len() < 16 {
            !out.contains(&ty)
        } else {
            let mut set: HashSet<Ty> = out.iter().cloned().collect();
            let inserted = set.insert(ty.clone());
            seen_large = Some(set);
            inserted
        };
        if is_new {
            out.push(ty);
        }
    };

    for tok in tokens {
        match tok {
            RootUnionArmToken::Prim(prim_ty) => push_dedup(prim_ty.clone()),
            RootUnionArmToken::ClassSpan(s, e) => {
                let cid = resolve_class(&bytes[*s..*e])?;
                if Some(cid) == self_cid {
                    return None;
                }
                push_dedup(Ty::Static(StaticTy::Reference(cid)));
            }
        }
    }

    (!out.is_empty()).then(|| out.into_boxed_slice())
}

/// Classify raw static descriptor bytes (`bytes`) into a lossless
/// [`StaticClassType`] in `O(|bytes|)` time with zero recursion (`#146`).
///
/// - Recognizes [`StaticClassType::PrimitiveReflect`] **only** when
///   `is_empty_external_stub` is `true`.
/// - Validates composite `[...`, `{U...}`, and `L{U...};` descriptors through
///   the same unified iterative grammar validator as
///   [`collect_static_descriptor_component_spans`].
/// - Degrades malformed (`[V`, `[[`, `[Lunterminated`, `{U[V,I}`, `{UI{U,}}`,
///   `[{U[V}`), overly nested (`> MAX_STATIC_DESCRIPTOR_NESTING` cumulative
///   bracket + brace depth), self-referential (`Some(cid) == self_cid`), or
///   unresolved (`resolve_class(slice) == None`) array/union descriptors
///   cleanly to `StaticClassType::Nominal(StaticNominalRole::Regular)` — never
///   producing `Ty::Unknown` or `StaticTy::Void` array/union members.
#[must_use]
pub fn classify_static_descriptor_bytes<F>(
    bytes: &[u8],
    self_cid: Option<ClassId>,
    is_empty_external_stub: bool,
    mut resolve_class: F,
) -> StaticClassType
where
    F: FnMut(&[u8]) -> Option<ClassId>,
{
    if is_empty_external_stub && let Some(reflect_ty) = parse_primitive_reflect_descriptor(bytes) {
        return StaticClassType::PrimitiveReflect(reflect_ty);
    }

    if is_composite_static_descriptor_prefix(bytes) {
        let is_union = !bytes.starts_with(b"[");
        let Some(validated) = validate_composite_static_descriptor(bytes, false, is_union) else {
            return StaticClassType::Nominal(StaticNominalRole::Regular);
        };
        if let Some(comp) = bytes.strip_prefix(b"[") {
            if comp.len() == 1
                && let Some(prim_ty) = single_char_non_void_ty(comp[0])
            {
                return StaticClassType::FixedArray { elem: prim_ty };
            }
            if comp.len() > 1
                && let Some(elem_cid) = resolve_class(comp)
                && Some(elem_cid) != self_cid
            {
                return StaticClassType::FixedArray {
                    elem: Ty::Static(StaticTy::Reference(elem_cid)),
                };
            }
            return StaticClassType::Nominal(StaticNominalRole::Regular);
        }
        if let Some(members) = resolve_validated_union_members(
            bytes,
            &validated.root_union_arms,
            self_cid,
            resolve_class,
        ) {
            return StaticClassType::Union { members };
        }
        return StaticClassType::Nominal(StaticNominalRole::Regular);
    }

    StaticClassType::Nominal(parse_stdlib_nominal_role_bytes(bytes))
}

#[inline]
fn is_empty_external_stub(cls: &ClassData) -> bool {
    cls.modifiers == Modifiers::EXTERNAL
        && cls.fields.is_empty()
        && cls.methods.is_empty()
        && cls.annotations.is_empty()
}

/// Priority rank when choosing a canonical representative among duplicate
/// `ClassData` records sharing the same static type descriptor (`#146`):
/// 1. Non-external (`!cls.is_external()`) definitions beat `EXTERNAL` stubs;
/// 2. Explicitly shaped (`!cls.static_type.is_default_regular()`) records beat
///    default `Nominal(Regular)` stubs;
/// 3. Lowest `ClassId` breaks remaining ties deterministically (`N20`).
#[inline]
fn descriptor_rep_rank(cls: &ClassData) -> (u8, u8) {
    (
        u8::from(!cls.is_external()),
        u8::from(!cls.static_type.is_default_regular()),
    )
}

#[inline]
fn rank_subbucket(cls: &ClassData) -> usize {
    match descriptor_rep_rank(cls) {
        (1, 1) => 0,
        (1, 0) => 1,
        (0, 1) => 2,
        _ => 3,
    }
}

/// Canonicalize `ClassId` references inside `ty` through `canon_class` iteratively.
fn canonicalize_ty_classes(ty: &Ty, canon_class: &[ClassId]) -> Ty {
    let mut cloned = ty.clone();
    cloned.for_each_class_id_mut(|cid| {
        if let Some(&canon) = canon_class.get(cid.index()) {
            *cid = canon;
        }
    });
    cloned
}

/// Canonicalize `ClassId` references inside `ty` through `desc_canon` followed
/// by finalized lower-height `canon_class` entries.
fn canonicalize_ty_classes_two_hop(ty: &Ty, desc_canon: &[ClassId], canon_class: &[ClassId]) -> Ty {
    let mut cloned = ty.clone();
    cloned.for_each_class_id_mut(|cid| {
        let dc = desc_canon.get(cid.index()).copied().unwrap_or(*cid);
        *cid = canon_class.get(dc.index()).copied().unwrap_or(dc);
    });
    cloned
}

/// Canonicalize all `ClassId` references inside `st` through `desc_canon`
/// (normalizing union members in encounter order) so duplicate-descriptor
/// records can be checked for conflicting explicit `StaticClassType`s (`#146`).
pub(crate) fn canonicalize_static_class_type_by_desc(
    st: &StaticClassType,
    desc_canon: &[ClassId],
) -> StaticClassType {
    match st {
        StaticClassType::Nominal(StaticNominalRole::BoxedPrimitive(StaticTy::Reference(c))) => {
            let mapped = desc_canon.get(c.index()).copied().unwrap_or(*c);
            StaticClassType::Nominal(StaticNominalRole::BoxedPrimitive(StaticTy::Reference(
                mapped,
            )))
        }
        StaticClassType::Nominal(role) => StaticClassType::Nominal(*role),
        StaticClassType::PrimitiveReflect(ty) => {
            StaticClassType::PrimitiveReflect(canonicalize_ty_classes(ty, desc_canon))
        }
        StaticClassType::FixedArray { elem } => StaticClassType::FixedArray {
            elem: canonicalize_ty_classes(elem, desc_canon),
        },
        StaticClassType::Union { members } => StaticClassType::Union {
            members: normalize_direct_union_members(members, desc_canon),
        },
    }
}

pub(crate) struct EffectiveStaticTypes {
    pub(crate) desc_to_class: DetHashMap<Sym, ClassId>,
    pub(crate) desc_canon: Vec<ClassId>,
    /// Populated at canonical descriptor representatives (`desc_canon[ci].index() == ci`);
    /// non-canonical aliases borrow their representative's payload via [`Self::effective_type`].
    pub(crate) raw_types: Vec<StaticClassType>,
}

impl EffectiveStaticTypes {
    #[inline]
    pub(crate) fn effective_type(&self, cid: ClassId) -> Option<&StaticClassType> {
        let rep = *self.desc_canon.get(cid.index())?;
        self.raw_types.get(rep.index())
    }
}

/// Shared descriptor canonicalization, effective `StaticClassType`
/// classification, and upward composite degradation used by both
/// [`StaticTypeIndex::build`] and [`crate::verify::verify_module`] (`#146`).
pub(crate) fn classify_module_effective_static_types(module: &Module) -> EffectiveStaticTypes {
    let num_classes = module.classes.len();
    let mut desc_to_class: DetHashMap<Sym, ClassId> = det_hash_map_with_capacity(num_classes);
    let mut desc_bytes_to_class: HashMap<&[u8], ClassId> = HashMap::with_capacity(num_classes);

    for (ci, cls) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        let rank = descriptor_rep_rank(cls);
        if let Some(bytes) = sym_exact_bytes(&module.sym, cls.descriptor) {
            match desc_bytes_to_class.get_mut(bytes) {
                Some(existing) => {
                    if rank > descriptor_rep_rank(&module.classes[existing.index()]) {
                        *existing = cid;
                    }
                }
                None => {
                    desc_bytes_to_class.insert(bytes, cid);
                }
            }
        } else {
            match desc_to_class.get_mut(&cls.descriptor) {
                Some(existing) => {
                    if rank > descriptor_rep_rank(&module.classes[existing.index()]) {
                        *existing = cid;
                    }
                }
                None => {
                    desc_to_class.insert(cls.descriptor, cid);
                }
            }
        }
    }

    let mut desc_canon = Vec::with_capacity(num_classes);
    for cls in &module.classes {
        let canon = if let Some(bytes) = sym_exact_bytes(&module.sym, cls.descriptor) {
            desc_bytes_to_class[bytes]
        } else {
            desc_to_class[&cls.descriptor]
        };
        desc_to_class.insert(cls.descriptor, canon);
        desc_canon.push(canon);
    }

    let mut explicit_src_for_rep: Vec<Option<usize>> = vec![None; num_classes];
    for (ci, cls) in module.classes.iter().enumerate() {
        if !cls.static_type.is_default_regular() {
            let rep = desc_canon[ci].index();
            if ci == rep || explicit_src_for_rep[rep].is_none() {
                explicit_src_for_rep[rep] = Some(ci);
            }
        }
    }

    let mut is_prim_reflect_rep = vec![false; num_classes];
    for rep in 0..num_classes {
        if desc_canon[rep].index() != rep {
            continue;
        }
        if let Some(src_ci) = explicit_src_for_rep[rep] {
            is_prim_reflect_rep[rep] = matches!(
                module.classes[src_ci].static_type,
                StaticClassType::PrimitiveReflect(_)
            );
        } else {
            let rep_cls = &module.classes[rep];
            is_prim_reflect_rep[rep] = is_empty_external_stub(rep_cls)
                && sym_exact_bytes(&module.sym, rep_cls.descriptor)
                    .is_some_and(|b| parse_primitive_reflect_descriptor(b).is_some());
        }
    }

    let mut raw_types = vec![StaticClassType::Nominal(StaticNominalRole::Regular); num_classes];
    let mut from_composite_desc = vec![false; num_classes];
    let mut degraded_composite = vec![false; num_classes];
    let mut has_any_degraded_or_reflect = false;

    for rep in 0..num_classes {
        if desc_canon[rep].index() != rep {
            continue;
        }
        let rep_cid = ClassId::new(rep as u32);
        let rep_cls = &module.classes[rep];
        if let Some(src_ci) = explicit_src_for_rep[rep] {
            let st = module.classes[src_ci].static_type.clone();
            if matches!(st, StaticClassType::PrimitiveReflect(_)) {
                degraded_composite[rep] = true;
                has_any_degraded_or_reflect = true;
            }
            raw_types[rep] = st;
        } else if let Some(bytes) = sym_exact_bytes(&module.sym, rep_cls.descriptor) {
            let is_empty_ext = is_empty_external_stub(rep_cls);
            let is_comp = is_composite_static_descriptor_prefix(bytes);
            from_composite_desc[rep] = is_comp;
            let classified =
                classify_static_descriptor_bytes(bytes, Some(rep_cid), is_empty_ext, |s| {
                    desc_bytes_to_class
                        .get(s)
                        .copied()
                        .or_else(|| {
                            decode_lossless_mutf8_to_utf8(s)
                                .and_then(|norm| desc_bytes_to_class.get(norm.as_bytes()).copied())
                        })
                        .filter(|c| !is_prim_reflect_rep[c.index()])
                });
            if matches!(classified, StaticClassType::PrimitiveReflect(_))
                || (is_comp && classified.is_default_regular())
            {
                degraded_composite[rep] = true;
                has_any_degraded_or_reflect = true;
            }
            raw_types[rep] = classified;
        }
    }
    drop(desc_bytes_to_class);
    drop(is_prim_reflect_rep);
    drop(explicit_src_for_rep);

    // Propagate degradation upward across descriptor-classified composite types:
    // if an array or union descriptor resolved a component `ClassId` whose own
    // `[` / `{U` / `L{U` descriptor failed validation (or is `PrimitiveReflect`),
    // degrade the outer composite descriptor to `Nominal(Regular)` regardless of
    // `ClassId` registration order (`O(C + E)`, zero recursion).
    if has_any_degraded_or_reflect
        && from_composite_desc
            .iter()
            .enumerate()
            .any(|(ci, &fc)| fc && !degraded_composite[ci])
    {
        let mut rev_deps: Vec<Vec<usize>> = vec![Vec::new(); num_classes];
        for (rep, &fc) in from_composite_desc.iter().enumerate() {
            if fc && !degraded_composite[rep] {
                raw_types[rep].for_each_class_id(|dep_cid| {
                    if let Some(&dep_rep) = desc_canon.get(dep_cid.index())
                        && let Some(parents) = rev_deps.get_mut(dep_rep.index())
                    {
                        parents.push(rep);
                    }
                });
            }
        }
        let mut worklist: Vec<usize> = degraded_composite
            .iter()
            .enumerate()
            .filter_map(|(rep, &deg)| deg.then_some(rep))
            .collect();
        while let Some(bad) = worklist.pop() {
            for &parent in &rev_deps[bad] {
                if !degraded_composite[parent] {
                    degraded_composite[parent] = true;
                    raw_types[parent] = StaticClassType::Nominal(StaticNominalRole::Regular);
                    worklist.push(parent);
                }
            }
        }
    }

    EffectiveStaticTypes {
        desc_to_class,
        desc_canon,
        raw_types,
    }
}

/// Iteratively inspect `ty` for direct `Ty::Unknown`, `Ty::DynPrim`, `Ty::Never`,
/// or `StaticTy::Void` leaves, collecting any referenced `ClassId`s into `deps`.
fn inspect_non_void_static_or_any_ty(ty: &Ty, deps: &mut Vec<ClassId>) -> bool {
    let mut ok = true;
    match ty {
        Ty::Any => {}
        Ty::Static(StaticTy::Void) | Ty::Unknown | Ty::Never | Ty::DynPrim(_) => ok = false,
        Ty::Static(StaticTy::Reference(c)) => deps.push(*c),
        Ty::Static(_) => {}
        Ty::Union(root) => {
            if root.is_empty() {
                ok = false;
            }
            let mut stack: Vec<&[Ty]> = vec![root];
            while let Some(slice) = stack.pop() {
                for item in slice {
                    match item {
                        Ty::Any => {}
                        Ty::Static(StaticTy::Void) | Ty::Unknown | Ty::Never | Ty::DynPrim(_) => {
                            ok = false;
                        }
                        Ty::Static(StaticTy::Reference(c)) => deps.push(*c),
                        Ty::Static(_) => {}
                        Ty::Union(sub) => {
                            if sub.is_empty() {
                                ok = false;
                            } else {
                                stack.push(sub);
                            }
                        }
                    }
                }
            }
        }
    }
    ok
}

/// Compute transitive payload validity and structural height across all classes,
/// and canonicalize `FixedArray` and `PrimitiveReflect` representatives
/// bottom-up in height-bucketed priority-ranked `ClassId` order (`N20`,
/// `O(C + E)`, zero recursion).
fn canonicalize_structural_types_bottom_up(
    module: &Module,
    raw_types: &[StaticClassType],
    desc_canon: &[ClassId],
    canon_class: &mut [ClassId],
) -> Box<[bool]> {
    let num_classes = raw_types.len();
    let mut color = vec![0u8; num_classes];
    let mut invalid = vec![false; num_classes];
    let mut height = vec![0u32; num_classes];
    let mut deps_per_cls: Vec<Vec<ClassId>> = vec![Vec::new(); num_classes];
    let mut direct_ok = vec![true; num_classes];

    for (ci, raw) in raw_types.iter().enumerate() {
        let d_canon = desc_canon[ci].index();
        if d_canon != ci && d_canon < num_classes {
            direct_ok[ci] = true;
            deps_per_cls[ci] = vec![ClassId::new(d_canon as u32)];
            continue;
        }
        let mut raw_deps = Vec::new();
        let ok = match raw {
            StaticClassType::Nominal(StaticNominalRole::BoxedPrimitive(prim)) => {
                StaticScalarTy::from_static_ty(*prim).is_some()
            }
            StaticClassType::Nominal(_) => true,
            StaticClassType::PrimitiveReflect(ty) => {
                matches!(ty, Ty::Any)
                    || matches!(ty, Ty::Static(st) if !matches!(st, StaticTy::Reference(_)))
            }
            StaticClassType::FixedArray { elem } => {
                inspect_non_void_static_or_any_ty(elem, &mut raw_deps)
            }
            StaticClassType::Union { members } => {
                if members.is_empty() {
                    false
                } else {
                    let mut all_ok = true;
                    for m in members.iter() {
                        if !inspect_non_void_static_or_any_ty(m, &mut raw_deps) {
                            all_ok = false;
                        }
                    }
                    all_ok
                }
            }
        };
        let mut deps = Vec::with_capacity(raw_deps.len().saturating_add(1));
        for dep in raw_deps {
            deps.push(dep);
            if let Some(&dc) = desc_canon.get(dep.index())
                && dc != dep
            {
                deps.push(dc);
            }
        }
        direct_ok[ci] = ok;
        deps_per_cls[ci] = deps;
    }

    // Iterative 3-color post-order DFS (`0 = unvisited`, `1 = active`, `2 = done`)
    // to propagate `invalid` (OOB, `PrimitiveReflect` element, `Unknown`/`Void`,
    // or structural cycle) and compute acyclic dependency `height`.
    let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
    for start in 0..num_classes {
        if color[start] != 0 {
            continue;
        }
        if matches!(raw_types[start], StaticClassType::Nominal(_))
            && desc_canon[start].index() == start
        {
            invalid[start] = !direct_ok[start];
            color[start] = 2;
            continue;
        }
        color[start] = 1;
        invalid[start] = !direct_ok[start];
        dfs_stack.push((start, 0));

        while let Some((cur_ref, pos_ref)) = dfs_stack.last_mut() {
            let cur = *cur_ref;
            if *pos_ref < deps_per_cls[cur].len() {
                let dep_cid = deps_per_cls[cur][*pos_ref];
                *pos_ref += 1;
                let dep_idx = dep_cid.index();
                if dep_idx >= num_classes {
                    invalid[cur] = true;
                    continue;
                }
                let is_desc_alias = desc_canon[cur].index() == dep_idx && dep_idx != cur;
                let dep_rep = desc_canon.get(dep_idx).map_or(dep_idx, |c| c.index());
                if !is_desc_alias
                    && matches!(
                        raw_types.get(dep_rep),
                        Some(StaticClassType::PrimitiveReflect(_))
                    )
                {
                    invalid[cur] = true;
                }
                match color[dep_idx] {
                    0 => {
                        if matches!(raw_types[dep_idx], StaticClassType::Nominal(_))
                            && desc_canon[dep_idx].index() == dep_idx
                        {
                            invalid[dep_idx] = !direct_ok[dep_idx];
                            color[dep_idx] = 2;
                            if invalid[dep_idx] {
                                invalid[cur] = true;
                            }
                        } else {
                            color[dep_idx] = 1;
                            invalid[dep_idx] = !direct_ok[dep_idx];
                            dfs_stack.push((dep_idx, 0));
                        }
                    }
                    1 => {
                        // Structural cycle: mark active ancestor chain invalid so cyclic
                        // records are never structurally merged or accepted for rest-packing.
                        invalid[cur] = true;
                    }
                    _ => {
                        if invalid[dep_idx] {
                            invalid[cur] = true;
                        }
                        let cand_h = height[dep_idx].saturating_add(1);
                        if cand_h > height[cur] {
                            height[cur] = cand_h;
                        }
                    }
                }
            } else {
                color[cur] = 2;
                let finished = cur;
                dfs_stack.pop();
                if let Some(&(parent, _)) = dfs_stack.last() {
                    if invalid[finished] {
                        invalid[parent] = true;
                    }
                    let cand_h = height[finished].saturating_add(1);
                    if cand_h > height[parent] {
                        height[parent] = cand_h;
                    }
                }
            }
        }
    }
    drop(deps_per_cls);

    // Linear `O(C)` counting-sort bucket pass over canonical descriptor
    // representatives by `(height[ci], rank_subbucket, ci)` so bottom-up
    // structural deduplication visits lower heights first, `!EXTERNAL` and
    // explicit shapes before `EXTERNAL` stubs, and lowest `ClassId` first (`N20`).
    let mut max_h = 0usize;
    let mut candidate_count = 0usize;
    for (ci, raw) in raw_types.iter().enumerate() {
        if !invalid[ci]
            && desc_canon[ci].index() == ci
            && matches!(
                raw,
                StaticClassType::FixedArray { .. } | StaticClassType::PrimitiveReflect(_)
            )
        {
            let h = height[ci] as usize;
            if h > max_h {
                max_h = h;
            }
            candidate_count += 1;
        }
    }

    if candidate_count > 0 {
        let num_buckets = (max_h + 1) * 4;
        let mut bucket_offsets = vec![0u32; num_buckets + 1];
        for (ci, raw) in raw_types.iter().enumerate() {
            if !invalid[ci]
                && desc_canon[ci].index() == ci
                && matches!(
                    raw,
                    StaticClassType::FixedArray { .. } | StaticClassType::PrimitiveReflect(_)
                )
            {
                let b = (height[ci] as usize) * 4 + rank_subbucket(&module.classes[ci]);
                bucket_offsets[b + 1] += 1;
            }
        }
        for b in 1..=num_buckets {
            bucket_offsets[b] += bucket_offsets[b - 1];
        }
        let mut write_pos = bucket_offsets[..num_buckets].to_vec();
        let mut ordered = vec![0u32; candidate_count];
        for (ci, raw) in raw_types.iter().enumerate() {
            if !invalid[ci]
                && desc_canon[ci].index() == ci
                && matches!(
                    raw,
                    StaticClassType::FixedArray { .. } | StaticClassType::PrimitiveReflect(_)
                )
            {
                let b = (height[ci] as usize) * 4 + rank_subbucket(&module.classes[ci]);
                let p = write_pos[b] as usize;
                ordered[p] = ci as u32;
                write_pos[b] += 1;
            }
        }

        let mut fixed_array_rep: HashMap<Ty, ClassId> = HashMap::new();
        let mut reflect_rep: HashMap<Ty, ClassId> = HashMap::new();
        for ci_u32 in ordered {
            let ci = ci_u32 as usize;
            let cid = ClassId::new(ci_u32);
            match &raw_types[ci] {
                StaticClassType::FixedArray { elem } => {
                    let key = canonicalize_ty_classes_two_hop(elem, desc_canon, canon_class);
                    let rep = *fixed_array_rep.entry(key).or_insert(cid);
                    canon_class[ci] = rep;
                }
                StaticClassType::PrimitiveReflect(ty) => {
                    let rep = *reflect_rep.entry(ty.clone()).or_insert(cid);
                    canon_class[ci] = rep;
                }
                StaticClassType::Nominal(_) | StaticClassType::Union { .. } => {}
            }
        }
    }

    for ci in 0..num_classes {
        let dc = desc_canon[ci].index();
        if invalid[dc] || invalid[ci] {
            invalid[ci] = true;
            canon_class[ci] = ClassId::new(dc as u32);
        } else {
            canon_class[ci] = canon_class[dc];
        }
    }

    invalid.into_boxed_slice()
}

/// Precompute `O(1)` peeled `(dimensions, leaf_array_cid)` handles across
/// canonical [`StaticClassType::FixedArray`] representatives in `O(C)` time
/// with zero recursion and zero leaf-`Ty` cloning (`None` for non-canonical
/// aliases, non-arrays, or cyclic malformed `FixedArray` chains).
fn build_fixed_array_peeled(
    effective_types: &[StaticClassType],
    canon_class: &[ClassId],
) -> Box<[Option<PeeledFixedArray>]> {
    let n = effective_types.len();
    let mut state = vec![0u8; n];
    let mut peeled: Vec<Option<PeeledFixedArray>> = vec![None; n];
    let mut chain: Vec<usize> = Vec::new();

    for start in 0..n {
        if canon_class[start].index() != start {
            state[start] = 2;
            continue;
        }
        if state[start] != 0 {
            continue;
        }
        if !matches!(effective_types[start], StaticClassType::FixedArray { .. }) {
            state[start] = 2;
            continue;
        }
        let mut cur = start;
        let base: Option<PeeledFixedArray> = loop {
            state[cur] = 1;
            chain.push(cur);
            let StaticClassType::FixedArray { elem } = &effective_types[cur] else {
                break None;
            };
            if let Ty::Static(StaticTy::Reference(next_cid)) = elem
                && let Some(&canon_next) = canon_class.get(next_cid.index())
            {
                let next_idx = canon_next.index();
                if next_idx < n
                    && matches!(
                        effective_types[next_idx],
                        StaticClassType::FixedArray { .. }
                    )
                {
                    match state[next_idx] {
                        0 => {
                            cur = next_idx;
                            continue;
                        }
                        1 => break None,
                        _ => {
                            break peeled[next_idx].map(|info| PeeledFixedArray {
                                dims: info.dims.saturating_add(1),
                                leaf_array_cid: info.leaf_array_cid,
                            });
                        }
                    }
                }
            }
            break NonZeroU32::new(1).map(|dims| PeeledFixedArray {
                dims,
                leaf_array_cid: ClassId::new(cur as u32),
            });
        };

        let mut acc = base;
        while let Some(node) = chain.pop() {
            state[node] = 2;
            peeled[node] = acc;
            if let Some(info) = &mut acc {
                info.dims = info.dims.saturating_add(1);
            }
        }
    }

    peeled.into_boxed_slice()
}

/// Normalize direct union members in `O(|root_members|)` without expanding
/// `Reference(sub_union_cid)` edges (`#146`): flattens only inline
/// [`Ty::Union`] slices, drops [`Ty::Never`], canonicalizes `ClassId`s through
/// `canon_class`, and deduplicates in encounter order (`N20`).
fn normalize_direct_union_members(root_members: &[Ty], canon_class: &[ClassId]) -> Box<[Ty]> {
    let mut out: Vec<Ty> = Vec::new();
    let mut seen_large: Option<HashSet<Ty>> = None;
    let mut stack: Vec<(&[Ty], usize)> = vec![(root_members, 0)];

    while let Some((slice_ref, idx_ref)) = stack.last_mut() {
        if *idx_ref >= slice_ref.len() {
            stack.pop();
            continue;
        }
        let item = &slice_ref[*idx_ref];
        *idx_ref += 1;

        match item {
            Ty::Never => {}
            Ty::Union(sub) => {
                if !sub.is_empty() {
                    stack.push((sub, 0));
                }
            }
            leaf => {
                let canon_leaf = canonicalize_ty_classes(leaf, canon_class);
                let is_new = if let Some(set) = &mut seen_large {
                    set.insert(canon_leaf.clone())
                } else if out.len() < 16 {
                    !out.contains(&canon_leaf)
                } else {
                    let mut set: HashSet<Ty> = out.iter().cloned().collect();
                    let inserted = set.insert(canon_leaf.clone());
                    seen_large = Some(set);
                    inserted
                };
                if is_new {
                    out.push(canon_leaf);
                }
            }
        }
    }

    out.into_boxed_slice()
}

struct NominalSubtypingTable {
    class_to_scc: Box<[u32]>,
    nominal_reach: NominalReachability,
    dag_offsets: Box<[u32]>,
    dag_targets: Box<[u32]>,
    rev_scc_offsets: Box<[u32]>,
    rev_scc_targets: Box<[u32]>,
    scc_has_other_canonical_subtype: Box<[bool]>,
}

fn build_nominal_reachability(
    module: &Module,
    effective_types: &[StaticClassType],
    canon_class: &[ClassId],
) -> NominalSubtypingTable {
    let num_classes = module.classes.len();
    let mut class_to_nom = vec![UNMAPPED_SCC; num_classes];
    let mut nom_to_class: Vec<usize> = Vec::with_capacity(num_classes);
    for ci in 0..num_classes {
        let canon_ci = canon_class[ci].index();
        if matches!(effective_types[canon_ci], StaticClassType::Nominal(_)) {
            class_to_nom[ci] = nom_to_class.len() as u32;
            nom_to_class.push(ci);
        }
    }

    let num_nom = nom_to_class.len();
    if num_nom == 0 {
        return NominalSubtypingTable {
            class_to_scc: class_to_nom.into_boxed_slice(),
            nominal_reach: NominalReachability::BitMatrix {
                words_per_scc: 0,
                bits: Box::new([]),
            },
            dag_offsets: Box::new([]),
            dag_targets: Box::new([]),
            rev_scc_offsets: Box::new([]),
            rev_scc_targets: Box::new([]),
            scc_has_other_canonical_subtype: Box::new([]),
        };
    }

    // Build flat CSR supertype edges in nominal-vertex space `0..num_nom`.
    // Include bidirectional edges between duplicate-descriptor stubs (`ci <-> canon_class[ci]`)
    // so duplicate stubs merge into one SCC and share all declared supertypes.
    let mut edge_counts = vec![0u32; num_nom + 1];
    for (u, &ci) in nom_to_class.iter().enumerate() {
        let cls = &module.classes[ci];
        let mut cnt = 0u32;
        if let Some(sup) = cls.super_class
            && class_to_nom
                .get(sup.index())
                .copied()
                .unwrap_or(UNMAPPED_SCC)
                != UNMAPPED_SCC
        {
            cnt += 1;
        }
        for &iface in &cls.interfaces {
            if class_to_nom
                .get(iface.index())
                .copied()
                .unwrap_or(UNMAPPED_SCC)
                != UNMAPPED_SCC
            {
                cnt += 1;
            }
        }
        let canon_ci = canon_class[ci].index();
        if canon_ci != ci
            && class_to_nom.get(canon_ci).copied().unwrap_or(UNMAPPED_SCC) != UNMAPPED_SCC
        {
            let canon_u = class_to_nom[canon_ci] as usize;
            cnt += 1;
            edge_counts[canon_u + 1] += 1;
        }
        edge_counts[u + 1] = edge_counts[u + 1].saturating_add(cnt);
    }

    for i in 1..=num_nom {
        edge_counts[i] += edge_counts[i - 1];
    }
    let mut write_pos = edge_counts[..num_nom].to_vec();
    let mut nom_targets = vec![0u32; edge_counts[num_nom] as usize];

    for (u, &ci) in nom_to_class.iter().enumerate() {
        let cls = &module.classes[ci];
        if let Some(sup) = cls.super_class
            && let Some(&sup_u) = class_to_nom.get(sup.index())
            && sup_u != UNMAPPED_SCC
        {
            let p = write_pos[u] as usize;
            nom_targets[p] = sup_u;
            write_pos[u] += 1;
        }
        for &iface in &cls.interfaces {
            if let Some(&iface_u) = class_to_nom.get(iface.index())
                && iface_u != UNMAPPED_SCC
            {
                let p = write_pos[u] as usize;
                nom_targets[p] = iface_u;
                write_pos[u] += 1;
            }
        }
        let canon_ci = canon_class[ci].index();
        if canon_ci != ci {
            let canon_u = class_to_nom[canon_ci];
            if canon_u != UNMAPPED_SCC {
                let p1 = write_pos[u] as usize;
                nom_targets[p1] = canon_u;
                write_pos[u] += 1;

                let cu = canon_u as usize;
                let p2 = write_pos[cu] as usize;
                nom_targets[p2] = u as u32;
                write_pos[cu] += 1;
            }
        }
    }

    // `tarjan_scc` yields reverse-topological order: sinks (root supertypes) first,
    // so every DAG supertype edge `s -> sup_scc` satisfies `sup_scc < s`.
    let sccs = tarjan_scc(num_nom, |u| {
        let s = edge_counts[u as usize] as usize;
        let e = edge_counts[u as usize + 1] as usize;
        nom_targets[s..e].iter().copied()
    });
    let num_sccs = sccs.len();
    let mut nom_to_scc = vec![0u32; num_nom];
    let mut scc_has_other_canonical_subtype = vec![false; num_sccs];

    for (scc_idx, comp) in sccs.iter().enumerate() {
        let mut canon_members = 0usize;
        for &u in comp {
            nom_to_scc[u as usize] = scc_idx as u32;
            let ci = nom_to_class[u as usize];
            if canon_class[ci].index() == ci {
                canon_members += 1;
            }
        }
        if canon_members > 1 {
            scc_has_other_canonical_subtype[scc_idx] = true;
        }
    }

    let mut class_to_scc = vec![UNMAPPED_SCC; num_classes];
    for (ci, &nom_u) in class_to_nom.iter().enumerate() {
        if nom_u != UNMAPPED_SCC {
            class_to_scc[ci] = nom_to_scc[nom_u as usize];
        }
    }

    // Condense deduplicated DAG supertype edges per SCC in encounter order
    // (`super_class` first so `dag_targets[start]` is the primary superclass parent).
    let mut dag_offsets = Vec::with_capacity(num_sccs + 1);
    let mut dag_targets: Vec<u32> = Vec::new();
    let mut seen_stamp = vec![0u32; num_sccs];
    let mut stamp = 0u32;
    dag_offsets.push(0);
    for (scc_idx, comp) in sccs.iter().enumerate() {
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            seen_stamp.fill(0);
            stamp = 1;
        }
        seen_stamp[scc_idx] = stamp;
        for &u in comp {
            let s = edge_counts[u as usize] as usize;
            let e = edge_counts[u as usize + 1] as usize;
            for &v in &nom_targets[s..e] {
                let target_scc = nom_to_scc[v as usize];
                let t_idx = target_scc as usize;
                if seen_stamp[t_idx] != stamp {
                    seen_stamp[t_idx] = stamp;
                    debug_assert!(t_idx < scc_idx);
                    scc_has_other_canonical_subtype[t_idx] = true;
                    dag_targets.push(target_scc);
                }
            }
        }
        dag_offsets.push(dag_targets.len() as u32);
    }

    // Build reversed downward subtype CSR (`sup_scc -> sub_scc`) in `O(V_scc + E_scc)`
    // for collective multi-source right-union cone coverage (`O(V_cone + E_cone)`).
    let mut rev_scc_offsets = vec![0u32; num_sccs + 1];
    for &sup_scc in &dag_targets {
        rev_scc_offsets[sup_scc as usize + 1] += 1;
    }
    for i in 1..=num_sccs {
        rev_scc_offsets[i] += rev_scc_offsets[i - 1];
    }
    let mut rev_write = rev_scc_offsets[..num_sccs].to_vec();
    let mut rev_scc_targets = vec![0u32; dag_targets.len()];
    for sub_scc in 0..num_sccs {
        let ds = dag_offsets[sub_scc] as usize;
        let de = dag_offsets[sub_scc + 1] as usize;
        for &sup_scc in &dag_targets[ds..de] {
            let pos = rev_write[sup_scc as usize] as usize;
            rev_scc_targets[pos] = sub_scc as u32;
            rev_write[sup_scc as usize] += 1;
        }
    }

    if num_sccs <= BITSET_SCC_LIMIT {
        let words_per_scc = num_sccs.div_ceil(64);
        let mut bits = vec![0u64; num_sccs * words_per_scc];
        for s in 0..num_sccs {
            let row_base = s * words_per_scc;
            bits[row_base + (s >> 6)] |= 1u64 << (s & 63);
            let ds = dag_offsets[s] as usize;
            let de = dag_offsets[s + 1] as usize;
            for &sup_u32 in &dag_targets[ds..de] {
                let sup_base = (sup_u32 as usize) * words_per_scc;
                for w in 0..words_per_scc {
                    bits[row_base + w] |= bits[sup_base + w];
                }
            }
        }
        return NominalSubtypingTable {
            class_to_scc: class_to_scc.into_boxed_slice(),
            nominal_reach: NominalReachability::BitMatrix {
                words_per_scc,
                bits: bits.into_boxed_slice(),
            },
            dag_offsets: dag_offsets.into_boxed_slice(),
            dag_targets: dag_targets.into_boxed_slice(),
            rev_scc_offsets: rev_scc_offsets.into_boxed_slice(),
            rev_scc_targets: rev_scc_targets.into_boxed_slice(),
            scc_has_other_canonical_subtype: scc_has_other_canonical_subtype.into_boxed_slice(),
        };
    }

    // Large nominal graph (`num_sccs > 2048`): build primary spanning-forest
    // Euler intervals (`O(V)`) + topological `[min_anc, max_proper_anc]` bounds (`O(V + E)`).
    let mut min_anc = vec![u32::MAX; num_sccs];
    let mut max_proper_anc = vec![0u32; num_sccs];
    let mut child_counts = vec![0u32; num_sccs + 1];
    let mut roots: Vec<u32> = Vec::new();

    for s in 0..num_sccs {
        let ds = dag_offsets[s] as usize;
        let de = dag_offsets[s + 1] as usize;
        if ds == de {
            roots.push(s as u32);
            continue;
        }
        let primary_parent = dag_targets[ds] as usize;
        child_counts[primary_parent + 1] += 1;

        let mut lo = u32::MAX;
        let mut hi = 0u32;
        for &p in &dag_targets[ds..de] {
            let p_idx = p as usize;
            let p_min = min_anc[p_idx].min(p);
            if p_min < lo {
                lo = p_min;
            }
            if p > hi {
                hi = p;
            }
        }
        min_anc[s] = lo;
        max_proper_anc[s] = hi;
    }

    for i in 1..=num_sccs {
        child_counts[i] += child_counts[i - 1];
    }
    let mut child_write = child_counts[..num_sccs].to_vec();
    let mut tree_children = vec![0u32; child_counts[num_sccs] as usize];
    for s in 0..num_sccs {
        let ds = dag_offsets[s] as usize;
        let de = dag_offsets[s + 1] as usize;
        if ds < de {
            let primary_parent = dag_targets[ds] as usize;
            let pos = child_write[primary_parent] as usize;
            tree_children[pos] = s as u32;
            child_write[primary_parent] += 1;
        }
    }

    let mut tree_tin = vec![0u32; num_sccs];
    let mut tree_tout = vec![0u32; num_sccs];
    let mut timer = 0u32;
    let mut euler_stack: Vec<(u32, u32)> = Vec::new();
    for root in roots {
        let r_idx = root as usize;
        tree_tin[r_idx] = timer;
        timer += 1;
        euler_stack.push((root, child_counts[r_idx]));
        while let Some((u_ref, cur_pos)) = euler_stack.last_mut() {
            let u = *u_ref as usize;
            let end = child_counts[u + 1];
            if *cur_pos < end {
                let c = tree_children[*cur_pos as usize];
                *cur_pos += 1;
                let c_idx = c as usize;
                tree_tin[c_idx] = timer;
                timer += 1;
                euler_stack.push((c, child_counts[c_idx]));
            } else {
                tree_tout[u] = timer - 1;
                euler_stack.pop();
            }
        }
    }

    NominalSubtypingTable {
        class_to_scc: class_to_scc.into_boxed_slice(),
        nominal_reach: NominalReachability::LargeDag {
            tree_tin: tree_tin.into_boxed_slice(),
            tree_tout: tree_tout.into_boxed_slice(),
            min_anc: min_anc.into_boxed_slice(),
            max_proper_anc: max_proper_anc.into_boxed_slice(),
        },
        dag_offsets: dag_offsets.into_boxed_slice(),
        dag_targets: dag_targets.into_boxed_slice(),
        rev_scc_offsets: rev_scc_offsets.into_boxed_slice(),
        rev_scc_targets: rev_scc_targets.into_boxed_slice(),
        scc_has_other_canonical_subtype: scc_has_other_canonical_subtype.into_boxed_slice(),
    }
}

/// Pre-index [`RightUnionLookup`] summaries across all [`StaticClassType::Union`]
/// classes in `O(C + E)` time and `O(C + E)` memory via `tarjan_scc` over the
/// union-reference graph.
fn build_right_union_lookups(
    effective_types: &[StaticClassType],
    canon_class: &[ClassId],
    class_to_scc: &[u32],
    scc_has_other_canonical_subtype: &[bool],
) -> Box<[Option<RightUnionLookup>]> {
    let num_classes = effective_types.len();
    let mut class_to_u = vec![UNMAPPED_SCC; num_classes];
    let mut u_to_class: Vec<usize> = Vec::new();
    for (ci, st) in effective_types.iter().enumerate() {
        if canon_class[ci].index() == ci && matches!(st, StaticClassType::Union { .. }) {
            class_to_u[ci] = u_to_class.len() as u32;
            u_to_class.push(ci);
        }
    }

    let mut lookups: Vec<Option<RightUnionLookup>> = vec![None; num_classes];
    let num_u = u_to_class.len();
    if num_u == 0 {
        return lookups.into_boxed_slice();
    }

    let mut local_scalar = vec![0u16; num_u];
    let mut local_dyn = vec![0u8; num_u];
    let mut local_flags = vec![0u8; num_u];
    let mut local_leaf_arms = vec![0u16; num_u];
    let mut sub_u_edges: Vec<Vec<u32>> = vec![Vec::new(); num_u];

    for (ui, &ci) in u_to_class.iter().enumerate() {
        let StaticClassType::Union { members } = &effective_types[ci] else {
            continue;
        };
        if members.len() >= DIRECT_UNION_HASH_THRESHOLD {
            local_flags[ui] |= RUL_HAS_LARGE_TRANSITIVE_ARMS;
        }
        let mut direct_set: Option<DetHashSet<ClassId>> =
            (members.len() >= DIRECT_UNION_HASH_THRESHOLD).then(DetHashSet::default);

        for arm in members.iter() {
            match arm {
                Ty::Any => {
                    local_flags[ui] |= RUL_HAS_ANY;
                    local_leaf_arms[ui] = local_leaf_arms[ui].saturating_add(1);
                }
                Ty::Static(StaticTy::Void) => {
                    local_flags[ui] |= RUL_HAS_VOID;
                    local_leaf_arms[ui] = local_leaf_arms[ui].saturating_add(1);
                }
                Ty::Static(StaticTy::Reference(raw_cid)) => {
                    let Some(&c_cid) = canon_class.get(raw_cid.index()) else {
                        continue;
                    };
                    let c_idx = c_cid.index();
                    match &effective_types[c_idx] {
                        StaticClassType::Union { .. } => {
                            local_flags[ui] |= RUL_HAS_SUB_UNION;
                            let target_u = class_to_u[c_idx];
                            if target_u != UNMAPPED_SCC {
                                sub_u_edges[ui].push(target_u);
                            }
                        }
                        StaticClassType::Nominal(role) => {
                            local_leaf_arms[ui] = local_leaf_arms[ui].saturating_add(1);
                            if *role == StaticNominalRole::ObjectRoot {
                                local_flags[ui] |= RUL_HAS_OBJECT_ROOT;
                            }
                            let scc = class_to_scc.get(c_idx).copied().unwrap_or(UNMAPPED_SCC);
                            if scc != UNMAPPED_SCC
                                && scc_has_other_canonical_subtype
                                    .get(scc as usize)
                                    .copied()
                                    .unwrap_or(false)
                            {
                                local_flags[ui] |= RUL_HAS_NOMINAL_WITH_SUBTYPES;
                            }
                            if let Some(set) = &mut direct_set {
                                set.insert(c_cid);
                            }
                        }
                        StaticClassType::FixedArray { .. } => {
                            local_leaf_arms[ui] = local_leaf_arms[ui].saturating_add(1);
                            local_flags[ui] |= RUL_HAS_FIXED_ARRAY;
                            if let Some(set) = &mut direct_set {
                                set.insert(c_cid);
                            }
                        }
                        StaticClassType::PrimitiveReflect(_) => {
                            local_leaf_arms[ui] = local_leaf_arms[ui].saturating_add(1);
                            if let Some(set) = &mut direct_set {
                                set.insert(c_cid);
                            }
                        }
                    }
                }
                Ty::Static(prim) => {
                    local_leaf_arms[ui] = local_leaf_arms[ui].saturating_add(1);
                    if let Some(sc) = StaticScalarTy::from_static_ty(*prim) {
                        local_scalar[ui] |= 1u16 << scalar_slot(sc);
                    }
                }
                Ty::DynPrim(dp) => {
                    local_leaf_arms[ui] = local_leaf_arms[ui].saturating_add(1);
                    local_dyn[ui] |= 1u8 << dyn_prim_slot(*dp);
                }
                Ty::Never | Ty::Unknown | Ty::Union(_) => {}
            }
        }

        lookups[ci] = Some(RightUnionLookup {
            scalar_mask: 0,
            dyn_prim_mask: 0,
            flags: 0,
            direct_classes: direct_set,
        });
    }

    // `tarjan_scc` yields reverse-topological order (leaf unions first), so one
    // linear pass merges `scalar_mask`, `dyn_prim_mask`, and transitive `flags`.
    let u_sccs = tarjan_scc(num_u, |u| sub_u_edges[u as usize].iter().copied());
    let num_u_sccs = u_sccs.len();
    let mut u_to_scc = vec![0usize; num_u];
    for (si, comp) in u_sccs.iter().enumerate() {
        for &u in comp {
            u_to_scc[u as usize] = si;
        }
    }

    let mut scc_scalar = vec![0u16; num_u_sccs];
    let mut scc_dyn = vec![0u8; num_u_sccs];
    let mut scc_flags = vec![0u8; num_u_sccs];
    let mut scc_arm_ub = vec![0u16; num_u_sccs];
    let trans_flag_mask: u8 = RUL_HAS_ANY
        | RUL_HAS_VOID
        | RUL_HAS_OBJECT_ROOT
        | RUL_HAS_FIXED_ARRAY
        | RUL_HAS_NOMINAL_WITH_SUBTYPES
        | RUL_HAS_LARGE_TRANSITIVE_ARMS;

    for (si, comp) in u_sccs.iter().enumerate() {
        let mut sm = 0u16;
        let mut dm = 0u8;
        let mut fl = 0u8;
        let mut arms_ub = 0u16;
        for &u_u32 in comp {
            let ui = u_u32 as usize;
            sm |= local_scalar[ui];
            dm |= local_dyn[ui];
            fl |= local_flags[ui] & trans_flag_mask;
            arms_ub = arms_ub.saturating_add(local_leaf_arms[ui]);
            for &dep_u in &sub_u_edges[ui] {
                let dep_si = u_to_scc[dep_u as usize];
                if dep_si < si {
                    sm |= scc_scalar[dep_si];
                    dm |= scc_dyn[dep_si];
                    fl |= scc_flags[dep_si];
                    arms_ub = arms_ub.saturating_add(scc_arm_ub[dep_si]);
                }
            }
        }
        if arms_ub >= DIRECT_UNION_HASH_THRESHOLD as u16 {
            fl |= RUL_HAS_LARGE_TRANSITIVE_ARMS;
        }
        scc_scalar[si] = sm;
        scc_dyn[si] = dm;
        scc_flags[si] = fl;
        scc_arm_ub[si] = arms_ub;
    }

    for (ui, &ci) in u_to_class.iter().enumerate() {
        let si = u_to_scc[ui];
        if let Some(rul) = &mut lookups[ci] {
            rul.scalar_mask = scc_scalar[si];
            rul.dyn_prim_mask = scc_dyn[si];
            rul.flags = scc_flags[si] | (local_flags[ui] & RUL_HAS_SUB_UNION);
        }
    }

    lookups.into_boxed_slice()
}

#[derive(Clone, Copy)]
enum SubNode<'a> {
    Ty(&'a Ty),
    Class(ClassId),
}

impl<'a> SubNode<'a> {
    #[inline]
    const fn from_ty(ty: &'a Ty) -> Self {
        match ty {
            Ty::Static(StaticTy::Reference(cid)) => Self::Class(*cid),
            _ => Self::Ty(ty),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MemoNode {
    Class(ClassId),
    Static(StaticTy),
    DynPrim(DynPrim),
    Any,
    Never,
    InlineUnion(usize, usize),
}

impl crate::collections::DetKey for MemoNode {}

impl MemoNode {
    #[inline]
    fn from_canonical_sub_node(node: SubNode<'_>) -> Option<Self> {
        match node {
            SubNode::Class(c) => Some(Self::Class(c)),
            SubNode::Ty(Ty::Static(StaticTy::Reference(c))) => Some(Self::Class(*c)),
            SubNode::Ty(Ty::Static(st)) => Some(Self::Static(*st)),
            SubNode::Ty(Ty::DynPrim(dp)) => Some(Self::DynPrim(*dp)),
            SubNode::Ty(Ty::Any) => Some(Self::Any),
            SubNode::Ty(Ty::Never) => Some(Self::Never),
            SubNode::Ty(Ty::Union(arms)) => {
                Some(Self::InlineUnion(arms.as_ptr() as usize, arms.len()))
            }
            SubNode::Ty(Ty::Unknown) => None,
        }
    }
}

enum SubtypeFrame<'a> {
    Goal {
        sub: SubNode<'a>,
        sup: SubNode<'a>,
        variance: ArrayVariance,
    },
    AllOf {
        arms: &'a [Ty],
        next_idx: usize,
        sup: SubNode<'a>,
        variance: ArrayVariance,
    },
    AnyOf {
        sub: SubNode<'a>,
        arms: &'a [Ty],
        next_idx: usize,
        variance: ArrayVariance,
    },
    AnyOfClasses {
        sub: SubNode<'a>,
        fallback_slot: usize,
        next_idx: usize,
        variance: ArrayVariance,
    },
    BothOf {
        second_sub: SubNode<'a>,
        second_sup: SubNode<'a>,
        variance: ArrayVariance,
        waiting_second: bool,
    },
    FinishPair {
        key: (MemoNode, MemoNode, u8),
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RightUnionId {
    Class(ClassId),
    Inline(usize, usize),
}

impl crate::collections::DetKey for RightUnionId {}

enum RightConeScanTask<'a> {
    Slice {
        arms: &'a [Ty],
        base_dim: u32,
        crossed_union: bool,
        in_immediate_union: bool,
        outer_array_cid: Option<ClassId>,
    },
    CovariantArrayLeaf {
        leaf_ty: &'a Ty,
        dim: u32,
        crossed_union: bool,
        in_immediate_union: bool,
        outer_array_cid: ClassId,
    },
}

#[derive(Clone, Copy, Debug)]
struct Top2Providers {
    p1: u32,
    p2: u32,
    overflow: bool,
}

impl Top2Providers {
    #[inline]
    const fn single(p: u32) -> Self {
        Self {
            p1: p,
            p2: UNMAPPED_SCC,
            overflow: false,
        }
    }

    #[inline]
    fn add_one(&mut self, p: u32) -> bool {
        if p == UNMAPPED_SCC || self.p1 == p || self.p2 == p {
            return false;
        }
        if self.p2 == UNMAPPED_SCC {
            self.p2 = p;
            return true;
        }
        if !self.overflow {
            self.overflow = true;
            return true;
        }
        false
    }

    #[inline]
    fn merge_from(&mut self, src: Self) -> bool {
        let mut changed = self.add_one(src.p1);
        changed |= self.add_one(src.p2);
        if src.overflow && !self.overflow {
            self.overflow = true;
            changed = true;
        }
        changed
    }
}

enum DirectMultiArmReach {
    Empty,
    SmallBitset {
        direct_max_words: Box<[u64]>,
    },
    LargeProviders {
        min_provider_scc: u32,
        max_providers_set: DetHashSet<u32>,
        providers_by_scc: DetHashMap<u32, Top2Providers>,
    },
}

/// Downward nominal reachability summary for one dimension's canonical
/// `(direct_nom_sccs, elem_union_nom_sccs)` seed pair, built lazily on demand
/// and shared via [`Rc`] across all dimensions in a [`RightUnionCone`] that
/// share identical nominal root SCCs (`#146`).
struct NominalDimCone {
    all_nom_covered: HybridBitSet,
    direct_multi_arm: DirectMultiArmReach,
}

#[derive(Default)]
struct CovariantDimSeeds {
    direct_nom_sccs: Vec<u32>,
    elem_union_nom_sccs: Vec<u32>,
    reflect_classes: DetHashSet<ClassId>,
    scalar_mask: u16,
    dyn_prim_mask: u8,
    union_leaf_arrays: Vec<ClassId>,
    union_leaf_seen: DetHashSet<ClassId>,
}

struct CovariantDimEntry {
    nom_cone: Rc<NominalDimCone>,
    reflect_classes: DetHashSet<ClassId>,
    scalar_mask: u16,
    dyn_prim_mask: u8,
    union_query_fallback_slot: Option<usize>,
}

type SharedNomConeKey = (Box<[u32]>, Box<[u32]>);

/// Lazy per-query downward coverage summary of a right-hand union (either a
/// class-backed [`StaticClassType::Union`] or an inline [`Ty::Union`] slice)
/// under `variance`, built at most once per `(RightUnionId, var_tag)` in
/// `O(V_cone + E_cone)` time (`#146`).
struct RightUnionCone {
    scalar_mask: u16,
    dyn_prim_mask: u8,
    has_any: bool,
    has_void: bool,
    has_object_root: bool,
    has_invalid_reflect: bool,
    all_classes: DetHashSet<ClassId>,
    covered_nominal_sccs: HybridBitSet,
    min_any_array_dim: Option<u32>,
    min_obj_root_array_dim: Option<u32>,
    per_dim_any_exact: DetHashSet<u32>,
    per_dim_inv_nominal_sccs: DetHashMap<u32, HybridBitSet>,
    per_dim_inv_reflect_classes: DetHashMap<u32, DetHashSet<ClassId>>,
    per_dim_inv_scalar_mask: DetHashMap<u32, u16>,
    per_dim_inv_dyn_prim_mask: DetHashMap<u32, u8>,
    cov_dim_seeds: DetHashMap<u32, CovariantDimSeeds>,
    built_cov_dims: DetHashMap<u32, CovariantDimEntry>,
    shared_nom_cones: HashMap<SharedNomConeKey, Rc<NominalDimCone>>,
    fallback_slot: Option<usize>,
    #[cfg(test)]
    overflow_graph_steps: usize,
}

const ARM_STATE_NONE: u32 = UNMAPPED_SCC;
const ARM_STATE_MULTI: u32 = u32::MAX - 1;

#[inline]
const fn merge_single_or_multi_arm(dst: u32, src: u32) -> u32 {
    if src == ARM_STATE_NONE || dst == ARM_STATE_MULTI {
        dst
    } else if dst == ARM_STATE_NONE || dst == src {
        src
    } else {
        ARM_STATE_MULTI
    }
}

enum FlattenedLeftUnion {
    MalformedOrComplex,
    Valid {
        nom_sccs: Vec<u32>,
        single_reflect_cid: Option<ClassId>,
        single_dyn_prim: Option<DynPrim>,
        non_nom_distinct_count: usize,
        has_static_scalar: bool,
        all_subtype_of_object_root: bool,
        has_fixed_array_or_never: bool,
    },
}

#[derive(Default)]
struct RightUnionQueryCache {
    probe_counts: DetHashMap<(RightUnionId, u8), u32>,
    cones: DetHashMap<(RightUnionId, u8), RightUnionCone>,
    fallbacks: Vec<Box<[ClassId]>>,
}

enum RightConeAnswer {
    Exact(bool),
    CheckFallbackArrays(Option<usize>),
    DeferToAllArms,
}

#[inline]
const fn is_non_ref_static_ty(ty: &Ty) -> bool {
    matches!(ty, Ty::Static(s) if !matches!(s, StaticTy::Reference(_)))
}

impl StaticTypeIndex {
    /// Pre-index all classes, descriptors, nominal inheritance SCCs, fixed
    /// arrays, and union types in `module` (`O(C + E)` time and memory, zero
    /// recursion).
    #[must_use]
    pub fn build(module: &Module) -> Self {
        let num_classes = module.classes.len();
        let EffectiveStaticTypes {
            desc_to_class,
            desc_canon,
            raw_types,
        } = classify_module_effective_static_types(module);
        let mut canon_class = desc_canon.clone();

        let invalid_type_payload = canonicalize_structural_types_bottom_up(
            module,
            &raw_types,
            &desc_canon,
            &mut canon_class,
        );
        drop(desc_canon);

        let mut effective_types = Vec::with_capacity(num_classes);
        let mut object_root: Option<ClassId> = None;
        let mut object_root_rank: (u8, u8) = (0, 0);
        let mut boxed_by_scalar: [Option<ClassId>; 11] = [None; 11];
        let mut boxed_best_key: [(bool, u8, u8); 11] = [(false, 0, 0); 11];

        for (ci, raw) in raw_types.into_iter().enumerate() {
            if canon_class[ci].index() != ci {
                effective_types.push(StaticClassType::Nominal(StaticNominalRole::Regular));
                continue;
            }
            let cls = &module.classes[ci];
            let rank = descriptor_rep_rank(cls);
            let resolved = match raw {
                StaticClassType::Union { members } => StaticClassType::Union {
                    members: normalize_direct_union_members(&members, &canon_class),
                },
                other => other,
            };
            match &resolved {
                StaticClassType::Nominal(StaticNominalRole::ObjectRoot) => {
                    if object_root.is_none() || rank > object_root_rank {
                        object_root = Some(canon_class[ci]);
                        object_root_rank = rank;
                    }
                }
                StaticClassType::Nominal(StaticNominalRole::BoxedPrimitive(prim)) => {
                    if let Some(scalar) = StaticScalarTy::from_static_ty(*prim) {
                        let slot = scalar_slot(scalar);
                        let is_canon = sym_exact_bytes(&module.sym, cls.descriptor)
                            == Some(canonical_boxed_descriptor(scalar));
                        let key = (is_canon, rank.0, rank.1);
                        if boxed_by_scalar[slot].is_none() || key > boxed_best_key[slot] {
                            boxed_by_scalar[slot] = Some(canon_class[ci]);
                            boxed_best_key[slot] = key;
                        }
                    }
                }
                _ => {}
            }
            effective_types.push(resolved);
        }

        let fixed_array_peeled = build_fixed_array_peeled(&effective_types, &canon_class);
        let nominal_table = build_nominal_reachability(module, &effective_types, &canon_class);
        let right_union_lookups = build_right_union_lookups(
            &effective_types,
            &canon_class,
            &nominal_table.class_to_scc,
            &nominal_table.scc_has_other_canonical_subtype,
        );

        Self {
            effective_types: effective_types.into_boxed_slice(),
            canon_class: canon_class.into_boxed_slice(),
            invalid_type_payload,
            fixed_array_peeled,
            right_union_lookups,
            desc_to_class,
            object_root,
            boxed_by_scalar,
            class_to_scc: nominal_table.class_to_scc,
            nominal_reach: nominal_table.nominal_reach,
            dag_offsets: nominal_table.dag_offsets,
            dag_targets: nominal_table.dag_targets,
            rev_scc_offsets: nominal_table.rev_scc_offsets,
            rev_scc_targets: nominal_table.rev_scc_targets,
        }
    }

    /// Approximate total heap footprint of this [`StaticTypeIndex`] in bytes.
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let mut bytes = (std::mem::size_of::<Self>() as u64)
            .saturating_add(
                (self.effective_types.len() as u64)
                    .saturating_mul(std::mem::size_of::<StaticClassType>() as u64),
            )
            .saturating_add(
                (self.canon_class.len() as u64)
                    .saturating_mul(std::mem::size_of::<ClassId>() as u64),
            )
            .saturating_add(self.invalid_type_payload.len() as u64)
            .saturating_add(
                (self.fixed_array_peeled.len() as u64)
                    .saturating_mul(std::mem::size_of::<Option<PeeledFixedArray>>() as u64),
            )
            .saturating_add(
                (self.right_union_lookups.len() as u64)
                    .saturating_mul(std::mem::size_of::<Option<RightUnionLookup>>() as u64),
            )
            .saturating_add(
                (self.desc_to_class.capacity() as u64)
                    .saturating_mul(std::mem::size_of::<(Sym, ClassId)>() as u64),
            )
            .saturating_add(
                (self.class_to_scc.len() as u64)
                    .saturating_add(self.dag_offsets.len() as u64)
                    .saturating_add(self.dag_targets.len() as u64)
                    .saturating_add(self.rev_scc_offsets.len() as u64)
                    .saturating_add(self.rev_scc_targets.len() as u64)
                    .saturating_mul(std::mem::size_of::<u32>() as u64),
            )
            .saturating_add(self.nominal_reach.approx_heap_bytes());
        for st in &self.effective_types {
            bytes = bytes.saturating_add(st.heap_bytes());
        }
        for rul in self.right_union_lookups.iter().flatten() {
            bytes = bytes.saturating_add(rul.approx_heap_bytes());
        }
        bytes
    }

    /// Effective [`StaticClassType`] of `cid`, or `None` if `cid` is out of bounds.
    #[must_use]
    #[inline]
    pub fn class_type(&self, cid: ClassId) -> Option<&StaticClassType> {
        let canon = *self.canon_class.get(cid.index())?;
        self.effective_types.get(canon.index())
    }

    /// [`StaticNominalRole`] of `cid` when `cid` is a nominal class, or `None`
    /// for `FixedArray`, `Union`, `PrimitiveReflect`, or out-of-bounds `cid`.
    #[must_use]
    #[inline]
    pub fn nominal_role(&self, cid: ClassId) -> Option<StaticNominalRole> {
        self.class_type(cid)?.nominal_role()
    }

    /// Unboxed scalar primitive [`StaticTy`] wrapped by `cid` when `cid` has
    /// [`StaticNominalRole::BoxedPrimitive`], or `None` otherwise.
    #[must_use]
    #[inline]
    pub fn unboxed_primitive_of(&self, cid: ClassId) -> Option<StaticTy> {
        match self.nominal_role(cid)? {
            StaticNominalRole::BoxedPrimitive(prim)
                if StaticScalarTy::from_static_ty(prim).is_some() =>
            {
                Some(prim)
            }
            _ => None,
        }
    }

    /// Canonical boxed wrapper [`ClassId`] for scalar primitive `prim`, if
    /// declared in the indexed module (`None` for `Reference` / `Void` or absent
    /// wrapper classes).
    #[must_use]
    #[inline]
    pub fn boxed_class_of(&self, prim: StaticTy) -> Option<ClassId> {
        let scalar = StaticScalarTy::from_static_ty(prim)?;
        self.boxed_by_scalar[scalar_slot(scalar)]
    }

    /// Canonical universal object root (`std.core.Object`) [`ClassId`], if
    /// present in the indexed module.
    #[must_use]
    #[inline]
    pub const fn object_root_class(&self) -> Option<ClassId> {
        self.object_root
    }

    /// Return `true` iff `cid` has [`StaticNominalRole::ObjectRoot`].
    #[must_use]
    #[inline]
    pub fn is_object_root(&self, cid: ClassId) -> bool {
        matches!(self.nominal_role(cid), Some(StaticNominalRole::ObjectRoot))
    }

    /// Return `true` iff `cid` has [`StaticNominalRole::NullType`] (`std.core.Null`).
    #[must_use]
    #[inline]
    pub fn is_null_type(&self, cid: ClassId) -> bool {
        matches!(self.nominal_role(cid), Some(StaticNominalRole::NullType))
    }

    /// Direct element [`Ty`] of `cid` when `cid` is a
    /// [`StaticClassType::FixedArray`], or `None` otherwise.
    #[must_use]
    #[inline]
    pub fn fixed_array_elem(&self, cid: ClassId) -> Option<&Ty> {
        match self.class_type(cid)? {
            StaticClassType::FixedArray { elem } => Some(elem),
            StaticClassType::Nominal(_)
            | StaticClassType::Union { .. }
            | StaticClassType::PrimitiveReflect(_) => None,
        }
    }

    #[inline]
    fn peeled_fixed_array(&self, cid: ClassId) -> Option<(u32, &Ty)> {
        let canon = *self.canon_class.get(cid.index())?;
        let info = (*self.fixed_array_peeled.get(canon.index())?)?;
        match self.effective_types.get(info.leaf_array_cid.index())? {
            StaticClassType::FixedArray { elem } => Some((info.dims.get(), elem)),
            _ => None,
        }
    }

    #[inline]
    fn right_union_lookup(&self, cid: ClassId) -> Option<&RightUnionLookup> {
        let canon = *self.canon_class.get(cid.index())?;
        self.right_union_lookups.get(canon.index())?.as_ref()
    }

    fn peel_n_fixed_array_elems(&self, start_cid: ClassId, steps: u32) -> Option<&Ty> {
        if steps == 0 {
            return None;
        }
        let mut cur = start_cid;
        for _ in 1..steps {
            let elem = self.fixed_array_elem(cur)?;
            let Ty::Static(StaticTy::Reference(next_cid)) = elem else {
                return None;
            };
            cur = *next_cid;
        }
        self.fixed_array_elem(cur)
    }

    /// Return precomputed [`ArrayDimInfo`] (`dimensions >= 1` and terminal
    /// non-`FixedArray` `leaf_elem`) for `cid` in `O(1)` (`None` if `cid` is
    /// not a `FixedArray` or participates in a malformed array cycle).
    #[must_use]
    #[inline]
    pub fn fixed_array_dims(&self, cid: ClassId) -> Option<ArrayDimInfo> {
        let (dimensions, leaf_elem) = self.peeled_fixed_array(cid)?;
        Some(ArrayDimInfo {
            dimensions,
            leaf_elem: leaf_elem.clone(),
        })
    }

    /// Direct canonicalized union member slice when `cid` is
    /// [`StaticClassType::Union`] (`O(1)`), or `None` otherwise.
    #[must_use]
    #[inline]
    pub fn union_members(&self, cid: ClassId) -> Option<&[Ty]> {
        match self.class_type(cid)? {
            StaticClassType::Union { members } => Some(members),
            StaticClassType::Nominal(_)
            | StaticClassType::FixedArray { .. }
            | StaticClassType::PrimitiveReflect(_) => None,
        }
    }

    /// Iteratively flatten and encounter-order-deduplicate all transitive union
    /// arms of `cid` across nested [`StaticClassType::Union`] class references
    /// (`None` if `cid` is not a [`StaticClassType::Union`]).
    #[must_use]
    pub fn collect_union_arms(&self, cid: ClassId) -> Option<Vec<Ty>> {
        let root_members = self.union_members(cid)?;
        let mut out: Vec<Ty> = Vec::new();
        let mut seen_large: Option<HashSet<Ty>> = None;
        let mut visited_unions: DetHashSet<ClassId> = DetHashSet::default();
        visited_unions.insert(cid);
        if let Some(&c_root) = self.canon_class.get(cid.index()) {
            visited_unions.insert(c_root);
        }

        let mut stack: Vec<(&[Ty], usize)> = vec![(root_members, 0)];
        while let Some((slice_ref, idx_ref)) = stack.last_mut() {
            if *idx_ref >= slice_ref.len() {
                stack.pop();
                continue;
            }
            let item = &slice_ref[*idx_ref];
            *idx_ref += 1;

            match item {
                Ty::Never => {}
                Ty::Union(sub) => {
                    if !sub.is_empty() {
                        stack.push((sub, 0));
                    }
                }
                Ty::Static(StaticTy::Reference(ref_cid)) => {
                    let canon_ref = self
                        .canon_class
                        .get(ref_cid.index())
                        .copied()
                        .unwrap_or(*ref_cid);
                    if let Some(sub) = self.union_members(canon_ref) {
                        if visited_unions.insert(canon_ref) && !sub.is_empty() {
                            stack.push((sub, 0));
                        }
                        continue;
                    }
                    let leaf = Ty::Static(StaticTy::Reference(canon_ref));
                    let is_new = if let Some(set) = &mut seen_large {
                        set.insert(leaf.clone())
                    } else if out.len() < 16 {
                        !out.contains(&leaf)
                    } else {
                        let mut set: HashSet<Ty> = out.iter().cloned().collect();
                        let inserted = set.insert(leaf.clone());
                        seen_large = Some(set);
                        inserted
                    };
                    if is_new {
                        out.push(leaf);
                    }
                }
                other => {
                    let canon_leaf = canonicalize_ty_classes(other, &self.canon_class);
                    let is_new = if let Some(set) = &mut seen_large {
                        set.insert(canon_leaf.clone())
                    } else if out.len() < 16 {
                        !out.contains(&canon_leaf)
                    } else {
                        let mut set: HashSet<Ty> = out.iter().cloned().collect();
                        let inserted = set.insert(canon_leaf.clone());
                        seen_large = Some(set);
                        inserted
                    };
                    if is_new {
                        out.push(canon_leaf);
                    }
                }
            }
        }

        Some(out)
    }

    /// Canonical [`ClassId`] registered for descriptor symbol `sym` (`O(1)`).
    #[must_use]
    #[inline]
    pub fn class_for_descriptor_sym(&self, sym: Sym) -> Option<ClassId> {
        self.desc_to_class.get(&sym).copied()
    }

    /// Look up the canonical [`ClassId`] for UTF-8 descriptor string `desc` via
    /// [`SymbolTable::lookup`] (`O(1)` when [`SymbolTable::has_index`] is
    /// `true`; never mutates `module.sym` and never scans `module.classes`).
    #[must_use]
    #[inline]
    pub fn lookup_descriptor_str(&self, module: &Module, desc: &str) -> Option<ClassId> {
        let sym = module.sym.lookup(desc)?;
        self.class_for_descriptor_sym(sym)
    }

    /// Cycle-safe nominal inheritance reachability (`sub == sup` or `sub`
    /// reaches `sup` through `super_class` / `interfaces` among nominal classes).
    #[must_use]
    #[inline]
    pub fn is_nominal_subtype(&self, sub: ClassId, sup: ClassId) -> bool {
        let Some(&scc_sub) = self.class_to_scc.get(sub.index()) else {
            return false;
        };
        let Some(&scc_sup) = self.class_to_scc.get(sup.index()) else {
            return false;
        };
        if scc_sub == UNMAPPED_SCC || scc_sup == UNMAPPED_SCC {
            return false;
        }
        if scc_sub == scc_sup {
            return true;
        }
        if scc_sub < scc_sup {
            return false;
        }
        self.nominal_reach.reaches_strict(
            scc_sub as usize,
            scc_sup as usize,
            &self.dag_offsets,
            &self.dag_targets,
        )
    }

    /// Return the payload `T` of the first candidate `(cid, val)` in `candidates`
    /// that is not shadowed by any other candidate `(other_cid, _)` with
    /// `other_cid != cid && self.is_class_subtype(other_cid, cid, variance)`,
    /// falling back to `candidates.first()` if all candidates mutually shadow
    /// each other in a cycle (or `None` when `candidates` is empty).
    #[must_use]
    pub fn first_maximally_specific_candidate<T: Copy>(
        &self,
        candidates: &[(ClassId, T)],
        variance: ArrayVariance,
    ) -> Option<T> {
        match candidates {
            [] => return None,
            [(_, val)] => return Some(*val),
            _ if candidates.len() <= 8 => {
                for &(cid, val) in candidates {
                    let shadowed = candidates.iter().any(|&(other_cid, _)| {
                        other_cid != cid && self.is_class_subtype(other_cid, cid, variance)
                    });
                    if !shadowed {
                        return Some(val);
                    }
                }
                return Some(candidates[0].1);
            }
            _ => {}
        }

        let num_classes = self.canon_class.len();
        let mut seen_raw: DetHashSet<ClassId> = DetHashSet::default();
        let mut cands_in_scc: DetHashMap<u32, u32> = DetHashMap::default();
        let mut non_nominal_cids: Vec<ClassId> = Vec::new();
        let mut distinct_object_sub_cands = 0usize;

        for &(cid, _) in candidates {
            if cid.index() >= num_classes || !seen_raw.insert(cid) {
                continue;
            }
            let Some(st) = self.class_type(cid) else {
                continue;
            };
            match st {
                StaticClassType::Nominal(_) => {
                    distinct_object_sub_cands += 1;
                    let si = self.class_to_scc[cid.index()];
                    if si != UNMAPPED_SCC {
                        *cands_in_scc.entry(si).or_insert(0) += 1;
                    }
                }
                StaticClassType::FixedArray { .. } => {
                    distinct_object_sub_cands += 1;
                    non_nominal_cids.push(cid);
                }
                StaticClassType::Union { .. } | StaticClassType::PrimitiveReflect(_) => {
                    non_nominal_cids.push(cid);
                }
            }
        }

        let mut strictly_shadowed_sccs = HybridBitSet::new();
        if !cands_in_scc.is_empty() && !self.dag_offsets.is_empty() {
            let mut worklist: Vec<u32> = Vec::new();
            for &si_u32 in cands_in_scc.keys() {
                let si = si_u32 as usize;
                if si + 1 >= self.dag_offsets.len() {
                    continue;
                }
                let ds = self.dag_offsets[si] as usize;
                let de = self.dag_offsets[si + 1] as usize;
                for &parent_si in &self.dag_targets[ds..de] {
                    if parent_si != si_u32 && strictly_shadowed_sccs.insert(parent_si) {
                        worklist.push(parent_si);
                    }
                }
            }
            while let Some(cur_u32) = worklist.pop() {
                let cur = cur_u32 as usize;
                if cur + 1 >= self.dag_offsets.len() {
                    continue;
                }
                let ds = self.dag_offsets[cur] as usize;
                let de = self.dag_offsets[cur + 1] as usize;
                for &parent_si in &self.dag_targets[ds..de] {
                    if strictly_shadowed_sccs.insert(parent_si) {
                        worklist.push(parent_si);
                    }
                }
            }
        }

        if non_nominal_cids.is_empty() {
            for &(cid, val) in candidates {
                if cid.index() >= num_classes {
                    return Some(val);
                }
                let si = self.class_to_scc[cid.index()];
                let shadowed = (self.is_object_root(cid) && distinct_object_sub_cands >= 2)
                    || (si != UNMAPPED_SCC
                        && (strictly_shadowed_sccs.contains(si)
                            || cands_in_scc.get(&si).copied().unwrap_or(0) >= 2));
                if !shadowed {
                    return Some(val);
                }
            }
            return Some(candidates[0].1);
        }

        let unique_nominal_cids: Vec<ClassId> = seen_raw
            .iter()
            .copied()
            .filter(|c| matches!(self.class_type(*c), Some(StaticClassType::Nominal(_))))
            .collect();

        for &(cid, val) in candidates {
            let Some(st) = self.class_type(cid) else {
                return Some(val);
            };
            match st {
                StaticClassType::Nominal(_) => {
                    let si = self.class_to_scc[cid.index()];
                    let nom_shadowed = (self.is_object_root(cid) && distinct_object_sub_cands >= 2)
                        || (si != UNMAPPED_SCC
                            && (strictly_shadowed_sccs.contains(si)
                                || cands_in_scc.get(&si).copied().unwrap_or(0) >= 2));
                    if nom_shadowed {
                        continue;
                    }
                    let non_nom_shadowed = non_nominal_cids
                        .iter()
                        .any(|&other| other != cid && self.is_class_subtype(other, cid, variance));
                    if !non_nom_shadowed {
                        return Some(val);
                    }
                }
                StaticClassType::FixedArray { .. }
                | StaticClassType::PrimitiveReflect(_)
                | StaticClassType::Union { .. } => {
                    let shadowed = non_nominal_cids
                        .iter()
                        .chain(unique_nominal_cids.iter())
                        .any(|&other| other != cid && self.is_class_subtype(other, cid, variance));
                    if !shadowed {
                        return Some(val);
                    }
                }
            }
        }

        Some(candidates[0].1)
    }

    /// Filter `candidates` down to all maximally-specific entries (removing any
    /// `(cid, val)` for which another candidate `(other_cid, _)` is a strict
    /// subtype: `other_cid <: cid && !(cid <: other_cid)`), preserving original
    /// encounter order (`N20`, `#146`).
    ///
    /// Uses a single `O(V_anc + E_anc)` upward walk over the condensed nominal
    /// SCC DAG when `candidates.len() > 8` so sibling interface merges never
    /// incur quadratic pairwise `LargeDag` subtype traversals.
    #[must_use]
    pub fn retain_maximally_specific_candidates<T: Copy>(
        &self,
        candidates: &[(ClassId, T)],
        variance: ArrayVariance,
    ) -> Vec<(ClassId, T)> {
        match candidates {
            [] => return Vec::new(),
            [single] => return vec![*single],
            _ if candidates.len() <= 8 => {
                return candidates
                    .iter()
                    .copied()
                    .filter(|&(cid, _)| {
                        !candidates.iter().any(|&(other_cid, _)| {
                            other_cid != cid
                                && self.is_class_subtype(other_cid, cid, variance)
                                && !self.is_class_subtype(cid, other_cid, variance)
                        })
                    })
                    .collect();
            }
            _ => {}
        }

        let mut seen_canon = HybridBitSet::new();
        let mut seen_non_obj_sccs = HybridBitSet::new();
        let mut non_obj_nom_sccs: Vec<u32> = Vec::new();
        let mut unique_nominal_cids: Vec<ClassId> = Vec::new();
        let mut has_fixed_array = false;
        let mut fixed_array_cids: Vec<ClassId> = Vec::new();
        let mut union_cids: Vec<ClassId> = Vec::new();
        let mut non_nominal_cids: Vec<ClassId> = Vec::new();

        for &(cid, _) in candidates {
            let Some(&canon) = self.canon_class.get(cid.index()) else {
                continue;
            };
            if !seen_canon.insert(canon.raw()) {
                continue;
            }
            match &self.effective_types[canon.index()] {
                StaticClassType::Nominal(role) => {
                    unique_nominal_cids.push(canon);
                    if *role != StaticNominalRole::ObjectRoot {
                        let si = self.class_to_scc[canon.index()];
                        if si != UNMAPPED_SCC && seen_non_obj_sccs.insert(si) {
                            non_obj_nom_sccs.push(si);
                        }
                    }
                }
                StaticClassType::FixedArray { .. } => {
                    has_fixed_array = true;
                    fixed_array_cids.push(canon);
                    non_nominal_cids.push(canon);
                }
                StaticClassType::Union { .. } => {
                    union_cids.push(canon);
                    non_nominal_cids.push(canon);
                }
                StaticClassType::PrimitiveReflect(_) => {
                    non_nominal_cids.push(canon);
                }
            }
        }

        let strictly_shadowed_sccs = self.strict_proper_ancestor_sccs(&non_obj_nom_sccs);

        let is_obj_root_shadowed_by_nom_or_arr = |canon_obj: ClassId| -> bool {
            if has_fixed_array {
                return true;
            }
            let scc_obj = self
                .class_to_scc
                .get(canon_obj.index())
                .copied()
                .unwrap_or(UNMAPPED_SCC);
            if scc_obj == UNMAPPED_SCC {
                return !non_obj_nom_sccs.is_empty();
            }
            let obj_idx = scc_obj as usize;
            let obj_has_parents = obj_idx + 1 < self.dag_offsets.len()
                && self.dag_offsets[obj_idx] < self.dag_offsets[obj_idx + 1];
            if !obj_has_parents {
                return non_obj_nom_sccs.iter().any(|&s| s != scc_obj);
            }
            non_obj_nom_sccs.iter().any(|&s| {
                s != scc_obj
                    && !(scc_obj > s
                        && self.nominal_reach.reaches_strict(
                            obj_idx,
                            s as usize,
                            &self.dag_offsets,
                            &self.dag_targets,
                        ))
            })
        };

        if non_nominal_cids.is_empty() {
            let mut out = Vec::with_capacity(candidates.len());
            for &(cid, val) in candidates {
                let Some(&canon) = self.canon_class.get(cid.index()) else {
                    out.push((cid, val));
                    continue;
                };
                let shadowed = if self.is_object_root(canon) {
                    is_obj_root_shadowed_by_nom_or_arr(canon)
                } else {
                    let si = self.class_to_scc[canon.index()];
                    si != UNMAPPED_SCC && strictly_shadowed_sccs.contains(si)
                };
                if !shadowed {
                    out.push((cid, val));
                }
            }
            return out;
        }

        let mut union_seed_sccs: Vec<u32> = Vec::new();
        let mut has_unfiltered_union = false;
        for &u_cid in &union_cids {
            match self.flatten_left_union_arms(&Ty::Static(StaticTy::Reference(u_cid))) {
                FlattenedLeftUnion::Valid {
                    nom_sccs,
                    non_nom_distinct_count,
                    ..
                } => {
                    if non_nom_distinct_count == 0 {
                        if let Some(&s0) = nom_sccs.first() {
                            union_seed_sccs.push(s0);
                        } else {
                            has_unfiltered_union = true;
                        }
                    }
                }
                FlattenedLeftUnion::MalformedOrComplex => {
                    has_unfiltered_union = true;
                }
            }
        }
        let union_possible_sup_sccs = self.upward_nominal_scc_cone(&union_seed_sccs);

        let mut cov_arr_shadowed_by_dim: DetHashMap<u32, HybridBitSet> = DetHashMap::default();
        let mut other_arr_or_union_cids: Vec<ClassId> = union_cids.clone();
        let use_collective_arrays = fixed_array_cids.len() > 8;
        if use_collective_arrays {
            let mut dim_nom_seeds: DetHashMap<u32, Vec<u32>> = DetHashMap::default();
            let mut active_dims: Vec<u32> = Vec::new();
            for &arr_cid in &fixed_array_cids {
                if let Some((d, leaf_scc)) = self.non_obj_nominal_leaf_array_info(arr_cid) {
                    if variance == ArrayVariance::Covariant {
                        let entry = dim_nom_seeds.entry(d).or_insert_with(|| {
                            active_dims.push(d);
                            Vec::new()
                        });
                        entry.push(leaf_scc);
                    }
                } else if !self.is_obj_nominal_or_scalar_leaf_array(arr_cid) {
                    other_arr_or_union_cids.push(arr_cid);
                }
            }
            for d in active_dims {
                if let Some(seeds) = dim_nom_seeds.get(&d) {
                    cov_arr_shadowed_by_dim.insert(d, self.strict_proper_ancestor_sccs(seeds));
                }
            }
        }

        let mut right_cache = RightUnionQueryCache::default();
        let mut canon_shadowed: DetHashMap<ClassId, bool> =
            det_hash_map_with_capacity(unique_nominal_cids.len() + non_nominal_cids.len());
        let mut out = Vec::with_capacity(candidates.len());

        for &(cid, val) in candidates {
            let Some(&canon) = self.canon_class.get(cid.index()) else {
                out.push((cid, val));
                continue;
            };
            let shadowed = if let Some(&cached) = canon_shadowed.get(&canon) {
                cached
            } else {
                let is_shad = match &self.effective_types[canon.index()] {
                    StaticClassType::Nominal(role) => {
                        if *role == StaticNominalRole::ObjectRoot {
                            is_obj_root_shadowed_by_nom_or_arr(canon)
                                || union_cids.iter().any(|&u_cid| {
                                    u_cid != canon
                                        && self.is_strict_sub_cached(
                                            u_cid,
                                            canon,
                                            variance,
                                            &mut right_cache,
                                        )
                                })
                        } else {
                            let si = self.class_to_scc[canon.index()];
                            (si != UNMAPPED_SCC && strictly_shadowed_sccs.contains(si))
                                || ((has_unfiltered_union
                                    || (si != UNMAPPED_SCC
                                        && union_possible_sup_sccs.contains(si)))
                                    && union_cids.iter().any(|&u_cid| {
                                        u_cid != canon
                                            && self.is_strict_sub_cached(
                                                u_cid,
                                                canon,
                                                variance,
                                                &mut right_cache,
                                            )
                                    }))
                        }
                    }
                    StaticClassType::PrimitiveReflect(_) => union_cids.iter().any(|&u_cid| {
                        self.is_strict_sub_cached(u_cid, canon, variance, &mut right_cache)
                    }),
                    StaticClassType::FixedArray { .. } => {
                        if use_collective_arrays
                            && let Some((d, leaf_scc)) = self.non_obj_nominal_leaf_array_info(canon)
                        {
                            let arr_nom_shad = variance == ArrayVariance::Covariant
                                && cov_arr_shadowed_by_dim
                                    .get(&d)
                                    .is_some_and(|bs| bs.contains(leaf_scc));
                            arr_nom_shad
                                || other_arr_or_union_cids.iter().any(|&other| {
                                    other != canon
                                        && self.is_strict_sub_cached(
                                            other,
                                            canon,
                                            variance,
                                            &mut right_cache,
                                        )
                                })
                        } else {
                            non_nominal_cids.iter().any(|&other| {
                                other != canon
                                    && self.is_strict_sub_cached(
                                        other,
                                        canon,
                                        variance,
                                        &mut right_cache,
                                    )
                            })
                        }
                    }
                    StaticClassType::Union { .. } => non_nominal_cids
                        .iter()
                        .chain(unique_nominal_cids.iter())
                        .any(|&other| {
                            other != canon
                                && self.is_strict_sub_cached(
                                    other,
                                    canon,
                                    variance,
                                    &mut right_cache,
                                )
                        }),
                };
                canon_shadowed.insert(canon, is_shad);
                is_shad
            };
            if !shadowed {
                out.push((cid, val));
            }
        }

        out
    }

    /// Mark every nominal SCC strictly reachable via `>= 1` supertype DAG edge
    /// (`sub_scc ->+ sup_scc`) from any SCC in `seed_sccs` in a single
    /// `O(V_anc + E_anc)` upward walk with zero recursion (`#146`).
    fn strict_proper_ancestor_sccs(&self, seed_sccs: &[u32]) -> HybridBitSet {
        let mut strictly_shadowed = HybridBitSet::new();
        if seed_sccs.is_empty() || self.dag_offsets.is_empty() {
            return strictly_shadowed;
        }
        let mut worklist: Vec<u32> = Vec::new();
        for &si_u32 in seed_sccs {
            let si = si_u32 as usize;
            if si + 1 >= self.dag_offsets.len() {
                continue;
            }
            let ds = self.dag_offsets[si] as usize;
            let de = self.dag_offsets[si + 1] as usize;
            for &parent_si in &self.dag_targets[ds..de] {
                if parent_si != si_u32 && strictly_shadowed.insert(parent_si) {
                    worklist.push(parent_si);
                }
            }
        }
        while let Some(cur_u32) = worklist.pop() {
            let cur = cur_u32 as usize;
            if cur + 1 >= self.dag_offsets.len() {
                continue;
            }
            let ds = self.dag_offsets[cur] as usize;
            let de = self.dag_offsets[cur + 1] as usize;
            for &parent_si in &self.dag_targets[ds..de] {
                if strictly_shadowed.insert(parent_si) {
                    worklist.push(parent_si);
                }
            }
        }
        strictly_shadowed
    }

    /// Mark every nominal SCC reachable via `>= 0` supertype DAG edges from
    /// `seed_sccs` in a single `O(V_anc + E_anc)` upward walk with zero recursion.
    fn upward_nominal_scc_cone(&self, seed_sccs: &[u32]) -> HybridBitSet {
        let mut cone = HybridBitSet::new();
        if seed_sccs.is_empty() {
            return cone;
        }
        let mut worklist: Vec<u32> = Vec::with_capacity(seed_sccs.len());
        for &si in seed_sccs {
            if si != UNMAPPED_SCC && cone.insert(si) {
                worklist.push(si);
            }
        }
        if self.dag_offsets.is_empty() {
            return cone;
        }
        while let Some(cur_u32) = worklist.pop() {
            let cur = cur_u32 as usize;
            if cur + 1 >= self.dag_offsets.len() {
                continue;
            }
            let ds = self.dag_offsets[cur] as usize;
            let de = self.dag_offsets[cur + 1] as usize;
            for &parent_si in &self.dag_targets[ds..de] {
                if cone.insert(parent_si) {
                    worklist.push(parent_si);
                }
            }
        }
        cone
    }

    #[inline]
    fn non_obj_nominal_leaf_array_info(&self, canon_arr: ClassId) -> Option<(u32, u32)> {
        if self
            .invalid_type_payload
            .get(canon_arr.index())
            .copied()
            .unwrap_or(true)
        {
            return None;
        }
        let (d, Ty::Static(StaticTy::Reference(raw_leaf))) = self.peeled_fixed_array(canon_arr)?
        else {
            return None;
        };
        let canon_leaf = *self.canon_class.get(raw_leaf.index())?;
        match self.effective_types.get(canon_leaf.index())? {
            StaticClassType::Nominal(role) if *role != StaticNominalRole::ObjectRoot => {
                let scc = self
                    .class_to_scc
                    .get(canon_leaf.index())
                    .copied()
                    .unwrap_or(UNMAPPED_SCC);
                (scc != UNMAPPED_SCC).then_some((d, scc))
            }
            _ => None,
        }
    }

    #[inline]
    fn is_obj_nominal_or_scalar_leaf_array(&self, canon_arr: ClassId) -> bool {
        if self
            .invalid_type_payload
            .get(canon_arr.index())
            .copied()
            .unwrap_or(true)
        {
            return false;
        }
        let Some((_, leaf)) = self.peeled_fixed_array(canon_arr) else {
            return false;
        };
        match leaf {
            Ty::Any | Ty::DynPrim(_) => true,
            Ty::Static(StaticTy::Reference(raw_leaf)) => self
                .canon_class
                .get(raw_leaf.index())
                .and_then(|c| self.effective_types.get(c.index()))
                .is_some_and(|st| {
                    matches!(
                        st,
                        StaticClassType::Nominal(_) | StaticClassType::PrimitiveReflect(_)
                    )
                }),
            Ty::Static(prim) => !matches!(prim, StaticTy::Void),
            Ty::Never | Ty::Unknown | Ty::Union(_) => false,
        }
    }

    #[inline]
    fn is_strict_sub_cached(
        &self,
        sub: ClassId,
        sup: ClassId,
        variance: ArrayVariance,
        right_cache: &mut RightUnionQueryCache,
    ) -> bool {
        self.eval_subtype_with_right_cache(
            SubNode::Class(sub),
            SubNode::Class(sup),
            variance,
            right_cache,
            #[cfg(test)]
            None,
        ) && !self.eval_subtype_with_right_cache(
            SubNode::Class(sup),
            SubNode::Class(sub),
            variance,
            right_cache,
            #[cfg(test)]
            None,
        )
    }

    /// Return a boolean mask of length `candidates.len()` where entry `i` is `true`
    /// iff `self.is_class_subtype(candidates[i], sup, variance)` holds, sharing a
    /// single `O(V_cone + E_cone)` downward traversal when `sup` is a nominal or
    /// union class on large hierarchies.
    #[must_use]
    pub fn filter_class_subtypes_of(
        &self,
        candidates: &[ClassId],
        sup: ClassId,
        variance: ArrayVariance,
    ) -> Vec<bool> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let Some(&c_sup) = self.canon_class.get(sup.index()) else {
            return vec![false; candidates.len()];
        };
        if candidates.len() <= 8 {
            return candidates
                .iter()
                .map(|&cand| self.is_class_subtype(cand, c_sup, variance))
                .collect();
        }

        match &self.effective_types[c_sup.index()] {
            StaticClassType::Nominal(StaticNominalRole::ObjectRoot) => candidates
                .iter()
                .map(|&cand| {
                    let Some(st) = self.class_type(cand) else {
                        return false;
                    };
                    match st {
                        StaticClassType::Nominal(_) | StaticClassType::FixedArray { .. } => true,
                        StaticClassType::PrimitiveReflect(_) => false,
                        StaticClassType::Union { .. } => {
                            self.is_class_subtype(cand, c_sup, variance)
                        }
                    }
                })
                .collect(),
            StaticClassType::Nominal(_) => match &self.nominal_reach {
                NominalReachability::BitMatrix { .. } => candidates
                    .iter()
                    .map(|&cand| self.is_class_subtype(cand, c_sup, variance))
                    .collect(),
                NominalReachability::LargeDag { .. } => {
                    let scc_sup = self
                        .class_to_scc
                        .get(c_sup.index())
                        .copied()
                        .unwrap_or(UNMAPPED_SCC);
                    if scc_sup == UNMAPPED_SCC {
                        return vec![false; candidates.len()];
                    }
                    let cone = self.downward_nominal_scc_cone(&[scc_sup]);
                    let mut right_cache = RightUnionQueryCache::default();
                    let mut out = Vec::with_capacity(candidates.len());
                    for &cand in candidates {
                        let Some(&c_sub) = self.canon_class.get(cand.index()) else {
                            out.push(false);
                            continue;
                        };
                        let holds = match &self.effective_types[c_sub.index()] {
                            StaticClassType::Nominal(_) => {
                                let scc_sub = self
                                    .class_to_scc
                                    .get(c_sub.index())
                                    .copied()
                                    .unwrap_or(UNMAPPED_SCC);
                                scc_sub != UNMAPPED_SCC && cone.contains(scc_sub)
                            }
                            StaticClassType::FixedArray { .. }
                            | StaticClassType::PrimitiveReflect(_) => false,
                            StaticClassType::Union { .. } => self.eval_subtype_with_right_cache(
                                SubNode::Class(c_sub),
                                SubNode::Class(c_sup),
                                variance,
                                &mut right_cache,
                                #[cfg(test)]
                                None,
                            ),
                        };
                        out.push(holds);
                    }
                    out
                }
            },
            StaticClassType::Union { .. }
            | StaticClassType::FixedArray { .. }
            | StaticClassType::PrimitiveReflect(_) => {
                let mut right_cache = RightUnionQueryCache::default();
                candidates
                    .iter()
                    .map(|&cand| {
                        self.eval_subtype_with_right_cache(
                            SubNode::Class(cand),
                            SubNode::Class(c_sup),
                            variance,
                            &mut right_cache,
                            #[cfg(test)]
                            None,
                        )
                    })
                    .collect()
            }
        }
    }

    /// Cycle-safe static class/descriptor subtyping (`sub <: sup`) under
    /// `array_variance`, handling `Union`s (`forall` on left, `exists` on
    /// right), `ObjectRoot` as universal supertype of all nominal classes
    /// (including `std.core.Null`) and `FixedArray`s, `FixedArray` variance,
    /// and nominal inheritance without recursion.
    #[must_use]
    pub fn is_class_subtype(
        &self,
        sub: ClassId,
        sup: ClassId,
        array_variance: ArrayVariance,
    ) -> bool {
        self.eval_subtype_iterative(SubNode::Class(sub), SubNode::Class(sup), array_variance)
    }

    /// Cycle-safe [`Ty`] subtyping (`sub <: sup`) under `array_variance`,
    /// extending [`Self::is_class_subtype`] across [`Ty::Never`], [`Ty::Any`],
    /// scalar [`Ty::Static`] primitives, [`StaticTy::Reference`], and
    /// [`Ty::Union`] without recursion.
    #[must_use]
    pub fn is_ty_subtype(&self, sub: &Ty, sup: &Ty, array_variance: ArrayVariance) -> bool {
        self.eval_subtype_iterative(SubNode::from_ty(sub), SubNode::from_ty(sup), array_variance)
    }

    #[inline]
    fn is_class_union(&self, node: SubNode<'_>) -> bool {
        let SubNode::Class(raw) = node else {
            return false;
        };
        let Some(&c) = self.canon_class.get(raw.index()) else {
            return false;
        };
        matches!(
            self.effective_types.get(c.index()),
            Some(StaticClassType::Union { .. })
        )
    }

    #[inline]
    fn is_ty_union(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Union(_) => true,
            Ty::Static(StaticTy::Reference(raw)) => self
                .canon_class
                .get(raw.index())
                .is_some_and(|c| self.union_members(*c).is_some()),
            _ => false,
        }
    }

    fn eval_non_union_non_array_leaf_pair(
        &self,
        sub: SubNode<'_>,
        sup: SubNode<'_>,
    ) -> Option<bool> {
        if let SubNode::Class(raw) = sub
            && raw.index() >= self.canon_class.len()
        {
            return Some(false);
        }
        if let SubNode::Class(raw) = sup
            && raw.index() >= self.canon_class.len()
        {
            return Some(false);
        }
        if matches!(sub, SubNode::Ty(Ty::Unknown)) || matches!(sup, SubNode::Ty(Ty::Unknown)) {
            return Some(false);
        }
        if matches!(sub, SubNode::Ty(Ty::Never)) {
            return Some(true);
        }
        if matches!(sup, SubNode::Ty(Ty::Any)) {
            return Some(!matches!(sub, SubNode::Ty(Ty::Static(StaticTy::Void))));
        }

        match (sub, sup) {
            (SubNode::Class(raw_sub), SubNode::Class(raw_sup)) => {
                let c_sub = self.canon_class[raw_sub.index()];
                let c_sup = self.canon_class[raw_sup.index()];
                if c_sub == c_sup {
                    return Some(true);
                }
                match (
                    &self.effective_types[c_sub.index()],
                    &self.effective_types[c_sup.index()],
                ) {
                    (
                        StaticClassType::Nominal(_) | StaticClassType::FixedArray { .. },
                        StaticClassType::Nominal(StaticNominalRole::ObjectRoot),
                    ) => Some(true),
                    (StaticClassType::Nominal(_), StaticClassType::Nominal(_)) => {
                        Some(self.is_nominal_subtype(c_sub, c_sup))
                    }
                    (StaticClassType::FixedArray { .. }, StaticClassType::FixedArray { .. }) => {
                        None
                    }
                    (
                        StaticClassType::PrimitiveReflect(a),
                        StaticClassType::PrimitiveReflect(b),
                    ) => Some(a == b),
                    _ => Some(false),
                }
            }
            (SubNode::Ty(Ty::Static(a)), SubNode::Ty(Ty::Static(b))) => Some(a == b),
            (SubNode::Ty(Ty::DynPrim(a)), SubNode::Ty(Ty::DynPrim(b))) => Some(a == b),
            _ => Some(false),
        }
    }

    /// Evaluate `(FixedArray, FixedArray)` in `O(1)` using precomputed
    /// `fixed_array_peeled` metadata whenever neither peeled leaf requires
    /// union decomposition (or when dimension mismatch refutes/proves the pair
    /// without union expansion).
    fn try_peeled_fixed_array_pair_leaf(
        &self,
        c_sub: ClassId,
        c_sup: ClassId,
        variance: ArrayVariance,
    ) -> Option<bool> {
        let (d_sub, leaf_sub) = self.peeled_fixed_array(c_sub)?;
        let (d_sup, leaf_sup) = self.peeled_fixed_array(c_sup)?;

        if d_sub == d_sup {
            if is_non_ref_static_ty(leaf_sub) || is_non_ref_static_ty(leaf_sup) {
                return Some(
                    leaf_sub == leaf_sup && !matches!(leaf_sub, Ty::Static(StaticTy::Void)),
                );
            }
            if self.is_ty_union(leaf_sub) || self.is_ty_union(leaf_sup) {
                return None;
            }
            let sub_node = SubNode::from_ty(leaf_sub);
            let sup_node = SubNode::from_ty(leaf_sup);
            return match variance {
                ArrayVariance::Covariant => {
                    self.eval_non_union_non_array_leaf_pair(sub_node, sup_node)
                }
                ArrayVariance::Invariant => {
                    let fwd = self.eval_non_union_non_array_leaf_pair(sub_node, sup_node)?;
                    if !fwd {
                        return Some(false);
                    }
                    self.eval_non_union_non_array_leaf_pair(sup_node, sub_node)
                }
            };
        }

        if d_sub > d_sup {
            if is_non_ref_static_ty(leaf_sup) {
                return Some(false);
            }
            if matches!(leaf_sup, Ty::Any) {
                return Some(variance == ArrayVariance::Covariant);
            }
            if let Ty::Static(StaticTy::Reference(raw_r)) = leaf_sup {
                let Some(&cr) = self.canon_class.get(raw_r.index()) else {
                    return Some(false);
                };
                return match &self.effective_types[cr.index()] {
                    StaticClassType::Nominal(role) => Some(
                        variance == ArrayVariance::Covariant
                            && *role == StaticNominalRole::ObjectRoot,
                    ),
                    StaticClassType::Union { .. } => None,
                    StaticClassType::FixedArray { .. } | StaticClassType::PrimitiveReflect(_) => {
                        Some(false)
                    }
                };
            }
            return (!matches!(leaf_sup, Ty::Union(_))).then_some(false);
        }

        // `d_sub < d_sup`
        if is_non_ref_static_ty(leaf_sub) {
            return Some(false);
        }
        if matches!(leaf_sub, Ty::Never) {
            return Some(variance == ArrayVariance::Covariant);
        }
        if let Ty::Static(StaticTy::Reference(raw_l)) = leaf_sub {
            let Some(&cl) = self.canon_class.get(raw_l.index()) else {
                return Some(false);
            };
            return (!matches!(
                self.effective_types[cl.index()],
                StaticClassType::Union { .. }
            ))
            .then_some(false);
        }
        (!matches!(leaf_sub, Ty::Union(_))).then_some(false)
    }

    fn try_fast_leaf_subtype(
        &self,
        sub: SubNode<'_>,
        sup: SubNode<'_>,
        variance: ArrayVariance,
    ) -> Option<bool> {
        if let SubNode::Class(raw) = sub
            && raw.index() >= self.canon_class.len()
        {
            return Some(false);
        }
        if let SubNode::Class(raw) = sup
            && raw.index() >= self.canon_class.len()
        {
            return Some(false);
        }
        if matches!(sub, SubNode::Ty(Ty::Unknown)) || matches!(sup, SubNode::Ty(Ty::Unknown)) {
            return Some(false);
        }
        if matches!(sub, SubNode::Ty(Ty::Never)) {
            return Some(true);
        }
        if matches!(sup, SubNode::Ty(Ty::Any)) && !matches!(sub, SubNode::Ty(Ty::Union(_))) {
            return Some(!matches!(sub, SubNode::Ty(Ty::Static(StaticTy::Void))));
        }
        if matches!(sub, SubNode::Ty(Ty::Union(_)))
            || matches!(sup, SubNode::Ty(Ty::Union(_)))
            || self.is_class_union(sub)
            || self.is_class_union(sup)
        {
            return None;
        }

        if let (SubNode::Class(raw_sub), SubNode::Class(raw_sup)) = (sub, sup) {
            let c_sub = self.canon_class[raw_sub.index()];
            let c_sup = self.canon_class[raw_sup.index()];
            if c_sub == c_sup {
                return Some(true);
            }
            if matches!(
                (
                    &self.effective_types[c_sub.index()],
                    &self.effective_types[c_sup.index()]
                ),
                (
                    StaticClassType::FixedArray { .. },
                    StaticClassType::FixedArray { .. }
                )
            ) {
                return self.try_peeled_fixed_array_pair_leaf(c_sub, c_sup, variance);
            }
        }

        self.eval_non_union_non_array_leaf_pair(sub, sup)
    }

    /// Multi-source downward nominal SCC cone (`sup_scc -> sub_scc`) in strict
    /// `O(V_cone + E_cone)` time with zero recursion.
    fn downward_nominal_scc_cone(&self, seed_sccs: &[u32]) -> HybridBitSet {
        let mut covered = HybridBitSet::new();
        if self.rev_scc_offsets.is_empty() || seed_sccs.is_empty() {
            return covered;
        }
        let mut worklist: Vec<u32> = Vec::with_capacity(seed_sccs.len());
        for &scc in seed_sccs {
            if scc != UNMAPPED_SCC && covered.insert(scc) {
                worklist.push(scc);
            }
        }
        while let Some(cur) = worklist.pop() {
            let cur_idx = cur as usize;
            if cur_idx + 1 >= self.rev_scc_offsets.len() {
                continue;
            }
            let rs = self.rev_scc_offsets[cur_idx] as usize;
            let re = self.rev_scc_offsets[cur_idx + 1] as usize;
            for &sub_scc in &self.rev_scc_targets[rs..re] {
                if covered.insert(sub_scc) {
                    worklist.push(sub_scc);
                }
            }
        }
        covered
    }

    /// Build a [`NominalDimCone`] for canonical sorted `(direct_sccs,
    /// elem_union_sccs)` seeds in `O(V_cone + E_cone)` time with zero recursion.
    fn build_nominal_dim_cone(
        &self,
        direct_sccs: &[u32],
        elem_union_sccs: &[u32],
    ) -> NominalDimCone {
        let mut strict_below_direct = HybridBitSet::new();
        let mut max_direct_sccs: Vec<u32> = Vec::new();
        let mut worklist: Vec<u32> = Vec::new();

        if !self.rev_scc_offsets.is_empty() {
            for &s in direct_sccs {
                if strict_below_direct.contains(s) {
                    continue;
                }
                max_direct_sccs.push(s);
                let s_idx = s as usize;
                if s_idx + 1 < self.rev_scc_offsets.len() {
                    let rs = self.rev_scc_offsets[s_idx] as usize;
                    let re = self.rev_scc_offsets[s_idx + 1] as usize;
                    for &sub in &self.rev_scc_targets[rs..re] {
                        if sub != s && strict_below_direct.insert(sub) {
                            worklist.push(sub);
                        }
                    }
                }
                while let Some(cur) = worklist.pop() {
                    let c_idx = cur as usize;
                    if c_idx + 1 < self.rev_scc_offsets.len() {
                        let rs = self.rev_scc_offsets[c_idx] as usize;
                        let re = self.rev_scc_offsets[c_idx + 1] as usize;
                        for &sub in &self.rev_scc_targets[rs..re] {
                            if strict_below_direct.insert(sub) {
                                worklist.push(sub);
                            }
                        }
                    }
                }
            }
        }

        let mut all_nom_covered = strict_below_direct;
        for &s in &max_direct_sccs {
            all_nom_covered.insert(s);
        }
        if !elem_union_sccs.is_empty() && !self.rev_scc_offsets.is_empty() {
            for &s in elem_union_sccs {
                if all_nom_covered.insert(s) {
                    worklist.push(s);
                }
            }
            while let Some(cur) = worklist.pop() {
                let c_idx = cur as usize;
                if c_idx + 1 < self.rev_scc_offsets.len() {
                    let rs = self.rev_scc_offsets[c_idx] as usize;
                    let re = self.rev_scc_offsets[c_idx + 1] as usize;
                    for &sub in &self.rev_scc_targets[rs..re] {
                        if all_nom_covered.insert(sub) {
                            worklist.push(sub);
                        }
                    }
                }
            }
        }

        let direct_multi_arm = if max_direct_sccs.is_empty() {
            DirectMultiArmReach::Empty
        } else {
            match &self.nominal_reach {
                NominalReachability::BitMatrix { words_per_scc, .. } => {
                    let mut direct_max_words = vec![0u64; *words_per_scc];
                    for &s in &max_direct_sccs {
                        let w = (s as usize) >> 6;
                        if let Some(slot) = direct_max_words.get_mut(w) {
                            *slot |= 1u64 << (s & 63);
                        }
                    }
                    DirectMultiArmReach::SmallBitset {
                        direct_max_words: direct_max_words.into_boxed_slice(),
                    }
                }
                NominalReachability::LargeDag { .. } => {
                    let min_provider_scc = max_direct_sccs[0];
                    let mut max_providers_set: DetHashSet<u32> =
                        DetHashSet::with_capacity_and_hasher(
                            max_direct_sccs.len(),
                            Default::default(),
                        );
                    let mut providers_by_scc: DetHashMap<u32, Top2Providers> =
                        det_hash_map_with_capacity(max_direct_sccs.len().saturating_mul(2));
                    let mut prop_stack: Vec<u32> = Vec::with_capacity(max_direct_sccs.len());
                    for &s in &max_direct_sccs {
                        max_providers_set.insert(s);
                        providers_by_scc.insert(s, Top2Providers::single(s));
                        prop_stack.push(s);
                    }
                    while let Some(u) = prop_stack.pop() {
                        let Some(&u_prov) = providers_by_scc.get(&u) else {
                            continue;
                        };
                        let u_idx = u as usize;
                        if u_idx + 1 >= self.rev_scc_offsets.len() {
                            continue;
                        }
                        let rs = self.rev_scc_offsets[u_idx] as usize;
                        let re = self.rev_scc_offsets[u_idx + 1] as usize;
                        for &v in &self.rev_scc_targets[rs..re] {
                            let push_v = match providers_by_scc.get_mut(&v) {
                                Some(v_prov) => v_prov.merge_from(u_prov),
                                None => {
                                    providers_by_scc.insert(v, u_prov);
                                    true
                                }
                            };
                            if push_v {
                                prop_stack.push(v);
                            }
                        }
                    }
                    DirectMultiArmReach::LargeProviders {
                        min_provider_scc,
                        max_providers_set,
                        providers_by_scc,
                    }
                }
            }
        };

        NominalDimCone {
            all_nom_covered,
            direct_multi_arm,
        }
    }

    /// Return `true` iff at least one single direct nominal RHS array element
    /// SCC in `reach` covers every nominal SCC in `arm_sccs` (`arm_sccs.len() >= 2`).
    fn any_direct_nominal_covers_all(
        &self,
        reach: &DirectMultiArmReach,
        arm_sccs: &[u32],
        #[cfg(test)] step_counter: &mut usize,
    ) -> bool {
        match reach {
            DirectMultiArmReach::Empty => false,
            DirectMultiArmReach::SmallBitset { direct_max_words } => {
                let NominalReachability::BitMatrix {
                    words_per_scc,
                    bits,
                } = &self.nominal_reach
                else {
                    return false;
                };
                let wps = *words_per_scc;
                'word_loop: for (w, &seed_mask) in direct_max_words.iter().enumerate() {
                    if seed_mask == 0 {
                        continue;
                    }
                    let mut mask = seed_mask;
                    for &s_arm in arm_sccs {
                        let idx = (s_arm as usize) * wps + w;
                        mask &= bits.get(idx).copied().unwrap_or(0);
                        if mask == 0 {
                            continue 'word_loop;
                        }
                    }
                    return true;
                }
                false
            }
            DirectMultiArmReach::LargeProviders {
                min_provider_scc,
                max_providers_set,
                providers_by_scc,
            } => {
                let mut best_pivot: Option<Top2Providers> = None;
                for &s_arm in arm_sccs {
                    let Some(&prov) = providers_by_scc.get(&s_arm) else {
                        return false;
                    };
                    if !prov.overflow {
                        match best_pivot {
                            None => best_pivot = Some(prov),
                            Some(cur) if cur.p2 != UNMAPPED_SCC && prov.p2 == UNMAPPED_SCC => {
                                best_pivot = Some(prov);
                            }
                            _ => {}
                        }
                    }
                }

                if let Some(pivot) = best_pivot {
                    let provider_covers_arm = |cand: u32, s_arm: u32| -> bool {
                        let Some(&prov) = providers_by_scc.get(&s_arm) else {
                            return false;
                        };
                        if prov.p1 == cand || prov.p2 == cand {
                            return true;
                        }
                        if !prov.overflow {
                            return false;
                        }
                        s_arm == cand
                            || (s_arm > cand
                                && self.nominal_reach.reaches_strict(
                                    s_arm as usize,
                                    cand as usize,
                                    &self.dag_offsets,
                                    &self.dag_targets,
                                ))
                    };

                    if arm_sccs.iter().all(|&s| provider_covers_arm(pivot.p1, s)) {
                        return true;
                    }
                    if pivot.p2 != UNMAPPED_SCC
                        && arm_sccs.iter().all(|&s| provider_covers_arm(pivot.p2, s))
                    {
                        return true;
                    }
                    return false;
                }

                self.large_dag_overflow_common_provider(
                    *min_provider_scc,
                    max_providers_set,
                    providers_by_scc,
                    arm_sccs,
                    #[cfg(test)]
                    step_counter,
                )
            }
        }
    }

    /// Exact linear/near-linear common-provider check on `LargeDag` when every
    /// arm in `arm_sccs` has `>= 3` maximal direct nominal providers
    /// (`prov.overflow == true`, `#146`).
    ///
    /// Every node `u` in `providers_by_scc` already lies in the downward cone
    /// of `max_providers_set` (an antichain of maximal direct RHS providers),
    /// so by transitivity there exists a single `p in max_providers_set`
    /// covering all `arm_sccs` iff there exists any `u` in `providers_by_scc`
    /// that is a common ancestor of all deduplicated `arm_sccs` inside the
    /// upward subgraph `V_anc` truncated at `max_providers_set`.
    fn large_dag_overflow_common_provider(
        &self,
        min_provider_scc: u32,
        max_providers_set: &DetHashSet<u32>,
        providers_by_scc: &DetHashMap<u32, Top2Providers>,
        arm_sccs: &[u32],
        #[cfg(test)] step_counter: &mut usize,
    ) -> bool {
        let mut uniq_arms: Vec<u32> = arm_sccs.to_vec();
        uniq_arms.sort_unstable_by(|a, b| b.cmp(a));
        uniq_arms.dedup();
        let k = uniq_arms.len();
        if k <= 1 {
            return uniq_arms
                .first()
                .is_some_and(|s| providers_by_scc.contains_key(s));
        }

        // Extract upward reachable subgraph `V_anc` inside `NominalDimCone` in
        // one multi-source walk (`O(|V_anc| + |E_anc|)`), stopping expansion
        // above maximal providers in `max_providers_set`.
        let mut v_anc: Vec<u32> = Vec::with_capacity(k.saturating_mul(2));
        let mut visited: DetHashSet<u32> =
            DetHashSet::with_capacity_and_hasher(k.saturating_mul(2), Default::default());
        let mut up_stack: Vec<u32> = Vec::with_capacity(k);
        let mut raw_edges: Vec<(u32, u32)> = Vec::with_capacity(k.saturating_mul(2));

        for &s in &uniq_arms {
            if !providers_by_scc.contains_key(&s) {
                return false;
            }
            if visited.insert(s) {
                v_anc.push(s);
                up_stack.push(s);
            }
        }

        while let Some(u) = up_stack.pop() {
            if max_providers_set.contains(&u) {
                continue;
            }
            let u_idx = u as usize;
            if u_idx + 1 >= self.dag_offsets.len() {
                continue;
            }
            let ds = self.dag_offsets[u_idx] as usize;
            let de = self.dag_offsets[u_idx + 1] as usize;
            for &p in &self.dag_targets[ds..de] {
                #[cfg(test)]
                {
                    *step_counter = step_counter.saturating_add(1);
                }
                if p < min_provider_scc {
                    continue;
                }
                if visited.contains(&p) {
                    raw_edges.push((u, p));
                } else if providers_by_scc.contains_key(&p) {
                    visited.insert(p);
                    v_anc.push(p);
                    up_stack.push(p);
                    raw_edges.push((u, p));
                }
            }
        }
        drop(visited);

        // Sort `V_anc` descending so every subtype `u` precedes its ancestors `v` (`u < v`).
        v_anc.sort_unstable_by(|a, b| b.cmp(a));
        let n_anc = v_anc.len();
        let mut scc_to_local: DetHashMap<u32, u32> = det_hash_map_with_capacity(n_anc);
        for (idx, &scc) in v_anc.iter().enumerate() {
            scc_to_local.insert(scc, idx as u32);
        }

        let mut fwd_offsets = vec![0u32; n_anc + 1];
        let mut total_in_deg = vec![0u32; n_anc];
        let mut only_pred = vec![0u32; n_anc];
        let mut mapped_edges: Vec<(u32, u32)> = Vec::with_capacity(raw_edges.len());
        for &(u_scc, v_scc) in &raw_edges {
            let Some(&u) = scc_to_local.get(&u_scc) else {
                continue;
            };
            let Some(&v) = scc_to_local.get(&v_scc) else {
                continue;
            };
            debug_assert!(u < v);
            fwd_offsets[u as usize + 1] += 1;
            total_in_deg[v as usize] += 1;
            only_pred[v as usize] = u;
            mapped_edges.push((u, v));
        }
        drop(raw_edges);

        for i in 1..=n_anc {
            fwd_offsets[i] += fwd_offsets[i - 1];
        }
        let mut fwd_write = fwd_offsets[..n_anc].to_vec();
        let mut fwd_targets = vec![0u32; mapped_edges.len()];
        for &(u, v) in &mapped_edges {
            let pos = fwd_write[u as usize] as usize;
            fwd_targets[pos] = v;
            fwd_write[u as usize] += 1;
        }
        drop(fwd_write);

        let mut is_arm = vec![false; n_anc];
        let mut arm_state = vec![ARM_STATE_NONE; n_anc];
        let mut arm_local_indices: Vec<u32> = Vec::with_capacity(k);
        for (arm_idx, &arm_scc) in uniq_arms.iter().enumerate() {
            let Some(&v_local) = scc_to_local.get(&arm_scc) else {
                return false;
            };
            let vi = v_local as usize;
            is_arm[vi] = true;
            arm_state[vi] = arm_idx as u32;
            arm_local_indices.push(v_local);
        }
        drop(scc_to_local);

        // Linear 3-state single-arm & degree-1 fan-out sink reduction (`O(|V_anc| + |E_anc|)`).
        for u in 0..n_anc {
            let st = arm_state[u];
            if st == ARM_STATE_NONE {
                continue;
            }
            let fs = fwd_offsets[u] as usize;
            let fe = fwd_offsets[u + 1] as usize;
            for &v in &fwd_targets[fs..fe] {
                #[cfg(test)]
                {
                    *step_counter = step_counter.saturating_add(1);
                }
                let vi = v as usize;
                arm_state[vi] = merge_single_or_multi_arm(arm_state[vi], st);
            }
        }

        let mut alive: Vec<bool> = arm_state.iter().map(|&st| st == ARM_STATE_MULTI).collect();
        drop(arm_state);

        let mut alive_out_deg = vec![0u32; n_anc];
        let mut peel_stack: Vec<u32> = Vec::new();
        for u in (0..n_anc).rev() {
            if !alive[u] {
                continue;
            }
            let fs = fwd_offsets[u] as usize;
            let fe = fwd_offsets[u + 1] as usize;
            let mut out_cnt = 0u32;
            for &v in &fwd_targets[fs..fe] {
                if alive[v as usize] {
                    out_cnt += 1;
                }
            }
            alive_out_deg[u] = out_cnt;
            if !is_arm[u] && total_in_deg[u] == 1 && out_cnt == 0 {
                peel_stack.push(u as u32);
            }
        }

        while let Some(v_u32) = peel_stack.pop() {
            let v = v_u32 as usize;
            if !alive[v] {
                continue;
            }
            #[cfg(test)]
            {
                *step_counter = step_counter.saturating_add(1);
            }
            alive[v] = false;
            let u = only_pred[v] as usize;
            if alive[u] {
                alive_out_deg[u] = alive_out_deg[u].saturating_sub(1);
                if !is_arm[u] && total_in_deg[u] == 1 && alive_out_deg[u] == 0 {
                    peel_stack.push(u as u32);
                }
            }
        }

        let core_nodes: Vec<u32> = alive
            .iter()
            .enumerate()
            .filter_map(|(idx, &is_alive)| is_alive.then_some(idx as u32))
            .collect();
        if core_nodes.is_empty() {
            return false;
        }

        if core_nodes.len() <= 2 {
            let mut rev_offsets = vec![0u32; n_anc + 1];
            for (v, &in_d) in total_in_deg.iter().enumerate() {
                rev_offsets[v + 1] = rev_offsets[v] + in_d;
            }
            let mut rev_write = rev_offsets[..n_anc].to_vec();
            let mut rev_targets = vec![0u32; mapped_edges.len()];
            for &(u, v) in &mapped_edges {
                let pos = rev_write[v as usize] as usize;
                rev_targets[pos] = u;
                rev_write[v as usize] += 1;
            }

            let mut seen_stamp = vec![0u8; n_anc];
            let mut rev_stack: Vec<u32> = Vec::new();
            for (ti, &target) in core_nodes.iter().enumerate() {
                let stamp = (ti + 1) as u8;
                seen_stamp[target as usize] = stamp;
                rev_stack.clear();
                rev_stack.push(target);
                let mut reached_arms = 0usize;
                while let Some(cur_u32) = rev_stack.pop() {
                    let cur = cur_u32 as usize;
                    if is_arm[cur] {
                        reached_arms += 1;
                        if reached_arms == k {
                            return true;
                        }
                    }
                    let rs = rev_offsets[cur] as usize;
                    let re = rev_offsets[cur + 1] as usize;
                    for &pred in &rev_targets[rs..re] {
                        #[cfg(test)]
                        {
                            *step_counter = step_counter.saturating_add(1);
                        }
                        let pi = pred as usize;
                        if seen_stamp[pi] != stamp {
                            seen_stamp[pi] = stamp;
                            rev_stack.push(pred);
                        }
                    }
                }
            }
            return false;
        }
        drop(mapped_edges);

        // Bit-parallel 64-arm chunked topological OR over `core_nodes` (`core_nodes.len() > 2`).
        let mut still_common = vec![true; core_nodes.len()];
        let mut mask = vec![0u64; n_anc];
        for chunk in arm_local_indices.chunks(64) {
            mask.fill(0);
            for (bit, &arm_v) in chunk.iter().enumerate() {
                mask[arm_v as usize] |= 1u64 << bit;
            }
            for u in 0..n_anc {
                let m = mask[u];
                if m == 0 {
                    continue;
                }
                let fs = fwd_offsets[u] as usize;
                let fe = fwd_offsets[u + 1] as usize;
                for &v in &fwd_targets[fs..fe] {
                    #[cfg(test)]
                    {
                        *step_counter = step_counter.saturating_add(1);
                    }
                    mask[v as usize] |= m;
                }
            }
            let chunk_full = if chunk.len() == 64 {
                u64::MAX
            } else {
                (1u64 << chunk.len()) - 1
            };
            let mut any_remaining = false;
            for (ci, &core_v) in core_nodes.iter().enumerate() {
                if still_common[ci] {
                    if mask[core_v as usize] == chunk_full {
                        any_remaining = true;
                    } else {
                        still_common[ci] = false;
                    }
                }
            }
            if !any_remaining {
                return false;
            }
        }

        true
    }

    /// Lazily materialize and cache [`CovariantDimEntry`] for queried array
    /// dimension `d`, sharing [`Rc<NominalDimCone>`] across dimensions with
    /// identical canonical nominal root SCCs (`#146`).
    fn get_or_build_covariant_dim<'a>(
        &self,
        cone: &'a mut RightUnionCone,
        d: u32,
        cone_fallbacks: &mut Vec<Box<[ClassId]>>,
    ) -> Option<&'a CovariantDimEntry> {
        if !cone.built_cov_dims.contains_key(&d) {
            let mut seeds = cone.cov_dim_seeds.remove(&d)?;
            seeds.direct_nom_sccs.sort_unstable();
            seeds.direct_nom_sccs.dedup();
            seeds.elem_union_nom_sccs.sort_unstable();
            seeds.elem_union_nom_sccs.dedup();
            let key: SharedNomConeKey = (
                seeds.direct_nom_sccs.into_boxed_slice(),
                seeds.elem_union_nom_sccs.into_boxed_slice(),
            );
            let nom_cone = if let Some(existing) = cone.shared_nom_cones.get(&key) {
                Rc::clone(existing)
            } else {
                let built = Rc::new(self.build_nominal_dim_cone(&key.0, &key.1));
                cone.shared_nom_cones.insert(key, Rc::clone(&built));
                built
            };

            let union_query_fallback_slot = if seeds.union_leaf_arrays.is_empty() {
                cone.fallback_slot
            } else {
                let mut combined = seeds.union_leaf_arrays;
                if let Some(global_slot) = cone.fallback_slot {
                    for &fb_cid in &cone_fallbacks[global_slot] {
                        if seeds.union_leaf_seen.insert(fb_cid) {
                            combined.push(fb_cid);
                        }
                    }
                }
                let slot = cone_fallbacks.len();
                cone_fallbacks.push(combined.into_boxed_slice());
                Some(slot)
            };

            cone.built_cov_dims.insert(
                d,
                CovariantDimEntry {
                    nom_cone,
                    reflect_classes: seeds.reflect_classes,
                    scalar_mask: seeds.scalar_mask,
                    dyn_prim_mask: seeds.dyn_prim_mask,
                    union_query_fallback_slot,
                },
            );
        }
        cone.built_cov_dims.get(&d)
    }

    /// Iteratively flatten a left-hand array element union (`Ty::Union` or
    /// class-backed `StaticClassType::Union`) in `O(|U_sub|)` time with cycle
    /// guards.
    fn flatten_left_union_arms(&self, root_ty: &Ty) -> FlattenedLeftUnion {
        let mut visited_classes: DetHashSet<ClassId> = DetHashSet::default();
        let mut visited_inline: DetHashSet<(usize, usize)> = DetHashSet::default();
        let mut stack: Vec<(&[Ty], usize)> = Vec::new();

        match root_ty {
            Ty::Union(arms) => {
                if arms.is_empty() {
                    return FlattenedLeftUnion::Valid {
                        nom_sccs: Vec::new(),
                        single_reflect_cid: None,
                        single_dyn_prim: None,
                        non_nom_distinct_count: 0,
                        has_static_scalar: false,
                        all_subtype_of_object_root: true,
                        has_fixed_array_or_never: true,
                    };
                }
                visited_inline.insert((arms.as_ptr() as usize, arms.len()));
                stack.push((arms, 0));
            }
            Ty::Static(StaticTy::Reference(raw_c)) => {
                let Some(&c) = self.canon_class.get(raw_c.index()) else {
                    return FlattenedLeftUnion::MalformedOrComplex;
                };
                if self
                    .invalid_type_payload
                    .get(c.index())
                    .copied()
                    .unwrap_or(true)
                {
                    return FlattenedLeftUnion::MalformedOrComplex;
                }
                let Some(arms) = self.union_members(c) else {
                    return FlattenedLeftUnion::MalformedOrComplex;
                };
                if arms.is_empty() {
                    return FlattenedLeftUnion::MalformedOrComplex;
                }
                visited_classes.insert(c);
                stack.push((arms, 0));
            }
            _ => return FlattenedLeftUnion::MalformedOrComplex,
        }

        let mut nom_sccs: Vec<u32> = Vec::new();
        let mut nom_seen_large: Option<DetHashSet<u32>> = None;
        let mut reflect_seen: DetHashSet<ClassId> = DetHashSet::default();
        let mut single_reflect_cid: Option<ClassId> = None;
        let mut dyn_prim_mask_seen = 0u8;
        let mut single_dyn_prim: Option<DynPrim> = None;
        let mut scalar_mask_seen = 0u16;
        let mut saw_any = false;
        let mut non_nom_distinct_count = 0usize;
        let mut has_static_scalar = false;
        let mut all_subtype_of_object_root = true;
        let mut has_fixed_array_or_never = false;

        while let Some((slice_ref, idx_ref)) = stack.last_mut() {
            if *idx_ref >= slice_ref.len() {
                stack.pop();
                continue;
            }
            let arm = &slice_ref[*idx_ref];
            *idx_ref += 1;

            match arm {
                Ty::Never => {
                    has_fixed_array_or_never = true;
                }
                Ty::Static(StaticTy::Void) | Ty::Unknown => {
                    return FlattenedLeftUnion::MalformedOrComplex;
                }
                Ty::Any => {
                    all_subtype_of_object_root = false;
                    if !saw_any {
                        saw_any = true;
                        non_nom_distinct_count += 1;
                    }
                }
                Ty::Union(sub) => {
                    if sub.is_empty() {
                        has_fixed_array_or_never = true;
                    } else if !visited_inline.insert((sub.as_ptr() as usize, sub.len())) {
                        return FlattenedLeftUnion::MalformedOrComplex;
                    } else {
                        stack.push((sub, 0));
                    }
                }
                Ty::Static(StaticTy::Reference(raw_c)) => {
                    let Some(&c) = self.canon_class.get(raw_c.index()) else {
                        return FlattenedLeftUnion::MalformedOrComplex;
                    };
                    if self
                        .invalid_type_payload
                        .get(c.index())
                        .copied()
                        .unwrap_or(true)
                    {
                        return FlattenedLeftUnion::MalformedOrComplex;
                    }
                    match &self.effective_types[c.index()] {
                        StaticClassType::Union { members } => {
                            if members.is_empty() || !visited_classes.insert(c) {
                                return FlattenedLeftUnion::MalformedOrComplex;
                            }
                            stack.push((members, 0));
                        }
                        StaticClassType::Nominal(_) => {
                            let scc = self
                                .class_to_scc
                                .get(c.index())
                                .copied()
                                .unwrap_or(UNMAPPED_SCC);
                            if scc == UNMAPPED_SCC {
                                return FlattenedLeftUnion::MalformedOrComplex;
                            }
                            let is_new = if let Some(set) = &mut nom_seen_large {
                                set.insert(scc)
                            } else if nom_sccs.len() < 16 {
                                !nom_sccs.contains(&scc)
                            } else {
                                let mut set: DetHashSet<u32> = nom_sccs.iter().copied().collect();
                                let inserted = set.insert(scc);
                                nom_seen_large = Some(set);
                                inserted
                            };
                            if is_new {
                                nom_sccs.push(scc);
                            }
                        }
                        StaticClassType::FixedArray { .. } => {
                            has_fixed_array_or_never = true;
                            non_nom_distinct_count += 1;
                        }
                        StaticClassType::PrimitiveReflect(_) => {
                            all_subtype_of_object_root = false;
                            if reflect_seen.insert(c) {
                                single_reflect_cid = (reflect_seen.len() == 1).then_some(c);
                                non_nom_distinct_count += 1;
                            }
                        }
                    }
                }
                Ty::Static(prim) => {
                    let Some(sc) = StaticScalarTy::from_static_ty(*prim) else {
                        return FlattenedLeftUnion::MalformedOrComplex;
                    };
                    all_subtype_of_object_root = false;
                    has_static_scalar = true;
                    let bit = 1u16 << scalar_slot(sc);
                    if (scalar_mask_seen & bit) == 0 {
                        scalar_mask_seen |= bit;
                        non_nom_distinct_count += 1;
                    }
                }
                Ty::DynPrim(dp) => {
                    all_subtype_of_object_root = false;
                    let bit = 1u8 << dyn_prim_slot(*dp);
                    if (dyn_prim_mask_seen & bit) == 0 {
                        dyn_prim_mask_seen |= bit;
                        single_dyn_prim = (dyn_prim_mask_seen.count_ones() == 1).then_some(*dp);
                        non_nom_distinct_count += 1;
                    }
                }
            }
        }

        FlattenedLeftUnion::Valid {
            nom_sccs,
            single_reflect_cid,
            single_dyn_prim,
            non_nom_distinct_count,
            has_static_scalar,
            all_subtype_of_object_root,
            has_fixed_array_or_never,
        }
    }

    /// Build a collective `O(V_cone + E_cone)` right-hand union coverage cone
    /// for either a class-backed union (`initial_union_class = Some(c_sup)`) or
    /// an inline [`Ty::Union`] slice (`initial_union_class = None`) at most once
    /// per `(RightUnionId, var_tag)` within a query, deferring per-dimension
    /// `NominalDimCone` traversals lazily until that dimension is queried (`#146`).
    fn build_right_union_cone(
        &self,
        root_arms: &[Ty],
        initial_union_class: Option<ClassId>,
        variance: ArrayVariance,
        cone_fallbacks: &mut Vec<Box<[ClassId]>>,
    ) -> RightUnionCone {
        let mut scalar_mask = 0u16;
        let mut dyn_prim_mask = 0u8;
        let mut has_any = false;
        let mut has_void = false;
        let mut has_object_root = false;
        let mut has_invalid_reflect = false;
        let mut all_classes: DetHashSet<ClassId> = DetHashSet::default();
        let mut nom_seeds: Vec<u32> = Vec::new();
        let mut min_any_array_dim: Option<u32> = None;
        let mut min_obj_root_array_dim: Option<u32> = None;
        let mut per_dim_any_exact: DetHashSet<u32> = DetHashSet::default();
        let mut per_dim_inv_nominal_sccs: DetHashMap<u32, HybridBitSet> = DetHashMap::default();
        let mut per_dim_inv_reflect_classes: DetHashMap<u32, DetHashSet<ClassId>> =
            DetHashMap::default();
        let mut per_dim_inv_scalar_mask: DetHashMap<u32, u16> = DetHashMap::default();
        let mut per_dim_inv_dyn_prim_mask: DetHashMap<u32, u8> = DetHashMap::default();
        let mut cov_dim_seeds: DetHashMap<u32, CovariantDimSeeds> = DetHashMap::default();
        let mut fallback_arrays: Vec<ClassId> = Vec::new();
        let mut fallback_seen: DetHashSet<ClassId> = DetHashSet::default();

        if !root_arms.is_empty() {
            let mut visited_class_unions: DetHashSet<(ClassId, u32, bool)> = DetHashSet::default();
            let mut visited_inline_unions: DetHashSet<(usize, usize, u32, bool, bool)> =
                DetHashSet::default();
            if let Some(c_sup) = initial_union_class {
                all_classes.insert(c_sup);
                visited_class_unions.insert((c_sup, 0, false));
            } else {
                visited_inline_unions.insert((
                    root_arms.as_ptr() as usize,
                    root_arms.len(),
                    0,
                    false,
                    false,
                ));
            }

            let mut stack: Vec<RightConeScanTask<'_>> = vec![RightConeScanTask::Slice {
                arms: root_arms,
                base_dim: 0,
                crossed_union: false,
                in_immediate_union: false,
                outer_array_cid: None,
            }];

            while let Some(task) = stack.pop() {
                match task {
                    RightConeScanTask::Slice {
                        arms,
                        base_dim,
                        crossed_union,
                        in_immediate_union,
                        outer_array_cid,
                    } => {
                        if base_dim > 0 {
                            if let Some(outer_cid) = outer_array_cid {
                                for arm in arms {
                                    stack.push(RightConeScanTask::CovariantArrayLeaf {
                                        leaf_ty: arm,
                                        dim: base_dim,
                                        crossed_union,
                                        in_immediate_union,
                                        outer_array_cid: outer_cid,
                                    });
                                }
                            }
                            continue;
                        }

                        for arm in arms {
                            match arm {
                                Ty::Any => has_any = true,
                                Ty::Static(StaticTy::Void) => has_void = true,
                                Ty::Union(sub) if !sub.is_empty() => {
                                    if visited_inline_unions.insert((
                                        sub.as_ptr() as usize,
                                        sub.len(),
                                        0,
                                        false,
                                        false,
                                    )) {
                                        stack.push(RightConeScanTask::Slice {
                                            arms: sub,
                                            base_dim: 0,
                                            crossed_union: false,
                                            in_immediate_union: false,
                                            outer_array_cid: None,
                                        });
                                    }
                                }
                                Ty::Static(StaticTy::Reference(raw_cid)) => {
                                    let Some(&canon) = self.canon_class.get(raw_cid.index()) else {
                                        continue;
                                    };
                                    match &self.effective_types[canon.index()] {
                                        StaticClassType::Union { members } => {
                                            all_classes.insert(canon);
                                            if !members.is_empty()
                                                && visited_class_unions.insert((canon, 0, false))
                                            {
                                                stack.push(RightConeScanTask::Slice {
                                                    arms: members,
                                                    base_dim: 0,
                                                    crossed_union: false,
                                                    in_immediate_union: false,
                                                    outer_array_cid: None,
                                                });
                                            }
                                        }
                                        StaticClassType::Nominal(role) => {
                                            if all_classes.insert(canon) {
                                                if *role == StaticNominalRole::ObjectRoot {
                                                    has_object_root = true;
                                                }
                                                let scc = self
                                                    .class_to_scc
                                                    .get(canon.index())
                                                    .copied()
                                                    .unwrap_or(UNMAPPED_SCC);
                                                if scc != UNMAPPED_SCC {
                                                    nom_seeds.push(scc);
                                                }
                                            }
                                        }
                                        StaticClassType::PrimitiveReflect(_) => {
                                            all_classes.insert(canon);
                                            if self
                                                .invalid_type_payload
                                                .get(canon.index())
                                                .copied()
                                                .unwrap_or(true)
                                            {
                                                has_invalid_reflect = true;
                                            }
                                        }
                                        StaticClassType::FixedArray { .. } => {
                                            if !all_classes.insert(canon) {
                                                continue;
                                            }
                                            let is_bad = self
                                                .invalid_type_payload
                                                .get(canon.index())
                                                .copied()
                                                .unwrap_or(true);
                                            let Some((d, leaf_elem)) = (!is_bad)
                                                .then(|| self.peeled_fixed_array(canon))
                                                .flatten()
                                            else {
                                                if fallback_seen.insert(canon) {
                                                    fallback_arrays.push(canon);
                                                }
                                                continue;
                                            };
                                            match variance {
                                                ArrayVariance::Invariant => match leaf_elem {
                                                    Ty::Union(_) => {
                                                        if fallback_seen.insert(canon) {
                                                            fallback_arrays.push(canon);
                                                        }
                                                    }
                                                    Ty::Any => {
                                                        per_dim_any_exact.insert(d);
                                                    }
                                                    Ty::Static(StaticTy::Reference(raw_lc)) => {
                                                        let Some(&lc) =
                                                            self.canon_class.get(raw_lc.index())
                                                        else {
                                                            continue;
                                                        };
                                                        match &self.effective_types[lc.index()] {
                                                            StaticClassType::Union { .. }
                                                            | StaticClassType::FixedArray {
                                                                ..
                                                            } => {
                                                                if fallback_seen.insert(canon) {
                                                                    fallback_arrays.push(canon);
                                                                }
                                                            }
                                                            StaticClassType::Nominal(_) => {
                                                                let scc = self
                                                                    .class_to_scc
                                                                    .get(lc.index())
                                                                    .copied()
                                                                    .unwrap_or(UNMAPPED_SCC);
                                                                if scc != UNMAPPED_SCC {
                                                                    per_dim_inv_nominal_sccs
                                                                        .entry(d)
                                                                        .or_default()
                                                                        .insert(scc);
                                                                }
                                                            }
                                                            StaticClassType::PrimitiveReflect(
                                                                _,
                                                            ) => {
                                                                if self
                                                                    .invalid_type_payload
                                                                    .get(lc.index())
                                                                    .copied()
                                                                    .unwrap_or(true)
                                                                {
                                                                    if fallback_seen.insert(canon) {
                                                                        fallback_arrays.push(canon);
                                                                    }
                                                                } else {
                                                                    per_dim_inv_reflect_classes
                                                                        .entry(d)
                                                                        .or_default()
                                                                        .insert(lc);
                                                                }
                                                            }
                                                        }
                                                    }
                                                    Ty::Static(prim) => {
                                                        if let Some(sc) =
                                                            StaticScalarTy::from_static_ty(*prim)
                                                        {
                                                            *per_dim_inv_scalar_mask
                                                                .entry(d)
                                                                .or_insert(0) |=
                                                                1u16 << scalar_slot(sc);
                                                        }
                                                    }
                                                    Ty::DynPrim(dp) => {
                                                        *per_dim_inv_dyn_prim_mask
                                                            .entry(d)
                                                            .or_insert(0) |=
                                                            1u8 << dyn_prim_slot(*dp);
                                                    }
                                                    Ty::Never | Ty::Unknown => {}
                                                },
                                                ArrayVariance::Covariant => {
                                                    stack.push(
                                                        RightConeScanTask::CovariantArrayLeaf {
                                                            leaf_ty: leaf_elem,
                                                            dim: d,
                                                            crossed_union: false,
                                                            in_immediate_union: false,
                                                            outer_array_cid: canon,
                                                        },
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                                Ty::Static(prim) => {
                                    if let Some(sc) = StaticScalarTy::from_static_ty(*prim) {
                                        scalar_mask |= 1u16 << scalar_slot(sc);
                                    }
                                }
                                Ty::DynPrim(dp) => {
                                    dyn_prim_mask |= 1u8 << dyn_prim_slot(*dp);
                                }
                                Ty::Union(_) | Ty::Never | Ty::Unknown => {}
                            }
                        }
                    }
                    RightConeScanTask::CovariantArrayLeaf {
                        leaf_ty,
                        dim,
                        crossed_union,
                        in_immediate_union,
                        outer_array_cid,
                    } => match leaf_ty {
                        Ty::Any => {
                            min_any_array_dim =
                                Some(min_any_array_dim.map_or(dim, |cur| cur.min(dim)));
                        }
                        Ty::Static(StaticTy::Reference(raw_lc)) => {
                            let Some(&lc) = self.canon_class.get(raw_lc.index()) else {
                                continue;
                            };
                            match &self.effective_types[lc.index()] {
                                StaticClassType::Nominal(role) => {
                                    if *role == StaticNominalRole::ObjectRoot {
                                        min_obj_root_array_dim = Some(
                                            min_obj_root_array_dim.map_or(dim, |cur| cur.min(dim)),
                                        );
                                    }
                                    let scc = self
                                        .class_to_scc
                                        .get(lc.index())
                                        .copied()
                                        .unwrap_or(UNMAPPED_SCC);
                                    if scc != UNMAPPED_SCC {
                                        let seeds = cov_dim_seeds.entry(dim).or_default();
                                        if crossed_union {
                                            seeds.elem_union_nom_sccs.push(scc);
                                        } else {
                                            seeds.direct_nom_sccs.push(scc);
                                        }
                                    }
                                }
                                StaticClassType::PrimitiveReflect(_) => {
                                    if self
                                        .invalid_type_payload
                                        .get(lc.index())
                                        .copied()
                                        .unwrap_or(true)
                                    {
                                        if fallback_seen.insert(outer_array_cid) {
                                            fallback_arrays.push(outer_array_cid);
                                        }
                                    } else {
                                        cov_dim_seeds
                                            .entry(dim)
                                            .or_default()
                                            .reflect_classes
                                            .insert(lc);
                                    }
                                }
                                StaticClassType::Union { members } => {
                                    if !crossed_union {
                                        let seeds = cov_dim_seeds.entry(dim).or_default();
                                        if seeds.union_leaf_seen.insert(outer_array_cid) {
                                            seeds.union_leaf_arrays.push(outer_array_cid);
                                        }
                                    }
                                    if !members.is_empty()
                                        && visited_class_unions.insert((lc, dim, true))
                                    {
                                        stack.push(RightConeScanTask::Slice {
                                            arms: members,
                                            base_dim: dim,
                                            crossed_union: true,
                                            in_immediate_union: true,
                                            outer_array_cid: Some(outer_array_cid),
                                        });
                                    }
                                }
                                StaticClassType::FixedArray { .. } => {
                                    if crossed_union && fallback_seen.insert(outer_array_cid) {
                                        fallback_arrays.push(outer_array_cid);
                                    }
                                    let is_bad = self
                                        .invalid_type_payload
                                        .get(lc.index())
                                        .copied()
                                        .unwrap_or(true);
                                    if let Some((d_inner, inner_leaf)) =
                                        (!is_bad).then(|| self.peeled_fixed_array(lc)).flatten()
                                    {
                                        let total_dim = dim.saturating_add(d_inner);
                                        stack.push(RightConeScanTask::CovariantArrayLeaf {
                                            leaf_ty: inner_leaf,
                                            dim: total_dim,
                                            crossed_union,
                                            in_immediate_union: false,
                                            outer_array_cid,
                                        });
                                    } else if fallback_seen.insert(outer_array_cid) {
                                        fallback_arrays.push(outer_array_cid);
                                    }
                                }
                            }
                        }
                        Ty::Static(prim) => {
                            if !in_immediate_union
                                && let Some(sc) = StaticScalarTy::from_static_ty(*prim)
                            {
                                cov_dim_seeds.entry(dim).or_default().scalar_mask |=
                                    1u16 << scalar_slot(sc);
                            }
                        }
                        Ty::DynPrim(dp) => {
                            cov_dim_seeds.entry(dim).or_default().dyn_prim_mask |=
                                1u8 << dyn_prim_slot(*dp);
                        }
                        Ty::Union(sub) if !sub.is_empty() => {
                            if !crossed_union {
                                let seeds = cov_dim_seeds.entry(dim).or_default();
                                if seeds.union_leaf_seen.insert(outer_array_cid) {
                                    seeds.union_leaf_arrays.push(outer_array_cid);
                                }
                            }
                            if visited_inline_unions.insert((
                                sub.as_ptr() as usize,
                                sub.len(),
                                dim,
                                true,
                                true,
                            )) {
                                stack.push(RightConeScanTask::Slice {
                                    arms: sub,
                                    base_dim: dim,
                                    crossed_union: true,
                                    in_immediate_union: true,
                                    outer_array_cid: Some(outer_array_cid),
                                });
                            }
                        }
                        Ty::Union(_) | Ty::Never | Ty::Unknown => {}
                    },
                }
            }
        }

        let covered_nominal_sccs = self.downward_nominal_scc_cone(&nom_seeds);

        let fallback_slot = (!fallback_arrays.is_empty()).then(|| {
            let idx = cone_fallbacks.len();
            cone_fallbacks.push(fallback_arrays.into_boxed_slice());
            idx
        });

        RightUnionCone {
            scalar_mask,
            dyn_prim_mask,
            has_any,
            has_void,
            has_object_root,
            has_invalid_reflect,
            all_classes,
            covered_nominal_sccs,
            min_any_array_dim,
            min_obj_root_array_dim,
            per_dim_any_exact,
            per_dim_inv_nominal_sccs,
            per_dim_inv_reflect_classes,
            per_dim_inv_scalar_mask,
            per_dim_inv_dyn_prim_mask,
            cov_dim_seeds,
            built_cov_dims: DetHashMap::default(),
            shared_nom_cones: HashMap::new(),
            fallback_slot,
            #[cfg(test)]
            overflow_graph_steps: 0,
        }
    }

    fn eval_left_array_of_union_in_cone(
        &self,
        d: u32,
        leaf_sub: &Ty,
        variance: ArrayVariance,
        cone: &mut RightUnionCone,
        cone_fallbacks: &mut Vec<Box<[ClassId]>>,
    ) -> RightConeAnswer {
        let FlattenedLeftUnion::Valid {
            nom_sccs,
            single_reflect_cid,
            single_dyn_prim,
            non_nom_distinct_count,
            has_static_scalar,
            all_subtype_of_object_root,
            has_fixed_array_or_never,
        } = self.flatten_left_union_arms(leaf_sub)
        else {
            return RightConeAnswer::DeferToAllArms;
        };

        match variance {
            ArrayVariance::Invariant => {
                if has_fixed_array_or_never || non_nom_distinct_count > 0 || nom_sccs.is_empty() {
                    return RightConeAnswer::DeferToAllArms;
                }
                let s_top = nom_sccs.iter().copied().min().unwrap_or(UNMAPPED_SCC);
                if s_top != UNMAPPED_SCC
                    && cone
                        .per_dim_inv_nominal_sccs
                        .get(&d)
                        .is_some_and(|bs| bs.contains(s_top))
                    && nom_sccs.iter().all(|&s| {
                        s == s_top
                            || (s > s_top
                                && self.nominal_reach.reaches_strict(
                                    s as usize,
                                    s_top as usize,
                                    &self.dag_offsets,
                                    &self.dag_targets,
                                ))
                    })
                {
                    return RightConeAnswer::Exact(true);
                }
                RightConeAnswer::CheckFallbackArrays(cone.fallback_slot)
            }
            ArrayVariance::Covariant => {
                if cone.min_any_array_dim.is_some_and(|k| d >= k) {
                    return RightConeAnswer::Exact(true);
                }
                if all_subtype_of_object_root
                    && (!nom_sccs.is_empty() || has_fixed_array_or_never)
                    && cone.min_obj_root_array_dim.is_some_and(|k| d >= k)
                {
                    return RightConeAnswer::Exact(true);
                }
                if has_fixed_array_or_never {
                    return RightConeAnswer::DeferToAllArms;
                }

                let global_fb = cone.fallback_slot;
                let dim_entry = self.get_or_build_covariant_dim(cone, d, cone_fallbacks);
                let fb_slot = dim_entry.map_or(global_fb, |e| e.union_query_fallback_slot);

                if non_nom_distinct_count == 0 && !nom_sccs.is_empty() {
                    if let Some(entry) = dim_entry {
                        let covered = if nom_sccs.len() == 1 {
                            entry.nom_cone.all_nom_covered.contains(nom_sccs[0])
                        } else {
                            let nom_cone = Rc::clone(&entry.nom_cone);
                            self.any_direct_nominal_covers_all(
                                &nom_cone.direct_multi_arm,
                                &nom_sccs,
                                #[cfg(test)]
                                &mut cone.overflow_graph_steps,
                            )
                        };
                        if covered {
                            return RightConeAnswer::Exact(true);
                        }
                    }
                    return RightConeAnswer::CheckFallbackArrays(fb_slot);
                }

                if nom_sccs.is_empty() && non_nom_distinct_count == 1 && !has_static_scalar {
                    if let Some(rc) = single_reflect_cid
                        && dim_entry.is_some_and(|e| e.reflect_classes.contains(&rc))
                    {
                        return RightConeAnswer::Exact(true);
                    }
                    if let Some(dp) = single_dyn_prim
                        && dim_entry
                            .is_some_and(|e| (e.dyn_prim_mask & (1u8 << dyn_prim_slot(dp))) != 0)
                    {
                        return RightConeAnswer::Exact(true);
                    }
                }

                RightConeAnswer::CheckFallbackArrays(fb_slot)
            }
        }
    }

    fn eval_right_union_cone(
        &self,
        sub: SubNode<'_>,
        variance: ArrayVariance,
        cone: &mut RightUnionCone,
        cone_fallbacks: &mut Vec<Box<[ClassId]>>,
    ) -> RightConeAnswer {
        match sub {
            SubNode::Ty(Ty::Static(StaticTy::Void)) => RightConeAnswer::Exact(cone.has_void),
            SubNode::Ty(Ty::Static(prim)) => {
                if cone.has_any {
                    return RightConeAnswer::Exact(true);
                }
                let Some(sc) = StaticScalarTy::from_static_ty(*prim) else {
                    return RightConeAnswer::DeferToAllArms;
                };
                RightConeAnswer::Exact((cone.scalar_mask & (1u16 << scalar_slot(sc))) != 0)
            }
            SubNode::Ty(Ty::DynPrim(dp)) => RightConeAnswer::Exact(
                cone.has_any || (cone.dyn_prim_mask & (1u8 << dyn_prim_slot(*dp))) != 0,
            ),
            SubNode::Ty(Ty::Any) => RightConeAnswer::Exact(cone.has_any),
            SubNode::Ty(Ty::Never) => RightConeAnswer::Exact(true),
            SubNode::Ty(Ty::Unknown | Ty::Union(_)) => RightConeAnswer::DeferToAllArms,
            SubNode::Class(raw_sub) => {
                let Some(&c_sub) = self.canon_class.get(raw_sub.index()) else {
                    return RightConeAnswer::Exact(false);
                };
                if cone.has_any || cone.all_classes.contains(&c_sub) {
                    return RightConeAnswer::Exact(true);
                }

                match &self.effective_types[c_sub.index()] {
                    StaticClassType::PrimitiveReflect(_) => {
                        if cone.has_invalid_reflect
                            || self
                                .invalid_type_payload
                                .get(c_sub.index())
                                .copied()
                                .unwrap_or(true)
                        {
                            RightConeAnswer::DeferToAllArms
                        } else {
                            RightConeAnswer::Exact(false)
                        }
                    }
                    StaticClassType::Nominal(_) => {
                        if cone.has_object_root {
                            return RightConeAnswer::Exact(true);
                        }
                        let scc = self
                            .class_to_scc
                            .get(c_sub.index())
                            .copied()
                            .unwrap_or(UNMAPPED_SCC);
                        RightConeAnswer::Exact(
                            scc != UNMAPPED_SCC && cone.covered_nominal_sccs.contains(scc),
                        )
                    }
                    StaticClassType::FixedArray { .. } => {
                        if cone.has_object_root {
                            return RightConeAnswer::Exact(true);
                        }
                        if self
                            .invalid_type_payload
                            .get(c_sub.index())
                            .copied()
                            .unwrap_or(true)
                        {
                            return RightConeAnswer::DeferToAllArms;
                        }
                        let Some((d, leaf_elem)) = self.peeled_fixed_array(c_sub) else {
                            return RightConeAnswer::DeferToAllArms;
                        };

                        match variance {
                            ArrayVariance::Invariant => match leaf_elem {
                                Ty::Union(_) => self.eval_left_array_of_union_in_cone(
                                    d,
                                    leaf_elem,
                                    ArrayVariance::Invariant,
                                    cone,
                                    cone_fallbacks,
                                ),
                                Ty::Never | Ty::Unknown => RightConeAnswer::DeferToAllArms,
                                Ty::Any => {
                                    if cone.per_dim_any_exact.contains(&d) {
                                        RightConeAnswer::Exact(true)
                                    } else {
                                        RightConeAnswer::CheckFallbackArrays(cone.fallback_slot)
                                    }
                                }
                                Ty::Static(StaticTy::Reference(raw_lc)) => {
                                    let lc = self
                                        .canon_class
                                        .get(raw_lc.index())
                                        .copied()
                                        .unwrap_or(*raw_lc);
                                    match self.effective_types.get(lc.index()) {
                                        Some(StaticClassType::Union { .. }) => self
                                            .eval_left_array_of_union_in_cone(
                                                d,
                                                leaf_elem,
                                                ArrayVariance::Invariant,
                                                cone,
                                                cone_fallbacks,
                                            ),
                                        Some(StaticClassType::FixedArray { .. }) | None => {
                                            RightConeAnswer::DeferToAllArms
                                        }
                                        Some(StaticClassType::Nominal(_)) => {
                                            let scc = self
                                                .class_to_scc
                                                .get(lc.index())
                                                .copied()
                                                .unwrap_or(UNMAPPED_SCC);
                                            if scc != UNMAPPED_SCC
                                                && cone
                                                    .per_dim_inv_nominal_sccs
                                                    .get(&d)
                                                    .is_some_and(|bs| bs.contains(scc))
                                            {
                                                RightConeAnswer::Exact(true)
                                            } else {
                                                RightConeAnswer::CheckFallbackArrays(
                                                    cone.fallback_slot,
                                                )
                                            }
                                        }
                                        Some(StaticClassType::PrimitiveReflect(_)) => {
                                            if cone.has_invalid_reflect
                                                || self
                                                    .invalid_type_payload
                                                    .get(lc.index())
                                                    .copied()
                                                    .unwrap_or(true)
                                            {
                                                RightConeAnswer::DeferToAllArms
                                            } else if cone
                                                .per_dim_inv_reflect_classes
                                                .get(&d)
                                                .is_some_and(|s| s.contains(&lc))
                                            {
                                                RightConeAnswer::Exact(true)
                                            } else {
                                                RightConeAnswer::CheckFallbackArrays(
                                                    cone.fallback_slot,
                                                )
                                            }
                                        }
                                    }
                                }
                                Ty::Static(prim) => {
                                    let Some(sc) = StaticScalarTy::from_static_ty(*prim) else {
                                        return RightConeAnswer::Exact(false);
                                    };
                                    RightConeAnswer::Exact(
                                        (cone
                                            .per_dim_inv_scalar_mask
                                            .get(&d)
                                            .copied()
                                            .unwrap_or(0)
                                            & (1u16 << scalar_slot(sc)))
                                            != 0,
                                    )
                                }
                                Ty::DynPrim(dp) => {
                                    if (cone
                                        .per_dim_inv_dyn_prim_mask
                                        .get(&d)
                                        .copied()
                                        .unwrap_or(0)
                                        & (1u8 << dyn_prim_slot(*dp)))
                                        != 0
                                    {
                                        RightConeAnswer::Exact(true)
                                    } else {
                                        RightConeAnswer::CheckFallbackArrays(cone.fallback_slot)
                                    }
                                }
                            },
                            ArrayVariance::Covariant => {
                                if cone.min_any_array_dim.is_some_and(|k| d > k)
                                    || cone.min_obj_root_array_dim.is_some_and(|k| d > k)
                                {
                                    return RightConeAnswer::Exact(true);
                                }
                                match leaf_elem {
                                    Ty::Static(StaticTy::Reference(raw_lc)) => {
                                        let lc = self
                                            .canon_class
                                            .get(raw_lc.index())
                                            .copied()
                                            .unwrap_or(*raw_lc);
                                        match self.effective_types.get(lc.index()) {
                                            Some(StaticClassType::Nominal(_)) => {
                                                if cone.min_any_array_dim == Some(d)
                                                    || cone.min_obj_root_array_dim == Some(d)
                                                {
                                                    return RightConeAnswer::Exact(true);
                                                }
                                                let scc = self
                                                    .class_to_scc
                                                    .get(lc.index())
                                                    .copied()
                                                    .unwrap_or(UNMAPPED_SCC);
                                                let global_fb = cone.fallback_slot;
                                                if scc != UNMAPPED_SCC
                                                    && self
                                                        .get_or_build_covariant_dim(
                                                            cone,
                                                            d,
                                                            cone_fallbacks,
                                                        )
                                                        .is_some_and(|entry| {
                                                            entry
                                                                .nom_cone
                                                                .all_nom_covered
                                                                .contains(scc)
                                                        })
                                                {
                                                    return RightConeAnswer::Exact(true);
                                                }
                                                RightConeAnswer::CheckFallbackArrays(global_fb)
                                            }
                                            Some(StaticClassType::PrimitiveReflect(_)) => {
                                                let global_fb = cone.fallback_slot;
                                                if cone.min_any_array_dim == Some(d) {
                                                    RightConeAnswer::Exact(true)
                                                } else if cone.has_invalid_reflect
                                                    || self
                                                        .invalid_type_payload
                                                        .get(lc.index())
                                                        .copied()
                                                        .unwrap_or(true)
                                                {
                                                    RightConeAnswer::DeferToAllArms
                                                } else if self
                                                    .get_or_build_covariant_dim(
                                                        cone,
                                                        d,
                                                        cone_fallbacks,
                                                    )
                                                    .is_some_and(|entry| {
                                                        entry.reflect_classes.contains(&lc)
                                                    })
                                                {
                                                    RightConeAnswer::Exact(true)
                                                } else {
                                                    RightConeAnswer::CheckFallbackArrays(global_fb)
                                                }
                                            }
                                            Some(StaticClassType::Union { .. }) => self
                                                .eval_left_array_of_union_in_cone(
                                                    d,
                                                    leaf_elem,
                                                    ArrayVariance::Covariant,
                                                    cone,
                                                    cone_fallbacks,
                                                ),
                                            Some(StaticClassType::FixedArray { .. }) | None => {
                                                RightConeAnswer::DeferToAllArms
                                            }
                                        }
                                    }
                                    Ty::Static(prim) => {
                                        let Some(sc) = StaticScalarTy::from_static_ty(*prim) else {
                                            return RightConeAnswer::Exact(false);
                                        };
                                        let mask = self
                                            .get_or_build_covariant_dim(cone, d, cone_fallbacks)
                                            .map_or(0, |entry| entry.scalar_mask);
                                        RightConeAnswer::Exact(
                                            (mask & (1u16 << scalar_slot(sc))) != 0,
                                        )
                                    }
                                    Ty::Any => {
                                        if cone.min_any_array_dim == Some(d) {
                                            RightConeAnswer::Exact(true)
                                        } else {
                                            RightConeAnswer::CheckFallbackArrays(cone.fallback_slot)
                                        }
                                    }
                                    Ty::DynPrim(dp) => {
                                        let global_fb = cone.fallback_slot;
                                        if cone.min_any_array_dim == Some(d)
                                            || self
                                                .get_or_build_covariant_dim(cone, d, cone_fallbacks)
                                                .is_some_and(|entry| {
                                                    (entry.dyn_prim_mask
                                                        & (1u8 << dyn_prim_slot(*dp)))
                                                        != 0
                                                })
                                        {
                                            RightConeAnswer::Exact(true)
                                        } else {
                                            RightConeAnswer::CheckFallbackArrays(global_fb)
                                        }
                                    }
                                    Ty::Union(_) => self.eval_left_array_of_union_in_cone(
                                        d,
                                        leaf_elem,
                                        ArrayVariance::Covariant,
                                        cone,
                                        cone_fallbacks,
                                    ),
                                    Ty::Never | Ty::Unknown => RightConeAnswer::DeferToAllArms,
                                }
                            }
                        }
                    }
                    StaticClassType::Union { .. } => RightConeAnswer::DeferToAllArms,
                }
            }
        }
    }

    /// Fast `O(1)` right-hand union lookup for a non-union leaf `sub` against
    /// canonical union class `c_sup`, backed by lazy collective
    /// `O(V_cone + E_cone)` [`RightUnionCone`] summaries when `c_sup` has `>= 8`
    /// transitive arms or is queried repeatedly (`#146`).
    fn try_right_union_lookup(
        &self,
        sub: SubNode<'_>,
        c_sup: ClassId,
        variance: ArrayVariance,
        var_tag: u8,
        cache: &mut RightUnionQueryCache,
    ) -> RightConeAnswer {
        let Some(rul) = self.right_union_lookup(c_sup) else {
            return RightConeAnswer::DeferToAllArms;
        };
        let flags = rul.flags;

        match sub {
            SubNode::Ty(Ty::Static(StaticTy::Void)) => {
                RightConeAnswer::Exact((flags & RUL_HAS_VOID) != 0)
            }
            SubNode::Ty(Ty::Static(prim)) => {
                if (flags & RUL_HAS_ANY) != 0 {
                    return RightConeAnswer::Exact(true);
                }
                let Some(scalar) = StaticScalarTy::from_static_ty(*prim) else {
                    return RightConeAnswer::DeferToAllArms;
                };
                RightConeAnswer::Exact((rul.scalar_mask & (1u16 << scalar_slot(scalar))) != 0)
            }
            SubNode::Ty(Ty::DynPrim(dp)) => {
                if (flags & RUL_HAS_ANY) != 0 {
                    return RightConeAnswer::Exact(true);
                }
                RightConeAnswer::Exact((rul.dyn_prim_mask & (1u8 << dyn_prim_slot(*dp))) != 0)
            }
            SubNode::Ty(Ty::Any) => RightConeAnswer::Exact((flags & RUL_HAS_ANY) != 0),
            SubNode::Class(c_sub) => {
                if (flags & RUL_HAS_ANY) != 0 {
                    return RightConeAnswer::Exact(true);
                }
                let sub_st = &self.effective_types[c_sub.index()];
                if (flags & RUL_HAS_OBJECT_ROOT) != 0
                    && matches!(
                        sub_st,
                        StaticClassType::Nominal(_) | StaticClassType::FixedArray { .. }
                    )
                {
                    return RightConeAnswer::Exact(true);
                }

                let has_sub_union = (flags & RUL_HAS_SUB_UNION) != 0;
                if let Some(direct_set) = &rul.direct_classes {
                    if direct_set.contains(&c_sub) {
                        return RightConeAnswer::Exact(true);
                    }
                    if !has_sub_union {
                        match sub_st {
                            StaticClassType::PrimitiveReflect(_)
                                if !self
                                    .invalid_type_payload
                                    .get(c_sub.index())
                                    .copied()
                                    .unwrap_or(true) =>
                            {
                                return RightConeAnswer::Exact(false);
                            }
                            StaticClassType::Nominal(_)
                                if (flags & RUL_HAS_NOMINAL_WITH_SUBTYPES) == 0 =>
                            {
                                return RightConeAnswer::Exact(false);
                            }
                            StaticClassType::FixedArray { .. }
                                if (flags & RUL_HAS_FIXED_ARRAY) == 0 =>
                            {
                                return RightConeAnswer::Exact(false);
                            }
                            _ => {}
                        }
                    }
                } else if !has_sub_union
                    && matches!(sub_st, StaticClassType::FixedArray { .. })
                    && (flags & RUL_HAS_FIXED_ARRAY) == 0
                {
                    return RightConeAnswer::Exact(false);
                }

                let cone_key = (RightUnionId::Class(c_sup), var_tag);
                if let Some(cone) = cache.cones.get_mut(&cone_key) {
                    return self.eval_right_union_cone(
                        SubNode::Class(c_sub),
                        variance,
                        cone,
                        &mut cache.fallbacks,
                    );
                }

                let should_build_cone = if (flags & RUL_HAS_LARGE_TRANSITIVE_ARMS) != 0 {
                    true
                } else {
                    let count = cache.probe_counts.entry(cone_key).or_insert(0);
                    *count = count.saturating_add(1);
                    *count >= 2
                };

                if should_build_cone && let Some(root_arms) = self.union_members(c_sup) {
                    let mut cone = self.build_right_union_cone(
                        root_arms,
                        Some(c_sup),
                        variance,
                        &mut cache.fallbacks,
                    );
                    let ans = self.eval_right_union_cone(
                        SubNode::Class(c_sub),
                        variance,
                        &mut cone,
                        &mut cache.fallbacks,
                    );
                    cache.cones.insert(cone_key, cone);
                    return ans;
                }

                RightConeAnswer::DeferToAllArms
            }
            SubNode::Ty(_) => RightConeAnswer::DeferToAllArms,
        }
    }

    /// Collective `O(V_cone + E_cone)` right-hand union lookup for inline
    /// [`Ty::Union`] slices (`arms.len() >= 8` or queried repeatedly, keyed by
    /// `(arms.as_ptr() as usize, arms.len())`).
    fn try_inline_right_union_lookup(
        &self,
        sub: SubNode<'_>,
        arms: &[Ty],
        variance: ArrayVariance,
        var_tag: u8,
        cache: &mut RightUnionQueryCache,
    ) -> RightConeAnswer {
        let cone_key = (
            RightUnionId::Inline(arms.as_ptr() as usize, arms.len()),
            var_tag,
        );
        if let Some(cone) = cache.cones.get_mut(&cone_key) {
            return self.eval_right_union_cone(sub, variance, cone, &mut cache.fallbacks);
        }

        let should_build_cone = if arms.len() >= DIRECT_UNION_HASH_THRESHOLD {
            true
        } else {
            let count = cache.probe_counts.entry(cone_key).or_insert(0);
            *count = count.saturating_add(1);
            *count >= 2
        };

        if should_build_cone {
            let mut cone = self.build_right_union_cone(arms, None, variance, &mut cache.fallbacks);
            let ans = self.eval_right_union_cone(sub, variance, &mut cone, &mut cache.fallbacks);
            cache.cones.insert(cone_key, cone);
            return ans;
        }

        RightConeAnswer::DeferToAllArms
    }

    #[inline]
    fn memo_node_is_union_or_array(&self, node: MemoNode) -> bool {
        match node {
            MemoNode::InlineUnion(_, _) => true,
            MemoNode::Class(cid) => matches!(
                self.class_type(cid),
                Some(StaticClassType::Union { .. } | StaticClassType::FixedArray { .. })
            ),
            MemoNode::Static(_) | MemoNode::DynPrim(_) | MemoNode::Any | MemoNode::Never => false,
        }
    }

    #[inline]
    fn eval_subtype_iterative<'a>(
        &'a self,
        root_sub: SubNode<'a>,
        root_sup: SubNode<'a>,
        root_variance: ArrayVariance,
    ) -> bool {
        let mut right_cache = RightUnionQueryCache::default();
        self.eval_subtype_with_right_cache(
            root_sub,
            root_sup,
            root_variance,
            &mut right_cache,
            #[cfg(test)]
            None,
        )
    }

    fn eval_subtype_with_right_cache<'a>(
        &'a self,
        root_sub: SubNode<'a>,
        root_sup: SubNode<'a>,
        root_variance: ArrayVariance,
        right_cache: &mut RightUnionQueryCache,
        #[cfg(test)] mut step_counter: Option<&mut usize>,
    ) -> bool {
        if let Some(ans) = self.try_fast_leaf_subtype(root_sub, root_sup, root_variance) {
            #[cfg(test)]
            if let Some(steps) = step_counter.as_deref_mut() {
                *steps = steps.saturating_add(1);
            }
            return ans;
        }

        let mut stack: Vec<SubtypeFrame<'a>> = vec![SubtypeFrame::Goal {
            sub: root_sub,
            sup: root_sup,
            variance: root_variance,
        }];
        let mut active: DetHashSet<(MemoNode, MemoNode, u8)> = DetHashSet::default();
        let mut memo: DetHashMap<(MemoNode, MemoNode, u8), bool> = DetHashMap::default();
        let mut last_result: Option<bool> = None;

        while let Some(frame) = stack.pop() {
            #[cfg(test)]
            if let Some(steps) = step_counter.as_deref_mut() {
                *steps = steps.saturating_add(1);
            }
            if let Some(res) = last_result.take() {
                match frame {
                    SubtypeFrame::FinishPair { key } => {
                        active.remove(&key);
                        if self.memo_node_is_union_or_array(key.0)
                            || self.memo_node_is_union_or_array(key.1)
                            || memo.len() < MAX_QUERY_MEMO_ENTRIES
                        {
                            memo.insert(key, res);
                        }
                        last_result = Some(res);
                    }
                    SubtypeFrame::AllOf {
                        arms,
                        next_idx,
                        sup,
                        variance,
                    } => {
                        if !res {
                            last_result = Some(false);
                        } else if next_idx >= arms.len() {
                            last_result = Some(true);
                        } else {
                            let arm = SubNode::from_ty(&arms[next_idx]);
                            stack.push(SubtypeFrame::AllOf {
                                arms,
                                next_idx: next_idx + 1,
                                sup,
                                variance,
                            });
                            stack.push(SubtypeFrame::Goal {
                                sub: arm,
                                sup,
                                variance,
                            });
                        }
                    }
                    SubtypeFrame::AnyOf {
                        sub,
                        arms,
                        next_idx,
                        variance,
                    } => {
                        if res {
                            last_result = Some(true);
                        } else if next_idx >= arms.len() {
                            last_result = Some(false);
                        } else {
                            let arm = SubNode::from_ty(&arms[next_idx]);
                            stack.push(SubtypeFrame::AnyOf {
                                sub,
                                arms,
                                next_idx: next_idx + 1,
                                variance,
                            });
                            stack.push(SubtypeFrame::Goal {
                                sub,
                                sup: arm,
                                variance,
                            });
                        }
                    }
                    SubtypeFrame::AnyOfClasses {
                        sub,
                        fallback_slot,
                        next_idx,
                        variance,
                    } => {
                        let cids = &right_cache.fallbacks[fallback_slot];
                        if res {
                            last_result = Some(true);
                        } else if next_idx >= cids.len() {
                            last_result = Some(false);
                        } else {
                            let arm_cid = cids[next_idx];
                            stack.push(SubtypeFrame::AnyOfClasses {
                                sub,
                                fallback_slot,
                                next_idx: next_idx + 1,
                                variance,
                            });
                            stack.push(SubtypeFrame::Goal {
                                sub,
                                sup: SubNode::Class(arm_cid),
                                variance,
                            });
                        }
                    }
                    SubtypeFrame::BothOf {
                        second_sub,
                        second_sup,
                        variance,
                        waiting_second,
                    } => {
                        if !res || waiting_second {
                            last_result = Some(res);
                        } else {
                            stack.push(SubtypeFrame::BothOf {
                                second_sub,
                                second_sup,
                                variance,
                                waiting_second: true,
                            });
                            stack.push(SubtypeFrame::Goal {
                                sub: second_sub,
                                sup: second_sup,
                                variance,
                            });
                        }
                    }
                    SubtypeFrame::Goal { .. } => {
                        last_result = Some(res);
                    }
                }
                continue;
            }

            let SubtypeFrame::Goal { sub, sup, variance } = frame else {
                unreachable!("only Goal frames execute without a pending child result");
            };

            let sub = match sub {
                SubNode::Class(raw) => {
                    let Some(&c) = self.canon_class.get(raw.index()) else {
                        last_result = Some(false);
                        continue;
                    };
                    SubNode::Class(c)
                }
                other => other,
            };
            let sup = match sup {
                SubNode::Class(raw) => {
                    let Some(&c) = self.canon_class.get(raw.index()) else {
                        last_result = Some(false);
                        continue;
                    };
                    SubNode::Class(c)
                }
                other => other,
            };

            if matches!(sub, SubNode::Ty(Ty::Unknown)) || matches!(sup, SubNode::Ty(Ty::Unknown)) {
                last_result = Some(false);
                continue;
            }
            if matches!(sub, SubNode::Ty(Ty::Never)) {
                last_result = Some(true);
                continue;
            }
            if matches!(sup, SubNode::Ty(Ty::Any)) && !matches!(sub, SubNode::Ty(Ty::Union(_))) {
                last_result = Some(!matches!(sub, SubNode::Ty(Ty::Static(StaticTy::Void))));
                continue;
            }

            if let (SubNode::Class(c_sub), SubNode::Class(c_sup)) = (sub, sup)
                && c_sub == c_sup
            {
                last_result = Some(true);
                continue;
            }

            let var_tag = match variance {
                ArrayVariance::Invariant => 0u8,
                ArrayVariance::Covariant => 1u8,
            };

            let sub_is_union = match sub {
                SubNode::Ty(Ty::Union(_)) => true,
                SubNode::Class(c_sub) => self.union_members(c_sub).is_some(),
                SubNode::Ty(_) => false,
            };

            // Fast synchronous right-union check for non-union `sub` BEFORE
            // allocating `active` / `memo` entries (`0` Cartesian memo entries
            // across `N`-arm left unions against `M`-arm class or inline right unions!).
            let mut pending_fallback_slot: Option<usize> = None;
            let mut right_union_probed = false;
            if !sub_is_union {
                match sup {
                    SubNode::Class(c_sup) => {
                        if let Some(arms) = self.union_members(c_sup) {
                            if arms.is_empty() {
                                last_result = Some(false);
                                continue;
                            }
                            right_union_probed = true;
                            match self.try_right_union_lookup(
                                sub,
                                c_sup,
                                variance,
                                var_tag,
                                right_cache,
                            ) {
                                RightConeAnswer::Exact(fast) => {
                                    last_result = Some(fast);
                                    continue;
                                }
                                RightConeAnswer::CheckFallbackArrays(None) => {
                                    last_result = Some(false);
                                    continue;
                                }
                                RightConeAnswer::CheckFallbackArrays(Some(slot)) => {
                                    pending_fallback_slot = Some(slot);
                                }
                                RightConeAnswer::DeferToAllArms => {}
                            }
                        }
                    }
                    SubNode::Ty(Ty::Union(arms)) => {
                        if arms.is_empty() {
                            last_result = Some(false);
                            continue;
                        }
                        right_union_probed = true;
                        match self.try_inline_right_union_lookup(
                            sub,
                            arms,
                            variance,
                            var_tag,
                            right_cache,
                        ) {
                            RightConeAnswer::Exact(fast) => {
                                last_result = Some(fast);
                                continue;
                            }
                            RightConeAnswer::CheckFallbackArrays(None) => {
                                last_result = Some(false);
                                continue;
                            }
                            RightConeAnswer::CheckFallbackArrays(Some(slot)) => {
                                pending_fallback_slot = Some(slot);
                            }
                            RightConeAnswer::DeferToAllArms => {}
                        }
                    }
                    SubNode::Ty(_) => {}
                }
            }

            if let (Some(sub_memo), Some(sup_memo)) = (
                MemoNode::from_canonical_sub_node(sub),
                MemoNode::from_canonical_sub_node(sup),
            ) && (self.memo_node_is_union_or_array(sub_memo)
                || self.memo_node_is_union_or_array(sup_memo))
            {
                let key = (sub_memo, sup_memo, var_tag);
                if let Some(&cached) = memo.get(&key) {
                    last_result = Some(cached);
                    continue;
                }
                if !active.insert(key) {
                    // Inductive cycle guard across arbitrary `(MemoNode, MemoNode, var_tag)`
                    // goals (including self-cyclic `Union` vs scalar / `InlineUnion` queries):
                    // structural cycles only occur in malformed unverified IR already rejected
                    // by `verify_module` (`VerifyErrorKind::StaticTypeCycle`).
                    last_result = Some(false);
                    continue;
                }
                stack.push(SubtypeFrame::FinishPair { key });
            }

            // 1. Decompose Left-Union FIRST (`Union(A) <: B <=> forall a in A: a <: B`).
            match sub {
                SubNode::Ty(Ty::Union(arms)) => {
                    if arms.is_empty() {
                        last_result = Some(true);
                    } else {
                        stack.push(SubtypeFrame::AllOf {
                            arms,
                            next_idx: 1,
                            sup,
                            variance,
                        });
                        stack.push(SubtypeFrame::Goal {
                            sub: SubNode::from_ty(&arms[0]),
                            sup,
                            variance,
                        });
                    }
                    continue;
                }
                SubNode::Class(c_sub) => {
                    if let Some(arms) = self.union_members(c_sub) {
                        if arms.is_empty() {
                            // Empty `StaticClassType::Union` is malformed (unlike `Ty::Never`).
                            last_result = Some(false);
                        } else {
                            stack.push(SubtypeFrame::AllOf {
                                arms,
                                next_idx: 1,
                                sup,
                                variance,
                            });
                            stack.push(SubtypeFrame::Goal {
                                sub: SubNode::from_ty(&arms[0]),
                                sup,
                                variance,
                            });
                        }
                        continue;
                    }
                }
                SubNode::Ty(_) => {}
            }

            if matches!(sup, SubNode::Ty(Ty::Any)) {
                last_result = Some(!matches!(sub, SubNode::Ty(Ty::Static(StaticTy::Void))));
                continue;
            }

            // 2. Decompose Right-Union (`A <: Union(B) <=> exists b in B: A <: b`).
            if let Some(fallback_slot) = pending_fallback_slot {
                let first_cid = right_cache.fallbacks[fallback_slot][0];
                stack.push(SubtypeFrame::AnyOfClasses {
                    sub,
                    fallback_slot,
                    next_idx: 1,
                    variance,
                });
                stack.push(SubtypeFrame::Goal {
                    sub,
                    sup: SubNode::Class(first_cid),
                    variance,
                });
                continue;
            }

            match sup {
                SubNode::Class(c_sup) => {
                    if let Some(arms) = self.union_members(c_sup) {
                        if arms.is_empty() {
                            last_result = Some(false);
                            continue;
                        }
                        if !right_union_probed {
                            match self.try_right_union_lookup(
                                sub,
                                c_sup,
                                variance,
                                var_tag,
                                right_cache,
                            ) {
                                RightConeAnswer::Exact(fast) => {
                                    last_result = Some(fast);
                                    continue;
                                }
                                RightConeAnswer::CheckFallbackArrays(None) => {
                                    last_result = Some(false);
                                    continue;
                                }
                                RightConeAnswer::CheckFallbackArrays(Some(fallback_slot)) => {
                                    let first_cid = right_cache.fallbacks[fallback_slot][0];
                                    stack.push(SubtypeFrame::AnyOfClasses {
                                        sub,
                                        fallback_slot,
                                        next_idx: 1,
                                        variance,
                                    });
                                    stack.push(SubtypeFrame::Goal {
                                        sub,
                                        sup: SubNode::Class(first_cid),
                                        variance,
                                    });
                                    continue;
                                }
                                RightConeAnswer::DeferToAllArms => {}
                            }
                        }
                        stack.push(SubtypeFrame::AnyOf {
                            sub,
                            arms,
                            next_idx: 1,
                            variance,
                        });
                        stack.push(SubtypeFrame::Goal {
                            sub,
                            sup: SubNode::from_ty(&arms[0]),
                            variance,
                        });
                        continue;
                    }
                }
                SubNode::Ty(Ty::Union(arms)) => {
                    if arms.is_empty() {
                        last_result = Some(false);
                        continue;
                    }
                    if !right_union_probed {
                        match self.try_inline_right_union_lookup(
                            sub,
                            arms,
                            variance,
                            var_tag,
                            right_cache,
                        ) {
                            RightConeAnswer::Exact(fast) => {
                                last_result = Some(fast);
                                continue;
                            }
                            RightConeAnswer::CheckFallbackArrays(None) => {
                                last_result = Some(false);
                                continue;
                            }
                            RightConeAnswer::CheckFallbackArrays(Some(fallback_slot)) => {
                                let first_cid = right_cache.fallbacks[fallback_slot][0];
                                stack.push(SubtypeFrame::AnyOfClasses {
                                    sub,
                                    fallback_slot,
                                    next_idx: 1,
                                    variance,
                                });
                                stack.push(SubtypeFrame::Goal {
                                    sub,
                                    sup: SubNode::Class(first_cid),
                                    variance,
                                });
                                continue;
                            }
                            RightConeAnswer::DeferToAllArms => {}
                        }
                    }
                    stack.push(SubtypeFrame::AnyOf {
                        sub,
                        arms,
                        next_idx: 1,
                        variance,
                    });
                    stack.push(SubtypeFrame::Goal {
                        sub,
                        sup: SubNode::from_ty(&arms[0]),
                        variance,
                    });
                    continue;
                }
                SubNode::Ty(_) => {}
            }

            // 3. Non-union leaf pair.
            match (sub, sup) {
                (SubNode::Class(c_sub), SubNode::Class(c_sup)) => {
                    match (
                        &self.effective_types[c_sub.index()],
                        &self.effective_types[c_sup.index()],
                    ) {
                        (
                            StaticClassType::Nominal(_) | StaticClassType::FixedArray { .. },
                            StaticClassType::Nominal(StaticNominalRole::ObjectRoot),
                        ) => {
                            last_result = Some(true);
                        }
                        (StaticClassType::Nominal(_), StaticClassType::Nominal(_)) => {
                            last_result = Some(self.is_nominal_subtype(c_sub, c_sup));
                        }
                        (
                            StaticClassType::FixedArray { elem: sub_elem },
                            StaticClassType::FixedArray { elem: sup_elem },
                        ) => {
                            if let Some(fast_arr) =
                                self.try_peeled_fixed_array_pair_leaf(c_sub, c_sup, variance)
                            {
                                last_result = Some(fast_arr);
                            } else {
                                let (peeled_sub, peeled_sup) =
                                    if let (Some((d_sub, leaf_sub)), Some((d_sup, leaf_sup))) = (
                                        self.peeled_fixed_array(c_sub),
                                        self.peeled_fixed_array(c_sup),
                                    ) {
                                        if d_sub == d_sup {
                                            (leaf_sub, leaf_sup)
                                        } else if d_sub > d_sup {
                                            (
                                                self.peel_n_fixed_array_elems(c_sub, d_sup)
                                                    .unwrap_or(sub_elem),
                                                leaf_sup,
                                            )
                                        } else {
                                            (
                                                leaf_sub,
                                                self.peel_n_fixed_array_elems(c_sup, d_sub)
                                                    .unwrap_or(sup_elem),
                                            )
                                        }
                                    } else {
                                        (sub_elem, sup_elem)
                                    };

                                if is_non_ref_static_ty(peeled_sub)
                                    || is_non_ref_static_ty(peeled_sup)
                                {
                                    last_result = Some(
                                        peeled_sub == peeled_sup
                                            && !matches!(peeled_sub, Ty::Static(StaticTy::Void)),
                                    );
                                } else {
                                    match variance {
                                        ArrayVariance::Covariant => {
                                            stack.push(SubtypeFrame::Goal {
                                                sub: SubNode::from_ty(peeled_sub),
                                                sup: SubNode::from_ty(peeled_sup),
                                                variance: ArrayVariance::Covariant,
                                            });
                                        }
                                        ArrayVariance::Invariant => {
                                            stack.push(SubtypeFrame::BothOf {
                                                second_sub: SubNode::from_ty(peeled_sup),
                                                second_sup: SubNode::from_ty(peeled_sub),
                                                variance: ArrayVariance::Invariant,
                                                waiting_second: false,
                                            });
                                            stack.push(SubtypeFrame::Goal {
                                                sub: SubNode::from_ty(peeled_sub),
                                                sup: SubNode::from_ty(peeled_sup),
                                                variance: ArrayVariance::Invariant,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                        (
                            StaticClassType::PrimitiveReflect(a),
                            StaticClassType::PrimitiveReflect(b),
                        ) => {
                            last_result = Some(a == b);
                        }
                        _ => {
                            last_result = Some(false);
                        }
                    }
                }
                (SubNode::Ty(Ty::Static(a)), SubNode::Ty(Ty::Static(b))) => {
                    last_result = Some(a == b);
                }
                (SubNode::Ty(Ty::DynPrim(a)), SubNode::Ty(Ty::DynPrim(b))) => {
                    last_result = Some(a == b);
                }
                _ => {
                    last_result = Some(false);
                }
            }
        }

        last_result.unwrap_or(false)
    }

    /// Return `true` iff `elem_op` (`LoadElem` / `StoreElem` storage tag)
    /// matches a fixed array's declared element storage type `elem_ty`
    /// (preserving signed vs. unsigned primitive storage identity and reference
    /// storage for object/array/`any`/reference-union elements).
    #[must_use]
    pub fn elem_op_matches_storage(elem_op: StaticElemTy, elem_ty: &Ty) -> bool {
        if let Some(scalar) = elem_op.scalar_ty() {
            return matches!(elem_ty, Ty::Static(st) if *st == scalar.to_static_ty());
        }
        // `StaticElemTy::Ref`
        match elem_ty {
            Ty::Static(StaticTy::Reference(_)) | Ty::Any => true,
            Ty::Union(members) => {
                if members.is_empty() {
                    return false;
                }
                let mut stack: Vec<&[Ty]> = vec![members];
                while let Some(slice) = stack.pop() {
                    for item in slice {
                        match item {
                            Ty::Static(StaticTy::Reference(_)) | Ty::Any => {}
                            Ty::Union(sub) if !sub.is_empty() => stack.push(sub),
                            _ => return false,
                        }
                    }
                }
                true
            }
            _ => false,
        }
    }

    /// Return `true` iff a caller-allocated fixed rest array `alloc_array_cid`
    /// populated via `store_ops` is runtime-storage-compatible with callee rest
    /// parameter type `target_rest_ty` (`#146`).
    ///
    /// Enforces **exact** [`ArrayVariance::Invariant`] runtime array equivalence
    /// (`alloc_array_cid <: target_cid` and `target_cid <: alloc_array_cid`
    /// under `ArrayVariance::Invariant`), rejects non-`FixedArray` or
    /// malformed (`Ty::Unknown` / `StaticTy::Void`) array types, rejects
    /// `String[]` packed for `Object[]` even when `store_ops` is empty (`&[]`),
    /// rejects signed vs. unsigned `[I` vs. `[U`, and verifies per-store
    /// [`Self::elem_op_matches_storage`] parity.
    #[must_use]
    pub fn is_rest_array_packing_compatible(
        &self,
        alloc_array_cid: ClassId,
        store_ops: &[StaticElemTy],
        target_rest_ty: &Ty,
    ) -> bool {
        let Some(alloc_elem) = self.fixed_array_elem(alloc_array_cid) else {
            return false;
        };
        let Ty::Static(StaticTy::Reference(target_cid)) = target_rest_ty else {
            return false;
        };
        if self.fixed_array_elem(*target_cid).is_none()
            || self
                .invalid_type_payload
                .get(alloc_array_cid.index())
                .copied()
                .unwrap_or(true)
            || self
                .invalid_type_payload
                .get(target_cid.index())
                .copied()
                .unwrap_or(true)
        {
            return false;
        }
        if !self.is_class_subtype(alloc_array_cid, *target_cid, ArrayVariance::Invariant)
            || !self.is_class_subtype(*target_cid, alloc_array_cid, ArrayVariance::Invariant)
        {
            return false;
        }
        store_ops
            .iter()
            .all(|&op| Self::elem_op_matches_storage(op, alloc_elem))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::module::{ClassData, Dialect, SourceLang};

    fn push_class(m: &mut Module, desc: &str, name: &str) -> ClassId {
        let d_sym = m.sym.intern(desc);
        let n_sym = m.sym.intern(name);
        let mut cls = ClassData::new(d_sym, n_sym);
        cls.source_lang = SourceLang::ArkTS;
        let cid = ClassId::new(m.classes.len() as u32);
        m.classes.push(cls);
        cid
    }

    #[test]
    fn diamond_union_dag_10000_levels_20000_nodes_evaluates_in_linear_steps() {
        const LEVELS: usize = 10_000;

        for (terminal_ty, expected) in [
            (Ty::Static(StaticTy::I32), true),
            (Ty::Static(StaticTy::F64), false),
        ] {
            let mut m = Module::with_dialect(Dialect::StaticArkTS);
            let mut prev_a = push_class(&mut m, "Lsyn/U0A;", "U0A");
            m.classes[prev_a.index()].static_type = StaticClassType::Union {
                members: Box::new([terminal_ty.clone()]),
            };
            let mut prev_b = push_class(&mut m, "Lsyn/U0B;", "U0B");
            m.classes[prev_b.index()].static_type = StaticClassType::Union {
                members: Box::new([terminal_ty]),
            };

            for lvl in 1..LEVELS {
                let arms = Box::new([
                    Ty::Static(StaticTy::Reference(prev_a)),
                    Ty::Static(StaticTy::Reference(prev_b)),
                ]);
                let ua = push_class(&mut m, &format!("Lsyn/U{lvl}A;"), "UA");
                m.classes[ua.index()].static_type = StaticClassType::Union {
                    members: arms.clone(),
                };
                let ub = push_class(&mut m, &format!("Lsyn/U{lvl}B;"), "UB");
                m.classes[ub.index()].static_type = StaticClassType::Union { members: arms };
                prev_a = ua;
                prev_b = ub;
            }
            assert_eq!(m.classes.len(), LEVELS * 2);

            let types = StaticTypeIndex::build(&m);
            let i32_ty = Ty::Static(StaticTy::I32);
            let mut right_cache = RightUnionQueryCache::default();
            let mut steps = 0usize;
            let got = types.eval_subtype_with_right_cache(
                SubNode::Class(prev_a),
                SubNode::Ty(&i32_ty),
                ArrayVariance::Covariant,
                &mut right_cache,
                Some(&mut steps),
            );
            assert_eq!(got, expected);
            // Each of the 20,000 union nodes has 2 arms and is expanded once:
            // `Goal + AllOf + FinishPair + 2 * Goal` <= ~6 frames per node (`<= 140,000` steps),
            // vs `2^(10,000 - 8,192)` if memoization stopped at 16,384 entries.
            assert!(
                steps <= LEVELS * 14,
                "expected linear O(V) evaluation steps on 20,000-node diamond union DAG, got {steps}"
            );
        }
    }

    #[test]
    fn lazy_and_shared_dim_cone_across_512_dimensions_builds_nominal_cone_once() {
        const DIMS: usize = 512;
        const DESCENDANTS: usize = 512;

        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let obj_cid = push_class(&mut m, "Lstd/core/Object;", "Object");
        let base_cid = push_class(&mut m, "Lpkg/Base;", "Base");
        m.classes[base_cid.index()].super_class = Some(obj_cid);

        let mut children = Vec::with_capacity(DESCENDANTS);
        for i in 0..DESCENDANTS {
            let c = push_class(&mut m, &format!("Lpkg/Child{i};"), "Child");
            m.classes[c.index()].super_class = Some(base_cid);
            children.push(c);
        }

        let mut base_arrays = Vec::with_capacity(DIMS);
        let mut prev_base = base_cid;
        for d in 1..=DIMS {
            let a = push_class(&mut m, &format!("Lsyn/BaseArrD{d};"), "BaseArr");
            m.classes[a.index()].static_type = StaticClassType::FixedArray {
                elem: Ty::Static(StaticTy::Reference(prev_base)),
            };
            base_arrays.push(a);
            prev_base = a;
        }

        let mut child0_arrays = Vec::with_capacity(DIMS);
        let mut prev_child = children[0];
        for d in 1..=DIMS {
            let ca = push_class(&mut m, &format!("Lsyn/Child0ArrD{d};"), "Child0Arr");
            m.classes[ca.index()].static_type = StaticClassType::FixedArray {
                elem: Ty::Static(StaticTy::Reference(prev_child)),
            };
            child0_arrays.push(ca);
            prev_child = ca;
        }

        let rhs_union_cid = push_class(&mut m, "Lsyn/RhsMultiDimBaseUnion;", "RhsUnion");
        m.classes[rhs_union_cid.index()].static_type = StaticClassType::Union {
            members: base_arrays
                .iter()
                .map(|&a| Ty::Static(StaticTy::Reference(a)))
                .collect(),
        };

        let types = StaticTypeIndex::build(&m);
        let mut right_cache = RightUnionQueryCache::default();

        // 1. Querying ONLY `d = 1` (`Child0[] <: A_1 | ... | A_{512}`) builds ONLY `d = 1`:
        assert!(types.eval_subtype_with_right_cache(
            SubNode::Class(child0_arrays[0]),
            SubNode::Class(rhs_union_cid),
            ArrayVariance::Covariant,
            &mut right_cache,
            None,
        ));
        let cone_key = (RightUnionId::Class(rhs_union_cid), 1u8);
        {
            let cone = right_cache.cones.get(&cone_key).unwrap();
            assert_eq!(cone.built_cov_dims.len(), 1);
            assert_eq!(cone.shared_nom_cones.len(), 1);
        }

        // 2. Querying ALL 512 dimensions `Child0[..1] | ... | Child0[..512]` shares ONE `Rc<NominalDimCone>`:
        let lhs_all_dims = Ty::union(
            child0_arrays
                .iter()
                .map(|&ca| Ty::Static(StaticTy::Reference(ca)))
                .collect::<Vec<_>>(),
        );
        assert!(types.eval_subtype_with_right_cache(
            SubNode::from_ty(&lhs_all_dims),
            SubNode::Class(rhs_union_cid),
            ArrayVariance::Covariant,
            &mut right_cache,
            None,
        ));
        let cone = right_cache.cones.get(&cone_key).unwrap();
        assert_eq!(cone.built_cov_dims.len(), DIMS);
        assert_eq!(
            cone.shared_nom_cones.len(),
            1,
            "all 512 dimensions sharing `[scc(Base)]` must share a single NominalDimCone"
        );
        let shared_rc = cone.shared_nom_cones.values().next().unwrap();
        // 1 handle in `shared_nom_cones` + 512 handles across `built_cov_dims` = 513!
        assert_eq!(Rc::strong_count(shared_rc), DIMS + 1);
    }

    #[test]
    fn large_dag_512_arm_overflow_array_union_coverage_uses_linear_graph_steps() {
        const N: usize = 512;

        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        let obj_cid = push_class(&mut m, "Lstd/core/Object;", "Object");

        let mut p_ifaces = Vec::with_capacity(N);
        let mut p_arrs = Vec::with_capacity(N);
        let mut q_ifaces = Vec::with_capacity(N);
        let mut q_arrs = Vec::with_capacity(N);

        for i in 0..N {
            let p = push_class(&mut m, &format!("Lpkg/P{i};"), "P");
            m.classes[p.index()].modifiers |= Modifiers::INTERFACE;
            let pa = push_class(&mut m, &format!("[Lpkg/P{i};"), "[P");
            p_ifaces.push(p);
            p_arrs.push(pa);

            let q = push_class(&mut m, &format!("Lpkg/Q{i};"), "Q");
            m.classes[q.index()].modifiers |= Modifiers::INTERFACE;
            let qa = push_class(&mut m, &format!("[Lpkg/Q{i};"), "[Q");
            q_ifaces.push(q);
            q_arrs.push(qa);
        }

        let mut r_ifaces = Vec::with_capacity(3);
        let mut r_arrs = Vec::with_capacity(3);
        for j in 0..3usize {
            let r = push_class(&mut m, &format!("Lpkg/R{j};"), "R");
            m.classes[r.index()].modifiers |= Modifiers::INTERFACE;
            let ra = push_class(&mut m, &format!("[Lpkg/R{j};"), "[R");
            r_ifaces.push(r);
            r_arrs.push(ra);
        }

        // Common ancestor `A` implementing all 512 `P_0..P_{511}`:
        let common_a = push_class(&mut m, "Lpkg/CommonA;", "CommonA");
        m.classes[common_a.index()].super_class = Some(obj_cid);
        m.classes[common_a.index()]
            .interfaces
            .extend_from_slice(&p_ifaces);

        // 512 left union arms `C_0..C_{511}` each extending `CommonA` + private `Q_i`
        // (`513 >= 3` providers per arm -> `Top2Providers.overflow == true`, `best_pivot == None`):
        let mut c_arms = Vec::with_capacity(N);
        for (i, &q_iface) in q_ifaces.iter().enumerate() {
            let c = push_class(&mut m, &format!("Lpkg/C{i};"), "C");
            m.classes[c.index()].super_class = Some(common_a);
            m.classes[c.index()].interfaces.push(q_iface);
            c_arms.push(c);
        }

        // Negative arm 1 (`overflow == true` via disjoint `{R_0, R_1, R_2}`, omitting `CommonA`):
        let c_omit_disjoint = push_class(&mut m, "Lpkg/COmitDisjoint;", "COmitDisjoint");
        m.classes[c_omit_disjoint.index()].super_class = Some(obj_cid);
        m.classes[c_omit_disjoint.index()]
            .interfaces
            .extend_from_slice(&r_ifaces);

        // Negative arm 2 (`overflow == true` via `{Q_0, Q_1, Q_2}`, omitting `CommonA`,
        // leaving `core_nodes = [CommonA, Q_0, Q_1, Q_2]` with `len() == 4 > 2`):
        let c_omit_overlap = push_class(&mut m, "Lpkg/COmitOverlap;", "COmitOverlap");
        m.classes[c_omit_overlap.index()].super_class = Some(obj_cid);
        m.classes[c_omit_overlap.index()].interfaces.extend([
            q_ifaces[0],
            q_ifaces[1],
            q_ifaces[2],
        ]);

        // Non-peeling soundness check: `{S_0, S_1} -> Mid -> {R_0, R_1, R_2}` (`arm_state[Mid] = MULTI`)
        // plus `S_2 -> {R_0, Q_0, Q_1}` (`total_in_deg[R_0] == 2` while `alive_in_deg[R_0] == 1`;
        // `R_0` covers all 3 of `{S_0, S_1, S_2}` whereas `Mid` only covers `{S_0, S_1}`):
        let mid_partial = push_class(&mut m, "Lpkg/MidPartial;", "MidPartial");
        m.classes[mid_partial.index()].super_class = Some(obj_cid);
        m.classes[mid_partial.index()]
            .interfaces
            .extend_from_slice(&r_ifaces);
        let s0 = push_class(&mut m, "Lpkg/S0;", "S0");
        m.classes[s0.index()].super_class = Some(mid_partial);
        let s1 = push_class(&mut m, "Lpkg/S1;", "S1");
        m.classes[s1.index()].super_class = Some(mid_partial);
        let s2 = push_class(&mut m, "Lpkg/S2;", "S2");
        m.classes[s2.index()].super_class = Some(obj_cid);
        m.classes[s2.index()]
            .interfaces
            .extend([r_ifaces[0], q_ifaces[0], q_ifaces[1]]);

        // Pad nominal SCC count well past `BITSET_SCC_LIMIT` (`2,048`):
        for pad in 0..650usize {
            let p = push_class(&mut m, &format!("Lpkg/Pad{pad};"), "Pad");
            m.classes[p.index()].super_class = Some(obj_cid);
        }

        let make_union_array = |m: &mut Module, tag: &str, members: &[ClassId]| -> ClassId {
            let u = push_class(m, &format!("Lsyn/U{tag};"), "U");
            m.classes[u.index()].static_type = StaticClassType::Union {
                members: members
                    .iter()
                    .map(|&cid| Ty::Static(StaticTy::Reference(cid)))
                    .collect(),
            };
            let a = push_class(m, &format!("Lsyn/Arr{tag};"), "Arr");
            m.classes[a.index()].static_type = StaticClassType::FixedArray {
                elem: Ty::Static(StaticTy::Reference(u)),
            };
            a
        };

        let arr_pos_512 = make_union_array(&mut m, "Pos512", &c_arms);

        let mut neg_disjoint_arms = c_arms.clone();
        neg_disjoint_arms[N - 1] = c_omit_disjoint;
        let arr_neg_disjoint = make_union_array(&mut m, "NegDisjoint512", &neg_disjoint_arms);

        let mut neg_overlap_arms = c_arms.clone();
        neg_overlap_arms[N - 1] = c_omit_overlap;
        let arr_neg_overlap = make_union_array(&mut m, "NegOverlap512", &neg_overlap_arms);

        let arr_non_peel_pos = make_union_array(&mut m, "NonPeelPos", &[s0, s1, s2]);

        let rhs_union = push_class(&mut m, "Lsyn/RhsProviderArrs;", "RhsProviderArrs");
        m.classes[rhs_union.index()].static_type = StaticClassType::Union {
            members: p_arrs
                .iter()
                .chain(q_arrs.iter())
                .chain(r_arrs.iter())
                .map(|&a| Ty::Static(StaticTy::Reference(a)))
                .collect(),
        };

        let types = StaticTypeIndex::build(&m);
        assert!(
            matches!(types.nominal_reach, NominalReachability::LargeDag { .. }),
            "fixture must exercise > 2,048-SCC LargeDag reachability"
        );

        let mut right_cache = RightUnionQueryCache::default();
        let cone_key = (RightUnionId::Class(rhs_union), 1u8);

        // 1. Positive `N = 512` common-ancestor fan-out (`core_nodes` peels to `[CommonA]`):
        let mut frame_steps = 0usize;
        assert!(types.eval_subtype_with_right_cache(
            SubNode::Class(arr_pos_512),
            SubNode::Class(rhs_union),
            ArrayVariance::Covariant,
            &mut right_cache,
            Some(&mut frame_steps),
        ));
        let pos_steps = right_cache.cones[&cone_key].overflow_graph_steps;
        // `|V_anc| = 1,537`, `|E_anc| = 1,536`: upward scan + 3-state pass + 512 peels + 1 reverse walk
        // takes ~5,120 steps (`<= 16 * N = 8,192`), vs `511 * 512 = 261,632+` quadratic walks!
        assert!(
            frame_steps <= 16 && pos_steps <= N * 16,
            "expected linear O(|V_anc| + |E_anc|) overflow steps (<= {}), got frame_steps={frame_steps}, overflow_graph_steps={pos_steps}",
            N * 16
        );

        // 2. Negative disjoint `N = 512` (`C_{511}` omits `CommonA`, `core_nodes = [CommonA]`):
        right_cache
            .cones
            .get_mut(&cone_key)
            .unwrap()
            .overflow_graph_steps = 0;
        assert!(!types.eval_subtype_with_right_cache(
            SubNode::Class(arr_neg_disjoint),
            SubNode::Class(rhs_union),
            ArrayVariance::Covariant,
            &mut right_cache,
            None,
        ));
        let neg_disjoint_steps = right_cache.cones[&cone_key].overflow_graph_steps;
        assert!(
            neg_disjoint_steps <= N * 16,
            "expected linear steps on negative disjoint 512-arm query (<= {}), got {neg_disjoint_steps}",
            N * 16
        );

        // 3. Negative multi-core `N = 512` (`core_nodes = [CommonA, Q_0, Q_1, Q_2]`, chunked 64-arm bit-OR):
        right_cache
            .cones
            .get_mut(&cone_key)
            .unwrap()
            .overflow_graph_steps = 0;
        assert!(!types.eval_subtype_with_right_cache(
            SubNode::Class(arr_neg_overlap),
            SubNode::Class(rhs_union),
            ArrayVariance::Covariant,
            &mut right_cache,
            None,
        ));
        let neg_overlap_steps = right_cache.cones[&cone_key].overflow_graph_steps;
        assert!(
            neg_overlap_steps <= N * 32,
            "expected bounded bit-parallel steps on negative multi-core 512-arm query (<= {}), got {neg_overlap_steps}",
            N * 32
        );

        // 4. Non-peeling soundness (`total_in_deg[R_0] == 2`, `alive_in_deg[R_0] == 1`):
        assert!(types.eval_subtype_with_right_cache(
            SubNode::Class(arr_non_peel_pos),
            SubNode::Class(rhs_union),
            ArrayVariance::Covariant,
            &mut right_cache,
            None,
        ));
    }
}
