//! Typed constant pool, borrowed [`ConstView`] access, and whole-pool
//! method-reference indexing (`#57` `R3-H9`, `#72`, `#77`, `#148`):
//! literal-array table indices and container offsets stay in the file layer;
//! [`ConstPool`] stores canonical engine-neutral semantic [`Const`] values and
//! [`ConstId`]-linked composite literal shapes (preserving typed primitive
//! array tags via [`TypedArrayTag`] while keeping format-specific `.abc` wire
//! tags in format-bridge sidecars).
//!
//! The pool is append-only (`T1`): pushing or interning a constant never
//! changes an existing [`ConstId`]. Array, typed-array, and paired
//! [`ObjectEntry`] object literal shapes pack their child entries contiguously
//! into flat internal arenas (`lists` and `properties`) inside [`ConstPool`],
//! eliminating per-composite `Vec` heap allocations and returning zero-copy
//! [`ConstView`] slices from [`ConstPool::get`]. Deduplication uses
//! `hashbrown::HashTable<u32>` probing [`ConstView`] directly against the
//! packed storage with zero duplicate key allocations (`#72`, `#148`).
//!
//! # Canonical Traversal & Memoized `MethodRef` Queries
//!
//! - **Direct child inspection**: [`ConstView::is_composite`],
//!   [`ConstView::for_each_child`], [`Const::is_composite`],
//!   [`Const::for_each_child`], [`ConstPool::is_composite`], and
//!   [`ConstPool::for_each_child`] expose one canonical left-to-right child
//!   ordering across [`ConstView::ArrayLiteral`],
//!   [`ConstView::TypedArrayLiteral`], and [`ConstView::ObjectLiteral`] (all
//!   entry `key`s followed by all entry `value`s: `[k0, k1, ..., v0, v1, ...]`).
//! - **Per-root cycle-safe iterative queries**: [`ConstPool::visit_method_refs`],
//!   [`ConstPool::collect_method_refs`], and [`ConstPool::contains_method_ref`]
//!   fast-path out-of-bounds and non-`MethodRef` scalar entries in `O(1)` time
//!   with zero heap allocations (and [`ConstPool::visit_method_refs`] /
//!   [`ConstPool::contains_method_ref`] also fast-path direct
//!   [`ConstView::MethodRef`] roots with zero allocations, while
//!   [`ConstPool::collect_method_refs`] seeds deduplication over pre-existing
//!   `out` items in `O(|out|)` only when `MethodRef`s are emitted). Composite
//!   DAGs traverse an explicit heap workstack +
//!   [`crate::collections::HybridBitSet`] with zero arbitrary node-count
//!   truncation; callers accumulating across many roots into one growing vector
//!   should prefer [`ConstPool::visit_method_refs`] with a caller-owned
//!   [`crate::collections::HybridBitSet`] (or post-pass `sort_unstable` +
//!   `dedup`).
//! - **Whole-pool output-sensitive memoization**: [`ConstMethodIndex`] resolves
//!   every [`ConstId`] in a [`ConstPool`] to its sorted, deduplicated
//!   `Arc<[FuncId]>` slice (`O(V + E)` structural traversal over
//!   `V = |ConstPool|` entries and `E` composite child-reference edges when
//!   composites wrap at most one non-empty pointer-shared `Arc<[FuncId]>`,
//!   plus duplicate-contributor slice-equality checks `cur.as_ref() == arc.as_ref()`
//!   when `!Arc::ptr_eq`, and `O(Σ |set| log F)` set-merge time /
//!   `O(V + total_materialized_refs)` storage when multi-contributor composites
//!   union distinct [`FuncId`] sets, falling back to iterative Tarjan SCC
//!   consolidation only when forward or cyclic [`ConstId`] edges exist).
//!
//! ```
//! use erek_ir::consts::{Const, ConstMethodIndex, ConstPool, LitMethodKind, ObjectEntry};
//! use erek_ir::FuncId;
//!
//! let mut pool = ConstPool::new();
//! let k_get = pool.intern(Const::Int32(0));
//! let m_get = pool.intern(Const::method_ref_with_kind(FuncId::new(2), LitMethodKind::Getter));
//! let m_run = pool.intern(Const::method_ref(FuncId::new(1)));
//! let obj = pool.push_object([ObjectEntry::new(k_get, m_get)]);
//! let root = pool.push_array([obj, m_run, obj]);
//!
//! assert!(pool.contains_method_ref(root));
//! let mut encounter = Vec::new();
//! pool.collect_method_refs(root, &mut encounter);
//! assert_eq!(encounter, vec![FuncId::new(2), FuncId::new(1)]);
//!
//! let index = ConstMethodIndex::build(&pool);
//! assert_eq!(index.get(root), &[FuncId::new(1), FuncId::new(2)]);
//! ```

use std::collections::BTreeSet;
use std::fmt;
use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;

use hashbrown::HashTable;

use crate::collections::HybridBitSet;
use crate::id::{ConstId, FuncId, Sym};

/// Capacity or allocation overflow error returned by fallible [`ConstPool`]
/// insertion methods (`try_push*` / `try_intern*`) when the pool count reaches
/// `u32::MAX` (`ConstId(u32::MAX)` is reserved as an unmapped sentinel; `#77`),
/// a composite child slice exceeds `u32::MAX` elements, child arena indexing
/// overflows `usize`, or backing memory reservation fails (`#148`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("ConstPool capacity or child-arena limit exceeded")]
pub struct ConstPoolOverflow;

/// Method-literal tag kind carried by [`Const::MethodRef`] and
/// [`ConstView::MethodRef`] (`#57` `R3-H9`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LitMethodKind {
    /// `LiteralTag::METHOD`.
    #[default]
    Method,
    /// `LiteralTag::GENERATORMETHOD`.
    GeneratorMethod,
    /// `LiteralTag::ASYNCGENERATORMETHOD`.
    AsyncGeneratorMethod,
    /// `LiteralTag::GETTER`.
    Getter,
    /// `LiteralTag::SETTER`.
    Setter,
}

/// Element tag of a homogeneous [`Const::TypedArrayLiteral`] and
/// [`ConstView::TypedArrayLiteral`] (`LiteralTag::ARRAY_*`, `#57` `R3-H9`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TypedArrayTag {
    /// `LiteralTag::ARRAY_U1`.
    U1,
    /// `LiteralTag::ARRAY_U8`.
    U8,
    /// `LiteralTag::ARRAY_I8`.
    I8,
    /// `LiteralTag::ARRAY_U16`.
    U16,
    /// `LiteralTag::ARRAY_I16`.
    I16,
    /// `LiteralTag::ARRAY_U32`.
    U32,
    /// `LiteralTag::ARRAY_I32`.
    I32,
    /// `LiteralTag::ARRAY_U64`.
    U64,
    /// `LiteralTag::ARRAY_I64`.
    I64,
    /// `LiteralTag::ARRAY_F32`.
    F32,
    /// `LiteralTag::ARRAY_F64`.
    F64,
    /// `LiteralTag::ARRAY_STRING`.
    String,
}

/// One property key/value entry inside [`Const::ObjectLiteral`] and [`ConstView::ObjectLiteral`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ObjectEntry {
    /// Property key [`ConstId`] (typically [`Const::String`]).
    pub key: ConstId,
    /// Property value [`ConstId`].
    pub value: ConstId,
}

impl ObjectEntry {
    /// Construct a property `(key, value)` entry.
    #[must_use]
    #[inline]
    pub const fn new(key: ConstId, value: ConstId) -> Self {
        Self { key, value }
    }
}

/// An owned typed constant value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Const {
    /// `undefined`.
    Undefined,
    /// The TDZ hole (sentinel for uninitialized lexical bindings).
    Hole,
    /// `null`.
    Null,
    /// A boolean literal.
    Bool(bool),
    /// A 32-bit integer literal (`LiteralTag::INTEGER`).
    Int32(u32),
    /// A 32-bit float literal (`LiteralTag::FLOAT`), stored as raw `f32` bits.
    Float32(u32),
    /// A number literal, stored as raw `f64` bits so `NaN` payloads and
    /// `-0.0` round-trip exactly (`LiteralTag::DOUBLE` / `fldai`).
    Number(u64),
    /// A signed 64-bit integer literal (`StaticTy::I64`, `#36`).
    Int64(i64),
    /// An unsigned 64-bit integer literal (`StaticTy::U64`, `#36`).
    UInt64(u64),
    /// Uninitialized runtime accessor descriptor placeholder slot inside an
    /// object or class literal shape.
    AccessorPlaceholder,
    /// `LiteralTag::METHODAFFILIATE` `u16` payload.
    MethodAffiliate(u16),
    /// A string literal (its identity is a symbol).
    String(Sym),
    /// A BigInt literal (decimal repr as a symbol). Never collapsible
    /// into [`Const::String`] — the runtime builds a BigInt, not a
    /// string.
    BigInt(Sym),
    /// An array literal shape (`createarraywithbuffer`): element [`ConstId`]s
    /// in [`ConstPool`].
    ArrayLiteral(Vec<ConstId>),
    /// A homogeneous typed-array literal (`LiteralTag::ARRAY_*`).
    TypedArrayLiteral {
        /// Homogeneous element tag.
        tag: TypedArrayTag,
        /// Element [`ConstId`]s in [`ConstPool`].
        items: Vec<ConstId>,
    },
    /// An object literal shape (`createobjectwithbuffer`): paired property
    /// `(key, value)` [`ObjectEntry`] list in [`ConstPool`].
    ObjectLiteral(Vec<ObjectEntry>),
    /// A reference to a function in the module's function table with its
    /// literal method-tag kind (`#57` `R3-H9`).
    MethodRef {
        /// Target function in `Module::functions`.
        func: FuncId,
        /// Literal method tag kind (`Method`, `Getter`, `Setter`, ...).
        kind: LitMethodKind,
    },
}

const _: () = assert!(std::mem::size_of::<Const>() <= 32);

/// Borrowed zero-allocation view over a [`Const`] or a packed [`ConstPool`] entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstView<'a> {
    /// `undefined`.
    Undefined,
    /// The TDZ hole (sentinel for uninitialized lexical bindings).
    Hole,
    /// `null`.
    Null,
    /// A boolean literal.
    Bool(bool),
    /// A 32-bit integer literal (`LiteralTag::INTEGER`).
    Int32(u32),
    /// A 32-bit float literal (`LiteralTag::FLOAT`), stored as raw `f32` bits.
    Float32(u32),
    /// A number literal, stored as raw `f64` bits so `NaN` payloads and
    /// `-0.0` round-trip exactly (`LiteralTag::DOUBLE` / `fldai`).
    Number(u64),
    /// A signed 64-bit integer literal (`StaticTy::I64`, `#36`).
    Int64(i64),
    /// An unsigned 64-bit integer literal (`StaticTy::U64`, `#36`).
    UInt64(u64),
    /// Uninitialized runtime accessor descriptor placeholder slot inside an
    /// object or class literal shape.
    AccessorPlaceholder,
    /// `LiteralTag::METHODAFFILIATE` `u16` payload.
    MethodAffiliate(u16),
    /// A string literal (its identity is a symbol).
    String(Sym),
    /// A BigInt literal (decimal repr as a symbol). Never collapsible
    /// into [`ConstView::String`] — the runtime builds a BigInt, not a
    /// string.
    BigInt(Sym),
    /// An array literal shape (`createarraywithbuffer`): borrowed element
    /// [`ConstId`] slice.
    ArrayLiteral(&'a [ConstId]),
    /// A homogeneous typed-array literal (`LiteralTag::ARRAY_*`).
    TypedArrayLiteral {
        /// Homogeneous element tag.
        tag: TypedArrayTag,
        /// Borrowed element [`ConstId`] slice.
        items: &'a [ConstId],
    },
    /// An object literal shape (`createobjectwithbuffer`): borrowed paired
    /// property `(key, value)` [`ObjectEntry`] slice.
    ObjectLiteral(&'a [ObjectEntry]),
    /// A reference to a function in the module's function table with its
    /// literal method-tag kind (`#57` `R3-H9`).
    MethodRef {
        /// Target function in `Module::functions`.
        func: FuncId,
        /// Literal method tag kind (`Method`, `Getter`, `Setter`, ...).
        kind: LitMethodKind,
    },
}

const _: () = assert!(std::mem::size_of::<ConstView<'static>>() <= 24);

impl<'a> ConstView<'a> {
    /// Build a [`ConstView::Number`] from an `f64` (bits preserved).
    #[must_use]
    #[inline]
    pub fn number(v: f64) -> Self {
        Self::Number(v.to_bits())
    }

    /// Build a [`ConstView::Float32`] from an `f32` (bits preserved).
    #[must_use]
    #[inline]
    pub fn float32(v: f32) -> Self {
        Self::Float32(v.to_bits())
    }

    /// Build a [`ConstView::MethodRef`] with [`LitMethodKind::Method`].
    #[must_use]
    #[inline]
    pub const fn method_ref(func: FuncId) -> Self {
        Self::MethodRef {
            func,
            kind: LitMethodKind::Method,
        }
    }

    /// Build a [`ConstView::MethodRef`] with an explicit [`LitMethodKind`].
    #[must_use]
    #[inline]
    pub const fn method_ref_with_kind(func: FuncId, kind: LitMethodKind) -> Self {
        Self::MethodRef { func, kind }
    }

    /// Materialize an owned [`Const`] from this borrowed view.
    #[must_use]
    pub fn to_owned_const(self) -> Const {
        match self {
            Self::Undefined => Const::Undefined,
            Self::Hole => Const::Hole,
            Self::Null => Const::Null,
            Self::Bool(v) => Const::Bool(v),
            Self::Int32(v) => Const::Int32(v),
            Self::Float32(v) => Const::Float32(v),
            Self::Number(v) => Const::Number(v),
            Self::Int64(v) => Const::Int64(v),
            Self::UInt64(v) => Const::UInt64(v),
            Self::AccessorPlaceholder => Const::AccessorPlaceholder,
            Self::MethodAffiliate(v) => Const::MethodAffiliate(v),
            Self::String(s) => Const::String(s),
            Self::BigInt(s) => Const::BigInt(s),
            Self::ArrayLiteral(items) => Const::ArrayLiteral(items.to_vec()),
            Self::TypedArrayLiteral { tag, items } => Const::TypedArrayLiteral {
                tag,
                items: items.to_vec(),
            },
            Self::ObjectLiteral(entries) => Const::ObjectLiteral(entries.to_vec()),
            Self::MethodRef { func, kind } => Const::MethodRef { func, kind },
        }
    }

    /// Interpret a [`ConstView::Number`] payload as `f64`; `None` for other
    /// variants.
    #[must_use]
    #[inline]
    pub const fn as_f64(self) -> Option<f64> {
        match self {
            Self::Number(bits) => Some(f64::from_bits(bits)),
            _ => None,
        }
    }

    /// Interpret a [`ConstView::Float32`] payload as `f32`; `None` for other
    /// variants.
    #[must_use]
    #[inline]
    pub const fn as_f32(self) -> Option<f32> {
        match self {
            Self::Float32(bits) => Some(f32::from_bits(bits)),
            _ => None,
        }
    }

    /// Interpret a [`ConstView::Int64`] payload as `i64`; `None` for other
    /// variants.
    #[must_use]
    #[inline]
    pub const fn as_i64(self) -> Option<i64> {
        match self {
            Self::Int64(v) => Some(v),
            _ => None,
        }
    }

    /// Interpret a [`ConstView::UInt64`] payload as `u64`; `None` for other
    /// variants.
    #[must_use]
    #[inline]
    pub const fn as_u64(self) -> Option<u64> {
        match self {
            Self::UInt64(v) => Some(v),
            _ => None,
        }
    }

    /// Return `true` when this constant view is a composite container
    /// referencing child [`ConstId`]s ([`Self::ArrayLiteral`],
    /// [`Self::TypedArrayLiteral`], or [`Self::ObjectLiteral`]).
    #[must_use]
    #[inline]
    pub const fn is_composite(self) -> bool {
        matches!(
            self,
            Self::ArrayLiteral(_) | Self::TypedArrayLiteral { .. } | Self::ObjectLiteral(_)
        )
    }

    /// Return `true` when this constant is a scalar literal legal for
    /// [`crate::Op::LoadConst`] and [`crate::Op::Switch`] cases.
    ///
    /// Excludes composite literal shapes ([`Self::ArrayLiteral`],
    /// [`Self::TypedArrayLiteral`], [`Self::ObjectLiteral`]),
    /// [`Self::MethodRef`], and non-value literal-shape descriptor tags
    /// ([`Self::AccessorPlaceholder`], [`Self::MethodAffiliate`]).
    #[must_use]
    #[inline]
    pub const fn is_loadable_scalar(self) -> bool {
        !matches!(
            self,
            Self::AccessorPlaceholder
                | Self::MethodAffiliate(_)
                | Self::ArrayLiteral(_)
                | Self::TypedArrayLiteral { .. }
                | Self::ObjectLiteral(_)
                | Self::MethodRef { .. }
        )
    }

    /// Visit every direct child [`ConstId`] of a composite [`ConstView`] in
    /// deterministic left-to-right order (`N20`):
    /// - [`Self::ArrayLiteral`] and [`Self::TypedArrayLiteral`]: `items` in
    ///   slice order;
    /// - [`Self::ObjectLiteral`]: all entry `key`s in slice order followed by
    ///   all entry `value`s in slice order (`[k0, k1, ..., v0, v1, ...]`);
    /// - All scalar, placeholder/metadata, and [`Self::MethodRef`] variants:
    ///   zero children.
    #[inline]
    pub fn for_each_child(self, mut f: impl FnMut(ConstId)) {
        match self {
            Self::ArrayLiteral(items) | Self::TypedArrayLiteral { items, .. } => {
                for &cid in items {
                    f(cid);
                }
            }
            Self::ObjectLiteral(entries) => {
                for e in entries {
                    f(e.key);
                }
                for e in entries {
                    f(e.value);
                }
            }
            Self::Undefined
            | Self::Hole
            | Self::Null
            | Self::Bool(_)
            | Self::Int32(_)
            | Self::Float32(_)
            | Self::Number(_)
            | Self::Int64(_)
            | Self::UInt64(_)
            | Self::AccessorPlaceholder
            | Self::MethodAffiliate(_)
            | Self::String(_)
            | Self::BigInt(_)
            | Self::MethodRef { .. } => {}
        }
    }

    #[inline]
    fn child_count(self) -> usize {
        match self {
            Self::ArrayLiteral(items) | Self::TypedArrayLiteral { items, .. } => items.len(),
            Self::ObjectLiteral(entries) => entries.len().saturating_mul(2),
            _ => 0,
        }
    }

    #[inline]
    fn child_at(self, idx: usize) -> Option<ConstId> {
        match self {
            Self::ArrayLiteral(items) | Self::TypedArrayLiteral { items, .. } => {
                items.get(idx).copied()
            }
            Self::ObjectLiteral(entries) => {
                let n = entries.len();
                if idx < n {
                    Some(entries[idx].key)
                } else {
                    entries.get(idx - n).map(|e| e.value)
                }
            }
            _ => None,
        }
    }
}

impl Const {
    /// Build a [`Const::Number`] from an `f64` (bits preserved).
    #[must_use]
    pub fn number(v: f64) -> Self {
        Self::Number(v.to_bits())
    }

    /// Build a [`Const::Float32`] from an `f32` (bits preserved).
    #[must_use]
    pub fn float32(v: f32) -> Self {
        Self::Float32(v.to_bits())
    }

    /// Build a [`Const::MethodRef`] with [`LitMethodKind::Method`].
    #[must_use]
    pub const fn method_ref(func: FuncId) -> Self {
        Self::MethodRef {
            func,
            kind: LitMethodKind::Method,
        }
    }

    /// Build a [`Const::MethodRef`] with an explicit [`LitMethodKind`].
    #[must_use]
    pub const fn method_ref_with_kind(func: FuncId, kind: LitMethodKind) -> Self {
        Self::MethodRef { func, kind }
    }

    /// Borrow this owned [`Const`] as a zero-allocation [`ConstView`].
    #[must_use]
    #[inline]
    pub const fn as_view(&self) -> ConstView<'_> {
        match self {
            Self::Undefined => ConstView::Undefined,
            Self::Hole => ConstView::Hole,
            Self::Null => ConstView::Null,
            Self::Bool(v) => ConstView::Bool(*v),
            Self::Int32(v) => ConstView::Int32(*v),
            Self::Float32(v) => ConstView::Float32(*v),
            Self::Number(v) => ConstView::Number(*v),
            Self::Int64(v) => ConstView::Int64(*v),
            Self::UInt64(v) => ConstView::UInt64(*v),
            Self::AccessorPlaceholder => ConstView::AccessorPlaceholder,
            Self::MethodAffiliate(v) => ConstView::MethodAffiliate(*v),
            Self::String(s) => ConstView::String(*s),
            Self::BigInt(s) => ConstView::BigInt(*s),
            Self::ArrayLiteral(items) => ConstView::ArrayLiteral(items.as_slice()),
            Self::TypedArrayLiteral { tag, items } => ConstView::TypedArrayLiteral {
                tag: *tag,
                items: items.as_slice(),
            },
            Self::ObjectLiteral(entries) => ConstView::ObjectLiteral(entries.as_slice()),
            Self::MethodRef { func, kind } => ConstView::MethodRef {
                func: *func,
                kind: *kind,
            },
        }
    }

    /// Interpret a [`Const::Number`] payload as `f64`; `None` for other
    /// variants.
    #[must_use]
    #[inline]
    pub const fn as_f64(&self) -> Option<f64> {
        self.as_view().as_f64()
    }

    /// Interpret a [`Const::Float32`] payload as `f32`; `None` for other
    /// variants.
    #[must_use]
    #[inline]
    pub const fn as_f32(&self) -> Option<f32> {
        self.as_view().as_f32()
    }

    /// Interpret a [`Const::Int64`] payload as `i64`; `None` for other
    /// variants.
    #[must_use]
    #[inline]
    pub const fn as_i64(&self) -> Option<i64> {
        self.as_view().as_i64()
    }

    /// Interpret a [`Const::UInt64`] payload as `u64`; `None` for other
    /// variants.
    #[must_use]
    #[inline]
    pub const fn as_u64(&self) -> Option<u64> {
        self.as_view().as_u64()
    }

    /// Return `true` when this constant is a composite container referencing
    /// child [`ConstId`]s ([`Self::ArrayLiteral`], [`Self::TypedArrayLiteral`],
    /// or [`Self::ObjectLiteral`]).
    #[must_use]
    #[inline]
    pub const fn is_composite(&self) -> bool {
        self.as_view().is_composite()
    }

    /// Return `true` when this constant is a scalar literal legal for
    /// [`crate::Op::LoadConst`] and [`crate::Op::Switch`] cases (see
    /// [`ConstView::is_loadable_scalar`]).
    #[must_use]
    #[inline]
    pub fn is_loadable_scalar(&self) -> bool {
        self.as_view().is_loadable_scalar()
    }

    /// Visit every direct child [`ConstId`] of a composite [`Const`] in
    /// deterministic left-to-right order (`N20`):
    /// - [`Self::ArrayLiteral`] and [`Self::TypedArrayLiteral`]: `items` in
    ///   slice order;
    /// - [`Self::ObjectLiteral`]: all entry `key`s in slice order followed by
    ///   all entry `value`s in slice order (`[k0, k1, ..., v0, v1, ...]`);
    /// - All scalar, placeholder/metadata, and [`Self::MethodRef`] variants:
    ///   zero children.
    #[inline]
    pub fn for_each_child(&self, f: impl FnMut(ConstId)) {
        self.as_view().for_each_child(f);
    }
}

#[derive(Clone, Copy)]
enum PackedConst {
    Undefined,
    Hole,
    Null,
    Bool(bool),
    Int32(u32),
    Float32(u32),
    Number(u64),
    Int64(i64),
    UInt64(u64),
    AccessorPlaceholder,
    MethodAffiliate(u16),
    String(Sym),
    BigInt(Sym),
    ArrayLiteral {
        len: u32,
        start: usize,
    },
    TypedArrayLiteral {
        tag: TypedArrayTag,
        len: u32,
        start: usize,
    },
    ObjectLiteral {
        len: u32,
        start: usize,
    },
    MethodRef {
        func: FuncId,
        kind: LitMethodKind,
    },
}

const _: () = assert!(std::mem::size_of::<PackedConst>() <= 16);

#[derive(Clone, Copy)]
struct PoolLimits {
    max_entries: usize,
    max_child_len: usize,
    max_list_arena: usize,
    max_prop_arena: usize,
}

impl PoolLimits {
    const DEFAULT: Self = Self {
        max_entries: u32::MAX as usize,
        max_child_len: u32::MAX as usize,
        max_list_arena: usize::MAX,
        max_prop_arena: usize::MAX,
    };
}

#[derive(Clone, Default)]
struct PackedStorage {
    entries: Vec<PackedConst>,
    lists: Vec<ConstId>,
    properties: Vec<ObjectEntry>,
}

impl PackedStorage {
    #[inline]
    fn get(&self, idx: usize) -> Option<ConstView<'_>> {
        let entry = *self.entries.get(idx)?;
        Some(match entry {
            PackedConst::Undefined => ConstView::Undefined,
            PackedConst::Hole => ConstView::Hole,
            PackedConst::Null => ConstView::Null,
            PackedConst::Bool(v) => ConstView::Bool(v),
            PackedConst::Int32(v) => ConstView::Int32(v),
            PackedConst::Float32(v) => ConstView::Float32(v),
            PackedConst::Number(v) => ConstView::Number(v),
            PackedConst::Int64(v) => ConstView::Int64(v),
            PackedConst::UInt64(v) => ConstView::UInt64(v),
            PackedConst::AccessorPlaceholder => ConstView::AccessorPlaceholder,
            PackedConst::MethodAffiliate(v) => ConstView::MethodAffiliate(v),
            PackedConst::String(s) => ConstView::String(s),
            PackedConst::BigInt(s) => ConstView::BigInt(s),
            PackedConst::ArrayLiteral { len, start } => {
                let end = start.checked_add(len as usize)?;
                ConstView::ArrayLiteral(self.lists.get(start..end)?)
            }
            PackedConst::TypedArrayLiteral { tag, len, start } => {
                let end = start.checked_add(len as usize)?;
                ConstView::TypedArrayLiteral {
                    tag,
                    items: self.lists.get(start..end)?,
                }
            }
            PackedConst::ObjectLiteral { len, start } => {
                let end = start.checked_add(len as usize)?;
                ConstView::ObjectLiteral(self.properties.get(start..end)?)
            }
            PackedConst::MethodRef { func, kind } => ConstView::MethodRef { func, kind },
        })
    }

    /// Validate all entry, child-length, and arena bounds and reserve all
    /// `Vec` capacities before mutating any vector.
    fn validate_and_reserve(
        &mut self,
        v: ConstView<'_>,
        limits: PoolLimits,
    ) -> Result<u32, ConstPoolOverflow> {
        let cur_len = self.entries.len();
        if cur_len >= (u32::MAX as usize) || cur_len >= limits.max_entries {
            return Err(ConstPoolOverflow);
        }
        let raw = cur_len as u32;
        match v {
            ConstView::ArrayLiteral(items) | ConstView::TypedArrayLiteral { items, .. } => {
                if items.len() > limits.max_child_len {
                    return Err(ConstPoolOverflow);
                }
                let _ = u32::try_from(items.len()).map_err(|_| ConstPoolOverflow)?;
                let new_lists_len = self
                    .lists
                    .len()
                    .checked_add(items.len())
                    .ok_or(ConstPoolOverflow)?;
                if new_lists_len > limits.max_list_arena {
                    return Err(ConstPoolOverflow);
                }
                self.entries.try_reserve(1).map_err(|_| ConstPoolOverflow)?;
                self.lists
                    .try_reserve(items.len())
                    .map_err(|_| ConstPoolOverflow)?;
            }
            ConstView::ObjectLiteral(props) => {
                if props.len() > limits.max_child_len {
                    return Err(ConstPoolOverflow);
                }
                let _ = u32::try_from(props.len()).map_err(|_| ConstPoolOverflow)?;
                let new_props_len = self
                    .properties
                    .len()
                    .checked_add(props.len())
                    .ok_or(ConstPoolOverflow)?;
                if new_props_len > limits.max_prop_arena {
                    return Err(ConstPoolOverflow);
                }
                self.entries.try_reserve(1).map_err(|_| ConstPoolOverflow)?;
                self.properties
                    .try_reserve(props.len())
                    .map_err(|_| ConstPoolOverflow)?;
            }
            ConstView::Undefined
            | ConstView::Hole
            | ConstView::Null
            | ConstView::Bool(_)
            | ConstView::Int32(_)
            | ConstView::Float32(_)
            | ConstView::Number(_)
            | ConstView::Int64(_)
            | ConstView::UInt64(_)
            | ConstView::AccessorPlaceholder
            | ConstView::MethodAffiliate(_)
            | ConstView::String(_)
            | ConstView::BigInt(_)
            | ConstView::MethodRef { .. } => {
                self.entries.try_reserve(1).map_err(|_| ConstPoolOverflow)?;
            }
        }
        Ok(raw)
    }

    /// Commit an entry whose bounds and vector capacities were already
    /// validated by [`Self::validate_and_reserve`].
    fn commit_reserved(&mut self, v: ConstView<'_>) {
        let packed = match v {
            ConstView::Undefined => PackedConst::Undefined,
            ConstView::Hole => PackedConst::Hole,
            ConstView::Null => PackedConst::Null,
            ConstView::Bool(b) => PackedConst::Bool(b),
            ConstView::Int32(n) => PackedConst::Int32(n),
            ConstView::Float32(n) => PackedConst::Float32(n),
            ConstView::Number(n) => PackedConst::Number(n),
            ConstView::Int64(n) => PackedConst::Int64(n),
            ConstView::UInt64(n) => PackedConst::UInt64(n),
            ConstView::AccessorPlaceholder => PackedConst::AccessorPlaceholder,
            ConstView::MethodAffiliate(n) => PackedConst::MethodAffiliate(n),
            ConstView::String(s) => PackedConst::String(s),
            ConstView::BigInt(s) => PackedConst::BigInt(s),
            ConstView::ArrayLiteral(items) => {
                let start = self.lists.len();
                let len = items.len() as u32;
                self.lists.extend_from_slice(items);
                PackedConst::ArrayLiteral { len, start }
            }
            ConstView::TypedArrayLiteral { tag, items } => {
                let start = self.lists.len();
                let len = items.len() as u32;
                self.lists.extend_from_slice(items);
                PackedConst::TypedArrayLiteral { tag, len, start }
            }
            ConstView::ObjectLiteral(props) => {
                let start = self.properties.len();
                let len = props.len() as u32;
                self.properties.extend_from_slice(props);
                PackedConst::ObjectLiteral { len, start }
            }
            ConstView::MethodRef { func, kind } => PackedConst::MethodRef { func, kind },
        };
        self.entries.push(packed);
    }
}

#[derive(Clone)]
struct ConstIndex {
    hasher: RandomState,
    table: HashTable<u32>,
}

impl ConstIndex {
    fn new() -> Self {
        Self {
            hasher: RandomState::new(),
            table: HashTable::new(),
        }
    }

    fn try_rebuild(storage: &PackedStorage) -> Result<Self, ConstPoolOverflow> {
        let hasher = RandomState::new();
        let n = storage.entries.len();
        let mut table = HashTable::new();
        table
            .try_reserve(n, |&existing_id| {
                storage
                    .get(existing_id as usize)
                    .map_or(0, |ev| hasher.hash_one(ev))
            })
            .map_err(|_| ConstPoolOverflow)?;
        for i in 0..n {
            let Some(v) = storage.get(i) else {
                continue;
            };
            let hash = hasher.hash_one(v);
            if table
                .find(hash, |&existing_id| {
                    storage.get(existing_id as usize) == Some(v)
                })
                .is_none()
            {
                let raw_id = i as u32;
                table.insert_unique(hash, raw_id, |&existing_id| {
                    storage
                        .get(existing_id as usize)
                        .map_or(0, |ev| hasher.hash_one(ev))
                });
            }
        }
        Ok(Self { hasher, table })
    }
}

struct EntriesDebug<'a>(&'a PackedStorage);

impl fmt::Debug for EntriesDebug<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = f.debug_list();
        for i in 0..self.0.entries.len() {
            if let Some(v) = self.0.get(i) {
                list.entry(&v);
            }
        }
        list.finish()
    }
}

/// Append-only pool of typed constants (`T1`) backed by packed flat storage,
/// supporting both unguarded [`Self::push`] / [`Self::push_view`] and
/// deduplicating [`Self::intern`] / [`Self::intern_view`] without per-entry
/// composite `Vec` allocations or duplicate map keys (`#72`, `#77`, `#148`).
#[derive(Clone)]
pub struct ConstPool {
    storage: PackedStorage,
    index: Option<ConstIndex>,
}

impl Default for ConstPool {
    fn default() -> Self {
        Self {
            storage: PackedStorage::default(),
            index: Some(ConstIndex::new()),
        }
    }
}

impl fmt::Debug for ConstPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConstPool")
            .field("consts", &EntriesDebug(&self.storage))
            .field("has_index", &self.has_index())
            .finish()
    }
}

impl PartialEq for ConstPool {
    fn eq(&self, other: &Self) -> bool {
        let n = self.storage.entries.len();
        if n != other.storage.entries.len() {
            return false;
        }
        for i in 0..n {
            if self.storage.get(i) != other.storage.get(i) {
                return false;
            }
        }
        true
    }
}

impl Eq for ConstPool {}

impl ConstPool {
    /// An empty pool with an active deduplication index.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Release the hash-table deduplication index while retaining all pooled
    /// constant entries (`#72`).
    ///
    /// [`Self::get`], [`Self::lookup`], and [`Self::lookup_view`] remain total
    /// after `drop_index()`. The first subsequent `push*` / `intern*` call
    /// reconstructs the index in `O(V + E)` time (`V = len()`,
    /// `E = list_arena_len() + property_arena_len()`), publishing the rebuilt
    /// index only when the operation succeeds.
    pub fn drop_index(&mut self) {
        self.index = None;
    }

    /// Whether the hash-table deduplication index is currently resident.
    #[must_use]
    #[inline]
    pub fn has_index(&self) -> bool {
        self.index.is_some()
    }

    /// Look up the canonical (first-inserted) [`ConstId`] equal to borrowed
    /// view `v` without mutating the pool.
    ///
    /// When [`Self::has_index`] is `true`, uses expected `O(1)` hash-table
    /// bucket probes plus `O(slice_len)` hashing and slice equality on
    /// composites (`O(1)` on scalars); after [`Self::drop_index`], performs a
    /// total linear scan over packed entries (`O(V + E)` across `V` entries and
    /// `E` composite child elements).
    #[must_use]
    pub fn lookup_view(&self, v: ConstView<'_>) -> Option<ConstId> {
        if let Some(index) = &self.index {
            let hash = index.hasher.hash_one(v);
            return index
                .table
                .find(hash, |&id| self.storage.get(id as usize) == Some(v))
                .copied()
                .map(ConstId::new);
        }
        for i in 0..self.storage.entries.len() {
            if self.storage.get(i) == Some(v) {
                return Some(ConstId::new(i as u32));
            }
        }
        None
    }

    /// Look up the canonical (first-inserted) [`ConstId`] equal to `c` without
    /// mutating the pool.
    ///
    /// When [`Self::has_index`] is `true`, uses expected `O(1)` hash-table
    /// bucket probes plus `O(slice_len)` hashing and slice equality on
    /// composites (`O(1)` on scalars); after [`Self::drop_index`], performs a
    /// total linear scan over packed entries (`O(V + E)` across `V` entries and
    /// `E` composite child elements).
    #[must_use]
    #[inline]
    pub fn lookup(&self, c: &Const) -> Option<ConstId> {
        self.lookup_view(c.as_view())
    }

    fn try_push_view_with_limits(
        &mut self,
        v: ConstView<'_>,
        limits: PoolLimits,
    ) -> Result<ConstId, ConstPoolOverflow> {
        let mut rebuilt = if self.index.is_none() {
            Some(ConstIndex::try_rebuild(&self.storage)?)
        } else {
            None
        };
        let raw = self.storage.validate_and_reserve(v, limits)?;
        let (hash, already_indexed) = {
            let active_index = match (&mut self.index, &mut rebuilt) {
                (Some(idx), _) => idx,
                (None, Some(idx)) => idx,
                (None, None) => return Err(ConstPoolOverflow),
            };
            let h = active_index.hasher.hash_one(v);
            let exists = active_index
                .table
                .find(h, |&id| self.storage.get(id as usize) == Some(v))
                .is_some();
            if !exists {
                let storage_ref = &self.storage;
                let hasher_ref = &active_index.hasher;
                active_index
                    .table
                    .try_reserve(1, |&existing_id| {
                        storage_ref
                            .get(existing_id as usize)
                            .map_or(0, |ev| hasher_ref.hash_one(ev))
                    })
                    .map_err(|_| ConstPoolOverflow)?;
            }
            (h, exists)
        };
        if let Some(candidate) = rebuilt {
            self.index = Some(candidate);
        }
        self.storage.commit_reserved(v);
        if !already_indexed && let Some(index) = &mut self.index {
            let storage_ref = &self.storage;
            let hasher_ref = &index.hasher;
            index.table.insert_unique(hash, raw, |&existing_id| {
                storage_ref
                    .get(existing_id as usize)
                    .map_or(0, |ev| hasher_ref.hash_one(ev))
            });
        }
        Ok(ConstId::new(raw))
    }

    fn try_intern_view_with_limits(
        &mut self,
        v: ConstView<'_>,
        limits: PoolLimits,
    ) -> Result<ConstId, ConstPoolOverflow> {
        let mut rebuilt = if self.index.is_none() {
            Some(ConstIndex::try_rebuild(&self.storage)?)
        } else {
            None
        };
        let hash = {
            let active_index = match (&self.index, &rebuilt) {
                (Some(idx), _) => idx,
                (None, Some(idx)) => idx,
                (None, None) => return Err(ConstPoolOverflow),
            };
            let h = active_index.hasher.hash_one(v);
            if let Some(&id) = active_index
                .table
                .find(h, |&id| self.storage.get(id as usize) == Some(v))
            {
                if let Some(candidate) = rebuilt {
                    self.index = Some(candidate);
                }
                return Ok(ConstId::new(id));
            }
            h
        };
        let raw = self.storage.validate_and_reserve(v, limits)?;
        {
            let active_index = match (&mut self.index, &mut rebuilt) {
                (Some(idx), _) => idx,
                (None, Some(idx)) => idx,
                (None, None) => return Err(ConstPoolOverflow),
            };
            let storage_ref = &self.storage;
            let hasher_ref = &active_index.hasher;
            active_index
                .table
                .try_reserve(1, |&existing_id| {
                    storage_ref
                        .get(existing_id as usize)
                        .map_or(0, |ev| hasher_ref.hash_one(ev))
                })
                .map_err(|_| ConstPoolOverflow)?;
        }
        if let Some(candidate) = rebuilt {
            self.index = Some(candidate);
        }
        self.storage.commit_reserved(v);
        if let Some(index) = &mut self.index {
            let storage_ref = &self.storage;
            let hasher_ref = &index.hasher;
            index.table.insert_unique(hash, raw, |&existing_id| {
                storage_ref
                    .get(existing_id as usize)
                    .map_or(0, |ev| hasher_ref.hash_one(ev))
            });
        }
        Ok(ConstId::new(raw))
    }

    /// Fallibly append a borrowed [`ConstView`] unconditionally, returning
    /// [`ConstPoolOverflow`] if pool or child-arena capacity is exceeded.
    ///
    /// Preserves `or_insert` index semantics: if an equal constant was already
    /// present, its earlier [`ConstId`] remains the canonical target for
    /// [`Self::lookup`], [`Self::lookup_view`], [`Self::intern`], and
    /// [`Self::intern_view`]. Index maintenance takes expected `O(1)` bucket
    /// probes plus `O(slice_len)` hashing/equality on composites (plus
    /// `O(V + E)` atomic index reconstruction on the first insertion after
    /// [`Self::drop_index`]).
    pub fn try_push_view(&mut self, v: ConstView<'_>) -> Result<ConstId, ConstPoolOverflow> {
        self.try_push_view_with_limits(v, PoolLimits::DEFAULT)
    }

    /// Append a borrowed [`ConstView`] unconditionally, returning its
    /// [`ConstId`]. Ids are stable: a push never renumbers earlier entries.
    pub fn push_view(&mut self, v: ConstView<'_>) -> ConstId {
        self.try_push_view(v).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallibly append a constant unconditionally, returning
    /// [`ConstPoolOverflow`] if pool or child-arena capacity is exceeded
    /// (`#77`, `#148`).
    ///
    /// Preserves `or_insert` index semantics: if an equal [`Const`] was already
    /// present, its earlier [`ConstId`] remains the canonical target for
    /// [`Self::lookup`] and [`Self::intern`].
    #[inline]
    pub fn try_push(&mut self, c: Const) -> Result<ConstId, ConstPoolOverflow> {
        self.try_push_view(c.as_view())
    }

    /// Append a constant unconditionally, returning its [`ConstId`]. Ids are
    /// stable: a push never renumbers earlier entries.
    #[inline]
    pub fn push(&mut self, c: Const) -> ConstId {
        self.push_view(c.as_view())
    }

    /// Fallible deduplicating append over a borrowed [`ConstView`]: probes the
    /// deduplication index first in expected `O(1)` bucket probes plus
    /// `O(slice_len)` hashing/equality on composites (or `O(V + E)` index
    /// reconstruction on the first call after [`Self::drop_index`]), returning
    /// the existing canonical [`ConstId`] with zero arena writes even when at
    /// capacity; otherwise validates capacity, reserves backing storage, and
    /// appends `v`.
    pub fn try_intern_view(&mut self, v: ConstView<'_>) -> Result<ConstId, ConstPoolOverflow> {
        self.try_intern_view_with_limits(v, PoolLimits::DEFAULT)
    }

    /// Deduplicating append over a borrowed [`ConstView`]: probes the index in
    /// expected `O(1)` bucket probes plus `O(slice_len)` hashing/equality on
    /// composites (reconstructing the index in `O(V + E)` if previously dropped
    /// via [`Self::drop_index`]), returning the existing canonical [`ConstId`]
    /// or appending `v`.
    pub fn intern_view(&mut self, v: ConstView<'_>) -> ConstId {
        self.try_intern_view(v).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible deduplicating append: probes the index in expected `O(1)`
    /// bucket probes plus `O(slice_len)` hashing/equality on composites (plus
    /// `O(V + E)` index reconstruction on the first call after
    /// [`Self::drop_index`]), returning the existing canonical [`ConstId`] if
    /// an equal [`Const`] was already interned or pushed, or appending `c` (or
    /// returning [`ConstPoolOverflow`] if capacity is exceeded).
    #[inline]
    pub fn try_intern(&mut self, c: Const) -> Result<ConstId, ConstPoolOverflow> {
        self.try_intern_view(c.as_view())
    }

    /// Deduplicating append: probes the index in expected `O(1)` bucket probes
    /// plus `O(slice_len)` hashing/equality on composites (reconstructing the
    /// index in `O(V + E)` if previously dropped via [`Self::drop_index`]),
    /// returning the existing [`ConstId`] or appending `c`.
    #[inline]
    pub fn intern(&mut self, c: Const) -> ConstId {
        self.intern_view(c.as_view())
    }

    /// Fallibly append a [`ConstView::ArrayLiteral`] unconditionally from any
    /// slice-convertible sequence (`&[ConstId]`, `[ConstId; N]`, `Vec<ConstId>`).
    #[inline]
    pub fn try_push_array(
        &mut self,
        items: impl AsRef<[ConstId]>,
    ) -> Result<ConstId, ConstPoolOverflow> {
        self.try_push_view(ConstView::ArrayLiteral(items.as_ref()))
    }

    /// Convenience helper appending a [`ConstView::ArrayLiteral`]
    /// unconditionally.
    #[inline]
    pub fn push_array(&mut self, items: impl AsRef<[ConstId]>) -> ConstId {
        self.push_view(ConstView::ArrayLiteral(items.as_ref()))
    }

    /// Fallibly deduplicate-or-append a [`ConstView::ArrayLiteral`] from any
    /// slice-convertible sequence (`&[ConstId]`, `[ConstId; N]`, `Vec<ConstId>`).
    #[inline]
    pub fn try_intern_array(
        &mut self,
        items: impl AsRef<[ConstId]>,
    ) -> Result<ConstId, ConstPoolOverflow> {
        self.try_intern_view(ConstView::ArrayLiteral(items.as_ref()))
    }

    /// Deduplicate-or-append a [`ConstView::ArrayLiteral`] from any
    /// slice-convertible sequence.
    #[inline]
    pub fn intern_array(&mut self, items: impl AsRef<[ConstId]>) -> ConstId {
        self.intern_view(ConstView::ArrayLiteral(items.as_ref()))
    }

    /// Fallibly append a [`ConstView::TypedArrayLiteral`] unconditionally from
    /// any slice-convertible sequence.
    #[inline]
    pub fn try_push_typed_array(
        &mut self,
        tag: TypedArrayTag,
        items: impl AsRef<[ConstId]>,
    ) -> Result<ConstId, ConstPoolOverflow> {
        self.try_push_view(ConstView::TypedArrayLiteral {
            tag,
            items: items.as_ref(),
        })
    }

    /// Append a [`ConstView::TypedArrayLiteral`] unconditionally from any
    /// slice-convertible sequence.
    #[inline]
    pub fn push_typed_array(
        &mut self,
        tag: TypedArrayTag,
        items: impl AsRef<[ConstId]>,
    ) -> ConstId {
        self.push_view(ConstView::TypedArrayLiteral {
            tag,
            items: items.as_ref(),
        })
    }

    /// Fallibly deduplicate-or-append a [`ConstView::TypedArrayLiteral`] from
    /// any slice-convertible sequence.
    #[inline]
    pub fn try_intern_typed_array(
        &mut self,
        tag: TypedArrayTag,
        items: impl AsRef<[ConstId]>,
    ) -> Result<ConstId, ConstPoolOverflow> {
        self.try_intern_view(ConstView::TypedArrayLiteral {
            tag,
            items: items.as_ref(),
        })
    }

    /// Deduplicate-or-append a [`ConstView::TypedArrayLiteral`] from any
    /// slice-convertible sequence.
    #[inline]
    pub fn intern_typed_array(
        &mut self,
        tag: TypedArrayTag,
        items: impl AsRef<[ConstId]>,
    ) -> ConstId {
        self.intern_view(ConstView::TypedArrayLiteral {
            tag,
            items: items.as_ref(),
        })
    }

    /// Fallibly append a [`ConstView::ObjectLiteral`] unconditionally from any
    /// slice-convertible [`ObjectEntry`] sequence (`&[ObjectEntry]`,
    /// `[ObjectEntry; N]`, `Vec<ObjectEntry>`).
    #[inline]
    pub fn try_push_object(
        &mut self,
        entries: impl AsRef<[ObjectEntry]>,
    ) -> Result<ConstId, ConstPoolOverflow> {
        self.try_push_view(ConstView::ObjectLiteral(entries.as_ref()))
    }

    /// Convenience helper appending a [`ConstView::ObjectLiteral`]
    /// unconditionally.
    #[inline]
    pub fn push_object(&mut self, entries: impl AsRef<[ObjectEntry]>) -> ConstId {
        self.push_view(ConstView::ObjectLiteral(entries.as_ref()))
    }

    /// Fallibly deduplicate-or-append a [`ConstView::ObjectLiteral`] from any
    /// slice-convertible [`ObjectEntry`] sequence.
    #[inline]
    pub fn try_intern_object(
        &mut self,
        entries: impl AsRef<[ObjectEntry]>,
    ) -> Result<ConstId, ConstPoolOverflow> {
        self.try_intern_view(ConstView::ObjectLiteral(entries.as_ref()))
    }

    /// Deduplicate-or-append a [`ConstView::ObjectLiteral`] from any
    /// slice-convertible [`ObjectEntry`] sequence.
    #[inline]
    pub fn intern_object(&mut self, entries: impl AsRef<[ObjectEntry]>) -> ConstId {
        self.intern_view(ConstView::ObjectLiteral(entries.as_ref()))
    }

    /// Look up a constant by id as a zero-allocation [`ConstView`]; `None` for
    /// an id the pool never issued (library rule: no panics on data).
    #[must_use]
    #[inline]
    pub fn get(&self, id: ConstId) -> Option<ConstView<'_>> {
        self.storage.get(id.index())
    }

    /// Number of constants in the pool.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.storage.entries.len()
    }

    /// Whether the pool is empty.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.storage.entries.is_empty()
    }

    /// Total number of [`ConstId`] slots currently stored in the flat array /
    /// typed-array child arena (`#148` packed storage diagnostic).
    #[must_use]
    #[inline]
    pub fn list_arena_len(&self) -> usize {
        self.storage.lists.len()
    }

    /// Total number of [`ObjectEntry`] slots currently stored in the flat
    /// object-property child arena (`#148` packed storage diagnostic).
    #[must_use]
    #[inline]
    pub fn property_arena_len(&self) -> usize {
        self.storage.properties.len()
    }

    /// Approximate heap memory footprint of this constant pool in bytes.
    ///
    /// Sums the allocated byte capacities of the packed constant entry table,
    /// the flat array/typed-array child arena, the flat object-property child
    /// arena, and the active `HashTable` deduplication index (when
    /// [`Self::has_index`] is `true`) using 32-bit-safe saturating `u64`
    /// arithmetic.
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let entries_bytes = (self.storage.entries.capacity() as u64)
            .saturating_mul(std::mem::size_of::<PackedConst>() as u64);
        let lists_bytes = (self.storage.lists.capacity() as u64)
            .saturating_mul(std::mem::size_of::<ConstId>() as u64);
        let props_bytes = (self.storage.properties.capacity() as u64)
            .saturating_mul(std::mem::size_of::<ObjectEntry>() as u64);
        let index_bytes = self
            .index
            .as_ref()
            .map_or(0, |idx| idx.table.allocation_size() as u64);
        entries_bytes
            .saturating_add(lists_bytes)
            .saturating_add(props_bytes)
            .saturating_add(index_bytes)
    }

    /// Return `true` iff `id` resolves to a composite constant in this pool
    /// (see [`ConstView::is_composite`]).
    #[must_use]
    #[inline]
    pub fn is_composite(&self, id: ConstId) -> bool {
        self.get(id).is_some_and(ConstView::is_composite)
    }

    /// Visit every direct child [`ConstId`] of `id` in deterministic
    /// left-to-right order (see [`ConstView::for_each_child`]); no-op when `id`
    /// is out of bounds or non-composite.
    #[inline]
    pub fn for_each_child(&self, id: ConstId, f: impl FnMut(ConstId)) {
        if let Some(v) = self.get(id) {
            v.for_each_child(f);
        }
    }

    /// Visit every [`ConstView::MethodRef`] reachable from `root` in
    /// deterministic left-to-right pre-order (`N20`), visiting each distinct
    /// [`ConstId`] at most once with zero arbitrary node-count truncation.
    ///
    /// Out-of-bounds, scalar, and direct [`ConstView::MethodRef`] roots execute
    /// in `O(1)` time with zero heap allocations. Composite literals traverse
    /// an explicit heap workstack guarded by [`HybridBitSet`] (`O(1)` call
    /// stack, cycle-safe, `256 KiB`-stack safe).
    pub fn visit_method_refs(&self, root: ConstId, mut f: impl FnMut(FuncId, LitMethodKind)) {
        let Some(root_const) = self.get(root) else {
            return;
        };
        match root_const {
            ConstView::MethodRef { func, kind } => {
                f(func, kind);
                return;
            }
            c if !c.is_composite() => return,
            _ => {}
        }

        let mut visited = HybridBitSet::new();
        let mut workstack: Vec<ConstId> = vec![root];
        let mut scratch: Vec<ConstId> = Vec::new();

        while let Some(cid) = workstack.pop() {
            let Some(c) = self.get(cid) else {
                continue;
            };
            if !visited.insert(cid.raw()) {
                continue;
            }
            match c {
                ConstView::MethodRef { func, kind } => f(func, kind),
                _ if c.is_composite() => {
                    scratch.clear();
                    c.for_each_child(|child| {
                        if let Some(child_const) = self.get(child)
                            && (child_const.is_composite()
                                || matches!(child_const, ConstView::MethodRef { .. }))
                            && !visited.contains(child.raw())
                        {
                            scratch.push(child);
                        }
                    });
                    for &child in scratch.iter().rev() {
                        workstack.push(child);
                    }
                }
                _ => {}
            }
        }
    }

    /// Append every unique [`FuncId`] reachable via [`ConstView::MethodRef`]
    /// from `root` to `out` in deterministic first-encounter pre-order (`N20`),
    /// deduplicating against both pre-existing items in `out` and shared
    /// diamond constant DAGs.
    ///
    /// Out-of-bounds and non-`MethodRef` scalar roots return in `O(1)` time
    /// with zero allocations and zero scans of `out`. When `root` emits one or
    /// more [`ConstView::MethodRef`]s, pre-existing items in `out` are scanned
    /// once (`O(|out|)`) to seed [`HybridBitSet`] deduplication; callers
    /// accumulating across many roots into a single growing vector should
    /// prefer [`Self::visit_method_refs`] with a caller-owned
    /// [`HybridBitSet`] (or post-pass `sort_unstable` + `dedup`).
    pub fn collect_method_refs(&self, root: ConstId, out: &mut Vec<FuncId>) {
        let initial_len = out.len();
        let mut seen: Option<HybridBitSet> = None;
        self.visit_method_refs(root, |func, _kind| {
            let set = seen.get_or_insert_with(|| {
                let mut s = HybridBitSet::new();
                for &existing in &out[..initial_len] {
                    s.insert(existing.raw());
                }
                s
            });
            if set.insert(func.raw()) {
                out.push(func);
            }
        });
    }

    /// Return `true` iff `root` is (or transitively references) at least one
    /// [`ConstView::MethodRef`], short-circuiting on the first match (`O(1)`
    /// and zero heap allocations on scalar or direct [`ConstView::MethodRef`]
    /// roots).
    #[must_use]
    pub fn contains_method_ref(&self, root: ConstId) -> bool {
        let Some(root_const) = self.get(root) else {
            return false;
        };
        match root_const {
            ConstView::MethodRef { .. } => return true,
            c if !c.is_composite() => return false,
            _ => {}
        }

        let mut visited = HybridBitSet::new();
        visited.insert(root.raw());
        let mut workstack: Vec<ConstId> = vec![root];

        while let Some(cid) = workstack.pop() {
            let Some(c) = self.get(cid) else {
                continue;
            };
            let mut found = false;
            c.for_each_child(|child| {
                if found {
                    return;
                }
                let Some(child_const) = self.get(child) else {
                    return;
                };
                if matches!(child_const, ConstView::MethodRef { .. }) {
                    found = true;
                } else if child_const.is_composite() && visited.insert(child.raw()) {
                    workstack.push(child);
                }
            });
            if found {
                return true;
            }
        }
        false
    }
}

#[derive(Default)]
struct RefAccumulator {
    single: Option<Arc<[FuncId]>>,
    merged: Option<BTreeSet<FuncId>>,
}

impl RefAccumulator {
    #[inline]
    fn include(&mut self, child: Option<&Arc<[FuncId]>>) {
        let Some(arc) = child else {
            return;
        };
        if arc.is_empty() {
            return;
        }
        if let Some(set) = &mut self.merged {
            set.extend(arc.iter().copied());
            return;
        }
        match &self.single {
            None => self.single = Some(Arc::clone(arc)),
            Some(cur) if Arc::ptr_eq(cur, arc) || cur.as_ref() == arc.as_ref() => {}
            Some(cur) => {
                let mut set: BTreeSet<FuncId> = cur.iter().copied().collect();
                set.extend(arc.iter().copied());
                self.merged = Some(set);
            }
        }
    }

    #[inline]
    fn finish(self) -> Option<Arc<[FuncId]>> {
        if let Some(set) = self.merged {
            let vec: Vec<FuncId> = set.into_iter().collect();
            Some(Arc::from(vec))
        } else {
            self.single
        }
    }
}

/// Whole-pool memoized lookup table mapping each [`ConstId`] in a [`ConstPool`]
/// to the unique [`FuncId`]s reachable via nested [`ConstView::MethodRef`]
/// entries, sorted in ascending [`FuncId`] order (`N20`).
///
/// Built iteratively once per snapshot with output-sensitive complexity (let
/// `V = |ConstPool|` and `E` be the total number of composite child-reference
/// edges across the pool):
/// - **Single-contributor & diamond-DAG fast path (`O(V + E)`)**: a single
///   bottom-up pass (`0..pool.len()`) traverses all `V` entries and `E` child
///   edges, resolving every scalar constant, every [`ConstView::MethodRef`],
///   and every append-only composite whose children precede it while sharing
///   `Arc<[FuncId]>` zero-copy whenever a composite wraps a single non-empty
///   child `Arc` or pointer-equal (`Arc::ptr_eq`) children (duplicate
///   value-equal contributors with `!Arc::ptr_eq` incur a `cur.as_ref() == arc.as_ref()`
///   slice comparison before reusing the existing `Arc`).
/// - **Multi-contributor unions**: when multiple distinct children contribute
///   different method-reference sets, merging into sorted unique [`FuncId`]
///   sets adds `O(Σ |set| log F)` merge time and `O(V + total_materialized_refs)`
///   storage.
/// - **Forward & cyclic [`ConstId`] fallback**: when forward or malformed
///   cyclic [`ConstId`] edges exist, an iterative `O(V + E)` Tarjan SCC pass
///   (`O(1)` call stack, `256 KiB`-stack safe) resolves the remaining nodes and
///   shares one merged `Option<Arc<[FuncId]>>` across all members of each
///   cyclic component.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConstMethodIndex {
    by_const: Vec<Option<Arc<[FuncId]>>>,
}

impl ConstMethodIndex {
    /// Build the memoized [`ConstId`] → sorted unique [`FuncId`] index for
    /// `pool` iteratively (`O(V + E)` structural traversal over
    /// `V = |ConstPool|` entries and `E` composite child edges on scalars and
    /// pointer-shared single-contributor / diamond DAGs; duplicate `!Arc::ptr_eq`
    /// contributors add `cur.as_ref() == arc.as_ref()` slice checks, and
    /// multi-contributor unions add `O(Σ |set| log F)` merge time with
    /// `O(V + total_materialized_refs)` storage).
    #[must_use]
    pub fn build(pool: &ConstPool) -> Self {
        let n = pool.len();
        let mut by_const: Vec<Option<Arc<[FuncId]>>> = vec![None; n];
        let mut done: Vec<bool> = vec![false; n];
        let mut has_unresolved = false;

        for i in 0..n {
            let Some(c) = pool.get(ConstId::new(i as u32)) else {
                done[i] = true;
                continue;
            };
            match c {
                ConstView::MethodRef { func, .. } => {
                    by_const[i] = Some(Arc::from([func]));
                    done[i] = true;
                }
                _ if c.is_composite() => {
                    let mut all_children_done = true;
                    c.for_each_child(|child| {
                        let ci = child.index();
                        if ci < n && !done[ci] {
                            all_children_done = false;
                        }
                    });
                    if all_children_done {
                        let mut acc = RefAccumulator::default();
                        c.for_each_child(|child| {
                            if let Some(slot) = by_const.get(child.index()) {
                                acc.include(slot.as_ref());
                            }
                        });
                        by_const[i] = acc.finish();
                        done[i] = true;
                    } else {
                        has_unresolved = true;
                    }
                }
                _ => {
                    done[i] = true;
                }
            }
        }

        if !has_unresolved {
            return Self { by_const };
        }

        // Fallback for forward or cyclic `ConstId` edges: iterative Tarjan SCC
        // over remaining `!done[i]` composite nodes with zero per-node Vec allocs.
        let mut dfn: Vec<u32> = vec![0; n];
        let mut low: Vec<u32> = vec![0; n];
        let mut on_stack: Vec<bool> = vec![false; n];
        let mut scc_stack: Vec<usize> = Vec::new();
        let mut scc_nodes: Vec<usize> = Vec::new();
        let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
        let mut timer: u32 = 0;

        for start in 0..n {
            if done[start] {
                continue;
            }
            timer = timer.saturating_add(1);
            dfn[start] = timer;
            low[start] = timer;
            on_stack[start] = true;
            scc_stack.push(start);
            dfs_stack.push((start, 0));

            while let Some((u, cursor)) = dfs_stack.last_mut() {
                let u_idx = *u;
                let child_count = pool
                    .get(ConstId::new(u_idx as u32))
                    .map_or(0, ConstView::child_count);
                if *cursor < child_count {
                    let child_opt = pool
                        .get(ConstId::new(u_idx as u32))
                        .and_then(|c| c.child_at(*cursor));
                    *cursor += 1;
                    let Some(child) = child_opt else {
                        continue;
                    };
                    let v = child.index();
                    if v >= n || done[v] {
                        continue;
                    }
                    if dfn[v] == 0 {
                        timer = timer.saturating_add(1);
                        dfn[v] = timer;
                        low[v] = timer;
                        on_stack[v] = true;
                        scc_stack.push(v);
                        dfs_stack.push((v, 0));
                    } else if on_stack[v] && dfn[v] < low[u_idx] {
                        low[u_idx] = dfn[v];
                    }
                } else {
                    dfs_stack.pop();
                    if let Some(&(parent, _)) = dfs_stack.last()
                        && low[u_idx] < low[parent]
                    {
                        low[parent] = low[u_idx];
                    }
                    if low[u_idx] == dfn[u_idx] {
                        if scc_stack.last() == Some(&u_idx) {
                            scc_stack.pop();
                            on_stack[u_idx] = false;
                            let mut acc = RefAccumulator::default();
                            if let Some(c) = pool.get(ConstId::new(u_idx as u32)) {
                                c.for_each_child(|child| {
                                    let v = child.index();
                                    if v < n && v != u_idx && done[v] {
                                        acc.include(by_const[v].as_ref());
                                    }
                                });
                            }
                            by_const[u_idx] = acc.finish();
                            done[u_idx] = true;
                        } else {
                            scc_nodes.clear();
                            while let Some(w) = scc_stack.pop() {
                                on_stack[w] = false;
                                scc_nodes.push(w);
                                if w == u_idx {
                                    break;
                                }
                            }
                            let mut acc = RefAccumulator::default();
                            for &w in &scc_nodes {
                                if let Some(c) = pool.get(ConstId::new(w as u32)) {
                                    c.for_each_child(|child| {
                                        let v = child.index();
                                        if v < n && done[v] {
                                            acc.include(by_const[v].as_ref());
                                        }
                                    });
                                }
                            }
                            let shared = acc.finish();
                            for &w in &scc_nodes {
                                by_const[w] = shared.clone();
                                done[w] = true;
                            }
                        }
                    }
                }
            }
        }

        Self { by_const }
    }

    /// Number of [`ConstPool`] entries covered when this index was built
    /// (allowing mutable passes to detect subsequent pool growth via
    /// `pool.len() != index.pool_len()`).
    #[must_use]
    #[inline]
    pub fn pool_len(&self) -> usize {
        self.by_const.len()
    }

    /// Return the unique [`FuncId`]s reachable via [`ConstView::MethodRef`]
    /// from `id` sorted in ascending [`FuncId`] order (`&[]` when absent,
    /// empty, or out of bounds).
    #[must_use]
    #[inline]
    pub fn get(&self, id: ConstId) -> &[FuncId] {
        self.by_const
            .get(id.index())
            .and_then(Option::as_deref)
            .unwrap_or(&[])
    }

    /// Return the shared [`Arc<[FuncId]>`] slice of sorted unique [`FuncId`]s
    /// reachable from `id`, or `None` when `id` has zero reachable method
    /// references or is out of bounds.
    #[must_use]
    #[inline]
    pub fn get_arc(&self, id: ConstId) -> Option<&Arc<[FuncId]>> {
        self.by_const.get(id.index()).and_then(Option::as_ref)
    }

    /// Return `true` iff `id` reaches at least one [`ConstView::MethodRef`].
    #[must_use]
    #[inline]
    pub fn contains_method_ref(&self, id: ConstId) -> bool {
        self.get_arc(id).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn const_layout_bounds_view_owned_parity_and_round_trip() {
        assert!(
            std::mem::size_of::<PackedConst>() <= 16,
            "PackedConst size {} exceeded 16B",
            std::mem::size_of::<PackedConst>()
        );
        assert!(
            std::mem::size_of::<ConstView<'static>>() <= 24,
            "ConstView size {} exceeded 24B",
            std::mem::size_of::<ConstView<'static>>()
        );
        assert!(
            std::mem::size_of::<Const>() <= 32,
            "Const size {} exceeded 32B",
            std::mem::size_of::<Const>()
        );

        let mut pool = ConstPool::new();
        let sym = Sym::new(0);
        let c_one = pool.intern(Const::number(1.0));
        let c_null = pool.intern_view(ConstView::Null);
        let c_nested_arr = pool.push_array(vec![c_null]);
        let c_str = pool.intern(Const::String(sym));
        let c_two = pool.intern_view(ConstView::number(2.0));
        let c_acc = pool.intern(Const::AccessorPlaceholder);
        let c_mref = pool.intern_view(ConstView::method_ref(FuncId::new(3)));

        let values = [
            Const::Undefined,
            Const::Hole,
            Const::Null,
            Const::Bool(true),
            Const::Int32(255),
            Const::Int32((-1i32) as u32),
            Const::Int32(0x1234_5678),
            Const::float32(-1.5),
            Const::number(-0.0),
            Const::number(f64::NAN),
            Const::Int64(-42),
            Const::UInt64(u64::MAX),
            Const::AccessorPlaceholder,
            Const::MethodAffiliate(2),
            Const::String(sym),
            Const::BigInt(sym),
            Const::ArrayLiteral(vec![c_one, c_nested_arr]),
            Const::TypedArrayLiteral {
                tag: TypedArrayTag::I32,
                items: vec![c_one],
            },
            Const::ObjectLiteral(vec![
                ObjectEntry::new(c_str, c_acc),
                ObjectEntry::new(c_two, c_mref),
            ]),
            Const::method_ref_with_kind(FuncId::new(7), LitMethodKind::Getter),
        ];
        let ids: Vec<ConstId> = values.iter().cloned().map(|c| pool.push(c)).collect();
        for (idx, (id, want)) in ids.iter().zip(values.iter()).enumerate() {
            let view = pool.get(*id).expect("pooled view");
            assert_eq!(view, want.as_view());
            assert_eq!(&view.to_owned_const(), want);
            assert_eq!(view.is_composite(), want.is_composite());
            assert_eq!(view.is_loadable_scalar(), want.is_loadable_scalar());
            let expect_composite = matches!(idx, 16..=18);
            assert_eq!(view.is_composite(), expect_composite, "composite {idx}");
            // AccessorPlaceholder (12), MethodAffiliate (13), composites (16..=18),
            // and MethodRef (19) are NOT loadable scalars; all other variants ARE loadable.
            let expect_loadable = !matches!(idx, 12..=13 | 16..=19);
            assert_eq!(view.is_loadable_scalar(), expect_loadable, "variant {idx}");
        }
        assert_eq!(pool.intern(Const::Null), c_null);
        assert_eq!(pool.intern_view(ConstView::Null), c_null);
        assert_eq!(pool.intern(Const::AccessorPlaceholder), c_acc);
        assert_eq!(pool.intern_view(ConstView::AccessorPlaceholder), c_acc);

        // Signed vs. unsigned 32-bit `Const::Int32` bit patterns (`255u32` vs `(-1i32) as u32`).
        assert_ne!(values[4], values[5]);
        assert_ne!(ids[4], ids[5]);
        assert_ne!(
            pool.intern(Const::Int32(255)),
            pool.intern(Const::Int32((-1i32) as u32))
        );
        assert_eq!(pool.get(ids[4]), Some(ConstView::Int32(255)));
        assert_eq!(pool.get(ids[5]), Some(ConstView::Int32(u32::MAX)));

        // Query parity across `ConstView` and `Const`.
        assert_eq!(pool.get(ids[7]).and_then(ConstView::as_f32), Some(-1.5));
        assert_eq!(values[7].as_f32(), Some(-1.5));
        assert_eq!(
            ConstView::float32(-1.5).to_owned_const(),
            Const::float32(-1.5)
        );
        assert_eq!(pool.get(ids[8]).and_then(ConstView::as_f64), Some(-0.0));
        assert_eq!(values[8].as_f64(), Some(-0.0));
        assert!(
            pool.get(ids[9])
                .and_then(ConstView::as_f64)
                .unwrap()
                .is_nan()
        );
        assert!(values[9].as_f64().unwrap().is_nan());
        assert_eq!(pool.get(ids[10]).and_then(ConstView::as_i64), Some(-42));
        assert_eq!(values[10].as_i64(), Some(-42));
        assert_eq!(
            pool.get(ids[11]).and_then(ConstView::as_u64),
            Some(u64::MAX)
        );
        assert_eq!(values[11].as_u64(), Some(u64::MAX));
        assert_eq!(
            ConstView::method_ref_with_kind(FuncId::new(7), LitMethodKind::Getter).to_owned_const(),
            values[19]
        );
        assert_eq!(pool.get(ConstId::new(999)), None);
    }

    #[test]
    fn packed_storage_zero_dup_arena_growth_rehash_drop_index_and_empty_composites() {
        let mut pool = ConstPool::new();
        assert!(pool.has_index());
        assert_eq!(pool.list_arena_len(), 0);
        assert_eq!(pool.property_arena_len(), 0);

        let k0 = pool.intern(Const::Int32(10));
        let k1 = pool.intern(Const::Int32(20));
        let v0 = pool.intern(Const::Bool(true));
        let v1 = pool.intern(Const::Bool(false));
        assert_eq!(pool.list_arena_len(), 0);
        assert_eq!(pool.property_arena_len(), 0);

        // 1. Mixed owned/view/slice `intern` causes zero duplicate arena growth!
        let arr_slice = [k0, k1, v0];
        let arr_id = pool.intern_array(arr_slice.as_slice());
        assert_eq!(pool.list_arena_len(), 3);
        assert_eq!(pool.intern_array(vec![k0, k1, v0]), arr_id);
        assert_eq!(pool.try_intern_array(arr_slice).unwrap(), arr_id);
        assert_eq!(
            pool.intern_view(ConstView::ArrayLiteral(&arr_slice)),
            arr_id
        );
        assert_eq!(pool.intern(Const::ArrayLiteral(arr_slice.to_vec())), arr_id);
        assert_eq!(pool.list_arena_len(), 3);

        let ta_id = pool.intern_typed_array(TypedArrayTag::U32, arr_slice.as_slice());
        assert_ne!(ta_id, arr_id);
        assert_eq!(pool.list_arena_len(), 6);
        assert_eq!(
            pool.try_intern_typed_array(TypedArrayTag::U32, vec![k0, k1, v0])
                .unwrap(),
            ta_id
        );
        assert_eq!(pool.list_arena_len(), 6);

        let props = [ObjectEntry::new(k0, v0), ObjectEntry::new(k1, v1)];
        let props_vec = vec![ObjectEntry::new(k0, v0), ObjectEntry::new(k1, v1)];
        let obj_id = pool.intern_object(props.as_slice());
        assert_eq!(pool.property_arena_len(), 2);
        assert_eq!(pool.intern_object(props_vec), obj_id);
        assert_eq!(pool.try_intern_object(props).unwrap(), obj_id);
        assert_eq!(pool.intern(Const::ObjectLiteral(props.to_vec())), obj_id);
        assert_eq!(pool.property_arena_len(), 2);

        // 2. Duplicate `push` appends a distinct ID while keeping `arr_id` / `obj_id` canonical!
        let arr_dup = pool.try_push_array(arr_slice.as_slice()).unwrap();
        let obj_dup = pool.try_push_object(props.as_slice()).unwrap();
        assert_ne!(arr_id, arr_dup);
        assert_ne!(obj_id, obj_dup);
        assert_eq!(pool.list_arena_len(), 9);
        assert_eq!(pool.property_arena_len(), 4);
        assert_eq!(
            pool.lookup_view(ConstView::ArrayLiteral(&arr_slice)),
            Some(arr_id)
        );
        assert_eq!(
            pool.lookup(&Const::ObjectLiteral(props.to_vec())),
            Some(obj_id)
        );

        // 3. Empty composites (`vec![]`, `&[]`, `[]`) & `PartialEq` across distinct arena offsets.
        let empty_arr_a = pool.push_array(vec![]);
        let empty_obj_a = pool.push_object(vec![]);
        let empty_ta_a = pool.push_typed_array(TypedArrayTag::I8, []);
        assert_eq!(pool.get(empty_arr_a), Some(ConstView::ArrayLiteral(&[])));
        assert_eq!(pool.get(empty_obj_a), Some(ConstView::ObjectLiteral(&[])));
        assert_eq!(
            pool.get(empty_ta_a),
            Some(ConstView::TypedArrayLiteral {
                tag: TypedArrayTag::I8,
                items: &[],
            })
        );
        let empty_cids: &[ConstId] = &[];
        let empty_entries: &[ObjectEntry] = &[];
        assert_eq!(pool.intern_array(empty_cids), empty_arr_a);
        assert_eq!(pool.intern_object(empty_entries), empty_obj_a);

        // Build a second pool where empty composites are pushed before non-empty ones
        // (`start == 0` vs `start == 9`) and then compare two pools with equal entry sequence
        // where one had `drop_index` + Debug formatting exercised.
        let mut p_left = ConstPool::new();
        let mut p_right = ConstPool::new();
        let l0 = p_left.push_array(vec![]);
        let _ = p_left.push_array([ConstId::new(0)]);
        let _ = p_right.push_array(vec![]);
        let _ = p_right.push_array([ConstId::new(0)]);
        assert_eq!(p_left, p_right);
        assert!(format!("{p_left:?}").contains("ArrayLiteral([])"));
        assert_eq!(p_left.intern_array([]), l0);

        // 4. `drop_index` preserves `PartialEq`, `lookup`, `lookup_view`, and earliest-ID parity on rebuild.
        let before_drop = pool.clone();
        pool.drop_index();
        assert!(!pool.has_index());
        assert_eq!(pool, before_drop);
        assert_eq!(
            pool.lookup_view(ConstView::ArrayLiteral(&arr_slice)),
            Some(arr_id)
        );
        assert_eq!(
            pool.lookup_view(ConstView::ObjectLiteral(&props)),
            Some(obj_id)
        );
        assert_eq!(pool.lookup(&Const::Undefined), None);
        assert!(!pool.has_index(), "lookup(&self) must not rebuild index");

        let c_undef = pool.try_intern(Const::Undefined).unwrap();
        assert!(pool.has_index());
        assert_eq!(pool.intern_array(arr_slice), arr_id);
        assert_eq!(pool.intern_object(props), obj_id);
        assert_eq!(pool.lookup(&Const::Undefined), Some(c_undef));

        // 5. Forced `HashTable` rehash across > 256 distinct composites (arrays, typed arrays, objects).
        let mut comp_ids = Vec::with_capacity(320);
        for i in 0..320u32 {
            let s = pool.intern(Const::Int32(10_000 + i));
            let cid = match i % 3 {
                0 => pool.intern_array([k0, s]),
                1 => pool.intern_typed_array(TypedArrayTag::I32, [s, k1]),
                _ => pool.intern_object([ObjectEntry::new(s, v0), ObjectEntry::new(k1, s)]),
            };
            comp_ids.push((i, s, cid));
        }
        let lists_after = pool.list_arena_len();
        let props_after = pool.property_arena_len();
        for &(i, s, expected_cid) in &comp_ids {
            let found = match i % 3 {
                0 => pool.intern_array([k0, s]),
                1 => pool.intern_typed_array(TypedArrayTag::I32, [s, k1]),
                _ => pool.intern_object([ObjectEntry::new(s, v0), ObjectEntry::new(k1, s)]),
            };
            assert_eq!(found, expected_cid);
        }
        assert_eq!(pool.list_arena_len(), lists_after);
        assert_eq!(pool.property_arena_len(), props_after);
    }

    #[test]
    fn overflow_atomicity_and_probe_before_append_at_capacity() {
        let mut pool = ConstPool::new();
        let c0 = pool.intern(Const::Int32(1));
        let c1 = pool.intern(Const::Int32(2));
        let arr = pool.intern_array([c0, c1]);
        let obj = pool.intern_object([ObjectEntry::new(c0, c1)]);

        let snap_len = pool.len(); // 4
        let snap_lists = pool.list_arena_len(); // 2
        let snap_props = pool.property_arena_len(); // 1

        // 1. Entry-count limit (`max_entries == snap_len`):
        //    - `try_intern_view` on existing scalar/array/object MUST succeed in O(1) with zero writes!
        //    - `try_intern_view` / `try_push_view` on any new entry MUST return `Err(ConstPoolOverflow)` atomically!
        let cap_entries = PoolLimits {
            max_entries: snap_len,
            ..PoolLimits::DEFAULT
        };
        assert_eq!(
            pool.try_intern_view_with_limits(ConstView::Int32(1), cap_entries),
            Ok(c0)
        );
        assert_eq!(
            pool.try_intern_view_with_limits(ConstView::ArrayLiteral(&[c0, c1]), cap_entries),
            Ok(arr)
        );
        assert_eq!(
            pool.try_intern_view_with_limits(
                ConstView::ObjectLiteral(&[ObjectEntry::new(c0, c1)]),
                cap_entries,
            ),
            Ok(obj)
        );
        assert_eq!(
            pool.try_intern_view_with_limits(ConstView::Int32(99), cap_entries),
            Err(ConstPoolOverflow)
        );
        assert_eq!(
            pool.try_push_view_with_limits(ConstView::ArrayLiteral(&[c0, c1]), cap_entries),
            Err(ConstPoolOverflow)
        );
        assert_eq!(pool.len(), snap_len);
        assert_eq!(pool.list_arena_len(), snap_lists);
        assert_eq!(pool.property_arena_len(), snap_props);
        assert_eq!(pool.lookup_view(ConstView::Int32(99)), None);

        // 2. Child-slice length limit (`max_child_len == 1`):
        let cap_child = PoolLimits {
            max_child_len: 1,
            ..PoolLimits::DEFAULT
        };
        let new_arr = [c1, c0];
        let new_props = [ObjectEntry::new(c1, c0), ObjectEntry::new(c0, c1)];
        assert_eq!(
            pool.try_push_view_with_limits(ConstView::ArrayLiteral(&new_arr), cap_child),
            Err(ConstPoolOverflow)
        );
        assert_eq!(
            pool.try_intern_view_with_limits(
                ConstView::TypedArrayLiteral {
                    tag: TypedArrayTag::U8,
                    items: &new_arr,
                },
                cap_child,
            ),
            Err(ConstPoolOverflow)
        );
        assert_eq!(
            pool.try_intern_view_with_limits(ConstView::ObjectLiteral(&new_props), cap_child),
            Err(ConstPoolOverflow)
        );
        assert_eq!(pool.len(), snap_len);
        assert_eq!(pool.list_arena_len(), snap_lists);
        assert_eq!(pool.property_arena_len(), snap_props);
        assert_eq!(pool.lookup_view(ConstView::ArrayLiteral(&new_arr)), None);
        assert_eq!(pool.lookup_view(ConstView::ObjectLiteral(&new_props)), None);

        // 3. List-arena & property-arena capacity limits (`max_list_arena == 3`, `max_prop_arena == 2`):
        let cap_arenas = PoolLimits {
            max_list_arena: snap_lists + 1,
            max_prop_arena: snap_props + 1,
            ..PoolLimits::DEFAULT
        };
        assert_eq!(
            pool.try_intern_view_with_limits(ConstView::ArrayLiteral(&[c0, c1]), cap_arenas),
            Ok(arr)
        );
        assert_eq!(
            pool.try_intern_view_with_limits(ConstView::ArrayLiteral(&new_arr), cap_arenas),
            Err(ConstPoolOverflow)
        );
        assert_eq!(
            pool.try_push_view_with_limits(ConstView::ObjectLiteral(&new_props), cap_arenas),
            Err(ConstPoolOverflow)
        );
        assert_eq!(pool.len(), snap_len);
        assert_eq!(pool.list_arena_len(), snap_lists);
        assert_eq!(pool.property_arena_len(), snap_props);
        assert_eq!(pool.lookup_view(ConstView::ArrayLiteral(&new_arr)), None);
        assert_eq!(pool.lookup_view(ConstView::ObjectLiteral(&new_props)), None);

        // 4. Post-`drop_index()` atomic rejection vs. at-capacity duplicate `try_intern_view` rebuild:
        pool.drop_index();
        assert!(!pool.has_index());
        assert_eq!(
            pool.try_push_view_with_limits(ConstView::Int32(99), cap_entries),
            Err(ConstPoolOverflow)
        );
        assert!(
            !pool.has_index(),
            "rejected try_push_view must leave dropped index None"
        );
        assert_eq!(
            pool.try_push_view_with_limits(ConstView::ArrayLiteral(&new_arr), cap_arenas),
            Err(ConstPoolOverflow)
        );
        assert!(!pool.has_index());
        assert_eq!(
            pool.try_intern_view_with_limits(ConstView::Int32(99), cap_entries),
            Err(ConstPoolOverflow)
        );
        assert!(
            !pool.has_index(),
            "rejected try_intern_view must leave dropped index None"
        );
        assert_eq!(
            pool.try_intern_view_with_limits(ConstView::ObjectLiteral(&new_props), cap_arenas),
            Err(ConstPoolOverflow)
        );
        assert!(!pool.has_index());
        assert_eq!(pool.len(), snap_len);
        assert_eq!(pool.list_arena_len(), snap_lists);
        assert_eq!(pool.property_arena_len(), snap_props);
        assert_eq!(pool.lookup_view(ConstView::Int32(99)), None);
        assert_eq!(pool.lookup_view(ConstView::ArrayLiteral(&new_arr)), None);
        assert_eq!(pool.lookup_view(ConstView::ObjectLiteral(&new_props)), None);

        // Duplicate `try_intern_view` after `drop_index()` at full capacity MUST rebuild
        // and publish `self.index` while returning the existing `ConstId` with zero arena growth!
        let full_cap = PoolLimits {
            max_entries: snap_len,
            max_child_len: 2,
            max_list_arena: snap_lists,
            max_prop_arena: snap_props,
        };
        assert_eq!(
            pool.try_intern_view_with_limits(ConstView::ArrayLiteral(&[c0, c1]), full_cap),
            Ok(arr)
        );
        assert!(pool.has_index());
        assert_eq!(pool.len(), snap_len);
        assert_eq!(pool.list_arena_len(), snap_lists);
        assert_eq!(pool.property_arena_len(), snap_props);

        // And a valid insertion after `drop_index()` within capacity rebuilds `self.index` and appends cleanly.
        pool.drop_index();
        assert!(!pool.has_index());
        let c99 = pool
            .try_intern_view_with_limits(ConstView::Int32(99), PoolLimits::DEFAULT)
            .unwrap();
        assert!(pool.has_index());
        assert_eq!(pool.len(), snap_len + 1);
        assert_eq!(pool.lookup_view(ConstView::Int32(99)), Some(c99));
    }

    #[test]
    fn object_literal_keys_before_values_canonical_order() {
        let mut pool = ConstPool::new();
        let mk0 = pool.push(Const::method_ref_with_kind(
            FuncId::new(10),
            LitMethodKind::Getter,
        ));
        let mv0 = pool.push(Const::method_ref_with_kind(
            FuncId::new(20),
            LitMethodKind::Method,
        ));
        let mk1 = pool.push(Const::method_ref_with_kind(
            FuncId::new(30),
            LitMethodKind::Setter,
        ));
        let mv1 = pool.push(Const::method_ref_with_kind(
            FuncId::new(40),
            LitMethodKind::GeneratorMethod,
        ));

        let entries = [ObjectEntry::new(mk0, mv0), ObjectEntry::new(mk1, mv1)];
        let owned = Const::ObjectLiteral(entries.to_vec());
        let obj = pool.push_object(entries);

        // 1. Direct child traversal on owned `Const`, borrowed `ConstView`, and `ConstPool`:
        //    MUST be `[k0, k1, v0, v1]`, never interleaved `[k0, v0, k1, v1]`!
        let want_children = vec![mk0, mk1, mv0, mv1];
        let mut owned_children = Vec::new();
        owned.for_each_child(|c| owned_children.push(c));
        assert_eq!(owned_children, want_children);

        let mut view_children = Vec::new();
        pool.get(obj)
            .unwrap()
            .for_each_child(|c| view_children.push(c));
        assert_eq!(view_children, want_children);

        let mut pool_children = Vec::new();
        pool.for_each_child(obj, |c| pool_children.push(c));
        assert_eq!(pool_children, want_children);

        // 2. `visit_method_refs` & `collect_method_refs` MUST encounter `[10, 30, 20, 40]`!
        let mut visited = Vec::new();
        pool.visit_method_refs(obj, |f, k| visited.push((f, k)));
        assert_eq!(
            visited,
            vec![
                (FuncId::new(10), LitMethodKind::Getter),
                (FuncId::new(30), LitMethodKind::Setter),
                (FuncId::new(20), LitMethodKind::Method),
                (FuncId::new(40), LitMethodKind::GeneratorMethod),
            ]
        );
        let mut collected = Vec::new();
        pool.collect_method_refs(obj, &mut collected);
        assert_eq!(
            collected,
            vec![
                FuncId::new(10),
                FuncId::new(30),
                FuncId::new(20),
                FuncId::new(40),
            ]
        );

        let idx = ConstMethodIndex::build(&pool);
        assert_eq!(
            idx.get(obj),
            &[
                FuncId::new(10),
                FuncId::new(20),
                FuncId::new(30),
                FuncId::new(40),
            ]
        );
    }

    #[test]
    fn const_composite_queries_and_unbounded_250_element_nested_method_refs() {
        let mut pool = ConstPool::new();
        let scalar = pool.intern(Const::Int32(42));
        let acc = pool.intern(Const::AccessorPlaceholder);
        assert!(!pool.is_composite(scalar));
        assert!(!pool.is_composite(acc));
        assert!(!pool.is_composite(ConstId::new(9999)));
        assert!(!pool.contains_method_ref(scalar));
        assert!(!pool.contains_method_ref(acc));
        assert!(!pool.contains_method_ref(ConstId::new(9999)));
        let mut none_children = Vec::new();
        pool.for_each_child(scalar, |c| none_children.push(c));
        pool.for_each_child(acc, |c| none_children.push(c));
        pool.for_each_child(ConstId::new(9999), |c| none_children.push(c));
        assert!(none_children.is_empty());

        // Build > 200 distinct nested MethodRefs across ArrayLiteral, TypedArrayLiteral,
        // and ObjectLiteral (keys + values + AccessorPlaceholder) to prove zero 64/128 truncation!
        let count = 240u32;
        let mut arr_items = Vec::with_capacity(count as usize);
        let mut expected_visit = Vec::with_capacity(count as usize);
        for i in 0..count {
            let fid = FuncId::new(1000 - i);
            let kind = match i % 5 {
                0 => LitMethodKind::Method,
                1 => LitMethodKind::Getter,
                2 => LitMethodKind::Setter,
                3 => LitMethodKind::GeneratorMethod,
                _ => LitMethodKind::AsyncGeneratorMethod,
            };
            let mref = pool.push(Const::method_ref_with_kind(fid, kind));
            let wrapped = match i % 4 {
                0 => mref,
                1 => pool.push_array([acc, mref]),
                2 => pool.push_typed_array(TypedArrayTag::U32, [scalar, mref]),
                _ => {
                    let key_id = pool.intern(Const::Int32(i));
                    pool.push_object([ObjectEntry::new(key_id, mref)])
                }
            };
            arr_items.push(wrapped);
            expected_visit.push((fid, kind));
        }
        // Duplicate an earlier node to verify each ConstId is visited at most once.
        arr_items.push(arr_items[0]);
        arr_items.push(ConstId::new(999_999));

        let big_arr = pool.push_array(arr_items);
        let root_buf = pool.push_array([big_arr]);
        assert!(pool.is_composite(big_arr));
        assert!(pool.is_composite(root_buf));
        assert!(pool.contains_method_ref(root_buf));

        let mut visited = Vec::new();
        pool.visit_method_refs(root_buf, |fid, kind| visited.push((fid, kind)));
        assert_eq!(visited.len(), count as usize);
        assert_eq!(visited, expected_visit);

        // Pre-seed `out` with one reachable FuncId to verify deduplication & order preservation.
        let pre_existing = FuncId::new(1000 - 5);
        let mut collected = vec![pre_existing];
        pool.collect_method_refs(root_buf, &mut collected);
        assert_eq!(collected.len(), count as usize);
        assert_eq!(collected[0], pre_existing);
        assert_eq!(collected[1], FuncId::new(1000));

        // ConstMethodIndex returns unique FuncIds sorted in ascending order and tracks pool_len.
        assert_eq!(ConstMethodIndex::default().pool_len(), 0);
        let index = ConstMethodIndex::build(&pool);
        assert_eq!(index.pool_len(), pool.len());
        assert!(index.contains_method_ref(root_buf));
        assert!(!index.contains_method_ref(scalar));
        assert!(!index.contains_method_ref(ConstId::new(999_999)));
        let expected_sorted: Vec<FuncId> = ((1000 - count + 1)..=1000).map(FuncId::new).collect();
        assert_eq!(index.get(root_buf), expected_sorted.as_slice());
        assert!(Arc::ptr_eq(
            index.get_arc(root_buf).unwrap(),
            index.get_arc(big_arr).unwrap(),
        ));

        // Subsequent pool growth is detectable via `pool.len() != index.pool_len()`.
        let post_growth = pool.push(Const::method_ref(FuncId::new(2000)));
        assert!(pool.len() > index.pool_len());
        assert_eq!(index.get(post_growth), &[]);
        let rebuilt = ConstMethodIndex::build(&pool);
        assert_eq!(rebuilt.pool_len(), pool.len());
        assert_eq!(rebuilt.get(post_growth), &[FuncId::new(2000)]);
    }

    #[test]
    fn const_method_index_diamond_arc_sharing_cycles_and_256kib_stack_3000_chain() {
        // 1. Deep ArrayLiteral + ObjectLiteral diamond DAG zero-copy Arc::ptr_eq sharing.
        let mut pool = ConstPool::new();
        let key_0 = pool.intern(Const::Int32(0));
        let leaf_m = pool.intern(Const::method_ref(FuncId::new(42)));
        let mut layer = leaf_m;
        for _ in 0..48 {
            let left = pool.push_object([ObjectEntry::new(key_0, layer)]);
            let right = pool.push_array(vec![layer]);
            layer = pool.push_array(vec![left, right]);
        }
        let diamond_index = ConstMethodIndex::build(&pool);
        assert_eq!(diamond_index.get(layer), &[FuncId::new(42)]);
        assert!(Arc::ptr_eq(
            diamond_index.get_arc(leaf_m).unwrap(),
            diamond_index.get_arc(layer).unwrap(),
        ));
        let mut diamond_funcs = Vec::new();
        pool.collect_method_refs(layer, &mut diamond_funcs);
        assert_eq!(diamond_funcs, vec![FuncId::new(42)]);
        assert!(pool.contains_method_ref(layer));

        // 2. Self-cycle, 3-cycle across ArrayLiteral -> TypedArrayLiteral -> ObjectLiteral,
        //    and forward ConstId edges.
        let mut cyc_pool = ConstPool::new();
        // c0: self-referential ArrayLiteral with no MethodRef -> empty!
        let c0 = cyc_pool.push_array(vec![ConstId::new(0)]);
        // c1 -> [c2, c4(forward)], c2 -> TypedArrayLiteral[c3], c3 -> ObjectLiteral[(c1, c5(forward))]
        let c1 = cyc_pool.push_array(vec![ConstId::new(2), ConstId::new(4), ConstId::new(8888)]);
        let c2 = cyc_pool.push_typed_array(TypedArrayTag::U32, [ConstId::new(3)]);
        let c3 = cyc_pool.push_object([ObjectEntry::new(ConstId::new(1), ConstId::new(5))]);
        let c4 = cyc_pool.push(Const::method_ref(FuncId::new(9)));
        let c5 = cyc_pool.push(Const::method_ref(FuncId::new(3)));
        let c6 = cyc_pool.push_array(vec![c1]);

        assert!(!cyc_pool.contains_method_ref(c0));
        let mut c0_refs = Vec::new();
        cyc_pool.collect_method_refs(c0, &mut c0_refs);
        assert!(c0_refs.is_empty());

        for cid in [c1, c2, c3, c6] {
            assert!(cyc_pool.contains_method_ref(cid));
        }
        let mut c1_encounter = Vec::new();
        cyc_pool.collect_method_refs(c1, &mut c1_encounter);
        // From c1: c2 -> c3 -> c5(FuncId(3)), then c4(FuncId(9)).
        assert_eq!(c1_encounter, vec![FuncId::new(3), FuncId::new(9)]);

        let cyc_idx = ConstMethodIndex::build(&cyc_pool);
        assert_eq!(cyc_idx.get(c0), &[]);
        assert!(!cyc_idx.contains_method_ref(c0));
        assert_eq!(cyc_idx.get(c4), &[FuncId::new(9)]);
        assert_eq!(cyc_idx.get(c5), &[FuncId::new(3)]);
        for cid in [c1, c2, c3, c6] {
            assert_eq!(cyc_idx.get(cid), &[FuncId::new(3), FuncId::new(9)]);
        }
        assert!(Arc::ptr_eq(
            cyc_idx.get_arc(c1).unwrap(),
            cyc_idx.get_arc(c3).unwrap(),
        ));
        assert!(Arc::ptr_eq(
            cyc_idx.get_arc(c1).unwrap(),
            cyc_idx.get_arc(c6).unwrap(),
        ));

        // 3. 3,000-deep forward & backward ArrayLiteral / ObjectLiteral chains on a 256 KiB stack.
        let handle = std::thread::Builder::new()
            .name("const-3000-256k".into())
            .stack_size(256 * 1024)
            .spawn(|| {
                let depth = 3_000u32;
                let mut fwd_pool = ConstPool::new();
                // Forward chain: 0 -> 1 -> ... -> 2999 -> 3000 (MethodRef(77)),
                // with forward key ConstId(3001) (`AccessorPlaceholder`) on odd ObjectLiteral steps.
                let fwd_key = ConstId::new(depth + 1);
                for i in 0..depth {
                    let next = ConstId::new(i + 1);
                    if i % 2 == 0 {
                        let _ = fwd_pool.push_array([next]);
                    } else {
                        let _ = fwd_pool.push_object([ObjectEntry::new(fwd_key, next)]);
                    }
                }
                let leaf = fwd_pool.push(Const::method_ref(FuncId::new(77)));
                let pushed_key = fwd_pool.push(Const::AccessorPlaceholder);
                assert_eq!(pushed_key, fwd_key);
                let head = ConstId::new(0);

                assert!(fwd_pool.contains_method_ref(head));
                let mut out = Vec::new();
                fwd_pool.collect_method_refs(head, &mut out);
                assert_eq!(out, vec![FuncId::new(77)]);

                let idx = ConstMethodIndex::build(&fwd_pool);
                assert_eq!(idx.get(head), &[FuncId::new(77)]);
                assert!(Arc::ptr_eq(
                    idx.get_arc(head).unwrap(),
                    idx.get_arc(leaf).unwrap(),
                ));

                // Backward 3,000-deep alternating ArrayLiteral / ObjectLiteral chain.
                let mut bwd_pool = ConstPool::new();
                let bwd_key = bwd_pool.push(Const::AccessorPlaceholder);
                let bwd_leaf = bwd_pool.push(Const::method_ref(FuncId::new(88)));
                let mut bwd_cur = bwd_leaf;
                for i in 0..depth {
                    bwd_cur = if i % 2 == 0 {
                        bwd_pool.push_array([bwd_cur])
                    } else {
                        bwd_pool.push_object([ObjectEntry::new(bwd_key, bwd_cur)])
                    };
                }
                assert!(bwd_pool.contains_method_ref(bwd_cur));
                let mut bwd_out = Vec::new();
                bwd_pool.collect_method_refs(bwd_cur, &mut bwd_out);
                assert_eq!(bwd_out, vec![FuncId::new(88)]);
                let bwd_idx = ConstMethodIndex::build(&bwd_pool);
                assert_eq!(bwd_idx.get(bwd_cur), &[FuncId::new(88)]);
                assert!(Arc::ptr_eq(
                    bwd_idx.get_arc(bwd_cur).unwrap(),
                    bwd_idx.get_arc(bwd_leaf).unwrap(),
                ));
            })
            .expect("spawn 256k thread");
        handle.join().expect("256k thread must not overflow stack");
    }

    #[test]
    fn approx_heap_bytes_grows_monotonically_and_tracks_packed_arenas_and_index() {
        let mut pool = ConstPool::new();
        let b0 = pool.approx_heap_bytes();
        assert_eq!(b0, 0);

        let mut prev = b0;
        let mut last_id = ConstId::new(0);
        for i in 0..32u32 {
            last_id = pool.intern(Const::Int32(i));
            let cur = pool.approx_heap_bytes();
            assert!(cur >= prev, "scalar intern must not shrink heap bytes");
            prev = cur;
        }
        let b_scalars = prev;
        assert!(b_scalars > b0);

        let arr = pool.push_array([ConstId::new(0), last_id]);
        let b_arr = pool.approx_heap_bytes();
        assert!(
            b_arr > b_scalars,
            "first array literal must grow packed lists arena"
        );

        let tarr = pool.push_typed_array(TypedArrayTag::I32, [ConstId::new(0), ConstId::new(1)]);
        let b_tarr = pool.approx_heap_bytes();
        assert!(b_tarr >= b_arr);

        let _obj = pool.push_object([ObjectEntry::new(arr, tarr)]);
        let b_obj = pool.approx_heap_bytes();
        assert!(
            b_obj > b_tarr,
            "first object literal must grow packed properties arena"
        );

        pool.drop_index();
        let b_dropped = pool.approx_heap_bytes();
        assert!(
            b_dropped < b_obj,
            "dropping dedup index must reduce approx_heap_bytes"
        );
        assert!(b_dropped > 0);
    }
}
