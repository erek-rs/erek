//! Typed constant pool and whole-pool method-reference indexing (`#57` `R3-H9`,
//! `#72`, `#77`, `#148`): literal-array table indices and container offsets
//! stay in the file layer; the IR stores semantic [`Const`] values and
//! [`ConstId`]-linked literal shapes with lossless tag fidelity.
//!
//! The pool is append-only (`T1`): pushing or interning a constant never
//! changes an existing [`ConstId`]. Array/object/typed-array/buffer-ref literal
//! shapes reference child constants via [`ConstId`], keeping [`Const`] flat and
//! non-recursive. Deduplication uses `hashbrown::HashTable<u32>` indexing
//! `consts: Vec<Const>` directly with zero duplicate [`Const`] clones (`#72`).
//!
//! # Canonical Traversal & Memoized `MethodRef` Queries
//!
//! - **Direct child inspection**: [`Const::is_composite`], [`Const::for_each_child`],
//!   [`ConstPool::is_composite`], and [`ConstPool::for_each_child`] expose one
//!   canonical left-to-right child ordering across [`Const::ArrayLiteral`],
//!   [`Const::TypedArrayLiteral`], [`Const::ObjectLiteral`] (`keys` followed by
//!   `values`), and [`Const::LiteralBufferRef`].
//! - **Per-root cycle-safe iterative queries**: [`ConstPool::visit_method_refs`],
//!   [`ConstPool::collect_method_refs`], and [`ConstPool::contains_method_ref`]
//!   fast-path out-of-bounds and non-`MethodRef` scalar entries in `O(1)` time
//!   with zero heap allocations (and [`ConstPool::visit_method_refs`] /
//!   [`ConstPool::contains_method_ref`] also fast-path direct
//!   [`Const::MethodRef`] roots with zero allocations, while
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
//! use erek_ir::consts::{Const, ConstMethodIndex, ConstPool, LitMethodKind};
//! use erek_ir::FuncId;
//!
//! let mut pool = ConstPool::new();
//! let k_get = pool.intern(Const::Int32(0));
//! let m_get = pool.intern(Const::method_ref_with_kind(FuncId::new(2), LitMethodKind::Getter));
//! let m_run = pool.intern(Const::method_ref(FuncId::new(1)));
//! let obj = pool.push_object(vec![k_get], vec![m_get]);
//! let root = pool.push_array(vec![obj, m_run, obj]);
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

/// Capacity overflow error returned by [`ConstPool::try_push`] and
/// [`ConstPool::try_intern`] when the pool count reaches `u32::MAX`
/// (`ConstId(u32::MAX)` is reserved as an unmapped sentinel; `#77`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("ConstPool entry count reached u32::MAX sentinel limit")]
pub struct ConstPoolOverflow;

/// Method-literal tag kind carried by [`Const::MethodRef`] (`#57` `R3-H9`).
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

/// Element tag of a homogeneous [`Const::TypedArrayLiteral`] (`LiteralTag::ARRAY_*`, `#57` `R3-H9`).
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

/// A typed constant value.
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
    /// A 1-byte literal tag value (`LiteralTag::TAGVALUE` / `Integer8`).
    Int8(u8),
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
    /// `LiteralTag::ACCESSOR` byte payload.
    Accessor(u8),
    /// `LiteralTag::METHODAFFILIATE` `u16` payload.
    MethodAffiliate(u16),
    /// `LiteralTag::BUILTINTYPEINDEX` `u8` payload.
    BuiltinTypeIndex(u8),
    /// `LiteralTag::ETS_IMPLEMENTS` symbol payload.
    EtsImplements(Sym),
    /// `LiteralTag::NULLVALUE` `u8` payload (distinct from JS `Const::Null` tag).
    LitNull(u8),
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
    /// An object literal shape (`createobjectwithbuffer`): parallel key
    /// and value [`ConstId`] lists; `keys[i]` names `values[i]`.
    ObjectLiteral {
        /// Property keys (typically [`Const::String`]).
        keys: Vec<ConstId>,
        /// Property values.
        values: Vec<ConstId>,
    },
    /// Nested literal-buffer reference (`LiteralTag::LITERALBUFFERINDEX`)
    /// pointing to a pooled array [`ConstId`].
    LiteralBufferRef(ConstId),
    /// A reference to a function in the module's function table with its
    /// literal method-tag kind (`#57` `R3-H9`).
    MethodRef {
        /// Target function in `Module::functions`.
        func: FuncId,
        /// Literal method tag kind (`Method`, `Getter`, `Setter`, ...).
        kind: LitMethodKind,
    },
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

    /// Interpret a [`Const::Number`] payload as `f64`; `None` for other
    /// variants.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Const::Number(bits) => Some(f64::from_bits(*bits)),
            _ => None,
        }
    }

    /// Interpret a [`Const::Float32`] payload as `f32`; `None` for other
    /// variants.
    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Const::Float32(bits) => Some(f32::from_bits(*bits)),
            _ => None,
        }
    }

    /// Interpret a [`Const::Int64`] payload as `i64`; `None` for other
    /// variants.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Const::Int64(v) => Some(*v),
            _ => None,
        }
    }

    /// Interpret a [`Const::UInt64`] payload as `u64`; `None` for other
    /// variants.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Const::UInt64(v) => Some(*v),
            _ => None,
        }
    }

    /// Return `true` when this constant is a composite container referencing
    /// child [`ConstId`]s ([`Self::ArrayLiteral`], [`Self::TypedArrayLiteral`],
    /// [`Self::ObjectLiteral`], or [`Self::LiteralBufferRef`]).
    #[must_use]
    #[inline]
    pub const fn is_composite(&self) -> bool {
        matches!(
            self,
            Self::ArrayLiteral(_)
                | Self::TypedArrayLiteral { .. }
                | Self::ObjectLiteral { .. }
                | Self::LiteralBufferRef(_)
        )
    }

    /// Visit every direct child [`ConstId`] of a composite [`Const`] in
    /// deterministic left-to-right order (`N20`):
    /// - [`Self::ArrayLiteral`] and [`Self::TypedArrayLiteral`]: `items` in
    ///   slice order;
    /// - [`Self::ObjectLiteral`]: `keys` in slice order followed by `values` in
    ///   slice order;
    /// - [`Self::LiteralBufferRef`]: the single target [`ConstId`];
    /// - All scalar and [`Self::MethodRef`] variants: zero children.
    #[inline]
    pub fn for_each_child(&self, mut f: impl FnMut(ConstId)) {
        match self {
            Self::ArrayLiteral(items) | Self::TypedArrayLiteral { items, .. } => {
                for &cid in items {
                    f(cid);
                }
            }
            Self::ObjectLiteral { keys, values } => {
                for &cid in keys {
                    f(cid);
                }
                for &cid in values {
                    f(cid);
                }
            }
            Self::LiteralBufferRef(inner) => f(*inner),
            Self::Undefined
            | Self::Hole
            | Self::Null
            | Self::Bool(_)
            | Self::Int8(_)
            | Self::Int32(_)
            | Self::Float32(_)
            | Self::Number(_)
            | Self::Int64(_)
            | Self::UInt64(_)
            | Self::Accessor(_)
            | Self::MethodAffiliate(_)
            | Self::BuiltinTypeIndex(_)
            | Self::EtsImplements(_)
            | Self::LitNull(_)
            | Self::String(_)
            | Self::BigInt(_)
            | Self::MethodRef { .. } => {}
        }
    }

    #[inline]
    fn child_count(&self) -> usize {
        match self {
            Self::ArrayLiteral(items) | Self::TypedArrayLiteral { items, .. } => items.len(),
            Self::ObjectLiteral { keys, values } => keys.len() + values.len(),
            Self::LiteralBufferRef(_) => 1,
            _ => 0,
        }
    }

    #[inline]
    fn child_at(&self, idx: usize) -> Option<ConstId> {
        match self {
            Self::ArrayLiteral(items) | Self::TypedArrayLiteral { items, .. } => {
                items.get(idx).copied()
            }
            Self::ObjectLiteral { keys, values } => {
                if idx < keys.len() {
                    Some(keys[idx])
                } else {
                    values.get(idx - keys.len()).copied()
                }
            }
            Self::LiteralBufferRef(inner) => (idx == 0).then_some(*inner),
            _ => None,
        }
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

    fn rebuild(consts: &[Const]) -> Self {
        let hasher = RandomState::new();
        let mut table = HashTable::with_capacity(consts.len());
        for (i, c) in consts.iter().enumerate() {
            let hash = hasher.hash_one(c);
            if table
                .find(hash, |&existing_id| &consts[existing_id as usize] == c)
                .is_none()
            {
                let raw_id = i as u32;
                table.insert_unique(hash, raw_id, |&existing_id| {
                    hasher.hash_one(&consts[existing_id as usize])
                });
            }
        }
        Self { hasher, table }
    }
}

#[inline]
const fn check_const_capacity(cur_len: usize) -> Result<u32, ConstPoolOverflow> {
    if cur_len >= (u32::MAX as usize) {
        return Err(ConstPoolOverflow);
    }
    Ok(cur_len as u32)
}

/// Append-only pool of typed constants (`T1`) supporting both unguarded
/// [`Self::push`] and deduplicating [`Self::intern`] without cloning map keys
/// (`#72`, `#77`).
#[derive(Clone)]
pub struct ConstPool {
    consts: Vec<Const>,
    index: Option<ConstIndex>,
}

impl Default for ConstPool {
    fn default() -> Self {
        Self {
            consts: Vec::new(),
            index: Some(ConstIndex::new()),
        }
    }
}

impl fmt::Debug for ConstPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConstPool")
            .field("consts", &self.consts)
            .field("has_index", &self.has_index())
            .finish()
    }
}

impl PartialEq for ConstPool {
    fn eq(&self, other: &Self) -> bool {
        self.consts == other.consts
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
    /// [`Const`] entries (`#72`).
    ///
    /// [`Self::get`] and [`Self::lookup`] remain total after `drop_index()`,
    /// and subsequent [`Self::push`] / [`Self::intern`] calls rebuild the index
    /// automatically.
    pub fn drop_index(&mut self) {
        self.index = None;
    }

    /// Whether the hash-table deduplication index is currently resident.
    #[must_use]
    #[inline]
    pub fn has_index(&self) -> bool {
        self.index.is_some()
    }

    fn ensure_index(&mut self) {
        if self.index.is_none() {
            self.index = Some(ConstIndex::rebuild(&self.consts));
        }
    }

    /// Look up the canonical (first-inserted) [`ConstId`] equal to `c` without
    /// mutating the pool.
    ///
    /// Uses `O(1)` hash lookup when [`Self::has_index`] is `true`, or a total
    /// `O(len)` scan over `consts` after [`Self::drop_index`].
    #[must_use]
    pub fn lookup(&self, c: &Const) -> Option<ConstId> {
        if let Some(index) = &self.index {
            let hash = index.hasher.hash_one(c);
            return index
                .table
                .find(hash, |&id| &self.consts[id as usize] == c)
                .copied()
                .map(ConstId::new);
        }
        self.consts
            .iter()
            .position(|existing| existing == c)
            .map(|idx| ConstId::new(idx as u32))
    }

    /// Fallibly append a constant unconditionally, returning [`ConstPoolOverflow`]
    /// if the pool has reached `u32::MAX` entries (`#77`).
    ///
    /// Preserves `or_insert` index semantics: if an equal [`Const`] was already
    /// present, its earlier [`ConstId`] remains the canonical target for
    /// [`Self::lookup`] and [`Self::intern`].
    pub fn try_push(&mut self, c: Const) -> Result<ConstId, ConstPoolOverflow> {
        let raw = check_const_capacity(self.consts.len())?;
        self.ensure_index();
        self.consts.push(c);
        let Some(index) = &mut self.index else {
            unreachable!("ensure_index populated self.index");
        };
        let inserted = &self.consts[raw as usize];
        let hash = index.hasher.hash_one(inserted);
        if index
            .table
            .find(hash, |&id| &self.consts[id as usize] == inserted)
            .is_none()
        {
            let consts = &self.consts;
            index.table.insert_unique(hash, raw, |&existing_id| {
                index.hasher.hash_one(&consts[existing_id as usize])
            });
        }
        Ok(ConstId::new(raw))
    }

    /// Append a constant unconditionally, returning its [`ConstId`]. Ids are
    /// stable: a push never renumbers earlier entries.
    pub fn push(&mut self, c: Const) -> ConstId {
        self.try_push(c).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible deduplicating append: returns the existing canonical [`ConstId`]
    /// if an equal [`Const`] was already interned or pushed, otherwise appends
    /// `c` (or returns [`ConstPoolOverflow`] if the pool is at `u32::MAX`).
    pub fn try_intern(&mut self, c: Const) -> Result<ConstId, ConstPoolOverflow> {
        self.ensure_index();
        let Some(index) = &mut self.index else {
            unreachable!("ensure_index populated self.index");
        };
        let hash = index.hasher.hash_one(&c);
        if let Some(&id) = index.table.find(hash, |&id| self.consts[id as usize] == c) {
            return Ok(ConstId::new(id));
        }
        let raw = check_const_capacity(self.consts.len())?;
        self.consts.push(c);
        let consts = &self.consts;
        index.table.insert_unique(hash, raw, |&existing_id| {
            index.hasher.hash_one(&consts[existing_id as usize])
        });
        Ok(ConstId::new(raw))
    }

    /// Deduplicating append: returns the existing [`ConstId`] if an identical
    /// [`Const`] was already interned or pushed, otherwise appends it.
    pub fn intern(&mut self, c: Const) -> ConstId {
        self.try_intern(c).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Convenience helper appending a [`Const::ArrayLiteral`].
    pub fn push_array(&mut self, items: Vec<ConstId>) -> ConstId {
        self.push(Const::ArrayLiteral(items))
    }

    /// Convenience helper appending a [`Const::ObjectLiteral`].
    pub fn push_object(&mut self, keys: Vec<ConstId>, values: Vec<ConstId>) -> ConstId {
        self.push(Const::ObjectLiteral { keys, values })
    }

    /// Look up a constant by id; `None` for an id the pool never issued
    /// (library rule: no panics on data).
    #[must_use]
    pub fn get(&self, id: ConstId) -> Option<&Const> {
        self.consts.get(id.index())
    }

    /// Number of constants in the pool.
    #[must_use]
    pub fn len(&self) -> usize {
        self.consts.len()
    }

    /// Whether the pool is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.consts.is_empty()
    }

    /// Return `true` iff `id` resolves to a composite constant in this pool
    /// (see [`Const::is_composite`]).
    #[must_use]
    #[inline]
    pub fn is_composite(&self, id: ConstId) -> bool {
        self.get(id).is_some_and(Const::is_composite)
    }

    /// Visit every direct child [`ConstId`] of `id` in deterministic
    /// left-to-right order (see [`Const::for_each_child`]); no-op when `id` is
    /// out of bounds or non-composite.
    #[inline]
    pub fn for_each_child(&self, id: ConstId, f: impl FnMut(ConstId)) {
        if let Some(c) = self.get(id) {
            Const::for_each_child(c, f);
        }
    }

    /// Visit every [`Const::MethodRef`] reachable from `root` in deterministic
    /// left-to-right pre-order (`N20`), visiting each distinct [`ConstId`] at
    /// most once with zero arbitrary node-count truncation.
    ///
    /// Out-of-bounds, scalar, and direct [`Const::MethodRef`] roots execute in
    /// `O(1)` time with zero heap allocations. Composite literals traverse an
    /// explicit heap workstack guarded by [`HybridBitSet`] (`O(1)` call stack,
    /// cycle-safe, `256 KiB`-stack safe).
    pub fn visit_method_refs(&self, root: ConstId, mut f: impl FnMut(FuncId, LitMethodKind)) {
        let Some(root_const) = self.get(root) else {
            return;
        };
        match root_const {
            Const::MethodRef { func, kind } => {
                f(*func, *kind);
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
                Const::MethodRef { func, kind } => f(*func, *kind),
                _ if c.is_composite() => {
                    scratch.clear();
                    c.for_each_child(|child| {
                        if let Some(child_const) = self.get(child)
                            && (child_const.is_composite()
                                || matches!(child_const, Const::MethodRef { .. }))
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

    /// Append every unique [`FuncId`] reachable via [`Const::MethodRef`] from
    /// `root` to `out` in deterministic first-encounter pre-order (`N20`),
    /// deduplicating against both pre-existing items in `out` and shared
    /// diamond constant DAGs.
    ///
    /// Out-of-bounds and non-`MethodRef` scalar roots return in `O(1)` time
    /// with zero allocations and zero scans of `out`. When `root` emits one or
    /// more [`Const::MethodRef`]s, pre-existing items in `out` are scanned once
    /// (`O(|out|)`) to seed [`HybridBitSet`] deduplication; callers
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
    /// [`Const::MethodRef`], short-circuiting on the first match (`O(1)` and
    /// zero heap allocations on scalar or direct [`Const::MethodRef`] roots).
    #[must_use]
    pub fn contains_method_ref(&self, root: ConstId) -> bool {
        let Some(root_const) = self.get(root) else {
            return false;
        };
        match root_const {
            Const::MethodRef { .. } => return true,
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
                if matches!(child_const, Const::MethodRef { .. }) {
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
/// to the unique [`FuncId`]s reachable via nested [`Const::MethodRef`] entries,
/// sorted in ascending [`FuncId`] order (`N20`).
///
/// Built iteratively once per snapshot with output-sensitive complexity (let
/// `V = |ConstPool|` and `E` be the total number of composite child-reference
/// edges across the pool):
/// - **Single-contributor & diamond-DAG fast path (`O(V + E)`)**: a single
///   bottom-up pass (`0..pool.len()`) traverses all `V` entries and `E` child
///   edges, resolving every scalar constant, every [`Const::MethodRef`], and
///   every append-only composite whose children precede it while sharing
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
        let n = pool.consts.len();
        let mut by_const: Vec<Option<Arc<[FuncId]>>> = vec![None; n];
        let mut done: Vec<bool> = vec![false; n];
        let mut has_unresolved = false;

        for (i, c) in pool.consts.iter().enumerate() {
            match c {
                Const::MethodRef { func, .. } => {
                    by_const[i] = Some(Arc::from([*func]));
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
                let c = &pool.consts[u_idx];
                if *cursor < c.child_count() {
                    let Some(child) = c.child_at(*cursor) else {
                        *cursor += 1;
                        continue;
                    };
                    *cursor += 1;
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
                            pool.consts[u_idx].for_each_child(|child| {
                                let v = child.index();
                                if v < n && v != u_idx && done[v] {
                                    acc.include(by_const[v].as_ref());
                                }
                            });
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
                                pool.consts[w].for_each_child(|child| {
                                    let v = child.index();
                                    if v < n && done[v] {
                                        acc.include(by_const[v].as_ref());
                                    }
                                });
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

    /// Return the unique [`FuncId`]s reachable via [`Const::MethodRef`] from
    /// `id` sorted in ascending [`FuncId`] order (`&[]` when absent, empty, or
    /// out of bounds).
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

    /// Return `true` iff `id` reaches at least one [`Const::MethodRef`].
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
    fn const_pool_round_trip_and_intern() {
        assert!(
            std::mem::size_of::<Const>() <= 48,
            "Const size {} exceeded 48B",
            std::mem::size_of::<Const>()
        );
        let mut pool = ConstPool::new();
        let sym = Sym::new(0);
        let c_one = pool.intern(Const::number(1.0));
        let c_null = pool.intern(Const::Null);
        let c_nested_arr = pool.push_array(vec![c_null]);
        let c_str = pool.intern(Const::String(sym));
        let c_two = pool.intern(Const::number(2.0));
        let c_false = pool.intern(Const::Bool(false));
        let c_mref = pool.intern(Const::method_ref(FuncId::new(3)));

        let values = [
            Const::Undefined,
            Const::Hole,
            Const::Null,
            Const::Bool(true),
            Const::Int8(7),
            Const::Int32(0x1234_5678),
            Const::float32(-1.5),
            Const::number(-0.0),
            Const::number(f64::NAN),
            Const::Int64(-42),
            Const::UInt64(u64::MAX),
            Const::Accessor(1),
            Const::MethodAffiliate(2),
            Const::BuiltinTypeIndex(5),
            Const::EtsImplements(sym),
            Const::LitNull(0),
            Const::String(sym),
            Const::BigInt(sym),
            Const::ArrayLiteral(vec![c_one, c_nested_arr]),
            Const::TypedArrayLiteral {
                tag: TypedArrayTag::I32,
                items: vec![c_one],
            },
            Const::ObjectLiteral {
                keys: vec![c_str, c_two],
                values: vec![c_false, c_mref],
            },
            Const::LiteralBufferRef(c_nested_arr),
            Const::method_ref_with_kind(FuncId::new(7), LitMethodKind::Getter),
        ];
        let ids: Vec<ConstId> = values.iter().cloned().map(|c| pool.push(c)).collect();
        for (id, want) in ids.iter().zip(values.iter()) {
            assert_eq!(pool.get(*id), Some(want));
        }
        assert_eq!(pool.intern(Const::Null), c_null);
        assert_eq!(pool.get(ids[6]).and_then(Const::as_f32), Some(-1.5));
        assert_eq!(pool.get(ids[7]).and_then(Const::as_f64), Some(-0.0));
        assert!(pool.get(ids[8]).and_then(Const::as_f64).unwrap().is_nan());
        assert_eq!(pool.get(ids[9]).and_then(Const::as_i64), Some(-42));
        assert_eq!(pool.get(ids[10]).and_then(Const::as_u64), Some(u64::MAX));
        assert_eq!(pool.get(ConstId::new(999)), None);
    }

    #[test]
    fn const_pool_push_preserves_first_id_drop_index_lookup_and_no_key_cloning() {
        let mut pool = ConstPool::new();
        assert!(pool.has_index());

        // `push` with a heap-backed `ArrayLiteral` must keep its original `Vec` buffer
        // in `pool.consts` without cloning a second `Vec` into the hash index.
        let items = vec![ConstId::new(0), ConstId::new(1), ConstId::new(2)];
        let items_ptr = items.as_ptr();
        let arr_first = pool.push(Const::ArrayLiteral(items));
        let Some(Const::ArrayLiteral(stored)) = pool.get(arr_first) else {
            panic!("expected ArrayLiteral");
        };
        assert_eq!(
            stored.as_ptr(),
            items_ptr,
            "push must move Const into Vec without reallocating or cloning"
        );

        // Duplicate `push` appends a distinct ID while keeping `arr_first` canonical!
        let arr_dup = pool.push(Const::ArrayLiteral(vec![
            ConstId::new(0),
            ConstId::new(1),
            ConstId::new(2),
        ]));
        assert_ne!(arr_first, arr_dup);
        let probe = Const::ArrayLiteral(vec![ConstId::new(0), ConstId::new(1), ConstId::new(2)]);
        assert_eq!(pool.lookup(&probe), Some(arr_first));
        assert_eq!(pool.intern(probe.clone()), arr_first);

        // `drop_index` preserves `PartialEq`, `lookup`, and `or_insert` first-ID parity on rebuild.
        let before_drop = pool.clone();
        pool.drop_index();
        assert!(!pool.has_index());
        assert_eq!(pool, before_drop);
        assert_eq!(pool.lookup(&probe), Some(arr_first));
        assert_eq!(pool.lookup(&Const::Undefined), None);
        assert!(!pool.has_index(), "lookup(&self) must not rebuild index");

        let c_undef = pool.try_intern(Const::Undefined).unwrap();
        assert!(pool.has_index());
        assert_eq!(pool.intern(probe), arr_first);
        assert_eq!(pool.lookup(&Const::Undefined), Some(c_undef));

        assert_eq!(
            check_const_capacity((u32::MAX as usize) - 1),
            Ok(u32::MAX - 1)
        );
        assert_eq!(
            check_const_capacity(u32::MAX as usize),
            Err(ConstPoolOverflow)
        );
    }

    #[test]
    fn const_composite_queries_and_unbounded_250_element_nested_method_refs() {
        let mut pool = ConstPool::new();
        let scalar = pool.intern(Const::Int32(42));
        assert!(!pool.is_composite(scalar));
        assert!(!pool.is_composite(ConstId::new(9999)));
        assert!(!pool.contains_method_ref(scalar));
        assert!(!pool.contains_method_ref(ConstId::new(9999)));
        let mut none_children = Vec::new();
        pool.for_each_child(scalar, |c| none_children.push(c));
        pool.for_each_child(ConstId::new(9999), |c| none_children.push(c));
        assert!(none_children.is_empty());

        // Build > 200 distinct nested MethodRefs across ArrayLiteral, TypedArrayLiteral,
        // ObjectLiteral (keys + values), and LiteralBufferRef to prove zero 64/128 truncation!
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
                1 => pool.push(Const::LiteralBufferRef(mref)),
                2 => pool.push(Const::TypedArrayLiteral {
                    tag: TypedArrayTag::U32,
                    items: vec![scalar, mref],
                }),
                _ => {
                    let key_id = pool.intern(Const::Int32(i));
                    pool.push_object(vec![key_id], vec![mref])
                }
            };
            arr_items.push(wrapped);
            expected_visit.push((fid, kind));
        }
        // Duplicate an earlier node to verify each ConstId is visited at most once.
        arr_items.push(arr_items[0]);
        arr_items.push(ConstId::new(999_999));

        let big_arr = pool.push_array(arr_items);
        let root_buf = pool.push(Const::LiteralBufferRef(big_arr));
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
        // 1. Diamond DAG zero-copy Arc::ptr_eq sharing + forward & cyclic SCCs.
        let mut pool = ConstPool::new();
        let leaf_m = pool.intern(Const::method_ref(FuncId::new(42)));
        let mut layer = leaf_m;
        for _ in 0..48 {
            let left = pool.push(Const::LiteralBufferRef(layer));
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

        // 2. Self-cycle, 3-cycle, and forward ConstId edges.
        let mut cyc_pool = ConstPool::new();
        // c0: self-cycle with no MethodRef -> empty!
        let c0 = cyc_pool.push(Const::LiteralBufferRef(ConstId::new(0)));
        // c1 -> [c2, c4(forward)], c2 -> c3, c3 -> [c1, c5(forward)] (3-cycle)
        let c1 = cyc_pool.push_array(vec![ConstId::new(2), ConstId::new(4), ConstId::new(8888)]);
        let c2 = cyc_pool.push(Const::LiteralBufferRef(ConstId::new(3)));
        let c3 = cyc_pool.push_array(vec![ConstId::new(1), ConstId::new(5)]);
        let c4 = cyc_pool.push(Const::method_ref(FuncId::new(9)));
        let c5 = cyc_pool.push(Const::method_ref(FuncId::new(3)));
        let c6 = cyc_pool.push(Const::LiteralBufferRef(c1));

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

        // 3. 3,000-deep forward & backward LiteralBufferRef chains on a 256 KiB stack.
        let handle = std::thread::Builder::new()
            .name("const-3000-256k".into())
            .stack_size(256 * 1024)
            .spawn(|| {
                let depth = 3_000u32;
                let mut fwd_pool = ConstPool::new();
                // Forward chain: 0 -> 1 -> ... -> 2999 -> 3000 (MethodRef(77))
                for i in 0..depth {
                    let _ = fwd_pool.push(Const::LiteralBufferRef(ConstId::new(i + 1)));
                }
                let leaf = fwd_pool.push(Const::method_ref(FuncId::new(77)));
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
            })
            .expect("spawn 256k thread");
        handle.join().expect("256k thread must not overflow stack");
    }
}
