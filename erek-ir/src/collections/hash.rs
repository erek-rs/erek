//! Deterministic fixed-seed integer mixer (golden-ratio / Fx-style multiplicative
//! fold with a Murmur3 64-bit avalanche finalizer from seed `0`), compile-time
//! [`DetKey`] Hash-DoS domain boundary, and `hashbrown` map/set aliases (`N20`).

use core::fmt;
use core::hash::{BuildHasher, Hash, Hasher};
use core::marker::PhantomData;

use crate::function::{Edge, EdgeKind};
use crate::id::{BlockId, ClassId, ConstId, FieldId, FuncId, InstId, ModuleRecordId, Sym, ValueId};
use crate::module::{Dialect, FunctionKind};
use crate::op::{CallKind, LexEnvKind};

/// Fast deterministic 64-bit integer mixer initialized at fixed seed `0` (`N20`).
///
/// Combines an Fx-style golden-ratio multiply (`0x517c_c1b7_2722_0a95`) per word/byte
/// with a Murmur3 64-bit finalizer (`0xff51_afd7_ed55_8ccd`) in [`Hasher::finish`].
/// Designed for lookup-only compiler, dataflow, and graph tables where fixed
/// cross-platform hash probing and zero `RandomState` initialization overhead
/// are desired. Per project invariant `N20`, callers must still never iterate a
/// hash table directly to assign IDs or order output.
#[derive(Clone, Copy, Debug, Default)]
pub struct DetIntHasher(u64);

impl DetIntHasher {
    /// Construct a fresh deterministic integer hasher seeded at `0`.
    #[must_use]
    #[inline(always)]
    pub const fn new() -> Self {
        Self(0)
    }
}

impl Hasher for DetIntHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^ (h >> 33)
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0 ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline(always)]
    fn write_u16(&mut self, i: u16) {
        self.0 = (self.0 ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0 ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline(always)]
    fn write_u128(&mut self, i: u128) {
        self.write_u64(i as u64);
        self.write_u64((i >> 64) as u64);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline(always)]
    fn write_i8(&mut self, i: i8) {
        self.write_u8(i as u8);
    }

    #[inline(always)]
    fn write_i16(&mut self, i: i16) {
        self.write_u16(i as u16);
    }

    #[inline(always)]
    fn write_i32(&mut self, i: i32) {
        self.write_u32(i as u32);
    }

    #[inline(always)]
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }

    #[inline(always)]
    fn write_i128(&mut self, i: i128) {
        self.write_u128(i as u128);
    }

    #[inline(always)]
    fn write_isize(&mut self, i: isize) {
        self.write_u64(i as u64);
    }
}

/// Compile-time Hash-DoS domain marker for fixed-seed deterministic hashing
/// ([`DetBuildHasher`], [`DetHashMap`], [`DetHashSet`], [`det_hash`]).
///
/// # Security & Domain Boundary
///
/// [`DetIntHasher`] uses a public fixed seed (`0`) and a single 64-bit
/// multiplicative mixer for deterministic cross-platform probing (`N20`) and
/// zero `RandomState` startup cost. Consequently, it is **not** collision-resistant
/// against adversary-controlled inputs and must **only** be implemented for:
///
/// - compiler-assigned dense arena indices ([`FuncId`], [`BlockId`], [`InstId`],
///   [`ValueId`], [`ConstId`], [`ClassId`], [`FieldId`], [`ModuleRecordId`], [`Sym`]);
/// - small bounded primitives and dense table offsets (`()`, `bool`, `u8`, `u16`,
///   `u32`, `i8`, `i16`, `i32`, `usize`, `isize`);
/// - small fixed-arity internal IR/CFG structural keys (`Option<T>`, 1..=6 tuples
///   of `DetKey`, [`Edge`], [`EdgeKind`], [`Dialect`], [`FunctionKind`],
///   [`CallKind`], [`LexEnvKind`], and crate-local dense ID newtypes).
///
/// **Never** implement `DetKey` for external strings (`String`, `&str`, `Box<str>`,
/// `Arc<str>`, `Cow<str>`), byte or element slices/arrays (`&[u8]`, `Vec<u8>`,
/// `Box<[u8]>`, `[T; N]`), [`crate::Const`], or untrusted 64/128-bit wire literals
/// (`u64`, `i64`, `u128`, `i128`). Intern untrusted strings or constants into
/// [`crate::SymbolTable`] ([`Sym`]) or [`crate::ConstPool`] ([`ConstId`]) first.
///
/// ```compile_fail
/// use erek_ir::collections::DetHashMap;
/// let mut bad: DetHashMap<String, u32> = DetHashMap::default();
/// bad.insert(String::from("untrusted"), 1);
/// ```
///
/// ```compile_fail
/// use erek_ir::collections::det_hash;
/// let _ = det_hash(&0u64);
/// ```
pub trait DetKey {}

macro_rules! impl_det_key {
    ($($ty:ty),* $(,)?) => {
        $(
            impl DetKey for $ty {}
        )*
    };
}

impl_det_key!(
    (),
    bool,
    u8,
    u16,
    u32,
    i8,
    i16,
    i32,
    usize,
    isize,
    FuncId,
    BlockId,
    InstId,
    ValueId,
    ConstId,
    ClassId,
    FieldId,
    ModuleRecordId,
    Sym,
    Edge,
    EdgeKind,
    Dialect,
    FunctionKind,
    CallKind,
    LexEnvKind,
);

impl<T: DetKey> DetKey for Option<T> {}

macro_rules! impl_det_key_tuple {
    ($($param:ident),+ $(,)?) => {
        impl<$($param: DetKey),+> DetKey for ($($param,)+) {}
    };
}

impl_det_key_tuple!(A);
impl_det_key_tuple!(A, B);
impl_det_key_tuple!(A, B, C);
impl_det_key_tuple!(A, B, C, D);
impl_det_key_tuple!(A, B, C, D, E);
impl_det_key_tuple!(A, B, C, D, E, F);

/// Zero-sized deterministic [`BuildHasher`] backed by [`DetIntHasher`] and
/// gated at construction and lookup time by `K: `[`DetKey`].
///
/// Keeping `K: DetKey` on [`Self::new`], [`Default`], and [`BuildHasher`] rather
/// than on the struct declaration allows generic containers to store
/// `DetHashMap<K, V>` without repeating `K: DetKey` on type headers, while making
/// construction or lookup with a non-[`DetKey`] key a compile-time error. No
/// default type parameter is provided so `hashbrown::HashMap<K, V, DetBuildHasher<K>>`
/// must always bind `<K>` explicitly.
///
/// ```compile_fail
/// use erek_ir::collections::DetBuildHasher;
/// let mut bad: hashbrown::HashMap<String, u32, DetBuildHasher<String>> =
///     hashbrown::HashMap::default();
/// bad.insert(String::from("untrusted"), 1);
/// ```
///
/// ```compile_fail
/// use erek_ir::collections::DetBuildHasher;
/// let _bad: Option<hashbrown::HashMap<String, u32, DetBuildHasher>> = None;
/// ```
pub struct DetBuildHasher<K>(PhantomData<fn() -> K>);

impl<K> Copy for DetBuildHasher<K> {}

impl<K> Clone for DetBuildHasher<K> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<K> fmt::Debug for DetBuildHasher<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("DetBuildHasher").finish()
    }
}

impl<K> PartialEq for DetBuildHasher<K> {
    #[inline(always)]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl<K> Eq for DetBuildHasher<K> {}

impl<K: DetKey> DetBuildHasher<K> {
    /// Construct a zero-sized deterministic [`BuildHasher`] for `K`.
    #[must_use]
    #[inline(always)]
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<K: DetKey> Default for DetBuildHasher<K> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: DetKey> BuildHasher for DetBuildHasher<K> {
    type Hasher = DetIntHasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        DetIntHasher::new()
    }
}

/// Deterministic fixed-seed `hashbrown::HashMap` keyed via [`DetBuildHasher`].
pub type DetHashMap<K, V> = hashbrown::HashMap<K, V, DetBuildHasher<K>>;

/// Deterministic fixed-seed `hashbrown::HashSet` keyed via [`DetBuildHasher`].
pub type DetHashSet<T> = hashbrown::HashSet<T, DetBuildHasher<T>>;

/// Compute the deterministic 64-bit hash of `val` using [`DetIntHasher`].
#[must_use]
#[inline(always)]
pub fn det_hash<T: DetKey + Hash + ?Sized>(val: &T) -> u64 {
    let mut h = DetIntHasher::new();
    val.hash(&mut h);
    h.finish()
}

/// Allocate an empty [`DetHashMap`] pre-sized for `capacity` entries.
#[must_use]
#[inline]
pub fn det_hash_map_with_capacity<K: DetKey, V>(capacity: usize) -> DetHashMap<K, V> {
    DetHashMap::with_capacity_and_hasher(capacity, DetBuildHasher::new())
}

/// Allocate an empty [`DetHashSet`] pre-sized for `capacity` elements.
#[must_use]
#[inline]
pub fn det_hash_set_with_capacity<T: DetKey>(capacity: usize) -> DetHashSet<T> {
    DetHashSet::with_capacity_and_hasher(capacity, DetBuildHasher::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn det_int_hasher_is_reproducible_and_distinct_on_nearby_keys() {
        let h1 = det_hash(&42u32);
        let h2 = det_hash(&42u32);
        let h3 = det_hash(&43u32);
        assert_eq!(h1, h2);
        assert_ne!(h1, h3);

        let tup_a = det_hash(&(1u32, 2u32));
        let tup_b = det_hash(&(2u32, 1u32));
        assert_ne!(tup_a, tup_b);

        let opt_some = det_hash(&Some(BlockId::new(7)));
        let opt_none = det_hash(&None::<BlockId>);
        assert_ne!(opt_some, opt_none);

        let mut map: DetHashMap<u32, &str> = det_hash_map_with_capacity(8);
        map.insert(10, "ten");
        map.insert(20, "twenty");
        assert_eq!(map.get(&10), Some(&"ten"));
        assert_eq!(map.get(&20), Some(&"twenty"));
        assert_eq!(map.get(&30), None);

        let mut set: DetHashSet<(u16, i32)> = det_hash_set_with_capacity(4);
        assert!(set.insert((7, -99)));
        assert!(!set.insert((7, -99)));
        assert!(set.contains(&(7, -99)));
    }

    #[test]
    fn det_int_hasher_64_and_128_bit_writes_and_unconditional_traits() {
        struct Unkeyed;
        struct GenericHolder<K, V> {
            _hasher: DetBuildHasher<K>,
            _phantom: PhantomData<V>,
        }
        // `Copy`, `Clone`, `Debug`, `PartialEq`, `Eq` hold without `K: DetKey` or `K: Debug`.
        let bh: DetBuildHasher<Unkeyed> = DetBuildHasher(PhantomData);
        let bh2 = bh;
        assert_eq!(bh, bh2.clone());
        assert_eq!(format!("{bh:?}"), "DetBuildHasher");
        let _holder: Option<GenericHolder<Unkeyed, u32>> = None;

        // Direct `Hasher` trait exercise for 64-bit, 128-bit, and byte-slice writes.
        let mut ha = DetIntHasher::new();
        ha.write_u64(0x0123_4567_89ab_cdef);
        ha.write_i64(-99);
        ha.write_u128(0xfedc_ba98_7654_3210_0123_4567_89ab_cdef);
        ha.write_i128(-123_456_789_012_345_678_901);
        ha.write(&[1, 2, 3, 4]);

        let mut hb = DetIntHasher::new();
        hb.write_u64(0x0123_4567_89ab_cdef);
        hb.write_i64(-99);
        hb.write_u128(0xfedc_ba98_7654_3210_0123_4567_89ab_cdef);
        hb.write_i128(-123_456_789_012_345_678_901);
        hb.write(&[1, 2, 3, 4]);

        let mut hc = DetIntHasher::new();
        hc.write_u64(0x0123_4567_89ab_cdf0);
        hc.write_i64(-99);
        hc.write_u128(0xfedc_ba98_7654_3210_0123_4567_89ab_cdef);
        hc.write_i128(-123_456_789_012_345_678_901);
        hc.write(&[1, 2, 3, 4]);

        assert_eq!(ha.finish(), hb.finish());
        assert_ne!(ha.finish(), hc.finish());
    }

    #[test]
    fn det_key_covers_ir_ids_small_enums_options_and_1_to_6_tuples() {
        let edge = Edge {
            from: BlockId::new(1),
            kind: EdgeKind::Normal,
        };
        assert_eq!(det_hash(&(FuncId::new(0),)), det_hash(&(FuncId::new(0),)));
        assert_ne!(
            det_hash(&(ClassId::new(1), FieldId::new(2), ModuleRecordId::new(3))),
            det_hash(&(ClassId::new(1), FieldId::new(3), ModuleRecordId::new(2)))
        );
        assert_ne!(
            det_hash(&(
                InstId::new(1),
                ValueId::new(2),
                ConstId::new(3),
                Sym::new(4)
            )),
            det_hash(&(
                InstId::new(1),
                ValueId::new(2),
                ConstId::new(3),
                Sym::new(5)
            ))
        );
        assert_eq!(
            det_hash(&(
                edge,
                Dialect::StaticArkTS,
                FunctionKind::Function,
                CallKind::Direct,
                LexEnvKind::Patch,
                Some(true),
            )),
            det_hash(&(
                edge,
                Dialect::StaticArkTS,
                FunctionKind::Function,
                CallKind::Direct,
                LexEnvKind::Patch,
                Some(true),
            ))
        );
        assert_ne!(det_hash(&()), det_hash(&true));
        assert_ne!(
            det_hash(&(-1i8, -2i16, 3usize, -4isize)),
            det_hash(&(1i8, -2i16, 3usize, -4isize))
        );
    }
}
