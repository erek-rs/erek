//! SSA value-carrier peeling (`peel_*`, `O(1)` stack and `O(1)` space via
//! Floyd's tortoise-and-hare), canonical constant property-key resolution,
//! CFG-exact dominated static cast analysis, and static erasure-bridge
//! verification helpers over [`Module`].
//!
//! [`CarrierPolicy`] unifies `peel_*` SSA value-carrier peeling across dynamic
//! ECMAScript and [`crate::Dialect::StaticArkTS`] instructions in `O(hops)`
//! time and `O(1)` space (`0` heap allocations, zero arbitrary hop limits):
//!
//! - [`CarrierPolicy::MOVS`] (`empty`) peels [`Op::Mov`] copies only;
//! - [`CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS`] adds [`Op::CheckCast`] and
//!   defensive dynamic TDZ hole-guard tolerance without [`Op::EtsNullCheck`];
//! - [`CarrierPolicy::STATIC_PASS_THROUGH`] adds [`Op::CheckCast`] and
//!   defensive [`Op::EtsNullCheck`] tolerance;
//! - [`CarrierPolicy::VALUE_GUARDS`] adds defensive dynamic TDZ hole-guard
//!   tolerance ([`Op::ThrowUndefinedIfHole`],
//!   [`Op::ThrowUndefinedIfHoleWithName`]) to
//!   [`CarrierPolicy::STATIC_PASS_THROUGH`];
//! - [`CarrierPolicy::METHOD_OR_CLOSURE`] combines [`CarrierPolicy::ALLOC_CLOSURE`]
//!   and [`CarrierPolicy::DEFINE_METHOD`];
//! - [`CarrierPolicy::CALLABLE_NO_GENERATORS`] combines
//!   [`CarrierPolicy::VALUE_GUARDS`] and [`CarrierPolicy::METHOD_OR_CLOSURE`]
//!   without peeling generator-object wrappers;
//! - [`CarrierPolicy::CALLABLE`] adds [`CarrierPolicy::GENERATOR_WRAPPERS`]
//!   ([`Op::CreateGenerator`], [`Op::CreateAsyncGenerator`]) for
//!   [`peel_closure_func`].
//!
//! For single-step carrier inspection, [`step_carrier`] peels at most one
//! backward hop under a [`CarrierPolicy`]. For repeated `O(1)` root and nullish
//! queries ([`is_nullish_value`], [`is_nullish_with_policy`]), [`ValueRoots`]
//! precomputes a whole-module `O(|Module::values|)` path-compressed carrier
//! root slice while [`FuncValueRoots`] builds a per-function `O(|FunctionData|)`
//! sparse carrier root map without scanning module-wide value arenas.
//!
//! For [`crate::Dialect::StaticArkTS`], [`DominatedStaticCasts`] computes
//! exception-split-exact dominated [`ProvenStaticCast`] facts and redundant
//! [`Op::CheckCast`] / [`Op::EtsNullCheck`] guards over `SplitValueDom`, while
//! [`verify_static_erasure_bridge`] validates single-block type-erasure
//! forwarding bridges ([`VerifiedStaticErasureBridge`]).
//!
//! ```
//! use erek_ir::query::{CarrierPolicy, const_str_with_policy, peel_value};
//! use erek_ir::{
//!     ClassData, ClassId, Dialect, FrameAbi, FuncBuilder, FunctionKind, Module, Op, Ty,
//!     verify_module,
//! };
//!
//! let mut module = Module::new();
//! let cls_sym = module.sym.intern("Lpkg/Box;");
//! let cls_id = ClassId::new(module.classes.len() as u32);
//! module.classes.push(ClassData::new(cls_sym, cls_sym));
//!
//! let fname = module.sym.intern("demo");
//! let mut b = FuncBuilder::new(
//!     &mut module,
//!     fname,
//!     FunctionKind::Function,
//!     Dialect::DynamicEcma,
//!     FrameAbi::DYNAMIC_DEFAULT,
//!     &[Ty::Any, Ty::Any, Ty::Any],
//! );
//! let s = b.const_str("payload");
//! let casted = b.emit_val(
//!     Op::CheckCast {
//!         val: s,
//!         target: cls_id,
//!         non_null: false,
//!     },
//!     Ty::Any,
//! );
//! let copied = b.emit_val(Op::Mov { src: casted }, Ty::Any);
//! b.ret(Some(copied));
//! let _ = b.finish();
//!
//! assert!(verify_module(&module).is_ok());
//! assert_eq!(peel_value(&module, copied, CarrierPolicy::MOVS), casted);
//! assert_eq!(
//!     peel_value(&module, copied, CarrierPolicy::STATIC_PASS_THROUGH),
//!     s,
//! );
//! assert_eq!(
//!     const_str_with_policy(&module, copied, CarrierPolicy::STATIC_PASS_THROUGH),
//!     Some("payload"),
//! );
//! ```

mod static_arkts;

pub use static_arkts::{
    DominatedStaticCasts, ProvenStaticCast, VerifiedStaticErasureBridge,
    verify_static_erasure_bridge,
};

use crate::collections::DetHashMap;
use crate::consts::ConstView;
use crate::function::{FunctionData, ValueDef};
use crate::id::{ConstId, FuncId, Sym, ValueId};
use crate::module::Module;
use crate::op::Op;

bitflags::bitflags! {
    /// Pass-through instruction categories peeled by [`peel_value`].
    ///
    /// [`Op::Mov`] copies are always peeled regardless of flags.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct CarrierPolicy: u8 {
        /// Peel dynamic TDZ hole guards ([`Op::ThrowUndefinedIfHole`],
        /// [`Op::ThrowUndefinedIfHoleWithName`]).
        ///
        /// Defensive tolerance for unverified IR where void
        /// `Op::ThrowUndefinedIfHole*` (`Op::has_result() == false`) carries a
        /// synthetic [`ValueId`].
        const HOLE_GUARDS = 1 << 0;
        /// Peel static reference casts ([`Op::CheckCast`]).
        const CHECK_CAST = 1 << 1;
        /// Peel static non-null assertions ([`Op::EtsNullCheck`]).
        ///
        /// Defensive tolerance for unverified IR where void
        /// [`Op::EtsNullCheck`] (`Op::has_result() == false`) carries a
        /// synthetic [`ValueId`].
        const NULL_CHECK = 1 << 2;
        /// Peel closure allocations ([`Op::AllocClosure`]).
        const ALLOC_CLOSURE = 1 << 3;
        /// Peel method definitions ([`Op::DefineMethod`]).
        const DEFINE_METHOD = 1 << 4;
        /// Peel generator-object wrappers ([`Op::CreateGenerator`],
        /// [`Op::CreateAsyncGenerator`]), which produce generator objects
        /// rather than directly callable functions.
        const GENERATOR_WRAPPERS = 1 << 5;
    }
}

impl CarrierPolicy {
    /// Peel [`Op::Mov`] copies only.
    pub const MOVS: Self = Self::empty();

    /// Peel [`Op::Mov`], dynamic TDZ hole guards ([`Self::HOLE_GUARDS`]), and
    /// [`Op::CheckCast`] without [`Op::EtsNullCheck`].
    pub const CHECK_CAST_AND_HOLE_GUARDS: Self = Self::HOLE_GUARDS.union(Self::CHECK_CAST);

    /// Peel [`Op::Mov`], [`Op::CheckCast`], and defensive [`Op::EtsNullCheck`].
    pub const STATIC_PASS_THROUGH: Self = Self::CHECK_CAST.union(Self::NULL_CHECK);

    /// Peel [`Op::Mov`], defensive dynamic TDZ hole guards, [`Op::CheckCast`],
    /// and defensive [`Op::EtsNullCheck`].
    pub const VALUE_GUARDS: Self = Self::HOLE_GUARDS
        .union(Self::CHECK_CAST)
        .union(Self::NULL_CHECK);

    /// Peel [`Op::Mov`], [`Op::AllocClosure`], and [`Op::DefineMethod`]
    /// (excluding generator-object wrappers).
    pub const METHOD_OR_CLOSURE: Self = Self::ALLOC_CLOSURE.union(Self::DEFINE_METHOD);

    /// Peel [`Op::Mov`], [`Op::AllocClosure`], [`Op::DefineMethod`], and
    /// generator-object wrappers ([`Self::GENERATOR_WRAPPERS`]).
    pub const CLOSURE_CARRIERS: Self = Self::METHOD_OR_CLOSURE.union(Self::GENERATOR_WRAPPERS);

    /// Peel [`Op::Mov`], value guards ([`Self::VALUE_GUARDS`]),
    /// [`Op::AllocClosure`], and [`Op::DefineMethod`] without peeling
    /// [`Op::CreateGenerator`] / [`Op::CreateAsyncGenerator`].
    pub const CALLABLE_NO_GENERATORS: Self = Self::VALUE_GUARDS.union(Self::METHOD_OR_CLOSURE);

    /// Peel [`Op::Mov`], value guards ([`Self::VALUE_GUARDS`]), and all
    /// closure/method/generator wrappers ([`Self::CLOSURE_CARRIERS`]).
    pub const CALLABLE: Self = Self::VALUE_GUARDS.union(Self::CLOSURE_CARRIERS);
}

/// Peel at most one backward SSA carrier hop from `val` under `policy` in
/// `O(1)` time (`0` heap allocations).
///
/// Returns `Some(src)` when `val` is defined by [`Op::Mov`] or an instruction
/// category enabled in `policy`, or `None` when `val` is already a non-carrier
/// root ([`ValueDef::Param`], [`ValueDef::ExceptionParam`],
/// [`ValueDef::Const`], non-carrier [`Op`], or out-of-bounds [`ValueId`]).
#[must_use]
#[inline]
pub fn step_carrier(module: &Module, val: ValueId, policy: CarrierPolicy) -> Option<ValueId> {
    let ValueDef::Inst(iid) = module.value(val)?.def else {
        return None;
    };
    match &module.inst(iid)?.op {
        Op::Mov { src } => Some(*src),
        Op::ThrowUndefinedIfHole { value: src, .. }
        | Op::ThrowUndefinedIfHoleWithName { value: src, .. }
            if policy.contains(CarrierPolicy::HOLE_GUARDS) =>
        {
            Some(*src)
        }
        Op::CheckCast { val: src, .. } if policy.contains(CarrierPolicy::CHECK_CAST) => Some(*src),
        Op::EtsNullCheck { val: src } if policy.contains(CarrierPolicy::NULL_CHECK) => Some(*src),
        Op::AllocClosure { func: src } if policy.contains(CarrierPolicy::ALLOC_CLOSURE) => {
            Some(*src)
        }
        Op::DefineMethod { func: src, .. } if policy.contains(CarrierPolicy::DEFINE_METHOD) => {
            Some(*src)
        }
        Op::CreateGenerator { func: src } | Op::CreateAsyncGenerator { func: src }
            if policy.contains(CarrierPolicy::GENERATOR_WRAPPERS) =>
        {
            Some(*src)
        }
        _ => None,
    }
}

#[inline]
fn peel_chain_floyd<F>(val: ValueId, mut step: F) -> ValueId
where
    F: FnMut(ValueId) -> Option<ValueId>,
{
    let Some(mut slow) = step(val) else {
        return val;
    };
    let Some(mut fast) = step(slow) else {
        return slow;
    };
    while slow != fast {
        let Some(f1) = step(fast) else {
            return fast;
        };
        let Some(f2) = step(f1) else {
            return f1;
        };
        let Some(s1) = step(slow) else {
            return slow;
        };
        slow = s1;
        fast = f2;
    }
    // Malformed cyclic SSA chain: break deterministically at minimum `ValueId` (`N20`).
    let mut min_v = slow;
    let mut cur = slow;
    while let Some(next) = step(cur) {
        if next < min_v {
            min_v = next;
        }
        if next == slow {
            break;
        }
        cur = next;
    }
    min_v
}

/// Peel [`Op::Mov`] copies and any instruction categories enabled in `policy`
/// backward to the underlying SSA definition in `O(hops)` time and `O(1)` space
/// (`0` heap allocations, zero arbitrary hop cap).
///
/// On malformed cyclic SSA chains, terminates cleanly via Floyd's
/// tortoise-and-hare algorithm and returns the canonical minimum [`ValueId`] on
/// the cycle (`N20`).
#[must_use]
pub fn peel_value(module: &Module, val: ValueId, policy: CarrierPolicy) -> ValueId {
    peel_chain_floyd(val, |cur| step_carrier(module, cur, policy))
}

/// Peel [`Op::Mov`] copies backward to the underlying non-`Mov` SSA definition
/// in `O(hops)` time and `O(1)` space (`0` heap allocations).
///
/// On malformed cyclic `Op::Mov` chains, terminates cleanly and returns the
/// canonical minimum [`ValueId`] on the cycle (`N20`).
#[must_use]
pub fn peel_movs(module: &Module, val: ValueId) -> ValueId {
    peel_value(module, val, CarrierPolicy::MOVS)
}

/// Peel [`Op::Mov`] and [`Op::CheckCast`] pass-throughs backward to the
/// underlying allocation or SSA definition in `O(hops)` time and `O(1)` space
/// (`0` heap allocations).
#[must_use]
pub fn peel_movs_and_check_casts(module: &Module, val: ValueId) -> ValueId {
    peel_value(module, val, CarrierPolicy::CHECK_CAST)
}

/// Peel [`Op::Mov`], [`Op::CheckCast`], and defensive [`Op::EtsNullCheck`]
/// static pass-throughs backward in `O(hops)` time and `O(1)` space (`0` heap
/// allocations).
#[must_use]
pub fn peel_static_carriers(module: &Module, val: ValueId) -> ValueId {
    peel_value(module, val, CarrierPolicy::STATIC_PASS_THROUGH)
}

/// Peel [`Op::Mov`] and defensive [`Op::ThrowUndefinedIfHole`] /
/// [`Op::ThrowUndefinedIfHoleWithName`] pass-through guards backward in
/// `O(hops)` time and `O(1)` space (`0` heap allocations).
#[must_use]
pub fn peel_movs_and_hole_checks(module: &Module, val: ValueId) -> ValueId {
    peel_value(module, val, CarrierPolicy::HOLE_GUARDS)
}

/// Peel `val` according to `policy` and resolve the resulting root definition
/// to a [`FuncId`] when backed by [`Op::DefineFunc`] or
/// [`Const::MethodRef`](crate::Const::MethodRef) ([`ValueDef::Const`], plus
/// defensive tolerance for unverified `Op::LoadConst(MethodRef)`).
#[must_use]
pub fn peel_closure_func_with_policy(
    module: &Module,
    val: ValueId,
    policy: CarrierPolicy,
) -> Option<FuncId> {
    let root = peel_value(module, val, policy);
    match module.value(root)?.def {
        ValueDef::Const(cid) => match module.consts.get(cid) {
            Some(ConstView::MethodRef { func, .. }) => Some(func),
            _ => None,
        },
        ValueDef::Inst(iid) => match &module.inst(iid)?.op {
            Op::DefineFunc { body, .. } => Some(*body),
            Op::LoadConst(cid) => match module.consts.get(*cid) {
                Some(ConstView::MethodRef { func, .. }) => Some(func),
                _ => None,
            },
            _ => None,
        },
        ValueDef::Param(_) | ValueDef::ExceptionParam(_) => None,
    }
}

/// Peel [`Op::Mov`], value guards ([`CarrierPolicy::VALUE_GUARDS`]),
/// [`Op::AllocClosure`], [`Op::DefineMethod`], and generator-object wrappers
/// ([`CarrierPolicy::CALLABLE`]) to recover the underlying [`FuncId`] from
/// [`Op::DefineFunc`] or [`Const::MethodRef`](crate::Const::MethodRef).
///
/// Note: [`CarrierPolicy::CALLABLE`] peels [`Op::CreateGenerator`] and
/// [`Op::CreateAsyncGenerator`] in addition to closure and method definitions.
/// Callers registering prototype methods or callbacks (where generator objects
/// are not directly callable functions) or narrowing pure closure operands
/// should call [`peel_closure_func_with_policy`] with
/// [`CarrierPolicy::CALLABLE_NO_GENERATORS`],
/// [`CarrierPolicy::METHOD_OR_CLOSURE`], or [`CarrierPolicy::ALLOC_CLOSURE`].
#[must_use]
pub fn peel_closure_func(module: &Module, val: ValueId) -> Option<FuncId> {
    peel_closure_func_with_policy(module, val, CarrierPolicy::CALLABLE)
}

/// Classification of a nullish constant or static ArkTS `ets.ldnullvalue`
/// sentinel after peeling [`Op::Mov`] copies (`O(hops)` time, `O(1)` space).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NullSentinelKind {
    /// Pooled [`Const::Null`](crate::Const::Null) or
    /// [`Const::Undefined`](crate::Const::Undefined) ([`ValueDef::Const`]
    /// or [`Op::LoadConst`]).
    NullOrUndefinedConst,
    /// Static ArkTS `ets.ldnullvalue` sentinel ([`Op::EtsNullValue`]).
    EtsNullValue,
}

/// Classify `val` (after peeling [`Op::Mov`] copies) as a pooled
/// `null`/`undefined` constant or [`Op::EtsNullValue`].
#[must_use]
pub fn classify_null_sentinel(module: &Module, val: ValueId) -> Option<NullSentinelKind> {
    let root = peel_movs(module, val);
    match module.value(root)?.def {
        ValueDef::Const(cid) => match module.consts.get(cid) {
            Some(ConstView::Null | ConstView::Undefined) => {
                Some(NullSentinelKind::NullOrUndefinedConst)
            }
            _ => None,
        },
        ValueDef::Inst(iid) => match &module.inst(iid)?.op {
            Op::LoadConst(cid) => match module.consts.get(*cid) {
                Some(ConstView::Null | ConstView::Undefined) => {
                    Some(NullSentinelKind::NullOrUndefinedConst)
                }
                _ => None,
            },
            Op::EtsNullValue => Some(NullSentinelKind::EtsNullValue),
            _ => None,
        },
        ValueDef::Param(_) | ValueDef::ExceptionParam(_) => None,
    }
}

#[inline]
fn is_peeled_root_nullish(module: &Module, root: ValueId) -> bool {
    let Some(v) = module.value(root) else {
        return false;
    };
    match v.def {
        ValueDef::Const(cid) => matches!(
            module.consts.get(cid),
            Some(ConstView::Undefined | ConstView::Null | ConstView::Hole)
        ),
        ValueDef::Inst(iid) => match module.inst(iid).map(|inst| &inst.op) {
            Some(Op::LoadConst(cid)) => matches!(
                module.consts.get(*cid),
                Some(ConstView::Undefined | ConstView::Null | ConstView::Hole)
            ),
            Some(Op::EtsNullValue) => true,
            _ => false,
        },
        ValueDef::Param(_) | ValueDef::ExceptionParam(_) => false,
    }
}

/// Return `true` iff `val` (after peeling with `policy`) resolves to
/// [`ConstView::Undefined`], [`ConstView::Null`], or [`ConstView::Hole`] (via
/// [`ValueDef::Const`] or [`Op::LoadConst`]), or to [`Op::EtsNullValue`].
#[must_use]
pub fn is_nullish_with_policy(module: &Module, val: ValueId, policy: CarrierPolicy) -> bool {
    is_peeled_root_nullish(module, peel_value(module, val, policy))
}

/// Return `true` iff `val` (after peeling [`Op::Mov`] copies via
/// [`CarrierPolicy::MOVS`]) resolves to [`ConstView::Undefined`],
/// [`ConstView::Null`], [`ConstView::Hole`], or [`Op::EtsNullValue`].
#[must_use]
pub fn is_nullish_value(module: &Module, val: ValueId) -> bool {
    is_nullish_with_policy(module, val, CarrierPolicy::MOVS)
}

/// Whole-module `O(|Module::values|)` path-compressed SSA carrier root table
/// parameterized by [`CarrierPolicy`].
#[derive(Clone, Debug)]
pub struct ValueRoots {
    roots: Box<[ValueId]>,
    policy: CarrierPolicy,
}

impl ValueRoots {
    /// Build the whole-module carrier root table for `policy` in a single
    /// `O(|Module::values|)` iterative path-compressed pass (`N20`).
    ///
    /// Matches [`peel_value`]`(module, v, policy)` bit-for-bit on every
    /// [`ValueId`], breaking malformed cyclic carrier chains deterministically
    /// at the canonical minimum [`ValueId`] on the cycle.
    #[must_use]
    pub fn build(module: &Module, policy: CarrierPolicy) -> Self {
        let n = module.values.len();
        let mut roots: Vec<ValueId> = (0..n).map(|i| ValueId::new(i as u32)).collect();
        // 0 = unvisited, 1 = active, 2 = resolved
        let mut state = vec![0u8; n];
        let mut path: Vec<usize> = Vec::new();

        for start in 0..n {
            if state[start] != 0 {
                continue;
            }
            let start_vid = ValueId::new(start as u32);
            let Some(first_src) = step_carrier(module, start_vid, policy) else {
                state[start] = 2;
                continue;
            };
            state[start] = 1;
            path.push(start);
            let mut next_src = first_src;
            let root = loop {
                let si = next_src.index();
                if si >= n {
                    break peel_value(module, next_src, policy);
                }
                match state[si] {
                    0 => {
                        let cur_vid = ValueId::new(si as u32);
                        let Some(src) = step_carrier(module, cur_vid, policy) else {
                            state[si] = 2;
                            break cur_vid;
                        };
                        state[si] = 1;
                        path.push(si);
                        next_src = src;
                    }
                    1 => {
                        // Malformed cyclic carrier chain: break deterministically
                        // at the canonical minimum `ValueId` on the cycle (`N20`).
                        let mut min_idx = si;
                        for &p in path.iter().rev() {
                            if p < min_idx {
                                min_idx = p;
                            }
                            if p == si {
                                break;
                            }
                        }
                        break ValueId::new(min_idx as u32);
                    }
                    _ => {
                        break roots[si];
                    }
                }
            };
            for &idx in &path {
                roots[idx] = root;
                state[idx] = 2;
            }
            path.clear();
        }

        Self {
            roots: roots.into_boxed_slice(),
            policy,
        }
    }

    /// Return the [`CarrierPolicy`] this root table was built with.
    #[must_use]
    #[inline]
    pub const fn policy(&self) -> CarrierPolicy {
        self.policy
    }

    /// Borrow the dense `ValueId::index()`-indexed root slice.
    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[ValueId] {
        &self.roots
    }

    /// Return the precomputed peeled root of `val` in `O(1)` (or `val`
    /// unchanged if `val` is out of bounds of this table).
    #[must_use]
    #[inline]
    pub fn peel(&self, val: ValueId) -> ValueId {
        self.roots.get(val.index()).copied().unwrap_or(val)
    }

    /// Return the peeled root of `val`, falling back to [`peel_value`] if `val`
    /// was appended to `module` after [`Self::build`].
    #[must_use]
    #[inline]
    pub fn peel_in(&self, module: &Module, val: ValueId) -> ValueId {
        self.roots
            .get(val.index())
            .copied()
            .unwrap_or_else(|| peel_value(module, val, self.policy))
    }

    /// Return `true` iff `val` peels under [`Self::policy`] to
    /// [`ConstView::Undefined`], [`ConstView::Null`], [`ConstView::Hole`], or
    /// [`Op::EtsNullValue`] in `O(1)`.
    #[must_use]
    #[inline]
    pub fn is_nullish(&self, module: &Module, val: ValueId) -> bool {
        let pv = self.peel_in(module, val);
        is_peeled_root_nullish(module, pv)
    }
}

fn resolve_sparse_carrier(
    module: &Module,
    start: ValueId,
    policy: CarrierPolicy,
    roots: &mut DetHashMap<ValueId, ValueId>,
    path: &mut Vec<ValueId>,
) {
    if roots.contains_key(&start) {
        return;
    }
    let Some(first_next) = step_carrier(module, start, policy) else {
        return;
    };
    if first_next == start {
        roots.insert(start, start);
        return;
    }
    if let Some(&r) = roots.get(&first_next) {
        roots.insert(start, r);
        return;
    }
    let Some(second_next) = step_carrier(module, first_next, policy) else {
        roots.insert(start, first_next);
        return;
    };

    path.clear();
    path.push(start);
    path.push(first_next);
    let mut tortoise = first_next;
    let mut power = 2usize;
    let mut lam = 0usize;
    let mut cur = second_next;

    let root = loop {
        if let Some(&r) = roots.get(&cur) {
            break r;
        }
        if cur == tortoise {
            // Malformed cyclic carrier chain: by Brent's power-of-two
            // invariant, `tortoise` lies on the cycle and the suffix of `path`
            // back to `tortoise` visits every node on the cycle with zero
            // pre-cycle tail nodes (`N20`).
            let mut min_v = cur;
            for &p in path.iter().rev() {
                if p < min_v {
                    min_v = p;
                }
                if p == tortoise {
                    break;
                }
            }
            break min_v;
        }
        let Some(nn) = step_carrier(module, cur, policy) else {
            break cur;
        };
        lam += 1;
        if lam == power {
            tortoise = cur;
            power = power.saturating_mul(2);
            lam = 0;
        }
        path.push(cur);
        cur = nn;
    };

    for &v in path.iter() {
        roots.insert(v, root);
    }
    path.clear();
}

/// Per-function `O(|FunctionData|)` sparse path-compressed SSA carrier root map
/// parameterized by [`CarrierPolicy`].
#[derive(Clone, Debug, Default)]
pub struct FuncValueRoots {
    roots: DetHashMap<ValueId, ValueId>,
    policy: CarrierPolicy,
}

impl FuncValueRoots {
    /// Build a sparse carrier root map covering every carrier-defined result
    /// and operand referenced in `fd` without scanning `O(|Module::values|)`
    /// (`N20`).
    ///
    /// Matches [`peel_value`]`(module, v, policy)` bit-for-bit on every value
    /// defined or used in `fd` (even if a carrier chain crosses out of `fd`),
    /// breaking malformed cyclic chains at the canonical minimum [`ValueId`] on
    /// the cycle.
    #[must_use]
    pub fn build(module: &Module, fd: &FunctionData, policy: CarrierPolicy) -> Self {
        let mut roots = DetHashMap::default();
        let mut path = Vec::new();

        for &param_v in &fd.params {
            resolve_sparse_carrier(module, param_v, policy, &mut roots, &mut path);
        }
        for &bid in &fd.blocks {
            let Some(block) = module.block(bid) else {
                continue;
            };
            for &iid in &block.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if let Some(res) = inst.result {
                    resolve_sparse_carrier(module, res, policy, &mut roots, &mut path);
                }
                inst.op.for_each_operand(|op_v| {
                    resolve_sparse_carrier(module, op_v, policy, &mut roots, &mut path);
                });
            }
        }

        Self { roots, policy }
    }

    /// Return the [`CarrierPolicy`] this root map was built with.
    #[must_use]
    #[inline]
    pub const fn policy(&self) -> CarrierPolicy {
        self.policy
    }

    /// Return the precomputed peeled root of `val` in `O(1)` (or `val`
    /// unchanged if `val` is a non-carrier or outside the indexed function).
    #[must_use]
    #[inline]
    pub fn peel(&self, val: ValueId) -> ValueId {
        self.roots.get(&val).copied().unwrap_or(val)
    }

    /// Return the peeled root of `val`, falling back to [`peel_value`] when
    /// `val` is an unindexed carrier outside the function passed to
    /// [`Self::build`].
    #[must_use]
    #[inline]
    pub fn peel_in(&self, module: &Module, val: ValueId) -> ValueId {
        if let Some(&r) = self.roots.get(&val) {
            return r;
        }
        if step_carrier(module, val, self.policy).is_some() {
            peel_value(module, val, self.policy)
        } else {
            val
        }
    }

    /// Return `true` iff `val` peels under [`Self::policy`] to
    /// [`ConstView::Undefined`], [`ConstView::Null`], [`ConstView::Hole`], or
    /// [`Op::EtsNullValue`].
    #[must_use]
    #[inline]
    pub fn is_nullish(&self, module: &Module, val: ValueId) -> bool {
        let pv = self.peel_in(module, val);
        is_peeled_root_nullish(module, pv)
    }
}

/// Resolve `val` (peeled according to `policy`) to a pooled [`ConstId`] when
/// defined by [`ValueDef::Const`] or [`Op::LoadConst`].
#[must_use]
pub fn const_id_of_with_policy(
    module: &Module,
    val: ValueId,
    policy: CarrierPolicy,
) -> Option<ConstId> {
    let root = peel_value(module, val, policy);
    match module.value(root)?.def {
        ValueDef::Const(cid) => Some(cid),
        ValueDef::Inst(iid) => match &module.inst(iid)?.op {
            Op::LoadConst(cid) => Some(*cid),
            _ => None,
        },
        ValueDef::Param(_) | ValueDef::ExceptionParam(_) => None,
    }
}

/// Resolve `val` (peeled according to `policy`) to an interned [`Sym`] when
/// backed by [`Const::String`](crate::Const::String).
#[must_use]
pub fn const_string_sym_with_policy(
    module: &Module,
    val: ValueId,
    policy: CarrierPolicy,
) -> Option<Sym> {
    let cid = const_id_of_with_policy(module, val, policy)?;
    match module.consts.get(cid) {
        Some(ConstView::String(sym)) => Some(sym),
        _ => None,
    }
}

/// Resolve `val` (peeled according to `policy`) to its UTF-8 `&str` slice when
/// backed by [`Const::String`](crate::Const::String).
#[must_use]
pub fn const_str_with_policy(module: &Module, val: ValueId, policy: CarrierPolicy) -> Option<&str> {
    let sym = const_string_sym_with_policy(module, val, policy)?;
    module.sym.resolve(sym)
}

/// Resolve `val` (peeled across [`Op::Mov`] copies only) to a pooled
/// [`ConstId`] when defined by [`ValueDef::Const`] or [`Op::LoadConst`].
///
/// Callers that also want to look through static casts or defensive guards
/// should call [`const_id_of_with_policy`].
#[must_use]
pub fn const_id_of(module: &Module, val: ValueId) -> Option<ConstId> {
    const_id_of_with_policy(module, val, CarrierPolicy::MOVS)
}

/// Resolve `val` (peeled across [`Op::Mov`] copies only) to an interned
/// [`Sym`] when backed by [`Const::String`](crate::Const::String).
#[must_use]
pub fn const_string_sym(module: &Module, val: ValueId) -> Option<Sym> {
    const_string_sym_with_policy(module, val, CarrierPolicy::MOVS)
}

/// Resolve `val` (peeled across [`Op::Mov`] copies only) to its UTF-8
/// `&str` slice when backed by [`Const::String`](crate::Const::String).
#[must_use]
pub fn const_str(module: &Module, val: ValueId) -> Option<&str> {
    const_str_with_policy(module, val, CarrierPolicy::MOVS)
}

/// Result of resolving a [`ConstPool`](crate::ConstPool) entry to a canonical
/// ECMAScript `ToPropertyKey` symbol via [`resolve_const_prop_key`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstPropKey {
    /// Property key resolved to an existing interned [`Sym`] in [`Module::sym`].
    Sym(Sym),
    /// Deterministic scalar property key whose canonical ECMAScript
    /// `ToPropertyKey` string is not interned in [`Module::sym`].
    UninternedScalar,
    /// Non-scalar, non-key, non-canonical/out-of-range numeric, or missing
    /// constant whose runtime `ToPropertyKey` string cannot be statically
    /// proven absent from [`Module::sym`].
    Opaque,
}

impl ConstPropKey {
    /// Extract the resolved [`Sym`] when [`Self::Sym`], or `None` otherwise.
    #[must_use]
    #[inline]
    pub const fn as_sym(self) -> Option<Sym> {
        match self {
            Self::Sym(sym) => Some(sym),
            Self::UninternedScalar | Self::Opaque => None,
        }
    }
}

const MAX_SAFE_INTEGER_F64: f64 = 9_007_199_254_740_991.0;

#[inline]
fn lookup_scalar_key(module: &Module, key: &str) -> ConstPropKey {
    match module.sym.lookup(key) {
        Some(sym) => ConstPropKey::Sym(sym),
        None => ConstPropKey::UninternedScalar,
    }
}

#[inline]
fn is_canonical_decimal_bigint(text: &str) -> bool {
    if text == "0" {
        return true;
    }
    let digits = text.strip_prefix('-').unwrap_or(text);
    let mut bytes = digits.bytes();
    matches!(bytes.next(), Some(b'1'..=b'9')) && bytes.all(|b| b.is_ascii_digit())
}

fn parse_non_canonical_bigint_i128(text: &str) -> Option<i128> {
    let trimmed = text.trim();
    let (neg, body) = if let Some(rest) = trimmed.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        (false, rest)
    } else {
        (false, trimmed)
    };
    let (digits, radix) =
        if let Some(d) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
            (d, 16)
        } else if let Some(d) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
            (d, 2)
        } else if let Some(d) = body.strip_prefix("0o").or_else(|| body.strip_prefix("0O")) {
            (d, 8)
        } else {
            (body, 10)
        };
    if digits.is_empty() || !digits.bytes().all(|b| (b as char).is_digit(radix)) {
        return None;
    }
    let mag = u128::from_str_radix(digits, radix).ok()?;
    if neg {
        if mag == 0 {
            Some(0)
        } else if mag == (i128::MAX as u128) + 1 {
            Some(i128::MIN)
        } else {
            i128::try_from(mag).ok().map(|v| -v)
        }
    } else {
        i128::try_from(mag).ok()
    }
}

fn resolve_float_prop_key(module: &Module, f: f64) -> ConstPropKey {
    if f.is_nan() {
        lookup_scalar_key(module, "NaN")
    } else if f == f64::INFINITY {
        lookup_scalar_key(module, "Infinity")
    } else if f == f64::NEG_INFINITY {
        lookup_scalar_key(module, "-Infinity")
    } else if f == 0.0 {
        lookup_scalar_key(module, "0")
    } else if f.is_finite() && f.fract() == 0.0 && f.abs() <= MAX_SAFE_INTEGER_F64 {
        lookup_scalar_key(module, &(f as i64).to_string())
    } else {
        ConstPropKey::Opaque
    }
}

/// Read-only canonical ECMAScript `ToPropertyKey` resolution of a [`ConstPool`](crate::ConstPool)
/// entry against [`Module::sym`] (`0` mutations, never rebuilds a dropped [`SymbolTable`](crate::SymbolTable)
/// index).
///
/// - [`ConstView::String`] resolves directly to [`ConstPropKey::Sym`].
/// - [`ConstView::Null`] probes `"null"`; [`ConstView::Undefined`] probes
///   `"undefined"`; [`ConstView::Bool`] probes `"true"` / `"false"`.
/// - Signed [`ConstView::Int32`] (`as i32`), [`ConstView::Int64`], and
///   [`ConstView::UInt64`] probe their base-10 decimal strings, returning
///   [`ConstPropKey::UninternedScalar`] when absent.
/// - [`ConstView::BigInt`] returns [`ConstPropKey::Sym`] directly with zero
///   allocation when its symbol text is already canonical base-10 (`"0"` or
///   optional `"-"` + `'1'..='9'` + ASCII digits), normalizes non-canonical
///   decimal / `0x` / `0b` / `0o` integer strings within `i128` via
///   [`SymbolTable::lookup`](crate::SymbolTable::lookup), and returns
///   [`ConstPropKey::Opaque`] otherwise.
/// - [`ConstView::Float32`] and [`ConstView::Number`] resolve `NaN`,
///   `±Infinity`, `±0.0` (`"0"`), and exact integers within
///   `[-9_007_199_254_740_991, 9_007_199_254_740_991]` (`Number.MAX_SAFE_INTEGER`),
///   returning [`ConstPropKey::Opaque`] on fractional or larger magnitudes.
/// - All non-scalar/placeholder/composite [`ConstView`] variants (including
///   [`ConstView::AccessorPlaceholder`]) and out-of-bounds [`ConstId`]s return
///   [`ConstPropKey::Opaque`].
#[must_use]
pub fn resolve_const_prop_key(module: &Module, cid: ConstId) -> ConstPropKey {
    match module.consts.get(cid) {
        Some(ConstView::String(s)) => ConstPropKey::Sym(s),
        Some(ConstView::Null) => lookup_scalar_key(module, "null"),
        Some(ConstView::Undefined) => lookup_scalar_key(module, "undefined"),
        Some(ConstView::Bool(b)) => lookup_scalar_key(module, if b { "true" } else { "false" }),
        Some(ConstView::Int32(v)) => lookup_scalar_key(module, &(v as i32).to_string()),
        Some(ConstView::Int64(v)) => lookup_scalar_key(module, &v.to_string()),
        Some(ConstView::UInt64(v)) => lookup_scalar_key(module, &v.to_string()),
        Some(ConstView::BigInt(s)) => {
            let Some(text) = module.sym.as_str(s) else {
                return ConstPropKey::Opaque;
            };
            if is_canonical_decimal_bigint(text) {
                ConstPropKey::Sym(s)
            } else if let Some(n) = parse_non_canonical_bigint_i128(text) {
                lookup_scalar_key(module, &n.to_string())
            } else {
                ConstPropKey::Opaque
            }
        }
        Some(ConstView::Float32(bits)) => {
            resolve_float_prop_key(module, f64::from(f32::from_bits(bits)))
        }
        Some(ConstView::Number(bits)) => resolve_float_prop_key(module, f64::from_bits(bits)),
        Some(
            ConstView::Hole
            | ConstView::AccessorPlaceholder
            | ConstView::MethodAffiliate(_)
            | ConstView::ArrayLiteral(_)
            | ConstView::TypedArrayLiteral { .. }
            | ConstView::ObjectLiteral(_)
            | ConstView::MethodRef { .. },
        )
        | None => ConstPropKey::Opaque,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::FuncBuilder;
    use crate::consts::Const;
    use crate::frame::FrameAbi;
    use crate::function::Inst;
    use crate::id::{ClassId, InstId};
    use crate::module::{ClassData, Dialect, FunctionKind};
    use crate::op::EnvBase;
    use crate::ty::Ty;

    #[test]
    fn verifier_valid_peel_value_closure_policies_and_null_sentinels() {
        let mut module = Module::new();
        let cls_sym = module.sym.intern("Lpkg/Widget;");
        let cls_id = ClassId::new(module.classes.len() as u32);
        module.classes.push(ClassData::new(cls_sym, cls_sym));

        let inner_name = module.sym.intern("inner_fn");
        let inner_fn = {
            let mut b = FuncBuilder::new(
                &mut module,
                inner_name,
                FunctionKind::Function,
                Dialect::DynamicEcma,
                FrameAbi::DYNAMIC_DEFAULT,
                &[Ty::Any, Ty::Any, Ty::Any],
            );
            let u = b.const_undefined();
            b.ret(Some(u));
            b.finish()
        };

        let mref_name = module.sym.intern("method_target");
        let mref_fn = {
            let mut b = FuncBuilder::new(
                &mut module,
                mref_name,
                FunctionKind::Generator,
                Dialect::DynamicEcma,
                FrameAbi::DYNAMIC_DEFAULT,
                &[Ty::Any, Ty::Any, Ty::Any],
            );
            let u = b.const_undefined();
            b.ret(Some(u));
            b.finish()
        };

        let outer_name = module.sym.intern("outer_fn");
        let method_sym = module.sym.intern("run");
        let mut b = FuncBuilder::new(
            &mut module,
            outer_name,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any, Ty::Any],
        );
        let formal0 = b.param(3).unwrap();
        let s_val = b.const_str("hello_query");
        let m1 = b.emit_val(Op::Mov { src: s_val }, Ty::Any);
        let casted = b.emit_val(
            Op::CheckCast {
                val: m1,
                target: cls_id,
                non_null: false,
            },
            Ty::Any,
        );
        let m2 = b.emit_val(Op::Mov { src: casted }, Ty::Any);

        // Closure -> DefineMethod -> CheckCast -> CreateGenerator / CreateAsyncGenerator
        let def_fn = b.emit_val(
            Op::DefineFunc {
                body: inner_fn,
                length: 0,
                env: EnvBase::Current,
                captures: Vec::new(),
            },
            Ty::Any,
        );
        let clos = b.emit_val(Op::AllocClosure { func: def_fn }, Ty::Any);
        let clos_mov = b.emit_val(Op::Mov { src: clos }, Ty::Any);
        let proto_obj = b.const_undefined();
        let def_method = b.emit_val(
            Op::DefineMethod {
                object: proto_obj,
                name: method_sym,
                func: clos_mov,
                length: 0,
            },
            Ty::Any,
        );
        let cast_method = b.emit_val(
            Op::CheckCast {
                val: def_method,
                target: cls_id,
                non_null: true,
            },
            Ty::Any,
        );
        let gen_obj = b.emit_val(Op::CreateGenerator { func: cast_method }, Ty::Any);

        // Verifier-valid `ValueDef::Const(MethodRef)` via `frame_const`
        let frame_mref = b.frame_const(Const::method_ref(mref_fn), Ty::Any);
        let async_gen_obj = b.emit_val(Op::CreateAsyncGenerator { func: frame_mref }, Ty::Any);

        // Null / undefined / EtsNullValue sentinels
        let c_null = b.const_null();
        let mov_null = b.emit_val(Op::Mov { src: c_null }, Ty::Any);
        let frame_null = b.frame_const(Const::Null, Ty::Any);
        let mov_frame_null = b.emit_val(Op::Mov { src: frame_null }, Ty::Any);
        let c_undef = b.const_undefined();
        let mov_undef = b.emit_val(Op::Mov { src: c_undef }, Ty::Any);
        let ets_null = b.emit_val(Op::EtsNullValue, Ty::Any);
        let mov_ets_null = b.emit_val(Op::Mov { src: ets_null }, Ty::Any);

        b.ret(Some(async_gen_obj));
        let _ = b.finish();

        let report = crate::verify_module(&module);
        assert!(
            report.is_ok(),
            "positive query fixture must be 100% verifier-valid: {:?}",
            report.errors
        );

        // Mov vs CheckCast / static carrier peeling & const string resolution
        assert_eq!(peel_movs(&module, m2), casted);
        assert_eq!(peel_movs_and_check_casts(&module, m2), s_val);
        assert_eq!(peel_static_carriers(&module, m2), s_val);
        assert_eq!(const_str(&module, m1), Some("hello_query"));
        assert_eq!(
            const_string_sym(&module, m1),
            Some(module.sym.intern("hello_query"))
        );
        assert_eq!(const_id_of(&module, m2), None);
        assert_eq!(const_str(&module, m2), None);
        assert_eq!(
            const_str_with_policy(&module, m2, CarrierPolicy::CHECK_CAST),
            Some("hello_query")
        );

        // Orthogonal closure carrier flags: ALLOC_CLOSURE vs DEFINE_METHOD vs GENERATOR_WRAPPERS
        assert_eq!(
            peel_closure_func_with_policy(&module, clos_mov, CarrierPolicy::ALLOC_CLOSURE),
            Some(inner_fn)
        );
        assert_eq!(
            peel_closure_func_with_policy(&module, def_method, CarrierPolicy::ALLOC_CLOSURE),
            None
        );
        assert_eq!(
            peel_closure_func_with_policy(&module, def_method, CarrierPolicy::DEFINE_METHOD),
            None
        );
        assert_eq!(
            peel_closure_func_with_policy(&module, def_method, CarrierPolicy::METHOD_OR_CLOSURE),
            Some(inner_fn)
        );
        assert_eq!(
            peel_closure_func_with_policy(&module, cast_method, CarrierPolicy::METHOD_OR_CLOSURE),
            None
        );
        assert_eq!(
            peel_closure_func_with_policy(
                &module,
                cast_method,
                CarrierPolicy::CALLABLE_NO_GENERATORS,
            ),
            Some(inner_fn)
        );
        // Generator wrappers are excluded by CALLABLE_NO_GENERATORS and METHOD_OR_CLOSURE,
        // and included by CALLABLE / peel_closure_func:
        assert_eq!(
            peel_closure_func_with_policy(&module, gen_obj, CarrierPolicy::CALLABLE_NO_GENERATORS),
            None
        );
        assert_eq!(
            peel_closure_func_with_policy(
                &module,
                async_gen_obj,
                CarrierPolicy::CALLABLE_NO_GENERATORS,
            ),
            None
        );
        assert_eq!(peel_closure_func(&module, gen_obj), Some(inner_fn));
        assert_eq!(peel_closure_func(&module, async_gen_obj), Some(mref_fn));
        assert_eq!(peel_closure_func(&module, m2), None);
        assert_eq!(peel_closure_func(&module, formal0), None);

        // Null sentinel classification
        assert_eq!(
            classify_null_sentinel(&module, mov_null),
            Some(NullSentinelKind::NullOrUndefinedConst)
        );
        assert_eq!(
            classify_null_sentinel(&module, mov_frame_null),
            Some(NullSentinelKind::NullOrUndefinedConst)
        );
        assert_eq!(
            classify_null_sentinel(&module, mov_undef),
            Some(NullSentinelKind::NullOrUndefinedConst)
        );
        assert_eq!(
            classify_null_sentinel(&module, mov_ets_null),
            Some(NullSentinelKind::EtsNullValue)
        );
        assert_eq!(classify_null_sentinel(&module, m1), None);
        assert_eq!(classify_null_sentinel(&module, formal0), None);
    }

    #[test]
    fn verifier_valid_deep_80_hop_carrier_chains() {
        let mut module = Module::new();
        let cls_sym = module.sym.intern("Lpkg/Target;");
        let cls_id = ClassId::new(module.classes.len() as u32);
        module.classes.push(ClassData::new(cls_sym, cls_sym));

        let callee_name = module.sym.intern("target_callee");
        let callee_fid = {
            let mut b = FuncBuilder::new(
                &mut module,
                callee_name,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                FrameAbi::for_static_arkts(true),
                &[],
            );
            b.set_modifiers(crate::module::Modifiers::STATIC);
            b.ret(None);
            b.finish()
        };

        let host_name = module.sym.intern("host_fn");
        let method_sym = module.sym.intern("step");
        let mut b = FuncBuilder::new(
            &mut module,
            host_name,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any],
        );

        // 1. > 64-hop (80-hop) verifier-valid Mov + CheckCast chain ending at a string constant.
        let base_str = b.const_str("deep_static_const");
        let mut cur_static = base_str;
        for step in 0..80 {
            cur_static = if step % 2 == 0 {
                b.emit_val(Op::Mov { src: cur_static }, Ty::Any)
            } else {
                b.emit_val(
                    Op::CheckCast {
                        val: cur_static,
                        target: cls_id,
                        non_null: step % 4 == 1,
                    },
                    Ty::Any,
                )
            };
        }

        // 2. > 64-hop (72-hop) verifier-valid CALLABLE_NO_GENERATORS chain rooted at DefineFunc.
        let proto_obj = b.const_undefined();
        let base_def = b.emit_val(
            Op::DefineFunc {
                body: callee_fid,
                length: 0,
                env: EnvBase::Current,
                captures: Vec::new(),
            },
            Ty::Any,
        );
        let mut cur_no_gen = base_def;
        for step in 0..72 {
            cur_no_gen = match step % 4 {
                0 => b.emit_val(Op::Mov { src: cur_no_gen }, Ty::Any),
                1 => b.emit_val(
                    Op::CheckCast {
                        val: cur_no_gen,
                        target: cls_id,
                        non_null: false,
                    },
                    Ty::Any,
                ),
                2 => b.emit_val(Op::AllocClosure { func: cur_no_gen }, Ty::Any),
                _ => b.emit_val(
                    Op::DefineMethod {
                        object: proto_obj,
                        name: method_sym,
                        func: cur_no_gen,
                        length: 0,
                    },
                    Ty::Any,
                ),
            };
        }

        // 3. > 64-hop (72-hop) verifier-valid CALLABLE chain rooted at ValueDef::Const(MethodRef).
        let base_mref = b.frame_const(Const::method_ref(callee_fid), Ty::Any);
        let mref_cid = match b.module().value(base_mref).unwrap().def {
            ValueDef::Const(cid) => cid,
            _ => unreachable!(),
        };
        let mut cur_callable = base_mref;
        for step in 0..72 {
            cur_callable = match step % 6 {
                0 => b.emit_val(Op::Mov { src: cur_callable }, Ty::Any),
                1 => b.emit_val(
                    Op::CheckCast {
                        val: cur_callable,
                        target: cls_id,
                        non_null: false,
                    },
                    Ty::Any,
                ),
                2 => b.emit_val(Op::AllocClosure { func: cur_callable }, Ty::Any),
                3 => b.emit_val(
                    Op::DefineMethod {
                        object: proto_obj,
                        name: method_sym,
                        func: cur_callable,
                        length: 0,
                    },
                    Ty::Any,
                ),
                4 => b.emit_val(Op::CreateGenerator { func: cur_callable }, Ty::Any),
                _ => b.emit_val(Op::CreateAsyncGenerator { func: cur_callable }, Ty::Any),
            };
        }

        b.ret(Some(cur_callable));
        let _ = b.finish();

        let report = crate::verify_module(&module);
        assert!(
            report.is_ok(),
            "deep 80-hop positive fixture must be 100% verifier-valid: {:?}",
            report.errors
        );

        assert_eq!(peel_static_carriers(&module, cur_static), base_str);
        assert_eq!(peel_movs_and_check_casts(&module, cur_static), base_str);
        assert_eq!(const_str(&module, cur_static), None);
        assert_eq!(
            const_str_with_policy(&module, cur_static, CarrierPolicy::STATIC_PASS_THROUGH),
            Some("deep_static_const")
        );

        assert_eq!(
            peel_closure_func_with_policy(
                &module,
                cur_no_gen,
                CarrierPolicy::CALLABLE_NO_GENERATORS,
            ),
            Some(callee_fid)
        );
        assert_eq!(
            peel_closure_func_with_policy(
                &module,
                cur_callable,
                CarrierPolicy::CALLABLE_NO_GENERATORS,
            ),
            None
        );
        assert_eq!(peel_closure_func(&module, cur_callable), Some(callee_fid));
        assert_eq!(
            const_id_of_with_policy(&module, cur_callable, CarrierPolicy::CALLABLE),
            Some(mref_cid)
        );
    }

    #[test]
    fn defensive_unverified_ir_void_guards_loadconst_methodref_and_cycles() {
        let mut module = Module::new();
        let cls_sym = module.sym.intern("Lpkg/Unverified;");
        let cls_id = ClassId::new(module.classes.len() as u32);
        module.classes.push(ClassData::new(cls_sym, cls_sym));

        let callee_name = module.sym.intern("unverified_callee");
        let callee_fid = {
            let mut b = FuncBuilder::new(
                &mut module,
                callee_name,
                FunctionKind::Function,
                Dialect::DynamicEcma,
                FrameAbi::DYNAMIC_DEFAULT,
                &[Ty::Any, Ty::Any, Ty::Any],
            );
            let u = b.const_undefined();
            b.ret(Some(u));
            b.finish()
        };

        let host_name = module.sym.intern("unverified_host");
        let hole_name = module.sym.intern("let_x");
        let mut b = FuncBuilder::new(
            &mut module,
            host_name,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any],
        );
        let base_str = b.const_str("unverified_payload");
        let hole_name_val = b.const_str("let_x");
        // Synthetic results attached to void guard instructions & LoadConst(MethodRef):
        let null_checked = b.emit_val(Op::EtsNullCheck { val: base_str }, Ty::Any);
        let hole1 = b.emit_val(
            Op::ThrowUndefinedIfHole {
                name: hole_name_val,
                value: null_checked,
            },
            Ty::Any,
        );
        let hole2 = b.emit_val(
            Op::ThrowUndefinedIfHoleWithName {
                name: hole_name,
                value: hole1,
            },
            Ty::Any,
        );
        let guarded_mov = b.emit_val(Op::Mov { src: hole2 }, Ty::Any);

        let mref_cid = b.module_mut().consts.intern(Const::method_ref(callee_fid));
        let unverified_load_mref = b.emit_val(Op::LoadConst(mref_cid), Ty::Any);
        let wrapped_load_mref = b.emit_val(
            Op::AllocClosure {
                func: unverified_load_mref,
            },
            Ty::Any,
        );
        b.ret(Some(wrapped_load_mref));
        let host_fid = b.finish();

        // Append unverified 3-node Mov cycle and 4-node mixed cycle.
        let host_b0 = module.func(host_fid).unwrap().blocks[0];
        let mov_base_iid = module.insts.len() as u32;
        let mov_base_vid = module.values.len() as u32;
        let va = ValueId::new(mov_base_vid);
        let vb = ValueId::new(mov_base_vid + 1);
        let vc = ValueId::new(mov_base_vid + 2);
        for k in 0..3 {
            module.values.push(crate::Value {
                def: ValueDef::Inst(InstId::new(mov_base_iid + k)),
                ty: Ty::Any,
            });
        }
        module.insts.push(Inst {
            op: Op::Mov { src: vb },
            result: Some(va),
            block: host_b0,
            loc: None,
        });
        module.insts.push(Inst {
            op: Op::Mov { src: vc },
            result: Some(vb),
            block: host_b0,
            loc: None,
        });
        module.insts.push(Inst {
            op: Op::Mov { src: va },
            result: Some(vc),
            block: host_b0,
            loc: None,
        });

        let mix_base_iid = module.insts.len() as u32;
        let mix_base_vid = module.values.len() as u32;
        let v0 = ValueId::new(mix_base_vid);
        let v1 = ValueId::new(mix_base_vid + 1);
        let v2 = ValueId::new(mix_base_vid + 2);
        let v3 = ValueId::new(mix_base_vid + 3);
        for k in 0..4 {
            module.values.push(crate::Value {
                def: ValueDef::Inst(InstId::new(mix_base_iid + k)),
                ty: Ty::Any,
            });
        }
        module.insts.push(Inst {
            op: Op::CheckCast {
                val: v1,
                target: cls_id,
                non_null: false,
            },
            result: Some(v0),
            block: host_b0,
            loc: None,
        });
        module.insts.push(Inst {
            op: Op::EtsNullCheck { val: v2 },
            result: Some(v1),
            block: host_b0,
            loc: None,
        });
        module.insts.push(Inst {
            op: Op::ThrowUndefinedIfHoleWithName {
                name: hole_name,
                value: v3,
            },
            result: Some(v2),
            block: host_b0,
            loc: None,
        });
        module.insts.push(Inst {
            op: Op::AllocClosure { func: v0 },
            result: Some(v3),
            block: host_b0,
            loc: None,
        });

        // Explicitly verify that this fixture is rejected by `verify_module`!
        assert!(!crate::verify_module(&module).is_ok());

        // Defensive tolerance on unverified IR:
        assert_eq!(
            peel_movs_and_hole_checks(&module, guarded_mov),
            null_checked
        );
        assert_eq!(peel_static_carriers(&module, null_checked), base_str);
        assert_eq!(
            const_str_with_policy(&module, guarded_mov, CarrierPolicy::VALUE_GUARDS),
            Some("unverified_payload")
        );
        assert_eq!(
            peel_closure_func_with_policy(&module, wrapped_load_mref, CarrierPolicy::ALLOC_CLOSURE),
            Some(callee_fid)
        );
        assert_eq!(peel_movs(&module, vc), va);
        assert_eq!(classify_null_sentinel(&module, vc), None);
        for start in [v0, v1, v2, v3] {
            assert_eq!(
                peel_value(&module, start, CarrierPolicy::CALLABLE),
                v0,
                "cycle from {start:?} must deterministically pick minimum ValueId {v0:?}"
            );
            assert_eq!(peel_closure_func(&module, start), None);
        }
        assert_eq!(peel_static_carriers(&module, v0), v2);
    }

    #[test]
    fn resolve_const_prop_key_covers_scalars_null_tags_bigints_floats_opaque_and_drop_index() {
        use crate::consts::{ObjectEntry, TypedArrayTag};
        use crate::id::FuncId;

        // 1. Uninterned scalar keys must report `UninternedScalar` (never mutating `module.sym`!).
        let mut m_uninterned = Module::new();
        let c_null_u = m_uninterned.consts.intern(Const::Null);
        let c_undef_u = m_uninterned.consts.intern(Const::Undefined);
        let c_true_u = m_uninterned.consts.intern(Const::Bool(true));
        let c_false_u = m_uninterned.consts.intern(Const::Bool(false));
        let c_i32_255_u = m_uninterned.consts.intern(Const::Int32(255));
        let c_i32_neg_u = m_uninterned.consts.intern(Const::Int32((-1i32) as u32));
        let c_nan_u = m_uninterned.consts.intern(Const::number(f64::NAN));
        let s_hex_big_u = m_uninterned.sym.intern("0x10");
        let c_hex_big_u = m_uninterned.consts.intern(Const::BigInt(s_hex_big_u));

        for cid in [
            c_null_u,
            c_undef_u,
            c_true_u,
            c_false_u,
            c_i32_255_u,
            c_i32_neg_u,
            c_nan_u,
            c_hex_big_u,
        ] {
            let res = resolve_const_prop_key(&m_uninterned, cid);
            assert_eq!(res, ConstPropKey::UninternedScalar, "cid={cid:?}");
            assert_eq!(res.as_sym(), None);
        }
        assert_eq!(
            m_uninterned.sym.len(),
            1,
            "resolve_const_prop_key must never intern new symbols"
        );

        // 2. Comprehensive interned-symbol & opaque matrix, verified both BEFORE and AFTER `drop_index()`.
        let mut m = Module::new();
        let sym_hello = m.sym.intern("hello");
        let sym_null = m.sym.intern("null");
        let sym_undef = m.sym.intern("undefined");
        let sym_true = m.sym.intern("true");
        let sym_false = m.sym.intern("false");
        let sym_neg1 = m.sym.intern("-1");
        let sym_127 = m.sym.intern("127");
        let sym_255 = m.sym.intern("255");
        let sym_i64_min = m.sym.intern(&i64::MIN.to_string());
        let sym_u64_max = m.sym.intern(&u64::MAX.to_string());
        let sym_zero = m.sym.intern("0");
        let sym_16 = m.sym.intern("16");
        let sym_neg16 = m.sym.intern("-16");
        let sym_123 = m.sym.intern("123");
        let sym_huge_dec = m
            .sym
            .intern("-999999999999999999999999999999999999999999999999");
        let sym_nan = m.sym.intern("NaN");
        let sym_inf = m.sym.intern("Infinity");
        let sym_neg_inf = m.sym.intern("-Infinity");
        let sym_max_safe = m.sym.intern("9007199254740991");
        let sym_neg_max_safe = m.sym.intern("-9007199254740991");
        let sym_f32_42 = m.sym.intern("42");

        // Non-canonical & invalid BigInt source texts:
        let raw_big_hex = m.sym.intern("0x10");
        let raw_big_neg_hex = m.sym.intern(" -0X10 ");
        let raw_big_bin = m.sym.intern("0b10000");
        let raw_big_oct = m.sym.intern("0o20");
        let raw_big_neg_zero = m.sym.intern("-0");
        let raw_big_padded = m.sym.intern("+00123");
        let raw_big_invalid = m.sym.intern("not_a_bigint");
        let raw_big_overflow_hex = m.sym.intern("0xffffffffffffffffffffffffffffffff");
        let raw_big_lossy = m.sym.intern_lossy_raw("123", &[0xED, 0xA0, 0x80]);

        let c_str = m.consts.intern(Const::String(sym_hello));
        let c_null = m.consts.intern(Const::Null);
        let c_undef = m.consts.intern(Const::Undefined);
        let c_true = m.consts.intern(Const::Bool(true));
        let c_false = m.consts.intern(Const::Bool(false));
        let c_i32_pos = m.consts.intern(Const::Int32(127));
        let c_i32_255 = m.consts.intern(Const::Int32(255));
        let c_i32_neg = m.consts.intern(Const::Int32((-1i32) as u32));
        let c_i64_min = m.consts.intern(Const::Int64(i64::MIN));
        let c_u64_max = m.consts.intern(Const::UInt64(u64::MAX));
        let c_uninterned_int = m.consts.intern(Const::Int32(77_777));

        let c_big_canon = m.consts.intern(Const::BigInt(sym_123));
        let c_big_zero = m.consts.intern(Const::BigInt(sym_zero));
        let c_big_huge = m.consts.intern(Const::BigInt(sym_huge_dec));
        let c_big_hex = m.consts.intern(Const::BigInt(raw_big_hex));
        let c_big_neg_hex = m.consts.intern(Const::BigInt(raw_big_neg_hex));
        let c_big_bin = m.consts.intern(Const::BigInt(raw_big_bin));
        let c_big_oct = m.consts.intern(Const::BigInt(raw_big_oct));
        let c_big_neg_zero = m.consts.intern(Const::BigInt(raw_big_neg_zero));
        let c_big_padded = m.consts.intern(Const::BigInt(raw_big_padded));
        let c_big_invalid = m.consts.intern(Const::BigInt(raw_big_invalid));
        let c_big_overflow_hex = m.consts.intern(Const::BigInt(raw_big_overflow_hex));
        let c_big_lossy = m.consts.intern(Const::BigInt(raw_big_lossy));
        let c_big_oob_sym = m.consts.intern(Const::BigInt(Sym::new(99_999)));

        let c_num_nan = m.consts.intern(Const::number(f64::NAN));
        let c_num_inf = m.consts.intern(Const::number(f64::INFINITY));
        let c_num_neg_inf = m.consts.intern(Const::number(f64::NEG_INFINITY));
        let c_num_neg_zero = m.consts.intern(Const::number(-0.0));
        let c_num_pos_zero = m.consts.intern(Const::number(0.0));
        let c_num_max_safe = m.consts.intern(Const::number(9_007_199_254_740_991.0));
        let c_num_neg_max_safe = m.consts.intern(Const::number(-9_007_199_254_740_991.0));
        let c_num_frac = m.consts.intern(Const::number(1.5));
        let c_num_unsafe = m.consts.intern(Const::number(9_007_199_254_740_992.0));
        let c_num_1e22 = m.consts.intern(Const::number(1e22));

        let c_f32_nan = m.consts.intern(Const::float32(f32::NAN));
        let c_f32_inf = m.consts.intern(Const::float32(f32::INFINITY));
        let c_f32_neg_inf = m.consts.intern(Const::float32(f32::NEG_INFINITY));
        let c_f32_neg_zero = m.consts.intern(Const::float32(-0.0));
        let c_f32_42 = m.consts.intern(Const::float32(42.0));
        let c_f32_frac = m.consts.intern(Const::float32(1.5));
        let c_f32_huge = m.consts.intern(Const::float32(1e22));

        let c_hole = m.consts.intern(Const::Hole);
        let c_acc = m.consts.intern(Const::AccessorPlaceholder);
        let c_aff = m.consts.intern(Const::MethodAffiliate(1));
        let c_arr = m.consts.push_array([c_str]);
        let c_tarr = m.consts.push(Const::TypedArrayLiteral {
            tag: TypedArrayTag::I32,
            items: vec![c_i32_pos],
        });
        let c_obj = m.consts.push_object([ObjectEntry::new(c_str, c_null)]);
        let c_mref = m.consts.intern(Const::method_ref(FuncId::new(0)));

        let check_all = |module: &Module| {
            let expected_syms = [
                (c_str, sym_hello),
                (c_null, sym_null),
                (c_undef, sym_undef),
                (c_true, sym_true),
                (c_false, sym_false),
                (c_i32_pos, sym_127),
                (c_i32_255, sym_255),
                (c_i32_neg, sym_neg1),
                (c_i64_min, sym_i64_min),
                (c_u64_max, sym_u64_max),
                (c_big_canon, sym_123),
                (c_big_zero, sym_zero),
                (c_big_huge, sym_huge_dec),
                (c_big_hex, sym_16),
                (c_big_neg_hex, sym_neg16),
                (c_big_bin, sym_16),
                (c_big_oct, sym_16),
                (c_big_neg_zero, sym_zero),
                (c_big_padded, sym_123),
                (c_num_nan, sym_nan),
                (c_num_inf, sym_inf),
                (c_num_neg_inf, sym_neg_inf),
                (c_num_neg_zero, sym_zero),
                (c_num_pos_zero, sym_zero),
                (c_num_max_safe, sym_max_safe),
                (c_num_neg_max_safe, sym_neg_max_safe),
                (c_f32_nan, sym_nan),
                (c_f32_inf, sym_inf),
                (c_f32_neg_inf, sym_neg_inf),
                (c_f32_neg_zero, sym_zero),
                (c_f32_42, sym_f32_42),
            ];
            for (cid, want_sym) in expected_syms {
                let got = resolve_const_prop_key(module, cid);
                assert_eq!(got, ConstPropKey::Sym(want_sym), "cid={cid:?}");
                assert_eq!(got.as_sym(), Some(want_sym));
            }

            assert_eq!(
                resolve_const_prop_key(module, c_uninterned_int),
                ConstPropKey::UninternedScalar
            );

            let expected_opaque = [
                c_big_invalid,
                c_big_overflow_hex,
                c_big_lossy,
                c_big_oob_sym,
                c_num_frac,
                c_num_unsafe,
                c_num_1e22,
                c_f32_frac,
                c_f32_huge,
                c_hole,
                c_acc,
                c_aff,
                c_arr,
                c_tarr,
                c_obj,
                c_mref,
                ConstId::new(99_999),
            ];
            for cid in expected_opaque {
                let got = resolve_const_prop_key(module, cid);
                assert_eq!(got, ConstPropKey::Opaque, "expected Opaque for cid={cid:?}");
                assert_eq!(got.as_sym(), None);
            }
        };

        assert!(m.sym.has_index());
        check_all(&m);

        m.sym.drop_index();
        assert!(!m.sym.has_index());
        check_all(&m);
        assert!(
            !m.sym.has_index(),
            "resolve_const_prop_key must never rebuild dropped SymbolTable index"
        );
    }

    #[test]
    fn lex_env_kind_ord_total_ordering_and_btree_set() {
        use std::collections::BTreeSet;

        use crate::op::LexEnvKind;

        assert!(LexEnvKind::Plain < LexEnvKind::Sendable);
        assert!(LexEnvKind::Sendable < LexEnvKind::Patch);
        assert!(LexEnvKind::Plain < LexEnvKind::Patch);

        let ordered: Vec<LexEnvKind> = BTreeSet::from([
            LexEnvKind::Patch,
            LexEnvKind::Plain,
            LexEnvKind::Sendable,
            LexEnvKind::Plain,
        ])
        .into_iter()
        .collect();
        assert_eq!(
            ordered,
            vec![LexEnvKind::Plain, LexEnvKind::Sendable, LexEnvKind::Patch]
        );
    }

    #[test]
    fn value_roots_func_value_roots_and_nullish_across_policies_dags_cycles_and_cross_func() {
        use crate::function::{Edge, EdgeKind};
        use crate::op::{BinOp, PhiInput};

        let mut module = Module::new();
        let cls_sym = module.sym.intern("Lpkg/CarrierBox;");
        let cls_id = ClassId::new(module.classes.len() as u32);
        module.classes.push(ClassData::new(cls_sym, cls_sym));
        let hole_sym = module.sym.intern("tdz_slot");

        // `f0`: defines multi-hop carrier chains (one consumed cross-function by `f1`,
        // one unreferenced outside `f0`) plus nullish & non-nullish roots.
        let f0_name = module.sym.intern("producer_f0");
        let (f0, ext_str_root, ext_cross_leaf, unreferenced_f0_leaf, unreferenced_f0_null_leaf) = {
            let mut b = FuncBuilder::new(
                &mut module,
                f0_name,
                FunctionKind::Function,
                Dialect::DynamicEcma,
                FrameAbi::DYNAMIC_DEFAULT,
                &[Ty::Any, Ty::Any, Ty::Any],
            );
            let ext_root = b.const_str("cross_fn_payload");
            let ext_m1 = b.emit_val(Op::Mov { src: ext_root }, Ty::Any);
            let ext_cast = b.emit_val(
                Op::CheckCast {
                    val: ext_m1,
                    target: cls_id,
                    non_null: false,
                },
                Ty::Any,
            );
            let ext_hole = b.emit_val(
                Op::ThrowUndefinedIfHoleWithName {
                    name: hole_sym,
                    value: ext_cast,
                },
                Ty::Any,
            );
            let ext_leaf = b.emit_val(Op::Mov { src: ext_hole }, Ty::Any);

            // Unreferenced chain in `f0` (never mentioned in `f1`):
            let unref_root = b.const_i32(42);
            let unref_m1 = b.emit_val(Op::Mov { src: unref_root }, Ty::Any);
            let unref_cast = b.emit_val(
                Op::CheckCast {
                    val: unref_m1,
                    target: cls_id,
                    non_null: false,
                },
                Ty::Any,
            );

            // Unreferenced nullish chain in `f0`:
            let unref_null = b.const_null();
            let unref_null_cast = b.emit_val(
                Op::CheckCast {
                    val: unref_null,
                    target: cls_id,
                    non_null: false,
                },
                Ty::Any,
            );
            let unref_null_mov = b.emit_val(
                Op::Mov {
                    src: unref_null_cast,
                },
                Ty::Any,
            );

            b.ret(Some(unref_cast));
            let fid = b.finish();
            (fid, ext_root, ext_leaf, unref_cast, unref_null_mov)
        };

        // `f1`: multi-block diamond DAG, nullish sentinels (`Undefined`, `Null`, `Hole`,
        // `LoadConst`, `ValueDef::Const`, `EtsNullValue`), non-nullish strings/ints,
        // `CHECK_CAST_AND_HOLE_GUARDS` vs `VALUE_GUARDS` (`EtsNullCheck` boundary),
        // cross-function operand `ext_cross_leaf`, and malformed cyclic / OOB chains.
        let f1_name = module.sym.intern("consumer_f1");
        let mut b = FuncBuilder::new(
            &mut module,
            f1_name,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any, Ty::Any],
        );
        let entry_b = b.current_block();
        let left_b = b.new_block();
        let right_b = b.new_block();
        let join_b = b.new_block();

        let formal = b.param(3).unwrap();
        let hole_name_val = b.const_str("tdz_runtime");

        // Shared diamond stem: `stem_root <- stem_m1 <- stem_cast <- stem_hole`
        let stem_root = b.const_str("diamond_root");
        let stem_m1 = b.emit_val(Op::Mov { src: stem_root }, Ty::Any);
        let stem_cast = b.emit_val(
            Op::CheckCast {
                val: stem_m1,
                target: cls_id,
                non_null: false,
            },
            Ty::Any,
        );
        let stem_hole = b.emit_val(
            Op::ThrowUndefinedIfHole {
                name: hole_name_val,
                value: stem_cast,
            },
            Ty::Any,
        );

        // Nullish values (`LoadConst`, `ValueDef::Const`, and `Op::EtsNullValue`):
        let lc_undef = b.const_undefined();
        let lc_null = b.const_null();
        let hole_cid = b.module_mut().consts.intern(Const::Hole);
        let lc_hole = b.emit_val(Op::LoadConst(hole_cid), Ty::Any);
        let vc_undef = b.frame_const(Const::Undefined, Ty::Any);
        let vc_null = b.frame_const(Const::Null, Ty::Any);
        let vc_hole = b.frame_const(Const::Hole, Ty::Any);
        let ets_null = b.emit_val(Op::EtsNullValue, Ty::Any);

        // Non-nullish values:
        let non_null_zero = b.const_i32(0);
        let non_null_empty_str = b.const_str("");
        let non_null_str_null = b.const_str("null");
        let non_null_false = b.const_bool(false);

        // Carrier-wrapped nullish chain testing MOVS vs CHECK_CAST_AND_HOLE_GUARDS vs VALUE_GUARDS:
        // `lc_hole <- mov_hole <- cast_hole <- tdz_hole <- nullcheck_hole <- mov_after_nullcheck`
        let mov_hole = b.emit_val(Op::Mov { src: lc_hole }, Ty::Any);
        let cast_hole = b.emit_val(
            Op::CheckCast {
                val: mov_hole,
                target: cls_id,
                non_null: false,
            },
            Ty::Any,
        );
        let tdz_hole = b.emit_val(
            Op::ThrowUndefinedIfHoleWithName {
                name: hole_sym,
                value: cast_hole,
            },
            Ty::Any,
        );
        let nullcheck_hole = b.emit_val(Op::EtsNullCheck { val: tdz_hole }, Ty::Any);
        let mov_after_nullcheck = b.emit_val(
            Op::Mov {
                src: nullcheck_hole,
            },
            Ty::Any,
        );

        let mov_ets_null = b.emit_val(Op::Mov { src: ets_null }, Ty::Any);
        let cast_ets_null = b.emit_val(
            Op::CheckCast {
                val: mov_ets_null,
                target: cls_id,
                non_null: false,
            },
            Ty::Any,
        );

        b.cond_branch(formal, left_b, right_b);

        // Left diamond branch: peels `stem_hole` further + consumes cross-function `ext_cross_leaf`
        b.switch_to_block(left_b);
        let left_branch_leaf = b.emit_val(Op::Mov { src: stem_hole }, Ty::Any);
        let cross_fn_sum = b.emit_val(
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: left_branch_leaf,
                rhs: ext_cross_leaf,
            },
            Ty::Any,
        );
        b.branch(join_b);

        // Right diamond branch: peels `stem_hole` via another `CheckCast` + `Mov`
        b.switch_to_block(right_b);
        let right_cast = b.emit_val(
            Op::CheckCast {
                val: stem_hole,
                target: cls_id,
                non_null: true,
            },
            Ty::Any,
        );
        let right_branch_leaf = b.emit_val(Op::Mov { src: right_cast }, Ty::Any);
        b.branch(join_b);

        b.switch_to_block(join_b);
        let joined_phi = b.emit_val(
            Op::Phi {
                entries: vec![
                    PhiInput::normal(left_b, cross_fn_sum),
                    PhiInput::normal(right_b, right_branch_leaf),
                ],
            },
            Ty::Any,
        );
        b.ret(Some(joined_phi));
        let f1 = b.finish();
        let _ = entry_b;

        // Append malformed cyclic & out-of-arena carrier fixtures to `f1`'s entry block:
        // 1. Self-loop `v_self = Mov(v_self)`
        // 2. Rho-cycle where tail `v_low_tail` has SMALLER ValueId than cycle `{v_cyc_hi, v_cyc_mid}`
        //    (`v_low_tail -> v_cyc_hi -> v_cyc_mid -> v_cyc_hi`, canonical min on cycle is `v_cyc_mid`)
        //    plus higher tail `v_high_tail -> v_cyc_hi`
        // 3. Out-of-arena Mov `v_oob_mov = Mov(ValueId(77_777))`
        let f1_b0 = module.func(f1).unwrap().blocks[0];

        let self_iid = InstId::new(module.insts.len() as u32);
        let v_self = ValueId::new(module.values.len() as u32);
        module.values.push(crate::Value {
            def: ValueDef::Inst(self_iid),
            ty: Ty::Any,
        });
        module.insts.push(Inst {
            op: Op::Mov { src: v_self },
            result: Some(v_self),
            block: f1_b0,
            loc: None,
        });
        module.blocks[f1_b0.index()].insts.push(self_iid);

        let rho_base_iid = module.insts.len() as u32;
        let rho_base_vid = module.values.len() as u32;
        let v_low_tail = ValueId::new(rho_base_vid);
        let v_cyc_mid = ValueId::new(rho_base_vid + 1);
        let v_cyc_hi = ValueId::new(rho_base_vid + 2);
        let v_high_tail = ValueId::new(rho_base_vid + 3);
        for k in 0..4 {
            module.values.push(crate::Value {
                def: ValueDef::Inst(InstId::new(rho_base_iid + k)),
                ty: Ty::Any,
            });
        }
        module.insts.push(Inst {
            op: Op::Mov { src: v_cyc_hi },
            result: Some(v_low_tail),
            block: f1_b0,
            loc: None,
        });
        module.insts.push(Inst {
            op: Op::CheckCast {
                val: v_cyc_hi,
                target: cls_id,
                non_null: false,
            },
            result: Some(v_cyc_mid),
            block: f1_b0,
            loc: None,
        });
        module.insts.push(Inst {
            op: Op::Mov { src: v_cyc_mid },
            result: Some(v_cyc_hi),
            block: f1_b0,
            loc: None,
        });
        module.insts.push(Inst {
            op: Op::CheckCast {
                val: v_cyc_hi,
                target: cls_id,
                non_null: false,
            },
            result: Some(v_high_tail),
            block: f1_b0,
            loc: None,
        });
        for k in 0..4 {
            module.blocks[f1_b0.index()]
                .insts
                .push(InstId::new(rho_base_iid + k));
        }

        let oob_src = ValueId::new(77_777);
        let oob_mov_iid = InstId::new(module.insts.len() as u32);
        let v_oob_mov = ValueId::new(module.values.len() as u32);
        module.values.push(crate::Value {
            def: ValueDef::Inst(oob_mov_iid),
            ty: Ty::Any,
        });
        module.insts.push(Inst {
            op: Op::Mov { src: oob_src },
            result: Some(v_oob_mov),
            block: f1_b0,
            loc: None,
        });
        module.blocks[f1_b0.index()].insts.push(oob_mov_iid);

        // ExceptionParam negative nullish check:
        let exc_val = ValueId::new(module.values.len() as u32);
        module.values.push(crate::Value {
            def: ValueDef::ExceptionParam(f1_b0),
            ty: Ty::Any,
        });
        let _ = Edge {
            from: f1_b0,
            kind: EdgeKind::Exceptional,
        };

        // Direct checks on `CHECK_CAST_AND_HOLE_GUARDS` vs `MOVS` vs `VALUE_GUARDS`:
        assert_eq!(
            peel_value(
                &module,
                left_branch_leaf,
                CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS
            ),
            stem_root
        );
        assert_eq!(
            peel_value(
                &module,
                right_branch_leaf,
                CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS
            ),
            stem_root
        );
        assert_eq!(
            peel_value(
                &module,
                mov_after_nullcheck,
                CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS
            ),
            nullcheck_hole,
            "CHECK_CAST_AND_HOLE_GUARDS must not peel Op::EtsNullCheck"
        );
        assert_eq!(
            peel_value(&module, mov_after_nullcheck, CarrierPolicy::VALUE_GUARDS),
            lc_hole
        );
        assert_eq!(
            peel_value(&module, tdz_hole, CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS),
            lc_hole
        );

        // Rho-cycle canonical minimum on cycle (`v_cyc_mid`, never `v_low_tail`):
        for &v in &[v_low_tail, v_cyc_mid, v_cyc_hi, v_high_tail] {
            assert_eq!(
                peel_value(&module, v, CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS),
                v_cyc_mid
            );
        }
        assert_eq!(peel_value(&module, v_self, CarrierPolicy::MOVS), v_self);
        assert_eq!(peel_value(&module, v_oob_mov, CarrierPolicy::MOVS), oob_src);

        // Nullish direct queries:
        for &nv in &[
            lc_undef,
            lc_null,
            lc_hole,
            vc_undef,
            vc_null,
            vc_hole,
            ets_null,
            mov_hole,
            mov_ets_null,
        ] {
            assert!(is_nullish_value(&module, nv), "expected nullish for {nv:?}");
        }
        assert!(!is_nullish_value(&module, cast_hole));
        assert!(!is_nullish_value(&module, cast_ets_null));
        assert!(is_nullish_with_policy(
            &module,
            cast_ets_null,
            CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS
        ));
        assert!(is_nullish_with_policy(
            &module,
            tdz_hole,
            CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS
        ));
        assert!(!is_nullish_with_policy(
            &module,
            mov_after_nullcheck,
            CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS
        ));
        assert!(is_nullish_with_policy(
            &module,
            mov_after_nullcheck,
            CarrierPolicy::VALUE_GUARDS
        ));
        for &nnv in &[
            formal,
            exc_val,
            non_null_zero,
            non_null_empty_str,
            non_null_str_null,
            non_null_false,
            stem_root,
            v_self,
            v_low_tail,
            v_oob_mov,
            oob_src,
            ValueId::new(u32::MAX),
        ] {
            assert!(
                !is_nullish_with_policy(&module, nnv, CarrierPolicy::VALUE_GUARDS),
                "expected non-nullish for {nnv:?}"
            );
        }

        // Cross-function `FuncValueRoots` checks on `f1` under `CHECK_CAST_AND_HOLE_GUARDS`:
        let fd0 = module.func(f0).unwrap();
        let fd1 = module.func(f1).unwrap();
        let f1_cchg =
            FuncValueRoots::build(&module, fd1, CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS);
        assert_eq!(f1_cchg.policy(), CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS);
        // `ext_cross_leaf` is an operand in `f1`, so its entire cross-function chain is pre-indexed!
        assert_eq!(f1_cchg.peel(ext_cross_leaf), ext_str_root);
        assert_eq!(f1_cchg.peel_in(&module, ext_cross_leaf), ext_str_root);
        // `unreferenced_f0_leaf` & `unreferenced_f0_null_leaf` are never referenced in `f1`:
        // `peel` leaves them untouched while `peel_in` / `is_nullish` fall back seamlessly!
        assert_eq!(f1_cchg.peel(unreferenced_f0_leaf), unreferenced_f0_leaf);
        assert_eq!(
            f1_cchg.peel_in(&module, unreferenced_f0_leaf),
            peel_value(
                &module,
                unreferenced_f0_leaf,
                CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS
            )
        );
        assert!(f1_cchg.is_nullish(&module, unreferenced_f0_null_leaf));
        assert_eq!(FuncValueRoots::default().policy(), CarrierPolicy::MOVS);
        assert_eq!(
            FuncValueRoots::default().peel_in(&module, mov_hole),
            lc_hole
        );

        // Exhaustive bit-for-bit parity across all `ValueId`s and policies for
        // `ValueRoots` and `FuncValueRoots`:
        let policies = [
            CarrierPolicy::MOVS,
            CarrierPolicy::CHECK_CAST_AND_HOLE_GUARDS,
            CarrierPolicy::STATIC_PASS_THROUGH,
            CarrierPolicy::VALUE_GUARDS,
            CarrierPolicy::CALLABLE,
        ];
        for policy in policies {
            let vr = ValueRoots::build(&module, policy);
            let f0_roots = FuncValueRoots::build(&module, fd0, policy);
            let f1_roots = FuncValueRoots::build(&module, fd1, policy);

            assert_eq!(vr.policy(), policy);
            assert_eq!(vr.as_slice().len(), module.values.len());
            assert_eq!(f0_roots.policy(), policy);
            assert_eq!(f1_roots.policy(), policy);

            for raw in 0..(module.values.len() as u32) {
                let v = ValueId::new(raw);
                let want = peel_value(&module, v, policy);
                let want_nullish = is_nullish_with_policy(&module, v, policy);

                assert_eq!(vr.as_slice()[v.index()], want, "policy={policy:?} v={v:?}");
                assert_eq!(vr.peel(v), want, "policy={policy:?} v={v:?}");
                assert_eq!(vr.peel_in(&module, v), want, "policy={policy:?} v={v:?}");
                assert_eq!(
                    vr.is_nullish(&module, v),
                    want_nullish,
                    "policy={policy:?} v={v:?}"
                );

                assert_eq!(
                    f0_roots.peel_in(&module, v),
                    want,
                    "f0 peel_in policy={policy:?} v={v:?}"
                );
                assert_eq!(
                    f1_roots.peel_in(&module, v),
                    want,
                    "f1 peel_in policy={policy:?} v={v:?}"
                );
                assert_eq!(
                    f0_roots.is_nullish(&module, v),
                    want_nullish,
                    "f0 is_nullish policy={policy:?} v={v:?}"
                );
                assert_eq!(
                    f1_roots.is_nullish(&module, v),
                    want_nullish,
                    "f1 is_nullish policy={policy:?} v={v:?}"
                );
            }

            // Out-of-bounds probes:
            for oob in [oob_src, ValueId::new(u32::MAX)] {
                assert_eq!(vr.peel(oob), oob);
                assert_eq!(vr.peel_in(&module, oob), oob);
                assert!(!vr.is_nullish(&module, oob));
                assert_eq!(f1_roots.peel(oob), oob);
                assert_eq!(f1_roots.peel_in(&module, oob), oob);
                assert!(!f1_roots.is_nullish(&module, oob));
            }
        }

        // Value appended after `ValueRoots::build` resolves via `peel_in`:
        let vr_before = ValueRoots::build(&module, CarrierPolicy::MOVS);
        let late_iid = InstId::new(module.insts.len() as u32);
        let late_vid = ValueId::new(module.values.len() as u32);
        module.values.push(crate::Value {
            def: ValueDef::Inst(late_iid),
            ty: Ty::Any,
        });
        module.insts.push(Inst {
            op: Op::Mov { src: lc_null },
            result: Some(late_vid),
            block: f1_b0,
            loc: None,
        });
        assert_eq!(vr_before.peel(late_vid), late_vid);
        assert_eq!(vr_before.peel_in(&module, late_vid), lc_null);
        assert!(vr_before.is_nullish(&module, late_vid));
    }

    #[test]
    fn brent_func_value_roots_matches_peel_value_across_cycles_tails_and_deep_4096_mov_chains() {
        use crate::op::BinOp;

        let mut module = Module::new();
        let cls_sym = module.sym.intern("Lpkg/BrentCarrier;");
        let cls_id = ClassId::new(module.classes.len() as u32);
        module.classes.push(ClassData::new(cls_sym, cls_sym));

        // 1. Verifier-valid deep `4,096`-hop `Mov` chain followed by `1,024`
        //    independent `2`-hop `Mov` chains. `use_b` is placed before `def_b`
        //    in `fd.blocks` while `entry_b -> def_b -> use_b` preserves strict
        //    SSA dominance, forcing `FuncValueRoots::build` to traverse the
        //    full `4,096`-hop chain leaf-first before resolving all `1,024`
        //    `2`-hop chains with `path` at high capacity.
        let deep_fn_name = module.sym.intern("deep_4096_plus_1024_two_hop");
        let (deep_fid, deep_root, deep_chain, two_hop_chains, param_val, cast_val) = {
            let mut b = FuncBuilder::new(
                &mut module,
                deep_fn_name,
                FunctionKind::Function,
                Dialect::DynamicEcma,
                FrameAbi::DYNAMIC_DEFAULT,
                &[Ty::Any, Ty::Any, Ty::Any, Ty::Any],
            );
            let param_v = b.param(3).unwrap();
            let use_b = b.new_block();
            let def_b = b.new_block();
            b.branch(def_b);

            b.switch_to_block(def_b);
            let root_4096 = b.const_i32(4_096);
            let mut chain_4096 = Vec::with_capacity(4_097);
            chain_4096.push(root_4096);
            let mut cur = root_4096;
            for _ in 0..4_096 {
                cur = b.emit_val(Op::Mov { src: cur }, Ty::Any);
                chain_4096.push(cur);
            }
            let leaf_4096 = cur;

            let mut pairs = Vec::with_capacity(1_024);
            for idx in 0..1_024i32 {
                let r = b.const_i32(idx);
                let h1 = b.emit_val(Op::Mov { src: r }, Ty::Any);
                let h2 = b.emit_val(Op::Mov { src: h1 }, Ty::Any);
                pairs.push((r, h1, h2));
            }
            let casted = b.emit_val(
                Op::CheckCast {
                    val: param_v,
                    target: cls_id,
                    non_null: false,
                },
                Ty::Any,
            );
            b.branch(use_b);

            b.switch_to_block(use_b);
            let mut acc = b.emit_val(
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: leaf_4096,
                    rhs: param_v,
                },
                Ty::Any,
            );
            for &(_, _, leaf2) in &pairs {
                acc = b.emit_val(
                    Op::BinaryOp {
                        op: BinOp::Add,
                        lhs: acc,
                        rhs: leaf2,
                    },
                    Ty::Any,
                );
            }
            b.ret(Some(acc));
            let fid = b.finish();
            (fid, root_4096, chain_4096, pairs, param_v, casted)
        };

        let verify_deep = crate::verify_module(&module);
        assert!(
            verify_deep.is_ok(),
            "deep 4,096-hop + 1,024 x 2-hop fixture must be 100% verifier-valid: {:?}",
            verify_deep.errors
        );

        // Direct `step_carrier` public API checks:
        assert_eq!(step_carrier(&module, param_val, CarrierPolicy::MOVS), None);
        assert_eq!(step_carrier(&module, deep_root, CarrierPolicy::MOVS), None);
        assert_eq!(
            step_carrier(&module, deep_chain[1], CarrierPolicy::MOVS),
            Some(deep_root)
        );
        assert_eq!(step_carrier(&module, cast_val, CarrierPolicy::MOVS), None);
        assert_eq!(
            step_carrier(&module, cast_val, CarrierPolicy::CHECK_CAST),
            Some(param_val)
        );
        assert_eq!(
            step_carrier(&module, ValueId::new(u32::MAX), CarrierPolicy::MOVS),
            None
        );

        let deep_fd = module.func(deep_fid).unwrap();
        let deep_roots = FuncValueRoots::build(&module, deep_fd, CarrierPolicy::MOVS);
        for &v in &deep_chain {
            assert_eq!(deep_roots.peel(v), deep_root);
            assert_eq!(deep_roots.peel_in(&module, v), deep_root);
            assert_eq!(peel_value(&module, v, CarrierPolicy::MOVS), deep_root);
        }
        for &(r, h1, h2) in &two_hop_chains {
            assert_eq!(deep_roots.peel(r), r);
            assert_eq!(deep_roots.peel(h1), r);
            assert_eq!(deep_roots.peel(h2), r);
            assert_eq!(peel_value(&module, h2, CarrierPolicy::MOVS), r);
        }

        // 2. Malformed cyclic carrier fixtures covering:
        //    - 1-cycle `A -> A` and tail + 1-cycle `X -> A -> A` (`X < A`)
        //    - 2-cycle `A -> B -> A` (visited from `A` first and from `B` first)
        //    - 3-cycle `A -> B -> C -> A` across all 3 discovery entry rotations
        //      (including `B -> C -> A -> B` visited from `B` first with `A < B < C`)
        //    - tail + 2-cycle `X -> A -> B -> A` (`X < A < B`, min must be `A`, never `X`)
        //    - 2-hop tail + 2-cycle `X -> Y -> A -> B -> A` (`X < Y < A < B`, min must be `A`)
        let cyc_fn_name = module.sym.intern("malformed_brent_cycles");
        let cyc_fid = {
            let mut b = FuncBuilder::new(
                &mut module,
                cyc_fn_name,
                FunctionKind::Function,
                Dialect::DynamicEcma,
                FrameAbi::DYNAMIC_DEFAULT,
                &[Ty::Any, Ty::Any, Ty::Any],
            );
            let u = b.const_undefined();
            b.ret(Some(u));
            b.finish()
        };
        let cyc_b0 = module.func(cyc_fid).unwrap().blocks[0];

        let alloc_vals = |m: &mut Module, count: u32| -> (u32, Vec<ValueId>) {
            let base_iid = m.insts.len() as u32;
            let base_vid = m.values.len() as u32;
            let mut vids = Vec::with_capacity(count as usize);
            for k in 0..count {
                let vid = ValueId::new(base_vid + k);
                m.values.push(crate::Value {
                    def: ValueDef::Inst(InstId::new(base_iid + k)),
                    ty: Ty::Any,
                });
                vids.push(vid);
            }
            (base_iid, vids)
        };
        let push_mov = |m: &mut Module, res: ValueId, src: ValueId| -> InstId {
            let iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op: Op::Mov { src },
                result: Some(res),
                block: cyc_b0,
                loc: None,
            });
            iid
        };

        let mut cyc_vals = Vec::new();

        // (a) 1-cycle `A -> A`
        let (_, v_1cyc) = alloc_vals(&mut module, 1);
        let iid_1cyc = push_mov(&mut module, v_1cyc[0], v_1cyc[0]);
        module.blocks[cyc_b0.index()].insts.push(iid_1cyc);
        cyc_vals.extend_from_slice(&v_1cyc);

        // (b) Tail + 1-cycle `X -> A -> A` with `X < A` (visited from `X` first)
        let (_, v_tail1) = alloc_vals(&mut module, 2);
        assert!(v_tail1[0] < v_tail1[1]);
        let iid_t1_x = push_mov(&mut module, v_tail1[0], v_tail1[1]);
        let iid_t1_a = push_mov(&mut module, v_tail1[1], v_tail1[1]);
        module.blocks[cyc_b0.index()]
            .insts
            .extend([iid_t1_x, iid_t1_a]);
        cyc_vals.extend_from_slice(&v_tail1);

        // (c) 2-cycle `A -> B -> A` (`A < B`), one visited from `A` first, one from `B` first
        let (_, v_2cyc_ab) = alloc_vals(&mut module, 2);
        let iid_2ab_a = push_mov(&mut module, v_2cyc_ab[0], v_2cyc_ab[1]);
        let iid_2ab_b = push_mov(&mut module, v_2cyc_ab[1], v_2cyc_ab[0]);
        module.blocks[cyc_b0.index()]
            .insts
            .extend([iid_2ab_a, iid_2ab_b]);
        cyc_vals.extend_from_slice(&v_2cyc_ab);

        let (_, v_2cyc_ba) = alloc_vals(&mut module, 2);
        let iid_2ba_a = push_mov(&mut module, v_2cyc_ba[0], v_2cyc_ba[1]);
        let iid_2ba_b = push_mov(&mut module, v_2cyc_ba[1], v_2cyc_ba[0]);
        // Push `B` before `A` in `block.insts` so `FuncValueRoots::build` discovers `B` first:
        module.blocks[cyc_b0.index()]
            .insts
            .extend([iid_2ba_b, iid_2ba_a]);
        cyc_vals.extend_from_slice(&v_2cyc_ba);

        // (d) 3-cycle `A -> B -> C -> A` (`A < B < C`) across all 3 discovery start nodes
        let mut three_cycles = Vec::new();
        for start_rot in 0..3usize {
            let (_, v3) = alloc_vals(&mut module, 3);
            assert!(v3[0] < v3[1] && v3[1] < v3[2]);
            let i0 = push_mov(&mut module, v3[0], v3[1]);
            let i1 = push_mov(&mut module, v3[1], v3[2]);
            let i2 = push_mov(&mut module, v3[2], v3[0]);
            let inst_order = match start_rot {
                0 => [i0, i1, i2],
                1 => [i1, i2, i0],
                _ => [i2, i0, i1],
            };
            module.blocks[cyc_b0.index()].insts.extend(inst_order);
            cyc_vals.extend_from_slice(&v3);
            three_cycles.push(v3);
        }

        // (e) Tail + 2-cycle `X -> A -> B -> A` with `X.raw() < A.raw() < B.raw()`
        let (_, v_xaba) = alloc_vals(&mut module, 3);
        let (vx, va, vb) = (v_xaba[0], v_xaba[1], v_xaba[2]);
        assert!(vx.raw() < va.raw() && va.raw() < vb.raw());
        let iid_x = push_mov(&mut module, vx, va);
        let iid_a = push_mov(&mut module, va, vb);
        let iid_b = push_mov(&mut module, vb, va);
        module.blocks[cyc_b0.index()]
            .insts
            .extend([iid_x, iid_a, iid_b]);
        cyc_vals.extend_from_slice(&v_xaba);

        // (f) 2-hop tail + 2-cycle `X -> Y -> A -> B -> A` with `X < Y < A < B`
        let (_, v_xyaba) = alloc_vals(&mut module, 4);
        let (vx2, vy2, va2, vb2) = (v_xyaba[0], v_xyaba[1], v_xyaba[2], v_xyaba[3]);
        assert!(vx2.raw() < vy2.raw() && vy2.raw() < va2.raw() && va2.raw() < vb2.raw());
        let iid_x2 = push_mov(&mut module, vx2, vy2);
        let iid_y2 = push_mov(&mut module, vy2, va2);
        let iid_a2 = push_mov(&mut module, va2, vb2);
        let iid_b2 = push_mov(&mut module, vb2, va2);
        module.blocks[cyc_b0.index()]
            .insts
            .extend([iid_x2, iid_y2, iid_a2, iid_b2]);
        cyc_vals.extend_from_slice(&v_xyaba);

        let cyc_fd = module.func(cyc_fid).unwrap();
        let cyc_roots = FuncValueRoots::build(&module, cyc_fd, CarrierPolicy::MOVS);
        let whole_roots = ValueRoots::build(&module, CarrierPolicy::MOVS);

        // Explicit canonical minimum assertions:
        assert_eq!(cyc_roots.peel(v_1cyc[0]), v_1cyc[0]);
        assert_eq!(cyc_roots.peel(v_tail1[0]), v_tail1[1]);
        assert_eq!(cyc_roots.peel(v_tail1[1]), v_tail1[1]);
        assert_eq!(cyc_roots.peel(v_2cyc_ab[0]), v_2cyc_ab[0]);
        assert_eq!(cyc_roots.peel(v_2cyc_ab[1]), v_2cyc_ab[0]);
        assert_eq!(cyc_roots.peel(v_2cyc_ba[0]), v_2cyc_ba[0]);
        assert_eq!(cyc_roots.peel(v_2cyc_ba[1]), v_2cyc_ba[0]);
        for v3 in &three_cycles {
            for &node in v3 {
                assert_eq!(cyc_roots.peel(node), v3[0]);
            }
        }
        for &node in &[vx, va, vb] {
            assert_eq!(
                cyc_roots.peel(node),
                va,
                "tail+cycle X -> A -> B -> A must pick cycle min A ({va:?}), never tail X ({vx:?})"
            );
        }
        for &node in &[vx2, vy2, va2, vb2] {
            assert_eq!(
                cyc_roots.peel(node),
                va2,
                "2-hop tail+cycle X -> Y -> A -> B -> A must pick cycle min A ({va2:?}), never tail"
            );
        }

        // Bit-for-bit parity against `peel_value` and `ValueRoots` across every node:
        for &v in &cyc_vals {
            let want = peel_value(&module, v, CarrierPolicy::MOVS);
            assert_eq!(cyc_roots.peel(v), want, "peel mismatch for {v:?}");
            assert_eq!(
                cyc_roots.peel_in(&module, v),
                want,
                "peel_in mismatch for {v:?}"
            );
            assert_eq!(
                whole_roots.peel(v),
                want,
                "ValueRoots::peel mismatch for {v:?}"
            );
        }
    }
}
