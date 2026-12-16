//! Cycle-safe (`O(1)` stack and `O(1)` space via Floyd's tortoise-and-hare)
//! SSA definition-chain and canonical constant property-key query helpers over
//! [`Module`].
//!
//! [`CarrierPolicy`] unifies SSA value-carrier peeling across dynamic
//! ECMAScript and [`crate::Dialect::StaticArkTS`] instructions without heap
//! allocation or arbitrary hop limits:
//!
//! - [`CarrierPolicy::MOVS`] (`empty`) peels [`Op::Mov`] copies only;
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

use crate::consts::ConstView;
use crate::function::ValueDef;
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

#[inline]
fn step_carrier(module: &Module, val: ValueId, policy: CarrierPolicy) -> Option<ValueId> {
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
/// - [`ConstView::Null`] and [`ConstView::LitNull`] probe `"null"`;
///   [`ConstView::Undefined`] probes `"undefined"`; [`ConstView::Bool`] probes
///   `"true"` / `"false"`.
/// - Signed [`ConstView::Int8`] (`as i8`), signed [`ConstView::Int32`] (`as i32`),
///   [`ConstView::Int64`], and [`ConstView::UInt64`] probe their base-10 decimal
///   strings, returning [`ConstPropKey::UninternedScalar`] when absent.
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
/// - All non-scalar/tag/composite [`ConstView`] variants and out-of-bounds
///   [`ConstId`]s return [`ConstPropKey::Opaque`].
#[must_use]
pub fn resolve_const_prop_key(module: &Module, cid: ConstId) -> ConstPropKey {
    match module.consts.get(cid) {
        Some(ConstView::String(s)) => ConstPropKey::Sym(s),
        Some(ConstView::Null | ConstView::LitNull(_)) => lookup_scalar_key(module, "null"),
        Some(ConstView::Undefined) => lookup_scalar_key(module, "undefined"),
        Some(ConstView::Bool(b)) => lookup_scalar_key(module, if b { "true" } else { "false" }),
        Some(ConstView::Int8(v)) => lookup_scalar_key(module, &(v as i8).to_string()),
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
            | ConstView::Accessor(_)
            | ConstView::MethodAffiliate(_)
            | ConstView::BuiltinTypeIndex(_)
            | ConstView::EtsImplements(_)
            | ConstView::ArrayLiteral(_)
            | ConstView::TypedArrayLiteral { .. }
            | ConstView::ObjectLiteral(_)
            | ConstView::LiteralBufferRef(_)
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
        let c_lit_null_u = m_uninterned.consts.intern(Const::LitNull(0));
        let c_undef_u = m_uninterned.consts.intern(Const::Undefined);
        let c_true_u = m_uninterned.consts.intern(Const::Bool(true));
        let c_false_u = m_uninterned.consts.intern(Const::Bool(false));
        let c_i8_neg_u = m_uninterned.consts.intern(Const::Int8(0xFF));
        let c_i32_neg_u = m_uninterned.consts.intern(Const::Int32(u32::MAX));
        let c_nan_u = m_uninterned.consts.intern(Const::number(f64::NAN));
        let s_hex_big_u = m_uninterned.sym.intern("0x10");
        let c_hex_big_u = m_uninterned.consts.intern(Const::BigInt(s_hex_big_u));

        for cid in [
            c_null_u,
            c_lit_null_u,
            c_undef_u,
            c_true_u,
            c_false_u,
            c_i8_neg_u,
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
        let sym_ets_impl = m.sym.intern("Lpkg/IFoo;");

        let c_str = m.consts.intern(Const::String(sym_hello));
        let c_null = m.consts.intern(Const::Null);
        let c_lit_null_0 = m.consts.intern(Const::LitNull(0));
        let c_lit_null_1 = m.consts.intern(Const::LitNull(1));
        let c_undef = m.consts.intern(Const::Undefined);
        let c_true = m.consts.intern(Const::Bool(true));
        let c_false = m.consts.intern(Const::Bool(false));
        let c_i8_neg = m.consts.intern(Const::Int8(0xFF));
        let c_i8_pos = m.consts.intern(Const::Int8(127));
        let c_i32_neg = m.consts.intern(Const::Int32(u32::MAX));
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
        let c_acc = m.consts.intern(Const::Accessor(0));
        let c_aff = m.consts.intern(Const::MethodAffiliate(1));
        let c_bti = m.consts.intern(Const::BuiltinTypeIndex(2));
        let c_ets = m.consts.intern(Const::EtsImplements(sym_ets_impl));
        let c_arr = m.consts.push_array([c_str]);
        let c_tarr = m.consts.push(Const::TypedArrayLiteral {
            tag: TypedArrayTag::I32,
            items: vec![c_i8_pos],
        });
        let c_obj = m.consts.push_object([ObjectEntry::new(c_str, c_null)]);
        let c_lref = m.consts.intern(Const::LiteralBufferRef(c_arr));
        let c_mref = m.consts.intern(Const::method_ref(FuncId::new(0)));

        let check_all = |module: &Module| {
            let expected_syms = [
                (c_str, sym_hello),
                (c_null, sym_null),
                (c_lit_null_0, sym_null),
                (c_lit_null_1, sym_null),
                (c_undef, sym_undef),
                (c_true, sym_true),
                (c_false, sym_false),
                (c_i8_neg, sym_neg1),
                (c_i8_pos, sym_127),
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
                c_bti,
                c_ets,
                c_arr,
                c_tarr,
                c_obj,
                c_lref,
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
}
