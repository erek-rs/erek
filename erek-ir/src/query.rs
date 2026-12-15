//! Cycle-safe (`O(1)` stack and `O(1)` space via Floyd's tortoise-and-hare)
//! SSA definition-chain query helpers over [`Module`].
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
}
