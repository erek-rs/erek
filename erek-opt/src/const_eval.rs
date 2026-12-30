//! Shared dynamic ECMA-262 and fixed-width static ArkTS 1.2
//! ([`erek_ir::Dialect::StaticArkTS`]) constant-evaluation kernel,
//! conditional-branch / [`erek_ir::Op::Switch`] folding helpers, and
//! non-recursive SSA utility routines (`N20`, `N23`, `N27`, `N37`–`N42`,
//! `ADR-19`, `#60`, `#93`, `#100`, `#107`, `#137`).
//!
//! Both [`crate::peephole::Peephole`] and [`crate::sccp::Sccp`] evaluate
//! constants exclusively through this module in canonical left-to-right
//! `lhs OP rhs` operand order (`#107`), guaranteeing identical semantics across
//! local and sparse global constant folding:
//!
//! - **Dynamic ECMAScript folding** (gated by `!`[`has_static_ty`], `R3-A11`):
//!   - [`eval_binary_op`] & [`ecma_pow`]: IEEE-754 `f64` arithmetic preserving
//!     `-0.0` bit patterns (`N37`), canonicalizing computed `NaN` values to
//!     [`CANONICAL_NAN_BITS`] (`0x7ff8_0000_0000_0000`, `#60`), evaluating
//!     `**` ([`erek_ir::BinOp::Exp`]) via pure-Rust FDLIBM `libm::pow`
//!     (`ADR-19`), and wrapping 32-bit bitwise/shift operands modulo $2^{32}$
//!     via [`to_int32`] / [`to_uint32`] (`N42`, masking `& 0x1f` after wrap).
//!   - [`eval_strict_eq`] & [`eval_compare_op`]: IEEE-754 `===` / `!==`
//!     (`+0.0 === -0.0` is `true`, `NaN === NaN` is `false`, `N40`), UTF-16
//!     string equality, normalized decimal `BigInt` `===`, and loose `==` /
//!     `!=` nullish non-coercion (`N38(iii)` / `N41`), driving both
//!     [`erek_ir::Op::Compare`] and constant-discriminant
//!     [`erek_ir::Op::Switch`] case evaluation in declaration order.
//!   - [`eval_unary_op`], [`const_to_boolean`], & [`eval_truthiness`]: distinct
//!     32-bit [`erek_ir::UnOp::BitNot`], boolean [`erek_ir::UnOp::LogicalNot`],
//!     and raw VM [`erek_ir::UnOp::JumpEqz`] / [`erek_ir::UnOp::JumpNez`]
//!     predicates ([`eval_jump_eqz`], [`eval_jump_nez`], `N39`, `R3-X1`), plus
//!     scalar and allocation truthiness ([`value_known_truthy_alloc`]).
//! - **Fixed-width [`erek_ir::Dialect::StaticArkTS`] folding (`#137`)**:
//!   - [`eval_static_unary_op`] & [`eval_static_binary_op`]: two's-complement
//!     wrapping arithmetic, width-masked shifts (`& 0x1f` for 32-bit, `& 0x3f`
//!     for 64-bit), `MIN / -1 -> MIN` and `MIN % -1 -> 0` wrapping, zero-divisor
//!     integer `Div`/`UDiv`/`Rem`/`URem` refusal (preserving `ArithmeticError`
//!     throws), 3-way `Cmp`/`UCmp`/`FCmpl`/`FCmpg` (`Const::Int32`), and
//!     canonical `f32`/`f64` `NaN` ([`CANONICAL_NAN_F32_BITS`] `0x7fc0_0000` /
//!     [`CANONICAL_NAN_BITS`] `0x7ff8_0000_0000_0000`) with `-0.0` fidelity.
//!   - [`eval_static_compare_op`], [`eval_static_cast_op`], &
//!     [`eval_ets_is_null_value`]: signed/unsigned integer, IEEE-754 float, and
//!     reference `null` / non-null comparisons; all 35 `static_core` primitive
//!     casts with sticky-bit `RNE` integer-to-float rounding and saturating
//!     float-to-integer clamping; [`erek_ir::Op::EtsNullValue`] vs
//!     [`erek_ir::Const::Null`] discrimination; and non-JS `!= 0` static
//!     integer [`erek_ir::Op::CondBranch`] truthiness.

use std::cmp::Ordering;

use erek_ir::collections::{DetHashMap, DetHashSet};
use erek_ir::{
    BinOp, BlockId, CmpOp, Const, ConstId, ConstView, Edge, EdgeKind, FuncId, InstId, LocalScope,
    Module, Op, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticScalarTy, StaticTy, StaticUnOp,
    SwitchCase, SwitchData, Sym, SymbolTable, Ty, UnOp, ValueDef, ValueId, normal_succs,
};

use crate::{clear_det_set_for_len, clear_or_reset_set, clear_or_reset_vec};

/// Canonical quiet `f64` `NaN` bit pattern (`+qNaN`, `#60`).
pub const CANONICAL_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

/// Canonical quiet `f32` `NaN` bit pattern (`+qNaN`, `#137`).
pub const CANONICAL_NAN_F32_BITS: u32 = 0x7fc0_0000;

/// ECMA-262 `ToInt32`, shared by all constant-fold consumers (`N42`).
///
/// Rust's `n as i32` saturates out-of-range floats to `±2^31`; ECMAScript
/// bitwise and shift operators wrap modulo `2^32` and map `NaN` / `±Infinity`
/// to `+0`, matching vendored `base::NumberHelper::DoubleToInt(d, INT32_BITS)`.
#[must_use]
pub fn to_int32(n: f64) -> i32 {
    if !n.is_finite() || n == 0.0 {
        return 0;
    }
    let wrapped = n.trunc() % 4_294_967_296.0;
    let positive = if wrapped < 0.0 {
        wrapped + 4_294_967_296.0
    } else {
        wrapped
    };
    (positive as u32) as i32
}

/// ECMA-262 `ToUint32` — modular `2^32` wrap reinterpreted unsigned (`N42`).
/// Shift count masking (`& 0x1f`) applies *after* this conversion so negative
/// shift counts wrap before masking (e.g. `-1 -> 31`).
#[must_use]
#[inline]
pub fn to_uint32(n: f64) -> u32 {
    to_int32(n) as u32
}

/// Normalize an `f64` produced by constant folding so any `NaN` maps to
/// [`CANONICAL_NAN_BITS`] while `-0.0` (`0x8000_0000_0000_0000`) and all finite
/// or infinite bit patterns survive verbatim (`#60`, `N37`).
#[must_use]
#[inline]
pub fn canonicalize_f64_bits(v: f64) -> u64 {
    if v.is_nan() {
        CANONICAL_NAN_BITS
    } else {
        v.to_bits()
    }
}

/// Construct a [`Const::Number`] with canonicalized `NaN` bits (`#60`).
#[must_use]
#[inline]
pub fn canonical_number_const(v: f64) -> Const {
    Const::Number(canonicalize_f64_bits(v))
}

/// Normalize an `f32` produced by static constant folding so any `NaN` maps to
/// [`CANONICAL_NAN_F32_BITS`] while `-0.0f32` (`0x8000_0000`) and all finite or
/// infinite bit patterns survive verbatim (`#137`).
#[must_use]
#[inline]
pub fn canonicalize_f32_bits(v: f32) -> u32 {
    if v.is_nan() {
        CANONICAL_NAN_F32_BITS
    } else {
        v.to_bits()
    }
}

/// Construct a [`Const::Float32`] with canonicalized `NaN` bits (`#137`).
#[must_use]
#[inline]
pub fn canonical_f32_const(v: f32) -> Const {
    Const::Float32(canonicalize_f32_bits(v))
}

/// Whether `x` is a finite odd integer in IEEE-754 `f64`. Any finite integer
/// with `|x| >= 2^53` (`9007199254740992.0`) has ULP `>= 2` and is even.
#[inline]
fn is_odd_integral(x: f64) -> bool {
    if !x.is_finite() || x.trunc() != x {
        return false;
    }
    let abs = x.abs();
    if abs >= 9_007_199_254_740_992.0 {
        return false;
    }
    (abs as u64) & 1 == 1
}

/// ECMA-262 §6.1.6.1.3 `Number::exponentiate(base, exponent)` (`ADR-19`,
/// `R3-H6`), delegating general finite cases to pure-Rust `libm::pow` with
/// canonicalized `NaN` bits (`#60`).
#[must_use]
pub fn ecma_pow(base: f64, exponent: f64) -> f64 {
    let nan = f64::from_bits(CANONICAL_NAN_BITS);
    if exponent.is_nan() {
        return nan;
    }
    if exponent == 0.0 {
        return 1.0;
    }
    if base.is_nan() {
        return nan;
    }
    if exponent == f64::INFINITY {
        let abs_b = base.abs();
        return if abs_b > 1.0 {
            f64::INFINITY
        } else if abs_b == 1.0 {
            nan
        } else {
            0.0
        };
    }
    if exponent == f64::NEG_INFINITY {
        let abs_b = base.abs();
        return if abs_b > 1.0 {
            0.0
        } else if abs_b == 1.0 {
            nan
        } else {
            f64::INFINITY
        };
    }
    if base == f64::INFINITY {
        return if exponent > 0.0 { f64::INFINITY } else { 0.0 };
    }
    if base == f64::NEG_INFINITY {
        let odd = is_odd_integral(exponent);
        return if exponent > 0.0 {
            if odd {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        } else if odd {
            -0.0
        } else {
            0.0
        };
    }
    if base == 0.0 {
        if !base.is_sign_negative() {
            return if exponent > 0.0 { 0.0 } else { f64::INFINITY };
        }
        let odd = is_odd_integral(exponent);
        return if exponent > 0.0 {
            if odd { -0.0 } else { 0.0 }
        } else if odd {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if base < 0.0 && exponent.is_finite() && exponent.trunc() != exponent {
        return nan;
    }
    let r = libm::pow(base, exponent);
    f64::from_bits(canonicalize_f64_bits(r))
}

/// Whether `inst_id`'s result or any of its operands carries a static ArkTS
/// [`Ty::Static`] annotation (`R3-A11` / `#36` — dynamic JS `f64` / `ToInt32`
/// folds must not rewrite static integer/float ops).
#[must_use]
pub fn has_static_ty(module: &Module, inst_id: InstId) -> bool {
    let Some(inst) = module.inst(inst_id) else {
        return false;
    };
    if let Some(res) = inst.result
        && matches!(module.value(res).map(|v| &v.ty), Some(Ty::Static(_)))
    {
        return true;
    }
    let mut static_operand = false;
    inst.op.for_each_operand(|v| {
        if !static_operand && matches!(module.value(v).map(|val| &val.ty), Some(Ty::Static(_))) {
            static_operand = true;
        }
    });
    static_operand
}

/// Whether `c` is a scalar [`ConstView`] legal inside [`Op::LoadConst`] per
/// [`erek_ir::verify_module`] (delegates to [`ConstView::is_loadable_scalar`]).
#[must_use]
#[inline]
pub const fn is_loadable_scalar_const(c: ConstView<'_>) -> bool {
    c.is_loadable_scalar()
}

/// Whether `c` enters `Sccp`'s scalar constant lattice (`ConstView::Hole` and
/// literal/metadata tags stay `Bottom` so TDZ holes and heap shapes are never
/// replaced by scalar loads).
#[must_use]
#[inline]
pub const fn is_sccp_lattice_const(c: ConstView<'_>) -> bool {
    matches!(
        c,
        ConstView::Undefined
            | ConstView::Null
            | ConstView::Bool(_)
            | ConstView::Int32(_)
            | ConstView::Float32(_)
            | ConstView::Number(_)
            | ConstView::Int64(_)
            | ConstView::UInt64(_)
            | ConstView::String(_)
            | ConstView::BigInt(_)
    )
}

/// Borrow a constant directly carried by `val` (`ValueDef::Const` or
/// `Op::LoadConst`) as a zero-allocation [`ConstView`].
#[must_use]
#[inline]
pub fn const_ref_of_value(module: &Module, val: ValueId) -> Option<ConstView<'_>> {
    let cid: ConstId = match module.value(val)?.def {
        ValueDef::Const(c) => c,
        ValueDef::Inst(inst) => match &module.inst(inst)?.op {
            Op::LoadConst(c) => *c,
            _ => return None,
        },
        _ => return None,
    };
    module.consts.get(cid)
}

/// Resolve a constant directly carried by `val` (`ValueDef::Const` or
/// `Op::LoadConst`).
#[must_use]
pub fn const_of_value(module: &Module, val: ValueId) -> Option<Const> {
    const_ref_of_value(module, val).map(ConstView::to_owned_const)
}

/// ECMA-262 `ToNumber` over primitive scalar constants (`Number`, `Float32`,
/// `Int32`, `Bool`, `Null -> +0.0`, `Undefined -> NaN`).
///
/// Strings, BigInts, 64-bit static integers, TDZ holes, and literal buffers
/// return `None`.
#[must_use]
pub fn const_to_number(c: ConstView<'_>) -> Option<f64> {
    match c {
        ConstView::Number(bits) => Some(f64::from_bits(bits)),
        ConstView::Float32(bits) => Some(f64::from(f32::from_bits(bits))),
        ConstView::Int32(v) => Some(f64::from(v as i32)),
        ConstView::Bool(true) => Some(1.0),
        ConstView::Bool(false) | ConstView::Null => Some(0.0),
        ConstView::Undefined => Some(f64::from_bits(CANONICAL_NAN_BITS)),
        _ => None,
    }
}

/// Parse a `Const::BigInt` text representation and return its ECMA-262
/// `ToBoolean` truthiness (`0n` is `false`, any non-zero BigInt is `true`).
#[must_use]
pub fn bigint_str_is_truthy(s: &str) -> Option<bool> {
    let trimmed = s.trim();
    let body = trimmed
        .strip_prefix('-')
        .or_else(|| trimmed.strip_prefix('+'))
        .unwrap_or(trimmed);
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
    if digits.is_empty() || !digits.chars().all(|ch| ch.is_digit(radix)) {
        return None;
    }
    Some(digits.bytes().any(|b| b != b'0'))
}

/// Normalize a decimal `BigInt` text to canonical `"-digits"` / `"digits"` form
/// (`"-0"` / `"+0"` / `"00"` -> `"0"`) for exact BigInt `===` comparison.
fn normalize_decimal_bigint(s: &str) -> Option<(bool, &str)> {
    let trimmed = s.trim();
    let (neg, body) = if let Some(rest) = trimmed.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        (false, rest)
    } else {
        (false, trimmed)
    };
    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let stripped = body.trim_start_matches('0');
    if stripped.is_empty() {
        Some((false, "0"))
    } else {
        Some((neg, stripped))
    }
}

/// ECMA-262 §7.1.2 `ToBoolean` over [`ConstView`] entries:
/// - `Bool(b)` -> `b`
/// - `Null` / `Undefined` -> `false`
/// - `Int32` / `Int64` / `UInt64` -> `!= 0`
/// - `Float32` / `Number` -> `!= ±0.0 && !is_nan()`
/// - `String` -> `!is_empty()` (`""` is `false`, non-empty is `true`)
/// - `BigInt` -> `!= 0n` (`"0"` is `false`, non-zero is `true`)
/// - Object / array / typed-array / method-closure shapes -> `true`
/// - `Hole` and internal metadata tags -> `None`
#[must_use]
pub fn const_to_boolean(sym_table: &SymbolTable, c: ConstView<'_>) -> Option<bool> {
    match c {
        ConstView::Bool(b) => Some(b),
        ConstView::Null | ConstView::Undefined => Some(false),
        ConstView::Int32(v) => Some(v != 0),
        ConstView::Int64(v) => Some(v != 0),
        ConstView::UInt64(v) => Some(v != 0),
        ConstView::Float32(bits) => {
            let n = f32::from_bits(bits);
            Some(n != 0.0 && !n.is_nan())
        }
        ConstView::Number(bits) => {
            let n = f64::from_bits(bits);
            Some(n != 0.0 && !n.is_nan())
        }
        ConstView::String(sym) => sym_table.resolve(sym).map(|s| !s.is_empty()),
        ConstView::BigInt(sym) => sym_table.as_str(sym).and_then(bigint_str_is_truthy),
        ConstView::ArrayLiteral(_)
        | ConstView::TypedArrayLiteral { .. }
        | ConstView::ObjectLiteral(_)
        | ConstView::MethodRef { .. } => Some(true),
        ConstView::Hole | ConstView::AccessorPlaceholder | ConstView::MethodAffiliate(_) => None,
    }
}

/// Whether `val` (tracing bounded `Op::Mov` chains iteratively) is defined by
/// an instruction that unconditionally produces a non-null ECMAScript object,
/// array, closure, or `RegExp` (`ToBoolean == true`).
#[must_use]
pub fn value_known_truthy_alloc(module: &Module, val: ValueId) -> bool {
    let mut cur = val;
    let bound = module.values.len().min(32);
    for _ in 0..=bound {
        let Some(v) = module.value(cur) else {
            return false;
        };
        match v.def {
            ValueDef::Const(cid) => {
                return matches!(
                    module.consts.get(cid),
                    Some(
                        ConstView::ArrayLiteral(_)
                            | ConstView::TypedArrayLiteral { .. }
                            | ConstView::ObjectLiteral(_)
                            | ConstView::MethodRef { .. }
                    )
                );
            }
            ValueDef::Inst(iid) => {
                let Some(inst) = module.inst(iid) else {
                    return false;
                };
                match &inst.op {
                    Op::Mov { src } => {
                        if *src == cur {
                            return false;
                        }
                        cur = *src;
                    }
                    Op::AllocObject { .. }
                    | Op::AllocArray { .. }
                    | Op::AllocClosure { .. }
                    | Op::AllocRegExp { .. }
                    | Op::CreateIterResultObj { .. } => return true,
                    _ => return false,
                }
            }
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return false,
        }
    }
    false
}

/// Unified truthiness query for [`Op::CondBranch`] and dynamic boolean unary ops:
/// - For [`Ty::Static`] integer/boolean values (`U1`, `I8`, `U8`, `I16`, `U16`,
///   `I32`, `U32`, `I64`, `U64`), evaluates `!= 0` strictly on integer/boolean
///   constants without applying dynamic JS float/string/object `ToBoolean`
///   coercions (`#137`). Non-integer [`Ty::Static`] values (`F32`, `F64`,
///   `Reference`, `Void`) return `None`.
/// - For dynamic values, combines ECMA-262 `ToBoolean` over scalar/shape
///   constants with allocation-site truthiness (`AllocObject` / `AllocArray` /
///   `AllocClosure` / `AllocRegExp`).
#[must_use]
pub fn eval_truthiness(
    module: &Module,
    operand: ValueId,
    known_const: Option<ConstView<'_>>,
) -> Option<bool> {
    if let Some(Ty::Static(st)) = module.value(operand).map(|v| &v.ty) {
        return match st {
            StaticTy::U1
            | StaticTy::I8
            | StaticTy::U8
            | StaticTy::I16
            | StaticTy::U16
            | StaticTy::I32
            | StaticTy::U32
            | StaticTy::I64
            | StaticTy::U64 => match known_const? {
                ConstView::Bool(b) => Some(b),
                ConstView::Int32(v) => Some(v != 0),
                ConstView::Int64(v) => Some(v != 0),
                ConstView::UInt64(v) => Some(v != 0),
                _ => None,
            },
            StaticTy::F32 | StaticTy::F64 | StaticTy::Reference(_) | StaticTy::Void => None,
        };
    }
    if let Some(c) = known_const
        && let Some(b) = const_to_boolean(&module.sym, c)
    {
        return Some(b);
    }
    if value_known_truthy_alloc(module, operand) {
        return Some(true);
    }
    None
}

/// Evaluate an [`Op::BinaryOp`] over constant inputs (`lhs OP rhs`, `#107`),
/// honoring `-0.0` bit preservation (`N37`), canonical `NaN` bits (`#60`),
/// `ecma_pow` (`**`, `ADR-19`), and `ToInt32`/`ToUint32` modular wrapping (`N42`).
#[must_use]
pub fn eval_binary_op(op: BinOp, lhs: ConstView<'_>, rhs: ConstView<'_>) -> Option<Const> {
    let a = const_to_number(lhs)?;
    let b = const_to_number(rhs)?;
    let res = match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => a / b,
        BinOp::Mod => a % b,
        BinOp::Exp => ecma_pow(a, b),
        BinOp::Shl => f64::from(to_int32(a) << (to_uint32(b) & 0x1f)),
        BinOp::Shr => f64::from((to_int32(a) as u32) >> (to_uint32(b) & 0x1f)),
        BinOp::Ashr => f64::from(to_int32(a) >> (to_uint32(b) & 0x1f)),
        BinOp::BitAnd => f64::from(to_int32(a) & to_int32(b)),
        BinOp::BitOr => f64::from(to_int32(a) | to_int32(b)),
        BinOp::BitXor => f64::from(to_int32(a) ^ to_int32(b)),
    };
    Some(canonical_number_const(res))
}

#[derive(Clone, Copy)]
enum JsPrimVal {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    String(Sym),
    BigInt(Sym),
}

fn classify_js_prim(sym_table: &SymbolTable, c: ConstView<'_>) -> Option<JsPrimVal> {
    match c {
        ConstView::Undefined => Some(JsPrimVal::Undefined),
        ConstView::Null => Some(JsPrimVal::Null),
        ConstView::Bool(b) => Some(JsPrimVal::Bool(b)),
        ConstView::Number(bits) => Some(JsPrimVal::Number(f64::from_bits(bits))),
        ConstView::Float32(bits) => Some(JsPrimVal::Number(f64::from(f32::from_bits(bits)))),
        ConstView::Int32(v) => Some(JsPrimVal::Number(f64::from(v as i32))),
        ConstView::String(s) if sym_table.resolve(s).is_some() => Some(JsPrimVal::String(s)),
        ConstView::BigInt(s) if sym_table.as_str(s).is_some() => Some(JsPrimVal::BigInt(s)),
        _ => None,
    }
}

fn strings_equal(sym_table: &SymbolTable, a: Sym, b: Sym) -> Option<bool> {
    if a == b {
        return sym_table.resolve(a).map(|_| true);
    }
    Some(sym_table.utf16_units(a)? == sym_table.utf16_units(b)?)
}

/// ECMA-262 §7.2.16 `IsStrictlyEqual(lhs, rhs)` (`N40`, `#107`).
#[must_use]
pub fn eval_strict_eq(
    sym_table: &SymbolTable,
    lhs: ConstView<'_>,
    rhs: ConstView<'_>,
) -> Option<bool> {
    let va = classify_js_prim(sym_table, lhs)?;
    let vb = classify_js_prim(sym_table, rhs)?;
    match (va, vb) {
        (JsPrimVal::Undefined, JsPrimVal::Undefined) | (JsPrimVal::Null, JsPrimVal::Null) => {
            Some(true)
        }
        (JsPrimVal::Bool(x), JsPrimVal::Bool(y)) => Some(x == y),
        // N40: IEEE-754 `==` (`+0.0 === -0.0` is `true`, `NaN === NaN` is `false`).
        (JsPrimVal::Number(x), JsPrimVal::Number(y)) => Some(x == y),
        (JsPrimVal::String(sx), JsPrimVal::String(sy)) => strings_equal(sym_table, sx, sy),
        (JsPrimVal::BigInt(bx), JsPrimVal::BigInt(by)) => {
            if bx == by {
                return Some(true);
            }
            let sa = sym_table.as_str(bx)?;
            let sb = sym_table.as_str(by)?;
            Some(normalize_decimal_bigint(sa)? == normalize_decimal_bigint(sb)?)
        }
        // Distinct JS primitive types are never strictly equal.
        _ => Some(false),
    }
}

/// Evaluate an [`Op::Compare`] over constant inputs (`lhs CMP rhs`, `#107`),
/// honoring IEEE-754 `===`/`!==` (`N40`) and the nullish loose-equality
/// non-coercion rule (`N38(iii)` / `N41`).
#[must_use]
pub fn eval_compare_op(
    sym_table: &SymbolTable,
    op: CmpOp,
    lhs: ConstView<'_>,
    rhs: ConstView<'_>,
) -> Option<Const> {
    match op {
        CmpOp::StrictEq => eval_strict_eq(sym_table, lhs, rhs).map(Const::Bool),
        CmpOp::StrictNotEq => eval_strict_eq(sym_table, lhs, rhs).map(|eq| Const::Bool(!eq)),
        CmpOp::Eq | CmpOp::NotEq => {
            // N38(iii) / N41: never ToNumber-coerce nullish operands in loose `==` / `!=`.
            if matches!(lhs, ConstView::Null | ConstView::Undefined)
                || matches!(rhs, ConstView::Null | ConstView::Undefined)
            {
                return None;
            }
            if let (ConstView::String(sa), ConstView::String(sb)) = (lhs, rhs) {
                let eq = strings_equal(sym_table, sa, sb)?;
                return Some(Const::Bool(if op == CmpOp::Eq { eq } else { !eq }));
            }
            let a = const_to_number(lhs)?;
            let b = const_to_number(rhs)?;
            Some(Const::Bool(if op == CmpOp::Eq { a == b } else { a != b }))
        }
        CmpOp::Less => Some(Const::Bool(const_to_number(lhs)? < const_to_number(rhs)?)),
        CmpOp::LessEq => Some(Const::Bool(const_to_number(lhs)? <= const_to_number(rhs)?)),
        CmpOp::Greater => Some(Const::Bool(const_to_number(lhs)? > const_to_number(rhs)?)),
        CmpOp::GreaterEq => Some(Const::Bool(const_to_number(lhs)? >= const_to_number(rhs)?)),
        CmpOp::In | CmpOp::InstanceOf => None,
    }
}

/// ArkCompiler raw `jeqz` predicate (`#61` `R3-X1`): `true` iff `false` or
/// numeric `±0` (`NaN`, nullish, strings, bigints, and objects are `false`).
#[must_use]
pub fn eval_jump_eqz(c: ConstView<'_>) -> Option<bool> {
    match c {
        ConstView::Bool(b) => Some(!b),
        ConstView::Int32(v) => Some(v == 0),
        ConstView::Float32(bits) => Some(f32::from_bits(bits) == 0.0),
        ConstView::Number(bits) => Some(f64::from_bits(bits) == 0.0),
        ConstView::Null
        | ConstView::Undefined
        | ConstView::String(_)
        | ConstView::BigInt(_)
        | ConstView::ArrayLiteral(_)
        | ConstView::TypedArrayLiteral { .. }
        | ConstView::ObjectLiteral(_)
        | ConstView::MethodRef { .. } => Some(false),
        _ => None,
    }
}

/// ArkCompiler raw `jnez` predicate (`#61` `R3-X1`): `true` iff `true` or
/// numeric `!= 0` (**`true` for `NaN`**; nullish, strings, bigints, and objects
/// are `false`).
#[must_use]
pub fn eval_jump_nez(c: ConstView<'_>) -> Option<bool> {
    match c {
        ConstView::Bool(b) => Some(b),
        ConstView::Int32(v) => Some(v != 0),
        ConstView::Float32(bits) => Some(f32::from_bits(bits) != 0.0),
        ConstView::Number(bits) => Some(f64::from_bits(bits) != 0.0),
        ConstView::Null
        | ConstView::Undefined
        | ConstView::String(_)
        | ConstView::BigInt(_)
        | ConstView::ArrayLiteral(_)
        | ConstView::TypedArrayLiteral { .. }
        | ConstView::ObjectLiteral(_)
        | ConstView::MethodRef { .. } => Some(false),
        _ => None,
    }
}

/// Evaluate an [`Op::UnaryOp`] over a constant or known-truthy allocation
/// input (`N37`, `N39`, `N42`, `#60`, `#61`).
#[must_use]
pub fn eval_unary_op(
    module: &Module,
    op: UnOp,
    operand: ValueId,
    known_const: Option<ConstView<'_>>,
) -> Option<Const> {
    match op {
        UnOp::Minus => {
            let n = const_to_number(known_const?)?;
            Some(canonical_number_const(-n))
        }
        UnOp::BitNot => {
            let n = const_to_number(known_const?)?;
            Some(canonical_number_const(f64::from(!to_int32(n))))
        }
        UnOp::ToNumber | UnOp::ToNumeric => {
            let n = const_to_number(known_const?)?;
            Some(canonical_number_const(n))
        }
        UnOp::LogicalNot => eval_truthiness(module, operand, known_const).map(|b| Const::Bool(!b)),
        UnOp::IsTrue => eval_truthiness(module, operand, known_const).map(Const::Bool),
        UnOp::IsFalse => eval_truthiness(module, operand, known_const).map(|b| Const::Bool(!b)),
        UnOp::JumpEqz => {
            if let Some(c) = known_const {
                eval_jump_eqz(c).map(Const::Bool)
            } else if value_known_truthy_alloc(module, operand) {
                Some(Const::Bool(false))
            } else {
                None
            }
        }
        UnOp::JumpNez => {
            if let Some(c) = known_const {
                eval_jump_nez(c).map(Const::Bool)
            } else if value_known_truthy_alloc(module, operand) {
                Some(Const::Bool(false))
            } else {
                None
            }
        }
        UnOp::ToPropertyKey => match known_const? {
            ConstView::String(sym) if module.sym.resolve(sym).is_some() => Some(Const::String(sym)),
            _ => None,
        },
        UnOp::Void => {
            if known_const.is_some_and(is_sccp_lattice_const)
                || value_known_truthy_alloc(module, operand)
            {
                Some(Const::Undefined)
            } else {
                None
            }
        }
        UnOp::Inc | UnOp::Dec | UnOp::TypeOf => None,
    }
}

// ─── Fixed-Width Static ArkTS 1.2 (`static_core`) Evaluators (`#137`) ────────

#[inline]
const fn const_to_static_u1(c: ConstView<'_>) -> Option<bool> {
    match c {
        ConstView::Bool(b) => Some(b),
        ConstView::Int32(0) => Some(false),
        ConstView::Int32(1) => Some(true),
        _ => None,
    }
}

#[inline]
const fn const_to_static_bits32(c: ConstView<'_>) -> Option<u32> {
    match c {
        ConstView::Int32(bits) => Some(bits),
        ConstView::Bool(b) => Some(b as u32),
        _ => None,
    }
}

#[inline]
const fn const_to_static_bits64(c: ConstView<'_>) -> Option<u64> {
    match c {
        ConstView::Int64(v) => Some(v as u64),
        ConstView::UInt64(v) => Some(v),
        _ => None,
    }
}

#[inline]
const fn const_to_static_shift64_rhs(c: ConstView<'_>) -> Option<u32> {
    match c {
        ConstView::Int64(v) => Some((v as u32) & 0x3f),
        ConstView::UInt64(v) => Some((v as u32) & 0x3f),
        ConstView::Int32(v) => Some((((v as i32) as i64) as u32) & 0x3f),
        ConstView::Bool(b) => Some(b as u32),
        _ => None,
    }
}

#[inline]
const fn const_to_static_f32_bits(c: ConstView<'_>) -> Option<u32> {
    match c {
        ConstView::Float32(bits) => Some(bits),
        _ => None,
    }
}

#[inline]
const fn const_to_static_f64_bits(c: ConstView<'_>) -> Option<u64> {
    match c {
        ConstView::Number(bits) => Some(bits),
        _ => None,
    }
}

/// Extract an integer [`ConstView`] of static scalar width `ty` into a 64-bit
/// two's-complement representation (sign-extended for `I8`/`I16`/`I32`/`I64`,
/// zero-extended for `U1`/`U8`/`U16`/`U32`/`U64`).
#[inline]
const fn const_to_static_int_u64(ty: StaticScalarTy, c: ConstView<'_>) -> Option<u64> {
    match ty {
        StaticScalarTy::U1 => match const_to_static_u1(c) {
            Some(b) => Some(b as u64),
            None => None,
        },
        StaticScalarTy::I8 => match const_to_static_bits32(c) {
            Some(b) => Some((((b as u8) as i8) as i64) as u64),
            None => None,
        },
        StaticScalarTy::U8 => match const_to_static_bits32(c) {
            Some(b) => Some((b as u8) as u64),
            None => None,
        },
        StaticScalarTy::I16 => match const_to_static_bits32(c) {
            Some(b) => Some((((b as u16) as i16) as i64) as u64),
            None => None,
        },
        StaticScalarTy::U16 => match const_to_static_bits32(c) {
            Some(b) => Some((b as u16) as u64),
            None => None,
        },
        StaticScalarTy::I32 => match const_to_static_bits32(c) {
            Some(b) => Some(((b as i32) as i64) as u64),
            None => None,
        },
        StaticScalarTy::U32 => match const_to_static_bits32(c) {
            Some(b) => Some(b as u64),
            None => None,
        },
        StaticScalarTy::I64 | StaticScalarTy::U64 => const_to_static_bits64(c),
        StaticScalarTy::F32 | StaticScalarTy::F64 => None,
    }
}

/// Pack a 64-bit two's-complement integer bit pattern into the canonical
/// [`Const`] variant for `ty` (`Const::Bool` for `U1`, sign/zero-extended
/// `Const::Int32` for `<= 32`-bit integers, `Const::Int64` for `I64`/`U64`).
#[inline]
const fn static_int_u64_to_const(ty: StaticScalarTy, bits: u64) -> Option<Const> {
    match ty {
        StaticScalarTy::U1 => Some(Const::Bool(bits != 0)),
        StaticScalarTy::I8 => Some(Const::Int32((((bits as u8) as i8) as i32) as u32)),
        StaticScalarTy::U8 => Some(Const::Int32((bits as u8) as u32)),
        StaticScalarTy::I16 => Some(Const::Int32((((bits as u16) as i16) as i32) as u32)),
        StaticScalarTy::U16 => Some(Const::Int32((bits as u16) as u32)),
        StaticScalarTy::I32 | StaticScalarTy::U32 => Some(Const::Int32(bits as u32)),
        StaticScalarTy::I64 | StaticScalarTy::U64 => Some(Const::Int64(bits as i64)),
        StaticScalarTy::F32 | StaticScalarTy::F64 => None,
    }
}

#[inline]
const fn ordering_to_i32_const(ord: Ordering) -> Const {
    match ord {
        Ordering::Less => Const::Int32((-1i32) as u32),
        Ordering::Equal => Const::Int32(0),
        Ordering::Greater => Const::Int32(1),
    }
}

/// Bit-exact IEEE-754 round-to-nearest-even (`RNE`) conversion from `(mag, neg)`
/// to `f32` raw bits with sticky-bit tie breaking (zero double-rounding or host
/// FPU rounding-mode drift).
#[inline]
const fn u64_mag_to_f32_bits(mag: u64, neg: bool) -> u32 {
    if mag == 0 {
        return 0;
    }
    let sign = (neg as u32) << 31;
    let msb = 63 - mag.leading_zeros();
    if msb <= 23 {
        let sig = (mag << (23 - msb)) as u32;
        let mant = sig & ((1u32 << 23) - 1);
        let exp = 127 + msb;
        sign | (exp << 23) | mant
    } else {
        let shift = msb - 23;
        let q = mag >> shift;
        let rem = mag & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        let round_up = rem > half || (rem == half && (q & 1) != 0);
        let sig = (q as u32) + (round_up as u32);
        let (exp, mant) = if (sig >> 24) != 0 {
            (127 + msb + 1, 0)
        } else {
            (127 + msb, sig & ((1u32 << 23) - 1))
        };
        sign | (exp << 23) | mant
    }
}

/// Bit-exact IEEE-754 round-to-nearest-even (`RNE`) conversion from `(mag, neg)`
/// to `f64` raw bits with sticky-bit tie breaking (zero host FPU drift).
#[inline]
const fn u64_mag_to_f64_bits(mag: u64, neg: bool) -> u64 {
    if mag == 0 {
        return 0;
    }
    let sign = (neg as u64) << 63;
    let msb = 63 - mag.leading_zeros();
    if msb <= 52 {
        let sig = mag << (52 - msb);
        let mant = sig & ((1u64 << 52) - 1);
        let exp = (1023 + msb) as u64;
        sign | (exp << 52) | mant
    } else {
        let shift = msb - 52;
        let q = mag >> shift;
        let rem = mag & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        let round_up = rem > half || (rem == half && (q & 1) != 0);
        let sig = q + (round_up as u64);
        let (exp, mant) = if (sig >> 53) != 0 {
            ((1023 + msb + 1) as u64, 0)
        } else {
            ((1023 + msb) as u64, sig & ((1u64 << 52) - 1))
        };
        sign | (exp << 52) | mant
    }
}

/// Bit-exact `static_core` saturating `f64` -> `u64` conversion (`NaN -> 0`,
/// `<= 0 -> 0`, `>= 2^64 / +Inf -> u64::MAX`, finite in-range -> truncated
/// toward zero; `static_core/isa/isa.yaml`).
#[inline]
const fn f64_bits_to_u64_saturating(bits: u64) -> u64 {
    let sign = (bits >> 63) != 0;
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if biased_exp == 0x7ff {
        return if frac != 0 || sign { 0 } else { u64::MAX };
    }
    let exp = biased_exp - 1023;
    if exp < 0 || sign {
        return 0;
    }
    if exp >= 64 {
        return u64::MAX;
    }
    let sig = (1u64 << 52) | frac;
    if exp >= 52 {
        sig << (exp - 52)
    } else {
        sig >> (52 - exp)
    }
}

/// Bit-exact `static_core` saturating `f64` -> `i64` conversion (`NaN -> 0`,
/// `-Inf / <= -2^63 -> i64::MIN`, `+Inf / >= 2^63 -> i64::MAX`, finite in-range
/// -> truncated toward zero; `static_core/isa/isa.yaml`).
#[inline]
const fn f64_bits_to_i64_saturating(bits: u64) -> i64 {
    let sign = (bits >> 63) != 0;
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if biased_exp == 0x7ff {
        if frac != 0 {
            return 0;
        }
        return if sign { i64::MIN } else { i64::MAX };
    }
    let exp = biased_exp - 1023;
    if exp < 0 {
        return 0;
    }
    let sig = (1u64 << 52) | frac;
    if !sign {
        if exp >= 63 {
            return i64::MAX;
        }
        let mag = if exp >= 52 {
            sig << (exp - 52)
        } else {
            sig >> (52 - exp)
        };
        mag as i64
    } else {
        if exp >= 63 {
            return i64::MIN;
        }
        let mag = if exp >= 52 {
            sig << (exp - 52)
        } else {
            sig >> (52 - exp)
        };
        -(mag as i64)
    }
}

/// Evaluate an [`Op::StaticUnary`] over a constant input (`#137`).
#[must_use]
pub fn eval_static_unary_op(
    op: StaticUnOp,
    ty: StaticScalarTy,
    src: ConstView<'_>,
) -> Option<Const> {
    match op {
        StaticUnOp::Neg => match ty {
            StaticScalarTy::I8
            | StaticScalarTy::I16
            | StaticScalarTy::I32
            | StaticScalarTy::I64 => {
                let bits = const_to_static_int_u64(ty, src)?;
                static_int_u64_to_const(ty, bits.wrapping_neg())
            }
            _ => None,
        },
        StaticUnOp::BitNot => match ty {
            StaticScalarTy::I8
            | StaticScalarTy::U8
            | StaticScalarTy::I16
            | StaticScalarTy::U16
            | StaticScalarTy::I32
            | StaticScalarTy::U32
            | StaticScalarTy::I64
            | StaticScalarTy::U64 => {
                let bits = const_to_static_int_u64(ty, src)?;
                static_int_u64_to_const(ty, !bits)
            }
            _ => None,
        },
        StaticUnOp::FNeg => match ty {
            StaticScalarTy::F32 => {
                let bits = const_to_static_f32_bits(src)?;
                let out = if (bits & 0x7fff_ffff) > 0x7f80_0000 {
                    CANONICAL_NAN_F32_BITS
                } else {
                    bits ^ 0x8000_0000
                };
                Some(Const::Float32(out))
            }
            StaticScalarTy::F64 => {
                let bits = const_to_static_f64_bits(src)?;
                let out = if (bits & 0x7fff_ffff_ffff_ffff) > 0x7ff0_0000_0000_0000 {
                    CANONICAL_NAN_BITS
                } else {
                    bits ^ 0x8000_0000_0000_0000
                };
                Some(Const::Number(out))
            }
            _ => None,
        },
    }
}

/// Evaluate an [`Op::StaticBinary`] over constant inputs (`lhs OP rhs`, `#137`):
/// - Two's-complement wrapping `Add`/`Sub`/`Mul`, bitwise `BitAnd`/`BitOr`/`BitXor`,
///   and width-masked shifts (`& 0x1f` on 32-bit, `& 0x3f` on 64-bit).
/// - Integer `Div`/`Rem`/`UDiv`/`URem` return `None` when `rhs == 0` so
///   `static_core`'s `ArithmeticError` throw is preserved, while `MIN / -1`
///   wraps to `MIN` and `MIN % -1` evaluates to `0`.
/// - Three-way comparisons (`Cmp`, `UCmp`, `FCmpl`, `FCmpg`) yield `Const::Int32`
///   (`-1`, `0`, `1`).
#[must_use]
pub fn eval_static_binary_op(
    op: StaticBinOp,
    ty: StaticScalarTy,
    lhs: ConstView<'_>,
    rhs: ConstView<'_>,
) -> Option<Const> {
    match ty {
        StaticScalarTy::I32 | StaticScalarTy::U32 => {
            let a = const_to_static_bits32(lhs)?;
            let b = const_to_static_bits32(rhs)?;
            match op {
                StaticBinOp::Add => Some(Const::Int32(a.wrapping_add(b))),
                StaticBinOp::Sub => Some(Const::Int32(a.wrapping_sub(b))),
                StaticBinOp::Mul => Some(Const::Int32(a.wrapping_mul(b))),
                StaticBinOp::Div => {
                    if b == 0 {
                        None
                    } else {
                        Some(Const::Int32((a as i32).wrapping_div(b as i32) as u32))
                    }
                }
                StaticBinOp::UDiv => a.checked_div(b).map(Const::Int32),
                StaticBinOp::Rem => {
                    if b == 0 {
                        None
                    } else {
                        Some(Const::Int32((a as i32).wrapping_rem(b as i32) as u32))
                    }
                }
                StaticBinOp::URem => a.checked_rem(b).map(Const::Int32),
                StaticBinOp::Shl => Some(Const::Int32(a.wrapping_shl(b & 0x1f))),
                StaticBinOp::Shr => Some(Const::Int32(a.wrapping_shr(b & 0x1f))),
                StaticBinOp::Ashr => Some(Const::Int32(((a as i32).wrapping_shr(b & 0x1f)) as u32)),
                StaticBinOp::BitAnd => Some(Const::Int32(a & b)),
                StaticBinOp::BitOr => Some(Const::Int32(a | b)),
                StaticBinOp::BitXor => Some(Const::Int32(a ^ b)),
                StaticBinOp::Cmp => Some(ordering_to_i32_const((a as i32).cmp(&(b as i32)))),
                StaticBinOp::UCmp => Some(ordering_to_i32_const(a.cmp(&b))),
                StaticBinOp::FCmpg | StaticBinOp::FCmpl => None,
            }
        }
        StaticScalarTy::I64 | StaticScalarTy::U64 => {
            let a = const_to_static_bits64(lhs)?;
            if matches!(op, StaticBinOp::Shl | StaticBinOp::Shr | StaticBinOp::Ashr) {
                let shift = const_to_static_shift64_rhs(rhs)?;
                return match op {
                    StaticBinOp::Shl => Some(Const::Int64(a.wrapping_shl(shift) as i64)),
                    StaticBinOp::Shr => Some(Const::Int64(a.wrapping_shr(shift) as i64)),
                    StaticBinOp::Ashr => Some(Const::Int64((a as i64).wrapping_shr(shift))),
                    _ => None,
                };
            }
            let b = const_to_static_bits64(rhs)?;
            match op {
                StaticBinOp::Add => Some(Const::Int64(a.wrapping_add(b) as i64)),
                StaticBinOp::Sub => Some(Const::Int64(a.wrapping_sub(b) as i64)),
                StaticBinOp::Mul => Some(Const::Int64(a.wrapping_mul(b) as i64)),
                StaticBinOp::Div => {
                    if b == 0 {
                        None
                    } else {
                        Some(Const::Int64((a as i64).wrapping_div(b as i64)))
                    }
                }
                StaticBinOp::UDiv => a.checked_div(b).map(|q| Const::Int64(q as i64)),
                StaticBinOp::Rem => {
                    if b == 0 {
                        None
                    } else {
                        Some(Const::Int64((a as i64).wrapping_rem(b as i64)))
                    }
                }
                StaticBinOp::URem => a.checked_rem(b).map(|r| Const::Int64(r as i64)),
                StaticBinOp::BitAnd => Some(Const::Int64((a & b) as i64)),
                StaticBinOp::BitOr => Some(Const::Int64((a | b) as i64)),
                StaticBinOp::BitXor => Some(Const::Int64((a ^ b) as i64)),
                StaticBinOp::Cmp => Some(ordering_to_i32_const((a as i64).cmp(&(b as i64)))),
                StaticBinOp::UCmp => Some(ordering_to_i32_const(a.cmp(&b))),
                StaticBinOp::Shl
                | StaticBinOp::Shr
                | StaticBinOp::Ashr
                | StaticBinOp::FCmpg
                | StaticBinOp::FCmpl => None,
            }
        }
        StaticScalarTy::F32 => {
            let a = f32::from_bits(const_to_static_f32_bits(lhs)?);
            let b = f32::from_bits(const_to_static_f32_bits(rhs)?);
            match op {
                StaticBinOp::Add => Some(canonical_f32_const(a + b)),
                StaticBinOp::Sub => Some(canonical_f32_const(a - b)),
                StaticBinOp::Mul => Some(canonical_f32_const(a * b)),
                StaticBinOp::Div => Some(canonical_f32_const(a / b)),
                StaticBinOp::Rem => Some(canonical_f32_const(libm::fmodf(a, b))),
                StaticBinOp::FCmpl => {
                    let res = if a.is_nan() || b.is_nan() || a < b {
                        -1i32
                    } else if a == b {
                        0
                    } else {
                        1
                    };
                    Some(Const::Int32(res as u32))
                }
                StaticBinOp::FCmpg => {
                    let res = if a.is_nan() || b.is_nan() || a > b {
                        1i32
                    } else if a == b {
                        0
                    } else {
                        -1
                    };
                    Some(Const::Int32(res as u32))
                }
                _ => None,
            }
        }
        StaticScalarTy::F64 => {
            let a = f64::from_bits(const_to_static_f64_bits(lhs)?);
            let b = f64::from_bits(const_to_static_f64_bits(rhs)?);
            match op {
                StaticBinOp::Add => Some(canonical_number_const(a + b)),
                StaticBinOp::Sub => Some(canonical_number_const(a - b)),
                StaticBinOp::Mul => Some(canonical_number_const(a * b)),
                StaticBinOp::Div => Some(canonical_number_const(a / b)),
                StaticBinOp::Rem => Some(canonical_number_const(libm::fmod(a, b))),
                StaticBinOp::FCmpl => {
                    let res = if a.is_nan() || b.is_nan() || a < b {
                        -1i32
                    } else if a == b {
                        0
                    } else {
                        1
                    };
                    Some(Const::Int32(res as u32))
                }
                StaticBinOp::FCmpg => {
                    let res = if a.is_nan() || b.is_nan() || a > b {
                        1i32
                    } else if a == b {
                        0
                    } else {
                        -1
                    };
                    Some(Const::Int32(res as u32))
                }
                _ => None,
            }
        }
        StaticScalarTy::U1
        | StaticScalarTy::I8
        | StaticScalarTy::U8
        | StaticScalarTy::I16
        | StaticScalarTy::U16 => None,
    }
}

/// Whether `val` (via `known_const` or bounded `Op::Mov` chains) is provably
/// static `null` (`ConstView::Null`).
fn value_known_static_null(
    module: &Module,
    val: ValueId,
    known_const: Option<ConstView<'_>>,
) -> bool {
    if matches!(known_const, Some(ConstView::Null)) {
        return true;
    }
    let mut cur = val;
    let bound = module.values.len().min(32);
    for _ in 0..=bound {
        let Some(v) = module.value(cur) else {
            return false;
        };
        match v.def {
            ValueDef::Const(cid) => return matches!(module.consts.get(cid), Some(ConstView::Null)),
            ValueDef::Inst(iid) => {
                let Some(inst) = module.inst(iid) else {
                    return false;
                };
                match &inst.op {
                    Op::Mov { src } => {
                        if *src == cur {
                            return false;
                        }
                        cur = *src;
                    }
                    Op::LoadConst(cid) => {
                        return matches!(module.consts.get(*cid), Some(ConstView::Null));
                    }
                    _ => return false,
                }
            }
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return false,
        }
    }
    false
}

/// Whether `val` (via `known_const` or bounded `Op::Mov` chains) is provably a
/// non-null static reference (`ConstView::String`, `Op::NewObject`, `Op::NewArray`,
/// `Op::LoadType`, `Op::AllocArray`).
fn value_known_static_non_null(
    module: &Module,
    val: ValueId,
    known_const: Option<ConstView<'_>>,
) -> bool {
    if matches!(known_const, Some(ConstView::String(_))) {
        return true;
    }
    let mut cur = val;
    let bound = module.values.len().min(32);
    for _ in 0..=bound {
        let Some(v) = module.value(cur) else {
            return false;
        };
        match v.def {
            ValueDef::Const(cid) => {
                return matches!(module.consts.get(cid), Some(ConstView::String(_)));
            }
            ValueDef::Inst(iid) => {
                let Some(inst) = module.inst(iid) else {
                    return false;
                };
                match &inst.op {
                    Op::Mov { src } => {
                        if *src == cur {
                            return false;
                        }
                        cur = *src;
                    }
                    Op::LoadConst(cid) => {
                        return matches!(module.consts.get(*cid), Some(ConstView::String(_)));
                    }
                    Op::NewObject { .. }
                    | Op::NewArray { .. }
                    | Op::LoadType { .. }
                    | Op::AllocArray { .. } => return true,
                    _ => return false,
                }
            }
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return false,
        }
    }
    false
}

/// Evaluate an [`Op::StaticCompare`] (`lhs CMP rhs` -> [`Const::Bool`] `U1`, `#137`).
#[must_use]
pub fn eval_static_compare_op(
    module: &Module,
    op: StaticCmpOp,
    ty: StaticCmpTy,
    lhs: ValueId,
    lhs_c: Option<ConstView<'_>>,
    rhs: ValueId,
    rhs_c: Option<ConstView<'_>>,
) -> Option<Const> {
    let res = match ty {
        StaticCmpTy::I32 => {
            let a = const_to_static_bits32(lhs_c?)? as i32;
            let b = const_to_static_bits32(rhs_c?)? as i32;
            match op {
                StaticCmpOp::Eq => a == b,
                StaticCmpOp::Ne => a != b,
                StaticCmpOp::Lt => a < b,
                StaticCmpOp::Le => a <= b,
                StaticCmpOp::Gt => a > b,
                StaticCmpOp::Ge => a >= b,
            }
        }
        StaticCmpTy::U32 => {
            let a = const_to_static_bits32(lhs_c?)?;
            let b = const_to_static_bits32(rhs_c?)?;
            match op {
                StaticCmpOp::Eq => a == b,
                StaticCmpOp::Ne => a != b,
                StaticCmpOp::Lt => a < b,
                StaticCmpOp::Le => a <= b,
                StaticCmpOp::Gt => a > b,
                StaticCmpOp::Ge => a >= b,
            }
        }
        StaticCmpTy::I64 => {
            let a = const_to_static_bits64(lhs_c?)? as i64;
            let b = const_to_static_bits64(rhs_c?)? as i64;
            match op {
                StaticCmpOp::Eq => a == b,
                StaticCmpOp::Ne => a != b,
                StaticCmpOp::Lt => a < b,
                StaticCmpOp::Le => a <= b,
                StaticCmpOp::Gt => a > b,
                StaticCmpOp::Ge => a >= b,
            }
        }
        StaticCmpTy::U64 => {
            let a = const_to_static_bits64(lhs_c?)?;
            let b = const_to_static_bits64(rhs_c?)?;
            match op {
                StaticCmpOp::Eq => a == b,
                StaticCmpOp::Ne => a != b,
                StaticCmpOp::Lt => a < b,
                StaticCmpOp::Le => a <= b,
                StaticCmpOp::Gt => a > b,
                StaticCmpOp::Ge => a >= b,
            }
        }
        StaticCmpTy::F32 => {
            let a = f32::from_bits(const_to_static_f32_bits(lhs_c?)?);
            let b = f32::from_bits(const_to_static_f32_bits(rhs_c?)?);
            match op {
                StaticCmpOp::Eq => a == b,
                StaticCmpOp::Ne => a != b,
                StaticCmpOp::Lt => a < b,
                StaticCmpOp::Le => a <= b,
                StaticCmpOp::Gt => a > b,
                StaticCmpOp::Ge => a >= b,
            }
        }
        StaticCmpTy::F64 => {
            let a = f64::from_bits(const_to_static_f64_bits(lhs_c?)?);
            let b = f64::from_bits(const_to_static_f64_bits(rhs_c?)?);
            match op {
                StaticCmpOp::Eq => a == b,
                StaticCmpOp::Ne => a != b,
                StaticCmpOp::Lt => a < b,
                StaticCmpOp::Le => a <= b,
                StaticCmpOp::Gt => a > b,
                StaticCmpOp::Ge => a >= b,
            }
        }
        StaticCmpTy::Ref => {
            if !matches!(op, StaticCmpOp::Eq | StaticCmpOp::Ne) {
                return None;
            }
            let eq = if lhs == rhs && module.value(lhs).is_some() {
                true
            } else {
                let lhs_null = value_known_static_null(module, lhs, lhs_c);
                let rhs_null = value_known_static_null(module, rhs, rhs_c);
                if lhs_null && rhs_null {
                    true
                } else if (lhs_null && value_known_static_non_null(module, rhs, rhs_c))
                    || (rhs_null && value_known_static_non_null(module, lhs, lhs_c))
                {
                    false
                } else {
                    return None;
                }
            };
            if op == StaticCmpOp::Eq { eq } else { !eq }
        }
    };
    Some(Const::Bool(res))
}

/// Evaluate an [`Op::StaticCast`] (`from -> to`) over a constant input (`#137`),
/// supporting all 35 `static_core` primitive conversions plus identity and
/// narrow-integer conversions with bit-exact sticky-bit `RNE` int-to-float
/// rounding and `static_core` saturating float-to-int clamping.
#[must_use]
pub fn eval_static_cast_op(
    from: StaticScalarTy,
    to: StaticScalarTy,
    src: ConstView<'_>,
) -> Option<Const> {
    if from.is_integer() && to.is_integer() {
        let bits = const_to_static_int_u64(from, src)?;
        return static_int_u64_to_const(to, bits);
    }

    if from.is_integer() && to.is_float() {
        let bits = const_to_static_int_u64(from, src)?;
        let (mag, neg) = if from.is_signed() {
            let signed = bits as i64;
            (signed.unsigned_abs(), signed < 0)
        } else {
            (bits, false)
        };
        return match to {
            StaticScalarTy::F32 => Some(Const::Float32(u64_mag_to_f32_bits(mag, neg))),
            StaticScalarTy::F64 => Some(Const::Number(u64_mag_to_f64_bits(mag, neg))),
            _ => None,
        };
    }

    if from.is_float() && to.is_float() {
        return match (from, to) {
            (StaticScalarTy::F32, StaticScalarTy::F32) => {
                let v = f32::from_bits(const_to_static_f32_bits(src)?);
                Some(canonical_f32_const(v))
            }
            (StaticScalarTy::F32, StaticScalarTy::F64) => {
                let v = f64::from(f32::from_bits(const_to_static_f32_bits(src)?));
                Some(canonical_number_const(v))
            }
            (StaticScalarTy::F64, StaticScalarTy::F32) => {
                let v = f64::from_bits(const_to_static_f64_bits(src)?) as f32;
                Some(canonical_f32_const(v))
            }
            (StaticScalarTy::F64, StaticScalarTy::F64) => {
                let v = f64::from_bits(const_to_static_f64_bits(src)?);
                Some(canonical_number_const(v))
            }
            _ => None,
        };
    }

    // Float -> Integer (`F32/F64 -> I32/U32/I64/U64`)
    let f64_bits = match from {
        StaticScalarTy::F32 => f64::from(f32::from_bits(const_to_static_f32_bits(src)?)).to_bits(),
        StaticScalarTy::F64 => const_to_static_f64_bits(src)?,
        _ => return None,
    };
    match to {
        StaticScalarTy::I32 => {
            let i = f64_bits_to_i64_saturating(f64_bits)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            Some(Const::Int32(i as u32))
        }
        StaticScalarTy::U32 => {
            let u = f64_bits_to_u64_saturating(f64_bits).min(u64::from(u32::MAX)) as u32;
            Some(Const::Int32(u))
        }
        StaticScalarTy::I64 => Some(Const::Int64(f64_bits_to_i64_saturating(f64_bits))),
        StaticScalarTy::U64 => Some(Const::Int64(f64_bits_to_u64_saturating(f64_bits) as i64)),
        StaticScalarTy::U1
        | StaticScalarTy::I8
        | StaticScalarTy::U8
        | StaticScalarTy::I16
        | StaticScalarTy::U16
        | StaticScalarTy::F32
        | StaticScalarTy::F64 => None,
    }
}

/// Evaluate [`Op::EtsIsNullValue`] (`ets.isnullvalue` -> [`Const::Bool`] `U1`, `#137`):
/// - `true` when `val` resolves (through bounded `Op::Mov` chains) to
///   [`Op::EtsNullValue`];
/// - `false` when `val` is `Const::Null` (in ArkTS 1.2 `null != undefined`),
///   `Const::String`, or a heap allocation/type object (`NewObject`, `NewArray`,
///   `LoadType`, `AllocArray`).
#[must_use]
pub fn eval_ets_is_null_value(
    module: &Module,
    val: ValueId,
    known_const: Option<ConstView<'_>>,
) -> Option<Const> {
    if matches!(known_const, Some(ConstView::Null | ConstView::String(_))) {
        return Some(Const::Bool(false));
    }
    let mut cur = val;
    let bound = module.values.len().min(32);
    for _ in 0..=bound {
        let v = module.value(cur)?;
        match v.def {
            ValueDef::Const(cid) => {
                return matches!(
                    module.consts.get(cid),
                    Some(ConstView::Null | ConstView::String(_))
                )
                .then_some(Const::Bool(false));
            }
            ValueDef::Inst(iid) => {
                let inst = module.inst(iid)?;
                match &inst.op {
                    Op::Mov { src } => {
                        if *src == cur {
                            return None;
                        }
                        cur = *src;
                    }
                    Op::EtsNullValue => return Some(Const::Bool(true)),
                    Op::LoadConst(cid) => {
                        return matches!(
                            module.consts.get(*cid),
                            Some(ConstView::Null | ConstView::String(_))
                        )
                        .then_some(Const::Bool(false));
                    }
                    Op::NewObject { .. }
                    | Op::NewArray { .. }
                    | Op::LoadType { .. }
                    | Op::AllocArray { .. } => return Some(Const::Bool(false)),
                    _ => return None,
                }
            }
            ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return None,
        }
    }
    None
}

// ─── Shared Branch-Folding & SSA Utility Helpers ─────────────────────────────

/// Return the leading [`Op::Phi`] instruction IDs of `bb`.
#[must_use]
pub(crate) fn block_phis(module: &Module, bb: BlockId) -> Vec<InstId> {
    module
        .block(bb)
        .map(|b| {
            b.insts
                .iter()
                .copied()
                .take_while(|&id| module.inst(id).is_some_and(|i| i.op.is_phi()))
                .collect()
        })
        .unwrap_or_default()
}

/// Static evaluation outcome for [`Op::Switch`] against a constant discriminant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SwitchEval {
    /// Every preceding case evaluated to `Some(false)` and either a case
    /// evaluated to `Some(true)` (`target_bb`) or all cases evaluated to
    /// `Some(false)` (`default_dest`).
    Resolved(BlockId),
    /// Case `idx` evaluated to `None` before any `Some(true)` match, so cases
    /// `idx..` and `default_dest` remain conservatively reachable and the
    /// `Switch` cannot be folded to an unconditional jump.
    UnknownFrom(usize),
}

/// Evaluate `data` ([`Op::Switch`]) against a constant discriminant `disc_const`
/// using ECMA-262 `===` ([`eval_strict_eq`]) in case declaration order (`#107`).
#[must_use]
pub(crate) fn eval_switch(
    module: &Module,
    disc_const: ConstView<'_>,
    data: &SwitchData,
) -> SwitchEval {
    for (
        idx,
        &SwitchCase {
            value: case_cid,
            target: target_bb,
        },
    ) in data.cases.iter().enumerate()
    {
        let Some(case_c) = module.consts.get(case_cid) else {
            return SwitchEval::UnknownFrom(idx);
        };
        match eval_strict_eq(&module.sym, disc_const, case_c) {
            Some(true) => return SwitchEval::Resolved(target_bb),
            Some(false) => continue,
            None => return SwitchEval::UnknownFrom(idx),
        }
    }
    SwitchEval::Resolved(data.default_dest)
}

/// Rewrite a block-ending [`Op::CondBranch`] or [`Op::Switch`] (`term_iid` in
/// `bb`) to `Op::Branch { dest: target }` while keeping predecessor lists and
/// leading [`Op::Phi`] incoming entries verifier-clean (`N23` / `N27`, `#107`):
///
/// - For every former normal successor `succ != target` (derived from the
///   deduplicated [`normal_succs`] slice, so `target` keeps its edge even if it
///   also appeared in an untaken `Switch` arm): removes
///   `Edge { from: bb, kind: EdgeKind::Normal }` from `succ.preds` and from
///   every leading `Op::Phi` in `succ`.
/// - Deduplicates any repeated `Edge { from: bb, kind: EdgeKind::Normal }`
///   entry on `target.preds` and on `target`'s leading `Op::Phi`s so `preds`
///   and `Phi` arities stay 1-to-1.
/// - Refuses to fold when dropping `succ == entry` would leave a reachable
///   zero-predecessor `Op::Phi` on `entry` (`N27`).
///
/// If the condition or discriminant was produced by an instruction with
/// observable effects (such as a throwing call or getter load), that producer
/// instruction remains intact in `bb` ahead of `Branch { dest: target }`, and
/// `Adce` preserves it via `Effects::is_removable_if_unused()`.
pub(crate) fn fold_terminator_to_jump(
    module: &mut Module,
    entry: BlockId,
    bb: BlockId,
    term_iid: InstId,
    target: BlockId,
) -> bool {
    let Some(old_succs) = module.inst(term_iid).map(|inst| normal_succs(&inst.op)) else {
        return false;
    };
    for &succ in old_succs.as_slice() {
        if succ != target
            && succ == entry
            && !block_phis(module, entry).is_empty()
            && module.block(entry).is_some_and(|b| b.preds.len() <= 1)
        {
            return false;
        }
    }
    let Some(inst) = module.inst_mut(term_iid) else {
        return false;
    };
    if matches!(inst.op, Op::Branch { dest } if dest == target) {
        return false;
    }
    inst.op = Op::Branch { dest: target };

    let norm_edge = Edge {
        from: bb,
        kind: EdgeKind::Normal,
    };
    for &succ in old_succs.as_slice() {
        if succ != target {
            if let Some(dead_block) = module.block_mut(succ) {
                dead_block.preds.retain(|e| *e != norm_edge);
            }
            for phi_id in block_phis(module, succ) {
                if let Some(phi_inst) = module.inst_mut(phi_id)
                    && let Op::Phi { entries } = &mut phi_inst.op
                {
                    entries.retain(|entry| entry.edge != norm_edge);
                }
            }
        }
    }

    if let Some(target_block) = module.block_mut(target) {
        let mut seen_norm = false;
        target_block.preds.retain(|e| {
            if *e == norm_edge {
                if seen_norm {
                    return false;
                }
                seen_norm = true;
            }
            true
        });
    }
    for phi_id in block_phis(module, target) {
        if let Some(phi_inst) = module.inst_mut(phi_id)
            && let Op::Phi { entries } = &mut phi_inst.op
        {
            let mut seen_norm = false;
            entries.retain(|entry| {
                if entry.edge == norm_edge {
                    if seen_norm {
                        return false;
                    }
                    seen_norm = true;
                }
                true
            });
        }
    }
    true
}

/// Whether substituting `old` (`old_ty`) with `new` (`new_ty`) preserves all
/// [`Op::effects_in`] and [`has_static_ty`] type proofs without widening (`#100`).
#[must_use]
#[inline]
pub(crate) fn compatible_subst_ty(old_ty: &Ty, new_ty: &Ty) -> bool {
    old_ty == new_ty || *old_ty == Ty::Any
}

/// Follow a chain in `replacements` (`a -> b -> c`), bounded by map length so a
/// degenerate self or mutual cycle never loops infinitely.
#[must_use]
#[inline]
pub(crate) fn resolve_subst(
    replacements: &DetHashMap<ValueId, ValueId>,
    mut v: ValueId,
) -> ValueId {
    for _ in 0..=replacements.len() {
        match replacements.get(&v) {
            Some(&next) if next != v => v = next,
            _ => break,
        }
    }
    v
}

/// Apply a batch of value substitutions across `func_id` in a single pass via
/// [`Op::for_each_operand_mut`], resolving transitive chains first.
pub(crate) fn replace_uses_map_in_func(
    module: &mut Module,
    func_id: FuncId,
    replacements: &DetHashMap<ValueId, ValueId>,
) -> usize {
    if replacements.is_empty() {
        return 0;
    }
    let Some(func) = module.func(func_id) else {
        return 0;
    };
    let num_blocks = func.blocks.len();
    let mut count = 0;
    for bi in 0..num_blocks {
        let Some(bb) = module.func(func_id).and_then(|f| f.blocks.get(bi).copied()) else {
            break;
        };
        let inst_len = module.block(bb).map_or(0, |b| b.insts.len());
        for ii in 0..inst_len {
            let Some(inst_id) = module.block(bb).and_then(|b| b.insts.get(ii).copied()) else {
                break;
            };
            let Some(inst) = module.inst_mut(inst_id) else {
                continue;
            };
            inst.op.for_each_operand_mut(|v| {
                let target = resolve_subst(replacements, *v);
                if target != *v {
                    *v = target;
                    count += 1;
                }
            });
        }
    }
    count
}

/// Reusable tables for [`prune_func_debug_data_with_scratch`].
#[derive(Debug, Default)]
pub(crate) struct DebugPruneScratch {
    live_set: DetHashSet<InstId>,
    sorted_live: Vec<InstId>,
}

impl DebugPruneScratch {
    pub(crate) fn trim(&mut self) {
        clear_or_reset_set(&mut self.live_set);
        clear_or_reset_vec(&mut self.sorted_live);
    }

    #[cfg(test)]
    pub(crate) fn max_capacity(&self) -> usize {
        self.live_set.capacity().max(self.sorted_live.capacity())
    }
}

/// Prune dead or out-of-function [`InstId`] references from `func_id`'s
/// [`erek_ir::DebugData`] (`line_table`, `column_table`, and `local_names`
/// [`LocalScope`] extents) so [`erek_ir::verify_module`]'s
/// `DebugInstNotInFunc` / `InstOutOfArena` invariants hold after instruction or
/// block removal (`N20`).
pub(crate) fn prune_func_debug_data(module: &mut Module, func_id: FuncId) -> bool {
    let mut scratch = DebugPruneScratch::default();
    prune_func_debug_data_with_scratch(module, func_id, &mut scratch)
}

/// Scratch-reusing implementation of [`prune_func_debug_data`].
pub(crate) fn prune_func_debug_data_with_scratch(
    module: &mut Module,
    func_id: FuncId,
    scratch: &mut DebugPruneScratch,
) -> bool {
    let has_debug = module
        .func(func_id)
        .and_then(|f| f.debug.as_ref())
        .is_some_and(|dbg| {
            !dbg.line_table.is_empty()
                || !dbg.column_table.is_empty()
                || dbg.local_names.iter().any(|ln| ln.scope.is_some())
        });
    if !has_debug {
        return false;
    }

    let total_insts: usize = module.func(func_id).map_or(0, |f| {
        f.blocks
            .iter()
            .filter_map(|&bb| module.block(bb))
            .map(|b| b.insts.len())
            .sum()
    });
    clear_det_set_for_len(&mut scratch.live_set, total_insts);
    scratch.sorted_live.clear();
    if let Some(func) = module.func(func_id) {
        for &bb in &func.blocks {
            let Some(block) = module.block(bb) else {
                continue;
            };
            for &iid in &block.insts {
                if module.inst(iid).is_some() && scratch.live_set.insert(iid) {
                    scratch.sorted_live.push(iid);
                }
            }
        }
    }
    scratch.sorted_live.sort_unstable_by_key(|id| id.index());

    let Some(dbg) = module.func_mut(func_id).and_then(|f| f.debug.as_mut()) else {
        return false;
    };
    let mut changed = false;

    let old_lines = dbg.line_table.len();
    dbg.line_table
        .retain(|entry| scratch.live_set.contains(&entry.inst));
    if dbg.line_table.len() != old_lines {
        changed = true;
    }

    let old_cols = dbg.column_table.len();
    dbg.column_table
        .retain(|entry| scratch.live_set.contains(&entry.inst));
    if dbg.column_table.len() != old_cols {
        changed = true;
    }

    for ln in &mut dbg.local_names {
        let Some(scope) = ln.scope else {
            continue;
        };
        if scratch.live_set.contains(&scope.start) && scratch.live_set.contains(&scope.end) {
            continue;
        }
        let s_idx = scratch.sorted_live.partition_point(|&id| id < scope.start);
        let e_idx = scratch.sorted_live.partition_point(|&id| id <= scope.end);
        let new_scope = if s_idx < e_idx {
            let start = scratch.sorted_live[s_idx];
            let end = scratch.sorted_live[e_idx - 1];
            (start.index() <= end.index()).then_some(LocalScope { start, end })
        } else {
            None
        };
        if new_scope != ln.scope {
            ln.scope = new_scope;
            changed = true;
        }
    }

    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_boolean_covers_all_scalar_and_shape_variants() {
        let mut sym = SymbolTable::new();
        let empty = sym.intern("");
        let nonempty = sym.intern("abc");
        let zero_big = sym.intern("0");
        let neg_zero_big = sym.intern("-0");
        let nz_big = sym.intern("123456789012345678901234567890");

        assert_eq!(const_to_boolean(&sym, ConstView::Bool(true)), Some(true));
        assert_eq!(const_to_boolean(&sym, ConstView::Bool(false)), Some(false));
        assert_eq!(const_to_boolean(&sym, ConstView::Null), Some(false));
        assert_eq!(const_to_boolean(&sym, ConstView::Undefined), Some(false));
        assert_eq!(const_to_boolean(&sym, ConstView::Hole), None);
        assert_eq!(const_to_boolean(&sym, ConstView::AccessorPlaceholder), None);
        assert_eq!(const_to_boolean(&sym, ConstView::MethodAffiliate(0)), None);

        assert_eq!(const_to_boolean(&sym, ConstView::Int32(0)), Some(false));
        assert_eq!(const_to_boolean(&sym, ConstView::Int32(1)), Some(true));
        assert_eq!(const_to_boolean(&sym, ConstView::Int32(7)), Some(true));
        assert_eq!(const_to_boolean(&sym, ConstView::Int32(255)), Some(true));
        assert_eq!(
            const_to_boolean(&sym, ConstView::Int32((-1i32) as u32)),
            Some(true)
        );
        assert_eq!(const_to_boolean(&sym, ConstView::Int32(42)), Some(true));

        assert_eq!(const_to_number(ConstView::Int32(0)), Some(0.0));
        assert_eq!(const_to_number(ConstView::Int32(1)), Some(1.0));
        assert_eq!(const_to_number(ConstView::Int32(7)), Some(7.0));
        assert_eq!(const_to_number(ConstView::Int32(255)), Some(255.0));
        assert_eq!(
            const_to_number(ConstView::Int32((-1i32) as u32)),
            Some(-1.0)
        );
        assert_eq!(const_to_number(ConstView::AccessorPlaceholder), None);

        assert_eq!(eval_jump_eqz(ConstView::Int32(0)), Some(true));
        assert_eq!(eval_jump_eqz(ConstView::Int32(255)), Some(false));
        assert_eq!(eval_jump_eqz(ConstView::Int32((-1i32) as u32)), Some(false));
        assert_eq!(eval_jump_eqz(ConstView::AccessorPlaceholder), None);
        assert_eq!(eval_jump_nez(ConstView::Int32(0)), Some(false));
        assert_eq!(eval_jump_nez(ConstView::Int32(7)), Some(true));
        assert_eq!(eval_jump_nez(ConstView::Int32((-1i32) as u32)), Some(true));
        assert_eq!(eval_jump_nez(ConstView::AccessorPlaceholder), None);
        assert_eq!(const_to_boolean(&sym, ConstView::Int64(0)), Some(false));
        assert_eq!(const_to_boolean(&sym, ConstView::Int64(-1)), Some(true));
        assert_eq!(const_to_boolean(&sym, ConstView::UInt64(0)), Some(false));
        assert_eq!(const_to_boolean(&sym, ConstView::UInt64(9)), Some(true));

        assert_eq!(const_to_boolean(&sym, ConstView::float32(0.0)), Some(false));
        assert_eq!(
            const_to_boolean(&sym, ConstView::float32(-0.0)),
            Some(false)
        );
        assert_eq!(
            const_to_boolean(&sym, ConstView::float32(f32::NAN)),
            Some(false)
        );
        assert_eq!(const_to_boolean(&sym, ConstView::float32(1.5)), Some(true));

        assert_eq!(const_to_boolean(&sym, ConstView::number(0.0)), Some(false));
        assert_eq!(const_to_boolean(&sym, ConstView::number(-0.0)), Some(false));
        assert_eq!(
            const_to_boolean(&sym, ConstView::number(f64::NAN)),
            Some(false)
        );
        assert_eq!(const_to_boolean(&sym, ConstView::number(-2.5)), Some(true));

        assert_eq!(
            const_to_boolean(&sym, ConstView::String(empty)),
            Some(false)
        );
        assert_eq!(
            const_to_boolean(&sym, ConstView::String(nonempty)),
            Some(true)
        );
        assert_eq!(
            const_to_boolean(&sym, ConstView::BigInt(zero_big)),
            Some(false)
        );
        assert_eq!(
            const_to_boolean(&sym, ConstView::BigInt(neg_zero_big)),
            Some(false)
        );
        assert_eq!(
            const_to_boolean(&sym, ConstView::BigInt(nz_big)),
            Some(true)
        );

        assert_eq!(
            const_to_boolean(&sym, ConstView::ArrayLiteral(&[])),
            Some(true)
        );
        assert_eq!(
            const_to_boolean(&sym, ConstView::ObjectLiteral(&[])),
            Some(true)
        );
        assert_eq!(
            const_to_boolean(&sym, ConstView::method_ref(FuncId::new(0))),
            Some(true)
        );
    }

    #[test]
    fn eval_switch_honors_strict_eq_order_signed_zero_nan_and_unknown_cases() {
        let mut module = Module::new();
        let c_pos_zero = module.consts.push(Const::number(0.0));
        let c_nan = module.consts.push(Const::number(f64::NAN));
        let c_hole = module.consts.push(Const::Hole);
        let c_two = module.consts.push(Const::number(2.0));

        let b0 = BlockId::new(1);
        let b1 = BlockId::new(2);
        let b2 = BlockId::new(3);
        let b_def = BlockId::new(4);

        let data = SwitchData {
            discriminant: ValueId::new(0),
            cases: vec![
                SwitchCase::new(c_pos_zero, b0),
                SwitchCase::new(c_nan, b1),
                SwitchCase::new(c_two, b2),
            ],
            default_dest: b_def,
        };
        assert_eq!(
            eval_switch(&module, ConstView::number(-0.0), &data),
            SwitchEval::Resolved(b0)
        );
        assert_eq!(
            eval_switch(&module, ConstView::number(f64::NAN), &data),
            SwitchEval::Resolved(b_def)
        );
        assert_eq!(
            eval_switch(&module, ConstView::Int32(2), &data),
            SwitchEval::Resolved(b2)
        );

        let data_with_hole = SwitchData {
            discriminant: ValueId::new(0),
            cases: vec![
                SwitchCase::new(c_pos_zero, b0),
                SwitchCase::new(c_hole, b1),
                SwitchCase::new(c_two, b2),
            ],
            default_dest: b_def,
        };
        // Match before `Const::Hole` resolves immediately.
        assert_eq!(
            eval_switch(&module, ConstView::number(0.0), &data_with_hole),
            SwitchEval::Resolved(b0)
        );
        // `Const::Hole` reached before any match yields `UnknownFrom(1)`.
        assert_eq!(
            eval_switch(&module, ConstView::number(2.0), &data_with_hole),
            SwitchEval::UnknownFrom(1)
        );
    }

    #[test]
    fn static_unary_and_binary_evaluators_preserve_width_overflow_nan_and_zero_div_trap() {
        let i32_c = |v: i32| Const::Int32(v as u32);
        let i32_v = |v: i32| ConstView::Int32(v as u32);
        let u32_c = Const::Int32;
        let u32_v = ConstView::Int32;

        // Unary Neg / BitNot / FNeg
        assert_eq!(
            eval_static_unary_op(StaticUnOp::Neg, StaticScalarTy::I32, i32_v(42)),
            Some(i32_c(-42))
        );
        assert_eq!(
            eval_static_unary_op(StaticUnOp::Neg, StaticScalarTy::I32, i32_v(i32::MIN)),
            Some(i32_c(i32::MIN))
        );
        assert_eq!(
            eval_static_unary_op(
                StaticUnOp::Neg,
                StaticScalarTy::I64,
                ConstView::Int64(i64::MIN)
            ),
            Some(Const::Int64(i64::MIN))
        );
        assert_eq!(
            eval_static_unary_op(StaticUnOp::Neg, StaticScalarTy::I8, i32_v(5)),
            Some(i32_c(-5))
        );
        assert_eq!(
            eval_static_unary_op(StaticUnOp::BitNot, StaticScalarTy::U8, ConstView::Int32(0)),
            Some(u32_c(255))
        );
        assert_eq!(
            eval_static_unary_op(
                StaticUnOp::BitNot,
                StaticScalarTy::U8,
                ConstView::Int32(255)
            ),
            Some(u32_c(0))
        );
        assert_eq!(
            eval_static_unary_op(StaticUnOp::BitNot, StaticScalarTy::I32, i32_v(0)),
            Some(i32_c(-1))
        );
        assert_eq!(
            eval_static_unary_op(
                StaticUnOp::BitNot,
                StaticScalarTy::U64,
                ConstView::UInt64(0)
            ),
            Some(Const::Int64(-1))
        );
        assert_eq!(
            eval_static_unary_op(
                StaticUnOp::FNeg,
                StaticScalarTy::F32,
                ConstView::Float32(0.0f32.to_bits())
            ),
            Some(Const::Float32((-0.0f32).to_bits()))
        );
        assert_eq!(
            eval_static_unary_op(
                StaticUnOp::FNeg,
                StaticScalarTy::F32,
                ConstView::Float32(0xffc0_0042)
            ),
            Some(Const::Float32(CANONICAL_NAN_F32_BITS))
        );
        assert_eq!(
            eval_static_unary_op(
                StaticUnOp::FNeg,
                StaticScalarTy::F64,
                ConstView::Number(0.0f64.to_bits())
            ),
            Some(Const::Number((-0.0f64).to_bits()))
        );
        assert_eq!(
            eval_static_unary_op(
                StaticUnOp::FNeg,
                StaticScalarTy::F64,
                ConstView::Number(0xfff8_0000_0000_0099)
            ),
            Some(Const::Number(CANONICAL_NAN_BITS))
        );

        // Division/remainder by zero MUST return None; MIN / -1 wraps to MIN, MIN % -1 == 0.
        for op in [
            StaticBinOp::Div,
            StaticBinOp::Rem,
            StaticBinOp::UDiv,
            StaticBinOp::URem,
        ] {
            assert_eq!(
                eval_static_binary_op(op, StaticScalarTy::I32, i32_v(17), i32_v(0)),
                None
            );
            assert_eq!(
                eval_static_binary_op(op, StaticScalarTy::U32, u32_v(17), u32_v(0)),
                None
            );
            assert_eq!(
                eval_static_binary_op(
                    op,
                    StaticScalarTy::I64,
                    ConstView::Int64(17),
                    ConstView::Int64(0)
                ),
                None
            );
            assert_eq!(
                eval_static_binary_op(
                    op,
                    StaticScalarTy::U64,
                    ConstView::UInt64(17),
                    ConstView::UInt64(0)
                ),
                None
            );
        }
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::Div,
                StaticScalarTy::I32,
                i32_v(i32::MIN),
                i32_v(-1)
            ),
            Some(i32_c(i32::MIN))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::Rem,
                StaticScalarTy::I32,
                i32_v(i32::MIN),
                i32_v(-1)
            ),
            Some(i32_c(0))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::Div,
                StaticScalarTy::I64,
                ConstView::Int64(i64::MIN),
                ConstView::Int64(-1)
            ),
            Some(Const::Int64(i64::MIN))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::Rem,
                StaticScalarTy::I64,
                ConstView::Int64(i64::MIN),
                ConstView::Int64(-1)
            ),
            Some(Const::Int64(0))
        );

        // Unsigned 64-bit UDiv/URem accepting ConstView::Int64(-1) as u64::MAX
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::UDiv,
                StaticScalarTy::U64,
                ConstView::Int64(-1),
                ConstView::Int64(10)
            ),
            Some(Const::Int64((u64::MAX / 10) as i64))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::URem,
                StaticScalarTy::U64,
                ConstView::Int64(-1),
                ConstView::Int64(10)
            ),
            Some(Const::Int64((u64::MAX % 10) as i64))
        );

        // Shift count masking (& 0x1f / & 0x3f) & Shr vs Ashr
        assert_eq!(
            eval_static_binary_op(StaticBinOp::Shl, StaticScalarTy::I32, i32_v(1), i32_v(33)),
            Some(i32_c(2))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::Shr,
                StaticScalarTy::U32,
                u32_v(0x8000_0000),
                i32_v(33)
            ),
            Some(u32_c(0x4000_0000))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::Ashr,
                StaticScalarTy::I32,
                i32_v(i32::MIN),
                i32_v(-1)
            ),
            Some(i32_c(-1))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::Shl,
                StaticScalarTy::I64,
                ConstView::Int64(1),
                ConstView::Int64(65)
            ),
            Some(Const::Int64(2))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::Shr,
                StaticScalarTy::U64,
                ConstView::Int64(i64::MIN),
                ConstView::Int64(65)
            ),
            Some(Const::Int64(1i64 << 62))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::Ashr,
                StaticScalarTy::I64,
                ConstView::Int64(i64::MIN),
                ConstView::Int64(-1)
            ),
            Some(Const::Int64(-1))
        );

        // 3-way Cmp / UCmp / FCmpl / FCmpg -> Const::Int32
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::Cmp,
                StaticScalarTy::I64,
                ConstView::Int64(-1),
                ConstView::Int64(1)
            ),
            Some(i32_c(-1))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::UCmp,
                StaticScalarTy::U64,
                ConstView::Int64(-1),
                ConstView::Int64(1)
            ),
            Some(i32_c(1))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::FCmpl,
                StaticScalarTy::F32,
                ConstView::float32(f32::NAN),
                ConstView::float32(0.0)
            ),
            Some(i32_c(-1))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::FCmpg,
                StaticScalarTy::F32,
                ConstView::float32(f32::NAN),
                ConstView::float32(0.0)
            ),
            Some(i32_c(1))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::FCmpl,
                StaticScalarTy::F32,
                ConstView::float32(0.0),
                ConstView::float32(-0.0)
            ),
            Some(i32_c(0))
        );
        assert_eq!(
            eval_static_binary_op(
                StaticBinOp::Rem,
                StaticScalarTy::F32,
                ConstView::float32(-2.0),
                ConstView::float32(2.0)
            ),
            Some(Const::Float32((-0.0f32).to_bits()))
        );
    }

    #[test]
    fn static_cast_covers_sticky_rne_and_power_of_two_clamping_boundaries() {
        let i32_c = |v: i32| Const::Int32(v as u32);

        // Double-rounding sticky-bit trap for U64 -> F32:
        // (1 << 63) + (1 << 39) + 1 rounds down to (1 << 63) + (1 << 39) in f64,
        // which would then round down to 2^63 (0x5f00_0000) if double-rounded;
        // direct RNE rounds UP to 0x5f00_0001!
        let sticky_u64 = (1u64 << 63) + (1u64 << 39) + 1;
        assert_eq!(
            eval_static_cast_op(
                StaticScalarTy::U64,
                StaticScalarTy::F32,
                ConstView::UInt64(sticky_u64)
            ),
            Some(Const::Float32(0x5f00_0001))
        );
        // Exact tie with even LSB rounds down to 0x5f00_0000; odd LSB rounds up to 0x5f00_0002.
        assert_eq!(
            eval_static_cast_op(
                StaticScalarTy::U64,
                StaticScalarTy::F32,
                ConstView::UInt64((1u64 << 63) + (1u64 << 39))
            ),
            Some(Const::Float32(0x5f00_0000))
        );
        assert_eq!(
            eval_static_cast_op(
                StaticScalarTy::U64,
                StaticScalarTy::F32,
                ConstView::UInt64((1u64 << 63) + (3u64 << 39))
            ),
            Some(Const::Float32(0x5f00_0002))
        );
        assert_eq!(
            eval_static_cast_op(
                StaticScalarTy::U64,
                StaticScalarTy::F64,
                ConstView::Int64(-1)
            ),
            Some(Const::number(18_446_744_073_709_551_616.0))
        );

        // Float -> Int saturating powers-of-two boundaries & NaN -> 0
        assert_eq!(
            eval_static_cast_op(
                StaticScalarTy::F64,
                StaticScalarTy::I32,
                ConstView::number(2_147_483_648.0)
            ),
            Some(i32_c(i32::MAX))
        );
        assert_eq!(
            eval_static_cast_op(
                StaticScalarTy::F32,
                StaticScalarTy::I32,
                ConstView::float32(2_147_483_648.0)
            ),
            Some(i32_c(i32::MAX))
        );
        assert_eq!(
            eval_static_cast_op(
                StaticScalarTy::F64,
                StaticScalarTy::U32,
                ConstView::number(4_294_967_296.0)
            ),
            Some(Const::Int32(u32::MAX))
        );
        assert_eq!(
            eval_static_cast_op(
                StaticScalarTy::F64,
                StaticScalarTy::I64,
                ConstView::number(9_223_372_036_854_775_808.0)
            ),
            Some(Const::Int64(i64::MAX))
        );
        assert_eq!(
            eval_static_cast_op(
                StaticScalarTy::F32,
                StaticScalarTy::I64,
                ConstView::float32(9_223_372_036_854_775_808.0)
            ),
            Some(Const::Int64(i64::MAX))
        );
        assert_eq!(
            eval_static_cast_op(
                StaticScalarTy::F64,
                StaticScalarTy::U64,
                ConstView::number(18_446_744_073_709_551_616.0)
            ),
            Some(Const::Int64(u64::MAX as i64))
        );
        assert_eq!(
            eval_static_cast_op(
                StaticScalarTy::F64,
                StaticScalarTy::U64,
                ConstView::number(-0.75)
            ),
            Some(Const::Int64(0))
        );
        assert_eq!(
            eval_static_cast_op(
                StaticScalarTy::F64,
                StaticScalarTy::I64,
                ConstView::number(f64::NAN)
            ),
            Some(Const::Int64(0))
        );

        // Static truthiness refuses JS float/string/reference ToBoolean on Ty::Static
        let mut m = Module::new();
        let sym_s = m.sym.intern("nonempty");
        let cid_s = m.consts.intern(Const::String(sym_s));
        let cid_f = m.consts.intern(Const::number(1.0));
        let cid_i = m.consts.intern(Const::Int32(0));
        let cls_id = erek_ir::ClassId::new(0);
        m.classes.push(erek_ir::ClassData::new(sym_s, sym_s));
        let v_ref = ValueId::new(0);
        m.values.push(erek_ir::Value {
            def: ValueDef::Const(cid_s),
            ty: Ty::Static(StaticTy::Reference(cls_id)),
        });
        let v_f64 = ValueId::new(1);
        m.values.push(erek_ir::Value {
            def: ValueDef::Const(cid_f),
            ty: Ty::Static(StaticTy::F64),
        });
        let v_i32 = ValueId::new(2);
        m.values.push(erek_ir::Value {
            def: ValueDef::Const(cid_i),
            ty: Ty::Static(StaticTy::I32),
        });
        assert_eq!(
            eval_truthiness(&m, v_ref, Some(ConstView::String(sym_s))),
            None
        );
        assert_eq!(
            eval_truthiness(&m, v_f64, Some(ConstView::number(1.0))),
            None
        );
        assert_eq!(
            eval_truthiness(&m, v_i32, Some(ConstView::Int32(0))),
            Some(false)
        );
        assert_eq!(
            eval_truthiness(&m, v_i32, Some(ConstView::Int32(9))),
            Some(true)
        );
    }

    #[test]
    fn const_ref_of_value_and_lattice_predicates_operate_on_const_view() {
        use erek_ir::{Block, Inst, ObjectEntry, Value};

        let mut m = Module::new();
        let k_sym = m.sym.intern("k");
        let k_cid = m.consts.intern(Const::String(k_sym));
        let v_cid = m.consts.intern(Const::number(42.0));
        let entry = ObjectEntry::new(k_cid, v_cid);
        let obj_cid = m.consts.push_object([entry]);

        let bb = BlockId::new(0);
        m.blocks.push(Block::default());
        let iid = InstId::new(0);
        let load_val = ValueId::new(0);
        m.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        m.insts.push(Inst {
            op: Op::LoadConst(v_cid),
            result: Some(load_val),
            block: bb,
            loc: None,
        });
        m.blocks[0].insts.push(iid);

        let obj_val = ValueId::new(1);
        m.values.push(Value {
            def: ValueDef::Const(obj_cid),
            ty: Ty::Any,
        });

        assert_eq!(
            const_ref_of_value(&m, load_val),
            Some(ConstView::number(42.0))
        );
        assert_eq!(const_of_value(&m, load_val), Some(Const::number(42.0)));
        assert!(is_sccp_lattice_const(ConstView::number(42.0)));
        assert!(is_loadable_scalar_const(ConstView::number(42.0)));

        let obj_view = const_ref_of_value(&m, obj_val).expect("pooled ObjectLiteral view");
        assert_eq!(obj_view, ConstView::ObjectLiteral(&[entry]));
        assert!(!is_sccp_lattice_const(obj_view));
        assert!(!is_loadable_scalar_const(obj_view));
        assert_eq!(
            const_of_value(&m, obj_val),
            Some(Const::ObjectLiteral(vec![entry]))
        );

        let acc_cid = m.consts.intern(Const::AccessorPlaceholder);
        let acc_val = ValueId::new(2);
        m.values.push(Value {
            def: ValueDef::Const(acc_cid),
            ty: Ty::Any,
        });
        assert_eq!(
            const_ref_of_value(&m, acc_val),
            Some(ConstView::AccessorPlaceholder)
        );
        assert_eq!(
            const_of_value(&m, acc_val),
            Some(Const::AccessorPlaceholder)
        );
        assert!(!is_sccp_lattice_const(ConstView::AccessorPlaceholder));
        assert!(!is_loadable_scalar_const(ConstView::AccessorPlaceholder));
    }
}
