//! Orthogonal static typed scalar/comparison/element types and operator kinds
//! for [`crate::Dialect::StaticArkTS`] (`#65`, `design/static-core.md` §4).

use std::fmt;

use crate::ty::StaticTy;

/// Fixed-width scalar primitive type for [`crate::Op::StaticUnary`],
/// [`crate::Op::StaticBinary`], and [`crate::Op::StaticCast`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticScalarTy {
    /// 1-bit unsigned boolean (`u1`).
    U1,
    /// 8-bit signed integer (`i8`).
    I8,
    /// 8-bit unsigned integer (`u8`).
    U8,
    /// 16-bit signed integer (`i16`).
    I16,
    /// 16-bit unsigned integer (`u16`).
    U16,
    /// 32-bit signed integer (`i32`).
    I32,
    /// 32-bit unsigned integer (`u32`).
    U32,
    /// 64-bit signed integer (`i64`).
    I64,
    /// 64-bit unsigned integer (`u64`).
    U64,
    /// 32-bit IEEE-754 floating-point (`f32`).
    F32,
    /// 64-bit IEEE-754 floating-point (`f64`).
    F64,
}

impl StaticScalarTy {
    /// Convert this scalar width tag into the corresponding [`StaticTy`].
    #[must_use]
    #[inline]
    pub const fn to_static_ty(self) -> StaticTy {
        match self {
            Self::U1 => StaticTy::U1,
            Self::I8 => StaticTy::I8,
            Self::U8 => StaticTy::U8,
            Self::I16 => StaticTy::I16,
            Self::U16 => StaticTy::U16,
            Self::I32 => StaticTy::I32,
            Self::U32 => StaticTy::U32,
            Self::I64 => StaticTy::I64,
            Self::U64 => StaticTy::U64,
            Self::F32 => StaticTy::F32,
            Self::F64 => StaticTy::F64,
        }
    }

    /// Project a scalar [`StaticTy`] into [`StaticScalarTy`], returning `None`
    /// for [`StaticTy::Reference`] and [`StaticTy::Void`].
    #[must_use]
    #[inline]
    pub const fn from_static_ty(ty: StaticTy) -> Option<Self> {
        match ty {
            StaticTy::U1 => Some(Self::U1),
            StaticTy::I8 => Some(Self::I8),
            StaticTy::U8 => Some(Self::U8),
            StaticTy::I16 => Some(Self::I16),
            StaticTy::U16 => Some(Self::U16),
            StaticTy::I32 => Some(Self::I32),
            StaticTy::U32 => Some(Self::U32),
            StaticTy::I64 => Some(Self::I64),
            StaticTy::U64 => Some(Self::U64),
            StaticTy::F32 => Some(Self::F32),
            StaticTy::F64 => Some(Self::F64),
            StaticTy::Reference(_) | StaticTy::Void => None,
        }
    }

    /// `true` for IEEE-754 floating-point widths (`F32`, `F64`).
    #[must_use]
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    /// `true` for integral widths (`U1`, `I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`).
    #[must_use]
    #[inline]
    pub const fn is_integer(self) -> bool {
        !self.is_float()
    }

    /// `true` for signed scalar types (`I8`, `I16`, `I32`, `I64`, `F32`, `F64`),
    /// matching `static_core/libarkfile/types.yaml` `signed` properties.
    #[must_use]
    #[inline]
    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::F32 | Self::F64
        )
    }

    /// Exact bit width (`1`, `8`, `16`, `32`, or `64`).
    #[must_use]
    #[inline]
    pub const fn bit_width(self) -> u8 {
        match self {
            Self::U1 => 1,
            Self::I8 | Self::U8 => 8,
            Self::I16 | Self::U16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 => 64,
        }
    }
}

impl fmt::Display for StaticScalarTy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::U1 => "u1",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::I16 => "i16",
            Self::U16 => "u16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::I64 => "i64",
            Self::U64 => "u64",
            Self::F32 => "f32",
            Self::F64 => "f64",
        })
    }
}

/// Operand domain for [`crate::Op::StaticCompare`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticCmpTy {
    /// 32-bit signed integer comparison.
    I32,
    /// 32-bit unsigned integer comparison.
    U32,
    /// 64-bit signed integer comparison.
    I64,
    /// 64-bit unsigned integer comparison.
    U64,
    /// 32-bit IEEE-754 float comparison.
    F32,
    /// 64-bit IEEE-754 float comparison.
    F64,
    /// Object / array reference identity comparison (`jeq.obj` / `jne.obj`).
    Ref,
}

impl StaticCmpTy {
    /// `true` for IEEE-754 float comparison domains (`F32`, `F64`).
    #[must_use]
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    /// `true` for reference identity comparisons (`Ref`).
    #[must_use]
    #[inline]
    pub const fn is_ref(self) -> bool {
        matches!(self, Self::Ref)
    }
}

impl fmt::Display for StaticCmpTy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::I64 => "i64",
            Self::U64 => "u64",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Ref => "ref",
        })
    }
}

/// Array element storage type for [`crate::Op::LoadElem`] and
/// [`crate::Op::StoreElem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticElemTy {
    /// 1-bit unsigned boolean element (`[Z`).
    U1,
    /// 8-bit signed integer element (`[B`).
    I8,
    /// 8-bit unsigned integer element.
    U8,
    /// 16-bit signed integer element (`[S`).
    I16,
    /// 16-bit unsigned integer / UTF-16 char element (`[C`).
    U16,
    /// 32-bit signed integer element (`[I`).
    I32,
    /// 32-bit unsigned integer element.
    U32,
    /// 64-bit signed integer element (`[J`).
    I64,
    /// 64-bit unsigned integer element.
    U64,
    /// 32-bit IEEE-754 float element (`[F`).
    F32,
    /// 64-bit IEEE-754 float element (`[D`).
    F64,
    /// Object / array reference element (`[L...;` / `[[...`).
    Ref,
}

impl StaticElemTy {
    /// Return the corresponding [`StaticScalarTy`] for primitive array elements,
    /// or `None` for [`Self::Ref`].
    #[must_use]
    #[inline]
    pub const fn scalar_ty(self) -> Option<StaticScalarTy> {
        match self {
            Self::U1 => Some(StaticScalarTy::U1),
            Self::I8 => Some(StaticScalarTy::I8),
            Self::U8 => Some(StaticScalarTy::U8),
            Self::I16 => Some(StaticScalarTy::I16),
            Self::U16 => Some(StaticScalarTy::U16),
            Self::I32 => Some(StaticScalarTy::I32),
            Self::U32 => Some(StaticScalarTy::U32),
            Self::I64 => Some(StaticScalarTy::I64),
            Self::U64 => Some(StaticScalarTy::U64),
            Self::F32 => Some(StaticScalarTy::F32),
            Self::F64 => Some(StaticScalarTy::F64),
            Self::Ref => None,
        }
    }
}

impl fmt::Display for StaticElemTy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::U1 => "u1",
            Self::I8 => "i8",
            Self::U8 => "u8",
            Self::I16 => "i16",
            Self::U16 => "u16",
            Self::I32 => "i32",
            Self::U32 => "u32",
            Self::I64 => "i64",
            Self::U64 => "u64",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Ref => "ref",
        })
    }
}

/// Static typed unary operator kind ([`crate::Op::StaticUnary`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticUnOp {
    /// Two's-complement integer negation (`neg` / `neg.64`).
    Neg,
    /// Bitwise complement (`not` / `not.64`).
    BitNot,
    /// IEEE-754 floating-point negation (`fneg` / `fneg.64`).
    FNeg,
}

impl fmt::Display for StaticUnOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Neg => "neg",
            Self::BitNot => "not",
            Self::FNeg => "fneg",
        })
    }
}

/// Static typed binary operator kind ([`crate::Op::StaticBinary`], left-to-right
/// `lhs OP rhs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticBinOp {
    /// Wrapping integer or IEEE-754 float addition (`add*` / `fadd*`).
    Add,
    /// Wrapping integer or IEEE-754 float subtraction (`sub*` / `fsub*`).
    Sub,
    /// Wrapping integer or IEEE-754 float multiplication (`mul*` / `fmul*`).
    Mul,
    /// Signed integer or IEEE-754 float division (`div*` / `fdiv*`).
    Div,
    /// Unsigned integer division (`divu*`).
    UDiv,
    /// Signed integer or IEEE-754 float remainder (`mod*` / `fmod*`).
    Rem,
    /// Unsigned integer remainder (`modu*`).
    URem,
    /// Bitwise shift left (`shl*`).
    Shl,
    /// Logical (zero-fill) shift right (`shr*`).
    Shr,
    /// Arithmetic (sign-extending) shift right (`ashr*`).
    Ashr,
    /// Bitwise AND (`and*`).
    BitAnd,
    /// Bitwise OR (`or*`).
    BitOr,
    /// Bitwise XOR (`xor*`).
    BitXor,
    /// Three-way signed integer comparison yielding `i32` (`-1`, `0`, `1`; `cmp.64`).
    Cmp,
    /// Three-way unsigned integer comparison yielding `i32` (`-1`, `0`, `1`; `ucmp*`).
    UCmp,
    /// Three-way IEEE-754 float comparison (`+1` on `NaN`; `fcmpg*`).
    FCmpg,
    /// Three-way IEEE-754 float comparison (`-1` on `NaN`; `fcmpl*`).
    FCmpl,
}

impl StaticBinOp {
    /// `true` for division and remainder operators (`Div`, `UDiv`, `Rem`, `URem`),
    /// which trap (`ArithmeticError`) on a zero integer divisor.
    #[must_use]
    #[inline]
    pub const fn may_trap(self) -> bool {
        matches!(self, Self::Div | Self::UDiv | Self::Rem | Self::URem)
    }

    /// `true` for three-way comparison operators (`Cmp`, `UCmp`, `FCmpg`, `FCmpl`),
    /// which always produce a 32-bit signed `I32` (`-1`, `0`, `+1`) result.
    #[must_use]
    #[inline]
    pub const fn is_three_way_cmp(self) -> bool {
        matches!(self, Self::Cmp | Self::UCmp | Self::FCmpg | Self::FCmpl)
    }

    /// Result scalar type produced when executing `self` on operands of `operand_ty`
    /// (`StaticScalarTy::I32` for three-way comparisons, `operand_ty` otherwise).
    #[must_use]
    #[inline]
    pub const fn result_ty(self, operand_ty: StaticScalarTy) -> StaticScalarTy {
        if self.is_three_way_cmp() {
            StaticScalarTy::I32
        } else {
            operand_ty
        }
    }
}

impl fmt::Display for StaticBinOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::UDiv => "udiv",
            Self::Rem => "rem",
            Self::URem => "urem",
            Self::Shl => "shl",
            Self::Shr => "shr",
            Self::Ashr => "ashr",
            Self::BitAnd => "and",
            Self::BitOr => "or",
            Self::BitXor => "xor",
            Self::Cmp => "cmp",
            Self::UCmp => "ucmp",
            Self::FCmpg => "fcmpg",
            Self::FCmpl => "fcmpl",
        })
    }
}

/// Static relational / equality predicate ([`crate::Op::StaticCompare`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticCmpOp {
    /// `lhs == rhs`.
    Eq,
    /// `lhs != rhs`.
    Ne,
    /// `lhs < rhs`.
    Lt,
    /// `lhs <= rhs`.
    Le,
    /// `lhs > rhs`.
    Gt,
    /// `lhs >= rhs`.
    Ge,
}

impl StaticCmpOp {
    /// Complementary comparison predicate (`Eq <-> Ne`, `Lt <-> Ge`, `Le <-> Gt`).
    ///
    /// Note: on IEEE-754 floating-point operands where `NaN` may occur,
    /// `static_core` lowers unordered comparisons through `FCmpg` / `FCmpl`
    /// followed by integer `StaticCompare` on `I32`, where `invert` is exact.
    #[must_use]
    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
        }
    }

    /// Predicate obtained by swapping `lhs` and `rhs` (`a < b` -> `b > a`).
    #[must_use]
    #[inline]
    pub const fn swap_operands(self) -> Self {
        match self {
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
        }
    }
}

impl fmt::Display for StaticCmpOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
        })
    }
}

/// ArkTS 1.2 (`static_core`) stackless coroutine primitive kind
/// ([`crate::Op::EtsAsyncOp`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EtsAsyncKind {
    /// `ets.async.await promise`: suspend coroutine on `promise`.
    Await,
    /// `ets.async.dispatch`: coroutine prologue resume-point dispatcher (`arg == None`, void).
    Dispatch,
    /// `ets.async.unpack promise`: extract settled value or rethrow rejection from `promise`.
    Unpack,
    /// `ets.async.resolve value`: complete coroutine promise with `value`.
    Resolve,
    /// `ets.async.reject error`: complete coroutine promise with rejection `error`.
    Reject,
}

impl EtsAsyncKind {
    /// Whether this `ets.async.*` operation produces an SSA result (`false` only
    /// for [`Self::Dispatch`]).
    #[must_use]
    #[inline]
    pub const fn has_result(self) -> bool {
        !matches!(self, Self::Dispatch)
    }

    /// Whether this `ets.async.*` operation requires `arg.is_some()` (`false`
    /// only for [`Self::Dispatch`]).
    #[must_use]
    #[inline]
    pub const fn expects_arg(self) -> bool {
        !matches!(self, Self::Dispatch)
    }
}

impl fmt::Display for EtsAsyncKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Await => "await",
            Self::Dispatch => "dispatch",
            Self::Unpack => "unpack",
            Self::Resolve => "resolve",
            Self::Reject => "reject",
        })
    }
}
