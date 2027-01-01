//! The closed `125`-variant frontend-neutral semantic op taxonomy (`97` dynamic
//! ECMAScript ops + `28` orthogonal [`crate::Dialect::StaticArkTS`] typed
//! compute, OOP, field/array memory, static/virtual call, `ets.*`, and
//! stackless async ops; `ADR-26` `#107`, `#65`).
//!
//! [`Op`] (`size_of::<Op>() <= 40` bytes) contains zero bytecode register-width
//! or call-arity encoding variants:
//! - **Dynamic ECMAScript (`97` variants)**: canonical left-to-right
//!   `BinaryOp { op, lhs, rhs }`, `UnaryOp`, `Compare { op, lhs, rhs }`, `Mov`,
//!   `LoadConst`, distinct allocation sites (`AllocObject`, `AllocArray`,
//!   `AllocRegExp`, `AllocClosure`), named/index/dynamic property, own-property,
//!   super, and private accesses, iterators, first-class lexical/global/module
//!   bindings via [`EnvBase`] (`Current` or SSA `Value(ValueId)`),
//!   `LoadModuleVar`, `RequireModule`, `DynamicImport`, [`Op::Call`] with
//!   [`CallKind`], `DefineFunc`, boxed [`DefineClassData`] (`DefineClass`,
//!   `DefineSendableClass`), generator/async suspension ops, TDZ/super guards,
//!   [`Op::Phi`], void throwing [`Op::Throw`] (followed by terminator
//!   [`Op::Unreachable`] on unconditional throw paths), and the five block
//!   terminators ([`Op::is_terminator`]: `Branch`, `CondBranch`,
//!   `Switch(Box<SwitchData>)`, `Return`, and `Unreachable`).
//! - **Orthogonal [`crate::Dialect::StaticArkTS`] (`28` variants)**: dynamic
//!   JS operators carry `valueOf` / `Proxy` coercion side effects and are
//!   **never** overloaded with fixed-width static semantics. Static programs
//!   use dedicated typed scalar ops (`StaticUnary`, `StaticBinary`,
//!   `StaticCompare`, `StaticCast`), OOP type/allocation ops (`CheckCast`,
//!   `StaticInstanceOf`, `LoadType`, `NewObject`, `NewArray`, `ArrayLen`),
//!   typed field/element memory ops (`LoadField`, `StoreField`,
//!   `LoadStaticField`, `StoreStaticField`, `LoadElem`, `StoreElem`),
//!   direct/virtual dispatch (`CallStatic`, `CallVirt`), and `ets.*` runtime /
//!   stackless async ops (`EtsLoadByName`, `EtsStoreByName`, `EtsCallByName`,
//!   `EtsNullCheck`, `EtsEquals`, `EtsTypeOf`, `EtsIsTrue`, `EtsNullValue`,
//!   `EtsIsNullValue`, `EtsAsyncOp`).
//!
//! Every consumer (passes, verifier, analyses, lowerers) compiles against the
//! exhaustive single-point visitors and queries (`Op::for_each_operand[_mut]`,
//! `Op::for_each_{const_id,func_id,class_id,field_ref,sym,block_target}[_mut]`,
//! `Op::effects`, `Op::effects_in`, `Op::has_result`, `Op::is_terminator`,
//! `Op::arity`, `Op::{coroutine_object, coroutine_payload, coroutine_transfer, async_settlement}`)
//! rather than hand-maintained opcode subsets.

mod display;
mod static_ops;

pub use static_ops::{
    EtsAsyncKind, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticElemTy, StaticScalarTy, StaticUnOp,
};

use crate::consts::{ConstPool, ConstView, LitMethodKind};
use crate::function::{Edge, EdgeKind, ValueDef};
use crate::id::{BlockId, ClassId, ConstId, FieldId, FuncId, Sym, ValueId};
use crate::module::{FunctionKind, Module};
use crate::ty::{DynPrim, StaticTy, Ty};

/// Per-member attribute payloads of a class member buffer (B2 —
/// `defineclasswithbuffer`'s literal array), one entry per buffer member
/// in buffer order.
///
/// Vendor grounding (arkcompiler_ets_runtime-master):
///
/// - **Placement** (`is_static`): the buffer's collapsed runtime array is
///   `[name0, value0, …, nameK, valueK, i32 nonStaticNum]` — "non static
///   properties number is hidden in the last index of Literal buffer"
///   (`ecmascript/jspandafile/class_info_extractor.cpp:36-42`,
///   `ClassInfoExtractor::BuildClassInfoExtractorFromLiteral`). The first
///   `nonStaticNum` (name, value) pairs are INSTANCE members; the rest
///   install on the class object (static) —
///   `class_info_extractor.cpp:78`
///   (`staticNum = (valueLength) / 2 - nonStaticNum`) and the static
///   range's `extractBegin = nonStaticNum * 2`.
/// - **Callable kind** (`kind`): the buffer entry's method-kind literal
///   tag (`METHOD`/`GETTER`/`SETTER`/`GENERATORMETHOD`/
///   `ASYNCGENERATORMETHOD`, `libpandafile/literal_data_accessor.h:33-59`)
///   sets the materialized function's `FunctionKind` when the following
///   `METHODAFFILIATE` entry materializes it
///   (`ecmascript/jspandafile/literal_data_extractor.cpp:588-624`,
///   `LiteralDataExtractor::DefineFunctionTemplate`).
///
/// Derived at lift from the same literal array [`DefineClassData::members`]
/// pools — a semantic PROJECTION, never extra container bytes: ABC raw-buffer
/// lowering (`erek-abc-ir`) ignores `MemberAttrs` and re-emits the pooled
/// literal buffer verbatim so byte fidelity is unaffected, whereas semantic
/// class projections ([`DefineClassData::try_for_each_member`]) and
/// cross-format lowerers (`erek-hbc-ir`) treat `MemberAttrs` as authoritative
/// when present.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MemberAttrs {
    /// `true` when the member installs on the class object (static
    /// placement — its pair index is at-or-past the buffer's trailing
    /// `nonStaticNum` count); `false` for prototype (instance) members.
    pub is_static: bool,
    /// The callable kind from the buffer entry's method-kind tag
    /// (`Function`, `Getter`, `Setter`, `Generator`, `AsyncGenerator`).
    pub kind: FunctionKind,
}

/// Shared payload for [`Op::DefineClass`] and [`Op::DefineSendableClass`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DefineClassData {
    /// The constructor in the module's function table.
    pub ctor: FuncId,
    /// The heritage (`extends`) expression value, when present.
    pub heritage: Option<ValueId>,
    /// The member-buffer constant (`Const::ArrayLiteral` / `Const::ObjectLiteral`).
    pub members: ConstId,
    /// Per-member attribute payloads decoded from the buffer.
    pub member_attrs: Vec<MemberAttrs>,
    /// The class constructor's `.length` operand.
    pub count: u16,
}

/// Decoded value of a logical `(key, value)` entry in a [`DefineClassData`] member buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClassMemberValue {
    /// Callable method, getter, setter, generator, or async-generator member.
    Method {
        /// Target function in [`Module::functions`].
        func: FuncId,
        /// Effective callable kind (`member_attrs[pair_index].kind` when present,
        /// else derived from `lit_kind` and `module.func(func).kind`).
        kind: FunctionKind,
        /// Raw literal tag carried by [`ConstView::MethodRef`].
        lit_kind: LitMethodKind,
        /// Optional `.length` affiliate from an immediately-following [`ConstView::MethodAffiliate`].
        affiliate: Option<u16>,
    },
    /// Non-method constant property or accessor placeholder (`ConstId` of the value slot).
    Value(ConstId),
}

/// Projected semantic member `(key, value)` of a [`DefineClassData`] buffer across
/// both Panda `ArrayLiteral` (with `MethodAffiliate`, trailing `nonStaticNum`, and
/// sendable trailing layout array) and semantic `ObjectLiteral` representations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClassMember {
    /// 0-based logical `(key, value)` pair index in the class buffer.
    pub pair_index: usize,
    /// Raw key [`ConstId`].
    pub key: ConstId,
    /// Resolved symbol when `key` is [`ConstView::String`].
    pub key_sym: Option<Sym>,
    /// Decoded method or constant value payload.
    pub value: ClassMemberValue,
    /// `true` when installed on the class constructor (`static`), `false` on `.prototype`.
    pub is_static: bool,
}

impl ClassMember {
    /// Project this member as a [`ClassMethodMember`] when [`Self::value`] is
    /// [`ClassMemberValue::Method`], or `None` for [`ClassMemberValue::Value`].
    #[must_use]
    #[inline]
    pub const fn as_method(&self) -> Option<ClassMethodMember> {
        match self.value {
            ClassMemberValue::Method {
                func,
                kind,
                lit_kind,
                affiliate,
            } => Some(ClassMethodMember {
                pair_index: self.pair_index,
                key: self.key,
                key_sym: self.key_sym,
                func,
                kind,
                lit_kind,
                affiliate,
                is_static: self.is_static,
            }),
            ClassMemberValue::Value(_) => None,
        }
    }
}

/// Method-only projection of a [`ClassMember`] whose value is [`ClassMemberValue::Method`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClassMethodMember {
    /// 0-based logical `(key, value)` pair index in the class buffer (including any
    /// preceding non-method data pairs so `member_attrs` and `nonStaticNum` stay aligned).
    pub pair_index: usize,
    /// Raw key [`ConstId`].
    pub key: ConstId,
    /// Resolved symbol when `key` is [`ConstView::String`].
    pub key_sym: Option<Sym>,
    /// Target function in [`Module::functions`].
    pub func: FuncId,
    /// Effective callable kind.
    pub kind: FunctionKind,
    /// Raw literal tag carried by [`ConstView::MethodRef`].
    pub lit_kind: LitMethodKind,
    /// Optional `.length` affiliate from an immediately-following [`ConstView::MethodAffiliate`].
    pub affiliate: Option<u16>,
    /// `true` when installed on the class constructor (`static`), `false` on `.prototype`.
    pub is_static: bool,
}

impl ClassMethodMember {
    /// `true` when this method member's effective [`Self::kind`] is [`FunctionKind::Getter`].
    #[must_use]
    #[inline]
    pub const fn is_getter(&self) -> bool {
        matches!(self.kind, FunctionKind::Getter)
    }

    /// `true` when this method member's effective [`Self::kind`] is [`FunctionKind::Setter`].
    #[must_use]
    #[inline]
    pub const fn is_setter(&self) -> bool {
        matches!(self.kind, FunctionKind::Setter)
    }

    /// `true` when this method member is a getter or setter accessor
    /// ([`FunctionKind::Getter`] or [`FunctionKind::Setter`]).
    #[must_use]
    #[inline]
    pub const fn is_accessor(&self) -> bool {
        matches!(self.kind, FunctionKind::Getter | FunctionKind::Setter)
    }
}

struct RawArrayPair {
    pair_index: usize,
    key: ConstId,
    val: ConstId,
    method: Option<(FuncId, LitMethodKind, Option<u16>)>,
}

struct ArrayMemberCursor<'a> {
    consts: &'a ConstPool,
    items: &'a [ConstId],
    idx: usize,
    pair_index: usize,
    saw_stray_affiliate: bool,
    unconsumed_tail: Option<ConstId>,
}

impl<'a> ArrayMemberCursor<'a> {
    #[inline]
    const fn new(consts: &'a ConstPool, items: &'a [ConstId]) -> Self {
        Self {
            consts,
            items,
            idx: 0,
            pair_index: 0,
            saw_stray_affiliate: false,
            unconsumed_tail: None,
        }
    }

    fn next_pair(&mut self) -> Option<RawArrayPair> {
        while self.idx < self.items.len() {
            if matches!(
                self.consts.get(self.items[self.idx]),
                Some(ConstView::MethodAffiliate(_))
            ) {
                self.saw_stray_affiliate = true;
                self.idx += 1;
                continue;
            }
            if self.idx + 1 >= self.items.len() {
                self.unconsumed_tail = Some(self.items[self.idx]);
                self.idx = self.items.len();
                return None;
            }
            let key_cid = self.items[self.idx];
            let val_cid = self.items[self.idx + 1];
            if matches!(
                self.consts.get(val_cid),
                Some(ConstView::MethodAffiliate(_))
            ) {
                self.saw_stray_affiliate = true;
                self.idx += 2;
                continue;
            }
            let cur_pair_index = self.pair_index;
            self.pair_index += 1;
            if let Some(ConstView::MethodRef {
                func,
                kind: lit_kind,
            }) = self.consts.get(val_cid)
            {
                let affiliate = match self
                    .items
                    .get(self.idx + 2)
                    .and_then(|&cid| self.consts.get(cid))
                {
                    Some(ConstView::MethodAffiliate(aff)) => {
                        self.idx += 3;
                        Some(aff)
                    }
                    _ => {
                        self.idx += 2;
                        None
                    }
                };
                return Some(RawArrayPair {
                    pair_index: cur_pair_index,
                    key: key_cid,
                    val: val_cid,
                    method: Some((func, lit_kind, affiliate)),
                });
            }
            self.idx += 2;
            return Some(RawArrayPair {
                pair_index: cur_pair_index,
                key: key_cid,
                val: val_cid,
                method: None,
            });
        }
        None
    }
}

fn decode_non_static_count(view: Option<ConstView<'_>>, pair_count: usize) -> Option<usize> {
    match view? {
        ConstView::Int32(v) => {
            let s = v as i32;
            (s >= 0).then_some(s as usize).filter(|&c| c <= pair_count)
        }
        ConstView::Int64(v) => (v >= 0)
            .then(|| usize::try_from(v).ok())
            .flatten()
            .filter(|&c| c <= pair_count),
        ConstView::UInt64(v) => usize::try_from(v).ok().filter(|&c| c <= pair_count),
        ConstView::Number(bits) => {
            let f = f64::from_bits(bits);
            if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= (pair_count as f64) {
                Some(f as usize).filter(|&c| c <= pair_count)
            } else {
                None
            }
        }
        _ => None,
    }
}

impl DefineClassData {
    #[inline]
    fn build_class_member(
        &self,
        module: &Module,
        pair_index: usize,
        key: ConstId,
        val: ConstId,
        method: Option<(FuncId, LitMethodKind, Option<u16>)>,
        trailing_non_static: Option<usize>,
    ) -> ClassMember {
        let key_sym = match module.consts.get(key) {
            Some(ConstView::String(s)) => Some(s),
            _ => None,
        };
        let attr = self.member_attrs.get(pair_index);
        let is_static = match attr {
            Some(a) => a.is_static,
            None => trailing_non_static.is_some_and(|ns| pair_index >= ns),
        };
        let value = match method {
            Some((func, lit_kind, affiliate)) => {
                let kind = match attr {
                    Some(a) => a.kind,
                    None => match lit_kind {
                        LitMethodKind::Getter => FunctionKind::Getter,
                        LitMethodKind::Setter => FunctionKind::Setter,
                        LitMethodKind::GeneratorMethod => FunctionKind::Generator,
                        LitMethodKind::AsyncGeneratorMethod => FunctionKind::AsyncGenerator,
                        LitMethodKind::Method => module
                            .func(func)
                            .map_or(FunctionKind::Function, |fd| fd.kind),
                    },
                };
                ClassMemberValue::Method {
                    func,
                    kind,
                    lit_kind,
                    affiliate,
                }
            }
            None => ClassMemberValue::Value(val),
        };
        ClassMember {
            pair_index,
            key,
            key_sym,
            value,
            is_static,
        }
    }

    /// Fallibly project each logical `(key, value)` [`ClassMember`] from [`Self::members`]
    /// across both Panda `ArrayLiteral` (with `MethodAffiliate`, trailing `nonStaticNum`,
    /// and sendable trailing field-layout strip when `is_sendable` is `true`) and semantic
    /// `ObjectLiteral` representations, with zero heap allocation and zero recursion.
    ///
    /// # Edge Cases & Malformed-Buffer Fallback
    ///
    /// - **Non-member-shape roots**: missing/out-of-bounds roots, scalars,
    ///   [`ConstView::AccessorPlaceholder`], and [`ConstView::TypedArrayLiteral`]
    ///   roots terminate cleanly and emit `0` members (`Ok(())`).
    /// - **Authoritative [`Self::member_attrs`]**: when `self.member_attrs.get(pair_index)`
    ///   is present, its `is_static` placement and callable `kind` take precedence.
    /// - **Malformed tails & stray [`ConstView::MethodAffiliate`] entries**:
    ///   on `ArrayLiteral` buffers, any stray or repeated `MethodAffiliate` (in a
    ///   key slot, in a value slot, after a non-method value, or trailing) is
    ///   skipped without shifting subsequent pair alignment and invalidates
    ///   trailing `nonStaticNum` count inference (as do negative, non-integral,
    ///   `NaN`/`Inf`, non-numeric, or `> pair_count` tail constants), causing
    ///   uncovered pairs without `member_attrs` to fall back to instance placement
    ///   (`is_static = false`).
    pub fn try_for_each_member<E, F>(
        &self,
        module: &Module,
        is_sendable: bool,
        mut f: F,
    ) -> Result<(), E>
    where
        F: FnMut(ClassMember) -> Result<(), E>,
    {
        match module.consts.get(self.members) {
            Some(ConstView::ObjectLiteral(entries)) => {
                for (pair_index, entry) in entries.iter().enumerate() {
                    let method = match module.consts.get(entry.value) {
                        Some(ConstView::MethodRef {
                            func,
                            kind: lit_kind,
                        }) => Some((func, lit_kind, None)),
                        _ => None,
                    };
                    f(self.build_class_member(
                        module,
                        pair_index,
                        entry.key,
                        entry.value,
                        method,
                        None,
                    ))?;
                }
                Ok(())
            }
            Some(ConstView::ArrayLiteral(raw_items)) => {
                let items = if is_sendable
                    && raw_items.last().is_some_and(|&last_cid| {
                        matches!(
                            module.consts.get(last_cid),
                            Some(ConstView::ArrayLiteral(_))
                        )
                    }) {
                    &raw_items[..raw_items.len() - 1]
                } else {
                    raw_items
                };

                let mut pass1 = ArrayMemberCursor::new(&module.consts, items);
                while pass1.next_pair().is_some() {}
                let trailing_non_static = if !pass1.saw_stray_affiliate
                    && let Some(tail_cid) = pass1.unconsumed_tail
                {
                    decode_non_static_count(module.consts.get(tail_cid), pass1.pair_index)
                } else {
                    None
                };

                let mut pass2 = ArrayMemberCursor::new(&module.consts, items);
                while let Some(raw) = pass2.next_pair() {
                    f(self.build_class_member(
                        module,
                        raw.pair_index,
                        raw.key,
                        raw.val,
                        raw.method,
                        trailing_non_static,
                    ))?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Visit each projected semantic [`ClassMember`] in [`Self::members`] without heap allocation.
    #[inline]
    pub fn for_each_member<F: FnMut(ClassMember)>(
        &self,
        module: &Module,
        is_sendable: bool,
        mut f: F,
    ) {
        let _ = self.try_for_each_member(module, is_sendable, |member| {
            f(member);
            Ok::<(), std::convert::Infallible>(())
        });
    }

    /// Fallibly visit each callable [`ClassMethodMember`] in [`Self::members`] without heap allocation.
    #[inline]
    pub fn try_for_each_method_member<E, F>(
        &self,
        module: &Module,
        is_sendable: bool,
        mut f: F,
    ) -> Result<(), E>
    where
        F: FnMut(ClassMethodMember) -> Result<(), E>,
    {
        self.try_for_each_member(module, is_sendable, |member| {
            if let Some(method) = member.as_method() {
                f(method)?;
            }
            Ok(())
        })
    }

    /// Visit each callable [`ClassMethodMember`] in [`Self::members`] without heap allocation.
    #[inline]
    pub fn for_each_method_member<F: FnMut(ClassMethodMember)>(
        &self,
        module: &Module,
        is_sendable: bool,
        mut f: F,
    ) {
        let _ = self.try_for_each_method_member(module, is_sendable, |method| {
            f(method);
            Ok::<(), std::convert::Infallible>(())
        });
    }
}

/// Dynamic ECMAScript binary arithmetic/bitwise operator kind for
/// [`Op::BinaryOp`]. Fixed-width static arithmetic under
/// [`crate::Dialect::StaticArkTS`] uses [`Op::StaticBinary`] with
/// [`StaticBinOp`] instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    /// `+`.
    Add,
    /// `-`.
    Sub,
    /// `*`.
    Mul,
    /// `/`.
    Div,
    /// `%`.
    Mod,
    /// `**`.
    Exp,
    /// `<<`.
    Shl,
    /// `>>>` (zero-fill).
    Shr,
    /// `>>` (sign-propagating).
    Ashr,
    /// `&`.
    BitAnd,
    /// `|`.
    BitOr,
    /// `^`.
    BitXor,
}

/// Unary operator kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnOp {
    /// Numeric negation.
    Minus,
    /// `~`.
    BitNot,
    /// `!`.
    LogicalNot,
    /// `++`.
    Inc,
    /// `--`.
    Dec,
    /// `typeof`.
    TypeOf,
    /// ToNumber coercion.
    ToNumber,
    /// ToNumeric coercion.
    ToNumeric,
    /// `ToPropertyKey` coercion (`callruntime.topropertykey`, `#55`).
    ToPropertyKey,
    /// `void x`.
    Void,
    /// ToBoolean truth test.
    IsTrue,
    /// ToBoolean falsity test.
    IsFalse,
    /// ArkCompiler raw `jeqz` predicate (`interpreter-inl.cpp:1130-1131`):
    /// evaluates to `true` iff operand is `false` or numeric `±0`
    /// (`int == 0 || double == 0.0`); evaluates to `false` for `null`,
    /// `undefined`, `""`, `NaN`, strings, and objects (`#61` `R3-X1`).
    JumpEqz,
    /// ArkCompiler raw `jnez` predicate (`interpreter-inl.cpp:1178-1179`):
    /// evaluates to `true` iff operand is `true` or a non-zero number
    /// (`int != 0 || double != 0.0`, which is **`true` for `NaN`**); evaluates
    /// to `false` for `null`, `undefined`, strings, and objects (`#61` `R3-X1`).
    JumpNez,
}

impl UnOp {
    /// `true` when this unary operator always produces a boolean result.
    #[inline]
    #[must_use]
    pub const fn is_boolean_result(self) -> bool {
        matches!(
            self,
            Self::LogicalNot | Self::IsTrue | Self::IsFalse | Self::JumpEqz | Self::JumpNez
        )
    }
}

/// Comparison operator kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    /// `==`.
    Eq,
    /// `!=`.
    NotEq,
    /// `===`.
    StrictEq,
    /// `!==`.
    StrictNotEq,
    /// `<`.
    Less,
    /// `<=`.
    LessEq,
    /// `>`.
    Greater,
    /// `>=`.
    GreaterEq,
    /// `in`.
    In,
    /// `instanceof`.
    InstanceOf,
}

/// Kind of a module-variable load ([`Op::LoadModuleVar`]).
///
/// ArkCompiler separates local module export slots (`ldlocalmodulevar`),
/// eagerly-evaluated external import bindings (`ldexternalmodulevar`),
/// lazily-evaluated external import bindings (`callruntime.ldlazymodulevar`,
/// which triggers target-module evaluation on first read), and their sendable
/// counterparts into distinct index spaces and runtime paths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ModuleVarKind {
    /// Local export slot of the current module (`ldlocalmodulevar` /
    /// `wide.ldlocalmodulevar`).
    #[default]
    Local,
    /// Imported binding from an eagerly-evaluated external module
    /// (`ldexternalmodulevar` / `wide.ldexternalmodulevar`).
    External,
    /// Imported binding from an `import lazy` module
    /// (`callruntime.ldlazymodulevar` / `callruntime.wideldlazymodulevar`);
    /// triggers lazy module evaluation on first read.
    Lazy,
    /// Sendable local module export slot
    /// (`callruntime.ldsendablelocalmodulevar` /
    /// `callruntime.wideldsendablelocalmodulevar`).
    SendableLocal,
    /// Sendable external module import binding
    /// (`callruntime.ldsendableexternalmodulevar` /
    /// `callruntime.wideldsendableexternalmodulevar`).
    SendableExternal,
    /// Sendable `import lazy` binding
    /// (`callruntime.ldlazysendablemodulevar` /
    /// `callruntime.wideldlazysendablemodulevar`).
    LazySendable,
    /// Sendable class lexical/module slot (`callruntime.ldsendableclass`).
    SendableClass,
}

impl ModuleVarKind {
    /// `true` when the slot belongs to the current module's own local export
    /// table (`Local`, `SendableLocal`, or `SendableClass`), i.e. the 0-based
    /// local export slot space written by [`Op::StoreModuleVar`] rather than
    /// `ImportDecl::Regular` (`#82`).
    #[must_use]
    pub const fn is_local(self) -> bool {
        matches!(
            self,
            Self::Local | Self::SendableLocal | Self::SendableClass
        )
    }

    /// `true` when reading the binding may trigger lazy module evaluation
    /// (`Lazy` or `LazySendable`).
    #[must_use]
    pub const fn is_lazy(self) -> bool {
        matches!(self, Self::Lazy | Self::LazySendable)
    }
}

/// Lexical environment flavor (`#55` `R3-D1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LexEnvKind {
    /// Ordinary ECMAScript lexical environment (`newlexenv`, `ldlexvar`, `stlexvar`).
    #[default]
    Plain,
    /// Sendable shared lexical environment (`callruntime.newsendableenv`,
    /// `callruntime.ldsendablevar`, `callruntime.stsendablevar`).
    Sendable,
    /// Hot-reload patch lexical slot (`ldpatchvar`, `stpatchvar`; `level == 0`).
    Patch,
}

/// Base lexical environment for scope creation, environment traversal, lexical
/// slot access, and closure environment capture (`#107`, `ADR-26`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EnvBase {
    /// Resolve relative to the current active lexical environment stack slot of
    /// the executing frame.
    #[default]
    Current,
    /// Resolve relative to an explicit SSA environment value.
    Value(ValueId),
}

impl EnvBase {
    /// Return `Some(v)` for [`Self::Value`], or `None` for [`Self::Current`].
    #[must_use]
    #[inline]
    pub const fn as_value(self) -> Option<ValueId> {
        match self {
            Self::Current => None,
            Self::Value(v) => Some(v),
        }
    }

    /// Visit the SSA [`ValueId`] carried by [`Self::Value`], if present.
    #[inline]
    pub fn for_each_operand<F: FnMut(ValueId)>(self, mut f: F) {
        if let Self::Value(v) = self {
            f(v);
        }
    }

    /// Mutably visit the SSA [`ValueId`] carried by [`Self::Value`], if present.
    #[inline]
    pub fn for_each_operand_mut<'a, F: FnMut(&'a mut ValueId)>(&'a mut self, mut f: F) {
        if let Self::Value(v) = self {
            f(v);
        }
    }
}

/// Explicit lexical capture `(name, value)` carried by [`Op::DefineFunc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Capture {
    /// Captured binding symbol.
    pub name: Sym,
    /// Captured SSA value.
    pub value: ValueId,
}

impl Capture {
    /// Construct an explicit lexical [`Capture`] of `(name, value)`.
    #[must_use]
    #[inline]
    pub const fn new(name: Sym, value: ValueId) -> Self {
        Self { name, value }
    }
}

/// Incoming CFG edge and SSA value of an [`Op::Phi`] node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PhiInput {
    /// Incoming CFG edge (`{ from: BlockId, kind: EdgeKind }`).
    pub edge: Edge,
    /// SSA value flowing along `edge`.
    pub value: ValueId,
}

impl PhiInput {
    /// Construct a [`PhiInput`] for an explicit incoming CFG [`Edge`] and SSA [`ValueId`].
    #[must_use]
    #[inline]
    pub const fn new(edge: Edge, value: ValueId) -> Self {
        Self { edge, value }
    }

    /// Construct a [`PhiInput`] along an [`EdgeKind::Normal`] edge from `from`.
    #[must_use]
    #[inline]
    pub const fn normal(from: BlockId, value: ValueId) -> Self {
        Self {
            edge: Edge {
                from,
                kind: EdgeKind::Normal,
            },
            value,
        }
    }

    /// Construct a [`PhiInput`] along an [`EdgeKind::Exceptional`] edge from `from`.
    #[must_use]
    #[inline]
    pub const fn exceptional(from: BlockId, value: ValueId) -> Self {
        Self {
            edge: Edge {
                from,
                kind: EdgeKind::Exceptional,
            },
            value,
        }
    }
}

/// Single `case` arm of an [`Op::Switch`] (`===` match against `value` jumping to `target`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SwitchCase {
    /// Pooled scalar case constant tested via strict equality (`===`).
    pub value: ConstId,
    /// Destination basic block when `discriminant === value`.
    pub target: BlockId,
}

impl SwitchCase {
    /// Construct a [`SwitchCase`] arm matching `value` and branching to `target`.
    #[must_use]
    #[inline]
    pub const fn new(value: ConstId, target: BlockId) -> Self {
        Self { value, target }
    }
}

/// Payload for [`Op::Switch`], boxed so `size_of::<Op>() <= 40` bytes (`#107`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SwitchData {
    /// Switched-on SSA value.
    pub discriminant: ValueId,
    /// Ordered `(value, target)` [`SwitchCase`] arms evaluated by strict equality (`===`).
    pub cases: Vec<SwitchCase>,
    /// Fallback target block taken when no case matches.
    pub default_dest: BlockId,
}

/// Own-property / field definition flavor (`#55` `R3-D1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OwnStoreKind {
    /// Standard own-property store (`stownbyname` / `stownbyvalue` / `stownbyindex`).
    #[default]
    OwnProp,
    /// Own-property store setting anonymous function `.name`
    /// (`stownbynamewithnameset` / `stownbyvaluewithnameset`).
    OwnPropWithNameSet,
    /// Class public field definition (`definefieldbyname` /
    /// `callruntime.definefieldbyvalue` / `callruntime.definefieldbyindex`).
    ClassField,
    /// `Object.defineProperty`-style own-property definition (`definepropertybyname`).
    DefineProperty,
}

/// Call kind — the call-binding table ([`crate::frame::FrameSlots`], where
/// `H = slots.implicit_count()` is the
/// callee's leading implicit slot count — `H = 3` under
/// [`crate::Dialect::DynamicEcma`] `0xF` default, `H = 0` on
/// [`crate::Dialect::StaticArkTS`] `static` methods, `H = 1` on
/// [`crate::Dialect::StaticArkTS`] instance methods/constructors; `D6`):
///
/// | kind | `this` slot | `new.target` slot | formals |
/// |------|-------------|-------------------|---------|
/// | `Direct` | `call.this` | `undefined` | `args → params[H..]` |
/// | `Dynamic` | `call.this` when `Some` (`callthis*`), else computed at callee entry (`callarg*`/`callrange`) | `undefined` | `args → params[H..]` |
/// | `Apply` | `call.this` (explicit receiver) | `undefined` | SPREAD of `args[0]` |
/// | `Super` | inherited from enclosing ctor | inherited | `args → params[H..]` |
/// | `SuperArrow` | inherited from enclosing ctor | inherited | `args → params[H..]` (`callee` explicit from `acc`) |
/// | `SuperSpread` | inherited from enclosing ctor | inherited | SPREAD of `args[0]` |
/// | `SuperForwardAllArgs` | inherited | inherited | ALL own args (forwarded) |
/// | `New` | fresh object from `callee.prototype` | callee itself | `args → params[H..]` |
/// | `NewSpread` | fresh object from `callee.prototype` | callee itself | SPREAD of `args[0]` |
/// | `ClassInit` | `call.this` (explicit receiver) | `undefined` | `[]` (0 args) |
///
/// The result is the callee's return value; a throw inside the callee
/// flows to the caller's exceptional edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CallKind {
    /// A statically resolved callee with an explicit `this`.
    Direct,
    /// A dynamically computed callee: when `Call::this` is `Some(receiver)`
    /// (`callthis*`), that explicit receiver is passed in the `this` slot;
    /// when `Call::this` is `None` (`callarg*` / `callrange`), `this` is
    /// computed at callee entry (`undefined` in strict mode, global object in
    /// sloppy mode).
    Dynamic,
    /// `func.apply(this, argsArray)` — vendor `apply imm, v_this, v_args`
    /// (`isa.yaml:1104`, the func in the acc): the receiver is explicit and
    /// the single argument is an ARRAY spread over the formal parameters.
    Apply,
    /// A `super(...)` call in a constructor with EXPLICIT arguments and the
    /// enclosing constructor in `callee` (vendor `supercallthisrange`).
    Super,
    /// A `super(...)` call inside an arrow function in a constructor where
    /// `callee` is the explicit super constructor from `acc` and `Call::this`
    /// is `None` (vendor `supercallarrowrange`, `#55`).
    SuperArrow,
    /// A `super(...args)` call spreading an argument ARRAY into the super
    /// constructor — vendor `supercallspread imm, v_args` (`isa.yaml`).
    /// `Call::this` is `None` (inherited) and `Call::args` is `[array]`.
    SuperSpread,
    /// Vendor `callruntime.supercallforwardallargs v_this` (`isa.yaml`): a
    /// default derived constructor forwarding ALL of its own arguments to
    /// the super constructor (`Call::this` is `None` and `Call::args` is `[this]`).
    SuperForwardAllArgs,
    /// `new callee(args...)` (`newobjrange` / `wide.newobjrange`).
    New,
    /// `new callee(...argsArray)` (`newobjapply` / `wide.newobjapply`, `#55`):
    /// `Call::this` is `None` and `Call::args` is `[array]`.
    NewSpread,
    /// Class field-initializer invocation (`callruntime.callinit`, `#55`):
    /// `Call::this` is `Some(receiver)` and `Call::args` is `[]`.
    ClassInit,
}

/// Which `this`-binding check [`Op::ThrowIfSuperNotCalled`] performs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SuperCheck {
    /// TDZ guard: a derived constructor must call `super()` before using
    /// `this`.
    NotCalled,
    /// Re-bind guard: `super()` may not re-bind `this`.
    Rebind,
}

/// Property key for [`Op::TestProp`] (T2: named / index / dynamic access
/// are always distinguishable).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PropKey {
    /// A statically known property name.
    Name(Sym),
    /// An integer index operand (constant-index detection is a def-chain
    /// query for the analysis layer).
    Index(ValueId),
    /// A computed key operand.
    Dynamic(ValueId),
}

/// Property key for super-property access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SuperKey {
    /// A statically known property name.
    Name(Sym),
    /// A computed key operand.
    Dynamic(ValueId),
}

/// Declared operand arity of an op — the taxonomy's arity table, checked
/// by the verifier against [`Op::operands`] as a drift guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arity {
    /// Exactly this many SSA operands.
    Exact(usize),
    /// Operand count varies with the payload (`Call` args, `Phi` entries,
    /// `DefineFunc` captures, optional operands, key enums).
    Variadic,
}

/// Generator / async-generator resumption mode returned by [`Op::GetResumeMode`]
/// (`GeneratorResumeMode` in `arkcompiler_ets_runtime`; `#100`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResumeMode {
    /// `.return(value)` resumption (`0`).
    Return = 0,
    /// `.throw(error)` resumption (`1`).
    Throw = 1,
    /// `.next(value)` resumption (`2`).
    Next = 2,
}

impl ResumeMode {
    /// Decode an ArkCompiler integer resume-mode tag (`0..=2`).
    #[must_use]
    #[inline]
    pub const fn from_code(code: i64) -> Option<Self> {
        match code {
            0 => Some(Self::Return),
            1 => Some(Self::Throw),
            2 => Some(Self::Next),
            _ => None,
        }
    }

    /// Numeric resume-mode code (`0`, `1`, or `2`).
    #[must_use]
    #[inline]
    pub const fn code(self) -> i64 {
        self as i64
    }
}

/// Semantic kind of a coroutine/generator value transfer (`#100`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoroutinePayloadKind {
    /// [`Op::AsyncResolve`]: resolve an async function's promise.
    AsyncResolve,
    /// [`Op::AsyncReject`]: reject an async function's promise.
    AsyncReject,
    /// [`Op::AsyncGeneratorResolve`]: resolve an async generator step.
    AsyncGeneratorResolve,
    /// [`Op::AsyncGeneratorReject`]: reject an async generator step.
    AsyncGeneratorReject,
    /// [`Op::SuspendGenerator`]: `yield` suspension payload.
    Suspend,
    /// [`Op::Await`] or [`Op::AwaitUncaught`]: awaited operand payload.
    Await,
}

/// Structured `(kind, handle, payload)` descriptor returned by [`Op::coroutine_transfer`] (`#100`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoroutineTransfer {
    /// Semantic transfer flavor (`AsyncResolve`, `AsyncReject`, `AsyncGeneratorResolve`,
    /// `AsyncGeneratorReject`, `Suspend`, or `Await`).
    pub kind: CoroutinePayloadKind,
    /// Coroutine or generator state handle (`None` for handle-less [`Op::Await`],
    /// `Some(funcobj | genobj)` otherwise).
    pub handle: Option<ValueId>,
    /// Transferred semantic data payload (never `funcobj`, `genobj`, or `done`).
    pub payload: ValueId,
}

/// Structured role-separated view of an async function or async generator
/// settlement op ([`Op::async_settlement`]; `#100`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AsyncSettlement {
    /// Settlement flavor (`AsyncResolve`, `AsyncReject`, `AsyncGeneratorResolve`,
    /// or `AsyncGeneratorReject`).
    pub kind: CoroutinePayloadKind,
    /// Coroutine handle (`funcobj` or `genobj`), never the settled payload.
    pub handle: ValueId,
    /// Settled resolution value or rejection reason (`value`).
    pub payload: ValueId,
    /// Explicit `done` flag operand (`Some(done)` on [`Op::AsyncGeneratorResolve`],
    /// `None` otherwise).
    pub done: Option<ValueId>,
    /// `true` for rejection (`AsyncReject`, `AsyncGeneratorReject`).
    pub is_reject: bool,
    /// `true` for async-generator step settlement (`AsyncGeneratorResolve`,
    /// `AsyncGeneratorReject`).
    pub is_generator: bool,
}

/// The closed op enum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    // ── Compute ────────────────────────────────────────────────────────
    /// Binary arithmetic/bitwise op (`lhs OP rhs`, left-to-right evaluation order).
    BinaryOp {
        /// The operator.
        op: BinOp,
        /// Left-hand side operand (evaluated first; dividend for `Div`/`Mod`).
        lhs: ValueId,
        /// Right-hand side operand (evaluated second; divisor for `Div`/`Mod`).
        rhs: ValueId,
    },
    /// Unary op.
    UnaryOp {
        /// The operator.
        op: UnOp,
        /// The operand.
        operand: ValueId,
    },
    /// Comparison (`lhs OP rhs`, left-to-right evaluation order).
    Compare {
        /// The operator.
        op: CmpOp,
        /// Left-hand side operand.
        lhs: ValueId,
        /// Right-hand side operand.
        rhs: ValueId,
    },
    /// Pure value copy (sign extension is `Mov` + the result's `Ty`).
    Mov {
        /// The source value.
        src: ValueId,
    },
    /// Load a constant from the module pool.
    LoadConst(ConstId),

    // ── Objects / arrays ───────────────────────────────────────────────
    /// Allocate an object with a literal shape (T7; the
    /// [`InstId`](crate::id::InstId) of the instruction is the
    /// allocation-site identity).
    AllocObject {
        /// The object-literal shape constant.
        shape: ConstId,
    },
    /// Allocate an array (T7). `shape: None` is the empty array
    /// (`createemptyarray`); `Some(shape)` is an array with a literal
    /// shape (`createarraywithbuffer` — the literal array as a pooled
    /// shape). The object/array tag is OPCODE-carried (`N59`): it is not
    /// recoverable from the flat literal-buffer content, so
    /// it must come from the op, mirroring [`Op::AllocObject`]'s treatment.
    AllocArray {
        /// The array-literal shape constant, when present.
        shape: Option<ConstId>,
    },
    /// Allocate a RegExp (T7).
    AllocRegExp {
        /// The pattern source.
        pattern: Sym,
        /// Flag bits.
        flags: u32,
    },
    /// Allocate a closure from a [`Op::DefineFunc`] result (T7).
    AllocClosure {
        /// The `DefineFunc` result value (carries body + capture flow).
        func: ValueId,
    },
    /// Named property load: `object.name` (T2).
    LoadProp {
        /// The receiver object.
        object: ValueId,
        /// The property name.
        name: Sym,
    },
    /// Named property store: `object.name = value`.
    StoreProp {
        /// The receiver object.
        object: ValueId,
        /// The property name.
        name: Sym,
        /// The stored value.
        value: ValueId,
    },
    /// Integer-indexed element access: `object[index]` (`T2`).
    LoadPropIdx {
        /// The receiver object.
        object: ValueId,
        /// The index.
        index: ValueId,
    },
    /// Integer-indexed element store.
    StorePropIdx {
        /// The receiver object.
        object: ValueId,
        /// The index.
        index: ValueId,
        /// The stored value.
        value: ValueId,
    },
    /// Computed-key property access: `object[key]`.
    LoadPropDyn {
        /// The receiver object.
        object: ValueId,
        /// The computed key.
        key: ValueId,
    },
    /// Computed-key property store.
    StorePropDyn {
        /// The receiver object.
        object: ValueId,
        /// The computed key.
        key: ValueId,
        /// The stored value.
        value: ValueId,
    },
    /// Named OWN-property store: define `object.name = value` as an own
    /// property (vendor `stownbyname`(+withnameset)/`definefieldbyname`/
    /// `definepropertybyname`) — CreateDataProperty/DefineField
    /// semantics: NO setters, NO prototype-chain walk, unlike
    /// [`Op::StoreProp`] (`N60`; lowers to the `stownby*` family).
    StoreOwnPropName {
        /// The receiver object.
        object: ValueId,
        /// The property name.
        name: Sym,
        /// The stored value.
        value: ValueId,
        /// Own-store opcode flavor (`stownbyname*`, `definefieldbyname`, `definepropertybyname`).
        kind: OwnStoreKind,
    },
    /// Computed-key own-property store (vendor
    /// `stownbyvalue`(+withnameset)/`callruntime.definefieldbyvalue`; `N60`).
    StoreOwnPropDyn {
        /// The receiver object.
        object: ValueId,
        /// The computed key.
        key: ValueId,
        /// The stored value.
        value: ValueId,
        /// Own-store opcode flavor (`stownbyvalue*`, `callruntime.definefieldbyvalue`).
        kind: OwnStoreKind,
    },
    /// Integer-indexed own-property store (vendor
    /// `stownbyindex`/`wide.stownbyindex`/
    /// `callruntime.definefieldbyindex`; `N60`).
    StoreOwnPropIdx {
        /// The receiver object.
        object: ValueId,
        /// The index.
        index: ValueId,
        /// The stored value.
        value: ValueId,
        /// Own-store opcode flavor (`stownbyindex`, `callruntime.definefieldbyindex`).
        kind: OwnStoreKind,
    },
    /// Define a method on an object (class/object-literal semantics).
    DefineMethod {
        /// The home object.
        object: ValueId,
        /// The method name.
        name: Sym,
        /// The function value (a closure).
        func: ValueId,
        /// The method's `.length` property value (vendor `definemethod
        /// imm1, method_id, imm2:u8`, isa.yaml).
        length: u16,
    },
    /// `delete object[key]`.
    DeleteProp {
        /// The receiver object.
        object: ValueId,
        /// The key.
        key: ValueId,
    },
    /// Property existence test (`in`-family).
    TestProp {
        /// The receiver object.
        object: ValueId,
        /// The key (named / index / dynamic).
        key: PropKey,
    },
    /// ECMAScript CopyDataProperties (object spread): copy all own
    /// enumerable properties of `src` into `dst`.
    CopyDataProps {
        /// The destination object.
        dst: ValueId,
        /// The source object.
        src: ValueId,
    },
    /// Vendor `setobjectwithproto imm:u16, v:in:top, acc: in:top`
    /// (isa.yaml:1333-1337): set `obj`'s prototype link to `proto`
    /// directly, WITHOUT running any `__proto__` setter machinery —
    /// never collapsible into a named-property store or a
    /// [`Op::CopyDataProps`].
    SetObjectWithProto {
        /// The new prototype.
        proto: ValueId,
        /// The object whose prototype link is set.
        obj: ValueId,
    },
    /// Vendor `starrayspread v1:in:top, v2:in:top, acc: inout:top`
    /// (isa.yaml:1329-1332): spread the `src` iterable's elements into
    /// the `dst` array starting at `index`; the runtime writes the NEW
    /// index back to the accumulator — the op's result is that new
    /// index (never a plain element store).
    ArraySpread {
        /// The destination array.
        dst: ValueId,
        /// The start index.
        index: ValueId,
        /// The source iterable.
        src: ValueId,
    },
    /// Vendor `createobjectwithexcludedkeys imm, v1, v2, acc: out:top`
    /// (isa.yaml:494-504, `range_1`): create a fresh object copying
    /// `obj`'s own enumerable properties EXCEPT the listed `keys`
    /// (rest-destructuring semantics).
    CreateObjectWithExcludedKeys {
        /// The source object.
        obj: ValueId,
        /// The excluded key values.
        keys: Vec<ValueId>,
    },
    /// Vendor `definegettersetterbyvalue v1, v2, v3, v4, acc: inout:top`
    /// (`isa.yaml:1220`): define an accessor property on `obj` under the
    /// computed `key` with the given `getter`/`setter` closures and `set_name`
    /// boolean flag (`acc` input).
    DefineGetterSetterByValue {
        /// The target object.
        obj: ValueId,
        /// The computed property key.
        key: ValueId,
        /// The getter closure.
        getter: ValueId,
        /// The setter closure.
        setter: ValueId,
        /// Boolean flag controlling whether runtime sets accessor `.name` (`acc` input).
        set_name: ValueId,
    },
    /// Vendor `gettemplateobject imm:u16, acc: inout:top`
    /// (isa.yaml:1279-1283): turn the template `literal` into its
    /// (cached) template object. The cache identity is the point —
    /// never an element read and never a `Mov`.
    GetTemplateObject {
        /// The template literal value.
        literal: ValueId,
    },
    /// Vendor `createiterresultobj v1, v2, acc: out:top`
    /// (isa.yaml:490-493): allocate the iterator result object
    /// `{ value, done }`.
    CreateIterResultObj {
        /// The iteration value.
        value: ValueId,
        /// The done flag.
        done: ValueId,
    },

    // ── Iteration ──────────────────────────────────────────────────────
    /// Get an iterator (`@@iterator` protocol).
    GetIterator {
        /// The iterable.
        obj: ValueId,
    },
    /// Get an async iterator (`@@asyncIterator` protocol) — a distinct
    /// protocol lookup from [`Op::GetIterator`], vendor `getasynciterator
    /// imm:u8, acc: inout:top` (isa.yaml:431-435).
    GetAsyncIterator {
        /// The iterable.
        obj: ValueId,
    },
    /// Advance an iterator; yields the next result object.
    IteratorNext {
        /// The iterator.
        iterator: ValueId,
    },
    /// `return()` an iterator (early exit).
    IteratorReturn {
        /// The iterator.
        iterator: ValueId,
    },
    /// `throw()` into an iterator.
    IteratorThrow {
        /// The iterator.
        iterator: ValueId,
    },
    /// Create a for-in property-name iterator.
    GetPropIterator {
        /// The object being enumerated.
        obj: ValueId,
    },
    /// Advance a for-in iterator; yields the next property name.
    NextPropName {
        /// The for-in iterator.
        iterator: ValueId,
    },

    // ── Lexical / global / module ──────────────────────────────────────
    /// Create or push a lexical or sendable environment parented at `parent`
    /// with `num_vars` slots, yielding the new environment.
    NewLexEnv {
        /// Enclosing lexical environment (`EnvBase::Current` or explicit SSA value).
        parent: EnvBase,
        /// Number of variables in the new environment.
        num_vars: u16,
        /// Environment flavor (`Plain` or `Sendable`; never `Patch`).
        kind: LexEnvKind,
    },
    /// Create or push a NAMED lexical environment parented at `parent`,
    /// yielding it: the scope's variable names come from a literal-array
    /// constant.
    NewLexEnvWithName {
        /// Enclosing lexical environment (`EnvBase::Current` or explicit SSA value).
        parent: EnvBase,
        /// Number of variables in the new environment.
        num_vars: u16,
        /// The scope-names constant (an [`Const::ArrayLiteral`](crate::Const::ArrayLiteral) of
        /// [`Const::String`](crate::Const::String) names).
        scope_names: ConstId,
    },
    /// Pop the current lexical environment (`poplexenv`). Void, but
    /// observable: the lexical scope discipline is part of the program's
    /// semantics.
    PopLexEnv,
    /// Resolve the lexical environment object `level` hops outward from `env`
    /// as an SSA [`ValueId`] (`#107`, `ADR-26`).
    GetEnv {
        /// Base lexical environment (`EnvBase::Current` or explicit SSA value).
        env: EnvBase,
        /// Outward scope-chain hop count (`0` = `env` itself).
        level: u16,
    },
    /// Load a lexical, sendable, or patch variable by base environment, level,
    /// and slot.
    GetLexVar {
        /// Base lexical environment (`EnvBase::Current` required for `LexEnvKind::Patch`).
        env: EnvBase,
        /// Scope-chain level (`0` for `LexEnvKind::Patch`).
        level: u16,
        /// Slot within the environment.
        slot: u16,
        /// Lexical environment flavor.
        kind: LexEnvKind,
    },
    /// Store a lexical, sendable, or patch variable by base environment, level,
    /// and slot.
    PutLexVar {
        /// Base lexical environment (`EnvBase::Current` required for `LexEnvKind::Patch`).
        env: EnvBase,
        /// Scope-chain level (`0` for `LexEnvKind::Patch`).
        level: u16,
        /// Slot within the environment.
        slot: u16,
        /// The stored value.
        value: ValueId,
        /// Lexical environment flavor.
        kind: LexEnvKind,
    },
    /// Load a global by name, tolerating absence (`default` when the
    /// global does not exist). Absence-tolerant does NOT mean
    /// side-effect-free: the vendored slow paths of both source forms
    /// (`ldglobalvar`, `tryldglobalbyname`) run `GetProperty` on the
    /// global's prototype chain — global getters are called and the
    /// calls are abrupt-checked (see [`Op::effects`], `N48`/`N50`).
    TryGetGlobal {
        /// The global's name.
        name: Sym,
        /// Fallback value when the global is absent.
        default: Option<ValueId>,
    },
    /// Store a global by name.
    StoreGlobal {
        /// The global's name.
        name: Sym,
        /// The stored value.
        value: ValueId,
    },
    /// Store into the global LEXICAL record (vendor `sttoglobalrecord` /
    /// `stconsttoglobalrecord`, isa.yaml:1585/:1574): declares a global
    /// lexical binding in the GlobalDictionary (`RuntimeStGlobalRecord`,
    /// arkcompiler_ets_runtime-master/ecmascript/stubs/
    /// runtime_stubs-inl.h:780 — `PutIfAbsent`, SyntaxError "Duplicate
    /// identifier" on collision) — NOT a property store on the global
    /// OBJECT (that is [`Op::StoreGlobal`] / `RuntimeStGlobalVar`,
    /// runtime_stubs-inl.h:1793). The deprecated trio
    /// (stlet-/stclass-/stconstto-globalrecord, interpreter-inl.cpp
    /// :6260-6345, all `SlowRuntimeStub::StGlobalRecord`) lifts here too:
    /// stconst→`is_const: true`, stlet/stclass→`false`
    /// (`N72`: folding this into `StoreGlobal` would
    /// turn a top-level `let Array` into `globalThis.Array = undefined`,
    /// clobbering the builtin).
    StoreGlobalRecord {
        /// The binding's name.
        name: Sym,
        /// The stored value.
        value: ValueId,
        /// `stconsttoglobalrecord` when true, `sttoglobalrecord` when
        /// false.
        is_const: bool,
    },
    /// Store a global by name, TOLERANT of absence (vendor
    /// `trystglobalbyname`): no ReferenceError when the global does not
    /// exist — unlike the throwing [`Op::StoreGlobal`] (`N61`).
    TryStoreGlobal {
        /// The global's name.
        name: Sym,
        /// The stored value.
        value: ValueId,
    },
    /// Load a module variable by its module slot and namespace kind.
    LoadModuleVar {
        /// The module-variable slot (index within `kind`'s table, not a file
        /// pool index).
        index: u32,
        /// Whether this load reads a local export slot, an external import
        /// binding, a lazy import binding, or a sendable variant.
        kind: ModuleVarKind,
    },
    /// Store a module-local variable.
    StoreModuleVar {
        /// The module-variable slot.
        index: u32,
        /// The stored value.
        value: ValueId,
    },
    /// Get the namespace object of an imported module.
    GetModuleNamespace {
        /// The module slot of the imported module.
        index: u32,
    },
    /// `import(specifier)`.
    DynamicImport {
        /// The module specifier expression.
        specifier: ValueId,
    },
    /// Synchronous CommonJS / Metro module evaluation and export lookup
    /// (`require(specifier)`).
    RequireModule {
        /// Module specifier or numeric module ID value.
        specifier: ValueId,
    },

    // ── Calls / definitions ────────────────────────────────────────────
    /// A call (`T4`; one semantic op for the whole `callthis`/`callshort`/
    /// `callrange` family). Binding per [`CallKind`].
    Call {
        /// The callee.
        callee: ValueId,
        /// The `this` binding; `None` when the kind computes it
        /// (`Dynamic`) or inherits it (`Super`).
        this: Option<ValueId>,
        /// Arguments, in order.
        args: Vec<ValueId>,
        /// The call kind.
        kind: CallKind,
    },
    /// Define a function: body + enclosing environment + explicit capture list
    /// (T4 — capture flow is data for taint). Feeds [`Op::AllocClosure`].
    DefineFunc {
        /// The function body in the module's function table.
        body: FuncId,
        /// Enclosing lexical environment (`EnvBase::Current` or explicit SSA value).
        env: EnvBase,
        /// Explicit `(name, value)` captured bindings.
        captures: Vec<Capture>,
        /// The function's `.length` property value (declared formal parameter
        /// count installed by the runtime).
        length: u16,
    },
    /// Define a class with a member buffer (boxed via [`DefineClassData`] so
    /// [`Op`] stays compact).
    DefineClass(Box<DefineClassData>),
    /// Define a SENDABLE (shared) class with a member buffer — vendor
    /// `callruntime.definesendableclass imm1:u16, method_id,
    /// literalarray_id, imm2:u16, v:in:top` (`isa.yaml:861-866`).
    ///
    /// Distinct from [`Op::DefineClass`] (`N53`): the
    /// vendor runtime builds the class through
    /// `SlowRuntimeStub::CreateSharedClass`, NOT `CreateClassWithBuffer`,
    /// so lowering must preserve the sendable opcode identity.
    DefineSendableClass(Box<DefineClassData>),

    // ── Private properties ─────────────────────────────────────────────
    /// Load a private field by environment level and slot.
    LoadPrivate {
        /// Scope-chain level.
        level: u16,
        /// Slot within the environment.
        slot: u16,
        /// The receiver object.
        obj: ValueId,
    },
    /// Store a private field.
    StorePrivate {
        /// Scope-chain level.
        level: u16,
        /// Slot within the environment.
        slot: u16,
        /// The receiver object.
        obj: ValueId,
        /// The stored value.
        value: ValueId,
    },
    /// Define a private field (definition, not assignment semantics).
    DefinePrivate {
        /// Scope-chain level.
        level: u16,
        /// Slot within the environment.
        slot: u16,
        /// The receiver object.
        obj: ValueId,
        /// The defined value.
        value: ValueId,
    },
    /// Private-brand test (`#x in obj`).
    TestPrivate {
        /// Scope-chain level.
        level: u16,
        /// Slot within the environment.
        slot: u16,
        /// The receiver object.
        obj: ValueId,
    },
    /// Register `count` private names in the current environment.
    CreatePrivateNames {
        /// How many private names to register.
        count: u16,
        /// The private-name strings (an [`Const::ArrayLiteral`](crate::Const::ArrayLiteral) of
        /// [`Const::String`](crate::Const::String)) — vendor
        /// `callruntime.createprivateproperty imm:u16, literalarray_id`
        /// (isa.yaml:843-848).
        names: ConstId,
    },

    // ── Exceptions ─────────────────────────────────────────────────────
    /// `throw value`.
    Throw {
        /// The thrown value.
        value: ValueId,
    },
    /// Derived-constructor `this` guard.
    ThrowIfSuperNotCalled {
        /// The `this` value being checked.
        value: ValueId,
        /// Which check.
        kind: SuperCheck,
    },
    /// TDZ guard: throw a ReferenceError if `value` is the hole; `name`
    /// is the runtime variable-name value.
    ThrowUndefinedIfHole {
        /// The variable name (a runtime value).
        name: ValueId,
        /// The value being hole-checked.
        value: ValueId,
    },
    /// TDZ guard with a COMPILE-TIME name — a different vendor
    /// instruction from [`Op::ThrowUndefinedIfHole`]:
    /// `throw.undefinedifholewithname string_id, acc: in:top`
    /// (isa.yaml:1010-1015). The name is a constant string; the checked
    /// value is the operand.
    ThrowUndefinedIfHoleWithName {
        /// The variable name (a compile-time string).
        name: Sym,
        /// The value being hole-checked.
        value: ValueId,
    },
    /// Throw a ReferenceError for a nonexistent binding (vendor
    /// `throw.notexists`, isa.yaml).
    ThrowNotExists,
    /// Throw on a pattern applied to a non-coercible value (vendor
    /// `throw.patternnoncoercible`, isa.yaml).
    ThrowPatternNonCoercible,
    /// Throw on `delete super.x` (vendor `throw.deletesuperproperty`,
    /// isa.yaml).
    ThrowDeleteSuperProperty,
    /// Throw on assignment to a `const` binding.
    ThrowConstAssignment {
        /// The variable name (a runtime value).
        name: ValueId,
    },
    /// Throw if the value is not coercible to an object.
    ThrowIfNotObject {
        /// The value being checked.
        value: ValueId,
    },

    // ── Generator / async ──────────────────────────────────────────────
    /// Create a generator object from a closure (T7).
    CreateGenerator {
        /// The closure value.
        func: ValueId,
    },
    /// Create an async generator object from a closure (`createasyncgeneratorobj`, `#55`).
    CreateAsyncGenerator {
        /// The closure value.
        func: ValueId,
    },
    /// Set a generator or async-generator object's internal state (`setgeneratorstate imm`, `#55`).
    SetGeneratorState {
        /// The generator object (`acc` input).
        genobj: ValueId,
        /// Target generator state code (`imm:u8`).
        state: u8,
    },
    /// `yield`: suspend `genobj`, producing `value`; the result is the
    /// resume value.
    SuspendGenerator {
        /// The generator object.
        genobj: ValueId,
        /// The yielded value.
        value: ValueId,
    },
    /// Resume a generator; yields the resume result.
    ResumeGenerator {
        /// The generator object.
        genobj: ValueId,
    },
    /// Read a generator's resume mode.
    GetResumeMode {
        /// The generator object.
        genobj: ValueId,
    },
    /// `await value`.
    Await {
        /// The awaited value.
        value: ValueId,
    },
    /// Vendor `asyncfunctionawaituncaught v:in:top, acc: inout:top`
    /// (isa.yaml:1311-1314; runtime interpreter-inl.cpp
    /// `HANDLE_OPCODE(ASYNCFUNCTIONAWAITUNCAUGHT_V8)` :5357-5366) — the
    /// es2abc await form: await `value` without the caught-completion
    /// wrapper. The REGISTER operand is the async function object; the
    /// ACCUMULATOR carries the awaited value in and receives the result.
    /// Distinct from [`Op::Await`]; lift emits this op for the
    /// (deprecated.)asyncfunctionawaituncaught bytecodes.
    AwaitUncaught {
        /// The async function object (the v0 register operand).
        funcobj: ValueId,
        /// The awaited value (the accumulator input).
        value: ValueId,
    },
    /// Vendor `asyncfunctionenter` (isa.yaml, `acc: out:top`): enter an
    /// async function, yielding the async context/promise value.
    AsyncFunctionEnter,
    /// Vendor `asyncfunctionresolve v:in:top, acc: inout:top`
    /// (isa.yaml:1413-1416; interpreter-inl.cpp
    /// `HANDLE_OPCODE(ASYNCFUNCTIONRESOLVE_V8)` :6577-6589) — resolve the
    /// async function's promise. The register operand is the async
    /// function object; the accumulator carries the resolution value in
    /// and receives the result.
    AsyncResolve {
        /// The async function object (the v0 register operand).
        funcobj: ValueId,
        /// The resolution value (the accumulator input).
        value: ValueId,
    },
    /// Vendor `asyncfunctionreject v:in:top, acc: inout:top`
    /// (isa.yaml:1422-1425; interpreter-inl.cpp
    /// `HANDLE_OPCODE(ASYNCFUNCTIONREJECT_V8)` :6605-6617) — reject the
    /// async function's promise. The register operand is the async
    /// function object; the accumulator carries the rejection reason in
    /// and receives the result.
    AsyncReject {
        /// The async function object (the v0 register operand).
        funcobj: ValueId,
        /// The rejection reason (the accumulator input).
        value: ValueId,
    },
    /// Resolve an async generator step (`asyncgeneratorresolve v1, v2, v3`, `#55`).
    AsyncGeneratorResolve {
        /// The async generator object (`v1`).
        genobj: ValueId,
        /// The yielded/returned value (`v2`).
        value: ValueId,
        /// Boolean `done` flag (`v3`).
        done: ValueId,
    },
    /// Reject an async generator step (`asyncgeneratorreject v`, `#55`).
    AsyncGeneratorReject {
        /// The async generator object (`v`).
        genobj: ValueId,
        /// The rejection reason (`acc` input).
        value: ValueId,
    },
    /// Notify the concurrent task runtime of `value` (`callruntime.notifyconcurrentresult`, `#55`).
    NotifyConcurrentResult {
        /// Result value (`acc` input).
        value: ValueId,
    },

    // ── Frame / special value loaders ──────────────────────────────────
    /// Load the global `Symbol` constructor (`ldsymbol`, `#55`).
    LoadSymbol,
    /// Load `new.target` (vendor `ldnewtarget`, isa.yaml — `acc:
    /// out:top`): a real frame-state value (the construct receiver in a
    /// constructor, `undefined` otherwise), never a constant.
    LoadNewTarget,
    /// Load the global object (vendor `ldglobal`, isa.yaml).
    LoadGlobalObject,
    /// Load the currently executing function object (vendor
    /// `ldfunction`, isa.yaml).
    LoadFunction,
    /// Create the unmapped `arguments` object (vendor `getunmappedargs`,
    /// isa.yaml): an exotic-object allocation site.
    GetUnmappedArgs,
    /// Copy the rest arguments from `start_index` into a fresh array
    /// (vendor `copyrestargs` / `wide.copyrestargs`, isa.yaml).
    CopyRestArgs {
        /// Index of the first rest argument.
        start_index: u16,
    },

    // ── Super ──────────────────────────────────────────────────────────
    /// Super-property load.
    LoadSuper {
        /// The property key.
        key: SuperKey,
        /// The `thisValue` of the super reference (`N74`:
        /// `ldsuperbyvalue imm, v` carries it in `v` while the key is in `acc`,
        /// and `ldsuperbyname imm, string_id` also supplies an explicit
        /// `this_value` from `acc` per `isa.yaml` `acc: inout:top`).
        this_value: ValueId,
    },
    /// Super-property store.
    StoreSuper {
        /// The property key.
        key: SuperKey,
        /// The `thisValue` of the super reference (vendor
        /// `stsuperbyvalue imm, v1, v2`: `v1 = this`, `v2 = key`, `acc =
        /// value` — `N74`).
        this_value: ValueId,
        /// The stored value.
        value: ValueId,
    },

    // ── Static typed compute, OOP & ETS (`#65`) ────────────────────────
    /// Orthogonal static fixed-width unary operation (`neg`, `not`, `fneg`).
    StaticUnary {
        /// Unary operator kind.
        op: StaticUnOp,
        /// Operand and result scalar width.
        ty: StaticScalarTy,
        /// Input operand.
        src: ValueId,
    },
    /// Orthogonal static fixed-width binary operation (`lhs OP rhs`,
    /// left-to-right; zero coercion).
    StaticBinary {
        /// Binary operator kind.
        op: StaticBinOp,
        /// Operand scalar width (and result width except three-way `Cmp`/`UCmp`/`FCmpg`/`FCmpl`, which yield `I32`).
        ty: StaticScalarTy,
        /// Left-hand side operand (dividend for `Div`/`UDiv`/`Rem`/`URem`).
        lhs: ValueId,
        /// Right-hand side operand (divisor for `Div`/`UDiv`/`Rem`/`URem`).
        rhs: ValueId,
    },
    /// Orthogonal static comparison (`lhs OP rhs`, producing a `U1` boolean).
    StaticCompare {
        /// Comparison predicate.
        op: StaticCmpOp,
        /// Operand comparison domain (`I32`, `U32`, `I64`, `U64`, `F32`, `F64`, `Ref`).
        ty: StaticCmpTy,
        /// Left-hand side operand.
        lhs: ValueId,
        /// Right-hand side operand.
        rhs: ValueId,
    },
    /// Fixed-width primitive widening, narrowing, sign, or float/int conversion.
    StaticCast {
        /// Source scalar width.
        from: StaticScalarTy,
        /// Target scalar width.
        to: StaticScalarTy,
        /// Input value.
        src: ValueId,
    },
    /// Runtime reference type check (`checkcast` / `checkcast.nonnull`),
    /// returning the narrowed reference value (or throwing `ClassCastError`).
    CheckCast {
        /// Checked reference value.
        val: ValueId,
        /// Target class or interface in [`Module::classes`].
        target: ClassId,
        /// When `true` (`checkcast.nonnull`), `null` also throws `ClassCastError`.
        non_null: bool,
    },
    /// Static `isinstance` predicate (`false` on `null`, never throws).
    StaticInstanceOf {
        /// Tested reference value.
        val: ValueId,
        /// Target class or interface in [`Module::classes`].
        target: ClassId,
    },
    /// Load runtime `Type` / class object literal (`lda.type`).
    LoadType {
        /// Referenced class or array descriptor in [`Module::classes`].
        class: ClassId,
    },
    /// Allocate an uninitialized class instance (`newobj`; `initobj*` lifts to
    /// `NewObject` followed by `CallStatic` on `<ctor>`).
    NewObject {
        /// Allocated class in [`Module::classes`].
        class: ClassId,
    },
    /// Allocate a typed single-dimensional array of length `len` (`newarr`).
    NewArray {
        /// Array descriptor class (e.g. `[I`, `[Lstd/core/String;`) in [`Module::classes`].
        array_class: ClassId,
        /// Element count (`i32`; throws `NegativeArraySizeError` if `< 0`).
        len: ValueId,
    },
    /// Read the `i32` length of an array (`lenarr`; throws on `null`).
    ArrayLen {
        /// Array reference.
        arr: ValueId,
    },
    /// Typed instance field load (`ldobj*`).
    LoadField {
        /// Receiver object reference.
        obj: ValueId,
        /// Declaring/resolved class in [`Module::classes`].
        class: ClassId,
        /// Non-static field index in `module.classes[class].fields`.
        field: FieldId,
    },
    /// Typed instance field store (`stobj*`; void).
    StoreField {
        /// Receiver object reference.
        obj: ValueId,
        /// Declaring/resolved class in [`Module::classes`].
        class: ClassId,
        /// Non-static field index in `module.classes[class].fields`.
        field: FieldId,
        /// Value to store.
        val: ValueId,
    },
    /// Typed static field load (`ldstatic*`).
    LoadStaticField {
        /// Owning class in [`Module::classes`].
        class: ClassId,
        /// `Modifiers::STATIC` field index in `module.classes[class].fields`.
        field: FieldId,
    },
    /// Typed static field store (`ststatic*`; void).
    StoreStaticField {
        /// Owning class in [`Module::classes`].
        class: ClassId,
        /// `Modifiers::STATIC` field index in `module.classes[class].fields`.
        field: FieldId,
        /// Value to store.
        val: ValueId,
    },
    /// Typed array element load (`ldarr*` / `fldarr*`).
    LoadElem {
        /// Array reference.
        arr: ValueId,
        /// Element index (`i32`).
        idx: ValueId,
        /// Element storage type.
        elem_ty: StaticElemTy,
    },
    /// Typed array element store (`starr*` / `fstarr*`; void).
    StoreElem {
        /// Array reference.
        arr: ValueId,
        /// Element index (`i32`).
        idx: ValueId,
        /// Stored element value.
        val: ValueId,
        /// Element storage type.
        elem_ty: StaticElemTy,
    },
    /// Direct static or non-virtual method/constructor call (`call*` / `initobj*` `<ctor>`).
    CallStatic {
        /// Target function in [`Module::functions`].
        callee: FuncId,
        /// Call arguments in callee parameter order (including `this` at `args[0]` for `<ctor>` / direct instance calls).
        args: Box<[ValueId]>,
    },
    /// Virtual or interface method dispatch (`call.virt*`).
    CallVirt {
        /// Declared base/interface method in [`Module::functions`].
        callee: FuncId,
        /// Explicit receiver (`this`, visited first in [`Op::operands`]).
        receiver: ValueId,
        /// Remaining formal arguments after `receiver`.
        args: Box<[ValueId]>,
    },
    /// ArkTS 1.2 named field or getter read (`ets.ldobj.name*`).
    EtsLoadByName {
        /// Receiver object reference.
        obj: ValueId,
        /// Field / property symbol.
        field: Sym,
    },
    /// ArkTS 1.2 named field or setter write (`ets.stobj.name*`; void).
    EtsStoreByName {
        /// Receiver object reference.
        obj: ValueId,
        /// Field / property symbol.
        field: Sym,
        /// Stored value.
        val: ValueId,
    },
    /// ArkTS 1.2 named method call (`ets.call.name*`).
    EtsCallByName {
        /// Explicit receiver (`this`, visited first in [`Op::operands`]).
        receiver: ValueId,
        /// Method name symbol.
        method: Sym,
        /// Formal arguments after `receiver`.
        args: Box<[ValueId]>,
    },
    /// ArkTS 1.2 non-null assertion (`ets.nullcheck`; void, throws `NullPointerError` on `null`).
    EtsNullCheck {
        /// Checked reference value.
        val: ValueId,
    },
    /// ArkTS 1.2 reference/value equality (`ets.equals` when `!strict`,
    /// `ets.strictequals` when `strict`).
    EtsEquals {
        /// `true` for `ets.strictequals`, `false` for `ets.equals`.
        strict: bool,
        /// Left-hand side reference.
        lhs: ValueId,
        /// Right-hand side reference.
        rhs: ValueId,
    },
    /// ArkTS 1.2 runtime `typeof` string (`ets.typeof`).
    EtsTypeOf {
        /// Inspected reference value.
        val: ValueId,
    },
    /// ArkTS 1.2 extended truthiness test (`ets.istrue`).
    EtsIsTrue {
        /// Tested reference value.
        val: ValueId,
    },
    /// Materialize the ArkTS 1.2 `nullvalue` sentinel (`ets.ldnullvalue` / `ets.movnullvalue`).
    EtsNullValue,
    /// Check whether `val` is the ArkTS 1.2 `nullvalue` sentinel (`ets.isnullvalue`).
    EtsIsNullValue {
        /// Tested reference value.
        val: ValueId,
    },
    /// ArkTS 1.2 stackless coroutine operation (`ets.async.{await,dispatch,unpack,resolve,reject}`).
    EtsAsyncOp {
        /// Coroutine primitive flavor (`Dispatch` has `arg == None` and `has_result() == false`).
        kind: EtsAsyncKind,
        /// Promise/value/error operand (`None` for [`EtsAsyncKind::Dispatch`], `Some` otherwise).
        arg: Option<ValueId>,
    },

    // ── Control ────────────────────────────────────────────────────────
    /// Unconditional branch.
    Branch {
        /// Target block.
        dest: BlockId,
    },
    /// Conditional branch.
    CondBranch {
        /// The condition value.
        cond: ValueId,
        /// Taken when the condition is truthy.
        true_dest: BlockId,
        /// Taken otherwise.
        false_dest: BlockId,
    },
    /// Multi-way constant branch (`switch (discriminant)`), boxed via
    /// [`SwitchData`] so `size_of::<Op>() <= 40` bytes (`#107`).
    Switch(Box<SwitchData>),
    /// Return from the function (`None` = `return undefined`).
    Return {
        /// The return value.
        value: Option<ValueId>,
    },
    /// SSA phi: one [`PhiInput`] entry per incoming edge (the value flows from
    /// the entry's incoming [`Edge`] source block).
    Phi {
        /// Incoming `(edge, value)` [`PhiInput`] entries.
        entries: Vec<PhiInput>,
    },
    /// Dead control point.
    Unreachable,

    // ── Debug ──────────────────────────────────────────────────────────
    /// Vendor `debugger` (`isa.yaml`): a debugger breakpoint — observable
    /// when a debugger is attached (modeled via the potential debugger-hook
    /// call effect in [`Op::effects`]).
    Debugger,
}

impl Op {
    /// Internal short-circuiting visitor over all SSA operands (uses) in
    /// canonical [`Op::operands`] order. Single source of operand truth for
    /// [`Op::for_each_operand`], [`Op::has_operand`], and [`Op::operands`].
    #[inline]
    fn try_for_each_operand<F>(&self, mut f: F) -> std::ops::ControlFlow<()>
    where
        F: FnMut(ValueId) -> std::ops::ControlFlow<()>,
    {
        use Op::*;
        use std::ops::ControlFlow::Continue;
        match self {
            BinaryOp { lhs, rhs, .. } | Compare { lhs, rhs, .. } => {
                f(*lhs)?;
                f(*rhs)?;
            }
            UnaryOp { operand, .. } => f(*operand)?,
            Mov { src } => f(*src)?,
            LoadConst(_) | AllocObject { .. } | AllocArray { .. } | AllocRegExp { .. } => {}
            AllocClosure { func } => f(*func)?,
            LoadProp { object, .. } => f(*object)?,
            StoreProp { object, value, .. } | StoreOwnPropName { object, value, .. } => {
                f(*object)?;
                f(*value)?;
            }
            LoadPropIdx { object, index } | LoadPropDyn { object, key: index } => {
                f(*object)?;
                f(*index)?;
            }
            StorePropIdx {
                object,
                index,
                value,
            }
            | StorePropDyn {
                object,
                key: index,
                value,
            }
            | StoreOwnPropDyn {
                object,
                key: index,
                value,
                ..
            }
            | StoreOwnPropIdx {
                object,
                index,
                value,
                ..
            } => {
                f(*object)?;
                f(*index)?;
                f(*value)?;
            }
            DefineMethod { object, func, .. } => {
                f(*object)?;
                f(*func)?;
            }
            DeleteProp { object, key } => {
                f(*object)?;
                f(*key)?;
            }
            TestProp { object, key } => {
                f(*object)?;
                match key {
                    PropKey::Name(_) => {}
                    PropKey::Index(k) | PropKey::Dynamic(k) => f(*k)?,
                }
            }
            CopyDataProps { dst, src } => {
                f(*dst)?;
                f(*src)?;
            }
            SetObjectWithProto { proto, obj } => {
                f(*proto)?;
                f(*obj)?;
            }
            ArraySpread { dst, index, src } => {
                f(*dst)?;
                f(*index)?;
                f(*src)?;
            }
            CreateObjectWithExcludedKeys { obj, keys } => {
                f(*obj)?;
                for &k in keys {
                    f(k)?;
                }
            }
            DefineGetterSetterByValue {
                obj,
                key,
                getter,
                setter,
                set_name,
            } => {
                f(*obj)?;
                f(*key)?;
                f(*getter)?;
                f(*setter)?;
                f(*set_name)?;
            }
            GetTemplateObject { literal } => f(*literal)?,
            CreateIterResultObj { value, done } => {
                f(*value)?;
                f(*done)?;
            }
            GetIterator { obj } | GetPropIterator { obj } | GetAsyncIterator { obj } => f(*obj)?,
            IteratorNext { iterator }
            | IteratorReturn { iterator }
            | IteratorThrow { iterator }
            | NextPropName { iterator } => f(*iterator)?,
            NewLexEnv { parent: env, .. }
            | NewLexEnvWithName { parent: env, .. }
            | GetEnv { env, .. }
            | GetLexVar { env, .. } => {
                if let Some(v) = env.as_value() {
                    f(v)?;
                }
            }
            PopLexEnv
            | CreatePrivateNames { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | AsyncFunctionEnter
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | Debugger => {}
            PutLexVar { env, value, .. } => {
                if let Some(v) = env.as_value() {
                    f(v)?;
                }
                f(*value)?;
            }
            TryGetGlobal { default, .. } => {
                if let Some(v) = default {
                    f(*v)?;
                }
            }
            StoreGlobal { value, .. }
            | StoreGlobalRecord { value, .. }
            | TryStoreGlobal { value, .. }
            | StoreModuleVar { value, .. } => f(*value)?,
            LoadModuleVar { .. } | GetModuleNamespace { .. } => {}
            DynamicImport { specifier } | RequireModule { specifier } => f(*specifier)?,
            Call {
                callee, this, args, ..
            } => {
                f(*callee)?;
                if let Some(t) = this {
                    f(*t)?;
                }
                for &arg in args {
                    f(arg)?;
                }
            }
            DefineFunc { env, captures, .. } => {
                if let Some(v) = env.as_value() {
                    f(v)?;
                }
                for cap in captures {
                    f(cap.value)?;
                }
            }
            DefineClass(d) | DefineSendableClass(d) => {
                if let Some(h) = &d.heritage {
                    f(*h)?;
                }
            }
            LoadPrivate { obj, .. } | TestPrivate { obj, .. } => f(*obj)?,
            StorePrivate { obj, value, .. } | DefinePrivate { obj, value, .. } => {
                f(*obj)?;
                f(*value)?;
            }
            Throw { value }
            | ThrowIfSuperNotCalled { value, .. }
            | ThrowConstAssignment { name: value }
            | ThrowIfNotObject { value }
            | ThrowUndefinedIfHoleWithName { value, .. }
            | Await { value }
            | NotifyConcurrentResult { value } => f(*value)?,
            AwaitUncaught { funcobj, value }
            | AsyncResolve { funcobj, value }
            | AsyncReject { funcobj, value }
            | AsyncGeneratorReject {
                genobj: funcobj,
                value,
            } => {
                f(*funcobj)?;
                f(*value)?;
            }
            AsyncGeneratorResolve {
                genobj,
                value,
                done,
            } => {
                f(*genobj)?;
                f(*value)?;
                f(*done)?;
            }
            ThrowUndefinedIfHole { name, value } => {
                f(*name)?;
                f(*value)?;
            }
            CreateGenerator { func } | CreateAsyncGenerator { func } => f(*func)?,
            SuspendGenerator { genobj, value } => {
                f(*genobj)?;
                f(*value)?;
            }
            ResumeGenerator { genobj }
            | GetResumeMode { genobj }
            | SetGeneratorState { genobj, .. } => f(*genobj)?,
            LoadSuper { key, this_value } => match key {
                SuperKey::Name(_) => f(*this_value)?,
                SuperKey::Dynamic(k) => {
                    f(*k)?;
                    f(*this_value)?;
                }
            },
            StoreSuper {
                key,
                this_value,
                value,
            } => {
                f(*value)?;
                f(*this_value)?;
                if let SuperKey::Dynamic(k) = key {
                    f(*k)?;
                }
            }
            Branch { .. } | Unreachable => {}
            CondBranch { cond, .. } => f(*cond)?,
            Switch(d) => f(d.discriminant)?,
            Return { value } => {
                if let Some(v) = value {
                    f(*v)?;
                }
            }
            Phi { entries } => {
                for entry in entries {
                    f(entry.value)?;
                }
            }
            StaticUnary { src, .. }
            | StaticCast { src, .. }
            | CheckCast { val: src, .. }
            | StaticInstanceOf { val: src, .. }
            | NewArray { len: src, .. }
            | ArrayLen { arr: src }
            | LoadField { obj: src, .. }
            | StoreStaticField { val: src, .. }
            | EtsLoadByName { obj: src, .. }
            | EtsNullCheck { val: src }
            | EtsTypeOf { val: src }
            | EtsIsTrue { val: src }
            | EtsIsNullValue { val: src } => f(*src)?,
            StaticBinary { lhs, rhs, .. }
            | StaticCompare { lhs, rhs, .. }
            | StoreField {
                obj: lhs, val: rhs, ..
            }
            | LoadElem {
                arr: lhs, idx: rhs, ..
            }
            | EtsStoreByName {
                obj: lhs, val: rhs, ..
            }
            | EtsEquals { lhs, rhs, .. } => {
                f(*lhs)?;
                f(*rhs)?;
            }
            StoreElem { arr, idx, val, .. } => {
                f(*arr)?;
                f(*idx)?;
                f(*val)?;
            }
            LoadType { .. } | NewObject { .. } | LoadStaticField { .. } | EtsNullValue => {}
            CallStatic { args, .. } => {
                for &arg in args {
                    f(arg)?;
                }
            }
            CallVirt { receiver, args, .. } | EtsCallByName { receiver, args, .. } => {
                f(*receiver)?;
                for &arg in args {
                    f(arg)?;
                }
            }
            EtsAsyncOp { arg, .. } => {
                if let Some(v) = arg {
                    f(*v)?;
                }
            }
        }
        Continue(())
    }

    /// Visit each SSA operand (use) of this op in exact [`Op::operands`]
    /// order without allocating. Block/const/symbol/func payloads are not SSA
    /// operands and are not visited.
    #[inline]
    pub fn for_each_operand<F: FnMut(ValueId)>(&self, mut f: F) {
        let _ = self.try_for_each_operand(|v| {
            f(v);
            std::ops::ControlFlow::Continue(())
        });
    }

    /// Return `true` iff `target` appears among this op's SSA operands,
    /// short-circuiting on the first match without allocating.
    #[inline]
    pub fn has_operand(&self, target: ValueId) -> bool {
        self.try_for_each_operand(|v| {
            if v == target {
                std::ops::ControlFlow::Break(())
            } else {
                std::ops::ControlFlow::Continue(())
            }
        })
        .is_break()
    }

    /// All SSA operands (uses) of this op. Block/const/symbol/func
    /// payloads are not SSA operands and are not returned.
    ///
    /// Prefer [`Op::for_each_operand`] or [`Op::has_operand`] in hot loops
    /// when a heap-allocated `Vec` is not needed.
    pub fn operands(&self) -> Vec<ValueId> {
        let mut out = match self.arity() {
            Arity::Exact(n) => Vec::with_capacity(n),
            Arity::Variadic => Vec::new(),
        };
        self.for_each_operand(|v| out.push(v));
        out
    }

    /// Visit each mutable SSA operand (use) of this op in exact
    /// [`Op::operands`] order without allocating.
    pub fn for_each_operand_mut<'a, F: FnMut(&'a mut ValueId)>(&'a mut self, mut f: F) {
        use Op::*;
        match self {
            BinaryOp { lhs, rhs, .. } | Compare { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            UnaryOp { operand, .. } => f(operand),
            Mov { src } => f(src),
            LoadConst(_) | AllocObject { .. } | AllocArray { .. } | AllocRegExp { .. } => {}
            AllocClosure { func } => f(func),
            LoadProp { object, .. } => f(object),
            StoreProp { object, value, .. } | StoreOwnPropName { object, value, .. } => {
                f(object);
                f(value);
            }
            LoadPropIdx { object, index } | LoadPropDyn { object, key: index } => {
                f(object);
                f(index);
            }
            StorePropIdx {
                object,
                index,
                value,
            }
            | StorePropDyn {
                object,
                key: index,
                value,
            }
            | StoreOwnPropDyn {
                object,
                key: index,
                value,
                ..
            }
            | StoreOwnPropIdx {
                object,
                index,
                value,
                ..
            } => {
                f(object);
                f(index);
                f(value);
            }
            DefineMethod { object, func, .. } => {
                f(object);
                f(func);
            }
            DeleteProp { object, key } => {
                f(object);
                f(key);
            }
            TestProp { object, key } => {
                f(object);
                match key {
                    PropKey::Name(_) => {}
                    PropKey::Index(k) | PropKey::Dynamic(k) => f(k),
                }
            }
            CopyDataProps { dst, src } => {
                f(dst);
                f(src);
            }
            SetObjectWithProto { proto, obj } => {
                f(proto);
                f(obj);
            }
            ArraySpread { dst, index, src } => {
                f(dst);
                f(index);
                f(src);
            }
            CreateObjectWithExcludedKeys { obj, keys } => {
                f(obj);
                for k in keys {
                    f(k);
                }
            }
            DefineGetterSetterByValue {
                obj,
                key,
                getter,
                setter,
                set_name,
            } => {
                f(obj);
                f(key);
                f(getter);
                f(setter);
                f(set_name);
            }
            GetTemplateObject { literal } => f(literal),
            CreateIterResultObj { value, done } => {
                f(value);
                f(done);
            }
            GetIterator { obj } | GetPropIterator { obj } | GetAsyncIterator { obj } => f(obj),
            IteratorNext { iterator }
            | IteratorReturn { iterator }
            | IteratorThrow { iterator }
            | NextPropName { iterator } => f(iterator),
            NewLexEnv { parent: env, .. }
            | NewLexEnvWithName { parent: env, .. }
            | GetEnv { env, .. }
            | GetLexVar { env, .. } => env.for_each_operand_mut(&mut f),
            PopLexEnv
            | CreatePrivateNames { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | AsyncFunctionEnter
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | Debugger => {}
            PutLexVar { env, value, .. } => {
                env.for_each_operand_mut(&mut f);
                f(value);
            }
            TryGetGlobal { default, .. } => {
                if let Some(v) = default {
                    f(v);
                }
            }
            StoreGlobal { value, .. }
            | StoreGlobalRecord { value, .. }
            | TryStoreGlobal { value, .. }
            | StoreModuleVar { value, .. } => f(value),
            LoadModuleVar { .. } | GetModuleNamespace { .. } => {}
            DynamicImport { specifier } | RequireModule { specifier } => f(specifier),
            Call {
                callee, this, args, ..
            } => {
                f(callee);
                if let Some(t) = this {
                    f(t);
                }
                for arg in args {
                    f(arg);
                }
            }
            DefineFunc { env, captures, .. } => {
                env.for_each_operand_mut(&mut f);
                for cap in captures {
                    f(&mut cap.value);
                }
            }
            DefineClass(d) | DefineSendableClass(d) => {
                if let Some(h) = &mut d.heritage {
                    f(h);
                }
            }
            LoadPrivate { obj, .. } | TestPrivate { obj, .. } => f(obj),
            StorePrivate { obj, value, .. } | DefinePrivate { obj, value, .. } => {
                f(obj);
                f(value);
            }
            Throw { value }
            | ThrowIfSuperNotCalled { value, .. }
            | ThrowConstAssignment { name: value }
            | ThrowIfNotObject { value }
            | ThrowUndefinedIfHoleWithName { value, .. }
            | Await { value }
            | NotifyConcurrentResult { value } => f(value),
            AwaitUncaught { funcobj, value }
            | AsyncResolve { funcobj, value }
            | AsyncReject { funcobj, value }
            | AsyncGeneratorReject {
                genobj: funcobj,
                value,
            } => {
                f(funcobj);
                f(value);
            }
            AsyncGeneratorResolve {
                genobj,
                value,
                done,
            } => {
                f(genobj);
                f(value);
                f(done);
            }
            ThrowUndefinedIfHole { name, value } => {
                f(name);
                f(value);
            }
            CreateGenerator { func } | CreateAsyncGenerator { func } => f(func),
            SuspendGenerator { genobj, value } => {
                f(genobj);
                f(value);
            }
            ResumeGenerator { genobj }
            | GetResumeMode { genobj }
            | SetGeneratorState { genobj, .. } => f(genobj),
            LoadSuper { key, this_value } => match key {
                SuperKey::Name(_) => f(this_value),
                SuperKey::Dynamic(k) => {
                    f(k);
                    f(this_value);
                }
            },
            StoreSuper {
                key,
                this_value,
                value,
            } => {
                f(value);
                f(this_value);
                if let SuperKey::Dynamic(k) = key {
                    f(k);
                }
            }
            Branch { .. } | Unreachable => {}
            CondBranch { cond, .. } => f(cond),
            Switch(d) => f(&mut d.discriminant),
            Return { value } => {
                if let Some(v) = value {
                    f(v);
                }
            }
            Phi { entries } => {
                for entry in entries {
                    f(&mut entry.value);
                }
            }
            StaticUnary { src, .. }
            | StaticCast { src, .. }
            | CheckCast { val: src, .. }
            | StaticInstanceOf { val: src, .. }
            | NewArray { len: src, .. }
            | ArrayLen { arr: src }
            | LoadField { obj: src, .. }
            | StoreStaticField { val: src, .. }
            | EtsLoadByName { obj: src, .. }
            | EtsNullCheck { val: src }
            | EtsTypeOf { val: src }
            | EtsIsTrue { val: src }
            | EtsIsNullValue { val: src } => f(src),
            StaticBinary { lhs, rhs, .. }
            | StaticCompare { lhs, rhs, .. }
            | StoreField {
                obj: lhs, val: rhs, ..
            }
            | LoadElem {
                arr: lhs, idx: rhs, ..
            }
            | EtsStoreByName {
                obj: lhs, val: rhs, ..
            }
            | EtsEquals { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            StoreElem { arr, idx, val, .. } => {
                f(arr);
                f(idx);
                f(val);
            }
            LoadType { .. } | NewObject { .. } | LoadStaticField { .. } | EtsNullValue => {}
            CallStatic { args, .. } => {
                for arg in args {
                    f(arg);
                }
            }
            CallVirt { receiver, args, .. } | EtsCallByName { receiver, args, .. } => {
                f(receiver);
                for arg in args {
                    f(arg);
                }
            }
            EtsAsyncOp { arg, .. } => {
                if let Some(v) = arg {
                    f(v);
                }
            }
        }
    }

    /// Mutable views of all SSA operands, in the same order as
    /// [`Op::operands`]. Single-sourced wrapper over [`Op::for_each_operand_mut`].
    pub fn operands_mut(&mut self) -> Vec<&mut ValueId> {
        let mut out = match self.arity() {
            Arity::Exact(n) => Vec::with_capacity(n),
            Arity::Variadic => Vec::new(),
        };
        self.for_each_operand_mut(|v| out.push(v));
        out
    }

    /// Whether this op produces an SSA result.
    pub fn has_result(&self) -> bool {
        use Op::*;
        !matches!(
            self,
            StoreProp { .. }
                | StorePropIdx { .. }
                | StorePropDyn { .. }
                | StoreOwnPropName { .. }
                | StoreOwnPropDyn { .. }
                | StoreOwnPropIdx { .. }
                | StoreSuper { .. }
                | CopyDataProps { .. }
                | SetObjectWithProto { .. }
                | StorePrivate { .. }
                | DefinePrivate { .. }
                | CreatePrivateNames { .. }
                | PutLexVar { .. }
                | PopLexEnv
                | StoreGlobal { .. }
                | StoreGlobalRecord { .. }
                | TryStoreGlobal { .. }
                | StoreModuleVar { .. }
                | StoreField { .. }
                | StoreStaticField { .. }
                | StoreElem { .. }
                | EtsStoreByName { .. }
                | EtsNullCheck { .. }
                | EtsAsyncOp {
                    kind: EtsAsyncKind::Dispatch,
                    ..
                }
                | SetGeneratorState { .. }
                | NotifyConcurrentResult { .. }
                | Throw { .. }
                | ThrowIfSuperNotCalled { .. }
                | ThrowUndefinedIfHole { .. }
                | ThrowUndefinedIfHoleWithName { .. }
                | ThrowConstAssignment { .. }
                | ThrowIfNotObject { .. }
                | ThrowNotExists
                | ThrowPatternNonCoercible
                | ThrowDeleteSuperProperty
                | Debugger
                | Branch { .. }
                | CondBranch { .. }
                | Switch(_)
                | Return { .. }
                | Unreachable
        )
    }

    /// Whether this op is a block terminator.
    pub fn is_terminator(&self) -> bool {
        matches!(
            self,
            Op::Branch { .. }
                | Op::CondBranch { .. }
                | Op::Switch(_)
                | Op::Return { .. }
                | Op::Unreachable
        )
    }

    /// Whether this op is a phi node.
    pub fn is_phi(&self) -> bool {
        matches!(self, Op::Phi { .. })
    }

    /// The op's declared operand arity (taxonomy table; verifier-checked
    /// against [`Op::operands`] as a drift guard). Variadic ops (`Call`,
    /// `Phi`, `DefineFunc`, `EnvBase`-bearing lexical ops, optional operands,
    /// key enums) are constrained by their own rules — e.g. a phi's entry count
    /// must equal the block's predecessor count.
    pub fn arity(&self) -> Arity {
        use Op::*;
        match self {
            BinaryOp { .. }
            | Compare { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StoreField { .. }
            | LoadElem { .. }
            | EtsStoreByName { .. }
            | EtsEquals { .. } => Arity::Exact(2),
            UnaryOp { .. }
            | Mov { .. }
            | StaticUnary { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadField { .. }
            | StoreStaticField { .. }
            | EtsLoadByName { .. }
            | EtsNullCheck { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsIsNullValue { .. }
            | AllocClosure { .. }
            | LoadProp { .. }
            | GetIterator { .. }
            | GetPropIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | NextPropName { .. }
            | StoreGlobal { .. }
            | StoreGlobalRecord { .. }
            | TryStoreGlobal { .. }
            | StoreModuleVar { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | LoadPrivate { .. }
            | TestPrivate { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | NotifyConcurrentResult { .. }
            | GetAsyncIterator { .. }
            | GetTemplateObject { .. }
            | ThrowUndefinedIfHoleWithName { .. }
            | CondBranch { .. }
            | Switch(_) => Arity::Exact(1),
            LoadConst(_)
            | AllocObject { .. }
            | AllocArray { .. }
            | AllocRegExp { .. }
            | PopLexEnv
            | LoadModuleVar { .. }
            | GetModuleNamespace { .. }
            | CreatePrivateNames { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | AsyncFunctionEnter
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | Debugger
            | Branch { .. }
            | Unreachable
            | LoadType { .. }
            | NewObject { .. }
            | LoadStaticField { .. }
            | EtsNullValue => Arity::Exact(0),
            StoreProp { .. }
            | StoreOwnPropName { .. }
            | DefineMethod { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | CreateIterResultObj { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | DeleteProp { .. }
            | LoadPropIdx { .. }
            | LoadPropDyn { .. }
            | ThrowUndefinedIfHole { .. }
            | SuspendGenerator { .. }
            | AwaitUncaught { .. }
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorReject { .. } => Arity::Exact(2),
            StorePropIdx { .. } | StorePropDyn { .. } => Arity::Exact(3),
            StoreOwnPropDyn { .. } | StoreOwnPropIdx { .. } => Arity::Exact(3),
            ArraySpread { .. } | AsyncGeneratorResolve { .. } | StoreElem { .. } => Arity::Exact(3),
            DefineGetterSetterByValue { .. } => Arity::Exact(5),
            NewLexEnv { .. }
            | NewLexEnvWithName { .. }
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | TestProp { .. }
            | TryGetGlobal { .. }
            | Call { .. }
            | CallStatic { .. }
            | CallVirt { .. }
            | EtsCallByName { .. }
            | EtsAsyncOp { .. }
            | DefineFunc { .. }
            | DefineClass(_)
            | DefineSendableClass(_)
            | CreateObjectWithExcludedKeys { .. }
            | LoadSuper { .. }
            | StoreSuper { .. }
            | Return { .. }
            | Phi { .. } => Arity::Variadic,
        }
    }

    /// Visit every [`ConstId`] referenced directly by this op.
    pub fn for_each_const_id<F: FnMut(ConstId)>(&self, mut f: F) {
        use Op::*;
        match self {
            LoadConst(c) => f(*c),
            AllocObject { shape } => f(*shape),
            AllocArray { shape } => {
                if let Some(c) = shape {
                    f(*c);
                }
            }
            NewLexEnvWithName { scope_names, .. } => f(*scope_names),
            DefineClass(d) | DefineSendableClass(d) => f(d.members),
            CreatePrivateNames { names, .. } => f(*names),
            Switch(d) => {
                for case in &d.cases {
                    f(case.value);
                }
            }
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | AllocRegExp { .. }
            | AllocClosure { .. }
            | LoadProp { .. }
            | StoreProp { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropName { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DefineMethod { .. }
            | DeleteProp { .. }
            | TestProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | CreateObjectWithExcludedKeys { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | TryGetGlobal { .. }
            | StoreGlobal { .. }
            | StoreGlobalRecord { .. }
            | TryStoreGlobal { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | Call { .. }
            | DefineFunc { .. }
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowUndefinedIfHoleWithName { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | LoadSuper { .. }
            | StoreSuper { .. }
            | Branch { .. }
            | CondBranch { .. }
            | Return { .. }
            | Phi { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | LoadType { .. }
            | NewObject { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadField { .. }
            | StoreField { .. }
            | LoadStaticField { .. }
            | StoreStaticField { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | CallStatic { .. }
            | CallVirt { .. }
            | EtsLoadByName { .. }
            | EtsStoreByName { .. }
            | EtsCallByName { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => {}
        }
    }

    /// Visit every [`FuncId`] referenced directly by this op.
    pub fn for_each_func_id<F: FnMut(FuncId)>(&self, mut f: F) {
        use Op::*;
        match self {
            DefineFunc { body, .. }
            | CallStatic { callee: body, .. }
            | CallVirt { callee: body, .. } => f(*body),
            DefineClass(d) | DefineSendableClass(d) => f(d.ctor),
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | LoadConst(_)
            | AllocObject { .. }
            | AllocArray { .. }
            | AllocRegExp { .. }
            | AllocClosure { .. }
            | LoadProp { .. }
            | StoreProp { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropName { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DefineMethod { .. }
            | DeleteProp { .. }
            | TestProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | CreateObjectWithExcludedKeys { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | NewLexEnvWithName { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | TryGetGlobal { .. }
            | StoreGlobal { .. }
            | StoreGlobalRecord { .. }
            | TryStoreGlobal { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | Call { .. }
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | CreatePrivateNames { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowUndefinedIfHoleWithName { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | LoadSuper { .. }
            | StoreSuper { .. }
            | Branch { .. }
            | CondBranch { .. }
            | Switch(_)
            | Return { .. }
            | Phi { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | LoadType { .. }
            | NewObject { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadField { .. }
            | StoreField { .. }
            | LoadStaticField { .. }
            | StoreStaticField { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | EtsLoadByName { .. }
            | EtsStoreByName { .. }
            | EtsCallByName { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => {}
        }
    }

    /// Visit every [`Sym`] referenced directly by this op (including capture
    /// names in [`Op::DefineFunc`]).
    pub fn for_each_sym<F: FnMut(Sym)>(&self, mut f: F) {
        use Op::*;
        match self {
            AllocRegExp { pattern, .. } => f(*pattern),
            LoadProp { name, .. }
            | StoreProp { name, .. }
            | StoreOwnPropName { name, .. }
            | DefineMethod { name, .. }
            | TryGetGlobal { name, .. }
            | StoreGlobal { name, .. }
            | StoreGlobalRecord { name, .. }
            | TryStoreGlobal { name, .. }
            | ThrowUndefinedIfHoleWithName { name, .. }
            | EtsLoadByName { field: name, .. }
            | EtsStoreByName { field: name, .. }
            | EtsCallByName { method: name, .. } => f(*name),
            TestProp { key, .. } => {
                if let PropKey::Name(s) = key {
                    f(*s);
                }
            }
            DefineFunc { captures, .. } => {
                for cap in captures {
                    f(cap.name);
                }
            }
            LoadSuper { key, .. } | StoreSuper { key, .. } => {
                if let SuperKey::Name(s) = key {
                    f(*s);
                }
            }
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | LoadConst(_)
            | AllocObject { .. }
            | AllocArray { .. }
            | AllocClosure { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DeleteProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | CreateObjectWithExcludedKeys { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | NewLexEnvWithName { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | Call { .. }
            | DefineClass(_)
            | DefineSendableClass(_)
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | CreatePrivateNames { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | Branch { .. }
            | CondBranch { .. }
            | Switch(_)
            | Return { .. }
            | Phi { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | LoadType { .. }
            | NewObject { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadField { .. }
            | StoreField { .. }
            | LoadStaticField { .. }
            | StoreStaticField { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | CallStatic { .. }
            | CallVirt { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => {}
        }
    }

    /// Visit every terminator jump target [`BlockId`] of this op (`Branch`,
    /// `CondBranch`, and `Switch` case targets followed by `default_dest`).
    ///
    /// Incoming [`Op::Phi`] predecessor blocks are **not** jump targets and are
    /// not visited here (use [`Op::for_each_block_id`] to visit both).
    pub fn for_each_block_target<F: FnMut(BlockId)>(&self, mut f: F) {
        use Op::*;
        match self {
            Branch { dest } => f(*dest),
            CondBranch {
                true_dest,
                false_dest,
                ..
            } => {
                f(*true_dest);
                f(*false_dest);
            }
            Switch(d) => {
                for case in &d.cases {
                    f(case.target);
                }
                f(d.default_dest);
            }
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | LoadConst(_)
            | AllocObject { .. }
            | AllocArray { .. }
            | AllocRegExp { .. }
            | AllocClosure { .. }
            | LoadProp { .. }
            | StoreProp { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropName { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DefineMethod { .. }
            | DeleteProp { .. }
            | TestProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | CreateObjectWithExcludedKeys { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | NewLexEnvWithName { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | TryGetGlobal { .. }
            | StoreGlobal { .. }
            | StoreGlobalRecord { .. }
            | TryStoreGlobal { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | Call { .. }
            | DefineFunc { .. }
            | DefineClass(_)
            | DefineSendableClass(_)
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | CreatePrivateNames { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowUndefinedIfHoleWithName { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | LoadSuper { .. }
            | StoreSuper { .. }
            | Return { .. }
            | Phi { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | LoadType { .. }
            | NewObject { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadField { .. }
            | StoreField { .. }
            | LoadStaticField { .. }
            | StoreStaticField { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | CallStatic { .. }
            | CallVirt { .. }
            | EtsLoadByName { .. }
            | EtsStoreByName { .. }
            | EtsCallByName { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => {}
        }
    }

    /// Mutably visit every terminator jump target [`BlockId`] of this op in
    /// exact [`Op::for_each_block_target`] order (`Branch`, `CondBranch`, and
    /// `Switch` case targets followed by `default_dest`).
    pub fn for_each_block_target_mut<'a, F: FnMut(&'a mut BlockId)>(&'a mut self, mut f: F) {
        use Op::*;
        match self {
            Branch { dest } => f(dest),
            CondBranch {
                true_dest,
                false_dest,
                ..
            } => {
                f(true_dest);
                f(false_dest);
            }
            Switch(d) => {
                for case in &mut d.cases {
                    f(&mut case.target);
                }
                f(&mut d.default_dest);
            }
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | LoadConst(_)
            | AllocObject { .. }
            | AllocArray { .. }
            | AllocRegExp { .. }
            | AllocClosure { .. }
            | LoadProp { .. }
            | StoreProp { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropName { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DefineMethod { .. }
            | DeleteProp { .. }
            | TestProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | CreateObjectWithExcludedKeys { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | NewLexEnvWithName { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | TryGetGlobal { .. }
            | StoreGlobal { .. }
            | StoreGlobalRecord { .. }
            | TryStoreGlobal { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | Call { .. }
            | DefineFunc { .. }
            | DefineClass(_)
            | DefineSendableClass(_)
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | CreatePrivateNames { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowUndefinedIfHoleWithName { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | LoadSuper { .. }
            | StoreSuper { .. }
            | Return { .. }
            | Phi { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | LoadType { .. }
            | NewObject { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadField { .. }
            | StoreField { .. }
            | LoadStaticField { .. }
            | StoreStaticField { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | CallStatic { .. }
            | CallVirt { .. }
            | EtsLoadByName { .. }
            | EtsStoreByName { .. }
            | EtsCallByName { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => {}
        }
    }

    /// Visit every [`BlockId`] referenced directly by this op (terminator
    /// targets and [`Op::Phi`] incoming edge sources).
    pub fn for_each_block_id<F: FnMut(BlockId)>(&self, mut f: F) {
        if let Op::Phi { entries } = self {
            for entry in entries {
                f(entry.edge.from);
            }
        } else {
            self.for_each_block_target(f);
        }
    }

    /// Visit each mutable [`BlockId`] referenced directly by this op in exact
    /// [`Op::for_each_block_id`] order.
    pub fn for_each_block_id_mut<'a, F: FnMut(&'a mut BlockId)>(&'a mut self, mut f: F) {
        if let Op::Phi { entries } = self {
            for entry in entries {
                f(&mut entry.edge.from);
            }
        } else {
            self.for_each_block_target_mut(f);
        }
    }

    /// Visit each mutable [`ConstId`] referenced directly by this op in exact
    /// [`Op::for_each_const_id`] order.
    pub fn for_each_const_id_mut<'a, F: FnMut(&'a mut ConstId)>(&'a mut self, mut f: F) {
        use Op::*;
        match self {
            LoadConst(c) => f(c),
            AllocObject { shape } => f(shape),
            AllocArray { shape } => {
                if let Some(c) = shape {
                    f(c);
                }
            }
            NewLexEnvWithName { scope_names, .. } => f(scope_names),
            DefineClass(d) | DefineSendableClass(d) => f(&mut d.members),
            CreatePrivateNames { names, .. } => f(names),
            Switch(d) => {
                for case in &mut d.cases {
                    f(&mut case.value);
                }
            }
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | AllocRegExp { .. }
            | AllocClosure { .. }
            | LoadProp { .. }
            | StoreProp { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropName { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DefineMethod { .. }
            | DeleteProp { .. }
            | TestProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | CreateObjectWithExcludedKeys { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | TryGetGlobal { .. }
            | StoreGlobal { .. }
            | StoreGlobalRecord { .. }
            | TryStoreGlobal { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | Call { .. }
            | DefineFunc { .. }
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowUndefinedIfHoleWithName { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | LoadSuper { .. }
            | StoreSuper { .. }
            | Branch { .. }
            | CondBranch { .. }
            | Return { .. }
            | Phi { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | LoadType { .. }
            | NewObject { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadField { .. }
            | StoreField { .. }
            | LoadStaticField { .. }
            | StoreStaticField { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | CallStatic { .. }
            | CallVirt { .. }
            | EtsLoadByName { .. }
            | EtsStoreByName { .. }
            | EtsCallByName { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => {}
        }
    }

    /// Visit each mutable [`FuncId`] referenced directly by this op in exact
    /// [`Op::for_each_func_id`] order.
    pub fn for_each_func_id_mut<'a, F: FnMut(&'a mut FuncId)>(&'a mut self, mut f: F) {
        use Op::*;
        match self {
            DefineFunc { body, .. }
            | CallStatic { callee: body, .. }
            | CallVirt { callee: body, .. } => f(body),
            DefineClass(d) | DefineSendableClass(d) => f(&mut d.ctor),
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | LoadConst(_)
            | AllocObject { .. }
            | AllocArray { .. }
            | AllocRegExp { .. }
            | AllocClosure { .. }
            | LoadProp { .. }
            | StoreProp { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropName { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DefineMethod { .. }
            | DeleteProp { .. }
            | TestProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | CreateObjectWithExcludedKeys { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | NewLexEnvWithName { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | TryGetGlobal { .. }
            | StoreGlobal { .. }
            | StoreGlobalRecord { .. }
            | TryStoreGlobal { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | Call { .. }
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | CreatePrivateNames { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowUndefinedIfHoleWithName { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | LoadSuper { .. }
            | StoreSuper { .. }
            | Branch { .. }
            | CondBranch { .. }
            | Switch(_)
            | Return { .. }
            | Phi { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | LoadType { .. }
            | NewObject { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadField { .. }
            | StoreField { .. }
            | LoadStaticField { .. }
            | StoreStaticField { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | EtsLoadByName { .. }
            | EtsStoreByName { .. }
            | EtsCallByName { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => {}
        }
    }

    /// Visit each mutable [`Sym`] referenced directly by this op in exact
    /// [`Op::for_each_sym`] order.
    pub fn for_each_sym_mut<'a, F: FnMut(&'a mut Sym)>(&'a mut self, mut f: F) {
        use Op::*;
        match self {
            AllocRegExp { pattern, .. } => f(pattern),
            LoadProp { name, .. }
            | StoreProp { name, .. }
            | StoreOwnPropName { name, .. }
            | DefineMethod { name, .. }
            | TryGetGlobal { name, .. }
            | StoreGlobal { name, .. }
            | StoreGlobalRecord { name, .. }
            | TryStoreGlobal { name, .. }
            | ThrowUndefinedIfHoleWithName { name, .. }
            | EtsLoadByName { field: name, .. }
            | EtsStoreByName { field: name, .. }
            | EtsCallByName { method: name, .. } => f(name),
            TestProp { key, .. } => {
                if let PropKey::Name(s) = key {
                    f(s);
                }
            }
            DefineFunc { captures, .. } => {
                for cap in captures {
                    f(&mut cap.name);
                }
            }
            LoadSuper { key, .. } | StoreSuper { key, .. } => {
                if let SuperKey::Name(s) = key {
                    f(s);
                }
            }
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | LoadConst(_)
            | AllocObject { .. }
            | AllocArray { .. }
            | AllocClosure { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DeleteProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | CreateObjectWithExcludedKeys { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | NewLexEnvWithName { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | Call { .. }
            | DefineClass(_)
            | DefineSendableClass(_)
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | CreatePrivateNames { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | Branch { .. }
            | CondBranch { .. }
            | Switch(_)
            | Return { .. }
            | Phi { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | LoadType { .. }
            | NewObject { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadField { .. }
            | StoreField { .. }
            | LoadStaticField { .. }
            | StoreStaticField { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | CallStatic { .. }
            | CallVirt { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => {}
        }
    }

    /// Visit every [`ClassId`] referenced directly by this op.
    ///
    /// Exhaustive over all 125 [`Op`] variants so adding any class-referencing
    /// payload in the future is enforced at compile time.
    pub fn for_each_class_id<F: FnMut(ClassId)>(&self, mut f: F) {
        use Op::*;
        match self {
            CheckCast { target: cid, .. }
            | StaticInstanceOf { target: cid, .. }
            | LoadType { class: cid }
            | NewObject { class: cid }
            | NewArray {
                array_class: cid, ..
            }
            | LoadField { class: cid, .. }
            | StoreField { class: cid, .. }
            | LoadStaticField { class: cid, .. }
            | StoreStaticField { class: cid, .. } => f(*cid),
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | LoadConst(_)
            | AllocObject { .. }
            | AllocArray { .. }
            | AllocRegExp { .. }
            | AllocClosure { .. }
            | LoadProp { .. }
            | StoreProp { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropName { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DefineMethod { .. }
            | DeleteProp { .. }
            | TestProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | CreateObjectWithExcludedKeys { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | NewLexEnvWithName { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | TryGetGlobal { .. }
            | StoreGlobal { .. }
            | StoreGlobalRecord { .. }
            | TryStoreGlobal { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | Call { .. }
            | DefineFunc { .. }
            | DefineClass(_)
            | DefineSendableClass(_)
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | CreatePrivateNames { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowUndefinedIfHoleWithName { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | LoadSuper { .. }
            | StoreSuper { .. }
            | Branch { .. }
            | CondBranch { .. }
            | Switch(_)
            | Return { .. }
            | Phi { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | ArrayLen { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | CallStatic { .. }
            | CallVirt { .. }
            | EtsLoadByName { .. }
            | EtsStoreByName { .. }
            | EtsCallByName { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => {}
        }
    }

    /// Visit each mutable [`ClassId`] referenced directly by this op in exact
    /// [`Op::for_each_class_id`] order.
    pub fn for_each_class_id_mut<'a, F: FnMut(&'a mut ClassId)>(&'a mut self, mut f: F) {
        use Op::*;
        match self {
            CheckCast { target: cid, .. }
            | StaticInstanceOf { target: cid, .. }
            | LoadType { class: cid }
            | NewObject { class: cid }
            | NewArray {
                array_class: cid, ..
            }
            | LoadField { class: cid, .. }
            | StoreField { class: cid, .. }
            | LoadStaticField { class: cid, .. }
            | StoreStaticField { class: cid, .. } => f(cid),
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | LoadConst(_)
            | AllocObject { .. }
            | AllocArray { .. }
            | AllocRegExp { .. }
            | AllocClosure { .. }
            | LoadProp { .. }
            | StoreProp { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropName { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DefineMethod { .. }
            | DeleteProp { .. }
            | TestProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | CreateObjectWithExcludedKeys { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | NewLexEnvWithName { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | TryGetGlobal { .. }
            | StoreGlobal { .. }
            | StoreGlobalRecord { .. }
            | TryStoreGlobal { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | Call { .. }
            | DefineFunc { .. }
            | DefineClass(_)
            | DefineSendableClass(_)
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | CreatePrivateNames { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowUndefinedIfHoleWithName { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | LoadSuper { .. }
            | StoreSuper { .. }
            | Branch { .. }
            | CondBranch { .. }
            | Switch(_)
            | Return { .. }
            | Phi { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | ArrayLen { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | CallStatic { .. }
            | CallVirt { .. }
            | EtsLoadByName { .. }
            | EtsStoreByName { .. }
            | EtsCallByName { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => {}
        }
    }

    /// Visit every `(ClassId, FieldId)` pair referenced directly by this op.
    ///
    /// Exhaustive over all 125 [`Op`] variants so adding any field-referencing
    /// payload in the future is enforced at compile time.
    pub fn for_each_field_ref<F: FnMut(ClassId, FieldId)>(&self, mut f: F) {
        use Op::*;
        match self {
            LoadField { class, field, .. }
            | StoreField { class, field, .. }
            | LoadStaticField { class, field }
            | StoreStaticField { class, field, .. } => f(*class, *field),
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | LoadConst(_)
            | AllocObject { .. }
            | AllocArray { .. }
            | AllocRegExp { .. }
            | AllocClosure { .. }
            | LoadProp { .. }
            | StoreProp { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropName { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DefineMethod { .. }
            | DeleteProp { .. }
            | TestProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | CreateObjectWithExcludedKeys { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | NewLexEnvWithName { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | TryGetGlobal { .. }
            | StoreGlobal { .. }
            | StoreGlobalRecord { .. }
            | TryStoreGlobal { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | Call { .. }
            | DefineFunc { .. }
            | DefineClass(_)
            | DefineSendableClass(_)
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | CreatePrivateNames { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowUndefinedIfHoleWithName { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | LoadSuper { .. }
            | StoreSuper { .. }
            | Branch { .. }
            | CondBranch { .. }
            | Switch(_)
            | Return { .. }
            | Phi { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | LoadType { .. }
            | NewObject { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | CallStatic { .. }
            | CallVirt { .. }
            | EtsLoadByName { .. }
            | EtsStoreByName { .. }
            | EtsCallByName { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => {}
        }
    }

    /// Visit each `(owning_class, &mut FieldId)` referenced directly by this op
    /// in exact [`Op::for_each_field_ref`] order (`owning_class` is passed by
    /// value so callers can inspect the pre-remap [`ClassId`] before mutating
    /// [`ClassId`] slots via [`Op::for_each_class_id_mut`]).
    pub fn for_each_field_ref_mut<'a, F: FnMut(ClassId, &'a mut FieldId)>(&'a mut self, mut f: F) {
        use Op::*;
        match self {
            LoadField { class, field, .. }
            | StoreField { class, field, .. }
            | LoadStaticField { class, field }
            | StoreStaticField { class, field, .. } => f(*class, field),
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | LoadConst(_)
            | AllocObject { .. }
            | AllocArray { .. }
            | AllocRegExp { .. }
            | AllocClosure { .. }
            | LoadProp { .. }
            | StoreProp { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropName { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DefineMethod { .. }
            | DeleteProp { .. }
            | TestProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | CreateObjectWithExcludedKeys { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | NewLexEnvWithName { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | TryGetGlobal { .. }
            | StoreGlobal { .. }
            | StoreGlobalRecord { .. }
            | TryStoreGlobal { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | Call { .. }
            | DefineFunc { .. }
            | DefineClass(_)
            | DefineSendableClass(_)
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | CreatePrivateNames { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowUndefinedIfHoleWithName { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | LoadSuper { .. }
            | StoreSuper { .. }
            | Branch { .. }
            | CondBranch { .. }
            | Switch(_)
            | Return { .. }
            | Phi { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | LoadType { .. }
            | NewObject { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | CallStatic { .. }
            | CallVirt { .. }
            | EtsLoadByName { .. }
            | EtsStoreByName { .. }
            | EtsCallByName { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => {}
        }
    }

    /// Whether this op unconditionally produces a boolean (`Bool` / `U1`) result
    /// from its opcode semantics alone.
    #[must_use]
    pub const fn produces_bool(&self) -> bool {
        match self {
            Op::Compare { .. }
            | Op::TestProp { .. }
            | Op::TestPrivate { .. }
            | Op::DeleteProp { .. }
            | Op::StaticCompare { .. }
            | Op::StaticInstanceOf { .. }
            | Op::EtsEquals { .. }
            | Op::EtsIsTrue { .. }
            | Op::EtsIsNullValue { .. }
            | Op::StaticCast {
                to: StaticScalarTy::U1,
                ..
            }
            | Op::LoadElem {
                elem_ty: StaticElemTy::U1,
                ..
            } => true,
            Op::UnaryOp { op, .. } => op.is_boolean_result(),
            _ => false,
        }
    }

    /// Context-sensitive boolean-result query inspecting `module` constants,
    /// `Mov` chains, and `Phi` inputs when [`Op::produces_bool`] is `false`.
    #[must_use]
    pub fn produces_bool_in(&self, module: &Module) -> bool {
        let is_val_bool = |start: ValueId| -> bool {
            let mut cur = start;
            let limit = module.values.len();
            for _ in 0..=limit {
                let Some(val) = module.value(cur) else {
                    return false;
                };
                if matches!(
                    val.ty,
                    Ty::DynPrim(DynPrim::Bool) | Ty::Static(StaticTy::U1)
                ) {
                    return true;
                }
                match val.def {
                    ValueDef::Const(cid) => {
                        return matches!(module.consts.get(cid), Some(ConstView::Bool(_)));
                    }
                    ValueDef::Inst(iid) => {
                        let Some(inst) = module.inst(iid) else {
                            return false;
                        };
                        if inst.op.produces_bool() {
                            return true;
                        }
                        match &inst.op {
                            Op::LoadConst(cid) => {
                                return matches!(module.consts.get(*cid), Some(ConstView::Bool(_)));
                            }
                            Op::Mov { src } => {
                                if *src == cur {
                                    return false;
                                }
                                cur = *src;
                            }
                            _ => return false,
                        }
                    }
                    ValueDef::Param(_) | ValueDef::ExceptionParam(_) => return false,
                }
            }
            false
        };

        if self.produces_bool() {
            return true;
        }
        match self {
            Op::LoadConst(cid) => matches!(module.consts.get(*cid), Some(ConstView::Bool(_))),
            Op::Mov { src } => is_val_bool(*src),
            Op::Phi { entries } => {
                !entries.is_empty() && entries.iter().all(|entry| is_val_bool(entry.value))
            }
            _ => false,
        }
    }

    /// Coroutine or generator state handle (`funcobj` or `genobj`) consumed by
    /// this op, if any (`#100`).
    ///
    /// Returns `None` for closure-accepting factory ops ([`Op::CreateGenerator`],
    /// [`Op::CreateAsyncGenerator`]), handle-less [`Op::Await`], and
    /// [`Op::AsyncFunctionEnter`].
    #[must_use]
    #[inline]
    pub const fn coroutine_object(&self) -> Option<ValueId> {
        match self {
            Self::AsyncResolve { funcobj, .. }
            | Self::AsyncReject { funcobj, .. }
            | Self::AwaitUncaught { funcobj, .. } => Some(*funcobj),
            Self::SuspendGenerator { genobj, .. }
            | Self::ResumeGenerator { genobj }
            | Self::GetResumeMode { genobj }
            | Self::SetGeneratorState { genobj, .. }
            | Self::AsyncGeneratorResolve { genobj, .. }
            | Self::AsyncGeneratorReject { genobj, .. } => Some(*genobj),
            _ => None,
        }
    }

    /// Semantic data payload (`value`: resolved/rejected/yielded/awaited value)
    /// transferred across a coroutine boundary, never `funcobj`, `genobj`, or
    /// `done` (`#100`).
    #[must_use]
    #[inline]
    pub const fn coroutine_payload(&self) -> Option<ValueId> {
        match self {
            Self::AsyncResolve { value, .. }
            | Self::AsyncReject { value, .. }
            | Self::AsyncGeneratorResolve { value, .. }
            | Self::AsyncGeneratorReject { value, .. }
            | Self::SuspendGenerator { value, .. }
            | Self::Await { value }
            | Self::AwaitUncaught { value, .. } => Some(*value),
            _ => None,
        }
    }

    /// Structured [`CoroutineTransfer`] descriptor for coroutine/generator
    /// value transfers (`#100`).
    ///
    /// [`Op::Await`] carries `None` for `handle`, whereas [`Op::AwaitUncaught`]
    /// carries `Some(funcobj)`.
    #[must_use]
    #[inline]
    pub const fn coroutine_transfer(&self) -> Option<CoroutineTransfer> {
        match self {
            Self::AsyncResolve { funcobj, value } => Some(CoroutineTransfer {
                kind: CoroutinePayloadKind::AsyncResolve,
                handle: Some(*funcobj),
                payload: *value,
            }),
            Self::AsyncReject { funcobj, value } => Some(CoroutineTransfer {
                kind: CoroutinePayloadKind::AsyncReject,
                handle: Some(*funcobj),
                payload: *value,
            }),
            Self::AsyncGeneratorResolve { genobj, value, .. } => Some(CoroutineTransfer {
                kind: CoroutinePayloadKind::AsyncGeneratorResolve,
                handle: Some(*genobj),
                payload: *value,
            }),
            Self::AsyncGeneratorReject { genobj, value } => Some(CoroutineTransfer {
                kind: CoroutinePayloadKind::AsyncGeneratorReject,
                handle: Some(*genobj),
                payload: *value,
            }),
            Self::SuspendGenerator { genobj, value } => Some(CoroutineTransfer {
                kind: CoroutinePayloadKind::Suspend,
                handle: Some(*genobj),
                payload: *value,
            }),
            Self::Await { value } => Some(CoroutineTransfer {
                kind: CoroutinePayloadKind::Await,
                handle: None,
                payload: *value,
            }),
            Self::AwaitUncaught { funcobj, value } => Some(CoroutineTransfer {
                kind: CoroutinePayloadKind::Await,
                handle: Some(*funcobj),
                payload: *value,
            }),
            _ => None,
        }
    }

    /// Structured settlement descriptor for async function and async generator
    /// promise settlement ops (`#100`).
    #[must_use]
    #[inline]
    pub const fn async_settlement(&self) -> Option<AsyncSettlement> {
        match self {
            Self::AsyncResolve { funcobj, value } => Some(AsyncSettlement {
                kind: CoroutinePayloadKind::AsyncResolve,
                handle: *funcobj,
                payload: *value,
                done: None,
                is_reject: false,
                is_generator: false,
            }),
            Self::AsyncReject { funcobj, value } => Some(AsyncSettlement {
                kind: CoroutinePayloadKind::AsyncReject,
                handle: *funcobj,
                payload: *value,
                done: None,
                is_reject: true,
                is_generator: false,
            }),
            Self::AsyncGeneratorResolve {
                genobj,
                value,
                done,
            } => Some(AsyncSettlement {
                kind: CoroutinePayloadKind::AsyncGeneratorResolve,
                handle: *genobj,
                payload: *value,
                done: Some(*done),
                is_reject: false,
                is_generator: true,
            }),
            Self::AsyncGeneratorReject { genobj, value } => Some(AsyncSettlement {
                kind: CoroutinePayloadKind::AsyncGeneratorReject,
                handle: *genobj,
                payload: *value,
                done: None,
                is_reject: true,
                is_generator: true,
            }),
            _ => None,
        }
    }

    /// `true` for [`Op::AsyncResolve`] and [`Op::AsyncGeneratorResolve`] (`#100`).
    #[must_use]
    #[inline]
    pub const fn is_coroutine_resolve(&self) -> bool {
        matches!(
            self,
            Self::AsyncResolve { .. } | Self::AsyncGeneratorResolve { .. }
        )
    }

    /// `true` for [`Op::AsyncReject`] and [`Op::AsyncGeneratorReject`] (`#100`).
    #[must_use]
    #[inline]
    pub const fn is_coroutine_reject(&self) -> bool {
        matches!(
            self,
            Self::AsyncReject { .. } | Self::AsyncGeneratorReject { .. }
        )
    }

    /// Fallibly visit each projected semantic [`ClassMember`] of an [`Op::DefineClass`]
    /// (`is_sendable = false`) or [`Op::DefineSendableClass`] (`is_sendable = true`)
    /// without heap allocation, returning `Ok(())` on all other ops.
    #[inline]
    pub fn try_for_each_class_member<E, F>(&self, module: &Module, f: F) -> Result<(), E>
    where
        F: FnMut(ClassMember) -> Result<(), E>,
    {
        match self {
            Self::DefineClass(d) => d.try_for_each_member(module, false, f),
            Self::DefineSendableClass(d) => d.try_for_each_member(module, true, f),
            _ => Ok(()),
        }
    }

    /// Visit each projected semantic [`ClassMember`] of an [`Op::DefineClass`] or
    /// [`Op::DefineSendableClass`] without heap allocation (no-op on all other ops).
    #[inline]
    pub fn for_each_class_member<F: FnMut(ClassMember)>(&self, module: &Module, f: F) {
        match self {
            Self::DefineClass(d) => d.for_each_member(module, false, f),
            Self::DefineSendableClass(d) => d.for_each_member(module, true, f),
            _ => {}
        }
    }

    /// Fallibly visit each callable [`ClassMethodMember`] of an [`Op::DefineClass`]
    /// (`is_sendable = false`) or [`Op::DefineSendableClass`] (`is_sendable = true`)
    /// without heap allocation, returning `Ok(())` on all other ops.
    #[inline]
    pub fn try_for_each_class_method<E, F>(&self, module: &Module, f: F) -> Result<(), E>
    where
        F: FnMut(ClassMethodMember) -> Result<(), E>,
    {
        match self {
            Self::DefineClass(d) => d.try_for_each_method_member(module, false, f),
            Self::DefineSendableClass(d) => d.try_for_each_method_member(module, true, f),
            _ => Ok(()),
        }
    }

    /// Visit each callable [`ClassMethodMember`] of an [`Op::DefineClass`] or
    /// [`Op::DefineSendableClass`] without heap allocation (no-op on all other ops).
    #[inline]
    pub fn for_each_class_method<F: FnMut(ClassMethodMember)>(&self, module: &Module, f: F) {
        match self {
            Self::DefineClass(d) => d.for_each_method_member(module, false, f),
            Self::DefineSendableClass(d) => d.for_each_method_member(module, true, f),
            _ => {}
        }
    }

    /// Approximate heap bytes owned by this instruction's variable-length or
    /// boxed [`Op`] payload (`Vec` capacities, `Box<[ValueId]>` slices, and
    /// boxed [`DefineClassData`] / [`SwitchData`] allocations) using
    /// 32-bit-safe saturating `u64` arithmetic.
    ///
    /// Exhaustive over all 125 [`Op`] variants so any future heap-carrying
    /// variant is accounted for at compile time.
    #[inline]
    #[must_use]
    pub(crate) fn heap_bytes(&self) -> u64 {
        use Op::*;
        match self {
            CreateObjectWithExcludedKeys { keys, .. } => {
                (keys.capacity() as u64).saturating_mul(std::mem::size_of::<ValueId>() as u64)
            }
            Call { args, .. } => {
                (args.capacity() as u64).saturating_mul(std::mem::size_of::<ValueId>() as u64)
            }
            DefineFunc { captures, .. } => {
                (captures.capacity() as u64).saturating_mul(std::mem::size_of::<Capture>() as u64)
            }
            DefineClass(data) | DefineSendableClass(data) => {
                (std::mem::size_of::<DefineClassData>() as u64).saturating_add(
                    (data.member_attrs.capacity() as u64)
                        .saturating_mul(std::mem::size_of::<MemberAttrs>() as u64),
                )
            }
            CallStatic { args, .. } | CallVirt { args, .. } | EtsCallByName { args, .. } => {
                (args.len() as u64).saturating_mul(std::mem::size_of::<ValueId>() as u64)
            }
            Switch(sw) => (std::mem::size_of::<SwitchData>() as u64).saturating_add(
                (sw.cases.capacity() as u64)
                    .saturating_mul(std::mem::size_of::<SwitchCase>() as u64),
            ),
            Phi { entries } => {
                (entries.capacity() as u64).saturating_mul(std::mem::size_of::<PhiInput>() as u64)
            }
            BinaryOp { .. }
            | UnaryOp { .. }
            | Compare { .. }
            | Mov { .. }
            | LoadConst(_)
            | AllocObject { .. }
            | AllocArray { .. }
            | AllocRegExp { .. }
            | AllocClosure { .. }
            | LoadProp { .. }
            | StoreProp { .. }
            | LoadPropIdx { .. }
            | StorePropIdx { .. }
            | LoadPropDyn { .. }
            | StorePropDyn { .. }
            | StoreOwnPropName { .. }
            | StoreOwnPropDyn { .. }
            | StoreOwnPropIdx { .. }
            | DefineMethod { .. }
            | DeleteProp { .. }
            | TestProp { .. }
            | CopyDataProps { .. }
            | SetObjectWithProto { .. }
            | ArraySpread { .. }
            | DefineGetterSetterByValue { .. }
            | GetTemplateObject { .. }
            | CreateIterResultObj { .. }
            | GetIterator { .. }
            | GetAsyncIterator { .. }
            | IteratorNext { .. }
            | IteratorReturn { .. }
            | IteratorThrow { .. }
            | GetPropIterator { .. }
            | NextPropName { .. }
            | NewLexEnv { .. }
            | NewLexEnvWithName { .. }
            | PopLexEnv
            | GetEnv { .. }
            | GetLexVar { .. }
            | PutLexVar { .. }
            | TryGetGlobal { .. }
            | StoreGlobal { .. }
            | StoreGlobalRecord { .. }
            | TryStoreGlobal { .. }
            | LoadModuleVar { .. }
            | StoreModuleVar { .. }
            | GetModuleNamespace { .. }
            | DynamicImport { .. }
            | RequireModule { .. }
            | LoadPrivate { .. }
            | StorePrivate { .. }
            | DefinePrivate { .. }
            | TestPrivate { .. }
            | CreatePrivateNames { .. }
            | Throw { .. }
            | ThrowIfSuperNotCalled { .. }
            | ThrowUndefinedIfHole { .. }
            | ThrowUndefinedIfHoleWithName { .. }
            | ThrowNotExists
            | ThrowPatternNonCoercible
            | ThrowDeleteSuperProperty
            | ThrowConstAssignment { .. }
            | ThrowIfNotObject { .. }
            | CreateGenerator { .. }
            | CreateAsyncGenerator { .. }
            | SetGeneratorState { .. }
            | SuspendGenerator { .. }
            | ResumeGenerator { .. }
            | GetResumeMode { .. }
            | Await { .. }
            | AwaitUncaught { .. }
            | AsyncFunctionEnter
            | AsyncResolve { .. }
            | AsyncReject { .. }
            | AsyncGeneratorResolve { .. }
            | AsyncGeneratorReject { .. }
            | NotifyConcurrentResult { .. }
            | LoadSymbol
            | LoadNewTarget
            | LoadGlobalObject
            | LoadFunction
            | GetUnmappedArgs
            | CopyRestArgs { .. }
            | LoadSuper { .. }
            | StoreSuper { .. }
            | Branch { .. }
            | CondBranch { .. }
            | Return { .. }
            | Unreachable
            | Debugger
            | StaticUnary { .. }
            | StaticBinary { .. }
            | StaticCompare { .. }
            | StaticCast { .. }
            | CheckCast { .. }
            | StaticInstanceOf { .. }
            | LoadType { .. }
            | NewObject { .. }
            | NewArray { .. }
            | ArrayLen { .. }
            | LoadField { .. }
            | StoreField { .. }
            | LoadStaticField { .. }
            | StoreStaticField { .. }
            | LoadElem { .. }
            | StoreElem { .. }
            | EtsLoadByName { .. }
            | EtsStoreByName { .. }
            | EtsNullCheck { .. }
            | EtsEquals { .. }
            | EtsTypeOf { .. }
            | EtsIsTrue { .. }
            | EtsNullValue
            | EtsIsNullValue { .. }
            | EtsAsyncOp { .. } => 0,
        }
    }
}

#[cfg(test)]
mod tests;
