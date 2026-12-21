//! The Stage-A expression tree.
//!
//! This is an *internal* model consumed by Stage-B structuring and Stage-C
//! emission (and exposed to extension authors via [`crate::sugar`]); it is NOT
//! final JS text. Every node corresponds to a row of the op fitness table
//! ([`crate::fitness`]); nodes for ops whose surface-syntax reconstruction
//! is a later-stage fold rule carry their operands verbatim plus a
//! documented fallback/plumbing status ([`NodeStatus`]).
//!
//! Precedence metadata: [`Expr::precedence`] gives the JS operator
//! precedence of the node's root (higher binds tighter; `u8::MAX` for
//! primary expressions) so the Stage-C printer can parenthesize correctly.
//! The Stage-A debug dump ([`crate::dump`]) prints fully parenthesized and
//! therefore never relies on it.

use erek_ir::id::{ConstId, FuncId, ValueId};
use erek_ir::module::FunctionKind;
use erek_ir::op::{BinOp, CallKind, CmpOp, UnOp};

/// How faithfully a node expresses its source op (the fallback-honesty
/// bookkeeping behind the corpus coverage histogram).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NodeStatus {
    /// Direct surface-syntax mapping (fitness class T) or a complete
    /// Stage-A reconstruction of an N-class op.
    Expressed,
    /// A desugaring-plumbing node: semantics preserved verbatim, but the
    /// idiomatic surface form (`for…of`, literal fold, …) is a d-P3 fold
    /// rule. The node keeps every operand so the fold loses nothing.
    Plumbing,
    /// A documented fallback (fitness class H, or an N-class reconstruction
    /// Stage A cannot complete). Loud, never silent.
    Fallback,
}

/// One decoded class method or accessor entry paired directly with its
/// placement and accessor-kind attributes (`#148`), eliminating parallel
/// positional `member_attrs` array indexing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassMember {
    /// Decoded method or accessor property name (`m$<func_idx>` when unnamed).
    pub name: String,
    /// Method body [`FuncId`] in `module.functions`.
    pub func: FuncId,
    /// Optional placement and accessor-kind metadata (`None` when the buffer
    /// omitted per-member attributes, falling back to conservative instance
    /// placement at emission).
    pub attrs: Option<erek_ir::op::MemberAttrs>,
}
/// A literal, rendered from [`erek_ir::Const`] trees.
pub enum Lit {
    /// `undefined`.
    Undefined,
    /// The TDZ hole — has no JS surface syntax; rendered as an annotated
    /// `undefined` by the emitter (a hole read is itself a compiler
    /// artifact the guard-elision rules remove).
    Hole,
    /// Uninitialized runtime accessor descriptor placeholder slot inside an
    /// object or class literal shape ([`erek_ir::Const::AccessorPlaceholder`]);
    /// spliced out when folded with `DefineGetterSetterByValue` or rendered as
    /// `undefined` if left unfolded.
    AccessorPlaceholder,
    /// `null`.
    Null,
    /// A boolean literal.
    Bool(bool),
    /// A number literal as raw `f64` bits (NaN payloads and `-0.0` are
    /// preserved; `consts::render_number` prints the shortest
    /// round-trip form).
    Number(u64),
    /// A signed 64-bit integer literal (`Const::Int64`).
    Int64(i64),
    /// An unsigned 64-bit integer literal (`Const::UInt64`).
    UInt64(u64),
    /// A string literal (unescaped content).
    String(String),
    /// A lone-surrogate string literal as exact UTF-16 code units (#30).
    Utf16(Vec<u16>),
    /// A BigInt literal (decimal repr; printed `n`-suffixed).
    BigInt(String),
    /// An array literal shape (`createarraywithbuffer`).
    Array(Vec<Lit>),
    /// An object literal shape (`createobjectwithbuffer`): `(key, value)`
    /// in source order.
    Object(Vec<(Lit, Lit)>),
    /// A reference to a function in the module's function table (class
    /// member buffers). Emission-level construct — d-P4 resolves it to
    /// the method body.
    MethodRef(FuncId),
}

/// An expression-tree node.
pub enum Expr {
    /// A literal.
    Lit(Lit),
    /// A resolved identifier (global, lexical binding, `arguments`, the
    /// function's own name, …). Already legalized.
    Ident(String),
    /// A reference to a Stage-A temporary (an SSA value that was not
    /// inlinable). The name is legalized and unique within the function.
    Temp {
        /// The SSA value behind the temporary (provenance for d-P3).
        value: ValueId,
        /// The legalized temporary name.
        name: String,
    },
    /// `object.name` (name legalized; emitted as `obj["name"]` by Stage C
    /// when the name is not a legal identifier — [`Expr::PropName`] keeps
    /// the RAW name and [`Expr::PropName::dot_legal`] flag for that decision).
    PropName {
        /// The receiver.
        object: Box<Expr>,
        /// The raw property name.
        name: String,
        /// Whether `name` survived the legalizer unchanged (Stage C may
        /// then use dot form; otherwise computed-string form).
        dot_legal: bool,
    },
    /// `object[index]` with a (usually constant) index.
    PropIndex {
        /// The receiver.
        object: Box<Expr>,
        /// The index.
        index: Box<Expr>,
    },
    /// `object[key]` with a computed key.
    PropDyn {
        /// The receiver.
        object: Box<Expr>,
        /// The computed key.
        key: Box<Expr>,
    },
    /// `object.#name` (private load). The name is resolved through the
    /// private-name registration when possible; otherwise a synthetic
    /// `#p{level}_{slot}` fallback (cosmetic, documented).
    PrivateLoad {
        /// The receiver.
        object: Box<Expr>,
        /// The private name (WITHOUT the leading `#`).
        name: String,
    },
    /// `#name in object`.
    PrivateTest {
        /// The receiver.
        object: Box<Expr>,
        /// The private name (WITHOUT the leading `#`).
        name: String,
    },
    /// `super.name` / `super[key]` (load).
    SuperProp {
        /// `Some(name)` for the named form, `None` + `key` for dynamic.
        name: Option<String>,
        /// The dynamic key (iff `name` is `None`).
        key: Option<Box<Expr>>,
    },
    /// A call. `kind` is kept verbatim for Stage C; the *shape* is already
    /// normalized here per the §5.3 binding table:
    ///
    /// - `Direct`/`Dynamic` → plain `callee(args…)` (`this` recorded;
    ///   `Dynamic` has `this: None`).
    /// - `Apply` → the `.apply(this, argsArray)` shape (`args` is exactly
    ///   `[array]`, `this` is `Some`).
    /// - `New` → `new callee(args…)` (`this: None`).
    /// - `Super*` → the `super(…)` shapes (`callee` is the `super` marker;
    ///   see [`Expr::SuperMarker`]).
    Call {
        /// The callee expression.
        callee: Box<Expr>,
        /// The `this` binding, when the kind carries one.
        this: Option<Box<Expr>>,
        /// The argument expressions, in order.
        args: Vec<Expr>,
        /// The call kind (verbatim from the IR).
        kind: CallKind,
    },
    /// The `super` callee marker (the callee of a `Super*` call).
    SuperMarker,
    /// `import(specifier)`.
    DynamicImport {
        /// The module specifier expression.
        specifier: Box<Expr>,
    },
    /// A unary operation (incl. `delete` via [`UnOp`] extension — see
    /// [`Expr::Delete`] for delete; Inc/Dec are PREFIX forms here).
    Unary {
        /// The operator.
        op: UnOp,
        /// The operand.
        operand: Box<Expr>,
    },
    /// `delete object[key]`.
    Delete {
        /// The target member expression.
        target: Box<Expr>,
    },
    /// A binary arithmetic/bitwise operation.
    Binary {
        /// The operator.
        op: BinOp,
        /// The left operand.
        left: Box<Expr>,
        /// The right operand.
        right: Box<Expr>,
    },
    /// A comparison (incl. `in` / `instanceof`).
    Compare {
        /// The operator.
        op: CmpOp,
        /// The left operand.
        left: Box<Expr>,
        /// The right operand.
        right: Box<Expr>,
    },
    /// `/pattern/flags`.
    RegExp {
        /// The pattern source.
        pattern: String,
        /// The flag string (`dgimsuy` subset, canonical order).
        flags: String,
    },
    /// An object literal from an `AllocObject` shape constant. The
    /// following own-store/spread sequence targeting the same value is
    /// kept as statements (the FOLD into this node is d-P3's desugar
    /// rule; [`crate::recover::builder_hook`] exposes it).
    ObjectLit {
        /// `(key, value)` entries from the shape.
        entries: Vec<(Lit, Lit)>,
    },
    /// An array literal from an `AllocArray` shape constant (`[]` when
    /// the shape is absent).
    ArrayLit {
        /// The elements.
        elements: Vec<Lit>,
    },
    /// A closure: a DEFERRED reference to the body [`FuncId`] (emission-
    /// level construct — d-P4 emits the body). `kind` selects the
    /// `function`/`function*`/`async function`/`async function*` prefix.
    Closure {
        /// The body in the module's function table.
        body: FuncId,
        /// The function's own name (display; legalized at emission).
        name: String,
        /// The function kind (verbatim).
        kind: FunctionKind,
        /// `(name, value)` captured bindings (documentation of the free
        /// variables; the values are expression trees).
        captures: Vec<(String, Expr)>,
    },
    /// A class definition: a DEFERRED reference to the ctor [`FuncId`], the
    /// originating member-buffer [`ConstId`], and the decoded [`ClassMember`]
    /// entries paired directly with their [`erek_ir::op::MemberAttrs`] (`#148`).
    Class {
        /// The constructor.
        ctor: FuncId,
        /// Display name (the ctor's name; legalized at emission).
        name: String,
        /// The `extends` expression, when present.
        heritage: Option<Box<Expr>>,
        /// Originating member-buffer constant pool id (retained for Stage-A
        /// debug dumps and non-array data-shape diagnostics).
        member_buffer: ConstId,
        /// Decoded method and accessor entries paired directly with their
        /// [`erek_ir::op::MemberAttrs`].
        members: Vec<ClassMember>,
        /// `true` for `DefineSendableClass` — fitness class H (no JS
        /// surface syntax); emitted as `class` + `/* sendable */`
        /// annotation at best. Reported as a hard-7 fallback.
        sendable: bool,
    },
    /// `yield value` (the `SuspendGenerator` op). The result is the
    /// resume value — Stage C prints the `x = yield v` form when the
    /// result is used. The `genobj` operand is generator-driver plumbing
    /// and is not kept (its definition, `CreateGenerator`, folds with
    /// `DefineFunc` + `FunctionKind::Generator` at d-P3).
    Yield {
        /// The yielded value.
        value: Box<Expr>,
    },
    /// `yield* expr` (yield delegation). Never produced by Stage A —
    /// the es2abc YieldStar driver loop folds back to this form in
    /// Stage B (`yield_star_fold`, d-P15). The result
    /// is the delegate's completion value (`const ret = yield* f()`).
    YieldStar {
        /// The delegate iterable/iterator expression.
        value: Box<Expr>,
    },
    /// `await value`. `uncaught` records the `AwaitUncaught` form (the
    /// caught-completion wrapper is machine-level and elided).
    Await {
        /// The awaited value.
        value: Box<Expr>,
        /// Whether the source op was `AwaitUncaught`.
        uncaught: bool,
    },
    /// `new.target`.
    NewTarget,
    /// `globalThis`.
    GlobalThis,
    /// The currently executing function object (`LoadFunction`) — the
    /// function's own name where known.
    SelfFunction(String),
    /// The unmapped `arguments` object.
    Arguments,
    /// `CopyRestArgs` — the rest-parameter array (`...rest` at
    /// `start_index`). Parameter-list reconstruction is d-P3/C.
    RestArgs {
        /// Index of the first rest argument.
        start_index: u16,
    },
    /// `GetTemplateObject` — template-literal reconstruction. G4
    /// RESOLVED (d-P10): the literal operand is the vendor pair
    /// `[rawStrings, cookedStrings]` (es2panda
    /// `compiler/base/literals.cpp` `Literals::GetTemplateObject` builds
    /// `templateArg = [rawArr, cookedArr]`; the runtime
    /// `ecmascript/template_string.cpp` `TemplateString::GetTemplateObject`
    /// reads index 0 as raw, index 1 as cooked), and the raw strings
    /// survive verbatim in the file's string table. Emission is a
    /// backtick literal with the raw text (an identity tag reconstructs
    /// the template object); cooked-only is the documented fallback when
    /// raw is genuinely absent. Cache identity (the runtime
    /// `TemplateMap`) is elided by design.
    TemplateObject {
        /// The raw template strings (vendor literal index 0), when the
        /// literal operand resolved — either a const-pool pair array or
        /// the imperative `createemptyarray` + `definefieldbyvalue`
        /// build sequence the frontend emits.
        raw: Option<Vec<Lit>>,
        /// The cooked template strings (vendor literal index 1), when
        /// resolved. Fallback text source when raw is absent.
        cooked: Option<Vec<Lit>>,
    },
    /// Stage-B folded tagged template call (e.g. `` tag`a${x}b` `` or
    /// `` String.raw`a\nb` ``, `#30`).
    ///
    /// # Structural Invariant
    ///
    /// Every well-formed tagged template obeys `quasis.len() == exprs.len() + 1`
    /// (`quasis[0]` precedes `exprs[0]`, and `quasis[i + 1]` trails `exprs[i]`),
    /// enforced by [`Expr::try_tagged_template`] and [`Expr::has_valid_tagged_template_shape`].
    TaggedTemplate {
        /// Tag callee expression (`tag` or `obj.method`).
        tag: Box<Expr>,
        /// Raw quasi strings (`quasis.len() == exprs.len() + 1`).
        quasis: Vec<String>,
        /// Interpolated substitution expressions (`exprs.len() + 1 == quasis.len()`).
        exprs: Vec<Expr>,
    },
    /// `{ value, done }` — the iterator result object. Invisible in
    /// source after the for-of fold (d-P3); kept verbatim meanwhile.
    IterResultObj {
        /// The iteration value.
        value: Box<Expr>,
        /// The done flag.
        done: Box<Expr>,
    },
    /// Desugaring-plumbing nodes for the iteration protocols. Each keeps
    /// its operand verbatim; d-P3 folds the shapes into `for…of` /
    /// `for await…of` / `for…in` / manual `.next()`.
    Iter {
        /// Which protocol op this was.
        op: IterOp,
        /// The object/iterator operand.
        obj: Box<Expr>,
        /// Status: `IteratorReturn`/`IteratorThrow` are fitness class H
        /// (iterator-cleanup protocol) and reported as hard-7 fallbacks.
        status: NodeStatus,
    },
    /// `CreateGenerator` — the generator object for a closure. Plumbing:
    /// folds with `DefineFunc` + `FunctionKind::Generator` at d-P3.
    CreateGenerator {
        /// The closure value.
        func: Box<Expr>,
    },
    /// `ResumeGenerator` / `GetResumeMode` — generator-driver plumbing,
    /// fitness class H (the state-machine encoding; folding it back into
    /// plain `yield` is d-P3 pattern work, R4). Kept as explicit fallback
    /// nodes.
    GeneratorDriver {
        /// `true` for `ResumeGenerator`, `false` for `GetResumeMode`.
        resume: bool,
        /// The generator object.
        genobj: Box<Expr>,
    },
    /// `AsyncResolve` / `AsyncReject` / `AsyncGeneratorReject` — async
    /// promise plumbing, fitness class H (R4). Explicit fallback nodes.
    AsyncDriver {
        /// `true` for resolve, `false` for reject.
        resolve: bool,
        /// The resolution value / rejection reason.
        value: Box<Expr>,
    },
    /// `AsyncGeneratorResolve` — async-generator yield/return step
    /// resolution plumbing, fitness class H (R4). Folds to plain `yield`
    /// or `return` in `async_generator_machine_fold`;
    /// survives as an explicit loud fallback otherwise.
    AsyncGeneratorResolve {
        /// The async generator object.
        genobj: Box<Expr>,
        /// The yielded or returned value.
        value: Box<Expr>,
        /// The boolean `done` flag.
        done: Box<Expr>,
    },
    /// `CopyDataProps` (object spread plumbing): folds into a literal
    /// `{...src}` at d-P3; standalone fallback is `Object.assign`-style
    /// (semantics differ subtly — prefer the fold).
    CopyDataProps {
        /// Destination.
        dst: Box<Expr>,
        /// Source.
        src: Box<Expr>,
    },
    /// `SetObjectWithProto` — `__proto__: proto` inside a literal at
    /// d-P3 (the no-setter semantics match the op; a standalone
    /// `Object.setPrototypeOf` fallback is NOT identical — commented
    /// instead).
    SetObjectWithProto {
        /// The object whose prototype link is set.
        obj: Box<Expr>,
        /// The new prototype.
        proto: Box<Expr>,
    },
    /// `ArraySpread` — `...src` inside an array literal / call-args
    /// reconstruction at d-P3. (The op's result, the new index, is
    /// machine plumbing.)
    ArraySpread {
        /// The destination array.
        dst: Box<Expr>,
        /// The start index.
        index: Box<Expr>,
        /// The source iterable.
        src: Box<Expr>,
    },
    /// `CreateObjectWithExcludedKeys` — rest destructuring
    /// `{a, b, ...rest}` reconstruction at d-P3 (with the sibling
    /// excluded-key loads).
    RestObject {
        /// The source object.
        obj: Box<Expr>,
        /// The excluded key values.
        excluded: Vec<Expr>,
    },
    /// `DefineGetterSetterByValue` — computed-key accessor definition;
    /// folds into literal/class bodies at d-P3.
    DefineGetterSetter {
        /// The target object.
        obj: Box<Expr>,
        /// The computed key.
        key: Box<Expr>,
        /// The getter closure.
        getter: Box<Expr>,
        /// The setter closure.
        setter: Box<Expr>,
    },
    /// `GetModuleNamespace` — the namespace object of an imported module
    /// (ties to `import * as ns` at d-P4).
    ModuleNamespace {
        /// The module slot.
        index: u32,
    },
    /// A Stage-B folded object literal: an `AllocObject` shape plus the
    /// absorbed own-store/spread/proto/method sequence (the d-P3
    /// literal-fold desugar rule). Not produced by
    /// Stage A; [`crate::sugar::fold`] introduces it.
    ObjectBuild {
        /// The entries, in source order.
        entries: Vec<ObjEntry>,
    },
    /// A Stage-B folded array literal (same provenance as
    /// [`Expr::ObjectBuild`]).
    ArrayBuild {
        /// The elements, in source order.
        elements: Vec<ArrayElem>,
    },
    /// The documented fallback node: an op Stage A could not map, with
    /// its operand expressions kept verbatim. Loud, never silent.
    Fallback {
        /// The op name (static, from the fitness table).
        op: &'static str,
        /// Why this is a fallback.
        note: &'static str,
        /// The operand expressions.
        operands: Vec<Expr>,
    },
    /// Stage-B short-circuit logical / nullish-coalescing expression (`&&`, `||`, `??`).
    Logical {
        /// Short-circuit operator.
        op: LogicalOp,
        /// Left operand.
        left: Box<Expr>,
        /// Right operand (evaluated conditionally).
        right: Box<Expr>,
    },
    /// Stage-B ternary conditional expression (`cond ? then_expr : else_expr`).
    Conditional {
        /// Condition expression.
        cond: Box<Expr>,
        /// Consequent expression when `cond` is truthy.
        then_expr: Box<Expr>,
        /// Alternate expression when `cond` is falsy.
        else_expr: Box<Expr>,
    },
    /// Stage-B optional chain (`base?.step0.step1(...)`, non-empty `steps` with `steps[0]` optional).
    OptionalChain {
        /// Base receiver or callee expression.
        base: Box<Expr>,
        /// Non-empty chain steps within a single optional short-circuit scope.
        steps: Vec<OptionalStep>,
    },
    /// ArkTS 1.2 / TypeScript type assertion (`expr as ty`, `#68`).
    TypeAs {
        /// Narrowed or converted value expression.
        expr: Box<Expr>,
        /// Target ArkTS 1.2 type spelling (`int`, `long`, `Foo`, …).
        ty: String,
    },
    /// ArkTS 1.2 / TypeScript postfix non-null assertion (`expr!`, `#68`).
    NonNull {
        /// Checked reference expression.
        expr: Box<Expr>,
    },
    /// ArkTS 1.2 typed array allocation (`new elem_ty[len]` or
    /// `new elem_ty[len][]...`, `#68`).
    StaticNewArray {
        /// Base element type spelling (`int`, `string`, `Foo`, …).
        elem_ty: String,
        /// Additional trailing empty `[]` dimension suffixes (`0` for 1-D `[I`,
        /// `1` for 2-D `[[I`).
        extra_dims: usize,
        /// Array length expression (`i32`).
        len: Box<Expr>,
    },
    /// ArkTS 1.2 stackless coroutine plumbing (`ets.async.{await,unpack,resolve,reject}`, `#68`).
    ///
    /// Folded at Stage B into `await p`, `return v;` / `return;`, and `throw err;`.
    EtsAsync {
        /// Coroutine primitive flavor (`Await`, `Unpack`, `Resolve`, or `Reject`).
        kind: erek_ir::EtsAsyncKind,
        /// Promise, resolution value, or rejection error operand.
        arg: Box<Expr>,
        /// Whether `arg` originated from [`erek_ir::Op::EtsNullValue`] (`ets.ldnullvalue`).
        is_null_sentinel: bool,
    },
}

/// Short-circuit logical or nullish-coalescing operator behind [`Expr::Logical`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LogicalOp {
    /// Logical AND (`&&`).
    And,
    /// Logical OR (`||`).
    Or,
    /// Nullish coalescing (`??`).
    Nullish,
}

/// One member or call step inside an [`Expr::OptionalChain`].
pub enum OptionalStep {
    /// Named property step (`?.name` / `.name`, or `?.["name"]` / `["name"]` when `!dot_legal`).
    PropName {
        /// `true` when prefixed with `?.`, `false` for plain `.` / `[...]`.
        optional: bool,
        /// Raw property name.
        name: String,
        /// Whether `name` is legal in unquoted dot position.
        dot_legal: bool,
    },
    /// Dynamic / indexed property step (`?.[key]` or `[key]`).
    PropDyn {
        /// `true` when prefixed with `?.`, `false` for plain `[key]`.
        optional: bool,
        /// Key or index expression.
        key: Box<Expr>,
    },
    /// Call step (`?.(args)` or `(args)`).
    Call {
        /// `true` when prefixed with `?.`, `false` for plain `(args)`.
        optional: bool,
        /// Call arguments in source evaluation order.
        args: Vec<Expr>,
    },
}

/// One entry of a Stage-B folded object literal ([`Expr::ObjectBuild`]).
pub enum ObjEntry {
    /// `key: value` with a literal key (identifier/string/number form
    /// chosen by the emitter).
    KeyValue(Lit, Expr),
    /// `[computed]: value`.
    Computed(Expr, Expr),
    /// `...src` (`CopyDataProps` inside the builder sequence).
    Spread(Expr),
    /// `__proto__: proto` (`SetObjectWithProto`; the no-setter semantics
    /// match the op exactly).
    Proto(Expr),
    /// `name() { … }` (`DefineMethod`; `func` is the closure node).
    Method(String, Expr),
    /// `get [key]() { … }` / `set [key](v) { … }` — an accessor absorbed
    /// from a `DefineGetterSetterByValue` statement (N74-W4: only the
    /// concise accessor form carries a `[[HomeObject]]` — a getter whose
    /// body references `super` cannot print as `Object.defineProperty`).
    /// The key is a literal name or a computed expression.
    Getter(ObjKey, Expr),
    /// The setter counterpart of [`ObjEntry::Getter`].
    Setter(ObjKey, Expr),
}

/// An object-literal key: a source name or a computed expression.
pub enum ObjKey {
    /// A plain name (`get name() {}`).
    Name(String),
    /// A computed key (`get [expr]() {}`).
    Computed(Box<Expr>),
}

/// One element of a Stage-B folded array literal ([`Expr::ArrayBuild`]).
pub enum ArrayElem {
    /// A plain element.
    Item(Expr),
    /// `...src` (`ArraySpread`).
    Spread(Expr),
}

/// The iteration-protocol op behind an [`Expr::Iter`] node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IterOp {
    /// `GetIterator` (for-of protocol lookup).
    GetIterator,
    /// `GetAsyncIterator` (for-await protocol lookup).
    GetAsyncIterator,
    /// `IteratorNext` (advance).
    Next,
    /// `IteratorReturn` (early-exit cleanup; fitness class H).
    Return,
    /// `IteratorThrow` (cleanup family; fitness class H).
    Throw,
    /// `GetPropIterator` (for-in enumeration).
    GetPropIterator,
    /// `NextPropName` (for-in binding update).
    NextPropName,
}

impl Expr {
    /// Return `true` iff `(quasis, exprs)` satisfies the ECMAScript template
    /// literal structural invariant `quasis.len() == exprs.len() + 1`.
    #[inline]
    #[must_use]
    pub fn has_valid_tagged_template_shape(quasis: &[String], exprs: &[Expr]) -> bool {
        exprs.len().checked_add(1) == Some(quasis.len())
    }

    /// Construct an [`Expr::TaggedTemplate`] after verifying the structural
    /// invariant `quasis.len() == exprs.len() + 1`, returning `None` if
    /// misaligned.
    #[must_use]
    pub fn try_tagged_template(
        tag: Box<Expr>,
        quasis: Vec<String>,
        exprs: Vec<Expr>,
    ) -> Option<Self> {
        Self::has_valid_tagged_template_shape(&quasis, &exprs).then_some(Self::TaggedTemplate {
            tag,
            quasis,
            exprs,
        })
    }

    /// Whether this expression prints with a leading `-` token as a numeric
    /// or BigInt literal (`-0.0`, `-1.0`, `-Infinity`, `-42n`, negative `Int64`).
    ///
    /// In JS grammar, `-1` is a `UnaryExpression` (`Unary` + `NumericLiteral`),
    /// NOT a `PrimaryExpression`, so member access (`(-1.0).constructor`),
    /// exponentiation LHS (`(-2.0) ** x`), and outer unary `+`/`-` (`-(-3.0)`)
    /// must parenthesize it.
    pub fn is_negative_numeric_lit(&self) -> bool {
        match self {
            Expr::Lit(Lit::Number(bits)) => {
                let v = f64::from_bits(*bits);
                !v.is_nan() && v.is_sign_negative()
            }
            Expr::Lit(Lit::Int64(v)) => *v < 0 && *v != i64::MIN,
            Expr::Lit(Lit::BigInt(s)) => s.starts_with('-'),
            _ => false,
        }
    }

    /// The JS operator precedence of this node's root (higher binds
    /// tighter; 20 = primary). Metadata for the Stage-C printer; the
    /// Stage-A dump prints fully parenthesized.
    ///
    /// Levels follow the MDN/ECMA-262 table: 2 = `,` · 3 = `=` ·
    /// 4 = `?:` · 5 = `??` · 6 = `||` · 7 = `&&` · 8 = `|` · 9 = `^` ·
    /// 10 = `&` · 11 = equality · 12 = relational/`in`/`instanceof` ·
    /// 13 = shifts · 14 = `+ -` · 15 = `* / %` · 16 = `**` ·
    /// 17 = unary · 18 = postfix · 19 = `new`/call/member · 20 = primary.
    pub fn precedence(&self) -> u8 {
        match self {
            Expr::Binary { op, .. } => match op {
                BinOp::Exp => 16,
                BinOp::Mul | BinOp::Div | BinOp::Mod => 15,
                BinOp::Add | BinOp::Sub => 14,
                BinOp::Shl | BinOp::Shr | BinOp::Ashr => 13,
                BinOp::BitAnd => 10,
                BinOp::BitXor => 9,
                BinOp::BitOr => 8,
            },
            Expr::Compare { op, .. } => match op {
                CmpOp::Eq | CmpOp::NotEq | CmpOp::StrictEq | CmpOp::StrictNotEq => 11,
                _ => 12,
            },
            Expr::PrivateTest { .. } => 12,
            Expr::Logical { op, .. } => match op {
                LogicalOp::Nullish => 5,
                LogicalOp::Or => 6,
                LogicalOp::And => 7,
            },
            Expr::Conditional { .. } | Expr::TypeAs { .. } => 4,
            Expr::OptionalChain { .. } => 18,
            Expr::Unary { .. }
            | Expr::Delete { .. }
            | Expr::Await { .. }
            | Expr::EtsAsync {
                kind: erek_ir::EtsAsyncKind::Await | erek_ir::EtsAsyncKind::Unpack,
                ..
            } => 17,
            e if e.is_negative_numeric_lit() => 17,
            // `yield`/`yield*` parse as AssignmentExpressions: as the
            // operand of any real operator they MUST be parenthesized
            // (`yield v + w` means `yield (v + w)`).
            Expr::Yield { .. } | Expr::YieldStar { .. } => 2,
            // Object literals are not PrimaryExpressions at statement /
            // member position; giving them the lowest precedence makes the
            // printer parenthesize them inside any operator context (the
            // statement-position rule lives in the emitter).
            Expr::ObjectLit { .. } | Expr::ObjectBuild { .. } => 0,
            // A `function` expression as a callee/operand parenthesizes
            // (`function f(){}()` is a declaration + error, not a call).
            Expr::Closure { .. } => 1,
            Expr::Call { .. }
            | Expr::TaggedTemplate { .. }
            | Expr::PropName { .. }
            | Expr::PropIndex { .. }
            | Expr::PropDyn { .. }
            | Expr::PrivateLoad { .. }
            | Expr::NonNull { .. }
            | Expr::StaticNewArray { .. }
            | Expr::EtsAsync { .. } => 19,
            _ => 20,
        }
    }
}

// ── Iterative Drop / Clone / PartialEq (Issue #88: 256 KiB stack guarantee) ──

impl Lit {
    /// Extract the inner element vector when `self` is [`Lit::Array`].
    #[must_use]
    pub fn into_array(mut self) -> Option<Vec<Lit>> {
        match &mut self {
            Lit::Array(items) => Some(std::mem::take(items)),
            _ => None,
        }
    }

    /// Extract the inner string when `self` is [`Lit::String`].
    #[must_use]
    pub fn into_string(mut self) -> Option<String> {
        match &mut self {
            Lit::String(s) => Some(std::mem::take(s)),
            _ => None,
        }
    }
}

/// Whether `e` is a nullish literal (`undefined`, `null`, TDZ hole, or accessor
/// placeholder) whose `IsLooselyEqual` (`==` / `!=`) comparison never invokes
/// `ToPrimitive` on the other operand (ECMA-262 §7.2.14).
#[inline]
pub(crate) fn is_nullish_lit(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Lit(Lit::Undefined | Lit::Null | Lit::Hole | Lit::AccessorPlaceholder)
    )
}

/// Whether `e` is a primitive literal (excluding allocating/callable `Array`,
/// `Object`, and `MethodRef` shapes) so loose comparison between two primitive
/// literals never invokes `ToPrimitive`.
#[inline]
pub(crate) fn is_primitive_lit(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Lit(lit)
            if !matches!(lit, Lit::Array(_) | Lit::Object(_) | Lit::MethodRef(_))
    )
}

mod traits;
