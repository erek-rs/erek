//! Module graph: the top-level format-independent program container.
//!
//! A [`Module`] describes a *program*: classes, functions, value flow,
//! types, annotations, module records, debug info. It owns the shared
//! identity tables ([`SymbolTable`], [`ConstPool`]) and the global arenas
//! ([`Inst`], [`Block`], [`Value`]) that give ids module-wide uniqueness
//! (T1). It never describes a *file*: no `version`, no `file_type`, no
//! offsets, no register/acc numbering, no literal-array indices, no
//! multi-bucket retention streams, no `num_vregs`/`num_args`.

use crate::consts::ConstPool;
use crate::function::{Block, FunctionData, Inst, Value};
use crate::id::{BlockId, ClassId, ConstId, FieldId, FuncId, InstId, ModuleRecordId, Sym, ValueId};
use crate::symbol::SymbolTable;
use crate::ty::{StaticTy, Ty};

/// Semantic modifier set (replaces format-layer access-flag bit layouts).
///
/// One shared set for classes, methods, and fields; meaningless bits for a
/// given attach site are simply absent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Modifiers(u32);

impl Modifiers {
    /// No modifiers.
    pub const NONE: Self = Self(0);
    /// `public`.
    pub const PUBLIC: Self = Self(1 << 0);
    /// `private`.
    pub const PRIVATE: Self = Self(1 << 1);
    /// `protected`.
    pub const PROTECTED: Self = Self(1 << 2);
    /// `static`.
    pub const STATIC: Self = Self(1 << 3);
    /// `final`.
    pub const FINAL: Self = Self(1 << 4);
    /// `abstract`.
    pub const ABSTRACT: Self = Self(1 << 5);
    /// The class is an interface.
    pub const INTERFACE: Self = Self(1 << 6);
    /// The class is an enum.
    pub const ENUM: Self = Self(1 << 7);
    /// The class is an annotation type.
    pub const ANNOTATION: Self = Self(1 << 8);
    /// `readonly` (ArkTS).
    pub const READONLY: Self = Self(1 << 9);
    /// `native` / host-implemented callable.
    pub const NATIVE: Self = Self(1 << 10);
    /// `@Concurrent` function modifier.
    pub const CONCURRENT: Self = Self(1 << 11);
    /// `@Sendable` class or function modifier.
    pub const SENDABLE: Self = Self(1 << 12);
    /// ECMAScript "use strict" function execution mode.
    pub const STRICT: Self = Self(1 << 13);
    /// External / foreign class, method, or field declaration (e.g. SDK /
    /// `etsstdlib.abc`) carrying no body in this compilation unit.
    pub const EXTERNAL: Self = Self(1 << 14);
    /// Compiler-synthesized entity (`ACC_SYNTHETIC`: lambda carrier, partial,
    /// or accessor helper).
    pub const SYNTHETIC: Self = Self(1 << 15);
    /// Variable-arity callable (`ACC_VARARGS`).
    pub const VARARGS: Self = Self(1 << 16);
    /// Volatile field (`ACC_VOLATILE`).
    pub const VOLATILE: Self = Self(1 << 17);

    /// Whether `other` is fully contained in this set.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether this set shares at least one modifier bit with `other`.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Union of two sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Difference of two sets (`self` with all bits in `other` cleared).
    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl std::ops::BitOr for Modifiers {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl std::ops::BitOrAssign for Modifiers {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = self.union(rhs);
    }
}

/// Semantic role of a [`ClassData`] record in the module (`#107`, `ADR-26`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ClassRole {
    /// Ordinary user or library class, interface, enum, or namespace record.
    #[default]
    Normal,
    /// Synthetic top-level / global container record of a compilation unit.
    Global,
    /// Synthetic module-record carrier class.
    ModuleRecord,
    /// Synthetic metadata-only carrier record.
    Metadata,
}

impl ClassRole {
    /// Whether this class is a synthetic top-level [`Self::Global`] carrier.
    #[must_use]
    pub const fn is_global(self) -> bool {
        matches!(self, Self::Global)
    }

    /// Whether this class is a [`Self::ModuleRecord`] carrier.
    #[must_use]
    pub const fn is_module_record(self) -> bool {
        matches!(self, Self::ModuleRecord)
    }

    /// Whether this class is a [`Self::Metadata`] carrier.
    #[must_use]
    pub const fn is_metadata(self) -> bool {
        matches!(self, Self::Metadata)
    }
}

/// Semantic execution role of a [`FunctionData`] entry in the module (`#107`,
/// `ADR-26`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FuncRole {
    /// Ordinary user/compiler callable, method, constructor, getter/setter, or closure.
    #[default]
    Normal,
    /// Top-level module or script initializer executed at most once per module evaluation.
    ModuleInit,
    /// Class static initializer executed at most once when the class is initialized.
    ClassStaticInit,
    /// Analysis-synthesized harness entry point.
    SyntheticHarness,
}

impl FuncRole {
    /// Whether this function is a single-execution initializer ([`Self::ModuleInit`]
    /// or [`Self::ClassStaticInit`]).
    #[must_use]
    pub const fn is_singleton_init(self) -> bool {
        matches!(self, Self::ModuleInit | Self::ClassStaticInit)
    }

    /// Whether this function is a top-level [`Self::ModuleInit`].
    #[must_use]
    pub const fn is_module_init(self) -> bool {
        matches!(self, Self::ModuleInit)
    }
}

/// Exception-throwing contract of a [`Dialect::StaticArkTS`] functional
/// interface ([`StaticNominalRole::FunctionalInterface`], `#146`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StaticFnThrowKind {
    /// Non-throwing functional interface (`std.core.Function*`).
    #[default]
    NonThrowing,
    /// Throwing functional interface (`std.core.ThrowingFunction*`).
    Throwing,
    /// Rethrowing functional interface (`std.core.RethrowingFunction*`).
    Rethrowing,
}

/// Nominal standard-library or compiler-synthesized class role under
/// [`Dialect::StaticArkTS`] ([`StaticClassType::Nominal`], `#146`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StaticNominalRole {
    /// Ordinary user or library nominal class, interface, or namespace record.
    #[default]
    Regular,
    /// Universal top object reference class (`std.core.Object`), supertype of
    /// all nominal classes (including `std.core.Null`) and fixed arrays.
    ObjectRoot,
    /// Singleton heap `null` value class (`std.core.Null`, materialized by
    /// `ets.ldnullvalue`; distinct from VM `nullptr` / `undefined`).
    NullType,
    /// Boxed wrapper class for a scalar primitive [`StaticTy`] (`U1`, `I8`,
    /// `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`, `F32`, `F64`).
    BoxedPrimitive(StaticTy),
    /// Immutable string reference class (`std.core.String`).
    StringType,
    /// Arbitrary-precision integer class (`std.core.BigInt` / `escompat.BigInt`).
    BigIntType,
    /// Coroutine/promise carrier class (`std.core.Promise`).
    Promise,
    /// Resizable generic array class (`std.core.Array` / `std.core.ReadonlyArray`).
    ResizableArray {
        /// `true` for read-only array views (`ReadonlyArray`), `false` for mutable `Array`.
        readonly: bool,
    },
    /// Base enumeration wrapper class (`std.core.BaseEnum`).
    BaseEnum,
    /// Functional interface (`Function`, `Function{0..16}`, `FunctionR{0..16}`,
    /// `FunctionN`, and throwing/rethrowing variants).
    FunctionalInterface {
        /// Number of fixed formal arguments preceding any rest parameter
        /// (`Some(0..=16)` for arity-specialized `*Function0..16` / `*FunctionR0..16`;
        /// `None` for unspecialized `Function` or variadic `*FunctionN`).
        fixed_arity: Option<u8>,
        /// Whether the functional interface packs trailing arguments into a rest parameter.
        has_rest: bool,
        /// Throwing contract of the functional interface.
        throwing: StaticFnThrowKind,
    },
    /// Abstract lambda base class (`LambdaObject`, `LambdaValue`, `LambdaN`,
    /// `Lambda{0..16}`, `LambdaR{0..16}`).
    LambdaBase {
        /// Fixed formal arity (`None` for `LambdaObject`, `LambdaValue`, and
        /// variadic `LambdaN`; `Some(0..=16)` for arity-specialized bases).
        fixed_arity: Option<u8>,
        /// Whether the lambda base accepts a rest parameter (`LambdaN`, `LambdaR*`).
        has_rest: bool,
    },
    /// Compiler-synthesized concrete closure carrier class.
    LambdaCarrier,
    /// Compiler-synthesized anonymous interface object-literal backing class.
    InterfaceObjectLiteral,
    /// Compiler-synthesized `Partial<T>` wrapper class.
    PartialWrapper,
}

/// Lossless frontend-neutral static type-descriptor shape attached to a
/// [`ClassData`] record (`#146`).
///
/// Format bridges populate [`ClassData::static_type`] once at lift so
/// downstream optimization, call-graph, taint, and decompilation passes query
/// structured type shapes directly without re-parsing raw container descriptor
/// strings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StaticClassType {
    /// Nominal class, interface, enum, stdlib wrapper, or synthetic carrier.
    Nominal(StaticNominalRole),
    /// Fixed-length typed runtime array (`[I`, `[U`, `[L...;`, `[[D`, …),
    /// preserving signed vs. unsigned element types losslessly.
    FixedArray {
        /// Element type (`Ty::Any` for `[A` or non-`Void` [`Ty::Static`] scalar
        /// / [`StaticTy::Reference`] to a non-`PrimitiveReflect` class).
        elem: Ty,
    },
    /// Non-empty direct union member list (`{U...}`), with inline [`Ty::Union`]
    /// slices flattened and deduplicated in encounter order (`N20`).
    Union {
        /// Non-empty deduplicated member types (`Ty::Any` or non-`Void`
        /// [`Ty::Static`]) in encounter order.
        members: Box<[Ty]>,
    },
    /// Reflection pseudo-class target for [`crate::Op::LoadType`] on scalar
    /// primitives, `void`, or `any`.
    PrimitiveReflect(Ty),
}

impl Default for StaticClassType {
    #[inline]
    fn default() -> Self {
        Self::Nominal(StaticNominalRole::Regular)
    }
}

impl StaticClassType {
    /// Extract the [`StaticNominalRole`] when `self` is [`Self::Nominal`], or
    /// `None` for `FixedArray`, `Union`, and `PrimitiveReflect`.
    #[must_use]
    #[inline]
    pub const fn nominal_role(&self) -> Option<StaticNominalRole> {
        match self {
            Self::Nominal(role) => Some(*role),
            Self::FixedArray { .. } | Self::Union { .. } | Self::PrimitiveReflect(_) => None,
        }
    }

    /// Return `true` iff `self` is the default [`Self::Nominal`]`(`[`StaticNominalRole::Regular`]`)`.
    #[must_use]
    #[inline]
    pub const fn is_default_regular(&self) -> bool {
        matches!(self, Self::Nominal(StaticNominalRole::Regular))
    }

    /// Approximate heap bytes owned by this [`StaticClassType`] payload
    /// (boxed [`Self::Union`] member slices and any nested [`Ty::Union`] slices).
    #[must_use]
    #[inline]
    pub(crate) fn heap_bytes(&self) -> u64 {
        match self {
            Self::Nominal(_) => 0,
            Self::FixedArray { elem } | Self::PrimitiveReflect(elem) => Ty::heap_bytes(elem),
            Self::Union { members } => {
                let mut bytes = slice_cap_bytes::<Ty>(members.len());
                for member in members.iter() {
                    bytes = bytes.saturating_add(Ty::heap_bytes(member));
                }
                bytes
            }
        }
    }
}

/// Compiler-synthesized or semantic callable role of a [`FunctionData`] under
/// [`Dialect::StaticArkTS`] (`#146`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StaticCallableRole {
    /// Ordinary user or library method, function, or constructor.
    #[default]
    Regular,
    /// Property getter accessor method (`%%get-*`).
    AccessorGetter,
    /// Property setter accessor method (`%%set-*`).
    AccessorSetter,
    /// Compiler-lowered stackless coroutine implementation body (`%%async-*`).
    AsyncImpl,
    /// Closure / functional-interface `invoke*` / `invokeR*` / `invokeN` /
    /// `$_invoke` dispatch entry.
    ClosureInvoke {
        /// Number of fixed formal parameters preceding any rest parameter
        /// (`Some(0..=16)` for `invoke0..16` / `invokeR0..16`; `None` for
        /// `invokeN` or `$_invoke`).
        fixed_arity: Option<u8>,
        /// Whether trailing arguments are packed into a rest parameter.
        has_rest: bool,
    },
    /// Compiler-lifted lambda body method invoked by a [`StaticNominalRole::LambdaCarrier`].
    LambdaBody,
}

/// Calling-convention and execution dialect of a function or module (`D6`,
/// `ADR-26`).
///
/// `erek-ir` unifies dynamic JS/TS (`.abc` and `.hbc`) and static ArkTS under
/// one SSA IR while keeping per-function calling conventions explicit on
/// [`FunctionData::dialect`] and [`FunctionData::frame_abi`]:
///
/// - [`Dialect::DynamicEcma`]: dynamic ECMAScript / TypeScript execution model
///   (with leading implicit parameter slots governed by [`crate::FrameAbi`],
///   e.g. `[func][new.target][this]` under [`crate::FrameAbi::DYNAMIC_DEFAULT`]
///   or `[this]` under [`crate::FrameAbi::HERMES_DEFAULT`]).
/// - [`Dialect::StaticArkTS`]: `static_core` / `ets2panda` typed frames with
///   **zero** hidden closure or `new.target` slots (`H = 0` via
///   [`crate::FrameSlots::NONE`] on `static` methods; explicit receiver `this`
///   at `params[0]` via [`crate::FrameSlots::STATIC_INSTANCE`] on instance
///   methods and constructors).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Dialect {
    /// Dynamic ECMAScript / TypeScript execution convention.
    #[default]
    DynamicEcma,
    /// Static ArkTS (`static_core` / `ets2panda` typed convention, `#36`).
    StaticArkTS,
}

/// The source language a class was authored in (semantic authoring provenance,
/// decoupled from container execution [`Dialect`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SourceLang {
    /// ECMAScript (JavaScript).
    EcmaScript,
    /// TypeScript.
    TypeScript,
    /// ArkTS (`static_core` / `ets2panda` or dynamic ArkTS).
    ArkTS,
}

/// Semantic function kind (replaces format-layer `FunctionKind`
/// encodings).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FunctionKind {
    /// A plain function or method.
    Function,
    /// A class constructor.
    Constructor,
    /// A getter.
    Getter,
    /// A setter.
    Setter,
    /// A generator function.
    Generator,
    /// An async function.
    Async,
    /// An async generator function.
    AsyncGenerator,
    /// An arrow function (the file's `NC_FUNCTION` — non-constructible,
    /// lexical `this`/`arguments`; concise methods are `None` at the
    /// file level, never NC).
    Arrow,
    /// An async arrow function (the file's `ASYNC_NC_FUNCTION`).
    AsyncArrow,
}

/// A declared signature (format fact #A7: absent on 12+/24 files, hence
/// `Option` on [`FunctionData::sig`]). A declaration, kept separate from
/// the analysis-level [`Ty`] on values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signature {
    /// Declared return type (`None` = no annotation).
    pub return_ty: Option<Ty>,
    /// Declared parameter types; may be shorter than the parameter list.
    pub param_tys: Vec<Ty>,
}

/// An annotation element value. Elements reference only IR-owned
/// identities: constants, classes, fields, and names.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum AnnValue {
    /// A constant from the module's [`ConstPool`].
    Const(ConstId),
    /// A class in the module's class table.
    Class(ClassId),
    /// A field of a class in the module's class table.
    Field(ClassId, FieldId),
    /// A bare name (enum-ish/string-ish annotation payloads).
    Name(Sym),
}

/// A single annotation. Retention-bucket classification in legacy containers
/// folds into one ordered list per attach site at lift; container-specific
/// emission is a lowering concern (`FormatProfile`), not IR content.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Annotation {
    /// The annotation type.
    pub class: ClassId,
    /// `(element name, value)` pairs.
    pub elements: Vec<(Sym, AnnValue)>,
}

/// A class field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldData {
    /// Field name.
    pub name: Sym,
    /// Field type (`Ty::Static` or `Ty::Any` with binding execution semantics
    /// under [`Dialect::StaticArkTS`]).
    pub ty: Ty,
    /// Modifiers.
    pub modifiers: Modifiers,
    /// Initial value, if any (a constant from the module pool).
    pub initial_value: Option<ConstId>,
    /// Annotations (single folded list).
    pub annotations: Vec<Annotation>,
}

impl FieldData {
    /// Whether this field carries [`Modifiers::EXTERNAL`] (declared on an
    /// external / foreign class).
    #[must_use]
    #[inline]
    pub const fn is_external(&self) -> bool {
        self.modifiers.contains(Modifiers::EXTERNAL)
    }

    /// Whether this field carries [`Modifiers::SYNTHETIC`] (`ACC_SYNTHETIC`
    /// compiler-synthesized capture or backing field).
    #[must_use]
    #[inline]
    pub const fn is_synthetic(&self) -> bool {
        self.modifiers.contains(Modifiers::SYNTHETIC)
    }
}

/// Class structure metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassData {
    /// Class descriptor (e.g. `Lfoo/Bar;`) — a name, not a file offset.
    pub descriptor: Sym,
    /// Simple display name.
    pub name: Sym,
    /// Modifiers.
    pub modifiers: Modifiers,
    /// Source language.
    pub source_lang: SourceLang,
    /// Semantic role of this class record (`Normal`, `Global`, `ModuleRecord`,
    /// or `Metadata`).
    pub role: ClassRole,
    /// Structured static type-descriptor shape (`Nominal`, `FixedArray`,
    /// `Union`, or `PrimitiveReflect`; defaults to
    /// `StaticClassType::Nominal(StaticNominalRole::Regular)`).
    pub static_type: StaticClassType,
    /// Superclass, as an index into the module's own class table.
    pub super_class: Option<ClassId>,
    /// Implemented interfaces, as module class-table indices.
    pub interfaces: Vec<ClassId>,
    /// Fields.
    pub fields: Vec<FieldData>,
    /// Methods, as indices into [`Module::functions`].
    pub methods: Vec<FuncId>,
    /// Annotations (single folded list).
    pub annotations: Vec<Annotation>,
    /// Source file name, when known.
    pub source_file: Option<Sym>,
    /// Associated [`ModuleRecord`] in [`Module::module_records`] for multi-module
    /// bundles when this class owns a module record (`None` otherwise).
    pub module_record: Option<ModuleRecordId>,
    /// Per-record scope-names literal array resolved into [`Module::consts`],
    /// when present.
    pub scope_names: Option<ConstId>,
}

impl ClassData {
    /// Construct an empty `EcmaScript` class shell for `descriptor` / `name`
    /// with [`ClassRole::Normal`].
    #[must_use]
    pub fn new(descriptor: Sym, name: Sym) -> Self {
        Self {
            descriptor,
            name,
            modifiers: Modifiers::NONE,
            source_lang: SourceLang::EcmaScript,
            role: ClassRole::Normal,
            static_type: StaticClassType::default(),
            super_class: None,
            interfaces: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            annotations: Vec::new(),
            source_file: None,
            module_record: None,
            scope_names: None,
        }
    }

    /// Whether this class carries [`Modifiers::EXTERNAL`] (an external /
    /// foreign class declaration with no body in this compilation unit).
    #[must_use]
    #[inline]
    pub const fn is_external(&self) -> bool {
        self.modifiers.contains(Modifiers::EXTERNAL)
    }

    /// Whether this class carries [`Modifiers::SYNTHETIC`] (`ACC_SYNTHETIC`
    /// compiler-synthesized lambda, partial, or accessor carrier).
    #[must_use]
    #[inline]
    pub const fn is_synthetic(&self) -> bool {
        self.modifiers.contains(Modifiers::SYNTHETIC)
    }
}

/// ES module declaration set (`import`s, `export`s, and `module_requests`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EsModule {
    /// Import declarations of this module record.
    pub imports: Vec<ImportDecl>,
    /// Export declarations of this module record.
    pub exports: Vec<ExportDecl>,
    /// Module requests with their lazy-import flags, in request order.
    pub module_requests: Vec<ModuleRequest>,
}

/// Module-system flavor and metadata payload of a [`ModuleRecord`] (`#107`,
/// `ADR-26`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModuleRecordKind {
    /// ECMAScript module (`import` / `export` declarations and module requests).
    Esm(EsModule),
    /// CommonJS module (`exports` / `module.exports` / `require`), with an
    /// optional numeric table ID when the container assigns one.
    Cjs {
        /// Optional container CJS module index.
        module_id: Option<u32>,
    },
    /// Bundler-numbered Metro module (`__d` factory registered by numeric `module_id`).
    Metro {
        /// Numeric Metro module ID.
        module_id: u32,
    },
}

/// Frontend-neutral module unit descriptor stored in [`Module::module_records`]
/// (`#107`, `ADR-26`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleRecord {
    /// Logical module name or record identifier.
    pub name: Sym,
    /// Owning carrier class in [`Module::classes`], when backed by a class record.
    pub owner_class: Option<ClassId>,
    /// Module initializer or factory function in [`Module::functions`], when present.
    pub entry_func: Option<FuncId>,
    /// Module-system kind and declaration payload.
    pub kind: ModuleRecordKind,
}

impl ModuleRecord {
    /// Borrow the [`EsModule`] payload when `self.kind` is [`ModuleRecordKind::Esm`].
    #[must_use]
    pub const fn as_esm(&self) -> Option<&EsModule> {
        match &self.kind {
            ModuleRecordKind::Esm(esm) => Some(esm),
            ModuleRecordKind::Cjs { .. } | ModuleRecordKind::Metro { .. } => None,
        }
    }

    /// Mutably borrow the [`EsModule`] payload when `self.kind` is
    /// [`ModuleRecordKind::Esm`].
    #[must_use]
    pub fn as_esm_mut(&mut self) -> Option<&mut EsModule> {
        match &mut self.kind {
            ModuleRecordKind::Esm(esm) => Some(esm),
            ModuleRecordKind::Cjs { .. } | ModuleRecordKind::Metro { .. } => None,
        }
    }
}

/// One entry of a module's module-request list (`N7`):
/// the specifier plus its lazy-import flag. The list is in module-record
/// request order; declarations reference specifiers by content
/// ([`ImportDecl`]/[`ExportDecl`] carry the `Sym`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleRequest {
    /// The module specifier (`"./foo"`, `"pkg/bar"`, …).
    pub specifier: Sym,
    /// Whether the request is lazily imported.
    pub lazy: bool,
}

/// An import declaration — a semantic ES module record (with container request
/// pool indices resolved to the specifier symbols they denote; `N7`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImportDecl {
    /// `import { import_name as local_name } from module_request`.
    Regular {
        /// Binding name in this module.
        local_name: Sym,
        /// Name exported by the source module.
        import_name: Sym,
        /// Module specifier.
        module_request: Sym,
    },
    /// `import * as local_name from module_request`.
    Namespace {
        /// Binding name in this module.
        local_name: Sym,
        /// Module specifier.
        module_request: Sym,
    },
}

/// An export declaration — a semantic ES module record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExportDecl {
    /// `export { local_name as export_name }` (no module request).
    Local {
        /// Binding name in this module.
        local_name: Sym,
        /// Name seen by importers.
        export_name: Sym,
    },
    /// `export { import_name as export_name } from module_request`.
    Indirect {
        /// Name seen by importers.
        export_name: Sym,
        /// Name exported by the source module.
        import_name: Sym,
        /// Module specifier.
        module_request: Sym,
    },
    /// `export * from module_request`.
    Star {
        /// Module specifier.
        module_request: Sym,
    },
}

/// Top-level IR module: owns all identity tables, arenas, and metadata.
///
/// The arenas (`insts`/`blocks`/`values`) are module-global so that every
/// id is unique module-wide — the stable-identity contract (T1) that makes
/// a [`ValueId`] usable as a taint-analysis key across pass pipelines.
#[derive(Clone, Debug, Default)]
pub struct Module {
    /// Default module-level execution [`Dialect`] (`D6`, defaults to
    /// [`Dialect::DynamicEcma`]; individual functions carry [`FunctionData::dialect`]).
    pub dialect: Dialect,
    /// Names as identity (T9).
    pub sym: SymbolTable,
    /// Typed constants, incl. array/object literal shapes.
    pub consts: ConstPool,
    /// Class table. [`StaticTy::Reference`]
    /// and [`crate::function::FunctionData::class_id`] index this.
    pub classes: Vec<ClassData>,
    /// Function table (metadata + body graphs).
    pub functions: Vec<FunctionData>,
    /// Per-unit module records (`Esm`, `Cjs`, `Metro`) for multi-module bundles
    /// (`#107`).
    pub module_records: Vec<ModuleRecord>,
    /// Top-level standalone ES import declarations.
    pub imports: Vec<ImportDecl>,
    /// Top-level standalone ES export declarations.
    pub exports: Vec<ExportDecl>,
    /// Top-level standalone ES module requests with lazy-import flags (`N7`),
    /// in module-record request order.
    pub module_requests: Vec<ModuleRequest>,

    /// Instruction arena.
    pub insts: Vec<Inst>,
    /// Basic block arena.
    pub blocks: Vec<Block>,
    /// SSA value arena.
    pub values: Vec<Value>,
}

impl Module {
    /// An empty [`Dialect::DynamicEcma`] module.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty module configured with an explicit container [`Dialect`].
    #[must_use]
    pub fn with_dialect(dialect: Dialect) -> Self {
        Self {
            dialect,
            ..Self::default()
        }
    }

    /// Look up a function; `None` for out-of-range ids.
    #[must_use]
    pub fn func(&self, id: FuncId) -> Option<&FunctionData> {
        self.functions.get(id.index())
    }

    /// Mutable function lookup; `None` for out-of-range ids.
    #[must_use]
    pub fn func_mut(&mut self, id: FuncId) -> Option<&mut FunctionData> {
        self.functions.get_mut(id.index())
    }

    /// Look up a block; `None` for out-of-range ids.
    #[must_use]
    pub fn block(&self, id: BlockId) -> Option<&Block> {
        self.blocks.get(id.index())
    }

    /// Mutable block lookup; `None` for out-of-range ids.
    #[must_use]
    pub fn block_mut(&mut self, id: BlockId) -> Option<&mut Block> {
        self.blocks.get_mut(id.index())
    }

    /// Look up an instruction; `None` for out-of-range ids.
    #[must_use]
    pub fn inst(&self, id: InstId) -> Option<&Inst> {
        self.insts.get(id.index())
    }

    /// Mutable instruction lookup; `None` for out-of-range ids.
    #[must_use]
    pub fn inst_mut(&mut self, id: InstId) -> Option<&mut Inst> {
        self.insts.get_mut(id.index())
    }

    /// Look up a value; `None` for out-of-range ids.
    #[must_use]
    pub fn value(&self, id: ValueId) -> Option<&Value> {
        self.values.get(id.index())
    }

    /// Look up a class; `None` for out-of-range ids.
    #[must_use]
    pub fn class(&self, id: ClassId) -> Option<&ClassData> {
        self.classes.get(id.index())
    }

    /// Look up a [`ModuleRecord`] by id; `None` for out-of-range ids.
    #[must_use]
    pub fn module_record(&self, id: ModuleRecordId) -> Option<&ModuleRecord> {
        self.module_records.get(id.index())
    }

    /// Mutably look up a [`ModuleRecord`] by id; `None` for out-of-range ids.
    #[must_use]
    pub fn module_record_mut(&mut self, id: ModuleRecordId) -> Option<&mut ModuleRecord> {
        self.module_records.get_mut(id.index())
    }

    /// Look up the [`ModuleRecord`] associated with `cid`, if any.
    #[must_use]
    pub fn class_module_record(&self, cid: ClassId) -> Option<&ModuleRecord> {
        let mid = self.class(cid)?.module_record?;
        self.module_record(mid)
    }

    /// Look up the [`EsModule`] payload associated with `cid`, if `cid` owns an
    /// [`ModuleRecordKind::Esm`] record.
    #[must_use]
    pub fn class_es_module(&self, cid: ClassId) -> Option<&EsModule> {
        self.class_module_record(cid)?.as_esm()
    }

    /// Mutably look up the [`EsModule`] payload associated with `cid`, if `cid`
    /// owns an [`ModuleRecordKind::Esm`] record.
    #[must_use]
    pub fn class_es_module_mut(&mut self, cid: ClassId) -> Option<&mut EsModule> {
        let mid = self.class(cid)?.module_record?;
        self.module_record_mut(mid)?.as_esm_mut()
    }

    /// Append a [`ModuleRecord`] to [`Self::module_records`], automatically
    /// linking `self.classes[cid.index()].module_record = Some(id)` when
    /// `rec.owner_class` names an existing class in [`Self::classes`].
    pub fn add_module_record(&mut self, rec: ModuleRecord) -> ModuleRecordId {
        let id = ModuleRecordId::new(self.module_records.len() as u32);
        let owner = rec.owner_class;
        self.module_records.push(rec);
        if let Some(cid) = owner
            && let Some(cls) = self.classes.get_mut(cid.index())
        {
            cls.module_record = Some(id);
        }
        id
    }

    /// Execution and calling-convention [`Dialect`] of `func`, carried directly
    /// on [`FunctionData::dialect`] (`#107`, `ADR-26`).
    #[must_use]
    pub const fn func_dialect(&self, func: &FunctionData) -> Dialect {
        func.dialect
    }

    /// Approximate total in-memory footprint of this module in bytes.
    ///
    /// Sums `std::mem::size_of::<Self>()` together with the allocated capacities
    /// of all owned arenas and nested heap payloads (`sym`, `consts`, `classes`
    /// and their interfaces/fields/methods/annotations, `module_records`,
    /// top-level `imports`/`exports`/`module_requests`, `functions` and their
    /// signatures/params/blocks/try-regions/debug tables/annotations with
    /// pointer-deduplicated shared `Arc<str>` source text, `blocks`, `insts`
    /// and heap-owning [`crate::Op`] payloads, and `values` including boxed
    /// [`Ty::Union`] slices) using iterative traversal and 32-bit-safe
    /// saturating `u64` arithmetic.
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let mut bytes = (std::mem::size_of::<Self>() as u64)
            .saturating_add(self.sym.approx_heap_bytes())
            .saturating_add(self.consts.approx_heap_bytes())
            .saturating_add(slice_cap_bytes::<ImportDecl>(self.imports.capacity()))
            .saturating_add(slice_cap_bytes::<ExportDecl>(self.exports.capacity()))
            .saturating_add(slice_cap_bytes::<ModuleRequest>(
                self.module_requests.capacity(),
            ))
            .saturating_add(slice_cap_bytes::<ClassData>(self.classes.capacity()))
            .saturating_add(slice_cap_bytes::<ModuleRecord>(
                self.module_records.capacity(),
            ))
            .saturating_add(slice_cap_bytes::<FunctionData>(self.functions.capacity()))
            .saturating_add(slice_cap_bytes::<Block>(self.blocks.capacity()))
            .saturating_add(slice_cap_bytes::<Inst>(self.insts.capacity()))
            .saturating_add(slice_cap_bytes::<Value>(self.values.capacity()));

        for cls in &self.classes {
            bytes = bytes
                .saturating_add(cls.static_type.heap_bytes())
                .saturating_add(slice_cap_bytes::<ClassId>(cls.interfaces.capacity()))
                .saturating_add(slice_cap_bytes::<FieldData>(cls.fields.capacity()))
                .saturating_add(slice_cap_bytes::<FuncId>(cls.methods.capacity()))
                .saturating_add(annotations_heap_bytes(
                    &cls.annotations,
                    cls.annotations.capacity(),
                ));
            for fld in &cls.fields {
                bytes = bytes.saturating_add(fld.ty.heap_bytes()).saturating_add(
                    annotations_heap_bytes(&fld.annotations, fld.annotations.capacity()),
                );
            }
        }

        for rec in &self.module_records {
            if let ModuleRecordKind::Esm(esm) = &rec.kind {
                bytes = bytes
                    .saturating_add(slice_cap_bytes::<ImportDecl>(esm.imports.capacity()))
                    .saturating_add(slice_cap_bytes::<ExportDecl>(esm.exports.capacity()))
                    .saturating_add(slice_cap_bytes::<ModuleRequest>(
                        esm.module_requests.capacity(),
                    ));
            }
        }

        let mut first_source: Option<(usize, usize)> = None;
        let mut extra_sources: Option<crate::collections::DetHashSet<(usize, usize)>> = None;
        for fd in &self.functions {
            if let Some(sig) = &fd.sig {
                if let Some(ret_ty) = &sig.return_ty {
                    bytes = bytes.saturating_add(ret_ty.heap_bytes());
                }
                bytes = bytes.saturating_add(slice_cap_bytes::<Ty>(sig.param_tys.capacity()));
                for pty in &sig.param_tys {
                    bytes = bytes.saturating_add(pty.heap_bytes());
                }
            }
            bytes = bytes
                .saturating_add(slice_cap_bytes::<ValueId>(fd.params.capacity()))
                .saturating_add(slice_cap_bytes::<ValueId>(fd.frame_init_consts.capacity()))
                .saturating_add(slice_cap_bytes::<BlockId>(fd.blocks.capacity()))
                .saturating_add(slice_cap_bytes::<crate::function::TryRegion>(
                    fd.try_regions.capacity(),
                ))
                .saturating_add(annotations_heap_bytes(
                    &fd.annotations,
                    fd.annotations.capacity(),
                ));
            for tr in &fd.try_regions {
                bytes = bytes
                    .saturating_add(slice_cap_bytes::<BlockId>(tr.protected.capacity()))
                    .saturating_add(slice_cap_bytes::<crate::function::Catch>(
                        tr.catches.capacity(),
                    ));
            }
            if let Some(dbg) = &fd.debug {
                if let Some(sc) = &dbg.source_code {
                    let key = (sc.as_ptr() as usize, sc.len());
                    let is_new = if first_source.is_none() {
                        first_source = Some(key);
                        true
                    } else if first_source == Some(key) {
                        false
                    } else {
                        extra_sources
                            .get_or_insert_with(Default::default)
                            .insert(key)
                    };
                    if is_new {
                        let arc_str_bytes = (std::mem::size_of::<usize>() as u64)
                            .saturating_mul(2)
                            .saturating_add(sc.len() as u64);
                        bytes = bytes.saturating_add(arc_str_bytes);
                    }
                }
                bytes = bytes
                    .saturating_add(slice_cap_bytes::<crate::function::LineEntry>(
                        dbg.line_table.capacity(),
                    ))
                    .saturating_add(slice_cap_bytes::<crate::function::ColumnEntry>(
                        dbg.column_table.capacity(),
                    ))
                    .saturating_add(slice_cap_bytes::<crate::function::LocalName>(
                        dbg.local_names.capacity(),
                    ))
                    .saturating_add(slice_cap_bytes::<Sym>(dbg.param_names.capacity()));
                for ln in &dbg.local_names {
                    if let Some(ty) = &ln.ty {
                        bytes = bytes.saturating_add(ty.heap_bytes());
                    }
                }
            }
        }

        for blk in &self.blocks {
            bytes = bytes
                .saturating_add(slice_cap_bytes::<InstId>(blk.insts.capacity()))
                .saturating_add(slice_cap_bytes::<crate::function::Edge>(
                    blk.preds.capacity(),
                ));
        }

        for inst in &self.insts {
            bytes = bytes.saturating_add(inst.op.heap_bytes());
        }

        for val in &self.values {
            bytes = bytes.saturating_add(val.ty.heap_bytes());
        }

        bytes
    }
}

#[inline]
const fn slice_cap_bytes<T>(cap: usize) -> u64 {
    (cap as u64).saturating_mul(std::mem::size_of::<T>() as u64)
}

#[inline]
fn annotations_heap_bytes(anns: &[Annotation], cap: usize) -> u64 {
    let mut bytes = slice_cap_bytes::<Annotation>(cap);
    for ann in anns {
        bytes = bytes.saturating_add(slice_cap_bytes::<(Sym, AnnValue)>(ann.elements.capacity()));
    }
    bytes
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn func_dialect_is_per_function_and_annotations_hash() {
        assert_eq!(Dialect::default(), Dialect::DynamicEcma);
        let mut dyn_mod = Module::new();
        assert_eq!(dyn_mod.dialect, Dialect::DynamicEcma);
        let desc = dyn_mod.sym.intern("LDynArkTS;");
        let mut cls = ClassData::new(desc, desc);
        cls.source_lang = SourceLang::ArkTS;
        dyn_mod.classes.push(cls);

        let fd_dyn = FunctionData::new(ClassId::new(0), desc, FunctionKind::Function);
        assert_eq!(
            dyn_mod.func_dialect(&fd_dyn),
            Dialect::DynamicEcma,
            "dynamic function with SourceLang::ArkTS must keep DynamicEcma ABI"
        );

        let fd_static = FunctionData::with_dialect(
            ClassId::new(0),
            desc,
            FunctionKind::Function,
            Dialect::StaticArkTS,
        );
        assert_eq!(dyn_mod.func_dialect(&fd_static), Dialect::StaticArkTS);

        let static_mod = Module::with_dialect(Dialect::StaticArkTS);
        assert_eq!(static_mod.dialect, Dialect::StaticArkTS);
        assert_eq!(static_mod.func_dialect(&fd_static), Dialect::StaticArkTS);
        assert_eq!(static_mod.func_dialect(&fd_dyn), Dialect::DynamicEcma);

        let ann = Annotation {
            class: ClassId::new(0),
            elements: vec![(desc, AnnValue::Field(ClassId::new(0), FieldId::new(1)))],
        };
        let mut set = HashSet::new();
        assert!(set.insert(ann.clone()));
        assert!(!set.insert(ann));
    }

    #[test]
    fn modifiers_roles_and_module_records_cover_esm_cjs_and_metro() {
        let m_flags = Modifiers::PUBLIC | Modifiers::CONCURRENT | Modifiers::SENDABLE;
        assert!(m_flags.contains(Modifiers::PUBLIC));
        assert!(m_flags.intersects(Modifiers::CONCURRENT | Modifiers::NATIVE));
        assert!(!m_flags.intersects(Modifiers::NATIVE));
        assert!(!Modifiers::NONE.intersects(Modifiers::STATIC));

        assert_eq!(ClassRole::default(), ClassRole::Normal);
        assert!(!ClassRole::Normal.is_global());
        assert!(ClassRole::Global.is_global());
        assert!(ClassRole::ModuleRecord.is_module_record());
        assert!(ClassRole::Metadata.is_metadata());

        assert_eq!(FuncRole::default(), FuncRole::Normal);
        assert!(!FuncRole::Normal.is_singleton_init());
        assert!(!FuncRole::Normal.is_module_init());
        assert!(FuncRole::ModuleInit.is_singleton_init());
        assert!(FuncRole::ModuleInit.is_module_init());
        assert!(FuncRole::ClassStaticInit.is_singleton_init());
        assert!(!FuncRole::ClassStaticInit.is_module_init());
        assert!(!FuncRole::SyntheticHarness.is_singleton_init());

        let mut module = Module::new();
        let c_desc = module.sym.intern("LModA;");
        let mut cls = ClassData::new(c_desc, c_desc);
        assert_eq!(cls.role, ClassRole::Normal);
        assert_eq!(cls.module_record, None);
        cls.role = ClassRole::Global;
        module.classes.push(cls);

        let spec = module.sym.intern("./dep");
        let esm_id = module.add_module_record(ModuleRecord {
            name: c_desc,
            owner_class: Some(ClassId::new(0)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: Vec::new(),
                module_requests: vec![ModuleRequest {
                    specifier: spec,
                    lazy: true,
                }],
            }),
        });
        assert_eq!(module.classes[0].module_record, Some(esm_id));
        assert_eq!(
            module
                .class_es_module(ClassId::new(0))
                .unwrap()
                .module_requests
                .len(),
            1
        );
        module
            .class_es_module_mut(ClassId::new(0))
            .unwrap()
            .module_requests[0]
            .lazy = false;
        assert!(
            !module
                .class_es_module(ClassId::new(0))
                .unwrap()
                .module_requests[0]
                .lazy
        );

        let cjs_name = module.sym.intern("cjs_mod");
        let cjs_id = module.add_module_record(ModuleRecord {
            name: cjs_name,
            owner_class: None,
            entry_func: None,
            kind: ModuleRecordKind::Cjs { module_id: Some(7) },
        });
        assert_eq!(module.module_record(cjs_id).unwrap().as_esm(), None);
        assert_eq!(module.module_record_mut(cjs_id).unwrap().as_esm_mut(), None);

        let metro_name = module.sym.intern("metro_42");
        let metro_id = module.add_module_record(ModuleRecord {
            name: metro_name,
            owner_class: Some(ClassId::new(99)), // out-of-range class is safely ignored by add_module_record
            entry_func: None,
            kind: ModuleRecordKind::Metro { module_id: 42 },
        });
        assert_eq!(
            module.module_record(metro_id).unwrap().kind,
            ModuleRecordKind::Metro { module_id: 42 }
        );
        assert_eq!(module.class_es_module(ClassId::new(99)), None);
        assert_eq!(module.module_record(ModuleRecordId::new(99)), None);
    }

    #[test]
    fn modifiers_strict_and_static_oop_bits_are_orthogonal_and_helpers_work() {
        let all_flags = [
            Modifiers::PUBLIC,
            Modifiers::PRIVATE,
            Modifiers::PROTECTED,
            Modifiers::STATIC,
            Modifiers::FINAL,
            Modifiers::ABSTRACT,
            Modifiers::INTERFACE,
            Modifiers::ENUM,
            Modifiers::ANNOTATION,
            Modifiers::READONLY,
            Modifiers::NATIVE,
            Modifiers::CONCURRENT,
            Modifiers::SENDABLE,
            Modifiers::STRICT,
            Modifiers::EXTERNAL,
            Modifiers::SYNTHETIC,
            Modifiers::VARARGS,
            Modifiers::VOLATILE,
        ];

        assert_eq!(Modifiers::STRICT, Modifiers(1 << 13));
        assert_eq!(Modifiers::EXTERNAL, Modifiers(1 << 14));
        assert_eq!(Modifiers::SYNTHETIC, Modifiers(1 << 15));
        assert_eq!(Modifiers::VARARGS, Modifiers(1 << 16));
        assert_eq!(Modifiers::VOLATILE, Modifiers(1 << 17));

        let mut union_all = Modifiers::NONE;
        for (i, &flag) in all_flags.iter().enumerate() {
            assert_eq!(flag.0.count_ones(), 1);
            assert!(!Modifiers::NONE.intersects(flag));
            for &other in &all_flags[i + 1..] {
                assert!(!flag.intersects(other));
                assert!(!flag.contains(other));
            }
            union_all |= flag;
        }
        assert_eq!(union_all.0.count_ones() as usize, all_flags.len());

        let mut cls = ClassData::new(Sym::new(0), Sym::new(0));
        assert!(!cls.is_external());
        assert!(!cls.is_synthetic());
        cls.modifiers = Modifiers::PUBLIC | Modifiers::EXTERNAL | Modifiers::SYNTHETIC;
        assert!(cls.is_external());
        assert!(cls.is_synthetic());

        let mut fld = FieldData {
            name: Sym::new(1),
            ty: Ty::Any,
            modifiers: Modifiers::VOLATILE,
            initial_value: None,
            annotations: Vec::new(),
        };
        assert!(!fld.is_external());
        assert!(!fld.is_synthetic());
        fld.modifiers |= Modifiers::EXTERNAL | Modifiers::SYNTHETIC;
        assert!(fld.is_external());
        assert!(fld.is_synthetic());
    }

    #[test]
    fn approx_heap_bytes_grows_monotonically_and_deduplicates_shared_source_code() {
        use std::sync::Arc;

        use crate::build::FuncBuilder;
        use crate::consts::Const;
        use crate::frame::FrameAbi;
        use crate::function::{Catch, DebugData, LineEntry, LocalName, TryRegion};
        use crate::op::{
            CallKind, Capture, DefineClassData, EnvBase, MemberAttrs, Op, PhiInput, SwitchCase,
            SwitchData,
        };
        use crate::ty::DynPrim;

        let mut module = Module::new();
        let m0 = module.approx_heap_bytes();
        assert!(m0 > std::mem::size_of::<Module>() as u64);

        // 1. Symbols & constants.
        for i in 0..24u32 {
            let s = module.sym.intern(&format!("sym_{i}"));
            let _ = module.consts.intern(Const::String(s));
        }
        let m_sym_const = module.approx_heap_bytes();
        assert!(m_sym_const > m0);

        let c_arr = module
            .consts
            .push_array([ConstId::new(0), ConstId::new(1), ConstId::new(2)]);
        let m_arr = module.approx_heap_bytes();
        assert!(m_arr > m_sym_const);

        // 2. Classes (interfaces, fields with Ty::Union + annotations, methods) & module records.
        let cls_sym = module.sym.intern("LPkg/Service;");
        let mut cls = ClassData::new(cls_sym, cls_sym);
        cls.interfaces.push(ClassId::new(0));
        cls.annotations.push(Annotation {
            class: ClassId::new(0),
            elements: vec![(cls_sym, AnnValue::Const(c_arr))],
        });
        cls.fields.push(FieldData {
            name: cls_sym,
            ty: Ty::union([Ty::DynPrim(DynPrim::Number), Ty::DynPrim(DynPrim::String)]),
            modifiers: Modifiers::PUBLIC,
            initial_value: Some(ConstId::new(0)),
            annotations: vec![Annotation {
                class: ClassId::new(0),
                elements: vec![(cls_sym, AnnValue::Name(cls_sym))],
            }],
        });
        module.classes.push(cls);
        let m_cls = module.approx_heap_bytes();
        assert!(m_cls > m_arr);

        let _ = module.add_module_record(ModuleRecord {
            name: cls_sym,
            owner_class: Some(ClassId::new(0)),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Namespace {
                    local_name: cls_sym,
                    module_request: cls_sym,
                }],
                exports: vec![ExportDecl::Star {
                    module_request: cls_sym,
                }],
                module_requests: vec![ModuleRequest {
                    specifier: cls_sym,
                    lazy: false,
                }],
            }),
        });
        let m_rec = module.approx_heap_bytes();
        assert!(m_rec > m_cls);

        // 3. Functions, blocks, values (with Ty::Union), and heap-owning Op variants.
        let union_ty = Ty::union([Ty::DynPrim(DynPrim::Bool), Ty::DynPrim(DynPrim::Object)]);
        let fn_a_name = module.sym.intern("alpha");
        let mut b = FuncBuilder::new(
            &mut module,
            fn_a_name,
            FunctionKind::Function,
            Dialect::DynamicEcma,
            FrameAbi::DYNAMIC_DEFAULT,
            &[Ty::Any, Ty::Any, Ty::Any, union_ty.clone(), Ty::Any],
        );
        let p0 = b.param(3).expect("formal 0");
        let p1 = b.param(4).expect("formal 1");
        let arm_a = b.new_block();
        let arm_b = b.new_block();
        let join = b.new_block();
        b.emit_void(Op::Switch(Box::new(SwitchData {
            discriminant: p0,
            cases: vec![SwitchCase::new(ConstId::new(0), arm_a)],
            default_dest: arm_b,
        })));

        b.switch_to_block(arm_a);
        let call_res = b.emit_val(
            Op::Call {
                callee: p0,
                this: None,
                args: vec![p0, p1],
                kind: CallKind::Dynamic,
            },
            union_ty.clone(),
        );
        b.emit_void(Op::Branch { dest: join });

        b.switch_to_block(arm_b);
        let def_fn = b.emit_val(
            Op::DefineFunc {
                body: FuncId::new(0),
                env: EnvBase::Current,
                captures: vec![Capture::new(fn_a_name, p1)],
                length: 2,
            },
            Ty::Any,
        );
        let _def_cls = b.emit_val(
            Op::DefineClass(Box::new(DefineClassData {
                ctor: FuncId::new(0),
                heritage: None,
                members: c_arr,
                member_attrs: vec![MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Function,
                }],
                count: 0,
            })),
            Ty::Any,
        );
        let _static_call = b.emit_val(
            Op::CallStatic {
                callee: FuncId::new(0),
                args: Box::new([p0, def_fn]),
            },
            Ty::Any,
        );
        b.emit_void(Op::Branch { dest: join });

        b.switch_to_block(join);
        let merged = b.emit_val(
            Op::Phi {
                entries: vec![
                    PhiInput::normal(arm_a, call_res),
                    PhiInput::normal(arm_b, def_fn),
                ],
            },
            union_ty.clone(),
        );
        b.ret(Some(merged));
        let fid0 = b.finish();
        let m_fn0 = module.approx_heap_bytes();
        assert!(m_fn0 > m_rec);

        // 4. Function metadata: Signature, TryRegion, DebugData + shared Arc<str> deduplication.
        let shared_src: Arc<str> = Arc::from("x".repeat(4096));
        {
            let fd0 = module.func_mut(fid0).expect("fid0");
            fd0.sig = Some(Signature {
                return_ty: Some(union_ty.clone()),
                param_tys: vec![union_ty.clone()],
            });
            fd0.try_regions.push(TryRegion {
                protected: vec![arm_a],
                catches: vec![Catch {
                    handler: arm_b,
                    exception: p0,
                    type_class: None,
                }],
            });
            fd0.debug = Some(DebugData {
                source_file: Some(fn_a_name),
                source_code: Some(Arc::clone(&shared_src)),
                line_table: vec![LineEntry {
                    inst: InstId::new(0),
                    line: 1,
                }],
                column_table: Vec::new(),
                local_names: vec![LocalName {
                    name: fn_a_name,
                    ty: Some(union_ty),
                    scope: None,
                }],
                param_names: vec![fn_a_name],
                scope_names: None,
            });
        }
        let m_dbg0 = module.approx_heap_bytes();
        assert!(m_dbg0 >= m_fn0 + 4096);

        // Second function sharing the exact same `Arc<str>` must not double-count the 4096B text.
        let fn_b_name = module.sym.intern("beta");
        let mut fd1 = FunctionData::new(ClassId::new(0), fn_b_name, FunctionKind::Function);
        fd1.debug = Some(DebugData {
            source_code: Some(Arc::clone(&shared_src)),
            ..DebugData::default()
        });
        module.functions.push(fd1);
        let m_dbg1 = module.approx_heap_bytes();
        assert!(m_dbg1 >= m_dbg0);
        assert!(
            m_dbg1 - m_dbg0 < 4096,
            "shared Arc<str> source_code must be counted once across functions"
        );
    }
}
