//! Format-independent Static Single Assignment (SSA) intermediate
//! representation, CFG & Semi-NCA dominance infrastructure, on-the-fly Braun
//! SSA constructor ([`ssa_build`]), dominance-tree CSSA register allocator
//! ([`regalloc`]), and structural/dominance verifier ([`verify`]).
//!
//! `erek-ir` sits at Layer 2 of the `erek` dependency ring with **zero internal
//! workspace dependencies** (`Cargo.toml` depends solely on `bitflags`,
//! `hashbrown`, and `thiserror`, with `#![forbid(unsafe_code)]`,
//! `#![deny(missing_docs)]`, and zero recursion). Layer 1 container codecs
//! (`erek-abc`, `erek-hbc`, `erek-pkg`) sit independently at Layer 1 with zero
//! `erek-ir` dependency and are bridged to Layer 2 `erek-ir` by `erek-abc-ir`
//! and `erek-hbc-ir`, while IR pass and analysis engines (`erek-opt`,
//! `erek-analysis`, `erek-taint`, `erek-decompile`) build directly on this
//! crate.
//!
//! # Core Architectural Boundary & Format Independence
//!
//! The IR describes a **program** — classes, functions, SSA value flow, types,
//! annotations, module records, and source-level debug info — never a
//! serialized **file**:
//!
//! - Zero `.abc` or `.hbc` header versions, raw 32-bit byte offsets, entity
//!   pool indices, ULEB128 widths, literal-array table offsets, or
//!   register-width opcode variants (`ADR-01`). When lift/CLI consumers
//!   optionally correlate lifted [`InstId`]s back to originating
//!   method-relative `[start_pc, end_pc)` byte ranges, those spans live
//!   exclusively in an external [`BytecodeProvenance`] ([`BytecodeSpan`]) side
//!   table rather than inside [`Module`] or [`Inst`].
//! - Arena-indexed `u32` newtypes ([`FuncId`], [`BlockId`], [`InstId`],
//!   [`ValueId`], [`ConstId`], [`ClassId`], [`FieldId`], [`ModuleRecordId`],
//!   [`Sym`]) backed by contiguous append-only `Vec` tables on [`Module`],
//!   keeping identifiers `Copy`, hashable, and bit-exact deterministic (`N20`).
//! - Lossless string interning in [`SymbolTable`] (valid UTF-8 in flat
//!   `Arc`-shared arenas plus raw MUTF-8 / lone-surrogate side storage),
//!   immutable display symbolication overlays in [`SymbolOverlay`], and flat
//!   [`ConstId`]-linked literal shapes in [`ConstPool`].
//! - Zero container annotation strings anywhere in `erek-ir` (mechanically
//!   enforced by `tests/ir_neutrality_gate.rs`): calling-convention slots live
//!   on [`FunctionData::frame_abi`], execution dialect on
//!   [`FunctionData::dialect`], semantic entity roles on [`ClassData::role`]
//!   and [`FunctionData::role`], and module linkage on [`ModuleRecord`].
//!
//! ## `Module` & Arena Layout
//!
//! | Arena / Table | Purpose |
//! | :--- | :--- |
//! | [`SymbolTable`] (`module.sym`) | Flat-arena (`Arc`-backed `text` + `offs` + sorted `cold` raw-MUTF-8 side table) string interner ([`Sym`]) with droppable `HashTable<u32>` deduplication index ([`SymbolTable::drop_index`]) and `< u32::MAX` bounds (`ADR-09`, `ADR-23`) |
//! | [`ConstPool`] (`module.consts`) | Packed flat constant arena (`HashTable<u32>` deduplication index, [`ConstPool::drop_index`], zero per-entry composite `Vec` allocations, borrowed [`ConstView`] access) covering scalars, `Int64`/`UInt64`, `AccessorPlaceholder`, `ArrayLiteral`, `TypedArrayLiteral`, paired [`ObjectEntry`] `ObjectLiteral`, and `MethodRef`, paired with cycle-safe iterative `MethodRef` walkers and whole-pool memoized [`consts::ConstMethodIndex`] (`ADR-17`, `ADR-18`, `ADR-23`) |
//! | `classes: Vec<`[`ClassData`]`>` | Classes, interfaces, enums, array descriptors, and synthetic carriers with [`ClassRole`] (`Normal`, `Global`, `ModuleRecord`, `Metadata`), [`module::StaticClassType`] (`Nominal(`[`module::StaticNominalRole`]`)`, `FixedArray`, `Union`, `PrimitiveReflect`), [`SourceLang`] (`EcmaScript`, `TypeScript`, `ArkTS`), [`Modifiers`], `super_class`, `interfaces`, `fields` ([`FieldData`]), `methods`, `annotations`, optional `module_record`, and `scope_names` |
//! | `module_records: Vec<`[`ModuleRecord`]`>` | Frontend-neutral module units ([`ModuleRecordKind`]: `Esm(`[`EsModule`]`)`, `Cjs { module_id }`, `Metro { module_id }`) with optional `owner_class: Option<ClassId>` and `entry_func: Option<FuncId>` (`ADR-26`) |
//! | `functions: Vec<`[`FunctionData`]`>` | Functions with per-function [`Dialect`], frontend-populated [`FrameAbi`] (`slots`, `has_extra_argc`, `explicit`), [`FuncRole`] (`Normal`, `ModuleInit`, `ClassStaticInit`, `SyntheticHarness`), [`module::StaticCallableRole`], [`FunctionKind`], [`Signature`], `params`, `frame_init_consts`, `blocks`, `try_regions`, `annotations`, and [`DebugData`] |
//! | `blocks: Vec<`[`Block`]`>` | Basic blocks holding `preds: Vec<`[`Edge`]`>` ([`EdgeKind::Normal`], [`EdgeKind::Exceptional`]) and ordered `insts: Vec<InstId>` (leading [`Op::Phi`] prefix + body + trailing terminator) |
//! | `insts: Vec<`[`Inst`]`>` | Instructions (`op: Op`, `result: Option<ValueId>`, `block: BlockId`, `loc: Option<`[`Loc`]`>`) |
//! | `values: Vec<`[`Value`]`>` | SSA values (`def: `[`ValueDef`] — `Inst(InstId)`, `Param(u16)`, `ExceptionParam(BlockId)`, `Const(ConstId)` — and `ty: `[`Ty`]) |
//!
//! # `Op` Taxonomy (`125` Variants), Effects & Orthogonal Static Typed IR
//!
//! ## Closed `125`-Variant `Op` Enum ([`op`], `size_of::<Op>() <= 40` B)
//!
//! [`Op`] collapses register-width and call-arity bytecode encodings into `125`
//! orthogonal semantic operations:
//!
//! 1. **Dynamic ECMAScript (`97` variants)**:
//!    - Canonical left-to-right arithmetic/bitwise [`Op::BinaryOp`]
//!      (`{ op, lhs, rhs }`), [`Op::UnaryOp`], [`Op::Compare`]
//!      (`{ op, lhs, rhs }`), [`Op::Mov`], and [`Op::LoadConst`];
//!    - Distinct allocation sites ([`Op::AllocObject`], [`Op::AllocArray`],
//!      [`Op::AllocRegExp`], [`Op::AllocClosure`]);
//!    - Named, integer-indexed, and computed-key property, own-property
//!      ([`OwnStoreKind`]), super ([`SuperKey`]), and private-slot accesses,
//!      plus iterator protocol ops;
//!    - First-class lexical, global, and module bindings via [`EnvBase`]
//!      (`Current` or explicit SSA `Value(ValueId)`), [`Op::LoadModuleVar`],
//!      [`Op::RequireModule`], and [`Op::DynamicImport`];
//!    - Unified [`Op::Call`] parameterized by [`CallKind`], [`Op::DefineFunc`]
//!      with explicit [`Capture`]s, and boxed [`DefineClassData`]
//!      ([`Op::DefineClass`], [`Op::DefineSendableClass`]);
//!    - Generator/async suspension ops ([`CoroutineTransfer`]), TDZ/super
//!      guards, [`Op::Phi`] ([`PhiInput`]), void throwing [`Op::Throw`]
//!      (followed by terminator [`Op::Unreachable`] on unconditional throw
//!      paths), and the five block terminators ([`Op::is_terminator`]:
//!      [`Op::Branch`], [`Op::CondBranch`],
//!      [`Op::Switch`]`(Box<`[`SwitchData`]`>)` ([`SwitchCase`]),
//!      [`Op::Return`], and [`Op::Unreachable`]).
//! 2. **Orthogonal [`Dialect::StaticArkTS`] Typed Operations (`28` variants)**:
//!    Dynamic JS operators carry `ToPrimitive` / `valueOf` / `Proxy` side
//!    effects and are **never** overloaded with static fixed-width semantics.
//!    Under [`Dialect::StaticArkTS`]:
//!    - **Typed scalar compute & conversions**: [`Op::StaticUnary`]
//!      ([`StaticUnOp`]: `Neg`, `BitNot`, `FNeg` over [`StaticScalarTy`]),
//!      [`Op::StaticBinary`] ([`StaticBinOp`]: `Add`, `Sub`, `Mul`, `Div`,
//!      `UDiv`, `Rem`, `URem`, `Shl`, `Shr`, `Ashr`, `BitAnd`, `BitOr`,
//!      `BitXor`, `Cmp`, `UCmp`, `FCmpg`, `FCmpl`), [`Op::StaticCompare`]
//!      ([`StaticCmpOp`]: `Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge` over
//!      [`StaticCmpTy`]), and [`Op::StaticCast`];
//!    - **OOP type checks & heap allocation**: [`Op::CheckCast`]
//!      (`{ val, target, non_null }`), [`Op::StaticInstanceOf`],
//!      [`Op::LoadType`], [`Op::NewObject`] (combined `initobj*` bytecodes
//!      decompose deterministically at lift into `obj = NewObject { class }`
//!      followed by `CallStatic { callee: ctor, args: [obj, ...] }`),
//!      [`Op::NewArray`], and [`Op::ArrayLen`];
//!    - **Typed field & array memory**: [`Op::LoadField`], [`Op::StoreField`],
//!      [`Op::LoadStaticField`], [`Op::StoreStaticField`], [`Op::LoadElem`],
//!      and [`Op::StoreElem`] ([`StaticElemTy`]);
//!    - **Static/virtual dispatch, `ets.*` dynamic-name & stackless async**:
//!      [`Op::CallStatic`], [`Op::CallVirt`], [`Op::EtsLoadByName`],
//!      [`Op::EtsStoreByName`], [`Op::EtsCallByName`], [`Op::EtsNullCheck`],
//!      [`Op::EtsEquals`], [`Op::EtsTypeOf`], [`Op::EtsIsTrue`],
//!      [`Op::EtsNullValue`], [`Op::EtsIsNullValue`], and [`Op::EtsAsyncOp`]
//!      ([`EtsAsyncKind`]: `Await`, `Dispatch`, `Unpack`, `Resolve`, `Reject`).
//!
//! All consumers inspect and mutate instructions through exhaustive
//! single-point visitors and queries on [`Op`] (`for_each_operand[_mut]`,
//! `for_each_{const_id,func_id,class_id,field_ref,sym,block_target}[_mut]`,
//! `effects`, `effects_in`, `has_result`, `is_terminator`, `arity`,
//! `coroutine_object`, `coroutine_payload`, `coroutine_transfer`,
//! `async_settlement`), zero-allocation Floyd cycle-safe carrier peeling in
//! [`query`] ([`query::CarrierPolicy`], [`query::peel_value`], [`peel_movs`]),
//! and [`Dialect::StaticArkTS`] dominated cast / erasure-bridge queries
//! ([`query::DominatedStaticCasts`], [`query::verify_static_erasure_bridge`]).
//!
//! ## Two-Tier Effects & First-Use `<cctor>` Class Initialization Soundness ([`effects`])
//!
//! - **Untyped baseline ([`Op::effects`])**: sound over-approximation across
//!   [`MemClasses`], [`effects::AllocKind`], `may_throw`, and
//!   [`effects::CallEffect`]. In dynamic JS, only unconditionally coercion-free
//!   ops (`UnOp::{LogicalNot, IsTrue, IsFalse, JumpEqz, JumpNez, TypeOf, Void}`,
//!   `CmpOp::{StrictEq, StrictNotEq}`) return [`Effects::PURE`] without type
//!   knowledge; coercing arithmetic/relational/`in`/`instanceof` ops report
//!   `HEAP` (+ `PROTOTYPE`), `may_throw: true`, and
//!   [`effects::CallEffect::UnknownCallee`]. Under [`Dialect::StaticArkTS`],
//!   integer `Div`/`UDiv`/`Rem`/`URem` carry `may_throw: true`
//!   (`ArithmeticError` on zero divisor) while all other static scalar/compare/
//!   cast/`LoadType`/`StaticInstanceOf`/`EtsEquals`/`EtsTypeOf`/`EtsIsTrue`/
//!   `EtsNullValue`/`EtsIsNullValue` ops are [`Effects::PURE`]; `ArrayLen`,
//!   `LoadField`, and `LoadElem` read `HEAP` + `may_throw`; `StoreField` and
//!   `StoreElem` read+write `HEAP` + `may_throw`; `NewArray` allocates
//!   `AllocKind::Array` + `may_throw`; `CheckCast` and `EtsNullCheck` carry
//!   `may_throw`.
//! - **Context-sensitive refinement ([`Op::effects_in`])**: refines dynamic
//!   `UnaryOp`, `BinaryOp`, and `Compare` (and static integer
//!   `Div`/`UDiv`/`Rem`/`URem` with proven non-zero constant divisors) back to
//!   [`Effects::PURE`] whenever operand [`Value::ty`] or [`ConstPool`]
//!   definitions prove coercion-free, non-throwing execution;
//!   [`Effects::is_removable_if_unused`] drives dead-code elimination.
//! - **First-use `<cctor>` class initialization soundness**: in `static_core`,
//!   `newobj`, `ldstatic*`, and `ststatic*` invoke the target class's `<cctor>`
//!   static initializer on first use. Both [`Op::effects`] and
//!   [`Op::effects_in`] model [`Op::NewObject`], [`Op::LoadStaticField`], and
//!   [`Op::StoreStaticField`] conservatively with
//!   `may_call: CallEffect::UnknownCallee`, `reads: MemClasses::ALL`,
//!   `writes: MemClasses::ALL`, and `may_throw: true`
//!   (`allocs: AllocKind::Object` on `NewObject`, `allocs: AllocKind::Unknown`
//!   on `LoadStaticField` / `StoreStaticField`), matching lazy
//!   [`Op::LoadModuleVar`] so optimization passes never reorder across
//!   potential `<cctor>` side effects.
//!
//! # Type Lattice ([`ty`]) & Per-Function Calling Convention ([`frame`])
//!
//! - **Binding [`Ty`] lattice**: bridges dynamic ECMAScript ([`Ty::Any`],
//!   [`Ty::DynPrim`], optional [`Ty::Static`] hints) and [`Dialect::StaticArkTS`],
//!   where [`Value::ty`] carries **binding execution semantics**
//!   (`Ty::Static(`[`StaticTy`]`)` for `U1`..`F64`/`Void` and
//!   [`StaticTy::Reference`]`(ClassId)`, or [`Ty::Any`] for `tagged`/`any`).
//!   Array descriptors (`[I`, `[Lstd/core/String;`, …) resolve to [`ClassData`]
//!   entries in [`Module::classes`], keeping [`StaticTy`] `Copy` with zero
//!   recursive wrappers (`N46`). [`Ty::Union`] normalizes via [`Ty::union`] and
//!   implements `Clone`, `Drop`, `PartialEq`, `Eq`, `Hash`, and `Debug`
//!   iteratively over explicit heap workstacks. [`ty::StaticTypeIndex`]
//!   pre-indexes structured [`module::StaticClassType`] shapes, cycle-safe
//!   nominal inheritance SCCs, [`ty::ArrayVariance`]-aware fixed-array
//!   subtyping, and rest-array storage equivalence. [`ClassData`], [`FieldData`],
//!   and [`FunctionData`] record [`Modifiers::EXTERNAL`] (foreign SDK /
//!   `etsstdlib` declarations), [`Modifiers::SYNTHETIC`], and standard OOP
//!   visibility/inheritance flags.
//! - **Per-function [`FrameAbi`]**: [`FunctionData::params`] begins with
//!   `H = frame_abi.slots.implicit_count()` implicit slots followed by declared
//!   formals at `params[H..]`:
//!   - [`FrameAbi::DYNAMIC_DEFAULT`] (`H = 3`): `[func][new.target][this]` at
//!     `params[0..3]`, `has_extra_argc = true` (explicit call-type bitmasks
//!     decode via [`FrameAbi::from_call_type_bits`]);
//!   - [`FrameAbi::HERMES_DEFAULT`] (`H = 1`, [`FrameSlots::THIS_ONLY`]):
//!     `[this]` at `params[0]`, formals at `params[1..]`;
//!   - [`FrameAbi::for_static_arkts`] ([`Dialect::StaticArkTS`]): `H = 0`
//!     ([`FrameSlots::NONE`]) on `static` methods and `H = 1`
//!     ([`FrameSlots::STATIC_INSTANCE`], `params[0] = this`) on instance
//!     methods and constructors.
//!
//! # CFG, Iterative Semi-NCA Dominance & Structural Verifier ([`mod@cfg`], [`verify`])
//!
//! - **Linear-memory Semi-NCA dominance ([`cfg::DomTree`], [`cfg::IndexedDom`])**:
//!   computes iterative Reverse Post-Order (`N10`) + Georgiadis–Tarjan–Werneck
//!   Semi-NCA immediate dominators via iterative ancestor walks without
//!   `O(V^2)` bit-matrix dominance (`O(V + E)` CSR predecessor scratch during
//!   construction, `O(V)` persistent dominator and Euler `(tin, tout)` interval
//!   tables for `O(1)` dominance and depth queries) across Normal,
//!   Post-dominator ([`dom::PostDominators`]), and Exception-Augmented CFGs.
//! - **Dual lexical / throwing [`ExceptionHandlerMap`] & [`cfg::NormalSuccs`]**:
//!   `ExceptionHandlerMap` serves both lexical `handlers_of` /
//!   [`augmented_succs`] (for try-range lowering and decompilation) and
//!   throwing-only `throwing_handlers_of` / [`block_may_throw`] /
//!   [`cfg::augmented_succs_throwing`] (for dataflow and optimization), while
//!   [`cfg::NormalSuccs`] returned by [`normal_succs`] stores `<= 2` successor
//!   targets inline without heap allocation (whereas convenience wrappers
//!   [`block_succs`] and [`cfg::inst_succs`] materialize `Vec<BlockId>`).
//! - **First-class [`verify_module`], [`verify_module_with_exec`] & [`verify_func`]**: check arena/symbol/
//!   entity/`ModuleRecord` bounds and owner bijections, iterative acyclic
//!   `super_class` chains, iterative 3-color [`ConstPool`] acyclicity
//!   ([`VerifyErrorKind::ConstCycle`]), `Inst.result` ↔ `Op::has_result()`
//!   agreement, disjoint block/inst ownership, `CallKind` / `EnvBase` /
//!   `Op::Switch` invariants, `TryRegion` ↔ throwing [`EdgeKind::Exceptional`]
//!   consistency (`X1`–`X4`), and `O(1)` pre-throw / post-normal-exit split
//!   augmented SSA dominance (`cfg::SplitValueDom` backed by
//!   [`cfg::IndexedDom`]; `R2-D1`, `N45`, `N64`). All findings collect into
//!   [`VerifyReport`] without panicking on malformed IR.
//!
//! # Built-In SSA Construction ([`ssa_build`]) & Register Allocation ([`regalloc`])
//!
//! - **On-the-fly Braun SSA ([`ssa_build`])**: two-pass monomorphic leader
//!   partitioning ([`ssa_build::build_raw_cfg`], splitting at jump/fallthrough
//!   leaders, throwing-relevant `[try_start, try_end)` boundaries, catch
//!   entries, and pre-write handler-liveness boundaries after throwing
//!   instructions inside `try`), iterative Braun–Buchwald–Hack–Leiß–Mallon–Zwinkau
//!   (*CC* 2013) [`ssa_build::SsaBuilder`] with union-find trivial-phi collapse
//!   and [`ValueDef::ExceptionParam`] catch seeding, worker-local
//!   [`ssa_build::LocalArenas`] + [`remap::FragmentRemapper`] deterministic
//!   parallel replay, and post-lift
//!   [`ssa_build::prune_non_throwing_exceptional_edges`] +
//!   [`ssa_build::sweep_dead_blocks`].
//! - **Dominance-tree CSSA register allocation ([`regalloc`])**: Boissinot
//!   (*CGO* 2009) Conventional SSA isolation, `[u64]`-bitset
//!   exception-augmented backward liveness, iterative Hack–Grund–Goos (*CC*
//!   2006) dominance-tree coloring ([`regalloc::DomColorer`]) with zero
//!   materialized `O(V^2)` interference graph, normal-edge parallel-copy cycle
//!   decomposition ([`parallel_copy::resolve_parallel_copies`]), **`N21`
//!   zero-copy exception edges** ([`regalloc::HandlerStorePlan`]),
//!   [`regalloc::verify_coloring`], and `N43`
//!   [`regalloc::merge_try_block_ranges`].
//!
//! # Taint-Analysis Contract (`T1`–`T10`)
//!
//! - **T1** — Arena IDs ([`id`]) are stable across pass pipelines;
//!   [`SymbolTable`] and [`ConstPool`] are append-only.
//! - **T2** — Named, index, and dynamic property accesses remain distinct ops
//!   ([`Op::LoadProp`], [`Op::LoadPropIdx`], [`Op::LoadPropDyn`]).
//! - **T3** — [`Op::effects`] / [`Op::effects_in`] are the single mechanically
//!   derived source of effect truth ([`Effects`]).
//! - **T4** — Unified [`Op::Call`] + [`CallKind`] call-binding table;
//!   [`Op::DefineFunc`] carries explicit [`EnvBase`] and captures; `params`
//!   follow [`FunctionData::frame_abi`].
//! - **T5** — [`EdgeKind::Exceptional`] edges are first-class CFG edges and
//!   [`ValueDef::ExceptionParam`] is a real SSA value defined by exception
//!   dispatch.
//! - **T6** — [`FunctionData::is_external`] + [`Sym`] keys provide external
//!   summary attachment points.
//! - **T7** — Allocation sites are distinct ops ([`Op::AllocObject`],
//!   [`Op::AllocArray`], [`Op::AllocClosure`], [`Op::AllocRegExp`],
//!   [`Op::CreateGenerator`], [`Op::NewObject`], [`Op::NewArray`]); [`InstId`]
//!   is the allocation-site identity.
//! - **T8** — [`Inst::loc`] is propagated or dropped, never fabricated.
//! - **T9** — Every name is a [`Sym`]; entities are referenced by arena ID,
//!   never by file offset.
//! - **T10** — Parameter, return, and exception wiring follows the
//!   [`CallKind`] × [`FrameAbi`] call-binding contract.
//!
//! # Quick Start
//!
//! ```
//! use erek_ir::regalloc::{ColorConfig, DomColorer, verify_coloring};
//! use erek_ir::{
//!     BinOp, Dialect, FrameAbi, FuncBuilder, FunctionKind, Module, Op, Ty, verify_module,
//! };
//!
//! let mut module = Module::new();
//! let fname = module.sym.intern("add");
//! let mut b = FuncBuilder::new(
//!     &mut module,
//!     fname,
//!     FunctionKind::Function,
//!     Dialect::DynamicEcma,
//!     FrameAbi::DYNAMIC_DEFAULT,
//!     &[Ty::Any, Ty::Any, Ty::Any, Ty::Any, Ty::Any],
//! );
//! let lhs = b.param(3).expect("formal a");
//! let rhs = b.param(4).expect("formal b");
//! let sum = b.emit_val(Op::BinaryOp { op: BinOp::Add, lhs, rhs }, Ty::Any);
//! b.ret(Some(sum));
//! let fid = b.finish();
//!
//! assert!(verify_module(&module).is_ok());
//! let cfg = ColorConfig::register_vm(0, 65_536);
//! let colored = DomColorer::allocate(&module, fid, &cfg).expect("register allocation");
//! assert_eq!(verify_coloring(&module, fid, &colored, &cfg), Ok(()));
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod build;
pub mod cfg;
pub mod collections;
pub mod consts;
pub mod dom;
pub mod effects;
pub mod exec;
pub mod frame;
pub mod function;
pub mod graph;
pub mod id;
pub mod module;
pub mod op;
pub mod parallel_copy;
pub mod provenance;
pub mod query;
pub mod regalloc;
pub mod remap;
pub mod scc;
pub mod ssa_build;
pub mod symbol;
pub mod ty;
pub mod usedef;
pub mod verify;

pub use build::FuncBuilder;

pub use cfg::{ExceptionHandlerMap, augmented_succs, block_may_throw, block_succs, normal_succs};
pub use consts::{Const, ConstPool, ConstView, LitMethodKind, ObjectEntry, TypedArrayTag};
pub use effects::{Effects, MemClasses};
pub use frame::{FrameAbi, FrameSlots, this_param_index};
pub use function::{
    Block, Catch, ColumnEntry, DebugData, Edge, EdgeKind, FunctionData, Inst, LineEntry, Loc,
    LocalName, LocalScope, TryRegion, Value, ValueDef,
};
pub use id::{BlockId, ClassId, ConstId, FieldId, FuncId, InstId, ModuleRecordId, Sym, ValueId};
pub use module::{
    AnnValue, Annotation, ClassData, ClassRole, Dialect, EsModule, ExportDecl, FieldData, FuncRole,
    FunctionKind, ImportDecl, Modifiers, Module, ModuleRecord, ModuleRecordKind, ModuleRequest,
    Signature, SourceLang,
};
pub use op::{
    BinOp, CallKind, Capture, CmpOp, CoroutineTransfer, DefineClassData, EnvBase, EtsAsyncKind,
    LexEnvKind, MemberAttrs, ModuleVarKind, Op, OwnStoreKind, PhiInput, PropKey, ResumeMode,
    StaticBinOp, StaticCmpOp, StaticCmpTy, StaticElemTy, StaticScalarTy, StaticUnOp, SuperCheck,
    SuperKey, SwitchCase, SwitchData, UnOp,
};
pub use provenance::{BytecodeProvenance, BytecodeSpan};
pub use query::peel_movs;
pub use remap::{IdRemapper, modules_structurally_eq};
pub use scc::tarjan_scc;
pub use symbol::{SymbolOverlay, SymbolTable};
pub use ty::{DynPrim, StaticTy, Ty};
pub use usedef::UseDefChains;
pub use verify::{
    VerifyErrorKind, VerifyReport, verify_func, verify_module, verify_module_with_exec,
};
