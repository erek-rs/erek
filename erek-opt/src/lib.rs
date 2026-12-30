//! Format-independent Static Single Assignment (SSA) optimization pipeline
//! (`Module → Module`) over [`erek_ir::Module`].
//!
//! `erek-opt` sits at Layer 3 of the `erek` dependency ring and transforms
//! [`erek_ir::Module`] in place while preserving [`erek_ir::verify_module`]
//! structural and split-dominance invariants (`T1`–`T10`, `N20`), dynamic
//! ECMAScript ([`erek_ir::Dialect::DynamicEcma`]) and fixed-width typed ArkTS
//! 1.2 ([`erek_ir::Dialect::StaticArkTS`]) runtime semantics, and VM
//! exception-dispatch behavior.
//!
//! # Layering & Format Independence
//!
//! Every pass operates on [`erek_ir::Module`] alone:
//!
//! - `Cargo.toml` `[dependencies]` lists **only** [`erek_ir`] and pure-Rust
//!   zero-dependency `libm` (for cross-platform bit-exact IEEE-754 math) —
//!   never `erek-abc`, `erek-abc-ir`, `erek-hbc`, `erek-hbc-ir`,
//!   `erek-model-*`, or any `*-sys` crate.
//! - Zero container header versions, byte offsets, entity pool indices, or
//!   frontend-specific annotation names appear anywhere in `erek-opt`
//!   (mechanically enforced by `tests/dependency_ring_gate.rs`,
//!   `tests/public_api_surface_gate.rs`, and `tests/ir_neutrality_gate.rs`).
//! - Crate-wide `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`,
//!   `#![cfg_attr(not(test), deny(clippy::unwrap_used))]`, and zero direct,
//!   mutual, or derived-trait recursion (`O(1)` call stack; all graph, chain,
//!   and nested-closure traversals run on explicit heap workstacks or bounded
//!   iterators with cycle guards).
//! - **No panics on data**: arena lookups return `Option` and passes skip any
//!   construct that cannot be rewritten soundly.
//!
//! # Fixed Two-Round Pass Schedule, Reusable [`OptScratch`] & Opt-In Inlining
//!
//! [`optimize_func`], [`optimize_func_with_scratch`], and [`optimize_module`]
//! (across every non-empty function body) execute a deterministic two-round
//! pass schedule with conditional trailing copy/dead-code cleanup:
//!
//! 1. **Round 1**: [`peephole::Peephole`] → [`sccp::Sccp`] → [`dce::Adce`] →
//!    [`dce::CfgSimplify`] → [`copyprop::CopyProp`]
//! 2. **Round 2 (cleanup, `R3-A12`)**: [`peephole::Peephole`] → [`dce::Adce`] →
//!    [`dce::CfgSimplify`] → [`copyprop::CopyProp`]
//! 3. **Conditional trailing cleanup**: whenever Round 2 [`copyprop::CopyProp`]
//!    folds a newly exposed trivial [`erek_ir::Op::Phi`] or [`erek_ir::Op::Mov`]
//!    chain, a final [`dce::Adce`] + [`dce::CfgSimplify`] pair sweeps the
//!    orphaned instructions, non-throwing [`erek_ir::EdgeKind::Exceptional`]
//!    edges, and stale [`erek_ir::DebugData`] entries.
//!
//! Single-ID pass lookup tables use [`erek_ir::collections::DetHashMap`] /
//! [`erek_ir::collections::DetHashSet`], while lookup-only multi-ID edge/pair
//! tables use `RandomState` hash tables inside [`OptScratch`] to prevent
//! adversarial branch-pair probe chains (with zero hash-order iteration
//! anywhere, `N20`). [`optimize_module`] allocates one [`OptScratch`] and
//! reuses its buffers across all functions—shrinking oversized inner-loop
//! tables immediately and resetting any table that grew past `4,096` entries on
//! an outlier function so steady-state scratch memory remains `< 1 MiB`—and
//! callers driving custom function loops can reuse an [`OptScratch::new`]
//! directly via [`optimize_func_with_scratch`].
//!
//! | Module | Entrypoint | Responsibility |
//! | :--- | :--- | :--- |
//! | [`const_eval`] | `eval_*` helpers | Single shared dynamic ECMA-262 and fixed-width [`erek_ir::Dialect::StaticArkTS`] constant-evaluation kernel, branch/switch rewriting, batched operand substitution, and [`erek_ir::DebugData`] pruning |
//! | [`peephole`] | [`peephole::Peephole`] | Local constant folding into [`erek_ir::Op::LoadConst`] plus local [`erek_ir::Op::CondBranch`] and [`erek_ir::Op::Switch`] (`===`) folding |
//! | [`sccp`] | [`sccp::Sccp`] | Wegman–Zadeck Sparse Conditional Constant Propagation over kinded `(from, to, EdgeKind)` CFG edges and SSA use lists |
//! | [`dce`] | [`dce::Adce`], [`dce::CfgSimplify`] | Effects-derived reverse mark-sweep dead-code elimination + `frame_init_consts` / [`erek_ir::DebugData`] sweep, single-target `Switch` collapse, `O(B + I)` union-find chain merging, empty-jump threading, and unreachable-block pruning |
//! | [`copyprop`] | [`copyprop::CopyProp`] | Iterative trivial-[`erek_ir::Op::Phi`] and [`erek_ir::Op::Mov`]-chain propagation with function-ownership and [`erek_ir::Ty`]-width guards |
//! | [`inline`] | [`inline::inline_module`] | **Opt-in** conservative intra-module function inliner for [`erek_ir::Dialect::DynamicEcma`] (never invoked by [`optimize_func`] or [`optimize_module`], preserving source function boundaries ahead of `erek-decompile`) |
//!
//! # Dynamic ECMAScript Constant & Branch Folding ([`const_eval`], [`peephole`], [`sccp`])
//!
//! Both [`peephole::Peephole`] and [`sccp::Sccp`] delegate every operator,
//! truthiness, and switch check to [`const_eval`] so local and global constant
//! folding never drift:
//!
//! - **Canonical left-to-right `lhs OP rhs` evaluation (`#107`)**:
//!   [`erek_ir::Op::BinaryOp`] (`{ op, lhs, rhs }`) and
//!   [`erek_ir::Op::Compare`] (`{ op, lhs, rhs }`) evaluate strictly left to
//!   right across all frontends (register-accumulator operand-order swaps are
//!   confined to frontend lifters), including logical `>>>`
//!   ([`erek_ir::BinOp::Shr`]) vs arithmetic `>>` ([`erek_ir::BinOp::Ashr`])
//!   shifts.
//! - **IEEE-754 `===` [`erek_ir::Op::Switch`] folding (`#107`, `N23`, `N27`)**:
//!   constant-discriminant [`erek_ir::Op::Switch`] terminators evaluate cases
//!   in [`erek_ir::SwitchData::cases`] declaration order under ECMA-262
//!   §7.2.16 `IsStrictlyEqual` ([`const_eval::eval_strict_eq`]). When a case
//!   matches (or every case evaluates to `false`, selecting `default_dest`),
//!   or when all arms share one unique target
//!   (`erek_ir::normal_succs(&op).len() == 1`), the terminator folds to
//!   [`erek_ir::Op::Branch`], pruning dropped [`erek_ir::EdgeKind::Normal`]
//!   predecessor edges and 1-to-1 leading [`erek_ir::Op::Phi`] inputs (`N23`)
//!   while refusing to leave a zero-predecessor `Op::Phi` on `entry` (`N27`).
//!   If an unresolvable case precedes any `true` match, [`sccp::Sccp`] keeps
//!   that case, all subsequent cases, and `default_dest` conservatively
//!   reachable.
//! - **`-0.0` `to_bits()` lattice meet (`N37`) vs `0 === -0` (`N40`)**:
//!   [`erek_ir::Const::Number`] stores raw IEEE-754 `u64` bits (and
//!   [`erek_ir::Const::Float32`] stores raw `u32` bits), preserving `-0.0`
//!   (`0x8000_0000_0000_0000`) across folds. [`sccp::Sccp`]'s lattice meet
//!   compares raw `to_bits()` patterns so `meet(+0.0, -0.0) == Bottom`
//!   (`N37`, `R3-H5`), whereas [`const_eval::eval_strict_eq`] uses IEEE-754
//!   `==` so `+0.0 === -0.0` is `true` and `NaN === NaN` is `false` (`N40`).
//! - **Cross-architecture canonical `NaN` & FDLIBM `ecma_pow` (`#60`, `ADR-19`, `N20`)**:
//!   computed `f64` `NaN` values normalize to
//!   [`const_eval::CANONICAL_NAN_BITS`] (`0x7ff8_0000_0000_0000`) and `f32`
//!   `NaN` values normalize to [`const_eval::CANONICAL_NAN_F32_BITS`]
//!   (`0x7fc0_0000`) across x86 and ARM. [`erek_ir::BinOp::Exp`] (`**`)
//!   evaluates full ECMA-262 §6.1.6.1.3 `Number::exponentiate` via
//!   [`const_eval::ecma_pow`] backed by pure-Rust FDLIBM `libm::pow` (`R3-H6`).
//! - **Nullish non-coercion (`N38` / `N41`), `jeqz`/`jnez`, & `ToBoolean` (`N39`, `R3-X1`)**:
//!   loose [`erek_ir::CmpOp::Eq`] / [`erek_ir::CmpOp::NotEq`] never coerce
//!   `null` or `undefined` through `ToNumber` (`N38(iii)` / `N41`), whereas
//!   numeric arithmetic/relational operators coerce `null -> +0.0` and
//!   `undefined -> NaN` ([`const_eval::const_to_number`]). [`const_eval::eval_unary_op`]
//!   keeps [`erek_ir::UnOp::BitNot`], [`erek_ir::UnOp::LogicalNot`], and raw VM
//!   branch predicates [`erek_ir::UnOp::JumpEqz`] / [`erek_ir::UnOp::JumpNez`]
//!   ([`const_eval::eval_jump_eqz`], [`const_eval::eval_jump_nez`], where
//!   `JumpNez(NaN) == true` and nullish/strings/bigints/objects are `false`)
//!   distinct, while [`const_eval::const_to_boolean`] and
//!   [`const_eval::eval_truthiness`] handle all scalar constants plus known-truthy
//!   heap allocations ([`const_eval::value_known_truthy_alloc`]).
//! - **Modular `ToInt32` / `ToUint32` (`N42`)**: [`const_eval::to_int32`] and
//!   [`const_eval::to_uint32`] wrap modulo $2^{32}$ and map `NaN` / `±Infinity`
//!   to `+0` (never Rust's saturating `as` casts), masking shift counts
//!   `& 0x1f` *after* wrapping (so `-1` wraps to `0xFFFF_FFFF` and masks to `31`).
//!
//! # Fixed-Width [`erek_ir::Dialect::StaticArkTS`] Constant & Branch Folding (`#137`)
//!
//! Dynamic [`erek_ir::Op::BinaryOp`], [`erek_ir::Op::Compare`], and
//! [`erek_ir::Op::UnaryOp`] are gated by `!`[`const_eval::has_static_ty`]
//! (`R3-A11`) so [`erek_ir::Ty::Static`] values never fold through JS `f64`
//! coercions. Orthogonal static typed operations fold in both
//! [`peephole::Peephole`] and [`sccp::Sccp`]:
//!
//! - **[`erek_ir::Op::StaticUnary`] ([`const_eval::eval_static_unary_op`])**:
//!   two's-complement wrapping `Neg` (`I8`, `I16`, `I32`, `I64`), fixed-width
//!   `BitNot` (`I8`–`U64`), and IEEE-754 sign-bit `FNeg` (`F32`, `F64`,
//!   preserving `-0.0` and canonicalizing `NaN` to `0x7fc0_0000` /
//!   `0x7ff8_0000_0000_0000`).
//! - **[`erek_ir::Op::StaticBinary`] ([`const_eval::eval_static_binary_op`])**:
//!   two's-complement wrapping `Add`/`Sub`/`Mul`, bitwise
//!   `BitAnd`/`BitOr`/`BitXor`, width-masked shifts (`& 0x1f` on 32-bit
//!   `I32`/`U32`, `& 0x3f` on 64-bit `I64`/`U64`), signed `MIN / -1 -> MIN`
//!   and `MIN % -1 -> 0` wrapping, 3-way `Cmp`/`UCmp`/`FCmpl`/`FCmpg`
//!   producing `Const::Int32` (`-1`, `0`, `+1`), and IEEE-754 `F32`/`F64`
//!   arithmetic (`libm::fmodf` / `libm::fmod` for `Rem`). Zero-divisor integer
//!   `Div`/`UDiv`/`Rem`/`URem` return `None` so `ArithmeticError` throws are
//!   preserved; once a divisor folds to a proven non-zero constant, replacing
//!   the instruction with [`erek_ir::Op::LoadConst`] lets
//!   [`erek_ir::Op::effects_in`] and [`dce::CfgSimplify`] prune stale
//!   [`erek_ir::EdgeKind::Exceptional`] edges (`#100`, `X5`).
//! - **[`erek_ir::Op::StaticCompare`] ([`const_eval::eval_static_compare_op`]) & static `CondBranch`**:
//!   signed/unsigned `I32`/`U32`/`I64`/`U64` and IEEE-754 `F32`/`F64`
//!   relational/equality folds, reflexive and `null` vs non-null allocation/string
//!   [`erek_ir::StaticCmpTy::Ref`] `Eq`/`Ne` folds, and strict `!= 0` integer/boolean
//!   [`erek_ir::Op::CondBranch`] truthiness without JS `ToBoolean` coercions.
//! - **[`erek_ir::Op::StaticCast`] ([`const_eval::eval_static_cast_op`])**:
//!   all 35 `static_core` primitive conversions (plus identity and
//!   narrow-integer casts) with sign/zero-extension across integer widths,
//!   bit-exact sticky-bit round-to-nearest-even (`RNE`) integer-to-`f32`/`f64`
//!   rounding (zero double-rounding or host FPU rounding-mode drift),
//!   canonical-`NaN` float-to-float conversions, and saturating float-to-integer
//!   clamping (`NaN -> 0`, out-of-range / `±Inf` clamped to `[MIN, MAX]`,
//!   in-range truncated toward zero).
//! - **[`erek_ir::Op::EtsIsNullValue`] ([`const_eval::eval_ets_is_null_value`])**:
//!   folds to `true` on [`erek_ir::Op::EtsNullValue`] and `false` on
//!   [`erek_ir::Const::Null`] (distinguishing `ets.nullvalue` from `null`),
//!   [`erek_ir::Const::String`], and static/dynamic heap allocations.
//!
//! # Exception-Augmented CFG, Effects-Driven ADCE & `O(B + I)` CFG Simplification
//!
//! - **Exception-augmented [`sccp::Sccp`] (`ADR-04`, `N38`, `N47`, `#100`)**:
//!   traverses [`erek_ir::ExceptionHandlerMap::throwing_handlers_of`] edges on
//!   block entry (including throwing blocks ending in `Return` or
//!   `Unreachable`), seeds `entry` terminators accurately without marking dead
//!   arms reachable, and forces [`erek_ir::ValueDef::ExceptionParam`] and
//!   catch-handler leading [`erek_ir::Op::Phi`]s to lattice `Bottom`.
//! - **Effects-derived [`dce::Adce`] & arena/debug hygiene (`T3`, `N48`, `N50`, `R2-D2`)**:
//!   marks roots solely from `op.is_terminator() || !op.effects_in(module).is_removable_if_unused()`
//!   ([`erek_ir::Op::effects_in`], [`erek_ir::Effects::is_removable_if_unused`]),
//!   preserving observable dead-result getter/iterator/private-brand/global/RegExp
//!   ops and effectful folded-branch producers while sweeping dead pure
//!   instructions, unused `FunctionData::frame_init_consts`, and stale
//!   [`erek_ir::DebugData`] (`line_table`, `column_table`, and
//!   [`erek_ir::LocalScope`] extents).
//! - **Linear [`dce::CfgSimplify`] (`ADR-19`, `N11`, `N23`, `N27`, `T5`, `X5`, `V4`)**:
//!   prunes non-throwing [`erek_ir::EdgeKind::Exceptional`] predecessor edges
//!   and catch-phi arms while retaining lexical [`erek_ir::TryRegion::protected`]
//!   coverage for live blocks, collapses single-target [`erek_ir::Op::Switch`]
//!   terminators to [`erek_ir::Op::Branch`], contracts maximal single-edge
//!   block chains in `O(B + I)` via union-find leader compression +
//!   [`erek_ir::ExceptionHandlerMap`] (substituting single-input phis per `N27`),
//!   threads predecessors around empty jump-only blocks (guarding converging
//!   distinct phi inputs per `V4`), and sweeps unreachable blocks over
//!   exception-augmented edges (`N11`).
//!
//! # Opt-In Intra-Module Inlining ([`inline::inline_module`])
//!
//! [`inline::inline_module`] splices single-callee [`erek_ir::Dialect::DynamicEcma`]
//! direct/dynamic call sites under [`inline::InlinePolicy`] and reports
//! structured [`inline::SkipReason`] counts in [`inline::InlineReport`]:
//!
//! - **Pre-validation before caller CFG mutation (`N82`)**: rejects
//!   block-terminal calls (`SkipReason::BlockTerminalCall`), cross-class or
//!   cross-[`erek_ir::ModuleRecord`] module ops, `super` / `arguments` /
//!   lexical-env / private-name / suspension ops,
//!   `Modifiers::{CONCURRENT, SENDABLE}`-into-plain calls, callees with
//!   `TryRegion`s or entry predecessors, nested closures that transitively
//!   access outer lexical environments (memoizing composite `ConstPool`
//!   `MethodRef` DAGs via [`erek_ir::consts::ConstMethodIndex`]), and sites
//!   exceeding instruction or `ic8` (`254`) / `u16` (`0xFFFE`) inline-cache
//!   budgets before mutating caller arenas.
//! - **[`erek_ir::FrameAbi`] binding & pre-call handler-phi snapshots (`D2`, `D6`, `N44`, `R3-H10`, `#93`)**:
//!   binds `[func][new.target][this]` + left-aligned `undefined`-padded formals
//!   via [`erek_ir::FunctionData::frame_abi`], materializes fresh caller-owned
//!   constants (never sharing `frame_init_consts` [`erek_ir::ValueId`]s across
//!   functions), snapshots pre-call catch-handler [`erek_ir::Op::Phi`] values
//!   before call-result substitution, and splices callee blocks (including
//!   [`erek_ir::Op::Switch`]) into enclosing caller [`erek_ir::TryRegion`]s
//!   with throwing-only [`erek_ir::EdgeKind::Exceptional`] edges.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod const_eval;
pub mod copyprop;
pub mod dce;
pub mod inline;
pub mod peephole;
pub mod sccp;

use std::collections::{HashMap, HashSet, VecDeque};

use erek_ir::collections::{DetHashMap, DetHashSet, DetKey};
use erek_ir::{FuncId, Module};

/// Maximum capacity retained per internal [`OptScratch`] buffer or hash table
/// across function boundaries (`< 1 MiB` steady-state scratch footprint).
pub(crate) const MAX_RETAINED_SCRATCH_CAP: usize = 4_096;

#[inline]
pub(crate) fn clear_or_reset_vec<T>(v: &mut Vec<T>) {
    if v.capacity() > MAX_RETAINED_SCRATCH_CAP {
        *v = Vec::new();
    } else {
        v.clear();
    }
}

#[inline]
pub(crate) fn clear_or_reset_deque<T>(q: &mut VecDeque<T>) {
    if q.capacity() > MAX_RETAINED_SCRATCH_CAP {
        *q = VecDeque::new();
    } else {
        q.clear();
    }
}

#[inline]
pub(crate) fn clear_or_reset_map<K: DetKey, V>(m: &mut DetHashMap<K, V>) {
    if m.capacity() > MAX_RETAINED_SCRATCH_CAP {
        *m = DetHashMap::default();
    } else {
        m.clear();
    }
}

#[inline]
pub(crate) fn clear_or_reset_set<T: DetKey>(s: &mut DetHashSet<T>) {
    if s.capacity() > MAX_RETAINED_SCRATCH_CAP {
        *s = DetHashSet::default();
    } else {
        s.clear();
    }
}

#[inline]
pub(crate) fn clear_or_reset_std_map<K, V>(m: &mut HashMap<K, V>) {
    if m.capacity() > MAX_RETAINED_SCRATCH_CAP {
        *m = HashMap::new();
    } else {
        m.clear();
    }
}

#[inline]
pub(crate) fn clear_or_reset_std_set<T>(s: &mut HashSet<T>) {
    if s.capacity() > MAX_RETAINED_SCRATCH_CAP {
        *s = HashSet::new();
    } else {
        s.clear();
    }
}

#[inline]
pub(crate) fn clear_det_set_for_len<T: DetKey>(set: &mut DetHashSet<T>, incoming_len: usize) {
    if set.capacity() > incoming_len.saturating_mul(4).max(64) {
        *set = DetHashSet::default();
    } else {
        set.clear();
    }
}

#[inline]
pub(crate) fn clear_det_map_for_len<K: DetKey, V>(map: &mut DetHashMap<K, V>, incoming_len: usize) {
    if map.capacity() > incoming_len.saturating_mul(4).max(64) {
        *map = DetHashMap::default();
    } else {
        map.clear();
    }
}

#[inline]
pub(crate) fn clear_std_set_for_len<T>(set: &mut HashSet<T>, incoming_len: usize) {
    if set.capacity() > incoming_len.saturating_mul(4).max(64) {
        *set = HashSet::new();
    } else {
        set.clear();
    }
}

#[inline]
pub(crate) fn clear_std_map_for_len<K, V>(map: &mut HashMap<K, V>, incoming_len: usize) {
    if map.capacity() > incoming_len.saturating_mul(4).max(64) {
        *map = HashMap::new();
    } else {
        map.clear();
    }
}

/// Reusable deterministic scratch tables and temporary buffers across
/// [`optimize_func_with_scratch`] and [`optimize_module`] (`N20`).
///
/// Reusing one `OptScratch` across many function optimizations eliminates
/// per-function hash-table and block/instruction buffer allocations while
/// resetting any table that exceeded `4,096` entries on an outlier function so
/// steady-state retained memory stays under `1 MiB`.
#[derive(Debug, Default)]
pub struct OptScratch {
    pub(crate) peephole: peephole::PeepholeScratch,
    pub(crate) sccp: sccp::SccpScratch,
    pub(crate) adce: dce::AdceScratch,
    pub(crate) cfg: dce::CfgSimplifyScratch,
    pub(crate) copyprop: copyprop::CopyPropScratch,
    pub(crate) debug: const_eval::DebugPruneScratch,
}

impl OptScratch {
    /// Construct an empty reusable scratch arena for
    /// [`optimize_func_with_scratch`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn trim_after_func(&mut self) {
        self.peephole.trim();
        self.sccp.trim();
        self.adce.trim();
        self.cfg.trim();
        self.copyprop.trim();
        self.debug.trim();
    }

    #[cfg(test)]
    pub(crate) fn max_retained_capacity(&self) -> usize {
        self.peephole
            .max_capacity()
            .max(self.sccp.max_capacity())
            .max(self.adce.max_capacity())
            .max(self.cfg.max_capacity())
            .max(self.copyprop.max_capacity())
            .max(self.debug.max_capacity())
    }
}

/// A function-level optimization pass.
pub trait FuncPass {
    /// Run the pass on `func` within `module`.
    /// Returns `true` if the IR was modified.
    fn run(&self, module: &mut Module, func: FuncId) -> bool;
}

/// Run the fixed two-round optimization pipeline on a single function (`func`),
/// reusing caller-supplied [`OptScratch`] tables (`N20`):
///
/// 1. **Round 1**: [`peephole::Peephole`] → [`sccp::Sccp`] → [`dce::Adce`] →
///    [`dce::CfgSimplify`] → [`copyprop::CopyProp`]
/// 2. **Round 2 (cleanup)**: [`peephole::Peephole`] → [`dce::Adce`] →
///    [`dce::CfgSimplify`] → [`copyprop::CopyProp`], followed by conditional
///    trailing [`dce::Adce`] + [`dce::CfgSimplify`] whenever Round 2
///    [`copyprop::CopyProp`] folds newly exposed trivial phis or copies.
///
/// Any internal scratch buffer or hash table that grew beyond `4,096` entries
/// during `func` is reset to empty default capacity before returning.
///
/// Returns `true` if any pass modified `module`.
pub fn optimize_func_with_scratch(
    module: &mut Module,
    func: FuncId,
    scratch: &mut OptScratch,
) -> bool {
    let mut changed = false;

    // Round 1: peephole → sccp → adce + cfg simplify → copyprop
    changed |= peephole::Peephole.run_with_scratch(module, func, &mut scratch.peephole);
    changed |= sccp::Sccp.run_with_scratch(module, func, &mut scratch.sccp);
    changed |= dce::Adce.run_with_scratch(module, func, &mut scratch.adce, &mut scratch.debug);
    changed |=
        dce::CfgSimplify.run_with_scratch(module, func, &mut scratch.cfg, &mut scratch.debug);
    changed |= copyprop::CopyProp.run_with_scratch(
        module,
        func,
        &mut scratch.copyprop,
        &mut scratch.debug,
    );

    // Round 2: peephole → adce + cfg simplify → trailing copyprop (`R3-A12`)
    changed |= peephole::Peephole.run_with_scratch(module, func, &mut scratch.peephole);
    changed |= dce::Adce.run_with_scratch(module, func, &mut scratch.adce, &mut scratch.debug);
    changed |=
        dce::CfgSimplify.run_with_scratch(module, func, &mut scratch.cfg, &mut scratch.debug);
    if copyprop::CopyProp.run_with_scratch(module, func, &mut scratch.copyprop, &mut scratch.debug)
    {
        changed = true;
        let _ = dce::Adce.run_with_scratch(module, func, &mut scratch.adce, &mut scratch.debug);
        let _ =
            dce::CfgSimplify.run_with_scratch(module, func, &mut scratch.cfg, &mut scratch.debug);
    }

    scratch.trim_after_func();
    changed
}

/// Run the fixed two-round optimization pipeline on a single function (`func`):
///
/// 1. **Round 1**: [`peephole::Peephole`] → [`sccp::Sccp`] → [`dce::Adce`] →
///    [`dce::CfgSimplify`] → [`copyprop::CopyProp`]
/// 2. **Round 2 (cleanup)**: [`peephole::Peephole`] → [`dce::Adce`] →
///    [`dce::CfgSimplify`] → [`copyprop::CopyProp`], followed by conditional
///    trailing [`dce::Adce`] + [`dce::CfgSimplify`] whenever Round 2
///    [`copyprop::CopyProp`] folds newly exposed trivial phis or copies.
///
/// Callers optimizing multiple functions sequentially should prefer allocating
/// one [`OptScratch::new`] and calling [`optimize_func_with_scratch`] (or
/// [`optimize_module`]).
///
/// Returns `true` if any pass modified `module`.
pub fn optimize_func(module: &mut Module, func: FuncId) -> bool {
    let mut scratch = OptScratch::new();
    optimize_func_with_scratch(module, func, &mut scratch)
}

/// Run the optimization pipeline on all functions in the module, reusing a
/// single [`OptScratch`] across all non-empty function bodies. Bodyless
/// functions (external/native declarations) are skipped.
pub fn optimize_module(module: &mut Module) -> bool {
    let func_count = module.functions.len();
    let mut scratch = OptScratch::new();
    let mut changed = false;
    for i in 0..func_count {
        let func_id = FuncId::new(i as u32);
        let Some(func) = module.func(func_id) else {
            continue;
        };
        if func.blocks.is_empty() {
            continue;
        }
        changed |= optimize_func_with_scratch(module, func_id, &mut scratch);
    }
    changed
}

#[cfg(test)]
mod tests {
    use erek_ir::{
        BinOp, Block, BlockId, CallKind, ClassData, ClassId, ClassRole, CmpOp, ColumnEntry, Const,
        ConstView, DebugData, Edge, EdgeKind, EnvBase, FuncId, FunctionData, FunctionKind, Inst,
        InstId, LexEnvKind, LineEntry, LocalName, LocalScope, Modifiers, Module, ObjectEntry, Op,
        PhiInput, Ty, UnOp, Value, ValueDef, ValueId, verify_module,
    };

    use super::*;
    use crate::const_eval::CANONICAL_NAN_BITS;
    use crate::inline::{InlinePolicy, SkipReason, inline_module};

    fn add_global_class(module: &mut Module) -> ClassId {
        let cname = module.sym.intern("LMain;");
        let cid = ClassId::new(module.classes.len() as u32);
        let mut cls = ClassData::new(cname, cname);
        cls.role = ClassRole::Global;
        module.classes.push(cls);
        cid
    }

    fn new_func(module: &mut Module, class_id: ClassId, name: &str) -> (FuncId, BlockId) {
        let sym = module.sym.intern(name);
        let fid = FuncId::new(module.functions.len() as u32);
        let mut fdata = FunctionData::new(class_id, sym, FunctionKind::Function);
        fdata.modifiers = Modifiers::STATIC;
        let entry = BlockId::new(module.blocks.len() as u32);
        module.blocks.push(Block::default());
        fdata.blocks.push(entry);
        module.functions.push(fdata);
        module.classes[class_id.index()].methods.push(fid);
        (fid, entry)
    }

    fn emit_val(module: &mut Module, block: BlockId, op: Op) -> (InstId, ValueId) {
        let iid = InstId::new(module.insts.len() as u32);
        let vid = ValueId::new(module.values.len() as u32);
        module.values.push(Value {
            def: ValueDef::Inst(iid),
            ty: Ty::Any,
        });
        module.insts.push(Inst {
            op,
            result: Some(vid),
            block,
            loc: None,
        });
        module.blocks[block.index()].insts.push(iid);
        (iid, vid)
    }

    fn emit_void(module: &mut Module, block: BlockId, op: Op) -> InstId {
        let iid = InstId::new(module.insts.len() as u32);
        module.insts.push(Inst {
            op,
            result: None,
            block,
            loc: None,
        });
        module.blocks[block.index()].insts.push(iid);
        iid
    }

    #[test]
    fn unit_copyprop_mov_chain_and_adce_debug_pruning_verify() {
        let mut module = Module::new();
        let cid = add_global_class(&mut module);

        let (fid, entry) = new_func(&mut module, cid, "main");
        let c42 = module.consts.intern(Const::number(42.0));
        let (i_ld, v0) = emit_val(&mut module, entry, Op::LoadConst(c42));
        let (i_m1, v1) = emit_val(&mut module, entry, Op::Mov { src: v0 });
        let (i_m2, v2) = emit_val(&mut module, entry, Op::Mov { src: v1 });
        let i_ret = emit_void(&mut module, entry, Op::Return { value: Some(v2) });

        let dead_bb = BlockId::new(module.blocks.len() as u32);
        module.blocks.push(Block::default());
        module.functions[fid.index()].blocks.push(dead_bb);
        let i_dead = emit_void(&mut module, dead_bb, Op::Return { value: None });

        let x_sym = module.sym.intern("x");
        let y_sym = module.sym.intern("y");
        module.functions[fid.index()].debug = Some(DebugData {
            source_file: None,
            source_code: None,
            line_table: vec![
                LineEntry {
                    inst: i_ld,
                    line: 1,
                },
                LineEntry {
                    inst: i_m1,
                    line: 2,
                },
                LineEntry {
                    inst: i_dead,
                    line: 99,
                },
            ],
            column_table: vec![
                ColumnEntry {
                    inst: i_m2,
                    column: 4,
                },
                ColumnEntry {
                    inst: i_ret,
                    column: 8,
                },
            ],
            param_names: Vec::new(),
            local_names: vec![
                LocalName {
                    name: x_sym,
                    ty: None,
                    scope: Some(LocalScope {
                        start: i_m1,
                        end: i_ret,
                    }),
                },
                LocalName {
                    name: y_sym,
                    ty: None,
                    scope: Some(LocalScope {
                        start: i_dead,
                        end: i_dead,
                    }),
                },
            ],
            scope_names: None,
        });
        assert!(verify_module(&module).is_ok());

        assert!(optimize_func(&mut module, fid));
        let rep = verify_module(&module);
        assert!(rep.is_ok(), "verify errors: {:?}", rep.errors);

        let ret_op = &module.insts[i_ret.index()].op;
        assert!(matches!(*ret_op, Op::Return { value: Some(v) } if v == v0));

        let dbg = module.functions[fid.index()].debug.as_ref().unwrap();
        assert_eq!(dbg.line_table.len(), 1);
        assert_eq!(dbg.line_table[0].inst, i_ld);
        assert_eq!(dbg.column_table.len(), 1);
        assert_eq!(dbg.column_table[0].inst, i_ret);
        assert_eq!(
            dbg.local_names[0].scope,
            Some(LocalScope {
                start: i_ret,
                end: i_ret
            })
        );
        assert_eq!(dbg.local_names[1].scope, None);
    }

    #[test]
    fn unit_peephole_and_sccp_parity_and_inline_methodref_guard() {
        for run_sccp in [false, true] {
            let mut module = Module::new();
            let cid = add_global_class(&mut module);
            let (fid, entry) = new_func(&mut module, cid, "f");

            let empty_s = module.sym.intern("");
            let hi_s = module.sym.intern("hi");
            let c_empty = module.consts.intern(Const::String(empty_s));
            let c_hi = module.consts.intern(Const::String(hi_s));
            let c_undef = module.consts.intern(Const::Undefined);
            let c_two = module.consts.intern(Const::number(2.0));
            let c_ten = module.consts.intern(Const::number(10.0));

            let (_, v_empty) = emit_val(&mut module, entry, Op::LoadConst(c_empty));
            let (_, v_hi) = emit_val(&mut module, entry, Op::LoadConst(c_hi));
            let (_, v_undef) = emit_val(&mut module, entry, Op::LoadConst(c_undef));
            let (_, v_two) = emit_val(&mut module, entry, Op::LoadConst(c_two));
            let (_, v_ten) = emit_val(&mut module, entry, Op::LoadConst(c_ten));

            let (i_pow, _) = emit_val(
                &mut module,
                entry,
                Op::BinaryOp {
                    op: BinOp::Exp,
                    lhs: v_two,
                    rhs: v_ten,
                },
            );
            let (i_nan, _) = emit_val(
                &mut module,
                entry,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: v_two,
                    rhs: v_undef,
                },
            );
            let (i_t_empty, _) = emit_val(
                &mut module,
                entry,
                Op::UnaryOp {
                    op: UnOp::IsTrue,
                    operand: v_empty,
                },
            );
            let (i_t_hi, _) = emit_val(
                &mut module,
                entry,
                Op::UnaryOp {
                    op: UnOp::IsTrue,
                    operand: v_hi,
                },
            );
            let (i_seq, v_seq) = emit_val(
                &mut module,
                entry,
                Op::Compare {
                    op: CmpOp::StrictEq,
                    lhs: v_empty,
                    rhs: v_hi,
                },
            );
            let b_true = BlockId::new(module.blocks.len() as u32);
            module.blocks.push(Block {
                preds: vec![Edge {
                    from: entry,
                    kind: EdgeKind::Normal,
                }],
                insts: Vec::new(),
            });
            module.functions[fid.index()].blocks.push(b_true);
            emit_void(
                &mut module,
                entry,
                Op::CondBranch {
                    cond: v_seq,
                    true_dest: b_true,
                    false_dest: b_true,
                },
            );
            let (_, p_val) = emit_val(
                &mut module,
                b_true,
                Op::Phi {
                    entries: vec![PhiInput::normal(entry, v_two)],
                },
            );
            emit_void(&mut module, b_true, Op::Return { value: Some(p_val) });
            assert!(verify_module(&module).is_ok());

            if run_sccp {
                sccp::Sccp.run(&mut module, fid);
            } else {
                peephole::Peephole.run(&mut module, fid);
            }
            assert!(verify_module(&module).is_ok());

            let get_c = |iid: InstId| match &module.insts[iid.index()].op {
                Op::LoadConst(k) => module.consts.get(*k).map(ConstView::to_owned_const),
                other => panic!("expected LoadConst, got {other:?}"),
            };
            assert_eq!(get_c(i_pow), Some(Const::number(1024.0)));
            assert_eq!(get_c(i_nan), Some(Const::Number(CANONICAL_NAN_BITS)));
            assert_eq!(get_c(i_t_empty), Some(Const::Bool(false)));
            assert_eq!(get_c(i_t_hi), Some(Const::Bool(true)));
            assert_eq!(get_c(i_seq), Some(Const::Bool(false)));
            assert_eq!(module.blocks[b_true.index()].preds.len(), 1);
        }

        // Inline guard: MethodRef inside ObjectLiteral referencing a nested
        // function that reads outer lexenv must reject with CalleeDefinesClosure.
        let mut module = Module::new();
        let cid = add_global_class(&mut module);

        let (nested, nested_entry) = new_func(&mut module, cid, "nested");
        for i in 0..3 {
            let pv = ValueId::new(module.values.len() as u32);
            module.values.push(Value {
                def: ValueDef::Param(i),
                ty: Ty::Any,
            });
            module.functions[nested.index()].params.push(pv);
        }
        let (_, lex_v) = emit_val(
            &mut module,
            nested_entry,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut module, nested_entry, Op::Return { value: Some(lex_v) });

        let (callee, callee_entry) = new_func(&mut module, cid, "callee");
        for i in 0..3 {
            let pv = ValueId::new(module.values.len() as u32);
            module.values.push(Value {
                def: ValueDef::Param(i),
                ty: Ty::Any,
            });
            module.functions[callee.index()].params.push(pv);
        }
        let m_sym = module.sym.intern("m");
        let k_cid = module.consts.intern(Const::String(m_sym));
        let mref_cid = module.consts.intern(Const::method_ref(nested));
        let obj_cid = module
            .consts
            .intern_object([ObjectEntry::new(k_cid, mref_cid)]);
        let (_, obj_v) = emit_val(
            &mut module,
            callee_entry,
            Op::AllocObject { shape: obj_cid },
        );
        emit_void(&mut module, callee_entry, Op::Return { value: Some(obj_v) });

        let (_caller, caller_entry) = new_func(&mut module, cid, "caller");
        let (_, df) = emit_val(
            &mut module,
            caller_entry,
            Op::DefineFunc {
                body: callee,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let (_, cl) = emit_val(&mut module, caller_entry, Op::AllocClosure { func: df });
        let (_, call_v) = emit_val(
            &mut module,
            caller_entry,
            Op::Call {
                callee: cl,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_void(
            &mut module,
            caller_entry,
            Op::Return {
                value: Some(call_v),
            },
        );
        assert!(verify_module(&module).is_ok());

        let rep = inline_module(&mut module, &InlinePolicy::default());
        assert_eq!(rep.sites_inlined, 0);
        assert_eq!(rep.skips.get(&SkipReason::CalleeDefinesClosure), Some(&1));
        assert!(verify_module(&module).is_ok());
    }

    #[test]
    fn unit_condbranch_throwing_cond_entry_seeding_and_ic8_budget() {
        // 1a) Verified CondBranch(throwing_cond, T, T) -> Branch(T), preserving
        //     TryGetGlobal side effects after Adce + CfgSimplify!
        let mut module = Module::new();
        let cid = add_global_class(&mut module);
        let (fid, entry) = new_func(&mut module, cid, "f_same_arm");
        let g_sym = module.sym.intern("maybeGetter");
        let (get_iid, cond_v) = emit_val(
            &mut module,
            entry,
            Op::TryGetGlobal {
                name: g_sym,
                default: None,
            },
        );
        let c10 = module.consts.intern(Const::number(10.0));
        let (_, v10) = emit_val(&mut module, entry, Op::LoadConst(c10));
        let target = BlockId::new(module.blocks.len() as u32);
        module.blocks.push(Block {
            preds: vec![Edge {
                from: entry,
                kind: EdgeKind::Normal,
            }],
            insts: Vec::new(),
        });
        module.functions[fid.index()].blocks.push(target);
        emit_void(
            &mut module,
            entry,
            Op::CondBranch {
                cond: cond_v,
                true_dest: target,
                false_dest: target,
            },
        );
        let (_, pv) = emit_val(
            &mut module,
            target,
            Op::Phi {
                entries: vec![PhiInput::normal(entry, v10)],
            },
        );
        emit_void(&mut module, target, Op::Return { value: Some(pv) });
        assert!(verify_module(&module).is_ok());
        assert!(optimize_func(&mut module, fid));
        assert!(verify_module(&module).is_ok());
        let has_getter = module.functions[fid.index()]
            .blocks
            .iter()
            .any(|&bb| module.blocks[bb.index()].insts.contains(&get_iid));
        assert!(has_getter, "throwing cond producer must survive Adce");

        // 1b) Unverified duplicate-pred CondBranch(c, T, T) deduplicates both
        //     `preds` and `Phi` entries into a verifier-clean `Branch(T)`!
        let mut dup_mod = Module::new();
        let dup_cid = add_global_class(&mut dup_mod);
        let (dfid, d_entry) = new_func(&mut dup_mod, dup_cid, "f_dup_arm");
        let c1 = dup_mod.consts.intern(Const::Bool(true));
        let (_, dc) = emit_val(&mut dup_mod, d_entry, Op::LoadConst(c1));
        let d_target = BlockId::new(dup_mod.blocks.len() as u32);
        dup_mod.blocks.push(Block {
            preds: vec![
                Edge {
                    from: d_entry,
                    kind: EdgeKind::Normal,
                },
                Edge {
                    from: d_entry,
                    kind: EdgeKind::Normal,
                },
            ],
            insts: Vec::new(),
        });
        dup_mod.functions[dfid.index()].blocks.push(d_target);
        emit_void(
            &mut dup_mod,
            d_entry,
            Op::CondBranch {
                cond: dc,
                true_dest: d_target,
                false_dest: d_target,
            },
        );
        let (_, dpv) = emit_val(
            &mut dup_mod,
            d_target,
            Op::Phi {
                entries: vec![PhiInput::normal(d_entry, dc), PhiInput::normal(d_entry, dc)],
            },
        );
        emit_void(&mut dup_mod, d_target, Op::Return { value: Some(dpv) });
        assert!(peephole::Peephole.run(&mut dup_mod, dfid));
        assert!(verify_module(&dup_mod).is_ok());

        // 2) Sccp entry CondBranch seeding folds downstream diamond phi in Round 1.
        let mut s_mod = Module::new();
        let s_cid = add_global_class(&mut s_mod);
        let (sf, s_entry) = new_func(&mut s_mod, s_cid, "f_seed");
        let live_bb = BlockId::new(s_mod.blocks.len() as u32);
        s_mod.blocks.push(Block {
            preds: vec![Edge {
                from: s_entry,
                kind: EdgeKind::Normal,
            }],
            insts: Vec::new(),
        });
        let dead_bb = BlockId::new(s_mod.blocks.len() as u32);
        s_mod.blocks.push(Block {
            preds: vec![Edge {
                from: s_entry,
                kind: EdgeKind::Normal,
            }],
            insts: Vec::new(),
        });
        let join_bb = BlockId::new(s_mod.blocks.len() as u32);
        s_mod.blocks.push(Block {
            preds: vec![
                Edge {
                    from: live_bb,
                    kind: EdgeKind::Normal,
                },
                Edge {
                    from: dead_bb,
                    kind: EdgeKind::Normal,
                },
            ],
            insts: Vec::new(),
        });
        s_mod.functions[sf.index()]
            .blocks
            .extend([live_bb, dead_bb, join_bb]);
        let c_true = s_mod.consts.intern(Const::Bool(true));
        let (_, cond_true) = emit_val(&mut s_mod, s_entry, Op::LoadConst(c_true));
        emit_void(
            &mut s_mod,
            s_entry,
            Op::CondBranch {
                cond: cond_true,
                true_dest: live_bb,
                false_dest: dead_bb,
            },
        );
        let c100 = s_mod.consts.intern(Const::number(100.0));
        let (_, v_live) = emit_val(&mut s_mod, live_bb, Op::LoadConst(c100));
        emit_void(&mut s_mod, live_bb, Op::Branch { dest: join_bb });
        let c999 = s_mod.consts.intern(Const::number(999.0));
        let (_, v_dead) = emit_val(&mut s_mod, dead_bb, Op::LoadConst(c999));
        emit_void(&mut s_mod, dead_bb, Op::Branch { dest: join_bb });
        let (phi_iid, phi_v) = emit_val(
            &mut s_mod,
            join_bb,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(live_bb, v_live),
                    PhiInput::normal(dead_bb, v_dead),
                ],
            },
        );
        emit_void(&mut s_mod, join_bb, Op::Return { value: Some(phi_v) });
        assert!(verify_module(&s_mod).is_ok());
        assert!(sccp::Sccp.run(&mut s_mod, sf));
        assert!(verify_module(&s_mod).is_ok());
        assert!(
            matches!(s_mod.insts[phi_iid.index()].op, Op::LoadConst(k) if s_mod.consts.get(k) == Some(ConstView::number(100.0))),
            "entry CondBranch seeding must fold join phi in a single Sccp run"
        );

        // 3) Inline fresh caller const materialization + ic8 (254) budget check.
        let mut i_mod = Module::new();
        let i_cid = add_global_class(&mut i_mod);
        let (callee, c_entry) = new_func(&mut i_mod, i_cid, "callee_const");
        for idx in 0..4 {
            let pv = ValueId::new(i_mod.values.len() as u32);
            i_mod.values.push(Value {
                def: ValueDef::Param(idx),
                ty: Ty::Any,
            });
            i_mod.functions[callee.index()].params.push(pv);
        }
        let x_param = i_mod.functions[callee.index()].params[3];
        let c7 = i_mod.consts.intern(Const::number(7.0));
        let frame_c7 = ValueId::new(i_mod.values.len() as u32);
        i_mod.values.push(Value {
            def: ValueDef::Const(c7),
            ty: Ty::Any,
        });
        i_mod.functions[callee.index()]
            .frame_init_consts
            .push(frame_c7);
        let (_, sum_v) = emit_val(
            &mut i_mod,
            c_entry,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: frame_c7,
                rhs: x_param,
            },
        );
        emit_void(&mut i_mod, c_entry, Op::Return { value: Some(sum_v) });

        let (_caller, caller_entry) = new_func(&mut i_mod, i_cid, "caller_const");
        let (_, df) = emit_val(
            &mut i_mod,
            caller_entry,
            Op::DefineFunc {
                body: callee,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let (_, cl) = emit_val(&mut i_mod, caller_entry, Op::AllocClosure { func: df });
        let c5 = i_mod.consts.intern(Const::number(5.0));
        let (_, v5) = emit_val(&mut i_mod, caller_entry, Op::LoadConst(c5));
        let (_, r1) = emit_val(
            &mut i_mod,
            caller_entry,
            Op::Call {
                callee: cl,
                this: None,
                args: vec![v5],
                kind: CallKind::Dynamic,
            },
        );
        let (_, r2) = emit_val(
            &mut i_mod,
            caller_entry,
            Op::Call {
                callee: cl,
                this: None,
                args: vec![r1],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut i_mod, caller_entry, Op::Return { value: Some(r2) });
        assert!(verify_module(&i_mod).is_ok());
        let rep = inline_module(&mut i_mod, &InlinePolicy::default());
        assert_eq!(rep.sites_inlined, 2);
        assert!(verify_module(&i_mod).is_ok());
        assert!(optimize_module(&mut i_mod));
        assert!(verify_module(&i_mod).is_ok());

        // ic8 overflow (> 254) -> CallerBudgetExhausted.
        // Caller: 251 BinaryOps (251 ic8) + DefineFunc (1 ic8) + Call (2 ic8) = 254 ic8.
        // Callee: 3 BinaryOps (3 ic8) -> 254 - 2 + 3 = 255 > 254!
        let mut b_mod = Module::new();
        let b_cid = add_global_class(&mut b_mod);
        let (ic_callee, ic_c_entry) = new_func(&mut b_mod, b_cid, "ic_callee");
        for idx in 0..4 {
            let pv = ValueId::new(b_mod.values.len() as u32);
            b_mod.values.push(Value {
                def: ValueDef::Param(idx),
                ty: Ty::Any,
            });
            b_mod.functions[ic_callee.index()].params.push(pv);
        }
        let arg0 = b_mod.functions[ic_callee.index()].params[3];
        let mut acc = arg0;
        for _ in 0..3 {
            let (_, next) = emit_val(
                &mut b_mod,
                ic_c_entry,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: acc,
                    rhs: arg0,
                },
            );
            acc = next;
        }
        emit_void(&mut b_mod, ic_c_entry, Op::Return { value: Some(acc) });

        let (ic_caller, ic_caller_entry) = new_func(&mut b_mod, b_cid, "ic_caller");
        let pv0 = ValueId::new(b_mod.values.len() as u32);
        b_mod.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        b_mod.functions[ic_caller.index()].params.push(pv0);
        let mut cur = pv0;
        for _ in 0..251 {
            let (_, next) = emit_val(
                &mut b_mod,
                ic_caller_entry,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: cur,
                    rhs: pv0,
                },
            );
            cur = next;
        }
        let (_, df) = emit_val(
            &mut b_mod,
            ic_caller_entry,
            Op::DefineFunc {
                body: ic_callee,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let (_, cl) = emit_val(&mut b_mod, ic_caller_entry, Op::AllocClosure { func: df });
        let (_, res) = emit_val(
            &mut b_mod,
            ic_caller_entry,
            Op::Call {
                callee: cl,
                this: None,
                args: vec![cur],
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut b_mod, ic_caller_entry, Op::Return { value: Some(res) });
        assert!(verify_module(&b_mod).is_ok());
        let ic_rep = inline_module(
            &mut b_mod,
            &InlinePolicy {
                max_callee_insts: 64,
                max_inlined_insts_per_caller: 10_000,
            },
        );
        assert_eq!(ic_rep.sites_inlined, 0);
        assert_eq!(
            ic_rep.skips.get(&SkipReason::CallerBudgetExhausted),
            Some(&1)
        );
        assert!(verify_module(&b_mod).is_ok());
    }

    #[test]
    fn unit_opt_scratch_outlier_trim_and_multi_func_bit_exact_parity() {
        use erek_ir::{
            Catch, Dialect, FrameAbi, Signature, SourceLang, StaticBinOp, StaticCmpOp, StaticCmpTy,
            StaticScalarTy, StaticTy, StaticUnOp, SwitchCase, SwitchData, TryRegion,
        };

        let emit_typed = |module: &mut Module, bb: BlockId, op: Op, ty: Ty| -> (InstId, ValueId) {
            let iid = InstId::new(module.insts.len() as u32);
            let vid = ValueId::new(module.values.len() as u32);
            module.values.push(Value {
                def: ValueDef::Inst(iid),
                ty,
            });
            module.insts.push(Inst {
                op,
                result: Some(vid),
                block: bb,
                loc: None,
            });
            module.blocks[bb.index()].insts.push(iid);
            (iid, vid)
        };

        let add_block = |module: &mut Module, fid: FuncId, preds: Vec<Edge>| -> BlockId {
            let bb = BlockId::new(module.blocks.len() as u32);
            module.blocks.push(Block {
                preds,
                insts: Vec::new(),
            });
            module.functions[fid.index()].blocks.push(bb);
            bb
        };

        let mut base = Module::new();
        let dyn_cid = add_global_class(&mut base);

        let arkts_sym = base.sym.intern("LETSGLOBAL;");
        let static_cid = ClassId::new(base.classes.len() as u32);
        let mut static_cls = ClassData::new(arkts_sym, arkts_sym);
        static_cls.role = ClassRole::Global;
        static_cls.source_lang = SourceLang::ArkTS;
        base.classes.push(static_cls);

        let err_sym = base.sym.intern("Lstd/core/ArithmeticError;");
        let err_cid = ClassId::new(base.classes.len() as u32);
        let mut err_cls = ClassData::new(err_sym, err_sym);
        err_cls.source_lang = SourceLang::ArkTS;
        err_cls.modifiers |= Modifiers::EXTERNAL;
        base.classes.push(err_cls);

        // Function 0: normal warm-up function with diamond Phi + Mov + DebugData.
        let (f_warm, warm_entry) = new_func(&mut base, dyn_cid, "f0_warmup");
        let warm_left = add_block(
            &mut base,
            f_warm,
            vec![Edge {
                from: warm_entry,
                kind: EdgeKind::Normal,
            }],
        );
        let warm_right = add_block(
            &mut base,
            f_warm,
            vec![Edge {
                from: warm_entry,
                kind: EdgeKind::Normal,
            }],
        );
        let warm_join = add_block(
            &mut base,
            f_warm,
            vec![
                Edge {
                    from: warm_left,
                    kind: EdgeKind::Normal,
                },
                Edge {
                    from: warm_right,
                    kind: EdgeKind::Normal,
                },
            ],
        );
        let c_true = base.consts.intern(Const::Bool(true));
        let c_seven = base.consts.intern(Const::number(7.0));
        let c_nine = base.consts.intern(Const::number(9.0));
        let (i_wt, v_wt) = emit_val(&mut base, warm_entry, Op::LoadConst(c_true));
        emit_void(
            &mut base,
            warm_entry,
            Op::CondBranch {
                cond: v_wt,
                true_dest: warm_left,
                false_dest: warm_right,
            },
        );
        let (_, v_w7) = emit_val(&mut base, warm_left, Op::LoadConst(c_seven));
        let (i_wmov, v_w7m) = emit_val(&mut base, warm_left, Op::Mov { src: v_w7 });
        emit_void(&mut base, warm_left, Op::Branch { dest: warm_join });
        let (i_wdead, v_w9) = emit_val(&mut base, warm_right, Op::LoadConst(c_nine));
        emit_void(&mut base, warm_right, Op::Branch { dest: warm_join });
        let (_, v_wphi) = emit_val(
            &mut base,
            warm_join,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(warm_left, v_w7m),
                    PhiInput::normal(warm_right, v_w9),
                ],
            },
        );
        let i_wret = emit_void(
            &mut base,
            warm_join,
            Op::Return {
                value: Some(v_wphi),
            },
        );
        let loc_sym = base.sym.intern("loc0");
        base.functions[f_warm.index()].debug = Some(DebugData {
            source_file: None,
            source_code: None,
            line_table: vec![
                LineEntry {
                    inst: i_wt,
                    line: 10,
                },
                LineEntry {
                    inst: i_wdead,
                    line: 20,
                },
            ],
            column_table: vec![
                ColumnEntry {
                    inst: i_wmov,
                    column: 3,
                },
                ColumnEntry {
                    inst: i_wret,
                    column: 5,
                },
            ],
            param_names: Vec::new(),
            local_names: vec![LocalName {
                name: loc_sym,
                ty: None,
                scope: Some(LocalScope {
                    start: i_wmov,
                    end: i_wret,
                }),
            }],
            scope_names: None,
        });

        // Function 1: outlier mega-function exceeding MAX_RETAINED_SCRATCH_CAP (> 4,096).
        let (f_mega, mega_entry) = new_func(&mut base, dyn_cid, "f1_outlier_mega");
        let p_mega = ValueId::new(base.values.len() as u32);
        base.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        base.functions[f_mega.index()].params.push(p_mega);
        let c_one = base.consts.intern(Const::number(1.0));
        let c_two = base.consts.intern(Const::number(2.0));
        let (_, mut mega_acc) = emit_val(&mut base, mega_entry, Op::LoadConst(c_one));
        let (_, v_two) = emit_val(&mut base, mega_entry, Op::LoadConst(c_two));
        let mut cur_bb = mega_entry;
        let mut mega_line_entries = Vec::new();
        for step in 0..1_500u32 {
            // 3 value-producing ops per iteration -> 4,500+ instructions & values (> 4,096).
            let (i_add, v_sum) = emit_val(
                &mut base,
                cur_bb,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: mega_acc,
                    rhs: v_two,
                },
            );
            let (_, _dead_mul) = emit_val(
                &mut base,
                cur_bb,
                Op::BinaryOp {
                    op: BinOp::Mul,
                    lhs: v_sum,
                    rhs: v_two,
                },
            );
            let (_, v_mov) = emit_val(&mut base, cur_bb, Op::Mov { src: v_sum });
            mega_acc = v_mov;
            mega_line_entries.push(LineEntry {
                inst: i_add,
                line: step + 1,
            });
            if step % 250 == 249 {
                let next_bb = add_block(
                    &mut base,
                    f_mega,
                    vec![Edge {
                        from: cur_bb,
                        kind: EdgeKind::Normal,
                    }],
                );
                emit_void(&mut base, cur_bb, Op::Branch { dest: next_bb });
                cur_bb = next_bb;
            }
        }
        let (_, mega_live) = emit_val(
            &mut base,
            cur_bb,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: p_mega,
                rhs: mega_acc,
            },
        );
        emit_void(
            &mut base,
            cur_bb,
            Op::Return {
                value: Some(mega_live),
            },
        );
        base.functions[f_mega.index()].debug = Some(DebugData {
            source_file: None,
            source_code: None,
            line_table: mega_line_entries,
            column_table: Vec::new(),
            param_names: Vec::new(),
            local_names: Vec::new(),
            scope_names: None,
        });

        // Function 2: TryRegion with both throwing and folded non-throwing protected blocks + catch Phi.
        let (f_try, try_entry) = new_func(&mut base, dyn_cid, "f2_try_region");
        let try_b1 = add_block(
            &mut base,
            f_try,
            vec![Edge {
                from: try_entry,
                kind: EdgeKind::Normal,
            }],
        );
        let try_b2 = add_block(
            &mut base,
            f_try,
            vec![Edge {
                from: try_b1,
                kind: EdgeKind::Normal,
            }],
        );
        let catch_bb = add_block(
            &mut base,
            f_try,
            vec![
                Edge {
                    from: try_b1,
                    kind: EdgeKind::Exceptional,
                },
                Edge {
                    from: try_b2,
                    kind: EdgeKind::Exceptional,
                },
            ],
        );
        let exit_bb = add_block(
            &mut base,
            f_try,
            vec![
                Edge {
                    from: try_b2,
                    kind: EdgeKind::Normal,
                },
                Edge {
                    from: catch_bb,
                    kind: EdgeKind::Normal,
                },
            ],
        );
        let c10 = base.consts.intern(Const::number(10.0));
        let c20 = base.consts.intern(Const::number(20.0));
        let (_, v10) = emit_val(&mut base, try_entry, Op::LoadConst(c10));
        let (_, v20) = emit_val(&mut base, try_entry, Op::LoadConst(c20));
        emit_void(&mut base, try_entry, Op::Branch { dest: try_b1 });
        let g_sym = base.sym.intern("mightThrow");
        let (_, v_glob) = emit_val(
            &mut base,
            try_b1,
            Op::TryGetGlobal {
                name: g_sym,
                default: None,
            },
        );
        emit_void(&mut base, try_b1, Op::Branch { dest: try_b2 });
        // Untyped BinaryOp over two constants initially has `may_throw` until folded to LoadConst!
        let (_, v_fold30) = emit_val(
            &mut base,
            try_b2,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: v10,
                rhs: v20,
            },
        );
        let (_, v_try_res) = emit_val(
            &mut base,
            try_b2,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: v_glob,
                rhs: v_fold30,
            },
        );
        emit_void(&mut base, try_b2, Op::Branch { dest: exit_bb });
        let exc_val = ValueId::new(base.values.len() as u32);
        base.values.push(Value {
            def: ValueDef::ExceptionParam(catch_bb),
            ty: Ty::Any,
        });
        base.functions[f_try.index()].try_regions.push(TryRegion {
            protected: vec![try_b1, try_b2],
            catches: vec![Catch {
                type_class: None,
                handler: catch_bb,
                exception: exc_val,
            }],
        });
        let (_, v_cphi) = emit_val(
            &mut base,
            catch_bb,
            Op::Phi {
                entries: vec![
                    PhiInput::new(
                        Edge {
                            from: try_b1,
                            kind: EdgeKind::Exceptional,
                        },
                        v10,
                    ),
                    PhiInput::new(
                        Edge {
                            from: try_b2,
                            kind: EdgeKind::Exceptional,
                        },
                        v20,
                    ),
                ],
            },
        );
        let (_, v_catch_sum) = emit_val(
            &mut base,
            catch_bb,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: v_cphi,
                rhs: exc_val,
            },
        );
        emit_void(&mut base, catch_bb, Op::Branch { dest: exit_bb });
        let (_, v_exit_phi) = emit_val(
            &mut base,
            exit_bb,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(try_b2, v_try_res),
                    PhiInput::normal(catch_bb, v_catch_sum),
                ],
            },
        );
        emit_void(
            &mut base,
            exit_bb,
            Op::Return {
                value: Some(v_exit_phi),
            },
        );

        // Function 3: Switch (`===` folding + uniform Switch collapse) + empty jump + chain + Phi + Mov.
        let (f_sw, sw_entry) = new_func(&mut base, dyn_cid, "f3_switch_phi_mov");
        let p_sw = ValueId::new(base.values.len() as u32);
        base.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Any,
        });
        base.functions[f_sw.index()].params.push(p_sw);
        let sw_arm0 = add_block(
            &mut base,
            f_sw,
            vec![Edge {
                from: sw_entry,
                kind: EdgeKind::Normal,
            }],
        );
        let sw_arm1 = add_block(
            &mut base,
            f_sw,
            vec![Edge {
                from: sw_entry,
                kind: EdgeKind::Normal,
            }],
        );
        let sw_def = add_block(
            &mut base,
            f_sw,
            vec![Edge {
                from: sw_entry,
                kind: EdgeKind::Normal,
            }],
        );
        let sw_empty = add_block(
            &mut base,
            f_sw,
            vec![Edge {
                from: sw_arm1,
                kind: EdgeKind::Normal,
            }],
        );
        let sw_tail = add_block(
            &mut base,
            f_sw,
            vec![
                Edge {
                    from: sw_arm0,
                    kind: EdgeKind::Normal,
                },
                Edge {
                    from: sw_empty,
                    kind: EdgeKind::Normal,
                },
                Edge {
                    from: sw_def,
                    kind: EdgeKind::Normal,
                },
            ],
        );
        let sw_final = add_block(
            &mut base,
            f_sw,
            vec![Edge {
                from: sw_tail,
                kind: EdgeKind::Normal,
            }],
        );
        let c_neg0 = base.consts.intern(Const::number(-0.0));
        let c_pos0 = base.consts.intern(Const::number(0.0));
        let c_42 = base.consts.intern(Const::number(42.0));
        let c_77 = base.consts.intern(Const::number(77.0));
        let (_, v_disc) = emit_val(&mut base, sw_entry, Op::LoadConst(c_neg0));
        emit_void(
            &mut base,
            sw_entry,
            Op::Switch(Box::new(SwitchData {
                discriminant: v_disc,
                cases: vec![
                    SwitchCase::new(c_42, sw_arm0),
                    SwitchCase::new(c_pos0, sw_arm1), // -0.0 === +0.0 matches arm1!
                ],
                default_dest: sw_def,
            })),
        );
        let (_, v_a0) = emit_val(&mut base, sw_arm0, Op::LoadConst(c_42));
        emit_void(&mut base, sw_arm0, Op::Branch { dest: sw_tail });
        let (_, v_a1) = emit_val(&mut base, sw_arm1, Op::LoadConst(c_77));
        let (_, v_a1_m1) = emit_val(&mut base, sw_arm1, Op::Mov { src: v_a1 });
        let (_, v_a1_m2) = emit_val(&mut base, sw_arm1, Op::Mov { src: v_a1_m1 });
        emit_void(&mut base, sw_arm1, Op::Branch { dest: sw_empty });
        emit_void(&mut base, sw_empty, Op::Branch { dest: sw_tail });
        let (_, v_ad) = emit_val(&mut base, sw_def, Op::LoadConst(c_one));
        emit_void(&mut base, sw_def, Op::Branch { dest: sw_tail });
        let (_, v_sw_phi) = emit_val(
            &mut base,
            sw_tail,
            Op::Phi {
                entries: vec![
                    PhiInput::normal(sw_arm0, v_a0),
                    PhiInput::normal(sw_empty, v_a1_m2),
                    PhiInput::normal(sw_def, v_ad),
                ],
            },
        );
        // Uniform-target Switch on parameter collapses to Branch(sw_final).
        emit_void(
            &mut base,
            sw_tail,
            Op::Switch(Box::new(SwitchData {
                discriminant: p_sw,
                cases: vec![SwitchCase::new(c_42, sw_final)],
                default_dest: sw_final,
            })),
        );
        emit_void(
            &mut base,
            sw_final,
            Op::Return {
                value: Some(v_sw_phi),
            },
        );

        // Function 4: Dialect::StaticArkTS fixed-width arithmetic, cast, nullvalue, & non-zero div TryRegion.
        let st_sym = base.sym.intern("f4_static_arkts");
        let f_static = FuncId::new(base.functions.len() as u32);
        let mut st_fn = FunctionData::new(static_cid, st_sym, FunctionKind::Function);
        st_fn.dialect = Dialect::StaticArkTS;
        st_fn.modifiers = Modifiers::PUBLIC | Modifiers::STATIC;
        st_fn.frame_abi = FrameAbi::for_static_arkts(true);
        st_fn.sig = Some(Signature {
            param_tys: vec![Ty::Static(StaticTy::I32)],
            return_ty: Some(Ty::Static(StaticTy::I32)),
        });
        let p_st = ValueId::new(base.values.len() as u32);
        base.values.push(Value {
            def: ValueDef::Param(0),
            ty: Ty::Static(StaticTy::I32),
        });
        st_fn.params.push(p_st);
        let st_entry = BlockId::new(base.blocks.len() as u32);
        base.blocks.push(Block::default());
        st_fn.blocks.push(st_entry);
        base.functions.push(st_fn);
        base.classes[static_cid.index()].methods.push(f_static);

        let st_div_bb = add_block(
            &mut base,
            f_static,
            vec![Edge {
                from: st_entry,
                kind: EdgeKind::Normal,
            }],
        );
        let st_true_bb = add_block(
            &mut base,
            f_static,
            vec![Edge {
                from: st_div_bb,
                kind: EdgeKind::Normal,
            }],
        );
        let st_false_bb = add_block(
            &mut base,
            f_static,
            vec![Edge {
                from: st_div_bb,
                kind: EdgeKind::Normal,
            }],
        );
        let st_catch_bb = add_block(
            &mut base,
            f_static,
            vec![Edge {
                from: st_div_bb,
                kind: EdgeKind::Exceptional,
            }],
        );

        let ci100 = base.consts.intern(Const::Int32(100));
        let ci4 = base.consts.intern(Const::Int32(4));
        let ci0 = base.consts.intern(Const::Int32(0));
        let (_, vi100) = emit_typed(
            &mut base,
            st_entry,
            Op::LoadConst(ci100),
            Ty::Static(StaticTy::I32),
        );
        let (_, vi4) = emit_typed(
            &mut base,
            st_entry,
            Op::LoadConst(ci4),
            Ty::Static(StaticTy::I32),
        );
        let (_, vi0) = emit_typed(
            &mut base,
            st_entry,
            Op::LoadConst(ci0),
            Ty::Static(StaticTy::I32),
        );
        let (_, v_neg) = emit_typed(
            &mut base,
            st_entry,
            Op::StaticUnary {
                op: StaticUnOp::Neg,
                ty: StaticScalarTy::I32,
                src: vi4,
            },
            Ty::Static(StaticTy::I32),
        );
        let (_, v_cast64) = emit_typed(
            &mut base,
            st_entry,
            Op::StaticCast {
                from: StaticScalarTy::I32,
                to: StaticScalarTy::I64,
                src: v_neg,
            },
            Ty::Static(StaticTy::I64),
        );
        let (_, v_back32) = emit_typed(
            &mut base,
            st_entry,
            Op::StaticCast {
                from: StaticScalarTy::I64,
                to: StaticScalarTy::I32,
                src: v_cast64,
            },
            Ty::Static(StaticTy::I32),
        );
        let (_, v_env) = emit_typed(
            &mut base,
            st_entry,
            Op::EtsNullValue,
            Ty::Static(StaticTy::Reference(err_cid)),
        );
        let (_, v_is_nv) = emit_typed(
            &mut base,
            st_entry,
            Op::EtsIsNullValue { val: v_env },
            Ty::Static(StaticTy::U1),
        );
        emit_void(&mut base, st_entry, Op::Branch { dest: st_div_bb });

        // Non-zero constant division inside TryRegion folds to 25 and prunes st_catch_bb!
        let (_, v_q25) = emit_typed(
            &mut base,
            st_div_bb,
            Op::StaticBinary {
                op: StaticBinOp::Div,
                ty: StaticScalarTy::I32,
                lhs: vi100,
                rhs: vi4,
            },
            Ty::Static(StaticTy::I32),
        );
        let (_, v_cmp) = emit_typed(
            &mut base,
            st_div_bb,
            Op::StaticCompare {
                op: StaticCmpOp::Gt,
                ty: StaticCmpTy::I32,
                lhs: v_q25,
                rhs: v_back32,
            },
            Ty::Static(StaticTy::U1),
        );
        let (_, v_and_cond) = emit_typed(
            &mut base,
            st_div_bb,
            Op::StaticBinary {
                op: StaticBinOp::BitAnd,
                ty: StaticScalarTy::U1,
                lhs: v_cmp,
                rhs: v_is_nv,
            },
            Ty::Static(StaticTy::U1),
        );
        emit_void(
            &mut base,
            st_div_bb,
            Op::CondBranch {
                cond: v_and_cond,
                true_dest: st_true_bb,
                false_dest: st_false_bb,
            },
        );
        let st_exc = ValueId::new(base.values.len() as u32);
        base.values.push(Value {
            def: ValueDef::ExceptionParam(st_catch_bb),
            ty: Ty::Static(StaticTy::Reference(err_cid)),
        });
        base.functions[f_static.index()]
            .try_regions
            .push(TryRegion {
                protected: vec![st_div_bb],
                catches: vec![Catch {
                    type_class: Some(err_cid),
                    handler: st_catch_bb,
                    exception: st_exc,
                }],
            });
        let (_, v_st_ans) = emit_typed(
            &mut base,
            st_true_bb,
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: p_st,
                rhs: v_q25,
            },
            Ty::Static(StaticTy::I32),
        );
        emit_void(
            &mut base,
            st_true_bb,
            Op::Return {
                value: Some(v_st_ans),
            },
        );
        emit_void(&mut base, st_false_bb, Op::Return { value: Some(vi0) });
        emit_void(&mut base, st_catch_bb, Op::Return { value: Some(vi0) });

        // Function 5: bodyless external declaration (skipped by `optimize_module`).
        let ext_sym = base.sym.intern("f5_external");
        let f_ext = FuncId::new(base.functions.len() as u32);
        let mut ext_fn = FunctionData::new(dyn_cid, ext_sym, FunctionKind::Function);
        ext_fn.modifiers = Modifiers::STATIC | Modifiers::EXTERNAL;
        ext_fn.is_external = true;
        base.functions.push(ext_fn);
        base.classes[dyn_cid.index()].methods.push(f_ext);

        let base_ver = verify_module(&base);
        assert!(
            base_ver.is_ok(),
            "initial verify failed: {:?}",
            base_ver.errors
        );

        // Prove `f_mega` exceeds MAX_RETAINED_SCRATCH_CAP during pass execution
        // before `optimize_func_with_scratch` trims it back!
        {
            let mut probe_mod = base.clone();
            let mut raw_sccp = sccp::SccpScratch::default();
            let _ = sccp::Sccp.run_with_scratch(&mut probe_mod, f_mega, &mut raw_sccp);
            assert!(
                raw_sccp.max_capacity() > MAX_RETAINED_SCRATCH_CAP,
                "f_mega must push SccpScratch past MAX_RETAINED_SCRATCH_CAP ({}), got {}",
                MAX_RETAINED_SCRATCH_CAP,
                raw_sccp.max_capacity()
            );
            let mut raw_adce = dce::AdceScratch::default();
            let mut raw_dbg = const_eval::DebugPruneScratch::default();
            let _ = dce::Adce.run_with_scratch(&mut probe_mod, f_mega, &mut raw_adce, &mut raw_dbg);
            assert!(
                raw_adce.max_capacity() > MAX_RETAINED_SCRATCH_CAP,
                "f_mega must push AdceScratch past MAX_RETAINED_SCRATCH_CAP ({}), got {}",
                MAX_RETAINED_SCRATCH_CAP,
                raw_adce.max_capacity()
            );
        }

        // 1) `optimize_module` (reuses one internal OptScratch across f0..f5).
        let mut mod_via_module = base.clone();
        assert!(optimize_module(&mut mod_via_module));
        let ver_mod = verify_module(&mod_via_module);
        assert!(
            ver_mod.is_ok(),
            "optimize_module verify: {:?}",
            ver_mod.errors
        );

        // 2) `optimize_func_with_scratch` reusing one caller-owned OptScratch,
        //    asserting capacity bounding after every function (including f_mega!).
        let mut mod_via_scratch = base.clone();
        let mut shared_scratch = OptScratch::new();
        assert_eq!(shared_scratch.max_retained_capacity(), 0);
        for fi in 0..mod_via_scratch.functions.len() {
            let fid = FuncId::new(fi as u32);
            if mod_via_scratch.functions[fi].blocks.is_empty() {
                continue;
            }
            let _ = optimize_func_with_scratch(&mut mod_via_scratch, fid, &mut shared_scratch);
            assert!(
                shared_scratch.max_retained_capacity() <= MAX_RETAINED_SCRATCH_CAP,
                "OptScratch retained capacity {} exceeded cap {} after func {}",
                shared_scratch.max_retained_capacity(),
                MAX_RETAINED_SCRATCH_CAP,
                fi
            );
            if fid == f_mega {
                // Tables inflated past 4,096 in Round 1 either reset to 0 in
                // `trim_after_func` (`sccp.lattice`, `adce.all_insts`) or
                // already shrank to `<= 64` in Round 2 via `clear_det_*_for_len`
                // once Round 1 folded `f_mega` down to 3 instructions!
                assert_eq!(shared_scratch.sccp.lattice.capacity(), 0);
                assert_eq!(shared_scratch.adce.all_insts.capacity(), 0);
                assert!(shared_scratch.adce.live.capacity() <= 64);
                assert!(shared_scratch.adce.def_inst.capacity() <= 64);
                assert!(shared_scratch.copyprop.owned_values.capacity() <= 64);
            } else {
                assert!(shared_scratch.max_retained_capacity() > 0);
            }
        }
        let ver_scratch = verify_module(&mod_via_scratch);
        assert!(
            ver_scratch.is_ok(),
            "optimize_func_with_scratch verify: {:?}",
            ver_scratch.errors
        );

        // 3) Fresh `optimize_func` per function on a cloned module.
        let mut mod_via_fresh = base;
        for fi in 0..mod_via_fresh.functions.len() {
            let fid = FuncId::new(fi as u32);
            if mod_via_fresh.functions[fi].blocks.is_empty() {
                continue;
            }
            let _ = optimize_func(&mut mod_via_fresh, fid);
        }
        let ver_fresh = verify_module(&mod_via_fresh);
        assert!(
            ver_fresh.is_ok(),
            "fresh optimize_func verify: {:?}",
            ver_fresh.errors
        );

        // Bit-exact IR parity across all three execution paths (`N20`).
        let dump_fresh = format!("{mod_via_fresh:#?}");
        let dump_module = format!("{mod_via_module:#?}");
        let dump_scratch = format!("{mod_via_scratch:#?}");
        assert_eq!(
            dump_module, dump_fresh,
            "optimize_module diverged from fresh per-function optimize_func"
        );
        assert_eq!(
            dump_scratch, dump_fresh,
            "optimize_func_with_scratch diverged from fresh per-function optimize_func"
        );
    }

    #[test]
    fn unit_inner_loop_hash_clear_shrinks_after_first_small_block() {
        use erek_ir::{SwitchCase, SwitchData};

        // ── 1) CopyProp `dead_insts`: 1 block with 2,048 removable Movs + N blocks with 1 Mov ──
        let build_mov_spike =
            |num_small_blocks: usize, pad_live_in_entry: bool| -> (Module, FuncId) {
                let mut m = Module::new();
                let cid = add_global_class(&mut m);
                let (fid, entry) = new_func(&mut m, cid, "mov_spike");
                let p_cond = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(0),
                    ty: Ty::Any,
                });
                let p_x = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(1),
                    ty: Ty::Any,
                });
                m.functions[fid.index()].params.extend([p_cond, p_x]);

                let mut cur = p_x;
                for _ in 0..2_048 {
                    let (_, nxt) = emit_val(&mut m, entry, Op::Mov { src: cur });
                    cur = nxt;
                }
                if pad_live_in_entry {
                    for _ in 0..2_048 {
                        let (_, sum) = emit_val(
                            &mut m,
                            entry,
                            Op::BinaryOp {
                                op: BinOp::Add,
                                lhs: cur,
                                rhs: p_x,
                            },
                        );
                        cur = sum;
                    }
                }
                if num_small_blocks == 0 {
                    emit_void(&mut m, entry, Op::Return { value: Some(cur) });
                    return (m, fid);
                }

                let mut small_bbs = Vec::with_capacity(num_small_blocks);
                for _ in 0..num_small_blocks {
                    let bb = BlockId::new(m.blocks.len() as u32);
                    m.blocks.push(Block::default());
                    m.functions[fid.index()].blocks.push(bb);
                    small_bbs.push(bb);
                }
                let exit_bb = BlockId::new(m.blocks.len() as u32);
                m.blocks.push(Block::default());
                m.functions[fid.index()].blocks.push(exit_bb);

                emit_void(
                    &mut m,
                    entry,
                    Op::CondBranch {
                        cond: p_cond,
                        true_dest: small_bbs[0],
                        false_dest: exit_bb,
                    },
                );
                m.blocks[small_bbs[0].index()].preds.push(Edge {
                    from: entry,
                    kind: EdgeKind::Normal,
                });
                m.blocks[exit_bb.index()].preds.push(Edge {
                    from: entry,
                    kind: EdgeKind::Normal,
                });

                let mut phi_entries = vec![PhiInput::normal(entry, cur)];
                for i in 0..num_small_blocks {
                    let bb = small_bbs[i];
                    let (_, moved) = emit_val(&mut m, bb, Op::Mov { src: cur });
                    cur = moved;
                    if i + 1 < num_small_blocks {
                        let nxt_bb = small_bbs[i + 1];
                        emit_void(
                            &mut m,
                            bb,
                            Op::CondBranch {
                                cond: p_cond,
                                true_dest: nxt_bb,
                                false_dest: exit_bb,
                            },
                        );
                        m.blocks[nxt_bb.index()].preds.push(Edge {
                            from: bb,
                            kind: EdgeKind::Normal,
                        });
                        m.blocks[exit_bb.index()].preds.push(Edge {
                            from: bb,
                            kind: EdgeKind::Normal,
                        });
                    } else {
                        emit_void(&mut m, bb, Op::Branch { dest: exit_bb });
                        m.blocks[exit_bb.index()].preds.push(Edge {
                            from: bb,
                            kind: EdgeKind::Normal,
                        });
                    }
                    phi_entries.push(PhiInput::normal(bb, cur));
                }
                let (_, joined) = emit_val(
                    &mut m,
                    exit_bb,
                    Op::Phi {
                        entries: phi_entries,
                    },
                );
                emit_void(
                    &mut m,
                    exit_bb,
                    Op::Return {
                        value: Some(joined),
                    },
                );
                (m, fid)
            };

        // Sanity: 2,048 Movs in a single large block grows `dead_insts` > 64.
        {
            let (mut m0, f0) = build_mov_spike(0, true);
            assert!(verify_module(&m0).is_ok());
            let mut cp_scratch = copyprop::CopyPropScratch::default();
            let mut dbg_scratch = const_eval::DebugPruneScratch::default();
            assert!(copyprop::CopyProp.run_with_scratch(
                &mut m0,
                f0,
                &mut cp_scratch,
                &mut dbg_scratch
            ));
            assert!(
                cp_scratch.dead_insts.capacity() > 64,
                "expected > 64 capacity on large block alone, got {}",
                cp_scratch.dead_insts.capacity()
            );
        }

        // First small block (1 Mov) shrinks `dead_insts` back to <= 64 immediately.
        {
            let (mut m1, f1) = build_mov_spike(1, false);
            assert!(verify_module(&m1).is_ok());
            let mut cp_scratch = copyprop::CopyPropScratch::default();
            let mut dbg_scratch = const_eval::DebugPruneScratch::default();
            assert!(copyprop::CopyProp.run_with_scratch(
                &mut m1,
                f1,
                &mut cp_scratch,
                &mut dbg_scratch
            ));
            assert!(
                cp_scratch.dead_insts.capacity() <= 64,
                "dead_insts capacity must shrink to <= 64 after first small block, got {}",
                cp_scratch.dead_insts.capacity()
            );
        }

        // Full 2,048-Mov block + 1,024 1-Mov blocks: capacity <= 64 and bit-exact with optimize_func.
        {
            let (m_base, f_all) = build_mov_spike(1_024, false);
            assert!(verify_module(&m_base).is_ok());
            let mut m_scratch = m_base.clone();
            let mut scratch = OptScratch::new();
            assert!(optimize_func_with_scratch(
                &mut m_scratch,
                f_all,
                &mut scratch
            ));
            assert!(
                scratch.copyprop.dead_insts.capacity() <= 64,
                "dead_insts capacity must stay <= 64 across 1,024 small blocks, got {}",
                scratch.copyprop.dead_insts.capacity()
            );
            assert!(verify_module(&m_scratch).is_ok());

            let mut m_fresh = m_base;
            assert!(optimize_func(&mut m_fresh, f_all));
            assert!(verify_module(&m_fresh).is_ok());
            assert_eq!(format!("{m_scratch:#?}"), format!("{m_fresh:#?}"));
        }

        // ── 2) CfgSimplify `seen_phi_edges`: 2,048-entry Phi + N blocks with 2-entry Phi ──
        let build_phi_spike = |num_small_phis: usize| -> (Module, FuncId) {
            let mut m = Module::new();
            let cid = add_global_class(&mut m);
            let (fid, entry) = new_func(&mut m, cid, "phi_spike");
            let p_disc = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(0),
                ty: Ty::Any,
            });
            let p_cond = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(1),
                ty: Ty::Any,
            });
            let p_x = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(2),
                ty: Ty::Any,
            });
            m.functions[fid.index()]
                .params
                .extend([p_disc, p_cond, p_x]);

            let (_, v_alt) = emit_val(
                &mut m,
                entry,
                Op::BinaryOp {
                    op: BinOp::Add,
                    lhs: p_x,
                    rhs: p_disc,
                },
            );

            let mut arms = Vec::with_capacity(2_048);
            for _ in 0..2_048 {
                let arm = BlockId::new(m.blocks.len() as u32);
                m.blocks.push(Block {
                    preds: vec![Edge {
                        from: entry,
                        kind: EdgeKind::Normal,
                    }],
                    insts: Vec::new(),
                });
                m.functions[fid.index()].blocks.push(arm);
                arms.push(arm);
            }
            // One extra chain hop `arms[0] -> arm0_hop -> big_join` triggers CfgSimplify
            // chain contraction -> `rebuild_predecessors`.
            let arm0_hop = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block {
                preds: vec![Edge {
                    from: arms[0],
                    kind: EdgeKind::Normal,
                }],
                insts: Vec::new(),
            });
            m.functions[fid.index()].blocks.push(arm0_hop);

            let big_join = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            m.functions[fid.index()].blocks.push(big_join);

            let mut cases = Vec::with_capacity(2_047);
            for (k, &arm) in arms[..2_047].iter().enumerate() {
                let ck = m.consts.intern(Const::Int32(k as u32));
                cases.push(SwitchCase::new(ck, arm));
            }
            emit_void(
                &mut m,
                entry,
                Op::Switch(Box::new(SwitchData {
                    discriminant: p_disc,
                    cases,
                    default_dest: arms[2_047],
                })),
            );

            emit_void(&mut m, arms[0], Op::Branch { dest: arm0_hop });
            emit_void(&mut m, arm0_hop, Op::Branch { dest: big_join });
            m.blocks[big_join.index()].preds.push(Edge {
                from: arm0_hop,
                kind: EdgeKind::Normal,
            });
            let mut big_phi_entries = Vec::with_capacity(2_048);
            big_phi_entries.push(PhiInput::normal(arm0_hop, v_alt));
            for &arm in &arms[1..] {
                // Keep each switch arm non-empty so `big_join` retains all 2,048
                // incoming edges rather than collapsing empty switch arms.
                let (_, arm_v) = emit_val(
                    &mut m,
                    arm,
                    Op::BinaryOp {
                        op: BinOp::Add,
                        lhs: p_x,
                        rhs: p_cond,
                    },
                );
                emit_void(&mut m, arm, Op::Branch { dest: big_join });
                m.blocks[big_join.index()].preds.push(Edge {
                    from: arm,
                    kind: EdgeKind::Normal,
                });
                big_phi_entries.push(PhiInput::normal(arm, arm_v));
            }

            let (_, mut cur_val) = emit_val(
                &mut m,
                big_join,
                Op::Phi {
                    entries: big_phi_entries,
                },
            );
            let mut cur_bb = big_join;

            for _ in 0..num_small_phis {
                let left = BlockId::new(m.blocks.len() as u32);
                m.blocks.push(Block {
                    preds: vec![Edge {
                        from: cur_bb,
                        kind: EdgeKind::Normal,
                    }],
                    insts: Vec::new(),
                });
                let right = BlockId::new(m.blocks.len() as u32);
                m.blocks.push(Block {
                    preds: vec![Edge {
                        from: cur_bb,
                        kind: EdgeKind::Normal,
                    }],
                    insts: Vec::new(),
                });
                let join = BlockId::new(m.blocks.len() as u32);
                m.blocks.push(Block {
                    preds: vec![
                        Edge {
                            from: left,
                            kind: EdgeKind::Normal,
                        },
                        Edge {
                            from: right,
                            kind: EdgeKind::Normal,
                        },
                    ],
                    insts: Vec::new(),
                });
                m.functions[fid.index()].blocks.extend([left, right, join]);
                emit_void(
                    &mut m,
                    cur_bb,
                    Op::CondBranch {
                        cond: p_cond,
                        true_dest: left,
                        false_dest: right,
                    },
                );
                // Keep left/right non-empty so empty-jump threading doesn't collapse the diamond!
                let (_, l_val) = emit_val(
                    &mut m,
                    left,
                    Op::BinaryOp {
                        op: BinOp::Add,
                        lhs: cur_val,
                        rhs: p_x,
                    },
                );
                emit_void(&mut m, left, Op::Branch { dest: join });
                let (_, r_val) = emit_val(
                    &mut m,
                    right,
                    Op::BinaryOp {
                        op: BinOp::Sub,
                        lhs: cur_val,
                        rhs: v_alt,
                    },
                );
                emit_void(&mut m, right, Op::Branch { dest: join });
                let (_, j_phi) = emit_val(
                    &mut m,
                    join,
                    Op::Phi {
                        entries: vec![
                            PhiInput::normal(left, l_val),
                            PhiInput::normal(right, r_val),
                        ],
                    },
                );
                cur_val = j_phi;
                cur_bb = join;
            }
            emit_void(
                &mut m,
                cur_bb,
                Op::Return {
                    value: Some(cur_val),
                },
            );
            (m, fid)
        };

        // Sanity: 2,048-entry Phi alone grows `seen_phi_edges` > 64.
        {
            let (mut m0, f0) = build_phi_spike(0);
            assert!(verify_module(&m0).is_ok());
            let mut cfg_scratch = dce::CfgSimplifyScratch::default();
            let mut dbg_scratch = const_eval::DebugPruneScratch::default();
            assert!(dce::CfgSimplify.run_with_scratch(
                &mut m0,
                f0,
                &mut cfg_scratch,
                &mut dbg_scratch
            ));
            assert!(
                cfg_scratch.seen_phi_edges.capacity() > 64,
                "expected > 64 capacity on 2,048-entry Phi alone, got {}",
                cfg_scratch.seen_phi_edges.capacity()
            );
        }

        // First small 2-entry Phi block shrinks `seen_phi_edges` back to <= 64 immediately.
        {
            let (mut m1, f1) = build_phi_spike(1);
            assert!(verify_module(&m1).is_ok());
            let mut cfg_scratch = dce::CfgSimplifyScratch::default();
            let mut dbg_scratch = const_eval::DebugPruneScratch::default();
            assert!(dce::CfgSimplify.run_with_scratch(
                &mut m1,
                f1,
                &mut cfg_scratch,
                &mut dbg_scratch
            ));
            assert!(
                cfg_scratch.seen_phi_edges.capacity() <= 64,
                "seen_phi_edges capacity must shrink to <= 64 after first 2-entry Phi, got {}",
                cfg_scratch.seen_phi_edges.capacity()
            );
        }

        // Full 2,048-entry Phi + 1,024 2-entry Phi blocks: capacity <= 64 and bit-exact with optimize_func.
        {
            let (m_base, f_all) = build_phi_spike(1_024);
            assert!(verify_module(&m_base).is_ok());
            let mut m_scratch = m_base.clone();
            let mut scratch = OptScratch::new();
            assert!(optimize_func_with_scratch(
                &mut m_scratch,
                f_all,
                &mut scratch
            ));
            assert!(
                scratch.cfg.seen_phi_edges.capacity() <= 64,
                "seen_phi_edges capacity must stay <= 64 across 1,024 2-entry Phis, got {}",
                scratch.cfg.seen_phi_edges.capacity()
            );
            assert!(verify_module(&m_scratch).is_ok());

            let mut m_fresh = m_base;
            assert!(optimize_func(&mut m_fresh, f_all));
            assert!(verify_module(&m_fresh).is_ok());
            assert_eq!(format!("{m_scratch:#?}"), format!("{m_fresh:#?}"));
        }
    }
}
