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
//! # Fixed Two-Round Pass Schedule & Opt-In Inlining
//!
//! [`optimize_func`] (and [`optimize_module`] across every non-empty function
//! body) executes a deterministic two-round pass schedule with conditional
//! trailing copy/dead-code cleanup:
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

use erek_ir::{FuncId, Module};

/// A function-level optimization pass.
pub trait FuncPass {
    /// Run the pass on `func` within `module`.
    /// Returns `true` if the IR was modified.
    fn run(&self, module: &mut Module, func: FuncId) -> bool;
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
/// Returns `true` if any pass modified `module`.
pub fn optimize_func(module: &mut Module, func: FuncId) -> bool {
    let mut changed = false;

    // Round 1: peephole → sccp → adce + cfg simplify → copyprop
    changed |= peephole::Peephole.run(module, func);
    changed |= sccp::Sccp.run(module, func);
    changed |= dce::Adce.run(module, func);
    changed |= dce::CfgSimplify.run(module, func);
    changed |= copyprop::CopyProp.run(module, func);

    // Round 2: peephole → adce + cfg simplify → trailing copyprop (`R3-A12`)
    changed |= peephole::Peephole.run(module, func);
    changed |= dce::Adce.run(module, func);
    changed |= dce::CfgSimplify.run(module, func);
    if copyprop::CopyProp.run(module, func) {
        changed = true;
        let _ = dce::Adce.run(module, func);
        let _ = dce::CfgSimplify.run(module, func);
    }

    changed
}

/// Run the optimization pipeline on all functions in the module. Bodyless
/// functions (external/native declarations) are skipped.
pub fn optimize_module(module: &mut Module) -> bool {
    let func_count = module.functions.len();
    let mut changed = false;
    for i in 0..func_count {
        let func_id = FuncId::new(i as u32);
        let Some(func) = module.func(func_id) else {
            continue;
        };
        if func.blocks.is_empty() {
            continue;
        }
        changed |= optimize_func(module, func_id);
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
}
