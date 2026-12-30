# erek-opt

Format-independent SSA optimization passes (`IR → IR`) over [`erek_ir::Module`](../erek-ir/README.md).

## 1. Purpose & Layering Contract

`erek-opt` transforms [`erek_ir::Module`](../erek-ir/README.md) in place while preserving [`erek_ir::verify_module`](../erek-ir/README.md) structural and split-dominance invariants, dynamic ECMAScript (`Dialect::DynamicEcma`) and fixed-width static ArkTS 1.2 (`Dialect::StaticArkTS`) runtime semantics, and VM exception-dispatch behavior.

- **Strict format independence**: `[dependencies]` in [`Cargo.toml`](Cargo.toml) lists **only** `erek-ir` and pure-Rust zero-dep `libm` (for cross-platform deterministic IEEE-754 math) — never `erek-abc`, `erek-abc-ir`, `erek-hbc`, `erek-hbc-ir`, or any `*-sys` crate. Container and ISA crates appear exclusively in `[dev-dependencies]` for end-to-end `decode → lift → optimize → lower` regression tests.
- **Total over arbitrary IR**: passes forbid `unsafe_code`, enforce `#![deny(missing_docs)]` and zero direct/mutual/derived recursion, never panic on malformed or partially pruned arena data, and skip any construct that cannot be rewritten soundly.

## 2. Pass Pipeline & Reusable `OptScratch`

[`optimize_module`](src/lib.rs), [`optimize_func_with_scratch`](src/lib.rs), and [`optimize_func`](src/lib.rs) execute a fixed two-round pipeline with conditional trailing copy and dead-code cleanup on every function with a body:

1. **Round 1**: `Peephole` → `Sccp` → `Adce` → `CfgSimplify` → `CopyProp`
2. **Round 2 (cleanup)**: `Peephole` → `Adce` → `CfgSimplify` → `CopyProp` (+ trailing `Adce` → `CfgSimplify` whenever Round 2 `CopyProp` folds newly exposed trivial phis or copies)

Single-ID pass lookup tables use deterministic fixed-seed [`erek_ir::collections::DetHashMap`](../erek-ir/src/collections/hash.rs) / [`DetHashSet`](../erek-ir/src/collections/hash.rs), while lookup-only multi-ID edge/pair tables use `RandomState` hash tables inside [`OptScratch`](src/lib.rs) to prevent adversarial branch-pair probe collisions (with zero hash-order iteration anywhere, `N20`). [`optimize_module`](src/lib.rs) allocates a single [`OptScratch`](src/lib.rs) and reuses its worklists, hash maps/sets, and block/instruction buffers across all functions—shrinking oversized inner-loop tables immediately and resetting any table that exceeded `4,096` entries on an outlier function so steady-state scratch memory stays under `1 MiB`; callers driving custom per-function loops can reuse an [`OptScratch::new()`](src/lib.rs) directly via [`optimize_func_with_scratch`](src/lib.rs).

| Pass / Kernel | Module | Role |
|---------------|--------|------|
| `const_eval` | [`src/const_eval.rs`](src/const_eval.rs) | Shared ECMA-262 and `Dialect::StaticArkTS` constant-evaluation kernel (`BinaryOp`, `Compare`, `UnaryOp`, `ToInt32`/`ToUint32`, `ecma_pow`, `ToBoolean`, `eval_strict_eq`, `Switch` evaluation; fixed-width `StaticUnary`, `StaticBinary`, `StaticCompare`, all 35 `StaticCast` conversions, `EtsIsNullValue`, and static integer truthiness; `CondBranch`/`Switch -> Branch` rewriting, batched operand substitution, and `DebugData` pruning) |
| `Peephole` | [`src/peephole.rs`](src/peephole.rs) | Local constant folding over dynamic (`BinaryOp`, `Compare`, `UnaryOp`) and static (`StaticUnary`, `StaticBinary`, `StaticCompare`, `StaticCast`, `EtsIsNullValue`) compute ops (pooling `Op::LoadConst` in place) plus local `CondBranch` and `Switch` (`===`) folding |
| `Sccp` | [`src/sccp.rs`](src/sccp.rs) | Wegman–Zadeck Sparse Conditional Constant Propagation over kinded CFG + SSA worklists for both dynamic ECMAScript and fixed-width `Dialect::StaticArkTS` ops, with accurate entry-branch seeding and `CondBranch`/`Switch` dead-branch folding |
| `Adce` + `CfgSimplify` | [`src/dce.rs`](src/dce.rs) | Effects-derived reverse mark-sweep dead-code elimination + dead `frame_init_consts` & `DebugData` sweep, paired with single-target `Switch` collapse, `O(B + I)` union-find chain block merging, empty-jump threading, and unreachable-block removal |
| `CopyProp` | [`src/copyprop.rs`](src/copyprop.rs) | Iterative trivial-phi and `Op::Mov`-chain propagation across instruction operands (`Op::for_each_operand_mut`) with cycle, ownership, and type-width guards |
| `Inline` *(opt-in)* | [`src/inline.rs`](src/inline.rs) | Conservative intra-module call-site inliner (`inline::inline_module`), pre-validating sites before caller CFG mutation (`N82`), binding `[func][new.target][this]` via `erek_ir::FrameAbi` / `FrameSlots`, snapshotting pre-call catch-handler phis prior to return substitution, scanning nested `MethodRef` / closure lexical captures (`ConstMethodIndex`), materializing fresh caller constants, enforcing `ic8` (`254`) / `u16` (`0xFFFE`) IC budgets, and propagating caller `TryRegion` exception edges |

CFG successor queries (`normal_succs`, `block_succs`, `compute_rpo`, `ExceptionHandlerMap`, `augmented_succs`) come directly from [`erek_ir::cfg`](../erek-ir/src/cfg.rs).

> **Decompilation pipeline rule:** never run `inline::inline_module` ahead of `erek-decompile` — inlining erases source function boundaries.

## 3. Semantic & Exception-Safety Invariants

Complete pass-schedule, constant-folding, CFG-contraction, and inlining specifications live in `erek-opt`'s crate-level `rustdoc` ([`src/lib.rs`](src/lib.rs), published on `docs.rs/erek-opt`) and `erek-ir`'s crate-level `rustdoc` ([`../erek-ir/src/lib.rs`](../erek-ir/src/lib.rs), published on `docs.rs/erek-ir`); workspace rules live in [`../AGENTS.md`](../AGENTS.md):

- **Single shared ECMA-262 fold kernel & canonical `lhs OP rhs` order (`#107`)**: `Op::BinaryOp { op, lhs, rhs }` and `Op::Compare { op, lhs, rhs }` encode left-to-right `lhs OP rhs` across all frontends; [`src/const_eval.rs`](src/const_eval.rs) evaluates arithmetic, relational/equality, bitwise, and shift operators (`>>>` `Shr` vs `>>` `Ashr`) identically for both `Peephole` and `Sccp`, and evaluates `Op::Switch(Box<SwitchData>)` in declaration order via ECMA-262 `===`.
- **IEEE-754, `-0.0`, & deterministic `NaN` / `**` (`N37`, `N40`, `ADR-19`, `#60`)**: `Const::Number` stores raw `f64` bits with `NaN` results canonicalized to `0x7ff8_0000_0000_0000` across architectures (`0x7fc0_0000` for `f32`), `BinOp::Exp` implements full ECMA-262 `Number::exponentiate` over FDLIBM `libm::pow`, `Sccp` compares `Number` lattice values bitwise (`to_bits()`) so `phi(+0.0, -0.0)` becomes `Bottom`, and `StrictEq` uses IEEE `==` (`0 === -0` is `true`, `NaN !== NaN`).
- **Bitwise vs logical negation, `jeqz`/`jnez`, `ToBoolean`, & nullish rules (`N38`, `N39`, `N41`, `R3-X1`)**: `UnOp::BitNot` (`~ToInt32(x)`), `UnOp::LogicalNot` (`!ToBoolean(x)`), and raw VM `UnOp::{JumpEqz, JumpNez}` (`NaN -> false` / `true`, nullish & strings -> `false`) stay distinct; `ToBoolean` handles all scalar constants (`Bool`, `Int32`, `Int64`, `UInt64`, `Float32`, `Number`, `String`, `BigInt`, `Null`, `Undefined`) and allocation shapes; loose `Eq`/`NotEq` never `ToNumber`-coerces `null` or `undefined`, and `Ty::Static(_)` ops skip JS `f64` folding.
- **Modular 32-bit integer conversion (`N42`)**: dynamic bitwise and shift folds convert operands with ECMA-262 `ToInt32` / `ToUint32` (wrapping modulo $2^{32}$, mapping `NaN`/`±Infinity` to `+0`, and masking shift counts `& 0x1f` *after* wrapping), matching vendored `NumberHelper::DoubleToInt` rather than Rust's saturating `as` casts.
- **Fixed-width `Dialect::StaticArkTS` constant & branch folding (`#137`, [`src/const_eval.rs`](src/const_eval.rs))**: dynamic `Op::{BinaryOp, Compare, UnaryOp}` stay strictly gated by `!has_static_ty` (`R3-A11`), while orthogonal `Op::{StaticUnary, StaticBinary, StaticCompare, StaticCast, EtsIsNullValue}` evaluate with exact `static_core` semantics — two's-complement wrapping arithmetic, `& 0x1f` / `& 0x3f` shift masking, `MIN / -1` (`MIN`) and `MIN % -1` (`0`) wrapping, zero-divisor `Div`/`UDiv`/`Rem`/`URem` folding refusal (preserving `ArithmeticError` throws and pruning `EdgeKind::Exceptional` edges once divisors are proven non-zero), 3-way `Cmp`/`UCmp`/`FCmpl`/`FCmpg` (`Const::Int32`), canonical `f32`/`f64` `NaN` (`0x7fc0_0000` / `0x7ff8_0000_0000_0000`) with `-0.0` preservation, sticky-bit `RNE` int-to-float and saturating float-to-int conversions across all 35 `static_core` casts, `ets.nullvalue` vs `null` discrimination, and non-JS integer `CondBranch` truthiness.
- **Effects-derived ADCE & `DebugData` hygiene (`T3`, `N48`, `N50`, `R2-D2`)**: instruction essentiality is derived solely from `Op::is_terminator()`, [`Op::effects_in(&module)`](../erek-ir/src/effects.rs), and `Effects::is_removable_if_unused()`, keeping observable dead-result loads, global stores, and untyped coercing dynamic operations alive (including effectful `CondBranch` conditions after branch folding) while sweeping pure dead instructions, `frame_init_consts`, and stale `DebugData` instruction rows (`line_table`, `column_table`, `local_names`).
- **Exception-augmented CFG & handler soundness (`T5`, `N11`, `N23`, `N38`, `N47`, `#100`, `X5`)**: reachability and predecessor rebuilds traverse [`EdgeKind::Exceptional`](../erek-ir/src/function.rs) edges from throwing protected blocks via `erek_ir::ExceptionHandlerMap::throwing_handlers_of` (pruning non-throwing `Exceptional` edges and dead catch handlers while preserving lexical `TryRegion::protected` coverage for live blocks); `Sccp` forces `ValueDef::ExceptionParam` and handler-block phis to lattice `Bottom`.

## 4. Quick Start

```rust,no_run
let bytes = std::fs::read("input.abc")?;
let file = erek_abc::decode(&bytes)?;
let mut module = erek_abc_ir::lift::lift_file(&file)?;

let _changed = erek_opt::optimize_module(&mut module);
let report = erek_ir::verify_module(&module);
assert!(report.is_ok(), "verifier errors: {:?}", report.errors);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## 5. Verification

Run crate-scoped format, lint, documentation, and unit/integration checks inside the capped host slice:

```sh
./scripts/run-capped.sh cargo fmt -p erek-opt -- --check
./scripts/run-capped.sh cargo clippy -p erek-opt --all-targets -- -D warnings
./scripts/run-capped.sh env RUSTDOCFLAGS="-D warnings" cargo doc -p erek-opt --no-deps
./scripts/run-capped.sh cargo test -p erek-opt
```

For the full workspace gate (including host-native corpus checks when configured), run [`./scripts/test-local.sh`](../scripts/test-local.sh).
