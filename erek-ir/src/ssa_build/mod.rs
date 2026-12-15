//! Shared frontend-neutral CFG partitioning, exceptional-edge pruning,
//! dead-island sweeping, and on-the-fly iterative Braun SSA construction
//! (`ADR-24`, `ADR-26` §2, `#110`).
//!
//! This module provides the pure-Rust (`#![forbid(unsafe_code)]`),
//! zero-recursion lifting kernel shared by `erek-abc-ir` and `erek-hbc-ir`:
//! - [`arenas`] — [`IrArenas`] trait, worker-local [`LocalArenas`] (replayable
//!   sequentially into a module via [`crate::remap::FragmentRemapper`] for
//!   bit-identical parallel lifting, `ADR-23`), leading-phi [`emit_inst`], and
//!   [`shrink_function_data`];
//! - [`mod@cfg`] — monomorphic [`CfgInsn`] / [`InsnControl`] basic-block leader
//!   partitioning ([`build_raw_cfg`]) splitting at jump/fallthrough leaders,
//!   multi-target switch arms, throwing-relevant `[try_start, try_end)`
//!   boundaries (`R2-C2`), catch-handler entries, and pre-write
//!   handler-liveness boundaries after throwing instructions inside protected
//!   `try` ranges (`R2-C1`, `R2-D1`);
//! - [`ssa`] — iterative heap-stack Braun–Buchwald–Hack–Leiß–Mallon–Zwinkau
//!   (*CC* 2013) on-the-fly [`SsaBuilder`] sealing cyclic blocks in
//!   deterministic block order (`N20`), with union-find trivial-phi cascade
//!   collapse, [`crate::ValueDef::ExceptionParam`] catch-entry seeding (`N13`),
//!   mixed `Normal`/`Exceptional` handler accumulator merging, and
//!   lexical-dominator zero-predecessor handler resolution;
//! - [`post`] — [`compute_lexical_augmented_idom`],
//!   [`prune_non_throwing_exceptional_edges`] (`#100`, retaining full lexical
//!   [`crate::TryRegion::protected`] coverage while keeping
//!   [`crate::EdgeKind::Exceptional`] edges strictly on throwing blocks), and
//!   [`sweep_dead_blocks`] (`N18`, `ADR-24` `X5`).

pub mod arenas;
pub mod cfg;
pub mod post;
pub mod ssa;

pub use arenas::{IrArenas, LocalArenas, emit_inst, shrink_function_data};
pub use cfg::{
    CfgError, CfgInsn, InsnControl, RawBlock, RawCatch, RawCfg, RawTryBlock, RegOrAcc, SlotOrAcc,
    build_raw_cfg,
};
pub use post::{
    compute_lexical_augmented_idom, prune_non_throwing_exceptional_edges, sweep_dead_blocks,
};
pub use ssa::SsaBuilder;
