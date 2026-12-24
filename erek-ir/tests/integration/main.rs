//! Consolidated integration and 256 KiB-stack scale test suite for `erek-ir`.

#![forbid(unsafe_code)]

mod common;

mod op_effects_and_layout;
mod regalloc_and_scale;
mod ssa_build_cfg;
mod ssa_build_ssa_and_post;
mod stack_and_scale_guards;
mod static_oop_and_ops;
mod static_types_casts_and_bridges;
mod verifier_and_module_invariants;
