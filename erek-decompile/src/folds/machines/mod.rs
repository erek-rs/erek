//! State-machine desugaring folds (`function*`, `async`, `async function*`, `yield*`).

pub(in crate::folds) mod async_fn;
pub(in crate::folds) mod async_gen;
pub(in crate::folds) mod generator;
pub(in crate::folds) mod hbc_legacy_gen;
pub(in crate::folds) mod hbc_v1_coro;
pub(in crate::folds) mod yield_star;
pub(in crate::folds) mod yield_star_async;

pub use async_fn::{async_driver_fold, async_machine_fold};
pub use async_gen::async_generator_machine_fold;
pub use generator::generator_machine_fold;
pub(crate) use generator::generator_remaining_sites_fold;
pub(crate) use hbc_legacy_gen::hbc_legacy_gen_fold_with_meta;
pub(crate) use hbc_v1_coro::desugar_hbc_v1_coroutines;
pub(crate) use yield_star::yield_star_fold_with_meta;
