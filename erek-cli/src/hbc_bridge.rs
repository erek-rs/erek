//! Thin CLI wrappers around [`erek::lift`] for Meta Hermes (`.hbc` `v84`–`v99`)
//! and `.abc` decoding, forensic stubbing, and SSA IR lifting (`ADR-27`, `#125`).

use std::sync::Arc;

pub use erek::lift::hex_lower_20;
pub use erek::model_rn::RN_SPLIT_POLICY;

use crate::input::InputModule;
use crate::{CliError, ExecContext, StderrObserver};

/// Decode `bytes` into an owned [`erek::hbc::HbcFile`] in `Strict` or `Forensic`
/// mode, dropping `bytes: Arc<[u8]>` immediately after decoding and logging
/// optional `decode` timing strictly to `stderr`.
pub fn decode_hbc_arc(
    bytes: Arc<[u8]>,
    name: &str,
    provenance: &str,
    ctx: ExecContext,
) -> Result<erek::hbc::HbcFile, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::lift::decode_hbc_arc(
        bytes,
        name,
        provenance,
        ctx.exec_options(),
        &mut obs,
    )?)
}

/// Decode `bytes`, lift to SSA IR with `lift_opts`, and immediately drop both
/// `bytes: Arc<[u8]>` and the intermediate [`erek::hbc::HbcFile`] before
/// returning [`erek::ir::Module`].
pub fn lift_hbc_arc(
    bytes: Arc<[u8]>,
    name: &str,
    provenance: &str,
    lift_opts: erek::hbc_ir::lift::LiftOptions,
    ctx: ExecContext,
) -> Result<erek::ir::Module, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::lift::lift_hbc_arc(
        bytes,
        name,
        provenance,
        lift_opts,
        ctx.exec_options(),
        &mut obs,
    )?)
}

/// Unified `.abc` / `.hbc` decode + SSA lift helper over raw module parts,
/// optionally running [`erek::model_rn::recover_metro_modules`] on `.hbc` inputs.
pub fn lift_module_parts(
    kind: erek::pkg::BytecodeKind,
    bytes: Arc<[u8]>,
    name: &str,
    provenance: &str,
    retain_tail_capacity: bool,
    recover_metro: bool,
    ctx: ExecContext,
) -> Result<erek::ir::Module, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::lift::lift_module_parts(
        kind,
        bytes,
        name,
        provenance,
        retain_tail_capacity,
        recover_metro,
        ctx.exec_options(),
        &mut obs,
    )?)
}

/// Unified owned [`InputModule`] -> [`erek::ir::Module`] lift helper.
pub fn lift_module_owned(
    module: InputModule,
    retain_tail_capacity: bool,
    recover_metro: bool,
    ctx: ExecContext,
) -> Result<erek::ir::Module, CliError> {
    let mut obs = StderrObserver {
        timings: ctx.timings,
    };
    Ok(erek::lift::lift_module_owned(
        module,
        retain_tail_capacity,
        recover_metro,
        ctx.exec_options(),
        &mut obs,
    )?)
}
