//! Terminal-free `.abc` and `.hbc` (`v84`–`v99` -> `v99`) SSA IR rewrite pipeline
//! (`decode -> lift -> [opt] -> lower -> encode`, `ADR-27`, `#125`, `#148`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use erek_abc::File;
use erek_abc_ir::lower::LowerOptions;
use erek_ir::verify_module_with_exec;
use serde::Serialize;

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};
use crate::input::InputModule;
use crate::observer::{NoopObserver, PhaseTiming, PipelineObserver, PoolConfig, PoolExec};

pub use super::WrittenArtifact;

/// Options controlling [`rewrite`] and [`rewrite_owned`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RewriteOptions {
    /// Run `erek_opt::optimize_module` between lift and lower.
    pub optimize: bool,
    /// Re-decode, re-lift, and re-verify the emitted bytes before returning.
    pub check: bool,
}

/// Measured rewrite statistics for one rewritten module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RewriteStats {
    /// Methods/functions in the input file (bodiless external declarations included).
    pub methods: usize,
    /// Functions carrying a body that were lowered back to bytecode.
    pub lowered: usize,
    /// Total decoded instructions across all input method/function bodies.
    pub input_instructions: usize,
    /// Total decoded instructions across all output method/function bodies.
    pub output_instructions: usize,
    /// Whether `erek_opt::optimize_module` reported an IR modification.
    pub optimized_changed: bool,
}

/// One rewritten module carrying emitted `.abc` or `v99` `.hbc` bytes and stats.
#[derive(Clone, Debug)]
pub struct RewrittenModule {
    /// Module name.
    pub name: String,
    /// Bytecode container kind (`.abc` or `.hbc`).
    pub kind: erek_pkg::BytecodeKind,
    /// Emitted `.abc` or `v99` `.hbc` bytes.
    pub abc: Vec<u8>,
    /// Provenance chain.
    pub provenance: String,
    /// Measured pipeline statistics.
    pub stats: RewriteStats,
}

fn shape(file: &File) -> (usize, usize) {
    let mut methods = 0;
    let mut instructions = 0;
    for (_class, method) in file.all_methods() {
        methods += 1;
        if let Some(body) = &method.body {
            instructions += body.insn_count();
        }
    }
    (methods, instructions)
}

fn output_io_err(msg: String, err: std::io::Error) -> ErekError {
    ErekError::new(ErrorStage::Io, ErrorCode::OutputIo, msg).with_source(err)
}

/// Rewrite one [`InputModule`] through `decode -> lift -> [opt] -> lower -> encode`.
pub fn rewrite(module: &InputModule, opts: RewriteOptions) -> Result<RewrittenModule> {
    let name = module.name.clone();
    let kind = module.kind;
    let provenance = module.provenance.clone();
    let abc = Arc::clone(&module.abc);
    PoolConfig::run_with_jobs(None, move || {
        rewrite_core(name, kind, provenance, abc, opts, &mut NoopObserver)
    })
}

enum OrderedRewriteEvent {
    Warning(crate::observer::ForensicWarning),
    Timing(PhaseTiming),
}

struct OrderedRewriteObserver {
    wants_timings: bool,
    events: Vec<OrderedRewriteEvent>,
}

impl PipelineObserver for OrderedRewriteObserver {
    fn wants_timings(&self) -> bool {
        self.wants_timings
    }

    fn on_forensic_warning(&mut self, warning: crate::observer::ForensicWarning) {
        self.events.push(OrderedRewriteEvent::Warning(warning));
    }

    fn on_phase_timing(&mut self, timing: PhaseTiming) {
        if self.wants_timings {
            self.events.push(OrderedRewriteEvent::Timing(timing));
        }
    }
}

/// Owned twin of [`rewrite`] accepting `observer` for optional [`PhaseTiming`] telemetry.
pub fn rewrite_owned(
    module: InputModule,
    opts: RewriteOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<RewrittenModule> {
    let InputModule {
        name,
        kind,
        abc,
        provenance,
        ..
    } = module;
    if rayon::current_thread_index().is_some() {
        return rewrite_core(name, kind, provenance, abc, opts, observer);
    }
    let mut ordered = OrderedRewriteObserver {
        wants_timings: observer.wants_timings(),
        events: Vec::new(),
    };
    let (out, events) = PoolConfig::run_with_jobs(None, move || {
        let out = rewrite_core(name, kind, provenance, abc, opts, &mut ordered);
        Ok((out, ordered.events))
    })?;
    for ev in events {
        match ev {
            OrderedRewriteEvent::Warning(w) => observer.on_forensic_warning(w),
            OrderedRewriteEvent::Timing(t) => observer.on_phase_timing(t),
        }
    }
    out
}

fn rewrite_core(
    name: String,
    kind: erek_pkg::BytecodeKind,
    provenance: String,
    abc_in: Arc<[u8]>,
    opts: RewriteOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<RewrittenModule> {
    match kind {
        erek_pkg::BytecodeKind::HbcDelta => {
            return Err(ErekError::new(
                ErrorStage::Decode,
                ErrorCode::Decode,
                format!(
                    "rewrite {name} ({provenance}): decode failed: delta-form Hermes bytecode (~HBC_MAGIC) requires base bundle reconstruction"
                ),
            )
            .with_module(&name, &provenance));
        }
        erek_pkg::BytecodeKind::Hbc => {
            return rewrite_hbc(name, kind, provenance, abc_in, opts, observer);
        }
        erek_pkg::BytecodeKind::Abc => {}
    }
    let ctx = || format!("rewrite {name} ({provenance})");
    let timings = observer.wants_timings();

    let t_dec = timings.then(Instant::now);
    let file = erek_abc::decode_lazy(abc_in).map_err(|e| {
        ErekError::new(
            ErrorStage::Decode,
            ErrorCode::Decode,
            format!("{}: decode failed: {e}", ctx()),
        )
        .with_module(&name, &provenance)
        .with_source(e)
    })?;
    if let Some(start) = t_dec {
        observer.on_phase_timing(PhaseTiming {
            label: name.clone(),
            phase: "decode",
            elapsed: start.elapsed(),
        });
    }

    let t_lift = timings.then(Instant::now);
    let mut lifted = erek_abc_ir::lift_lossless(&file, &erek_abc_ir::LiftOptions::default())
        .map_err(|e| {
            ErekError::new(
                ErrorStage::Lift,
                ErrorCode::Lift,
                format!("{}: lift failed: {e}", ctx()),
            )
            .with_module(&name, &provenance)
            .with_source(e)
        })?;
    if let Some(start) = t_lift {
        observer.on_phase_timing(PhaseTiming {
            label: name.clone(),
            phase: "lift",
            elapsed: start.elapsed(),
        });
    }

    let t_ver = timings.then(Instant::now);
    let report = verify_module_with_exec(&lifted.module, &PoolExec::AMBIENT);
    if !report.is_ok() {
        return Err(ErekError::new(
            ErrorStage::Verify,
            ErrorCode::Verify,
            format!("{}: IR verify failed: {:?}", ctx(), report.errors),
        )
        .with_module(&name, &provenance));
    }
    if let Some(start) = t_ver {
        observer.on_phase_timing(PhaseTiming {
            label: name.clone(),
            phase: "verify",
            elapsed: start.elapsed(),
        });
    }

    let t_rw = timings.then(Instant::now);
    let optimized_changed = opts.optimize && erek_opt::optimize_module(&mut lifted.module);
    if optimized_changed {
        let opt_report = verify_module_with_exec(&lifted.module, &PoolExec::AMBIENT);
        if !opt_report.is_ok() {
            return Err(ErekError::new(
                ErrorStage::Optimize,
                ErrorCode::Verify,
                format!(
                    "{}: post-optimize IR verify failed: {:?}",
                    ctx(),
                    opt_report.errors
                ),
            )
            .with_module(&name, &provenance));
        }
    }

    let (methods, input_instructions) = shape(&file);
    let before_body_tags: Vec<&'static str> = if opts.check {
        file.all_methods()
            .map(|(_, m)| body_state(&m.body))
            .collect()
    } else {
        Vec::new()
    };
    let before_static_sigs: Vec<StaticMethodBodySig> =
        if opts.check && file.dialect() == Some(erek_abc::Dialect::Static) {
            collect_static_method_body_sigs(&file, false)
        } else {
            Vec::new()
        };
    let lowered = lifted
        .module
        .functions
        .iter()
        .filter(|f| !f.blocks.is_empty())
        .count();

    let rewritten_file =
        erek_abc_ir::rewrite_lossless_owned(&lifted, file, LowerOptions::default()).map_err(
            |e| {
                ErekError::new(
                    ErrorStage::Lower,
                    ErrorCode::Lower,
                    format!("{}: lower failed: {e}", ctx()),
                )
                .with_module(&name, &provenance)
                .with_source(e)
            },
        )?;
    drop(lifted);

    let unchecked_output_instructions = if opts.check {
        0
    } else {
        shape(&rewritten_file).1
    };

    let abc = erek_abc::encode(&rewritten_file).map_err(|e| {
        ErekError::new(
            ErrorStage::Encode,
            ErrorCode::Encode,
            format!("{}: encode failed: {e}", ctx()),
        )
        .with_module(&name, &provenance)
        .with_source(e)
    })?;
    drop(rewritten_file);

    let output_instructions = if opts.check {
        check_emitted_with_static_sigs(
            &ctx,
            &abc,
            methods,
            &before_body_tags,
            Some(&before_static_sigs),
        )?
    } else {
        unchecked_output_instructions
    };
    if let Some(start) = t_rw {
        observer.on_phase_timing(PhaseTiming {
            label: name.clone(),
            phase: "rewrite",
            elapsed: start.elapsed(),
        });
    }

    Ok(RewrittenModule {
        name,
        kind,
        abc,
        provenance,
        stats: RewriteStats {
            methods,
            lowered,
            input_instructions,
            output_instructions,
            optimized_changed,
        },
    })
}

fn rewrite_hbc(
    name: String,
    kind: erek_pkg::BytecodeKind,
    provenance: String,
    hbc_in: Arc<[u8]>,
    opts: RewriteOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<RewrittenModule> {
    let ctx = || format!("rewrite {name} ({provenance})");
    if erek_pkg::detect_bytecode_kind(&hbc_in) == Some(erek_pkg::BytecodeKind::HbcDelta) {
        return Err(ErekError::new(
            ErrorStage::Decode,
            ErrorCode::Decode,
            format!(
                "{}: decode failed: delta-form Hermes bytecode (~HBC_MAGIC) requires base bundle reconstruction",
                ctx()
            ),
        )
        .with_module(&name, &provenance));
    }
    let timings = observer.wants_timings();

    let t_dec = timings.then(Instant::now);
    let file = erek_hbc::HbcFile::decode(&hbc_in).map_err(|e| {
        ErekError::new(
            ErrorStage::Decode,
            ErrorCode::Decode,
            format!("{}: decode failed: {e}", ctx()),
        )
        .with_module(&name, &provenance)
        .with_source(e)
    })?;
    drop(hbc_in);
    let methods = file.functions.len();
    let input_instructions: usize = file.functions.iter().map(|f| f.instructions.len()).sum();
    let before_nonempty: Vec<bool> = if opts.check {
        file.functions
            .iter()
            .map(|f| !f.instructions.is_empty())
            .collect()
    } else {
        Vec::new()
    };
    if let Some(start) = t_dec {
        observer.on_phase_timing(PhaseTiming {
            label: name.clone(),
            phase: "decode",
            elapsed: start.elapsed(),
        });
    }

    let t_lift = timings.then(Instant::now);
    let mut ir = erek_hbc_ir::lift::lift_hbc(&file).map_err(|e| {
        ErekError::new(
            ErrorStage::Lift,
            ErrorCode::Lift,
            format!("{}: lift failed: {e}", ctx()),
        )
        .with_module(&name, &provenance)
        .with_source(e)
    })?;
    drop(file);
    if let Some(start) = t_lift {
        observer.on_phase_timing(PhaseTiming {
            label: name.clone(),
            phase: "lift",
            elapsed: start.elapsed(),
        });
    }

    let t_ver = timings.then(Instant::now);
    let report = verify_module_with_exec(&ir, &PoolExec::AMBIENT);
    if !report.is_ok() {
        return Err(ErekError::new(
            ErrorStage::Verify,
            ErrorCode::Verify,
            format!("{}: IR verify failed: {:?}", ctx(), report.errors),
        )
        .with_module(&name, &provenance));
    }
    if let Some(start) = t_ver {
        observer.on_phase_timing(PhaseTiming {
            label: name.clone(),
            phase: "verify",
            elapsed: start.elapsed(),
        });
    }

    let t_rw = timings.then(Instant::now);
    let optimized_changed = opts.optimize && erek_opt::optimize_module(&mut ir);
    if optimized_changed {
        let opt_report = verify_module_with_exec(&ir, &PoolExec::AMBIENT);
        if !opt_report.is_ok() {
            return Err(ErekError::new(
                ErrorStage::Optimize,
                ErrorCode::Verify,
                format!(
                    "{}: post-optimize IR verify failed: {:?}",
                    ctx(),
                    opt_report.errors
                ),
            )
            .with_module(&name, &provenance));
        }
    }

    let lowered = ir.functions.iter().filter(|f| !f.blocks.is_empty()).count();
    let (out_bytes, _lower_stats) = erek_hbc_ir::lower::lower_to_hbc_v99_with_options(
        &ir,
        &erek_hbc_ir::lower::LowerOptions::default(),
    )
    .map_err(|e| {
        ErekError::new(
            ErrorStage::Lower,
            ErrorCode::Lower,
            format!("{}: lower failed: {e}", ctx()),
        )
        .with_module(&name, &provenance)
        .with_source(e)
    })?;
    drop(ir);
    if let Some(start) = t_rw {
        observer.on_phase_timing(PhaseTiming {
            label: name.clone(),
            phase: "rewrite",
            elapsed: start.elapsed(),
        });
    }

    let t_chk = (timings && opts.check).then(Instant::now);
    let output_instructions =
        check_or_count_emitted_hbc(&ctx, &out_bytes, opts.check, methods, &before_nonempty)?;
    if let Some(start) = t_chk {
        observer.on_phase_timing(PhaseTiming {
            label: name.clone(),
            phase: "check",
            elapsed: start.elapsed(),
        });
    }

    Ok(RewrittenModule {
        name,
        kind,
        abc: out_bytes,
        provenance,
        stats: RewriteStats {
            methods,
            lowered,
            input_instructions,
            output_instructions,
            optimized_changed,
        },
    })
}

fn check_or_count_emitted_hbc(
    ctx: &dyn Fn() -> String,
    hbc: &[u8],
    check: bool,
    expected_methods: usize,
    before_nonempty: &[bool],
) -> Result<usize> {
    let redecoded = erek_hbc::HbcFile::decode(hbc).map_err(|e| {
        let msg = if check {
            format!("{}: --check: emitted bytes do not re-decode: {e}", ctx())
        } else {
            format!("{}: emitted .hbc failed to decode: {e}", ctx())
        };
        ErekError::new(ErrorStage::Verify, ErrorCode::Verify, msg).with_source(e)
    })?;
    let out_instructions: usize = redecoded
        .functions
        .iter()
        .map(|f| f.instructions.len())
        .sum();
    if check {
        if redecoded.header.version != erek_hbc::isa::HbcVersion::V99 {
            return Err(ErekError::new(
                ErrorStage::Verify,
                ErrorCode::Verify,
                format!(
                    "{}: --check: emitted .hbc version {:?} != HbcVersion::V99",
                    ctx(),
                    redecoded.header.version
                ),
            ));
        }
        let out_methods = redecoded.functions.len();
        if out_methods < expected_methods {
            return Err(ErekError::new(
                ErrorStage::Verify,
                ErrorCode::Verify,
                format!(
                    "{}: --check: function count shrank {expected_methods} -> {out_methods}",
                    ctx()
                ),
            ));
        }
        for (idx, &was_nonempty) in before_nonempty.iter().enumerate() {
            if was_nonempty
                && redecoded
                    .functions
                    .get(idx)
                    .is_none_or(|f| f.instructions.is_empty())
            {
                return Err(ErekError::new(
                    ErrorStage::Verify,
                    ErrorCode::Verify,
                    format!(
                        "{}: --check: function {idx} body vanished after rewrite",
                        ctx()
                    ),
                ));
            }
        }
        let relifted = erek_hbc_ir::lift::lift_hbc(&redecoded).map_err(|e| {
            ErekError::new(
                ErrorStage::Verify,
                ErrorCode::Verify,
                format!("{}: --check: emitted bytes failed to re-lift: {e}", ctx()),
            )
            .with_source(e)
        })?;
        drop(redecoded);
        let verify_report = verify_module_with_exec(&relifted, &PoolExec::AMBIENT);
        if !verify_report.is_ok() {
            return Err(ErekError::new(
                ErrorStage::Verify,
                ErrorCode::Verify,
                format!(
                    "{}: --check: re-lifted IR verify failed: {:?}",
                    ctx(),
                    verify_report.errors
                ),
            ));
        }
    }
    Ok(out_instructions)
}

type StaticMethodBodySig = (Box<[u8]>, Box<[u8]>, bool, usize, &'static str);

fn collect_static_method_body_sigs(
    file: &File,
    skip_synth_byname: bool,
) -> Vec<StaticMethodBodySig> {
    let mut sigs = Vec::new();
    for (&cls_sid, cls) in &file.classes {
        let cls_bytes = file
            .strings
            .to_mutf8_bytes(cls_sid)
            .unwrap_or_default()
            .into_owned();
        if skip_synth_byname && cls_bytes.as_slice() == b"L%%erek_byname;" {
            continue;
        }
        let cls_box = cls_bytes.into_boxed_slice();
        for m in &cls.methods {
            let m_box = file
                .strings
                .to_mutf8_bytes(m.name)
                .unwrap_or_default()
                .into_owned()
                .into_boxed_slice();
            let is_static = m.access_flags.contains(erek_abc::AccessFlags::STATIC);
            sigs.push((
                cls_box.clone(),
                m_box,
                is_static,
                m.arg_types.len(),
                body_state(&m.body),
            ));
        }
    }
    sigs.sort_unstable();
    sigs
}

#[cfg(test)]
fn check_emitted(
    ctx: &dyn Fn() -> String,
    abc: &[u8],
    expected_methods: usize,
    before_body_tags: &[&'static str],
) -> Result<usize> {
    check_emitted_with_static_sigs(ctx, abc, expected_methods, before_body_tags, None)
}

fn check_emitted_with_static_sigs(
    ctx: &dyn Fn() -> String,
    abc: &[u8],
    expected_methods: usize,
    before_body_tags: &[&'static str],
    before_static_sigs: Option<&[StaticMethodBodySig]>,
) -> Result<usize> {
    let redecoded = erek_abc::decode_lazy(Arc::from(abc)).map_err(|e| {
        ErekError::new(
            ErrorStage::Verify,
            ErrorCode::Verify,
            format!("{}: --check: emitted bytes do not re-decode: {e}", ctx()),
        )
        .with_source(e)
    })?;
    let (out_methods, out_instructions) = shape(&redecoded);
    if redecoded.dialect() == Some(erek_abc::Dialect::Static) {
        let has_synth_byname = redecoded.class_by_str("L%%erek_byname;").is_some();
        let count_ok = if has_synth_byname {
            out_methods >= expected_methods
        } else {
            out_methods == expected_methods
        };
        if !count_ok {
            return Err(ErekError::new(
                ErrorStage::Verify,
                ErrorCode::Verify,
                format!(
                    "{}: --check: method count changed {expected_methods} -> {out_methods}",
                    ctx()
                ),
            ));
        }
        if let Some(before_sigs) = before_static_sigs {
            let after_sigs = collect_static_method_body_sigs(&redecoded, has_synth_byname);
            if before_sigs != after_sigs.as_slice() {
                return Err(ErekError::new(
                    ErrorStage::Verify,
                    ErrorCode::Verify,
                    format!(
                        "{}: --check: per-method body presence changed on static container",
                        ctx(),
                    ),
                ));
            }
        }
    } else {
        if out_methods != expected_methods {
            return Err(ErekError::new(
                ErrorStage::Verify,
                ErrorCode::Verify,
                format!(
                    "{}: --check: method count changed {expected_methods} -> {out_methods}",
                    ctx()
                ),
            ));
        }
        for (&before_tag, (_, after)) in before_body_tags.iter().zip(redecoded.all_methods()) {
            let after_tag = body_state(&after.body);
            if before_tag != after_tag {
                return Err(ErekError::new(
                    ErrorStage::Verify,
                    ErrorCode::Verify,
                    format!(
                        "{}: --check: method body presence changed ({before_tag} -> {after_tag})",
                        ctx(),
                    ),
                ));
            }
        }
    }
    let relifted = erek_abc_ir::lift::lift_file(&redecoded).map_err(|e| {
        ErekError::new(
            ErrorStage::Verify,
            ErrorCode::Verify,
            format!("{}: --check: emitted bytes failed to re-lift: {e}", ctx()),
        )
        .with_source(e)
    })?;
    drop(redecoded);
    let verify_report = verify_module_with_exec(&relifted, &PoolExec::AMBIENT);
    if !verify_report.is_ok() {
        return Err(ErekError::new(
            ErrorStage::Verify,
            ErrorCode::Verify,
            format!(
                "{}: --check: re-lifted IR verify failed: {:?}",
                ctx(),
                verify_report.errors
            ),
        ));
    }
    Ok(out_instructions)
}

fn body_state(body: &Option<erek_abc::MethodBody>) -> &'static str {
    match body {
        Some(b) if b.insn_count() == 0 => "empty body",
        Some(_) => "body",
        None => "no body",
    }
}

fn output_ext(kind: erek_pkg::BytecodeKind) -> &'static str {
    if kind.is_hbc() { "hbc" } else { "abc" }
}

fn validate_rel_module_output_path(out_dir: &Path, name: &str, ext: &str) -> Result<PathBuf> {
    use std::path::Component;

    let rel = format!("{name}.{ext}");
    let rel_path = Path::new(&rel);
    if rel_path.as_os_str().is_empty() {
        return Err(ErekError::new(
            ErrorStage::Io,
            ErrorCode::OutputIo,
            "empty module output name",
        ));
    }
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ErekError::new(
                    ErrorStage::Io,
                    ErrorCode::OutputIo,
                    format!("unsafe module output name {name:?}"),
                ));
            }
        }
    }
    Ok(out_dir.join(rel_path))
}

fn preflight_check_rewrite_batch(modules: &[InputModule]) -> Result<()> {
    for m in modules {
        let _ = validate_rel_module_output_path(Path::new("."), &m.name, output_ext(m.kind))?;
        if m.kind == erek_pkg::BytecodeKind::HbcDelta
            || erek_pkg::detect_bytecode_kind(&m.abc) == Some(erek_pkg::BytecodeKind::HbcDelta)
        {
            return Err(ErekError::new(
                ErrorStage::Decode,
                ErrorCode::Decode,
                format!(
                    "rewrite {} ({}): decode failed: delta-form Hermes bytecode (~HBC_MAGIC) requires base bundle reconstruction",
                    m.name, m.provenance
                ),
            )
            .with_module(&m.name, &m.provenance));
        }
        if m.kind == erek_pkg::BytecodeKind::Abc
            && let Some(v) = erek_pkg::peek_abc_version(&m.abc)
        {
            let ver = erek_abc::Version::new(v[0], v[1], v[2], v[3]);
            if ver == erek_abc::Version::new(0, 0, 0, 5) {
                return Err(ErekError::new(
                    ErrorStage::Decode,
                    ErrorCode::Decode,
                    format!(
                        "rewrite {} ({}): decode failed: pre-0.0.0.6 static ArkTS 1.2 container ({ver}) is unsupported; minimum supported static .abc version is 0.0.0.6",
                        m.name, m.provenance
                    ),
                )
                .with_module(&m.name, &m.provenance));
            }
        }
    }
    Ok(())
}

/// Rewrite every module in `modules` and write `<name>.abc` or `<name>.hbc` into `out_dir`.
pub fn write_all(
    modules: &[InputModule],
    out_dir: &Path,
    opts: RewriteOptions,
) -> Result<Vec<WrittenArtifact>> {
    preflight_check_rewrite_batch(modules)?;
    std::fs::create_dir_all(out_dir).map_err(|e| {
        output_io_err(
            format!("cannot create output directory {}: {e}", out_dir.display()),
            e,
        )
    })?;
    let mut written = Vec::with_capacity(modules.len());
    for m in modules {
        let out = rewrite(m, opts)?;
        let ext = output_ext(out.kind);
        let path = validate_rel_module_output_path(out_dir, &m.name, ext)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                output_io_err(
                    format!("cannot create output directory {}: {e}", parent.display()),
                    e,
                )
            })?;
        }
        std::fs::write(&path, &out.abc)
            .map_err(|e| output_io_err(format!("cannot write {}: {e}", path.display()), e))?;
        let bytes = out.abc.len();
        written.push(WrittenArtifact {
            module: m.name.clone(),
            path,
            bytes,
        });
    }
    Ok(written)
}

/// Owned twin of [`write_all`] accepting `observer`.
pub fn write_all_owned(
    modules: Vec<InputModule>,
    out_dir: &Path,
    opts: RewriteOptions,
    observer: &mut dyn PipelineObserver,
) -> Result<Vec<WrittenArtifact>> {
    preflight_check_rewrite_batch(&modules)?;
    std::fs::create_dir_all(out_dir).map_err(|e| {
        output_io_err(
            format!("cannot create output directory {}: {e}", out_dir.display()),
            e,
        )
    })?;
    let mut written = Vec::with_capacity(modules.len());
    for m in modules {
        let out = rewrite_owned(m, opts, observer)?;
        let ext = output_ext(out.kind);
        let path = validate_rel_module_output_path(out_dir, &out.name, ext)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                output_io_err(
                    format!("cannot create output directory {}: {e}", parent.display()),
                    e,
                )
            })?;
        }
        std::fs::write(&path, &out.abc)
            .map_err(|e| output_io_err(format!("cannot write {}: {e}", path.display()), e))?;
        let bytes = out.abc.len();
        written.push(WrittenArtifact {
            module: out.name,
            path,
            bytes,
        });
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    fn body_with(bytecodes: Vec<erek_abc::isa::Bytecode>) -> erek_abc::MethodBody {
        erek_abc::MethodBody {
            num_vregs: 0,
            num_args: 0,
            code: bytecodes.into(),
            entities: Default::default(),
            try_blocks: Vec::new(),
            ic_size: None,
        }
    }

    #[test]
    fn body_state_tags_each_shape() {
        assert_eq!(body_state(&None), "no body");
        assert_eq!(body_state(&Some(body_with(Vec::new()))), "empty body");
        assert_eq!(
            body_state(&Some(body_with(vec![
                erek_abc::isa::Bytecode::Returnundefined
            ]))),
            "body"
        );
    }

    #[test]
    fn rewrite_opt_rebuilds_line_table_in_bounds_and_clears_stale_local_vars() {
        use erek_abc::isa::{Bytecode, Imm, Reg};
        use erek_abc::model::{LineEntry, LocalVarInfo, MethodDebugInfo};
        use erek_abc::{AccessFlags, Builder, SourceLang, Type};

        let mut b = Builder::new();
        b.set_api(12, "");
        let cls = b.add_global_class();
        b.class_set_source_lang(cls, SourceLang::EcmaScript);
        let proto = b.create_proto(Type::Void, &[]);
        let code = erek_abc::isa::encode(&[
            Bytecode::Ldai(Imm(1)),
            Bytecode::Sta(Reg(0)),
            Bytecode::Ldai(Imm(2)),
            Bytecode::Add2(Imm(0), Reg(0)),
            Bytecode::Return,
        ])
        .unwrap()
        .code;
        b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 4, 3);
        b.deduplicate();
        let seed_abc = b.finalize().expect("seed foldable abc must finalize");

        let mut file = erek_abc::decode(&seed_abc).expect("decode seed abc");
        let src = file.strings.get_or_intern("main.js");
        let var_name = file.strings.get_or_intern("tmp");
        let ty = file.strings.get_or_intern("any");
        for class in file.classes.values_mut() {
            for method in &mut class.methods {
                method.debug = Some(MethodDebugInfo {
                    source_file: Some(src),
                    source_code: None,
                    line_table: vec![
                        LineEntry { index: 0, line: 10 },
                        LineEntry { index: 4, line: 14 },
                    ],
                    column_table: Vec::new(),
                    local_vars: vec![LocalVarInfo {
                        name: var_name,
                        type_name: ty,
                        type_signature: ty,
                        reg_number: 0,
                        start: 1,
                        end: 4,
                    }],
                    params: Vec::new(),
                });
            }
        }
        let input_abc = erek_abc::encode(&file).expect("encode input abc with debug");
        let check_in = erek_abc::decode(&input_abc).expect("re-decode input abc");
        let (_, in_method) = check_in.all_methods().next().expect("one input method");
        let in_dbg = in_method.debug.as_ref().expect("input carries debug info");
        assert!(!in_dbg.line_table.is_empty());
        assert_eq!(in_dbg.local_vars.len(), 1);

        let module = InputModule {
            name: "dbg".to_string(),
            kind: erek_pkg::BytecodeKind::Abc,
            abc: Arc::from(input_abc),
            module_json: None,
            provenance: "dbg.abc".to_string(),
        };
        let out = rewrite(
            &module,
            RewriteOptions {
                optimize: true,
                check: true,
            },
        )
        .expect("rewrite --opt --check must succeed");
        assert!(out.stats.optimized_changed);

        let out_file = erek_abc::decode(&out.abc).expect("re-decode rewritten abc");
        let (_, out_method) = out_file.all_methods().next().expect("one output method");
        let body = out_method.body.as_ref().expect("output method has body");
        assert!(body.insn_count() > 0);
        let dbg = out_method
            .debug
            .as_ref()
            .expect("output method retains rebuilt debug info");
        assert!(!dbg.line_table.is_empty());
        for entry in &dbg.line_table {
            assert!((entry.index as usize) < body.insn_count());
        }
        assert!(dbg.local_vars.is_empty());
    }

    #[test]
    fn check_emitted_rejects_unliftable_or_corrupt_bytes_with_processing_error() {
        use erek_abc::isa::{Bytecode, Label};
        use erek_abc::{AccessFlags, Builder, Type};

        let ctx = || "rewrite probe (probe.abc)".to_string();
        let err = check_emitted(&ctx, b"not an abc", 1, &["body"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Processing);
        assert!(err.to_string().contains("--check:"), "{err}");

        let mut b = Builder::new();
        b.set_api(12, "");
        let cls = b.add_global_class();
        let proto = b.create_proto(Type::Void, &[]);
        let code = erek_abc::isa::encode(&[Bytecode::Jeqnull(Label(0)), Bytecode::Returnundefined])
            .unwrap()
            .code;
        b.class_add_method(cls, "f", proto, AccessFlags::STATIC, &code, 1, 0);
        b.deduplicate();
        let unliftable_abc = b.finalize().unwrap();

        let err = check_emitted(&ctx, &unliftable_abc, 1, &["body"]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Processing);
        let msg = err.to_string();
        assert!(msg.contains("--check:") && msg.contains("re-lift") && msg.contains("jeqnull"));

        let err_count = check_emitted(&ctx, &unliftable_abc, 2, &["body", "body"]).unwrap_err();
        assert_eq!(err_count.kind(), ErrorKind::Processing);

        let err_body = check_emitted(&ctx, &unliftable_abc, 1, &["no body"]).unwrap_err();
        assert_eq!(err_body.kind(), ErrorKind::Processing);
    }

    #[test]
    fn check_emitted_and_hbc_check_enforce_exact_body_parity() {
        use erek_abc::isa::Bytecode;
        use erek_abc::{AccessFlags, Builder, Type};
        use erek_hbc::{FunctionSpec, HbcBuilder, HbcOp, HbcVersion, Reg};

        let mut b = Builder::new();
        b.set_api(12, "");
        let cls = b.add_global_class();
        let proto = b.create_proto(Type::Void, &[]);
        let code = erek_abc::isa::encode(&[Bytecode::Returnundefined])
            .unwrap()
            .code;
        b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 1, 3);
        b.deduplicate();
        let body_abc = b.finalize().unwrap();

        let ctx = || "rewrite parity (parity.abc)".to_string();
        assert_eq!(check_emitted(&ctx, &body_abc, 1, &["body"]).unwrap(), 1);
        let err_empty = check_emitted(&ctx, &body_abc, 1, &["empty body"]).unwrap_err();
        assert!(err_empty.to_string().contains("empty body -> body"));

        let mut b2 = Builder::new();
        b2.set_api(12, "");
        let cls2 = b2.add_global_class();
        let proto2 = b2.create_proto(Type::Void, &[]);
        b2.class_add_method(cls2, "bodyless", proto2, AccessFlags::STATIC, &[], 0, 0);
        b2.deduplicate();
        let no_body_abc = b2.finalize().unwrap();
        let err_empty_to_none = check_emitted(&ctx, &no_body_abc, 1, &["empty body"]).unwrap_err();
        assert!(
            err_empty_to_none
                .to_string()
                .contains("empty body -> no body")
        );
        let err_relift = check_emitted(&ctx, &no_body_abc, 1, &["no body"]).unwrap_err();
        assert!(err_relift.to_string().contains("failed to re-lift"));

        let mut b99 = HbcBuilder::new(HbcVersion::V99);
        let g99 = b99.add_string("global");
        let empty99 = b99.add_string("empty");
        b99.add_function(FunctionSpec::new(
            g99,
            1,
            2,
            vec![
                HbcOp::LoadConstUndefined { dst: Reg(0) },
                HbcOp::Ret { value: Reg(0) },
            ],
        ));
        b99.add_function(FunctionSpec::new(empty99, 1, 1, Vec::new()));
        let hbc_v99 = b99.build().unwrap();

        let mut b96 = HbcBuilder::new(HbcVersion::V96);
        let g96 = b96.add_string("global");
        b96.add_function(FunctionSpec::new(
            g96,
            1,
            2,
            vec![
                HbcOp::LoadConstUndefined { dst: Reg(0) },
                HbcOp::Ret { value: Reg(0) },
            ],
        ));
        let hbc_v96 = b96.build().unwrap();

        let hctx = || "rewrite hbc_parity (parity.hbc)".to_string();
        let err_ver = check_or_count_emitted_hbc(&hctx, &hbc_v96, true, 1, &[true]).unwrap_err();
        assert_eq!(err_ver.kind(), ErrorKind::Processing);
        assert!(err_ver.to_string().contains("HbcVersion::V99"));

        let err_count =
            check_or_count_emitted_hbc(&hctx, &hbc_v99, true, 3, &[true, false, true]).unwrap_err();
        assert_eq!(err_count.kind(), ErrorKind::Processing);
        assert!(err_count.to_string().contains("function count shrank"));

        let err_vanished =
            check_or_count_emitted_hbc(&hctx, &hbc_v99, true, 2, &[true, true]).unwrap_err();
        assert_eq!(err_vanished.kind(), ErrorKind::Processing);
        assert!(err_vanished.to_string().contains("body vanished"));
    }

    #[test]
    fn write_all_rewrites_hybrid_dynamic_and_static_batch_with_opt_and_check() {
        use crate::observer::NoopObserver;
        use erek_abc::isa::{Bytecode, Imm, Reg, StaticBytecode};
        use erek_abc::static_builder::StaticType;
        use erek_abc::{AccessFlags, Builder, StaticAbcBuilder, Type};

        let mut dyn_b = Builder::new();
        dyn_b.set_api(12, "");
        let dyn_cls = dyn_b.add_global_class();
        let dyn_proto = dyn_b.create_proto(Type::Void, &[]);
        let dyn_code = erek_abc::isa::encode(&[Bytecode::Returnundefined])
            .unwrap()
            .code;
        dyn_b.class_add_method(
            dyn_cls,
            "func_main_0",
            dyn_proto,
            AccessFlags::STATIC,
            &dyn_code,
            1,
            3,
        );
        dyn_b.deduplicate();
        let dyn_abc = dyn_b.finalize().unwrap();

        let mut st_b = StaticAbcBuilder::new();
        let st_cls = st_b.add_class("Lpkg/ETSGLOBAL;", AccessFlags::PUBLIC);
        let st_proto = st_b.add_proto(StaticType::I32, &[]);
        let st_m = st_b.add_method(
            st_cls,
            "compute",
            st_proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        st_b.method_set_body(
            st_m,
            1,
            0,
            &[
                StaticBytecode::Movi(Reg(0), Imm(19)),
                StaticBytecode::Ldai(Imm(23)),
                StaticBytecode::Add2(Reg(0)),
                StaticBytecode::Return,
            ],
        )
        .unwrap();
        let st_abc = st_b.finalize().unwrap();

        let modules = vec![
            InputModule {
                name: "ets/modules".to_string(),
                kind: erek_pkg::BytecodeKind::Abc,
                abc: Arc::from(dyn_abc),
                module_json: None,
                provenance: "hybrid.hap:ets/modules.abc".to_string(),
            },
            InputModule {
                name: "ets/modules_static".to_string(),
                kind: erek_pkg::BytecodeKind::Abc,
                abc: Arc::from(st_abc),
                module_json: None,
                provenance: "hybrid.hap:ets/modules_static.abc".to_string(),
            },
        ];

        let opts = RewriteOptions {
            optimize: true,
            check: true,
        };
        let out_dir = std::env::temp_dir().join(format!(
            "erek_rewrite_hybrid_phase_b_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&out_dir);

        let written = write_all(&modules, &out_dir, opts).expect("hybrid write_all must succeed");
        assert_eq!(written.len(), 2);
        assert!(written.iter().all(|w| w.bytes > 0));
        assert!(out_dir.join("ets/modules.abc").is_file());
        let rewritten_static = std::fs::read(out_dir.join("ets/modules_static.abc")).unwrap();
        let dec_static = erek_abc::decode(&rewritten_static).unwrap();
        assert_eq!(dec_static.dialect(), Some(erek_abc::Dialect::Static));
        let (_, m_after) = dec_static.all_methods().next().unwrap();
        let insns_after = m_after.body.as_ref().unwrap().static_bytecodes();
        assert!(
            insns_after.iter().any(|bc| matches!(
                bc,
                StaticBytecode::Ldai(Imm(42)) | StaticBytecode::Movi(_, Imm(42))
            )),
            "expected folded constant 42 in optimized static method, got {insns_after:?}"
        );
        let _ = std::fs::remove_dir_all(&out_dir);

        let written_owned = write_all_owned(modules, &out_dir, opts, &mut NoopObserver)
            .expect("hybrid write_all_owned must succeed");
        assert_eq!(written_owned.len(), 2);
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn write_all_rejects_pre_0_0_0_6_static_batch_atomically_before_creating_out_dir() {
        use crate::observer::NoopObserver;
        use erek_abc::isa::{Bytecode, StaticBytecode};
        use erek_abc::static_builder::StaticType;
        use erek_abc::{AccessFlags, Builder, StaticAbcBuilder, Type};

        let mut dyn_b = Builder::new();
        dyn_b.set_api(12, "");
        let dyn_cls = dyn_b.add_global_class();
        let dyn_proto = dyn_b.create_proto(Type::Void, &[]);
        let dyn_code = erek_abc::isa::encode(&[Bytecode::Returnundefined])
            .unwrap()
            .code;
        dyn_b.class_add_method(
            dyn_cls,
            "func_main_0",
            dyn_proto,
            AccessFlags::STATIC,
            &dyn_code,
            1,
            3,
        );
        dyn_b.deduplicate();
        let dyn_abc = dyn_b.finalize().unwrap();

        let mut st_b = StaticAbcBuilder::new();
        let st_cls = st_b.add_class("Lpkg/ETSGLOBAL;", AccessFlags::PUBLIC);
        let st_proto = st_b.add_proto(StaticType::Void, &[]);
        let st_m = st_b.add_method(
            st_cls,
            "main",
            st_proto,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        st_b.method_set_body(st_m, 0, 0, &[StaticBytecode::ReturnVoid])
            .unwrap();
        let mut st_0_0_0_5 = st_b.finalize().unwrap();
        st_0_0_0_5[12..16].copy_from_slice(&[0, 0, 0, 5]);

        let modules = vec![
            InputModule {
                name: "ets/modules".to_string(),
                kind: erek_pkg::BytecodeKind::Abc,
                abc: Arc::from(dyn_abc),
                module_json: None,
                provenance: "hybrid.hap:ets/modules.abc".to_string(),
            },
            InputModule {
                name: "ets/modules_static".to_string(),
                kind: erek_pkg::BytecodeKind::Abc,
                abc: Arc::from(st_0_0_0_5),
                module_json: None,
                provenance: "hybrid.hap:ets/modules_static.abc".to_string(),
            },
        ];

        let out_dir = std::env::temp_dir().join(format!(
            "erek_rewrite_0_0_0_5_preflight_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&out_dir);

        let err = write_all(&modules, &out_dir, RewriteOptions::default())
            .expect_err("write_all must preflight-reject 0.0.0.5 static module");
        assert!(err.to_string().contains("0.0.0.5") && err.to_string().contains("0.0.0.6"));
        assert!(!out_dir.exists());

        let err_owned = write_all_owned(
            modules,
            &out_dir,
            RewriteOptions::default(),
            &mut NoopObserver,
        )
        .expect_err("write_all_owned must preflight-reject 0.0.0.5 static module");
        assert!(
            err_owned.to_string().contains("0.0.0.5") && err_owned.to_string().contains("0.0.0.6")
        );
        assert!(!out_dir.exists());
    }

    #[test]
    fn rewrite_abc_and_hbc_emit_distinct_lift_and_verify_phase_timings() {
        use crate::observer::{PhaseTiming, PipelineObserver};
        use erek_abc::isa::Bytecode;
        use erek_abc::{AccessFlags, Builder, Type};
        use erek_hbc::{FunctionSpec, HbcBuilder, HbcOp, HbcVersion, Reg};

        #[derive(Default)]
        struct TimingCollector(Vec<&'static str>);

        impl PipelineObserver for TimingCollector {
            fn wants_timings(&self) -> bool {
                true
            }
            fn on_phase_timing(&mut self, timing: PhaseTiming) {
                self.0.push(timing.phase);
            }
        }

        let mut b = Builder::new();
        b.set_api(12, "");
        let cls = b.add_global_class();
        let proto = b.create_proto(Type::Void, &[]);
        let code = erek_abc::isa::encode(&[Bytecode::Returnundefined])
            .unwrap()
            .code;
        b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 1, 3);
        b.deduplicate();
        let abc_mod = InputModule {
            name: "m".to_string(),
            kind: erek_pkg::BytecodeKind::Abc,
            abc: Arc::from(b.finalize().unwrap()),
            module_json: None,
            provenance: "m.abc".to_string(),
        };
        let mut abc_obs = TimingCollector::default();
        rewrite_owned(
            abc_mod,
            RewriteOptions {
                optimize: false,
                check: true,
            },
            &mut abc_obs,
        )
        .expect("rewrite abc");
        assert_eq!(abc_obs.0, vec!["decode", "lift", "verify", "rewrite"]);

        let mut hb = HbcBuilder::new(HbcVersion::V99);
        let g_str = hb.add_string("global");
        hb.add_function(FunctionSpec::new(
            g_str,
            1,
            2,
            vec![
                HbcOp::LoadConstUndefined { dst: Reg(0) },
                HbcOp::Ret { value: Reg(0) },
            ],
        ));
        let hbc_mod = InputModule {
            name: "h".to_string(),
            kind: erek_pkg::BytecodeKind::Hbc,
            abc: Arc::from(hb.build().unwrap()),
            module_json: None,
            provenance: "h.hbc".to_string(),
        };
        let mut hbc_obs = TimingCollector::default();
        rewrite_owned(
            hbc_mod,
            RewriteOptions {
                optimize: false,
                check: true,
            },
            &mut hbc_obs,
        )
        .expect("rewrite hbc");
        assert_eq!(
            hbc_obs.0,
            vec!["decode", "lift", "verify", "rewrite", "check"]
        );
    }
}
