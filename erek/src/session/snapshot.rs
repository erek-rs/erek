//! Immutable [`Snapshot`], per-module [`SnapshotModule`] indexes, and
//! zero-relift epoch-stamped [`DisplayOverlaySet`] views (`#148`).

use std::sync::Arc;

use erek_analysis::bridge::{AnalysisPlatform, PrepareCtx};
use erek_analysis::callgraph::CallGraph;
use erek_analysis::module_link::SpecifierPolicyChain;
use erek_decompile::{EmitOptions, PreparedDecompile};
use erek_ir::consts::ConstMethodIndex;
use erek_ir::{BytecodeProvenance, FuncId, InstId, Module, SymbolOverlay};

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};
use crate::input::InputModule;
use crate::lift::{CapacityPolicy, LiftRequest, LiftedModuleOutput, RecoveryPolicy, lift_module};
use crate::observer::{CollectedDiagnostics, ForensicWarning};

use super::budget::{AdmissionController, MemoryReservation};
use super::handles::{ModuleIndex, SnapshotId};

/// Sentinel `u32` function index stored in [`SnapshotModule::inst_to_func`] for
/// detached/unowned instruction slots.
pub(crate) const UNOWNED_FUNC_INDEX: u32 = u32::MAX;

/// Default format-aware [`EmitOptions`] used when constructing a module's base
/// [`PreparedDecompile`] split plan.
pub(crate) fn base_emit_options_for_kind(
    kind: erek_pkg::BytecodeKind,
    forensic: bool,
) -> EmitOptions {
    let split_policy = if kind.is_hbc() {
        Some(erek_model_rn::RN_SPLIT_POLICY)
    } else {
        Some(erek_model_ohos::decompile::OHOS_SPLIT_POLICY)
    };
    EmitOptions {
        split_policy,
        ..EmitOptions::default()
    }
    .with_forensic(forensic)
}

/// Immutable per-module IR, provenance, decompile index, and `O(deg)` cross-reference
/// CSR tables owned via `Arc<SnapshotModule>`.
///
/// Holds its own [`MemoryReservation`] so derived snapshots sharing unchanged
/// modules (`Arc::clone`) neither double-count memory while both snapshots are
/// open nor release shared bytes prematurely when the parent snapshot closes.
#[derive(Debug)]
pub(crate) struct SnapshotModule {
    pub(crate) name: String,
    pub(crate) kind: erek_pkg::BytecodeKind,
    pub(crate) provenance: String,
    pub(crate) input_bytes: u64,
    pub(crate) module_json: Option<Arc<[u8]>>,
    pub(crate) forensic: bool,
    pub(crate) ir: Arc<Module>,
    pub(crate) bytecode_spans: Option<Arc<BytecodeProvenance>>,
    pub(crate) base_prepared: Arc<PreparedDecompile>,
    pub(crate) callgraph: CallGraph,
    /// Maps `InstId::index()` -> owning `FuncId::raw()` (`UNOWNED_FUNC_INDEX` if detached).
    pub(crate) inst_to_func: Box<[u32]>,
    /// CSR offsets (`functions.len() + 1`) into `reverse_call_sites` (`callee -> call InstId`).
    pub(crate) reverse_call_offs: Box<[u32]>,
    pub(crate) reverse_call_sites: Box<[u32]>,
    /// CSR offsets (`functions.len() + 1`) into `const_ref_sites` (`target FuncId -> referencing InstId`).
    pub(crate) const_ref_offs: Box<[u32]>,
    pub(crate) const_ref_sites: Box<[u32]>,
    pub(crate) multi_static_globals: bool,
    pub(crate) entry_fid: Option<FuncId>,
    pub(crate) total_blocks: usize,
    pub(crate) total_instructions: usize,
    pub(crate) forensic_warnings: Vec<ForensicWarning>,
    pub(crate) approx_bytes: u64,
    pub(crate) _reservation: MemoryReservation,
    pub(crate) _shared_spans_res: Option<Arc<MemoryReservation>>,
    pub(crate) _shared_json_res: Option<Arc<MemoryReservation>>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SnapshotModule>();
    assert_send_sync::<DisplayOverlaySet>();
    assert_send_sync::<Snapshot>();
};

impl SnapshotModule {
    /// Lift `input` (eagerly dropping raw `.abc`/`.hbc` bytes and decoded
    /// container structures), build per-module indexes, and charge the module's
    /// exact heap footprint to `admission` (sharing `pre_shared_json_res` across
    /// sibling modules that reference the same `Arc<[u8]>` `module_json`).
    pub(crate) fn lift_and_index(
        input: InputModule,
        recovery: RecoveryPolicy,
        capture_bytecode_spans: bool,
        pre_shared_json_res: Option<Arc<MemoryReservation>>,
        admission: &AdmissionController,
    ) -> Result<Arc<Self>> {
        let input_bytes = input.abc.len() as u64;
        let mod_label = input.name.clone();
        let pre_reserve = input_bytes.saturating_mul(2).max(256);
        let reservation = admission.try_reserve(
            pre_reserve,
            ErrorStage::Session,
            &format!("open:{mod_label}"),
        )?;

        let mut diag = CollectedDiagnostics::new();
        let lifted = lift_module(
            input,
            LiftRequest {
                capacity: CapacityPolicy::Compact,
                recovery,
                recover_metro: true,
                capture_bytecode_spans,
                parallel: true,
            },
            &mut diag,
        )?;
        Self::from_lifted_parts(
            lifted,
            input_bytes,
            recovery.is_forensic(),
            diag.warnings,
            reservation,
            pre_shared_json_res,
            admission,
        )
    }

    /// Build a derived semantically restored [`SnapshotModule`] by cloning
    /// `base.ir` and running [`erek_model_ohos::NameCache::apply_to_module`],
    /// sharing `bytecode_spans` and `module_json` zero-copy without
    /// double-charging their [`MemoryReservation`]s.
    pub(crate) fn derive_semantically_restored(
        base: &Self,
        name_cache: &erek_model_ohos::NameCache,
        admission: &AdmissionController,
    ) -> Result<Arc<Self>> {
        let reservation = admission.try_reserve(
            base._reservation.bytes().max(256),
            ErrorStage::Session,
            &format!("derive_restored:{}", base.name),
        )?;
        let mut ir = (*base.ir).clone();
        if !name_cache.is_empty() {
            name_cache.apply_to_module(&mut ir);
        }
        crate::lift::shrink_module_to_fit(&mut ir);
        Self::index_ir_module(
            base.name.clone(),
            base.kind,
            base.provenance.clone(),
            base.input_bytes,
            base.module_json.clone(),
            base.forensic,
            ir,
            base.bytecode_spans.clone(),
            base.forensic_warnings.clone(),
            reservation,
            base._shared_spans_res.clone(),
            base._shared_json_res.clone(),
        )
    }

    fn from_lifted_parts(
        lifted: LiftedModuleOutput,
        input_bytes: u64,
        forensic: bool,
        forensic_warnings: Vec<ForensicWarning>,
        reservation: MemoryReservation,
        pre_shared_json_res: Option<Arc<MemoryReservation>>,
        admission: &AdmissionController,
    ) -> Result<Arc<Self>> {
        let LiftedModuleOutput {
            name,
            kind,
            provenance,
            module_json,
            module,
            bytecode_spans,
        } = lifted;
        let bytecode_spans: Option<Arc<BytecodeProvenance>> = bytecode_spans.map(Arc::new);
        let shared_spans_res = match &bytecode_spans {
            Some(sp) => {
                let b = sp.approx_heap_bytes();
                if b > 0 {
                    Some(Arc::new(admission.try_reserve(
                        b,
                        ErrorStage::Session,
                        &format!("spans:{name}"),
                    )?))
                } else {
                    None
                }
            }
            None => None,
        };
        let shared_json_res = match pre_shared_json_res {
            Some(existing) => Some(existing),
            None => match &module_json {
                Some(mj) if !mj.is_empty() => Some(Arc::new(admission.try_reserve(
                    mj.len() as u64,
                    ErrorStage::Session,
                    &format!("manifest:{name}"),
                )?)),
                _ => None,
            },
        };
        Self::index_ir_module(
            name,
            kind,
            provenance,
            input_bytes,
            module_json,
            forensic,
            module,
            bytecode_spans,
            forensic_warnings,
            reservation,
            shared_spans_res,
            shared_json_res,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "internal constructor assembles pre-validated module metadata, IR, and reservations"
    )]
    fn index_ir_module(
        name: String,
        kind: erek_pkg::BytecodeKind,
        provenance: String,
        input_bytes: u64,
        module_json: Option<Arc<[u8]>>,
        forensic: bool,
        ir: Module,
        bytecode_spans: Option<Arc<BytecodeProvenance>>,
        forensic_warnings: Vec<ForensicWarning>,
        mut reservation: MemoryReservation,
        shared_spans_res: Option<Arc<MemoryReservation>>,
        shared_json_res: Option<Arc<MemoryReservation>>,
    ) -> Result<Arc<Self>> {
        let ir = Arc::new(ir);
        let emit_opts = base_emit_options_for_kind(kind, forensic);
        let raw_prepared = PreparedDecompile::from_arc(Arc::clone(&ir), &emit_opts);
        let base_prepared = Arc::new(if kind.is_hbc() {
            raw_prepared
        } else {
            raw_prepared.with_extension_scan(
                &ir,
                erek_model_ohos::decompile::arkui_extension(),
                None,
            )
        });

        let callgraph = if kind.is_hbc() {
            let model = erek_model_rn::RnAnalysisModel::new();
            let mut ctx = PrepareCtx::new(SpecifierPolicyChain::single(
                erek_model_rn::RN_SPECIFIER_POLICY,
            ));
            let reactive = model.build_reactive_model_with_ctx(&ir, &mut ctx);
            let links = ctx.ensure_links(&ir);
            CallGraph::build_with_reactive(&ir, links, &reactive)
        } else {
            let model = erek_model_ohos::OhosAnalysisModel::new();
            let mut ctx = PrepareCtx::new(SpecifierPolicyChain::single(
                erek_model_ohos::OHOS_SPECIFIER_POLICY,
            ));
            let reactive = model.build_reactive_model_with_ctx(&ir, &mut ctx);
            let links = ctx.ensure_links(&ir);
            CallGraph::build_with_reactive(&ir, links, &reactive)
        };

        let const_methods = ConstMethodIndex::build(&ir.consts);
        let inst_to_func = build_inst_to_func(&ir);
        let (reverse_call_offs, reverse_call_sites) =
            build_reverse_call_csr(ir.functions.len(), &callgraph);
        let (const_ref_offs, const_ref_sites) =
            build_const_method_ref_csr(&ir, &inst_to_func, &const_methods);
        drop(const_methods);

        let multi_static_globals = crate::pipeline::analyze::has_multiple_static_globals(&ir);
        let entry_fid = crate::pipeline::analyze::discover_entry_func(&ir);
        let total_blocks: usize = ir.functions.iter().map(|f| f.blocks.len()).sum();
        let total_instructions: usize = ir
            .functions
            .iter()
            .flat_map(|f| f.blocks.iter())
            .filter_map(|&bid| ir.block(bid))
            .map(|bb| bb.insts.len())
            .sum();

        let csr_bytes = ((inst_to_func
            .len()
            .saturating_add(reverse_call_offs.len())
            .saturating_add(reverse_call_sites.len())
            .saturating_add(const_ref_offs.len())
            .saturating_add(const_ref_sites.len())) as u64)
            .saturating_mul(std::mem::size_of::<u32>() as u64);
        let spans_bytes = bytecode_spans
            .as_ref()
            .map_or(0u64, |sp| sp.approx_heap_bytes());
        let json_bytes = module_json.as_ref().map_or(0u64, |b| b.len() as u64);
        let warning_bytes = (forensic_warnings.capacity() as u64)
            .saturating_mul(std::mem::size_of::<ForensicWarning>() as u64);

        let unshared_bytes = ir
            .approx_heap_bytes()
            .saturating_add(base_prepared.approx_heap_bytes())
            .saturating_add(callgraph.approx_heap_bytes())
            .saturating_add(csr_bytes)
            .saturating_add(warning_bytes)
            .max(256);
        let approx_bytes = unshared_bytes
            .saturating_add(spans_bytes)
            .saturating_add(json_bytes);

        reservation.try_resize(
            unshared_bytes,
            ErrorStage::Session,
            &format!("module:{name}"),
        )?;

        Ok(Arc::new(Self {
            name,
            kind,
            provenance,
            input_bytes,
            module_json,
            forensic,
            ir,
            bytecode_spans,
            base_prepared,
            callgraph,
            inst_to_func,
            reverse_call_offs,
            reverse_call_sites,
            const_ref_offs,
            const_ref_sites,
            multi_static_globals,
            entry_fid,
            total_blocks,
            total_instructions,
            forensic_warnings,
            approx_bytes,
            _reservation: reservation,
            _shared_spans_res: shared_spans_res,
            _shared_json_res: shared_json_res,
        }))
    }

    #[inline]
    pub(crate) fn owning_func(&self, inst: InstId) -> Option<FuncId> {
        let raw = *self.inst_to_func.get(inst.index())?;
        (raw != UNOWNED_FUNC_INDEX).then(|| FuncId::new(raw))
    }

    #[inline]
    pub(crate) fn reverse_call_insts(&self, callee: FuncId) -> &[u32] {
        csr_row(
            &self.reverse_call_offs,
            &self.reverse_call_sites,
            callee.index(),
        )
    }

    #[inline]
    pub(crate) fn const_ref_insts(&self, target: FuncId) -> &[u32] {
        csr_row(&self.const_ref_offs, &self.const_ref_sites, target.index())
    }
}

fn csr_row<'a>(offs: &[u32], vals: &'a [u32], row: usize) -> &'a [u32] {
    let Some(&start) = offs.get(row) else {
        return &[];
    };
    let Some(&end) = offs.get(row + 1) else {
        return &[];
    };
    let s = start as usize;
    let e = end as usize;
    if s <= e && e <= vals.len() {
        &vals[s..e]
    } else {
        &[]
    }
}

fn build_inst_to_func(ir: &Module) -> Box<[u32]> {
    let mut table = vec![UNOWNED_FUNC_INDEX; ir.insts.len()];
    for (fi, fd) in ir.functions.iter().enumerate() {
        let f_raw = fi as u32;
        for &bid in &fd.blocks {
            if let Some(bb) = ir.block(bid) {
                for &iid in &bb.insts {
                    if let Some(slot) = table.get_mut(iid.index()) {
                        *slot = f_raw;
                    }
                }
            }
        }
    }
    table.into_boxed_slice()
}

fn build_reverse_call_csr(func_count: usize, cg: &CallGraph) -> (Box<[u32]>, Box<[u32]>) {
    let mut counts = vec![0u32; func_count];
    for (_iid, edge) in cg.sites() {
        if let erek_analysis::callgraph::CallTargets::Resolved(targets) = &edge.targets {
            for &callee in targets {
                if let Some(c) = counts.get_mut(callee.index()) {
                    *c = c.saturating_add(1);
                }
            }
        }
    }
    let mut offs = Vec::with_capacity(func_count + 1);
    let mut acc = 0u32;
    offs.push(0);
    for &c in &counts {
        acc = acc.saturating_add(c);
        offs.push(acc);
    }
    let mut sites = vec![0u32; acc as usize];
    let mut cursors = offs[..func_count].to_vec();
    for (iid, edge) in cg.sites() {
        if let erek_analysis::callgraph::CallTargets::Resolved(targets) = &edge.targets {
            for &callee in targets {
                if let Some(cur) = cursors.get_mut(callee.index())
                    && let Some(slot) = sites.get_mut(*cur as usize)
                {
                    *slot = iid.raw();
                    *cur = cur.saturating_add(1);
                }
            }
        }
    }
    (offs.into_boxed_slice(), sites.into_boxed_slice())
}

fn build_const_method_ref_csr(
    ir: &Module,
    inst_to_func: &[u32],
    const_methods: &ConstMethodIndex,
) -> (Box<[u32]>, Box<[u32]>) {
    let func_count = ir.functions.len();
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for (ii, inst) in ir.insts.iter().enumerate() {
        if inst_to_func.get(ii).copied().unwrap_or(UNOWNED_FUNC_INDEX) == UNOWNED_FUNC_INDEX {
            continue;
        }
        let iid_raw = ii as u32;
        match &inst.op {
            erek_ir::Op::DefineFunc { body, .. } if body.index() < func_count => {
                pairs.push((body.raw(), iid_raw));
            }
            erek_ir::Op::DefineClass(d) | erek_ir::Op::DefineSendableClass(d)
                if d.ctor.index() < func_count =>
            {
                pairs.push((d.ctor.raw(), iid_raw));
            }
            _ => {}
        }
        inst.op.for_each_const_id(|cid| {
            for &target in const_methods.get(cid) {
                if target.index() < func_count {
                    pairs.push((target.raw(), iid_raw));
                }
            }
        });
        inst.op.for_each_operand(|vid| {
            if let Some(v) = ir.value(vid)
                && let erek_ir::ValueDef::Const(cid) = v.def
            {
                for &target in const_methods.get(cid) {
                    if target.index() < func_count {
                        pairs.push((target.raw(), iid_raw));
                    }
                }
            }
        });
    }
    pairs.sort_unstable();
    pairs.dedup();

    let mut counts = vec![0u32; func_count];
    for &(f_raw, _) in &pairs {
        if let Some(c) = counts.get_mut(f_raw as usize) {
            *c = c.saturating_add(1);
        }
    }
    let mut offs = Vec::with_capacity(func_count + 1);
    let mut acc = 0u32;
    offs.push(0);
    for &c in &counts {
        acc = acc.saturating_add(c);
        offs.push(acc);
    }
    let sites: Vec<u32> = pairs.into_iter().map(|(_, iid)| iid).collect();
    (offs.into_boxed_slice(), sites.into_boxed_slice())
}

/// Shared, admission-accounted wrapper around an [`Arc<erek_model_ohos::NameCache>`]
/// ensuring [`erek_model_ohos::NameCache::approx_heap_bytes`] is charged once across
/// shared `Arc` references and released automatically when the last retaining
/// [`DisplayOverlaySet`] drops (`#148` W5-B1).
#[derive(Debug)]
pub(crate) struct RetainedNameCache {
    pub(crate) nc: Arc<erek_model_ohos::NameCache>,
    pub(crate) approx_bytes: u64,
    pub(crate) _reservation: MemoryReservation,
}

/// Session-wide weak deduplication table keyed by `Arc::as_ptr(&nc) as usize`
/// (with `Arc::ptr_eq` verification against ABA address reuse).
#[derive(Debug, Default)]
pub(crate) struct RetainedNameCacheTable {
    entries:
        std::sync::Mutex<std::collections::BTreeMap<usize, std::sync::Weak<RetainedNameCache>>>,
}

impl RetainedNameCacheTable {
    pub(crate) fn retain(
        &self,
        nc: Arc<erek_model_ohos::NameCache>,
        admission: &AdmissionController,
    ) -> Result<Arc<RetainedNameCache>> {
        let key = Arc::as_ptr(&nc) as usize;
        let mut map = self
            .entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        map.retain(|_, w| w.strong_count() > 0);
        if let Some(existing) = map.get(&key).and_then(std::sync::Weak::upgrade)
            && Arc::ptr_eq(&existing.nc, &nc)
        {
            return Ok(existing);
        }
        let nc_bytes = (std::mem::size_of::<erek_model_ohos::NameCache>() as u64)
            .saturating_add(nc.approx_heap_bytes())
            .max(1);
        let reservation =
            admission.try_reserve(nc_bytes, ErrorStage::Session, "retained_name_cache")?;
        let retained = Arc::new(RetainedNameCache {
            nc,
            approx_bytes: nc_bytes,
            _reservation: reservation,
        });
        map.insert(key, Arc::downgrade(&retained));
        Ok(retained)
    }
}

/// Per-module view inside an immutable [`DisplayOverlaySet`].
#[derive(Debug)]
pub(crate) struct DisplayOverlayModuleView {
    pub(crate) overlay: Option<Arc<SymbolOverlay>>,
    pub(crate) func_names: Option<Box<[Option<String>]>>,
    pub(crate) prepared: Arc<PreparedDecompile>,
}

/// Immutable, epoch-stamped display [`SymbolOverlay`] + replanned
/// [`PreparedDecompile`] view over a [`Snapshot`] (`#148`).
#[derive(Debug)]
pub(crate) struct DisplayOverlaySet {
    pub(crate) epoch: u64,
    pub(crate) retained_nc: Option<Arc<RetainedNameCache>>,
    pub(crate) modules: Box<[DisplayOverlayModuleView]>,
    pub(crate) approx_bytes: u64,
    pub(crate) _reservation: Option<MemoryReservation>,
}

impl DisplayOverlaySet {
    #[inline]
    pub(crate) fn name_cache(&self) -> Option<&erek_model_ohos::NameCache> {
        self.retained_nc.as_deref().map(|r| r.nc.as_ref())
    }

    /// Construct the initial `epoch == 0` identity overlay view (zero extra memory).
    pub(crate) fn base(modules: &[Arc<SnapshotModule>]) -> Arc<Self> {
        let views = modules
            .iter()
            .map(|m| DisplayOverlayModuleView {
                overlay: None,
                func_names: None,
                prepared: Arc::clone(&m.base_prepared),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Arc::new(Self {
            epoch: 0,
            retained_nc: None,
            modules: views,
            approx_bytes: 0,
            _reservation: None,
        })
    }

    /// Build a new immutable [`DisplayOverlaySet`] at `epoch`, sharing each
    /// module's `DecompileIndex` via [`PreparedDecompile::replan_split`] and
    /// charging both the retained [`erek_model_ohos::NameCache`] (deduplicated
    /// across shared `Arc`s) and incremental overlay + split-plan bytes to `admission`.
    pub(crate) fn build(
        epoch: u64,
        modules: &[Arc<SnapshotModule>],
        name_cache: Option<Arc<erek_model_ohos::NameCache>>,
        nc_table: &RetainedNameCacheTable,
        admission: &AdmissionController,
    ) -> Result<Arc<Self>> {
        let has_abc = modules
            .iter()
            .any(|m| m.kind == erek_pkg::BytecodeKind::Abc);
        if !modules.is_empty() && !has_abc && name_cache.is_some() {
            return Err(ErekError::new(
                ErrorStage::Session,
                ErrorCode::InvalidArgument,
                "--name-cache is only supported on OpenHarmony .abc inputs",
            ));
        }

        let Some(nc) = name_cache else {
            let views = modules
                .iter()
                .map(|m| DisplayOverlayModuleView {
                    overlay: None,
                    func_names: None,
                    prepared: Arc::clone(&m.base_prepared),
                })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            return Ok(Arc::new(Self {
                epoch,
                retained_nc: None,
                modules: views,
                approx_bytes: 0,
                _reservation: None,
            }));
        };

        let retained = nc_table.retain(nc, admission)?;
        let nc_ref = retained.nc.as_ref();

        let pre_overlay_est: u64 = modules
            .iter()
            .filter(|m| m.kind == erek_pkg::BytecodeKind::Abc)
            .map(|m| {
                m.ir.sym
                    .approx_heap_bytes()
                    .saturating_add(m.base_prepared.split_plan_approx_heap_bytes())
            })
            .fold(0u64, u64::saturating_add);
        let mut pre_res = if pre_overlay_est > 0 && !nc_ref.is_empty() {
            Some(admission.try_reserve(pre_overlay_est, ErrorStage::Session, "display_overlay")?)
        } else {
            None
        };

        let mut views = Vec::with_capacity(modules.len());
        let mut view_bytes = (modules.len() as u64)
            .saturating_mul(std::mem::size_of::<DisplayOverlayModuleView>() as u64);

        for m in modules {
            if m.kind.is_hbc() || nc_ref.is_empty() {
                views.push(DisplayOverlayModuleView {
                    overlay: None,
                    func_names: None,
                    prepared: Arc::clone(&m.base_prepared),
                });
                continue;
            }
            let raw_overlay = nc_ref.to_symbol_overlay(&m.ir);
            if raw_overlay.is_empty() {
                views.push(DisplayOverlayModuleView {
                    overlay: None,
                    func_names: None,
                    prepared: Arc::clone(&m.base_prepared),
                });
                continue;
            }
            let ov_bytes = raw_overlay.approx_heap_bytes();
            let ov_arc = Arc::new(raw_overlay);
            let mut emit_opts = base_emit_options_for_kind(m.kind, m.forensic);
            emit_opts.symbol_overlay = Some(Arc::clone(&ov_arc));
            let replanned = Arc::new(
                m.base_prepared
                    .replan_split(&m.ir, &emit_opts)
                    .with_extension_scan(
                        &m.ir,
                        erek_model_ohos::decompile::arkui_extension(),
                        Some(&ov_arc),
                    ),
            );
            let plan_bytes = replanned.split_plan_approx_heap_bytes();

            let fn_vec = nc_ref.symbolicate_module_functions(&m.ir);
            let fn_bytes = (fn_vec.capacity() as u64)
                .saturating_mul(std::mem::size_of::<Option<String>>() as u64)
                .saturating_add(
                    fn_vec
                        .iter()
                        .filter_map(Option::as_ref)
                        .map(|s| s.capacity() as u64)
                        .fold(0u64, u64::saturating_add),
                );

            view_bytes = view_bytes
                .saturating_add(ov_bytes)
                .saturating_add(plan_bytes)
                .saturating_add(fn_bytes);

            views.push(DisplayOverlayModuleView {
                overlay: Some(ov_arc),
                func_names: Some(fn_vec.into_boxed_slice()),
                prepared: replanned,
            });
        }

        let reservation = if view_bytes > 0 {
            match pre_res.take() {
                Some(mut r) => {
                    r.try_resize(view_bytes, ErrorStage::Session, "display_overlay")?;
                    Some(r)
                }
                None => Some(admission.try_reserve(
                    view_bytes,
                    ErrorStage::Session,
                    "display_overlay",
                )?),
            }
        } else {
            drop(pre_res);
            None
        };

        let approx_bytes = retained.approx_bytes.saturating_add(view_bytes);

        Ok(Arc::new(Self {
            epoch,
            retained_nc: Some(retained),
            modules: views.into_boxed_slice(),
            approx_bytes,
            _reservation: reservation,
        }))
    }

    #[inline]
    pub(crate) fn module_view(&self, module: ModuleIndex) -> Option<&DisplayOverlayModuleView> {
        self.modules.get(module.index())
    }

    pub(crate) fn func_display_name(
        &self,
        module_idx: ModuleIndex,
        m: &SnapshotModule,
        fid: FuncId,
    ) -> String {
        if let Some(restored) = self
            .module_view(module_idx)
            .and_then(|v| v.func_names.as_deref())
            .and_then(|t| t.get(fid.index()))
            .and_then(Option::as_deref)
        {
            return restored.to_owned();
        }
        crate::pipeline::analyze::format_ir_func_name_cached(&m.ir, fid, m.multi_static_globals)
    }
}

/// Immutable snapshot of one opened file, multi-module container, or derived
/// semantically restored view (`#148`).
#[derive(Debug)]
pub(crate) struct Snapshot {
    pub(crate) id: SnapshotId,
    /// Optional parent snapshot ID (stored by ID, never a strong `Arc<Snapshot>`).
    pub(crate) parent_snapshot: Option<SnapshotId>,
    pub(crate) source_name: String,
    pub(crate) semantic_restored: bool,
    pub(crate) modules: Box<[Arc<SnapshotModule>]>,
}

impl Snapshot {
    #[inline]
    pub(crate) fn module(&self, idx: ModuleIndex) -> Result<&Arc<SnapshotModule>> {
        self.modules.get(idx.index()).ok_or_else(|| {
            ErekError::new(
                ErrorStage::Session,
                ErrorCode::UnknownHandle,
                format!(
                    "module index {} out of range for snapshot {} ({} modules)",
                    idx.raw(),
                    self.id,
                    self.modules.len()
                ),
            )
        })
    }

    /// Sum of per-module `approx_bytes` across this snapshot's modules.
    pub(crate) fn approx_heap_bytes(&self) -> u64 {
        self.modules
            .iter()
            .map(|m| m.approx_bytes)
            .fold(0u64, u64::saturating_add)
    }
}
