//! Windowed class-event-stream parallel method-body lifting (`#84` Part 2b, `#166`).
//!
//! Pass 1 (dense `ClassId` / `FuncId` / `FieldId` reservation) and Pass 2a
//! (`ClassData` headers + standalone ES module records) execute sequentially on
//! [`Lifter`]. Pass 2b/2c then partitions all scheduled methods into bounded
//! deterministic contiguous windows ([`PARALLEL_WINDOW_MAX_METHODS`] = `4,096`,
//! [`PARALLEL_WINDOW_TARGET_INSNS`] = `262,144`) so peak heap memory stays
//! bounded instead of materializing all live [`MethodFragment`]s at once.
//!
//! Within each window, Rayon workers decode lazy [`erek_abc::model::MethodSpan`]s,
//! build CFGs, translate bytecodes, run Braun SSA + dead-island sweeping +
//! trivial phi cascade, and map debug tables **in parallel** into isolated
//! [`MethodFragment`]s against the refreshed module snapshot (`base_sym`,
//! `base_consts`, `base_classes`, `base_class_to_id`, `base_sid_to_sym`, and
//! `base_lit_cache`). Every global-table mutation that cannot already be
//! satisfied in `O(1)` from the current window's base snapshot is recorded in
//! exact encounter order in [`MethodFragment::events`]. Sequential Pass 2c
//! immediately replays the window's events against `&mut Lifter` in ascending
//! `func_idx` order, remaps local IDs in place via [`erek_ir::IdRemapper`],
//! appends the window's arenas, and drops the window's fragments before
//! starting the next window — producing a [`erek_ir::Module`] that is 100%
//! bit-for-bit structurally identical to sequential lifting (`N20`).

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use erek_abc::{Class, File, Method};
use erek_ir::ssa_build::LocalArenas;
use erek_ir::{
    BlockId, ClassData, ClassId, Const, ConstId, ConstView, Dialect, ExportDecl, FieldId, FuncId,
    FunctionData, IdRemapper, ImportDecl, InstId, ModuleRecord, ModuleRequest, Sym, SymbolTable,
    ValueId,
};

use crate::fidelity::{LitOpKind, RawLitOccurrence};
use crate::lift::metadata::{self, LegacyModuleSlotIndex};
use crate::lift::resolve;
use crate::lift::{
    LiftBackend, LiftDiagnostic, LiftError, LiftOptions, LiftedDynamicMethod, Lifter,
    lift_method_with,
};

/// Maximum number of methods lifted simultaneously per parallel window (`#166`).
pub(crate) const PARALLEL_WINDOW_MAX_METHODS: usize = 4_096;

/// Target bytecode instruction budget per parallel window (`#166`).
///
/// A single method exceeding this threshold still forms its own 1-method window.
pub(crate) const PARALLEL_WINDOW_TARGET_INSNS: usize = 262_144;

/// Internal parallel scheduling configuration shared by dynamic and static lifters.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ParallelSchedule {
    pub(crate) force_parallel: bool,
    pub(crate) max_window_methods: usize,
    pub(crate) target_window_insns: usize,
}

impl ParallelSchedule {
    pub(crate) const DEFAULT: Self = Self {
        force_parallel: false,
        max_window_methods: PARALLEL_WINDOW_MAX_METHODS,
        target_window_insns: PARALLEL_WINDOW_TARGET_INSNS,
    };

    #[cfg(test)]
    pub(crate) const FORCED_DEFAULT: Self = Self {
        force_parallel: true,
        max_window_methods: PARALLEL_WINDOW_MAX_METHODS,
        target_window_insns: PARALLEL_WINDOW_TARGET_INSNS,
    };

    #[cfg(test)]
    pub(crate) const fn forced_windowed(
        max_window_methods: usize,
        target_window_insns: usize,
    ) -> Self {
        Self {
            force_parallel: true,
            max_window_methods,
            target_window_insns,
        }
    }
}

/// Partition `total_jobs` scheduled methods into deterministic contiguous
/// `[win_start..win_end]` windows bounded by both `max_window_methods` and
/// `target_window_insns`, returning `(windows, total_insns)` (`#166`).
pub(crate) fn partition_parallel_windows<F>(
    total_jobs: usize,
    max_window_methods: usize,
    target_window_insns: usize,
    mut insn_count_at: F,
) -> (Vec<(usize, usize)>, usize)
where
    F: FnMut(usize) -> usize,
{
    let max_methods = max_window_methods.max(1);
    let mut windows = Vec::new();
    let mut total_insns = 0usize;
    let mut win_start = 0usize;
    while win_start < total_jobs {
        let mut win_end = win_start;
        let mut win_methods = 0usize;
        let mut win_insns = 0usize;
        while win_end < total_jobs
            && win_methods < max_methods
            && (win_methods == 0 || win_insns < target_window_insns)
        {
            let insns = insn_count_at(win_end);
            win_insns = win_insns.saturating_add(insns);
            total_insns = total_insns.saturating_add(insns);
            win_end += 1;
            win_methods += 1;
        }
        windows.push((win_start, win_end));
        win_start = win_end;
    }
    (windows, total_insns)
}

/// Exact encounter-ordered table mutation recorded while lifting one method in parallel.
pub(crate) enum MethodEvent {
    /// Intern a file `StringId` (`Lifter::sym_of_file_sid`) -> next local [`Sym`].
    SymFile(erek_abc::StringId),
    /// Intern a static string (`Lifter::sym`) -> next local [`Sym`].
    SymStr(&'static str),
    /// Append/lookup a foreign class descriptor (`Lifter::class_of_descriptor`) -> next local [`ClassId`].
    ForeignClass(erek_abc::StringId),
    /// Intern a direct [`Const`] (after remapping child local `Sym`/`ConstId`s) -> next local [`ConstId`].
    ConstIntern(Const),
    /// Resolve `idx` through `Lifter::lit_cache` / `file.literal_arrays` -> next local [`ConstId`].
    LitArray { idx: u32 },
    /// Resolve `idx` inside an annotation literal-array element, degrading `Err` to `Const::Null`.
    TryLitArrayOrNull { idx: u32 },
}

/// Completed per-method IR fragment produced by a Rayon worker.
pub(crate) struct MethodFragment {
    pub(crate) fd: FunctionData,
    pub(crate) diagnostic: Option<LiftDiagnostic>,
    pub(crate) inst_spans: Vec<(InstId, erek_ir::BytecodeSpan)>,
    pub(crate) arenas: LocalArenas,
    pub(crate) events: Vec<MethodEvent>,
    pub(crate) sid_memo_updates: Vec<(erek_abc::StringId, Sym)>,
    pub(crate) raw_occurrences: Vec<RawLitOccurrence>,
    pub(crate) legacy_modvar_patches: Vec<(InstId, Sym)>,
    pub(crate) debug_source_code_sid: Option<erek_abc::StringId>,
    pub(crate) local_const_overflow: bool,
}

/// Checked worker-local [`ConstId`] + event-index allocator (`#148`).
///
/// Rejects any ID `>= u32::MAX` (`ConstId(u32::MAX)` is the reserved unmapped
/// sentinel) as well as `usize` addition or `u32` event-index overflow so
/// distinct worker constants can never saturate and alias onto `u32::MAX`.
#[inline]
pub(crate) fn checked_worker_const_slot(
    base_const_len: usize,
    local_const_len: usize,
    events_len: usize,
) -> Option<(ConstId, u32)> {
    let raw = base_const_len
        .checked_add(local_const_len)
        .filter(|&raw| raw < u32::MAX as usize)?;
    let ev_idx = u32::try_from(events_len).ok()?;
    Some((ConstId::new(raw as u32), ev_idx))
}

/// Read-only Pass-2a module snapshot shared across all Rayon workers.
pub(crate) struct SharedLiftState<'a, 'f> {
    pub(crate) file: &'f File,
    pub(crate) dialect: Dialect,
    pub(crate) base_sym: &'a SymbolTable,
    pub(crate) base_consts: &'a erek_ir::ConstPool,
    pub(crate) base_classes: &'a [ClassData],
    pub(crate) base_module_records: &'a [ModuleRecord],
    pub(crate) base_class_to_id: &'a HashMap<erek_abc::StringId, ClassId>,
    pub(crate) method_names: &'a [Sym],
    pub(crate) field_ids: &'a [(ClassId, FieldId)],
    pub(crate) base_sid_to_sym: &'a [u32],
    pub(crate) base_lit_cache: &'a HashMap<u32, ConstId>,
    pub(crate) base_imports: &'a [ImportDecl],
    pub(crate) base_exports: &'a [ExportDecl],
    pub(crate) base_module_requests: &'a [ModuleRequest],
    pub(crate) class_module_slots: &'a [OnceLock<Box<LegacyModuleSlotIndex>>],
    pub(crate) standalone_module_slots: &'a OnceLock<Box<LegacyModuleSlotIndex>>,
    pub(crate) scope_name_fields: &'a HashMap<Sym, ConstId>,
    pub(crate) record_fidelity: bool,
    /// Lock-free `0 = unchecked`, `1 = validated acyclic` cache per `file.literal_arrays` slot.
    pub(crate) lit_valid_cache: &'a [AtomicU8],
    /// Lowest method index that returned `Err(LiftError)` (`usize::MAX` while error-free).
    pub(crate) min_err_idx: AtomicUsize,
}

/// Worker-local [`LiftBackend`] recording global table requests into [`MethodEvent`]s.
pub(crate) struct MethodLiftCtx<'a, 'f> {
    shared: &'a SharedLiftState<'a, 'f>,
    base_const_len: usize,
    arenas: LocalArenas,
    events: Vec<MethodEvent>,
    local_sym_count: usize,
    local_sid_to_sym: HashMap<erek_abc::StringId, Sym>,
    sid_memo_updates: Vec<(erek_abc::StringId, Sym)>,
    local_str_to_sym: HashMap<&'static str, Sym>,
    local_class_count: usize,
    local_class_to_id: HashMap<erek_abc::StringId, ClassId>,
    /// Maps `local_const_rel -> index in self.events`.
    local_const_events: Vec<u32>,
    local_scalar_consts: HashMap<Const, ConstId>,
    local_lit_cache: HashMap<u32, ConstId>,
    raw_occurrences: Vec<RawLitOccurrence>,
    cached_undefined: Option<ConstId>,
    cached_hole: Option<ConstId>,
    cached_null: Option<ConstId>,
    cached_false: Option<ConstId>,
    cached_true: Option<ConstId>,
    cached_empty_obj: Option<ConstId>,
    legacy_modvar_patches: Vec<(InstId, Sym)>,
    debug_source_code_sid: Option<erek_abc::StringId>,
    pub(crate) local_const_overflow: bool,
}

impl<'a, 'f> MethodLiftCtx<'a, 'f> {
    pub(crate) fn new(shared: &'a SharedLiftState<'a, 'f>, insn_hint: usize) -> Self {
        Self::new_with_base_const_len(shared, insn_hint, shared.base_consts.len())
    }

    pub(crate) fn new_with_base_const_len(
        shared: &'a SharedLiftState<'a, 'f>,
        insn_hint: usize,
        base_const_len: usize,
    ) -> Self {
        let capped_hint = insn_hint.min(PARALLEL_WINDOW_TARGET_INSNS);
        Self {
            shared,
            base_const_len,
            arenas: LocalArenas::with_capacity(
                if capped_hint > 0 { 4 } else { 0 },
                capped_hint,
                capped_hint,
            ),
            events: Vec::new(),
            local_sym_count: 0,
            local_sid_to_sym: HashMap::new(),
            sid_memo_updates: Vec::new(),
            local_str_to_sym: HashMap::new(),
            local_class_count: 0,
            local_class_to_id: HashMap::new(),
            local_const_events: Vec::new(),
            local_scalar_consts: HashMap::new(),
            local_lit_cache: HashMap::new(),
            raw_occurrences: Vec::new(),
            cached_undefined: None,
            cached_hole: None,
            cached_null: None,
            cached_false: None,
            cached_true: None,
            cached_empty_obj: None,
            legacy_modvar_patches: Vec::new(),
            debug_source_code_sid: None,
            local_const_overflow: false,
        }
    }

    #[inline]
    fn base_sym_len(&self) -> usize {
        self.shared.base_sym.len()
    }

    #[inline]
    fn base_class_len(&self) -> usize {
        self.shared.base_classes.len()
    }

    #[inline]
    fn base_const_len(&self) -> usize {
        self.base_const_len
    }

    fn alloc_local_sym(&mut self, ev: MethodEvent) -> Sym {
        let id = Sym::new((self.base_sym_len() + self.local_sym_count) as u32);
        self.local_sym_count += 1;
        self.events.push(ev);
        id
    }

    fn alloc_local_class(&mut self, sid: erek_abc::StringId) -> ClassId {
        let id = ClassId::new((self.base_class_len() + self.local_class_count) as u32);
        self.local_class_count += 1;
        self.events.push(MethodEvent::ForeignClass(sid));
        id
    }

    fn alloc_local_const(&mut self, ev: MethodEvent) -> ConstId {
        let Some((id, ev_idx)) = checked_worker_const_slot(
            self.base_const_len(),
            self.local_const_events.len(),
            self.events.len(),
        ) else {
            self.local_const_overflow = true;
            // Never observed in valid output: `local_const_overflow` aborts lifting before returning or propagating worker errors.
            return ConstId::new(0);
        };
        self.events.push(ev);
        self.local_const_events.push(ev_idx);
        id
    }

    fn const_uses_only_base_ids(&self, c: &Const) -> bool {
        let base_sym = self.base_sym_len();
        let base_const = self.base_const_len();
        let mut all_base = true;
        c.for_each_sym(|s| {
            if s.index() >= base_sym {
                all_base = false;
            }
        });
        if all_base {
            c.for_each_const_id(|cid| {
                if cid.index() >= base_const {
                    all_base = false;
                }
            });
        }
        all_base
    }

    fn intern_const(&mut self, c: Const) -> ConstId {
        match &c {
            Const::Undefined => {
                if let Some(id) = self.cached_undefined {
                    return id;
                }
                let id = self
                    .shared
                    .base_consts
                    .lookup(&Const::Undefined)
                    .unwrap_or_else(|| {
                        self.alloc_local_const(MethodEvent::ConstIntern(Const::Undefined))
                    });
                self.cached_undefined = Some(id);
                return id;
            }
            Const::Hole => {
                if let Some(id) = self.cached_hole {
                    return id;
                }
                let id = self
                    .shared
                    .base_consts
                    .lookup(&Const::Hole)
                    .unwrap_or_else(|| {
                        self.alloc_local_const(MethodEvent::ConstIntern(Const::Hole))
                    });
                self.cached_hole = Some(id);
                return id;
            }
            Const::Null => {
                if let Some(id) = self.cached_null {
                    return id;
                }
                let id = self
                    .shared
                    .base_consts
                    .lookup(&Const::Null)
                    .unwrap_or_else(|| {
                        self.alloc_local_const(MethodEvent::ConstIntern(Const::Null))
                    });
                self.cached_null = Some(id);
                return id;
            }
            Const::Bool(false) => {
                if let Some(id) = self.cached_false {
                    return id;
                }
                let id = self
                    .shared
                    .base_consts
                    .lookup(&Const::Bool(false))
                    .unwrap_or_else(|| {
                        self.alloc_local_const(MethodEvent::ConstIntern(Const::Bool(false)))
                    });
                self.cached_false = Some(id);
                return id;
            }
            Const::Bool(true) => {
                if let Some(id) = self.cached_true {
                    return id;
                }
                let id = self
                    .shared
                    .base_consts
                    .lookup(&Const::Bool(true))
                    .unwrap_or_else(|| {
                        self.alloc_local_const(MethodEvent::ConstIntern(Const::Bool(true)))
                    });
                self.cached_true = Some(id);
                return id;
            }
            Const::ObjectLiteral(entries) if entries.is_empty() => {
                if let Some(id) = self.cached_empty_obj {
                    return id;
                }
                let id = self
                    .shared
                    .base_consts
                    .lookup(&c)
                    .unwrap_or_else(|| self.alloc_local_const(MethodEvent::ConstIntern(c)));
                self.cached_empty_obj = Some(id);
                return id;
            }
            _ => {}
        }

        if self.const_uses_only_base_ids(&c)
            && let Some(global_cid) = self.shared.base_consts.lookup(&c)
        {
            return global_cid;
        }

        let is_cheap_clone = !matches!(
            c,
            Const::ArrayLiteral(_) | Const::TypedArrayLiteral { .. } | Const::ObjectLiteral(_)
        );
        if is_cheap_clone {
            if let Some(&existing) = self.local_scalar_consts.get(&c) {
                return existing;
            }
            let key = c.clone();
            let id = self.alloc_local_const(MethodEvent::ConstIntern(c));
            self.local_scalar_consts.insert(key, id);
            id
        } else {
            self.alloc_local_const(MethodEvent::ConstIntern(c))
        }
    }

    fn get_const(&self, cid: ConstId) -> Option<ConstView<'_>> {
        if let Some(rel) = cid.index().checked_sub(self.base_const_len()) {
            let ev_idx = *self.local_const_events.get(rel)? as usize;
            match self.events.get(ev_idx)? {
                MethodEvent::ConstIntern(c) => Some(c.as_view()),
                _ => None,
            }
        } else {
            self.shared.base_consts.get(cid)
        }
    }
}

impl<'f> LiftBackend<'f> for MethodLiftCtx<'_, 'f> {
    type Arenas = LocalArenas;

    #[inline]
    fn file(&self) -> &'f File {
        self.shared.file
    }

    #[inline]
    fn backend_dialect(&self) -> Dialect {
        self.shared.dialect
    }

    #[inline]
    fn arenas(&self) -> &Self::Arenas {
        &self.arenas
    }

    #[inline]
    fn arenas_mut(&mut self) -> &mut Self::Arenas {
        &mut self.arenas
    }

    #[inline]
    fn backend_method_count(&self) -> usize {
        self.shared.method_names.len()
    }

    #[inline]
    fn backend_method_name(&self, idx: erek_abc::MethodIdx) -> Option<Sym> {
        self.shared.method_names.get(idx.index()).copied()
    }

    #[inline]
    fn backend_field_id(&self, idx: erek_abc::FieldIdx) -> Option<(ClassId, FieldId)> {
        self.shared.field_ids.get(idx.index()).copied()
    }

    #[inline]
    fn backend_field_name(&self, cid: ClassId, fid: FieldId) -> Option<Sym> {
        self.shared
            .base_classes
            .get(cid.index())
            .and_then(|c| c.fields.get(fid.index()))
            .map(|f| f.name)
    }

    fn backend_sym_of_file_sid(&mut self, sid: erek_abc::StringId) -> Option<Sym> {
        let idx = sid.index();
        if let Some(&cached) = self.shared.base_sid_to_sym.get(idx)
            && cached != u32::MAX
        {
            return Some(Sym::new(cached));
        }
        if let Some(&local) = self.local_sid_to_sym.get(&sid) {
            return Some(local);
        }
        if let Some(raw) = self.shared.file.strings.raw_mutf8(sid) {
            self.shared.file.strings.resolve(sid)?;
            if let Some(existing) = self.shared.base_sym.get_raw_mutf8(raw) {
                self.local_sid_to_sym.insert(sid, existing);
                self.sid_memo_updates.push((sid, existing));
                return Some(existing);
            }
        } else {
            let s = self.shared.file.strings.as_str(sid)?;
            if let Some(existing) = self.shared.base_sym.get(s) {
                self.local_sid_to_sym.insert(sid, existing);
                self.sid_memo_updates.push((sid, existing));
                return Some(existing);
            }
        }
        let sym = self.alloc_local_sym(MethodEvent::SymFile(sid));
        self.local_sid_to_sym.insert(sid, sym);
        Some(sym)
    }

    fn backend_sym(&mut self, s: &'static str) -> Sym {
        if let Some(existing) = self.shared.base_sym.get(s) {
            return existing;
        }
        if let Some(&local) = self.local_str_to_sym.get(s) {
            return local;
        }
        let sym = self.alloc_local_sym(MethodEvent::SymStr(s));
        self.local_str_to_sym.insert(s, sym);
        sym
    }

    fn backend_class_of_descriptor(&mut self, sid: erek_abc::StringId) -> Option<ClassId> {
        if let Some(&cid) = self.shared.base_class_to_id.get(&sid) {
            return Some(cid);
        }
        if let Some(&local_cid) = self.local_class_to_id.get(&sid) {
            return Some(local_cid);
        }
        self.shared.file.strings.resolve(sid)?;
        let cid = self.alloc_local_class(sid);
        self.local_class_to_id.insert(sid, cid);
        Some(cid)
    }

    #[inline]
    fn backend_const_scalar(&mut self, c: Const) -> ConstId {
        self.intern_const(c)
    }

    #[inline]
    fn backend_const_shape(&mut self, c: Const) -> ConstId {
        self.intern_const(c)
    }

    fn backend_resolve_lit_array(&mut self, table_idx: u32) -> Result<ConstId, LiftError> {
        if let Some(&cid) = self.shared.base_lit_cache.get(&table_idx) {
            return Ok(cid);
        }
        if let Some(&local_cid) = self.local_lit_cache.get(&table_idx) {
            return Ok(local_cid);
        }
        validate_literal_array(
            self.shared.file,
            self.shared.method_names.len(),
            self.shared.lit_valid_cache,
            table_idx,
        )?;
        let cid = self.alloc_local_const(MethodEvent::LitArray { idx: table_idx });
        self.local_lit_cache.insert(table_idx, cid);
        Ok(cid)
    }

    fn backend_try_lit_array_or_null(&mut self, table_idx: u32) -> Result<ConstId, LiftError> {
        if let Some(&cid) = self.shared.base_lit_cache.get(&table_idx) {
            return Ok(cid);
        }
        Ok(self.alloc_local_const(MethodEvent::TryLitArrayOrNull { idx: table_idx }))
    }

    #[inline]
    fn backend_record_lit_occurrence(
        &mut self,
        func_id: FuncId,
        inst_id: InstId,
        op_kind: LitOpKind,
        orig_idx: erek_abc::LiteralArrayIdx,
    ) {
        if self.shared.record_fidelity {
            self.raw_occurrences.push(RawLitOccurrence {
                func: func_id,
                inst: inst_id,
                op_kind,
                orig_idx,
            });
        }
    }

    fn backend_this_param_index(&self, fd: &FunctionData) -> Option<usize> {
        let slots = fd.frame_abi.slots;
        let idx = slots.this_index()?;
        if fd.params.len() < slots.implicit_count() {
            return None;
        }
        Some(idx)
    }

    fn backend_is_const_bool(&self, cid: ConstId) -> bool {
        matches!(self.get_const(cid), Some(ConstView::Bool(_)))
    }

    #[inline]
    fn backend_legacy_module_slots(&self, class_id: ClassId) -> Option<&LegacyModuleSlotIndex> {
        metadata::resolve_legacy_module_slots(
            class_id,
            self.shared.base_classes,
            self.shared.base_module_records,
            self.shared.class_module_slots,
            self.shared.base_imports,
            self.shared.base_exports,
            self.shared.base_module_requests,
            self.shared.standalone_module_slots,
        )
    }

    fn backend_record_legacy_modvar_fallback(&mut self, inst_id: InstId, sym: Sym) {
        if sym.index() >= self.base_sym_len() {
            self.legacy_modvar_patches.push((inst_id, sym));
        }
    }

    fn backend_lookup_scope_names(
        &self,
        class_id: ClassId,
        source_file: Option<Sym>,
    ) -> Option<ConstId> {
        self.shared
            .base_classes
            .get(class_id.index())
            .and_then(|c| c.scope_names)
            .or_else(|| source_file.and_then(|sf| self.shared.scope_name_fields.get(&sf).copied()))
    }

    fn backend_resolve_source_code(&mut self, sid: erek_abc::StringId) -> Option<Arc<str>> {
        self.shared.file.strings.resolve(sid)?;
        self.debug_source_code_sid = Some(sid);
        None
    }
}

struct ValLitFrame<'f> {
    table_idx: u32,
    values: &'f [erek_abc::LiteralValue],
    next_elem: usize,
}

/// Validate a literal-array subgraph iteratively in exact `resolve.rs` DFS
/// pre-order (`O(1)` native stack, lock-free `AtomicU8` memoization for valid
/// subtrees).
fn validate_literal_array(
    file: &File,
    method_count: usize,
    lit_valid_cache: &[AtomicU8],
    root_idx: u32,
) -> Result<(), LiftError> {
    if lit_valid_cache
        .get(root_idx as usize)
        .is_some_and(|flag| flag.load(Ordering::Relaxed) == 1)
    {
        return Ok(());
    }
    let Some(root_arr) = file.literal_arrays.get(root_idx as usize) else {
        return Err(LiftError::LiteralArrayOutOfRange(root_idx));
    };

    let str_len = file.strings.len();
    let mut active = BTreeSet::new();
    active.insert(root_idx);
    let mut stack = vec![ValLitFrame {
        table_idx: root_idx,
        values: &root_arr.values,
        next_elem: 0,
    }];

    while let Some(next_elem) = stack.last().map(|f| f.next_elem) {
        let top = stack.len() - 1;
        let values = stack[top].values;
        if next_elem < values.len() {
            let v = &values[next_elem];
            stack[top].next_elem += 1;
            match v {
                erek_abc::LiteralValue::String(sid)
                | erek_abc::LiteralValue::EtsImplements(sid) => {
                    if sid.index() >= str_len {
                        return Err(LiftError::UnresolvedEntity(sid.index() as u32));
                    }
                }
                erek_abc::LiteralValue::Method(midx)
                | erek_abc::LiteralValue::GeneratorMethod(midx)
                | erek_abc::LiteralValue::AsyncGeneratorMethod(midx)
                | erek_abc::LiteralValue::AsyncMethod(midx)
                | erek_abc::LiteralValue::Getter(midx)
                | erek_abc::LiteralValue::Setter(midx) => {
                    if midx.index() >= method_count {
                        return Err(LiftError::UnresolvedEntity(midx.0));
                    }
                }
                erek_abc::LiteralValue::ArrayString(sids) => {
                    for &sid in sids {
                        if sid.index() >= str_len {
                            return Err(LiftError::UnresolvedEntity(sid.index() as u32));
                        }
                    }
                }
                erek_abc::LiteralValue::LiteralArray(child)
                | erek_abc::LiteralValue::LiteralBufferIndex(child) => {
                    let child_idx = child.0;
                    if lit_valid_cache
                        .get(child_idx as usize)
                        .is_some_and(|flag| flag.load(Ordering::Relaxed) == 1)
                    {
                        continue;
                    }
                    let Some(child_arr) = file.literal_arrays.get(child_idx as usize) else {
                        return Err(LiftError::LiteralArrayOutOfRange(child_idx));
                    };
                    if !active.insert(child_idx) {
                        return Err(LiftError::LiteralArrayCycle(child_idx));
                    }
                    stack.push(ValLitFrame {
                        table_idx: child_idx,
                        values: &child_arr.values,
                        next_elem: 0,
                    });
                }
                erek_abc::LiteralValue::Bool(_)
                | erek_abc::LiteralValue::Integer8(_)
                | erek_abc::LiteralValue::Integer(_)
                | erek_abc::LiteralValue::BigInt(_)
                | erek_abc::LiteralValue::Float(_)
                | erek_abc::LiteralValue::Double(_)
                | erek_abc::LiteralValue::Accessor(_)
                | erek_abc::LiteralValue::MethodAffiliate(_)
                | erek_abc::LiteralValue::BuiltinTypeIndex(_)
                | erek_abc::LiteralValue::NullValue(_)
                | erek_abc::LiteralValue::ArrayU1(_)
                | erek_abc::LiteralValue::ArrayU8(_)
                | erek_abc::LiteralValue::ArrayI8(_)
                | erek_abc::LiteralValue::ArrayU16(_)
                | erek_abc::LiteralValue::ArrayI16(_)
                | erek_abc::LiteralValue::ArrayU32(_)
                | erek_abc::LiteralValue::ArrayI32(_)
                | erek_abc::LiteralValue::ArrayU64(_)
                | erek_abc::LiteralValue::ArrayI64(_)
                | erek_abc::LiteralValue::ArrayF32(_)
                | erek_abc::LiteralValue::ArrayF64(_) => {}
            }
        } else {
            let Some(finished) = stack.pop() else {
                break;
            };
            active.remove(&finished.table_idx);
            if let Some(slot) = lit_valid_cache.get(finished.table_idx as usize) {
                slot.store(1, Ordering::Relaxed);
            }
        }
    }
    Ok(())
}

/// Zero-allocation slice + arena-offset [`IdRemapper`] translating a
/// [`MethodFragment`]'s local IDs (`>= base_*_len` and `0`-based arenas) into
/// module-global IDs during Pass 2c.
struct MergeRemapper<'a> {
    base_sym_len: usize,
    sym_map: &'a [Sym],
    base_const_len: usize,
    const_map: &'a [ConstId],
    base_class_len: usize,
    class_map: &'a [ClassId],
    block_offset: u32,
    inst_offset: u32,
    value_offset: u32,
}

impl IdRemapper for MergeRemapper<'_> {
    #[inline]
    fn remap_sym(&mut self, id: Sym) -> Sym {
        id.index()
            .checked_sub(self.base_sym_len)
            .and_then(|rel| self.sym_map.get(rel).copied())
            .unwrap_or(id)
    }

    #[inline]
    fn remap_const(&mut self, id: ConstId) -> ConstId {
        id.index()
            .checked_sub(self.base_const_len)
            .and_then(|rel| self.const_map.get(rel).copied())
            .unwrap_or(id)
    }

    #[inline]
    fn remap_class(&mut self, id: ClassId) -> ClassId {
        id.index()
            .checked_sub(self.base_class_len)
            .and_then(|rel| self.class_map.get(rel).copied())
            .unwrap_or(id)
    }

    #[inline]
    fn remap_block(&mut self, id: BlockId) -> BlockId {
        BlockId::new(id.raw().wrapping_add(self.block_offset))
    }

    #[inline]
    fn remap_inst(&mut self, id: InstId) -> InstId {
        InstId::new(id.raw().wrapping_add(self.inst_offset))
    }

    #[inline]
    fn remap_value(&mut self, id: ValueId) -> ValueId {
        ValueId::new(id.raw().wrapping_add(self.value_offset))
    }
}

/// Finalize a dynamic worker's result, prioritizing any worker-local
/// `ConstId` overflow ahead of intervening body errors (`#148`).
#[inline]
pub(crate) fn finalize_worker_fragment(
    ctx: MethodLiftCtx<'_, '_>,
    res: Result<LiftedDynamicMethod, LiftError>,
) -> Result<MethodFragment, LiftError> {
    if ctx.local_const_overflow {
        return Err(LiftError::ConstPoolOverflow(
            erek_ir::consts::ConstPoolOverflow,
        ));
    }
    let lifted = res?;
    Ok(MethodFragment {
        fd: lifted.fd,
        diagnostic: lifted.diagnostic,
        inst_spans: lifted.inst_spans,
        arenas: ctx.arenas,
        events: ctx.events,
        sid_memo_updates: ctx.sid_memo_updates,
        raw_occurrences: ctx.raw_occurrences,
        legacy_modvar_patches: ctx.legacy_modvar_patches,
        debug_source_code_sid: ctx.debug_source_code_sid,
        local_const_overflow: ctx.local_const_overflow,
    })
}

/// Fallibly reserve per-window [`erek_ir::Module`] arena capacity and optional
/// bytecode-span storage strictly **after** all methods in the current window
/// succeed (`#166` P0-2: zero speculative whole-file reservation before earlier
/// windows validate method bodies).
#[expect(
    clippy::too_many_arguments,
    reason = "borrows module arenas, span scratch, and window sums directly across dynamic and static lifters"
)]
pub(crate) fn reserve_window_arenas(
    module: &mut erek_ir::Module,
    par_spans: &mut Vec<(InstId, erek_ir::BytecodeSpan)>,
    win_sum_blocks: usize,
    win_sum_insts: usize,
    win_sum_values: usize,
    multi_window: bool,
    retain_tail_capacity: bool,
    capture_bytecode_spans: bool,
) -> Result<(), LiftError> {
    let arena_ovf = || LiftError::ConstPoolOverflow(erek_ir::consts::ConstPoolOverflow);
    let prov_ovf = || LiftError::ProvenanceOverflow(erek_ir::provenance::ProvenanceOverflow);

    if module
        .blocks
        .len()
        .checked_add(win_sum_blocks)
        .is_none_or(|n| n >= u32::MAX as usize)
        || module
            .insts
            .len()
            .checked_add(win_sum_insts)
            .is_none_or(|n| n >= u32::MAX as usize)
        || module
            .values
            .len()
            .checked_add(win_sum_values)
            .is_none_or(|n| n >= u32::MAX as usize)
    {
        return Err(arena_ovf());
    }

    if multi_window {
        module
            .blocks
            .try_reserve(win_sum_blocks)
            .map_err(|_| arena_ovf())?;
        module
            .insts
            .try_reserve(win_sum_insts)
            .map_err(|_| arena_ovf())?;
        module
            .values
            .try_reserve(win_sum_values)
            .map_err(|_| arena_ovf())?;
        if capture_bytecode_spans {
            par_spans
                .try_reserve(win_sum_insts)
                .map_err(|_| prov_ovf())?;
        }
    } else if retain_tail_capacity {
        module
            .blocks
            .try_reserve(win_sum_blocks.saturating_add((win_sum_blocks >> 4).max(64)))
            .map_err(|_| arena_ovf())?;
        module
            .insts
            .try_reserve(win_sum_insts.saturating_add((win_sum_insts >> 4).max(64)))
            .map_err(|_| arena_ovf())?;
        module
            .values
            .try_reserve(win_sum_values.saturating_add((win_sum_values >> 4).max(64)))
            .map_err(|_| arena_ovf())?;
        if capture_bytecode_spans {
            par_spans
                .try_reserve(win_sum_insts)
                .map_err(|_| prov_ovf())?;
        }
    } else {
        module
            .blocks
            .try_reserve_exact(win_sum_blocks)
            .map_err(|_| arena_ovf())?;
        module
            .insts
            .try_reserve_exact(win_sum_insts)
            .map_err(|_| arena_ovf())?;
        module
            .values
            .try_reserve_exact(win_sum_values)
            .map_err(|_| arena_ovf())?;
        if capture_bytecode_spans {
            par_spans
                .try_reserve_exact(win_sum_insts)
                .map_err(|_| prov_ovf())?;
        }
    }
    Ok(())
}

/// Finalize arena capacities after multi-window parallel replay (`#166`).
pub(crate) fn finish_windowed_arena_capacity(
    module: &mut erek_ir::Module,
    multi_window: bool,
    retain_tail_capacity: bool,
) -> Result<(), LiftError> {
    if !multi_window {
        return Ok(());
    }
    if !retain_tail_capacity {
        module.blocks.shrink_to_fit();
        module.insts.shrink_to_fit();
        module.values.shrink_to_fit();
    } else {
        let arena_ovf = || LiftError::ConstPoolOverflow(erek_ir::consts::ConstPoolOverflow);
        if module.blocks.capacity() == module.blocks.len() {
            module
                .blocks
                .try_reserve((module.blocks.len() >> 4).max(64))
                .map_err(|_| arena_ovf())?;
        }
        if module.insts.capacity() == module.insts.len() {
            module
                .insts
                .try_reserve((module.insts.len() >> 4).max(64))
                .map_err(|_| arena_ovf())?;
        }
        if module.values.capacity() == module.values.len() {
            module
                .values
                .try_reserve((module.values.len() >> 4).max(64))
                .map_err(|_| arena_ovf())?;
        }
    }
    Ok(())
}

/// Lift all methods in `class_schedule` in parallel across Rayon workers using
/// the default window bounds ([`PARALLEL_WINDOW_MAX_METHODS`],
/// [`PARALLEL_WINDOW_TARGET_INSNS`]) and deterministically merge their fragments
/// into `lf` in exact `(class, method)` declaration order (`#84`, `#166`).
pub(crate) fn lift_methods_parallel<'f>(
    lf: &mut Lifter<'f>,
    class_schedule: &[(ClassId, &'f Class, u32)],
    total_methods: usize,
    options: &LiftOptions,
) -> Result<(), LiftError> {
    lift_methods_parallel_windowed(
        lf,
        class_schedule,
        total_methods,
        options,
        PARALLEL_WINDOW_MAX_METHODS,
        PARALLEL_WINDOW_TARGET_INSNS,
    )
}

/// Lift all methods in `class_schedule` across bounded contiguous parallel
/// windows `(max_window_methods, target_window_insns)`, replaying and dropping
/// each window's [`MethodFragment`]s sequentially before starting the next
/// window (`N20` bit-exact parity, `#166`).
pub(crate) fn lift_methods_parallel_windowed<'f>(
    lf: &mut Lifter<'f>,
    class_schedule: &[(ClassId, &'f Class, u32)],
    total_methods: usize,
    options: &LiftOptions,
    max_window_methods: usize,
    target_window_insns: usize,
) -> Result<(), LiftError> {
    if total_methods == 0 {
        if options.capture_bytecode_spans {
            lf.bytecode_spans = Some(crate::lift::build_bytecode_provenance(
                0,
                std::iter::empty(),
                &lf.module,
                options.retain_tail_capacity,
            )?);
        }
        return Ok(());
    }

    let mut jobs: Vec<(usize, ClassId, &'f Method, FuncId)> = Vec::with_capacity(total_methods);
    for &(class_id, class, base) in class_schedule {
        for (mi, method) in class.methods.iter().enumerate() {
            let func_idx = base as usize + mi;
            jobs.push((func_idx, class_id, method, FuncId::new(func_idx as u32)));
        }
    }

    let (windows, _total_insns) =
        partition_parallel_windows(jobs.len(), max_window_methods, target_window_insns, |idx| {
            jobs[idx].2.body.as_ref().map_or(0, |b| b.insn_count())
        });
    let multi_window = windows.len() > 1;
    let mut par_spans: Vec<(InstId, erek_ir::BytecodeSpan)> = Vec::new();

    let lit_valid_cache: Vec<AtomicU8> = (0..lf.file.literal_arrays.len())
        .map(|_| AtomicU8::new(0))
        .collect();
    let mut sym_map: Vec<Sym> = Vec::new();
    let mut const_map: Vec<ConstId> = Vec::new();
    let mut class_map: Vec<ClassId> = Vec::new();

    for &(win_start, win_end) in &windows {
        let base_sym_len = lf.module.sym.len();
        let base_const_len = lf.module.consts.len();
        let base_class_len = lf.module.classes.len();

        let mut results: Vec<Option<Result<MethodFragment, LiftError>>> = {
            let shared = SharedLiftState {
                file: lf.file,
                dialect: lf.module.dialect,
                base_sym: &lf.module.sym,
                base_consts: &lf.module.consts,
                base_classes: &lf.module.classes,
                base_module_records: &lf.module.module_records,
                base_class_to_id: &lf.class_to_id,
                method_names: &lf.method_names,
                field_ids: &lf.field_ids,
                base_sid_to_sym: &lf.sid_to_sym,
                base_lit_cache: &lf.lit_cache,
                base_imports: &lf.module.imports,
                base_exports: &lf.module.exports,
                base_module_requests: &lf.module.module_requests,
                class_module_slots: &lf.class_module_slots,
                standalone_module_slots: &lf.standalone_module_slots,
                scope_name_fields: &lf.scope_name_fields,
                record_fidelity: lf.record_fidelity,
                lit_valid_cache: &lit_valid_cache,
                min_err_idx: AtomicUsize::new(usize::MAX),
            };

            jobs[win_start..win_end]
                .par_iter()
                .map(|&(job_idx, class_id, method, func_id)| {
                    if job_idx > shared.min_err_idx.load(Ordering::Relaxed) {
                        return None;
                    }
                    let insn_hint = method.body.as_ref().map_or(0, |b| b.insn_count());
                    let mut ctx = MethodLiftCtx::new(&shared, insn_hint);
                    let res = lift_method_with(
                        &mut ctx,
                        class_id,
                        method,
                        func_id,
                        options.forensic,
                        options.capture_bytecode_spans,
                    );
                    match finalize_worker_fragment(ctx, res) {
                        Ok(frag) => Some(Ok(frag)),
                        Err(err) => {
                            shared.min_err_idx.fetch_min(job_idx, Ordering::Relaxed);
                            Some(Err(err))
                        }
                    }
                })
                .collect()
        };

        // Pass 2c (per-window) — propagate the lowest-index error before touching
        // later windows, reserve output capacity without disabling exponential
        // Vec growth across windows, then replay events and drop `results`.
        let mut win_sum_blocks = 0usize;
        let mut win_sum_insts = 0usize;
        let mut win_sum_values = 0usize;
        let mut has_err = false;
        for item in &results {
            match item {
                Some(Ok(frag)) => {
                    win_sum_blocks = win_sum_blocks.saturating_add(frag.arenas.blocks.len());
                    win_sum_insts = win_sum_insts.saturating_add(frag.arenas.insts.len());
                    win_sum_values = win_sum_values.saturating_add(frag.arenas.values.len());
                }
                Some(Err(_)) | None => {
                    has_err = true;
                    break;
                }
            }
        }
        if has_err {
            for res in std::mem::take(&mut results).into_iter().flatten() {
                let _ = res?;
            }
        }

        reserve_window_arenas(
            &mut lf.module,
            &mut par_spans,
            win_sum_blocks,
            win_sum_insts,
            win_sum_values,
            multi_window,
            options.retain_tail_capacity,
            options.capture_bytecode_spans,
        )?;

        for (rel_idx, item) in results.into_iter().enumerate() {
            let func_idx = win_start + rel_idx;
            let Some(res) = item else {
                continue;
            };
            let mut frag = res?;
            if frag.local_const_overflow {
                return Err(LiftError::ConstPoolOverflow(
                    erek_ir::consts::ConstPoolOverflow,
                ));
            }

            for (sid, sym) in frag.sid_memo_updates {
                if let Some(slot) = lf.sid_to_sym.get_mut(sid.index()) {
                    *slot = sym.raw();
                }
            }

            sym_map.clear();
            const_map.clear();
            class_map.clear();

            for ev in frag.events {
                match ev {
                    MethodEvent::SymFile(sid) => {
                        let sym = lf
                            .sym_of_file_sid(sid)
                            .ok_or(LiftError::UnresolvedEntity(sid.index() as u32))?;
                        sym_map.push(sym);
                    }
                    MethodEvent::SymStr(s) => {
                        sym_map.push(lf.sym(s));
                    }
                    MethodEvent::ForeignClass(sid) => {
                        let cid = lf
                            .class_of_descriptor(sid)
                            .ok_or(LiftError::UnresolvedEntity(sid.index() as u32))?;
                        class_map.push(cid);
                    }
                    MethodEvent::ConstIntern(mut c) => {
                        let mut const_remapper = MergeRemapper {
                            base_sym_len,
                            sym_map: &sym_map,
                            base_const_len,
                            const_map: &const_map,
                            base_class_len,
                            class_map: &class_map,
                            block_offset: 0,
                            inst_offset: 0,
                            value_offset: 0,
                        };
                        c.remap_ids(&mut const_remapper);
                        const_map.push(lf.module.consts.try_intern(c)?);
                    }
                    MethodEvent::LitArray { idx } => {
                        let cid = resolve::const_for_literal_array(lf, idx)?;
                        const_map.push(cid);
                    }
                    MethodEvent::TryLitArrayOrNull { idx } => {
                        let cid = match resolve::const_for_literal_array(lf, idx) {
                            Ok(cid) => cid,
                            Err(e @ LiftError::ConstPoolOverflow(_)) => return Err(e),
                            Err(_) => lf.module.consts.try_intern(Const::Null)?,
                        };
                        const_map.push(cid);
                    }
                }
            }

            let block_offset = lf.module.blocks.len() as u32;
            let inst_offset = lf.module.insts.len() as u32;
            let value_offset = lf.module.values.len() as u32;

            let mut remapper = MergeRemapper {
                base_sym_len,
                sym_map: &sym_map,
                base_const_len,
                const_map: &const_map,
                base_class_len,
                class_map: &class_map,
                block_offset,
                inst_offset,
                value_offset,
            };

            for (local_iid, local_sym) in frag.legacy_modvar_patches {
                let global_raw = remapper.remap_sym(local_sym).raw();
                if let Some(inst) = frag.arenas.insts.get_mut(local_iid.index()) {
                    match &mut inst.op {
                        erek_ir::Op::LoadModuleVar { index, .. }
                        | erek_ir::Op::StoreModuleVar { index, .. }
                        | erek_ir::Op::GetModuleNamespace { index } => *index = global_raw,
                        _ => {}
                    }
                }
            }

            frag.fd.remap_ids(&mut remapper);
            for blk in &mut frag.arenas.blocks {
                blk.remap_ids(&mut remapper);
            }
            for inst in &mut frag.arenas.insts {
                inst.remap_ids(&mut remapper);
            }
            for val in &mut frag.arenas.values {
                val.remap_ids(&mut remapper);
            }

            if lf.record_fidelity && !frag.raw_occurrences.is_empty() {
                lf.raw_occurrences.reserve(frag.raw_occurrences.len());
                for occ in frag.raw_occurrences {
                    lf.raw_occurrences.push(RawLitOccurrence {
                        func: occ.func,
                        inst: remapper.remap_inst(occ.inst),
                        op_kind: occ.op_kind,
                        orig_idx: occ.orig_idx,
                    });
                }
            }

            if let Some(diag) = frag.diagnostic {
                lf.diagnostics.push(diag);
            }

            if options.capture_bytecode_spans {
                for (local_iid, span) in frag.inst_spans {
                    let global_iid = remapper.remap_inst(local_iid);
                    par_spans.push((global_iid, span));
                }
            }

            if let Some(sid) = frag.debug_source_code_sid
                && let Some(dbg) = &mut frag.fd.debug
            {
                dbg.source_code = lf.backend_resolve_source_code(sid);
            }

            lf.module.blocks.append(&mut frag.arenas.blocks);
            lf.module.insts.append(&mut frag.arenas.insts);
            lf.module.values.append(&mut frag.arenas.values);
            lf.module.functions[func_idx] = frag.fd;
        }
    }

    finish_windowed_arena_capacity(&mut lf.module, multi_window, options.retain_tail_capacity)?;

    if options.capture_bytecode_spans {
        lf.bytecode_spans = Some(crate::lift::build_bytecode_provenance(
            lf.module.insts.len(),
            par_spans,
            &lf.module,
            options.retain_tail_capacity,
        )?);
    }

    Ok(())
}
