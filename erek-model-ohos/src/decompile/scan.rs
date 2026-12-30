//! Two-phase module pre-scan (`ArkUiModuleScan`) and non-cloning decorator skip
//! overlay (`MainBodyOverlay`) for `ArkUiDecompileExtension` (`#166`).
//!
//! - [`ArkUiModuleScan::build`] scans an [`erek_ir::Module`] (and optional
//!   [`erek_ir::SymbolOverlay`]) in `O(|Module|)` with zero Stage-A/B AST
//!   recovery, precomputing conservative per-`FuncId` IR capability flags
//!   (`FLAG_*`) and per-`ClassId` candidate top-level ArkUI function lists so
//!   non-ArkUI records and plain functions short-circuit in `O(1)`.
//! - [`MainBodyOverlay`] pairs [`ClassDecoratorPlan`] path-indexed skip queries
//!   (`is_consumed_node_at`, `is_consumed_leaf_at`, `is_dead_helper`,
//!   `mark_consumed_leaf`) with sparse single-leaf promotions so `func_main_0`
//!   planning and Stage-C emission operate directly on `&[SNode]` with zero
//!   `raw_body.to_vec()` deep AST clones.

use std::collections::BTreeMap;

use erek_decompile::sugar::{
    ClassDecoratorPlan, Emitter, Expr, Leaf, SNode, Stmt, leaf_exprs, push_expr_children, sanitize,
    sanitize_cow,
};
use erek_ir::consts::{ConstMethodIndex, ConstView};
use erek_ir::function::FunctionData;
use erek_ir::id::{ClassId, ConstId, FuncId, Sym};
use erek_ir::module::{Dialect, ExportDecl, ImportDecl, Module};
use erek_ir::op::{CallKind, Op};
use erek_ir::{SymbolOverlay, ValueDef};

use super::fields::{base_ident, bind_in_const_map};
use super::struct_emit::parse_extend_func_name;

/// Raw or overlay-restored function name matches `__<BuiltinComp>__<fnName>`.
pub(super) const FLAG_EXTEND_NAME: u8 = 1 << 0;
/// Function IR/constants/overlay may produce `observeComponentCreation*` or `Repeat`.
pub(super) const FLAG_MAY_OBSERVE_CREATION: u8 = 1 << 1;
/// Function has `0` visible formal parameters and may reference `__Common__` or `CommonInstance`.
pub(super) const FLAG_MAY_PURE_STYLES: u8 = 1 << 2;
/// Function body contains at least one non-sendable `Op::DefineClass`.
pub(super) const FLAG_HAS_DEFINE_CLASS: u8 = 1 << 3;
/// Function or at least one transitively referenced child function contains `Op::DefineClass`.
pub(super) const FLAG_SUBTREE_HAS_DEFINE_CLASS: u8 = 1 << 4;

/// Combined mask of top-level ArkUI `@Extend` / `@Styles` / `@Builder` capability flags.
pub(super) const FLAG_TOP_ARKUI_MASK: u8 =
    FLAG_EXTEND_NAME | FLAG_MAY_OBSERVE_CREATION | FLAG_MAY_PURE_STYLES;

const SYM_OBSERVE_UI: u8 = FLAG_MAY_OBSERVE_CREATION;
const SYM_PURE_STYLES: u8 = FLAG_MAY_PURE_STYLES;

#[inline]
fn str_may_match_observe_ui(raw: &str) -> bool {
    let check = |cand: &str| {
        matches!(
            base_ident(cand),
            "observeComponentCreation"
                | "observeComponentCreation2"
                | "observeRecycleComponentCreation"
                | "Repeat"
        )
    };
    if check(raw) {
        return true;
    }
    if let Some((_, tail)) = raw.rsplit_once('#')
        && check(tail)
    {
        return true;
    }
    false
}

#[inline]
fn str_may_match_pure_styles(raw: &str) -> bool {
    const COMMON_LEN: usize = "__Common__".len();
    let check = |cand: &str| {
        let b = base_ident(cand);
        if matches!(b, "__Common__" | "CommonInstance") {
            return true;
        }
        if b.is_ascii() {
            b.len() == COMMON_LEN && sanitize_cow(b).as_ref() == "__Common__"
        } else {
            b.len() <= COMMON_LEN * 4
                && b.chars().count() == COMMON_LEN
                && sanitize_cow(b).as_ref() == "__Common__"
        }
    };
    if check(raw) {
        return true;
    }
    if let Some((_, tail)) = raw.rsplit_once('#')
        && check(tail)
    {
        return true;
    }
    false
}

#[inline]
fn classify_name_str_flags(raw: &str) -> u8 {
    let mut flags = 0u8;
    if str_may_match_observe_ui(raw) {
        flags |= SYM_OBSERVE_UI;
    }
    if str_may_match_pure_styles(raw) {
        flags |= SYM_PURE_STYLES;
    }
    flags
}

#[inline]
fn display_name_leaf_stem(display: &str) -> Option<&str> {
    let trimmed = display.trim();
    if trimmed.is_empty() {
        return None;
    }
    let stem = trimmed
        .rsplit([':', '#', '.', '/'])
        .find(|seg| !seg.is_empty())
        .unwrap_or(trimmed);
    (!stem.is_empty()).then_some(stem)
}

#[inline]
fn overlay_func_leaf(ov: &SymbolOverlay, func: FuncId) -> Option<&str> {
    if let Some(leaf) = ov.function_leaf_name(func)
        && !leaf.is_empty()
    {
        return Some(leaf);
    }
    ov.function_display_name(func)
        .and_then(display_name_leaf_stem)
}

#[inline]
fn func_has_zero_visible_formal_params(module: &Module, fd: &FunctionData) -> bool {
    let n = fd.params.len();
    let is_static_method = fd.modifiers.contains(erek_ir::Modifiers::STATIC);
    let max_hidden = if fd.frame_abi.explicit
        || module.func_dialect(fd) == Dialect::StaticArkTS
        || (is_static_method && n >= fd.frame_abi.slots.implicit_count())
    {
        erek_ir::frame::FrameSlots::of(module, fd).implicit_count()
    } else {
        1
    };
    n <= max_hidden
}

/// Read-only once-per-module IR capability pre-scan for [`super::ArkUiDecompileExtension`].
#[derive(Debug)]
pub(super) struct ArkUiModuleScan {
    func_ir_flags: Box<[u8]>,
    class_cand_offs: Box<[u32]>,
    class_cand_funcs: Box<[FuncId]>,
}

impl ArkUiModuleScan {
    /// Build the read-only [`ArkUiModuleScan`] in `O(|Module|)` with zero AST recovery.
    #[must_use]
    pub(super) fn build(module: &Module, overlay: Option<&SymbolOverlay>) -> Self {
        let ov = overlay.filter(|o| !o.is_empty());
        let n_syms = module.sym.len();
        let n_consts = module.consts.len();
        let n_funcs = module.functions.len();
        let n_classes = module.classes.len();

        // 1. Pre-classify `SymbolOverlay::properties` entries whose restored target matches
        //    an ArkUI UI-creation or `@Styles` identifier (at most a handful of keys).
        let mut ov_prop_targets: BTreeMap<&str, u8> = BTreeMap::new();
        if let Some(o) = ov
            && !o.properties().is_empty()
            && o.covered_classes().contains(&true)
        {
            for (obf_k, restored_v) in o.properties() {
                let rf = classify_name_str_flags(restored_v);
                if rf != 0 {
                    ov_prop_targets
                        .entry(obf_k.as_ref())
                        .and_modify(|e| *e |= rf)
                        .or_insert(rf);
                }
            }
        }

        // 2. Classify all interned symbols in one linear `0..n_syms` sweep.
        let mut sym_flags = vec![0u8; n_syms];
        for (si, slot) in sym_flags.iter_mut().enumerate() {
            let sym = Sym::new(si as u32);
            if let Some(s) = module.sym.resolve(sym) {
                let mut f = classify_name_str_flags(s);
                if !ov_prop_targets.is_empty()
                    && module.sym.as_str(sym).is_some()
                    && let Some(&ov_f) = ov_prop_targets.get(s)
                {
                    f |= ov_f;
                }
                *slot = f;
            }
        }

        // 3. Classify function names (`FLAG_EXTEND_NAME` + temp-name hint flags).
        let mut func_flags = vec![0u8; n_funcs];
        let mut fn_hint_flags = vec![0u8; n_funcs];
        let mut global_modvar_flags = 0u8;
        for (fi, fd) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            let raw_name = module.sym.resolve(fd.name).unwrap_or("");
            let ov_leaf = ov.and_then(|o| overlay_func_leaf(o, fid));

            let mut hint_f = classify_name_str_flags(raw_name);
            if let Some(leaf) = ov_leaf {
                hint_f |= classify_name_str_flags(leaf);
            }
            fn_hint_flags[fi] = hint_f;
            global_modvar_flags |= hint_f;

            if module.func_dialect(fd) == Dialect::DynamicEcma && !fd.role.is_module_init() {
                let is_extend = parse_extend_func_name(raw_name).is_some()
                    || ov_leaf.is_some_and(|leaf| parse_extend_func_name(leaf).is_some());
                if is_extend {
                    func_flags[fi] |= FLAG_EXTEND_NAME;
                }
            }
        }

        // 4. Classify `ConstPool` entries iteratively (`0` recursion, cycle-safe).
        let mut const_flags = vec![0u8; n_consts];
        let mut const_state = vec![0u8; n_consts];
        let mut cstack: Vec<(ConstId, bool)> = Vec::new();
        for ci in 0..n_consts {
            if const_state[ci] != 0 {
                continue;
            }
            cstack.push((ConstId::new(ci as u32), false));
            while let Some((cid, post)) = cstack.pop() {
                let idx = cid.index();
                if idx >= n_consts {
                    continue;
                }
                if post {
                    let mut acc = const_flags[idx];
                    module.consts.for_each_child(cid, |child| {
                        if let Some(&cf) = const_flags.get(child.index()) {
                            acc |= cf;
                        }
                    });
                    const_flags[idx] = acc;
                    const_state[idx] = 2;
                    continue;
                }
                if const_state[idx] != 0 {
                    continue;
                }
                const_state[idx] = 1;
                match module.consts.get(cid) {
                    Some(ConstView::String(sym)) => {
                        const_flags[idx] = sym_flags.get(sym.index()).copied().unwrap_or(0);
                        const_state[idx] = 2;
                    }
                    Some(ConstView::MethodRef { func, .. }) => {
                        const_flags[idx] = fn_hint_flags.get(func.index()).copied().unwrap_or(0);
                        const_state[idx] = 2;
                    }
                    Some(cv) if cv.is_composite() => {
                        cstack.push((cid, true));
                        cv.for_each_child(|child| {
                            let cidx = child.index();
                            if cidx < n_consts && const_state[cidx] == 0 {
                                cstack.push((child, false));
                            }
                        });
                    }
                    _ => {
                        const_state[idx] = 2;
                    }
                }
            }
        }

        // 5. Fold module-level & per-record ESM import/export local symbol flags.
        let mut fold_esm_syms = |imports: &[ImportDecl], exports: &[ExportDecl]| {
            for imp in imports {
                let local = match imp {
                    ImportDecl::Regular { local_name, .. }
                    | ImportDecl::Namespace { local_name, .. } => *local_name,
                };
                global_modvar_flags |= sym_flags.get(local.index()).copied().unwrap_or(0);
            }
            for exp in exports {
                if let ExportDecl::Local { local_name, .. } = exp {
                    global_modvar_flags |= sym_flags.get(local_name.index()).copied().unwrap_or(0);
                }
            }
        };
        fold_esm_syms(&module.imports, &module.exports);
        for ci in 0..n_classes {
            if let Some(esm) = module.class_es_module(ClassId::new(ci as u32)) {
                fold_esm_syms(&esm.imports, &esm.exports);
            }
        }

        // 6. Single linear scan over every function's instructions and debug names.
        let mut uses_modvar = vec![false; n_funcs];
        let mut uses_lexvar = vec![false; n_funcs];
        let mut define_class_roots: Vec<FuncId> = Vec::new();
        let mut global_lex_flags = 0u8;

        for (fi, fd) in module.functions.iter().enumerate() {
            let is_dyn = module.func_dialect(fd) == Dialect::DynamicEcma;
            let mut local_f = fn_hint_flags[fi];
            if is_dyn && let Some(dbg) = &fd.debug {
                for &psym in &dbg.param_names {
                    local_f |= sym_flags.get(psym.index()).copied().unwrap_or(0);
                }
                for ln in &dbg.local_names {
                    local_f |= sym_flags.get(ln.name.index()).copied().unwrap_or(0);
                }
            }

            let mut saw_define_class = false;
            for &bid in &fd.blocks {
                let Some(blk) = module.block(bid) else {
                    continue;
                };
                for &iid in &blk.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::DefineClass(_) => {
                            saw_define_class = true;
                        }
                        Op::LoadModuleVar { .. }
                        | Op::StoreModuleVar { .. }
                        | Op::GetModuleNamespace { .. } => {
                            uses_modvar[fi] = true;
                        }
                        Op::GetLexVar { .. } | Op::PutLexVar { .. } => {
                            uses_lexvar[fi] = true;
                        }
                        Op::NewLexEnvWithName { scope_names, .. } => {
                            global_lex_flags |=
                                const_flags.get(scope_names.index()).copied().unwrap_or(0);
                        }
                        Op::CreatePrivateNames { names, .. } => {
                            global_lex_flags |=
                                const_flags.get(names.index()).copied().unwrap_or(0);
                        }
                        Op::ThrowUndefinedIfHoleWithName { name, .. } => {
                            global_modvar_flags |=
                                sym_flags.get(name.index()).copied().unwrap_or(0);
                        }
                        Op::ThrowUndefinedIfHole { name, .. } => {
                            match module.value(*name).map(|v| v.def) {
                                Some(ValueDef::Const(cid)) => {
                                    global_modvar_flags |=
                                        const_flags.get(cid.index()).copied().unwrap_or(0);
                                }
                                Some(ValueDef::Inst(def_iid)) => {
                                    if let Some(Op::LoadConst(cid)) =
                                        module.inst(def_iid).map(|i| &i.op)
                                    {
                                        global_modvar_flags |=
                                            const_flags.get(cid.index()).copied().unwrap_or(0);
                                    }
                                }
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                    if is_dyn {
                        inst.op.for_each_sym(|sym| {
                            local_f |= sym_flags.get(sym.index()).copied().unwrap_or(0);
                        });
                        inst.op.for_each_const_id(|cid| {
                            local_f |= const_flags.get(cid.index()).copied().unwrap_or(0);
                        });
                        inst.op.for_each_func_id(|child| {
                            local_f |= fn_hint_flags.get(child.index()).copied().unwrap_or(0);
                        });
                        inst.op.for_each_operand(|v| {
                            if let Some(ValueDef::Const(cid)) = module.value(v).map(|vd| vd.def) {
                                local_f |= const_flags.get(cid.index()).copied().unwrap_or(0);
                            }
                        });
                    }
                }
            }
            if is_dyn {
                func_flags[fi] |= local_f;
                if saw_define_class {
                    func_flags[fi] |= FLAG_HAS_DEFINE_CLASS | FLAG_SUBTREE_HAS_DEFINE_CLASS;
                    define_class_roots.push(FuncId::new(fi as u32));
                }
            }
        }

        // 7. Propagate `FLAG_SUBTREE_HAS_DEFINE_CLASS` up child -> parent edges
        //    only when the module actually contains `Op::DefineClass`.
        //    Treat `ConstId` as a bipartite hub (`parents_of_const` + `consts_of_method`)
        //    so `N` parent functions sharing an `N`-method constant run in
        //    `O(N + |ConstMethodIndex|)` time and memory rather than `O(N^2)`.
        if !define_class_roots.is_empty() {
            let const_methods = ConstMethodIndex::build(&module.consts);
            let mut parents_of: Vec<Vec<FuncId>> = vec![Vec::new(); n_funcs];
            let mut parents_of_const: Vec<Vec<FuncId>> = vec![Vec::new(); n_consts];
            let mut cid_seen_stamp = vec![0u32; n_consts];
            let mut child_seen_stamp = vec![0u32; n_funcs];
            for (fi, fd) in module.functions.iter().enumerate() {
                if module.func_dialect(fd) != Dialect::DynamicEcma {
                    continue;
                }
                let p = FuncId::new(fi as u32);
                let stamp = (fi as u32).saturating_add(1);
                let mut record_child = |child: FuncId| {
                    if let Some(st) = child_seen_stamp.get_mut(child.index())
                        && *st != stamp
                    {
                        *st = stamp;
                        if let Some(list) = parents_of.get_mut(child.index()) {
                            list.push(p);
                        }
                    }
                };
                for &bid in &fd.blocks {
                    let Some(blk) = module.block(bid) else {
                        continue;
                    };
                    for &iid in &blk.insts {
                        let Some(inst) = module.inst(iid) else {
                            continue;
                        };
                        inst.op.for_each_func_id(&mut record_child);
                        let mut record_cid = |cid: ConstId| {
                            if let Some(cst) = cid_seen_stamp.get_mut(cid.index())
                                && *cst != stamp
                            {
                                *cst = stamp;
                                if const_methods.contains_method_ref(cid)
                                    && let Some(list) = parents_of_const.get_mut(cid.index())
                                {
                                    list.push(p);
                                }
                            }
                        };
                        inst.op.for_each_const_id(&mut record_cid);
                        inst.op.for_each_operand(|v| {
                            if let Some(ValueDef::Const(cid)) = module.value(v).map(|vd| vd.def) {
                                record_cid(cid);
                            }
                        });
                    }
                }
            }
            let mut consts_of_method: Vec<Vec<ConstId>> = vec![Vec::new(); n_funcs];
            for (ci, plist) in parents_of_const.iter().enumerate() {
                if plist.is_empty() {
                    continue;
                }
                let cid = ConstId::new(ci as u32);
                for &mf in const_methods.get(cid) {
                    if let Some(list) = consts_of_method.get_mut(mf.index()) {
                        list.push(cid);
                    }
                }
            }
            let mut const_visited = vec![false; n_consts];
            let mut work = define_class_roots;
            while let Some(cur) = work.pop() {
                if let Some(plist) = parents_of.get(cur.index()) {
                    for &p in plist {
                        if let Some(slot) = func_flags.get_mut(p.index())
                            && (*slot & FLAG_SUBTREE_HAS_DEFINE_CLASS) == 0
                        {
                            *slot |= FLAG_SUBTREE_HAS_DEFINE_CLASS;
                            work.push(p);
                        }
                    }
                }
                if let Some(clist) = consts_of_method.get(cur.index()) {
                    for &cid in clist {
                        if let Some(vis) = const_visited.get_mut(cid.index())
                            && !*vis
                        {
                            *vis = true;
                            if let Some(plist) = parents_of_const.get(cid.index()) {
                                for &p in plist {
                                    if let Some(slot) = func_flags.get_mut(p.index())
                                        && (*slot & FLAG_SUBTREE_HAS_DEFINE_CLASS) == 0
                                    {
                                        *slot |= FLAG_SUBTREE_HAS_DEFINE_CLASS;
                                        work.push(p);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 8. Finalize per-function capability flags and pack CSR `class_cand_funcs`.
        let mut class_counts = vec![0u32; n_classes];
        let mut total_cands = 0usize;
        for (fi, fd) in module.functions.iter().enumerate() {
            if module.func_dialect(fd) != Dialect::DynamicEcma {
                func_flags[fi] = 0;
                continue;
            }
            let mut f = func_flags[fi];
            if uses_modvar[fi] {
                f |= global_modvar_flags;
            }
            if uses_lexvar[fi] {
                f |= global_lex_flags;
            }
            if !func_has_zero_visible_formal_params(module, fd) {
                f &= !FLAG_MAY_PURE_STYLES;
            }
            func_flags[fi] = f;
            if !fd.role.is_module_init()
                && (f & FLAG_TOP_ARKUI_MASK) != 0
                && let Some(cnt) = class_counts.get_mut(fd.class_id.index())
            {
                *cnt = cnt.saturating_add(1);
                total_cands = total_cands.saturating_add(1);
            }
        }

        let mut class_cand_offs = vec![0u32; n_classes.saturating_add(1)];
        let mut running = 0u32;
        for ci in 0..n_classes {
            class_cand_offs[ci] = running;
            running = running.saturating_add(class_counts[ci]);
        }
        class_cand_offs[n_classes] = running;

        let mut write_pos = class_cand_offs[..n_classes].to_vec();
        let mut class_cand_funcs = vec![FuncId::new(0); total_cands];
        for (fi, fd) in module.functions.iter().enumerate() {
            if !fd.role.is_module_init()
                && (func_flags[fi] & FLAG_TOP_ARKUI_MASK) != 0
                && let Some(cursor) = write_pos.get_mut(fd.class_id.index())
            {
                let dst = *cursor as usize;
                if let Some(slot) = class_cand_funcs.get_mut(dst) {
                    *slot = FuncId::new(fi as u32);
                }
                *cursor = cursor.saturating_add(1);
            }
        }

        Self {
            func_ir_flags: func_flags.into_boxed_slice(),
            class_cand_offs: class_cand_offs.into_boxed_slice(),
            class_cand_funcs: class_cand_funcs.into_boxed_slice(),
        }
    }

    /// Approximate heap memory footprint of this scan payload (including its
    /// enclosing `Arc` header) in bytes using 32-bit-safe `u64` saturating arithmetic.
    #[must_use]
    pub(super) fn approx_heap_bytes(&self) -> u64 {
        let arc_box_bytes = ((2 * std::mem::size_of::<usize>()) as u64)
            .saturating_add(std::mem::size_of::<Self>() as u64);
        let flags_bytes =
            (self.func_ir_flags.len() as u64).saturating_mul(std::mem::size_of::<u8>() as u64);
        let offs_bytes =
            (self.class_cand_offs.len() as u64).saturating_mul(std::mem::size_of::<u32>() as u64);
        let cands_bytes = (self.class_cand_funcs.len() as u64)
            .saturating_mul(std::mem::size_of::<FuncId>() as u64);
        arc_box_bytes
            .saturating_add(flags_bytes)
            .saturating_add(offs_bytes)
            .saturating_add(cands_bytes)
    }

    /// Return the conservative capability bitmask for `func` (`0` when out of bounds).
    #[inline]
    #[must_use]
    pub(super) fn flags_of(&self, func: FuncId) -> u8 {
        self.func_ir_flags.get(func.index()).copied().unwrap_or(0)
    }

    /// Return the pre-filtered candidate top-level ArkUI functions in `cid` in
    /// strictly ascending [`FuncId`] order (`&[]` on non-ArkUI records).
    #[inline]
    #[must_use]
    pub(super) fn candidate_top_funcs(&self, cid: ClassId) -> &[FuncId] {
        let idx = cid.index();
        let Some(&start) = self.class_cand_offs.get(idx) else {
            return &[];
        };
        let Some(&end) = self.class_cand_offs.get(idx.saturating_add(1)) else {
            return &[];
        };
        let s = start as usize;
        let e = (end as usize).max(s);
        self.class_cand_funcs.get(s..e).unwrap_or(&[])
    }
}

#[inline]
pub(super) fn arkui_scan_of<'a>(em: &'a Emitter<'_>) -> Option<&'a ArkUiModuleScan> {
    em.extension_module_scan()
        .and_then(|s| s.downcast_ref::<ArkUiModuleScan>())
}

// ── Non-Cloning `MainBodyOverlay` over `ClassDecoratorPlan` ──────────────────

#[inline]
#[must_use]
pub(super) fn effective_leaf_from_parts<'a>(
    dec_plan: &ClassDecoratorPlan,
    leaf_overrides: &'a BTreeMap<Vec<usize>, BTreeMap<usize, Leaf>>,
    stmts_path: &[usize],
    in_decoratable: bool,
    li: usize,
    raw_leaf: &'a Leaf,
) -> Option<&'a Leaf> {
    if dec_plan.is_consumed_leaf_at(stmts_path, li) {
        return None;
    }
    if in_decoratable && is_dead_helper_leaf(raw_leaf, dec_plan) {
        return None;
    }
    if !leaf_overrides.is_empty()
        && let Some(ov) = leaf_overrides.get(stmts_path).and_then(|m| m.get(&li))
    {
        return Some(ov);
    }
    Some(raw_leaf)
}

/// Non-cloning decorator & single-leaf class-promotion overlay over `&[SNode]`.
#[derive(Clone, Debug, Default)]
pub(super) struct MainBodyOverlay {
    pub(super) dec_plan: ClassDecoratorPlan,
    pub(super) leaf_overrides: BTreeMap<Vec<usize>, BTreeMap<usize, Leaf>>,
}

#[inline]
pub(super) fn is_dead_helper_leaf(leaf: &Leaf, dec_plan: &ClassDecoratorPlan) -> bool {
    match leaf {
        Leaf::Decl { name, .. } | Leaf::Raw(Stmt::Declare { name, .. }) => {
            dec_plan.is_dead_helper(name)
        }
        _ => false,
    }
}

fn extract_store_to_binding(leaf: &Leaf) -> Option<(String, &Expr)> {
    match leaf {
        Leaf::Assign { target, value } => Some((sanitize(target), value)),
        Leaf::Raw(
            Stmt::LexStore { name, value, .. }
            | Stmt::ModuleStore { name, value, .. }
            | Stmt::GlobalStore { name, value, .. },
        ) => Some((sanitize(name), value)),
        Leaf::Raw(Stmt::Declare { name, value, .. })
        | Leaf::Decl {
            name,
            value: Some(value),
            ..
        } => Some((sanitize(name), value)),
        _ => None,
    }
}

fn set_store_binding_rhs(leaf: &mut Leaf, new_rhs: Expr) {
    match leaf {
        Leaf::Decl { value, .. } => *value = Some(new_rhs),
        Leaf::Assign { value, .. } => *value = new_rhs,
        Leaf::Raw(
            Stmt::Declare { value, .. }
            | Stmt::LexStore { value, .. }
            | Stmt::ModuleStore { value, .. }
            | Stmt::GlobalStore { value, .. },
        ) => *value = new_rhs,
        _ => {}
    }
}

fn ident_or_temp_sanitized(e: &Expr) -> Option<std::borrow::Cow<'_, str>> {
    match e {
        Expr::Ident(n) | Expr::Temp { name: n, .. } => Some(sanitize_cow(n)),
        _ => None,
    }
}

fn is_member_call(callee: &Expr, this_expr: &Expr) -> bool {
    match callee {
        Expr::PropName { object, .. }
        | Expr::PropIndex { object, .. }
        | Expr::PropDyn { object, .. } => object.as_ref() == this_expr,
        _ => false,
    }
}

impl MainBodyOverlay {
    /// Construct a non-cloning [`MainBodyOverlay`] from `dec_plan` over `raw_body`,
    /// recording any single-root lexical class promotions without cloning `raw_body`.
    #[must_use]
    pub(super) fn from_dec_plan(raw_body: &[SNode], dec_plan: ClassDecoratorPlan) -> Self {
        let mut overlay = Self {
            dec_plan,
            leaf_overrides: BTreeMap::new(),
        };
        if !overlay.dec_plan.classes.is_empty() {
            overlay.apply_promote_single_root_lex_classes(raw_body);
        }
        overlay
    }

    #[inline]
    pub(super) fn set_leaf_override(&mut self, stmts_path: &[usize], li: usize, new_leaf: Leaf) {
        if let Some(map) = self.leaf_overrides.get_mut(stmts_path) {
            map.insert(li, new_leaf);
        } else {
            self.leaf_overrides
                .insert(stmts_path.to_vec(), BTreeMap::from([(li, new_leaf)]));
        }
    }

    /// Return the surviving [`Leaf`] at `(stmts_path, li)`, or `None` if elided
    /// by `dec_plan` (`consumed_leaves` or `dead_helpers`).
    #[inline]
    #[must_use]
    pub(super) fn effective_leaf_at<'a>(
        &'a self,
        stmts_path: &[usize],
        in_decoratable: bool,
        li: usize,
        raw_leaf: &'a Leaf,
    ) -> Option<&'a Leaf> {
        effective_leaf_from_parts(
            &self.dec_plan,
            &self.leaf_overrides,
            stmts_path,
            in_decoratable,
            li,
            raw_leaf,
        )
    }

    /// Whether `node` at `(parent_path, idx)` was consumed or became an empty
    /// `SNode::Stmts` run under this overlay.
    #[must_use]
    pub(super) fn node_is_elided(
        &self,
        parent_path: &[usize],
        in_decoratable: bool,
        idx: usize,
        node: &SNode,
    ) -> bool {
        if in_decoratable && self.dec_plan.is_consumed_node_at(parent_path, idx) {
            return true;
        }
        if let SNode::Stmts(leaves) = node {
            if leaves.is_empty() {
                return true;
            }
            let mut stmts_path = Vec::with_capacity(parent_path.len() + 1);
            stmts_path.extend_from_slice(parent_path);
            stmts_path.push(idx);
            return !(0..leaves.len()).any(|li| {
                self.effective_leaf_at(&stmts_path, in_decoratable, li, &leaves[li])
                    .is_some()
            });
        }
        false
    }

    /// Whether `seq` at `parent_path` contains any consumed node, consumed leaf,
    /// dead helper declaration, empty `SNode::Stmts`, or leaf override anywhere
    /// inside its subtree.
    #[must_use]
    pub(super) fn seq_has_edits(
        &self,
        parent_path: &[usize],
        in_decoratable: bool,
        seq: &[SNode],
    ) -> bool {
        enum EditWalkStep<'a> {
            ContinueSeq {
                seq: &'a [SNode],
                next_idx: usize,
                in_dec: bool,
            },
            EnterSeq {
                seg_a: usize,
                seg_b: Option<usize>,
                seq: &'a [SNode],
                in_dec: bool,
            },
            PopPath(usize),
        }

        let mut cur_path: Vec<usize> = parent_path.to_vec();
        let mut stack: Vec<EditWalkStep<'_>> = vec![EditWalkStep::ContinueSeq {
            seq,
            next_idx: 0,
            in_dec: in_decoratable,
        }];
        while let Some(step) = stack.pop() {
            match step {
                EditWalkStep::PopPath(len) => cur_path.truncate(len),
                EditWalkStep::EnterSeq {
                    seg_a,
                    seg_b,
                    seq: sub_seq,
                    in_dec,
                } => {
                    let saved = cur_path.len();
                    cur_path.push(seg_a);
                    if let Some(b) = seg_b {
                        cur_path.push(b);
                    }
                    stack.push(EditWalkStep::PopPath(saved));
                    stack.push(EditWalkStep::ContinueSeq {
                        seq: sub_seq,
                        next_idx: 0,
                        in_dec,
                    });
                }
                EditWalkStep::ContinueSeq {
                    seq: cur_seq,
                    mut next_idx,
                    in_dec,
                } => {
                    while next_idx < cur_seq.len() {
                        let idx = next_idx;
                        next_idx += 1;
                        if in_dec && self.dec_plan.is_consumed_node_at(&cur_path, idx) {
                            return true;
                        }
                        match &cur_seq[idx] {
                            SNode::Stmts(leaves) => {
                                if leaves.is_empty() {
                                    return true;
                                }
                                cur_path.push(idx);
                                let has_edit = (!self.leaf_overrides.is_empty()
                                    && self.leaf_overrides.contains_key(&cur_path))
                                    || leaves.iter().enumerate().any(|(li, l)| {
                                        self.dec_plan.is_consumed_leaf_at(&cur_path, li)
                                            || (in_dec && is_dead_helper_leaf(l, &self.dec_plan))
                                    });
                                cur_path.pop();
                                if has_edit {
                                    return true;
                                }
                            }
                            SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                                if next_idx < cur_seq.len() {
                                    stack.push(EditWalkStep::ContinueSeq {
                                        seq: cur_seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                stack.push(EditWalkStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: None,
                                    seq: b,
                                    in_dec,
                                });
                                break;
                            }
                            SNode::Try {
                                body,
                                catches,
                                finally,
                                ..
                            } => {
                                if next_idx < cur_seq.len() {
                                    stack.push(EditWalkStep::ContinueSeq {
                                        seq: cur_seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                if let Some(fin) = finally {
                                    stack.push(EditWalkStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(1 + catches.len()),
                                        seq: fin,
                                        in_dec,
                                    });
                                }
                                for (ci, c) in catches.iter().enumerate().rev() {
                                    stack.push(EditWalkStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(1 + ci),
                                        seq: &c.body,
                                        in_dec,
                                    });
                                }
                                stack.push(EditWalkStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(0),
                                    seq: body,
                                    in_dec,
                                });
                                break;
                            }
                            SNode::If {
                                then, otherwise, ..
                            } => {
                                if !self.leaf_overrides.is_empty() {
                                    if next_idx < cur_seq.len() {
                                        stack.push(EditWalkStep::ContinueSeq {
                                            seq: cur_seq,
                                            next_idx,
                                            in_dec,
                                        });
                                    }
                                    stack.push(EditWalkStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(1),
                                        seq: otherwise,
                                        in_dec: false,
                                    });
                                    stack.push(EditWalkStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(0),
                                        seq: then,
                                        in_dec: false,
                                    });
                                    break;
                                }
                            }
                            SNode::While { body: b, .. }
                            | SNode::DoWhile { body: b, .. }
                            | SNode::ForOf { body: b, .. }
                            | SNode::ForIn { body: b, .. } => {
                                if !self.leaf_overrides.is_empty() {
                                    if next_idx < cur_seq.len() {
                                        stack.push(EditWalkStep::ContinueSeq {
                                            seq: cur_seq,
                                            next_idx,
                                            in_dec,
                                        });
                                    }
                                    stack.push(EditWalkStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(0),
                                        seq: b,
                                        in_dec: false,
                                    });
                                    break;
                                }
                            }
                            SNode::Switch { cases, .. } => {
                                if !self.leaf_overrides.is_empty() && !cases.is_empty() {
                                    if next_idx < cur_seq.len() {
                                        stack.push(EditWalkStep::ContinueSeq {
                                            seq: cur_seq,
                                            next_idx,
                                            in_dec,
                                        });
                                    }
                                    for (ci, c) in cases.iter().enumerate().rev() {
                                        stack.push(EditWalkStep::EnterSeq {
                                            seg_a: idx,
                                            seg_b: Some(ci),
                                            seq: &c.body,
                                            in_dec: false,
                                        });
                                    }
                                    break;
                                }
                            }
                            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                        }
                    }
                }
            }
        }
        false
    }

    /// Whether the single `node` at `(parent_path, idx)` contains any overlay edit.
    #[must_use]
    pub(super) fn subtree_has_edits(
        &self,
        parent_path: &[usize],
        in_decoratable: bool,
        idx: usize,
        node: &SNode,
    ) -> bool {
        if in_decoratable && self.dec_plan.is_consumed_node_at(parent_path, idx) {
            return true;
        }
        match node {
            SNode::Stmts(leaves) => {
                if leaves.is_empty() {
                    return true;
                }
                let mut sp = Vec::with_capacity(parent_path.len() + 1);
                sp.extend_from_slice(parent_path);
                sp.push(idx);
                if !self.leaf_overrides.is_empty() && self.leaf_overrides.contains_key(&sp) {
                    return true;
                }
                leaves.iter().enumerate().any(|(li, l)| {
                    self.dec_plan.is_consumed_leaf_at(&sp, li)
                        || (in_decoratable && is_dead_helper_leaf(l, &self.dec_plan))
                })
            }
            SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                let mut cp = Vec::with_capacity(parent_path.len() + 1);
                cp.extend_from_slice(parent_path);
                cp.push(idx);
                self.seq_has_edits(&cp, in_decoratable, b)
            }
            SNode::Try {
                body,
                catches,
                finally,
                ..
            } => {
                let mut bp = Vec::with_capacity(parent_path.len() + 2);
                bp.extend_from_slice(parent_path);
                bp.push(idx);
                bp.push(0);
                if self.seq_has_edits(&bp, in_decoratable, body) {
                    return true;
                }
                for (ci, c) in catches.iter().enumerate() {
                    bp.truncate(parent_path.len() + 1);
                    bp.push(1 + ci);
                    if self.seq_has_edits(&bp, in_decoratable, &c.body) {
                        return true;
                    }
                }
                if let Some(fin) = finally {
                    bp.truncate(parent_path.len() + 1);
                    bp.push(1 + catches.len());
                    if self.seq_has_edits(&bp, in_decoratable, fin) {
                        return true;
                    }
                }
                false
            }
            SNode::If {
                then, otherwise, ..
            } => {
                if self.leaf_overrides.is_empty() {
                    return false;
                }
                let mut cp = Vec::with_capacity(parent_path.len() + 2);
                cp.extend_from_slice(parent_path);
                cp.push(idx);
                cp.push(0);
                if self.seq_has_edits(&cp, false, then) {
                    return true;
                }
                cp.truncate(parent_path.len() + 1);
                cp.push(1);
                self.seq_has_edits(&cp, false, otherwise)
            }
            SNode::While { body: b, .. }
            | SNode::DoWhile { body: b, .. }
            | SNode::ForOf { body: b, .. }
            | SNode::ForIn { body: b, .. } => {
                if self.leaf_overrides.is_empty() {
                    return false;
                }
                let mut cp = Vec::with_capacity(parent_path.len() + 2);
                cp.extend_from_slice(parent_path);
                cp.push(idx);
                cp.push(0);
                self.seq_has_edits(&cp, false, b)
            }
            SNode::Switch { cases, .. } => {
                if self.leaf_overrides.is_empty() {
                    return false;
                }
                let mut cp = Vec::with_capacity(parent_path.len() + 2);
                cp.extend_from_slice(parent_path);
                cp.push(idx);
                for (ci, c) in cases.iter().enumerate() {
                    cp.truncate(parent_path.len() + 1);
                    cp.push(ci);
                    if self.seq_has_edits(&cp, false, &c.body) {
                        return true;
                    }
                }
                false
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => false,
        }
    }

    /// Cold-path fallback materializer for an individual subtree (`catch` body,
    /// non-ArkUI `Block`, etc.) that actually contains an overlay edit (`0` recursion).
    #[must_use]
    pub(super) fn materialize_seq(
        &self,
        parent_path: &[usize],
        in_decoratable: bool,
        seq: &[SNode],
    ) -> Vec<SNode> {
        let mut cloned = seq.to_vec();
        for (idx, node) in cloned.iter_mut().enumerate() {
            if in_decoratable && self.dec_plan.is_consumed_node_at(parent_path, idx) {
                *node = SNode::Stmts(Vec::new());
            } else {
                self.apply_single_node_in_place(parent_path, in_decoratable, idx, node);
            }
        }
        cloned.retain(|n| !matches!(n, SNode::Stmts(l) if l.is_empty()));
        cloned
    }

    /// Cold-path fallback materializer for a single `SNode` at `(parent_path, idx)`.
    #[must_use]
    pub(super) fn materialize_node(
        &self,
        parent_path: &[usize],
        in_decoratable: bool,
        idx: usize,
        node: &SNode,
    ) -> Option<SNode> {
        if in_decoratable && self.dec_plan.is_consumed_node_at(parent_path, idx) {
            return None;
        }
        let mut single = vec![node.clone()];
        self.apply_single_node_in_place(parent_path, in_decoratable, idx, &mut single[0]);
        single
            .into_iter()
            .next()
            .filter(|n| !matches!(n, SNode::Stmts(l) if l.is_empty()))
    }

    fn apply_single_node_in_place(
        &self,
        parent_path: &[usize],
        in_decoratable: bool,
        idx: usize,
        root_node: &mut SNode,
    ) {
        enum MutStep<'a> {
            PopPath(usize),
            Node {
                seg: usize,
                node: &'a mut SNode,
                in_dec: bool,
            },
            Seq {
                seg: usize,
                seq: &'a mut Vec<SNode>,
                in_dec: bool,
            },
        }

        let mut cur_path = parent_path.to_vec();
        let mut stack: Vec<MutStep<'_>> = vec![MutStep::Node {
            seg: idx,
            node: root_node,
            in_dec: in_decoratable,
        }];

        while let Some(step) = stack.pop() {
            match step {
                MutStep::PopPath(len) => {
                    cur_path.truncate(len);
                }
                MutStep::Seq { seg, seq, in_dec } => {
                    let base_len = cur_path.len();
                    cur_path.push(seg);
                    stack.push(MutStep::PopPath(base_len));
                    for (i, child) in seq.iter_mut().enumerate().rev() {
                        if in_dec && self.dec_plan.is_consumed_node_at(&cur_path, i) {
                            *child = SNode::Stmts(Vec::new());
                            continue;
                        }
                        stack.push(MutStep::Node {
                            seg: i,
                            node: child,
                            in_dec,
                        });
                    }
                }
                MutStep::Node { seg, node, in_dec } => {
                    let base_len = cur_path.len();
                    cur_path.push(seg);
                    match node {
                        SNode::Stmts(leaves) => {
                            let mut kept = Vec::with_capacity(leaves.len());
                            for (li, raw_l) in std::mem::take(leaves).into_iter().enumerate() {
                                if self.dec_plan.is_consumed_leaf_at(&cur_path, li)
                                    || (in_dec && is_dead_helper_leaf(&raw_l, &self.dec_plan))
                                {
                                    continue;
                                }
                                if let Some(ov) =
                                    self.leaf_overrides.get(&cur_path).and_then(|m| m.get(&li))
                                {
                                    kept.push(ov.clone());
                                } else {
                                    kept.push(raw_l);
                                }
                            }
                            *leaves = kept;
                            cur_path.truncate(base_len);
                        }
                        SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                            stack.push(MutStep::PopPath(base_len));
                            for (i, child) in b.iter_mut().enumerate().rev() {
                                if in_dec && self.dec_plan.is_consumed_node_at(&cur_path, i) {
                                    *child = SNode::Stmts(Vec::new());
                                    continue;
                                }
                                stack.push(MutStep::Node {
                                    seg: i,
                                    node: child,
                                    in_dec,
                                });
                            }
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            stack.push(MutStep::PopPath(base_len));
                            let n_catches = catches.len();
                            if let Some(fin) = finally {
                                stack.push(MutStep::Seq {
                                    seg: 1 + n_catches,
                                    seq: fin,
                                    in_dec,
                                });
                            }
                            for (ci, c) in catches.iter_mut().enumerate().rev() {
                                stack.push(MutStep::Seq {
                                    seg: 1 + ci,
                                    seq: &mut c.body,
                                    in_dec,
                                });
                            }
                            stack.push(MutStep::Seq {
                                seg: 0,
                                seq: body,
                                in_dec,
                            });
                        }
                        SNode::If {
                            then, otherwise, ..
                        } => {
                            stack.push(MutStep::PopPath(base_len));
                            stack.push(MutStep::Seq {
                                seg: 1,
                                seq: otherwise,
                                in_dec: false,
                            });
                            stack.push(MutStep::Seq {
                                seg: 0,
                                seq: then,
                                in_dec: false,
                            });
                        }
                        SNode::While { body: b, .. }
                        | SNode::DoWhile { body: b, .. }
                        | SNode::ForOf { body: b, .. }
                        | SNode::ForIn { body: b, .. } => {
                            stack.push(MutStep::PopPath(base_len));
                            stack.push(MutStep::Seq {
                                seg: 0,
                                seq: b,
                                in_dec: false,
                            });
                        }
                        SNode::Switch { cases, .. } => {
                            stack.push(MutStep::PopPath(base_len));
                            for (ci, c) in cases.iter_mut().enumerate().rev() {
                                stack.push(MutStep::Seq {
                                    seg: ci,
                                    seq: &mut c.body,
                                    in_dec: false,
                                });
                            }
                        }
                        SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {
                            cur_path.truncate(base_len);
                        }
                    }
                }
            }
        }
        // Post-pass to drop empty `SNode::Stmts` across `root_node`.
        let mut clean_stack: Vec<&mut Vec<SNode>> = Vec::new();
        match root_node {
            SNode::Block(b)
            | SNode::Labeled { body: b, .. }
            | SNode::While { body: b, .. }
            | SNode::DoWhile { body: b, .. }
            | SNode::ForOf { body: b, .. }
            | SNode::ForIn { body: b, .. } => clean_stack.push(b),
            SNode::If {
                then, otherwise, ..
            } => {
                clean_stack.push(otherwise);
                clean_stack.push(then);
            }
            SNode::Try {
                body,
                catches,
                finally,
                ..
            } => {
                if let Some(fin) = finally {
                    clean_stack.push(fin);
                }
                for c in catches {
                    clean_stack.push(&mut c.body);
                }
                clean_stack.push(body);
            }
            SNode::Switch { cases, .. } => {
                for c in cases {
                    clean_stack.push(&mut c.body);
                }
            }
            SNode::Stmts(_) | SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
        while let Some(seq) = clean_stack.pop() {
            seq.retain(|n| !matches!(n, SNode::Stmts(l) if l.is_empty()));
            for node in seq.iter_mut() {
                match node {
                    SNode::Block(b)
                    | SNode::Labeled { body: b, .. }
                    | SNode::While { body: b, .. }
                    | SNode::DoWhile { body: b, .. }
                    | SNode::ForOf { body: b, .. }
                    | SNode::ForIn { body: b, .. } => clean_stack.push(b),
                    SNode::If {
                        then, otherwise, ..
                    } => {
                        clean_stack.push(otherwise);
                        clean_stack.push(then);
                    }
                    SNode::Try {
                        body,
                        catches,
                        finally,
                        ..
                    } => {
                        if let Some(fin) = finally {
                            clean_stack.push(fin);
                        }
                        for c in catches {
                            clean_stack.push(&mut c.body);
                        }
                        clean_stack.push(body);
                    }
                    SNode::Switch { cases, .. } => {
                        for c in cases {
                            clean_stack.push(&mut c.body);
                        }
                    }
                    SNode::Stmts(_)
                    | SNode::Break { .. }
                    | SNode::Continue { .. }
                    | SNode::Honest(_) => {}
                }
            }
        }
    }

    /// Non-cloning counterpart of `promote_single_root_lex_classes` in `erek-decompile`.
    fn apply_promote_single_root_lex_classes<'a>(&'a mut self, raw_body: &'a [SNode]) {
        fn record_expr_reads<'b>(
            root: &'b Expr,
            estack: &mut Vec<&'b Expr>,
            rc: &mut BTreeMap<String, usize>,
        ) {
            estack.clear();
            estack.push(root);
            while let Some(cur) = estack.pop() {
                match cur {
                    Expr::Ident(n) | Expr::Temp { name: n, .. } => {
                        let clean = sanitize_cow(n);
                        if let Some(slot) = rc.get_mut(clean.as_ref()) {
                            *slot += 1;
                        } else {
                            rc.insert(clean.into_owned(), 1);
                        }
                    }
                    Expr::Call {
                        callee,
                        this: Some(t),
                        args,
                        kind: CallKind::Direct | CallKind::Dynamic,
                    } if is_member_call(callee, t) => {
                        estack.extend(args.iter());
                        estack.push(callee);
                        continue;
                    }
                    _ => {}
                }
                push_expr_children(cur, estack);
            }
        }

        let mut write_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut read_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut lex_write_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut estack: Vec<&Expr> = Vec::new();

        let note_write = |raw: &str, wc: &mut BTreeMap<String, usize>| {
            let clean = sanitize_cow(raw);
            if let Some(slot) = wc.get_mut(clean.as_ref()) {
                *slot += 1;
            } else {
                wc.insert(clean.into_owned(), 1);
            }
        };

        enum ReadStep<'b> {
            PopPath(usize),
            EnterSeq {
                seg_a: usize,
                seg_b: Option<usize>,
                seq: &'b [SNode],
                in_dec: bool,
            },
            ContinueSeq {
                seq: &'b [SNode],
                next_idx: usize,
                in_dec: bool,
            },
        }

        // Pass 1: Collect post-strip write/read/lex_write counts without cloning `raw_body`
        // or per-branch path vectors (`1` shared `cur_path: Vec<usize>`).
        let mut cur_path: Vec<usize> = Vec::new();
        let mut stack: Vec<ReadStep<'a>> = vec![ReadStep::ContinueSeq {
            seq: raw_body,
            next_idx: 0,
            in_dec: true,
        }];
        while let Some(step) = stack.pop() {
            match step {
                ReadStep::PopPath(len) => {
                    cur_path.truncate(len);
                }
                ReadStep::EnterSeq {
                    seg_a,
                    seg_b,
                    seq,
                    in_dec,
                } => {
                    let saved = cur_path.len();
                    cur_path.push(seg_a);
                    if let Some(b) = seg_b {
                        cur_path.push(b);
                    }
                    stack.push(ReadStep::PopPath(saved));
                    stack.push(ReadStep::ContinueSeq {
                        seq,
                        next_idx: 0,
                        in_dec,
                    });
                }
                ReadStep::ContinueSeq {
                    seq,
                    mut next_idx,
                    in_dec,
                } => {
                    while next_idx < seq.len() {
                        let idx = next_idx;
                        next_idx += 1;
                        if in_dec && self.dec_plan.is_consumed_node_at(&cur_path, idx) {
                            continue;
                        }
                        match &seq[idx] {
                            SNode::Stmts(leaves) => {
                                cur_path.push(idx);
                                for (li, raw_leaf) in leaves.iter().enumerate() {
                                    let Some(l) =
                                        self.effective_leaf_at(&cur_path, in_dec, li, raw_leaf)
                                    else {
                                        continue;
                                    };
                                    match l {
                                        Leaf::Decl { name, .. } => {
                                            note_write(name, &mut write_counts);
                                        }
                                        Leaf::Assign { target, .. } => {
                                            note_write(target, &mut write_counts);
                                        }
                                        Leaf::Destructure { keys, rest, .. } => {
                                            note_write(rest, &mut write_counts);
                                            for (_, t) in keys {
                                                note_write(t, &mut write_counts);
                                            }
                                        }
                                        Leaf::ObjDestructure { keys, .. } => {
                                            for (_, t) in keys {
                                                note_write(t, &mut write_counts);
                                            }
                                        }
                                        Leaf::Raw(s) => match s {
                                            Stmt::LexStore { name, .. } => {
                                                note_write(name, &mut write_counts);
                                                note_write(name, &mut lex_write_counts);
                                            }
                                            Stmt::Declare { name, .. }
                                            | Stmt::ModuleStore { name, .. }
                                            | Stmt::GlobalStore { name, .. }
                                            | Stmt::PhiDecl { name, .. }
                                            | Stmt::CatchBind { name } => {
                                                note_write(name, &mut write_counts);
                                            }
                                            Stmt::PhiAssign { target, .. } => {
                                                note_write(target, &mut write_counts);
                                            }
                                            _ => {}
                                        },
                                    }
                                    for e in leaf_exprs(l) {
                                        record_expr_reads(e, &mut estack, &mut read_counts);
                                    }
                                }
                                cur_path.pop();
                            }
                            SNode::If {
                                cond,
                                then,
                                otherwise,
                            } => {
                                record_expr_reads(cond, &mut estack, &mut read_counts);
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(1),
                                    seq: otherwise,
                                    in_dec: false,
                                });
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(0),
                                    seq: then,
                                    in_dec: false,
                                });
                                break;
                            }
                            SNode::While { cond, body, .. } => {
                                if let Some(c) = cond {
                                    record_expr_reads(c, &mut estack, &mut read_counts);
                                }
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(0),
                                    seq: body,
                                    in_dec: false,
                                });
                                break;
                            }
                            SNode::DoWhile { body, cond, .. } => {
                                record_expr_reads(cond, &mut estack, &mut read_counts);
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(0),
                                    seq: body,
                                    in_dec: false,
                                });
                                break;
                            }
                            SNode::ForOf {
                                binding,
                                iter,
                                body,
                                ..
                            } => {
                                note_write(binding, &mut write_counts);
                                record_expr_reads(iter, &mut estack, &mut read_counts);
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(0),
                                    seq: body,
                                    in_dec: false,
                                });
                                break;
                            }
                            SNode::ForIn {
                                binding, obj, body, ..
                            } => {
                                note_write(binding, &mut write_counts);
                                record_expr_reads(obj, &mut estack, &mut read_counts);
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(0),
                                    seq: body,
                                    in_dec: false,
                                });
                                break;
                            }
                            SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: None,
                                    seq: b,
                                    in_dec,
                                });
                                break;
                            }
                            SNode::Try {
                                body,
                                catches,
                                finally,
                                ..
                            } => {
                                for c in catches {
                                    if let Some(b) = &c.binding {
                                        note_write(b, &mut write_counts);
                                    }
                                }
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                if let Some(fin) = finally {
                                    stack.push(ReadStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(1 + catches.len()),
                                        seq: fin,
                                        in_dec,
                                    });
                                }
                                for (ci, c) in catches.iter().enumerate().rev() {
                                    stack.push(ReadStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(1 + ci),
                                        seq: &c.body,
                                        in_dec,
                                    });
                                }
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(0),
                                    seq: body,
                                    in_dec,
                                });
                                break;
                            }
                            SNode::Switch { disc, cases } => {
                                record_expr_reads(disc, &mut estack, &mut read_counts);
                                for c in cases {
                                    for t in &c.tests {
                                        record_expr_reads(t, &mut estack, &mut read_counts);
                                    }
                                }
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                for (ci, c) in cases.iter().enumerate().rev() {
                                    stack.push(ReadStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(ci),
                                        seq: &c.body,
                                        in_dec: false,
                                    });
                                }
                                break;
                            }
                            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                        }
                    }
                }
            }
        }

        let is_single_use_local_temp = |name: &str| -> bool {
            let clean = sanitize_cow(name);
            write_counts.get(clean.as_ref()) == Some(&1)
                && read_counts.get(clean.as_ref()) == Some(&1)
        };

        // Pass 2a: Fold adjacent surviving `(const tmp = class ..., dst = tmp)` pairs
        // into sparse `leaf_overrides` + `mark_consumed_leaf` (`1` shared `cur_path`, cloning
        // `cur_path` ONLY when recording a matched fold).
        cur_path.clear();
        stack.push(ReadStep::ContinueSeq {
            seq: raw_body,
            next_idx: 0,
            in_dec: true,
        });
        let mut surv: Vec<usize> = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                ReadStep::PopPath(len) => {
                    cur_path.truncate(len);
                }
                ReadStep::EnterSeq {
                    seg_a,
                    seg_b,
                    seq,
                    in_dec,
                } => {
                    let saved = cur_path.len();
                    cur_path.push(seg_a);
                    if let Some(b) = seg_b {
                        cur_path.push(b);
                    }
                    stack.push(ReadStep::PopPath(saved));
                    stack.push(ReadStep::ContinueSeq {
                        seq,
                        next_idx: 0,
                        in_dec,
                    });
                }
                ReadStep::ContinueSeq {
                    seq,
                    mut next_idx,
                    in_dec,
                } => {
                    while next_idx < seq.len() {
                        let idx = next_idx;
                        next_idx += 1;
                        if in_dec && self.dec_plan.is_consumed_node_at(&cur_path, idx) {
                            continue;
                        }
                        match &seq[idx] {
                            SNode::Stmts(leaves) => {
                                cur_path.push(idx);
                                surv.clear();
                                for (li, raw_l) in leaves.iter().enumerate() {
                                    if self
                                        .effective_leaf_at(&cur_path, in_dec, li, raw_l)
                                        .is_some()
                                    {
                                        surv.push(li);
                                    }
                                }
                                let mut k = 0usize;
                                while k + 1 < surv.len() {
                                    let i_left = surv[k];
                                    let i_right = surv[k + 1];
                                    let fold_action = {
                                        let left_l = self
                                            .effective_leaf_at(
                                                &cur_path,
                                                in_dec,
                                                i_left,
                                                &leaves[i_left],
                                            )
                                            .unwrap_or(&leaves[i_left]);
                                        let right_l = self
                                            .effective_leaf_at(
                                                &cur_path,
                                                in_dec,
                                                i_right,
                                                &leaves[i_right],
                                            )
                                            .unwrap_or(&leaves[i_right]);
                                        match left_l {
                                            Leaf::Raw(Stmt::Declare {
                                                name: tmp_cls,
                                                mutable: false,
                                                value: cls_val @ Expr::Class { .. },
                                                ..
                                            }) if is_single_use_local_temp(tmp_cls) => {
                                                extract_store_to_binding(right_l).and_then(
                                                    |(dst, rhs)| {
                                                        let tmp_clean = sanitize_cow(tmp_cls);
                                                        (self.dec_plan.classes.contains_key(&dst)
                                                            && ident_or_temp_sanitized(rhs)
                                                                .as_deref()
                                                                == Some(tmp_clean.as_ref()))
                                                        .then(|| {
                                                            (dst, cls_val.clone(), right_l.clone())
                                                        })
                                                    },
                                                )
                                            }
                                            _ => None,
                                        }
                                    };
                                    if let Some((dst_name, mut cls_expr, mut new_right)) =
                                        fold_action
                                    {
                                        if let Expr::Class { name, .. } = &mut cls_expr {
                                            *name = dst_name;
                                        }
                                        set_store_binding_rhs(&mut new_right, cls_expr);
                                        self.dec_plan.mark_consumed_leaf(cur_path.clone(), i_left);
                                        self.set_leaf_override(&cur_path, i_right, new_right);
                                    }
                                    k += 1;
                                }
                                cur_path.pop();
                            }
                            SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: None,
                                    seq: b,
                                    in_dec,
                                });
                                break;
                            }
                            SNode::Try {
                                body,
                                catches,
                                finally,
                                ..
                            } => {
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                if let Some(fin) = finally {
                                    stack.push(ReadStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(1 + catches.len()),
                                        seq: fin,
                                        in_dec,
                                    });
                                }
                                for (ci, c) in catches.iter().enumerate().rev() {
                                    stack.push(ReadStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(1 + ci),
                                        seq: &c.body,
                                        in_dec,
                                    });
                                }
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(0),
                                    seq: body,
                                    in_dec,
                                });
                                break;
                            }
                            SNode::If {
                                then, otherwise, ..
                            } => {
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(1),
                                    seq: otherwise,
                                    in_dec: false,
                                });
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(0),
                                    seq: then,
                                    in_dec: false,
                                });
                                break;
                            }
                            SNode::While { body: b, .. }
                            | SNode::DoWhile { body: b, .. }
                            | SNode::ForOf { body: b, .. }
                            | SNode::ForIn { body: b, .. } => {
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                stack.push(ReadStep::EnterSeq {
                                    seg_a: idx,
                                    seg_b: Some(0),
                                    seq: b,
                                    in_dec: false,
                                });
                                break;
                            }
                            SNode::Switch { cases, .. } => {
                                if next_idx < seq.len() {
                                    stack.push(ReadStep::ContinueSeq {
                                        seq,
                                        next_idx,
                                        in_dec,
                                    });
                                }
                                for (ci, c) in cases.iter().enumerate().rev() {
                                    stack.push(ReadStep::EnterSeq {
                                        seg_a: idx,
                                        seg_b: Some(ci),
                                        seq: &c.body,
                                        in_dec: false,
                                    });
                                }
                                break;
                            }
                            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                        }
                    }
                }
            }
        }

        // Pass 2b: Promote root-level single-write `LexStore { level: 0, own: true, value: Class }`
        // into `Leaf::Decl { mutable: true }`.
        for (root_idx, node) in raw_body.iter().enumerate() {
            if self.dec_plan.is_consumed_node_at(&[], root_idx) {
                continue;
            }
            let SNode::Stmts(leaves) = node else {
                continue;
            };
            let root_sp = [root_idx];
            for (li, raw_l) in leaves.iter().enumerate() {
                let promoted = self.effective_leaf_at(&root_sp, true, li, raw_l).and_then(
                    |eff_l| match eff_l {
                        Leaf::Raw(Stmt::LexStore {
                            level: 0,
                            own: true,
                            name,
                            value,
                            ..
                        }) if matches!(value, Expr::Class { .. }) => {
                            let clean = sanitize_cow(name);
                            (self.dec_plan.classes.contains_key(clean.as_ref())
                                && lex_write_counts.get(clean.as_ref()).copied() == Some(1))
                            .then(|| Leaf::Decl {
                                name: clean.into_owned(),
                                mutable: true,
                                value: Some(value.clone()),
                            })
                        }
                        _ => None,
                    },
                );
                if let Some(decl_leaf) = promoted {
                    self.set_leaf_override(&root_sp, li, decl_leaf);
                }
            }
        }
    }
}

/// Walk surviving [`Leaf`] nodes of `nodes` under `overlay` in exact pre-order
/// across `Root`, `Block`, `Labeled`, `If`, and `Try` (`0` recursion, `1` reusable path vector).
pub(super) fn walk_leaves_with_overlay(
    nodes: &[SNode],
    overlay: &MainBodyOverlay,
    f: &mut impl FnMut(&Leaf),
) {
    enum Step<'a> {
        Enter {
            base_len: usize,
            seg_a: usize,
            seg_b: Option<usize>,
            seq: &'a [SNode],
            in_dec: bool,
        },
        Seq {
            seq: &'a [SNode],
            idx: usize,
            in_dec: bool,
            pop_len: usize,
        },
    }

    let mut path: Vec<usize> = Vec::new();
    let mut stack = vec![Step::Seq {
        seq: nodes,
        idx: 0,
        in_dec: true,
        pop_len: 0,
    }];

    while let Some(top) = stack.pop() {
        match top {
            Step::Enter {
                base_len,
                seg_a,
                seg_b,
                seq,
                in_dec,
            } => {
                path.truncate(base_len);
                path.push(seg_a);
                if let Some(b) = seg_b {
                    path.push(b);
                }
                stack.push(Step::Seq {
                    seq,
                    idx: 0,
                    in_dec,
                    pop_len: base_len,
                });
            }
            Step::Seq {
                seq,
                mut idx,
                in_dec,
                pop_len,
            } => {
                let mut pushed_child = false;
                while idx < seq.len() {
                    let cur_idx = idx;
                    idx += 1;
                    if in_dec && overlay.dec_plan.is_consumed_node_at(&path, cur_idx) {
                        continue;
                    }
                    let node = &seq[cur_idx];
                    match node {
                        SNode::Stmts(leaves) => {
                            let saved = path.len();
                            path.push(cur_idx);
                            for (li, raw_l) in leaves.iter().enumerate() {
                                if let Some(eff_l) =
                                    overlay.effective_leaf_at(&path, in_dec, li, raw_l)
                                {
                                    f(eff_l);
                                }
                            }
                            path.truncate(saved);
                        }
                        SNode::Block(body) | SNode::Labeled { body, .. } => {
                            let saved = path.len();
                            stack.push(Step::Seq {
                                seq,
                                idx,
                                in_dec,
                                pop_len,
                            });
                            stack.push(Step::Enter {
                                base_len: saved,
                                seg_a: cur_idx,
                                seg_b: None,
                                seq: body,
                                in_dec,
                            });
                            pushed_child = true;
                            break;
                        }
                        SNode::If {
                            then, otherwise, ..
                        } => {
                            let saved = path.len();
                            stack.push(Step::Seq {
                                seq,
                                idx,
                                in_dec,
                                pop_len,
                            });
                            stack.push(Step::Enter {
                                base_len: saved,
                                seg_a: cur_idx,
                                seg_b: Some(1),
                                seq: otherwise,
                                in_dec: false,
                            });
                            stack.push(Step::Enter {
                                base_len: saved,
                                seg_a: cur_idx,
                                seg_b: Some(0),
                                seq: then,
                                in_dec: false,
                            });
                            pushed_child = true;
                            break;
                        }
                        SNode::Try {
                            body,
                            catches,
                            finally,
                            ..
                        } => {
                            let saved = path.len();
                            stack.push(Step::Seq {
                                seq,
                                idx,
                                in_dec,
                                pop_len,
                            });
                            if let Some(fin) = finally {
                                stack.push(Step::Enter {
                                    base_len: saved,
                                    seg_a: cur_idx,
                                    seg_b: Some(1 + catches.len()),
                                    seq: fin,
                                    in_dec,
                                });
                            }
                            for (ci, c) in catches.iter().enumerate().rev() {
                                stack.push(Step::Enter {
                                    base_len: saved,
                                    seg_a: cur_idx,
                                    seg_b: Some(1 + ci),
                                    seq: &c.body,
                                    in_dec,
                                });
                            }
                            stack.push(Step::Enter {
                                base_len: saved,
                                seg_a: cur_idx,
                                seg_b: Some(0),
                                seq: body,
                                in_dec,
                            });
                            pushed_child = true;
                            break;
                        }
                        _ => {}
                    }
                }
                if !pushed_child {
                    path.truncate(pop_len);
                }
            }
        }
    }
}

/// Non-cloning counterpart of [`super::fields::collect_const_bindings`] reading
/// surviving [`Leaf`]s through `overlay`.
#[must_use]
pub(super) fn collect_const_bindings_with_overlay(
    nodes: &[SNode],
    overlay: &MainBodyOverlay,
) -> BTreeMap<String, Expr> {
    let mut map = BTreeMap::new();
    walk_leaves_with_overlay(nodes, overlay, &mut |l| match l {
        Leaf::Decl {
            name,
            mutable,
            value: Some(v),
        } => {
            bind_in_const_map(name, *mutable, v, &mut map);
        }
        Leaf::Assign { target, value } => {
            bind_in_const_map(target, true, value, &mut map);
        }
        Leaf::ObjDestructure { keys, obj, .. } => {
            for (k, target) in keys {
                if !super::fields::expr_mentions_ident(obj, target) {
                    map.entry(target.clone()).or_insert_with(|| Expr::PropName {
                        object: Box::new(obj.clone()),
                        name: k.clone(),
                        dot_legal: erek_decompile::sugar::is_legal_ident(k),
                    });
                }
            }
        }
        Leaf::Raw(Stmt::Declare {
            name,
            mutable,
            value,
            ..
        }) => {
            bind_in_const_map(name, *mutable, value, &mut map);
        }
        Leaf::Raw(
            Stmt::LexStore { name, value, .. }
            | Stmt::ModuleStore { name, value, .. }
            | Stmt::GlobalStore { name, value, .. },
        ) => {
            bind_in_const_map(name, true, value, &mut map);
        }
        _ => {}
    });
    map
}

/// Detect whether `nodes` contains any single-argument `require(...)` call or
/// `Expr::DynamicImport` that `--split-modules` `rewrite_split_prepared_func`
/// might rewrite (`0` recursion, `1` reusable expression stack).
#[must_use]
pub(super) fn nodes_have_split_rewrite_site(nodes: &[SNode]) -> bool {
    fn expr_matches<'a>(root: &'a Expr, estack: &mut Vec<&'a Expr>) -> bool {
        estack.clear();
        estack.push(root);
        while let Some(cur) = estack.pop() {
            match cur {
                Expr::Call {
                    callee,
                    this: None,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } if matches!(callee.as_ref(), Expr::Ident(name) if name == "require")
                    && args.len() == 1 =>
                {
                    return true;
                }
                Expr::DynamicImport { .. } => return true,
                _ => {}
            }
            push_expr_children(cur, estack);
        }
        false
    }

    let mut estack: Vec<&Expr> = Vec::new();

    let mut nstack: Vec<&[SNode]> = vec![nodes];
    while let Some(seq) = nstack.pop() {
        for n in seq {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        for e in leaf_exprs(l) {
                            if expr_matches(e, &mut estack) {
                                return true;
                            }
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    if expr_matches(cond, &mut estack) {
                        return true;
                    }
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond
                        && expr_matches(c, &mut estack)
                    {
                        return true;
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    if expr_matches(cond, &mut estack) {
                        return true;
                    }
                    nstack.push(body);
                }
                SNode::ForOf { iter: e, body, .. } | SNode::ForIn { obj: e, body, .. } => {
                    if expr_matches(e, &mut estack) {
                        return true;
                    }
                    nstack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    if expr_matches(disc, &mut estack) {
                        return true;
                    }
                    for c in cases {
                        for t in &c.tests {
                            if expr_matches(t, &mut estack) {
                                return true;
                            }
                        }
                        nstack.push(&c.body);
                    }
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        nstack.push(fin);
                    }
                    for c in catches {
                        nstack.push(&c.body);
                    }
                    nstack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => nstack.push(b),
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    false
}
