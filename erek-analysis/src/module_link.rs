//! Cross-module ES `import` / `export` resolution and multi-`.abc` IR linking (#27 Phase 1).
//!
//! Connects per-record [`erek_ir::module::EsModule`] tables (`imports`,
//! `exports`, `module_requests`) and JSON asset records (`jsonFileContent`)
//! across [`erek_ir::ClassData`] records inside `--merge-abc` bundles (as well
//! as across multi-`.abc` containers merged via [`merge_ir_modules`]).
//!
//! ## Upstream ArkCompiler module-slot invariants
//!
//! Within each record class `C`:
//! 1. [`Op::LoadModuleVar`] with `External` / `SendableExternal` / `Lazy` /
//!    `LazySendable` indexes 0-based into `C`'s [`ImportDecl::Regular`] entries.
//! 2. [`Op::LoadModuleVar`] with `Local` / `SendableLocal` / `SendableClass`
//!    and [`Op::StoreModuleVar`] index 0-based into `C`'s distinct
//!    [`ExportDecl::Local::local_name`] entries in declaration order.
//! 3. [`Op::GetModuleNamespace`] indexes 0-based into `C`'s
//!    [`EsModule::module_requests`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use erek_ir::consts::{Const, ConstPool};
use erek_ir::frame::FrameSlots;
use erek_ir::function::FunctionData;
use erek_ir::id::{BlockId, ClassId, ConstId, FuncId, InstId, ModuleRecordId, Sym, ValueId};
use erek_ir::module::{
    ClassData, ClassRole, Dialect, EsModule, ExportDecl, FuncRole, ImportDecl, Modifiers, Module,
    ModuleRecord, ModuleRecordKind, SourceLang,
};
use erek_ir::op::Op;
use erek_ir::remap::{IdRemapper, remap_module_body};
use erek_ir::symbol::SymbolTable;
use erek_ir::ty::Ty;

fn default_strip_descriptor(raw: &str) -> &str {
    raw.strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(raw)
}

fn default_is_external_sdk(_raw: &str) -> bool {
    false
}

fn default_normalized_bundle_parts(_raw: &str) -> Option<(&str, &str, &str)> {
    None
}

fn default_is_package_path(norm: &str) -> bool {
    norm.starts_with("node_modules/") || norm.contains("/node_modules/")
}

fn default_extract_package_subpath(_norm: &str) -> Option<&str> {
    None
}

fn default_collapse_package_subpath(_subpath: &str) -> Option<String> {
    None
}

/// Pluggable module-specifier framing and bundle-URL policy for [`ModuleLinkTable`] (`ADR-26` §3).
#[derive(Clone, Copy, Debug)]
pub struct SpecifierPolicy {
    /// Strip surrounding class-descriptor framing (defaults to peeling `L...;`).
    pub strip_descriptor: fn(&str) -> &str,
    /// Return `true` when the specifier names an external host/SDK module outside the bundle.
    pub is_external_sdk: fn(&str) -> bool,
    /// Peel container URL prefixes to a logical intra-bundle path (defaults to [`Self::strip_descriptor`]).
    pub peel_logical_path: fn(&str) -> &str,
    /// Decompose normalized multi-bundle specifiers into `(module_name, bundle_name, import_path)` (defaults to `None`).
    pub normalized_bundle_parts: fn(&str) -> Option<(&str, &str, &str)>,
    /// Return `true` when a normalized intra-bundle path resides inside a third-party package directory (defaults to `node_modules/`).
    pub is_package_path: fn(&str) -> bool,
    /// Extract a package-manager subpath from a normalized logical path (defaults to `None`).
    pub extract_package_subpath: fn(&str) -> Option<&str>,
    /// Collapse an intra-package source-root prefix inside a package subpath (defaults to `None`).
    pub collapse_package_subpath: fn(&str) -> Option<String>,
}

impl SpecifierPolicy {
    /// Engine-neutral standard ECMAScript / class-descriptor policy.
    pub const STANDARD: Self = Self {
        strip_descriptor: default_strip_descriptor,
        is_external_sdk: default_is_external_sdk,
        peel_logical_path: default_strip_descriptor,
        normalized_bundle_parts: default_normalized_bundle_parts,
        is_package_path: default_is_package_path,
        extract_package_subpath: default_extract_package_subpath,
        collapse_package_subpath: default_collapse_package_subpath,
    };
}

impl Default for SpecifierPolicy {
    fn default() -> Self {
        Self::STANDARD
    }
}

#[derive(Clone, Debug)]
enum SpecifierPolicyChainRepr {
    Empty,
    Single([SpecifierPolicy; 1]),
    Shared(Arc<[SpecifierPolicy]>),
}

/// Composable ordered chain of [`SpecifierPolicy`] descriptors (`ADR-27`).
///
/// Stores `0` or `1` policy inline without heap allocation and shares `>= 2`
/// policies via `Arc<[SpecifierPolicy]>`.
#[derive(Clone, Debug)]
pub struct SpecifierPolicyChain {
    repr: SpecifierPolicyChainRepr,
}

impl SpecifierPolicyChain {
    /// Single-element chain containing [`SpecifierPolicy::STANDARD`].
    pub const STANDARD: Self = Self::single(SpecifierPolicy::STANDARD);

    const STANDARD_SLICE: &[SpecifierPolicy] = &[SpecifierPolicy::STANDARD];

    /// Construct a single-policy chain inline without heap allocation.
    #[must_use]
    #[inline]
    pub const fn single(policy: SpecifierPolicy) -> Self {
        Self {
            repr: SpecifierPolicyChainRepr::Single([policy]),
        }
    }

    /// Construct a chain from an arbitrary iterator of [`SpecifierPolicy`] entries.
    #[must_use]
    pub fn from_policies<I: IntoIterator<Item = SpecifierPolicy>>(policies: I) -> Self {
        let mut iter = policies.into_iter();
        let Some(first) = iter.next() else {
            return Self {
                repr: SpecifierPolicyChainRepr::Empty,
            };
        };
        let Some(second) = iter.next() else {
            return Self::single(first);
        };
        let mut vec = Vec::with_capacity(2 + iter.size_hint().0);
        vec.push(first);
        vec.push(second);
        vec.extend(iter);
        Self {
            repr: SpecifierPolicyChainRepr::Shared(Arc::from(vec)),
        }
    }

    /// Borrow the ordered slice of [`SpecifierPolicy`] entries in this chain.
    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[SpecifierPolicy] {
        match &self.repr {
            SpecifierPolicyChainRepr::Empty => &[],
            SpecifierPolicyChainRepr::Single(arr) => arr.as_slice(),
            SpecifierPolicyChainRepr::Shared(arc) => arc.as_ref(),
        }
    }

    #[inline]
    fn effective_slice(&self) -> &[SpecifierPolicy] {
        let slice = self.as_slice();
        if slice.is_empty() {
            Self::STANDARD_SLICE
        } else {
            slice
        }
    }

    /// Return a new [`SpecifierPolicyChain`] evaluating `self` followed by `other`.
    #[must_use]
    pub fn concat(&self, other: &Self) -> Self {
        let a = self.as_slice();
        let b = other.as_slice();
        if b.is_empty() {
            return self.clone();
        }
        if a.is_empty() {
            return other.clone();
        }
        let mut out = Vec::with_capacity(a.len() + b.len());
        out.extend_from_slice(a);
        out.extend_from_slice(b);
        Self::from(out)
    }

    /// Strip surrounding class-descriptor framing using the first policy that
    /// transforms `raw`, falling back to the first effective policy.
    #[must_use]
    pub fn strip_descriptor<'a>(&self, raw: &'a str) -> &'a str {
        let slice = self.effective_slice();
        for p in slice {
            let stripped = (p.strip_descriptor)(raw);
            if stripped != raw {
                return stripped;
            }
        }
        match slice.first() {
            Some(first) => (first.strip_descriptor)(raw),
            None => default_strip_descriptor(raw),
        }
    }

    /// Return `true` when any policy in the chain classifies `raw` as an external SDK module.
    #[must_use]
    pub fn is_external_sdk(&self, raw: &str) -> bool {
        self.effective_slice()
            .iter()
            .any(|p| (p.is_external_sdk)(raw))
    }

    /// Peel container URL prefixes to a logical intra-bundle path using the first
    /// policy that peels beyond descriptor stripping, falling back to `stripped`.
    #[must_use]
    pub fn peel_logical_path<'a>(&self, raw: &'a str) -> &'a str {
        let slice = self.effective_slice();
        let stripped = self.strip_descriptor(raw).trim();
        for p in slice {
            let p_raw = (p.peel_logical_path)(raw);
            if p_raw != raw && p_raw != stripped {
                return p_raw;
            }
            let p_stripped = (p.peel_logical_path)(stripped);
            if p_stripped != stripped {
                return p_stripped;
            }
        }
        stripped
    }

    /// Decompose normalized multi-bundle specifiers using the first matching policy.
    #[must_use]
    pub fn normalized_bundle_parts<'a>(&self, raw: &'a str) -> Option<(&'a str, &'a str, &'a str)> {
        self.effective_slice()
            .iter()
            .find_map(|p| (p.normalized_bundle_parts)(raw))
    }

    /// Return `true` when any policy in the chain classifies `norm` as a third-party package path.
    #[must_use]
    pub fn is_package_path(&self, norm: &str) -> bool {
        self.effective_slice()
            .iter()
            .any(|p| (p.is_package_path)(norm))
    }

    /// Extract a package-manager subpath using the first matching policy.
    #[must_use]
    pub fn extract_package_subpath<'a>(&self, norm: &'a str) -> Option<&'a str> {
        self.effective_slice()
            .iter()
            .find_map(|p| (p.extract_package_subpath)(norm))
    }

    /// Collapse an intra-package source-root prefix using the first matching policy.
    #[must_use]
    pub fn collapse_package_subpath(&self, subpath: &str) -> Option<String> {
        self.effective_slice()
            .iter()
            .find_map(|p| (p.collapse_package_subpath)(subpath))
    }
}

impl Default for SpecifierPolicyChain {
    fn default() -> Self {
        Self::STANDARD
    }
}

impl From<SpecifierPolicy> for SpecifierPolicyChain {
    #[inline]
    fn from(policy: SpecifierPolicy) -> Self {
        Self::single(policy)
    }
}

impl From<&[SpecifierPolicy]> for SpecifierPolicyChain {
    fn from(policies: &[SpecifierPolicy]) -> Self {
        match policies {
            [] => Self {
                repr: SpecifierPolicyChainRepr::Empty,
            },
            [only] => Self::single(*only),
            many => Self {
                repr: SpecifierPolicyChainRepr::Shared(Arc::from(many)),
            },
        }
    }
}

impl From<Vec<SpecifierPolicy>> for SpecifierPolicyChain {
    fn from(policies: Vec<SpecifierPolicy>) -> Self {
        match policies.len() {
            0 => Self {
                repr: SpecifierPolicyChainRepr::Empty,
            },
            1 => Self::single(policies[0]),
            _ => Self {
                repr: SpecifierPolicyChainRepr::Shared(Arc::from(policies)),
            },
        }
    }
}

/// Compiler-synthetic metadata record descriptors in `--merge-abc` files.
const SYNTHETIC_DESCRIPTORS: &[&str] = &[
    "L_ESModuleRecord;",
    "L_ESScopeNamesRecord;",
    "L_ModuleRequestPhaseRecord;",
    "L_ESSlotNumberAnnotation;",
    "L_ESConcurrentModuleRequestsAnnotation;",
];

/// Whether `cls` plays the global host-class role (`ClassRole::Global` or
/// legacy `ClassRole::Normal` with descriptor `"L_GLOBAL;"`).
#[inline]
pub(crate) fn is_global_class(module: &Module, cls: &ClassData) -> bool {
    cls.role.is_global()
        || (cls.role == ClassRole::Normal && sym_str(module, cls.descriptor) == "L_GLOBAL;")
}

/// Whether `cls` is a compiler-synthetic metadata record (`ClassRole::Metadata`
/// or legacy `ClassRole::Normal` matching [`SYNTHETIC_DESCRIPTORS`]).
#[inline]
pub(crate) fn is_metadata_class(module: &Module, cls: &ClassData) -> bool {
    cls.role.is_metadata()
        || (cls.role == ClassRole::Normal
            && SYNTHETIC_DESCRIPTORS.contains(&sym_str(module, cls.descriptor)))
}

/// Whether `fd` is a top-level module initializer (`FuncRole::ModuleInit` or
/// legacy `FuncRole::Normal` named `"func_main_0"`).
#[inline]
pub(crate) fn is_module_init_func(module: &Module, fd: &FunctionData) -> bool {
    fd.role.is_module_init()
        || (fd.role == FuncRole::Normal && sym_str(module, fd.name) == "func_main_0")
}

/// Whether `fd` is a single-invocation initializer (`FuncRole::ModuleInit` /
/// `FuncRole::ClassStaticInit` or legacy `FuncRole::Normal` named
/// `"func_main_0"` / `"<cctor>"`).
#[inline]
pub(crate) fn is_singleton_init_func(module: &Module, fd: &FunctionData) -> bool {
    fd.role.is_singleton_init()
        || (fd.role == FuncRole::Normal
            && matches!(sym_str(module, fd.name), "func_main_0" | "<cctor>"))
}

/// Whether `cls` is a `Dialect::StaticArkTS` class or `ETSGLOBAL` carrier
/// whose `ClassData::{descriptor, name, role}` must never be rewritten during
/// multi-module normalization (`#67`).
///
/// Evaluates `cls` per-class without reading `module.dialect` so merged modules
/// combining `1.1` dynamic and `1.2` static records behave identically regardless
/// of merge order (`N20`).
#[inline]
pub(crate) fn is_static_global_or_dialect_class(module: &Module, cls: &ClassData) -> bool {
    if is_metadata_class(module, cls) || cls.role.is_module_record() {
        return false;
    }
    let desc = sym_str(module, cls.descriptor);
    if desc == "L_GLOBAL;" {
        return false;
    }
    if desc == "LETSGLOBAL;" || desc.ends_with("/ETSGLOBAL;") {
        return true;
    }
    let has_dynamic_method = cls.methods.iter().any(|&fid| {
        module.func(fid).is_some_and(|fd| {
            fd.dialect == Dialect::DynamicEcma && fd.role != FuncRole::SyntheticHarness
        })
    });
    if has_dynamic_method {
        return false;
    }
    cls.methods.iter().any(|&fid| {
        module
            .func(fid)
            .is_some_and(|fd| fd.dialect == Dialect::StaticArkTS)
    }) || cls.fields.iter().any(|f| matches!(f.ty, Ty::Static(_)))
        || (cls.role == ClassRole::Global && cls.source_lang == SourceLang::ArkTS)
}

fn collect_static_ir_referenced_classes(module: &Module) -> Vec<bool> {
    fn mark_ty(ty: &Ty, out: &mut [bool]) {
        let mut stack = vec![ty];
        while let Some(cur) = stack.pop() {
            match cur {
                Ty::Static(erek_ir::ty::StaticTy::Reference(rcid)) => {
                    if let Some(slot) = out.get_mut(rcid.index()) {
                        *slot = true;
                    }
                }
                Ty::Union(items) => {
                    for item in items.iter() {
                        stack.push(item);
                    }
                }
                _ => {}
            }
        }
    }
    let mut out = vec![false; module.classes.len()];
    for cls in &module.classes {
        if let Some(sup) = cls.super_class
            && let Some(slot) = out.get_mut(sup.index())
        {
            *slot = true;
        }
        for &iface in &cls.interfaces {
            if let Some(slot) = out.get_mut(iface.index()) {
                *slot = true;
            }
        }
        for f in &cls.fields {
            mark_ty(&f.ty, &mut out);
        }
    }
    for v in &module.values {
        mark_ty(&v.ty, &mut out);
    }
    for fd in &module.functions {
        if let Some(ref sig) = fd.sig {
            for pty in &sig.param_tys {
                mark_ty(pty, &mut out);
            }
            if let Some(ref rty) = sig.return_ty {
                mark_ty(rty, &mut out);
            }
        }
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::NewObject { class }
                    | Op::NewArray {
                        array_class: class, ..
                    }
                    | Op::LoadField { class, .. }
                    | Op::StoreField { class, .. }
                    | Op::LoadStaticField { class, .. }
                    | Op::StoreStaticField { class, .. }
                    | Op::LoadType { class }
                    | Op::CheckCast { target: class, .. }
                    | Op::StaticInstanceOf { target: class, .. } => {
                        if let Some(slot) = out.get_mut(class.index()) {
                            *slot = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

/// Whether `cls` is a static class/interface/array/global record eligible for
/// [`ModuleLinkTable::static_class_by_descriptor`] lookup.
fn is_static_indexed_class(
    module: &Module,
    cid: ClassId,
    cls: &ClassData,
    has_owner_module_record: bool,
    is_static_ir_referenced: bool,
) -> bool {
    if is_metadata_class(module, cls) || cls.modifiers.contains(Modifiers::ANNOTATION) {
        return false;
    }
    if has_owner_module_record
        || cls.role.is_module_record()
        || module.class_module_record(cid).is_some()
        || json_const_of(module, cls).is_some()
        || sym_str(module, cls.descriptor) == "L_GLOBAL;"
    {
        return false;
    }
    if is_static_global_or_dialect_class(module, cls) {
        return true;
    }
    if cls.role.is_global() {
        return false;
    }
    let has_dynamic_method = cls.methods.iter().any(|&fid| {
        module.func(fid).is_some_and(|fd| {
            fd.dialect == Dialect::DynamicEcma && fd.role != FuncRole::SyntheticHarness
        })
    });
    if has_dynamic_method {
        return false;
    }
    let desc = sym_str(module, cls.descriptor);
    let has_class_desc = (desc.starts_with('L') && desc.ends_with(';')) || desc.starts_with('[');
    is_static_ir_referenced
        || cls.source_lang == SourceLang::ArkTS
        || cls.super_class.is_some()
        || !cls.interfaces.is_empty()
        || cls.fields.iter().any(|f| matches!(f.ty, Ty::Static(_)))
        || (has_class_desc
            && cls.modifiers.intersects(
                Modifiers::INTERFACE
                    | Modifiers::ABSTRACT
                    | Modifiers::EXTERNAL
                    | Modifiers::FINAL
                    | Modifiers::PUBLIC,
            ))
        || desc.starts_with('[')
}

/// Whether `cls` is a static ArkTS package/root global carrier (`LETSGLOBAL;` /
/// `L<pkg>/ETSGLOBAL;` or static `ClassRole::Global`).
#[inline]
fn is_static_global_carrier(module: &Module, cls: &ClassData) -> bool {
    let desc = sym_str(module, cls.descriptor);
    desc == "LETSGLOBAL;"
        || desc.ends_with("/ETSGLOBAL;")
        || (cls.role == ClassRole::Global && is_static_global_or_dialect_class(module, cls))
}

/// Whether `fid` is a synthesized entry harness (`explicit_harness == Some(fid)`
/// or `fd.role == FuncRole::SyntheticHarness`).
#[inline]
pub(crate) fn is_synthetic_harness_func(
    module: &Module,
    fid: FuncId,
    explicit_harness: Option<FuncId>,
) -> bool {
    explicit_harness == Some(fid)
        || module
            .func(fid)
            .is_some_and(|fd| fd.role == FuncRole::SyntheticHarness)
}

fn for_each_transitive_dynamic_import_slot(
    namespace_exports: &BTreeMap<ClassId, BTreeMap<Sym, Vec<ModuleSlotRef>>>,
    slot_stores: &BTreeMap<ModuleSlotRef, Vec<(FuncId, ValueId)>>,
    namespace_submodules: &BTreeMap<ClassId, BTreeMap<Sym, Vec<ClassId>>>,
    roots: &[ClassId],
    mut visit: impl FnMut(ModuleSlotRef),
) {
    let mut visited = BTreeSet::new();
    let mut work: Vec<ClassId> = roots.to_vec();
    while let Some(cid) = work.pop() {
        if !visited.insert(cid) {
            continue;
        }
        if let Some(exp_map) = namespace_exports.get(&cid) {
            for slots in exp_map.values() {
                for &sr in slots {
                    visit(sr);
                }
            }
        }
        for (&sr, _) in slot_stores.range(
            ModuleSlotRef {
                class_id: cid,
                slot: 0,
            }..=ModuleSlotRef {
                class_id: cid,
                slot: u32::MAX,
            },
        ) {
            visit(sr);
        }
        if let Some(sub_map) = namespace_submodules.get(&cid) {
            for sub_cids in sub_map.values() {
                for &sub_cid in sub_cids {
                    if !visited.contains(&sub_cid) {
                        work.push(sub_cid);
                    }
                }
            }
        }
    }
}

/// A resolved local module-variable slot `(record class, 0-based local slot)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModuleSlotRef {
    /// Owning record class in [`Module::classes`].
    pub class_id: ClassId,
    /// 0-based local export slot index in `class_id`.
    pub slot: u32,
}

/// Resolution of one external `LoadModuleVar` index in an importing record.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExternalSlotTarget {
    /// Internal `(exporting ClassId, local_slot)` pairs reached through
    /// direct, indirect (`export { x as y } from ...`), or `export *` chains.
    pub slots: Vec<ModuleSlotRef>,
    /// Internal target record `ClassId`s reached via `export * as ns from ...`
    /// namespace re-exports (`#82`).
    pub namespace_classes: Vec<ClassId>,
    /// JSON payload constants reached when importing `default` of a bundled
    /// JSON record (`jsonFileContent`).
    pub json_consts: Vec<ConstId>,
    /// External `(module_request, import_name)` pairs that did not resolve to
    /// an internal record (for example, external host/SDK modules).
    pub external_imports: Vec<(Sym, Sym)>,
    /// `true` when at least one resolution path left the bundle (an external
    /// SDK module or missing export).
    pub unresolved_external: bool,
}

/// Whole-module ES `import` / `export` linkage index over [`Module`].
#[derive(Clone, Debug)]
pub struct ModuleLinkTable {
    /// Active specifier normalization policy chain.
    policy_chain: SpecifierPolicyChain,
    /// Function → owning `ClassId`.
    func_class: Vec<ClassId>,
    /// Block → owning `FuncId`.
    block_func: Vec<Option<FuncId>>,
    /// Per-record `(ClassId, external_slot)` → resolved targets.
    external_loads: BTreeMap<(ClassId, u32), ExternalSlotTarget>,
    /// Per-record `(ClassId, request_idx)` → resolved internal target `ClassId`.
    namespace_targets: BTreeMap<(ClassId, u32), ClassId>,
    /// Per-record `(ClassId, request_idx)` → raw specifier `Sym` when external.
    namespace_external: BTreeMap<(ClassId, u32), Sym>,
    /// Per-record `ClassId` → exported property `Sym` → resolved `ModuleSlotRef`s.
    namespace_exports: BTreeMap<ClassId, BTreeMap<Sym, Vec<ModuleSlotRef>>>,
    /// Per-record `ClassId` → exported sub-namespace `Sym` → target record `ClassId`s
    /// (`export * as sub from "./sub"`).
    namespace_submodules: BTreeMap<ClassId, BTreeMap<Sym, Vec<ClassId>>>,
    /// `(ClassId, local_slot)` → `(FuncId, ValueId)` definitions written via
    /// `Op::StoreModuleVar`.
    slot_stores: BTreeMap<ModuleSlotRef, Vec<(FuncId, ValueId)>>,
    /// Topological post-order of record `func_main_0` entry functions
    /// (dependencies initialized before importers).
    init_order: Vec<FuncId>,
    /// ESM record `ClassId`s whose transitive `export * from` graph reaches an
    /// unresolved external module request.
    unresolved_star_classes: BTreeSet<ClassId>,
    /// Normalized logical path per non-SDK record `ClassId` for specifier resolution.
    class_rel_path: BTreeMap<ClassId, String>,
    /// Candidate module specifier lookup keys → internal record `ClassId`.
    key_to_class: HashMap<String, ClassId>,
    /// Bundled package subpath lookup keys → matching internal record `ClassId`s.
    pkg_subpath_classes: BTreeMap<String, Vec<ClassId>>,
    /// Per-instruction resolved internal target `ClassId`s for `Op::DynamicImport` (`#97`).
    dynamic_import_targets: BTreeMap<InstId, Box<[ClassId]>>,
    /// Exported / stored `ModuleSlotRef`s reachable from resolved internal `Op::DynamicImport`s.
    dynamic_import_slots: BTreeSet<ModuleSlotRef>,
    /// `true` when any `Op::DynamicImport` has a non-constant specifier or a
    /// relative specifier from a record without a logical path.
    has_unknown_dynamic_import: bool,
    /// Whether this module carries multi-record `--merge-abc` ES module tables.
    has_multi_record_esm: bool,
    /// Numeric `module_id` (`Cjs` / `Metro`) → target `ModuleRecord::entry_func`s.
    require_by_id: BTreeMap<u32, Vec<FuncId>>,
    /// Exact `ModuleRecord::name` `Sym` → target `ModuleRecord::entry_func`s.
    require_by_sym: BTreeMap<Sym, Vec<FuncId>>,
    /// Normalized specifier lookup keys → target `ModuleRecord::entry_func`s.
    require_by_key: HashMap<String, Vec<FuncId>>,
    /// Owner `ClassId` → target `ModuleRecord::entry_func`.
    require_by_class: BTreeMap<ClassId, FuncId>,
    /// `ModuleRecord::entry_func` → normalized logical path (for relative `require` in CJS/Metro).
    func_rel_path: BTreeMap<FuncId, String>,
    /// Static class descriptor / slash-path / dot-path lookup → `ClassId`
    /// (preferring defined `!EXTERNAL` classes over `EXTERNAL` stubs, lowest `ClassId` tie-break).
    static_by_descriptor: HashMap<String, ClassId>,
    /// Static `ETSGLOBAL` package/descriptor lookup keys → matching `ClassId`s in ascending order.
    static_globals_by_key: HashMap<String, Vec<ClassId>>,
}

impl ModuleLinkTable {
    /// Return the primary [`SpecifierPolicy`] used by this linkage table.
    #[must_use]
    #[inline]
    pub fn policy(&self) -> SpecifierPolicy {
        self.policy_chain
            .as_slice()
            .first()
            .copied()
            .unwrap_or(SpecifierPolicy::STANDARD)
    }

    /// Borrow the full [`SpecifierPolicyChain`] used by this linkage table.
    #[must_use]
    #[inline]
    pub const fn policy_chain(&self) -> &SpecifierPolicyChain {
        &self.policy_chain
    }

    /// Construct the cross-module resolution index for `module` using [`SpecifierPolicy::STANDARD`].
    ///
    /// # Note
    ///
    /// Constructs [`ModuleLinkTable`] with [`SpecifierPolicy::STANDARD`]. Platform-bundle
    /// callers should use [`Self::build_with_policy`] or [`Self::build_with_policy_chain`]
    /// and pass the resulting table to downstream `*_with_links*` entry points.
    #[must_use]
    pub fn build(module: &Module) -> Self {
        Self::build_with_policy_chain(module, None, SpecifierPolicyChain::STANDARD)
    }

    /// Construct the cross-module resolution index for `module` with an explicit
    /// optional lifecycle `harness_func` using [`SpecifierPolicy::STANDARD`] (`#75`, `#76`).
    ///
    /// # Note
    ///
    /// Constructs [`ModuleLinkTable`] with [`SpecifierPolicy::STANDARD`]. Platform-bundle
    /// callers should use [`Self::build_with_policy`] or [`Self::build_with_policy_chain`]
    /// and pass the resulting table to downstream `*_with_links*` entry points.
    #[must_use]
    pub fn build_with_harness(module: &Module, harness_func: Option<FuncId>) -> Self {
        Self::build_with_policy_chain(module, harness_func, SpecifierPolicyChain::STANDARD)
    }

    /// Construct the cross-module resolution index for `module` with an explicit
    /// optional lifecycle `harness_func` and custom [`SpecifierPolicy`].
    #[must_use]
    pub fn build_with_policy(
        module: &Module,
        harness_func: Option<FuncId>,
        policy: SpecifierPolicy,
    ) -> Self {
        Self::build_with_policy_chain(module, harness_func, SpecifierPolicyChain::single(policy))
    }

    /// Construct the cross-module resolution index for `module` with an explicit
    /// optional lifecycle `harness_func` and slice of [`SpecifierPolicy`] entries.
    #[must_use]
    pub fn build_with_policies(
        module: &Module,
        harness_func: Option<FuncId>,
        policies: &[SpecifierPolicy],
    ) -> Self {
        Self::build_with_policy_chain(module, harness_func, SpecifierPolicyChain::from(policies))
    }

    /// Construct the cross-module resolution index for `module` with an explicit
    /// optional lifecycle `harness_func` and [`SpecifierPolicyChain`].
    #[must_use]
    pub fn build_with_policy_chain(
        module: &Module,
        harness_func: Option<FuncId>,
        chain: SpecifierPolicyChain,
    ) -> Self {
        let func_class: Vec<ClassId> = module.functions.iter().map(|f| f.class_id).collect();
        let mut block_func = vec![None; module.blocks.len()];
        for (fi, f) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            for &b in &f.blocks {
                if let Some(slot) = block_func.get_mut(b.index()) {
                    *slot = Some(fid);
                }
            }
        }

        // Collect per-class EsModule views and normalized record lookup keys.
        let standalone = is_standalone_single_module(module, harness_func);
        let mut esm_by_class: BTreeMap<ClassId, EsModule> = BTreeMap::new();
        let mut json_by_class: BTreeMap<ClassId, ConstId> = BTreeMap::new();
        let mut class_rel_path: BTreeMap<ClassId, String> = BTreeMap::new();
        let mut key_to_class: HashMap<String, ClassId> = HashMap::new();
        let mut pkg_subpath_classes: BTreeMap<String, Vec<ClassId>> = BTreeMap::new();
        let mut esm_record_count = 0usize;

        for (ci, cls) in module.classes.iter().enumerate() {
            let cid = ClassId::new(ci as u32);
            if is_metadata_class(module, cls) {
                continue;
            }
            if let Some(jc) = json_const_of(module, cls) {
                json_by_class.insert(cid, jc);
            }
            if let Some(esm) = module.class_es_module(cid) {
                esm_by_class.insert(cid, esm.clone());
                esm_record_count += 1;
            } else if standalone
                && is_global_class(module, cls)
                && (!module.imports.is_empty()
                    || !module.exports.is_empty()
                    || !module.module_requests.is_empty())
            {
                esm_by_class.insert(
                    cid,
                    EsModule {
                        imports: module.imports.clone(),
                        exports: module.exports.clone(),
                        module_requests: module.module_requests.clone(),
                    },
                );
            }

            let desc = sym_str(module, cls.descriptor);
            let raw_name = chain.strip_descriptor(desc);
            if !raw_name.is_empty() && !chain.is_external_sdk(raw_name) {
                let norm = normalize_logical_path(raw_name, &chain);
                if let Some(pkg_subpath) = chain.extract_package_subpath(&norm) {
                    record_pkg_subpath_keys(&mut pkg_subpath_classes, cid, pkg_subpath, &chain);
                }
                class_rel_path.insert(cid, norm.clone());
                for k in candidate_keys(raw_name, &norm, &chain) {
                    key_to_class.entry(k).or_insert(cid);
                }
            }
        }

        // Also incorporate any `ModuleRecordKind::Esm` records with an `owner_class`
        // not yet in `esm_by_class`.
        for rec in &module.module_records {
            if let (Some(cid), ModuleRecordKind::Esm(esm)) = (rec.owner_class, &rec.kind)
                && module.class(cid).is_some()
                && let std::collections::btree_map::Entry::Vacant(e) = esm_by_class.entry(cid)
            {
                e.insert(esm.clone());
                esm_record_count += 1;
            }
        }

        for (k, cids) in &pkg_subpath_classes {
            if cids.len() == 1 {
                key_to_class.entry(k.clone()).or_insert(cids[0]);
            }
        }

        // Build per-class distinct LocalExport `local_name -> slot` tables.
        let mut local_name_to_slot: BTreeMap<ClassId, HashMap<String, u32>> = BTreeMap::new();
        for (&cid, esm) in &esm_by_class {
            let mut map = HashMap::new();
            let mut next_slot = 0u32;
            for exp in &esm.exports {
                if let ExportDecl::Local { local_name, .. } = exp {
                    let lname = sym_str(module, *local_name).to_owned();
                    if !lname.is_empty() && !map.contains_key(&lname) {
                        map.insert(lname, next_slot);
                        next_slot += 1;
                    }
                }
            }
            local_name_to_slot.insert(cid, map);
        }

        // Collect all `Op::StoreModuleVar` stores per `(ClassId, slot)` and
        // `Op::DynamicImport` sites across `module.functions`.
        let mut slot_stores: BTreeMap<ModuleSlotRef, Vec<(FuncId, ValueId)>> = BTreeMap::new();
        let mut dyn_imports: Vec<(InstId, ClassId, ValueId)> = Vec::new();
        for (fi, f) in module.functions.iter().enumerate() {
            let fid = FuncId::new(fi as u32);
            let cid = f.class_id;
            for &b in &f.blocks {
                let Some(bb) = module.block(b) else { continue };
                for &iid in &bb.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::StoreModuleVar { index, value } => {
                            slot_stores
                                .entry(ModuleSlotRef {
                                    class_id: cid,
                                    slot: *index,
                                })
                                .or_default()
                                .push((fid, *value));
                        }
                        Op::DynamicImport { specifier } => {
                            dyn_imports.push((iid, cid, *specifier));
                        }
                        _ => {}
                    }
                }
            }
        }

        let resolve_spec = |from_cid: ClassId, spec_sym: Sym| -> Option<ClassId> {
            resolve_spec_with(
                module,
                &chain,
                &class_rel_path,
                &key_to_class,
                from_cid,
                spec_sym,
            )
        };

        let mut exports_by_class: BTreeMap<ClassId, ClassExportIndex<'_>> = BTreeMap::new();
        for (&cid, esm) in &esm_by_class {
            let mut idx = ClassExportIndex::default();
            for exp in &esm.exports {
                match exp {
                    ExportDecl::Local {
                        local_name,
                        export_name,
                    } => {
                        let ename = sym_str(module, *export_name);
                        if !ename.is_empty() && ename != "default" {
                            idx.non_default_names.push(ename);
                        }
                        idx.direct
                            .entry(ename)
                            .or_default()
                            .push(DirectExport::Local {
                                local_name: *local_name,
                            });
                    }
                    ExportDecl::Indirect {
                        export_name,
                        import_name,
                        module_request,
                    } => {
                        let ename = sym_str(module, *export_name);
                        if !ename.is_empty() && ename != "default" {
                            idx.non_default_names.push(ename);
                        }
                        let resolved_target = resolve_spec(cid, *module_request);
                        idx.direct
                            .entry(ename)
                            .or_default()
                            .push(DirectExport::Indirect {
                                import_name: *import_name,
                                module_request: *module_request,
                                resolved_target,
                            });
                    }
                    ExportDecl::Star { module_request } => {
                        idx.stars.push(resolve_spec(cid, *module_request));
                    }
                }
            }
            exports_by_class.insert(cid, idx);
        }

        let ctx = ExportResolveCtx {
            module,
            exports_by_class: &exports_by_class,
            json_by_class: &json_by_class,
            local_name_to_slot: &local_name_to_slot,
            star_names_memo: std::cell::RefCell::new(HashMap::new()),
            export_memo: std::cell::RefCell::new(HashMap::new()),
        };

        // Precompute external-import slot targets and namespace targets.
        let mut external_loads: BTreeMap<(ClassId, u32), ExternalSlotTarget> = BTreeMap::new();
        let mut namespace_targets: BTreeMap<(ClassId, u32), ClassId> = BTreeMap::new();
        let mut namespace_external: BTreeMap<(ClassId, u32), Sym> = BTreeMap::new();
        let mut dep_edges: BTreeMap<ClassId, Vec<ClassId>> = BTreeMap::new();

        for (&cid, esm) in &esm_by_class {
            let mut ext_idx = 0u32;
            for imp in &esm.imports {
                if let ImportDecl::Regular {
                    import_name,
                    module_request,
                    ..
                } = imp
                {
                    let imp_str = sym_str(module, *import_name);
                    let target = if let Some(target_cid) = resolve_spec(cid, *module_request) {
                        dep_edges.entry(cid).or_default().push(target_cid);
                        ctx.resolve_export_cached(target_cid, imp_str)
                    } else {
                        ExternalSlotTarget {
                            unresolved_external: true,
                            external_imports: vec![(*module_request, *import_name)],
                            ..ExternalSlotTarget::default()
                        }
                    };
                    external_loads.insert((cid, ext_idx), target);
                    ext_idx += 1;
                }
            }

            for (req_idx, req) in esm.module_requests.iter().enumerate() {
                if let Some(target_cid) = resolve_spec(cid, req.specifier) {
                    namespace_targets.insert((cid, req_idx as u32), target_cid);
                    dep_edges.entry(cid).or_default().push(target_cid);
                } else {
                    namespace_external.insert((cid, req_idx as u32), req.specifier);
                }
            }
        }

        // Precompute namespace export maps for every ESM record (memoized across
        // star re-export chains).
        let mut namespace_exports: BTreeMap<ClassId, BTreeMap<Sym, Vec<ModuleSlotRef>>> =
            BTreeMap::new();
        let mut namespace_submodules: BTreeMap<ClassId, BTreeMap<Sym, Vec<ClassId>>> =
            BTreeMap::new();
        let mut unresolved_star_classes: BTreeSet<ClassId> = BTreeSet::new();
        let mut lossy_export_syms: BTreeMap<&str, Vec<Sym>> = BTreeMap::new();
        for s in module.sym.lossy_syms() {
            if let Some(text) = module.sym.resolve(s) {
                lossy_export_syms.entry(text).or_default().push(s);
            }
        }
        for &cid in esm_by_class.keys() {
            let (names, has_ext_star) = ctx.collect_exported_names_cached(cid);
            if has_ext_star {
                unresolved_star_classes.insert(cid);
            }
            let mut sym_map: BTreeMap<Sym, Vec<ModuleSlotRef>> = BTreeMap::new();
            let mut sub_map: BTreeMap<Sym, Vec<ClassId>> = BTreeMap::new();
            for ename in names {
                let target = ctx.resolve_export_cached(cid, &ename);
                if target.slots.is_empty() && target.namespace_classes.is_empty() {
                    continue;
                }
                let lossless_sym = module.sym.get(&ename);
                let lossy_syms = lossy_export_syms
                    .get(ename.as_str())
                    .map_or(&[][..], Vec::as_slice);
                if !target.slots.is_empty() {
                    if let Some(sym) = lossless_sym {
                        sym_map.insert(sym, target.slots.clone());
                    }
                    for &sym in lossy_syms {
                        sym_map.insert(sym, target.slots.clone());
                    }
                }
                if !target.namespace_classes.is_empty() {
                    if let Some(sym) = lossless_sym {
                        sub_map.insert(sym, target.namespace_classes.clone());
                    }
                    for &sym in lossy_syms {
                        sub_map.insert(sym, target.namespace_classes.clone());
                    }
                }
            }
            if !sym_map.is_empty() {
                namespace_exports.insert(cid, sym_map);
            }
            if !sub_map.is_empty() {
                namespace_submodules.insert(cid, sub_map);
            }
        }

        // Pre-index static class descriptors and static `ETSGLOBAL` package carriers (`#67`)
        // before computing `init_order` so `EXTERNAL` static class stubs in `super_class` and
        // static initializer instructions canonicalize to their concrete `!EXTERNAL` `ClassId`.
        // Pass 1 registers non-`EXTERNAL` defined classes first; Pass 2 fills in `EXTERNAL`-only
        // descriptors so defined classes always shadow duplicate `EXTERNAL` stubs in merged modules.
        let mut has_owner_module_record = vec![false; module.classes.len()];
        for rec in &module.module_records {
            if let Some(ocid) = rec.owner_class
                && let Some(slot) = has_owner_module_record.get_mut(ocid.index())
            {
                *slot = true;
            }
        }
        let static_ir_referenced = collect_static_ir_referenced_classes(module);
        let static_eligible: Vec<bool> = module
            .classes
            .iter()
            .enumerate()
            .map(|(ci, cls)| {
                is_static_indexed_class(
                    module,
                    ClassId::new(ci as u32),
                    cls,
                    has_owner_module_record[ci],
                    static_ir_referenced[ci],
                )
            })
            .collect();
        let mut static_by_descriptor: HashMap<String, ClassId> = HashMap::new();
        let mut defined_static_global_descs: HashSet<Sym> = HashSet::new();
        for (ci, cls) in module.classes.iter().enumerate() {
            if !cls.modifiers.contains(Modifiers::EXTERNAL)
                && static_eligible[ci]
                && is_static_global_carrier(module, cls)
            {
                defined_static_global_descs.insert(cls.descriptor);
            }
        }
        let mut static_globals_by_key: HashMap<String, Vec<ClassId>> = HashMap::new();
        for want_external in [false, true] {
            for (ci, cls) in module.classes.iter().enumerate() {
                let cid = ClassId::new(ci as u32);
                let is_ext = cls.modifiers.contains(Modifiers::EXTERNAL);
                if is_ext != want_external || !static_eligible[ci] {
                    continue;
                }
                let desc = sym_str(module, cls.descriptor);
                if !desc.is_empty() {
                    static_by_descriptor.entry(desc.to_owned()).or_insert(cid);
                    let stripped = chain.strip_descriptor(desc);
                    if !stripped.is_empty() {
                        static_by_descriptor
                            .entry(stripped.to_owned())
                            .or_insert(cid);
                        static_by_descriptor
                            .entry(stripped.replace('/', "."))
                            .or_insert(cid);
                        let peeled = chain.peel_logical_path(desc);
                        if !peeled.is_empty() && peeled != stripped {
                            static_by_descriptor.entry(peeled.to_owned()).or_insert(cid);
                            static_by_descriptor
                                .entry(peeled.replace('/', "."))
                                .or_insert(cid);
                        }
                    }
                }
                let cname = sym_str(module, cls.name);
                if !cname.is_empty() {
                    static_by_descriptor.entry(cname.to_owned()).or_insert(cid);
                }
            }
        }
        let mut push_global_key = |key: String, cid: ClassId| {
            if key.is_empty() {
                return;
            }
            let list = static_globals_by_key.entry(key).or_default();
            if !list.contains(&cid) {
                list.push(cid);
            }
        };
        for (ci, cls) in module.classes.iter().enumerate() {
            let cid = ClassId::new(ci as u32);
            if !static_eligible[ci] || !is_static_global_carrier(module, cls) {
                continue;
            }
            if cls.modifiers.contains(Modifiers::EXTERNAL)
                && defined_static_global_descs.contains(&cls.descriptor)
            {
                continue;
            }
            let desc = sym_str(module, cls.descriptor);
            if !desc.is_empty() {
                push_global_key(desc.to_owned(), cid);
                let stripped = chain.strip_descriptor(desc);
                if !stripped.is_empty() {
                    push_global_key(stripped.to_owned(), cid);
                    push_global_key(stripped.replace('/', "."), cid);
                    if let Some(pkg_path) = stripped.strip_suffix("/ETSGLOBAL")
                        && !pkg_path.is_empty()
                    {
                        let norm_pkg = normalize_logical_path(pkg_path, &chain);
                        for k in candidate_keys(pkg_path, &norm_pkg, &chain) {
                            push_global_key(k, cid);
                        }
                        if let Some(pkg_sub) = chain.extract_package_subpath(&norm_pkg) {
                            push_global_key(pkg_sub.to_owned(), cid);
                            push_global_key(pkg_sub.replace('/', "."), cid);
                            if let Some(collapsed) = chain.collapse_package_subpath(pkg_sub) {
                                push_global_key(collapsed.replace('/', "."), cid);
                                push_global_key(collapsed, cid);
                            }
                        }
                    }
                }
            }
            let cname = sym_str(module, cls.name);
            if !cname.is_empty() {
                push_global_key(cname.to_owned(), cid);
                if let Some(pkg_dot) = cname
                    .strip_suffix(".ETSGLOBAL")
                    .or_else(|| cname.strip_suffix("/ETSGLOBAL"))
                    && !pkg_dot.is_empty()
                {
                    push_global_key(pkg_dot.to_owned(), cid);
                    push_global_key(pkg_dot.replace('.', "/"), cid);
                }
            }
        }

        let canon_static_cid = |cid: ClassId| -> ClassId {
            let Some(cls) = module.class(cid) else {
                return cid;
            };
            if !cls.modifiers.contains(Modifiers::EXTERNAL) {
                return cid;
            }
            let desc = sym_str(module, cls.descriptor);
            if desc.is_empty() {
                return cid;
            }
            static_by_descriptor.get(desc).copied().unwrap_or(cid)
        };
        let push_dep = |edges: &mut BTreeMap<ClassId, Vec<ClassId>>, from: ClassId, to: ClassId| {
            if from == to {
                return;
            }
            let list = edges.entry(from).or_default();
            if !list.contains(&to) {
                list.push(to);
            }
        };

        // Propagate superclass `<cctor>` before subclass `<cctor>` across all classes
        // (including intermediate classes without their own `<cctor>` and `EXTERNAL` stubs).
        for (ci, cls) in module.classes.iter().enumerate() {
            let cid = canon_static_cid(ClassId::new(ci as u32));
            if let Some(raw_sup) = cls.super_class {
                let sup_cid = canon_static_cid(raw_sup);
                push_dep(&mut dep_edges, cid, sup_cid);
            }
        }

        // Compute deterministic post-order module-init (`func_main_0` / `FuncRole::ModuleInit`)
        // and `Dialect::StaticArkTS` zero-arg `<cctor>` (`FuncRole::ClassStaticInit`) sequence,
        // scheduling all `<cctor>` static class initializers ahead of static non-`<cctor>`
        // `FuncRole::ModuleInit` entrypoints (`ETSGLOBAL.main`).
        let mut phase2_dep_edges: BTreeMap<ClassId, Vec<ClassId>> = dep_edges.clone();
        let mut inits_of_class: BTreeMap<ClassId, Vec<FuncId>> = BTreeMap::new();
        let mut phase1_inits_of_class: BTreeMap<ClassId, Vec<FuncId>> = BTreeMap::new();
        let mut phase2_static_mains_of_class: BTreeMap<ClassId, Vec<FuncId>> = BTreeMap::new();
        for (fi, f) in module.functions.iter().enumerate() {
            if f.is_bodyless() || f.blocks.is_empty() {
                continue;
            }
            let is_static_zero_arg_cctor = f.dialect == Dialect::StaticArkTS
                && f.frame_abi.slots == FrameSlots::NONE
                && f.params.is_empty()
                && is_singleton_init_func(module, f);
            if is_module_init_func(module, f) || is_static_zero_arg_cctor {
                let fid = FuncId::new(fi as u32);
                let owner_cid = canon_static_cid(f.class_id);
                push_unique_func(inits_of_class.entry(f.class_id).or_default(), fid);
                let is_static_non_cctor_main = f.dialect == Dialect::StaticArkTS
                    && f.role != FuncRole::ClassStaticInit
                    && sym_str(module, f.name) != "<cctor>";
                if is_static_non_cctor_main {
                    push_unique_func(
                        phase2_static_mains_of_class.entry(owner_cid).or_default(),
                        fid,
                    );
                } else {
                    push_unique_func(phase1_inits_of_class.entry(owner_cid).or_default(), fid);
                }
                if is_static_zero_arg_cctor || f.dialect == Dialect::StaticArkTS {
                    let target_edges = if is_static_non_cctor_main {
                        &mut phase2_dep_edges
                    } else {
                        &mut dep_edges
                    };
                    for &b in &f.blocks {
                        let Some(bb) = module.block(b) else { continue };
                        for &iid in &bb.insts {
                            let Some(inst) = module.inst(iid) else {
                                continue;
                            };
                            match &inst.op {
                                Op::LoadStaticField { class, field }
                                | Op::StoreStaticField { class, field, .. } => {
                                    push_dep(target_edges, owner_cid, canon_static_cid(*class));
                                    if let Some((decl_cid, _)) =
                                        crate::callgraph::canonical_static_field_decl_and_key(
                                            module, *class, *field,
                                        )
                                    {
                                        push_dep(
                                            target_edges,
                                            owner_cid,
                                            canon_static_cid(decl_cid),
                                        );
                                    }
                                }
                                Op::NewObject { class } => {
                                    push_dep(target_edges, owner_cid, canon_static_cid(*class));
                                }
                                Op::CallStatic { callee, .. } => {
                                    if let Some(cfd) = module.func(*callee) {
                                        push_dep(
                                            target_edges,
                                            owner_cid,
                                            canon_static_cid(cfd.class_id),
                                        );
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        for rec in &module.module_records {
            if let (Some(cid), Some(efid), ModuleRecordKind::Esm(_)) =
                (rec.owner_class, rec.entry_func, &rec.kind)
                && let Some(efd) = module.func(efid)
                && !efd.is_bodyless()
                && !efd.blocks.is_empty()
            {
                let list = inits_of_class.entry(cid).or_default();
                if list.is_empty() {
                    list.push(efid);
                    let owner_cid = canon_static_cid(cid);
                    let is_static_non_cctor_main = efd.dialect == Dialect::StaticArkTS
                        && efd.role != FuncRole::ClassStaticInit
                        && sym_str(module, efd.name) != "<cctor>";
                    let phase_map = if is_static_non_cctor_main {
                        &mut phase2_static_mains_of_class
                    } else {
                        &mut phase1_inits_of_class
                    };
                    push_unique_func(phase_map.entry(owner_cid).or_default(), efid);
                }
            }
        }
        let mut init_order = Vec::new();
        for (phase_inits, edges) in [
            (&phase1_inits_of_class, &dep_edges),
            (&phase2_static_mains_of_class, &phase2_dep_edges),
        ] {
            let mut visited_cls = BTreeSet::new();
            let mut dfs_stack: Vec<(ClassId, usize)> = Vec::new();
            for &root_cid in phase_inits.keys() {
                if !visited_cls.insert(root_cid) {
                    continue;
                }
                dfs_stack.push((root_cid, 0));
                while let Some((cid, next_idx)) = dfs_stack.last_mut() {
                    let cur_cid = *cid;
                    let deps = edges.get(&cur_cid).map(Vec::as_slice).unwrap_or(&[]);
                    let mut pushed = false;
                    while *next_idx < deps.len() {
                        let d = deps[*next_idx];
                        *next_idx += 1;
                        if visited_cls.insert(d) {
                            dfs_stack.push((d, 0));
                            pushed = true;
                            break;
                        }
                    }
                    if !pushed {
                        if let Some(fids) = phase_inits.get(&cur_cid) {
                            for &fid in fids {
                                push_unique_func(&mut init_order, fid);
                            }
                        }
                        dfs_stack.pop();
                    }
                }
            }
        }

        // Index `ModuleRecord` (`Esm | Cjs | Metro`) entries for `Op::RequireModule` resolution.
        let mut require_by_id: BTreeMap<u32, Vec<FuncId>> = BTreeMap::new();
        let mut require_by_sym: BTreeMap<Sym, Vec<FuncId>> = BTreeMap::new();
        let mut require_by_key: HashMap<String, Vec<FuncId>> = HashMap::new();
        let mut require_by_class: BTreeMap<ClassId, FuncId> = BTreeMap::new();
        let mut func_rel_path: BTreeMap<FuncId, String> = BTreeMap::new();
        for rec in &module.module_records {
            let entry_fid = rec
                .entry_func
                .filter(|&fid| module.func(fid).is_some())
                .or_else(|| {
                    rec.owner_class
                        .and_then(|cid| inits_of_class.get(&cid).and_then(|v| v.first().copied()))
                });
            let Some(efid) = entry_fid else {
                continue;
            };
            match &rec.kind {
                ModuleRecordKind::Cjs {
                    module_id: Some(mid),
                }
                | ModuleRecordKind::Metro { module_id: mid } => {
                    push_unique_func(require_by_id.entry(*mid).or_default(), efid);
                }
                ModuleRecordKind::Cjs { module_id: None } | ModuleRecordKind::Esm(_) => {}
            }
            let mut register_sym = |sym: Sym, set_func_path: bool| {
                let raw_sym_str = sym_str(module, sym);
                if raw_sym_str.is_empty() || chain.is_external_sdk(raw_sym_str) {
                    return;
                }
                push_unique_func(require_by_sym.entry(sym).or_default(), efid);
                push_unique_func(
                    require_by_key.entry(raw_sym_str.to_owned()).or_default(),
                    efid,
                );
                let raw_clean = chain.strip_descriptor(raw_sym_str);
                if !raw_clean.is_empty() && !chain.is_external_sdk(raw_clean) {
                    let norm = normalize_logical_path(raw_clean, &chain);
                    if set_func_path && !norm.is_empty() {
                        func_rel_path.entry(efid).or_insert_with(|| norm.clone());
                    }
                    for k in candidate_keys(raw_clean, &norm, &chain) {
                        push_unique_func(require_by_key.entry(k).or_default(), efid);
                    }
                }
            };
            register_sym(rec.name, true);
            if let Some(cid) = rec.owner_class
                && let Some(cls) = module.class(cid)
                && !is_global_class(module, cls)
            {
                require_by_class.entry(cid).or_insert(efid);
                register_sym(cls.name, false);
                register_sym(cls.descriptor, false);
            }
        }

        let mut table = ModuleLinkTable {
            policy_chain: chain,
            func_class,
            block_func,
            external_loads,
            namespace_targets,
            namespace_external,
            namespace_exports,
            namespace_submodules,
            slot_stores,
            init_order,
            unresolved_star_classes,
            class_rel_path,
            key_to_class,
            pkg_subpath_classes,
            dynamic_import_targets: BTreeMap::new(),
            dynamic_import_slots: BTreeSet::new(),
            has_unknown_dynamic_import: false,
            has_multi_record_esm: esm_record_count > 0,
            require_by_id,
            require_by_sym,
            require_by_key,
            require_by_class,
            func_rel_path,
            static_by_descriptor,
            static_globals_by_key,
        };
        for (inst_id, from_cid, spec_val) in dyn_imports {
            table.record_dynamic_import(module, inst_id, from_cid, spec_val);
        }
        table
    }

    /// Extend `func_class`, `block_func`, `slot_stores`, and `Op::DynamicImport`
    /// tracking in `O(Δ)` for functions and basic blocks appended to `module`
    /// after this table was built (for example, via
    /// [`crate::lifecycle::EntryPlan::append`]; `#71`).
    pub fn extend_appended(&mut self, module: &Module) {
        let old_funcs = self.func_class.len();
        let old_blocks = self.block_func.len();
        if module.blocks.len() > old_blocks {
            self.block_func.resize(module.blocks.len(), None);
        }
        let mut new_dyn_imports: Vec<(InstId, ClassId, ValueId)> = Vec::new();
        if module.blocks.len() > old_blocks {
            let existing_limit = old_funcs.min(module.functions.len());
            for (fi, f) in module.functions[..existing_limit].iter().enumerate() {
                let fid = FuncId::new(fi as u32);
                for &b in &f.blocks {
                    if b.index() < old_blocks {
                        continue;
                    }
                    if let Some(slot) = self.block_func.get_mut(b.index()) {
                        *slot = Some(fid);
                    }
                    if let Some(bb) = module.block(b) {
                        for &iid in &bb.insts {
                            if let Some(inst) = module.inst(iid) {
                                match &inst.op {
                                    Op::StoreModuleVar { index, value } => {
                                        self.slot_stores
                                            .entry(ModuleSlotRef {
                                                class_id: f.class_id,
                                                slot: *index,
                                            })
                                            .or_default()
                                            .push((fid, *value));
                                    }
                                    Op::DynamicImport { specifier } => {
                                        new_dyn_imports.push((iid, f.class_id, *specifier));
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }
        if module.functions.len() > old_funcs {
            self.func_class.reserve(module.functions.len() - old_funcs);
            for (offset, f) in module.functions[old_funcs..].iter().enumerate() {
                let fid = FuncId::new((old_funcs + offset) as u32);
                self.func_class.push(f.class_id);
                for &b in &f.blocks {
                    if let Some(slot) = self.block_func.get_mut(b.index()) {
                        *slot = Some(fid);
                    }
                    if let Some(bb) = module.block(b) {
                        for &iid in &bb.insts {
                            if let Some(inst) = module.inst(iid) {
                                match &inst.op {
                                    Op::StoreModuleVar { index, value } => {
                                        self.slot_stores
                                            .entry(ModuleSlotRef {
                                                class_id: f.class_id,
                                                slot: *index,
                                            })
                                            .or_default()
                                            .push((fid, *value));
                                    }
                                    Op::DynamicImport { specifier } => {
                                        new_dyn_imports.push((iid, f.class_id, *specifier));
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }
        for (inst_id, from_cid, spec_val) in new_dyn_imports {
            self.record_dynamic_import(module, inst_id, from_cid, spec_val);
        }
    }

    fn record_dynamic_import(
        &mut self,
        module: &Module,
        inst_id: InstId,
        from_cid: ClassId,
        specifier: ValueId,
    ) {
        let Some(spec_sym) = crate::dataflow::callable::const_string_sym(module, specifier) else {
            self.has_unknown_dynamic_import = true;
            return;
        };
        let chain = &self.policy_chain;
        let raw = sym_str(module, spec_sym);
        if raw.is_empty() || chain.is_external_sdk(raw) {
            return;
        }
        let mut matched_targets: BTreeSet<ClassId> = BTreeSet::new();
        if let Some(target_cid) = resolve_spec_with(
            module,
            chain,
            &self.class_rel_path,
            &self.key_to_class,
            from_cid,
            spec_sym,
        ) {
            matched_targets.insert(target_cid);
        }
        if !(raw.starts_with("./") || raw.starts_with("../")) {
            for cand in collect_candidates(raw, None, chain) {
                for probe in [
                    Some(cand.as_str()),
                    cand.strip_suffix("/index")
                        .or_else(|| cand.strip_suffix(".index")),
                ]
                .into_iter()
                .flatten()
                {
                    if let Some(cids) = self.pkg_subpath_classes.get(probe) {
                        matched_targets.extend(cids.iter().copied());
                    }
                    let low = probe.to_ascii_lowercase();
                    if low != probe
                        && let Some(cids) = self.pkg_subpath_classes.get(&low)
                    {
                        matched_targets.extend(cids.iter().copied());
                    }
                }
            }
        }
        if matched_targets.is_empty() {
            if raw.starts_with("./") || raw.starts_with("../") {
                if !self.class_rel_path.contains_key(&from_cid) {
                    self.has_unknown_dynamic_import = true;
                }
                return;
            }
            let has_scheme_prefix = raw
                .split('/')
                .next()
                .is_some_and(|head| head.starts_with('@') && head.contains(':'));
            if has_scheme_prefix
                || chain.normalized_bundle_parts(raw).is_some()
                || chain.peel_logical_path(raw) != chain.strip_descriptor(raw)
                || raw.starts_with('&')
            {
                return;
            }
            let spec_clean = strip_known_ext(raw)
                .trim_start_matches('/')
                .to_ascii_lowercase();
            let mut full_suffixes: Vec<&str> = Vec::new();
            let mut scoped_suffixes: Vec<&str> = Vec::new();
            if !spec_clean.is_empty() && spec_clean != "index" {
                full_suffixes.push(&spec_clean);
                if let Some(stem) = spec_clean.strip_suffix("/index")
                    && !stem.is_empty()
                    && stem != "index"
                {
                    full_suffixes.push(stem);
                }
            }
            if spec_clean.starts_with('@')
                && let Some((_, rest)) = spec_clean.split_once('/')
                && !rest.is_empty()
                && rest != "index"
            {
                scoped_suffixes.push(rest);
                if let Some(rstem) = rest.strip_suffix("/index")
                    && !rstem.is_empty()
                    && rstem != "index"
                {
                    scoped_suffixes.push(rstem);
                }
            }
            for (&cid, norm) in &self.class_rel_path {
                let is_pkg =
                    chain.is_package_path(norm) || chain.extract_package_subpath(norm).is_some();
                let norm_low = norm.to_ascii_lowercase();
                let collapsed = chain.collapse_package_subpath(&norm_low);
                let views = [Some(norm_low.as_str()), collapsed.as_deref()];
                let hit = views.into_iter().flatten().any(|v| {
                    let v_stem = v.strip_suffix("/index").unwrap_or(v);
                    let v_pkg_dir = if is_pkg
                        && let Some((parent, file)) = v.rsplit_once('/')
                        && let Some(dir_leaf) = parent.rsplit('/').next()
                        && !dir_leaf.is_empty()
                        && file
                            .strip_prefix(dir_leaf)
                            .is_some_and(|rest| rest.starts_with('.'))
                    {
                        Some(parent)
                    } else {
                        None
                    };
                    full_suffixes
                        .iter()
                        .chain(scoped_suffixes.iter().filter(|s| is_pkg || s.contains('/')))
                        .any(|&suf| {
                            (is_pkg || suf.contains('/'))
                                && (v == suf
                                    || v_stem == suf
                                    || v.ends_with(&format!("/{suf}"))
                                    || v_stem.ends_with(&format!("/{suf}"))
                                    || v_pkg_dir.is_some_and(|d| {
                                        d == suf || d.ends_with(&format!("/{suf}"))
                                    }))
                        })
                });
                if hit {
                    matched_targets.insert(cid);
                }
            }
            if matched_targets.is_empty() {
                return;
            }
        }

        let targets: Box<[ClassId]> = matched_targets.into_iter().collect();
        for_each_transitive_dynamic_import_slot(
            &self.namespace_exports,
            &self.slot_stores,
            &self.namespace_submodules,
            &targets,
            |sr| {
                self.dynamic_import_slots.insert(sr);
            },
        );
        self.dynamic_import_targets.insert(inst_id, targets);
    }

    pub(crate) fn collect_dynamic_import_slots_into(
        &self,
        roots: &[ClassId],
        out: &mut HashSet<ModuleSlotRef>,
    ) {
        for_each_transitive_dynamic_import_slot(
            &self.namespace_exports,
            &self.slot_stores,
            &self.namespace_submodules,
            roots,
            |sr| {
                out.insert(sr);
            },
        );
    }

    /// Resolved internal target record [`ClassId`]s for an [`Op::DynamicImport`]
    /// instruction `inst`, in deterministic ascending [`ClassId`] order (`#97`).
    #[must_use]
    pub fn dynamic_import_targets(&self, inst: InstId) -> Option<&[ClassId]> {
        self.dynamic_import_targets.get(&inst).map(Box::as_ref)
    }

    /// Whether any [`Op::DynamicImport`] in the module has a non-constant specifier
    /// or an unresolvable relative specifier from a record without a logical path (`#97`).
    #[must_use]
    #[inline]
    pub fn has_unknown_dynamic_import(&self) -> bool {
        self.has_unknown_dynamic_import
    }

    /// Whether `slot` may be dynamically loaded via `import(...)` (`Op::DynamicImport`).
    #[must_use]
    pub fn is_module_slot_dynamically_imported(&self, slot: ModuleSlotRef) -> bool {
        self.has_unknown_dynamic_import || self.dynamic_import_slots.contains(&slot)
    }

    /// Borrow the dense `BlockId::index() -> Option<FuncId>` ownership slice (`#78`).
    #[must_use]
    #[inline]
    pub fn block_func_slice(&self) -> &[Option<FuncId>] {
        &self.block_func
    }

    /// Owning `FuncId` of basic block `block` (`#78`).
    #[must_use]
    #[inline]
    pub fn func_of_block(&self, block: BlockId) -> Option<FuncId> {
        self.block_func.get(block.index()).copied().flatten()
    }

    /// Whether `module` carries per-record `--merge-abc` `EsModule` metadata.
    pub fn has_multi_record_esm(&self) -> bool {
        self.has_multi_record_esm
    }

    /// Owning `ClassId` of `func`.
    pub fn func_class(&self, func: FuncId) -> Option<ClassId> {
        self.func_class.get(func.index()).copied()
    }

    /// Owning `FuncId` of instruction `inst`.
    pub fn inst_func(&self, module: &Module, inst: InstId) -> Option<FuncId> {
        let block = module.inst(inst)?.block;
        self.func_of_block(block)
    }

    /// Owning `ClassId` of instruction `inst`.
    pub fn inst_class(&self, module: &Module, inst: InstId) -> Option<ClassId> {
        let func = self.inst_func(module, inst)?;
        self.func_class(func)
    }

    /// Resolve an external/lazy `LoadModuleVar` in `importing_class` at `ext_index`.
    pub fn external_load(
        &self,
        importing_class: ClassId,
        ext_index: u32,
    ) -> Option<&ExternalSlotTarget> {
        self.external_loads.get(&(importing_class, ext_index))
    }

    /// Resolve a `GetModuleNamespace` in `importing_class` at `req_index` to an
    /// internal record `ClassId`.
    pub fn namespace_target(&self, importing_class: ClassId, req_index: u32) -> Option<ClassId> {
        self.namespace_targets
            .get(&(importing_class, req_index))
            .copied()
    }

    /// Resolve a `GetModuleNamespace` in `importing_class` at `req_index` to its
    /// external specifier `Sym` when the target record is outside the bundle.
    pub fn namespace_external(&self, importing_class: ClassId, req_index: u32) -> Option<Sym> {
        self.namespace_external
            .get(&(importing_class, req_index))
            .copied()
    }

    /// All exported property bindings `export_sym -> Vec<ModuleSlotRef>` of `target_class`.
    pub fn namespace_exports(
        &self,
        target_class: ClassId,
    ) -> Option<&BTreeMap<Sym, Vec<ModuleSlotRef>>> {
        self.namespace_exports.get(&target_class)
    }

    /// All exported sub-namespace bindings `export_sym -> Vec<ClassId>` of
    /// `target_class` (`export * as ns from "./sub"`).
    pub fn namespace_submodules(
        &self,
        target_class: ClassId,
    ) -> Option<&BTreeMap<Sym, Vec<ClassId>>> {
        self.namespace_submodules.get(&target_class)
    }

    /// Resolve `ns.<prop>` on a `GetModuleNamespace` of `importing_class` at `req_index`.
    pub fn resolve_namespace_member(
        &self,
        importing_class: ClassId,
        req_index: u32,
        prop: Sym,
    ) -> Option<&[ModuleSlotRef]> {
        let target_cid = self.namespace_target(importing_class, req_index)?;
        self.namespace_exports
            .get(&target_cid)
            .and_then(|m| m.get(&prop))
            .map(Vec::as_slice)
    }

    /// Values `(FuncId, ValueId)` stored via `Op::StoreModuleVar` into `slot_ref`.
    pub fn stored_values(&self, slot_ref: ModuleSlotRef) -> &[(FuncId, ValueId)] {
        self.slot_stores
            .get(&slot_ref)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Topological dependency-first order of `func_main_0` initializers across records.
    pub fn init_order(&self) -> &[FuncId] {
        &self.init_order
    }

    /// Whether `class_id`'s transitive `export * from` graph reaches an
    /// unresolved external module request (meaning `import * as ns` on
    /// `class_id` may expose unmodeled properties).
    pub fn has_unresolved_star(&self, class_id: ClassId) -> bool {
        self.unresolved_star_classes.contains(&class_id)
    }

    /// Resolve a static [`Dialect::StaticArkTS`] class/interface/global record
    /// by descriptor (`"Lcom/example/app/Foo;"`), slash-qualified path
    /// (`"com/example/app/Foo"`), or dot-qualified name (`"com.example.app.Foo"`)
    /// in `O(1)` (`#67`).
    ///
    /// Prefers defined (`!Modifiers::EXTERNAL`) classes over duplicate
    /// `Modifiers::EXTERNAL` stubs in merged multi-module bundles, breaking ties
    /// deterministically by lowest [`ClassId`].
    #[must_use]
    pub fn static_class_by_descriptor(&self, desc: &str) -> Option<ClassId> {
        let q = desc.trim();
        if q.is_empty() {
            return None;
        }
        if let Some(&cid) = self.static_by_descriptor.get(q) {
            return Some(cid);
        }
        let stripped = self.policy_chain.strip_descriptor(q);
        if stripped != q
            && let Some(&cid) = self.static_by_descriptor.get(stripped)
        {
            return Some(cid);
        }
        let peeled = self.policy_chain.peel_logical_path(q);
        if peeled != q
            && peeled != stripped
            && let Some(&cid) = self.static_by_descriptor.get(peeled)
        {
            return Some(cid);
        }
        None
    }

    /// Resolve a static package path, module specifier, or `ETSGLOBAL` descriptor
    /// (e.g. `"Lcom/example/app/ETSGLOBAL;"`, `"com/example/app"`,
    /// `"com.example.app"`, or `"LETSGLOBAL;"`) to matching static global carrier
    /// [`ClassId`]s in deterministic ascending [`ClassId`] order (`#67`).
    #[must_use]
    pub fn static_global_classes_for_path(
        &self,
        _module: &Module,
        specifier: &str,
    ) -> Vec<ClassId> {
        let raw = specifier.trim();
        if raw.is_empty() || self.policy_chain.is_external_sdk(raw) {
            return Vec::new();
        }
        let mut matched: BTreeSet<ClassId> = BTreeSet::new();
        if let Some(cids) = self.static_globals_by_key.get(raw) {
            matched.extend(cids.iter().copied());
        }
        let raw_clean = self.policy_chain.strip_descriptor(raw);
        let norm_opt = (!raw_clean.is_empty() && !self.policy_chain.is_external_sdk(raw_clean))
            .then(|| normalize_logical_path(raw_clean, &self.policy_chain));
        let mut candidates = collect_candidates(raw, norm_opt.as_deref(), &self.policy_chain);
        if let Some(pkg_stem) = raw_clean
            .strip_suffix("/ETSGLOBAL")
            .or_else(|| raw_clean.strip_suffix(".ETSGLOBAL"))
            && !pkg_stem.is_empty()
        {
            for k in collect_candidates(pkg_stem, None, &self.policy_chain) {
                push_unique(&mut candidates, k);
            }
        }
        for cand in &candidates {
            if let Some(cids) = self.static_globals_by_key.get(cand) {
                matched.extend(cids.iter().copied());
            }
        }
        if matched.is_empty() {
            for cand in &candidates {
                for probe in [
                    Some(format!("{cand}/index")),
                    Some(format!("{cand}.index")),
                    cand.strip_suffix("/index")
                        .or_else(|| cand.strip_suffix(".index"))
                        .map(str::to_owned),
                ]
                .into_iter()
                .flatten()
                {
                    if let Some(cids) = self.static_globals_by_key.get(&probe) {
                        matched.extend(cids.iter().copied());
                    }
                }
            }
        }
        matched.into_iter().collect()
    }

    /// Resolve a synchronous [`Op::RequireModule`] specifier (constant numeric
    /// or decimal-string `module_id`, or constant relative/bare/record `Sym`)
    /// from `caller_func` to its registered [`ModuleRecord::entry_func`]
    /// targets (`#107`, `P3-5`).
    ///
    /// Returns an empty `Vec` when `specifier` is non-constant, external, or
    /// matches no registered [`ModuleRecord`] carrying an `entry_func`.
    #[must_use]
    pub fn resolve_require_module(
        &self,
        module: &Module,
        caller_func: Option<FuncId>,
        specifier: ValueId,
    ) -> Vec<FuncId> {
        if let Some(mid) = const_module_id_u32(module, specifier)
            && let Some(fids) = self.require_by_id.get(&mid)
            && !fids.is_empty()
        {
            return fids.clone();
        }
        let Some(spec_sym) = crate::dataflow::callable::const_string_sym(module, specifier) else {
            return Vec::new();
        };
        let raw = sym_str(module, spec_sym);
        let chain = &self.policy_chain;
        if raw.is_empty() || chain.is_external_sdk(raw) {
            return Vec::new();
        }
        if raw.bytes().all(|b| b.is_ascii_digit())
            && let Ok(mid) = raw.parse::<u32>()
            && let Some(fids) = self.require_by_id.get(&mid)
            && !fids.is_empty()
        {
            return fids.clone();
        }
        if raw.starts_with("./") || raw.starts_with("../") {
            let base = caller_func.and_then(|fid| {
                self.func_rel_path.get(&fid).or_else(|| {
                    self.func_class(fid).and_then(|cid| {
                        let is_glob = module
                            .class(cid)
                            .is_some_and(|c| is_global_class(module, c));
                        (!is_glob).then(|| self.class_rel_path.get(&cid)).flatten()
                    })
                })
            });
            if let Some(base) = base {
                let resolved_opt = if base.contains('/') {
                    resolve_posix_relative(base, raw)
                } else {
                    resolve_dot_relative(base, raw)
                };
                if let Some(resolved) = resolved_opt {
                    let stripped = strip_known_ext(&resolved);
                    let mut rel_candidates = Vec::with_capacity(3);
                    push_unique(&mut rel_candidates, resolved.clone());
                    push_unique(&mut rel_candidates, stripped.to_owned());
                    if base.contains('/') {
                        push_unique(&mut rel_candidates, stripped.replace('/', "."));
                    }
                    let hits = lookup_func_candidates_in(&self.require_by_key, &rel_candidates);
                    if !hits.is_empty() {
                        return hits;
                    }
                    if let Some(cid) = lookup_candidates_in(&self.key_to_class, &rel_candidates)
                        && let Some(&efid) = self.require_by_class.get(&cid)
                    {
                        return vec![efid];
                    }
                }
                if let Some(fids) = self.require_by_sym.get(&spec_sym)
                    && !fids.is_empty()
                {
                    return fids.clone();
                }
                return Vec::new();
            }
            return self
                .require_by_sym
                .get(&spec_sym)
                .cloned()
                .unwrap_or_default();
        }

        if let Some(fids) = self.require_by_sym.get(&spec_sym)
            && !fids.is_empty()
        {
            return fids.clone();
        }
        let raw_clean = chain.strip_descriptor(raw);
        let norm_opt = (!raw_clean.is_empty() && !chain.is_external_sdk(raw_clean))
            .then(|| normalize_logical_path(raw_clean, chain));
        let candidates_base = collect_candidates(raw, norm_opt.as_deref(), chain);
        let mut candidates = candidates_base;
        if raw_clean != raw {
            for c in collect_candidates(raw_clean, norm_opt.as_deref(), chain) {
                push_unique(&mut candidates, c);
            }
        }
        let hits = lookup_func_candidates_in(&self.require_by_key, &candidates);
        if !hits.is_empty() {
            return hits;
        }
        if let Some(cid) = lookup_candidates_in(&self.key_to_class, &candidates)
            && let Some(&efid) = self.require_by_class.get(&cid)
        {
            return vec![efid];
        }
        let mut pkg_hits = Vec::new();
        for cand in &candidates {
            for probe in [
                Some(cand.as_str()),
                cand.strip_suffix("/index")
                    .or_else(|| cand.strip_suffix(".index")),
            ]
            .into_iter()
            .flatten()
            {
                if let Some(cids) = self.pkg_subpath_classes.get(probe) {
                    for &cid in cids {
                        if let Some(&efid) = self.require_by_class.get(&cid) {
                            push_unique_func(&mut pkg_hits, efid);
                        }
                    }
                }
            }
        }
        pkg_hits
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExportEdgeKind {
    Indirect,
    Star,
}

#[derive(Clone, Default)]
struct MemoExportEntry {
    slots: Vec<ModuleSlotRef>,
    namespace_classes: Vec<ClassId>,
    json_consts: Vec<ConstId>,
    external_imports: Vec<(Sym, Sym)>,
    direct_unresolved: bool,
    has_external_star: bool,
}

impl MemoExportEntry {
    fn found_any(&self) -> bool {
        !self.slots.is_empty() || !self.namespace_classes.is_empty() || !self.json_consts.is_empty()
    }

    fn to_target(&self) -> ExternalSlotTarget {
        ExternalSlotTarget {
            slots: self.slots.clone(),
            namespace_classes: self.namespace_classes.clone(),
            json_consts: self.json_consts.clone(),
            external_imports: self.external_imports.clone(),
            unresolved_external: self.direct_unresolved
                || self.has_external_star
                || !self.found_any(),
        }
    }
}

struct ExpandedExportNode {
    base: MemoExportEntry,
    edges: Vec<((ClassId, String), ExportEdgeKind)>,
}

enum DirectExport {
    Local {
        local_name: Sym,
    },
    Indirect {
        import_name: Sym,
        module_request: Sym,
        resolved_target: Option<ClassId>,
    },
}

#[derive(Default)]
struct ClassExportIndex<'a> {
    direct: HashMap<&'a str, Vec<DirectExport>>,
    non_default_names: Vec<&'a str>,
    stars: Vec<Option<ClassId>>,
}

struct ExportResolveCtx<'a> {
    module: &'a Module,
    exports_by_class: &'a BTreeMap<ClassId, ClassExportIndex<'a>>,
    json_by_class: &'a BTreeMap<ClassId, ConstId>,
    local_name_to_slot: &'a BTreeMap<ClassId, HashMap<String, u32>>,
    star_names_memo: std::cell::RefCell<HashMap<ClassId, (BTreeSet<String>, bool)>>,
    export_memo: std::cell::RefCell<HashMap<(ClassId, String), MemoExportEntry>>,
}

impl<'a> ExportResolveCtx<'a> {
    fn resolve_export_cached(
        &self,
        root_cid: ClassId,
        root_export_name: &str,
    ) -> ExternalSlotTarget {
        let key = (root_cid, root_export_name.to_owned());
        if let Some(hit) = self.export_memo.borrow().get(&key) {
            return hit.to_target();
        }
        self.ensure_memoized(&key);
        self.export_memo.borrow().get(&key).map_or_else(
            || ExternalSlotTarget {
                unresolved_external: true,
                ..ExternalSlotTarget::default()
            },
            MemoExportEntry::to_target,
        )
    }

    fn collect_exported_names_cached(&self, root_cid: ClassId) -> (BTreeSet<String>, bool) {
        let (mut out, has_ext_star) = self.star_exported_names_cached(root_cid);
        if self.json_by_class.contains_key(&root_cid)
            || self
                .exports_by_class
                .get(&root_cid)
                .is_some_and(|idx| idx.direct.contains_key("default"))
        {
            out.insert("default".to_owned());
        }
        (out, has_ext_star)
    }

    fn star_exported_names_cached(&self, root_cid: ClassId) -> (BTreeSet<String>, bool) {
        if let Some(hit) = self.star_names_memo.borrow().get(&root_cid) {
            return hit.clone();
        }
        // Iterative Tarjan SCC over `ExportDecl::Star` module graph so cyclic
        // `export * from` chains populate both exported names and monotone
        // `has_ext_star` across every SCC member in `O(M + E_star)`.
        struct StarFrame {
            cid: ClassId,
            children: Vec<ClassId>,
            idx: usize,
            local_names: BTreeSet<String>,
            local_ext_star: bool,
        }

        let mut index_counter = 0u32;
        let mut indices: HashMap<ClassId, u32> = HashMap::new();
        let mut lowlink: HashMap<ClassId, u32> = HashMap::new();
        let mut on_stack: HashSet<ClassId> = HashSet::new();
        let mut scc_stack: Vec<(ClassId, Vec<ClassId>, BTreeSet<String>, bool)> = Vec::new();
        let mut dfs: Vec<StarFrame> = Vec::new();

        let make_frame = |cid: ClassId| -> StarFrame {
            let mut local_names = BTreeSet::new();
            let mut children = Vec::new();
            let mut local_ext_star = false;
            if let Some(idx) = self.exports_by_class.get(&cid) {
                for &ename in &idx.non_default_names {
                    local_names.insert(ename.to_owned());
                }
                for &star_target in &idx.stars {
                    if let Some(next_cid) = star_target {
                        children.push(next_cid);
                    } else {
                        local_ext_star = true;
                    }
                }
            }
            StarFrame {
                cid,
                children,
                idx: 0,
                local_names,
                local_ext_star,
            }
        };

        index_counter += 1;
        indices.insert(root_cid, index_counter);
        lowlink.insert(root_cid, index_counter);
        on_stack.insert(root_cid);
        let first = make_frame(root_cid);
        scc_stack.push((
            root_cid,
            first.children.clone(),
            first.local_names.clone(),
            first.local_ext_star,
        ));
        dfs.push(first);

        while let Some(top) = dfs.last_mut() {
            let u = top.cid;
            if top.idx < top.children.len() {
                let w = top.children[top.idx];
                top.idx += 1;
                if self.star_names_memo.borrow().contains_key(&w) {
                    continue;
                }
                if let std::collections::hash_map::Entry::Vacant(e) = indices.entry(w) {
                    index_counter += 1;
                    e.insert(index_counter);
                    lowlink.insert(w, index_counter);
                    on_stack.insert(w);
                    let next_f = make_frame(w);
                    scc_stack.push((
                        w,
                        next_f.children.clone(),
                        next_f.local_names.clone(),
                        next_f.local_ext_star,
                    ));
                    dfs.push(next_f);
                } else if on_stack.contains(&w) {
                    let w_idx = indices[&w];
                    if let Some(u_low) = lowlink.get_mut(&u) {
                        *u_low = (*u_low).min(w_idx);
                    }
                }
            } else {
                let finished = dfs.pop();
                if let (Some(fin), Some(parent)) = (finished, dfs.last())
                    && let Some(&fin_low) = lowlink.get(&fin.cid)
                    && let Some(p_low) = lowlink.get_mut(&parent.cid)
                {
                    *p_low = (*p_low).min(fin_low);
                }
                if indices.get(&u) == lowlink.get(&u) {
                    let mut members = Vec::new();
                    let mut union_names = BTreeSet::new();
                    let mut union_ext = false;
                    while let Some((m_cid, m_children, m_names, m_ext)) = scc_stack.pop() {
                        on_stack.remove(&m_cid);
                        union_names.extend(m_names);
                        union_ext |= m_ext;
                        members.push((m_cid, m_children));
                        if m_cid == u {
                            break;
                        }
                    }
                    let memo_ref = self.star_names_memo.borrow();
                    for (_, m_children) in &members {
                        for ch in m_children {
                            if let Some((ch_names, ch_ext)) = memo_ref.get(ch) {
                                union_names.extend(ch_names.iter().cloned());
                                union_ext |= *ch_ext;
                            }
                        }
                    }
                    drop(memo_ref);
                    let mut memo_mut = self.star_names_memo.borrow_mut();
                    for (m_cid, _) in members {
                        memo_mut.insert(m_cid, (union_names.clone(), union_ext));
                    }
                }
            }
        }

        self.star_names_memo
            .borrow()
            .get(&root_cid)
            .cloned()
            .unwrap_or_default()
    }

    fn expand_node(&self, cid: ClassId, export_name: &str) -> ExpandedExportNode {
        let mut base = MemoExportEntry::default();
        let mut edges = Vec::new();

        if export_name == "default"
            && let Some(&jc) = self.json_by_class.get(&cid)
        {
            base.json_consts.push(jc);
            return ExpandedExportNode { base, edges };
        }
        let Some(idx) = self.exports_by_class.get(&cid) else {
            base.direct_unresolved = true;
            return ExpandedExportNode { base, edges };
        };

        if let Some(decls) = idx.direct.get(export_name) {
            for decl in decls {
                match decl {
                    DirectExport::Local { local_name } => {
                        let lname = sym_str(self.module, *local_name);
                        if let Some(&slot) =
                            self.local_name_to_slot.get(&cid).and_then(|m| m.get(lname))
                        {
                            let sr = ModuleSlotRef {
                                class_id: cid,
                                slot,
                            };
                            if !base.slots.contains(&sr) {
                                base.slots.push(sr);
                            }
                        } else {
                            base.direct_unresolved = true;
                        }
                    }
                    DirectExport::Indirect {
                        import_name,
                        module_request,
                        resolved_target,
                    } => {
                        let iname = sym_str(self.module, *import_name);
                        if let Some(next_cid) = *resolved_target {
                            if iname == "*" {
                                // `export * as ns from "./sub"` re-exports `next_cid`'s
                                // module namespace object — preserve namespace identity
                                // instead of flattening exports into bare slots (`#82`).
                                if !base.namespace_classes.contains(&next_cid) {
                                    base.namespace_classes.push(next_cid);
                                }
                            } else {
                                edges
                                    .push(((next_cid, iname.to_owned()), ExportEdgeKind::Indirect));
                            }
                        } else {
                            base.direct_unresolved = true;
                            let pair = (*module_request, *import_name);
                            if !base.external_imports.contains(&pair) {
                                base.external_imports.push(pair);
                            }
                        }
                    }
                }
            }
            return ExpandedExportNode { base, edges };
        }

        if export_name == "default" {
            base.direct_unresolved = true;
            return ExpandedExportNode { base, edges };
        }

        // ECMA-262 §16.2.1.6.2: `export * from` forwards non-`default` bindings;
        // external star targets (`has_external_star`) propagate monotonically (`|=`).
        for &star_target in &idx.stars {
            if let Some(next_cid) = star_target {
                edges.push(((next_cid, export_name.to_owned()), ExportEdgeKind::Star));
            } else {
                base.has_external_star = true;
            }
        }

        ExpandedExportNode { base, edges }
    }

    fn ensure_memoized(&self, root_key: &(ClassId, String)) {
        // Iterative Tarjan SCC over `(ClassId, export_name)` states: each
        // `(module, export_name)` pair is expanded at most once (`O(M * E)`),
        // and `direct_unresolved` / `has_external_star` propagate monotonically
        // (`|=`) across cyclic `export * from` components without overwriting.
        struct DfsFrame {
            key: (ClassId, String),
            edges: Vec<((ClassId, String), ExportEdgeKind)>,
            idx: usize,
        }

        let mut index_counter = 0u32;
        let mut indices: HashMap<(ClassId, String), u32> = HashMap::new();
        let mut lowlink: HashMap<(ClassId, String), u32> = HashMap::new();
        let mut on_stack: HashSet<(ClassId, String)> = HashSet::new();
        let mut scc_stack: Vec<((ClassId, String), ExpandedExportNode)> = Vec::new();
        let mut dfs: Vec<DfsFrame> = Vec::new();

        let root_exp = self.expand_node(root_key.0, &root_key.1);
        index_counter += 1;
        indices.insert(root_key.clone(), index_counter);
        lowlink.insert(root_key.clone(), index_counter);
        on_stack.insert(root_key.clone());
        dfs.push(DfsFrame {
            key: root_key.clone(),
            edges: root_exp.edges.clone(),
            idx: 0,
        });
        scc_stack.push((root_key.clone(), root_exp));

        while let Some(top) = dfs.last_mut() {
            let u_key = top.key.clone();
            if top.idx < top.edges.len() {
                let (w_key, _) = top.edges[top.idx].clone();
                top.idx += 1;
                if self.export_memo.borrow().contains_key(&w_key) {
                    continue;
                }
                if !indices.contains_key(&w_key) {
                    let w_exp = self.expand_node(w_key.0, &w_key.1);
                    index_counter += 1;
                    indices.insert(w_key.clone(), index_counter);
                    lowlink.insert(w_key.clone(), index_counter);
                    on_stack.insert(w_key.clone());
                    dfs.push(DfsFrame {
                        key: w_key.clone(),
                        edges: w_exp.edges.clone(),
                        idx: 0,
                    });
                    scc_stack.push((w_key, w_exp));
                } else if on_stack.contains(&w_key) {
                    let w_idx = indices[&w_key];
                    if let Some(u_low) = lowlink.get_mut(&u_key) {
                        *u_low = (*u_low).min(w_idx);
                    }
                }
            } else {
                let finished = dfs.pop();
                if let (Some(fin), Some(parent)) = (finished, dfs.last())
                    && let Some(&fin_low) = lowlink.get(&fin.key)
                    && let Some(p_low) = lowlink.get_mut(&parent.key)
                {
                    *p_low = (*p_low).min(fin_low);
                }
                if indices.get(&u_key) == lowlink.get(&u_key) {
                    let mut members: Vec<((ClassId, String), ExpandedExportNode)> = Vec::new();
                    let mut scc_set: HashSet<(ClassId, String)> = HashSet::new();
                    while let Some((m_key, m_exp)) = scc_stack.pop() {
                        on_stack.remove(&m_key);
                        scc_set.insert(m_key.clone());
                        let done = m_key == u_key;
                        members.push((m_key, m_exp));
                        if done {
                            break;
                        }
                    }

                    let mut slot_set = BTreeSet::new();
                    let mut ns_set = BTreeSet::new();
                    let mut json_consts = Vec::new();
                    let mut external_imports = Vec::new();
                    let mut direct_unresolved = false;
                    let mut has_external_star = false;

                    // Process in discovery order (`members` was popped in reverse).
                    let memo_ref = self.export_memo.borrow();
                    for (_, m_exp) in members.iter().rev() {
                        slot_set.extend(m_exp.base.slots.iter().copied());
                        ns_set.extend(m_exp.base.namespace_classes.iter().copied());
                        for &jc in &m_exp.base.json_consts {
                            if !json_consts.contains(&jc) {
                                json_consts.push(jc);
                            }
                        }
                        for &ext_imp in &m_exp.base.external_imports {
                            if !external_imports.contains(&ext_imp) {
                                external_imports.push(ext_imp);
                            }
                        }
                        direct_unresolved |= m_exp.base.direct_unresolved;
                        has_external_star |= m_exp.base.has_external_star;

                        for (target_key, edge_kind) in &m_exp.edges {
                            if scc_set.contains(target_key) {
                                continue;
                            }
                            if let Some(child) = memo_ref.get(target_key) {
                                slot_set.extend(child.slots.iter().copied());
                                ns_set.extend(child.namespace_classes.iter().copied());
                                for &jc in &child.json_consts {
                                    if !json_consts.contains(&jc) {
                                        json_consts.push(jc);
                                    }
                                }
                                for &ext_imp in &child.external_imports {
                                    if !external_imports.contains(&ext_imp) {
                                        external_imports.push(ext_imp);
                                    }
                                }
                                direct_unresolved |= child.direct_unresolved;
                                has_external_star |= child.has_external_star;
                                if *edge_kind == ExportEdgeKind::Indirect && !child.found_any() {
                                    direct_unresolved = true;
                                }
                            } else {
                                direct_unresolved = true;
                            }
                        }
                    }
                    drop(memo_ref);

                    // If an `Indirect` edge stayed wholly inside the SCC and the SCC
                    // found no binding, `!found_any()` in `to_target()` already marks
                    // `unresolved_external = true`; if an `Indirect` edge inside the
                    // SCC coexisted with another member's binding, check in-SCC indirects.
                    let scc_entry = MemoExportEntry {
                        slots: slot_set.into_iter().collect(),
                        namespace_classes: ns_set.into_iter().collect(),
                        json_consts,
                        external_imports,
                        direct_unresolved,
                        has_external_star,
                    };
                    let mut memo_mut = self.export_memo.borrow_mut();
                    for (m_key, _) in members {
                        memo_mut.insert(m_key, scc_entry.clone());
                    }
                }
            }
        }
    }
}

fn push_unique_func(out: &mut Vec<FuncId>, fid: FuncId) {
    if !out.contains(&fid) {
        out.push(fid);
    }
}

fn const_module_id_u32(module: &Module, specifier: ValueId) -> Option<u32> {
    let root = crate::dataflow::heap::peel_movs(module, specifier);
    let cid = match module.value(root)?.def {
        erek_ir::ValueDef::Const(c) => c,
        erek_ir::ValueDef::Inst(iid) => match &module.inst(iid)?.op {
            Op::LoadConst(c) => *c,
            _ => return None,
        },
        erek_ir::ValueDef::Param(_) | erek_ir::ValueDef::ExceptionParam(_) => return None,
    };
    match module.consts.get(cid)? {
        Const::Int8(v) => Some(u32::from(*v)),
        Const::Int32(v) => Some(*v),
        Const::Int64(v) => u32::try_from(*v).ok(),
        Const::UInt64(v) => u32::try_from(*v).ok(),
        Const::Float32(bits) => {
            let f = f32::from_bits(*bits);
            if f.is_finite() && f >= 0.0 && f <= (u32::MAX as f32) && f.fract() == 0.0 {
                Some(f as u32)
            } else {
                None
            }
        }
        Const::Number(bits) => {
            let f = f64::from_bits(*bits);
            if f.is_finite() && f >= 0.0 && f <= f64::from(u32::MAX) && f.fract() == 0.0 {
                Some(f as u32)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn lookup_func_candidates_in(
    key_to_funcs: &HashMap<String, Vec<FuncId>>,
    candidates: &[String],
) -> Vec<FuncId> {
    for c in candidates {
        if let Some(fids) = key_to_funcs.get(c)
            && !fids.is_empty()
        {
            return fids.clone();
        }
    }
    for c in candidates {
        if let Some(fids) = key_to_funcs
            .get(&format!("{c}/index"))
            .or_else(|| key_to_funcs.get(&format!("{c}.index")))
            && !fids.is_empty()
        {
            return fids.clone();
        }
        if let Some(stem) = c
            .strip_suffix("/index")
            .or_else(|| c.strip_suffix(".index"))
            && let Some(fids) = key_to_funcs.get(stem)
            && !fids.is_empty()
        {
            return fids.clone();
        }
    }
    Vec::new()
}

fn lookup_candidates_in(
    key_to_class: &HashMap<String, ClassId>,
    candidates: &[String],
) -> Option<ClassId> {
    if let Some(cid) = candidates.iter().find_map(|c| key_to_class.get(c).copied()) {
        return Some(cid);
    }
    for c in candidates {
        if let Some(&cid) = key_to_class
            .get(&format!("{c}/index"))
            .or_else(|| key_to_class.get(&format!("{c}.index")))
        {
            return Some(cid);
        }
        if let Some(stem) = c
            .strip_suffix("/index")
            .or_else(|| c.strip_suffix(".index"))
            && let Some(&cid) = key_to_class.get(stem)
        {
            return Some(cid);
        }
    }
    None
}

fn resolve_spec_with(
    module: &Module,
    chain: &SpecifierPolicyChain,
    class_rel_path: &BTreeMap<ClassId, String>,
    key_to_class: &HashMap<String, ClassId>,
    from_cid: ClassId,
    spec_sym: Sym,
) -> Option<ClassId> {
    let raw = sym_str(module, spec_sym);
    if raw.is_empty() || chain.is_external_sdk(raw) {
        return None;
    }
    if raw.starts_with("./") || raw.starts_with("../") {
        let base = class_rel_path.get(&from_cid)?;
        let resolved = if base.contains('/') {
            resolve_posix_relative(base, raw)?
        } else {
            resolve_dot_relative(base, raw)?
        };
        let stripped = strip_known_ext(&resolved);
        let mut rel_candidates = Vec::with_capacity(3);
        push_unique(&mut rel_candidates, resolved.clone());
        push_unique(&mut rel_candidates, stripped.to_owned());
        if base.contains('/') {
            push_unique(&mut rel_candidates, stripped.replace('/', "."));
        }
        return lookup_candidates_in(key_to_class, &rel_candidates);
    }
    let candidates = collect_candidates(raw, None, chain);
    lookup_candidates_in(key_to_class, &candidates)
}

fn sym_str(module: &Module, sym: Sym) -> &str {
    module.sym.resolve(sym).unwrap_or("")
}

fn strip_known_ext(path: &str) -> &str {
    for ext in [
        ".d.ets", ".d.ts", ".ets", ".ts", ".mjs", ".cjs", ".js", ".json",
    ] {
        if let Some(s) = path.strip_suffix(ext) {
            return s;
        }
    }
    path
}

fn normalize_logical_path(raw: &str, chain: &SpecifierPolicyChain) -> String {
    let peeled = chain.peel_logical_path(raw);
    let segs: Vec<&str> = peeled
        .split(['/', '\\'])
        .filter(|s| !s.is_empty() && *s != "." && *s != "..")
        .collect();
    strip_known_ext(&segs.join("/")).to_owned()
}

fn record_pkg_subpath_keys(
    pkg_subpath_classes: &mut BTreeMap<String, Vec<ClassId>>,
    cid: ClassId,
    after: &str,
    chain: &SpecifierPolicyChain,
) {
    let mut insert_one = |k: String| {
        if k.is_empty() {
            return;
        }
        let list = pkg_subpath_classes.entry(k).or_default();
        if !list.contains(&cid) {
            list.push(cid);
        }
    };
    let collapsed = chain.collapse_package_subpath(after);
    for view in [Some(after), collapsed.as_deref()].into_iter().flatten() {
        insert_one(view.to_owned());
        insert_one(view.replace('/', "."));
        let low = view.to_ascii_lowercase();
        if low != view {
            insert_one(low.clone());
            insert_one(low.replace('/', "."));
        }
        if view.len() > 6 && view[view.len() - 6..].eq_ignore_ascii_case("/index") {
            let stem = &view[..view.len() - 6];
            insert_one(stem.to_owned());
            insert_one(stem.replace('/', "."));
            let stem_low = stem.to_ascii_lowercase();
            if stem_low != stem {
                insert_one(stem_low.clone());
                insert_one(stem_low.replace('/', "."));
            }
        }
    }
}

fn push_unique(out: &mut Vec<String>, candidate: String) {
    if !candidate.is_empty() && !out.contains(&candidate) {
        out.push(candidate);
    }
}

fn collect_candidates(
    raw: &str,
    extra_norm: Option<&str>,
    chain: &SpecifierPolicyChain,
) -> Vec<String> {
    let mut out = Vec::with_capacity(10);
    push_unique(&mut out, raw.to_owned());
    push_unique(&mut out, strip_known_ext(raw).to_owned());

    if let Some((mod_name, bundle_name, import_path)) = chain
        .normalized_bundle_parts(raw)
        .filter(|(_, _, imp)| !imp.is_empty())
    {
        let imp = strip_known_ext(import_path);
        let dots = imp.replace('/', ".");
        if !bundle_name.is_empty() {
            push_unique(&mut out, format!("{bundle_name}/{imp}"));
            push_unique(&mut out, format!("{bundle_name}.{dots}"));
        }
        push_unique(&mut out, import_path.to_owned());
        push_unique(&mut out, imp.to_owned());
        push_unique(&mut out, import_path.replace('/', "."));
        push_unique(&mut out, dots.clone());
        if !bundle_name.is_empty()
            && let Some(sub) = imp.strip_prefix(&format!("{bundle_name}/"))
        {
            push_unique(&mut out, sub.to_owned());
            push_unique(&mut out, sub.replace('/', "."));
        }
        if !mod_name.is_empty() {
            if !imp.starts_with(&format!("{mod_name}/")) {
                push_unique(&mut out, format!("{mod_name}/{imp}"));
                push_unique(&mut out, format!("{mod_name}.{dots}"));
            }
            let mod_marker = format!("/{mod_name}/");
            if let Some(pos) = imp.find(&mod_marker) {
                let tail = &imp[pos + 1..];
                push_unique(&mut out, tail.to_owned());
                push_unique(&mut out, tail.replace('/', "."));
            } else if let Some((_, after_bundle)) = imp.split_once('/')
                && after_bundle == mod_name
            {
                push_unique(&mut out, after_bundle.to_owned());
            }
        }
    }

    let p = chain.peel_logical_path(raw);
    let p_no_ext = strip_known_ext(p);
    push_unique(&mut out, p.to_owned());
    push_unique(&mut out, p_no_ext.to_owned());
    push_unique(&mut out, p.replace('/', "."));
    push_unique(&mut out, p_no_ext.replace('/', "."));

    if p.contains('@') {
        push_unique(&mut out, p.replace('@', "/"));
        push_unique(&mut out, p_no_ext.replace('@', "/"));
    }

    if let Some(norm) = extra_norm {
        push_unique(&mut out, norm.to_owned());
        push_unique(&mut out, norm.replace('/', "."));
        if norm.contains('@') {
            push_unique(&mut out, norm.replace('@', "/"));
        }
    }

    out
}

fn candidate_keys(raw_name: &str, norm_no_ext: &str, chain: &SpecifierPolicyChain) -> Vec<String> {
    collect_candidates(raw_name, Some(norm_no_ext), chain)
}

fn resolve_posix_relative(from_path_no_ext: &str, rel_spec: &str) -> Option<String> {
    let mut parts: Vec<&str> = from_path_no_ext.split('/').collect();
    parts.pop();
    for seg in rel_spec.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            other => parts.push(other),
        }
    }
    Some(parts.join("/"))
}

fn resolve_dot_relative(from_dot_no_ext: &str, rel_spec: &str) -> Option<String> {
    let mut parts: Vec<&str> = from_dot_no_ext.split('.').collect();
    parts.pop();
    for seg in rel_spec.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            other => parts.push(other),
        }
    }
    Some(parts.join("."))
}

fn json_const_of(module: &Module, cls: &ClassData) -> Option<ConstId> {
    for f in &cls.fields {
        if sym_str(module, f.name) == "jsonFileContent"
            && let Some(cid) = f.initial_value
            && matches!(module.consts.get(cid), Some(Const::String(_)))
        {
            return Some(cid);
        }
    }
    None
}

pub(crate) fn is_standalone_single_module(module: &Module, harness_func: Option<FuncId>) -> bool {
    let mut non_synth = 0usize;
    let mut has_global = false;
    for (ci, cls) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        if is_metadata_class(module, cls) {
            continue;
        }
        let has_real_methods = cls
            .methods
            .iter()
            .any(|&fid| !is_synthetic_harness_func(module, fid, harness_func));
        if !has_real_methods
            && module.class_module_record(cid).is_none()
            && json_const_of(module, cls).is_none()
        {
            continue;
        }
        non_synth += 1;
        if is_global_class(module, cls) {
            has_global = true;
        }
    }
    non_synth == 1 && has_global
}

// ── Multi-`.abc` IR combiner (`merge_ir_modules` / `merge_ir_modules_owned`) ──

/// Combine multiple lifted [`Module`]s into one unified [`Module`] using
/// [`SpecifierPolicy::STANDARD`] so cross-module ES / CJS / Metro imports
/// resolve in a single whole-program call-graph, PTA, and IFDS pass.
///
/// Each input pair `(module_name, module)` has standalone `L_GLOBAL;` records
/// renamed to `L<module_name>;` with top-level `imports`/`exports`/`module_requests`
/// promoted into a [`ModuleRecord`] attached via [`ClassData::module_record`].
///
/// Prefer [`merge_ir_modules_owned`] when the caller can yield owned [`Module`]s
/// by value to avoid cloning module `0` and stream modules `1..N` one at a time.
#[must_use]
pub fn merge_ir_modules(inputs: &[(&str, &Module)]) -> Module {
    merge_ir_modules_with_policy(inputs, SpecifierPolicy::STANDARD)
}

/// Combine multiple borrowed [`Module`]s into one unified [`Module`] using an
/// explicit [`SpecifierPolicy`].
#[must_use]
pub fn merge_ir_modules_with_policy(inputs: &[(&str, &Module)], policy: SpecifierPolicy) -> Module {
    merge_ir_modules_owned_with_policy(inputs.iter().map(|&(name, m)| (name, m.clone())), policy)
}

/// Streaming by-value multi-module [`Module`] combiner using [`SpecifierPolicy::STANDARD`] (`#71`).
///
/// - **Single-element fast path**: returns `m` directly without cloning when
///   `m` already carries [`Module::module_records`] metadata, or normalizes
///   standalone `L_GLOBAL;` in-place when `m` is a standalone module.
/// - **Multi-module streaming path**: normalizes module `0` in-place as the
///   accumulator, then streams modules `1..N` one at a time by value, remapping
///   and moving each module's arenas (including [`Module::module_records`])
///   into the accumulator and dropping each input [`Module`] before advancing
///   `inputs`.
#[must_use]
pub fn merge_ir_modules_owned<I, S>(inputs: I) -> Module
where
    I: IntoIterator<Item = (S, Module)>,
    S: AsRef<str>,
{
    merge_ir_modules_owned_with_policy_chain(inputs, SpecifierPolicyChain::STANDARD)
}

/// Streaming by-value multi-module [`Module`] combiner with an explicit [`SpecifierPolicy`].
#[must_use]
pub fn merge_ir_modules_owned_with_policy<I, S>(inputs: I, policy: SpecifierPolicy) -> Module
where
    I: IntoIterator<Item = (S, Module)>,
    S: AsRef<str>,
{
    merge_ir_modules_owned_with_policy_chain(inputs, SpecifierPolicyChain::single(policy))
}

/// Streaming by-value multi-module [`Module`] combiner with a slice of [`SpecifierPolicy`] entries.
#[must_use]
pub fn merge_ir_modules_owned_with_policies<I, S>(
    modules: I,
    policies: &[SpecifierPolicy],
) -> Module
where
    I: IntoIterator<Item = (S, Module)>,
    S: AsRef<str>,
{
    merge_ir_modules_owned_with_policy_chain(modules, SpecifierPolicyChain::from(policies))
}

/// Streaming by-value multi-module [`Module`] combiner with a [`SpecifierPolicyChain`].
#[must_use]
pub fn merge_ir_modules_owned_with_policy_chain<I, S>(
    modules: I,
    chain: SpecifierPolicyChain,
) -> Module
where
    I: IntoIterator<Item = (S, Module)>,
    S: AsRef<str>,
{
    let mut iter = modules.into_iter();
    let Some((first_name, mut out)) = iter.next() else {
        return Module::new();
    };
    let Some((second_name, second_mod)) = iter.next() else {
        if out.dialect == Dialect::StaticArkTS || !out.module_records.is_empty() {
            return out;
        }
        normalize_module_in_place(&mut out, first_name.as_ref(), &chain);
        return out;
    };

    normalize_module_in_place(&mut out, first_name.as_ref(), &chain);
    drop(first_name);

    append_module_owned(&mut out, second_name.as_ref(), second_mod, &chain);
    drop(second_name);

    for (mod_name, src) in iter {
        append_module_owned(&mut out, mod_name.as_ref(), src, &chain);
    }
    out
}

fn normalize_module_in_place(m: &mut Module, mod_name: &str, chain: &SpecifierPolicyChain) {
    if m.dialect == Dialect::StaticArkTS {
        return;
    }
    let standalone = is_standalone_single_module(m, None);
    let top_imports = std::mem::take(&mut m.imports);
    let top_exports = std::mem::take(&mut m.exports);
    let top_reqs = std::mem::take(&mut m.module_requests);
    if !standalone {
        return;
    }

    let mod_clean = chain.strip_descriptor(mod_name);
    let has_top_esm = !top_imports.is_empty() || !top_exports.is_empty() || !top_reqs.is_empty();
    let renamed_syms = (!mod_clean.is_empty()).then(|| {
        let d = m.sym.intern(&format!("L{mod_clean};"));
        let n = m.sym.intern(mod_clean);
        (d, n)
    });
    let global_indices: Vec<usize> = (0..m.classes.len())
        .filter(|&ci| {
            is_global_class(m, &m.classes[ci])
                && !is_static_global_or_dialect_class(m, &m.classes[ci])
        })
        .collect();
    for ci in global_indices {
        let cid = ClassId::new(ci as u32);
        if let Some((new_desc, new_name)) = renamed_syms {
            m.classes[ci].descriptor = new_desc;
            m.classes[ci].name = new_name;
            if m.classes[ci].role == ClassRole::Global {
                m.classes[ci].role = if has_top_esm || m.classes[ci].module_record.is_some() {
                    ClassRole::ModuleRecord
                } else {
                    ClassRole::Normal
                };
            }
            if let Some(mrid) = m.classes[ci].module_record {
                let should_rename = m
                    .module_record(mrid)
                    .and_then(|rec| m.sym.resolve(rec.name))
                    .is_some_and(|s| s.is_empty() || s == "L_GLOBAL;" || s == "_GLOBAL");
                if should_rename && let Some(rec) = m.module_record_mut(mrid) {
                    rec.name = new_name;
                }
            }
        }
        if m.classes[ci].module_record.is_none() && has_top_esm {
            let entry_func = m.classes[ci].methods.iter().copied().find(|&fid| {
                m.func(fid).is_some_and(|fd| {
                    !fd.is_external && !fd.blocks.is_empty() && is_module_init_func(m, fd)
                })
            });
            let rec_name = m.classes[ci].name;
            m.add_module_record(ModuleRecord {
                name: rec_name,
                owner_class: Some(cid),
                entry_func,
                kind: ModuleRecordKind::Esm(EsModule {
                    imports: top_imports.clone(),
                    exports: top_exports.clone(),
                    module_requests: top_reqs.clone(),
                }),
            });
            m.classes[ci].role = ClassRole::ModuleRecord;
        }
    }
}

struct AppendRemapper<'a> {
    sym_map: &'a [Sym],
    dst_sym: &'a mut SymbolTable,
    oob_empty_sym: Option<Sym>,
    const_map: &'a [ConstId],
    class_offset: u32,
    func_offset: u32,
    block_offset: u32,
    inst_offset: u32,
    value_offset: u32,
    module_record_offset: u32,
}

impl IdRemapper for AppendRemapper<'_> {
    #[inline]
    fn remap_sym(&mut self, id: Sym) -> Sym {
        self.sym_map.get(id.index()).copied().unwrap_or_else(|| {
            *self
                .oob_empty_sym
                .get_or_insert_with(|| self.dst_sym.intern(""))
        })
    }

    #[inline]
    fn remap_const(&mut self, id: ConstId) -> ConstId {
        self.const_map.get(id.index()).copied().unwrap_or(id)
    }

    #[inline]
    fn remap_class(&mut self, id: ClassId) -> ClassId {
        ClassId::new(self.class_offset.wrapping_add(id.raw()))
    }

    #[inline]
    fn remap_func(&mut self, id: FuncId) -> FuncId {
        FuncId::new(self.func_offset.wrapping_add(id.raw()))
    }

    #[inline]
    fn remap_block(&mut self, id: BlockId) -> BlockId {
        BlockId::new(self.block_offset.wrapping_add(id.raw()))
    }

    #[inline]
    fn remap_inst(&mut self, id: InstId) -> InstId {
        InstId::new(self.inst_offset.wrapping_add(id.raw()))
    }

    #[inline]
    fn remap_value(&mut self, id: ValueId) -> ValueId {
        ValueId::new(self.value_offset.wrapping_add(id.raw()))
    }

    #[inline]
    fn remap_module_record(&mut self, id: ModuleRecordId) -> ModuleRecordId {
        ModuleRecordId::new(self.module_record_offset.wrapping_add(id.raw()))
    }
}

fn append_module_owned(
    dst: &mut Module,
    mod_name: &str,
    mut src: Module,
    chain: &SpecifierPolicyChain,
) {
    normalize_module_in_place(&mut src, mod_name, chain);

    let class_offset = dst.classes.len() as u32;
    let func_offset = dst.functions.len() as u32;
    let block_offset = dst.blocks.len() as u32;
    let inst_offset = dst.insts.len() as u32;
    let value_offset = dst.values.len() as u32;
    let module_record_offset = dst.module_records.len() as u32;

    let mut sym_map = Vec::with_capacity(src.sym.len());
    for i in 0..src.sym.len() {
        let s = Sym::new(i as u32);
        let mapped = match src.sym.raw_mutf8(s) {
            Some(raw) => dst.sym.intern_raw_mutf8(raw),
            None => dst.sym.intern(src.sym.resolve(s).unwrap_or("")),
        };
        sym_map.push(mapped);
    }
    src.sym = SymbolTable::new();
    src.sym.drop_index();

    let mut oob_empty_sym = None;
    let const_map = remap_consts_into(
        &src.consts,
        &mut dst.consts,
        &sym_map,
        &mut dst.sym,
        &mut oob_empty_sym,
        func_offset,
    );
    src.consts = ConstPool::new();
    src.consts.drop_index();

    let mut remapper = AppendRemapper {
        sym_map: &sym_map,
        dst_sym: &mut dst.sym,
        oob_empty_sym,
        const_map: &const_map,
        class_offset,
        func_offset,
        block_offset,
        inst_offset,
        value_offset,
        module_record_offset,
    };
    remap_module_body(&mut src, &mut remapper);

    dst.classes.append(&mut src.classes);
    dst.module_records.append(&mut src.module_records);
    dst.functions.append(&mut src.functions);
    dst.blocks.append(&mut src.blocks);
    dst.insts.append(&mut src.insts);
    dst.values.append(&mut src.values);
}

fn remap_consts_into(
    src_consts: &ConstPool,
    dst_consts: &mut ConstPool,
    sym_map: &[Sym],
    dst_sym: &mut SymbolTable,
    oob_empty_sym: &mut Option<Sym>,
    func_offset: u32,
) -> Vec<ConstId> {
    enum ConstVisit {
        Enter(ConstId),
        FinishArray(ConstId, Vec<ConstId>),
        FinishTypedArray(ConstId, erek_ir::TypedArrayTag, Vec<ConstId>),
        FinishObject(ConstId, Vec<ConstId>, Vec<ConstId>),
        FinishBufferRef(ConstId, ConstId),
    }

    let mut map_sym = |s: Sym| -> Sym {
        sym_map
            .get(s.index())
            .copied()
            .unwrap_or_else(|| *oob_empty_sym.get_or_insert_with(|| dst_sym.intern("")))
    };

    let len = src_consts.len();
    let mut mapped: Vec<Option<ConstId>> = vec![None; len];
    let mut in_progress: HashSet<ConstId> = HashSet::new();
    let mut undef_fallback: Option<ConstId> = None;
    let mut stack: Vec<ConstVisit> = Vec::new();

    for root_idx in 0..len {
        let root_cid = ConstId::new(root_idx as u32);
        if mapped[root_idx].is_some() {
            continue;
        }
        stack.push(ConstVisit::Enter(root_cid));
        while let Some(step) = stack.pop() {
            match step {
                ConstVisit::Enter(cid) => {
                    let Some(slot) = mapped.get(cid.index()) else {
                        continue;
                    };
                    if slot.is_some() || !in_progress.insert(cid) {
                        continue;
                    }
                    let leaf = match src_consts.get(cid) {
                        None | Some(Const::Undefined) => Some(Const::Undefined),
                        Some(Const::Hole) => Some(Const::Hole),
                        Some(Const::Null) => Some(Const::Null),
                        Some(Const::Bool(b)) => Some(Const::Bool(*b)),
                        Some(Const::Int8(v)) => Some(Const::Int8(*v)),
                        Some(Const::Int32(v)) => Some(Const::Int32(*v)),
                        Some(Const::Float32(bits)) => Some(Const::Float32(*bits)),
                        Some(Const::Number(bits)) => Some(Const::Number(*bits)),
                        Some(Const::Int64(v)) => Some(Const::Int64(*v)),
                        Some(Const::UInt64(v)) => Some(Const::UInt64(*v)),
                        Some(Const::Accessor(v)) => Some(Const::Accessor(*v)),
                        Some(Const::MethodAffiliate(v)) => Some(Const::MethodAffiliate(*v)),
                        Some(Const::BuiltinTypeIndex(v)) => Some(Const::BuiltinTypeIndex(*v)),
                        Some(Const::EtsImplements(s)) => Some(Const::EtsImplements(map_sym(*s))),
                        Some(Const::LitNull(v)) => Some(Const::LitNull(*v)),
                        Some(Const::String(s)) => Some(Const::String(map_sym(*s))),
                        Some(Const::BigInt(s)) => Some(Const::BigInt(map_sym(*s))),
                        Some(Const::MethodRef { func, kind }) => Some(Const::MethodRef {
                            func: FuncId::new(func_offset.wrapping_add(func.raw())),
                            kind: *kind,
                        }),
                        Some(Const::ArrayLiteral(items)) => {
                            let items_cloned = items.clone();
                            stack.push(ConstVisit::FinishArray(cid, items.clone()));
                            for &ch in items_cloned.iter().rev() {
                                if mapped.get(ch.index()).is_some_and(Option::is_none) {
                                    stack.push(ConstVisit::Enter(ch));
                                }
                            }
                            None
                        }
                        Some(Const::TypedArrayLiteral { tag, items }) => {
                            let items_cloned = items.clone();
                            stack.push(ConstVisit::FinishTypedArray(cid, *tag, items.clone()));
                            for &ch in items_cloned.iter().rev() {
                                if mapped.get(ch.index()).is_some_and(Option::is_none) {
                                    stack.push(ConstVisit::Enter(ch));
                                }
                            }
                            None
                        }
                        Some(Const::ObjectLiteral { keys, values }) => {
                            let keys_cloned = keys.clone();
                            let values_cloned = values.clone();
                            stack.push(ConstVisit::FinishObject(cid, keys.clone(), values.clone()));
                            for &ch in values_cloned.iter().rev() {
                                if mapped.get(ch.index()).is_some_and(Option::is_none) {
                                    stack.push(ConstVisit::Enter(ch));
                                }
                            }
                            for &ch in keys_cloned.iter().rev() {
                                if mapped.get(ch.index()).is_some_and(Option::is_none) {
                                    stack.push(ConstVisit::Enter(ch));
                                }
                            }
                            None
                        }
                        Some(Const::LiteralBufferRef(inner)) => {
                            let inner_id = *inner;
                            stack.push(ConstVisit::FinishBufferRef(cid, inner_id));
                            if mapped.get(inner_id.index()).is_some_and(Option::is_none) {
                                stack.push(ConstVisit::Enter(inner_id));
                            }
                            None
                        }
                    };
                    if let Some(c) = leaf {
                        in_progress.remove(&cid);
                        mapped[cid.index()] = Some(dst_consts.push(c));
                    }
                }
                ConstVisit::FinishArray(cid, items) => {
                    in_progress.remove(&cid);
                    let mut out_items = Vec::with_capacity(items.len());
                    for ch in items {
                        let m = match mapped.get(ch.index()).copied().flatten() {
                            Some(id) => id,
                            None => *undef_fallback
                                .get_or_insert_with(|| dst_consts.push(Const::Undefined)),
                        };
                        out_items.push(m);
                    }
                    mapped[cid.index()] = Some(dst_consts.push(Const::ArrayLiteral(out_items)));
                }
                ConstVisit::FinishTypedArray(cid, tag, items) => {
                    in_progress.remove(&cid);
                    let mut out_items = Vec::with_capacity(items.len());
                    for ch in items {
                        let m = match mapped.get(ch.index()).copied().flatten() {
                            Some(id) => id,
                            None => *undef_fallback
                                .get_or_insert_with(|| dst_consts.push(Const::Undefined)),
                        };
                        out_items.push(m);
                    }
                    mapped[cid.index()] = Some(dst_consts.push(Const::TypedArrayLiteral {
                        tag,
                        items: out_items,
                    }));
                }
                ConstVisit::FinishObject(cid, keys, values) => {
                    in_progress.remove(&cid);
                    let mut out_keys = Vec::with_capacity(keys.len());
                    for ch in keys {
                        let m = match mapped.get(ch.index()).copied().flatten() {
                            Some(id) => id,
                            None => *undef_fallback
                                .get_or_insert_with(|| dst_consts.push(Const::Undefined)),
                        };
                        out_keys.push(m);
                    }
                    let mut out_values = Vec::with_capacity(values.len());
                    for ch in values {
                        let m = match mapped.get(ch.index()).copied().flatten() {
                            Some(id) => id,
                            None => *undef_fallback
                                .get_or_insert_with(|| dst_consts.push(Const::Undefined)),
                        };
                        out_values.push(m);
                    }
                    mapped[cid.index()] = Some(dst_consts.push(Const::ObjectLiteral {
                        keys: out_keys,
                        values: out_values,
                    }));
                }
                ConstVisit::FinishBufferRef(cid, inner) => {
                    in_progress.remove(&cid);
                    let m = match mapped.get(inner.index()).copied().flatten() {
                        Some(id) => id,
                        None => {
                            *undef_fallback.get_or_insert_with(|| dst_consts.push(Const::Undefined))
                        }
                    };
                    mapped[cid.index()] = Some(dst_consts.push(Const::LiteralBufferRef(m)));
                }
            }
        }
    }

    mapped
        .into_iter()
        .map(|opt| opt.unwrap_or_else(|| dst_consts.push(Const::Undefined)))
        .collect()
}

#[cfg(test)]
mod tests;
