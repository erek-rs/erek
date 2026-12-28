//! Incremental pre-analysis index cache ([`PrepareCtx`]) and immutable shared
//! whole-module structural fact bundle ([`ModuleFacts`]).
//!
//! Eliminates redundant `O(|Module|)` whole-module scans across platform
//! preparation, lifecycle entry planning, reactive model harvesting,
//! [`crate::callgraph::ClosedDispatchIndex`], and Rung-2 pointer analysis
//! (including `1-CFA` → `0-CFA` adaptive retries):
//!
//! 1. [`PrepareCtx`] accumulates [`ModuleLinkTable`], [`StaticLexEnvIndex`],
//!    [`CoroutineIndex`], [`ModuleUses`], and engine-neutral type-erased
//!    platform scan extensions during copy-on-first-write module preparation
//!    ([`crate::AnalysisPlatform::prepare_module_cow`]) and tail-only
//!    [`crate::lifecycle::EntryPlan::append`] harness synthesis
//!    ([`PrepareCtx::extend_tail_appended`]).
//! 2. [`PrepareCtx::freeze`] / [`PrepareCtx::try_freeze`] seals the accumulated
//!    tables into a `Send + Sync` `Arc<ModuleFacts>` stamped with the exact
//!    [`ModuleShape`] arena watermark so downstream solvers reuse the prebuilt
//!    `Arc` indexes directly whenever `facts.matches_module(module)` holds (and
//!    transparently fall back to fresh builds if the module was subsequently
//!    mutated).

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use erek_ir::consts::{ConstPool, ConstView, LitMethodKind, ObjectEntry, TypedArrayTag};
use erek_ir::frame::{FrameAbi, FrameSlots};
use erek_ir::function::{
    Block, Catch, ColumnEntry, DebugData, Edge, EdgeKind, FunctionData, Inst, LineEntry, Loc,
    LocalName, LocalScope, TryRegion, Value, ValueDef,
};
use erek_ir::id::{ClassId, ConstId, Sym};
use erek_ir::module::{
    AnnValue, Annotation, ClassData, ClassRole, Dialect, EsModule, ExportDecl, FieldData, FuncRole,
    FunctionKind, ImportDecl, Modifiers, Module, ModuleRecord, ModuleRecordKind, ModuleRequest,
    Signature, SourceLang, StaticCallableRole, StaticClassType, StaticFnThrowKind,
    StaticNominalRole,
};
use erek_ir::op::{
    BinOp, CallKind, Capture, CmpOp, DefineClassData, EnvBase, EtsAsyncKind, LexEnvKind,
    MemberAttrs, ModuleVarKind, Op, OwnStoreKind, PhiInput, PropKey, StaticBinOp, StaticCmpOp,
    StaticCmpTy, StaticElemTy, StaticScalarTy, StaticUnOp, SuperCheck, SuperKey, SwitchCase,
    SwitchData, UnOp,
};
use erek_ir::symbol::SymbolTable;
use erek_ir::ty::{DynPrim, StaticTy, Ty};
use erek_ir::usedef::ModuleUses;

use crate::callgraph::ReactiveModelIndex;
use crate::control::CoroutineIndex;
use crate::dataflow::StaticLexEnvIndex;
use crate::execution::{CancelToken, ExecutionError, check_cancel};
use crate::module_link::{ModuleLinkTable, SpecifierPolicyChain};

/// Compact structural arena-length watermark and 128-bit content digest of an
/// [`erek_ir::Module`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ModuleShape {
    /// Saturated `u32` length of [`Module::classes`].
    pub classes: u32,
    /// Saturated `u32` length of [`Module::functions`].
    pub funcs: u32,
    /// Saturated `u32` length of [`Module::blocks`].
    pub blocks: u32,
    /// Saturated `u32` length of [`Module::insts`].
    pub insts: u32,
    /// Saturated `u32` length of [`Module::values`].
    pub values: u32,
    /// Saturated `u32` length of [`Module::consts`].
    pub consts: u32,
    /// Saturated `u32` length of [`Module::sym`].
    pub syms: u32,
    /// Saturated `u32` length of [`Module::module_records`].
    pub module_records: u32,
    /// Saturated `u32` length of [`Module::imports`].
    pub imports: u32,
    /// Saturated `u32` length of [`Module::exports`].
    pub exports: u32,
    /// Saturated `u32` length of [`Module::module_requests`].
    pub module_requests: u32,
    /// Deterministic 128-bit structural digest across all arenas, symbols,
    /// constants, types, opcodes, operands, and module-record declarations.
    pub digest: [u64; 2],
}

#[inline]
fn sat_len_u32(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX)
}

#[inline]
fn exact_len_matches(recorded: u32, actual: usize) -> bool {
    recorded != u32::MAX && usize::try_from(recorded) == Ok(actual)
}

impl ModuleShape {
    /// Capture the current structural watermark and 128-bit content digest of
    /// `module` (saturating any arena length `>= u32::MAX` to `u32::MAX`).
    #[must_use]
    pub fn of(module: &Module) -> Self {
        Self {
            classes: sat_len_u32(module.classes.len()),
            funcs: sat_len_u32(module.functions.len()),
            blocks: sat_len_u32(module.blocks.len()),
            insts: sat_len_u32(module.insts.len()),
            values: sat_len_u32(module.values.len()),
            consts: sat_len_u32(module.consts.len()),
            syms: sat_len_u32(module.sym.len()),
            module_records: sat_len_u32(module.module_records.len()),
            imports: sat_len_u32(module.imports.len()),
            exports: sat_len_u32(module.exports.len()),
            module_requests: sat_len_u32(module.module_requests.len()),
            digest: compute_module_digest(module),
        }
    }

    #[inline]
    const fn has_saturated_field(&self) -> bool {
        self.classes == u32::MAX
            || self.funcs == u32::MAX
            || self.blocks == u32::MAX
            || self.insts == u32::MAX
            || self.values == u32::MAX
            || self.consts == u32::MAX
            || self.syms == u32::MAX
            || self.module_records == u32::MAX
            || self.imports == u32::MAX
            || self.exports == u32::MAX
            || self.module_requests == u32::MAX
    }

    /// Return `true` iff `module`'s exact `usize` arena and table lengths match
    /// `self` (never matching saturated `u32::MAX` sentinels) **and**
    /// `module`'s 128-bit structural digest equals [`Self::digest`].
    #[must_use]
    pub fn matches(&self, module: &Module) -> bool {
        exact_len_matches(self.classes, module.classes.len())
            && exact_len_matches(self.funcs, module.functions.len())
            && exact_len_matches(self.blocks, module.blocks.len())
            && exact_len_matches(self.insts, module.insts.len())
            && exact_len_matches(self.values, module.values.len())
            && exact_len_matches(self.consts, module.consts.len())
            && exact_len_matches(self.syms, module.sym.len())
            && exact_len_matches(self.module_records, module.module_records.len())
            && exact_len_matches(self.imports, module.imports.len())
            && exact_len_matches(self.exports, module.exports.len())
            && exact_len_matches(self.module_requests, module.module_requests.len())
            && compute_module_digest(module) == self.digest
    }
}

const ARENA_TAG_DIALECT: u8 = 0;
const ARENA_TAG_SYM: u8 = 1;
const ARENA_TAG_CONST: u8 = 2;
const ARENA_TAG_CLASS: u8 = 3;
const ARENA_TAG_FUNC: u8 = 4;
const ARENA_TAG_BLOCK: u8 = 5;
const ARENA_TAG_VALUE: u8 = 6;
const ARENA_TAG_INST: u8 = 7;
const ARENA_TAG_MOD_REC: u8 = 8;
const ARENA_TAG_IMPORT: u8 = 9;
const ARENA_TAG_EXPORT: u8 = 10;
const ARENA_TAG_MOD_REQ: u8 = 11;

#[inline]
const fn digest_from_u128(acc: u128) -> [u64; 2] {
    [acc as u64, (acc >> 64) as u64]
}

/// Deterministic two-lane 128-bit SplitMix64 + Murmur3-64 structural mixer.
struct DualHasher {
    h0: u64,
    h1: u64,
}

impl DualHasher {
    const SEED0: u64 = 0x9e37_79b9_7f4a_7c15;
    const SEED1: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    const fn new() -> Self {
        Self {
            h0: Self::SEED0,
            h1: Self::SEED1,
        }
    }

    #[inline]
    fn seeded(arena_tag: u8, index: u32) -> Self {
        let mut h = Self {
            h0: Self::SEED0,
            h1: Self::SEED1,
        };
        h.mix_u64((u64::from(arena_tag) << 32) | u64::from(index));
        h
    }

    #[inline]
    const fn mix_lane0(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    const fn mix_lane1(mut z: u64) -> u64 {
        z = (z ^ (z >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
        z = (z ^ (z >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        z ^ (z >> 33)
    }

    #[inline]
    fn mix_u64(&mut self, v: u64) {
        self.h0 = Self::mix_lane0(self.h0 ^ v.wrapping_add(Self::SEED0));
        self.h1 = Self::mix_lane1(self.h1.rotate_left(17) ^ v.wrapping_add(Self::SEED1));
    }

    #[inline]
    fn mix_u32(&mut self, v: u32) {
        self.mix_u64(u64::from(v));
    }

    #[inline]
    fn mix_u16(&mut self, v: u16) {
        self.mix_u64(u64::from(v));
    }

    #[inline]
    fn mix_u8(&mut self, v: u8) {
        self.mix_u64(u64::from(v));
    }

    #[inline]
    fn mix_bool(&mut self, v: bool) {
        self.mix_u8(u8::from(v));
    }

    #[inline]
    fn mix_opt_u32(&mut self, opt: Option<u32>) {
        match opt {
            None => self.mix_u8(0),
            Some(v) => {
                self.mix_u8(1);
                self.mix_u32(v);
            }
        }
    }

    fn mix_bytes(&mut self, bytes: &[u8]) {
        self.mix_u64(bytes.len() as u64);
        let (chunks, rem) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.mix_u64(u64::from_le_bytes(*chunk));
        }
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            tail |= 0x80u64 << (rem.len() * 8);
            self.mix_u64(tail);
        }
    }

    #[inline]
    const fn finish(self) -> [u64; 2] {
        [Self::mix_lane0(self.h0), Self::mix_lane1(self.h1)]
    }

    #[inline]
    const fn finish_u128(self) -> u128 {
        let [d0, d1] = self.finish();
        (d0 as u128) | ((d1 as u128) << 64)
    }
}

#[derive(Default)]
struct ModifiersBitsHasher(u64);

impl std::hash::Hasher for ModifiersBitsHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 << 8) | u64::from(b);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = u64::from(i);
    }
}

#[inline]
fn hash_modifiers(h: &mut DualHasher, m: Modifiers) {
    let mut ext = ModifiersBitsHasher::default();
    std::hash::Hash::hash(&m, &mut ext);
    h.mix_u64(ext.0);
}

#[inline]
fn hash_dialect(h: &mut DualHasher, d: Dialect) {
    h.mix_u8(match d {
        Dialect::DynamicEcma => 0,
        Dialect::StaticArkTS => 1,
    });
}

#[inline]
fn hash_source_lang(h: &mut DualHasher, lang: SourceLang) {
    h.mix_u8(match lang {
        SourceLang::EcmaScript => 0,
        SourceLang::TypeScript => 1,
        SourceLang::ArkTS => 2,
    });
}

#[inline]
fn hash_class_role(h: &mut DualHasher, role: ClassRole) {
    h.mix_u8(match role {
        ClassRole::Normal => 0,
        ClassRole::Global => 1,
        ClassRole::ModuleRecord => 2,
        ClassRole::Metadata => 3,
    });
}

#[inline]
fn hash_func_role(h: &mut DualHasher, role: FuncRole) {
    h.mix_u8(match role {
        FuncRole::Normal => 0,
        FuncRole::ModuleInit => 1,
        FuncRole::ClassStaticInit => 2,
        FuncRole::SyntheticHarness => 3,
    });
}

#[inline]
fn hash_function_kind(h: &mut DualHasher, kind: FunctionKind) {
    h.mix_u8(match kind {
        FunctionKind::Function => 0,
        FunctionKind::Constructor => 1,
        FunctionKind::Getter => 2,
        FunctionKind::Setter => 3,
        FunctionKind::Generator => 4,
        FunctionKind::Async => 5,
        FunctionKind::AsyncGenerator => 6,
        FunctionKind::Arrow => 7,
        FunctionKind::AsyncArrow => 8,
    });
}

#[inline]
fn hash_static_callable_role(h: &mut DualHasher, role: StaticCallableRole) {
    match role {
        StaticCallableRole::Regular => h.mix_u8(0),
        StaticCallableRole::AccessorGetter => h.mix_u8(1),
        StaticCallableRole::AccessorSetter => h.mix_u8(2),
        StaticCallableRole::AsyncImpl => h.mix_u8(3),
        StaticCallableRole::ClosureInvoke {
            fixed_arity,
            has_rest,
        } => {
            h.mix_u8(4);
            match fixed_arity {
                None => h.mix_u8(0),
                Some(a) => {
                    h.mix_u8(1);
                    h.mix_u8(a);
                }
            }
            h.mix_bool(has_rest);
        }
        StaticCallableRole::LambdaBody => h.mix_u8(5),
    }
}

#[inline]
fn hash_frame_abi(h: &mut DualHasher, abi: FrameAbi) {
    let FrameAbi {
        slots: FrameSlots {
            func,
            new_target,
            this,
        },
        has_extra_argc,
        explicit,
    } = abi;
    let packed = u8::from(func)
        | (u8::from(new_target) << 1)
        | (u8::from(this) << 2)
        | (u8::from(has_extra_argc) << 3)
        | (u8::from(explicit) << 4);
    h.mix_u8(packed);
}

#[inline]
fn hash_dyn_prim(h: &mut DualHasher, p: DynPrim) {
    h.mix_u8(match p {
        DynPrim::Undefined => 0,
        DynPrim::Null => 1,
        DynPrim::Bool => 2,
        DynPrim::Number => 3,
        DynPrim::String => 4,
        DynPrim::Symbol => 5,
        DynPrim::BigInt => 6,
        DynPrim::Object => 7,
    });
}

#[inline]
fn hash_static_ty(h: &mut DualHasher, sty: StaticTy) {
    match sty {
        StaticTy::U1 => h.mix_u8(0),
        StaticTy::I8 => h.mix_u8(1),
        StaticTy::U8 => h.mix_u8(2),
        StaticTy::I16 => h.mix_u8(3),
        StaticTy::U16 => h.mix_u8(4),
        StaticTy::I32 => h.mix_u8(5),
        StaticTy::U32 => h.mix_u8(6),
        StaticTy::I64 => h.mix_u8(7),
        StaticTy::U64 => h.mix_u8(8),
        StaticTy::F32 => h.mix_u8(9),
        StaticTy::F64 => h.mix_u8(10),
        StaticTy::Reference(cid) => {
            h.mix_u8(11);
            h.mix_u32(cid.raw());
        }
        StaticTy::Void => h.mix_u8(12),
    }
}

/// Iteratively hash [`Ty`] (including arbitrarily nested [`Ty::Union`] trees)
/// using an explicit caller-reused workstack with zero call-stack recursion.
fn hash_ir_ty<'a>(h: &mut DualHasher, root: &'a Ty, stack: &mut Vec<(&'a [Ty], usize)>) {
    match root {
        Ty::Any => h.mix_u8(0),
        Ty::Never => h.mix_u8(1),
        Ty::DynPrim(p) => {
            h.mix_u8(2);
            hash_dyn_prim(h, *p);
        }
        Ty::Static(s) => {
            h.mix_u8(3);
            hash_static_ty(h, *s);
        }
        Ty::Unknown => h.mix_u8(4),
        Ty::Union(xs) => {
            h.mix_u8(5);
            h.mix_u64(xs.len() as u64);
            stack.clear();
            if !xs.is_empty() {
                stack.push((xs, 0));
            }
            while let Some((slice, idx)) = stack.last_mut() {
                if *idx >= slice.len() {
                    stack.pop();
                    continue;
                }
                let i = *idx;
                *idx += 1;
                match &slice[i] {
                    Ty::Any => h.mix_u8(0),
                    Ty::Never => h.mix_u8(1),
                    Ty::DynPrim(p) => {
                        h.mix_u8(2);
                        hash_dyn_prim(h, *p);
                    }
                    Ty::Static(s) => {
                        h.mix_u8(3);
                        hash_static_ty(h, *s);
                    }
                    Ty::Unknown => h.mix_u8(4),
                    Ty::Union(sub) => {
                        h.mix_u8(5);
                        h.mix_u64(sub.len() as u64);
                        if !sub.is_empty() {
                            stack.push((sub, 0));
                        }
                    }
                }
            }
        }
    }
}

fn hash_static_nominal_role(h: &mut DualHasher, role: StaticNominalRole) {
    match role {
        StaticNominalRole::Regular => h.mix_u8(0),
        StaticNominalRole::ObjectRoot => h.mix_u8(1),
        StaticNominalRole::NullType => h.mix_u8(2),
        StaticNominalRole::BoxedPrimitive(sty) => {
            h.mix_u8(3);
            hash_static_ty(h, sty);
        }
        StaticNominalRole::StringType => h.mix_u8(4),
        StaticNominalRole::BigIntType => h.mix_u8(5),
        StaticNominalRole::Promise => h.mix_u8(6),
        StaticNominalRole::ResizableArray { readonly } => {
            h.mix_u8(7);
            h.mix_bool(readonly);
        }
        StaticNominalRole::BaseEnum => h.mix_u8(8),
        StaticNominalRole::FunctionalInterface {
            fixed_arity,
            has_rest,
            throwing,
        } => {
            h.mix_u8(9);
            match fixed_arity {
                None => h.mix_u8(0),
                Some(a) => {
                    h.mix_u8(1);
                    h.mix_u8(a);
                }
            }
            h.mix_bool(has_rest);
            h.mix_u8(match throwing {
                StaticFnThrowKind::NonThrowing => 0,
                StaticFnThrowKind::Throwing => 1,
                StaticFnThrowKind::Rethrowing => 2,
            });
        }
        StaticNominalRole::LambdaBase {
            fixed_arity,
            has_rest,
        } => {
            h.mix_u8(10);
            match fixed_arity {
                None => h.mix_u8(0),
                Some(a) => {
                    h.mix_u8(1);
                    h.mix_u8(a);
                }
            }
            h.mix_bool(has_rest);
        }
        StaticNominalRole::LambdaCarrier => h.mix_u8(11),
        StaticNominalRole::InterfaceObjectLiteral => h.mix_u8(12),
        StaticNominalRole::PartialWrapper => h.mix_u8(13),
    }
}

fn hash_static_class_type<'a>(
    h: &mut DualHasher,
    sct: &'a StaticClassType,
    ty_stack: &mut Vec<(&'a [Ty], usize)>,
) {
    match sct {
        StaticClassType::Nominal(role) => {
            h.mix_u8(0);
            hash_static_nominal_role(h, *role);
        }
        StaticClassType::FixedArray { elem } => {
            h.mix_u8(1);
            hash_ir_ty(h, elem, ty_stack);
        }
        StaticClassType::Union { members } => {
            h.mix_u8(2);
            h.mix_u64(members.len() as u64);
            for member in members.iter() {
                hash_ir_ty(h, member, ty_stack);
            }
        }
        StaticClassType::PrimitiveReflect(ty) => {
            h.mix_u8(3);
            hash_ir_ty(h, ty, ty_stack);
        }
    }
}

fn hash_annotation(h: &mut DualHasher, ann: &Annotation) {
    let Annotation { class, elements } = ann;
    h.mix_u32(class.raw());
    h.mix_u64(elements.len() as u64);
    for (sym, val) in elements {
        h.mix_u32(sym.raw());
        match val {
            AnnValue::Const(cid) => {
                h.mix_u8(0);
                h.mix_u32(cid.raw());
            }
            AnnValue::Class(cid) => {
                h.mix_u8(1);
                h.mix_u32(cid.raw());
            }
            AnnValue::Field(cid, fid) => {
                h.mix_u8(2);
                h.mix_u32(cid.raw());
                h.mix_u32(fid.raw());
            }
            AnnValue::Name(s) => {
                h.mix_u8(3);
                h.mix_u32(s.raw());
            }
        }
    }
}

fn hash_field_data<'a>(
    h: &mut DualHasher,
    field: &'a FieldData,
    ty_stack: &mut Vec<(&'a [Ty], usize)>,
) {
    let FieldData {
        name,
        ty,
        modifiers,
        initial_value,
        annotations,
    } = field;
    h.mix_u32(name.raw());
    hash_ir_ty(h, ty, ty_stack);
    hash_modifiers(h, *modifiers);
    h.mix_opt_u32(initial_value.map(ConstId::raw));
    h.mix_u64(annotations.len() as u64);
    for ann in annotations {
        hash_annotation(h, ann);
    }
}

fn hash_class_data<'a>(
    h: &mut DualHasher,
    cls: &'a ClassData,
    prefix_funcs_limit: Option<(u32, u32)>,
    ty_stack: &mut Vec<(&'a [Ty], usize)>,
) -> Option<bool> {
    let ClassData {
        descriptor,
        name,
        modifiers,
        source_lang,
        role,
        static_type,
        super_class,
        interfaces,
        fields,
        methods,
        annotations,
        source_file,
        module_record,
        scope_names,
    } = cls;
    h.mix_u32(name.raw());
    h.mix_u32(descriptor.raw());
    h.mix_opt_u32(super_class.map(|c| c.raw()));
    h.mix_u64(interfaces.len() as u64);
    for &iface in interfaces {
        h.mix_u32(iface.raw());
    }
    hash_modifiers(h, *modifiers);
    hash_source_lang(h, *source_lang);
    hash_class_role(h, *role);
    hash_static_class_type(h, static_type, ty_stack);
    let mut saw_appended = false;
    match prefix_funcs_limit {
        None => {
            h.mix_u64(methods.len() as u64);
            for &fid in methods {
                h.mix_u32(fid.raw());
            }
        }
        Some((prev_funcs, cur_funcs)) => {
            let mut prefix_len = 0usize;
            for &fid in methods {
                if fid.raw() < prev_funcs {
                    if saw_appended {
                        return None;
                    }
                    prefix_len += 1;
                } else if fid.raw() < cur_funcs {
                    saw_appended = true;
                } else {
                    return None;
                }
            }
            h.mix_u64(prefix_len as u64);
            for &fid in &methods[..prefix_len] {
                h.mix_u32(fid.raw());
            }
        }
    }
    h.mix_u64(fields.len() as u64);
    for field in fields {
        hash_field_data(h, field, ty_stack);
    }
    h.mix_u64(annotations.len() as u64);
    for ann in annotations {
        hash_annotation(h, ann);
    }
    h.mix_opt_u32(source_file.map(Sym::raw));
    h.mix_opt_u32(module_record.map(|m| m.raw()));
    h.mix_opt_u32(scope_names.map(ConstId::raw));
    Some(saw_appended)
}

fn hash_signature<'a>(
    h: &mut DualHasher,
    sig: &'a Signature,
    ty_stack: &mut Vec<(&'a [Ty], usize)>,
) {
    let Signature {
        return_ty,
        param_tys,
    } = sig;
    match return_ty {
        None => h.mix_u8(0),
        Some(ret) => {
            h.mix_u8(1);
            hash_ir_ty(h, ret, ty_stack);
        }
    }
    h.mix_u64(param_tys.len() as u64);
    for pty in param_tys {
        hash_ir_ty(h, pty, ty_stack);
    }
}

fn hash_try_region(h: &mut DualHasher, reg: &TryRegion) {
    let TryRegion { protected, catches } = reg;
    h.mix_u64(protected.len() as u64);
    for &b in protected {
        h.mix_u32(b.raw());
    }
    h.mix_u64(catches.len() as u64);
    for Catch {
        handler,
        exception,
        type_class,
    } in catches
    {
        h.mix_u32(handler.raw());
        h.mix_u32(exception.raw());
        h.mix_opt_u32(type_class.map(|tc| tc.raw()));
    }
}

/// Per-traversal `(ptr_addr, byte_len) -> content_digest` memo for shared
/// `DebugData::source_code: Option<Arc<str>>` allocations. Values depend solely
/// on UTF-8 content bytes (never on pointer addresses, preserving `N20`).
type SourceCodeMemo = HashMap<(usize, usize), [u64; 2]>;

fn hash_debug_data<'a>(
    h: &mut DualHasher,
    dbg: &'a DebugData,
    ty_stack: &mut Vec<(&'a [Ty], usize)>,
    source_memo: &mut SourceCodeMemo,
) {
    let DebugData {
        source_file,
        source_code,
        line_table,
        column_table,
        local_names,
        param_names,
        scope_names,
    } = dbg;
    h.mix_opt_u32(source_file.map(Sym::raw));
    match source_code {
        None => h.mix_u8(0),
        Some(code) => {
            let key = (code.as_ptr().addr(), code.len());
            let d = *source_memo.entry(key).or_insert_with(|| {
                let mut sh = DualHasher::new();
                sh.mix_bytes(code.as_bytes());
                sh.finish()
            });
            h.mix_u8(1);
            h.mix_u64(d[0]);
            h.mix_u64(d[1]);
        }
    }
    h.mix_u64(line_table.len() as u64);
    for LineEntry { inst, line } in line_table {
        h.mix_u32(inst.raw());
        h.mix_u32(*line);
    }
    h.mix_u64(column_table.len() as u64);
    for ColumnEntry { inst, column } in column_table {
        h.mix_u32(inst.raw());
        h.mix_u32(*column);
    }
    h.mix_u64(local_names.len() as u64);
    for LocalName { name, ty, scope } in local_names {
        h.mix_u32(name.raw());
        match ty {
            None => h.mix_u8(0),
            Some(t) => {
                h.mix_u8(1);
                hash_ir_ty(h, t, ty_stack);
            }
        }
        match scope {
            None => h.mix_u8(0),
            Some(LocalScope { start, end }) => {
                h.mix_u8(1);
                h.mix_u32(start.raw());
                h.mix_u32(end.raw());
            }
        }
    }
    h.mix_u64(param_names.len() as u64);
    for &p in param_names {
        h.mix_u32(p.raw());
    }
    h.mix_opt_u32(scope_names.map(ConstId::raw));
}

fn hash_function_data<'a>(
    h: &mut DualHasher,
    fd: &'a FunctionData,
    ty_stack: &mut Vec<(&'a [Ty], usize)>,
    source_memo: &mut SourceCodeMemo,
) {
    let FunctionData {
        class_id,
        name,
        sig,
        kind,
        modifiers,
        dialect,
        frame_abi,
        role,
        static_role,
        is_external,
        params,
        frame_init_consts,
        blocks,
        try_regions,
        debug,
        annotations,
    } = fd;
    h.mix_u32(class_id.raw());
    h.mix_u32(name.raw());
    hash_function_kind(h, *kind);
    hash_func_role(h, *role);
    hash_static_callable_role(h, *static_role);
    hash_modifiers(h, *modifiers);
    hash_dialect(h, *dialect);
    hash_frame_abi(h, *frame_abi);
    h.mix_bool(*is_external);
    h.mix_u64(params.len() as u64);
    for &p in params {
        h.mix_u32(p.raw());
    }
    h.mix_u64(frame_init_consts.len() as u64);
    for &fic in frame_init_consts {
        h.mix_u32(fic.raw());
    }
    h.mix_u64(blocks.len() as u64);
    for &b in blocks {
        h.mix_u32(b.raw());
    }
    h.mix_u64(try_regions.len() as u64);
    for reg in try_regions {
        hash_try_region(h, reg);
    }
    match sig {
        None => h.mix_u8(0),
        Some(sig) => {
            h.mix_u8(1);
            hash_signature(h, sig, ty_stack);
        }
    }
    match debug {
        None => h.mix_u8(0),
        Some(dbg) => {
            h.mix_u8(1);
            hash_debug_data(h, dbg, ty_stack, source_memo);
        }
    }
    h.mix_u64(annotations.len() as u64);
    for ann in annotations {
        hash_annotation(h, ann);
    }
}

#[inline]
fn hash_edge(h: &mut DualHasher, edge: Edge) {
    let Edge { from, kind } = edge;
    h.mix_u32(from.raw());
    h.mix_u8(match kind {
        EdgeKind::Normal => 0,
        EdgeKind::Exceptional => 1,
    });
}

fn hash_block(h: &mut DualHasher, bb: &Block) {
    let Block { insts, preds } = bb;
    h.mix_u64(insts.len() as u64);
    for &iid in insts {
        h.mix_u32(iid.raw());
    }
    h.mix_u64(preds.len() as u64);
    for &edge in preds {
        hash_edge(h, edge);
    }
}

fn hash_value<'a>(h: &mut DualHasher, val: &'a Value, ty_stack: &mut Vec<(&'a [Ty], usize)>) {
    let Value { def, ty } = val;
    match *def {
        ValueDef::Param(idx) => {
            h.mix_u8(0);
            h.mix_u16(idx);
        }
        ValueDef::Inst(iid) => {
            h.mix_u8(1);
            h.mix_u32(iid.raw());
        }
        ValueDef::Const(cid) => {
            h.mix_u8(2);
            h.mix_u32(cid.raw());
        }
        ValueDef::ExceptionParam(bid) => {
            h.mix_u8(3);
            h.mix_u32(bid.raw());
        }
    }
    hash_ir_ty(h, ty, ty_stack);
}

#[inline]
fn hash_typed_array_tag(h: &mut DualHasher, tag: TypedArrayTag) {
    h.mix_u8(match tag {
        TypedArrayTag::U1 => 0,
        TypedArrayTag::U8 => 1,
        TypedArrayTag::I8 => 2,
        TypedArrayTag::U16 => 3,
        TypedArrayTag::I16 => 4,
        TypedArrayTag::U32 => 5,
        TypedArrayTag::I32 => 6,
        TypedArrayTag::U64 => 7,
        TypedArrayTag::I64 => 8,
        TypedArrayTag::F32 => 9,
        TypedArrayTag::F64 => 10,
        TypedArrayTag::String => 11,
    });
}

#[inline]
fn hash_lit_method_kind(h: &mut DualHasher, kind: LitMethodKind) {
    h.mix_u8(match kind {
        LitMethodKind::Method => 0,
        LitMethodKind::GeneratorMethod => 1,
        LitMethodKind::AsyncGeneratorMethod => 2,
        LitMethodKind::Getter => 3,
        LitMethodKind::Setter => 4,
    });
}

fn hash_const_view(h: &mut DualHasher, cv: ConstView<'_>) {
    match cv {
        ConstView::Undefined => h.mix_u8(0),
        ConstView::Hole => h.mix_u8(1),
        ConstView::Null => h.mix_u8(2),
        ConstView::Bool(b) => {
            h.mix_u8(3);
            h.mix_bool(b);
        }
        ConstView::Int32(v) => {
            h.mix_u8(4);
            h.mix_u32(v);
        }
        ConstView::Float32(bits) => {
            h.mix_u8(5);
            h.mix_u32(bits);
        }
        ConstView::Number(bits) => {
            h.mix_u8(6);
            h.mix_u64(bits);
        }
        ConstView::Int64(v) => {
            h.mix_u8(7);
            h.mix_u64(v as u64);
        }
        ConstView::UInt64(v) => {
            h.mix_u8(8);
            h.mix_u64(v);
        }
        ConstView::AccessorPlaceholder => h.mix_u8(9),
        ConstView::MethodAffiliate(v) => {
            h.mix_u8(10);
            h.mix_u16(v);
        }
        ConstView::String(sym) => {
            h.mix_u8(11);
            h.mix_u32(sym.raw());
        }
        ConstView::BigInt(sym) => {
            h.mix_u8(12);
            h.mix_u32(sym.raw());
        }
        ConstView::ArrayLiteral(items) => {
            h.mix_u8(13);
            h.mix_u64(items.len() as u64);
            for &cid in items {
                h.mix_u32(cid.raw());
            }
        }
        ConstView::TypedArrayLiteral { tag, items } => {
            h.mix_u8(14);
            hash_typed_array_tag(h, tag);
            h.mix_u64(items.len() as u64);
            for &cid in items {
                h.mix_u32(cid.raw());
            }
        }
        ConstView::ObjectLiteral(entries) => {
            h.mix_u8(15);
            h.mix_u64(entries.len() as u64);
            for ObjectEntry { key, value } in entries {
                h.mix_u32(key.raw());
                h.mix_u32(value.raw());
            }
        }
        ConstView::MethodRef { func, kind } => {
            h.mix_u8(16);
            h.mix_u32(func.raw());
            hash_lit_method_kind(h, kind);
        }
    }
}

#[inline]
fn hash_own_store_kind(h: &mut DualHasher, kind: OwnStoreKind) {
    h.mix_u8(match kind {
        OwnStoreKind::OwnProp => 0,
        OwnStoreKind::OwnPropWithNameSet => 1,
        OwnStoreKind::ClassField => 2,
        OwnStoreKind::DefineProperty => 3,
    });
}

#[inline]
fn hash_prop_key(h: &mut DualHasher, key: PropKey) {
    match key {
        PropKey::Name(s) => {
            h.mix_u8(0);
            h.mix_u32(s.raw());
        }
        PropKey::Index(v) => {
            h.mix_u8(1);
            h.mix_u32(v.raw());
        }
        PropKey::Dynamic(v) => {
            h.mix_u8(2);
            h.mix_u32(v.raw());
        }
    }
}

#[inline]
fn hash_super_key(h: &mut DualHasher, key: SuperKey) {
    match key {
        SuperKey::Name(s) => {
            h.mix_u8(0);
            h.mix_u32(s.raw());
        }
        SuperKey::Dynamic(v) => {
            h.mix_u8(1);
            h.mix_u32(v.raw());
        }
    }
}

#[inline]
fn hash_env_base(h: &mut DualHasher, env: EnvBase) {
    match env {
        EnvBase::Current => h.mix_u8(0),
        EnvBase::Value(v) => {
            h.mix_u8(1);
            h.mix_u32(v.raw());
        }
    }
}

#[inline]
fn hash_lex_env_kind(h: &mut DualHasher, kind: LexEnvKind) {
    h.mix_u8(match kind {
        LexEnvKind::Plain => 0,
        LexEnvKind::Sendable => 1,
        LexEnvKind::Patch => 2,
    });
}

#[inline]
fn hash_module_var_kind(h: &mut DualHasher, kind: ModuleVarKind) {
    h.mix_u8(match kind {
        ModuleVarKind::Local => 0,
        ModuleVarKind::External => 1,
        ModuleVarKind::Lazy => 2,
        ModuleVarKind::SendableLocal => 3,
        ModuleVarKind::SendableExternal => 4,
        ModuleVarKind::LazySendable => 5,
        ModuleVarKind::SendableClass => 6,
    });
}

#[inline]
fn hash_call_kind(h: &mut DualHasher, kind: CallKind) {
    h.mix_u8(match kind {
        CallKind::Direct => 0,
        CallKind::Dynamic => 1,
        CallKind::Apply => 2,
        CallKind::Super => 3,
        CallKind::SuperArrow => 4,
        CallKind::SuperSpread => 5,
        CallKind::SuperForwardAllArgs => 6,
        CallKind::New => 7,
        CallKind::NewSpread => 8,
        CallKind::ClassInit => 9,
    });
}

#[inline]
fn hash_define_class_data(h: &mut DualHasher, d: &DefineClassData) {
    let DefineClassData {
        ctor,
        heritage,
        members,
        member_attrs,
        count,
    } = d;
    h.mix_u32(ctor.raw());
    h.mix_opt_u32(heritage.map(|v| v.raw()));
    h.mix_u32(members.raw());
    h.mix_u64(member_attrs.len() as u64);
    for MemberAttrs { is_static, kind } in member_attrs {
        h.mix_bool(*is_static);
        hash_function_kind(h, *kind);
    }
    h.mix_u16(*count);
}

#[inline]
fn hash_static_scalar_ty(h: &mut DualHasher, ty: StaticScalarTy) {
    h.mix_u8(match ty {
        StaticScalarTy::U1 => 0,
        StaticScalarTy::I8 => 1,
        StaticScalarTy::U8 => 2,
        StaticScalarTy::I16 => 3,
        StaticScalarTy::U16 => 4,
        StaticScalarTy::I32 => 5,
        StaticScalarTy::U32 => 6,
        StaticScalarTy::I64 => 7,
        StaticScalarTy::U64 => 8,
        StaticScalarTy::F32 => 9,
        StaticScalarTy::F64 => 10,
    });
}

#[inline]
fn hash_static_cmp_ty(h: &mut DualHasher, ty: StaticCmpTy) {
    h.mix_u8(match ty {
        StaticCmpTy::I32 => 0,
        StaticCmpTy::U32 => 1,
        StaticCmpTy::I64 => 2,
        StaticCmpTy::U64 => 3,
        StaticCmpTy::F32 => 4,
        StaticCmpTy::F64 => 5,
        StaticCmpTy::Ref => 6,
    });
}

#[inline]
fn hash_static_elem_ty(h: &mut DualHasher, ty: StaticElemTy) {
    h.mix_u8(match ty {
        StaticElemTy::U1 => 0,
        StaticElemTy::I8 => 1,
        StaticElemTy::U8 => 2,
        StaticElemTy::I16 => 3,
        StaticElemTy::U16 => 4,
        StaticElemTy::I32 => 5,
        StaticElemTy::U32 => 6,
        StaticElemTy::I64 => 7,
        StaticElemTy::U64 => 8,
        StaticElemTy::F32 => 9,
        StaticElemTy::F64 => 10,
        StaticElemTy::Ref => 11,
    });
}

/// Exhaustively hash all 125 [`Op`] variants and every field of each variant
/// (zero wildcard `_` arms and zero `..` rest patterns).
fn hash_ir_op(h: &mut DualHasher, op: &Op) {
    match op {
        Op::BinaryOp { op, lhs, rhs } => {
            h.mix_u16(0);
            h.mix_u8(match op {
                BinOp::Add => 0,
                BinOp::Sub => 1,
                BinOp::Mul => 2,
                BinOp::Div => 3,
                BinOp::Mod => 4,
                BinOp::Exp => 5,
                BinOp::Shl => 6,
                BinOp::Shr => 7,
                BinOp::Ashr => 8,
                BinOp::BitAnd => 9,
                BinOp::BitOr => 10,
                BinOp::BitXor => 11,
            });
            h.mix_u32(lhs.raw());
            h.mix_u32(rhs.raw());
        }
        Op::UnaryOp { op, operand } => {
            h.mix_u16(1);
            h.mix_u8(match op {
                UnOp::Minus => 0,
                UnOp::BitNot => 1,
                UnOp::LogicalNot => 2,
                UnOp::Inc => 3,
                UnOp::Dec => 4,
                UnOp::TypeOf => 5,
                UnOp::ToNumber => 6,
                UnOp::ToNumeric => 7,
                UnOp::ToPropertyKey => 8,
                UnOp::Void => 9,
                UnOp::IsTrue => 10,
                UnOp::IsFalse => 11,
                UnOp::JumpEqz => 12,
                UnOp::JumpNez => 13,
            });
            h.mix_u32(operand.raw());
        }
        Op::Compare { op, lhs, rhs } => {
            h.mix_u16(2);
            h.mix_u8(match op {
                CmpOp::Eq => 0,
                CmpOp::NotEq => 1,
                CmpOp::StrictEq => 2,
                CmpOp::StrictNotEq => 3,
                CmpOp::Less => 4,
                CmpOp::LessEq => 5,
                CmpOp::Greater => 6,
                CmpOp::GreaterEq => 7,
                CmpOp::In => 8,
                CmpOp::InstanceOf => 9,
            });
            h.mix_u32(lhs.raw());
            h.mix_u32(rhs.raw());
        }
        Op::Mov { src } => {
            h.mix_u16(3);
            h.mix_u32(src.raw());
        }
        Op::LoadConst(cid) => {
            h.mix_u16(4);
            h.mix_u32(cid.raw());
        }
        Op::AllocObject { shape } => {
            h.mix_u16(5);
            h.mix_u32(shape.raw());
        }
        Op::AllocArray { shape } => {
            h.mix_u16(6);
            h.mix_opt_u32(shape.map(ConstId::raw));
        }
        Op::AllocRegExp { pattern, flags } => {
            h.mix_u16(7);
            h.mix_u32(pattern.raw());
            h.mix_u32(*flags);
        }
        Op::AllocClosure { func } => {
            h.mix_u16(8);
            h.mix_u32(func.raw());
        }
        Op::LoadProp { object, name } => {
            h.mix_u16(9);
            h.mix_u32(object.raw());
            h.mix_u32(name.raw());
        }
        Op::StoreProp {
            object,
            name,
            value,
        } => {
            h.mix_u16(10);
            h.mix_u32(object.raw());
            h.mix_u32(name.raw());
            h.mix_u32(value.raw());
        }
        Op::LoadPropIdx { object, index } => {
            h.mix_u16(11);
            h.mix_u32(object.raw());
            h.mix_u32(index.raw());
        }
        Op::StorePropIdx {
            object,
            index,
            value,
        } => {
            h.mix_u16(12);
            h.mix_u32(object.raw());
            h.mix_u32(index.raw());
            h.mix_u32(value.raw());
        }
        Op::LoadPropDyn { object, key } => {
            h.mix_u16(13);
            h.mix_u32(object.raw());
            h.mix_u32(key.raw());
        }
        Op::StorePropDyn { object, key, value } => {
            h.mix_u16(14);
            h.mix_u32(object.raw());
            h.mix_u32(key.raw());
            h.mix_u32(value.raw());
        }
        Op::StoreOwnPropName {
            object,
            name,
            value,
            kind,
        } => {
            h.mix_u16(15);
            h.mix_u32(object.raw());
            h.mix_u32(name.raw());
            h.mix_u32(value.raw());
            hash_own_store_kind(h, *kind);
        }
        Op::StoreOwnPropDyn {
            object,
            key,
            value,
            kind,
        } => {
            h.mix_u16(16);
            h.mix_u32(object.raw());
            h.mix_u32(key.raw());
            h.mix_u32(value.raw());
            hash_own_store_kind(h, *kind);
        }
        Op::StoreOwnPropIdx {
            object,
            index,
            value,
            kind,
        } => {
            h.mix_u16(17);
            h.mix_u32(object.raw());
            h.mix_u32(index.raw());
            h.mix_u32(value.raw());
            hash_own_store_kind(h, *kind);
        }
        Op::DefineMethod {
            object,
            name,
            func,
            length,
        } => {
            h.mix_u16(18);
            h.mix_u32(object.raw());
            h.mix_u32(name.raw());
            h.mix_u32(func.raw());
            h.mix_u16(*length);
        }
        Op::DeleteProp { object, key } => {
            h.mix_u16(19);
            h.mix_u32(object.raw());
            h.mix_u32(key.raw());
        }
        Op::TestProp { object, key } => {
            h.mix_u16(20);
            h.mix_u32(object.raw());
            hash_prop_key(h, *key);
        }
        Op::CopyDataProps { dst, src } => {
            h.mix_u16(21);
            h.mix_u32(dst.raw());
            h.mix_u32(src.raw());
        }
        Op::SetObjectWithProto { proto, obj } => {
            h.mix_u16(22);
            h.mix_u32(proto.raw());
            h.mix_u32(obj.raw());
        }
        Op::ArraySpread { dst, index, src } => {
            h.mix_u16(23);
            h.mix_u32(dst.raw());
            h.mix_u32(index.raw());
            h.mix_u32(src.raw());
        }
        Op::CreateObjectWithExcludedKeys { obj, keys } => {
            h.mix_u16(24);
            h.mix_u32(obj.raw());
            h.mix_u64(keys.len() as u64);
            for &k in keys {
                h.mix_u32(k.raw());
            }
        }
        Op::DefineGetterSetterByValue {
            obj,
            key,
            getter,
            setter,
            set_name,
        } => {
            h.mix_u16(25);
            h.mix_u32(obj.raw());
            h.mix_u32(key.raw());
            h.mix_u32(getter.raw());
            h.mix_u32(setter.raw());
            h.mix_u32(set_name.raw());
        }
        Op::GetTemplateObject { literal } => {
            h.mix_u16(26);
            h.mix_u32(literal.raw());
        }
        Op::CreateIterResultObj { value, done } => {
            h.mix_u16(27);
            h.mix_u32(value.raw());
            h.mix_u32(done.raw());
        }
        Op::GetIterator { obj } => {
            h.mix_u16(28);
            h.mix_u32(obj.raw());
        }
        Op::GetAsyncIterator { obj } => {
            h.mix_u16(29);
            h.mix_u32(obj.raw());
        }
        Op::IteratorNext { iterator } => {
            h.mix_u16(30);
            h.mix_u32(iterator.raw());
        }
        Op::IteratorReturn { iterator } => {
            h.mix_u16(31);
            h.mix_u32(iterator.raw());
        }
        Op::IteratorThrow { iterator } => {
            h.mix_u16(32);
            h.mix_u32(iterator.raw());
        }
        Op::GetPropIterator { obj } => {
            h.mix_u16(33);
            h.mix_u32(obj.raw());
        }
        Op::NextPropName { iterator } => {
            h.mix_u16(34);
            h.mix_u32(iterator.raw());
        }
        Op::NewLexEnv {
            parent,
            num_vars,
            kind,
        } => {
            h.mix_u16(35);
            hash_env_base(h, *parent);
            h.mix_u16(*num_vars);
            hash_lex_env_kind(h, *kind);
        }
        Op::NewLexEnvWithName {
            parent,
            num_vars,
            scope_names,
        } => {
            h.mix_u16(36);
            hash_env_base(h, *parent);
            h.mix_u16(*num_vars);
            h.mix_u32(scope_names.raw());
        }
        Op::PopLexEnv => h.mix_u16(37),
        Op::GetEnv { env, level } => {
            h.mix_u16(38);
            hash_env_base(h, *env);
            h.mix_u16(*level);
        }
        Op::GetLexVar {
            env,
            level,
            slot,
            kind,
        } => {
            h.mix_u16(39);
            hash_env_base(h, *env);
            h.mix_u16(*level);
            h.mix_u16(*slot);
            hash_lex_env_kind(h, *kind);
        }
        Op::PutLexVar {
            env,
            level,
            slot,
            value,
            kind,
        } => {
            h.mix_u16(40);
            hash_env_base(h, *env);
            h.mix_u16(*level);
            h.mix_u16(*slot);
            h.mix_u32(value.raw());
            hash_lex_env_kind(h, *kind);
        }
        Op::TryGetGlobal { name, default } => {
            h.mix_u16(41);
            h.mix_u32(name.raw());
            h.mix_opt_u32(default.map(|v| v.raw()));
        }
        Op::StoreGlobal { name, value } => {
            h.mix_u16(42);
            h.mix_u32(name.raw());
            h.mix_u32(value.raw());
        }
        Op::StoreGlobalRecord {
            name,
            value,
            is_const,
        } => {
            h.mix_u16(43);
            h.mix_u32(name.raw());
            h.mix_u32(value.raw());
            h.mix_bool(*is_const);
        }
        Op::TryStoreGlobal { name, value } => {
            h.mix_u16(44);
            h.mix_u32(name.raw());
            h.mix_u32(value.raw());
        }
        Op::LoadModuleVar { index, kind } => {
            h.mix_u16(45);
            h.mix_u32(*index);
            hash_module_var_kind(h, *kind);
        }
        Op::StoreModuleVar { index, value } => {
            h.mix_u16(46);
            h.mix_u32(*index);
            h.mix_u32(value.raw());
        }
        Op::GetModuleNamespace { index } => {
            h.mix_u16(47);
            h.mix_u32(*index);
        }
        Op::DynamicImport { specifier } => {
            h.mix_u16(48);
            h.mix_u32(specifier.raw());
        }
        Op::RequireModule { specifier } => {
            h.mix_u16(49);
            h.mix_u32(specifier.raw());
        }
        Op::Call {
            callee,
            this,
            args,
            kind,
        } => {
            h.mix_u16(50);
            h.mix_u32(callee.raw());
            h.mix_opt_u32(this.map(|v| v.raw()));
            h.mix_u64(args.len() as u64);
            for &arg in args {
                h.mix_u32(arg.raw());
            }
            hash_call_kind(h, *kind);
        }
        Op::DefineFunc {
            body,
            env,
            captures,
            length,
        } => {
            h.mix_u16(51);
            h.mix_u32(body.raw());
            hash_env_base(h, *env);
            h.mix_u64(captures.len() as u64);
            for Capture { name, value } in captures {
                h.mix_u32(name.raw());
                h.mix_u32(value.raw());
            }
            h.mix_u16(*length);
        }
        Op::DefineClass(d) => {
            h.mix_u16(52);
            hash_define_class_data(h, d);
        }
        Op::DefineSendableClass(d) => {
            h.mix_u16(53);
            hash_define_class_data(h, d);
        }
        Op::LoadPrivate { level, slot, obj } => {
            h.mix_u16(54);
            h.mix_u16(*level);
            h.mix_u16(*slot);
            h.mix_u32(obj.raw());
        }
        Op::StorePrivate {
            level,
            slot,
            obj,
            value,
        } => {
            h.mix_u16(55);
            h.mix_u16(*level);
            h.mix_u16(*slot);
            h.mix_u32(obj.raw());
            h.mix_u32(value.raw());
        }
        Op::DefinePrivate {
            level,
            slot,
            obj,
            value,
        } => {
            h.mix_u16(56);
            h.mix_u16(*level);
            h.mix_u16(*slot);
            h.mix_u32(obj.raw());
            h.mix_u32(value.raw());
        }
        Op::TestPrivate { level, slot, obj } => {
            h.mix_u16(57);
            h.mix_u16(*level);
            h.mix_u16(*slot);
            h.mix_u32(obj.raw());
        }
        Op::CreatePrivateNames { count, names } => {
            h.mix_u16(58);
            h.mix_u16(*count);
            h.mix_u32(names.raw());
        }
        Op::Throw { value } => {
            h.mix_u16(59);
            h.mix_u32(value.raw());
        }
        Op::ThrowIfSuperNotCalled { value, kind } => {
            h.mix_u16(60);
            h.mix_u32(value.raw());
            h.mix_u8(match kind {
                SuperCheck::NotCalled => 0,
                SuperCheck::Rebind => 1,
            });
        }
        Op::ThrowUndefinedIfHole { name, value } => {
            h.mix_u16(61);
            h.mix_u32(name.raw());
            h.mix_u32(value.raw());
        }
        Op::ThrowUndefinedIfHoleWithName { name, value } => {
            h.mix_u16(62);
            h.mix_u32(name.raw());
            h.mix_u32(value.raw());
        }
        Op::ThrowNotExists => h.mix_u16(63),
        Op::ThrowPatternNonCoercible => h.mix_u16(64),
        Op::ThrowDeleteSuperProperty => h.mix_u16(65),
        Op::ThrowConstAssignment { name } => {
            h.mix_u16(66);
            h.mix_u32(name.raw());
        }
        Op::ThrowIfNotObject { value } => {
            h.mix_u16(67);
            h.mix_u32(value.raw());
        }
        Op::CreateGenerator { func } => {
            h.mix_u16(68);
            h.mix_u32(func.raw());
        }
        Op::CreateAsyncGenerator { func } => {
            h.mix_u16(69);
            h.mix_u32(func.raw());
        }
        Op::SetGeneratorState { genobj, state } => {
            h.mix_u16(70);
            h.mix_u32(genobj.raw());
            h.mix_u8(*state);
        }
        Op::SuspendGenerator { genobj, value } => {
            h.mix_u16(71);
            h.mix_u32(genobj.raw());
            h.mix_u32(value.raw());
        }
        Op::ResumeGenerator { genobj } => {
            h.mix_u16(72);
            h.mix_u32(genobj.raw());
        }
        Op::GetResumeMode { genobj } => {
            h.mix_u16(73);
            h.mix_u32(genobj.raw());
        }
        Op::Await { value } => {
            h.mix_u16(74);
            h.mix_u32(value.raw());
        }
        Op::AwaitUncaught { funcobj, value } => {
            h.mix_u16(75);
            h.mix_u32(funcobj.raw());
            h.mix_u32(value.raw());
        }
        Op::AsyncFunctionEnter => h.mix_u16(76),
        Op::AsyncResolve { funcobj, value } => {
            h.mix_u16(77);
            h.mix_u32(funcobj.raw());
            h.mix_u32(value.raw());
        }
        Op::AsyncReject { funcobj, value } => {
            h.mix_u16(78);
            h.mix_u32(funcobj.raw());
            h.mix_u32(value.raw());
        }
        Op::AsyncGeneratorResolve {
            genobj,
            value,
            done,
        } => {
            h.mix_u16(79);
            h.mix_u32(genobj.raw());
            h.mix_u32(value.raw());
            h.mix_u32(done.raw());
        }
        Op::AsyncGeneratorReject { genobj, value } => {
            h.mix_u16(80);
            h.mix_u32(genobj.raw());
            h.mix_u32(value.raw());
        }
        Op::NotifyConcurrentResult { value } => {
            h.mix_u16(81);
            h.mix_u32(value.raw());
        }
        Op::LoadSymbol => h.mix_u16(82),
        Op::LoadNewTarget => h.mix_u16(83),
        Op::LoadGlobalObject => h.mix_u16(84),
        Op::LoadFunction => h.mix_u16(85),
        Op::GetUnmappedArgs => h.mix_u16(86),
        Op::CopyRestArgs { start_index } => {
            h.mix_u16(87);
            h.mix_u16(*start_index);
        }
        Op::LoadSuper { key, this_value } => {
            h.mix_u16(88);
            hash_super_key(h, *key);
            h.mix_u32(this_value.raw());
        }
        Op::StoreSuper {
            key,
            this_value,
            value,
        } => {
            h.mix_u16(89);
            hash_super_key(h, *key);
            h.mix_u32(this_value.raw());
            h.mix_u32(value.raw());
        }
        Op::StaticUnary { op, ty, src } => {
            h.mix_u16(90);
            h.mix_u8(match op {
                StaticUnOp::Neg => 0,
                StaticUnOp::BitNot => 1,
                StaticUnOp::FNeg => 2,
            });
            hash_static_scalar_ty(h, *ty);
            h.mix_u32(src.raw());
        }
        Op::StaticBinary { op, ty, lhs, rhs } => {
            h.mix_u16(91);
            h.mix_u8(match op {
                StaticBinOp::Add => 0,
                StaticBinOp::Sub => 1,
                StaticBinOp::Mul => 2,
                StaticBinOp::Div => 3,
                StaticBinOp::UDiv => 4,
                StaticBinOp::Rem => 5,
                StaticBinOp::URem => 6,
                StaticBinOp::Shl => 7,
                StaticBinOp::Shr => 8,
                StaticBinOp::Ashr => 9,
                StaticBinOp::BitAnd => 10,
                StaticBinOp::BitOr => 11,
                StaticBinOp::BitXor => 12,
                StaticBinOp::Cmp => 13,
                StaticBinOp::UCmp => 14,
                StaticBinOp::FCmpg => 15,
                StaticBinOp::FCmpl => 16,
            });
            hash_static_scalar_ty(h, *ty);
            h.mix_u32(lhs.raw());
            h.mix_u32(rhs.raw());
        }
        Op::StaticCompare { op, ty, lhs, rhs } => {
            h.mix_u16(92);
            h.mix_u8(match op {
                StaticCmpOp::Eq => 0,
                StaticCmpOp::Ne => 1,
                StaticCmpOp::Lt => 2,
                StaticCmpOp::Le => 3,
                StaticCmpOp::Gt => 4,
                StaticCmpOp::Ge => 5,
            });
            hash_static_cmp_ty(h, *ty);
            h.mix_u32(lhs.raw());
            h.mix_u32(rhs.raw());
        }
        Op::StaticCast { from, to, src } => {
            h.mix_u16(93);
            hash_static_scalar_ty(h, *from);
            hash_static_scalar_ty(h, *to);
            h.mix_u32(src.raw());
        }
        Op::CheckCast {
            val,
            target,
            non_null,
        } => {
            h.mix_u16(94);
            h.mix_u32(val.raw());
            h.mix_u32(target.raw());
            h.mix_bool(*non_null);
        }
        Op::StaticInstanceOf { val, target } => {
            h.mix_u16(95);
            h.mix_u32(val.raw());
            h.mix_u32(target.raw());
        }
        Op::LoadType { class } => {
            h.mix_u16(96);
            h.mix_u32(class.raw());
        }
        Op::NewObject { class } => {
            h.mix_u16(97);
            h.mix_u32(class.raw());
        }
        Op::NewArray { array_class, len } => {
            h.mix_u16(98);
            h.mix_u32(array_class.raw());
            h.mix_u32(len.raw());
        }
        Op::ArrayLen { arr } => {
            h.mix_u16(99);
            h.mix_u32(arr.raw());
        }
        Op::LoadField { obj, class, field } => {
            h.mix_u16(100);
            h.mix_u32(obj.raw());
            h.mix_u32(class.raw());
            h.mix_u32(field.raw());
        }
        Op::StoreField {
            obj,
            class,
            field,
            val,
        } => {
            h.mix_u16(101);
            h.mix_u32(obj.raw());
            h.mix_u32(class.raw());
            h.mix_u32(field.raw());
            h.mix_u32(val.raw());
        }
        Op::LoadStaticField { class, field } => {
            h.mix_u16(102);
            h.mix_u32(class.raw());
            h.mix_u32(field.raw());
        }
        Op::StoreStaticField { class, field, val } => {
            h.mix_u16(103);
            h.mix_u32(class.raw());
            h.mix_u32(field.raw());
            h.mix_u32(val.raw());
        }
        Op::LoadElem { arr, idx, elem_ty } => {
            h.mix_u16(104);
            h.mix_u32(arr.raw());
            h.mix_u32(idx.raw());
            hash_static_elem_ty(h, *elem_ty);
        }
        Op::StoreElem {
            arr,
            idx,
            val,
            elem_ty,
        } => {
            h.mix_u16(105);
            h.mix_u32(arr.raw());
            h.mix_u32(idx.raw());
            h.mix_u32(val.raw());
            hash_static_elem_ty(h, *elem_ty);
        }
        Op::CallStatic { callee, args } => {
            h.mix_u16(106);
            h.mix_u32(callee.raw());
            h.mix_u64(args.len() as u64);
            for &arg in args.iter() {
                h.mix_u32(arg.raw());
            }
        }
        Op::CallVirt {
            callee,
            receiver,
            args,
        } => {
            h.mix_u16(107);
            h.mix_u32(callee.raw());
            h.mix_u32(receiver.raw());
            h.mix_u64(args.len() as u64);
            for &arg in args.iter() {
                h.mix_u32(arg.raw());
            }
        }
        Op::EtsLoadByName { obj, field } => {
            h.mix_u16(108);
            h.mix_u32(obj.raw());
            h.mix_u32(field.raw());
        }
        Op::EtsStoreByName { obj, field, val } => {
            h.mix_u16(109);
            h.mix_u32(obj.raw());
            h.mix_u32(field.raw());
            h.mix_u32(val.raw());
        }
        Op::EtsCallByName {
            receiver,
            method,
            args,
        } => {
            h.mix_u16(110);
            h.mix_u32(receiver.raw());
            h.mix_u32(method.raw());
            h.mix_u64(args.len() as u64);
            for &arg in args.iter() {
                h.mix_u32(arg.raw());
            }
        }
        Op::EtsNullCheck { val } => {
            h.mix_u16(111);
            h.mix_u32(val.raw());
        }
        Op::EtsEquals { strict, lhs, rhs } => {
            h.mix_u16(112);
            h.mix_bool(*strict);
            h.mix_u32(lhs.raw());
            h.mix_u32(rhs.raw());
        }
        Op::EtsTypeOf { val } => {
            h.mix_u16(113);
            h.mix_u32(val.raw());
        }
        Op::EtsIsTrue { val } => {
            h.mix_u16(114);
            h.mix_u32(val.raw());
        }
        Op::EtsNullValue => h.mix_u16(115),
        Op::EtsIsNullValue { val } => {
            h.mix_u16(116);
            h.mix_u32(val.raw());
        }
        Op::EtsAsyncOp { kind, arg } => {
            h.mix_u16(117);
            h.mix_u8(match kind {
                EtsAsyncKind::Await => 0,
                EtsAsyncKind::Dispatch => 1,
                EtsAsyncKind::Unpack => 2,
                EtsAsyncKind::Resolve => 3,
                EtsAsyncKind::Reject => 4,
            });
            h.mix_opt_u32(arg.map(|v| v.raw()));
        }
        Op::Branch { dest } => {
            h.mix_u16(118);
            h.mix_u32(dest.raw());
        }
        Op::CondBranch {
            cond,
            true_dest,
            false_dest,
        } => {
            h.mix_u16(119);
            h.mix_u32(cond.raw());
            h.mix_u32(true_dest.raw());
            h.mix_u32(false_dest.raw());
        }
        Op::Switch(sw) => {
            let SwitchData {
                discriminant,
                cases,
                default_dest,
            } = sw.as_ref();
            h.mix_u16(120);
            h.mix_u32(discriminant.raw());
            h.mix_u64(cases.len() as u64);
            for SwitchCase { value, target } in cases {
                h.mix_u32(value.raw());
                h.mix_u32(target.raw());
            }
            h.mix_u32(default_dest.raw());
        }
        Op::Return { value } => {
            h.mix_u16(121);
            h.mix_opt_u32(value.map(|v| v.raw()));
        }
        Op::Phi { entries } => {
            h.mix_u16(122);
            h.mix_u64(entries.len() as u64);
            for PhiInput { edge, value } in entries {
                hash_edge(h, *edge);
                h.mix_u32(value.raw());
            }
        }
        Op::Unreachable => h.mix_u16(123),
        Op::Debugger => h.mix_u16(124),
    }
}

#[inline]
fn hash_inst(h: &mut DualHasher, inst: &Inst) {
    let Inst {
        op,
        result,
        block,
        loc,
    } = inst;
    h.mix_opt_u32(result.map(|v| v.raw()));
    h.mix_u32(block.raw());
    match loc {
        None => h.mix_u8(0),
        Some(Loc { line, column }) => {
            h.mix_u8(1);
            h.mix_u32(*line);
            h.mix_opt_u32(*column);
        }
    }
    hash_ir_op(h, op);
}

fn hash_import_decl(h: &mut DualHasher, imp: &ImportDecl) {
    match imp {
        ImportDecl::Regular {
            local_name,
            import_name,
            module_request,
        } => {
            h.mix_u8(0);
            h.mix_u32(local_name.raw());
            h.mix_u32(import_name.raw());
            h.mix_u32(module_request.raw());
        }
        ImportDecl::Namespace {
            local_name,
            module_request,
        } => {
            h.mix_u8(1);
            h.mix_u32(local_name.raw());
            h.mix_u32(module_request.raw());
        }
    }
}

fn hash_export_decl(h: &mut DualHasher, exp: &ExportDecl) {
    match exp {
        ExportDecl::Local {
            local_name,
            export_name,
        } => {
            h.mix_u8(0);
            h.mix_u32(local_name.raw());
            h.mix_u32(export_name.raw());
        }
        ExportDecl::Indirect {
            export_name,
            import_name,
            module_request,
        } => {
            h.mix_u8(1);
            h.mix_u32(export_name.raw());
            h.mix_u32(import_name.raw());
            h.mix_u32(module_request.raw());
        }
        ExportDecl::Star { module_request } => {
            h.mix_u8(2);
            h.mix_u32(module_request.raw());
        }
    }
}

#[inline]
fn hash_module_request(h: &mut DualHasher, req: &ModuleRequest) {
    let ModuleRequest { specifier, lazy } = req;
    h.mix_u32(specifier.raw());
    h.mix_bool(*lazy);
}

fn hash_es_module(h: &mut DualHasher, esm: &EsModule) {
    let EsModule {
        imports,
        exports,
        module_requests,
    } = esm;
    h.mix_u64(imports.len() as u64);
    for imp in imports {
        hash_import_decl(h, imp);
    }
    h.mix_u64(exports.len() as u64);
    for exp in exports {
        hash_export_decl(h, exp);
    }
    h.mix_u64(module_requests.len() as u64);
    for req in module_requests {
        hash_module_request(h, req);
    }
}

fn hash_module_record(h: &mut DualHasher, rec: &ModuleRecord) {
    let ModuleRecord {
        name,
        owner_class,
        entry_func,
        kind,
    } = rec;
    h.mix_u32(name.raw());
    h.mix_opt_u32(owner_class.map(|c| c.raw()));
    h.mix_opt_u32(entry_func.map(|f| f.raw()));
    match kind {
        ModuleRecordKind::Esm(esm) => {
            h.mix_u8(0);
            hash_es_module(h, esm);
        }
        ModuleRecordKind::Cjs { module_id } => {
            h.mix_u8(1);
            h.mix_opt_u32(*module_id);
        }
        ModuleRecordKind::Metro { module_id } => {
            h.mix_u8(2);
            h.mix_u32(*module_id);
        }
    }
}

#[inline]
fn dialect_hash_128(dialect: Dialect) -> u128 {
    let mut h = DualHasher::seeded(ARENA_TAG_DIALECT, 0);
    hash_dialect(&mut h, dialect);
    h.finish_u128()
}

/// Hash both `raw_mutf8(sym)` and `resolve(sym)` so identical raw MUTF-8 bytes
/// with distinct lossy replacement strings never collide.
#[inline]
fn sym_hash_128(sym_tab: &SymbolTable, index: u32) -> u128 {
    let mut h = DualHasher::seeded(ARENA_TAG_SYM, index);
    let sym = Sym::new(index);
    match sym_tab.raw_mutf8(sym) {
        Some(raw) => {
            h.mix_u8(1);
            h.mix_bytes(raw);
        }
        None => h.mix_u8(0),
    }
    match sym_tab.resolve(sym) {
        Some(s) => {
            h.mix_u8(1);
            h.mix_bytes(s.as_bytes());
        }
        None => h.mix_u8(0),
    }
    h.finish_u128()
}

#[inline]
fn const_hash_128(consts: &ConstPool, index: u32) -> u128 {
    let mut h = DualHasher::seeded(ARENA_TAG_CONST, index);
    match consts.get(ConstId::new(index)) {
        Some(cv) => hash_const_view(&mut h, cv),
        None => h.mix_u8(255),
    }
    h.finish_u128()
}

#[inline]
fn class_hash_128<'a>(
    index: u32,
    cls: &'a ClassData,
    prefix_funcs_limit: Option<(u32, u32)>,
    ty_stack: &mut Vec<(&'a [Ty], usize)>,
) -> Option<(u128, bool)> {
    let mut h = DualHasher::seeded(ARENA_TAG_CLASS, index);
    let saw_appended = hash_class_data(&mut h, cls, prefix_funcs_limit, ty_stack)?;
    Some((h.finish_u128(), saw_appended))
}

#[inline]
fn func_hash_128<'a>(
    index: u32,
    fd: &'a FunctionData,
    ty_stack: &mut Vec<(&'a [Ty], usize)>,
    source_memo: &mut SourceCodeMemo,
) -> u128 {
    let mut h = DualHasher::seeded(ARENA_TAG_FUNC, index);
    hash_function_data(&mut h, fd, ty_stack, source_memo);
    h.finish_u128()
}

#[inline]
fn block_hash_128(index: u32, bb: &Block) -> u128 {
    let mut h = DualHasher::seeded(ARENA_TAG_BLOCK, index);
    hash_block(&mut h, bb);
    h.finish_u128()
}

#[inline]
fn value_hash_128<'a>(index: u32, val: &'a Value, ty_stack: &mut Vec<(&'a [Ty], usize)>) -> u128 {
    let mut h = DualHasher::seeded(ARENA_TAG_VALUE, index);
    hash_value(&mut h, val, ty_stack);
    h.finish_u128()
}

#[inline]
fn inst_hash_128(index: u32, inst: &Inst) -> u128 {
    let mut h = DualHasher::seeded(ARENA_TAG_INST, index);
    hash_inst(&mut h, inst);
    h.finish_u128()
}

#[inline]
fn module_record_hash_128(index: u32, rec: &ModuleRecord) -> u128 {
    let mut h = DualHasher::seeded(ARENA_TAG_MOD_REC, index);
    hash_module_record(&mut h, rec);
    h.finish_u128()
}

#[inline]
fn import_hash_128(index: u32, imp: &ImportDecl) -> u128 {
    let mut h = DualHasher::seeded(ARENA_TAG_IMPORT, index);
    hash_import_decl(&mut h, imp);
    h.finish_u128()
}

#[inline]
fn export_hash_128(index: u32, exp: &ExportDecl) -> u128 {
    let mut h = DualHasher::seeded(ARENA_TAG_EXPORT, index);
    hash_export_decl(&mut h, exp);
    h.finish_u128()
}

#[inline]
fn module_request_hash_128(index: u32, req: &ModuleRequest) -> u128 {
    let mut h = DualHasher::seeded(ARENA_TAG_MOD_REQ, index);
    hash_module_request(&mut h, req);
    h.finish_u128()
}

fn compute_module_digest(module: &Module) -> [u64; 2] {
    let Module {
        dialect,
        sym,
        consts,
        classes,
        functions,
        module_records,
        imports,
        exports,
        module_requests,
        insts,
        blocks,
        values,
    } = module;
    let mut ty_stack: Vec<(&[Ty], usize)> = Vec::new();
    let mut source_memo: SourceCodeMemo = HashMap::new();
    let mut acc = dialect_hash_128(*dialect);

    for i in 0..sym.len() {
        acc = acc.wrapping_add(sym_hash_128(sym, sat_len_u32(i)));
    }
    for i in 0..consts.len() {
        acc = acc.wrapping_add(const_hash_128(consts, sat_len_u32(i)));
    }
    for (i, cls) in classes.iter().enumerate() {
        if let Some((ch, _)) = class_hash_128(sat_len_u32(i), cls, None, &mut ty_stack) {
            acc = acc.wrapping_add(ch);
        }
    }
    for (i, fd) in functions.iter().enumerate() {
        acc = acc.wrapping_add(func_hash_128(
            sat_len_u32(i),
            fd,
            &mut ty_stack,
            &mut source_memo,
        ));
    }
    for (i, bb) in blocks.iter().enumerate() {
        acc = acc.wrapping_add(block_hash_128(sat_len_u32(i), bb));
    }
    for (i, val) in values.iter().enumerate() {
        acc = acc.wrapping_add(value_hash_128(sat_len_u32(i), val, &mut ty_stack));
    }
    for (i, inst) in insts.iter().enumerate() {
        acc = acc.wrapping_add(inst_hash_128(sat_len_u32(i), inst));
    }
    for (i, rec) in module_records.iter().enumerate() {
        acc = acc.wrapping_add(module_record_hash_128(sat_len_u32(i), rec));
    }
    for (i, imp) in imports.iter().enumerate() {
        acc = acc.wrapping_add(import_hash_128(sat_len_u32(i), imp));
    }
    for (i, exp) in exports.iter().enumerate() {
        acc = acc.wrapping_add(export_hash_128(sat_len_u32(i), exp));
    }
    for (i, req) in module_requests.iter().enumerate() {
        acc = acc.wrapping_add(module_request_hash_128(sat_len_u32(i), req));
    }

    digest_from_u128(acc)
}

struct ExtendedTailShape {
    shape: ModuleShape,
    touched_classes: Vec<ClassId>,
}

/// Verify in one `O(|Module|)` pass over `0..prev` that the pre-append prefix
/// of `module` matches `prev.digest` (recording exact `(class_index, old_hash)`
/// entries for any classes that received appended tail methods), then advance
/// the homomorphic accumulator to the current module watermark in
/// `O(Δ + ∑_{c ∈ touched_classes} |c|)` without re-scanning `0..prev`.
fn compute_extended_tail_shape(module: &Module, prev: &ModuleShape) -> Option<ExtendedTailShape> {
    if prev.has_saturated_field() {
        return None;
    }
    let Module {
        dialect,
        sym,
        consts,
        classes,
        functions,
        module_records,
        imports,
        exports,
        module_requests,
        insts,
        blocks,
        values,
    } = module;

    let cur_classes = sat_len_u32(classes.len());
    let cur_funcs = sat_len_u32(functions.len());
    let cur_blocks = sat_len_u32(blocks.len());
    let cur_insts = sat_len_u32(insts.len());
    let cur_values = sat_len_u32(values.len());
    let cur_consts = sat_len_u32(consts.len());
    let cur_syms = sat_len_u32(sym.len());
    let cur_module_records = sat_len_u32(module_records.len());
    let cur_imports = sat_len_u32(imports.len());
    let cur_exports = sat_len_u32(exports.len());
    let cur_module_requests = sat_len_u32(module_requests.len());

    if cur_classes != prev.classes
        || cur_funcs == u32::MAX
        || cur_blocks == u32::MAX
        || cur_insts == u32::MAX
        || cur_values == u32::MAX
        || cur_consts == u32::MAX
        || cur_syms == u32::MAX
        || cur_funcs < prev.funcs
        || cur_blocks < prev.blocks
        || cur_insts < prev.insts
        || cur_values < prev.values
        || cur_consts < prev.consts
        || cur_syms < prev.syms
        || cur_module_records != prev.module_records
        || cur_imports != prev.imports
        || cur_exports != prev.exports
        || cur_module_requests != prev.module_requests
    {
        return None;
    }

    let mut ty_stack: Vec<(&[Ty], usize)> = Vec::new();
    let mut source_memo: SourceCodeMemo = HashMap::new();
    let mut prefix_acc = dialect_hash_128(*dialect);

    for i in 0..prev.syms {
        prefix_acc = prefix_acc.wrapping_add(sym_hash_128(sym, i));
    }
    for i in 0..prev.consts {
        prefix_acc = prefix_acc.wrapping_add(const_hash_128(consts, i));
    }
    let funcs_limit = Some((prev.funcs, cur_funcs));
    let mut appended_method_classes: Vec<(u32, u128)> = Vec::new();
    for (ci, cls) in classes[..prev.classes as usize].iter().enumerate() {
        let ci_u32 = ci as u32;
        let (ch, saw_appended) = class_hash_128(ci_u32, cls, funcs_limit, &mut ty_stack)?;
        prefix_acc = prefix_acc.wrapping_add(ch);
        if saw_appended {
            appended_method_classes.push((ci_u32, ch));
        }
    }
    for (fi, fd) in functions[..prev.funcs as usize].iter().enumerate() {
        prefix_acc = prefix_acc.wrapping_add(func_hash_128(
            fi as u32,
            fd,
            &mut ty_stack,
            &mut source_memo,
        ));
    }
    for (bi, bb) in blocks[..prev.blocks as usize].iter().enumerate() {
        prefix_acc = prefix_acc.wrapping_add(block_hash_128(bi as u32, bb));
    }
    for (vi, val) in values[..prev.values as usize].iter().enumerate() {
        prefix_acc = prefix_acc.wrapping_add(value_hash_128(vi as u32, val, &mut ty_stack));
    }
    for (ii, inst) in insts[..prev.insts as usize].iter().enumerate() {
        prefix_acc = prefix_acc.wrapping_add(inst_hash_128(ii as u32, inst));
    }
    for (mi, rec) in module_records[..prev.module_records as usize]
        .iter()
        .enumerate()
    {
        prefix_acc = prefix_acc.wrapping_add(module_record_hash_128(mi as u32, rec));
    }
    for (ii, imp) in imports[..prev.imports as usize].iter().enumerate() {
        prefix_acc = prefix_acc.wrapping_add(import_hash_128(ii as u32, imp));
    }
    for (ei, exp) in exports[..prev.exports as usize].iter().enumerate() {
        prefix_acc = prefix_acc.wrapping_add(export_hash_128(ei as u32, exp));
    }
    for (ri, req) in module_requests[..prev.module_requests as usize]
        .iter()
        .enumerate()
    {
        prefix_acc = prefix_acc.wrapping_add(module_request_hash_128(ri as u32, req));
    }

    if digest_from_u128(prefix_acc) != prev.digest {
        return None;
    }

    let mut cur_acc = prefix_acc;
    for i in prev.syms..cur_syms {
        cur_acc = cur_acc.wrapping_add(sym_hash_128(sym, i));
    }
    for i in prev.consts..cur_consts {
        cur_acc = cur_acc.wrapping_add(const_hash_128(consts, i));
    }
    let mut touched_classes = Vec::with_capacity(appended_method_classes.len());
    for (ci_u32, old_cls_h) in appended_method_classes {
        let cls = &classes[ci_u32 as usize];
        let (new_cls_h, _) = class_hash_128(ci_u32, cls, None, &mut ty_stack)?;
        cur_acc = cur_acc.wrapping_sub(old_cls_h).wrapping_add(new_cls_h);
        touched_classes.push(ClassId::new(ci_u32));
    }
    for (offset, fd) in functions[prev.funcs as usize..].iter().enumerate() {
        cur_acc = cur_acc.wrapping_add(func_hash_128(
            prev.funcs + offset as u32,
            fd,
            &mut ty_stack,
            &mut source_memo,
        ));
    }
    for (offset, bb) in blocks[prev.blocks as usize..].iter().enumerate() {
        cur_acc = cur_acc.wrapping_add(block_hash_128(prev.blocks + offset as u32, bb));
    }
    for (offset, val) in values[prev.values as usize..].iter().enumerate() {
        cur_acc = cur_acc.wrapping_add(value_hash_128(
            prev.values + offset as u32,
            val,
            &mut ty_stack,
        ));
    }
    for (offset, inst) in insts[prev.insts as usize..].iter().enumerate() {
        cur_acc = cur_acc.wrapping_add(inst_hash_128(prev.insts + offset as u32, inst));
    }

    let cur_shape = ModuleShape {
        classes: cur_classes,
        funcs: cur_funcs,
        blocks: cur_blocks,
        insts: cur_insts,
        values: cur_values,
        consts: cur_consts,
        syms: cur_syms,
        module_records: cur_module_records,
        imports: cur_imports,
        exports: cur_exports,
        module_requests: cur_module_requests,
        digest: digest_from_u128(cur_acc),
    };
    debug_assert_eq!(cur_shape, ModuleShape::of(module));
    Some(ExtendedTailShape {
        shape: cur_shape,
        touched_classes,
    })
}

/// Outcome reported by [`crate::AnalysisPlatform::prepare_module_cow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrepareStatus {
    /// The module required no in-place rewrite; cached indexes remain valid.
    Unchanged,
    /// The module was mutated in-place.
    Mutated,
}

#[derive(Clone)]
struct ExtEntry {
    type_id: TypeId,
    /// Boxes `Arc<T>` inside `Arc<dyn Any + Send + Sync>` so
    /// `platform_ext::<T>(&self)` can borrow `Option<&Arc<T>>` directly in safe
    /// Rust without atomic reference-count traffic on lookup.
    value: Arc<dyn Any + Send + Sync>,
    debug_name: &'static str,
    approx_bytes: u64,
    reusable_across_tail_harness: bool,
}

impl fmt::Debug for ExtEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtEntry")
            .field("type", &self.debug_name)
            .field("approx_bytes", &self.approx_bytes)
            .field(
                "reusable_across_tail_harness",
                &self.reusable_across_tail_harness,
            )
            .finish()
    }
}

/// Mutable pre-analysis accumulator caching module-wide structural indexes and
/// platform scan extensions across module preparation and tail-harness synthesis.
#[derive(Clone, Debug)]
pub struct PrepareCtx {
    policy_chain: SpecifierPolicyChain,
    shape: Option<ModuleShape>,
    links: Option<ModuleLinkTable>,
    lex_env: Option<Arc<StaticLexEnvIndex>>,
    coroutines: Option<Arc<CoroutineIndex>>,
    uses: Option<Arc<ModuleUses>>,
    platform_exts: Vec<ExtEntry>,
}

impl Default for PrepareCtx {
    fn default() -> Self {
        Self::new(SpecifierPolicyChain::STANDARD)
    }
}

impl PrepareCtx {
    /// Construct an empty [`PrepareCtx`] configured with `policy_chain`.
    #[must_use]
    pub fn new(policy_chain: SpecifierPolicyChain) -> Self {
        Self {
            policy_chain,
            shape: None,
            links: None,
            lex_env: None,
            coroutines: None,
            uses: None,
            platform_exts: Vec::new(),
        }
    }

    /// Construct a [`PrepareCtx`] pre-seeded with `links` built over `module`.
    ///
    /// Synchronizes the context's [`SpecifierPolicyChain`] from
    /// `links.policy_chain()` so subsequent invalidations and rebuilds always
    /// preserve the exact policy chain of `links`.
    #[must_use]
    pub fn with_links(module: &Module, links: ModuleLinkTable) -> Self {
        let policy_chain = links.policy_chain().clone();
        Self {
            policy_chain,
            shape: Some(ModuleShape::of(module)),
            links: Some(links),
            lex_env: None,
            coroutines: None,
            uses: None,
            platform_exts: Vec::new(),
        }
    }

    /// Borrow the currently cached [`ModuleLinkTable`] in `O(1)` without
    /// recomputing [`ModuleShape::of`].
    #[must_use]
    #[inline]
    pub const fn cached_links(&self) -> Option<&ModuleLinkTable> {
        self.links.as_ref()
    }

    /// Borrow both the currently cached [`ModuleLinkTable`] and
    /// [`StaticLexEnvIndex`] in `O(1)` without recomputing [`ModuleShape::of`].
    #[must_use]
    #[inline]
    pub fn cached_links_and_lex_env(&self) -> Option<(&ModuleLinkTable, &Arc<StaticLexEnvIndex>)> {
        Some((self.links.as_ref()?, self.lex_env.as_ref()?))
    }

    /// Return the configured [`SpecifierPolicyChain`].
    #[must_use]
    #[inline]
    pub fn policy_chain(&self) -> SpecifierPolicyChain {
        self.policy_chain.clone()
    }

    /// Return the currently recorded [`ModuleShape`] watermark, if any index
    /// has been bound to a [`Module`].
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> Option<ModuleShape> {
        self.shape
    }

    /// Evict all cached structural indexes and platform extensions after an
    /// arbitrary in-place [`Module`] mutation.
    pub fn invalidate_after_in_place_mutation(&mut self) {
        self.shape = None;
        self.links = None;
        self.lex_env = None;
        self.coroutines = None;
        self.uses = None;
        self.platform_exts.clear();
    }

    #[inline]
    fn sync_shape(&mut self, module: &Module) {
        if self.shape.is_some_and(|s| !s.matches(module)) {
            self.invalidate_after_in_place_mutation();
        }
        if self.shape.is_none() {
            self.shape = Some(ModuleShape::of(module));
        }
    }

    /// Return the cached [`ModuleLinkTable`] for `module`, building it once
    /// with [`Self::policy_chain`] if absent (or if `module`'s [`ModuleShape`]
    /// changed since the previous index was cached).
    pub fn ensure_links(&mut self, module: &Module) -> &ModuleLinkTable {
        self.sync_shape(module);
        let policy_chain = &self.policy_chain;
        self.links.get_or_insert_with(|| {
            ModuleLinkTable::build_with_policy_chain(module, None, policy_chain.clone())
        })
    }

    /// Return both the cached [`ModuleLinkTable`] and [`StaticLexEnvIndex`] for
    /// `module`, building any missing index once.
    pub fn ensure_links_and_lex_env(
        &mut self,
        module: &Module,
    ) -> (&ModuleLinkTable, &Arc<StaticLexEnvIndex>) {
        self.sync_shape(module);
        let policy_chain = &self.policy_chain;
        let links = self.links.get_or_insert_with(|| {
            ModuleLinkTable::build_with_policy_chain(module, None, policy_chain.clone())
        });
        let lex_env = self
            .lex_env
            .get_or_insert_with(|| Arc::new(StaticLexEnvIndex::build(module, &*links)));
        (&*links, &*lex_env)
    }

    /// Return the cached [`CoroutineIndex`] for `module`, building it once if
    /// absent (or if `module`'s [`ModuleShape`] changed).
    pub fn ensure_coroutines(&mut self, module: &Module) -> &Arc<CoroutineIndex> {
        self.sync_shape(module);
        self.coroutines
            .get_or_insert_with(|| Arc::new(CoroutineIndex::build(module)))
    }

    /// Return the cached [`ModuleUses`] CSR reverse use-def index for `module`,
    /// building it once if absent (or if `module`'s [`ModuleShape`] changed).
    pub fn ensure_uses(&mut self, module: &Module) -> &Arc<ModuleUses> {
        self.sync_shape(module);
        self.uses
            .get_or_insert_with(|| Arc::new(ModuleUses::build(module)))
    }

    /// Store or replace a type-erased platform scan extension `Arc<T>` with
    /// default (`0`) reported auxiliary heap bytes.
    ///
    /// When `reusable_across_tail_harness` is `true`, [`Self::extend_tail_appended`]
    /// retains `ext` across [`crate::lifecycle::EntryPlan::append`] tail
    /// harness synthesis; when `false`, tail synthesis evicts `ext`.
    pub fn set_platform_ext<T: Any + Send + Sync>(
        &mut self,
        ext: Arc<T>,
        reusable_across_tail_harness: bool,
    ) {
        self.set_platform_ext_sized(ext, 0, reusable_across_tail_harness);
    }

    /// Store or replace a type-erased platform scan extension `Arc<T>` along
    /// with its estimated heap footprint `approx_bytes` (included in
    /// [`ModuleFacts::approx_heap_bytes`]).
    pub fn set_platform_ext_sized<T: Any + Send + Sync>(
        &mut self,
        ext: Arc<T>,
        approx_bytes: u64,
        reusable_across_tail_harness: bool,
    ) {
        let tid = TypeId::of::<T>();
        let entry = ExtEntry {
            type_id: tid,
            value: Arc::new(ext),
            debug_name: std::any::type_name::<T>(),
            approx_bytes,
            reusable_across_tail_harness,
        };
        match self.platform_exts.binary_search_by_key(&tid, |e| e.type_id) {
            Ok(idx) => self.platform_exts[idx] = entry,
            Err(idx) => self.platform_exts.insert(idx, entry),
        }
    }

    /// Borrow a previously stored platform scan extension `Arc<T>`, if present.
    #[must_use]
    pub fn platform_ext<T: Any + Send + Sync>(&self) -> Option<&Arc<T>> {
        let tid = TypeId::of::<T>();
        let idx = self
            .platform_exts
            .binary_search_by_key(&tid, |e| e.type_id)
            .ok()?;
        self.platform_exts[idx].value.downcast_ref::<Arc<T>>()
    }

    /// Remove all stored platform scan extensions without evicting core
    /// engine-neutral indexes.
    pub fn clear_platform_exts(&mut self) {
        self.platform_exts.clear();
    }

    /// Verify prefix integrity over `0..prev_shape` in one `O(|Module|)` pass,
    /// then advance [`ModuleShape`] in `O(Δ + ∑_{c ∈ touched_classes} |c|)` and
    /// incrementally extend cached structural tables across the appended tail
    /// `[prev_shape..cur_shape]` (such as after
    /// [`crate::lifecycle::EntryPlan::append`]).
    ///
    /// - Performs one `O(|Module|)` prefix digest check over `0..prev_shape`;
    ///   if `self.shape != Some(prev_shape)`, any arena shrank, `classes` or
    ///   module-record tables changed, or the pre-append prefix was mutated
    ///   in-place, falls back conservatively to
    ///   [`Self::invalidate_after_in_place_mutation`].
    /// - Advances [`ModuleShape`] via homomorphic delta updates in
    ///   `O(Δ + ∑_{c ∈ touched_classes} |c|)`.
    /// - When every appended function in `prev_shape.funcs..` carries
    ///   [`FuncRole::SyntheticHarness`], extends [`ModuleLinkTable`] in `O(Δ)`
    ///   when no newly referenced static class enters
    ///   [`ModuleLinkTable::static_class_by_descriptor`] (clearing `links` to
    ///   rebuild if one does) and retains platform extensions marked
    ///   `reusable_across_tail_harness == true`; if any ordinary or initializer
    ///   function was appended, conservatively clears cached `links` and
    ///   platform extensions so subsequent lookups/freezes rebuild full
    ///   `init_order` and standalone-module metadata.
    /// - Retains [`StaticLexEnvIndex`] and [`CoroutineIndex`] zero-copy when
    ///   their `O(Δ)` `can_reuse_across_appended` guards prove the appended
    ///   tail functions cannot alter lexical-scope or coroutine tables.
    /// - Drops [`ModuleUses`] (built lazily on demand via [`ModuleFacts::uses`]).
    pub fn extend_tail_appended(&mut self, module: &Module, prev_shape: ModuleShape) {
        if self.shape != Some(prev_shape) {
            self.invalidate_after_in_place_mutation();
            return;
        }
        let Some(ExtendedTailShape {
            shape: cur_shape,
            touched_classes,
        }) = compute_extended_tail_shape(module, &prev_shape)
        else {
            self.invalidate_after_in_place_mutation();
            return;
        };
        if cur_shape == prev_shape {
            return;
        }

        let prev_funcs = prev_shape.funcs as usize;
        let prev_insts = prev_shape.insts as usize;
        let prev_values = prev_shape.values as usize;
        let all_synthetic_harness = module.functions[prev_funcs..]
            .iter()
            .all(|fd| fd.role == FuncRole::SyntheticHarness);

        if all_synthetic_harness {
            if self.links.as_mut().is_some_and(|links| {
                !links.try_extend_appended(module, prev_values, &touched_classes)
            }) {
                self.links = None;
            }
            self.platform_exts
                .retain(|entry| entry.reusable_across_tail_harness);
        } else {
            self.links = None;
            self.platform_exts.clear();
        }

        if self.lex_env.is_some() {
            if !StaticLexEnvIndex::can_reuse_across_appended(module, prev_funcs, prev_insts) {
                self.lex_env = None;
            } else {
                #[cfg(debug_assertions)]
                if let Some(retained) = self.lex_env.as_ref() {
                    if let Some(links) = self.links.as_ref() {
                        debug_assert_eq!(**retained, StaticLexEnvIndex::build(module, links));
                    } else {
                        let fresh_links = ModuleLinkTable::build_with_policy_chain(
                            module,
                            None,
                            self.policy_chain.clone(),
                        );
                        debug_assert_eq!(
                            **retained,
                            StaticLexEnvIndex::build(module, &fresh_links)
                        );
                    }
                }
            }
        }

        if self.coroutines.is_some() {
            if !CoroutineIndex::can_reuse_across_appended(module, prev_funcs, prev_insts) {
                self.coroutines = None;
            } else {
                #[cfg(debug_assertions)]
                if let Some(retained) = self.coroutines.as_ref() {
                    debug_assert_eq!(**retained, CoroutineIndex::build(module));
                }
            }
        }

        self.uses = None;
        self.shape = Some(cur_shape);
    }

    /// Build any remaining missing eager structural indexes (polling `cancel`
    /// between phases) and seal `self` into an immutable `Arc<ModuleFacts>`
    /// (with [`ModuleUses`] deferred lazily to [`ModuleFacts::uses`] unless
    /// [`Self::ensure_uses`] already populated it).
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::Cancelled`] immediately if `cancel` triggers.
    pub fn try_freeze(
        mut self,
        module: &Module,
        reactive_model: Option<Arc<ReactiveModelIndex>>,
        cancel: Option<&CancelToken>,
    ) -> Result<Arc<ModuleFacts>, ExecutionError> {
        check_cancel(cancel)?;
        self.sync_shape(module);
        let shape = self.shape.unwrap_or_else(|| ModuleShape::of(module));

        let links = match self.links.take() {
            Some(links) => links,
            None => {
                let built = ModuleLinkTable::build_with_policy_chain(
                    module,
                    None,
                    self.policy_chain.clone(),
                );
                check_cancel(cancel)?;
                built
            }
        };

        let static_lex_env = match self.lex_env.take() {
            Some(lex_env) => lex_env,
            None => {
                check_cancel(cancel)?;
                let built = Arc::new(StaticLexEnvIndex::build(module, &links));
                check_cancel(cancel)?;
                built
            }
        };

        let coroutines = match self.coroutines.take() {
            Some(coroutines) => coroutines,
            None => {
                check_cancel(cancel)?;
                let built = Arc::new(CoroutineIndex::build(module));
                check_cancel(cancel)?;
                built
            }
        };

        let uses = Mutex::new(self.uses.take());

        Ok(Arc::new(ModuleFacts {
            shape,
            policy_chain: self.policy_chain,
            links,
            static_lex_env,
            coroutines,
            uses,
            reactive_model,
            platform_exts: self.platform_exts.into_boxed_slice(),
        }))
    }

    /// Uncancelled counterpart to [`Self::try_freeze`], sealing `self` into an
    /// immutable `Arc<ModuleFacts>`.
    #[must_use]
    pub fn freeze(
        self,
        module: &Module,
        reactive_model: Option<Arc<ReactiveModelIndex>>,
    ) -> Arc<ModuleFacts> {
        match self.try_freeze(module, reactive_model, None) {
            Ok(facts) => facts,
            Err(_) => unreachable!("uncancelled PrepareCtx::freeze cannot return ExecutionError"),
        }
    }
}

enum ScopedFactsTarget<'a> {
    Borrowed(&'a ModuleFacts),
    Shared(Arc<ModuleFacts>),
}

impl ScopedFactsTarget<'_> {
    #[inline]
    fn evict_uses_if_weak(&self, expected: &Weak<ModuleUses>) {
        match self {
            Self::Borrowed(facts) => facts.evict_uses_if_weak(expected),
            Self::Shared(facts) => facts.evict_uses_if_weak(expected),
        }
    }
}

/// Cancellation-safe RAII borrow of a lazily populated [`ModuleUses`] table on
/// [`ModuleFacts`]: evicts the exact table installed by this guard on drop
/// unless [`Self::commit`] is called on normal completion.
pub(crate) struct ScopedModuleUses<'a> {
    uses: Option<Arc<ModuleUses>>,
    evict_on_drop: Option<(ScopedFactsTarget<'a>, Weak<ModuleUses>)>,
}

impl ScopedModuleUses<'_> {
    #[inline]
    pub(crate) fn as_uses(&self) -> Option<&ModuleUses> {
        self.uses.as_deref()
    }

    #[inline]
    pub(crate) fn release_local_handle(&mut self) {
        self.uses = None;
    }

    #[inline]
    pub(crate) fn commit(mut self) {
        self.evict_on_drop = None;
    }
}

impl Drop for ScopedModuleUses<'_> {
    fn drop(&mut self) {
        if let Some((target, ref expected_weak)) = self.evict_on_drop.take() {
            target.evict_uses_if_weak(expected_weak);
        }
    }
}

/// Immutable, shareable (`Send + Sync`) bundle of pre-indexed whole-module
/// structural tables bound to a [`ModuleShape`] snapshot.
#[derive(Debug)]
pub struct ModuleFacts {
    shape: ModuleShape,
    policy_chain: SpecifierPolicyChain,
    links: ModuleLinkTable,
    static_lex_env: Arc<StaticLexEnvIndex>,
    coroutines: Arc<CoroutineIndex>,
    uses: Mutex<Option<Arc<ModuleUses>>>,
    reactive_model: Option<Arc<ReactiveModelIndex>>,
    platform_exts: Box<[ExtEntry]>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PrepareCtx>();
    assert_send_sync::<ModuleFacts>();
};

impl ModuleFacts {
    /// Build a fresh `Arc<ModuleFacts>` over `module` using `policy_chain` and
    /// `reactive_model: None`.
    #[must_use]
    pub fn build(module: &Module, policy_chain: SpecifierPolicyChain) -> Arc<Self> {
        PrepareCtx::new(policy_chain).freeze(module, None)
    }

    /// Cancellable counterpart to [`Self::build`].
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionError::Cancelled`] immediately if `cancel` triggers.
    pub fn try_build(
        module: &Module,
        policy_chain: SpecifierPolicyChain,
        cancel: Option<&CancelToken>,
    ) -> Result<Arc<Self>, ExecutionError> {
        PrepareCtx::new(policy_chain).try_freeze(module, None, cancel)
    }

    /// Structural [`ModuleShape`] watermark of the [`Module`] this bundle was
    /// built against.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> ModuleShape {
        self.shape
    }

    /// Return `true` iff `self.shape().matches(module)` holds.
    #[must_use]
    #[inline]
    pub fn matches_module(&self, module: &Module) -> bool {
        self.shape.matches(module)
    }

    /// Return the [`SpecifierPolicyChain`] used to build [`Self::links`].
    #[must_use]
    #[inline]
    pub fn policy_chain(&self) -> SpecifierPolicyChain {
        self.policy_chain.clone()
    }

    /// Borrow the prebuilt [`ModuleLinkTable`].
    #[must_use]
    #[inline]
    pub const fn links(&self) -> &ModuleLinkTable {
        &self.links
    }

    /// Borrow the shared [`StaticLexEnvIndex`].
    #[must_use]
    #[inline]
    pub const fn static_lex_env(&self) -> &Arc<StaticLexEnvIndex> {
        &self.static_lex_env
    }

    /// Borrow the shared [`CoroutineIndex`].
    #[must_use]
    #[inline]
    pub const fn coroutines(&self) -> &Arc<CoroutineIndex> {
        &self.coroutines
    }

    /// Return `true` when the lazy [`ModuleUses`] CSR index is currently
    /// resident in this bundle.
    #[must_use]
    pub fn has_cached_uses(&self) -> bool {
        self.uses
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }

    fn get_or_insert_uses_validated(
        &self,
        module: &Module,
    ) -> (Arc<ModuleUses>, Option<Weak<ModuleUses>>) {
        debug_assert!(self.matches_module(module));
        {
            let guard = self.uses.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(existing) = guard.as_ref() {
                return (Arc::clone(existing), None);
            }
        }
        let built = Arc::new(ModuleUses::build(module));
        let mut guard = self.uses.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = guard.as_ref() {
            (Arc::clone(existing), None)
        } else {
            let installed_weak = Arc::downgrade(&built);
            *guard = Some(Arc::clone(&built));
            (built, Some(installed_weak))
        }
    }

    fn evict_uses_if_weak(&self, expected: &Weak<ModuleUses>) {
        let taken = {
            let mut guard = self.uses.lock().unwrap_or_else(PoisonError::into_inner);
            if guard
                .as_ref()
                .is_some_and(|cur| Weak::ptr_eq(expected, &Arc::downgrade(cur)))
            {
                guard.take()
            } else {
                None
            }
        };
        drop(taken);
    }

    /// Populate (if absent) and return the cached [`ModuleUses`] for a `module`
    /// that the caller has already verified via [`Self::matches_module`],
    /// avoiding a duplicate whole-module structural digest pass.
    #[must_use]
    pub(crate) fn uses_for_validated_module(&self, module: &Module) -> Arc<ModuleUses> {
        self.get_or_insert_uses_validated(module).0
    }

    /// Populate (if absent) and borrow [`ModuleUses`] for an already-validated
    /// `module` inside a cancellation-safe RAII guard that atomically tracks
    /// installation ownership and evicts the installed table if dropped before
    /// [`ScopedModuleUses::commit`].
    #[must_use]
    pub(crate) fn scoped_uses_for_validated_module(&self, module: &Module) -> ScopedModuleUses<'_> {
        let (uses, installed_ptr) = self.get_or_insert_uses_validated(module);
        let evict_on_drop = installed_ptr.map(|ptr| (ScopedFactsTarget::Borrowed(self), ptr));
        ScopedModuleUses {
            uses: Some(uses),
            evict_on_drop,
        }
    }

    /// `Arc<Self>`-backed counterpart to [`Self::scoped_uses_for_validated_module`],
    /// yielding a `'static` RAII guard that can outlive a consumed solver box.
    #[must_use]
    pub(crate) fn scoped_uses_for_validated_arc(
        self: &Arc<Self>,
        module: &Module,
    ) -> ScopedModuleUses<'static> {
        let (uses, installed_ptr) = self.get_or_insert_uses_validated(module);
        let evict_on_drop =
            installed_ptr.map(|ptr| (ScopedFactsTarget::Shared(Arc::clone(self)), ptr));
        ScopedModuleUses {
            uses: Some(uses),
            evict_on_drop,
        }
    }

    /// Return the shared [`ModuleUses`] CSR reverse use-def index for `module`,
    /// building and caching it lazily on first demand when
    /// [`Self::matches_module`]`(module)` holds (or returning a fresh uncached
    /// [`ModuleUses`] if `module` no longer matches [`Self::shape`]).
    #[must_use]
    pub fn uses(&self, module: &Module) -> Arc<ModuleUses> {
        if !self.matches_module(module) {
            return Arc::new(ModuleUses::build(module));
        }
        self.uses_for_validated_module(module)
    }

    /// Evict and drop any cached [`ModuleUses`] CSR table so transient
    /// closed-dispatch use-def memory can be reclaimed before downstream
    /// dataflow phases.
    pub fn evict_uses(&self) {
        let taken = self
            .uses
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        drop(taken);
    }

    /// Borrow the optional pre-indexed [`ReactiveModelIndex`], when supplied at
    /// freeze time.
    #[must_use]
    #[inline]
    pub const fn reactive_model(&self) -> Option<&Arc<ReactiveModelIndex>> {
        self.reactive_model.as_ref()
    }

    /// Borrow a previously stored type-erased platform scan extension `Arc<T>`,
    /// if present.
    #[must_use]
    pub fn platform_ext<T: Any + Send + Sync>(&self) -> Option<&Arc<T>> {
        let tid = TypeId::of::<T>();
        let idx = self
            .platform_exts
            .binary_search_by_key(&tid, |e| e.type_id)
            .ok()?;
        self.platform_exts[idx].value.downcast_ref::<Arc<T>>()
    }

    /// Approximate total heap memory retained across all owned/shared tables
    /// (including any currently resident cached [`ModuleUses`]) and platform
    /// scan extensions in bytes (32/64-bit safe saturating sum).
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let uses_bytes = self
            .uses
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map_or(0, |u| u.approx_heap_bytes());
        let mut total = self
            .links
            .approx_heap_bytes()
            .saturating_add(self.static_lex_env.approx_heap_bytes())
            .saturating_add(self.coroutines.approx_heap_bytes())
            .saturating_add(uses_bytes)
            .saturating_add(
                self.reactive_model
                    .as_ref()
                    .map_or(0, |r| r.approx_heap_bytes()),
            )
            .saturating_add(
                (self.platform_exts.len() as u64)
                    .saturating_mul(std::mem::size_of::<ExtEntry>() as u64),
            );
        for ext in &self.platform_exts {
            total = total.saturating_add(ext.approx_bytes);
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;
    use std::sync::Arc;

    use erek_ir::consts::{Const, ObjectEntry};
    use erek_ir::function::{Block, FunctionData, Inst, Value, ValueDef};
    use erek_ir::id::{BlockId, ClassId, FuncId, InstId, ValueId};
    use erek_ir::module::{
        ClassData, ClassRole, EsModule, ExportDecl, FuncRole, FunctionKind, ImportDecl, Modifiers,
        Module, ModuleRecord, ModuleRecordKind, ModuleRequest,
    };
    use erek_ir::op::{CallKind, DefineClassData, EnvBase, Op};
    use erek_ir::ty::Ty;

    use super::*;
    use crate::AnalysisPlatform;
    use crate::callgraph::{
        CallGraph, ClosedDispatchBudget, ClosedDispatchIndex, NoAliasOracle, ReactiveModelIndex,
    };
    use crate::dataflow::pta::{
        AdaptivePtaStage, PtaConfig, Rung2AliasOracle, analyze, analyze_with_links_and_roots,
        try_analyze_adaptive_with_links,
    };
    use crate::lifecycle::{
        EntryPlan, LifecycleArgSpec, LifecycleComponentSpec, LifecycleHarnessConfig,
        LifecycleHookCall,
    };
    use crate::testutil::{
        add_block, add_func_named, add_param, emit, emit_void, entry_of, link, load_number,
        load_string, mk_module,
    };

    #[derive(Debug, PartialEq, Eq)]
    struct ReusablePlatformScan {
        tag: u32,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct EphemeralPlatformScan {
        count: usize,
    }

    #[derive(Debug)]
    struct NoopTestPlatform;

    impl AnalysisPlatform for NoopTestPlatform {}

    #[derive(Debug)]
    struct MutatingTestPlatform;

    impl AnalysisPlatform for MutatingTestPlatform {
        fn needs_prepare_module(&self, _module: &Module) -> bool {
            true
        }

        fn prepare_module(&self, module: &mut Module) {
            let fn_id = add_func_named(module, "__prepared_helper__");
            let entry = entry_of(module, fn_id);
            emit_void(module, entry, Op::Return { value: None });
        }
    }

    fn build_lex_and_coro_fixture() -> Module {
        let mut m = mk_module();
        let outer = add_func_named(&mut m, "outer_fn");
        let inner = add_func_named(&mut m, "inner_fn");
        let coro = add_func_named(&mut m, "async_worker");

        let b_out = entry_of(&m, outer);
        let _ = emit(
            &mut m,
            b_out,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let v_num = load_number(&mut m, b_out, 19.0);
        let _ = emit_void(
            &mut m,
            b_out,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: v_num,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let def_inner = emit(
            &mut m,
            b_out,
            Op::DefineFunc {
                body: inner,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let clos = emit(&mut m, b_out, Op::AllocClosure { func: def_inner });
        let _ = emit(
            &mut m,
            b_out,
            Op::Call {
                callee: clos,
                this: None,
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b_out, Op::Return { value: None });

        let b_in = entry_of(&m, inner);
        let read_lex = emit(
            &mut m,
            b_in,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        emit_void(
            &mut m,
            b_in,
            Op::Return {
                value: Some(read_lex),
            },
        );

        let b_coro = entry_of(&m, coro);
        let gen_h = emit(&mut m, b_coro, Op::AsyncFunctionEnter);
        let awaited_str = load_string(&mut m, b_coro, "payload");
        let aw = emit(
            &mut m,
            b_coro,
            Op::AwaitUncaught {
                funcobj: gen_h,
                value: awaited_str,
            },
        );
        let _ = emit(
            &mut m,
            b_coro,
            Op::SuspendGenerator {
                genobj: gen_h,
                value: aw,
            },
        );
        let resumed = emit(&mut m, b_coro, Op::ResumeGenerator { genobj: gen_h });
        emit_void(
            &mut m,
            b_coro,
            Op::Return {
                value: Some(resumed),
            },
        );

        m
    }

    fn append_synthetic_harness_func(m: &mut Module, name: &str) -> (FuncId, BlockId) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(ClassId::new(0), sym, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd.role = FuncRole::SyntheticHarness;
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[0].methods.push(fid);
        (fid, bid)
    }

    #[test]
    fn prepare_ctx_cow_unchanged_borrows_and_mutated_clones_and_invalidates() {
        let m = build_lex_and_coro_fixture();
        let orig_ptr: *const Module = &m;

        let mut ctx = PrepareCtx::default();
        assert_eq!(ctx.shape(), None);

        let (_, lex_arc) = ctx.ensure_links_and_lex_env(&m);
        let lex_before = Arc::clone(lex_arc);
        let coro_before = Arc::clone(ctx.ensure_coroutines(&m));
        let uses_before = Arc::clone(ctx.ensure_uses(&m));
        ctx.set_platform_ext_sized(Arc::new(ReusablePlatformScan { tag: 11 }), 256, true);
        ctx.set_platform_ext(Arc::new(EphemeralPlatformScan { count: 3 }), false);
        assert_eq!(ctx.shape(), Some(ModuleShape::of(&m)));
        assert_eq!(
            ctx.platform_ext::<ReusablePlatformScan>()
                .map(|a| a.as_ref()),
            Some(&ReusablePlatformScan { tag: 11 })
        );

        // 1. `Unchanged`: `Cow::Borrowed` stays uncloned and all cached `Arc`s survive intact.
        let mut cow = Cow::Borrowed(&m);
        let status = NoopTestPlatform.prepare_module_cow(&mut cow, &mut ctx);
        assert_eq!(status, PrepareStatus::Unchanged);
        assert!(matches!(cow, Cow::Borrowed(_)));
        assert!(std::ptr::eq(&*cow, orig_ptr));
        assert_eq!(ctx.shape(), Some(ModuleShape::of(&m)));
        let (_, lex_after_noop) = ctx.ensure_links_and_lex_env(&cow);
        assert!(Arc::ptr_eq(&lex_before, lex_after_noop));
        assert!(Arc::ptr_eq(&coro_before, ctx.ensure_coroutines(&cow)));
        assert!(Arc::ptr_eq(&uses_before, ctx.ensure_uses(&cow)));
        assert!(ctx.platform_ext::<ReusablePlatformScan>().is_some());
        assert!(ctx.platform_ext::<EphemeralPlatformScan>().is_some());

        // Verify defaulted `plan_entry_with_ctx` and `build_reactive_model_with_ctx` reuse `ctx`.
        let plan = NoopTestPlatform.plan_entry_with_ctx(&cow, &mut ctx, None);
        assert_eq!(plan.init_funcs(), &[]);
        let reactive = NoopTestPlatform.build_reactive_model_with_ctx(&cow, &mut ctx);
        assert_eq!(reactive.class_accessors.len(), 0);

        // 2. `Mutated`: `Cow::Borrowed` clones once on first write and `ctx` invalidates cleanly.
        let status_mut = MutatingTestPlatform.prepare_module_cow(&mut cow, &mut ctx);
        assert_eq!(status_mut, PrepareStatus::Mutated);
        assert!(matches!(cow, Cow::Owned(_)));
        assert!(!std::ptr::eq(&*cow, orig_ptr));
        assert_eq!(ctx.shape(), None);
        assert!(ctx.platform_ext::<ReusablePlatformScan>().is_none());
        assert!(ctx.platform_ext::<EphemeralPlatformScan>().is_none());
        assert!(!ModuleShape::of(&m).matches(&cow));

        // Rebuilding and freezing over `&cow` stamps the new shape accurately.
        ctx.set_platform_ext_sized(Arc::new(ReusablePlatformScan { tag: 29 }), 384, true);
        let frozen = ctx.freeze(&cow, Some(Arc::new(reactive)));
        assert!(frozen.matches_module(&cow));
        assert!(!frozen.matches_module(&m));
        assert_eq!(
            frozen
                .platform_ext::<ReusablePlatformScan>()
                .map(|a| a.as_ref()),
            Some(&ReusablePlatformScan { tag: 29 })
        );
        assert!(frozen.approx_heap_bytes() >= 384);
    }

    #[test]
    fn extend_tail_appended_reuses_tables_across_entry_plan_and_rebuilds_on_hazards() {
        // Construct a 2-record ESM + lifecycle component module with lexical closures and coroutines.
        let mut m = build_lex_and_coro_fixture();
        let prod_desc = m.sym.intern("Lpkg/producer;");
        let cons_desc = m.sym.intern("Lpkg/consumer;");
        let x_sym = m.sym.intern("sharedToken");
        let req_sym = m.sym.intern("./producer");

        let prod_cid = ClassId::new(m.classes.len() as u32);
        let mut prod_cls = ClassData::new(prod_desc, prod_desc);
        prod_cls.role = ClassRole::ModuleRecord;
        m.classes.push(prod_cls);
        let prod_rec = m.add_module_record(ModuleRecord {
            name: prod_desc,
            owner_class: Some(prod_cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: x_sym,
                    export_name: x_sym,
                }],
                module_requests: Vec::new(),
            }),
        });
        m.classes[prod_cid.index()].module_record = Some(prod_rec);

        let cons_cid = ClassId::new(m.classes.len() as u32);
        let mut cons_cls = ClassData::new(cons_desc, cons_desc);
        cons_cls.role = ClassRole::ModuleRecord;
        m.classes.push(cons_cls);
        let cons_rec = m.add_module_record(ModuleRecord {
            name: cons_desc,
            owner_class: Some(cons_cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    local_name: x_sym,
                    import_name: x_sym,
                    module_request: req_sym,
                }],
                exports: Vec::new(),
                module_requests: vec![ModuleRequest {
                    specifier: req_sym,
                    lazy: false,
                }],
            }),
        });
        m.classes[cons_cid.index()].module_record = Some(cons_rec);

        // Producer init + Consumer init + Component constructor & lifecycle methods.
        let prod_init = FuncId::new(m.functions.len() as u32);
        {
            let fn_sym = m.sym.intern("prod_init");
            let mut fd = FunctionData::new(prod_cid, fn_sym, FunctionKind::Function);
            fd.role = FuncRole::ModuleInit;
            let b = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            fd.blocks.push(b);
            m.functions.push(fd);
            m.classes[prod_cid.index()].methods.push(prod_init);
            let tok_val = load_string(&mut m, b, "init_token");
            emit_void(
                &mut m,
                b,
                Op::StoreModuleVar {
                    index: 0,
                    value: tok_val,
                },
            );
            emit_void(&mut m, b, Op::Return { value: None });
        }
        m.module_records[prod_rec.index()].entry_func = Some(prod_init);

        let cons_init = FuncId::new(m.functions.len() as u32);
        {
            let fn_sym = m.sym.intern("cons_init");
            let mut fd = FunctionData::new(cons_cid, fn_sym, FunctionKind::Function);
            fd.role = FuncRole::ModuleInit;
            let b = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            fd.blocks.push(b);
            m.functions.push(fd);
            m.classes[cons_cid.index()].methods.push(cons_init);
            let imported = emit(
                &mut m,
                b,
                Op::LoadModuleVar {
                    index: 0,
                    kind: erek_ir::op::ModuleVarKind::External,
                },
            );
            emit_void(
                &mut m,
                b,
                Op::Return {
                    value: Some(imported),
                },
            );
        }
        m.module_records[cons_rec.index()].entry_func = Some(cons_init);

        let comp_ctor = add_func_named(&mut m, "WidgetCtor");
        let _ = add_param(&mut m, comp_ctor, 0);
        let b_comp_ctor = entry_of(&m, comp_ctor);
        emit_void(&mut m, b_comp_ctor, Op::Return { value: None });

        let on_create = add_func_named(&mut m, "onCreateHook");
        let _ = add_param(&mut m, on_create, 0);
        let b_on_create = entry_of(&m, on_create);
        emit_void(&mut m, b_on_create, Op::Return { value: None });

        let on_steady = add_func_named(&mut m, "onSteadyHook");
        let _ = add_param(&mut m, on_steady, 0);
        let _ = add_param(&mut m, on_steady, 1);
        let b_on_steady = entry_of(&m, on_steady);
        emit_void(&mut m, b_on_steady, Op::Return { value: None });

        let on_teardown = add_func_named(&mut m, "onTeardownHook");
        let _ = add_param(&mut m, on_teardown, 0);
        let b_on_teardown = entry_of(&m, on_teardown);
        emit_void(&mut m, b_on_teardown, Op::Return { value: None });

        let mut ctx = PrepareCtx::new(SpecifierPolicyChain::STANDARD);
        let (_, lex_ref) = ctx.ensure_links_and_lex_env(&m);
        let lex_before = Arc::clone(lex_ref);
        let coro_before = Arc::clone(ctx.ensure_coroutines(&m));
        let _ = ctx.ensure_uses(&m);
        ctx.set_platform_ext_sized(Arc::new(ReusablePlatformScan { tag: 77 }), 512, true);
        ctx.set_platform_ext_sized(Arc::new(EphemeralPlatformScan { count: 9 }), 256, false);

        let prev_shape = ModuleShape::of(&m);
        let plan = EntryPlan {
            config: LifecycleHarnessConfig::default(),
            init_funcs: vec![prod_init, cons_init],
            shared_preamble: Vec::new(),
            pre_intern_syms: Vec::new(),
            components: vec![LifecycleComponentSpec {
                class_id: ClassId::new(0),
                ctor: comp_ctor,
                ctor_args: Vec::new(),
                context_prop: None,
                creation_calls: vec![LifecycleHookCall {
                    func: on_create,
                    args: Vec::new(),
                }],
                steady_calls: vec![LifecycleHookCall {
                    func: on_steady,
                    args: vec![LifecycleArgSpec::FreshEmptyObject],
                }],
                teardown_calls: vec![LifecycleHookCall {
                    func: on_teardown,
                    args: Vec::new(),
                }],
            }],
            has_classes: true,
        };
        assert!(plan.needs_harness());
        let harness = plan.append(&mut m);
        assert!(harness.func.is_some());

        ctx.extend_tail_appended(&m, prev_shape);
        assert_eq!(ctx.shape(), Some(ModuleShape::of(&m)));
        assert_eq!(
            ctx.platform_ext::<ReusablePlatformScan>()
                .map(|a| a.as_ref()),
            Some(&ReusablePlatformScan { tag: 77 })
        );
        assert!(ctx.platform_ext::<EphemeralPlatformScan>().is_none());

        let facts = ctx.clone().freeze(&m, None);
        // Zero-copy reuse of `StaticLexEnvIndex` and `CoroutineIndex`!
        assert!(Arc::ptr_eq(facts.static_lex_env(), &lex_before));
        assert!(Arc::ptr_eq(facts.coroutines(), &coro_before));

        // Exact parity against fresh whole-module builds!
        let fresh_links = ModuleLinkTable::build(&m);
        for fi in 0..m.functions.len() {
            let fid = FuncId::new(fi as u32);
            assert_eq!(facts.links().func_class(fid), fresh_links.func_class(fid));
        }
        for bi in 0..m.blocks.len() {
            let bid = BlockId::new(bi as u32);
            assert_eq!(
                facts.links().func_of_block(bid),
                fresh_links.func_of_block(bid)
            );
        }
        assert_eq!(facts.links().init_order(), fresh_links.init_order());
        assert_eq!(
            facts.links().external_load(cons_cid, 0),
            fresh_links.external_load(cons_cid, 0)
        );
        assert_eq!(
            **facts.static_lex_env(),
            StaticLexEnvIndex::build(&m, &fresh_links)
        );
        assert_eq!(**facts.coroutines(), CoroutineIndex::build(&m));

        // Hazard A: Appending a synthetic harness containing `NewLexEnv` + `PutLexVar`
        // or `AllocClosure` invalidates `StaticLexEnvIndex` while retaining `CoroutineIndex`!
        {
            let mut m_lex = m.clone();
            let mut ctx_lex = ctx.clone();
            let shape_before = ModuleShape::of(&m_lex);
            let (_, hb) = append_synthetic_harness_func(&mut m_lex, "__lex_harness__");
            let _ = emit(
                &mut m_lex,
                hb,
                Op::NewLexEnv {
                    parent: EnvBase::Current,
                    num_vars: 1,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            let v = load_number(&mut m_lex, hb, 5.0);
            let put_iid = emit_void(
                &mut m_lex,
                hb,
                Op::PutLexVar {
                    env: EnvBase::Current,
                    level: 0,
                    slot: 0,
                    value: v,
                    kind: erek_ir::LexEnvKind::Plain,
                },
            );
            emit_void(&mut m_lex, hb, Op::Return { value: None });

            assert!(!StaticLexEnvIndex::can_reuse_across_appended(
                &m_lex,
                shape_before.funcs as usize,
                shape_before.insts as usize,
            ));
            assert!(CoroutineIndex::can_reuse_across_appended(
                &m_lex,
                shape_before.funcs as usize,
                shape_before.insts as usize,
            ));

            ctx_lex.extend_tail_appended(&m_lex, shape_before);
            let rebuilt = ctx_lex.freeze(&m_lex, None);
            assert!(!Arc::ptr_eq(rebuilt.static_lex_env(), &lex_before));
            assert!(Arc::ptr_eq(rebuilt.coroutines(), &coro_before));
            assert_eq!(
                **rebuilt.static_lex_env(),
                StaticLexEnvIndex::build(&m_lex, rebuilt.links())
            );
            assert!(!rebuilt.static_lex_env().env_ids_at(put_iid).is_empty());
        }

        // Hazard B: Appending `AllocObject` whose constant shape carries a `MethodRef`
        // or `AllocClosure` must also reject `StaticLexEnvIndex` reuse!
        {
            let mut m_clos = m.clone();
            let shape_before = ModuleShape::of(&m_clos);
            let target_fn = FuncId::new(1);
            let (_, hb) = append_synthetic_harness_func(&mut m_clos, "__obj_method_harness__");
            let mref_cid = m_clos.consts.push(Const::method_ref(target_fn));
            let prop_sym = m_clos.sym.intern("cb");
            let prop_key_cid = m_clos.consts.push(Const::String(prop_sym));
            let obj_shape = m_clos
                .consts
                .push_object([ObjectEntry::new(prop_key_cid, mref_cid)]);
            let _ = emit(&mut m_clos, hb, Op::AllocObject { shape: obj_shape });
            emit_void(&mut m_clos, hb, Op::Return { value: None });

            assert!(!StaticLexEnvIndex::can_reuse_across_appended(
                &m_clos,
                shape_before.funcs as usize,
                shape_before.insts as usize,
            ));
        }
        {
            let mut m_ac = m.clone();
            let shape_before = ModuleShape::of(&m_ac);
            let (_, hb) = append_synthetic_harness_func(&mut m_ac, "__clos_harness__");
            let c = m_ac.consts.push(Const::method_ref(FuncId::new(1)));
            let fn_val = emit(&mut m_ac, hb, Op::LoadConst(c));
            let _ = emit(&mut m_ac, hb, Op::AllocClosure { func: fn_val });
            emit_void(&mut m_ac, hb, Op::Return { value: None });

            assert!(!StaticLexEnvIndex::can_reuse_across_appended(
                &m_ac,
                shape_before.funcs as usize,
                shape_before.insts as usize,
            ));
        }

        // Hazard C: Appending a synthetic harness containing `ResumeGenerator`
        // invalidates `CoroutineIndex` while retaining `StaticLexEnvIndex`!
        {
            let mut m_coro = m.clone();
            let mut ctx_coro = ctx.clone();
            let shape_before = ModuleShape::of(&m_coro);
            let (_, hb) = append_synthetic_harness_func(&mut m_coro, "__coro_harness__");
            let gh = emit(&mut m_coro, hb, Op::AsyncFunctionEnter);
            let s = load_string(&mut m_coro, hb, "extra_await");
            let aw = emit(
                &mut m_coro,
                hb,
                Op::AwaitUncaught {
                    funcobj: gh,
                    value: s,
                },
            );
            let _ = emit(
                &mut m_coro,
                hb,
                Op::SuspendGenerator {
                    genobj: gh,
                    value: aw,
                },
            );
            let res_v = emit(&mut m_coro, hb, Op::ResumeGenerator { genobj: gh });
            emit_void(&mut m_coro, hb, Op::Return { value: Some(res_v) });

            assert!(StaticLexEnvIndex::can_reuse_across_appended(
                &m_coro,
                shape_before.funcs as usize,
                shape_before.insts as usize,
            ));
            assert!(!CoroutineIndex::can_reuse_across_appended(
                &m_coro,
                shape_before.funcs as usize,
                shape_before.insts as usize,
            ));

            ctx_coro.extend_tail_appended(&m_coro, shape_before);
            let rebuilt = ctx_coro.freeze(&m_coro, None);
            assert!(Arc::ptr_eq(rebuilt.static_lex_env(), &lex_before));
            assert!(!Arc::ptr_eq(rebuilt.coroutines(), &coro_before));
            assert_eq!(**rebuilt.coroutines(), CoroutineIndex::build(&m_coro));
            assert_eq!(rebuilt.coroutines().sites().len(), 2);
        }

        // Hazard D: Splicing an instruction into a pre-existing function `0..prev_funcs`
        // fails the `unique_appended == delta_insts` check on both indexes!
        {
            let mut m_spliced = m.clone();
            let shape_before = ModuleShape::of(&m_spliced);
            let existing_b0 = entry_of(&m_spliced, FuncId::new(0));
            let spliced_iid = InstId::new(m_spliced.insts.len() as u32);
            let spliced_vid = ValueId::new(m_spliced.values.len() as u32);
            let undef_cid = m_spliced.consts.push(Const::Undefined);
            m_spliced.values.push(Value {
                def: ValueDef::Inst(spliced_iid),
                ty: Ty::Any,
            });
            m_spliced.insts.push(Inst {
                op: Op::LoadConst(undef_cid),
                result: Some(spliced_vid),
                block: existing_b0,
                loc: None,
            });
            m_spliced.blocks[existing_b0.index()]
                .insts
                .insert(0, spliced_iid);
            let (_, hb) = append_synthetic_harness_func(&mut m_spliced, "__after_splice__");
            emit_void(&mut m_spliced, hb, Op::Return { value: None });

            assert!(!StaticLexEnvIndex::can_reuse_across_appended(
                &m_spliced,
                shape_before.funcs as usize,
                shape_before.insts as usize,
            ));
            assert!(!CoroutineIndex::can_reuse_across_appended(
                &m_spliced,
                shape_before.funcs as usize,
                shape_before.insts as usize,
            ));
        }

        // Cancellation check on `try_freeze` / `ModuleFacts::try_build`.
        let cancelled = CancelToken::new();
        cancelled.cancel();
        assert_eq!(
            ModuleFacts::try_build(&m, SpecifierPolicyChain::STANDARD, Some(&cancelled))
                .unwrap_err(),
            ExecutionError::Cancelled
        );
    }

    #[test]
    fn pta_and_closed_dispatch_with_facts_match_fresh_builds_and_survive_shape_mismatch() {
        let mut m = build_lex_and_coro_fixture();

        // Add a sealed class with constructor, instance method, and dynamic method call
        // so both Rung-2 PTA and `ClosedDispatchIndex` exercise class/method/lexical/coroutine paths.
        let main_fn = add_func_named(&mut m, "func_driver");
        m.functions[main_fn.index()].role = FuncRole::ModuleInit;
        let ctor_fn = add_func_named(&mut m, "ServiceCtor");
        let ctor_this = add_param(&mut m, ctor_fn, 0);
        let ctor_arg = add_param(&mut m, ctor_fn, 1);
        let val_prop = m.sym.intern("item");
        let run_prop = m.sym.intern("process");
        let b_ctor = entry_of(&m, ctor_fn);
        emit_void(
            &mut m,
            b_ctor,
            Op::StoreProp {
                object: ctor_this,
                name: val_prop,
                value: ctor_arg,
            },
        );
        emit_void(&mut m, b_ctor, Op::Return { value: None });

        let proc_fn = add_func_named(&mut m, "processImpl");
        let proc_this = add_param(&mut m, proc_fn, 0);
        let b_proc = entry_of(&m, proc_fn);
        let loaded = emit(
            &mut m,
            b_proc,
            Op::LoadProp {
                object: proc_this,
                name: val_prop,
            },
        );
        emit_void(
            &mut m,
            b_proc,
            Op::Return {
                value: Some(loaded),
            },
        );

        // Also add a helper called from multiple sites so `context_collapse_threshold` retry can fire.
        let id_fn = add_func_named(&mut m, "identityHelper");
        let _ = add_param(&mut m, id_fn, 0);
        let id_arg = add_param(&mut m, id_fn, 1);
        let b_id = entry_of(&m, id_fn);
        emit_void(
            &mut m,
            b_id,
            Op::Return {
                value: Some(id_arg),
            },
        );

        let b_main = entry_of(&m, main_fn);
        let b_tail = add_block(&mut m, main_fn);
        let proc_key_cid = m.consts.push(Const::String(run_prop));
        let proc_mref_cid = m.consts.push(Const::method_ref(proc_fn));
        let members_cid = m
            .consts
            .push_object([ObjectEntry::new(proc_key_cid, proc_mref_cid)]);
        let cls_val = emit(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: ctor_fn,
                heritage: None,
                members: members_cid,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let empty_shape = m.consts.push_object([]);
        let item_obj = emit(&mut m, b_main, Op::AllocObject { shape: empty_shape });
        let inst = emit(
            &mut m,
            b_main,
            Op::Call {
                callee: cls_val,
                this: None,
                args: vec![item_obj],
                kind: CallKind::New,
            },
        );
        emit_void(&mut m, b_main, Op::Branch { dest: b_tail });
        link(&mut m, b_main, b_tail);

        let method_callee = emit(
            &mut m,
            b_tail,
            Op::LoadProp {
                object: inst,
                name: run_prop,
            },
        );
        let call_res = emit(
            &mut m,
            b_tail,
            Op::Call {
                callee: method_callee,
                this: Some(inst),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        let call_iid = match m.value(call_res).expect("call result").def {
            ValueDef::Inst(i) => i,
            other => panic!("expected Inst, got {other:?}"),
        };
        let id_ref_cid = m.consts.push(Const::method_ref(id_fn));
        let id_callee = emit(&mut m, b_tail, Op::LoadConst(id_ref_cid));
        let undef_cid = m.consts.push(Const::Undefined);
        let undef_v = emit(&mut m, b_tail, Op::LoadConst(undef_cid));
        let forwarded = emit(
            &mut m,
            b_tail,
            Op::Call {
                callee: id_callee,
                this: Some(undef_v),
                args: vec![call_res],
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b_tail,
            Op::Return {
                value: Some(forwarded),
            },
        );

        // Freeze `ModuleFacts` including a prebuilt `ReactiveModelIndex`.
        let mut ctx = PrepareCtx::new(SpecifierPolicyChain::STANDARD);
        let reactive = Arc::new({
            let (links, lex) = ctx.ensure_links_and_lex_env(&m);
            ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(&m, links, lex)
        });
        let facts = ctx.freeze(&m, Some(Arc::clone(&reactive)));
        assert!(facts.matches_module(&m));

        let base_cg = CallGraph::build_with_reactive(&m, facts.links(), &reactive);

        // 1. Whole-module PTA with `facts: Some` vs `facts: None` produces bit-exact output!
        let pta_no_facts = analyze_with_links_and_roots(
            &m,
            facts.links(),
            &base_cg,
            &PtaConfig {
                reactive_model: Some(Arc::clone(&reactive)),
                facts: None,
                ..PtaConfig::default()
            },
            None,
        );
        let pta_with_facts = analyze(
            &m,
            &base_cg,
            &PtaConfig {
                reactive_model: None,
                facts: Some(Arc::clone(&facts)),
                ..PtaConfig::default()
            },
        );
        assert_eq!(pta_with_facts, pta_no_facts);

        // 2. Adaptive PTA (`1-CFA` capped -> `0-CFA` retry / Rung-1 fallback) preserves `facts`
        //    and matches `facts: None` bit-for-bit!
        for budget in [4usize, 25_000_000usize] {
            let stage_none = try_analyze_adaptive_with_links(
                &m,
                facts.links(),
                &base_cg,
                &PtaConfig {
                    step_budget: budget,
                    reactive_model: Some(Arc::clone(&reactive)),
                    facts: None,
                    ..PtaConfig::default()
                },
                true,
            )
            .unwrap();
            let stage_some = try_analyze_adaptive_with_links(
                &m,
                facts.links(),
                &base_cg,
                &PtaConfig {
                    step_budget: budget,
                    reactive_model: None,
                    facts: Some(Arc::clone(&facts)),
                    ..PtaConfig::default()
                },
                true,
            )
            .unwrap();
            assert_eq!(stage_some.completion, stage_none.completion);
            assert_eq!(
                stage_some.value.alias_rung_used(),
                stage_none.value.alias_rung_used()
            );
            assert_eq!(stage_some.value.graph(), stage_none.value.graph());
            assert_eq!(stage_some.value.stats(), stage_none.value.stats());
            if let (
                AdaptivePtaStage::Rung2 { outcome: a, .. },
                AdaptivePtaStage::Rung2 { outcome: b, .. },
            ) = (&stage_some.value, &stage_none.value)
            {
                assert_eq!(a, b);
            }
        }

        // 3. `ClosedDispatchIndex::build_with_facts` & `try_build_with_facts` match `try_build_with_reactive`!
        let parts = pta_with_facts.into_parts();
        let r2_graph = parts.graph;
        let r2_oracle = Rung2AliasOracle::new(&m, parts.tables, parts.stats);
        let cd_expected = ClosedDispatchIndex::try_build_with_reactive(
            &m,
            facts.links(),
            facts.static_lex_env(),
            facts.coroutines(),
            &reactive,
            &r2_graph,
            &r2_oracle,
            None,
            false,
            ClosedDispatchBudget::default(),
            None,
        )
        .unwrap();
        let cd_from_facts = ClosedDispatchIndex::try_build_with_facts(
            &m,
            &facts,
            None,
            &r2_graph,
            &r2_oracle,
            None,
            false,
            ClosedDispatchBudget::default(),
            None,
        )
        .unwrap();
        assert_eq!(cd_from_facts, cd_expected);
        assert!(cd_from_facts.is_call_closed(call_iid));
        assert_eq!(
            cd_from_facts.resolved_callees(call_iid),
            Some([proc_fn].as_slice())
        );

        // 4. Stale `ModuleFacts` (shape mismatch after mutating a module clone) falls back
        //    cleanly to fresh index construction without panicking!
        let mut m_grown = m.clone();
        let extra_fn = add_func_named(&mut m_grown, "later_appended_fn");
        let b_extra = entry_of(&m_grown, extra_fn);
        emit_void(&mut m_grown, b_extra, Op::Return { value: None });
        assert!(!facts.matches_module(&m_grown));

        let links_grown = ModuleLinkTable::build(&m_grown);
        let cg_grown = CallGraph::build_with_links(&m_grown, &links_grown);
        let pta_grown_fresh = analyze(
            &m_grown,
            &cg_grown,
            &PtaConfig {
                facts: None,
                ..PtaConfig::default()
            },
        );
        let pta_grown_stale_facts = analyze(
            &m_grown,
            &cg_grown,
            &PtaConfig {
                facts: Some(Arc::clone(&facts)),
                ..PtaConfig::default()
            },
        );
        assert_eq!(pta_grown_stale_facts, pta_grown_fresh);

        let cd_grown_fresh = ClosedDispatchIndex::build_default(
            &m_grown,
            &links_grown,
            &cg_grown,
            &NoAliasOracle,
            None,
        );
        let cd_grown_stale_facts = ClosedDispatchIndex::build_with_facts(
            &m_grown,
            &facts,
            None,
            &cg_grown,
            &NoAliasOracle,
            None,
            false,
        );
        assert_eq!(cd_grown_stale_facts, cd_grown_fresh);
    }

    #[test]
    fn equal_arena_length_in_place_mutations_and_distinct_modules_reject_stale_facts() {
        // 1a. In-place `SuspendGenerator(g, a) -> SuspendGenerator(g, b)` mutation
        //     with zero arena-length delta must invalidate `facts.matches_module`
        //     and force fresh coroutine/PTA/ClosedDispatch tables.
        let mut m = mk_module();
        let coro_fn = add_func_named(&mut m, "coro_entry");
        m.functions[coro_fn.index()].role = FuncRole::ModuleInit;
        let b0 = entry_of(&m, coro_fn);
        let gen_h = emit(&mut m, b0, Op::AsyncFunctionEnter);
        let empty_shape = m.consts.push_object([]);
        let obj_a = emit(&mut m, b0, Op::AllocObject { shape: empty_shape });
        let obj_b = emit(&mut m, b0, Op::AllocObject { shape: empty_shape });
        let suspend_val = emit(
            &mut m,
            b0,
            Op::SuspendGenerator {
                genobj: gen_h,
                value: obj_a,
            },
        );
        let suspend_iid = match m.value(suspend_val).expect("suspend val").def {
            ValueDef::Inst(i) => i,
            other => panic!("expected Inst, got {other:?}"),
        };
        let resumed = emit(&mut m, b0, Op::ResumeGenerator { genobj: gen_h });
        let resume_iid = match m.value(resumed).expect("resume val").def {
            ValueDef::Inst(i) => i,
            other => panic!("expected Inst, got {other:?}"),
        };
        emit_void(
            &mut m,
            b0,
            Op::Return {
                value: Some(resumed),
            },
        );

        let facts_before = ModuleFacts::build(&m, SpecifierPolicyChain::STANDARD);
        assert!(facts_before.matches_module(&m));
        assert_eq!(
            facts_before.coroutines().awaited_values(resume_iid),
            &[obj_a]
        );
        let shape_before = facts_before.shape();

        // Mutate `SuspendGenerator` payload operand in-place (`obj_a -> obj_b`).
        m.insts[suspend_iid.index()].op = Op::SuspendGenerator {
            genobj: gen_h,
            value: obj_b,
        };
        let shape_after_coro = ModuleShape::of(&m);
        assert_eq!(shape_after_coro.classes, shape_before.classes);
        assert_eq!(shape_after_coro.funcs, shape_before.funcs);
        assert_eq!(shape_after_coro.blocks, shape_before.blocks);
        assert_eq!(shape_after_coro.insts, shape_before.insts);
        assert_eq!(shape_after_coro.values, shape_before.values);
        assert_ne!(shape_after_coro.digest, shape_before.digest);
        assert!(!facts_before.matches_module(&m));

        let links_coro = ModuleLinkTable::build(&m);
        let cg_coro = CallGraph::build_with_links(&m, &links_coro);
        let pta_fresh = analyze(
            &m,
            &cg_coro,
            &PtaConfig {
                facts: None,
                ..PtaConfig::default()
            },
        );
        let pta_with_stale = analyze(
            &m,
            &cg_coro,
            &PtaConfig {
                facts: Some(Arc::clone(&facts_before)),
                ..PtaConfig::default()
            },
        );
        assert_eq!(pta_with_stale, pta_fresh);
        let cd_fresh =
            ClosedDispatchIndex::build_default(&m, &links_coro, &cg_coro, &NoAliasOracle, None);
        let cd_with_stale = ClosedDispatchIndex::try_build_with_facts(
            &m,
            &facts_before,
            None,
            &cg_coro,
            &NoAliasOracle,
            None,
            false,
            ClosedDispatchBudget::default(),
            None,
        )
        .unwrap();
        assert_eq!(cd_with_stale, cd_fresh);

        // 1b. In-place `Op::Call -> Op::Mov` mutation with equal arena lengths.
        let mut m_call = mk_module();
        let caller = add_func_named(&mut m_call, "caller_main");
        m_call.functions[caller.index()].role = FuncRole::ModuleInit;
        let target = add_func_named(&mut m_call, "callee_fn");
        m_call.functions[target.index()].frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;
        let _ = add_param(&mut m_call, target, 0);
        let target_arg = add_param(&mut m_call, target, 1);
        let b_target = entry_of(&m_call, target);
        emit_void(
            &mut m_call,
            b_target,
            Op::Return {
                value: Some(target_arg),
            },
        );

        let b_caller = entry_of(&m_call, caller);
        let mref = m_call.consts.push(Const::method_ref(target));
        let callee_val = emit(&mut m_call, b_caller, Op::LoadConst(mref));
        let shape_c = m_call.consts.push_object([]);
        let arg_obj = emit(&mut m_call, b_caller, Op::AllocObject { shape: shape_c });
        let fallback_obj = emit(&mut m_call, b_caller, Op::AllocObject { shape: shape_c });
        let call_val = emit(
            &mut m_call,
            b_caller,
            Op::Call {
                callee: callee_val,
                this: None,
                args: vec![arg_obj],
                kind: CallKind::Direct,
            },
        );
        let call_iid = match m_call.value(call_val).expect("call val").def {
            ValueDef::Inst(i) => i,
            other => panic!("expected Inst, got {other:?}"),
        };
        emit_void(
            &mut m_call,
            b_caller,
            Op::Return {
                value: Some(call_val),
            },
        );

        let facts_call = ModuleFacts::build(&m_call, SpecifierPolicyChain::STANDARD);
        assert!(facts_call.matches_module(&m_call));

        // Rewrite `Call` in-place to `Mov { src: fallback_obj }` without changing any arena len.
        m_call.insts[call_iid.index()].op = Op::Mov { src: fallback_obj };
        assert!(!facts_call.matches_module(&m_call));

        let links_after_mov = ModuleLinkTable::build(&m_call);
        let cg_after_mov = CallGraph::build_with_links(&m_call, &links_after_mov);
        let pta_mov_fresh = analyze(
            &m_call,
            &cg_after_mov,
            &PtaConfig {
                facts: None,
                ..PtaConfig::default()
            },
        );
        let pta_mov_stale = analyze(
            &m_call,
            &cg_after_mov,
            &PtaConfig {
                facts: Some(Arc::clone(&facts_call)),
                ..PtaConfig::default()
            },
        );
        assert_eq!(pta_mov_stale, pta_mov_fresh);
        let cd_mov_fresh = ClosedDispatchIndex::build_default(
            &m_call,
            &links_after_mov,
            &cg_after_mov,
            &NoAliasOracle,
            None,
        );
        let cd_mov_stale = ClosedDispatchIndex::try_build_with_facts(
            &m_call,
            &facts_call,
            None,
            &cg_after_mov,
            &NoAliasOracle,
            None,
            false,
            ClosedDispatchBudget::default(),
            None,
        )
        .unwrap();
        assert_eq!(cd_mov_stale, cd_mov_fresh);

        // 1c. Prefix in-place mutation + tail append must invalidate `PrepareCtx::extend_tail_appended`.
        let mut m_pref = build_lex_and_coro_fixture();
        let mut ctx_pref = PrepareCtx::default();
        let _ = ctx_pref.ensure_coroutines(&m_pref);
        let prev_pref = ctx_pref.shape().expect("recorded shape");
        // Mutate instruction 0 in-place and append a synthetic harness function.
        m_pref.insts[0].op = Op::PopLexEnv;
        m_pref.insts[0].result = None;
        let (_, hb) = append_synthetic_harness_func(&mut m_pref, "__tampered_prefix__");
        emit_void(&mut m_pref, hb, Op::Return { value: None });
        ctx_pref.extend_tail_appended(&m_pref, prev_pref);
        assert_eq!(ctx_pref.shape(), None);

        // 2. Distinct `Module`s with identical 11 table/arena lengths but different
        //    opcodes, symbols, constants, or nested `Ty::Union` types must never collide.
        let make_sized_module = |fn_name: &str, int_const: u32, bin_op: erek_ir::BinOp, ty: Ty| {
            let mut mx = mk_module();
            let fid = add_func_named(&mut mx, fn_name);
            let b = entry_of(&mx, fid);
            let c = mx.consts.push(Const::Int32(int_const));
            let v0 = emit(&mut mx, b, Op::LoadConst(c));
            let v1 = emit(
                &mut mx,
                b,
                Op::BinaryOp {
                    op: bin_op,
                    lhs: v0,
                    rhs: v0,
                },
            );
            mx.values[v1.index()].ty = ty;
            emit_void(&mut mx, b, Op::Return { value: Some(v1) });
            mx
        };
        let union_a = Ty::Union(Box::new([
            Ty::DynPrim(erek_ir::DynPrim::Number),
            Ty::DynPrim(erek_ir::DynPrim::String),
        ]));
        let union_b = Ty::Union(Box::new([
            Ty::DynPrim(erek_ir::DynPrim::Number),
            Ty::DynPrim(erek_ir::DynPrim::Bool),
        ]));
        let mod_a = make_sized_module("alpha_fn", 10, erek_ir::BinOp::Add, union_a.clone());
        let mod_diff_op = make_sized_module("alpha_fn", 10, erek_ir::BinOp::Sub, union_a.clone());
        let mod_diff_sym = make_sized_module("bravo_fn", 10, erek_ir::BinOp::Add, union_a.clone());
        let mod_diff_const =
            make_sized_module("alpha_fn", 99, erek_ir::BinOp::Add, union_a.clone());
        let mod_diff_ty = make_sized_module("alpha_fn", 10, erek_ir::BinOp::Add, union_b);

        let facts_a = ModuleFacts::build(&mod_a, SpecifierPolicyChain::STANDARD);
        assert!(facts_a.matches_module(&mod_a));
        for other in [&mod_diff_op, &mod_diff_sym, &mod_diff_const, &mod_diff_ty] {
            let s_a = facts_a.shape();
            let s_o = ModuleShape::of(other);
            assert_eq!(s_a.classes, s_o.classes);
            assert_eq!(s_a.funcs, s_o.funcs);
            assert_eq!(s_a.blocks, s_o.blocks);
            assert_eq!(s_a.insts, s_o.insts);
            assert_eq!(s_a.values, s_o.values);
            assert_eq!(s_a.consts, s_o.consts);
            assert_eq!(s_a.syms, s_o.syms);
            assert_ne!(s_a.digest, s_o.digest);
            assert!(!facts_a.matches_module(other));
        }
    }

    #[test]
    fn lazy_module_facts_uses_eviction_and_empty_coroutines() {
        let m = build_lex_and_coro_fixture();
        // Freeze WITHOUT calling `ctx.ensure_uses(&m)`: `ModuleUses` is unbuilt (`0` bytes).
        let facts = PrepareCtx::default().freeze(&m, None);
        let base_bytes = facts.approx_heap_bytes();

        let u1 = facts.uses(&m);
        let uses_bytes = u1.approx_heap_bytes();
        assert!(uses_bytes > 0);
        let with_uses_bytes = facts.approx_heap_bytes();
        assert_eq!(with_uses_bytes, base_bytes + uses_bytes);

        let u2 = facts.uses(&m);
        assert!(Arc::ptr_eq(&u1, &u2));

        facts.evict_uses();
        assert_eq!(facts.approx_heap_bytes(), base_bytes);

        // Re-demanding after eviction rebuilds deterministically.
        let u3 = facts.uses(&m);
        assert!(!Arc::ptr_eq(&u1, &u3));
        assert_eq!(
            facts.approx_heap_bytes(),
            base_bytes + u3.approx_heap_bytes()
        );

        // Calling `facts.uses` with a non-matching module returns uncached fresh `ModuleUses`.
        facts.evict_uses();
        let other = mk_module();
        let _ = facts.uses(&other);
        assert_eq!(facts.approx_heap_bytes(), base_bytes);

        let empty_coro = CoroutineIndex::empty();
        assert!(empty_coro.is_empty());
        assert_eq!(empty_coro.approx_heap_bytes(), 0);

        let single_origins = crate::module_link::ModuleOriginMap::single_module(&m).unwrap();
        assert!(single_origins.approx_heap_bytes() > 0);
    }

    #[test]
    fn const_string_analysis_conservatively_accounts_for_synthetic_harness_calls() {
        let mut m = mk_module();
        let main_fn = add_func_named(&mut m, "func_main_0");
        m.functions[main_fn.index()].role = FuncRole::ModuleInit;
        let helper_fn = add_func_named(&mut m, "helper_fn");
        m.functions[helper_fn.index()].frame_abi = erek_ir::FrameAbi::HERMES_DEFAULT;
        let _this_p = add_param(&mut m, helper_fn, 0);
        let str_param = add_param(&mut m, helper_fn, 1);
        let b_helper = entry_of(&m, helper_fn);
        emit_void(
            &mut m,
            b_helper,
            Op::Return {
                value: Some(str_param),
            },
        );

        let b_main = entry_of(&m, main_fn);
        let sym_a = m.sym.intern("a");
        let arg_a = load_string(&mut m, b_main, "a");
        let clos_def = emit(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: helper_fn,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let clos_val = emit(&mut m, b_main, Op::AllocClosure { func: clos_def });
        let undef_c = m.consts.push(Const::Undefined);
        let undef_v = emit(&mut m, b_main, Op::LoadConst(undef_c));
        let user_call_res = emit(
            &mut m,
            b_main,
            Op::Call {
                callee: clos_val,
                this: Some(undef_v),
                args: vec![arg_a],
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::Return {
                value: Some(user_call_res),
            },
        );

        let mut links = ModuleLinkTable::build(&m);
        let lex_before = StaticLexEnvIndex::build(&m, &links);
        let es_before = ReactiveModelIndex::from_es_accessors_only(&m, &links, &lex_before);
        let empty_decos = std::collections::HashSet::new();
        let cs_before = crate::dataflow::ConstStringAnalysis::build_with_lex_env(
            &m,
            &links,
            &lex_before,
            &es_before.class_super_site,
            &es_before.accessor_lookup,
            &empty_decos,
        );
        assert_eq!(cs_before.const_string_sym(&m, str_param), Some(sym_a));
        assert_eq!(cs_before.const_string_sym(&m, user_call_res), Some(sym_a));

        // 1. Append a `FuncRole::SyntheticHarness` via `EntryPlan::append` invoking
        //    `helper_fn()` with 0 arguments (undefined formal). Whole-module
        //    `ConstStringAnalysis` conservatively accounts for `SyntheticHarness`
        //    callers and must NOT prove `"a"` for `str_param`!
        let mut m_zero_arg = m.clone();
        let plan = EntryPlan {
            config: LifecycleHarnessConfig::default(),
            init_funcs: vec![main_fn, helper_fn],
            shared_preamble: Vec::new(),
            pre_intern_syms: Vec::new(),
            components: Vec::new(),
            has_classes: true,
        };
        let harness = plan.append(&mut m_zero_arg);
        assert!(harness.func.is_some());
        assert!(harness.approx_heap_bytes() > 0);

        links.extend_appended(&m_zero_arg);
        let fresh_links = ModuleLinkTable::build(&m_zero_arg);
        for bi in 0..m_zero_arg.blocks.len() {
            let bid = BlockId::new(bi as u32);
            assert_eq!(links.func_of_block(bid), fresh_links.func_of_block(bid));
        }

        let lex_zero = StaticLexEnvIndex::build(&m_zero_arg, &links);
        let es_zero = ReactiveModelIndex::from_es_accessors_only(&m_zero_arg, &links, &lex_zero);
        let cs_whole_zero = crate::dataflow::ConstStringAnalysis::build(&m_zero_arg, &links);
        assert_eq!(cs_whole_zero.const_string_sym(&m_zero_arg, str_param), None);
        let cs_whole_lex_zero = crate::dataflow::ConstStringAnalysis::build_with_lex_env(
            &m_zero_arg,
            &links,
            &lex_zero,
            &es_zero.class_super_site,
            &es_zero.accessor_lookup,
            &empty_decos,
        );
        assert_eq!(
            cs_whole_lex_zero.const_string_sym(&m_zero_arg, str_param),
            None
        );

        // 2. Also test a `FuncRole::SyntheticHarness` calling `helper_fn(unknown_global)`.
        let mut m_unk = m.clone();
        let (_, hb) = append_synthetic_harness_func(&mut m_unk, "__want_harness__");
        let want_sym = m_unk.sym.intern("__runtime_want__");
        let unk_arg = emit(
            &mut m_unk,
            hb,
            Op::TryGetGlobal {
                name: want_sym,
                default: None,
            },
        );
        let mref_c = m_unk.consts.push(Const::method_ref(helper_fn));
        let mref_v = emit(&mut m_unk, hb, Op::LoadConst(mref_c));
        let _ = emit(
            &mut m_unk,
            hb,
            Op::Call {
                callee: mref_v,
                this: None,
                args: vec![unk_arg],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m_unk, hb, Op::Return { value: None });

        let links_unk = ModuleLinkTable::build(&m_unk);
        let lex_unk = StaticLexEnvIndex::build(&m_unk, &links_unk);
        let es_unk = ReactiveModelIndex::from_es_accessors_only(&m_unk, &links_unk, &lex_unk);
        let cs_build_unk = crate::dataflow::ConstStringAnalysis::build(&m_unk, &links_unk);
        assert_eq!(cs_build_unk.const_string_sym(&m_unk, str_param), None);
        let cs_whole_unk = crate::dataflow::ConstStringAnalysis::build_with_lex_env(
            &m_unk,
            &links_unk,
            &lex_unk,
            &es_unk.class_super_site,
            &es_unk.accessor_lookup,
            &empty_decos,
        );
        assert_eq!(cs_whole_unk.const_string_sym(&m_unk, str_param), None);
    }

    #[test]
    fn inst_loc_and_function_debug_mutations_participate_in_shape_and_cow_probe() {
        #[derive(Debug)]
        struct LegacyLocOnlyPlatform {
            target_loc: Loc,
        }

        impl AnalysisPlatform for LegacyLocOnlyPlatform {
            // Deliberately leaves `needs_prepare_module` at default `false` so
            // `prepare_module_cow` relies on `ModuleShape::matches` against a probe!
            fn prepare_module(&self, module: &mut Module) {
                if let Some(inst) = module.insts.first_mut() {
                    inst.loc = Some(self.target_loc);
                }
            }
        }

        let mut m = build_lex_and_coro_fixture();
        let src_sym = m.sym.intern("src/Index.ets");
        let local_sym = m.sym.intern("secretToken");
        let param_sym = m.sym.intern("want");
        let base_shape = ModuleShape::of(&m);
        let base_facts = ModuleFacts::build(&m, SpecifierPolicyChain::STANDARD);
        assert!(base_shape.matches(&m));
        assert!(base_facts.matches_module(&m));

        // 1. In-place `Inst::loc` mutations change `ModuleShape::digest` without
        //    altering any arena length.
        assert_eq!(m.insts[0].loc, None);
        m.insts[0].loc = Some(Loc {
            line: 42,
            column: Some(7),
        });
        assert!(!base_shape.matches(&m));
        assert!(!base_facts.matches_module(&m));
        let loc_42_7_shape = ModuleShape::of(&m);
        assert!(loc_42_7_shape.matches(&m));

        m.insts[0].loc = Some(Loc {
            line: 42,
            column: None,
        });
        assert!(!loc_42_7_shape.matches(&m));

        m.insts[0].loc = Some(Loc {
            line: 43,
            column: Some(7),
        });
        assert!(!loc_42_7_shape.matches(&m));

        m.insts[0].loc = None;
        assert!(base_shape.matches(&m));
        assert!(base_facts.matches_module(&m));

        // 2. In-place `FunctionData::debug` mutations (including source file, source
        //    text, line/column tables, local names with recursive `Ty::Union`, param
        //    names, and scope names) change `ModuleShape::digest`.
        assert!(m.functions[0].debug.is_none());
        m.functions[0].debug = Some(DebugData {
            source_file: Some(src_sym),
            source_code: Some(Arc::from("function outer_fn(want) {}")),
            line_table: vec![LineEntry {
                inst: InstId::new(0),
                line: 10,
            }],
            column_table: vec![ColumnEntry {
                inst: InstId::new(0),
                column: 4,
            }],
            local_names: vec![LocalName {
                name: local_sym,
                ty: Some(Ty::Union(Box::new([
                    Ty::Static(StaticTy::I32),
                    Ty::DynPrim(DynPrim::String),
                ]))),
                scope: Some(LocalScope {
                    start: InstId::new(0),
                    end: InstId::new(0),
                }),
            }],
            param_names: vec![param_sym],
            scope_names: None,
        });
        assert!(!base_shape.matches(&m));
        assert!(!base_facts.matches_module(&m));
        let dbg_shape = ModuleShape::of(&m);
        assert!(dbg_shape.matches(&m));

        if let Some(dbg) = m.functions[0].debug.as_mut() {
            dbg.line_table[0].line = 11;
        }
        assert!(!dbg_shape.matches(&m));
        let dbg_line_shape = ModuleShape::of(&m);
        if let Some(dbg) = m.functions[0].debug.as_mut() {
            dbg.local_names[0].ty = Some(Ty::Union(Box::new([
                Ty::Static(StaticTy::F64),
                Ty::DynPrim(DynPrim::String),
            ])));
        }
        assert!(!dbg_line_shape.matches(&m));

        m.functions[0].debug = None;
        assert!(base_shape.matches(&m));
        assert!(base_facts.matches_module(&m));

        // 3. A legacy `prepare_module`-only `AnalysisPlatform` mutating ONLY
        //    `inst.loc` on `Cow::Borrowed` returns `PrepareStatus::Mutated`, promotes
        //    `Cow::Borrowed` -> `Cow::Owned`, invalidates `PrepareCtx`, and preserves
        //    the rewritten `Loc`.
        let mut ctx = PrepareCtx::default();
        let _ = ctx.ensure_links_and_lex_env(&m);
        assert!(ctx.cached_links_and_lex_env().is_some());
        let expected_loc = Loc {
            line: 99,
            column: Some(3),
        };
        let platform = LegacyLocOnlyPlatform {
            target_loc: expected_loc,
        };
        let mut borrowed = Cow::Borrowed(&m);
        assert_eq!(
            platform.prepare_module_cow(&mut borrowed, &mut ctx),
            PrepareStatus::Mutated
        );
        assert!(matches!(borrowed, Cow::Owned(_)));
        assert_eq!(borrowed.insts[0].loc, Some(expected_loc));
        assert_eq!(m.insts[0].loc, None);
        assert_eq!(ctx.shape(), None);
        assert!(ctx.cached_links().is_none());
    }

    #[test]
    fn default_prepare_module_cow_promotes_legacy_overrides_on_borrowed_and_policy_guards() {
        #[derive(Debug)]
        struct LegacyOwnedOnlyPlatform;

        impl AnalysisPlatform for LegacyOwnedOnlyPlatform {
            // Deliberately leaves `needs_prepare_module` at default `false`!
            fn prepare_module(&self, module: &mut Module) {
                let fid = add_func_named(module, "__legacy_owned_hook__");
                let entry = entry_of(module, fid);
                emit_void(module, entry, Op::Return { value: None });
            }
        }

        let m = build_lex_and_coro_fixture();
        let orig_ptr: *const Module = &m;
        let base_funcs = m.functions.len();
        let mut ctx = PrepareCtx::default();
        let _ = ctx.ensure_links_and_lex_env(&m);
        let _ = ctx.ensure_coroutines(&m);
        assert!(ctx.cached_links().is_some());
        assert!(ctx.cached_links_and_lex_env().is_some());

        // 1. `NoopTestPlatform` on `Cow::Borrowed` stays `Cow::Borrowed` (`Unchanged`)
        //    and preserves cached indexes.
        let mut noop_borrowed = Cow::Borrowed(&m);
        assert_eq!(
            NoopTestPlatform.prepare_module_cow(&mut noop_borrowed, &mut ctx),
            PrepareStatus::Unchanged
        );
        assert!(matches!(noop_borrowed, Cow::Borrowed(_)));
        assert!(std::ptr::eq(&*noop_borrowed, orig_ptr));
        assert!(ctx.cached_links_and_lex_env().is_some());

        // 2. `LegacyOwnedOnlyPlatform` (`needs_prepare_module == false`) on `Cow::Borrowed`
        //    still runs `prepare_module`, promotes to `Cow::Owned`, and invalidates `ctx`!
        let mut borrowed = Cow::Borrowed(&m);
        assert_eq!(
            LegacyOwnedOnlyPlatform.prepare_module_cow(&mut borrowed, &mut ctx),
            PrepareStatus::Mutated
        );
        assert!(matches!(borrowed, Cow::Owned(_)));
        assert_eq!(borrowed.functions.len(), base_funcs + 1);
        assert_eq!(ctx.shape(), None);
        assert!(ctx.cached_links().is_none());
        assert!(ctx.cached_links_and_lex_env().is_none());

        // 3. `NoopTestPlatform` on `Cow::Owned` returns `Unchanged` and keeps `ctx` intact,
        //    while `LegacyOwnedOnlyPlatform` on `Cow::Owned` mutates and invalidates `ctx`.
        let mut owned: Cow<'_, Module> = Cow::Owned(m.clone());
        let _ = ctx.ensure_links_and_lex_env(&owned);
        assert_eq!(
            NoopTestPlatform.prepare_module_cow(&mut owned, &mut ctx),
            PrepareStatus::Unchanged
        );
        assert!(ctx.cached_links().is_some());
        assert_eq!(
            LegacyOwnedOnlyPlatform.prepare_module_cow(&mut owned, &mut ctx),
            PrepareStatus::Mutated
        );
        assert_eq!(owned.functions.len(), base_funcs + 1);
        assert_eq!(ctx.shape(), None);

        // Custom `SpecifierPolicy` / `SpecifierPolicyChain` equality + `PrepareCtx::with_links`
        // synchronization + `pta::analyze` `STANDARD` policy guard.
        fn custom_is_sdk(raw: &str) -> bool {
            raw.starts_with("@custom/")
        }
        let custom_policy = crate::module_link::SpecifierPolicy {
            is_external_sdk: custom_is_sdk,
            ..crate::module_link::SpecifierPolicy::STANDARD
        };
        assert_eq!(
            crate::module_link::SpecifierPolicy::STANDARD,
            crate::module_link::SpecifierPolicy::default()
        );
        assert_ne!(custom_policy, crate::module_link::SpecifierPolicy::STANDARD);
        let custom_chain = SpecifierPolicyChain::single(custom_policy);
        assert_ne!(custom_chain, SpecifierPolicyChain::STANDARD);
        assert_eq!(
            SpecifierPolicyChain::from_policies([]),
            SpecifierPolicyChain::STANDARD
        );

        // Build a 2-record module where `@custom/inner` is an internal record under
        // `STANDARD`, but treated as an external SDK under `custom_policy`.
        let mut m_pol = mk_module();
        let inner_desc = m_pol.sym.intern("@custom/inner");
        let cons_desc = m_pol.sym.intern("Lapp/consumer;");
        let exp_sym = m_pol.sym.intern("payload");

        let inner_cid = ClassId::new(m_pol.classes.len() as u32);
        let mut inner_cls = ClassData::new(inner_desc, inner_desc);
        inner_cls.role = ClassRole::ModuleRecord;
        m_pol.classes.push(inner_cls);
        let inner_rec = m_pol.add_module_record(ModuleRecord {
            name: inner_desc,
            owner_class: Some(inner_cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: exp_sym,
                    export_name: exp_sym,
                }],
                module_requests: Vec::new(),
            }),
        });
        m_pol.classes[inner_cid.index()].module_record = Some(inner_rec);

        let cons_cid = ClassId::new(m_pol.classes.len() as u32);
        let mut cons_cls = ClassData::new(cons_desc, cons_desc);
        cons_cls.role = ClassRole::ModuleRecord;
        m_pol.classes.push(cons_cls);
        let cons_rec = m_pol.add_module_record(ModuleRecord {
            name: cons_desc,
            owner_class: Some(cons_cid),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    local_name: exp_sym,
                    import_name: exp_sym,
                    module_request: inner_desc,
                }],
                exports: Vec::new(),
                module_requests: vec![ModuleRequest {
                    specifier: inner_desc,
                    lazy: false,
                }],
            }),
        });
        m_pol.classes[cons_cid.index()].module_record = Some(cons_rec);

        let inner_init = FuncId::new(m_pol.functions.len() as u32);
        {
            let fn_s = m_pol.sym.intern("inner_init");
            let mut fd = FunctionData::new(inner_cid, fn_s, FunctionKind::Function);
            fd.role = FuncRole::ModuleInit;
            let b = BlockId::new(m_pol.blocks.len() as u32);
            m_pol.blocks.push(Block::default());
            fd.blocks.push(b);
            m_pol.functions.push(fd);
            m_pol.classes[inner_cid.index()].methods.push(inner_init);
            let shp = m_pol.consts.push_object([]);
            let exported_obj = emit(&mut m_pol, b, Op::AllocObject { shape: shp });
            emit_void(
                &mut m_pol,
                b,
                Op::StoreModuleVar {
                    index: 0,
                    value: exported_obj,
                },
            );
            emit_void(&mut m_pol, b, Op::Return { value: None });
        }
        m_pol.module_records[inner_rec.index()].entry_func = Some(inner_init);

        let cons_init = FuncId::new(m_pol.functions.len() as u32);
        let loaded_import;
        {
            let fn_s = m_pol.sym.intern("cons_init");
            let mut fd = FunctionData::new(cons_cid, fn_s, FunctionKind::Function);
            fd.role = FuncRole::ModuleInit;
            let b = BlockId::new(m_pol.blocks.len() as u32);
            m_pol.blocks.push(Block::default());
            fd.blocks.push(b);
            m_pol.functions.push(fd);
            m_pol.classes[cons_cid.index()].methods.push(cons_init);
            loaded_import = emit(
                &mut m_pol,
                b,
                Op::LoadModuleVar {
                    index: 0,
                    kind: erek_ir::op::ModuleVarKind::External,
                },
            );
            emit_void(
                &mut m_pol,
                b,
                Op::Return {
                    value: Some(loaded_import),
                },
            );
        }
        m_pol.module_records[cons_rec.index()].entry_func = Some(cons_init);

        let custom_links =
            ModuleLinkTable::build_with_policy_chain(&m_pol, None, custom_chain.clone());
        let mut ctx_sync = PrepareCtx::with_links(&m_pol, custom_links);
        assert_eq!(ctx_sync.policy_chain(), custom_chain);
        ctx_sync.invalidate_after_in_place_mutation();
        assert_eq!(ctx_sync.ensure_links(&m_pol).policy_chain(), &custom_chain);

        let custom_facts = ctx_sync.freeze(&m_pol, None);
        assert_eq!(custom_facts.policy_chain(), custom_chain);
        let std_cg = CallGraph::build(&m_pol);
        // `pta::analyze` documents `STANDARD` linkage and must NOT silently use
        // `custom_facts.links()` when `custom_facts.policy_chain() != STANDARD`!
        let pta_std_none = analyze(
            &m_pol,
            &std_cg,
            &PtaConfig {
                facts: None,
                ..PtaConfig::default()
            },
        );
        let pta_std_with_custom_facts = analyze(
            &m_pol,
            &std_cg,
            &PtaConfig {
                facts: Some(Arc::clone(&custom_facts)),
                ..PtaConfig::default()
            },
        );
        assert_eq!(pta_std_with_custom_facts, pta_std_none);
        let _ = loaded_import;
    }

    #[test]
    fn lossy_mutf8_symbols_with_distinct_resolved_strings_produce_distinct_shapes() {
        let mut m_raw = mk_module();
        let mut m_lossy = mk_module();
        let s_raw = m_raw.sym.intern_raw_mutf8(&[0xED, 0xA0, 0xB4]);
        let s_lossy = m_lossy
            .sym
            .intern_lossy_raw("\u{FFFD}", &[0xED, 0xA0, 0xB4]);
        assert_eq!(m_raw.sym.raw_mutf8(s_raw), m_lossy.sym.raw_mutf8(s_lossy));
        assert_ne!(m_raw.sym.resolve(s_raw), m_lossy.sym.resolve(s_lossy));

        let shape_raw = ModuleShape::of(&m_raw);
        let shape_lossy = ModuleShape::of(&m_lossy);
        assert_eq!(shape_raw.syms, shape_lossy.syms);
        assert_ne!(shape_raw.digest, shape_lossy.digest);
        let facts_raw = ModuleFacts::build(&m_raw, SpecifierPolicyChain::STANDARD);
        assert!(facts_raw.matches_module(&m_raw));
        assert!(!facts_raw.matches_module(&m_lossy));
    }

    #[test]
    fn explicit_ordinary_harness_provenance_on_links_gates_pta_and_closed_dispatch() {
        // Construct a 2-class module:
        // - Class 0 (`L_GLOBAL;`, `ClassRole::Global`) with `func_main_0` and top-level
        //   standalone `m.exports` (`export { x as x }`),
        // - Class 1 (`LAuxHost;`) whose sole method is an ordinary `FuncRole::Normal`
        //   function `ordinary_fid`.
        // Passing `harness = Some(ordinary_fid)` makes `is_standalone_single_module` `true`
        // (attaching top-level `m.exports` to Class 0), whereas `harness = None` makes it `false`!
        let mut m = mk_module();
        m.classes[0].role = ClassRole::Global;
        let x_sym = m.sym.intern("x");
        m.exports.push(ExportDecl::Local {
            local_name: x_sym,
            export_name: x_sym,
        });

        let main_fid = add_func_named(&mut m, "func_main_0");
        m.functions[main_fid.index()].role = FuncRole::ModuleInit;
        let b_main = entry_of(&m, main_fid);
        let shp = m.consts.push_object([]);
        let exported_obj = emit(&mut m, b_main, Op::AllocObject { shape: shp });
        emit_void(
            &mut m,
            b_main,
            Op::StoreModuleVar {
                index: 0,
                value: exported_obj,
            },
        );
        let read_local = emit(
            &mut m,
            b_main,
            Op::LoadModuleVar {
                index: 0,
                kind: erek_ir::op::ModuleVarKind::Local,
            },
        );
        emit_void(
            &mut m,
            b_main,
            Op::Return {
                value: Some(read_local),
            },
        );

        let aux_desc = m.sym.intern("LAuxHost;");
        let aux_cid = ClassId::new(m.classes.len() as u32);
        m.classes.push(ClassData::new(aux_desc, aux_desc));
        let ordinary_sym = m.sym.intern("ordinary_driver");
        let ordinary_fid = FuncId::new(m.functions.len() as u32);
        let b_ord = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        let mut ord_fd = FunctionData::new(aux_cid, ordinary_sym, FunctionKind::Function);
        ord_fd.role = FuncRole::Normal;
        ord_fd.blocks.push(b_ord);
        m.functions.push(ord_fd);
        m.classes[aux_cid.index()].methods.push(ordinary_fid);
        emit_void(&mut m, b_ord, Op::Return { value: None });

        let seeded_links = ModuleLinkTable::build_with_harness(&m, Some(ordinary_fid));
        assert_eq!(seeded_links.explicit_harness(), Some(ordinary_fid));
        assert!(
            seeded_links
                .namespace_exports(ClassId::new(0))
                .is_some_and(|exp| exp.contains_key(&x_sym))
        );
        let unseeded_links = ModuleLinkTable::build_with_harness(&m, None);
        assert_eq!(unseeded_links.explicit_harness(), None);
        assert!(unseeded_links.namespace_exports(ClassId::new(0)).is_none());

        let seeded_facts = PrepareCtx::with_links(&m, seeded_links).freeze(&m, None);
        assert!(
            seeded_facts
                .links()
                .matches_requested_harness(&m, Some(ordinary_fid))
        );
        assert!(!seeded_facts.links().matches_requested_harness(&m, None));

        let cg_none = CallGraph::build_with_links(&m, &unseeded_links);
        // 1. Running with `harness = None` rejects `seeded_facts.links()` and matches fresh `None`!
        let pta_expected_none = analyze(
            &m,
            &cg_none,
            &PtaConfig {
                harness_func: None,
                facts: None,
                ..PtaConfig::default()
            },
        );
        let pta_with_seeded_on_none = analyze(
            &m,
            &cg_none,
            &PtaConfig {
                harness_func: None,
                facts: Some(Arc::clone(&seeded_facts)),
                ..PtaConfig::default()
            },
        );
        assert_eq!(pta_with_seeded_on_none, pta_expected_none);

        let cd_expected_none =
            ClosedDispatchIndex::build_default(&m, &unseeded_links, &cg_none, &NoAliasOracle, None);
        let cd_with_seeded_on_none = ClosedDispatchIndex::try_build_with_facts(
            &m,
            &seeded_facts,
            None,
            &cg_none,
            &NoAliasOracle,
            None,
            false,
            ClosedDispatchBudget::default(),
            None,
        )
        .unwrap();
        assert_eq!(cd_with_seeded_on_none, cd_expected_none);
        assert!(!seeded_facts.has_cached_uses());

        // 2. Running with `harness = Some(ordinary_fid)` accepts `seeded_facts`!
        let cg_ord = CallGraph::build_with_links(&m, seeded_facts.links());
        let pta_expected_ord = analyze(
            &m,
            &cg_ord,
            &PtaConfig {
                harness_func: Some(ordinary_fid),
                facts: None,
                ..PtaConfig::default()
            },
        );
        let pta_with_seeded_on_ord = analyze(
            &m,
            &cg_ord,
            &PtaConfig {
                harness_func: Some(ordinary_fid),
                facts: Some(Arc::clone(&seeded_facts)),
                ..PtaConfig::default()
            },
        );
        assert_eq!(pta_with_seeded_on_ord, pta_expected_ord);
        assert!(seeded_facts.has_cached_uses());

        seeded_facts.evict_uses();
        assert!(!seeded_facts.has_cached_uses());
        let cd_expected_ord = ClosedDispatchIndex::build_default(
            &m,
            seeded_facts.links(),
            &cg_ord,
            &NoAliasOracle,
            Some(ordinary_fid),
        );
        let cd_with_seeded_on_ord = ClosedDispatchIndex::try_build_with_facts(
            &m,
            &seeded_facts,
            None,
            &cg_ord,
            &NoAliasOracle,
            Some(ordinary_fid),
            false,
            ClosedDispatchBudget::default(),
            None,
        )
        .unwrap();
        assert_eq!(cd_with_seeded_on_ord, cd_expected_ord);
        assert!(seeded_facts.has_cached_uses());
    }

    #[test]
    fn cancellation_evicts_transiently_populated_module_uses_on_closed_dispatch_and_pta() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct MidflightCancellingOracle<'a> {
            token: &'a CancelToken,
            facts: &'a ModuleFacts,
            saw_uses_populated: AtomicBool,
        }

        impl crate::callgraph::ClosedDispatchOracle for MidflightCancellingOracle<'_> {
            fn precise_sites_at(
                &self,
                _value: ValueId,
                _at: InstId,
            ) -> Option<crate::heap::AllocSiteSet> {
                if self.facts.has_cached_uses() {
                    self.saw_uses_populated.store(true, Ordering::SeqCst);
                }
                self.token.cancel();
                None
            }
        }

        let mut m = build_lex_and_coro_fixture();
        let driver = add_func_named(&mut m, "cancel_probe_driver");
        m.functions[driver.index()].role = FuncRole::ModuleInit;
        let b = entry_of(&m, driver);
        let shp = m.consts.push_object([]);
        let recv = emit(&mut m, b, Op::AllocObject { shape: shp });
        let prop = m.sym.intern("invoke");
        let callee = emit(
            &mut m,
            b,
            Op::LoadProp {
                object: recv,
                name: prop,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee,
                this: Some(recv),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });

        let facts = PrepareCtx::default().freeze(&m, None);
        assert!(!facts.has_cached_uses());
        let cg = CallGraph::build_with_links(&m, facts.links());

        // 1. Mid-flight cancellation inside `ClosedDispatchIndex::try_build_with_facts`
        //    after `uses` was populated must evict `uses` on drop!
        let token = CancelToken::new();
        let oracle = MidflightCancellingOracle {
            token: &token,
            facts: &facts,
            saw_uses_populated: AtomicBool::new(false),
        };
        let err = ClosedDispatchIndex::try_build_with_facts(
            &m,
            &facts,
            None,
            &cg,
            &oracle,
            None,
            false,
            ClosedDispatchBudget::default(),
            Some(&token),
        )
        .unwrap_err();
        assert_eq!(err, ExecutionError::Cancelled);
        assert!(oracle.saw_uses_populated.load(Ordering::SeqCst));
        assert!(!facts.has_cached_uses());

        // 2. Early-cancelled `pta::try_analyze` leaves `facts.has_cached_uses() == false`.
        let pta_token = CancelToken::new();
        pta_token.cancel();
        let pta_err = crate::dataflow::pta::try_analyze(
            &m,
            &cg,
            &PtaConfig {
                facts: Some(Arc::clone(&facts)),
                cancel: Some(pta_token),
                ..PtaConfig::default()
            },
        )
        .unwrap_err();
        assert_eq!(pta_err, ExecutionError::Cancelled);
        assert!(!facts.has_cached_uses());

        // 3. Late cancellation in `Pta::try_into_solved` AFTER `ClosedDispatchIndex`
        //    already populated `ModuleUses` into `facts` must still evict `uses`!
        crate::dataflow::pta::arm_test_pta_cancel_after_closed_dispatch();
        let late_cd_token = CancelToken::new();
        let late_cd_err = crate::dataflow::pta::try_analyze(
            &m,
            &cg,
            &PtaConfig {
                facts: Some(Arc::clone(&facts)),
                cancel: Some(late_cd_token),
                ..PtaConfig::default()
            },
        )
        .unwrap_err();
        assert_eq!(late_cd_err, ExecutionError::Cancelled);
        assert!(!facts.has_cached_uses());

        // 4. Late cancellation at the final `PtaSession::try_finish` check right before
        //    `Ok(PtaOutcome { ... })` must also evict transiently populated `ModuleUses`!
        crate::dataflow::pta::arm_test_pta_cancel_before_try_finish_return();
        let late_finish_token = CancelToken::new();
        let late_finish_err = crate::dataflow::pta::try_analyze(
            &m,
            &cg,
            &PtaConfig {
                facts: Some(Arc::clone(&facts)),
                cancel: Some(late_finish_token),
                ..PtaConfig::default()
            },
        )
        .unwrap_err();
        assert_eq!(late_finish_err, ExecutionError::Cancelled);
        assert!(!facts.has_cached_uses());

        // 5. Completing `pta::try_analyze` without cancellation commits `ScopedModuleUses`.
        let ok_token = CancelToken::new();
        let _ = crate::dataflow::pta::try_analyze(
            &m,
            &cg,
            &PtaConfig {
                facts: Some(Arc::clone(&facts)),
                cancel: Some(ok_token),
                ..PtaConfig::default()
            },
        )
        .unwrap();
        assert!(facts.has_cached_uses());
    }

    #[test]
    fn shared_debug_source_code_memoizes_linearly_and_stays_pointer_independent() {
        const FUNC_COUNT: usize = 4_096;
        const SOURCE_BYTES: usize = 256 * 1024;

        let mut raw_text = String::with_capacity(SOURCE_BYTES);
        while raw_text.len() < SOURCE_BYTES {
            raw_text.push_str("export function handler(x: number): number { return x + 1; }\n");
        }
        raw_text.truncate(SOURCE_BYTES);

        let shared_src_a: Arc<str> = Arc::from(raw_text.as_str());
        let striped_srcs_b: [Arc<str>; 8] = std::array::from_fn(|_| Arc::from(raw_text.as_str()));
        for s in &striped_srcs_b {
            assert!(!Arc::ptr_eq(&shared_src_a, s));
        }

        let build_with_sources = |pick_src: &dyn Fn(usize) -> Arc<str>| -> Module {
            let mut m = mk_module();
            let file_sym = m.sym.intern("bundle/shared_unit.ts");
            let fn_sym = m.sym.intern("unit_fn");
            m.functions.reserve(FUNC_COUNT);
            m.blocks.reserve(FUNC_COUNT);
            m.insts.reserve(FUNC_COUNT);
            for i in 0..FUNC_COUNT {
                let fid = FuncId::new(m.functions.len() as u32);
                let bid = BlockId::new(m.blocks.len() as u32);
                let iid = InstId::new(m.insts.len() as u32);
                m.insts.push(Inst {
                    op: Op::Return { value: None },
                    result: None,
                    block: bid,
                    loc: None,
                });
                m.blocks.push(Block {
                    insts: vec![iid],
                    preds: Vec::new(),
                });
                let mut fd = FunctionData::new(ClassId::new(0), fn_sym, FunctionKind::Function);
                fd.blocks.push(bid);
                fd.debug = Some(DebugData {
                    source_file: Some(file_sym),
                    source_code: Some(pick_src(i)),
                    line_table: Vec::new(),
                    column_table: Vec::new(),
                    local_names: Vec::new(),
                    param_names: Vec::new(),
                    scope_names: None,
                });
                m.functions.push(fd);
                m.classes[0].methods.push(fid);
            }
            m
        };

        // 1. `4,096` functions sharing one `256 KiB` `Arc<str>` hash the source text once
        //    and produce the exact same `ModuleShape` as distinct `Arc<str>` allocations (`N20`).
        let mut m_shared = build_with_sources(&|_| Arc::clone(&shared_src_a));
        let m_striped = build_with_sources(&|i| Arc::clone(&striped_srcs_b[i & 7]));
        let shape_shared = ModuleShape::of(&m_shared);
        let shape_striped = ModuleShape::of(&m_striped);
        assert_eq!(shape_shared, shape_striped);
        assert!(shape_shared.matches(&m_striped));

        // Also verify `PrepareCtx::extend_tail_appended` shares `source_memo` across prefix
        // and appended tail while matching `ModuleShape::of`.
        let mut ctx = PrepareCtx::default();
        let _ = ctx.ensure_coroutines(&m_shared);
        let prev_shape = ctx.shape().unwrap();
        let (tail_fid, tail_b) = append_synthetic_harness_func(&mut m_shared, "__tail_dbg__");
        emit_void(&mut m_shared, tail_b, Op::Return { value: None });
        m_shared.functions[tail_fid.index()].debug = Some(DebugData {
            source_file: None,
            source_code: Some(Arc::from(raw_text.as_str())),
            line_table: Vec::new(),
            column_table: Vec::new(),
            local_names: Vec::new(),
            param_names: Vec::new(),
            scope_names: None,
        });
        ctx.extend_tail_appended(&m_shared, prev_shape);
        assert_eq!(ctx.shape(), Some(ModuleShape::of(&m_shared)));

        // 2. Per-function unique `Arc<str>` allocations across every function also match
        //    single-`Arc<str>` sharing bit-for-bit (`N20`).
        let small_src = "function f(a) { return a; }\n".repeat(128);
        let one_small_arc: Arc<str> = Arc::from(small_src.as_str());
        let mut m_one_arc = mk_module();
        let mut m_all_indep = mk_module();
        for _ in 0..64 {
            let f1 = add_func_named(&mut m_one_arc, "f");
            let b1 = entry_of(&m_one_arc, f1);
            emit_void(&mut m_one_arc, b1, Op::Return { value: None });
            m_one_arc.functions[f1.index()].debug = Some(DebugData {
                source_file: None,
                source_code: Some(Arc::clone(&one_small_arc)),
                line_table: Vec::new(),
                column_table: Vec::new(),
                local_names: Vec::new(),
                param_names: Vec::new(),
                scope_names: None,
            });

            let f2 = add_func_named(&mut m_all_indep, "f");
            let b2 = entry_of(&m_all_indep, f2);
            emit_void(&mut m_all_indep, b2, Op::Return { value: None });
            let fresh_arc: Arc<str> = Arc::from(small_src.as_str());
            assert!(!Arc::ptr_eq(&one_small_arc, &fresh_arc));
            m_all_indep.functions[f2.index()].debug = Some(DebugData {
                source_file: None,
                source_code: Some(fresh_arc),
                line_table: Vec::new(),
                column_table: Vec::new(),
                local_names: Vec::new(),
                param_names: Vec::new(),
                scope_names: None,
            });
        }
        assert_eq!(ModuleShape::of(&m_one_arc), ModuleShape::of(&m_all_indep));

        // 3. Mutating 1 byte of `source_code` changes `ModuleShape::digest`.
        let mut mutated_bytes = raw_text.into_bytes();
        mutated_bytes[SOURCE_BYTES / 2] = if mutated_bytes[SOURCE_BYTES / 2] == b'x' {
            b'y'
        } else {
            b'x'
        };
        let mutated_arc: Arc<str> = Arc::from(String::from_utf8(mutated_bytes).unwrap());
        let mut m_mutated = m_striped;
        m_mutated.functions[FUNC_COUNT / 2]
            .debug
            .as_mut()
            .unwrap()
            .source_code = Some(mutated_arc);
        assert_ne!(ModuleShape::of(&m_mutated).digest, shape_striped.digest);
        assert!(!shape_striped.matches(&m_mutated));
    }

    #[test]
    fn extend_tail_appended_rebuilds_links_and_evicts_exts_for_non_synthetic_tail_functions() {
        let mut m = mk_module();
        let init_0 = add_func_named(&mut m, "func_main_0");
        m.functions[init_0.index()].role = FuncRole::ModuleInit;
        let b0 = entry_of(&m, init_0);
        emit_void(&mut m, b0, Op::Return { value: None });

        let mut ctx = PrepareCtx::default();
        let (_, lex_ref) = ctx.ensure_links_and_lex_env(&m);
        let lex_before = Arc::clone(lex_ref);
        let coro_before = Arc::clone(ctx.ensure_coroutines(&m));
        ctx.set_platform_ext_sized(Arc::new(ReusablePlatformScan { tag: 19 }), 128, true);
        let prev_shape = ModuleShape::of(&m);

        // 1. Appending a `FuncRole::SyntheticHarness` retains `links` (extended in `O(Δ)`)
        //    and retains `reusable_across_tail_harness` extensions while matching a fresh
        //    `ModuleLinkTable::build`.
        let mut m_synth = m.clone();
        let mut ctx_synth = ctx.clone();
        let (synth_fid, synth_b) =
            append_synthetic_harness_func(&mut m_synth, "__erek_lifecycle_harness__");
        emit_void(&mut m_synth, synth_b, Op::Return { value: None });
        ctx_synth.extend_tail_appended(&m_synth, prev_shape);
        assert!(ctx_synth.cached_links().is_some());
        assert_eq!(
            ctx_synth
                .platform_ext::<ReusablePlatformScan>()
                .map(|a| a.as_ref()),
            Some(&ReusablePlatformScan { tag: 19 })
        );
        let facts_synth = ctx_synth.freeze(&m_synth, None);
        assert!(Arc::ptr_eq(facts_synth.static_lex_env(), &lex_before));
        assert!(Arc::ptr_eq(facts_synth.coroutines(), &coro_before));
        let fresh_synth_links = ModuleLinkTable::build(&m_synth);
        assert_eq!(
            facts_synth.links().init_order(),
            fresh_synth_links.init_order()
        );
        assert_eq!(
            facts_synth.links().func_class(synth_fid),
            fresh_synth_links.func_class(synth_fid)
        );
        assert_eq!(
            facts_synth.links().func_of_block(synth_b),
            fresh_synth_links.func_of_block(synth_b)
        );

        // 2. Appending a non-`SyntheticHarness` function (e.g. a second `FuncRole::ModuleInit`)
        //    invalidates cached `links` and `platform_exts` so `freeze` rebuilds full
        //    `init_order`, while still reusing `StaticLexEnvIndex` and `CoroutineIndex`!
        let init_1 = add_func_named(&mut m, "secondary_module_init");
        m.functions[init_1.index()].role = FuncRole::ModuleInit;
        let b1 = entry_of(&m, init_1);
        emit_void(&mut m, b1, Op::Return { value: None });

        ctx.extend_tail_appended(&m, prev_shape);
        assert_eq!(ctx.shape(), Some(ModuleShape::of(&m)));
        assert!(ctx.cached_links().is_none());
        assert!(ctx.platform_ext::<ReusablePlatformScan>().is_none());

        let facts = ctx.freeze(&m, None);
        let fresh_links = ModuleLinkTable::build(&m);
        assert_eq!(facts.links().init_order(), fresh_links.init_order());
        assert!(facts.links().init_order().contains(&init_0));
        assert!(facts.links().init_order().contains(&init_1));
        assert_eq!(
            **facts.static_lex_env(),
            StaticLexEnvIndex::build(&m, &fresh_links)
        );
        assert_eq!(**facts.coroutines(), CoroutineIndex::build(&m));
    }

    #[test]
    fn scoped_module_uses_atomic_ownership_and_pointer_exact_eviction() {
        let m = build_lex_and_coro_fixture();
        let facts = PrepareCtx::default().freeze(&m, None);
        assert!(!facts.has_cached_uses());

        // 1. Pre-existing cached `ModuleUses` is NOT owned by subsequent scoped borrows:
        //    dropping an uncommitted `ScopedModuleUses` preserves the pre-existing table.
        let pre_existing = facts.uses(&m);
        assert!(facts.has_cached_uses());
        {
            let non_owner_arc = facts.scoped_uses_for_validated_arc(&m);
            let non_owner_ref = facts.scoped_uses_for_validated_module(&m);
            assert!(non_owner_arc.as_uses().is_some());
            assert!(non_owner_ref.as_uses().is_some());
        }
        assert!(facts.has_cached_uses());
        assert!(Arc::ptr_eq(&facts.uses(&m), &pre_existing));

        // 2. If `evict_uses()` clears the cache right before `scoped_uses_for_validated_*`
        //    acquires it, the guard atomically records ownership at insertion and evicts
        //    cleanly on uncommitted drop (no TOCTOU leak).
        facts.evict_uses();
        assert!(!facts.has_cached_uses());
        {
            let owner_arc = facts.scoped_uses_for_validated_arc(&m);
            assert!(facts.has_cached_uses());
            drop(owner_arc);
        }
        assert!(!facts.has_cached_uses());
        {
            let owner_ref = facts.scoped_uses_for_validated_module(&m);
            assert!(facts.has_cached_uses());
            drop(owner_ref);
        }
        assert!(!facts.has_cached_uses());

        // 3. ABA-proof `Weak<ModuleUses>` eviction: release the local strong `Arc` handle
        //    first, evict `facts` (dropping the original `ModuleUses` payload while only
        //    `Weak` keeps its `ArcInner` address reserved), install a second table, and
        //    drop the uncommitted first guard — the replacement stays cached!
        let mut first_owner = facts.scoped_uses_for_validated_arc(&m);
        assert!(facts.has_cached_uses());
        first_owner.release_local_handle();
        assert!(first_owner.as_uses().is_none());
        facts.evict_uses();
        assert!(!facts.has_cached_uses());
        let replacement = facts.uses_for_validated_module(&m);
        assert!(facts.has_cached_uses());
        drop(first_owner);
        assert!(facts.has_cached_uses());
        assert!(Arc::ptr_eq(&facts.uses(&m), &replacement));
    }

    #[test]
    fn extend_tail_appended_rebuilds_links_when_synthetic_harness_references_unindexed_static_class()
     {
        let mut m = mk_module();
        let main_fn = add_func_named(&mut m, "func_main_0");
        m.functions[main_fn.index()].role = FuncRole::ModuleInit;
        let b0 = entry_of(&m, main_fn);
        emit_void(&mut m, b0, Op::Return { value: None });

        let cls_name = m.sym.intern("EmptyTarget");
        let cls_desc = m.sym.intern("Lcom/example/EmptyTarget;");
        let empty_cid = ClassId::new(m.classes.len() as u32);
        m.classes.push(ClassData::new(cls_desc, cls_name));

        let mut ctx = PrepareCtx::default();
        let _ = ctx.ensure_links_and_lex_env(&m);
        assert_eq!(
            ctx.cached_links()
                .unwrap()
                .static_class_by_descriptor("Lcom/example/EmptyTarget;"),
            None
        );
        let prev_shape = ModuleShape::of(&m);

        // 1. Appending a `FuncRole::SyntheticHarness` with `Op::NewObject { class: empty_cid }`
        //    makes `empty_cid` newly eligible for `static_class_by_descriptor`; `try_extend_appended`
        //    declines in-place mutation so `extend_tail_appended` clears `links` and `freeze`
        //    rebuilds `static_class_by_descriptor` cleanly.
        let mut m_new_obj = m.clone();
        let mut ctx_new_obj = ctx.clone();
        let (_, hb) = append_synthetic_harness_func(&mut m_new_obj, "__static_obj_harness__");
        let obj_v = emit(&mut m_new_obj, hb, Op::NewObject { class: empty_cid });
        emit_void(&mut m_new_obj, hb, Op::Return { value: Some(obj_v) });

        let mut probe_links = ctx.cached_links().unwrap().clone();
        let appended_fid = FuncId::new((m_new_obj.functions.len() - 1) as u32);
        assert!(!probe_links.try_extend_appended(
            &m_new_obj,
            prev_shape.values as usize,
            &[ClassId::new(0)]
        ));
        assert_eq!(
            probe_links.block_func_slice(),
            ctx.cached_links().unwrap().block_func_slice()
        );
        assert_eq!(probe_links.func_class(appended_fid), None);

        ctx_new_obj.extend_tail_appended(&m_new_obj, prev_shape);
        assert_eq!(ctx_new_obj.shape(), Some(ModuleShape::of(&m_new_obj)));
        assert!(ctx_new_obj.cached_links().is_none());
        let facts_new_obj = ctx_new_obj.freeze(&m_new_obj, None);
        assert_eq!(
            facts_new_obj
                .links()
                .static_class_by_descriptor("Lcom/example/EmptyTarget;"),
            Some(empty_cid)
        );
        assert_eq!(
            facts_new_obj
                .links()
                .static_class_by_descriptor("com.example.EmptyTarget"),
            Some(empty_cid)
        );

        // 2. Same when an appended `FuncRole::SyntheticHarness` references `empty_cid` only
        //    through an iterative `Signature` `Ty::Union([..., Ty::Static(Reference(empty_cid))])`.
        let mut m_sig = m.clone();
        let mut ctx_sig = ctx.clone();
        let (sig_fid, sig_b) = append_synthetic_harness_func(&mut m_sig, "__static_sig_harness__");
        emit_void(&mut m_sig, sig_b, Op::Return { value: None });
        m_sig.functions[sig_fid.index()].sig = Some(Signature {
            return_ty: Some(Ty::Union(Box::new([
                Ty::Static(StaticTy::I32),
                Ty::Static(StaticTy::Reference(empty_cid)),
            ]))),
            param_tys: Vec::new(),
        });

        ctx_sig.extend_tail_appended(&m_sig, prev_shape);
        assert!(ctx_sig.cached_links().is_none());
        let facts_sig = ctx_sig.freeze(&m_sig, None);
        assert_eq!(
            facts_sig
                .links()
                .static_class_by_descriptor("Lcom/example/EmptyTarget;"),
            Some(empty_cid)
        );

        // 3. Appending typed `ValueDef::Const` (`FuncBuilder::frame_const`) and
        //    `ValueDef::ExceptionParam` SSA values in `module.values[prev_values..]`
        //    (with zero instructions or signature types referencing `empty_cid` or
        //    `empty_cid2`) also invalidates cached `links` and matches a fresh
        //    `ModuleLinkTable::build`.
        let mut m_vals = m.clone();
        let cls2_name = m_vals.sym.intern("SecondEmptyTarget");
        let cls2_desc = m_vals.sym.intern("Lcom/example/SecondEmptyTarget;");
        let empty_cid2 = ClassId::new(m_vals.classes.len() as u32);
        m_vals.classes.push(ClassData::new(cls2_desc, cls2_name));
        let mut ctx_vals = PrepareCtx::default();
        let _ = ctx_vals.ensure_links(&m_vals);
        assert_eq!(
            ctx_vals
                .cached_links()
                .unwrap()
                .static_class_by_descriptor("Lcom/example/EmptyTarget;"),
            None
        );
        assert_eq!(
            ctx_vals
                .cached_links()
                .unwrap()
                .static_class_by_descriptor("Lcom/example/SecondEmptyTarget;"),
            None
        );
        let prev_vals_shape = ModuleShape::of(&m_vals);
        let (vals_fid, vals_b) =
            append_synthetic_harness_func(&mut m_vals, "__typed_const_exc_harness__");
        let null_cid = m_vals.consts.push(Const::Null);
        let frame_const_vid = ValueId::new(m_vals.values.len() as u32);
        m_vals.values.push(Value {
            def: ValueDef::Const(null_cid),
            ty: Ty::Static(StaticTy::Reference(empty_cid)),
        });
        m_vals.functions[vals_fid.index()]
            .frame_init_consts
            .push(frame_const_vid);
        let catch_b = add_block(&mut m_vals, vals_fid);
        m_vals.values.push(Value {
            def: ValueDef::ExceptionParam(catch_b),
            ty: Ty::Static(StaticTy::Reference(empty_cid2)),
        });
        emit_void(&mut m_vals, vals_b, Op::Return { value: None });
        emit_void(&mut m_vals, catch_b, Op::Return { value: None });

        ctx_vals.extend_tail_appended(&m_vals, prev_vals_shape);
        assert!(ctx_vals.cached_links().is_none());
        let facts_vals = ctx_vals.freeze(&m_vals, None);
        let fresh_vals_links = ModuleLinkTable::build(&m_vals);
        assert_eq!(
            facts_vals
                .links()
                .static_class_by_descriptor("Lcom/example/EmptyTarget;"),
            fresh_vals_links.static_class_by_descriptor("Lcom/example/EmptyTarget;")
        );
        assert_eq!(
            facts_vals
                .links()
                .static_class_by_descriptor("Lcom/example/EmptyTarget;"),
            Some(empty_cid)
        );
        assert_eq!(
            facts_vals
                .links()
                .static_class_by_descriptor("Lcom/example/SecondEmptyTarget;"),
            fresh_vals_links.static_class_by_descriptor("Lcom/example/SecondEmptyTarget;")
        );
        assert_eq!(
            facts_vals
                .links()
                .static_class_by_descriptor("Lcom/example/SecondEmptyTarget;"),
            Some(empty_cid2)
        );

        // 4. Appending a `Dialect::StaticArkTS` `FuncRole::SyntheticHarness` method onto
        //    an otherwise empty non-`ArkTS` class `Lpkg/EmptyOwner;` (with zero explicit
        //    class-reference instructions, values, or signature types) flips
        //    `is_static_global_or_dialect_class` to `true`, so `extend_tail_appended`
        //    clears `links` and `freeze` matches `ModuleLinkTable::build`.
        let mut m_owner = m;
        let owner_name = m_owner.sym.intern("EmptyOwner");
        let owner_desc = m_owner.sym.intern("Lpkg/EmptyOwner;");
        let empty_owner_cid = ClassId::new(m_owner.classes.len() as u32);
        m_owner.classes.push(ClassData::new(owner_desc, owner_name));
        let mut ctx_owner = PrepareCtx::default();
        let _ = ctx_owner.ensure_links(&m_owner);
        assert_eq!(
            ctx_owner
                .cached_links()
                .unwrap()
                .static_class_by_descriptor("Lpkg/EmptyOwner;"),
            None
        );
        let prev_owner_shape = ModuleShape::of(&m_owner);

        let sh_sym = m_owner.sym.intern("__static_dialect_harness__");
        let sh_fid = FuncId::new(m_owner.functions.len() as u32);
        let sh_b = BlockId::new(m_owner.blocks.len() as u32);
        m_owner.blocks.push(Block::default());
        let mut sh_fd = FunctionData::new(empty_owner_cid, sh_sym, FunctionKind::Function);
        sh_fd.role = FuncRole::SyntheticHarness;
        sh_fd.dialect = Dialect::StaticArkTS;
        sh_fd.blocks.push(sh_b);
        m_owner.functions.push(sh_fd);
        m_owner.classes[empty_owner_cid.index()]
            .methods
            .push(sh_fid);
        emit_void(&mut m_owner, sh_b, Op::Return { value: None });

        ctx_owner.extend_tail_appended(&m_owner, prev_owner_shape);
        assert!(ctx_owner.cached_links().is_none());
        let facts_owner = ctx_owner.freeze(&m_owner, None);
        let fresh_owner_links = ModuleLinkTable::build(&m_owner);
        assert_eq!(
            facts_owner
                .links()
                .static_class_by_descriptor("Lpkg/EmptyOwner;"),
            fresh_owner_links.static_class_by_descriptor("Lpkg/EmptyOwner;")
        );
        assert_eq!(
            facts_owner
                .links()
                .static_class_by_descriptor("Lpkg/EmptyOwner;"),
            Some(empty_owner_cid)
        );
        assert_eq!(
            facts_owner
                .links()
                .static_class_by_descriptor("pkg.EmptyOwner"),
            Some(empty_owner_cid)
        );
    }

    #[test]
    fn can_reuse_across_appended_memoizes_shared_method_free_composite_const_dag() {
        let mut m = build_lex_and_coro_fixture();
        let mut ctx = PrepareCtx::default();
        let (_, lex_ref) = ctx.ensure_links_and_lex_env(&m);
        let lex_before = Arc::clone(lex_ref);
        let prev_shape = ModuleShape::of(&m);
        let prev_funcs = m.functions.len();
        let prev_insts = m.insts.len();

        // Build a 256-level method-free diamond DAG alternating `ArrayLiteral` and
        // `ObjectLiteral` nodes (2^128 conceptual paths without `visited_method_free`
        // memoization) and reference its root across 64 appended `AllocObject` sites.
        let key_sym = m.sym.intern("child");
        let key_cid = m.consts.push(Const::String(key_sym));
        let mut cur_cid = m.consts.push(Const::Int32(7));
        for level in 0..255 {
            cur_cid = if level % 2 == 0 {
                m.consts.push_array([cur_cid, cur_cid])
            } else {
                m.consts.push_object([
                    ObjectEntry::new(key_cid, cur_cid),
                    ObjectEntry::new(key_cid, cur_cid),
                ])
            };
        }
        // Ensure the top root is an `ObjectLiteral` shape suitable for `Op::AllocObject`.
        let root_shape = m.consts.push_object([ObjectEntry::new(key_cid, cur_cid)]);

        let (_, hb) = append_synthetic_harness_func(&mut m, "__shared_const_dag_harness__");
        for _ in 0..64 {
            let _ = emit(&mut m, hb, Op::AllocObject { shape: root_shape });
        }
        emit_void(&mut m, hb, Op::Return { value: None });

        assert!(StaticLexEnvIndex::can_reuse_across_appended(
            &m, prev_funcs, prev_insts
        ));
        ctx.extend_tail_appended(&m, prev_shape);
        let facts = ctx.freeze(&m, None);
        assert!(Arc::ptr_eq(facts.static_lex_env(), &lex_before));

        // Contrast: a 256-level composite DAG rooted over a `Const::method_ref` leaf is
        // still detected and rejected immediately.
        let mut m_with_method = build_lex_and_coro_fixture();
        let prev_funcs_m = m_with_method.functions.len();
        let prev_insts_m = m_with_method.insts.len();
        let mkey_sym = m_with_method.sym.intern("fn_leaf");
        let mkey_cid = m_with_method.consts.push(Const::String(mkey_sym));
        let mut mcur = m_with_method.consts.push(Const::method_ref(FuncId::new(0)));
        for level in 0..255 {
            mcur = if level % 2 == 0 {
                m_with_method.consts.push_array([mcur, mcur])
            } else {
                m_with_method
                    .consts
                    .push_object([ObjectEntry::new(mkey_cid, mcur)])
            };
        }
        let mroot = m_with_method
            .consts
            .push_object([ObjectEntry::new(mkey_cid, mcur)]);
        let (_, mhb) = append_synthetic_harness_func(&mut m_with_method, "__method_dag_harness__");
        let _ = emit(&mut m_with_method, mhb, Op::AllocObject { shape: mroot });
        emit_void(&mut m_with_method, mhb, Op::Return { value: None });
        assert!(!StaticLexEnvIndex::can_reuse_across_appended(
            &m_with_method,
            prev_funcs_m,
            prev_insts_m
        ));
    }
}
