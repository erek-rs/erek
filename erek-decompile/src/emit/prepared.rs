//! Snapshot-reusable [`PreparedDecompile`] index and on-demand renderer (`#148`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use erek_ir::id::FuncId;
use erek_ir::module::{Dialect, Module};
use rayon::prelude::*;

use super::static_arkts::{
    StaticSplitPlan, build_single_static_name_table, build_single_static_name_table_with_classes,
    build_split_static_name_table, build_static_split_plan, build_static_split_plan_with_fields,
    decompile_static_single_function_with_names, render_static_split_entry_with_names,
};
use super::{
    BatchLimits, DecompileExtension, DecompiledModule, EmitOptions, Emitter, PrebuiltModuleTables,
    PreparedFunc, compute_extension_module_scan, consumed_functions_cached,
    precompute_func_inst_weights, prepare_func_ex_with_static_names, run_batch_extension_hooks,
    try_decompile_module_with_prebuilt, try_extend_batch_funcs_cached,
};
use crate::anchor::AnchorOverflowError;
use crate::consts::sym_str;
use crate::folds;
use crate::names::DecompileIndex;
use crate::split::{
    DynamicSplitPlan, PlannedSplitFile, RecordPathMap, SplitDecompiledModule, SplitFile,
    SplitPathPolicy, build_dynamic_split_plan_with_consumed, render_dynamic_split_entry,
    try_decompile_module_split_with_prebuilt,
};
use crate::static_folds::{StaticGlobalGrouping, StaticNameTable};

// ── 32-Bit-Safe (`u64` Saturating) Heap Footprint Helpers ────────────────────

#[inline]
pub(crate) fn arc_box_heap_bytes<T>() -> u64 {
    ((2 * std::mem::size_of::<usize>()) as u64).saturating_add(std::mem::size_of::<T>() as u64)
}

#[inline]
pub(crate) fn arc_slice_heap_bytes<T>(len: usize) -> u64 {
    let header = (2 * std::mem::size_of::<usize>()) as u64;
    let body = (len as u64).saturating_mul(std::mem::size_of::<T>() as u64);
    header.saturating_add(body)
}

#[inline]
pub(crate) fn string_heap_bytes(s: &String) -> u64 {
    s.capacity() as u64
}

#[inline]
pub(crate) fn vec_plain_heap_bytes<T>(v: &Vec<T>) -> u64 {
    (v.capacity() as u64).saturating_mul(std::mem::size_of::<T>() as u64)
}

pub(crate) fn vec_heap_bytes<T>(v: &Vec<T>, mut elem_extra: impl FnMut(&T) -> u64) -> u64 {
    let mut acc = vec_plain_heap_bytes(v);
    for item in v {
        acc = acc.saturating_add(elem_extra(item));
    }
    acc
}

pub(crate) fn btreeset_heap_bytes<T>(
    set: &BTreeSet<T>,
    mut elem_extra: impl FnMut(&T) -> u64,
) -> u64 {
    if set.is_empty() {
        return 0;
    }
    let slot_bytes =
        (std::mem::size_of::<T>() as u64).saturating_add(std::mem::size_of::<usize>() as u64);
    let mut acc = (set.len().max(11) as u64).saturating_mul(slot_bytes);
    for item in set {
        acc = acc.saturating_add(elem_extra(item));
    }
    acc
}

pub(crate) fn btreemap_heap_bytes<K, V>(
    map: &BTreeMap<K, V>,
    mut key_extra: impl FnMut(&K) -> u64,
    mut val_extra: impl FnMut(&V) -> u64,
) -> u64 {
    if map.is_empty() {
        return 0;
    }
    let entry_bytes = (std::mem::size_of::<K>() as u64)
        .saturating_add(std::mem::size_of::<V>() as u64)
        .saturating_add(std::mem::size_of::<usize>() as u64);
    let mut acc = (map.len().max(11) as u64).saturating_mul(entry_bytes);
    for (k, v) in map {
        acc = acc
            .saturating_add(key_extra(k))
            .saturating_add(val_extra(v));
    }
    acc
}

#[inline]
pub(crate) fn hashset_plain_heap_bytes<T>(set: &HashSet<T>) -> u64 {
    if set.capacity() == 0 {
        return 0;
    }
    let slot = (std::mem::size_of::<T>() as u64).saturating_add(1);
    (set.capacity() as u64).saturating_mul(slot)
}

pub(crate) fn hashmap_heap_bytes<K, V>(
    map: &HashMap<K, V>,
    mut key_extra: impl FnMut(&K) -> u64,
    mut val_extra: impl FnMut(&V) -> u64,
) -> u64 {
    let mut acc = if map.capacity() == 0 {
        0
    } else {
        let slot = (std::mem::size_of::<K>() as u64)
            .saturating_add(std::mem::size_of::<V>() as u64)
            .saturating_add(1);
        (map.capacity() as u64).saturating_mul(slot)
    };
    for (k, v) in map {
        acc = acc
            .saturating_add(key_extra(k))
            .saturating_add(val_extra(v));
    }
    acc
}

// ── Split Plan Cache & Fast-Path Options Fingerprint ─────────────────────────

#[derive(Clone)]
enum CachedSplitPlan {
    Dynamic(Box<DynamicSplitPlan>),
    Static(Box<StaticSplitPlan>),
}

impl CachedSplitPlan {
    fn plan_approx_heap_bytes(&self) -> u64 {
        match self {
            Self::Dynamic(plan) => plan.dynamic_split_plan_approx_heap_bytes(),
            Self::Static(plan) => plan.static_split_plan_approx_heap_bytes(),
        }
    }
}

/// Platform-independent, seed-free 128-bit (`(u64, u64)`) deterministic content
/// hasher (`N20`, zero `DefaultHasher` / `RandomState`).
struct DeterministicHasher128 {
    lo: u64,
    hi: u64,
}

impl DeterministicHasher128 {
    #[inline]
    const fn new() -> Self {
        Self {
            lo: 0xCBF2_9CE4_8422_2325,
            hi: 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.lo = (self.lo ^ v).wrapping_mul(0x517C_C1B7_2722_0A95);
        self.lo ^= self.lo >> 32;
        let mixed = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        self.hi = self
            .hi
            .rotate_left(13)
            .wrapping_add(mixed)
            .wrapping_mul(0x94D0_49BB_1331_11EB);
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_u64(u64::from(v) | 0x0000_0001_0000_0000);
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.lo = (self.lo ^ u64::from(v)).wrapping_mul(0x0000_0100_0000_01B3);
        self.hi = (self.hi.rotate_left(7) ^ u64::from(v)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }

    #[inline]
    fn write_bool(&mut self, b: bool) {
        self.write_u8(u8::from(b));
    }

    #[inline]
    fn write_opt_u32(&mut self, opt: Option<u32>) {
        match opt {
            Some(v) => {
                self.write_u8(1);
                self.write_u32(v);
            }
            None => self.write_u8(0),
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            self.write_u64(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.write_u64(u64::from_le_bytes(tail));
        }
    }

    #[inline]
    const fn splitmix64(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    #[inline]
    const fn finish(self) -> (u64, u64) {
        let a = Self::splitmix64(self.lo ^ self.hi.rotate_left(17));
        let b = Self::splitmix64(self.hi ^ self.lo.rotate_left(29));
        (a, b)
    }
}

#[inline]
fn modifiers_fingerprint_bits(m: erek_ir::Modifiers) -> u32 {
    use erek_ir::Modifiers;
    const FLAGS: [(Modifiers, u32); 18] = [
        (Modifiers::PUBLIC, 1 << 0),
        (Modifiers::PRIVATE, 1 << 1),
        (Modifiers::PROTECTED, 1 << 2),
        (Modifiers::STATIC, 1 << 3),
        (Modifiers::FINAL, 1 << 4),
        (Modifiers::ABSTRACT, 1 << 5),
        (Modifiers::INTERFACE, 1 << 6),
        (Modifiers::ENUM, 1 << 7),
        (Modifiers::ANNOTATION, 1 << 8),
        (Modifiers::READONLY, 1 << 9),
        (Modifiers::NATIVE, 1 << 10),
        (Modifiers::CONCURRENT, 1 << 11),
        (Modifiers::SENDABLE, 1 << 12),
        (Modifiers::STRICT, 1 << 13),
        (Modifiers::EXTERNAL, 1 << 14),
        (Modifiers::SYNTHETIC, 1 << 15),
        (Modifiers::VARARGS, 1 << 16),
        (Modifiers::VOLATILE, 1 << 17),
    ];
    let mut bits = 0u32;
    for (flag, mask) in FLAGS {
        if m.contains(flag) {
            bits |= mask;
        }
    }
    bits
}

#[inline]
const fn dialect_tag(d: Dialect) -> u8 {
    match d {
        Dialect::DynamicEcma => 0,
        Dialect::StaticArkTS => 1,
    }
}

#[inline]
const fn func_kind_tag(k: erek_ir::module::FunctionKind) -> u8 {
    use erek_ir::module::FunctionKind::*;
    match k {
        Function => 0,
        Constructor => 1,
        Getter => 2,
        Setter => 3,
        Generator => 4,
        Async => 5,
        AsyncGenerator => 6,
        Arrow => 7,
        AsyncArrow => 8,
    }
}

#[inline]
const fn func_role_tag(r: erek_ir::module::FuncRole) -> u8 {
    use erek_ir::module::FuncRole::*;
    match r {
        Normal => 0,
        ModuleInit => 1,
        ClassStaticInit => 2,
        SyntheticHarness => 3,
    }
}

fn write_ty_leaf<'a>(
    h: &mut DeterministicHasher128,
    ty: &'a erek_ir::Ty,
) -> Option<&'a [erek_ir::Ty]> {
    use erek_ir::{DynPrim, StaticTy, Ty};
    match ty {
        Ty::Any => {
            h.write_u8(0);
            None
        }
        Ty::Never => {
            h.write_u8(1);
            None
        }
        Ty::Unknown => {
            h.write_u8(5);
            None
        }
        Ty::DynPrim(p) => {
            h.write_u8(2);
            h.write_u8(match p {
                DynPrim::Undefined => 0,
                DynPrim::Null => 1,
                DynPrim::Bool => 2,
                DynPrim::Number => 3,
                DynPrim::BigInt => 4,
                DynPrim::String => 5,
                DynPrim::Symbol => 6,
                DynPrim::Object => 7,
            });
            None
        }
        Ty::Static(st) => {
            h.write_u8(3);
            match st {
                StaticTy::Void => h.write_u8(0),
                StaticTy::U1 => h.write_u8(1),
                StaticTy::I8 => h.write_u8(2),
                StaticTy::U8 => h.write_u8(3),
                StaticTy::I16 => h.write_u8(4),
                StaticTy::U16 => h.write_u8(5),
                StaticTy::I32 => h.write_u8(6),
                StaticTy::U32 => h.write_u8(7),
                StaticTy::I64 => h.write_u8(8),
                StaticTy::U64 => h.write_u8(9),
                StaticTy::F32 => h.write_u8(10),
                StaticTy::F64 => h.write_u8(11),
                StaticTy::Reference(cid) => {
                    h.write_u8(12);
                    h.write_u32(cid.raw());
                }
            }
            None
        }
        Ty::Union(members) => {
            h.write_u8(4);
            h.write_u32(members.len() as u32);
            Some(members)
        }
    }
}

fn hash_ty_iterative(h: &mut DeterministicHasher128, root: &erek_ir::Ty) {
    if let Some(members) = write_ty_leaf(h, root) {
        let mut stack: Vec<&erek_ir::Ty> = members.iter().rev().collect();
        while let Some(cur) = stack.pop() {
            if let Some(sub) = write_ty_leaf(h, cur) {
                for m in sub.iter().rev() {
                    stack.push(m);
                }
            }
        }
    }
}

fn hash_annotations(h: &mut DeterministicHasher128, anns: &[erek_ir::module::Annotation]) {
    use erek_ir::module::AnnValue;
    h.write_u32(anns.len() as u32);
    for ann in anns {
        h.write_u32(ann.class.raw());
        h.write_u32(ann.elements.len() as u32);
        for (sym, av) in &ann.elements {
            h.write_u32(sym.raw());
            match av {
                AnnValue::Const(cid) => {
                    h.write_u8(0);
                    h.write_u32(cid.raw());
                }
                AnnValue::Class(cid) => {
                    h.write_u8(1);
                    h.write_u32(cid.raw());
                }
                AnnValue::Field(cid, fid) => {
                    h.write_u8(2);
                    h.write_u32(cid.raw());
                    h.write_u32(fid.raw());
                }
                AnnValue::Name(s) => {
                    h.write_u8(3);
                    h.write_u32(s.raw());
                }
            }
        }
    }
}

fn hash_es_module_decls(
    h: &mut DeterministicHasher128,
    imports: &[erek_ir::module::ImportDecl],
    exports: &[erek_ir::module::ExportDecl],
    requests: &[erek_ir::module::ModuleRequest],
) {
    use erek_ir::module::{ExportDecl, ImportDecl};
    h.write_u32(imports.len() as u32);
    for imp in imports {
        match imp {
            ImportDecl::Regular {
                local_name,
                import_name,
                module_request,
            } => {
                h.write_u8(0);
                h.write_u32(local_name.raw());
                h.write_u32(import_name.raw());
                h.write_u32(module_request.raw());
            }
            ImportDecl::Namespace {
                local_name,
                module_request,
            } => {
                h.write_u8(1);
                h.write_u32(local_name.raw());
                h.write_u32(module_request.raw());
            }
        }
    }
    h.write_u32(exports.len() as u32);
    for exp in exports {
        match exp {
            ExportDecl::Local {
                local_name,
                export_name,
            } => {
                h.write_u8(0);
                h.write_u32(local_name.raw());
                h.write_u32(export_name.raw());
            }
            ExportDecl::Indirect {
                export_name,
                import_name,
                module_request,
            } => {
                h.write_u8(1);
                h.write_u32(export_name.raw());
                h.write_u32(import_name.raw());
                h.write_u32(module_request.raw());
            }
            ExportDecl::Star { module_request } => {
                h.write_u8(2);
                h.write_u32(module_request.raw());
            }
        }
    }
    h.write_u32(requests.len() as u32);
    for req in requests {
        h.write_u32(req.specifier.raw());
        h.write_bool(req.lazy);
    }
}

fn hash_env_base(h: &mut DeterministicHasher128, env: erek_ir::EnvBase) {
    match env {
        erek_ir::EnvBase::Current => h.write_u8(0),
        erek_ir::EnvBase::Value(v) => {
            h.write_u8(1);
            h.write_u32(v.raw());
        }
    }
}

fn hash_prop_key(h: &mut DeterministicHasher128, key: &erek_ir::op::PropKey) {
    match key {
        erek_ir::op::PropKey::Name(s) => {
            h.write_u8(0);
            h.write_u32(s.raw());
        }
        erek_ir::op::PropKey::Index(v) => {
            h.write_u8(1);
            h.write_u32(v.raw());
        }
        erek_ir::op::PropKey::Dynamic(v) => {
            h.write_u8(2);
            h.write_u32(v.raw());
        }
    }
}

fn hash_super_key(h: &mut DeterministicHasher128, key: &erek_ir::op::SuperKey) {
    match key {
        erek_ir::op::SuperKey::Name(s) => {
            h.write_u8(0);
            h.write_u32(s.raw());
        }
        erek_ir::op::SuperKey::Dynamic(v) => {
            h.write_u8(1);
            h.write_u32(v.raw());
        }
    }
}

fn hash_define_class_data(h: &mut DeterministicHasher128, cls: &erek_ir::op::DefineClassData) {
    let erek_ir::op::DefineClassData {
        ctor,
        heritage,
        members,
        member_attrs,
        count,
    } = cls;
    h.write_u32(ctor.raw());
    h.write_opt_u32(heritage.map(|v| v.raw()));
    h.write_u32(members.raw());
    h.write_u32(u32::from(*count));
    h.write_u32(member_attrs.len() as u32);
    for erek_ir::op::MemberAttrs { is_static, kind } in member_attrs {
        h.write_bool(*is_static);
        h.write_u8(func_kind_tag(*kind));
    }
}

/// Exhaustively hash every variant and every payload field of [`erek_ir::Op`]
/// without `..` field elision or `_ =>` wildcards.
fn hash_op_exhaustive(h: &mut DeterministicHasher128, op: &erek_ir::Op) {
    use erek_ir::Op;
    match op {
        Op::BinaryOp { op: bop, lhs, rhs } => {
            h.write_u8(1);
            h.write_u8(*bop as u8);
            h.write_u32(lhs.raw());
            h.write_u32(rhs.raw());
        }
        Op::UnaryOp { op: uop, operand } => {
            h.write_u8(2);
            h.write_u8(*uop as u8);
            h.write_u32(operand.raw());
        }
        Op::Compare { op: cop, lhs, rhs } => {
            h.write_u8(3);
            h.write_u8(*cop as u8);
            h.write_u32(lhs.raw());
            h.write_u32(rhs.raw());
        }
        Op::Mov { src } => {
            h.write_u8(4);
            h.write_u32(src.raw());
        }
        Op::LoadConst(cid) => {
            h.write_u8(5);
            h.write_u32(cid.raw());
        }
        Op::AllocObject { shape } => {
            h.write_u8(6);
            h.write_u32(shape.raw());
        }
        Op::AllocArray { shape } => {
            h.write_u8(7);
            h.write_opt_u32(shape.map(|c| c.raw()));
        }
        Op::AllocRegExp { pattern, flags } => {
            h.write_u8(8);
            h.write_u32(pattern.raw());
            h.write_u32(*flags);
        }
        Op::AllocClosure { func } => {
            h.write_u8(9);
            h.write_u32(func.raw());
        }
        Op::LoadProp { object, name } => {
            h.write_u8(10);
            h.write_u32(object.raw());
            h.write_u32(name.raw());
        }
        Op::StoreProp {
            object,
            name,
            value,
        } => {
            h.write_u8(11);
            h.write_u32(object.raw());
            h.write_u32(name.raw());
            h.write_u32(value.raw());
        }
        Op::LoadPropIdx { object, index } => {
            h.write_u8(12);
            h.write_u32(object.raw());
            h.write_u32(index.raw());
        }
        Op::StorePropIdx {
            object,
            index,
            value,
        } => {
            h.write_u8(13);
            h.write_u32(object.raw());
            h.write_u32(index.raw());
            h.write_u32(value.raw());
        }
        Op::LoadPropDyn { object, key } => {
            h.write_u8(14);
            h.write_u32(object.raw());
            h.write_u32(key.raw());
        }
        Op::StorePropDyn { object, key, value } => {
            h.write_u8(15);
            h.write_u32(object.raw());
            h.write_u32(key.raw());
            h.write_u32(value.raw());
        }
        Op::StoreOwnPropName {
            object,
            name,
            value,
            kind,
        } => {
            h.write_u8(16);
            h.write_u32(object.raw());
            h.write_u32(name.raw());
            h.write_u32(value.raw());
            h.write_u8(*kind as u8);
        }
        Op::StoreOwnPropDyn {
            object,
            key,
            value,
            kind,
        } => {
            h.write_u8(17);
            h.write_u32(object.raw());
            h.write_u32(key.raw());
            h.write_u32(value.raw());
            h.write_u8(*kind as u8);
        }
        Op::StoreOwnPropIdx {
            object,
            index,
            value,
            kind,
        } => {
            h.write_u8(18);
            h.write_u32(object.raw());
            h.write_u32(index.raw());
            h.write_u32(value.raw());
            h.write_u8(*kind as u8);
        }
        Op::DefineMethod {
            object,
            name,
            func,
            length,
        } => {
            h.write_u8(19);
            h.write_u32(object.raw());
            h.write_u32(name.raw());
            h.write_u32(func.raw());
            h.write_u32(u32::from(*length));
        }
        Op::DeleteProp { object, key } => {
            h.write_u8(20);
            h.write_u32(object.raw());
            h.write_u32(key.raw());
        }
        Op::TestProp { object, key } => {
            h.write_u8(21);
            h.write_u32(object.raw());
            hash_prop_key(h, key);
        }
        Op::CopyDataProps { dst, src } => {
            h.write_u8(22);
            h.write_u32(dst.raw());
            h.write_u32(src.raw());
        }
        Op::SetObjectWithProto { proto, obj } => {
            h.write_u8(23);
            h.write_u32(proto.raw());
            h.write_u32(obj.raw());
        }
        Op::ArraySpread { dst, index, src } => {
            h.write_u8(24);
            h.write_u32(dst.raw());
            h.write_u32(index.raw());
            h.write_u32(src.raw());
        }
        Op::CreateObjectWithExcludedKeys { obj, keys } => {
            h.write_u8(25);
            h.write_u32(obj.raw());
            h.write_u32(keys.len() as u32);
            for &k in keys {
                h.write_u32(k.raw());
            }
        }
        Op::DefineGetterSetterByValue {
            obj,
            key,
            getter,
            setter,
            set_name,
        } => {
            h.write_u8(26);
            h.write_u32(obj.raw());
            h.write_u32(key.raw());
            h.write_u32(getter.raw());
            h.write_u32(setter.raw());
            h.write_u32(set_name.raw());
        }
        Op::GetTemplateObject { literal } => {
            h.write_u8(27);
            h.write_u32(literal.raw());
        }
        Op::CreateIterResultObj { value, done } => {
            h.write_u8(28);
            h.write_u32(value.raw());
            h.write_u32(done.raw());
        }
        Op::GetIterator { obj } => {
            h.write_u8(29);
            h.write_u32(obj.raw());
        }
        Op::GetAsyncIterator { obj } => {
            h.write_u8(30);
            h.write_u32(obj.raw());
        }
        Op::IteratorNext { iterator } => {
            h.write_u8(31);
            h.write_u32(iterator.raw());
        }
        Op::IteratorReturn { iterator } => {
            h.write_u8(32);
            h.write_u32(iterator.raw());
        }
        Op::IteratorThrow { iterator } => {
            h.write_u8(33);
            h.write_u32(iterator.raw());
        }
        Op::GetPropIterator { obj } => {
            h.write_u8(34);
            h.write_u32(obj.raw());
        }
        Op::NextPropName { iterator } => {
            h.write_u8(35);
            h.write_u32(iterator.raw());
        }
        Op::NewLexEnv {
            parent,
            num_vars,
            kind,
        } => {
            h.write_u8(36);
            hash_env_base(h, *parent);
            h.write_u32(u32::from(*num_vars));
            h.write_u8(*kind as u8);
        }
        Op::NewLexEnvWithName {
            parent,
            num_vars,
            scope_names,
        } => {
            h.write_u8(37);
            hash_env_base(h, *parent);
            h.write_u32(u32::from(*num_vars));
            h.write_u32(scope_names.raw());
        }
        Op::PopLexEnv => h.write_u8(38),
        Op::GetEnv { env, level } => {
            h.write_u8(39);
            hash_env_base(h, *env);
            h.write_u32(u32::from(*level));
        }
        Op::GetLexVar {
            env,
            level,
            slot,
            kind,
        } => {
            h.write_u8(40);
            hash_env_base(h, *env);
            h.write_u32((u32::from(*level) << 16) | u32::from(*slot));
            h.write_u8(*kind as u8);
        }
        Op::PutLexVar {
            env,
            level,
            slot,
            value,
            kind,
        } => {
            h.write_u8(41);
            hash_env_base(h, *env);
            h.write_u32((u32::from(*level) << 16) | u32::from(*slot));
            h.write_u32(value.raw());
            h.write_u8(*kind as u8);
        }
        Op::TryGetGlobal { name, default } => {
            h.write_u8(42);
            h.write_u32(name.raw());
            h.write_opt_u32(default.map(|v| v.raw()));
        }
        Op::StoreGlobal { name, value } => {
            h.write_u8(43);
            h.write_u32(name.raw());
            h.write_u32(value.raw());
        }
        Op::StoreGlobalRecord {
            name,
            value,
            is_const,
        } => {
            h.write_u8(44);
            h.write_u32(name.raw());
            h.write_u32(value.raw());
            h.write_bool(*is_const);
        }
        Op::TryStoreGlobal { name, value } => {
            h.write_u8(45);
            h.write_u32(name.raw());
            h.write_u32(value.raw());
        }
        Op::LoadModuleVar { index, kind } => {
            h.write_u8(46);
            h.write_u32(*index);
            h.write_u8(*kind as u8);
        }
        Op::StoreModuleVar { index, value } => {
            h.write_u8(47);
            h.write_u32(*index);
            h.write_u32(value.raw());
        }
        Op::GetModuleNamespace { index } => {
            h.write_u8(48);
            h.write_u32(*index);
        }
        Op::DynamicImport { specifier } => {
            h.write_u8(49);
            h.write_u32(specifier.raw());
        }
        Op::RequireModule { specifier } => {
            h.write_u8(50);
            h.write_u32(specifier.raw());
        }
        Op::Call {
            callee,
            this,
            args,
            kind,
        } => {
            h.write_u8(51);
            h.write_u8(*kind as u8);
            h.write_u32(callee.raw());
            h.write_opt_u32(this.map(|v| v.raw()));
            h.write_u32(args.len() as u32);
            for &arg in args {
                h.write_u32(arg.raw());
            }
        }
        Op::DefineFunc {
            body,
            env,
            captures,
            length,
        } => {
            h.write_u8(52);
            h.write_u32(body.raw());
            hash_env_base(h, *env);
            h.write_u32(u32::from(*length));
            h.write_u32(captures.len() as u32);
            for erek_ir::op::Capture { name, value } in captures {
                h.write_u32(name.raw());
                h.write_u32(value.raw());
            }
        }
        Op::DefineClass(cls) => {
            h.write_u8(53);
            hash_define_class_data(h, cls);
        }
        Op::DefineSendableClass(cls) => {
            h.write_u8(54);
            hash_define_class_data(h, cls);
        }
        Op::LoadPrivate { level, slot, obj } => {
            h.write_u8(55);
            h.write_u32((u32::from(*level) << 16) | u32::from(*slot));
            h.write_u32(obj.raw());
        }
        Op::StorePrivate {
            level,
            slot,
            obj,
            value,
        } => {
            h.write_u8(56);
            h.write_u32((u32::from(*level) << 16) | u32::from(*slot));
            h.write_u32(obj.raw());
            h.write_u32(value.raw());
        }
        Op::DefinePrivate {
            level,
            slot,
            obj,
            value,
        } => {
            h.write_u8(57);
            h.write_u32((u32::from(*level) << 16) | u32::from(*slot));
            h.write_u32(obj.raw());
            h.write_u32(value.raw());
        }
        Op::TestPrivate { level, slot, obj } => {
            h.write_u8(58);
            h.write_u32((u32::from(*level) << 16) | u32::from(*slot));
            h.write_u32(obj.raw());
        }
        Op::CreatePrivateNames { count, names } => {
            h.write_u8(59);
            h.write_u32(u32::from(*count));
            h.write_u32(names.raw());
        }
        Op::Throw { value } => {
            h.write_u8(60);
            h.write_u32(value.raw());
        }
        Op::ThrowIfSuperNotCalled { value, kind } => {
            h.write_u8(61);
            h.write_u32(value.raw());
            h.write_u8(*kind as u8);
        }
        Op::ThrowUndefinedIfHole { name, value } => {
            h.write_u8(62);
            h.write_u32(name.raw());
            h.write_u32(value.raw());
        }
        Op::ThrowUndefinedIfHoleWithName { name, value } => {
            h.write_u8(63);
            h.write_u32(name.raw());
            h.write_u32(value.raw());
        }
        Op::ThrowNotExists => h.write_u8(64),
        Op::ThrowPatternNonCoercible => h.write_u8(65),
        Op::ThrowDeleteSuperProperty => h.write_u8(66),
        Op::ThrowConstAssignment { name } => {
            h.write_u8(67);
            h.write_u32(name.raw());
        }
        Op::ThrowIfNotObject { value } => {
            h.write_u8(68);
            h.write_u32(value.raw());
        }
        Op::CreateGenerator { func } => {
            h.write_u8(69);
            h.write_u32(func.raw());
        }
        Op::CreateAsyncGenerator { func } => {
            h.write_u8(70);
            h.write_u32(func.raw());
        }
        Op::SetGeneratorState { genobj, state } => {
            h.write_u8(71);
            h.write_u32(genobj.raw());
            h.write_u8(*state);
        }
        Op::SuspendGenerator { genobj, value } => {
            h.write_u8(72);
            h.write_u32(genobj.raw());
            h.write_u32(value.raw());
        }
        Op::ResumeGenerator { genobj } => {
            h.write_u8(73);
            h.write_u32(genobj.raw());
        }
        Op::GetResumeMode { genobj } => {
            h.write_u8(74);
            h.write_u32(genobj.raw());
        }
        Op::Await { value } => {
            h.write_u8(75);
            h.write_u32(value.raw());
        }
        Op::AwaitUncaught { funcobj, value } => {
            h.write_u8(76);
            h.write_u32(funcobj.raw());
            h.write_u32(value.raw());
        }
        Op::AsyncFunctionEnter => h.write_u8(77),
        Op::AsyncResolve { funcobj, value } => {
            h.write_u8(78);
            h.write_u32(funcobj.raw());
            h.write_u32(value.raw());
        }
        Op::AsyncReject { funcobj, value } => {
            h.write_u8(79);
            h.write_u32(funcobj.raw());
            h.write_u32(value.raw());
        }
        Op::AsyncGeneratorResolve {
            genobj,
            value,
            done,
        } => {
            h.write_u8(80);
            h.write_u32(genobj.raw());
            h.write_u32(value.raw());
            h.write_u32(done.raw());
        }
        Op::AsyncGeneratorReject { genobj, value } => {
            h.write_u8(81);
            h.write_u32(genobj.raw());
            h.write_u32(value.raw());
        }
        Op::NotifyConcurrentResult { value } => {
            h.write_u8(82);
            h.write_u32(value.raw());
        }
        Op::LoadSymbol => h.write_u8(83),
        Op::LoadNewTarget => h.write_u8(84),
        Op::LoadGlobalObject => h.write_u8(85),
        Op::LoadFunction => h.write_u8(86),
        Op::GetUnmappedArgs => h.write_u8(87),
        Op::CopyRestArgs { start_index } => {
            h.write_u8(88);
            h.write_u32(u32::from(*start_index));
        }
        Op::LoadSuper { key, this_value } => {
            h.write_u8(89);
            hash_super_key(h, key);
            h.write_u32(this_value.raw());
        }
        Op::StoreSuper {
            key,
            this_value,
            value,
        } => {
            h.write_u8(90);
            hash_super_key(h, key);
            h.write_u32(this_value.raw());
            h.write_u32(value.raw());
        }
        Op::StaticUnary { op: uop, ty, src } => {
            h.write_u8(91);
            h.write_u8(*uop as u8);
            h.write_u8(*ty as u8);
            h.write_u32(src.raw());
        }
        Op::StaticBinary {
            op: bop,
            ty,
            lhs,
            rhs,
        } => {
            h.write_u8(92);
            h.write_u8(*bop as u8);
            h.write_u8(*ty as u8);
            h.write_u32(lhs.raw());
            h.write_u32(rhs.raw());
        }
        Op::StaticCompare {
            op: cop,
            ty,
            lhs,
            rhs,
        } => {
            h.write_u8(93);
            h.write_u8(*cop as u8);
            h.write_u8(*ty as u8);
            h.write_u32(lhs.raw());
            h.write_u32(rhs.raw());
        }
        Op::StaticCast { from, to, src } => {
            h.write_u8(94);
            h.write_u8(*from as u8);
            h.write_u8(*to as u8);
            h.write_u32(src.raw());
        }
        Op::CheckCast {
            val,
            target,
            non_null,
        } => {
            h.write_u8(95);
            h.write_u32(val.raw());
            h.write_u32(target.raw());
            h.write_bool(*non_null);
        }
        Op::StaticInstanceOf { val, target } => {
            h.write_u8(96);
            h.write_u32(val.raw());
            h.write_u32(target.raw());
        }
        Op::LoadType { class } => {
            h.write_u8(97);
            h.write_u32(class.raw());
        }
        Op::NewObject { class } => {
            h.write_u8(98);
            h.write_u32(class.raw());
        }
        Op::NewArray { array_class, len } => {
            h.write_u8(99);
            h.write_u32(array_class.raw());
            h.write_u32(len.raw());
        }
        Op::ArrayLen { arr } => {
            h.write_u8(100);
            h.write_u32(arr.raw());
        }
        Op::LoadField { obj, class, field } => {
            h.write_u8(101);
            h.write_u32(obj.raw());
            h.write_u32(class.raw());
            h.write_u32(field.raw());
        }
        Op::StoreField {
            obj,
            class,
            field,
            val,
        } => {
            h.write_u8(102);
            h.write_u32(obj.raw());
            h.write_u32(class.raw());
            h.write_u32(field.raw());
            h.write_u32(val.raw());
        }
        Op::LoadStaticField { class, field } => {
            h.write_u8(103);
            h.write_u32(class.raw());
            h.write_u32(field.raw());
        }
        Op::StoreStaticField { class, field, val } => {
            h.write_u8(104);
            h.write_u32(class.raw());
            h.write_u32(field.raw());
            h.write_u32(val.raw());
        }
        Op::LoadElem { arr, idx, elem_ty } => {
            h.write_u8(105);
            h.write_u32(arr.raw());
            h.write_u32(idx.raw());
            h.write_u8(*elem_ty as u8);
        }
        Op::StoreElem {
            arr,
            idx,
            val,
            elem_ty,
        } => {
            h.write_u8(106);
            h.write_u32(arr.raw());
            h.write_u32(idx.raw());
            h.write_u32(val.raw());
            h.write_u8(*elem_ty as u8);
        }
        Op::CallStatic { callee, args } => {
            h.write_u8(107);
            h.write_u32(callee.raw());
            h.write_u32(args.len() as u32);
            for &arg in args {
                h.write_u32(arg.raw());
            }
        }
        Op::CallVirt {
            callee,
            receiver,
            args,
        } => {
            h.write_u8(108);
            h.write_u32(callee.raw());
            h.write_u32(receiver.raw());
            h.write_u32(args.len() as u32);
            for &arg in args {
                h.write_u32(arg.raw());
            }
        }
        Op::EtsLoadByName { obj, field } => {
            h.write_u8(109);
            h.write_u32(obj.raw());
            h.write_u32(field.raw());
        }
        Op::EtsStoreByName { obj, field, val } => {
            h.write_u8(110);
            h.write_u32(obj.raw());
            h.write_u32(field.raw());
            h.write_u32(val.raw());
        }
        Op::EtsCallByName {
            receiver,
            method,
            args,
        } => {
            h.write_u8(111);
            h.write_u32(receiver.raw());
            h.write_u32(method.raw());
            h.write_u32(args.len() as u32);
            for &arg in args {
                h.write_u32(arg.raw());
            }
        }
        Op::EtsNullCheck { val } => {
            h.write_u8(112);
            h.write_u32(val.raw());
        }
        Op::EtsEquals { strict, lhs, rhs } => {
            h.write_u8(113);
            h.write_bool(*strict);
            h.write_u32(lhs.raw());
            h.write_u32(rhs.raw());
        }
        Op::EtsTypeOf { val } => {
            h.write_u8(114);
            h.write_u32(val.raw());
        }
        Op::EtsIsTrue { val } => {
            h.write_u8(115);
            h.write_u32(val.raw());
        }
        Op::EtsNullValue => h.write_u8(116),
        Op::EtsIsNullValue { val } => {
            h.write_u8(117);
            h.write_u32(val.raw());
        }
        Op::EtsAsyncOp { kind, arg } => {
            h.write_u8(118);
            h.write_u8(*kind as u8);
            h.write_opt_u32(arg.map(|v| v.raw()));
        }
        Op::Branch { dest } => {
            h.write_u8(119);
            h.write_u32(dest.raw());
        }
        Op::CondBranch {
            cond,
            true_dest,
            false_dest,
        } => {
            h.write_u8(120);
            h.write_u32(cond.raw());
            h.write_u32(true_dest.raw());
            h.write_u32(false_dest.raw());
        }
        Op::Switch(sw) => {
            h.write_u8(121);
            let erek_ir::op::SwitchData {
                discriminant,
                cases,
                default_dest,
            } = sw.as_ref();
            h.write_u32(discriminant.raw());
            h.write_u32(default_dest.raw());
            h.write_u32(cases.len() as u32);
            for erek_ir::op::SwitchCase { value, target } in cases {
                h.write_u32(value.raw());
                h.write_u32(target.raw());
            }
        }
        Op::Return { value } => {
            h.write_u8(122);
            h.write_opt_u32(value.map(|v| v.raw()));
        }
        Op::Phi { entries } => {
            h.write_u8(123);
            h.write_u32(entries.len() as u32);
            for erek_ir::PhiInput { edge, value } in entries {
                h.write_u32(edge.from.raw());
                h.write_u8(edge.kind as u8);
                h.write_u32(value.raw());
            }
        }
        Op::Unreachable => h.write_u8(124),
        Op::Debugger => h.write_u8(125),
    }
}

fn compute_module_content_digest(module: &Module) -> (u64, u64) {
    use erek_ir::consts::ConstView;
    use erek_ir::function::ValueDef;
    use erek_ir::id::{ConstId, Sym};
    use erek_ir::module::{ClassRole, ModuleRecordKind, SourceLang};

    let mut h = DeterministicHasher128::new();
    h.write_u8(dialect_tag(module.dialect));

    // 1. SymbolTable UTF-8 arena + sparse lossy MUTF-8 bytes (`O(|sym|)`).
    h.write_u32(module.sym.len() as u32);
    for i in 0..module.sym.len() {
        let s = module.sym.resolve(Sym::new(i as u32)).unwrap_or("");
        h.write_bytes(s.as_bytes());
    }
    for sym in module.sym.lossy_syms() {
        h.write_u32(sym.raw());
        if let Some(raw) = module.sym.raw_mutf8(sym) {
            h.write_bytes(raw);
        }
    }

    // 2. ConstPool immediate views (`O(|consts|)`).
    h.write_u32(module.consts.len() as u32);
    for i in 0..module.consts.len() {
        match module.consts.get(ConstId::new(i as u32)) {
            None => h.write_u8(0),
            Some(ConstView::Undefined) => h.write_u8(1),
            Some(ConstView::Hole) => h.write_u8(2),
            Some(ConstView::Null) => h.write_u8(3),
            Some(ConstView::AccessorPlaceholder) => h.write_u8(4),
            Some(ConstView::Bool(b)) => {
                h.write_u8(5);
                h.write_bool(b);
            }
            Some(ConstView::Int32(n)) => {
                h.write_u8(6);
                h.write_u32(n);
            }
            Some(ConstView::Float32(bits)) => {
                h.write_u8(7);
                h.write_u32(bits);
            }
            Some(ConstView::Number(bits)) => {
                h.write_u8(8);
                h.write_u64(bits);
            }
            Some(ConstView::Int64(n)) => {
                h.write_u8(9);
                h.write_u64(n as u64);
            }
            Some(ConstView::UInt64(n)) => {
                h.write_u8(10);
                h.write_u64(n);
            }
            Some(ConstView::MethodAffiliate(n)) => {
                h.write_u8(11);
                h.write_u32(u32::from(n));
            }
            Some(ConstView::String(s)) => {
                h.write_u8(12);
                h.write_u32(s.raw());
            }
            Some(ConstView::BigInt(s)) => {
                h.write_u8(13);
                h.write_u32(s.raw());
            }
            Some(ConstView::MethodRef { func, kind }) => {
                h.write_u8(14);
                h.write_u32(func.raw());
                h.write_u8(kind as u8);
            }
            Some(ConstView::ArrayLiteral(items)) => {
                h.write_u8(15);
                h.write_u32(items.len() as u32);
                for cid in items {
                    h.write_u32(cid.raw());
                }
            }
            Some(ConstView::TypedArrayLiteral { tag, items }) => {
                h.write_u8(16);
                h.write_u8(tag as u8);
                h.write_u32(items.len() as u32);
                for cid in items {
                    h.write_u32(cid.raw());
                }
            }
            Some(ConstView::ObjectLiteral(entries)) => {
                h.write_u8(17);
                h.write_u32(entries.len() as u32);
                for entry in entries {
                    h.write_u32(entry.key.raw());
                    h.write_u32(entry.value.raw());
                }
            }
        }
    }

    // 3. Classes, inheritance, fields, methods, and annotations.
    h.write_u32(module.classes.len() as u32);
    for cls in &module.classes {
        h.write_u32(cls.descriptor.raw());
        h.write_u32(cls.name.raw());
        h.write_u32(modifiers_fingerprint_bits(cls.modifiers));
        h.write_u8(match cls.source_lang {
            SourceLang::EcmaScript => 0,
            SourceLang::TypeScript => 1,
            SourceLang::ArkTS => 2,
        });
        h.write_u8(match cls.role {
            ClassRole::Normal => 0,
            ClassRole::Global => 1,
            ClassRole::ModuleRecord => 2,
            ClassRole::Metadata => 3,
        });
        h.write_opt_u32(cls.super_class.map(|c| c.raw()));
        h.write_opt_u32(cls.source_file.map(|s| s.raw()));
        h.write_opt_u32(cls.module_record.map(|r| r.raw()));
        h.write_opt_u32(cls.scope_names.map(|c| c.raw()));
        h.write_u32(cls.interfaces.len() as u32);
        for &icid in &cls.interfaces {
            h.write_u32(icid.raw());
        }
        h.write_u32(cls.fields.len() as u32);
        for fld in &cls.fields {
            h.write_u32(fld.name.raw());
            h.write_u32(modifiers_fingerprint_bits(fld.modifiers));
            h.write_opt_u32(fld.initial_value.map(|c| c.raw()));
            hash_ty_iterative(&mut h, &fld.ty);
            hash_annotations(&mut h, &fld.annotations);
        }
        h.write_u32(cls.methods.len() as u32);
        for &fid in &cls.methods {
            h.write_u32(fid.raw());
        }
        hash_annotations(&mut h, &cls.annotations);
    }

    // 4. Standalone & per-record ES/CJS/Metro module descriptors.
    hash_es_module_decls(
        &mut h,
        &module.imports,
        &module.exports,
        &module.module_requests,
    );
    h.write_u32(module.module_records.len() as u32);
    for rec in &module.module_records {
        h.write_u32(rec.name.raw());
        h.write_opt_u32(rec.owner_class.map(|c| c.raw()));
        h.write_opt_u32(rec.entry_func.map(|f| f.raw()));
        match &rec.kind {
            ModuleRecordKind::Esm(esm) => {
                h.write_u8(0);
                hash_es_module_decls(&mut h, &esm.imports, &esm.exports, &esm.module_requests);
            }
            ModuleRecordKind::Cjs { module_id } => {
                h.write_u8(1);
                h.write_opt_u32(*module_id);
            }
            ModuleRecordKind::Metro { module_id } => {
                h.write_u8(2);
                h.write_u32(*module_id);
            }
        }
    }

    // 5. Functions, signatures, params, blocks, try regions, and debug metadata.
    h.write_u32(module.functions.len() as u32);
    for fd in &module.functions {
        h.write_u32(fd.class_id.raw());
        h.write_u32(fd.name.raw());
        h.write_u8(func_kind_tag(fd.kind));
        h.write_u8(func_role_tag(fd.role));
        h.write_u8(dialect_tag(fd.dialect));
        h.write_u32(modifiers_fingerprint_bits(fd.modifiers));
        h.write_bool(fd.is_external);
        h.write_bool(fd.frame_abi.explicit);
        h.write_bool(fd.frame_abi.slots.func);
        h.write_bool(fd.frame_abi.slots.new_target);
        h.write_bool(fd.frame_abi.slots.this);
        h.write_u32(fd.params.len() as u32);
        for &p in &fd.params {
            h.write_u32(p.raw());
        }
        h.write_u32(fd.blocks.len() as u32);
        for &b in &fd.blocks {
            h.write_u32(b.raw());
        }
        h.write_u32(fd.try_regions.len() as u32);
        for tr in &fd.try_regions {
            h.write_u32(tr.protected.len() as u32);
            for &pb in &tr.protected {
                h.write_u32(pb.raw());
            }
            h.write_u32(tr.catches.len() as u32);
            for c in &tr.catches {
                h.write_u32(c.handler.raw());
                h.write_u32(c.exception.raw());
                h.write_opt_u32(c.type_class.map(|tc| tc.raw()));
            }
        }
        match &fd.sig {
            Some(sig) => {
                h.write_u8(1);
                match &sig.return_ty {
                    Some(rty) => {
                        h.write_u8(1);
                        hash_ty_iterative(&mut h, rty);
                    }
                    None => h.write_u8(0),
                }
                h.write_u32(sig.param_tys.len() as u32);
                for pty in &sig.param_tys {
                    hash_ty_iterative(&mut h, pty);
                }
            }
            None => h.write_u8(0),
        }
        match &fd.debug {
            Some(dbg) => {
                h.write_u8(1);
                h.write_opt_u32(dbg.source_file.map(|s| s.raw()));
                h.write_opt_u32(dbg.scope_names.map(|c| c.raw()));
                h.write_u32(dbg.param_names.len() as u32);
                for &ps in &dbg.param_names {
                    h.write_u32(ps.raw());
                }
                h.write_u32(dbg.local_names.len() as u32);
                for ln in &dbg.local_names {
                    h.write_u32(ln.name.raw());
                    match &ln.ty {
                        Some(lty) => {
                            h.write_u8(1);
                            hash_ty_iterative(&mut h, lty);
                        }
                        None => h.write_u8(0),
                    }
                    match ln.scope {
                        Some(sc) => {
                            h.write_u8(1);
                            h.write_u32(sc.start.raw());
                            h.write_u32(sc.end.raw());
                        }
                        None => h.write_u8(0),
                    }
                }
                h.write_u32(dbg.line_table.len() as u32);
                for le in &dbg.line_table {
                    h.write_u32(le.inst.raw());
                    h.write_u32(le.line);
                }
                h.write_u32(dbg.column_table.len() as u32);
                for ce in &dbg.column_table {
                    h.write_u32(ce.inst.raw());
                    h.write_u32(ce.column);
                }
            }
            None => h.write_u8(0),
        }
        hash_annotations(&mut h, &fd.annotations);
    }

    // 6. Blocks, values, and instructions (`O(|blocks| + |values| + |insts|)`).
    h.write_u32(module.blocks.len() as u32);
    for bl in &module.blocks {
        h.write_u32(bl.insts.len() as u32);
        for &iid in &bl.insts {
            h.write_u32(iid.raw());
        }
        h.write_u32(bl.preds.len() as u32);
        for edge in &bl.preds {
            h.write_u32(edge.from.raw());
            h.write_u8(edge.kind as u8);
        }
    }

    h.write_u32(module.values.len() as u32);
    for val in &module.values {
        match val.def {
            ValueDef::Param(idx) => {
                h.write_u8(0);
                h.write_u32(u32::from(idx));
            }
            ValueDef::Inst(iid) => {
                h.write_u8(1);
                h.write_u32(iid.raw());
            }
            ValueDef::Const(cid) => {
                h.write_u8(2);
                h.write_u32(cid.raw());
            }
            ValueDef::ExceptionParam(bid) => {
                h.write_u8(3);
                h.write_u32(bid.raw());
            }
        }
        hash_ty_iterative(&mut h, &val.ty);
    }

    h.write_u32(module.insts.len() as u32);
    for inst in &module.insts {
        h.write_u32(inst.block.raw());
        h.write_opt_u32(inst.result.map(|v| v.raw()));
        match inst.loc {
            Some(loc) => {
                h.write_u8(1);
                h.write_u32(loc.line);
                h.write_opt_u32(loc.column);
            }
            None => h.write_u8(0),
        }
        hash_op_exhaustive(&mut h, &inst.op);
    }

    h.finish()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ModuleFingerprint {
    dialect: Dialect,
    classes_len: usize,
    module_records_len: usize,
    functions_len: usize,
    blocks_len: usize,
    insts_len: usize,
    values_len: usize,
    consts_len: usize,
    sym_len: usize,
    imports_len: usize,
    exports_len: usize,
    module_requests_len: usize,
    content_digest_lo: u64,
    content_digest_hi: u64,
}

impl ModuleFingerprint {
    fn of(module: &Module) -> Self {
        let (content_digest_lo, content_digest_hi) = compute_module_content_digest(module);
        Self {
            dialect: module.dialect,
            classes_len: module.classes.len(),
            module_records_len: module.module_records.len(),
            functions_len: module.functions.len(),
            blocks_len: module.blocks.len(),
            insts_len: module.insts.len(),
            values_len: module.values.len(),
            consts_len: module.consts.len(),
            sym_len: module.sym.len(),
            imports_len: module.imports.len(),
            exports_len: module.exports.len(),
            module_requests_len: module.module_requests.len(),
            content_digest_lo,
            content_digest_hi,
        }
    }
}

#[inline]
fn active_split_ext(module: &Module, opts: &EmitOptions) -> &'static str {
    let default_ext = if module.dialect == Dialect::StaticArkTS {
        "ets"
    } else if opts.ts {
        "ts"
    } else {
        "js"
    };
    opts.extension
        .as_deref()
        .and_then(DecompileExtension::default_split_ext)
        .unwrap_or(default_ext)
}

#[inline]
fn overlay_split_tables_empty(ov: &erek_ir::SymbolOverlay) -> bool {
    ov.covered_classes().is_empty()
        && ov.exact_record_paths().is_empty()
        && ov.record_segment_fallbacks().is_empty()
}

#[inline]
pub(crate) fn same_split_policy(a: Option<SplitPathPolicy>, b: Option<SplitPathPolicy>) -> bool {
    if a.is_none() && b.is_none() {
        return true;
    }
    let pa = a.unwrap_or(SplitPathPolicy::STANDARD);
    let pb = b.unwrap_or(SplitPathPolicy::STANDARD);
    std::ptr::fn_addr_eq(pa.strip_descriptor, pb.strip_descriptor)
        && std::ptr::fn_addr_eq(pa.is_external_sdk, pb.is_external_sdk)
        && std::ptr::fn_addr_eq(pa.peel_logical_path, pb.peel_logical_path)
        && std::ptr::fn_addr_eq(pa.extra_record_keys, pb.extra_record_keys)
        && std::ptr::fn_addr_eq(
            pa.internal_bundle_lookup_keys,
            pb.internal_bundle_lookup_keys,
        )
}

#[derive(Clone)]
struct SplitPlanOptionsFingerprint {
    active_ext: String,
    call_entry: bool,
    forensic: bool,
    has_sugar_extension: bool,
    split_policy: Option<SplitPathPolicy>,
    path_map_arc: Option<Arc<RecordPathMap>>,
    overlay_arc: Option<Arc<erek_ir::SymbolOverlay>>,
    suppress_static_classes: Vec<bool>,
}

impl SplitPlanOptionsFingerprint {
    fn of(module: &Module, opts: &EmitOptions) -> Self {
        let active_ext = active_split_ext(module, opts).to_string();
        let path_map_arc = opts.record_path_map.clone();
        let overlay_arc = if path_map_arc.is_none() {
            opts.active_overlay_arc().cloned()
        } else {
            None
        };
        let suppress_static_classes = if module.dialect == Dialect::StaticArkTS
            && let Some(ext) = opts.extension.as_deref()
        {
            (0..module.classes.len())
                .map(|i| ext.suppress_static_class(module, erek_ir::ClassId::new(i as u32)))
                .collect()
        } else {
            Vec::new()
        };
        Self {
            active_ext,
            call_entry: opts.call_entry,
            forensic: opts.is_forensic(),
            has_sugar_extension: opts.has_sugar_extension(),
            split_policy: opts.split_policy,
            path_map_arc,
            overlay_arc,
            suppress_static_classes,
        }
    }

    fn matches(&self, module: &Module, opts: &EmitOptions) -> bool {
        if !same_split_policy(self.split_policy, opts.split_policy)
            || active_split_ext(module, opts) != self.active_ext
            || opts.call_entry != self.call_entry
            || opts.is_forensic() != self.forensic
            || opts.has_sugar_extension() != self.has_sugar_extension
        {
            return false;
        }

        if module.dialect == Dialect::StaticArkTS {
            if let Some(ext) = opts.extension.as_deref() {
                if self.suppress_static_classes.len() != module.classes.len() {
                    return false;
                }
                for (i, &expected) in self.suppress_static_classes.iter().enumerate() {
                    if ext.suppress_static_class(module, erek_ir::ClassId::new(i as u32))
                        != expected
                    {
                        return false;
                    }
                }
            } else if !self.suppress_static_classes.is_empty() {
                return false;
            }
        } else if !self.suppress_static_classes.is_empty() {
            return false;
        }

        match (&opts.record_path_map, &self.path_map_arc) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                return Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref();
            }
            _ => return false,
        }

        match (opts.active_overlay_arc(), self.overlay_arc.as_ref()) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                Arc::ptr_eq(a, b)
                    || (a.covered_classes() == b.covered_classes()
                        && a.exact_record_paths() == b.exact_record_paths()
                        && a.record_segment_fallbacks() == b.record_segment_fallbacks())
            }
            (Some(a), None) => overlay_split_tables_empty(a),
            (None, Some(b)) => overlay_split_tables_empty(b),
        }
    }

    fn fingerprint_approx_heap_bytes(&self) -> u64 {
        string_heap_bytes(&self.active_ext)
            .saturating_add(vec_plain_heap_bytes(&self.suppress_static_classes))
    }
}

fn build_cached_static_name_tables(
    module: &Module,
    index: &DecompileIndex,
    split_plan: &CachedSplitPlan,
    options: &EmitOptions,
) -> (Option<Arc<StaticNameTable>>, Option<Arc<StaticNameTable>>) {
    if module.dialect == Dialect::StaticArkTS {
        let direct_fields = match split_plan {
            CachedSplitPlan::Static(p) => Some(p.direct_fields()),
            CachedSplitPlan::Dynamic(_) => None,
        };
        let (unit_classes, single) =
            build_single_static_name_table_with_classes(module, index, direct_fields, options);
        let split = match split_plan {
            CachedSplitPlan::Static(p)
                if p.single_unit_classes() == Some(unit_classes.as_slice()) =>
            {
                Arc::clone(&single)
            }
            CachedSplitPlan::Static(p) => build_split_static_name_table(module, index, p, options),
            CachedSplitPlan::Dynamic(_) => Arc::clone(&single),
        };
        return (Some(single), Some(split));
    }
    if StaticNameTable::module_has_any_static_func(module) {
        let table = Arc::new(StaticNameTable::build(
            module,
            Some(&index.static_lambdas),
            options.active_overlay(),
            None,
            options.is_forensic(),
            StaticGlobalGrouping::PerClass,
        ));
        return (Some(Arc::clone(&table)), Some(table));
    }
    (None, None)
}

/// Snapshot-reusable, `Send + Sync` decompilation index and split planner for an
/// immutable [`Module`] (`#148`).
///
/// Built once via [`PreparedDecompile::from_arc`] (or [`PreparedDecompile::new`]
/// from a borrowed `&Module`), `PreparedDecompile` caches the module-wide
/// [`DecompileIndex`] (constant `MethodRef` table, lexical seed chains,
/// per-record ES module slot environments, static closure-class plans, and
/// orphan scope tables), per-function instruction weights, legalized static
/// symbol tables, and the lightweight [`PlannedSplitFile`] layout without
/// keeping [`PreparedFunc`] statement/expression ASTs resident in memory.
///
/// When constructed via [`Self::from_arc`], `PreparedDecompile` pins the shared
/// immutable `Arc<Module>` allocation so subsequent queries and
/// [`Self::replan_split`] calls against `&*module` verify snapshot identity in
/// `O(1)` pointer comparison (replanning dynamic split views in
/// `O(|classes| + |functions|)` and static split views in
/// `O(|classes| + |functions|)` without rebuilding [`DecompileIndex`] or
/// re-hashing [`Module`] arenas), while preserving identical
/// [`Self::split_plan`] entry counts, ordering, [`PlannedSplitFile::class_id`],
/// and [`PlannedSplitFile::kind`] handles across overlay swaps. Snapshots built
/// from a borrowed `&Module` via [`Self::new`] verify snapshot identity via a
/// 128-bit deterministic non-cryptographic whole-module content fingerprint.
///
/// Concurrent callers (IDE navigation, multi-view UI panes, Tauri/MCP servers,
/// or Python bindings) can share `&PreparedDecompile` across threads to render
/// individual functions ([`Self::decompile_function`]), individual split records
/// ([`Self::decompile_split_entry`]), or the full module
/// ([`Self::try_decompile_module`] / [`Self::try_decompile_split`]) on demand
/// using fresh per-call [`Emitter`] state. If a caller passes a distinct or
/// mutated [`Module`], query methods transparently build a temporary
/// `PreparedDecompile` for `module` rather than indexing stale IDs.
pub struct PreparedDecompile {
    pinned_module: Option<Arc<Module>>,
    module_fp: ModuleFingerprint,
    index: Arc<DecompileIndex>,
    consumed: Arc<BTreeSet<FuncId>>,
    inst_weights: Arc<[u32]>,
    split_plan: CachedSplitPlan,
    plan_fingerprint: SplitPlanOptionsFingerprint,
    static_names_overlay: Option<Arc<erek_ir::SymbolOverlay>>,
    single_static_names: Option<Arc<StaticNameTable>>,
    split_static_names: Option<Arc<StaticNameTable>>,
    owns_single_static_names: bool,
    owns_split_static_names: bool,
    ext_scan_owner: Option<Arc<dyn DecompileExtension>>,
    ext_scan_overlay: Option<Arc<erek_ir::SymbolOverlay>>,
    ext_module_scan: Option<Arc<dyn std::any::Any + Send + Sync>>,
    owns_ext_scan: bool,
}

impl std::fmt::Debug for PreparedDecompile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedDecompile")
            .field("has_pinned_module", &self.pinned_module.is_some())
            .field("module_fp", &self.module_fp)
            .field("consumed_functions", &self.consumed.len())
            .field("tracked_functions", &self.inst_weights.len())
            .field("split_plan_len", &self.split_plan().len())
            .finish_non_exhaustive()
    }
}

impl PreparedDecompile {
    fn build_inner(
        pinned_module: Option<Arc<Module>>,
        module: &Module,
        options: &EmitOptions,
    ) -> Self {
        let module_fp = ModuleFingerprint::of(module);
        let index = Arc::new(DecompileIndex::build_unified(module));
        let inst_weights: Arc<[u32]> = Arc::from(precompute_func_inst_weights(module));
        let consumed = Arc::new(if module.dialect == Dialect::StaticArkTS {
            BTreeSet::new()
        } else {
            consumed_functions_cached(module, &index.const_method_refs)
        });
        let split_plan = if module.dialect == Dialect::StaticArkTS {
            CachedSplitPlan::Static(Box::new(build_static_split_plan(module, &index, options)))
        } else {
            CachedSplitPlan::Dynamic(Box::new(build_dynamic_split_plan_with_consumed(
                module,
                &index,
                Some(&consumed),
                options,
            )))
        };
        let plan_fingerprint = SplitPlanOptionsFingerprint::of(module, options);
        let static_names_overlay = options.active_overlay_arc().cloned();
        let (single_static_names, split_static_names) =
            build_cached_static_name_tables(module, &index, &split_plan, options);
        let owns_single_static_names = single_static_names.is_some();
        let owns_split_static_names = split_static_names.is_some();
        let ext_scan_owner = options.unwrapped_sugar_extension();
        let ext_scan_overlay = if ext_scan_owner.is_some() {
            options.active_overlay_arc().cloned()
        } else {
            None
        };
        let ext_module_scan = compute_extension_module_scan(module, options);
        let owns_ext_scan = ext_module_scan.is_some();
        Self {
            pinned_module,
            module_fp,
            index,
            consumed,
            inst_weights,
            split_plan,
            plan_fingerprint,
            static_names_overlay,
            single_static_names,
            split_static_names,
            owns_single_static_names,
            owns_split_static_names,
            ext_scan_owner,
            ext_scan_overlay,
            ext_module_scan,
            owns_ext_scan,
        }
    }

    /// Precompute the reusable module-wide decompilation index and lightweight
    /// `--split-modules` file plan for `module` under `options` without keeping
    /// per-function [`PreparedFunc`] ASTs resident.
    ///
    /// Note: `PreparedDecompile::new` validates subsequent `&Module` queries
    /// via a 128-bit deterministic content fingerprint (a non-cryptographic
    /// snapshot-change check). Prefer [`Self::from_arc`] when the caller
    /// already holds `Arc<Module>` so subsequent queries and
    /// [`Self::replan_split`] calls verify snapshot identity in `O(1)` pointer
    /// comparison instead of re-hashing [`Module`] arenas.
    #[must_use]
    pub fn new(module: &Module, options: &EmitOptions) -> Self {
        Self::build_inner(None, module, options)
    }

    /// Precompute the reusable module-wide decompilation index and lightweight
    /// `--split-modules` file plan for a shared `Arc<Module>`, pinning the
    /// immutable snapshot allocation so subsequent queries and
    /// [`Self::replan_split`] calls against `&*module` validate snapshot
    /// identity in `O(1)` pointer comparison without re-hashing [`Module`]
    /// arenas.
    #[must_use]
    pub fn from_arc(module: Arc<Module>, options: &EmitOptions) -> Self {
        let pinned = Arc::clone(&module);
        Self::build_inner(Some(pinned), &module, options)
    }

    /// Precompute and attach `extension.scan_module(module, overlay)` to this
    /// [`PreparedDecompile`] without altering its planned `--split-modules`
    /// file extensions or preamble policy.
    ///
    /// When `module` does not match the [`Module`] snapshot used to build
    /// `self`, clears any cached extension scan without attaching `module`'s
    /// scan so subsequent queries against `self`'s module compute a fresh scan
    /// rather than reusing mismatched metadata.
    #[must_use]
    pub fn with_extension_scan(
        mut self,
        module: &Module,
        extension: Arc<dyn DecompileExtension>,
        overlay: Option<&Arc<erek_ir::SymbolOverlay>>,
    ) -> Self {
        if !self.matches_module(module) {
            self.ext_scan_owner = None;
            self.ext_scan_overlay = None;
            self.ext_module_scan = None;
            self.owns_ext_scan = false;
            return self;
        }
        let mut unwrapped = Some(extension);
        while let Some(inner_opt) = unwrapped
            .as_deref()
            .and_then(DecompileExtension::unwrap_forensic_inner)
        {
            unwrapped = inner_opt;
        }
        let owner = unwrapped.filter(|e| e.is_sugar_extension());
        let active_ov_arc = overlay.filter(|ov| !ov.is_empty());
        if let Some(ext) = owner {
            self.ext_module_scan = ext.scan_module(module, active_ov_arc.map(Arc::as_ref));
            self.ext_scan_owner = Some(ext);
            self.ext_scan_overlay = active_ov_arc.cloned();
            self.owns_ext_scan = self.ext_module_scan.is_some();
        } else {
            self.ext_scan_owner = None;
            self.ext_scan_overlay = None;
            self.ext_module_scan = None;
            self.owns_ext_scan = false;
        }
        self
    }

    #[inline]
    fn matches_module(&self, module: &Module) -> bool {
        if self
            .pinned_module
            .as_deref()
            .is_some_and(|pinned| std::ptr::eq(pinned, module))
        {
            return true;
        }
        ModuleFingerprint::of(module) == self.module_fp
    }

    fn matches_cached_static_names(&self, module: &Module, opts: &EmitOptions) -> bool {
        if opts.is_forensic() != self.plan_fingerprint.forensic {
            return false;
        }
        if module.dialect == Dialect::StaticArkTS {
            if let Some(ext) = opts.extension.as_deref() {
                if self.plan_fingerprint.suppress_static_classes.len() != module.classes.len() {
                    return false;
                }
                for (i, &expected) in self
                    .plan_fingerprint
                    .suppress_static_classes
                    .iter()
                    .enumerate()
                {
                    if ext.suppress_static_class(module, erek_ir::ClassId::new(i as u32))
                        != expected
                    {
                        return false;
                    }
                }
            } else if !self.plan_fingerprint.suppress_static_classes.is_empty() {
                return false;
            }
        }
        match (
            opts.active_overlay_arc(),
            self.static_names_overlay.as_ref(),
        ) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref(),
            _ => false,
        }
    }

    fn matches_cached_ext_scan(&self, opts: &EmitOptions) -> bool {
        let cur_owner = opts.unwrapped_sugar_extension();
        match (&cur_owner, &self.ext_scan_owner) {
            (None, None) => return true,
            (Some(a), Some(b)) if Arc::ptr_eq(a, b) => {}
            _ => return false,
        }
        match (opts.active_overlay_arc(), self.ext_scan_overlay.as_ref()) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a.as_ref() == b.as_ref(),
            _ => false,
        }
    }

    fn resolve_ext_scan(
        &self,
        module: &Module,
        opts: &EmitOptions,
    ) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        opts.unwrapped_sugar_extension()?;
        if self.matches_cached_ext_scan(opts) {
            self.ext_module_scan.clone()
        } else {
            compute_extension_module_scan(module, opts)
        }
    }

    /// Derive a new `PreparedDecompile` for `options` that shares this
    /// snapshot's underlying `Arc`-backed [`DecompileIndex`], consumed-function
    /// set, and instruction weights in `O(1)` while rebuilding only the
    /// lightweight `--split-modules` file plan (and any overlay-dependent static
    /// symbol table; `#148`).
    ///
    /// If `module` does not match the snapshot used to build `self`, falls back
    /// cleanly to [`Self::new`]`(module, options)`.
    ///
    /// ### Overlay Entry-Index Stability
    ///
    /// Across [`EmitOptions::symbol_overlay`] (and
    /// [`EmitOptions::record_path_map`]) changes on the same `module` (with all
    /// other split-planning flags held equal), [`Self::split_plan`]`().len()`,
    /// entry ordering, [`PlannedSplitFile::class_id`], and
    /// [`PlannedSplitFile::kind`] are strictly invariant — only
    /// [`PlannedSplitFile::rel_path`] changes — guaranteeing that `entry_index`
    /// handles into [`Self::decompile_split_entry`] remain stable across display
    /// overlay swaps.
    #[must_use]
    pub fn replan_split(&self, module: &Module, options: &EmitOptions) -> Self {
        if !self.matches_module(module) {
            return Self::new(module, options);
        }
        let pinned_module = self
            .pinned_module
            .as_ref()
            .filter(|p| std::ptr::eq(p.as_ref(), module))
            .cloned();
        let index = Arc::clone(&self.index);
        let consumed = Arc::clone(&self.consumed);
        let inst_weights = Arc::clone(&self.inst_weights);
        let split_plan = if module.dialect == Dialect::StaticArkTS {
            let prev_fields = match &self.split_plan {
                CachedSplitPlan::Static(prev) => Some(prev.direct_fields()),
                CachedSplitPlan::Dynamic(_) => None,
            };
            CachedSplitPlan::Static(Box::new(build_static_split_plan_with_fields(
                module,
                &index,
                prev_fields,
                options,
            )))
        } else {
            CachedSplitPlan::Dynamic(Box::new(build_dynamic_split_plan_with_consumed(
                module,
                &index,
                Some(&consumed),
                options,
            )))
        };
        let can_reuse_single_static = self.matches_cached_static_names(module, options);
        let can_reuse_split_static = can_reuse_single_static
            && same_split_policy(self.plan_fingerprint.split_policy, options.split_policy);
        let (
            single_static_names,
            split_static_names,
            owns_single_static_names,
            owns_split_static_names,
        ) = if can_reuse_split_static {
            (
                self.single_static_names.clone(),
                self.split_static_names.clone(),
                false,
                false,
            )
        } else if can_reuse_single_static && module.dialect == Dialect::StaticArkTS {
            let (split_sn, owns_split) = match &split_plan {
                CachedSplitPlan::Static(p) => (
                    Some(build_split_static_name_table(module, &index, p, options)),
                    true,
                ),
                CachedSplitPlan::Dynamic(_) => (self.single_static_names.clone(), false),
            };
            (
                self.single_static_names.clone(),
                split_sn,
                false,
                owns_split,
            )
        } else {
            let (single_sn, split_sn) =
                build_cached_static_name_tables(module, &index, &split_plan, options);
            let owns_single = single_sn.is_some();
            let owns_split = split_sn.is_some();
            (single_sn, split_sn, owns_single, owns_split)
        };
        let plan_fingerprint = SplitPlanOptionsFingerprint::of(module, options);
        let static_names_overlay = options.active_overlay_arc().cloned();
        let ext_scan_owner = options.unwrapped_sugar_extension();
        let ext_scan_overlay = if ext_scan_owner.is_some() {
            options.active_overlay_arc().cloned()
        } else {
            None
        };
        let reused_ext_scan = self.matches_cached_ext_scan(options);
        let (ext_module_scan, owns_ext_scan) = if reused_ext_scan {
            (self.ext_module_scan.clone(), false)
        } else {
            let scan = compute_extension_module_scan(module, options);
            let owns = scan.is_some();
            (scan, owns)
        };
        Self {
            pinned_module,
            module_fp: self.module_fp,
            index,
            consumed,
            inst_weights,
            split_plan,
            plan_fingerprint,
            static_names_overlay,
            single_static_names,
            split_static_names,
            owns_single_static_names,
            owns_split_static_names,
            ext_scan_owner,
            ext_scan_overlay,
            ext_module_scan,
            owns_ext_scan,
        }
    }

    #[inline]
    fn active_for<'a>(
        &'a self,
        module: &Module,
        options: &EmitOptions,
        fallback: &'a mut Option<Self>,
    ) -> &'a Self {
        if self.matches_module(module) {
            self
        } else {
            fallback.insert(Self::new(module, options))
        }
    }

    #[inline]
    fn is_same_split_plan(&self, module: &Module, options: &EmitOptions) -> bool {
        self.plan_fingerprint.matches(module, options)
    }

    /// Borrow the planned `--split-modules` output file table computed from the
    /// [`EmitOptions`] passed to [`Self::new`], [`Self::from_arc`], or
    /// [`Self::replan_split`].
    ///
    /// Across [`EmitOptions::symbol_overlay`] (and
    /// [`EmitOptions::record_path_map`]) changes on the same [`Module`] (with
    /// other split-planning options unchanged), `split_plan().len()`, entry
    /// ordering, [`PlannedSplitFile::class_id`], and [`PlannedSplitFile::kind`]
    /// are invariant — only [`PlannedSplitFile::rel_path`] changes — so
    /// `entry_index` handles passed to [`Self::decompile_split_entry`] stay
    /// stable across display overlay swaps.
    #[inline]
    #[must_use]
    pub fn split_plan(&self) -> &[PlannedSplitFile] {
        match &self.split_plan {
            CachedSplitPlan::Dynamic(plan) => &plan.planned_public,
            CachedSplitPlan::Static(plan) => &plan.planned,
        }
    }

    /// Estimate the total heap memory footprint (in bytes) of this
    /// `PreparedDecompile`'s own index and plan tables (shared module-wide
    /// [`DecompileIndex`], consumed function table, instruction weights, cached
    /// static name tables, and cached split plan) using 32-bit-safe `u64`
    /// saturating arithmetic (`#148`).
    ///
    /// Reports the current live footprint at call time, including any populated
    /// entries of the bounded two-generation subtype reachability cache (`<= 4 MiB`
    /// tracked accounting budget per module). Does **not** include the caller's shared
    /// `Arc<Module>` arena bytes when constructed via [`Self::from_arc`]. When
    /// accounting for derived overlay views created via [`Self::replan_split`]
    /// that share the same `Arc`-backed index, use
    /// [`Self::split_plan_approx_heap_bytes`] to measure each derived view's
    /// incremental split-plan footprint without double-counting the shared index.
    fn cached_plan_approx_heap_bytes(&self, include_unowned: bool) -> u64 {
        let count_single = self.single_static_names.is_some()
            && (include_unowned || self.owns_single_static_names);
        let count_split =
            self.split_static_names.is_some() && (include_unowned || self.owns_split_static_names);
        let mut static_names_bytes = 0u64;
        if count_single && let Some(single) = &self.single_static_names {
            static_names_bytes = static_names_bytes
                .saturating_add(arc_box_heap_bytes::<StaticNameTable>())
                .saturating_add(single.base_approx_heap_bytes());
        }
        if count_split && let Some(split) = &self.split_static_names {
            let same_arc = count_single
                && self
                    .single_static_names
                    .as_ref()
                    .is_some_and(|s| Arc::ptr_eq(s, split));
            if !same_arc {
                static_names_bytes =
                    static_names_bytes.saturating_add(arc_box_heap_bytes::<StaticNameTable>());
                let base_already_owned = self
                    .single_static_names
                    .as_ref()
                    .is_some_and(|s| s.shares_base_with(split))
                    && (count_single || (!include_unowned && !self.owns_single_static_names));
                if !base_already_owned {
                    static_names_bytes =
                        static_names_bytes.saturating_add(split.base_approx_heap_bytes());
                }
            }
        }
        let ext_scan_bytes = if include_unowned || self.owns_ext_scan {
            match (&self.ext_scan_owner, &self.ext_module_scan) {
                (Some(ext), Some(scan)) => ext.scan_approx_heap_bytes(scan.as_ref()),
                _ => 0,
            }
        } else {
            0
        };
        self.split_plan
            .plan_approx_heap_bytes()
            .saturating_add(self.plan_fingerprint.fingerprint_approx_heap_bytes())
            .saturating_add(static_names_bytes)
            .saturating_add(ext_scan_bytes)
    }

    /// Estimate the total heap memory footprint (in bytes) of this snapshot's
    /// owned and `Arc`-referenced precomputed tables (excluding any caller-owned
    /// `Arc<Module>` allocation) using 32-bit-safe `u64` saturating arithmetic
    /// (`#148`).
    #[must_use]
    pub fn approx_heap_bytes(&self) -> u64 {
        let shared_index_bytes = arc_box_heap_bytes::<DecompileIndex>()
            .saturating_add(self.index.index_approx_heap_bytes())
            .saturating_add(arc_box_heap_bytes::<BTreeSet<FuncId>>())
            .saturating_add(btreeset_heap_bytes(&self.consumed, |_| 0))
            .saturating_add(arc_slice_heap_bytes::<u32>(self.inst_weights.len()));
        shared_index_bytes.saturating_add(self.cached_plan_approx_heap_bytes(true))
    }

    /// Estimate the incremental heap memory footprint (in bytes) of this
    /// snapshot's cached `--split-modules` plan and newly-owned overlay-dependent
    /// static name or extension scan tables (excluding `Arc`-shared tables cloned
    /// from a parent snapshot via [`Self::replan_split`], the module-wide
    /// [`DecompileIndex`], consumed-function set, instruction weights, and caller
    /// `Arc<Module>`) using 32-bit-safe `u64` saturating arithmetic (`#148`).
    #[must_use]
    pub fn split_plan_approx_heap_bytes(&self) -> u64 {
        self.cached_plan_approx_heap_bytes(false)
    }

    /// Return the total persistent inheritance-scope arena nodes allocated across
    /// distinct cached [`StaticNameTable`] bases built while legalizing
    /// `Dialect::StaticArkTS` class hierarchies for this snapshot (`0` when no
    /// static name table was built).
    #[doc(hidden)]
    #[must_use]
    pub fn static_inheritance_arena_nodes(&self) -> usize {
        let mut nodes = 0usize;
        if let Some(single) = &self.single_static_names {
            nodes = nodes.saturating_add(single.inheritance_arena_nodes());
        }
        if let Some(split) = &self.split_static_names {
            let shares_base = self
                .single_static_names
                .as_ref()
                .is_some_and(|s| s.shares_base_with(split));
            if !shares_base {
                nodes = nodes.saturating_add(split.inheritance_arena_nodes());
            }
        }
        nodes
    }

    /// Render a single `func` (and any inline closures or class constructors /
    /// methods it transitively owns) on demand using fresh [`Emitter`] state,
    /// capturing [`crate::SourceAnchor`]s when [`EmitOptions::capture_anchors`]
    /// is `true`.
    pub fn decompile_function(
        &self,
        module: &Module,
        func: FuncId,
        options: &EmitOptions,
    ) -> Result<DecompiledModule, AnchorOverflowError> {
        let mut fallback = None;
        let active = self.active_for(module, options, &mut fallback);
        let matches_static = active.matches_cached_static_names(module, options);
        if module.dialect == Dialect::StaticArkTS {
            let ext_scan = active.resolve_ext_scan(module, options);
            let owned_sn;
            let sn = if matches_static && let Some(cached) = active.single_static_names.as_ref() {
                cached
            } else {
                let pre_fields = match &active.split_plan {
                    CachedSplitPlan::Static(p) => Some(p.direct_fields()),
                    CachedSplitPlan::Dynamic(_) => None,
                };
                owned_sn =
                    build_single_static_name_table(module, &active.index, pre_fields, options);
                &owned_sn
            };
            return decompile_static_single_function_with_names(
                module,
                &active.index,
                Some(sn),
                ext_scan.as_ref(),
                func,
                options,
            );
        }
        let ext_scan = active
            .matches_cached_ext_scan(options)
            .then(|| active.ext_module_scan.clone())
            .flatten();
        if module.func(func).is_none() {
            return Ok(DecompiledModule {
                text: String::new(),
                stats: super::DecompileStats::default(),
                anchors: Vec::new(),
            });
        }

        let owned_mixed_sn: Option<Arc<StaticNameTable>> =
            if !matches_static && active.single_static_names.is_some() {
                Some(Arc::new(StaticNameTable::build(
                    module,
                    Some(&active.index.static_lambdas),
                    options.active_overlay(),
                    None,
                    options.is_forensic(),
                    StaticGlobalGrouping::PerClass,
                )))
            } else {
                None
            };
        let eff_sn_arc: Option<&Arc<StaticNameTable>> = if matches_static {
            active.single_static_names.as_ref()
        } else {
            owned_mixed_sn.as_ref()
        };
        let eff_sn = eff_sn_arc.map(Arc::as_ref);

        let mut visited = BTreeSet::new();
        let mut weight = 0usize;
        let _ = try_extend_batch_funcs_cached(
            module,
            &active.index.const_method_refs,
            &active.inst_weights,
            &[func],
            &mut visited,
            &mut weight,
            None,
        );
        let batch_vec: Vec<FuncId> = visited.into_iter().collect();
        let mut prepared_map: BTreeMap<FuncId, PreparedFunc> = if batch_vec.len() <= 1 {
            batch_vec
                .into_iter()
                .map(|fid| {
                    let top_level = fid == func;
                    (
                        fid,
                        prepare_func_ex_with_static_names(
                            module,
                            Some(&active.index),
                            fid,
                            top_level,
                            options,
                            eff_sn,
                            Some(false),
                        ),
                    )
                })
                .collect()
        } else {
            batch_vec
                .into_par_iter()
                .map(|fid| {
                    let top_level = fid == func;
                    (
                        fid,
                        prepare_func_ex_with_static_names(
                            module,
                            Some(&active.index),
                            fid,
                            top_level,
                            options,
                            eff_sn,
                            Some(false),
                        ),
                    )
                })
                .collect()
        };

        folds::desugar_hbc_v1_coroutines(module, Some(&active.index), &mut prepared_map);
        folds::desugar_lexical_this_and_new_target(
            module,
            Some(&active.index),
            &active.index.const_method_refs,
            &mut prepared_map,
        );

        let mut em = Emitter::new_internal(module, Some(&active.index), options, module.dialect);
        em.static_names = eff_sn_arc.cloned();
        em.ext_module_scan = ext_scan;
        em.split_mode_override = Some(false);
        if options.ts || options.has_sugar_extension() {
            em.ts_enums = crate::ts_enum::desugar_ts_enums_in_batch(
                module,
                Some(&active.index.desugar_summary),
                &active.index.const_method_refs,
                &mut prepared_map,
            );
        }
        run_batch_extension_hooks(
            module,
            options,
            em.ext_module_scan.as_deref(),
            &prepared_map,
            &mut em.ext_func_memo,
            &mut em.ext_plans,
        );
        em.prepared = prepared_map;

        let mut text = String::new();
        em.run_extension_precompute(func);
        let is_module_init = module.func(func).is_some_and(|fd| {
            fd.role.is_module_init() || sym_str(module, fd.name) == "func_main_0"
        });
        if !(!options.call_entry
            && is_module_init
            && options.has_sugar_extension()
            && em.try_emit_extension_module_init(func, &mut text))
        {
            let _ = em.emit_top_level_function(func, &mut text);
        }
        em.sugar_components.clear();
        em.prepared.clear();
        em.ext_plans.clear();

        let anchors = crate::anchor::finalize_anchors(
            text.len(),
            options.capture_anchors,
            em.anchor_overflow,
            em.anchors,
        )?;
        Ok(DecompiledModule {
            text,
            stats: em.stats,
            anchors,
        })
    }

    /// Render a single [`SplitFile`] (`entry_index` into [`Self::split_plan`])
    /// on demand using fresh [`Emitter`] state, returning `Ok(None)` when
    /// `entry_index >= self.split_plan().len()`.
    pub fn decompile_split_entry(
        &self,
        module: &Module,
        entry_index: usize,
        options: &EmitOptions,
    ) -> Result<Option<SplitFile>, AnchorOverflowError> {
        let mut fallback = None;
        let active = self.active_for(module, options, &mut fallback);
        let same_plan = active.is_same_split_plan(module, options);
        let matches_static = active.matches_cached_static_names(module, options);
        let ext_scan = active.resolve_ext_scan(module, options);
        match &active.split_plan {
            CachedSplitPlan::Static(cached) => {
                let owned_plan;
                let plan = if same_plan {
                    cached.as_ref()
                } else {
                    owned_plan = build_static_split_plan_with_fields(
                        module,
                        &active.index,
                        Some(cached.direct_fields()),
                        options,
                    );
                    &owned_plan
                };
                if entry_index >= plan.planned.len() {
                    return Ok(None);
                }
                let owned_sn;
                let sn = if matches_static
                    && same_split_policy(active.plan_fingerprint.split_policy, options.split_policy)
                    && let Some(cached_sn) = active.split_static_names.as_ref()
                {
                    cached_sn
                } else {
                    owned_sn = build_split_static_name_table(module, &active.index, plan, options);
                    &owned_sn
                };
                render_static_split_entry_with_names(
                    module,
                    &active.index,
                    plan,
                    sn,
                    ext_scan.as_ref(),
                    entry_index,
                    options,
                    BatchLimits::default(),
                )
            }
            CachedSplitPlan::Dynamic(cached) => {
                let owned_plan;
                let plan = if same_plan {
                    cached.as_ref()
                } else {
                    owned_plan = build_dynamic_split_plan_with_consumed(
                        module,
                        &active.index,
                        Some(&active.consumed),
                        options,
                    );
                    &owned_plan
                };
                let pre_sn = matches_static
                    .then_some(active.split_static_names.as_ref())
                    .flatten();
                render_dynamic_split_entry(
                    module,
                    &active.index,
                    &active.inst_weights,
                    plan,
                    pre_sn,
                    ext_scan.as_ref(),
                    entry_index,
                    options,
                    BatchLimits::default(),
                )
            }
        }
    }

    /// Fallibly decompile `module` as a single file, reusing this snapshot's
    /// precomputed [`DecompileIndex`] and instruction weights.
    pub fn try_decompile_module(
        &self,
        module: &Module,
        options: &EmitOptions,
    ) -> Result<DecompiledModule, AnchorOverflowError> {
        let mut fallback = None;
        let active = self.active_for(module, options, &mut fallback);
        let pre_sn = active
            .matches_cached_static_names(module, options)
            .then_some(active.single_static_names.as_ref())
            .flatten();
        let ext_scan = active.resolve_ext_scan(module, options);
        try_decompile_module_with_prebuilt(
            module,
            options,
            Some(PrebuiltModuleTables {
                index: &active.index,
                consumed: &active.consumed,
                inst_weights: &active.inst_weights,
                static_names: pre_sn,
                ext_scan: ext_scan.as_ref(),
            }),
            BatchLimits::default(),
        )
    }

    /// Fallibly decompile `module` into its `--split-modules` directory tree,
    /// reusing this snapshot's precomputed [`DecompileIndex`] and split plan.
    pub fn try_decompile_split(
        &self,
        module: &Module,
        options: &EmitOptions,
    ) -> Result<SplitDecompiledModule, AnchorOverflowError> {
        let mut fallback = None;
        let active = self.active_for(module, options, &mut fallback);
        let same_plan = active.is_same_split_plan(module, options);
        let (dyn_plan, st_plan) = match (&active.split_plan, same_plan) {
            (CachedSplitPlan::Dynamic(p), true) => (Some(p.as_ref()), None),
            (CachedSplitPlan::Static(p), true) => (None, Some(p.as_ref())),
            _ => (None, None),
        };
        let pre_sn = (active.matches_cached_static_names(module, options)
            && same_split_policy(active.plan_fingerprint.split_policy, options.split_policy))
        .then_some(active.split_static_names.as_ref())
        .flatten();
        let ext_scan = active.resolve_ext_scan(module, options);
        try_decompile_module_split_with_prebuilt(
            module,
            options,
            Some(&active.index),
            Some(&active.inst_weights),
            dyn_plan,
            st_plan,
            pre_sn,
            ext_scan.as_ref(),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use erek_ir::SymbolOverlay;
    use erek_ir::id::ClassId;
    use erek_ir::module::{ClassData, ClassRole, Module};
    use erek_ir::symbol::SymbolOverlayParts;

    use super::{EmitOptions, PreparedDecompile};
    use crate::split::RecordPathMap;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn prepared_decompile_is_send_and_sync() {
        assert_send_sync::<PreparedDecompile>();
    }

    #[test]
    fn replan_split_shares_arc_index_and_fast_paths_same_plan() {
        let mut m = Module::new();
        for desc in ["Lapp/x0/r0;", "Lapp/x0/r1;"] {
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.role = ClassRole::ModuleRecord;
            m.classes.push(cls);
        }
        // Attach a minimal method on each record class so split planning emits both.
        for ci in 0..2u32 {
            let cid = ClassId::new(ci);
            let f_sym = m.sym.intern("func_main_0");
            let fid = erek_ir::id::FuncId::new(m.functions.len() as u32);
            let mut fd = erek_ir::function::FunctionData::new(
                cid,
                f_sym,
                erek_ir::module::FunctionKind::Function,
            );
            fd.role = erek_ir::module::FuncRole::ModuleInit;
            let bid = erek_ir::id::BlockId::new(m.blocks.len() as u32);
            let mut blk = erek_ir::function::Block::default();
            let iid = erek_ir::id::InstId::new(m.insts.len() as u32);
            m.insts.push(erek_ir::function::Inst {
                op: erek_ir::op::Op::Return { value: None },
                result: None,
                block: bid,
                loc: None,
            });
            blk.insts.push(iid);
            m.blocks.push(blk);
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
        }

        let base_opts = EmitOptions::default();
        let base = PreparedDecompile::new(&m, &base_opts);
        assert!(base.is_same_split_plan(&m, &base_opts));
        assert!(base.split_plan_approx_heap_bytes() > 0);
        assert!(base.split_plan_approx_heap_bytes() < base.approx_heap_bytes());

        let make_overlay = || {
            Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
                covered_classes: vec![true, true],
                exact_record_paths: BTreeMap::from([(
                    "app/x0/r0".to_owned(),
                    "app/pages/Home.js".to_owned(),
                )]),
                record_segment_fallbacks: BTreeMap::from([
                    ("x0".to_owned(), "services".to_owned()),
                    ("r1".to_owned(), "Client".to_owned()),
                ]),
                ..SymbolOverlayParts::default()
            }))
        };

        let ov_a = make_overlay();
        let opts_ov_a = EmitOptions {
            symbol_overlay: Some(Arc::clone(&ov_a)),
            ..EmitOptions::default()
        };
        assert!(!base.is_same_split_plan(&m, &opts_ov_a));

        let replanned = base.replan_split(&m, &opts_ov_a);

        // `O(1)` Arc pointer sharing of `DecompileIndex`, `consumed`, and `inst_weights`:
        assert!(Arc::ptr_eq(&base.index, &replanned.index));
        assert!(Arc::ptr_eq(&base.consumed, &replanned.consumed));
        assert!(Arc::ptr_eq(&base.inst_weights, &replanned.inst_weights));

        // Shared-index footprint component is identical across `base` and `replanned`:
        assert!(replanned.split_plan_approx_heap_bytes() < replanned.approx_heap_bytes());
        assert_eq!(
            base.approx_heap_bytes() - base.split_plan_approx_heap_bytes(),
            replanned.approx_heap_bytes() - replanned.split_plan_approx_heap_bytes(),
        );

        // Fast-path `Arc::ptr_eq` hit on same `Arc<SymbolOverlay>`:
        assert!(replanned.is_same_split_plan(&m, &opts_ov_a));
        assert!(!replanned.is_same_split_plan(&m, &base_opts));

        // Value-equal distinct `Arc<SymbolOverlay>` also hits cached split plan:
        let ov_b = make_overlay();
        assert!(!Arc::ptr_eq(&ov_a, &ov_b));
        let opts_ov_b = EmitOptions {
            symbol_overlay: Some(ov_b),
            ..EmitOptions::default()
        };
        assert!(replanned.is_same_split_plan(&m, &opts_ov_b));

        // Same fast-path + distinct-Arc parity for `record_path_map`:
        let pm_a = Arc::new(RecordPathMap::from_symbol_overlay(&ov_a));
        let pm_b = Arc::new(RecordPathMap::from_symbol_overlay(&ov_a));
        assert!(!Arc::ptr_eq(&pm_a, &pm_b));
        let opts_pm_a = EmitOptions {
            record_path_map: Some(pm_a),
            ..EmitOptions::default()
        };
        let opts_pm_b = EmitOptions {
            record_path_map: Some(pm_b),
            ..EmitOptions::default()
        };
        let replanned_pm = base.replan_split(&m, &opts_pm_a);
        assert!(Arc::ptr_eq(&base.index, &replanned_pm.index));
        assert!(replanned_pm.is_same_split_plan(&m, &opts_pm_a));
        assert!(replanned_pm.is_same_split_plan(&m, &opts_pm_b));
    }

    fn strip_a(raw: &str) -> &str {
        raw.strip_prefix('L')
            .and_then(|s| s.strip_suffix(';'))
            .unwrap_or(raw)
    }

    fn strip_b(raw: &str) -> &str {
        raw.trim_matches('@')
    }

    fn is_sdk_a(raw: &str) -> bool {
        raw.starts_with("@sdk_a/")
    }

    fn is_sdk_b(raw: &str) -> bool {
        raw.starts_with("@sdk_b/")
    }

    fn peel_a(raw: &str) -> &str {
        raw.strip_prefix("bundle_a/").unwrap_or(raw)
    }

    fn peel_b(raw: &str) -> &str {
        raw.strip_prefix("bundle_b/").unwrap_or(raw)
    }

    fn extra_keys_a(rec: &str, out: &mut Vec<String>) {
        out.push(format!("a:{rec}"));
    }

    fn extra_keys_b(rec: &str, out: &mut Vec<String>) {
        out.push(format!("b:{rec}"));
    }

    fn lookup_a(spec: &str) -> Option<Vec<String>> {
        spec.strip_prefix("@a/").map(|rest| vec![rest.to_owned()])
    }

    fn lookup_b(spec: &str) -> Option<Vec<String>> {
        spec.strip_prefix("@b/").map(|rest| vec![rest.to_owned()])
    }

    #[test]
    fn custom_split_policy_hits_cached_split_plan_and_detects_policy_changes() {
        use super::same_split_policy;
        use crate::split::{SplitPathPolicy, decompile_module_split};

        const POLICY_A: SplitPathPolicy = SplitPathPolicy {
            strip_descriptor: strip_a,
            is_external_sdk: is_sdk_a,
            peel_logical_path: peel_a,
            extra_record_keys: extra_keys_a,
            internal_bundle_lookup_keys: lookup_a,
        };
        const POLICY_B: SplitPathPolicy = SplitPathPolicy {
            peel_logical_path: peel_b,
            ..POLICY_A
        };

        // Direct `same_split_policy` coverage across `None`, `STANDARD`, and all 5 hooks:
        assert!(same_split_policy(None, None));
        assert!(same_split_policy(None, Some(SplitPathPolicy::STANDARD)));
        assert!(same_split_policy(Some(SplitPathPolicy::STANDARD), None));
        assert!(same_split_policy(Some(POLICY_A), Some(POLICY_A)));
        assert!(!same_split_policy(Some(POLICY_A), None));
        assert!(!same_split_policy(None, Some(POLICY_A)));
        assert!(!same_split_policy(
            Some(POLICY_A),
            Some(SplitPathPolicy {
                strip_descriptor: strip_b,
                ..POLICY_A
            })
        ));
        assert!(!same_split_policy(
            Some(POLICY_A),
            Some(SplitPathPolicy {
                is_external_sdk: is_sdk_b,
                ..POLICY_A
            })
        ));
        assert!(!same_split_policy(Some(POLICY_A), Some(POLICY_B)));
        assert!(!same_split_policy(
            Some(POLICY_A),
            Some(SplitPathPolicy {
                extra_record_keys: extra_keys_b,
                ..POLICY_A
            })
        ));
        assert!(!same_split_policy(
            Some(POLICY_A),
            Some(SplitPathPolicy {
                internal_bundle_lookup_keys: lookup_b,
                ..POLICY_A
            })
        ));

        let mut m = Module::new();
        for desc in [
            "Lbundle_a/pages/Index;",
            "Lbundle_b/pages/Other;",
            "L@sdk_a/Stub;",
        ] {
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.role = ClassRole::ModuleRecord;
            let cid = ClassId::new(m.classes.len() as u32);
            m.classes.push(cls);

            let f_sym = m.sym.intern("func_main_0");
            let fid = erek_ir::id::FuncId::new(m.functions.len() as u32);
            let mut fd = erek_ir::function::FunctionData::new(
                cid,
                f_sym,
                erek_ir::module::FunctionKind::Function,
            );
            fd.role = erek_ir::module::FuncRole::ModuleInit;
            let bid = erek_ir::id::BlockId::new(m.blocks.len() as u32);
            let mut blk = erek_ir::function::Block::default();
            let iid = erek_ir::id::InstId::new(m.insts.len() as u32);
            m.insts.push(erek_ir::function::Inst {
                op: erek_ir::op::Op::Return { value: None },
                result: None,
                block: bid,
                loc: None,
            });
            blk.insts.push(iid);
            m.blocks.push(blk);
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
        }

        let opts_a = EmitOptions {
            split_policy: Some(POLICY_A),
            ..EmitOptions::default()
        };
        let opts_b = EmitOptions {
            split_policy: Some(POLICY_B),
            ..EmitOptions::default()
        };

        let prep_a = PreparedDecompile::new(&m, &opts_a);
        // Same custom `SplitPathPolicy` hits cached split plan in `O(1)`:
        assert!(prep_a.is_same_split_plan(&m, &opts_a));
        // Different `SplitPathPolicy` (or `None`) misses cache and rebuilds on demand:
        assert!(!prep_a.is_same_split_plan(&m, &opts_b));
        assert!(!prep_a.is_same_split_plan(&m, &EmitOptions::default()));

        // Under `POLICY_A`, `@sdk_a/Stub` is filtered out and `bundle_a/` is peeled:
        assert_eq!(
            prep_a
                .split_plan()
                .iter()
                .map(|p| p.rel_path.as_str())
                .collect::<Vec<_>>(),
            vec!["pages/Index.js", "bundle_b/pages/Other.js"]
        );
        let expected_a = decompile_module_split(&m, &opts_a);
        for (idx, expected) in expected_a.files.iter().enumerate() {
            let entry = prep_a
                .decompile_split_entry(&m, idx, &opts_a)
                .unwrap()
                .unwrap();
            assert_eq!(&entry, expected);
        }

        // Passing `opts_b` into `prep_a` rebuilds cleanly on mismatch, and
        // `replan_split` with `POLICY_A` + `SymbolOverlay` shares the `Arc` index
        // while keeping `is_same_split_plan` true for the custom policy + overlay!
        let expected_b = decompile_module_split(&m, &opts_b);
        for (idx, expected) in expected_b.files.iter().enumerate() {
            let entry = prep_a
                .decompile_split_entry(&m, idx, &opts_b)
                .unwrap()
                .unwrap();
            assert_eq!(&entry, expected);
        }

        let ov = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
            covered_classes: vec![true, true, false],
            record_segment_fallbacks: BTreeMap::from([("Index".to_owned(), "Home".to_owned())]),
            ..SymbolOverlayParts::default()
        }));
        let opts_a_ov = EmitOptions {
            split_policy: Some(POLICY_A),
            symbol_overlay: Some(ov),
            ..EmitOptions::default()
        };
        let replanned_a_ov = prep_a.replan_split(&m, &opts_a_ov);
        assert!(Arc::ptr_eq(&prep_a.index, &replanned_a_ov.index));
        assert!(replanned_a_ov.is_same_split_plan(&m, &opts_a_ov));
        assert_eq!(replanned_a_ov.split_plan()[0].rel_path, "pages/Home.js");
        let expected_a_ov = decompile_module_split(&m, &opts_a_ov);
        assert_eq!(
            replanned_a_ov
                .decompile_split_entry(&m, 0, &opts_a_ov)
                .unwrap()
                .unwrap(),
            expected_a_ov.files[0]
        );
    }

    #[test]
    fn module_fingerprint_detects_equal_dimension_symbol_function_and_op_mismatches() {
        use super::ModuleFingerprint;
        use crate::emit::decompile_module;
        use crate::split::decompile_module_split;
        use erek_ir::consts::Const;
        use erek_ir::function::{Block, FunctionData, Inst, Value, ValueDef};
        use erek_ir::id::{BlockId, FuncId, InstId, ValueId};
        use erek_ir::module::{ExportDecl, FuncRole, FunctionKind};
        use erek_ir::op::{BinOp, Op};
        use erek_ir::ty::Ty;

        let build_equal_dim_module =
            |rec_desc: &str, fn_name: &str, bin_op: BinOp, exp_name: &str| {
                let mut m = Module::new();
                let rec_sym = m.sym.intern(rec_desc);
                let mut cls = ClassData::new(rec_sym, rec_sym);
                cls.role = ClassRole::ModuleRecord;
                let cid = ClassId::new(0);
                m.classes.push(cls);

                let fn_sym = m.sym.intern(fn_name);
                let fid = FuncId::new(0);
                let mut fd = FunctionData::new(cid, fn_sym, FunctionKind::Function);
                fd.role = FuncRole::Normal;

                let bid = BlockId::new(0);
                let mut blk = Block::default();
                let mut params = Vec::new();
                for p in 0..4u16 {
                    let vid = ValueId::new(m.values.len() as u32);
                    m.values.push(Value {
                        def: ValueDef::Param(p),
                        ty: Ty::Any,
                    });
                    params.push(vid);
                }
                fd.params = params.clone();

                let k_cid = m.consts.push(Const::number(7.0));
                let iid_load = InstId::new(m.insts.len() as u32);
                let vid_load = ValueId::new(m.values.len() as u32);
                m.insts.push(Inst {
                    op: Op::LoadConst(k_cid),
                    result: Some(vid_load),
                    block: bid,
                    loc: None,
                });
                m.values.push(Value {
                    def: ValueDef::Inst(iid_load),
                    ty: Ty::Any,
                });
                blk.insts.push(iid_load);

                let iid_bin = InstId::new(m.insts.len() as u32);
                let vid_bin = ValueId::new(m.values.len() as u32);
                m.insts.push(Inst {
                    op: Op::BinaryOp {
                        op: bin_op,
                        lhs: params[3],
                        rhs: vid_load,
                    },
                    result: Some(vid_bin),
                    block: bid,
                    loc: None,
                });
                m.values.push(Value {
                    def: ValueDef::Inst(iid_bin),
                    ty: Ty::Any,
                });
                blk.insts.push(iid_bin);

                let iid_ret = InstId::new(m.insts.len() as u32);
                m.insts.push(Inst {
                    op: Op::Return {
                        value: Some(vid_bin),
                    },
                    result: None,
                    block: bid,
                    loc: None,
                });
                blk.insts.push(iid_ret);

                m.blocks.push(blk);
                fd.blocks.push(bid);
                m.functions.push(fd);
                m.classes[0].methods.push(fid);

                let exp_sym = m.sym.intern(exp_name);
                m.exports.push(ExportDecl::Local {
                    local_name: fn_sym,
                    export_name: exp_sym,
                });
                m
            };

        let m_alpha = build_equal_dim_module("Lpkg/alpha;", "fnAlpha", BinOp::Add, "outAlpha");
        let m_bravo = build_equal_dim_module("Lpkg/bravo;", "fnBravo", BinOp::Add, "outBravo");
        let m_op_diff = build_equal_dim_module("Lpkg/alpha;", "fnAlpha", BinOp::Sub, "outAlpha");

        // All three modules have strictly identical arena dimensions!
        assert_eq!(m_alpha.classes.len(), m_bravo.classes.len());
        assert_eq!(m_alpha.functions.len(), m_bravo.functions.len());
        assert_eq!(m_alpha.blocks.len(), m_bravo.blocks.len());
        assert_eq!(m_alpha.insts.len(), m_bravo.insts.len());
        assert_eq!(m_alpha.values.len(), m_bravo.values.len());
        assert_eq!(m_alpha.consts.len(), m_bravo.consts.len());
        assert_eq!(m_alpha.sym.len(), m_bravo.sym.len());
        assert_eq!(m_alpha.exports.len(), m_bravo.exports.len());

        let fp_alpha = ModuleFingerprint::of(&m_alpha);
        assert_eq!(fp_alpha, ModuleFingerprint::of(&m_alpha.clone()));
        assert_ne!(fp_alpha, ModuleFingerprint::of(&m_bravo));
        assert_ne!(fp_alpha, ModuleFingerprint::of(&m_op_diff));

        let opts = EmitOptions::default();
        let prep_alpha = PreparedDecompile::new(&m_alpha, &opts);
        assert_eq!(prep_alpha.split_plan()[0].rel_path, "pkg/alpha.js");

        // Passing equal-dimension `m_bravo` to `prep_alpha` must NOT reuse stale
        // `m_alpha` indexes or split paths.
        let fn_bravo = prep_alpha
            .decompile_function(&m_bravo, FuncId::new(0), &opts)
            .unwrap();
        assert!(
            fn_bravo.text.contains("function fnBravo(") && !fn_bravo.text.contains("fnAlpha"),
            "unexpected stale output:\n{}",
            fn_bravo.text
        );
        let mod_bravo = prep_alpha.try_decompile_module(&m_bravo, &opts).unwrap();
        assert_eq!(mod_bravo.text, decompile_module(&m_bravo, &opts).text);

        let entry_bravo = prep_alpha
            .decompile_split_entry(&m_bravo, 0, &opts)
            .unwrap()
            .unwrap();
        let expected_split_bravo = decompile_module_split(&m_bravo, &opts);
        assert_eq!(entry_bravo.rel_path, "pkg/bravo.js");
        assert_eq!(entry_bravo, expected_split_bravo.files[0]);

        let replanned_bravo = prep_alpha.replan_split(&m_bravo, &opts);
        assert_eq!(replanned_bravo.split_plan()[0].rel_path, "pkg/bravo.js");
    }

    #[test]
    fn module_fingerprint_detects_getenv_level_definemethod_length_and_immediate_scalars() {
        use super::ModuleFingerprint;
        use erek_ir::consts::Const;
        use erek_ir::function::{Block, FunctionData, Inst, Value, ValueDef};
        use erek_ir::id::{BlockId, FuncId, InstId, ValueId};
        use erek_ir::module::{FuncRole, FunctionKind};
        use erek_ir::op::Op;
        use erek_ir::ty::Ty;

        let build_module = |env_level: u16, method_len: u16, is_const: bool, gen_state: u8| {
            let mut m = Module::new();
            let rec_sym = m.sym.intern("Lpkg/fp;");
            let mut cls = ClassData::new(rec_sym, rec_sym);
            cls.role = ClassRole::ModuleRecord;
            let cid = ClassId::new(0);
            m.classes.push(cls);

            let g_sym = m.sym.intern("gRec");
            let meth_sym = m.sym.intern("methSlot");
            let fn_sym = m.sym.intern("fnFp");
            let fid = FuncId::new(0);
            let mut fd = FunctionData::new(cid, fn_sym, FunctionKind::Function);
            fd.role = FuncRole::Normal;

            let bid = BlockId::new(0);
            let mut blk = Block::default();
            let mut params = Vec::new();
            for p in 0..4u16 {
                let vid = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(p),
                    ty: Ty::Any,
                });
                params.push(vid);
            }
            fd.params = params.clone();

            let env_vid = ValueId::new(m.values.len() as u32);
            let env_iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op: Op::GetEnv {
                    env: erek_ir::EnvBase::Current,
                    level: env_level,
                },
                result: Some(env_vid),
                block: bid,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(env_iid),
                ty: Ty::Any,
            });
            blk.insts.push(env_iid);

            let _ = m.consts.push(Const::number(1.0));
            let dm_vid = ValueId::new(m.values.len() as u32);
            let dm_iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op: Op::DefineMethod {
                    object: params[3],
                    name: meth_sym,
                    func: env_vid,
                    length: method_len,
                },
                result: Some(dm_vid),
                block: bid,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(dm_iid),
                ty: Ty::Any,
            });
            blk.insts.push(dm_iid);

            let sgr_iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op: Op::StoreGlobalRecord {
                    name: g_sym,
                    value: dm_vid,
                    is_const,
                },
                result: None,
                block: bid,
                loc: None,
            });
            blk.insts.push(sgr_iid);

            let sgs_iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op: Op::SetGeneratorState {
                    genobj: params[3],
                    state: gen_state,
                },
                result: None,
                block: bid,
                loc: None,
            });
            blk.insts.push(sgs_iid);

            let ret_iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op: Op::Return {
                    value: Some(dm_vid),
                },
                result: None,
                block: bid,
                loc: None,
            });
            blk.insts.push(ret_iid);

            m.blocks.push(blk);
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[0].methods.push(fid);
            m
        };

        let base = build_module(0, 0, false, 0);
        let diff_level = build_module(1, 0, false, 0);
        let diff_len = build_module(0, 2, false, 0);
        let diff_const = build_module(0, 0, true, 0);
        let diff_state = build_module(0, 0, false, 3);

        for other in [&diff_level, &diff_len, &diff_const, &diff_state] {
            assert_eq!(base.classes.len(), other.classes.len());
            assert_eq!(base.functions.len(), other.functions.len());
            assert_eq!(base.blocks.len(), other.blocks.len());
            assert_eq!(base.insts.len(), other.insts.len());
            assert_eq!(base.values.len(), other.values.len());
            assert_eq!(base.consts.len(), other.consts.len());
            assert_eq!(base.sym.len(), other.sym.len());
        }

        let fp_base = ModuleFingerprint::of(&base);
        assert_eq!(fp_base, ModuleFingerprint::of(&base.clone()));
        assert_ne!(
            fp_base,
            ModuleFingerprint::of(&diff_level),
            "GetEnv.level mutation must alter ModuleFingerprint"
        );
        assert_ne!(
            fp_base,
            ModuleFingerprint::of(&diff_len),
            "DefineMethod.length mutation must alter ModuleFingerprint"
        );
        assert_ne!(
            fp_base,
            ModuleFingerprint::of(&diff_const),
            "StoreGlobalRecord.is_const mutation must alter ModuleFingerprint"
        );
        assert_ne!(
            fp_base,
            ModuleFingerprint::of(&diff_state),
            "SetGeneratorState.state mutation must alter ModuleFingerprint"
        );
    }

    #[test]
    fn prepared_decompile_from_arc_fast_path_and_cached_static_name_table() {
        use crate::emit::decompile_module;
        use crate::split::decompile_module_split;
        use erek_ir::consts::Const;
        use erek_ir::frame::FrameAbi;
        use erek_ir::function::{Block, DebugData, FunctionData, Inst, Value, ValueDef};
        use erek_ir::id::{BlockId, FuncId, InstId, ValueId};
        use erek_ir::module::{Dialect, FunctionKind, Modifiers, Signature, SourceLang};
        use erek_ir::op::Op;
        use erek_ir::symbol::{FunctionSymbolOverride, SymbolOverlayParts};
        use erek_ir::ty::{StaticTy, Ty};

        let mut m = Module::with_dialect(Dialect::StaticArkTS);
        for (desc, name) in [
            ("LpkgA/ETSGLOBAL;", "ETSGLOBAL"),
            ("LpkgB/ETSGLOBAL;", "ETSGLOBAL"),
        ] {
            let dsym = m.sym.intern(desc);
            let nsym = m.sym.intern(name);
            let mut cls = ClassData::new(dsym, nsym);
            cls.role = ClassRole::Global;
            cls.source_lang = SourceLang::ArkTS;
            cls.modifiers = Modifiers::PUBLIC;
            m.classes.push(cls);
        }

        let i32_ty = Ty::Static(StaticTy::I32);
        let add_fn = |m: &mut Module, cid: ClassId, name: &str, ret_const: i32| -> FuncId {
            let fsym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::with_dialect_and_modifiers(
                cid,
                fsym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                Modifiers::PUBLIC | Modifiers::STATIC,
            );
            fd.frame_abi = FrameAbi::for_static_arkts(true);
            fd.sig = Some(Signature {
                return_ty: Some(i32_ty.clone()),
                param_tys: vec![i32_ty.clone()],
            });
            let psym = m.sym.intern("x");
            fd.debug = Some(DebugData {
                param_names: vec![psym],
                ..DebugData::default()
            });
            let p_vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(0),
                ty: i32_ty.clone(),
            });
            fd.params.push(p_vid);
            let bid = BlockId::new(m.blocks.len() as u32);
            let mut blk = Block::default();
            let c_id = m.consts.push(Const::Int32(ret_const as u32));
            let c_vid = ValueId::new(m.values.len() as u32);
            let c_iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op: Op::LoadConst(c_id),
                result: Some(c_vid),
                block: bid,
                loc: None,
            });
            m.values.push(Value {
                def: ValueDef::Inst(c_iid),
                ty: i32_ty.clone(),
            });
            blk.insts.push(c_iid);
            let r_iid = InstId::new(m.insts.len() as u32);
            m.insts.push(Inst {
                op: Op::Return { value: Some(c_vid) },
                result: None,
                block: bid,
                loc: None,
            });
            blk.insts.push(r_iid);
            m.blocks.push(blk);
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            fid
        };

        let f_a = add_fn(&mut m, ClassId::new(0), "rawA", 11);
        let f_b = add_fn(&mut m, ClassId::new(1), "rawB", 22);
        let arc_m = Arc::new(m);

        let ov1 = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
            covered_classes: vec![true, true],
            functions: vec![
                FunctionSymbolOverride::new(None, Some("alphaFn".to_owned())),
                FunctionSymbolOverride::new(None, Some("bravoFn".to_owned())),
            ],
            ..SymbolOverlayParts::default()
        }));
        let ov2 = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
            covered_classes: vec![true, true],
            functions: vec![
                FunctionSymbolOverride::new(None, Some("renamedAlpha".to_owned())),
                FunctionSymbolOverride::new(None, Some("renamedBravo".to_owned())),
            ],
            ..SymbolOverlayParts::default()
        }));

        let opts1 = EmitOptions {
            symbol_overlay: Some(ov1),
            ..EmitOptions::default()
        };
        let opts2 = EmitOptions {
            symbol_overlay: Some(ov2),
            ..EmitOptions::default()
        };

        let prep_ref = PreparedDecompile::new(&arc_m, &opts1);
        let prep_arc = PreparedDecompile::from_arc(Arc::clone(&arc_m), &opts1);
        assert!(prep_ref.pinned_module.is_none());
        assert!(prep_arc.pinned_module.is_some());
        assert!(prep_arc.single_static_names.is_some());
        assert!(prep_arc.split_static_names.is_some());

        // `approx_heap_bytes` excludes the caller's `Arc<Module>` allocation:
        assert_eq!(prep_arc.approx_heap_bytes(), prep_ref.approx_heap_bytes());

        // O(1) pointer fast-path on `&arc_m` and content fallback on a deep clone:
        assert!(prep_arc.matches_module(&arc_m));
        let cloned_m = (*arc_m).clone();
        assert!(prep_arc.matches_module(&cloned_m));

        // `replan_split` preserves `pinned_module` when given `&arc_m`, shares
        // `Arc<DecompileIndex>`, and maintains invariant shared-index heap delta:
        let replanned_arc = prep_arc.replan_split(&arc_m, &opts2);
        assert!(replanned_arc.pinned_module.is_some());
        assert!(Arc::ptr_eq(&prep_arc.index, &replanned_arc.index));
        assert_eq!(
            prep_arc.approx_heap_bytes() - prep_arc.split_plan_approx_heap_bytes(),
            replanned_arc.approx_heap_bytes() - replanned_arc.split_plan_approx_heap_bytes(),
        );
        // `replan_split` on a different address (`&cloned_m`) clears `pinned_module`:
        let replanned_cloned = prep_arc.replan_split(&cloned_m, &opts2);
        assert!(replanned_cloned.pinned_module.is_none());

        // Cached `StaticNameTable` parity across single-function, module, and split entry:
        let fn_a1 = prep_arc.decompile_function(&arc_m, f_a, &opts1).unwrap();
        assert!(fn_a1.text.contains("export function alphaFn(x: int): int"));
        // Ad-hoc differing `opts2.symbol_overlay` builds a fresh one-off `StaticNameTable`:
        let fn_a2 = prep_arc.decompile_function(&arc_m, f_a, &opts2).unwrap();
        assert!(
            fn_a2
                .text
                .contains("export function renamedAlpha(x: int): int")
        );
        let fn_b2 = replanned_arc
            .decompile_function(&arc_m, f_b, &opts2)
            .unwrap();
        assert!(
            fn_b2
                .text
                .contains("export function renamedBravo(x: int): int")
        );

        assert_eq!(
            prep_arc.try_decompile_module(&arc_m, &opts1).unwrap().text,
            decompile_module(&arc_m, &opts1).text
        );
        let split_expected = decompile_module_split(&arc_m, &opts2);
        let split_got = replanned_arc.try_decompile_split(&arc_m, &opts2).unwrap();
        assert_eq!(split_got.files, split_expected.files);
        for (idx, exp) in split_expected.files.iter().enumerate() {
            let entry = replanned_arc
                .decompile_split_entry(&arc_m, idx, &opts2)
                .unwrap()
                .unwrap();
            assert_eq!(&entry, exp);
        }
    }

    #[test]
    fn replan_split_owns_accounting_and_with_extension_scan_prewarming() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct PrewarmScanPayload {
            tag: u64,
        }

        #[derive(Debug, Default)]
        struct CountingScanExt {
            scan_calls: AtomicUsize,
            saw_scan_in_analyze: AtomicUsize,
            analyze_calls: AtomicUsize,
        }

        impl super::super::DecompileExtension for CountingScanExt {
            fn default_split_ext(&self) -> Option<&'static str> {
                Some("extjs")
            }

            fn scan_module(
                &self,
                module: &Module,
                _overlay: Option<&SymbolOverlay>,
            ) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
                self.scan_calls.fetch_add(1, Ordering::Relaxed);
                Some(Arc::new(PrewarmScanPayload {
                    tag: module.functions.len() as u64,
                }))
            }

            fn scan_approx_heap_bytes(&self, scan: &(dyn std::any::Any + Send + Sync)) -> u64 {
                if scan.downcast_ref::<PrewarmScanPayload>().is_some() {
                    8192
                } else {
                    0
                }
            }

            fn analyze_func(
                &self,
                _module: &Module,
                scan: Option<&(dyn std::any::Any + Send + Sync)>,
                _func: erek_ir::id::FuncId,
                _pre: &super::super::PreparedFunc,
            ) -> u8 {
                self.analyze_calls.fetch_add(1, Ordering::Relaxed);
                if let Some(p) = scan.and_then(|s| s.downcast_ref::<PrewarmScanPayload>()) {
                    assert!(p.tag >= 1);
                    self.saw_scan_in_analyze.fetch_add(1, Ordering::Relaxed);
                    0x1
                } else {
                    0
                }
            }
        }

        let mut m = Module::new();
        for desc in ["Lpkg/prewarm_a;", "Lpkg/prewarm_b;"] {
            let sym = m.sym.intern(desc);
            let mut cls = ClassData::new(sym, sym);
            cls.role = ClassRole::ModuleRecord;
            let cid = ClassId::new(m.classes.len() as u32);
            m.classes.push(cls);

            let f_sym = m.sym.intern("func_main_0");
            let fid = erek_ir::id::FuncId::new(m.functions.len() as u32);
            let mut fd = erek_ir::function::FunctionData::new(
                cid,
                f_sym,
                erek_ir::module::FunctionKind::Function,
            );
            fd.role = erek_ir::module::FuncRole::ModuleInit;
            let bid = erek_ir::id::BlockId::new(m.blocks.len() as u32);
            let mut blk = erek_ir::function::Block::default();
            let iid = erek_ir::id::InstId::new(m.insts.len() as u32);
            m.insts.push(erek_ir::function::Inst {
                op: erek_ir::op::Op::Return { value: None },
                result: None,
                block: bid,
                loc: None,
            });
            blk.insts.push(iid);
            m.blocks.push(blk);
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
        }

        let ext = Arc::new(CountingScanExt::default());
        let ext_dyn: Arc<dyn super::super::DecompileExtension> = ext.clone();
        let base_opts = EmitOptions::default();
        let ext_opts = EmitOptions {
            extension: Some(Arc::clone(&ext_dyn)),
            ..EmitOptions::default()
        };

        // 1. `with_extension_scan` prewarms `ext_module_scan` while keeping `.js` `split_plan()`:
        let plain_prep = PreparedDecompile::new(&m, &base_opts);
        assert!(
            plain_prep
                .split_plan()
                .iter()
                .all(|e| e.rel_path.ends_with(".js"))
        );
        let prewarmed = PreparedDecompile::new(&m, &base_opts).with_extension_scan(
            &m,
            Arc::clone(&ext_dyn),
            None,
        );
        assert_eq!(ext.scan_calls.load(Ordering::Relaxed), 1);
        assert!(
            prewarmed
                .split_plan()
                .iter()
                .all(|e| e.rel_path.ends_with(".js")),
            "with_extension_scan must preserve planned `.js` split paths"
        );
        assert!(prewarmed.approx_heap_bytes() >= plain_prep.approx_heap_bytes() + 8192);
        assert!(
            prewarmed.split_plan_approx_heap_bytes()
                >= plain_prep.split_plan_approx_heap_bytes() + 8192
        );

        // Plain non-extension queries short-circuit `resolve_ext_scan` in O(1) (`0` scans):
        let _ = prewarmed
            .decompile_function(&m, erek_ir::id::FuncId::new(0), &base_opts)
            .unwrap();
        let _ = prewarmed
            .decompile_split_entry(&m, 0, &base_opts)
            .unwrap()
            .unwrap();
        assert_eq!(ext.scan_calls.load(Ordering::Relaxed), 1);
        assert_eq!(ext.analyze_calls.load(Ordering::Relaxed), 0);

        // Extension-enabled `decompile_function` and `decompile_split_entry` hit prewarmed scan:
        let _ = prewarmed
            .decompile_function(&m, erek_ir::id::FuncId::new(0), &ext_opts)
            .unwrap();
        assert_eq!(ext.scan_calls.load(Ordering::Relaxed), 1);
        assert_eq!(ext.saw_scan_in_analyze.load(Ordering::Relaxed), 1);

        let split_entry_ext = prewarmed
            .decompile_split_entry(&m, 0, &ext_opts)
            .unwrap()
            .unwrap();
        assert!(split_entry_ext.rel_path.ends_with(".extjs"));
        assert_eq!(ext.scan_calls.load(Ordering::Relaxed), 1);
        assert_eq!(ext.saw_scan_in_analyze.load(Ordering::Relaxed), 2);

        // Dynamic single-function query with an uncached overlay does NOT trigger O(|Module|) `scan_module`:
        let uncached_ov = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
            covered_classes: vec![true, true],
            record_segment_fallbacks: BTreeMap::from([("prewarm_a".to_owned(), "Main".to_owned())]),
            ..SymbolOverlayParts::default()
        }));
        let uncached_ext_opts = EmitOptions {
            symbol_overlay: Some(uncached_ov),
            ..ext_opts.clone()
        };
        let _ = prewarmed
            .decompile_function(&m, erek_ir::id::FuncId::new(0), &uncached_ext_opts)
            .unwrap();
        assert_eq!(
            ext.scan_calls.load(Ordering::Relaxed),
            1,
            "dynamic decompile_function must not trigger O(|Module|) scan_module on overlay miss"
        );

        // 2. Chaining `replan_split` `K = 4` times with same extension & overlay never
        //    double-charges shared `ext_module_scan` bytes in `split_plan_approx_heap_bytes()`:
        ext.scan_calls.store(0, Ordering::Relaxed);
        let root_ext_prep = PreparedDecompile::new(&m, &ext_opts);
        assert_eq!(ext.scan_calls.load(Ordering::Relaxed), 1);
        let mut cur = root_ext_prep.replan_split(&m, &ext_opts);
        for _ in 0..4 {
            assert_eq!(ext.scan_calls.load(Ordering::Relaxed), 1);
            assert_eq!(cur.approx_heap_bytes(), root_ext_prep.approx_heap_bytes());
            assert!(
                root_ext_prep.split_plan_approx_heap_bytes()
                    >= cur.split_plan_approx_heap_bytes() + 8192,
                "replanned split_plan_approx_heap_bytes ({}) must exclude shared 8192B ext_module_scan owned by root ({})",
                cur.split_plan_approx_heap_bytes(),
                root_ext_prep.split_plan_approx_heap_bytes()
            );
            cur = cur.replan_split(&m, &ext_opts);
        }
    }

    #[test]
    fn with_extension_scan_rejects_mismatched_module_snapshot_without_poisoning() {
        use std::collections::HashSet;
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct StyledFuncScan {
            styled_names: HashSet<String>,
        }

        #[derive(Debug, Default)]
        struct StyledTopFuncExt {
            scan_calls: AtomicUsize,
        }

        impl super::super::DecompileExtension for StyledTopFuncExt {
            fn scan_module(
                &self,
                module: &Module,
                _overlay: Option<&SymbolOverlay>,
            ) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
                self.scan_calls.fetch_add(1, Ordering::Relaxed);
                let mut styled_names = HashSet::new();
                for fd in &module.functions {
                    if let Some(name) = module.sym.as_str(fd.name)
                        && name.starts_with("style_")
                    {
                        styled_names.insert(name.to_owned());
                    }
                }
                Some(Arc::new(StyledFuncScan { styled_names }))
            }

            fn scan_approx_heap_bytes(&self, _scan: &(dyn std::any::Any + Send + Sync)) -> u64 {
                4096
            }

            fn try_emit_top_level_func(
                &self,
                em: &mut super::super::Emitter<'_>,
                func: erek_ir::id::FuncId,
                out: &mut String,
            ) -> Option<super::super::TopLevelSugarEmit> {
                let raw_name = em
                    .module()
                    .func(func)
                    .and_then(|fd| em.module().sym.as_str(fd.name))?
                    .to_owned();
                let is_styled = em
                    .extension_module_scan()
                    .and_then(|s| s.downcast_ref::<StyledFuncScan>())
                    .is_some_and(|s| s.styled_names.contains(&raw_name));
                if !is_styled {
                    return None;
                }
                let emitted_name = crate::legalize::sanitize(&raw_name);
                out.push_str(&format!("custom_style {emitted_name}() {{}}\n"));
                Some(super::super::TopLevelSugarEmit {
                    emitted_name,
                    raw_name,
                })
            }
        }

        let make_single_fn_module = |record_desc: &str, fn_name: &str| -> Module {
            let mut m = Module::new();
            let sym = m.sym.intern(record_desc);
            let mut cls = ClassData::new(sym, sym);
            cls.role = ClassRole::ModuleRecord;
            let cid = ClassId::new(0);
            m.classes.push(cls);

            let f_sym = m.sym.intern(fn_name);
            let fid = erek_ir::id::FuncId::new(0);
            let mut fd = erek_ir::function::FunctionData::new(
                cid,
                f_sym,
                erek_ir::module::FunctionKind::Function,
            );
            fd.role = erek_ir::module::FuncRole::Normal;
            let bid = erek_ir::id::BlockId::new(0);
            let mut blk = erek_ir::function::Block::default();
            let iid = erek_ir::id::InstId::new(0);
            m.insts.push(erek_ir::function::Inst {
                op: erek_ir::op::Op::Return { value: None },
                result: None,
                block: bid,
                loc: None,
            });
            blk.insts.push(iid);
            m.blocks.push(blk);
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[0].methods.push(fid);
            m
        };

        let styled_a = make_single_fn_module("Lpkg/styled_a;", "style_primaryBox");
        let empty_b = make_single_fn_module("Lpkg/empty_b;", "plainHelper");

        let ext = Arc::new(StyledTopFuncExt::default());
        let ext_dyn: Arc<dyn super::super::DecompileExtension> = ext.clone();
        let plain_opts = EmitOptions::default();
        let ext_opts = EmitOptions {
            extension: Some(Arc::clone(&ext_dyn)),
            ..EmitOptions::default()
        };

        let base_a = PreparedDecompile::new(&styled_a, &plain_opts);
        let mismatched = PreparedDecompile::new(&styled_a, &plain_opts).with_extension_scan(
            &empty_b,
            Arc::clone(&ext_dyn),
            None,
        );
        assert_eq!(
            ext.scan_calls.load(Ordering::Relaxed),
            0,
            "with_extension_scan must not scan or attach a mismatched Module snapshot"
        );
        assert_eq!(mismatched.approx_heap_bytes(), base_a.approx_heap_bytes());

        // Subsequent queries on `&styled_a` must compute `styled_a`'s true scan
        // and never misclassify `style_primaryBox` as a plain function!
        let mod_out = mismatched
            .try_decompile_module(&styled_a, &ext_opts)
            .unwrap();
        assert!(
            mod_out.text.contains("custom_style style_primaryBox() {}"),
            "expected styled declaration rather than poisoned empty scan:\n{}",
            mod_out.text
        );
        let split_out = mismatched
            .try_decompile_split(&styled_a, &ext_opts)
            .unwrap();
        assert!(
            split_out.files[0]
                .text
                .contains("custom_style style_primaryBox() {}")
        );
        let entry_out = mismatched
            .decompile_split_entry(&styled_a, 0, &ext_opts)
            .unwrap()
            .unwrap();
        assert!(
            entry_out
                .text
                .contains("custom_style style_primaryBox() {}")
        );
    }
}
