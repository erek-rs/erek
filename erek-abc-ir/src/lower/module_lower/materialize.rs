//! Iterative literal-array / typed-array shape-tree materialization and
//! per-method entity relocation (`#30`, `#50`, `#84`).

use std::collections::{HashMap, HashSet};

use erek_abc::isa::EntityKind;
use erek_abc::{
    CatchBlock, EntityRef, LiteralArray, LiteralArrayIdx, LiteralValue, MethodBody, MethodCode,
    MethodIdx, StringId, StringPool, TryBlock,
};
use erek_ir::{ConstId, ConstView, FuncId, LitMethodKind, Module, ObjectEntry, Sym, TypedArrayTag};

use super::intern_sym;
use crate::fidelity::AbcFidelity;
use crate::lower::LowerError;
use crate::lower::isel::SymbolicLiteral;
use crate::lower::layout::{LayoutResult, LoweredTryBlock};
use crate::lower::method_body::{BaseEntityIndex, relocate_and_compact_entities_in_place};

pub(crate) struct Materializer<'m, 'f> {
    module: &'m Module,
    strings: &'f mut StringPool,
    literal_arrays: &'f mut Vec<LiteralArray>,
    func_to_method_idx: &'m [MethodIdx],
    base_index: Option<&'m BaseEntityIndex>,
    is_static_dialect: bool,
    /// Lazy dense `ConstId -> Option<LiteralArrayIdx>` cache (`None` = unvisited,
    /// `Some(Some(idx))` = materialized, `Some(None)` = permanently invalid/cyclic,
    /// `#103`).
    synth_shapes: Vec<Option<Option<LiteralArrayIdx>>>,
    /// Memoized inline `TypedArrayLiteral` conversions keyed by `ConstId` (`#103`).
    synth_inline_typed: HashMap<ConstId, Option<LiteralValue>>,
}

impl<'m, 'f> Materializer<'m, 'f> {
    pub(crate) fn new(
        module: &'m Module,
        strings: &'f mut StringPool,
        literal_arrays: &'f mut Vec<LiteralArray>,
        func_to_method_idx: &'m [MethodIdx],
        base_index: Option<&'m BaseEntityIndex>,
        is_static_dialect: bool,
    ) -> Self {
        Self {
            module,
            strings,
            literal_arrays,
            func_to_method_idx,
            base_index,
            is_static_dialect,
            synth_shapes: Vec::new(),
            synth_inline_typed: HashMap::new(),
        }
    }

    #[inline]
    pub(crate) fn strings(&self) -> &StringPool {
        self.strings
    }

    #[inline]
    pub(crate) fn strings_mut(&mut self) -> &mut StringPool {
        self.strings
    }

    #[inline]
    pub(crate) fn literal_arrays(&self) -> &[LiteralArray] {
        self.literal_arrays
    }

    #[inline]
    pub(crate) fn strings_and_lits_mut(&mut self) -> (&mut StringPool, &mut Vec<LiteralArray>) {
        (self.strings, self.literal_arrays)
    }

    pub(super) fn build_method_body_owned(
        &mut self,
        func_id: FuncId,
        mut result: LayoutResult,
    ) -> Result<MethodBody, LowerError> {
        let param_count = self
            .module
            .func(func_id)
            .map(|f| f.params.len())
            .unwrap_or_default();

        let entities =
            relocate_and_compact_entities_in_place(func_id, &mut result.bytecodes, |kind, raw| {
                match kind {
                    EntityKind::StringId => {
                        let sym = Sym::new(raw);
                        if let Some(r) = self.base_index
                            && let Some(eref) = r.string_ref(self.module, self.strings, sym)
                        {
                            Ok(eref)
                        } else {
                            self.string_ref(sym).ok_or(LowerError::UntraceableEntity {
                                func: func_id,
                                kind,
                                raw,
                            })
                        }
                    }
                    EntityKind::MethodId => {
                        self.method_ref(FuncId::new(raw))
                            .ok_or(LowerError::UntraceableEntity {
                                func: func_id,
                                kind,
                                raw,
                            })
                    }
                    EntityKind::LiteralarrayId => {
                        let cid = ConstId::new(raw);
                        self.literal_array_idx(cid)
                            .map(EntityRef::LiteralArray)
                            .ok_or(LowerError::UntraceableEntity {
                                func: func_id,
                                kind,
                                raw,
                            })
                    }
                }
            })?;

        let try_blocks = self.materialize_try_blocks(&result.try_blocks, func_id)?;

        Ok(MethodBody {
            num_vregs: u32::from(result.num_regs),
            num_args: param_count as u32,
            code: MethodCode::Decoded(result.bytecodes),
            entities,
            try_blocks,
            ic_size: Some(result.ic_size),
        })
    }

    pub(crate) fn build_lossless_method_body_owned(
        &mut self,
        func_id: FuncId,
        mut result: LayoutResult,
        symbolic_literals: &[SymbolicLiteral],
        fidelity: &AbcFidelity,
        mut resolve_orig_lit: impl FnMut(&mut Self, LiteralArrayIdx) -> Option<LiteralArrayIdx>,
    ) -> Result<MethodBody, LowerError> {
        let param_count = self
            .module
            .func(func_id)
            .map(|f| f.params.len())
            .unwrap_or_default();

        let entities =
            relocate_and_compact_entities_in_place(func_id, &mut result.bytecodes, |kind, raw| {
                match kind {
                    EntityKind::StringId => {
                        let sym = Sym::new(raw);
                        if let Some(r) = self.base_index
                            && let Some(eref) = r.string_ref(self.module, self.strings, sym)
                        {
                            Ok(eref)
                        } else {
                            let sid = intern_sym(&self.module.sym, self.strings, sym).ok_or(
                                LowerError::UntraceableEntity {
                                    func: func_id,
                                    kind,
                                    raw,
                                },
                            )?;
                            Ok(EntityRef::String {
                                id: sid,
                                source_offset: fidelity.string_source_offset(&self.module.sym, sym),
                            })
                        }
                    }
                    EntityKind::MethodId => {
                        self.method_ref(FuncId::new(raw))
                            .ok_or(LowerError::UntraceableEntity {
                                func: func_id,
                                kind,
                                raw,
                            })
                    }
                    EntityKind::LiteralarrayId => {
                        let sym_lit = symbolic_literals.get(raw as usize).copied().ok_or(
                            LowerError::UntraceableEntity {
                                func: func_id,
                                kind,
                                raw,
                            },
                        )?;
                        let idx_opt = match sym_lit {
                            SymbolicLiteral::Original(orig_idx) => resolve_orig_lit(self, orig_idx),
                            SymbolicLiteral::Canonical(cid) => self.literal_array_idx(cid),
                        };
                        idx_opt
                            .map(EntityRef::LiteralArray)
                            .ok_or(LowerError::UntraceableEntity {
                                func: func_id,
                                kind,
                                raw,
                            })
                    }
                }
            })?;

        let try_blocks = self.materialize_try_blocks(&result.try_blocks, func_id)?;

        Ok(MethodBody {
            num_vregs: u32::from(result.num_regs),
            num_args: param_count as u32,
            code: MethodCode::Decoded(result.bytecodes),
            entities,
            try_blocks,
            ic_size: Some(result.ic_size),
        })
    }

    fn materialize_try_blocks(
        &mut self,
        lowered: &[LoweredTryBlock],
        func_id: FuncId,
    ) -> Result<Vec<TryBlock>, LowerError> {
        let mut out = Vec::with_capacity(lowered.len());
        for tb in lowered {
            let mut catches = Vec::with_capacity(tb.catches.len());
            for c in &tb.catches {
                let type_class = match c.type_class {
                    None => None,
                    Some(cid) => {
                        let cls = self
                            .module
                            .class(cid)
                            .ok_or(LowerError::UntraceableEntity {
                                func: func_id,
                                kind: EntityKind::StringId,
                                raw: cid.0,
                            })?;
                        let sid = intern_sym(&self.module.sym, self.strings, cls.descriptor)
                            .ok_or(LowerError::UntraceableEntity {
                                func: func_id,
                                kind: EntityKind::StringId,
                                raw: cls.descriptor.0,
                            })?;
                        Some(sid)
                    }
                };
                catches.push(CatchBlock {
                    type_class,
                    handler: c.handler,
                    len: c.len,
                });
            }
            out.push(TryBlock {
                start: tb.start,
                len: tb.len,
                catches,
            });
        }
        Ok(out)
    }

    fn string_ref(&mut self, sym: Sym) -> Option<EntityRef> {
        let sid = intern_sym(&self.module.sym, self.strings, sym)?;
        Some(EntityRef::string(sid))
    }

    pub(crate) fn intern_string_id(&mut self, module: &Module, sym: Sym) -> Option<StringId> {
        if let Some(r) = self.base_index
            && let Some(sid) = r.string_id(module, self.strings, sym)
        {
            return Some(sid);
        }
        intern_sym(&module.sym, self.strings, sym)
    }

    fn method_idx(&self, func: FuncId) -> Option<MethodIdx> {
        self.func_to_method_idx.get(func.index()).copied()
    }

    fn method_ref(&self, func: FuncId) -> Option<EntityRef> {
        self.method_idx(func).map(EntityRef::Method)
    }

    pub(crate) fn literal_array_idx(&mut self, shape: ConstId) -> Option<LiteralArrayIdx> {
        self.literal_array_idx_with_guard(shape, None)
    }

    fn literal_array_idx_with_guard(
        &mut self,
        shape: ConstId,
        forbidden_root: Option<ConstId>,
    ) -> Option<LiteralArrayIdx> {
        if forbidden_root == Some(shape) {
            return None;
        }
        if let Some(base) = self.base_index
            && let Some(idx) = base.literal_array_idx(shape)
        {
            return Some(idx);
        }
        let shape_usize = shape.index();
        if shape_usize >= self.module.consts.len() {
            return None;
        }
        if let Some(&Some(cached)) = self.synth_shapes.get(shape_usize) {
            return cached;
        }
        self.materialize_shape_tree(shape, forbidden_root)
    }

    /// Materialize a composite [`ConstId`] (`ArrayLiteral`, `TypedArrayLiteral`,
    /// or `ObjectLiteral`) iteratively into inline `AnnotationValue::LiteralArray`
    /// elements (`#148` `B2`).
    pub(crate) fn materialize_inline_annotation_literal_array(
        &mut self,
        root_cid: ConstId,
    ) -> Option<Vec<LiteralValue>> {
        let module = self.module;
        let root_const = module.consts.get(root_cid)?;
        if let ConstView::TypedArrayLiteral { tag, items } = root_const {
            let lv = self.get_or_materialize_inline_typed(root_cid, tag, items)?;
            return Some(vec![lv]);
        }
        if let ConstView::ArrayLiteral(arr_items) = root_const
            && arr_items.len() == 1
            && let Some(ConstView::TypedArrayLiteral { tag, items }) =
                module.consts.get(arr_items[0])
        {
            let lv = self.get_or_materialize_inline_typed(arr_items[0], tag, items)?;
            return Some(vec![lv]);
        }
        let (mut cursor, cap, _) = ShapeCursor::from_const(root_const)?;
        let mut out = Vec::with_capacity(cap);
        while let Some(child_cid) = cursor.next_id() {
            let elem = module.consts.get(child_cid)?;
            if matches!(
                elem,
                ConstView::ArrayLiteral(_)
                    | ConstView::ObjectLiteral(_)
                    | ConstView::TypedArrayLiteral { .. }
            ) {
                let child_idx = self.literal_array_idx_with_guard(child_cid, Some(root_cid))?;
                out.push(LiteralValue::LiteralArray(child_idx));
            } else {
                out.push(self.materialize_scalar_elem(elem)?);
            }
        }
        Some(out)
    }

    #[inline]
    fn lookup_cached_standalone(&self, cid: ConstId) -> Option<Option<LiteralArrayIdx>> {
        if let Some(base) = self.base_index
            && let Some(idx) = base.literal_array_idx(cid)
        {
            return Some(Some(idx));
        }
        self.synth_shapes.get(cid.index()).copied().flatten()
    }

    #[inline]
    fn record_synth(&mut self, cid: ConstId, val: Option<LiteralArrayIdx>) {
        if let Some(slot) = self.synth_shapes.get_mut(cid.index()) {
            *slot = Some(val);
        }
    }

    fn abort_mat_stack(&mut self, cur: ShapeFrame<'_>, stack: Vec<ShapeFrame<'_>>) {
        self.record_synth(cur.cid, None);
        for f in stack {
            self.record_synth(f.cid, None);
        }
    }

    fn get_or_materialize_inline_typed(
        &mut self,
        cid: ConstId,
        tag: TypedArrayTag,
        items: &[ConstId],
    ) -> Option<LiteralValue> {
        if let Some(cached) = self.synth_inline_typed.get(&cid) {
            return cached.clone();
        }
        let computed = self.materialize_typed_array(tag, items);
        self.synth_inline_typed.insert(cid, computed.clone());
        computed
    }

    fn materialize_standalone_typed_array(
        &mut self,
        ta_cid: ConstId,
        tag: TypedArrayTag,
        items: &[ConstId],
        active: &HashSet<ConstId>,
    ) -> Option<LiteralArrayIdx> {
        if let Some(cached) = self.lookup_cached_standalone(ta_cid) {
            return cached;
        }
        if active.contains(&ta_cid) {
            return None;
        }
        let res = self
            .get_or_materialize_inline_typed(ta_cid, tag, items)
            .map(|lit_val| {
                let idx = LiteralArrayIdx(self.literal_arrays.len() as u32);
                self.literal_arrays.push(LiteralArray::new(vec![lit_val]));
                idx
            });
        self.record_synth(ta_cid, res);
        res
    }

    fn materialize_shape_tree(
        &mut self,
        root_cid: ConstId,
        forbidden_root: Option<ConstId>,
    ) -> Option<LiteralArrayIdx> {
        let module = self.module;
        if self.synth_shapes.is_empty() && !module.consts.is_empty() {
            self.synth_shapes.resize(module.consts.len(), None);
        }

        if let Some(cached) = self.lookup_cached_standalone(root_cid) {
            return cached;
        }
        let root_const = module.consts.get(root_cid)?;

        let mut active: HashSet<ConstId> = HashSet::new();
        if let Some(forbid) = forbidden_root {
            active.insert(forbid);
        }

        if let ConstView::TypedArrayLiteral { tag, items } = root_const {
            return self.materialize_standalone_typed_array(root_cid, tag, items, &active);
        }
        if let ConstView::ArrayLiteral(arr_items) = root_const
            && arr_items.len() == 1
            && let Some(ConstView::TypedArrayLiteral { tag, items }) =
                module.consts.get(arr_items[0])
        {
            if !active.insert(root_cid) {
                return None;
            }
            let res = self.materialize_standalone_typed_array(arr_items[0], tag, items, &active);
            self.record_synth(root_cid, res);
            return res;
        }
        if !active.insert(root_cid) {
            return None;
        }

        let Some((root_cursor, root_cap, root_is_single_arr)) = ShapeCursor::from_const(root_const)
        else {
            self.record_synth(root_cid, None);
            return None;
        };
        let mut stack = vec![ShapeFrame {
            cid: root_cid,
            is_single_elem_array: root_is_single_arr,
            cursor: root_cursor,
            values: Vec::with_capacity(root_cap),
        }];

        'outer: while let Some(mut frame) = stack.pop() {
            while let Some(child_cid) = frame.cursor.next_id() {
                let Some(elem) = module.consts.get(child_cid) else {
                    self.abort_mat_stack(frame, stack);
                    return None;
                };
                if let ConstView::TypedArrayLiteral { tag, items } = elem {
                    if frame.is_single_elem_array {
                        let Some(lit_val) =
                            self.get_or_materialize_inline_typed(child_cid, tag, items)
                        else {
                            self.abort_mat_stack(frame, stack);
                            return None;
                        };
                        frame.values.push(lit_val);
                    } else {
                        // `B5`: Both dynamic and static `.abc` formats require
                        // `LiteralValue::Array*` to be the sole element of its
                        // `LiteralArray`. Inside a multi-element `ArrayLiteral` or
                        // `ObjectLiteral`, materialize the `TypedArrayLiteral` as its
                        // own standalone 1-element `LiteralArray` and reference it via
                        // `LiteralValue::LiteralArray(child_idx)`.
                        let Some(child_idx) =
                            self.materialize_standalone_typed_array(child_cid, tag, items, &active)
                        else {
                            self.abort_mat_stack(frame, stack);
                            return None;
                        };
                        frame.values.push(LiteralValue::LiteralArray(child_idx));
                    }
                    continue;
                }

                if matches!(
                    elem,
                    ConstView::ArrayLiteral(_) | ConstView::ObjectLiteral(_)
                ) {
                    if let Some(cached_opt) = self.lookup_cached_standalone(child_cid) {
                        let Some(child_idx) = cached_opt else {
                            self.abort_mat_stack(frame, stack);
                            return None;
                        };
                        frame.values.push(LiteralValue::LiteralArray(child_idx));
                        continue;
                    }
                    if active.contains(&child_cid) {
                        self.abort_mat_stack(frame, stack);
                        return None;
                    }
                    if let ConstView::ArrayLiteral(arr_items) = elem
                        && arr_items.len() == 1
                        && let Some(ConstView::TypedArrayLiteral { tag, items }) =
                            module.consts.get(arr_items[0])
                    {
                        active.insert(child_cid);
                        let child_opt = self.materialize_standalone_typed_array(
                            arr_items[0],
                            tag,
                            items,
                            &active,
                        );
                        active.remove(&child_cid);
                        self.record_synth(child_cid, child_opt);
                        let Some(child_idx) = child_opt else {
                            self.abort_mat_stack(frame, stack);
                            return None;
                        };
                        frame.values.push(LiteralValue::LiteralArray(child_idx));
                        continue;
                    }
                    let Some((child_cursor, child_cap, child_is_single_arr)) =
                        ShapeCursor::from_const(elem)
                    else {
                        self.record_synth(child_cid, None);
                        self.abort_mat_stack(frame, stack);
                        return None;
                    };
                    active.insert(child_cid);
                    stack.push(frame);
                    stack.push(ShapeFrame {
                        cid: child_cid,
                        is_single_elem_array: child_is_single_arr,
                        cursor: child_cursor,
                        values: Vec::with_capacity(child_cap),
                    });
                    continue 'outer;
                }

                let Some(scalar) = self.materialize_scalar_elem(elem) else {
                    self.abort_mat_stack(frame, stack);
                    return None;
                };
                frame.values.push(scalar);
            }

            active.remove(&frame.cid);
            let idx = LiteralArrayIdx(self.literal_arrays.len() as u32);
            self.literal_arrays.push(LiteralArray::new(frame.values));
            self.record_synth(frame.cid, Some(idx));
            if let Some(parent) = stack.last_mut() {
                parent.values.push(LiteralValue::LiteralArray(idx));
            } else {
                return Some(idx);
            }
        }
        None
    }

    fn materialize_scalar_elem(&mut self, c: ConstView<'_>) -> Option<LiteralValue> {
        Some(match c {
            ConstView::Bool(b) => LiteralValue::Bool(b),
            ConstView::Int32(n) => LiteralValue::Integer(n),
            ConstView::Int64(n) if self.is_static_dialect => LiteralValue::BigInt(n),
            ConstView::Float32(bits) => LiteralValue::Float(f32::from_bits(bits)),
            ConstView::Number(bits) => LiteralValue::Double(f64::from_bits(bits)),
            ConstView::AccessorPlaceholder => LiteralValue::Accessor(0),
            ConstView::MethodAffiliate(n) => LiteralValue::MethodAffiliate(n),
            ConstView::Null | ConstView::Undefined | ConstView::Hole => LiteralValue::NullValue(0),
            ConstView::String(sym) | ConstView::BigInt(sym) => {
                let sid = intern_sym(&self.module.sym, self.strings, sym)?;
                LiteralValue::String(sid)
            }
            ConstView::MethodRef { func, kind } => {
                let midx = self.method_idx(func)?;
                match kind {
                    LitMethodKind::Method => LiteralValue::Method(midx),
                    LitMethodKind::GeneratorMethod => LiteralValue::GeneratorMethod(midx),
                    LitMethodKind::AsyncGeneratorMethod => LiteralValue::AsyncGeneratorMethod(midx),
                    LitMethodKind::Getter => LiteralValue::Getter(midx),
                    LitMethodKind::Setter => LiteralValue::Setter(midx),
                }
            }
            ConstView::Int64(_)
            | ConstView::UInt64(_)
            | ConstView::ArrayLiteral(_)
            | ConstView::TypedArrayLiteral { .. }
            | ConstView::ObjectLiteral(_) => return None,
        })
    }

    fn materialize_typed_array(
        &mut self,
        tag: TypedArrayTag,
        items: &[ConstId],
    ) -> Option<LiteralValue> {
        let module = self.module;
        match tag {
            TypedArrayTag::U1 => {
                let mut out = Vec::with_capacity(items.len());
                for &cid in items {
                    let b = match module.consts.get(cid)? {
                        ConstView::Bool(b) => b,
                        ConstView::Int32(n) if n <= 1 => n != 0,
                        _ => return None,
                    };
                    out.push(b);
                }
                Some(LiteralValue::ArrayU1(out))
            }
            TypedArrayTag::U8 => {
                let mut out = Vec::with_capacity(items.len());
                for &cid in items {
                    let v = match module.consts.get(cid)? {
                        ConstView::Int32(n) => u8::try_from(n).ok()?,
                        ConstView::UInt64(n) => u8::try_from(n).ok()?,
                        ConstView::Int64(n) => u8::try_from(n).ok()?,
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(LiteralValue::ArrayU8(out))
            }
            TypedArrayTag::I8 => {
                let mut out = Vec::with_capacity(items.len());
                for &cid in items {
                    let v = match module.consts.get(cid)? {
                        ConstView::Int32(n) => i8::try_from(n as i32).ok()?,
                        ConstView::Int64(n) => i8::try_from(n).ok()?,
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(LiteralValue::ArrayI8(out))
            }
            TypedArrayTag::U16 => {
                let mut out = Vec::with_capacity(items.len());
                for &cid in items {
                    let v = match module.consts.get(cid)? {
                        ConstView::Int32(n) => u16::try_from(n).ok()?,
                        ConstView::UInt64(n) => u16::try_from(n).ok()?,
                        ConstView::Int64(n) => u16::try_from(n).ok()?,
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(LiteralValue::ArrayU16(out))
            }
            TypedArrayTag::I16 => {
                let mut out = Vec::with_capacity(items.len());
                for &cid in items {
                    let v = match module.consts.get(cid)? {
                        ConstView::Int32(n) => i16::try_from(n as i32).ok()?,
                        ConstView::Int64(n) => i16::try_from(n).ok()?,
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(LiteralValue::ArrayI16(out))
            }
            TypedArrayTag::U32 => {
                let mut out = Vec::with_capacity(items.len());
                for &cid in items {
                    let v = match module.consts.get(cid)? {
                        ConstView::Int32(n) => n,
                        ConstView::UInt64(n) => u32::try_from(n).ok()?,
                        ConstView::Int64(n) => u32::try_from(n).ok()?,
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(LiteralValue::ArrayU32(out))
            }
            TypedArrayTag::I32 => {
                let mut out = Vec::with_capacity(items.len());
                for &cid in items {
                    let v = match module.consts.get(cid)? {
                        ConstView::Int32(n) => n as i32,
                        ConstView::Int64(n) => i32::try_from(n).ok()?,
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(LiteralValue::ArrayI32(out))
            }
            TypedArrayTag::U64 => {
                let mut out = Vec::with_capacity(items.len());
                for &cid in items {
                    let v = match module.consts.get(cid)? {
                        ConstView::UInt64(n) => n,
                        ConstView::Int64(n) => u64::try_from(n).ok()?,
                        ConstView::Int32(n) => u64::from(n),
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(LiteralValue::ArrayU64(out))
            }
            TypedArrayTag::I64 => {
                let mut out = Vec::with_capacity(items.len());
                for &cid in items {
                    let v = match module.consts.get(cid)? {
                        ConstView::Int64(n) => n,
                        ConstView::UInt64(n) => i64::try_from(n).ok()?,
                        ConstView::Int32(n) => i64::from(n as i32),
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(LiteralValue::ArrayI64(out))
            }
            TypedArrayTag::F32 => {
                let mut out = Vec::with_capacity(items.len());
                for &cid in items {
                    let v = match module.consts.get(cid)? {
                        ConstView::Float32(b) => f32::from_bits(b),
                        ConstView::Number(b) => f64::from_bits(b) as f32,
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(LiteralValue::ArrayF32(out))
            }
            TypedArrayTag::F64 => {
                let mut out = Vec::with_capacity(items.len());
                for &cid in items {
                    let v = match module.consts.get(cid)? {
                        ConstView::Number(b) => f64::from_bits(b),
                        ConstView::Float32(b) => f64::from(f32::from_bits(b)),
                        _ => return None,
                    };
                    out.push(v);
                }
                Some(LiteralValue::ArrayF64(out))
            }
            TypedArrayTag::String => {
                let mut out = Vec::with_capacity(items.len());
                for &cid in items {
                    let ConstView::String(sym) = module.consts.get(cid)? else {
                        return None;
                    };
                    let sid = intern_sym(&module.sym, self.strings, sym)?;
                    out.push(sid);
                }
                Some(LiteralValue::ArrayString(out))
            }
        }
    }
}

enum ShapeCursor<'t> {
    Array {
        items: &'t [ConstId],
        next: usize,
    },
    Object {
        entries: &'t [ObjectEntry],
        next: usize,
    },
}

impl<'t> ShapeCursor<'t> {
    fn from_const(tree: ConstView<'t>) -> Option<(Self, usize, bool)> {
        match tree {
            ConstView::ArrayLiteral(items) => Some((
                Self::Array { items, next: 0 },
                items.len(),
                items.len() == 1,
            )),
            ConstView::ObjectLiteral(entries) => {
                Some((Self::Object { entries, next: 0 }, entries.len() * 2, false))
            }
            _ => None,
        }
    }

    fn next_id(&mut self) -> Option<ConstId> {
        match self {
            Self::Array { items, next } => {
                let id = *items.get(*next)?;
                *next += 1;
                Some(id)
            }
            Self::Object { entries, next } => {
                let entry = entries.get(*next / 2)?;
                let id = if *next % 2 == 0 {
                    entry.key
                } else {
                    entry.value
                };
                *next += 1;
                Some(id)
            }
        }
    }
}

struct ShapeFrame<'t> {
    cid: ConstId,
    is_single_elem_array: bool,
    cursor: ShapeCursor<'t>,
    values: Vec<LiteralValue>,
}
