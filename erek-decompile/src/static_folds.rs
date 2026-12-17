//! Isolated `Dialect::StaticArkTS` type formatting, closure-class recognition,
//! stackless `ets.async.*` coroutine folding, and typed array-literal folding (`#68`).
//!
//! Every traversal in this module uses explicit heap workstacks (`Vec`) with
//! cycle guards — zero direct, mutual, or derived-trait recursion, and zero
//! impact on `Dialect::DynamicEcma` decompilation.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use erek_ir::ConstView;
use erek_ir::function::ValueDef;
use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, InstId, ValueId};
use erek_ir::module::{ClassData, ClassRole, Dialect, FunctionKind, Modifiers, Module};
use erek_ir::op::{CmpOp, EtsAsyncKind, Op, StaticScalarTy, UnOp};
use erek_ir::query::{NullSentinelKind, classify_null_sentinel};
use erek_ir::ty::{DynPrim, StaticTy, Ty};

use crate::consts::sym_str;
use crate::expr::{ArrayElem, Expr, Lit};
use crate::folds::{
    FoldStats, count_temp_uses, expr_children, expr_children_mut, fold_snode_vecs_postorder,
    leaf_exprs, walk_stmts_runs_mut,
};
use crate::legalize::{is_legal_ident, sanitize};
use crate::recover::Stmt;
use crate::structure::{Leaf, SNode};

// ── Static Descriptor & ArkTS 1.2 Type Formatting ───────────────────────────

/// Format a fixed-width [`StaticScalarTy`] as its canonical ArkTS 1.2 built-in
/// type keyword (`#68`).
#[must_use]
#[inline]
pub const fn format_static_scalar_ty(ty: StaticScalarTy) -> &'static str {
    match ty {
        StaticScalarTy::U1 => "boolean",
        StaticScalarTy::I8 | StaticScalarTy::U8 => "byte",
        StaticScalarTy::I16 => "short",
        StaticScalarTy::U16 => "char",
        StaticScalarTy::I32 | StaticScalarTy::U32 => "int",
        StaticScalarTy::I64 | StaticScalarTy::U64 => "long",
        StaticScalarTy::F32 => "float",
        StaticScalarTy::F64 => "double",
    }
}

/// Whether `stripped` (a descriptor with outer `L...;` removed) belongs to the
/// implicit ArkTS 1.2 standard library or internal runtime annotations that
/// require no `import` statement.
#[must_use]
pub fn is_stdlib_or_runtime_stripped_desc(stripped: &str) -> bool {
    stripped == "ETSGLOBAL"
        || stripped == "_GLOBAL"
        || stripped.starts_with("std/")
        || stripped.starts_with("escompat/")
        || stripped.starts_with("arkruntime/")
        || stripped.starts_with("_ES")
}

/// Whether `class_id` is a `ClassRole::Global` (`*ETSGLOBAL;` / `L_GLOBAL;`)
/// top-level compilation-unit carrier record.
#[must_use]
pub fn is_static_global_class(module: &Module, class_id: ClassId) -> bool {
    let Some(cls) = module.class(class_id) else {
        return false;
    };
    if cls.role.is_global() {
        return true;
    }
    let desc = sym_str(module, cls.descriptor);
    desc == "LETSGLOBAL;"
        || desc.ends_with("/ETSGLOBAL;")
        || desc == "L_GLOBAL;"
        || sym_str(module, cls.name) == "ETSGLOBAL"
}

/// Sanitize a static class or global field name so compiler-synthesized backing
/// fields (such as `%%property-count`) become legal, deterministic ArkTS
/// identifiers when emitted directly.
#[must_use]
pub fn sanitize_static_field_name(raw: &str) -> String {
    if is_legal_ident(raw) {
        raw.to_string()
    } else {
        sanitize(raw)
    }
}

/// Resolve the sanitized field name of `(class_id, field_id)` in `module`.
#[must_use]
pub fn static_field_raw_name(module: &Module, class_id: ClassId, field_id: FieldId) -> String {
    module
        .class(class_id)
        .and_then(|c| c.fields.get(field_id.index()))
        .map(|fd| sym_str(module, fd.name))
        .unwrap_or_else(|| format!("field_{}", field_id.index()))
}

/// Split a `{U<desc1><desc2>...}` Panda union descriptor's immediate member
/// slices without recursion.
fn split_union_descriptor_members(inner: &str) -> Vec<&str> {
    let bytes = inner.as_bytes();
    let n = bytes.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let start = i;
        while i < n && bytes[i] == b'[' {
            i += 1;
        }
        if i >= n {
            break;
        }
        match bytes[i] {
            b'L' => {
                i += 1;
                while i < n && bytes[i] != b';' {
                    i += 1;
                }
                if i < n {
                    i += 1;
                }
                out.push(&inner[start..i]);
            }
            b'{' => {
                let mut depth = 1usize;
                i += 1;
                while i < n && depth > 0 {
                    if bytes[i] == b'{' {
                        depth += 1;
                    } else if bytes[i] == b'}' {
                        depth -= 1;
                    }
                    i += 1;
                }
                out.push(&inner[start..i]);
            }
            _ => {
                i += 1;
                out.push(&inner[start..i]);
            }
        }
    }
    out
}

fn format_leaf_class_descriptor(desc: &str) -> String {
    format_leaf_class_descriptor_mode(desc, false)
}

fn format_leaf_class_descriptor_mode(desc: &str, heritage_clause: bool) -> String {
    match desc {
        "Z" => return "boolean".to_string(),
        "B" | "H" => return "byte".to_string(),
        "S" => return "short".to_string(),
        "C" => return "char".to_string(),
        "I" | "U" => return "int".to_string(),
        "J" | "Q" => return "long".to_string(),
        "F" => return "float".to_string(),
        "D" => return "double".to_string(),
        "V" => return "void".to_string(),
        "Y" | "A" => return "Any".to_string(),
        _ => {}
    }
    let stripped = desc
        .strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(desc);
    match stripped {
        "std/core/String" => return "string".to_string(),
        "std/core/Object" => return "Object".to_string(),
        "std/core/BigInt" => return "bigint".to_string(),
        "std/core/Null" => return "null".to_string(),
        "std/core/Void" | "std/core/void" => return "void".to_string(),
        "std/core/Never" => return "never".to_string(),
        "std/core/Boolean" => return "Boolean".to_string(),
        "std/core/Byte" => return "Byte".to_string(),
        "std/core/Short" => return "Short".to_string(),
        "std/core/Char" => return "Char".to_string(),
        "std/core/Int" => return "Int".to_string(),
        "std/core/Long" => return "Long".to_string(),
        "std/core/Float" => return "Float".to_string(),
        "std/core/Double" => return "Double".to_string(),
        "std/core/Array" | "escompat/Array" => return "Array<Any>".to_string(),
        "std/core/ReadonlyArray" | "escompat/ReadonlyArray" => {
            return "ReadonlyArray<Any>".to_string();
        }
        "std/core/Promise" | "escompat/Promise" => return "Promise<Any>".to_string(),
        "std/core/ArrayLike" => return "ArrayLike<Any>".to_string(),
        "std/core/Iterable" => return "Iterable<Any>".to_string(),
        "std/core/IterableIterator" => return "IterableIterator<Any>".to_string(),
        "std/core/Iterator" => return "Iterator<Any>".to_string(),
        "std/core/IteratorResult" => return "IteratorResult<Any>".to_string(),
        "std/core/Set" | "escompat/Set" => return "Set<Any>".to_string(),
        "std/core/Map" | "escompat/Map" => return "Map<Any, Any>".to_string(),
        "std/core/Record" | "escompat/Record" => return "Record<PropertyKey, Any>".to_string(),
        "std/core/WeakSet" | "escompat/WeakSet" => return "WeakSet<Object>".to_string(),
        "std/core/WeakMap" | "escompat/WeakMap" => return "WeakMap<Object, Any>".to_string(),
        _ => {}
    }
    if let Some(arity_s) = stripped.strip_prefix("std/core/Function")
        && let Ok(arity) = arity_s.parse::<usize>()
        && arity <= 16
    {
        if heritage_clause {
            let targs = vec!["Any"; arity + 1].join(", ");
            return format!("Function{arity}<{targs}>");
        }
        let params: Vec<String> = (0..arity).map(|i| format!("p{i}: Any")).collect();
        return format!("({}) => Any", params.join(", "));
    }
    if let Some(arity_s) = stripped.strip_prefix("std/core/Tuple")
        && let Ok(arity) = arity_s.parse::<usize>()
        && arity <= 16
    {
        if heritage_clause {
            if arity == 0 {
                return "Tuple0".to_string();
            }
            let targs = vec!["Any"; arity].join(", ");
            return format!("Tuple{arity}<{targs}>");
        }
        let elems = vec!["Any"; arity].join(", ");
        return format!("[{elems}]");
    }
    let simple = stripped.rsplit('/').next().unwrap_or(stripped);
    let clean = sanitize(simple);
    if clean.is_empty() {
        "Object".to_string()
    } else {
        clean
    }
}

/// Format a raw Panda `static_core` type/class/array/union descriptor string
/// into its surface ArkTS 1.2 type spelling using an explicit heap workstack.
#[must_use]
pub fn format_static_descriptor(raw_desc: &str) -> String {
    enum DescTask<'a> {
        Eval(&'a str),
        AppendArrayDims(usize),
        JoinUnion(usize),
    }

    let trimmed = raw_desc.trim();
    if trimmed.is_empty() {
        return "Object".to_string();
    }

    let mut tasks = vec![DescTask::Eval(trimmed)];
    let mut vals: Vec<String> = Vec::new();

    while let Some(task) = tasks.pop() {
        match task {
            DescTask::Eval(d) => {
                let dims = d.bytes().take_while(|&b| b == b'[').count();
                if dims > 0 {
                    let elem = &d[dims..];
                    tasks.push(DescTask::AppendArrayDims(dims));
                    tasks.push(DescTask::Eval(elem));
                    continue;
                }
                if let Some(inner) = d.strip_prefix("{U").and_then(|s| s.strip_suffix('}')) {
                    let members = split_union_descriptor_members(inner);
                    if members.is_empty() {
                        vals.push("Object".to_string());
                    } else {
                        tasks.push(DescTask::JoinUnion(members.len()));
                        for m in members.into_iter().rev() {
                            tasks.push(DescTask::Eval(m));
                        }
                    }
                    continue;
                }
                vals.push(format_leaf_class_descriptor(d));
            }
            DescTask::AppendArrayDims(dims) => {
                let mut cur = vals.pop().unwrap_or_else(|| "Object".to_string());
                if is_erased_fixed_array_elem_ty(&cur) {
                    cur = "Any".to_string();
                }
                for _ in 0..dims {
                    cur = format!("FixedArray<{cur}>");
                }
                vals.push(cur);
            }
            DescTask::JoinUnion(count) => {
                let start = vals.len().saturating_sub(count);
                let parts: Vec<String> = vals
                    .split_off(start)
                    .into_iter()
                    .map(|p| {
                        if count > 1 && p.contains(" => ") {
                            format!("({p})")
                        } else {
                            p
                        }
                    })
                    .collect();
                vals.push(parts.join(" | "));
            }
        }
    }

    vals.pop().unwrap_or_else(|| "Object".to_string())
}

/// Format a [`ClassId`] for an `extends` or `implements` heritage clause
/// (keeping `Function1<Any, Any>` nominal interface syntax instead of arrow
/// type syntax).
#[must_use]
pub fn format_static_heritage_class_ty(module: &Module, class_id: ClassId) -> String {
    let Some(cls) = module.class(class_id) else {
        return "Object".to_string();
    };
    let desc = sym_str(module, cls.descriptor);
    if !desc.is_empty() {
        format_leaf_class_descriptor_mode(&desc, true)
    } else {
        let name = sym_str(module, cls.name);
        format_leaf_class_descriptor_mode(&name, true)
    }
}

/// Whether `cid` is an `ets2panda`-synthesized `%%partial-<Class>` /
/// `__partial_<Class>` carrier (or extends `std.core.%%partial-Object`).
#[must_use]
pub fn is_static_partial_class(module: &Module, cid: ClassId) -> bool {
    let Some(cls) = module.class(cid) else {
        return false;
    };
    let raw_name = sym_str(module, cls.name);
    let simple_name = raw_name.rsplit(['/', '.']).next().unwrap_or(&raw_name);
    if simple_name.starts_with("%%partial-") || simple_name.starts_with("__partial_") {
        return true;
    }
    let desc = sym_str(module, cls.descriptor);
    let stripped = desc
        .strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(&desc);
    let simple_desc = stripped.rsplit('/').next().unwrap_or(stripped);
    if simple_desc.starts_with("%%partial-") || simple_desc.starts_with("__partial_") {
        return true;
    }
    if let Some(scid) = cls.super_class
        && let Some(scls) = module.class(scid)
    {
        let sdesc = sym_str(module, scls.descriptor);
        if matches!(
            sdesc.as_str(),
            "Lstd/core/%%partial-Object;" | "Lstd/core/__partial_Object;"
        ) {
            return true;
        }
    }
    false
}

/// Whether `desc` is an internal compiler/runtime metadata annotation
/// (`Larkruntime/annotation/*` or `L_ES*`) suppressed in default mode.
#[must_use]
pub fn is_internal_compiler_annotation_desc(desc: &str) -> bool {
    is_internal_async_annotation_desc(desc)
        || desc.starts_with("Larkruntime/annotation/")
        || desc.starts_with("L_ES")
        || desc == "Lstd/annotations/InterfaceObjectLiteral;"
}

/// Format a [`ClassId`] in `module.classes` as its ArkTS 1.2 type spelling.
#[must_use]
pub fn format_static_class_ty(module: &Module, class_id: ClassId) -> String {
    let Some(cls) = module.class(class_id) else {
        return "Object".to_string();
    };
    let desc = sym_str(module, cls.descriptor);
    if !desc.is_empty() {
        format_static_descriptor(&desc)
    } else {
        let name = sym_str(module, cls.name);
        format_static_descriptor(&name)
    }
}

/// Parse an array [`ClassId`] descriptor (`[I`, `[[D`, `[Lpkg/Foo;`) into
/// `(base_elem_ty, extra_dims)` for `new base_elem_ty[len][]...` emission.
#[must_use]
pub fn parse_static_array_ty(module: &Module, array_class: ClassId) -> (String, usize) {
    let Some(cls) = module.class(array_class) else {
        return ("Object".to_string(), 0);
    };
    let desc = sym_str(module, cls.descriptor);
    let dims = desc.bytes().take_while(|&b| b == b'[').count();
    if dims == 0 {
        return ("Object".to_string(), 0);
    }
    let mut elem_ty = format_static_descriptor(&desc[dims..]);
    if is_erased_fixed_array_elem_ty(&elem_ty) {
        elem_ty = "Any".to_string();
    }
    (elem_ty, dims - 1)
}

fn is_erased_fixed_array_elem_ty(rendered_elem_ty: &str) -> bool {
    let t = rendered_elem_ty.trim();
    t.contains(" => ")
        || (t.starts_with('[') && t.ends_with(']'))
        || (t.contains(" | ") && t.contains('<'))
        || matches!(
            t,
            "Array<Any>"
                | "ReadonlyArray<Any>"
                | "Promise<Any>"
                | "Set<Any>"
                | "Map<Any, Any>"
                | "Record<Any, Any>"
                | "Record<PropertyKey, Any>"
                | "ArrayLike<Any>"
                | "Iterable<Any>"
                | "IterableIterator<Any>"
                | "Iterator<Any>"
                | "WeakSet<Object>"
                | "WeakMap<Object, Any>"
        )
}

/// Format an [`erek_ir::Ty`] into its ArkTS 1.2 type annotation iteratively
/// over an explicit heap workstack (zero recursion).
#[must_use]
pub fn format_static_ty(module: &Module, ty: &Ty) -> String {
    fn leaf_static_ty(module: &Module, ty: &Ty) -> Option<String> {
        Some(match ty {
            Ty::Any => "Any".to_string(),
            Ty::Unknown => "Object".to_string(),
            Ty::Never => "never".to_string(),
            Ty::DynPrim(p) => match p {
                DynPrim::Undefined => "undefined".to_string(),
                DynPrim::Null => "null".to_string(),
                DynPrim::Bool => "boolean".to_string(),
                DynPrim::Number => "double".to_string(),
                DynPrim::String => "string".to_string(),
                DynPrim::Symbol => "Object".to_string(),
                DynPrim::BigInt => "bigint".to_string(),
                DynPrim::Object => "Object".to_string(),
            },
            Ty::Static(s) => match s {
                StaticTy::Void => "void".to_string(),
                StaticTy::Reference(cid) => format_static_class_ty(module, *cid),
                other => {
                    let scalar =
                        StaticScalarTy::from_static_ty(*other).unwrap_or(StaticScalarTy::I32);
                    format_static_scalar_ty(scalar).to_string()
                }
            },
            Ty::Union(_) => return None,
        })
    }

    if let Some(s) = leaf_static_ty(module, ty) {
        return s;
    }
    let Ty::Union(root) = ty else {
        return "Any".to_string();
    };
    let mut stack: Vec<(&[Ty], usize, Vec<String>)> =
        vec![(root, 0, Vec::with_capacity(root.len()))];
    let mut completed: Option<String> = None;
    while let Some((slice, idx, parts)) = stack.last_mut() {
        if let Some(done) = completed.take() {
            parts.push(done);
        }
        if *idx < slice.len() {
            let item = &slice[*idx];
            *idx += 1;
            if let Some(s) = leaf_static_ty(module, item) {
                parts.push(s);
            } else if let Ty::Union(sub) = item {
                stack.push((sub, 0, Vec::with_capacity(sub.len())));
            }
        } else {
            let formatted_parts: Vec<String> = if parts.len() > 1 {
                parts
                    .iter()
                    .map(|p| {
                        if p.contains(" => ") {
                            format!("({p})")
                        } else {
                            p.clone()
                        }
                    })
                    .collect()
            } else {
                std::mem::take(parts)
            };
            let joined = formatted_parts.join(" | ");
            stack.pop();
            if stack.is_empty() {
                return joined;
            }
            completed = Some(joined);
        }
    }
    "Any".to_string()
}

/// Visit every [`ClassId`] transitively referenced inside `ty` (including
/// [`Ty::Union`] members and array/union descriptor classes present in
/// `desc_to_cid`) on an explicit heap stack.
pub(crate) fn collect_ty_referenced_classes(
    module: &Module,
    ty: &Ty,
    desc_to_cid: &HashMap<String, ClassId>,
    out: &mut BTreeSet<ClassId>,
) {
    let mut stack = vec![ty];
    while let Some(cur) = stack.pop() {
        match cur {
            Ty::Static(StaticTy::Reference(cid)) => {
                collect_class_and_element_classes(module, *cid, desc_to_cid, out);
            }
            Ty::Union(members) => {
                for m in members.iter().rev() {
                    stack.push(m);
                }
            }
            _ => {}
        }
    }
}

/// Record `cid` and any element/member class descriptors embedded inside an
/// array (`[Lpkg/Foo;`) or union (`{ULpkg/Foo;...}`) descriptor.
pub(crate) fn collect_class_and_element_classes(
    module: &Module,
    cid: ClassId,
    desc_to_cid: &HashMap<String, ClassId>,
    out: &mut BTreeSet<ClassId>,
) {
    out.insert(cid);
    let Some(cls) = module.class(cid) else {
        return;
    };
    let desc = sym_str(module, cls.descriptor);
    let mut dstack = vec![desc.as_str()];
    while let Some(d) = dstack.pop() {
        let dims = d.bytes().take_while(|&b| b == b'[').count();
        if dims > 0 {
            dstack.push(&d[dims..]);
            continue;
        }
        if let Some(inner) = d.strip_prefix("{U").and_then(|s| s.strip_suffix('}')) {
            for m in split_union_descriptor_members(inner) {
                dstack.push(m);
            }
            continue;
        }
        if d.starts_with('L')
            && d.ends_with(';')
            && let Some(&elem_cid) = desc_to_cid.get(d)
        {
            out.insert(elem_cid);
        }
    }
}

// ── Static Async & Accessor / Invoke Convention Helpers ─────────────────────

/// Whether `ann_class_desc` is an internal runtime async coroutine marker
/// (`Larkruntime/annotation/Async;`) that folds into the `async` keyword.
#[must_use]
pub fn is_internal_async_annotation_desc(desc: &str) -> bool {
    desc == "Larkruntime/annotation/Async;" || desc.ends_with("/annotation/Async;")
}

/// Whether `func_id` is a `Dialect::StaticArkTS` stackless coroutine (`async`)
/// function by metadata kind, `@Async` runtime annotation, or `Op::EtsAsyncOp`
/// body evidence.
#[must_use]
pub fn is_static_async_func(module: &Module, func_id: FuncId) -> bool {
    let Some(fd) = module.func(func_id) else {
        return false;
    };
    if module.func_dialect(fd) != Dialect::StaticArkTS {
        return false;
    }
    if matches!(fd.kind, FunctionKind::Async | FunctionKind::AsyncArrow) {
        return true;
    }
    if sym_str(module, fd.name).starts_with("%%async-") {
        return true;
    }
    for ann in &fd.annotations {
        if let Some(acls) = module.class(ann.class) {
            let desc = sym_str(module, acls.descriptor);
            if is_internal_async_annotation_desc(&desc) {
                return true;
            }
        }
    }
    fd.blocks.iter().any(|&bid| {
        module.block(bid).is_some_and(|bl| {
            bl.insts.iter().any(|&iid| {
                module
                    .inst(iid)
                    .is_some_and(|inst| matches!(inst.op, Op::EtsAsyncOp { .. }))
            })
        })
    })
}

/// Whether `name` is an `ets2panda` functional-interface or callable-object
/// invocation method name (`$_invoke`, `invoke0`..`invokeN`, `invokeR0`..,
/// `lambda_invoke*`).
#[must_use]
pub fn is_ets_function_invoke_name(name: &str) -> bool {
    if name == "$_invoke" || name == "invokeN" || name.starts_with("lambda_invoke") {
        return true;
    }
    if let Some(rest) = name
        .strip_prefix("invokeR")
        .or_else(|| name.strip_prefix("invoke"))
    {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

/// Format the return type of a `Dialect::StaticArkTS` `async` function as
/// `Promise<T>`, unwrapping synthetic `Coroutine` / erased `Promise` wrappers
/// and inferring `T` from `ets.async.resolve` operands when the method
/// signature carries an erased `Lstd/core/Promise;`.
#[must_use]
pub fn format_static_async_return_ty(
    module: &Module,
    func_id: FuncId,
    declared_ret: Option<&Ty>,
) -> String {
    let all_returns_void_sentinel = || -> bool {
        let Some(fd) = module.func(func_id) else {
            return false;
        };
        let mut saw_ret = false;
        for &bid in &fd.blocks {
            let Some(bl) = module.block(bid) else {
                continue;
            };
            for &iid in &bl.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::Return { value: None } => saw_ret = true,
                    Op::Return { value: Some(v) } => {
                        saw_ret = true;
                        if !is_null_or_undef_sentinel_value(module, *v) {
                            return false;
                        }
                    }
                    _ => {}
                }
            }
        }
        saw_ret
    };

    if let Some(ret_ty) = declared_ret {
        match ret_ty {
            Ty::Static(StaticTy::Reference(cid)) => {
                let desc = module
                    .class(*cid)
                    .map(|c| sym_str(module, c.descriptor))
                    .unwrap_or_default();
                if let Some(u_inner) = desc.strip_prefix("{U").and_then(|s| s.strip_suffix('}')) {
                    let non_promise: Vec<&str> = split_union_descriptor_members(u_inner)
                        .into_iter()
                        .filter(|&m| m != "Lstd/core/Promise;" && m != "Lescompat/Promise;")
                        .collect();
                    if !non_promise.is_empty() {
                        if non_promise.len() == 1
                            && (matches!(
                                non_promise[0],
                                "Lstd/core/Void;" | "Lstd/core/void;" | "V"
                            ) || (matches!(
                                non_promise[0],
                                "Lstd/core/Null;" | "Lstd/core/Object;"
                            ) && all_returns_void_sentinel()))
                        {
                            return "Promise<void>".to_string();
                        }
                        let formatted: Vec<String> = non_promise
                            .into_iter()
                            .map(format_static_descriptor)
                            .collect();
                        return format!("Promise<{}>", formatted.join(" | "));
                    }
                }
                let is_erased_wrapper = desc == "Lstd/core/Promise;"
                    || desc == "Lescompat/Promise;"
                    || desc.ends_with("/Coroutine;");
                if !is_erased_wrapper {
                    let inner = format_static_ty(module, ret_ty);
                    if inner.starts_with("Promise<") {
                        return inner;
                    }
                    return format!("Promise<{inner}>");
                }
            }
            Ty::Union(members) => {
                let non_promise: Vec<&Ty> = members
                    .iter()
                    .filter(|m| {
                        !matches!(
                            m,
                            Ty::Static(StaticTy::Reference(cid))
                                if module.class(*cid).is_some_and(|c| {
                                    matches!(
                                        sym_str(module, c.descriptor).as_str(),
                                        "Lstd/core/Promise;" | "Lescompat/Promise;"
                                    )
                                })
                        )
                    })
                    .collect();
                if !non_promise.is_empty() {
                    let parts: Vec<String> = non_promise
                        .into_iter()
                        .map(|m| format_static_ty(module, m))
                        .collect();
                    let joined = parts.join(" | ");
                    if (joined == "null" || joined == "undefined") && all_returns_void_sentinel() {
                        return "Promise<void>".to_string();
                    }
                    return format!("Promise<{joined}>");
                }
            }
            _ => {
                let inner = format_static_ty(module, ret_ty);
                return format!("Promise<{inner}>");
            }
        }
    }

    // Erased `Lstd/core/Promise;` or absent return_ty: inspect `ets.async.resolve`
    // and direct `Op::Return` value operands inside `func_id`.
    let Some(fd) = module.func(func_id) else {
        return "Promise<void>".to_string();
    };
    let is_0107_async = sym_str(module, fd.name).starts_with("%%async-");
    let mut saw_resolve = false;
    let mut non_void_tys: Vec<String> = Vec::new();
    for &bid in &fd.blocks {
        let Some(bl) = module.block(bid) else {
            continue;
        };
        for &iid in &bl.insts {
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            match &inst.op {
                Op::EtsAsyncOp {
                    kind: EtsAsyncKind::Resolve,
                    arg: Some(v),
                } => {
                    saw_resolve = true;
                    if is_null_or_undef_sentinel_value(module, *v) {
                        continue;
                    }
                    if let Some(val) = module.value(*v) {
                        let formatted = format_static_ty(module, &val.ty);
                        if formatted != "void" && !non_void_tys.contains(&formatted) {
                            non_void_tys.push(formatted);
                        }
                    }
                }
                Op::Return { value: Some(v) } if is_0107_async => {
                    saw_resolve = true;
                    if is_null_or_undef_sentinel_value(module, *v) {
                        continue;
                    }
                    if let Some(val) = module.value(*v) {
                        let formatted = format_static_ty(module, &val.ty);
                        if formatted != "void"
                            && formatted != "Promise<Any>"
                            && !non_void_tys.contains(&formatted)
                        {
                            non_void_tys.push(formatted);
                        }
                    }
                }
                Op::Return { value: None } if is_0107_async => {
                    saw_resolve = true;
                }
                _ => {}
            }
        }
    }
    if non_void_tys.is_empty() {
        if saw_resolve {
            "Promise<void>".to_string()
        } else {
            "Promise<Any>".to_string()
        }
    } else if non_void_tys.len() == 1 {
        format!("Promise<{}>", non_void_tys[0])
    } else {
        format!("Promise<{}>", non_void_tys.join(" | "))
    }
}

/// Whether `v` (chasing `Mov`s) is defined by `Op::EtsNullValue` or
/// `Const::Undefined` / `Const::Null`.
#[inline]
#[must_use]
pub fn is_null_or_undef_sentinel_value(module: &Module, v: ValueId) -> bool {
    classify_null_sentinel(module, v).is_some()
}

// ── `ets2panda` Closure-Class Recognition & Capture Substitution ────────────

/// Prefix tag on `Expr::Closure::captures` keys designating a captured leading
/// parameter index (`0`-based) on a delegated static `lambda_invoke*` helper,
/// vs. an ordinary `this.<field>` capture on an instance `invoke*` method.
pub(crate) const PARAM_CAPTURE_PREFIX: &str = "param$";

/// How a synthesized `ets2panda` lambda carrier class binds its constructor
/// capture arguments inside `body_func`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LambdaCaptureBinding {
    /// Instance invoke method on `LambdaClass`: constructor argument `i`
    /// initializes `this.<field_names[i]>`.
    ThisFields(Vec<String>),
    /// Delegated static `lambda_invoke*` helper function: constructor argument
    /// `i` forwards into `body_func`'s leading formal parameter `i` (so the
    /// arrow's visible formal parameters start at `leading_count`).
    LeadingParams {
        /// Number of leading captured parameters on `body_func`.
        leading_count: usize,
    },
}

/// Pre-analyzed closure-class plan for one compiler-synthesized lambda carrier.
#[derive(Clone, Debug)]
pub struct StaticLambdaPlan {
    /// Constructor function (`None` only on 0-capture synthetic carriers
    /// without an explicit `<ctor>`).
    pub ctor_func: Option<FuncId>,
    /// Expected number of captured arguments after `this` in `<ctor>`.
    pub capture_arity: usize,
    /// Function body rendered for the inline arrow expression.
    pub body_func: FuncId,
    /// Arrow kind (`FunctionKind::Arrow` or `FunctionKind::AsyncArrow`).
    pub arrow_kind: FunctionKind,
    /// How constructor capture arguments bind inside `body_func`.
    pub binding: LambdaCaptureBinding,
    /// Optional delegated static `lambda_invoke*` helper function suppressed
    /// from standalone `*ETSGLOBAL;` emission when all uses fold.
    pub delegated_helper: Option<FuncId>,
}

/// Module-wide registry of `ets2panda` closure-carrier classes and their fold
/// eligibility (`#68` §3.1).
#[derive(Clone, Debug, Default)]
pub struct StaticLambdaRegistry {
    /// `class_id` → closure-class plan.
    pub plans: HashMap<ClassId, StaticLambdaPlan>,
    /// Lambda carrier classes whose every reference in `module` is folded into
    /// an inline arrow expression (suppressing standalone class emission).
    pub suppressed_classes: HashSet<ClassId>,
    /// Delegated static `lambda_invoke*` helper functions suppressed from
    /// top-level emission because their sole caller is a suppressed lambda
    /// carrier class.
    pub suppressed_helpers: HashSet<FuncId>,
    /// `body_func` → number of leading captured formal parameters to omit from
    /// the printed arrow `(p1: T1, ...)` header (`> 0` only for
    /// [`LambdaCaptureBinding::LeadingParams`]).
    pub leading_captured_params: HashMap<FuncId, usize>,
    /// `<ctor>` [`InstId`]s whose every capture argument is evaluation-invariant
    /// across closure creation vs invocation (`Lit`, immutable SSA `Temp`, or
    /// unmutated formal `Ident`).
    pub foldable_ctor_calls: HashSet<InstId>,
    /// `(func_id, slot_idx)` reference formal parameters proven to accept `undefined`
    /// (`Const::Null` / `Const::Undefined` passed at a call site or checked in body).
    pub optional_undef_params: HashSet<(FuncId, usize)>,
    /// `(func_id, slot_idx)` reference formal parameters proven to accept `null`
    /// (`Op::EtsNullValue` passed at a call site or checked in body).
    pub nullable_params: HashSet<(FuncId, usize)>,
    /// `func_id`s whose non-void reference return value can be `undefined`.
    pub optional_undef_returns: HashSet<FuncId>,
    /// `func_id`s whose non-void reference return value can be `null`.
    pub nullable_returns: HashSet<FuncId>,
    /// `(class_id, field_id)` reference fields assigned `null` (`Op::EtsNullValue`
    /// or a `nullable_params` parameter).
    pub nullable_fields: HashSet<(ClassId, FieldId)>,
    /// `(class_id, field_id)` concrete-class instance fields left `undefined` by
    /// `<ctor>` (`this.fld = undefined` or omitted in `<ctor>`).
    pub optional_undef_fields: HashSet<(ClassId, FieldId)>,
}

impl StaticLambdaRegistry {
    pub(crate) fn static_lambdas_approx_heap_bytes(&self) -> u64 {
        use crate::emit::prepared::{
            hashmap_heap_bytes, hashset_plain_heap_bytes, string_heap_bytes, vec_heap_bytes,
        };

        let plans_bytes = hashmap_heap_bytes(
            &self.plans,
            |_| 0,
            |plan| match &plan.binding {
                LambdaCaptureBinding::ThisFields(fields) => {
                    vec_heap_bytes(fields, string_heap_bytes)
                }
                LambdaCaptureBinding::LeadingParams { .. } => 0,
            },
        );
        plans_bytes
            .saturating_add(hashset_plain_heap_bytes(&self.suppressed_classes))
            .saturating_add(hashset_plain_heap_bytes(&self.suppressed_helpers))
            .saturating_add(hashmap_heap_bytes(
                &self.leading_captured_params,
                |_| 0,
                |_| 0,
            ))
            .saturating_add(hashset_plain_heap_bytes(&self.foldable_ctor_calls))
            .saturating_add(hashset_plain_heap_bytes(&self.optional_undef_params))
            .saturating_add(hashset_plain_heap_bytes(&self.nullable_params))
            .saturating_add(hashset_plain_heap_bytes(&self.optional_undef_returns))
            .saturating_add(hashset_plain_heap_bytes(&self.nullable_returns))
            .saturating_add(hashset_plain_heap_bytes(&self.nullable_fields))
            .saturating_add(hashset_plain_heap_bytes(&self.optional_undef_fields))
    }
}

/// Whether `cls` has compiler-synthesized lambda carrier metadata or naming.
#[must_use]
pub fn is_lambda_carrier_class_candidate(module: &Module, cls: &ClassData) -> bool {
    if cls.is_external()
        || cls.role != ClassRole::Normal
        || cls.modifiers.intersects(
            Modifiers::INTERFACE
                .union(Modifiers::ENUM)
                .union(Modifiers::ANNOTATION)
                .union(Modifiers::ABSTRACT),
        )
    {
        return false;
    }
    let name = sym_str(module, cls.name);
    let desc = sym_str(module, cls.descriptor);
    if name.contains("%%partial-")
        || name.contains("__partial_")
        || desc.contains("%%partial-")
        || desc.contains("__partial_")
        || cls.super_class.is_some_and(|scid| {
            module.class(scid).is_some_and(|scls| {
                matches!(
                    sym_str(module, scls.descriptor).as_str(),
                    "Lstd/core/%%partial-Object;" | "Lstd/core/__partial_Object;"
                )
            })
        })
    {
        return false;
    }
    let has_lambda_name = name.contains("%%lambda-")
        || name.contains("LambdaObject")
        || name.contains("$lambda$")
        || desc.contains("%%lambda-")
        || desc.contains("LambdaObject")
        || desc.contains("$lambda$");
    if has_lambda_name {
        return true;
    }
    // A `Modifiers::SYNTHETIC` class is a lambda carrier only when it defines
    // at least one functional invoke method and zero static fields.
    if !cls.is_synthetic()
        || cls
            .fields
            .iter()
            .any(|f| f.modifiers.contains(Modifiers::STATIC))
    {
        return false;
    }
    cls.methods.iter().any(|&fid| {
        module.func(fid).is_some_and(|fd| {
            let mname = sym_str(module, fd.name);
            is_ets_function_invoke_name(&mname) || mname == "invoke"
        })
    })
}

fn chase_param_through_casts(module: &Module, mut v: ValueId) -> Option<u16> {
    for _ in 0..16 {
        let val = module.value(v)?;
        match val.def {
            ValueDef::Param(idx) => return Some(idx),
            ValueDef::Inst(iid) => match &module.inst(iid)?.op {
                Op::Mov { src } | Op::CheckCast { val: src, .. } | Op::StaticCast { src, .. } => {
                    v = *src;
                }
                _ => return None,
            },
            _ => return None,
        }
    }
    None
}

fn analyze_lambda_ctor_captures(
    module: &Module,
    class_id: ClassId,
    cls: &ClassData,
    ctor_fid: FuncId,
) -> Option<(usize, Vec<String>)> {
    let fd = module.func(ctor_fid)?;
    if fd.params.is_empty() || fd.blocks.len() != 1 {
        return None;
    }
    let arity = fd.params.len() - 1;
    let block = module.block(fd.blocks[0])?;
    let mut arg_to_field: Vec<Option<String>> = vec![None; arity];

    for &iid in &block.insts {
        let inst = module.inst(iid)?;
        match &inst.op {
            Op::Mov { .. }
            | Op::LoadConst(_)
            | Op::EtsNullValue
            | Op::CheckCast { .. }
            | Op::StaticCast { .. }
            | Op::EtsNullCheck { .. }
            | Op::Return { value: None } => {}
            Op::CallStatic { callee, args } => {
                // Allow base `<ctor>(this)` call with 0 extra args.
                let cfd = module.func(*callee)?;
                let cname = sym_str(module, cfd.name);
                if (cfd.kind != FunctionKind::Constructor && cname != "<ctor>")
                    || cfd.class_id == class_id
                    || args.len() != 1
                    || chase_param_through_casts(module, args[0]) != Some(0)
                {
                    return None;
                }
            }
            Op::StoreField {
                obj,
                class,
                field,
                val,
            } => {
                if *class != class_id || chase_param_through_casts(module, *obj) != Some(0) {
                    return None;
                }
                if is_null_or_undef_sentinel_value(module, *val) {
                    continue;
                }
                let p_idx = chase_param_through_casts(module, *val)?;
                if p_idx == 0 || (p_idx as usize) > arity {
                    return None;
                }
                let fdata = cls.fields.get(field.index())?;
                if fdata.modifiers.contains(Modifiers::STATIC) {
                    return None;
                }
                let fname = sanitize_static_field_name(&sym_str(module, fdata.name));
                let slot = &mut arg_to_field[(p_idx as usize) - 1];
                if slot.is_some() {
                    return None;
                }
                *slot = Some(fname);
            }
            _ => return None,
        }
    }

    let mut fields = Vec::with_capacity(arity);
    for item in arg_to_field {
        fields.push(item?);
    }
    Some((arity, fields))
}

/// Check whether `invoke_fid` on `class_id` is a single-block wrapper that
/// simply forwards `[this.cap_0, ..., this.cap_{k-1}, p_1, ...]` to a static
/// synthetic `lambda_invoke*` function `helper_fid`.
fn detect_delegated_lambda_helper(
    module: &Module,
    class_id: ClassId,
    cls: &ClassData,
    invoke_fid: FuncId,
    expected_fields: &[String],
) -> Option<FuncId> {
    let fd = module.func(invoke_fid)?;
    if fd.blocks.len() != 1 || fd.params.is_empty() {
        return None;
    }
    let formal_count = fd.params.len() - 1;
    let block = module.block(fd.blocks[0])?;

    let mut field_loads: HashMap<ValueId, String> = HashMap::new();
    let mut call_target: Option<(FuncId, Box<[ValueId]>, Option<ValueId>)> = None;

    for &iid in &block.insts {
        let inst = module.inst(iid)?;
        match &inst.op {
            Op::LoadField { obj, class, field }
                if *class == class_id && chase_param_through_casts(module, *obj) == Some(0) =>
            {
                let fdata = cls.fields.get(field.index())?;
                let fname = sanitize_static_field_name(&sym_str(module, fdata.name));
                if let Some(res) = inst.result {
                    field_loads.insert(res, fname);
                }
            }
            Op::Mov { .. }
            | Op::CheckCast { .. }
            | Op::StaticCast { .. }
            | Op::EtsNullCheck { .. } => {}
            Op::CallStatic { callee, args } => {
                if call_target.is_some() {
                    return None;
                }
                call_target = Some((*callee, args.clone(), inst.result));
            }
            Op::Return { value } => {
                let (helper, _, call_res) = call_target.as_ref()?;
                if let Some(ret_v) = value
                    && let Some(cres) = call_res
                {
                    let mut cur = *ret_v;
                    let mut ok = cur == *cres;
                    for _ in 0..8 {
                        if ok {
                            break;
                        }
                        let Some(val) = module.value(cur) else {
                            break;
                        };
                        let ValueDef::Inst(ciid) = val.def else {
                            break;
                        };
                        let Some(cinst) = module.inst(ciid) else {
                            break;
                        };
                        match &cinst.op {
                            Op::Mov { src }
                            | Op::CheckCast { val: src, .. }
                            | Op::StaticCast { src, .. } => {
                                cur = *src;
                                ok = cur == *cres;
                            }
                            _ => break,
                        }
                    }
                    if !ok {
                        return None;
                    }
                }
                let _ = helper;
            }
            _ => return None,
        }
    }

    let (helper_fid, args, _) = call_target?;
    let helper_fd = module.func(helper_fid)?;
    let helper_name = sym_str(module, helper_fd.name);
    if !helper_fd.modifiers.contains(Modifiers::STATIC)
        || helper_fd.is_bodyless()
        || (!helper_fd.is_synthetic() && !helper_name.contains("lambda_invoke"))
    {
        return None;
    }
    if args.len() != expected_fields.len() + formal_count || helper_fd.params.len() != args.len() {
        return None;
    }

    // Leading `expected_fields.len()` args must match `this.<expected_fields[i]>` in order.
    for (i, exp_field) in expected_fields.iter().enumerate() {
        let mut cur = args[i];
        let mut matched = false;
        for _ in 0..8 {
            if field_loads.get(&cur) == Some(exp_field) {
                matched = true;
                break;
            }
            let Some(val) = module.value(cur) else {
                break;
            };
            let ValueDef::Inst(ciid) = val.def else {
                break;
            };
            let Some(cinst) = module.inst(ciid) else {
                break;
            };
            match &cinst.op {
                Op::Mov { src } | Op::CheckCast { val: src, .. } | Op::StaticCast { src, .. } => {
                    cur = *src;
                }
                _ => break,
            }
        }
        if !matched {
            return None;
        }
    }

    // Remaining `formal_count` args must forward `Param(1 + j)` without narrowing
    // `Object` to an erased generic type (`Set<Any>`, `Array<Any>`, etc.), which
    // would break contravariant callback typing at `Array.from(...)` call sites.
    for j in 0..formal_count {
        let fwd_val = args[expected_fields.len() + j];
        if chase_param_through_casts(module, fwd_val) != Some((1 + j) as u16) {
            return None;
        }
        if let Some(erek_ir::Ty::Static(StaticTy::Reference(hcid))) = helper_fd
            .sig
            .as_ref()
            .and_then(|s| s.param_tys.get(expected_fields.len() + j))
            .or_else(|| {
                helper_fd
                    .params
                    .get(expected_fields.len() + j)
                    .and_then(|&vid| module.value(vid))
                    .map(|v| &v.ty)
            })
        {
            let h_ty = format_static_class_ty(module, *hcid);
            if is_erased_fixed_array_elem_ty(&h_ty) {
                return None;
            }
        }
    }

    Some(helper_fid)
}

fn select_primary_invoke_method(module: &Module, invoke_methods: &[FuncId]) -> Option<FuncId> {
    if invoke_methods.is_empty() {
        return None;
    }
    if invoke_methods.len() == 1 {
        return Some(invoke_methods[0]);
    }
    // When `ets2panda` emits both a typed invoke (`$_invoke` / concrete scalar
    // types) and an `Object`-erased bridge (`invoke0`..`invokeN`) that calls
    // the sibling method on `this`, prefer the callee target (`$_invoke` or the
    // method with concrete non-`Object` signature types).
    let set: HashSet<FuncId> = invoke_methods.iter().copied().collect();
    let mut called_siblings: HashSet<FuncId> = HashSet::new();
    for &fid in invoke_methods {
        if let Some(fd) = module.func(fid) {
            for &bid in &fd.blocks {
                if let Some(bl) = module.block(bid) {
                    for &iid in &bl.insts {
                        if let Some(inst) = module.inst(iid) {
                            match &inst.op {
                                Op::CallStatic { callee, .. } | Op::CallVirt { callee, .. }
                                    if *callee != fid && set.contains(callee) =>
                                {
                                    called_siblings.insert(*callee);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }
    if called_siblings.len() == 1 {
        return called_siblings.into_iter().next();
    }
    invoke_methods
        .iter()
        .copied()
        .find(|&fid| {
            module
                .func(fid)
                .is_some_and(|fd| sym_str(module, fd.name) == "$_invoke")
        })
        .or_else(|| invoke_methods.first().copied())
}

/// Folded closure target `(body_func, kind, captures)` returned for an `ets2panda`
/// closure-carrier instantiation site.
pub(crate) type FoldedLambdaClosure = (FuncId, FunctionKind, Vec<(String, Expr)>);

impl StaticLambdaRegistry {
    /// Analyze `module` in `O(|Module|)` time to discover all foldable
    /// `ets2panda` closure-carrier classes and determine which carrier classes
    /// and delegated `lambda_invoke*` helpers have 100% folded uses.
    #[must_use]
    pub fn build(module: &Module) -> Self {
        let has_any_static = module.dialect == Dialect::StaticArkTS
            || module
                .functions
                .iter()
                .any(|f| f.dialect == Dialect::StaticArkTS);
        if !has_any_static {
            return Self::default();
        }

        let mut plans: HashMap<ClassId, StaticLambdaPlan> = HashMap::new();
        let mut leading_captured_params: HashMap<FuncId, usize> = HashMap::new();

        for (ci, cls) in module.classes.iter().enumerate() {
            let cid = ClassId::new(ci as u32);
            if !is_lambda_carrier_class_candidate(module, cls) {
                continue;
            }
            if cls
                .fields
                .iter()
                .any(|f| f.modifiers.contains(Modifiers::STATIC))
            {
                continue;
            }

            let mut ctors = Vec::new();
            let mut invokes = Vec::new();
            let mut disqualifying_method = false;

            for &fid in &cls.methods {
                let Some(fd) = module.func(fid) else {
                    disqualifying_method = true;
                    break;
                };
                let mname = sym_str(module, fd.name);
                if fd.role == erek_ir::FuncRole::ClassStaticInit || mname == "<cctor>" {
                    disqualifying_method = true;
                    break;
                }
                if fd.kind == FunctionKind::Constructor || mname == "<ctor>" {
                    ctors.push(fid);
                } else if !fd.is_bodyless()
                    && !fd.modifiers.contains(Modifiers::STATIC)
                    && (is_ets_function_invoke_name(&mname) || mname == "invoke")
                {
                    invokes.push(fid);
                } else {
                    disqualifying_method = true;
                    break;
                }
            }

            if disqualifying_method || ctors.len() > 1 || invokes.is_empty() {
                continue;
            }

            let (ctor_func, capture_arity, field_names) = if let Some(&ctor_fid) = ctors.first() {
                let Some((arity, fnames)) =
                    analyze_lambda_ctor_captures(module, cid, cls, ctor_fid)
                else {
                    continue;
                };
                (Some(ctor_fid), arity, fnames)
            } else if cls.fields.is_empty() {
                (None, 0, Vec::new())
            } else {
                continue;
            };

            let Some(primary_invoke) = select_primary_invoke_method(module, &invokes) else {
                continue;
            };

            // Disqualify any lambda carrier whose non-`<ctor>` methods mutate
            // `this.<field>` (mutable per-instance state rather than immutable
            // captured values, including secondary invoke bridge overloads).
            if invoke_mutates_own_fields(module, cid, cls) {
                continue;
            }

            let (body_func, binding, delegated_helper) = if let Some(helper_fid) =
                detect_delegated_lambda_helper(module, cid, cls, primary_invoke, &field_names)
            {
                if capture_arity > 0 {
                    leading_captured_params.insert(helper_fid, capture_arity);
                }
                (
                    helper_fid,
                    LambdaCaptureBinding::LeadingParams {
                        leading_count: capture_arity,
                    },
                    Some(helper_fid),
                )
            } else {
                (
                    primary_invoke,
                    LambdaCaptureBinding::ThisFields(field_names),
                    None,
                )
            };

            let arrow_kind = if is_static_async_func(module, body_func)
                || is_static_async_func(module, primary_invoke)
            {
                FunctionKind::AsyncArrow
            } else {
                FunctionKind::Arrow
            };

            plans.insert(
                cid,
                StaticLambdaPlan {
                    ctor_func,
                    capture_arity,
                    body_func,
                    arrow_kind,
                    binding,
                    delegated_helper,
                },
            );
        }

        if plans.is_empty() {
            let mut reg = Self::default();
            populate_static_nullability_hints(&mut reg, module);
            return reg;
        }

        // Verify that all uses of each candidate `cid` outside `cid` itself are
        // foldable `NewObject + <ctor>` pairs (or elidable `CheckCast`s), and
        // validate capture evaluation-invariance per `<ctor>` call site (`P1-7`).
        let mut disqualified: HashSet<ClassId> = HashSet::new();
        let mut has_unfolded_site: HashSet<ClassId> = HashSet::new();
        let mut folded_site_count: HashMap<ClassId, usize> = HashMap::new();
        let mut foldable_ctor_calls: HashSet<InstId> = HashSet::new();
        let mut helper_external_callers: HashSet<FuncId> = HashSet::new();

        for (ci, cls) in module.classes.iter().enumerate() {
            let owner_cid = ClassId::new(ci as u32);
            if !plans.contains_key(&owner_cid) && !cls.is_external() {
                for fld in &cls.fields {
                    if let Ty::Static(StaticTy::Reference(rcid)) = fld.ty
                        && plans.contains_key(&rcid)
                    {
                        disqualified.insert(rcid);
                    }
                }
            }
        }

        for (fi, fd) in module.functions.iter().enumerate() {
            let fd_id = FuncId::new(fi as u32);
            let owner_cid = fd.class_id;
            let in_lambda_cls = plans.contains_key(&owner_cid);

            if !in_lambda_cls
                && !fd.is_external()
                && let Some(sig) = &fd.sig
            {
                for pty in &sig.param_tys {
                    if let Ty::Static(StaticTy::Reference(rcid)) = pty
                        && plans.contains_key(rcid)
                    {
                        disqualified.insert(*rcid);
                    }
                }
                if let Some(Ty::Static(StaticTy::Reference(rcid))) = &sig.return_ty
                    && plans.contains_key(rcid)
                {
                    disqualified.insert(*rcid);
                }
            }

            let (live_user_counts, inst_block, mutated_param_slots) =
                precompute_func_capture_invariance(module, fd_id, fd);

            // Map `NewObject` results in each block to verify `<ctor>` pairing.
            for &bid in &fd.blocks {
                let Some(bl) = module.block(bid) else {
                    continue;
                };
                let mut block_new_lambdas: HashMap<ValueId, (ClassId, bool)> = HashMap::new();
                for &iid in &bl.insts {
                    let Some(inst) = module.inst(iid) else {
                        continue;
                    };
                    match &inst.op {
                        Op::NewObject { class } if plans.contains_key(class) => {
                            let plan = &plans[class];
                            if let Some(res) = inst.result {
                                let paired_immediately =
                                    plan.ctor_func.is_none() && plan.capture_arity == 0;
                                if paired_immediately {
                                    *folded_site_count.entry(*class).or_insert(0) += 1;
                                }
                                block_new_lambdas.insert(res, (*class, paired_immediately));
                            } else {
                                disqualified.insert(*class);
                            }
                        }
                        Op::CallStatic { callee, args } => {
                            if !in_lambda_cls {
                                helper_external_callers.insert(*callee);
                            }
                            if let Some(&raw_first_arg) = args.first()
                                && let first_arg = crate::recover::chase_mov(module, raw_first_arg)
                                && let Some((lcid, paired)) = block_new_lambdas.get_mut(&first_arg)
                                && !*paired
                            {
                                let plan = &plans[lcid];
                                if plan.ctor_func == Some(*callee)
                                    && args.len() == 1 + plan.capture_arity
                                    && !args[1..].contains(&first_arg)
                                    && inst.result.is_none_or(|r| {
                                        live_user_counts.get(&r).copied().unwrap_or(0) == 0
                                    })
                                {
                                    *paired = true;
                                    let all_caps_invariant = args[1..].iter().all(|&cap_v| {
                                        is_eval_invariant_capture_value(
                                            module,
                                            fd_id,
                                            in_lambda_cls.then_some(owner_cid),
                                            bid,
                                            cap_v,
                                            &live_user_counts,
                                            &inst_block,
                                            &mutated_param_slots,
                                        )
                                    });
                                    if all_caps_invariant {
                                        foldable_ctor_calls.insert(iid);
                                        *folded_site_count.entry(*lcid).or_insert(0) += 1;
                                    } else {
                                        has_unfolded_site.insert(*lcid);
                                    }
                                } else {
                                    disqualified.insert(*lcid);
                                }
                            }
                        }
                        Op::CheckCast { val, target, .. } => {
                            if !in_lambda_cls && plans.contains_key(target) {
                                let vc = crate::recover::chase_mov(module, *val);
                                let same_cls = matches!(
                                    module.value(vc).map(|v| &v.ty),
                                    Some(Ty::Static(StaticTy::Reference(c))) if c == target
                                );
                                if !same_cls {
                                    disqualified.insert(*target);
                                }
                            }
                        }
                        Op::LoadType { class }
                        | Op::StaticInstanceOf { target: class, .. }
                        | Op::LoadStaticField { class, .. }
                        | Op::StoreStaticField { class, .. } => {
                            if plans.contains_key(class) {
                                disqualified.insert(*class);
                            }
                        }
                        Op::LoadField { class, .. } | Op::StoreField { class, .. } => {
                            if *class != owner_cid && plans.contains_key(class) {
                                disqualified.insert(*class);
                            }
                        }
                        Op::CallVirt { callee, .. } if !in_lambda_cls => {
                            helper_external_callers.insert(*callee);
                        }
                        _ => {}
                    }
                }
                for (_, (lcid, paired)) in block_new_lambdas {
                    if !paired {
                        disqualified.insert(lcid);
                    }
                }
            }
        }

        let mut suppressed_classes = HashSet::new();
        let mut suppressed_helpers = HashSet::new();
        for (&cid, plan) in &plans {
            if !disqualified.contains(&cid) && !has_unfolded_site.contains(&cid) {
                suppressed_classes.insert(cid);
                if let Some(hfid) = plan.delegated_helper
                    && !helper_external_callers.contains(&hfid)
                {
                    suppressed_helpers.insert(hfid);
                }
            }
        }
        // Keep plans for carrier classes that are either 100% suppressed or have
        // at least one foldable direct-instance `<ctor>` site (delegated static
        // helpers require 100% helper suppression so standalone top-level helper
        // signatures keep all parameters when any carrier site stays unfolded).
        plans.retain(|cid, plan| {
            !disqualified.contains(cid)
                && (suppressed_classes.contains(cid)
                    || folded_site_count.get(cid).copied().unwrap_or(0) > 0)
                && plan
                    .delegated_helper
                    .is_none_or(|hfid| suppressed_helpers.contains(&hfid))
        });
        leading_captured_params.retain(|hfid, _| suppressed_helpers.contains(hfid));
        foldable_ctor_calls.retain(|&iid| {
            module.inst(iid).is_some_and(|inst| match &inst.op {
                Op::CallStatic { callee, .. } => module
                    .func(*callee)
                    .is_some_and(|cfd| plans.contains_key(&cfd.class_id)),
                _ => false,
            })
        });

        let mut reg = Self {
            plans,
            suppressed_classes,
            suppressed_helpers,
            leading_captured_params,
            foldable_ctor_calls,
            optional_undef_params: HashSet::new(),
            nullable_params: HashSet::new(),
            optional_undef_returns: HashSet::new(),
            nullable_returns: HashSet::new(),
            nullable_fields: HashSet::new(),
            optional_undef_fields: HashSet::new(),
        };
        populate_static_nullability_hints(&mut reg, module);
        reg
    }

    /// Look up the closure-class fold plan for `class_id`.
    #[inline]
    #[must_use]
    pub fn plan_of(&self, class_id: ClassId) -> Option<&StaticLambdaPlan> {
        self.plans.get(&class_id)
    }

    /// Whether `class_id` is 100% folded and suppressed from standalone class emission.
    #[inline]
    #[must_use]
    pub fn is_suppressed_class(&self, class_id: ClassId) -> bool {
        self.suppressed_classes.contains(&class_id)
    }

    /// Whether `<ctor>` call instruction `ctor_iid` passed module-wide capture
    /// evaluation-invariance analysis.
    #[inline]
    #[must_use]
    pub fn is_foldable_ctor_call(&self, ctor_iid: InstId) -> bool {
        self.foldable_ctor_calls.contains(&ctor_iid)
    }

    /// Format the `(capture_key, expr)` pairs stored on [`Expr::Closure::captures`]
    /// for a folded `new LambdaClass(cap_args...)` site, verifying that `ctor_iid`
    /// is foldable and every `Expr` in `cap_exprs` is evaluation-invariant.
    #[must_use]
    pub fn build_closure_captures_checked(
        &self,
        ctor_iid: InstId,
        class_id: ClassId,
        cap_exprs: Vec<Expr>,
        module: &Module,
        mutated_names: &HashSet<String>,
        in_enclosing_lambda_cls: bool,
    ) -> Option<FoldedLambdaClosure> {
        if !self.foldable_ctor_calls.contains(&ctor_iid) {
            return None;
        }
        // Never fall back to `new <SuppressedCarrier>(...)` when `class_id` was
        // already committed to `suppressed_classes` by module-wide SSA analysis.
        if !self.suppressed_classes.contains(&class_id)
            && !cap_exprs.iter().all(|e| {
                is_eval_invariant_capture_expr(e, module, mutated_names, in_enclosing_lambda_cls)
            })
        {
            return None;
        }
        self.build_closure_captures_unchecked(class_id, cap_exprs)
    }

    fn build_closure_captures_unchecked(
        &self,
        class_id: ClassId,
        cap_exprs: Vec<Expr>,
    ) -> Option<FoldedLambdaClosure> {
        let plan = self.plans.get(&class_id)?;
        if cap_exprs.len() != plan.capture_arity {
            return None;
        }
        let captures = match &plan.binding {
            LambdaCaptureBinding::ThisFields(fields) => fields
                .iter()
                .cloned()
                .zip(cap_exprs)
                .collect::<Vec<(String, Expr)>>(),
            LambdaCaptureBinding::LeadingParams { leading_count } => (0..*leading_count)
                .map(|i| format!("{PARAM_CAPTURE_PREFIX}{i}"))
                .zip(cap_exprs)
                .collect::<Vec<(String, Expr)>>(),
        };
        Some((plan.body_func, plan.arrow_kind, captures))
    }
}

fn populate_static_nullability_hints(reg: &mut StaticLambdaRegistry, module: &Module) {
    if module.dialect != Dialect::StaticArkTS
        && !module
            .functions
            .iter()
            .any(|fd| module.func_dialect(fd) == Dialect::StaticArkTS)
    {
        return;
    }

    // 1. Pre-compute concrete-class instance fields left uninitialized or assigned
    //    only `undefined` in `<ctor>` (`ESE0280`), so reads of `obj.<fld>` also
    //    propagate `| undefined` to downstream call parameters (`Bad_call_incompatible_parameter2`).
    for (ci, cls) in module.classes.iter().enumerate() {
        let cid = ClassId::new(ci as u32);
        if cls.is_external()
            || cls.role != ClassRole::Normal
            || is_static_global_class(module, cid)
            || cls.modifiers.intersects(
                Modifiers::INTERFACE
                    .union(Modifiers::ANNOTATION)
                    .union(Modifiers::ENUM)
                    .union(Modifiers::ABSTRACT),
            )
        {
            continue;
        }
        let ctor_fids: Vec<FuncId> = cls
            .methods
            .iter()
            .copied()
            .filter(|&fid| {
                module.func(fid).is_some_and(|fd| {
                    !fd.is_external()
                        && (fd.kind == FunctionKind::Constructor
                            || sym_str(module, fd.name) == "<ctor>")
                })
            })
            .collect();
        let mut non_undef_assigned: HashSet<FieldId> = HashSet::new();
        for &cfid in &ctor_fids {
            let Some(cfd) = module.func(cfid) else {
                continue;
            };
            for &bid in &cfd.blocks {
                let Some(bl) = module.block(bid) else {
                    continue;
                };
                for &iid in &bl.insts {
                    if let Some(inst) = module.inst(iid)
                        && let Op::StoreField {
                            obj,
                            class,
                            field,
                            val,
                        } = &inst.op
                        && *class == cid
                        && chase_param_through_casts(module, *obj) == Some(0)
                        && classify_null_sentinel(module, *val)
                            != Some(NullSentinelKind::NullOrUndefinedConst)
                    {
                        non_undef_assigned.insert(*field);
                    }
                }
            }
        }
        for (fi_idx, fld) in cls.fields.iter().enumerate() {
            if fld.is_external() || fld.modifiers.contains(Modifiers::STATIC) {
                continue;
            }
            let field_id = FieldId::new(fi_idx as u32);
            if !ctor_fids.is_empty()
                && fld.initial_value.is_none()
                && !non_undef_assigned.contains(&field_id)
            {
                reg.optional_undef_fields.insert((cid, field_id));
            }
        }
    }

    let classify_arg_null_undef = |v: ValueId,
                                   opt_flds: &HashSet<(ClassId, FieldId)>,
                                   null_flds: &HashSet<(ClassId, FieldId)>|
     -> (bool, bool) {
        let (mut u, mut n) = match classify_null_sentinel(module, v) {
            Some(NullSentinelKind::NullOrUndefinedConst) => (true, false),
            Some(NullSentinelKind::EtsNullValue) => (false, true),
            None => (false, false),
        };
        let cv = crate::recover::chase_mov(module, v);
        if let Some(val) = module.value(cv)
            && let ValueDef::Inst(diid) = val.def
            && let Some(dinst) = module.inst(diid)
            && let Op::LoadField { class, field, .. } | Op::LoadStaticField { class, field } =
                &dinst.op
        {
            u |= opt_flds.contains(&(*class, *field));
            n |= null_flds.contains(&(*class, *field));
        }
        (u, n)
    };

    for (fi, fd) in module.functions.iter().enumerate() {
        if module.func_dialect(fd) != Dialect::StaticArkTS {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        for &bid in &fd.blocks {
            let Some(bl) = module.block(bid) else {
                continue;
            };
            for &iid in &bl.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::CallStatic { callee, args } => {
                        for (idx, &a) in args.iter().enumerate() {
                            let (is_u, is_n) = classify_arg_null_undef(
                                a,
                                &reg.optional_undef_fields,
                                &reg.nullable_fields,
                            );
                            if is_u {
                                reg.optional_undef_params.insert((*callee, idx));
                            }
                            if is_n {
                                reg.nullable_params.insert((*callee, idx));
                            }
                        }
                    }
                    Op::CallVirt { callee, args, .. } => {
                        for (idx, &a) in args.iter().enumerate() {
                            let (is_u, is_n) = classify_arg_null_undef(
                                a,
                                &reg.optional_undef_fields,
                                &reg.nullable_fields,
                            );
                            if is_u {
                                reg.optional_undef_params.insert((*callee, 1 + idx));
                            }
                            if is_n {
                                reg.nullable_params.insert((*callee, 1 + idx));
                            }
                        }
                    }
                    Op::StaticCompare {
                        op: erek_ir::StaticCmpOp::Eq | erek_ir::StaticCmpOp::Ne,
                        lhs,
                        rhs,
                        ..
                    }
                    | Op::Compare {
                        op: CmpOp::Eq | CmpOp::NotEq | CmpOp::StrictEq | CmpOp::StrictNotEq,
                        lhs,
                        rhs,
                    }
                    | Op::EtsEquals { lhs, rhs, .. } => {
                        if let Some(p) = chase_param_through_casts(module, *lhs) {
                            match classify_null_sentinel(module, *rhs) {
                                Some(NullSentinelKind::NullOrUndefinedConst) => {
                                    reg.optional_undef_params.insert((fid, p as usize));
                                }
                                Some(NullSentinelKind::EtsNullValue) => {
                                    reg.nullable_params.insert((fid, p as usize));
                                }
                                None => {}
                            }
                        }
                        if let Some(p) = chase_param_through_casts(module, *rhs) {
                            match classify_null_sentinel(module, *lhs) {
                                Some(NullSentinelKind::NullOrUndefinedConst) => {
                                    reg.optional_undef_params.insert((fid, p as usize));
                                }
                                Some(NullSentinelKind::EtsNullValue) => {
                                    reg.nullable_params.insert((fid, p as usize));
                                }
                                None => {}
                            }
                        }
                    }
                    Op::EtsIsNullValue { val } => {
                        if let Some(p) = chase_param_through_casts(module, *val) {
                            reg.nullable_params.insert((fid, p as usize));
                        }
                    }
                    Op::StoreField {
                        class, field, val, ..
                    }
                    | Op::StoreStaticField { class, field, val } => {
                        if classify_null_sentinel(module, *val)
                            == Some(NullSentinelKind::EtsNullValue)
                        {
                            reg.nullable_fields.insert((*class, *field));
                        }
                    }
                    Op::Return { value: Some(v) } => match classify_null_sentinel(module, *v) {
                        Some(NullSentinelKind::NullOrUndefinedConst) => {
                            reg.optional_undef_returns.insert(fid);
                        }
                        Some(NullSentinelKind::EtsNullValue) => {
                            reg.nullable_returns.insert(fid);
                        }
                        None => {}
                    },
                    _ => {}
                }
            }
        }
    }

    // Forward call-site parameter hints from `0.1.0.7` `native <name>` stubs onto
    // their paired `%%async-<name>` implementation methods.
    for cls in &module.classes {
        let mut native_by_key: HashMap<(bool, String), FuncId> = HashMap::new();
        for &fid in &cls.methods {
            if let Some(fd) = module.func(fid)
                && fd.modifiers.contains(Modifiers::NATIVE)
                && fd.is_bodyless()
            {
                let is_st = fd.modifiers.contains(Modifiers::STATIC);
                native_by_key.insert((is_st, sym_str(module, fd.name)), fid);
            }
        }
        if native_by_key.is_empty() {
            continue;
        }
        for &fid in &cls.methods {
            let Some(fd) = module.func(fid) else {
                continue;
            };
            let raw = sym_str(module, fd.name);
            if let Some(base) = raw.strip_prefix("%%async-") {
                let is_st = fd.modifiers.contains(Modifiers::STATIC);
                if let Some(&nfid) = native_by_key.get(&(is_st, base.to_string())) {
                    let max_slots = fd
                        .sig
                        .as_ref()
                        .map(|s| s.param_tys.len())
                        .unwrap_or(fd.params.len())
                        .max(16);
                    for s in 0..max_slots {
                        if reg.optional_undef_params.contains(&(nfid, s)) {
                            reg.optional_undef_params.insert((fid, s));
                        }
                        if reg.nullable_params.contains(&(nfid, s)) {
                            reg.nullable_params.insert((fid, s));
                        }
                    }
                }
            }
        }
    }

    // Propagate widened parameters into stored fields and return types.
    for (fi, fd) in module.functions.iter().enumerate() {
        if module.func_dialect(fd) != Dialect::StaticArkTS {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        let val_nullability = |reg: &StaticLambdaRegistry, v: ValueId| -> (bool, bool) {
            let mut cur = crate::recover::chase_mov(module, v);
            for _ in 0..=module.values.len() {
                if let Some(val) = module.value(cur)
                    && let ValueDef::Inst(ciid) = val.def
                    && let Some(cinst) = module.inst(ciid)
                    && let Op::CheckCast {
                        val: inner,
                        non_null: false,
                        ..
                    } = cinst.op
                {
                    cur = crate::recover::chase_mov(module, inner);
                    continue;
                }
                break;
            }
            let (mut u, mut n) = match classify_null_sentinel(module, cur) {
                Some(NullSentinelKind::NullOrUndefinedConst) => (true, false),
                Some(NullSentinelKind::EtsNullValue) => (false, true),
                None => (false, false),
            };
            if let Some(p) = chase_param_through_casts(module, cur) {
                u |= reg.optional_undef_params.contains(&(fid, p as usize));
                n |= reg.nullable_params.contains(&(fid, p as usize));
            } else if let Some(val) = module.value(cur)
                && let ValueDef::Inst(piid) = val.def
                && let Some(pinst) = module.inst(piid)
            {
                match &pinst.op {
                    Op::Phi { entries } => {
                        for entry in entries {
                            match classify_null_sentinel(module, entry.value) {
                                Some(NullSentinelKind::NullOrUndefinedConst) => u = true,
                                Some(NullSentinelKind::EtsNullValue) => n = true,
                                None => {}
                            }
                            if let Some(p) = chase_param_through_casts(module, entry.value) {
                                u |= reg.optional_undef_params.contains(&(fid, p as usize));
                                n |= reg.nullable_params.contains(&(fid, p as usize));
                            }
                        }
                    }
                    Op::CallStatic { callee, .. } => {
                        u |= reg.optional_undef_returns.contains(callee);
                        n |= reg.nullable_returns.contains(callee);
                    }
                    Op::CallVirt {
                        callee, receiver, ..
                    } => {
                        u |= reg.optional_undef_returns.contains(callee);
                        n |= reg.nullable_returns.contains(callee);
                        let rc = crate::recover::chase_mov(module, *receiver);
                        if let Some(Ty::Static(StaticTy::Reference(rcid))) =
                            module.value(rc).map(|rv| &rv.ty)
                            && let Some(plan) = reg.plans.get(rcid)
                        {
                            u |= reg.optional_undef_returns.contains(&plan.body_func);
                            n |= reg.nullable_returns.contains(&plan.body_func);
                        }
                    }
                    _ => {}
                }
            }
            (u, n)
        };

        for &bid in &fd.blocks {
            let Some(bl) = module.block(bid) else {
                continue;
            };
            for &iid in &bl.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StoreField {
                        class, field, val, ..
                    } => {
                        if val_nullability(reg, *val).1 {
                            reg.nullable_fields.insert((*class, *field));
                        }
                    }
                    Op::StoreStaticField { class, field, val } => {
                        let (is_u, is_n) = val_nullability(reg, *val);
                        if is_n {
                            reg.nullable_fields.insert((*class, *field));
                        }
                        if is_u
                            && module
                                .class(*class)
                                .and_then(|c| c.fields.get(field.index()))
                                .is_some_and(|fld| fld.initial_value.is_none())
                        {
                            reg.optional_undef_fields.insert((*class, *field));
                        }
                    }
                    Op::Return { value: Some(v) } => {
                        let (u, n) = val_nullability(reg, *v);
                        if u {
                            reg.optional_undef_returns.insert(fid);
                        }
                        if n {
                            reg.nullable_returns.insert(fid);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

fn invoke_mutates_own_fields(module: &Module, class_id: ClassId, cls: &ClassData) -> bool {
    for &fid in &cls.methods {
        let Some(fd) = module.func(fid) else {
            continue;
        };
        if fd.kind == FunctionKind::Constructor || sym_str(module, fd.name) == "<ctor>" {
            continue;
        }
        for &bid in &fd.blocks {
            let Some(bl) = module.block(bid) else {
                continue;
            };
            for &iid in &bl.insts {
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                match &inst.op {
                    Op::StoreField { class, .. } if *class == class_id => return true,
                    Op::EtsStoreByName { obj, .. }
                        if chase_param_through_casts(module, *obj) == Some(0) =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

fn is_scalar_const(c: ConstView<'_>) -> bool {
    matches!(
        c,
        ConstView::Undefined
            | ConstView::Null
            | ConstView::Bool(_)
            | ConstView::Int32(_)
            | ConstView::Int64(_)
            | ConstView::UInt64(_)
            | ConstView::Float32(_)
            | ConstView::Number(_)
            | ConstView::String(_)
            | ConstView::BigInt(_)
    )
}

fn precompute_func_capture_invariance(
    module: &Module,
    func_id: FuncId,
    fd: &erek_ir::function::FunctionData,
) -> (
    HashMap<ValueId, usize>,
    HashMap<InstId, BlockId>,
    HashSet<u16>,
) {
    let mut live_users: HashMap<ValueId, usize> = HashMap::new();
    let mut inst_block: HashMap<InstId, BlockId> = HashMap::new();
    let mut written_bare_names: HashSet<String> = HashSet::new();
    let mut lazy_scopes: Option<crate::names::NameScopes> = None;
    let mut lazy_mod_slots: Option<BTreeMap<u32, String>> = None;

    for &bid in &fd.blocks {
        let Some(bl) = module.block(bid) else {
            continue;
        };
        for &iid in &bl.insts {
            inst_block.insert(iid, bid);
            let Some(inst) = module.inst(iid) else {
                continue;
            };
            if crate::recover::is_statically_elided_inst(module, func_id, &inst.op) {
                continue;
            }
            inst.op.for_each_operand(|v| {
                *live_users.entry(v).or_insert(0) += 1;
            });
            match &inst.op {
                Op::Phi { .. } => {
                    if let Some(dbg) = &fd.debug
                        && let Some(lname) = crate::names::local_name_in(module, dbg, iid)
                    {
                        written_bare_names.insert(sanitize(&lname));
                    }
                    if let Some(res) = inst.result {
                        written_bare_names.insert(format!("v{}", res.index()));
                    }
                }
                Op::PutLexVar { .. } => {
                    let scopes = lazy_scopes
                        .get_or_insert_with(|| crate::names::NameScopes::build(module, func_id));
                    if let Some(n) = scopes.name_of(iid) {
                        written_bare_names.insert(sanitize(n));
                    }
                }
                Op::StoreModuleVar { index, .. } => {
                    let slots = lazy_mod_slots
                        .get_or_insert_with(|| crate::names::module_slot_names(module));
                    if let Some(n) = slots.get(index) {
                        written_bare_names.insert(sanitize(n));
                    } else {
                        written_bare_names.insert(format!("m{index}"));
                    }
                    if let Some(esm) = module.class_es_module(fd.class_id) {
                        for exp in &esm.exports {
                            if let erek_ir::ExportDecl::Local { local_name, .. } = exp {
                                written_bare_names.insert(sanitize(&sym_str(module, *local_name)));
                            }
                        }
                    }
                }
                Op::StoreGlobal { name, .. }
                | Op::StoreGlobalRecord { name, .. }
                | Op::TryStoreGlobal { name, .. } => {
                    written_bare_names.insert(sanitize(&sym_str(module, *name)));
                }
                Op::StoreStaticField { class, field, .. }
                    if is_static_global_class(module, *class) =>
                {
                    let raw = static_field_raw_name(module, *class, *field);
                    written_bare_names.insert(sanitize_static_field_name(&raw));
                }
                _ => {}
            }
        }
    }

    let mut mutated_param_slots: HashSet<u16> = HashSet::new();
    if !written_bare_names.is_empty() {
        let implicit = erek_ir::frame::FrameSlots::of(module, fd)
            .implicit_count()
            .min(fd.params.len());
        for i in implicit..fd.params.len() {
            let explicit_opt = fd.debug.as_ref().and_then(|dbg| {
                if dbg.param_names.len() == fd.params.len() {
                    dbg.param_names.get(i)
                } else {
                    dbg.param_names.get(i - implicit)
                }
            });
            let pname = match explicit_opt {
                Some(&psym) => sanitize(&sym_str(module, psym)),
                None => format!("p{i}"),
            };
            if written_bare_names.contains(&pname) {
                mutated_param_slots.insert(i as u16);
            }
        }
    }

    (live_users, inst_block, mutated_param_slots)
}

#[expect(
    clippy::too_many_arguments,
    reason = "SSA capture invariance threads module, enclosing func/lambda class, block, and precomputed tables"
)]
fn is_eval_invariant_capture_value(
    module: &Module,
    func_id: FuncId,
    owner_lambda_cid: Option<ClassId>,
    ctor_block: BlockId,
    raw_cap: ValueId,
    live_user_counts: &HashMap<ValueId, usize>,
    inst_block: &HashMap<InstId, BlockId>,
    mutated_param_slots: &HashSet<u16>,
) -> bool {
    let vc = crate::recover::chase_mov(module, raw_cap);
    let Some(val) = module.value(vc) else {
        return false;
    };
    match val.def {
        ValueDef::Const(cid) => module.consts.get(cid).is_some_and(is_scalar_const),
        ValueDef::Param(pidx) => !mutated_param_slots.contains(&pidx),
        ValueDef::ExceptionParam(_) => false,
        ValueDef::Inst(def_iid) => {
            let Some(def_inst) = module.inst(def_iid) else {
                return false;
            };
            if matches!(
                def_inst.op,
                Op::Phi { .. }
                    | Op::GetLexVar { .. }
                    | Op::TryGetGlobal { .. }
                    | Op::LoadModuleVar { .. }
            ) {
                return false;
            }
            if matches!(def_inst.op, Op::EtsNullValue) {
                return true;
            }
            if let Op::LoadConst(cid) = &def_inst.op {
                return module.consts.get(*cid).is_some_and(is_scalar_const);
            }
            // Reading an enclosing lambda carrier's own immutable capture field
            // (`this.<capField>`) to forward into a nested lambda carrier is
            // evaluation-invariant across creation vs invocation.
            if let Some(lcid) = owner_lambda_cid
                && let Op::LoadField { obj, class, .. } = &def_inst.op
                && *class == lcid
                && chase_param_through_casts(module, *obj) == Some(0)
            {
                return true;
            }
            if crate::recover::is_statically_elided_inst(module, func_id, &def_inst.op)
                || crate::recover::is_statement_op(&def_inst.op)
            {
                return false;
            }
            // Only evaluation-invariant when Stage A materializes `vc` eagerly
            // as an immutable `const` `Expr::Temp` prior to `<ctor>` (either an
            // inline-barrier op such as `CallStatic`, a cross-block SSA value,
            // or a multi-use SSA value — never a single-use inlineable heap
            // load or arithmetic expression like `obj.x`, `arr[i]`, or `a / b`).
            crate::recover::inline_barrier(&def_inst.op)
                || inst_block.get(&def_iid) != Some(&ctor_block)
                || live_user_counts.get(&vc).copied().unwrap_or(0) >= 2
        }
    }
}

/// Whether a recovered capture `Expr` is evaluation-invariant across closure
/// creation vs invocation (`Expr::Lit` scalar, immutable non-`Phi` `Expr::Temp`,
/// unmutated `Expr::Ident`, or `this.<capField>` inside an enclosing lambda carrier).
#[must_use]
pub fn is_eval_invariant_capture_expr(
    expr: &Expr,
    module: &Module,
    mutated_names: &HashSet<String>,
    in_enclosing_lambda_cls: bool,
) -> bool {
    match expr {
        Expr::Lit(
            Lit::Undefined
            | Lit::Null
            | Lit::Bool(_)
            | Lit::Number(_)
            | Lit::Int64(_)
            | Lit::UInt64(_)
            | Lit::String(_)
            | Lit::Utf16(_)
            | Lit::BigInt(_),
        ) => true,
        Expr::Temp { value, name } => {
            if mutated_names.contains(name) {
                return false;
            }
            let vc = crate::recover::chase_mov(module, *value);
            match module.value(vc).map(|v| v.def) {
                Some(ValueDef::Inst(diid)) => module.inst(diid).is_some_and(|i| {
                    !matches!(
                        i.op,
                        Op::Phi { .. }
                            | Op::GetLexVar { .. }
                            | Op::TryGetGlobal { .. }
                            | Op::LoadModuleVar { .. }
                    )
                }),
                _ => false,
            }
        }
        Expr::Ident(name) => !mutated_names.contains(name),
        Expr::PropName { object, .. }
            if in_enclosing_lambda_cls
                && matches!(object.as_ref(), Expr::Ident(id) if id == "this") =>
        {
            true
        }
        _ => false,
    }
}

/// Clone `nodes` and substitute static closure captures (`this.<field>` reads/writes
/// or `param$<i>` formal parameter names from `params[hidden..hidden + k]`) with
/// the captured outer expressions in `captures`, using explicit heap workstacks
/// with zero recursion.
#[must_use]
pub(crate) fn substitute_static_arrow_captures(
    nodes: &[SNode],
    rf_params: &[String],
    hidden_params: usize,
    captures: &[(String, Expr)],
) -> (Vec<SNode>, Option<Vec<String>>) {
    if captures.is_empty() {
        return (nodes.to_vec(), None);
    }
    let mut this_field_map: HashMap<&str, &Expr> = HashMap::new();
    let mut param_name_map: HashMap<&str, &Expr> = HashMap::new();
    let start = hidden_params.min(rf_params.len());
    let visible = &rf_params[start..];
    let mut leading_cap_count = 0usize;

    for (key, val) in captures {
        if let Some(idx_str) = key.strip_prefix(PARAM_CAPTURE_PREFIX) {
            if let Ok(idx) = idx_str.parse::<usize>()
                && let Some(pname) = visible.get(idx)
            {
                param_name_map.insert(pname.as_str(), val);
                leading_cap_count = leading_cap_count.max(idx + 1);
            }
        } else {
            this_field_map.insert(key.as_str(), val);
        }
    }

    let mut cloned = nodes.to_vec();
    if this_field_map.is_empty() && param_name_map.is_empty() {
        return (cloned, None);
    }

    // Alpha-rename any visible arrow formal parameter or inner local/loop/catch
    // binding that shadows an outer captured identifier (`c04`, `AliasFunction`,
    // `ArrowFunctionRuntime`).
    let mut cap_idents: HashSet<String> = HashSet::new();
    for (_, val) in captures {
        let mut estack = vec![val];
        while let Some(cur) = estack.pop() {
            if let Expr::Ident(n) | Expr::Temp { name: n, .. } = cur
                && n != "this"
            {
                cap_idents.insert(n.clone());
            }
            estack.extend(expr_children(cur));
        }
    }
    let mut body_idents: HashSet<String> = cap_idents.clone();
    for p in rf_params {
        body_idents.insert(p.trim_start_matches("...").to_string());
    }
    collect_all_snode_ident_names(&cloned, &mut body_idents);

    let mint_alpha_fresh = |base: &str, tag: &str, used: &mut HashSet<String>| -> String {
        let mut suffix = 0usize;
        loop {
            let cand = if suffix == 0 {
                format!("{base}${tag}")
            } else {
                format!("{base}${tag}{suffix}")
            };
            if !used.contains(&cand) {
                used.insert(cand.clone());
                return cand;
            }
            suffix += 1;
        }
    };

    let mut alpha_renames: HashMap<String, String> = HashMap::new();
    let mut overridden_params: Option<Vec<String>> = None;
    let arrow_formal_start = (start + leading_cap_count).min(rf_params.len());
    for idx in arrow_formal_start..rf_params.len() {
        let pname = &rf_params[idx];
        let (prefix, raw_pname) = pname
            .strip_prefix("...")
            .map_or(("", pname.as_str()), |rest| ("...", rest));
        if raw_pname != "this"
            && cap_idents.contains(raw_pname)
            && !param_name_map.contains_key(raw_pname)
        {
            let fresh = mint_alpha_fresh(raw_pname, "arg", &mut body_idents);
            let new_vec = overridden_params.get_or_insert_with(|| rf_params.to_vec());
            new_vec[idx] = format!("{prefix}{fresh}");
            alpha_renames.insert(raw_pname.to_string(), fresh);
        }
    }

    collect_colliding_local_bindings(
        &cloned,
        &cap_idents,
        &param_name_map,
        &mut body_idents,
        &mut alpha_renames,
        &mint_alpha_fresh,
    );

    if !alpha_renames.is_empty() {
        apply_alpha_renames_in_nodes(&mut cloned, &alpha_renames);
    }

    let mut subst_in_expr = |root: &mut Expr| {
        let mut stack: Vec<&mut Expr> = vec![root];
        while let Some(cur) = stack.pop() {
            let replacement: Option<Expr> = match cur {
                Expr::PropName { object, name, .. } if matches!(object.as_ref(), Expr::Ident(id) if id == "this") => {
                    this_field_map.get(name.as_str()).map(|e| (*e).clone())
                }
                Expr::Ident(name) | Expr::Temp { name, .. } => {
                    param_name_map.get(name.as_str()).map(|e| (*e).clone())
                }
                _ => None,
            };
            if let Some(rep) = replacement {
                *cur = rep;
                continue;
            }
            stack.extend(expr_children_mut(cur));
        }
    };

    let mut nstack: Vec<&mut [SNode]> = vec![&mut cloned];
    while let Some(slice) = nstack.pop() {
        let Some((first, rest)) = slice.split_first_mut() else {
            continue;
        };
        if !rest.is_empty() {
            nstack.push(rest);
        }
        match first {
            SNode::Stmts(leaves) => {
                for leaf in leaves.iter_mut() {
                    // Rewrite `this.<capField> = rhs;` when `capField` captured an outer `Ident`.
                    let mut rewritten_assign: Option<Leaf> = None;
                    if let Leaf::Raw(Stmt::StoreProp {
                        object,
                        name,
                        value,
                        ..
                    }) = leaf
                        && matches!(object, Expr::Ident(id) if id == "this")
                        && let Some(
                            Expr::Ident(target_ident)
                            | Expr::Temp {
                                name: target_ident, ..
                            },
                        ) = this_field_map.get(name.as_str()).copied()
                    {
                        let mut new_rhs = value.clone();
                        subst_in_expr(&mut new_rhs);
                        rewritten_assign = Some(Leaf::Assign {
                            target: target_ident.clone(),
                            value: new_rhs,
                        });
                    }
                    if let Some(new_leaf) = rewritten_assign {
                        *leaf = new_leaf;
                        continue;
                    }
                    subst_leaf_exprs_mut(leaf, &mut subst_in_expr);
                }
            }
            SNode::If {
                cond,
                then,
                otherwise,
            } => {
                subst_in_expr(cond);
                nstack.push(otherwise);
                nstack.push(then);
            }
            SNode::While { cond, body, .. } => {
                if let Some(c) = cond {
                    subst_in_expr(c);
                }
                nstack.push(body);
            }
            SNode::DoWhile { body, cond, .. } => {
                subst_in_expr(cond);
                nstack.push(body);
            }
            SNode::ForOf { iter, body, .. } => {
                subst_in_expr(iter);
                nstack.push(body);
            }
            SNode::ForIn { obj, body, .. } => {
                subst_in_expr(obj);
                nstack.push(body);
            }
            SNode::Block(body) | SNode::Labeled { body, .. } => nstack.push(body),
            SNode::Try {
                body,
                catches,
                finally,
                ..
            } => {
                if let Some(fin) = finally {
                    nstack.push(fin);
                }
                for c in catches.iter_mut().rev() {
                    nstack.push(&mut c.body);
                }
                nstack.push(body);
            }
            SNode::Switch { disc, cases } => {
                subst_in_expr(disc);
                for c in cases.iter_mut().rev() {
                    for t in &mut c.tests {
                        subst_in_expr(t);
                    }
                    nstack.push(&mut c.body);
                }
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }

    (cloned, overridden_params)
}

fn collect_all_snode_ident_names(nodes: &[SNode], out: &mut HashSet<String>) {
    fn collect_expr(root: &Expr, out: &mut HashSet<String>) {
        let mut estack = vec![root];
        while let Some(cur) = estack.pop() {
            if let Expr::Ident(n) | Expr::Temp { name: n, .. } = cur {
                out.insert(n.clone());
            }
            estack.extend(expr_children(cur));
        }
    }
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::Declare { name, value, .. }) => {
                                out.insert(name.clone());
                                collect_expr(value, out);
                            }
                            Leaf::Raw(Stmt::PhiDecl { name, .. } | Stmt::CatchBind { name }) => {
                                out.insert(name.clone());
                            }
                            Leaf::Raw(Stmt::PhiAssign { target, value, .. }) => {
                                out.insert(target.clone());
                                collect_expr(value, out);
                            }
                            Leaf::Decl { name, value, .. } => {
                                out.insert(name.clone());
                                if let Some(v) = value {
                                    collect_expr(v, out);
                                }
                            }
                            Leaf::Assign { target, value } => {
                                out.insert(target.clone());
                                collect_expr(value, out);
                            }
                            Leaf::Destructure { obj, keys, rest } => {
                                collect_expr(obj, out);
                                for (_, target) in keys {
                                    out.insert(target.clone());
                                }
                                out.insert(rest.clone());
                            }
                            Leaf::ObjDestructure { obj, keys, .. } => {
                                collect_expr(obj, out);
                                for (_, target) in keys {
                                    out.insert(target.clone());
                                }
                            }
                            Leaf::Raw(Stmt::LexStore { name, value, .. }) => {
                                out.insert(name.clone());
                                collect_expr(value, out);
                            }
                            Leaf::Raw(
                                Stmt::Expr(e)
                                | Stmt::Return(Some(e))
                                | Stmt::Throw(e)
                                | Stmt::GlobalStore { value: e, .. },
                            ) => collect_expr(e, out),
                            Leaf::Raw(
                                Stmt::StoreProp { object, value, .. }
                                | Stmt::StorePrivate { object, value, .. },
                            ) => {
                                collect_expr(object, out);
                                collect_expr(value, out);
                            }
                            Leaf::Raw(
                                Stmt::StoreIndex {
                                    object,
                                    index: k,
                                    value,
                                    ..
                                }
                                | Stmt::StoreDyn {
                                    object,
                                    key: k,
                                    value,
                                    ..
                                },
                            ) => {
                                collect_expr(object, out);
                                collect_expr(k, out);
                                collect_expr(value, out);
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    collect_expr(cond, out);
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        collect_expr(c, out);
                    }
                    stack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    collect_expr(cond, out);
                    stack.push(body);
                }
                SNode::ForOf {
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    out.insert(binding.clone());
                    collect_expr(iter, out);
                    stack.push(body);
                }
                SNode::ForIn { binding, obj, body } => {
                    out.insert(binding.clone());
                    collect_expr(obj, out);
                    stack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches {
                        if let Some(bname) = &c.binding {
                            out.insert(bname.clone());
                        }
                        stack.push(&c.body);
                    }
                    stack.push(b);
                }
                SNode::Switch { disc, cases } => {
                    collect_expr(disc, out);
                    for c in cases {
                        for t in &c.tests {
                            collect_expr(t, out);
                        }
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

fn collect_colliding_local_bindings(
    nodes: &[SNode],
    cap_idents: &HashSet<String>,
    param_name_map: &HashMap<&str, &Expr>,
    body_idents: &mut HashSet<String>,
    alpha_renames: &mut HashMap<String, String>,
    mint_fresh: &impl Fn(&str, &str, &mut HashSet<String>) -> String,
) {
    let mut register = |bname: &str| {
        if bname != "this"
            && cap_idents.contains(bname)
            && !param_name_map.contains_key(bname)
            && !alpha_renames.contains_key(bname)
        {
            let fresh = mint_fresh(bname, "loc", body_idents);
            alpha_renames.insert(bname.to_string(), fresh);
        }
    };
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Decl { name, .. }
                            | Leaf::Raw(
                                Stmt::Declare { name, .. }
                                | Stmt::PhiDecl { name, .. }
                                | Stmt::CatchBind { name }
                                | Stmt::LexStore {
                                    own: true, name, ..
                                },
                            ) => register(name),
                            Leaf::Raw(Stmt::ScopePush { names }) => {
                                for slot in names.iter().flatten() {
                                    register(slot);
                                }
                            }
                            Leaf::Destructure { keys, rest, .. } => {
                                for (_, target) in keys {
                                    register(target);
                                }
                                register(rest);
                            }
                            Leaf::ObjDestructure { keys, .. } => {
                                for (_, target) in keys {
                                    register(target);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { body, .. }
                | SNode::DoWhile { body, .. }
                | SNode::Block(body)
                | SNode::Labeled { body, .. } => stack.push(body),
                SNode::ForOf { binding, body, .. } | SNode::ForIn { binding, body, .. } => {
                    register(binding);
                    stack.push(body);
                }
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches.iter().rev() {
                        if let Some(bname) = &c.binding {
                            register(bname);
                        }
                        stack.push(&c.body);
                    }
                    stack.push(body);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases.iter().rev() {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

fn apply_alpha_renames_in_nodes(nodes: &mut [SNode], renames: &HashMap<String, String>) {
    let rename_ident = |ident: &mut String| {
        if let Some(rep) = renames.get(ident.as_str()) {
            *ident = rep.clone();
        }
    };
    let mut rename_expr = |root: &mut Expr| {
        let mut stack: Vec<&mut Expr> = vec![root];
        while let Some(cur) = stack.pop() {
            if let Expr::Ident(name) | Expr::Temp { name, .. } = cur
                && let Some(rep) = renames.get(name.as_str())
            {
                *name = rep.clone();
            }
            stack.extend(expr_children_mut(cur));
        }
    };

    let mut nstack: Vec<&mut [SNode]> = vec![nodes];
    while let Some(slice) = nstack.pop() {
        let Some((first, rest)) = slice.split_first_mut() else {
            continue;
        };
        if !rest.is_empty() {
            nstack.push(rest);
        }
        match first {
            SNode::Stmts(leaves) => {
                for leaf in leaves.iter_mut() {
                    match leaf {
                        Leaf::Decl { name, .. } => rename_ident(name),
                        Leaf::Assign { target, .. } => rename_ident(target),
                        Leaf::Destructure { keys, rest, .. } => {
                            for (_, target) in keys {
                                rename_ident(target);
                            }
                            rename_ident(rest);
                        }
                        Leaf::ObjDestructure { keys, .. } => {
                            for (_, target) in keys {
                                rename_ident(target);
                            }
                        }
                        Leaf::Raw(
                            Stmt::Declare { name, .. }
                            | Stmt::PhiDecl { name, .. }
                            | Stmt::CatchBind { name }
                            | Stmt::LexStore { name, .. },
                        ) => rename_ident(name),
                        Leaf::Raw(Stmt::PhiAssign { target, .. }) => rename_ident(target),
                        Leaf::Raw(Stmt::ScopePush { names }) => {
                            for slot in names.iter_mut().flatten() {
                                rename_ident(slot);
                            }
                        }
                        Leaf::Raw(_) => {}
                    }
                    subst_leaf_exprs_mut(leaf, &mut rename_expr);
                }
            }
            SNode::If {
                cond,
                then,
                otherwise,
            } => {
                rename_expr(cond);
                nstack.push(otherwise);
                nstack.push(then);
            }
            SNode::While { cond, body, .. } => {
                if let Some(c) = cond {
                    rename_expr(c);
                }
                nstack.push(body);
            }
            SNode::DoWhile { body, cond, .. } => {
                rename_expr(cond);
                nstack.push(body);
            }
            SNode::ForOf {
                binding,
                iter,
                body,
                ..
            } => {
                rename_ident(binding);
                rename_expr(iter);
                nstack.push(body);
            }
            SNode::ForIn { binding, obj, body } => {
                rename_ident(binding);
                rename_expr(obj);
                nstack.push(body);
            }
            SNode::Block(body) | SNode::Labeled { body, .. } => nstack.push(body),
            SNode::Try {
                body,
                catches,
                finally,
                ..
            } => {
                if let Some(fin) = finally {
                    nstack.push(fin);
                }
                for c in catches.iter_mut().rev() {
                    if let Some(bname) = &mut c.binding {
                        rename_ident(bname);
                    }
                    nstack.push(&mut c.body);
                }
                nstack.push(body);
            }
            SNode::Switch { disc, cases } => {
                rename_expr(disc);
                for c in cases.iter_mut().rev() {
                    for t in &mut c.tests {
                        rename_expr(t);
                    }
                    nstack.push(&mut c.body);
                }
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }
}

fn subst_leaf_exprs_mut(leaf: &mut Leaf, f: &mut impl FnMut(&mut Expr)) {
    match leaf {
        Leaf::Raw(s) => match s {
            Stmt::Declare { value, .. } | Stmt::PhiAssign { value, .. } => f(value),
            Stmt::Expr(e) => f(e),
            Stmt::StoreProp { object, value, .. } => {
                f(object);
                f(value);
            }
            Stmt::StoreIndex {
                object,
                index,
                value,
                ..
            } => {
                f(object);
                f(index);
                f(value);
            }
            Stmt::StoreDyn {
                object, key, value, ..
            } => {
                f(object);
                f(key);
                f(value);
            }
            Stmt::DefineMethod { object, func, .. } => {
                f(object);
                f(func);
            }
            Stmt::StorePrivate { object, value, .. } => {
                f(object);
                f(value);
            }
            Stmt::StoreSuper { key, value, .. } => {
                if let Some(k) = key {
                    f(k);
                }
                f(value);
            }
            Stmt::LexStore { value, .. }
            | Stmt::GlobalStore { value, .. }
            | Stmt::ModuleStore { value, .. } => f(value),
            Stmt::Throw(e) | Stmt::ThrowIfNotObject { value: e, .. } => f(e),
            Stmt::Return(Some(e)) => f(e),
            Stmt::CondBranch { cond, .. } => f(cond),
            Stmt::Switch { disc, cases, .. } => {
                f(disc);
                for (ce, _) in cases {
                    f(ce);
                }
            }
            _ => {}
        },
        Leaf::Destructure { obj, .. } | Leaf::ObjDestructure { obj, .. } => f(obj),
        Leaf::Decl {
            value: Some(val), ..
        }
        | Leaf::Assign { value: val, .. } => f(val),
        Leaf::Decl { value: None, .. } => {}
    }
}

// ── Stage-B Static Desugaring Folds ─────────────────────────────────────────

/// Run all `Dialect::StaticArkTS`-specific Stage-B desugaring folds over `body`
/// (completely isolated from `Dialect::DynamicEcma`).
pub(crate) fn fold_static_func(
    module: &Module,
    func_id: FuncId,
    params: &[String],
    body: &mut Vec<SNode>,
    stats: &mut FoldStats,
) {
    fold_static_async(module, func_id, body, stats);
    fold_static_array_literals(body, stats);
    fold_static_boolean_conditions(module, func_id, params, body);
    crate::folds::fold_with_params_for_static(body, params, stats);
    fold_static_inline_arrows(body);
    propagate_static_checkcasts(module, func_id, params, body);
    crate::folds::unnest_deep_abrupt_else_chains(body);
    pin_unlabeled_jumps_across_labeled_blocks(body);
}

fn next_non_elided_idx(leaves: &[Leaf], start: usize) -> Option<usize> {
    (start..leaves.len()).find(|&i| !matches!(leaves[i], Leaf::Raw(Stmt::Elided { .. })))
}

fn matches_temp_or_ident(expr: &Expr, vid: ValueId, name: &str) -> bool {
    match expr {
        Expr::Temp { value, .. } => *value == vid,
        Expr::Ident(n) => n == name,
        _ => false,
    }
}

/// Fold `ets.async.{await,unpack,resolve,reject}` coroutine primitives into
/// idiomatic ArkTS 1.2 `await p`, `return v;` / `return;`, and `throw err;`.
fn fold_static_async(
    module: &Module,
    func_id: FuncId,
    body: &mut Vec<SNode>,
    stats: &mut FoldStats,
) {
    let void_return = is_void_async_return(module, func_id);

    // 1. Fold inlined `EtsAsync(Unpack, EtsAsync(Await, p))` expressions.
    let mut fold_expr_async = |root: &mut Expr| {
        let mut stack: Vec<&mut Expr> = vec![root];
        while let Some(cur) = stack.pop() {
            if let Expr::EtsAsync {
                kind: EtsAsyncKind::Unpack,
                arg,
                ..
            } = cur
                && let Expr::EtsAsync {
                    kind: EtsAsyncKind::Await,
                    arg: inner_p,
                    ..
                } = arg.as_mut()
            {
                let p = std::mem::replace(inner_p.as_mut(), Expr::SuperMarker);
                *cur = Expr::Await {
                    value: Box::new(p),
                    uncaught: false,
                };
                stats.async_machine_sites += 1;
            }
            stack.extend(expr_children_mut(cur));
        }
    };
    walk_all_exprs_mut(body, &mut fold_expr_async);

    // 2. Count SSA temp uses so we only consume single-use `Await` / `Resolve` /
    //    `Reject` temporaries.
    let mut temp_uses: BTreeMap<ValueId, usize> = BTreeMap::new();
    count_temp_uses(body, &mut temp_uses);

    walk_stmts_runs_mut(body, |leaves| {
        let mut i = 0usize;
        while i < leaves.len() {
            // Pattern A1: `const t_await = EtsAsync(Await, p); ... EtsAsync(Unpack, t_await | p)`
            let await_decl = match &leaves[i] {
                Leaf::Raw(Stmt::Declare {
                    name,
                    mutable: false,
                    value:
                        Expr::EtsAsync {
                            kind: EtsAsyncKind::Await,
                            arg,
                            ..
                        },
                    value_id,
                }) => Some((Some((*value_id, name.clone())), (**arg).clone())),
                Leaf::Raw(Stmt::Expr(Expr::EtsAsync {
                    kind: EtsAsyncKind::Await,
                    arg,
                    ..
                })) => Some((None, (**arg).clone())),
                _ => None,
            };

            if let Some((await_binding, promise_expr)) = await_decl
                && let Some(j) = next_non_elided_idx(leaves, i + 1)
            {
                let can_consume_await = match &await_binding {
                    Some((vid, _)) => temp_uses.get(vid).copied().unwrap_or(0) <= 1,
                    None => true,
                };
                if can_consume_await {
                    let matched_unpack = match &leaves[j] {
                        Leaf::Raw(Stmt::Declare {
                            value:
                                Expr::EtsAsync {
                                    kind: EtsAsyncKind::Unpack,
                                    arg,
                                    ..
                                },
                            ..
                        })
                        | Leaf::Raw(Stmt::Expr(Expr::EtsAsync {
                            kind: EtsAsyncKind::Unpack,
                            arg,
                            ..
                        })) => match &await_binding {
                            Some((vid, aname)) => {
                                matches_temp_or_ident(arg, *vid, aname) || **arg == promise_expr
                            }
                            None => **arg == promise_expr,
                        },
                        _ => false,
                    };
                    if matched_unpack {
                        let await_expr = Expr::Await {
                            value: Box::new(promise_expr),
                            uncaught: false,
                        };
                        match &mut leaves[j] {
                            Leaf::Raw(Stmt::Declare { value, .. }) => {
                                *value = await_expr;
                                stats.async_machine_bound += 1;
                            }
                            Leaf::Raw(Stmt::Expr(e)) => {
                                *e = await_expr;
                            }
                            _ => {}
                        }
                        stats.async_machine_sites += 1;
                        leaves.remove(i);
                        continue;
                    }
                }
            }

            // Pattern B: `const t_res = EtsAsync(Resolve | Reject, val); return t_res;`
            let completion_decl = match &leaves[i] {
                Leaf::Raw(Stmt::Declare {
                    name,
                    mutable: false,
                    value:
                        Expr::EtsAsync {
                            kind,
                            arg,
                            is_null_sentinel,
                        },
                    value_id,
                }) if temp_uses.get(value_id).copied().unwrap_or(0) == 1 => {
                    let is_resolve = match kind {
                        EtsAsyncKind::Resolve => Some(true),
                        EtsAsyncKind::Reject => Some(false),
                        _ => None,
                    };
                    is_resolve.map(|res| {
                        (
                            res,
                            *value_id,
                            name.clone(),
                            (**arg).clone(),
                            *is_null_sentinel,
                        )
                    })
                }
                _ => None,
            };

            if let Some((is_resolve, vid, cname, arg_expr, is_null_sentinel)) = completion_decl
                && let Some(j) = next_non_elided_idx(leaves, i + 1)
                && let Leaf::Raw(Stmt::Return(Some(ret_expr))) = &leaves[j]
                && matches_temp_or_ident(ret_expr, vid, &cname)
            {
                leaves[j] = if is_resolve {
                    let omit_val = matches!(arg_expr, Expr::Lit(Lit::Undefined))
                        || (is_null_sentinel && void_return)
                        || (void_return && matches!(arg_expr, Expr::Lit(Lit::Null)));
                    Leaf::Raw(Stmt::Return(if omit_val { None } else { Some(arg_expr) }))
                } else {
                    Leaf::Raw(Stmt::Throw(arg_expr))
                };
                stats.async_driver += 1;
                leaves.remove(i);
                continue;
            }

            // Pattern B2: Inlined `return EtsAsync(Resolve | Reject, val);`
            if let Leaf::Raw(Stmt::Return(Some(Expr::EtsAsync {
                kind,
                arg,
                is_null_sentinel,
            }))) = &leaves[i]
                && let Some(is_resolve) = match kind {
                    EtsAsyncKind::Resolve => Some(true),
                    EtsAsyncKind::Reject => Some(false),
                    _ => None,
                }
            {
                let arg_expr = (**arg).clone();
                let is_ns = *is_null_sentinel;
                leaves[i] = if is_resolve {
                    let omit_val = matches!(arg_expr, Expr::Lit(Lit::Undefined))
                        || (is_ns && void_return)
                        || (void_return && matches!(arg_expr, Expr::Lit(Lit::Null)));
                    Leaf::Raw(Stmt::Return(if omit_val { None } else { Some(arg_expr) }))
                } else {
                    Leaf::Raw(Stmt::Throw(arg_expr))
                };
                stats.async_driver += 1;
                i += 1;
                continue;
            }

            i += 1;
        }
    });

    // 3. Convert any cross-block residual `EtsAsync(Await, p)` to `await p`
    //    and unwrap residual `EtsAsync(Unpack, awaited_temp)` to `awaited_temp`.
    walk_all_exprs_mut(body, &mut |root: &mut Expr| {
        let mut stack: Vec<&mut Expr> = vec![root];
        while let Some(cur) = stack.pop() {
            let replacement = match cur {
                Expr::EtsAsync {
                    kind: EtsAsyncKind::Await,
                    arg,
                    ..
                } => {
                    let p = std::mem::replace(arg.as_mut(), Expr::SuperMarker);
                    stats.async_machine_sites += 1;
                    Some(Expr::Await {
                        value: Box::new(p),
                        uncaught: false,
                    })
                }
                Expr::EtsAsync {
                    kind: EtsAsyncKind::Unpack,
                    arg,
                    ..
                } => Some(std::mem::replace(arg.as_mut(), Expr::SuperMarker)),
                _ => None,
            };
            if let Some(rep) = replacement {
                *cur = rep;
                stack.push(cur);
                continue;
            }
            stack.extend(expr_children_mut(cur));
        }
    });

    // 3b. Strip `return undefined;` / `return null;` on `Promise<void>` `0.1.0.7` `%%async-*` bodies.
    if void_return
        && module
            .func(func_id)
            .is_some_and(|fd| sym_str(module, fd.name).starts_with("%%async-"))
    {
        walk_stmts_runs_mut(body, |leaves| {
            for l in leaves.iter_mut() {
                if let Leaf::Raw(Stmt::Return(Some(Expr::Lit(Lit::Undefined | Lit::Null)))) = l {
                    *l = Leaf::Raw(Stmt::Return(None));
                }
            }
        });
    }

    // 4. Unwrap synthetic outer coroutine catch-all `try { ... } catch (e) { throw e; }`
    //    when `ets2panda` wrapped the entire async body in a `Reject(e)` handler.
    let non_empty_count = body.iter().filter(|n| !is_pure_elided_snode(n)).count();
    if non_empty_count == 1
        && let Some(try_pos) = body.iter().position(|n| matches!(n, SNode::Try { .. }))
    {
        let should_unwrap = match &body[try_pos] {
            SNode::Try {
                catches,
                finally: None,
                ..
            } if catches.len() == 1 => {
                let c = &catches[0];
                let is_catch_all = c.type_classes.is_empty()
                    || (c.type_classes.len() == 1
                        && module.class(c.type_classes[0]).is_some_and(|cls| {
                            matches!(
                                sym_str(module, cls.descriptor).as_str(),
                                "Lstd/core/Object;" | "Lstd/core/Error;" | "Lescompat/Error;"
                            )
                        }));
                is_catch_all
                    && c.binding
                        .as_deref()
                        .is_some_and(|bname| is_sole_rethrow_of(&c.body, bname))
            }
            _ => false,
        };
        if should_unwrap {
            let mut removed = body.remove(try_pos);
            if let SNode::Try {
                body: ref mut inner_body,
                ..
            } = removed
            {
                body.splice(try_pos..try_pos, std::mem::take(inner_body));
            } else {
                body.insert(try_pos, removed);
            }
        }
    }
}

fn is_void_async_return(module: &Module, func_id: FuncId) -> bool {
    let ret_str = format_static_async_return_ty(
        module,
        func_id,
        module
            .func(func_id)
            .and_then(|fd| fd.sig.as_ref())
            .and_then(|s| s.return_ty.as_ref()),
    );
    ret_str == "Promise<void>" || ret_str == "Promise<undefined>"
}

fn is_pure_elided_snode(node: &SNode) -> bool {
    match node {
        SNode::Stmts(leaves) => leaves
            .iter()
            .all(|l| matches!(l, Leaf::Raw(Stmt::Elided { .. }))),
        _ => false,
    }
}

fn is_sole_rethrow_of(nodes: &[SNode], binding: &str) -> bool {
    let mut saw_throw = false;
    for n in nodes {
        match n {
            SNode::Stmts(leaves) => {
                for l in leaves {
                    match l {
                        Leaf::Raw(Stmt::Elided { .. }) => {}
                        Leaf::Raw(Stmt::Throw(Expr::Ident(id))) if id == binding && !saw_throw => {
                            saw_throw = true;
                        }
                        _ => return false,
                    }
                }
            }
            _ => return false,
        }
    }
    saw_throw
}

/// Fold `const arr = new FixedArray<T>(N); arr[0] = e0; ... arr[N-1] = e_{N-1};`
/// into `const arr = ([e0, e1, ..., e_{N-1}] as FixedArray<T>);` (`#68` §1, `#69`),
/// iterating bottom-up to fold nested multi-dimensional array literals (`FixedArray<FixedArray<B>>`).
fn fold_static_array_literals(body: &mut [SNode], stats: &mut FoldStats) {
    const MAX_ARRAY_LIT_LEN: usize = 512;

    walk_stmts_runs_mut(body, |leaves| {
        for _pass in 0..8 {
            let mut changed = false;
            let mut i = 0usize;
            while i < leaves.len() {
                let alloc_info = match &leaves[i] {
                    Leaf::Raw(Stmt::Declare {
                        name,
                        mutable: false,
                        value:
                            Expr::StaticNewArray {
                                elem_ty,
                                extra_dims,
                                len,
                            },
                        value_id,
                    }) => const_nonneg_usize(len)
                        .filter(|&n| (1..=MAX_ARRAY_LIT_LEN).contains(&n))
                        .map(|n| {
                            let mut full_ty = format!("FixedArray<{elem_ty}>");
                            for _ in 0..*extra_dims {
                                full_ty = format!("FixedArray<{full_ty}>");
                            }
                            (*value_id, name.clone(), n, full_ty)
                        }),
                    _ => None,
                };
                let Some((arr_vid, arr_name, expected_len, full_ty)) = alloc_info else {
                    i += 1;
                    continue;
                };

                let mut store_indices: Vec<usize> = Vec::with_capacity(expected_len);
                let mut elem_exprs: Vec<Expr> = Vec::with_capacity(expected_len);
                let mut next_elem_idx = 0usize;
                let mut aborted = false;

                for (j, leaf) in leaves.iter().enumerate().skip(i + 1) {
                    if next_elem_idx == expected_len {
                        break;
                    }
                    if let Leaf::Raw(Stmt::StoreIndex {
                        object,
                        index,
                        value,
                        own: false,
                    }) = leaf
                        && matches_temp_or_ident(object, arr_vid, &arr_name)
                    {
                        if const_nonneg_usize(index) == Some(next_elem_idx)
                            && !expr_mentions_array(value, arr_vid, &arr_name)
                        {
                            store_indices.push(j);
                            elem_exprs.push(value.clone());
                            next_elem_idx += 1;
                            continue;
                        }
                        aborted = true;
                        break;
                    }

                    // Intervening `Elided` markers or immutable `const` temp
                    // declarations that do not mention `arr` are safe to keep
                    // above `last_store` whenever every already-collected element
                    // `e_0..e_k` is an immutable pure atom (`Lit`/`Ident`/`Temp`)
                    // distinct from `decl_name`.
                    let safe_intervening = match leaf {
                        Leaf::Raw(Stmt::Elided { .. }) => true,
                        Leaf::Raw(Stmt::Expr(
                            check_e @ (Expr::NonNull { .. } | Expr::TypeAs { .. }),
                        )) => {
                            is_safe_intervening_array_builder_expr(check_e)
                                && !expr_mentions_array(check_e, arr_vid, &arr_name)
                                && elem_exprs.iter().all(is_pure_atom_expr)
                        }
                        Leaf::Raw(Stmt::Declare {
                            name: decl_name,
                            mutable: false,
                            value: decl_val,
                            ..
                        }) => {
                            is_safe_intervening_array_builder_expr(decl_val)
                                && !expr_mentions_array(decl_val, arr_vid, &arr_name)
                                && elem_exprs.iter().all(|e| {
                                    is_pure_atom_expr(e) && !expr_mentions_ident_name(e, decl_name)
                                })
                        }
                        _ => false,
                    };
                    if !safe_intervening {
                        aborted = true;
                        break;
                    }
                }

                if !aborted
                    && next_elem_idx == expected_len
                    && let Some(&last_store) = store_indices.last()
                {
                    let lit_expr = Expr::TypeAs {
                        expr: Box::new(Expr::ArrayBuild {
                            elements: elem_exprs.into_iter().map(ArrayElem::Item).collect(),
                        }),
                        ty: full_ty,
                    };
                    leaves[last_store] = Leaf::Raw(Stmt::Declare {
                        name: arr_name,
                        mutable: false,
                        value: lit_expr,
                        value_id: arr_vid,
                    });
                    for &sidx in store_indices[..store_indices.len() - 1].iter().rev() {
                        leaves.remove(sidx);
                    }
                    leaves.remove(i);
                    stats.array_lit += 1;
                    changed = true;
                    continue;
                }

                i += 1;
            }
            if !changed {
                break;
            }
        }
    });
}

fn const_nonneg_usize(expr: &Expr) -> Option<usize> {
    match expr {
        Expr::Lit(Lit::Number(bits)) => {
            let v = f64::from_bits(*bits);
            if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v <= (usize::MAX as f64) {
                Some(v as usize)
            } else {
                None
            }
        }
        Expr::Lit(Lit::Int64(v)) => usize::try_from(*v).ok(),
        Expr::Lit(Lit::UInt64(v)) => usize::try_from(*v).ok(),
        _ => None,
    }
}

fn is_pure_atom_expr(expr: &Expr) -> bool {
    let mut cur = expr;
    loop {
        match cur {
            Expr::Lit(_) | Expr::Ident(_) | Expr::Temp { .. } => return true,
            Expr::NonNull { expr: inner }
            | Expr::TypeAs { expr: inner, .. }
            | Expr::PropName { object: inner, .. } => cur = inner,
            _ => return false,
        }
    }
}

fn is_safe_intervening_array_builder_expr(root: &Expr) -> bool {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Lit(_)
            | Expr::Ident(_)
            | Expr::Temp { .. }
            | Expr::Closure { .. }
            | Expr::StaticNewArray { .. } => {}
            Expr::Unary { .. }
            | Expr::Binary { .. }
            | Expr::Compare { .. }
            | Expr::Logical { .. }
            | Expr::Conditional { .. }
            | Expr::TypeAs { .. }
            | Expr::NonNull { .. }
            | Expr::ArrayBuild { .. }
            | Expr::ArrayLit { .. }
            | Expr::PropName { .. } => {
                stack.extend(expr_children(cur));
            }
            Expr::Call {
                kind: erek_ir::op::CallKind::New,
                args,
                ..
            } => {
                stack.extend(args.iter());
            }
            Expr::Call {
                callee,
                this: None,
                args,
                kind: erek_ir::op::CallKind::Direct,
            } if args.is_empty()
                && matches!(
                    callee.as_ref(),
                    Expr::PropName { name, .. }
                        if matches!(
                            name.as_str(),
                            "toBoolean"
                                | "toByte"
                                | "toShort"
                                | "toChar"
                                | "toInt"
                                | "toLong"
                                | "toFloat"
                                | "toDouble"
                        )
                ) =>
            {
                stack.extend(expr_children(callee));
            }
            _ => return false,
        }
    }
    true
}

fn expr_mentions_ident_name(root: &Expr, target: &str) -> bool {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        if matches!(cur, Expr::Ident(n) | Expr::Temp { name: n, .. } if n == target) {
            return true;
        }
        stack.extend(expr_children(cur));
    }
    false
}

fn expr_mentions_array(root: &Expr, arr_vid: ValueId, arr_name: &str) -> bool {
    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        if matches_temp_or_ident(cur, arr_vid, arr_name) {
            return true;
        }
        stack.extend(expr_children(cur));
    }
    false
}

/// Simplify `!(!cmp)` -> `cmp`, `!(a == b)` -> `a != b`, and `!(i >= n)` -> `i < n`
/// ONLY when both `i` and `n` are proven fixed-width integer expressions (never
/// IEEE-754 floats, preserving exact `NaN` semantics for `FCmpg`/`FCmpl` — `D4`),
/// and unwrap `Boolean(x)` in `if` / `while` / `do..while` headers (`#68` §1).
fn fold_static_boolean_conditions(
    module: &Module,
    func_id: FuncId,
    params: &[String],
    body: &mut Vec<SNode>,
) {
    let (int_names, non_int_names) = collect_proven_static_int_names(module, func_id, params, body);

    let mut simplify_expr = |root: &mut Expr| {
        let mut stack: Vec<&mut Expr> = vec![root];
        while let Some(cur) = stack.pop() {
            if let Expr::Unary {
                op: UnOp::LogicalNot,
                operand,
            } = cur
            {
                let inverted = match operand.as_mut() {
                    Expr::Compare { op, left, right } => {
                        let inv_op = match op {
                            CmpOp::Eq => Some(CmpOp::NotEq),
                            CmpOp::NotEq => Some(CmpOp::Eq),
                            CmpOp::StrictEq => Some(CmpOp::StrictNotEq),
                            CmpOp::StrictNotEq => Some(CmpOp::StrictEq),
                            CmpOp::Less | CmpOp::LessEq | CmpOp::Greater | CmpOp::GreaterEq
                                if can_invert_static_relational(
                                    left,
                                    right,
                                    module,
                                    &int_names,
                                    &non_int_names,
                                ) =>
                            {
                                match op {
                                    CmpOp::Less => Some(CmpOp::GreaterEq),
                                    CmpOp::LessEq => Some(CmpOp::Greater),
                                    CmpOp::Greater => Some(CmpOp::LessEq),
                                    CmpOp::GreaterEq => Some(CmpOp::Less),
                                    _ => None,
                                }
                            }
                            _ => None,
                        };
                        inv_op.map(|new_op| {
                            let l = std::mem::replace(left.as_mut(), Expr::SuperMarker);
                            let r = std::mem::replace(right.as_mut(), Expr::SuperMarker);
                            Expr::Compare {
                                op: new_op,
                                left: Box::new(l),
                                right: Box::new(r),
                            }
                        })
                    }
                    Expr::Unary {
                        op: UnOp::LogicalNot,
                        operand: inner,
                    } if !is_boolean_call(inner) => {
                        if matches!(
                            inner.as_ref(),
                            Expr::Compare { .. }
                                | Expr::Logical { .. }
                                | Expr::Unary {
                                    op: UnOp::LogicalNot,
                                    ..
                                }
                        ) {
                            Some(std::mem::replace(inner.as_mut(), Expr::SuperMarker))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(rep) = inverted {
                    *cur = rep;
                    stack.push(cur);
                    continue;
                }
            }
            stack.extend(expr_children_mut(cur));
        }
    };

    walk_all_exprs_mut(body, &mut simplify_expr);

    // Peel outer `Boolean(x)` / `!Boolean(x)` in branch conditions and swap
    // 2-armed `if (!bool_cmp) { else_arm } else { then_arm }` (`ets2panda`
    // `fcmpg; jgez ELSE` idiom) into `if (bool_cmp) { then_arm } else { else_arm }`
    // (100% NaN-exact when `bool_cmp` is already a boolean comparison/logical).
    fold_snode_vecs_postorder(body, |seq| {
        for node in seq.iter_mut() {
            match node {
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    peel_boolean_call_cond(cond);
                    if !then.is_empty()
                        && !otherwise.is_empty()
                        && let Expr::Unary {
                            op: UnOp::LogicalNot,
                            operand,
                        } = cond
                        && matches!(
                            operand.as_ref(),
                            Expr::Compare { .. } | Expr::Logical { .. }
                        )
                    {
                        *cond = std::mem::replace(operand.as_mut(), Expr::SuperMarker);
                        std::mem::swap(then, otherwise);
                    }
                }
                SNode::DoWhile { cond, .. } => {
                    peel_boolean_call_cond(cond);
                }
                SNode::While {
                    cond: Some(cond), ..
                } => {
                    peel_boolean_call_cond(cond);
                }
                _ => {}
            }
        }
    });
}

const fn is_fixed_width_int_ty(ty: &Ty) -> bool {
    matches!(
        ty,
        Ty::Static(
            StaticTy::I8
                | StaticTy::U8
                | StaticTy::I16
                | StaticTy::U16
                | StaticTy::I32
                | StaticTy::U32
                | StaticTy::I64
                | StaticTy::U64
        )
    )
}

fn collect_proven_static_int_names(
    module: &Module,
    func_id: FuncId,
    params: &[String],
    body: &[SNode],
) -> (HashSet<String>, HashSet<String>) {
    let mut int_names = HashSet::new();
    let mut non_int_names = HashSet::new();
    if let Some(fd) = module.func(func_id) {
        for (&vid, pname) in fd.params.iter().zip(params) {
            if module
                .value(vid)
                .is_some_and(|v| is_fixed_width_int_ty(&v.ty))
            {
                int_names.insert(pname.clone());
            } else {
                non_int_names.insert(pname.clone());
            }
        }
    }
    let mut nstack: Vec<&[SNode]> = vec![body];
    while let Some(slice) = nstack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(
                                Stmt::Declare { name, value_id, .. }
                                | Stmt::PhiDecl { name, value_id },
                            ) => {
                                if module
                                    .value(*value_id)
                                    .is_some_and(|v| is_fixed_width_int_ty(&v.ty))
                                    && !non_int_names.contains(name)
                                {
                                    int_names.insert(name.clone());
                                } else {
                                    non_int_names.insert(name.clone());
                                    int_names.remove(name);
                                }
                            }
                            Leaf::Raw(Stmt::CatchBind { name }) | Leaf::Decl { name, .. } => {
                                non_int_names.insert(name.clone());
                                int_names.remove(name);
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::Block(b)
                | SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::Labeled { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. } => nstack.push(b),
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        nstack.push(f);
                    }
                    for c in catches {
                        nstack.push(&c.body);
                    }
                    nstack.push(b);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    (int_names, non_int_names)
}

fn can_invert_static_relational(
    left: &Expr,
    right: &Expr,
    module: &Module,
    int_names: &HashSet<String>,
    non_int_names: &HashSet<String>,
) -> bool {
    let (l_ok, l_typed) = is_provably_static_int_expr(left, module, int_names, non_int_names);
    if !l_ok {
        return false;
    }
    let (r_ok, r_typed) = is_provably_static_int_expr(right, module, int_names, non_int_names);
    r_ok && (l_typed || r_typed)
}

/// Iteratively verify that every leaf of `root` belongs to a fixed-width
/// integer domain (`(true, has_explicit_int_ty)`), never IEEE-754 float/`NaN`.
fn is_provably_static_int_expr(
    root: &Expr,
    module: &Module,
    int_names: &HashSet<String>,
    non_int_names: &HashSet<String>,
) -> (bool, bool) {
    use erek_ir::op::BinOp;
    let mut stack = vec![root];
    let mut saw_typed_int = false;
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Temp { value, name } => {
                if !non_int_names.contains(name)
                    && module
                        .value(*value)
                        .is_some_and(|v| is_fixed_width_int_ty(&v.ty))
                {
                    saw_typed_int = true;
                } else {
                    return (false, false);
                }
            }
            Expr::Ident(name) => {
                if !non_int_names.contains(name) && int_names.contains(name) {
                    saw_typed_int = true;
                } else {
                    return (false, false);
                }
            }
            Expr::TypeAs { ty, .. } => {
                if matches!(
                    ty.as_str(),
                    "byte" | "ubyte" | "short" | "char" | "int" | "uint" | "long" | "ulong"
                ) {
                    saw_typed_int = true;
                } else {
                    return (false, false);
                }
            }
            Expr::Call {
                callee,
                this: None,
                args,
                kind: erek_ir::op::CallKind::Direct,
            } if args.is_empty()
                && matches!(
                    callee.as_ref(),
                    Expr::PropName { name, .. }
                        if matches!(
                            name.as_str(),
                            "toByte" | "toShort" | "toChar" | "toInt" | "toLong"
                        )
                ) =>
            {
                saw_typed_int = true;
            }
            Expr::Lit(Lit::Int64(_) | Lit::UInt64(_)) => {
                saw_typed_int = true;
            }
            Expr::Lit(Lit::Number(bits)) => {
                let f = f64::from_bits(*bits);
                if !(f.is_finite() && f.fract() == 0.0) {
                    return (false, false);
                }
            }
            Expr::Unary {
                op: UnOp::Minus | UnOp::BitNot,
                operand,
            } => {
                stack.push(operand);
            }
            Expr::Binary {
                op:
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Mod
                    | BinOp::Shl
                    | BinOp::Shr
                    | BinOp::Ashr
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor,
                left,
                right,
            } => {
                stack.push(right);
                stack.push(left);
            }
            _ => return (false, false),
        }
    }
    (true, saw_typed_int)
}

fn is_boolean_call(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Call {
            callee,
            this: None,
            args,
            kind: erek_ir::op::CallKind::Direct,
        } if args.len() == 1 && matches!(callee.as_ref(), Expr::Ident(id) if id == "Boolean")
    )
}

fn peel_boolean_call_cond(cond: &mut Expr) {
    loop {
        if let Expr::Call {
            callee,
            this: None,
            args,
            kind: erek_ir::op::CallKind::Direct,
        } = cond
            && args.len() == 1
            && matches!(callee.as_ref(), Expr::Ident(id) if id == "Boolean")
        {
            *cond = args.pop().unwrap_or(Expr::SuperMarker);
            continue;
        }
        if let Expr::Unary {
            op: UnOp::LogicalNot,
            operand,
        } = cond
            && let Expr::Call {
                callee,
                this: None,
                args,
                kind: erek_ir::op::CallKind::Direct,
            } = operand.as_mut()
            && args.len() == 1
            && matches!(callee.as_ref(), Expr::Ident(id) if id == "Boolean")
        {
            **operand = args.pop().unwrap_or(Expr::SuperMarker);
            continue;
        }
        break;
    }
}

/// Inline single-use `const lam = (x: T): Ret => { ... };` closure-class arrow
/// declarations directly into their immediately following consumer (`foo(lam)`,
/// `return lam;`, `obj.cb = lam;`).
fn fold_static_inline_arrows(body: &mut [SNode]) {
    let mut temp_uses: BTreeMap<ValueId, usize> = BTreeMap::new();
    let mut name_reads: HashMap<String, usize> = HashMap::new();
    count_temp_uses(body, &mut temp_uses);
    count_ident_reads(body, &mut name_reads);

    walk_stmts_runs_mut(body, |leaves| {
        let mut i = 0usize;
        while i < leaves.len() {
            let arrow_decl = match &leaves[i] {
                Leaf::Raw(Stmt::Declare {
                    name,
                    mutable: false,
                    value:
                        arrow @ Expr::Closure {
                            kind: FunctionKind::Arrow | FunctionKind::AsyncArrow,
                            ..
                        },
                    value_id,
                }) if temp_uses.get(value_id).copied().unwrap_or(0) <= 1
                    && name_reads.get(name).copied().unwrap_or(0) == 1 =>
                {
                    Some((*value_id, name.clone(), arrow.clone()))
                }
                _ => None,
            };

            if let Some((vid, aname, arrow_expr)) = arrow_decl
                && let Some(j) = next_non_elided_idx(leaves, i + 1)
                && try_replace_single_arrow_use(&mut leaves[j], vid, &aname, &arrow_expr)
            {
                leaves.remove(i);
                continue;
            }

            i += 1;
        }
    });
}

fn count_ident_reads(nodes: &[SNode], reads: &mut HashMap<String, usize>) {
    let record_expr = |root: &Expr, reads: &mut HashMap<String, usize>| {
        let mut stack = vec![root];
        while let Some(cur) = stack.pop() {
            match cur {
                Expr::Ident(n) | Expr::Temp { name: n, .. } => {
                    *reads.entry(n.clone()).or_insert(0) += 1;
                }
                _ => {}
            }
            stack.extend(expr_children(cur));
        }
    };

    let mut nstack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = nstack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        for e in leaf_exprs(l) {
                            record_expr(e, reads);
                        }
                    }
                }
                SNode::If {
                    cond,
                    then,
                    otherwise,
                } => {
                    record_expr(cond, reads);
                    nstack.push(otherwise);
                    nstack.push(then);
                }
                SNode::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        record_expr(c, reads);
                    }
                    nstack.push(body);
                }
                SNode::DoWhile { body, cond, .. } => {
                    record_expr(cond, reads);
                    nstack.push(body);
                }
                SNode::ForOf { iter, body, .. } => {
                    record_expr(iter, reads);
                    nstack.push(body);
                }
                SNode::ForIn { obj, body, .. } => {
                    record_expr(obj, reads);
                    nstack.push(body);
                }
                SNode::Block(b) | SNode::Labeled { body: b, .. } => nstack.push(b),
                SNode::Try {
                    body,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(f) = finally {
                        nstack.push(f);
                    }
                    for c in catches {
                        nstack.push(&c.body);
                    }
                    nstack.push(body);
                }
                SNode::Switch { disc, cases } => {
                    record_expr(disc, reads);
                    for c in cases {
                        for t in &c.tests {
                            record_expr(t, reads);
                        }
                        nstack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

fn try_replace_single_arrow_use(
    leaf: &mut Leaf,
    vid: ValueId,
    aname: &str,
    arrow_expr: &Expr,
) -> bool {
    // Only inline when the target leaf evaluates no potentially conflicting
    // calls before the arrow construction (arrow construction itself is pure
    // once its capture values were evaluated!).
    let mut replaced = 0usize;
    subst_leaf_exprs_mut(leaf, &mut |root: &mut Expr| {
        let mut stack: Vec<&mut Expr> = vec![root];
        while let Some(cur) = stack.pop() {
            if matches_temp_or_ident(cur, vid, aname) {
                *cur = arrow_expr.clone();
                replaced += 1;
                continue;
            }
            stack.extend(expr_children_mut(cur));
        }
    });
    replaced == 1
}

fn walk_all_exprs_mut(nodes: &mut [SNode], f: &mut impl FnMut(&mut Expr)) {
    let mut nstack: Vec<&mut [SNode]> = vec![nodes];
    while let Some(slice) = nstack.pop() {
        let Some((first, rest)) = slice.split_first_mut() else {
            continue;
        };
        if !rest.is_empty() {
            nstack.push(rest);
        }
        match first {
            SNode::Stmts(leaves) => {
                for l in leaves.iter_mut() {
                    subst_leaf_exprs_mut(l, f);
                }
            }
            SNode::If {
                cond,
                then,
                otherwise,
            } => {
                f(cond);
                nstack.push(otherwise);
                nstack.push(then);
            }
            SNode::While { cond, body, .. } => {
                if let Some(c) = cond {
                    f(c);
                }
                nstack.push(body);
            }
            SNode::DoWhile { body, cond, .. } => {
                f(cond);
                nstack.push(body);
            }
            SNode::ForOf { iter, body, .. } => {
                f(iter);
                nstack.push(body);
            }
            SNode::ForIn { obj, body, .. } => {
                f(obj);
                nstack.push(body);
            }
            SNode::Block(b) | SNode::Labeled { body: b, .. } => nstack.push(b),
            SNode::Try {
                body,
                catches,
                finally,
                ..
            } => {
                if let Some(fin) = finally {
                    nstack.push(fin);
                }
                for c in catches.iter_mut().rev() {
                    nstack.push(&mut c.body);
                }
                nstack.push(body);
            }
            SNode::Switch { disc, cases } => {
                f(disc);
                for c in cases.iter_mut().rev() {
                    for t in &mut c.tests {
                        f(t);
                    }
                    nstack.push(&mut c.body);
                }
            }
            SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }
}

/// Because `Dialect::StaticArkTS` emits `SNode::Labeled { label, body }` as
/// `label: do { ... } while (false);` (`ets2panda` `ESY0038` forbids labeling
/// non-loop statements), any uncaptured `break;` or `continue;` inside `body`
/// targeting an outer loop or `switch` must have an explicit label pinned so
/// `do ... while (false)` never captures it.
fn pin_unlabeled_jumps_across_labeled_blocks(body: &mut Vec<SNode>) {
    let mut has_labeled = false;
    let mut used_labels: HashSet<String> = HashSet::new();
    let mut scan_stack: Vec<&[SNode]> = vec![body];
    while let Some(slice) = scan_stack.pop() {
        for n in slice {
            match n {
                SNode::Labeled { label, body: b } => {
                    has_labeled = true;
                    used_labels.insert(label.clone());
                    scan_stack.push(b);
                }
                SNode::While { label, body: b, .. } | SNode::DoWhile { label, body: b, .. } => {
                    if let Some(l) = label {
                        used_labels.insert(l.clone());
                    }
                    scan_stack.push(b);
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    scan_stack.push(otherwise);
                    scan_stack.push(then);
                }
                SNode::Block(b) | SNode::ForOf { body: b, .. } | SNode::ForIn { body: b, .. } => {
                    scan_stack.push(b);
                }
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        scan_stack.push(fin);
                    }
                    for c in catches {
                        scan_stack.push(&c.body);
                    }
                    scan_stack.push(b);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        scan_stack.push(&c.body);
                    }
                }
                SNode::Stmts(_)
                | SNode::Break { .. }
                | SNode::Continue { .. }
                | SNode::Honest(_) => {}
            }
        }
    }
    if !has_labeled {
        return;
    }

    let mint_label = |used: &mut HashSet<String>, counter: &mut usize| -> String {
        loop {
            let cand = format!("L$loop{}", *counter);
            *counter += 1;
            if used.insert(cand.clone()) {
                return cand;
            }
        }
    };

    // `(need_break, need_cont)` inside any `SNode::Labeled` reachable from
    // `nodes` without crossing an inner loop (or inner `switch` for `break`).
    let needs_outer_jump_label = |nodes: &[SNode]| -> (bool, bool) {
        let mut need_break = false;
        let mut need_cont = false;
        // `(slice, inside_labeled, inside_switch)`
        let mut stack: Vec<(&[SNode], bool, bool)> = vec![(nodes, false, false)];
        while let Some((slice, in_lbl, in_sw)) = stack.pop() {
            for n in slice {
                match n {
                    SNode::Break { label: None } if in_lbl && !in_sw => {
                        need_break = true;
                    }
                    SNode::Continue { label: None } if in_lbl => {
                        need_cont = true;
                    }
                    SNode::Labeled { body: b, .. } => {
                        stack.push((b, true, in_sw));
                    }
                    SNode::If {
                        then, otherwise, ..
                    } => {
                        stack.push((otherwise, in_lbl, in_sw));
                        stack.push((then, in_lbl, in_sw));
                    }
                    SNode::Block(b) => {
                        stack.push((b, in_lbl, in_sw));
                    }
                    SNode::Try {
                        body: b,
                        catches,
                        finally,
                        ..
                    } => {
                        if let Some(fin) = finally {
                            stack.push((fin, in_lbl, in_sw));
                        }
                        for c in catches {
                            stack.push((&c.body, in_lbl, in_sw));
                        }
                        stack.push((b, in_lbl, in_sw));
                    }
                    SNode::Switch { cases, .. } => {
                        for c in cases {
                            stack.push((&c.body, in_lbl, true));
                        }
                    }
                    // Inner loops capture their own unlabeled `break`/`continue`.
                    SNode::While { .. }
                    | SNode::DoWhile { .. }
                    | SNode::ForOf { .. }
                    | SNode::ForIn { .. }
                    | SNode::Stmts(_)
                    | SNode::Break { .. }
                    | SNode::Continue { .. }
                    | SNode::Honest(_) => {}
                }
            }
            if need_break && need_cont {
                break;
            }
        }
        (need_break, need_cont)
    };

    let mut label_counter = 0usize;
    // `(slice, active_break_lbl, active_cont_lbl, inside_labeled)`
    type Frame<'a> = (&'a mut [SNode], Option<String>, Option<String>, bool);
    let mut stack: Vec<Frame<'_>> = vec![(body.as_mut_slice(), None, None, false)];

    while let Some((slice, brk_lbl, cnt_lbl, in_lbl)) = stack.pop() {
        let Some((first, rest)) = slice.split_first_mut() else {
            continue;
        };
        if !rest.is_empty() {
            stack.push((rest, brk_lbl.clone(), cnt_lbl.clone(), in_lbl));
        }
        match first {
            SNode::Break { label } if in_lbl && label.is_none() => {
                if let Some(bl) = brk_lbl {
                    *label = Some(bl);
                }
            }
            SNode::Continue { label } if in_lbl && label.is_none() => {
                if let Some(cl) = cnt_lbl {
                    *label = Some(cl);
                }
            }
            SNode::Labeled { body: b, .. } => {
                stack.push((b, brk_lbl, cnt_lbl, true));
            }
            SNode::While { label, body: b, .. } | SNode::DoWhile { label, body: b, .. } => {
                let (nb, nc) = needs_outer_jump_label(b);
                if (nb || nc) && label.is_none() {
                    *label = Some(mint_label(&mut used_labels, &mut label_counter));
                }
                let my_lbl = label.clone();
                stack.push((b, my_lbl.clone(), my_lbl, false));
            }
            SNode::ForOf { body: b, .. } | SNode::ForIn { body: b, .. } => {
                stack.push((b, None, None, false));
            }
            SNode::Switch { .. } => {
                let need_sw_wrap = match first {
                    SNode::Switch { cases, .. } => {
                        cases.iter().any(|c| needs_outer_jump_label(&c.body).0)
                    }
                    _ => false,
                };
                if need_sw_wrap {
                    let sw_lbl = mint_label(&mut used_labels, &mut label_counter);
                    let old_sw = std::mem::replace(first, SNode::Block(Vec::new()));
                    *first = SNode::Labeled {
                        label: sw_lbl.clone(),
                        body: vec![old_sw],
                    };
                    if let SNode::Labeled { body: wrapped, .. } = first
                        && let Some(SNode::Switch { cases, .. }) = wrapped.first_mut()
                    {
                        for c in cases.iter_mut().rev() {
                            stack.push((&mut c.body, Some(sw_lbl.clone()), cnt_lbl.clone(), false));
                        }
                    }
                } else if let SNode::Switch { cases, .. } = first {
                    for c in cases.iter_mut().rev() {
                        stack.push((&mut c.body, None, cnt_lbl.clone(), false));
                    }
                }
            }
            SNode::If {
                then, otherwise, ..
            } => {
                stack.push((otherwise, brk_lbl.clone(), cnt_lbl.clone(), in_lbl));
                stack.push((then, brk_lbl, cnt_lbl, in_lbl));
            }
            SNode::Block(b) => {
                stack.push((b, brk_lbl, cnt_lbl, in_lbl));
            }
            SNode::Try {
                body: b,
                catches,
                finally,
                ..
            } => {
                if let Some(fin) = finally {
                    stack.push((fin, brk_lbl.clone(), cnt_lbl.clone(), in_lbl));
                }
                for c in catches.iter_mut().rev() {
                    stack.push((&mut c.body, brk_lbl.clone(), cnt_lbl.clone(), in_lbl));
                }
                stack.push((b, brk_lbl, cnt_lbl, in_lbl));
            }
            SNode::Stmts(_) | SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
        }
    }
}

/// Propagate dominance-scoped `x as TargetTy;` (`Op::CheckCast`) type narrowings
/// across subsequent reads of `x` until `x` is reassigned (`#69`), restricted to
/// variables whose static type is erased (`Object` / `Any`), nullable/optional,
/// or untyped (never clobbering a narrower concrete class/array like `FixedArray<B>`
/// with an upcast `FixedArray<A>`), using an explicit heap workstack.
fn propagate_static_checkcasts(
    module: &Module,
    func_id: FuncId,
    params: &[String],
    body: &mut [SNode],
) {
    enum CastTask<'a> {
        Seq(&'a mut [SNode]),
        RestoreMap(HashMap<String, String>),
        KillVars(Vec<String>),
    }

    let var_base_tys = collect_local_base_static_tys(module, func_id, params, body);

    let mut active_casts: HashMap<String, String> = HashMap::new();
    let mut stack: Vec<CastTask<'_>> = vec![CastTask::Seq(body)];

    while let Some(task) = stack.pop() {
        match task {
            CastTask::RestoreMap(saved) => {
                active_casts = saved;
            }
            CastTask::KillVars(vars) => {
                for v in vars {
                    active_casts.remove(&v);
                }
            }
            CastTask::Seq(slice) => {
                let Some((first, rest)) = slice.split_first_mut() else {
                    continue;
                };
                if !rest.is_empty() {
                    stack.push(CastTask::Seq(rest));
                }
                match first {
                    SNode::Stmts(leaves) => {
                        for leaf in leaves.iter_mut() {
                            if let Leaf::Raw(Stmt::Expr(Expr::TypeAs { expr, ty })) = leaf
                                && let Expr::Ident(vname) | Expr::Temp { name: vname, .. } =
                                    expr.as_ref()
                                && vname != "this"
                                && vname != "super"
                                && is_downcast_or_nonnull_narrowing(var_base_tys.get(vname), ty)
                                && !matches!(
                                    ty.as_str(),
                                    "Object" | "Any" | "null" | "undefined" | "void" | "never"
                                )
                            {
                                active_casts.insert(vname.clone(), ty.clone());
                                continue;
                            }
                            if let Leaf::Raw(Stmt::Expr(Expr::NonNull { expr })) = leaf
                                && let Expr::Ident(vname) | Expr::Temp { name: vname, .. } =
                                    expr.as_ref()
                                && vname != "this"
                                && vname != "super"
                                && var_base_tys.get(vname).is_some_and(|bty| {
                                    bty.split(" | ")
                                        .map(str::trim)
                                        .any(|m| m == "null" || m == "undefined")
                                })
                            {
                                active_casts.insert(vname.clone(), "!".to_string());
                                continue;
                            }
                            if !active_casts.is_empty() {
                                subst_leaf_exprs_mut(leaf, &mut |e| {
                                    rewrite_expr_with_active_casts(e, &active_casts);
                                });
                            }
                            match leaf {
                                Leaf::Raw(
                                    Stmt::Declare { name, .. }
                                    | Stmt::PhiDecl { name, .. }
                                    | Stmt::CatchBind { name },
                                )
                                | Leaf::Decl { name, .. } => {
                                    active_casts.remove(name);
                                }
                                Leaf::Raw(Stmt::PhiAssign { target, .. })
                                | Leaf::Assign { target, .. } => {
                                    active_casts.remove(target);
                                }
                                _ => {}
                            }
                        }
                    }
                    SNode::If {
                        cond,
                        then,
                        otherwise,
                    } => {
                        if !active_casts.is_empty() {
                            rewrite_expr_with_active_casts(cond, &active_casts);
                        }
                        let mut killed = Vec::new();
                        collect_assigned_var_names(then, &mut killed);
                        collect_assigned_var_names(otherwise, &mut killed);
                        let mut post_if = active_casts.clone();
                        for k in &killed {
                            post_if.remove(k);
                        }
                        let saved_for_else = active_casts.clone();
                        stack.push(CastTask::RestoreMap(post_if));
                        stack.push(CastTask::Seq(otherwise));
                        stack.push(CastTask::RestoreMap(saved_for_else));
                        stack.push(CastTask::Seq(then));
                    }
                    SNode::While { cond, body: b, .. } => {
                        let mut killed = Vec::new();
                        collect_assigned_var_names(b, &mut killed);
                        for k in &killed {
                            active_casts.remove(k);
                        }
                        if let Some(c) = cond
                            && !active_casts.is_empty()
                        {
                            rewrite_expr_with_active_casts(c, &active_casts);
                        }
                        let post_loop = active_casts.clone();
                        stack.push(CastTask::RestoreMap(post_loop));
                        stack.push(CastTask::Seq(b));
                    }
                    SNode::DoWhile { body: b, cond, .. } => {
                        let mut killed = Vec::new();
                        collect_assigned_var_names(b, &mut killed);
                        for k in &killed {
                            active_casts.remove(k);
                        }
                        if !active_casts.is_empty() {
                            rewrite_expr_with_active_casts(cond, &active_casts);
                        }
                        let post_loop = active_casts.clone();
                        stack.push(CastTask::RestoreMap(post_loop));
                        stack.push(CastTask::Seq(b));
                    }
                    SNode::ForOf { iter, body: b, .. } => {
                        if !active_casts.is_empty() {
                            rewrite_expr_with_active_casts(iter, &active_casts);
                        }
                        let mut killed = Vec::new();
                        collect_assigned_var_names(b, &mut killed);
                        for k in &killed {
                            active_casts.remove(k);
                        }
                        let post_loop = active_casts.clone();
                        stack.push(CastTask::RestoreMap(post_loop));
                        stack.push(CastTask::Seq(b));
                    }
                    SNode::ForIn { obj, body: b, .. } => {
                        if !active_casts.is_empty() {
                            rewrite_expr_with_active_casts(obj, &active_casts);
                        }
                        let mut killed = Vec::new();
                        collect_assigned_var_names(b, &mut killed);
                        for k in &killed {
                            active_casts.remove(k);
                        }
                        let post_loop = active_casts.clone();
                        stack.push(CastTask::RestoreMap(post_loop));
                        stack.push(CastTask::Seq(b));
                    }
                    SNode::Block(b) | SNode::Labeled { body: b, .. } => {
                        let mut killed = Vec::new();
                        collect_assigned_var_names(b, &mut killed);
                        stack.push(CastTask::KillVars(killed));
                        stack.push(CastTask::Seq(b));
                    }
                    SNode::Try {
                        body: b,
                        catches,
                        finally,
                        ..
                    } => {
                        let mut killed = Vec::new();
                        collect_assigned_var_names(b, &mut killed);
                        for c in catches.iter() {
                            collect_assigned_var_names(&c.body, &mut killed);
                        }
                        if let Some(fin) = finally.as_ref() {
                            collect_assigned_var_names(fin, &mut killed);
                        }
                        let mut pre_try = active_casts.clone();
                        for k in &killed {
                            pre_try.remove(k);
                        }
                        stack.push(CastTask::RestoreMap(pre_try.clone()));
                        if let Some(fin) = finally {
                            stack.push(CastTask::Seq(fin));
                            stack.push(CastTask::RestoreMap(pre_try.clone()));
                        }
                        for c in catches.iter_mut().rev() {
                            stack.push(CastTask::Seq(&mut c.body));
                            stack.push(CastTask::RestoreMap(pre_try.clone()));
                        }
                        stack.push(CastTask::Seq(b));
                    }
                    SNode::Switch { disc, cases } => {
                        if !active_casts.is_empty() {
                            rewrite_expr_with_active_casts(disc, &active_casts);
                        }
                        let mut killed = Vec::new();
                        for c in cases.iter() {
                            collect_assigned_var_names(&c.body, &mut killed);
                        }
                        let mut post_sw = active_casts.clone();
                        for k in &killed {
                            post_sw.remove(k);
                        }
                        let saved = active_casts.clone();
                        stack.push(CastTask::RestoreMap(post_sw));
                        for c in cases.iter_mut().rev() {
                            for t in &mut c.tests {
                                if !saved.is_empty() {
                                    rewrite_expr_with_active_casts(t, &saved);
                                }
                            }
                            stack.push(CastTask::Seq(&mut c.body));
                            stack.push(CastTask::RestoreMap(saved.clone()));
                        }
                    }
                    SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
                }
            }
        }
    }
}

fn rewrite_expr_with_active_casts(root: &mut Expr, active_casts: &HashMap<String, String>) {
    let mut stack: Vec<&mut Expr> = vec![root];
    while let Some(cur) = stack.pop() {
        if let Expr::TypeAs { expr, ty } = cur
            && let Expr::Ident(n) | Expr::Temp { name: n, .. } = expr.as_ref()
            && active_casts.get(n) == Some(ty)
        {
            continue;
        }
        if let Expr::NonNull { expr } = cur
            && let Expr::Ident(n) | Expr::Temp { name: n, .. } = expr.as_ref()
            && let Some(ty) = active_casts.get(n)
        {
            if ty == "!" {
                continue;
            }
            let inner = (**expr).clone();
            *cur = Expr::TypeAs {
                expr: Box::new(inner),
                ty: ty.clone(),
            };
            continue;
        }
        let narrowed_ty = match cur {
            Expr::Ident(n) | Expr::Temp { name: n, .. } => active_casts.get(n).cloned(),
            _ => None,
        };
        if let Some(ty) = narrowed_ty {
            let inner = std::mem::replace(cur, Expr::SuperMarker);
            if ty == "!" {
                *cur = Expr::NonNull {
                    expr: Box::new(inner),
                };
            } else {
                *cur = Expr::TypeAs {
                    expr: Box::new(inner),
                    ty,
                };
            }
            continue;
        }
        stack.extend(expr_children_mut(cur));
    }
}

fn collect_assigned_var_names(nodes: &[SNode], out: &mut Vec<String>) {
    let mut stack: Vec<&[SNode]> = vec![nodes];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(
                                Stmt::Declare { name, .. }
                                | Stmt::PhiDecl { name, .. }
                                | Stmt::CatchBind { name },
                            )
                            | Leaf::Decl { name, .. } => out.push(name.clone()),
                            Leaf::Raw(Stmt::PhiAssign { target, .. })
                            | Leaf::Assign { target, .. } => out.push(target.clone()),
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. }
                | SNode::Block(b)
                | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches {
                        if let Some(bname) = &c.binding {
                            out.push(bname.clone());
                        }
                        stack.push(&c.body);
                    }
                    stack.push(b);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
}

fn is_downcast_or_nonnull_narrowing(var_base_ty: Option<&String>, target_ty: &str) -> bool {
    let Some(base) = var_base_ty else {
        return true;
    };
    let b = base.trim();
    b == target_ty.trim()
        || b == "Object"
        || b == "Any"
        || b.contains(" | ")
        || is_erased_fixed_array_elem_ty(b)
        || b == "FixedArray<Object>"
        || b == "FixedArray<Any>"
}

fn collect_local_base_static_tys(
    module: &Module,
    func_id: FuncId,
    params: &[String],
    body: &[SNode],
) -> HashMap<String, String> {
    let mut map: HashMap<String, String> = HashMap::new();
    if let Some(fd) = module.func(func_id) {
        let sig_opt = fd.sig.as_ref();
        for (idx, pname) in params.iter().enumerate() {
            if let Some(pty) = sig_opt.and_then(|s| s.param_tys.get(idx)).or_else(|| {
                fd.params
                    .get(idx)
                    .and_then(|&vid| module.value(vid))
                    .map(|v| &v.ty)
            }) {
                map.insert(pname.clone(), format_static_ty(module, pty));
            }
        }
    }

    let mut stack: Vec<&[SNode]> = vec![body];
    while let Some(slice) = stack.pop() {
        for n in slice {
            match n {
                SNode::Stmts(leaves) => {
                    for l in leaves {
                        match l {
                            Leaf::Raw(Stmt::Declare {
                                name,
                                value,
                                value_id,
                                ..
                            }) => {
                                if let Expr::TypeAs { ty, .. } = value {
                                    map.insert(name.clone(), ty.clone());
                                } else if matches!(value, Expr::PropIndex { .. }) {
                                    // `arr[i]` on `Array<Any>` / `[Any]` produces `Any` even if
                                    // `$_get`'s SSA result was `Lstd/core/Object;`.
                                    map.insert(name.clone(), "Any".to_string());
                                } else if let Some(val) = module.value(*value_id) {
                                    map.insert(name.clone(), format_static_ty(module, &val.ty));
                                }
                            }
                            Leaf::Raw(Stmt::PhiDecl { name, value_id }) => {
                                if let Some(val) = module.value(*value_id) {
                                    map.insert(name.clone(), format_static_ty(module, &val.ty));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                SNode::If {
                    then, otherwise, ..
                } => {
                    stack.push(otherwise);
                    stack.push(then);
                }
                SNode::While { body: b, .. }
                | SNode::DoWhile { body: b, .. }
                | SNode::ForOf { body: b, .. }
                | SNode::ForIn { body: b, .. }
                | SNode::Block(b)
                | SNode::Labeled { body: b, .. } => stack.push(b),
                SNode::Try {
                    body: b,
                    catches,
                    finally,
                    ..
                } => {
                    if let Some(fin) = finally {
                        stack.push(fin);
                    }
                    for c in catches {
                        stack.push(&c.body);
                    }
                    stack.push(b);
                }
                SNode::Switch { cases, .. } => {
                    for c in cases {
                        stack.push(&c.body);
                    }
                }
                SNode::Break { .. } | SNode::Continue { .. } | SNode::Honest(_) => {}
            }
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::CatchClause;

    #[test]
    fn substitute_static_arrow_captures_alpha_renames_reassigned_params_and_inner_locals() {
        let this_cap = |field: &str| Expr::PropName {
            object: Box::new(Expr::Ident("this".to_string())),
            name: field.to_string(),
            dot_legal: true,
        };
        let add = |a: Expr, b: Expr| Expr::Binary {
            op: erek_ir::op::BinOp::Add,
            left: Box::new(a),
            right: Box::new(b),
        };

        // Arrow formal `x` (reassigned via `Leaf::Assign`), inner `Leaf::Decl` `y`,
        // `PhiDecl`/`PhiAssign` `z`, `ForOf` binding `item`, and `CatchClause` binding `err`
        // all collide with free identifiers in `captures`.
        let body = vec![
            SNode::Stmts(vec![
                Leaf::Assign {
                    target: "x".to_string(),
                    value: add(Expr::Ident("x".to_string()), this_cap("cap_x")),
                },
                Leaf::Decl {
                    name: "y".to_string(),
                    mutable: true,
                    value: Some(this_cap("cap_y")),
                },
                Leaf::Assign {
                    target: "y".to_string(),
                    value: add(Expr::Ident("y".to_string()), Expr::Ident("x".to_string())),
                },
                Leaf::Raw(Stmt::PhiDecl {
                    name: "z".to_string(),
                    value_id: ValueId::new(10),
                }),
                Leaf::Raw(Stmt::PhiAssign {
                    target: "z".to_string(),
                    value: add(this_cap("cap_z"), Expr::Ident("y".to_string())),
                    to: BlockId::new(1),
                    exceptional: false,
                }),
            ]),
            SNode::ForOf {
                is_await: false,
                binding: "item".to_string(),
                iter: Expr::Ident("items".to_string()),
                body: vec![SNode::Stmts(vec![Leaf::Assign {
                    target: "x".to_string(),
                    value: add(
                        Expr::Ident("item".to_string()),
                        add(this_cap("cap_item"), Expr::Ident("z".to_string())),
                    ),
                }])],
            },
            SNode::Try {
                body: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Return(Some(
                    Expr::Ident("x".to_string()),
                )))])],
                catches: vec![CatchClause {
                    binding: Some("err".to_string()),
                    type_classes: Vec::new(),
                    body: vec![SNode::Stmts(vec![Leaf::Raw(Stmt::Return(Some(add(
                        Expr::Ident("err".to_string()),
                        this_cap("cap_err"),
                    ))))])],
                }],
                note: None,
                finally: None,
            },
        ];

        let rf_params = vec!["this".to_string(), "x".to_string()];
        let captures = vec![
            ("cap_x".to_string(), Expr::Ident("x".to_string())),
            ("cap_y".to_string(), Expr::Ident("y".to_string())),
            ("cap_z".to_string(), Expr::Ident("z".to_string())),
            ("cap_item".to_string(), Expr::Ident("item".to_string())),
            ("cap_err".to_string(), Expr::Ident("err".to_string())),
        ];

        let (subst, overridden_params) =
            substitute_static_arrow_captures(&body, &rf_params, 1, &captures);
        assert_eq!(
            overridden_params,
            Some(vec!["this".to_string(), "x$arg".to_string()])
        );

        let SNode::Stmts(leaves) = &subst[0] else {
            panic!("expected leading SNode::Stmts");
        };
        assert_eq!(
            leaves[0],
            Leaf::Assign {
                target: "x$arg".to_string(),
                value: add(
                    Expr::Ident("x$arg".to_string()),
                    Expr::Ident("x".to_string())
                ),
            }
        );
        assert_eq!(
            leaves[1],
            Leaf::Decl {
                name: "y$loc".to_string(),
                mutable: true,
                value: Some(Expr::Ident("y".to_string())),
            }
        );
        assert_eq!(
            leaves[2],
            Leaf::Assign {
                target: "y$loc".to_string(),
                value: add(
                    Expr::Ident("y$loc".to_string()),
                    Expr::Ident("x$arg".to_string()),
                ),
            }
        );
        assert_eq!(
            leaves[3],
            Leaf::Raw(Stmt::PhiDecl {
                name: "z$loc".to_string(),
                value_id: ValueId::new(10),
            })
        );
        assert_eq!(
            leaves[4],
            Leaf::Raw(Stmt::PhiAssign {
                target: "z$loc".to_string(),
                value: add(
                    Expr::Ident("z".to_string()),
                    Expr::Ident("y$loc".to_string())
                ),
                to: BlockId::new(1),
                exceptional: false,
            })
        );

        let SNode::ForOf {
            binding: for_b,
            body: for_body,
            ..
        } = &subst[1]
        else {
            panic!("expected SNode::ForOf");
        };
        assert_eq!(for_b, "item$loc");
        let SNode::Stmts(for_leaves) = &for_body[0] else {
            panic!("expected loop Stmts");
        };
        assert_eq!(
            for_leaves[0],
            Leaf::Assign {
                target: "x$arg".to_string(),
                value: add(
                    Expr::Ident("item$loc".to_string()),
                    add(
                        Expr::Ident("item".to_string()),
                        Expr::Ident("z$loc".to_string()),
                    ),
                ),
            }
        );

        let SNode::Try { catches, .. } = &subst[2] else {
            panic!("expected SNode::Try");
        };
        assert_eq!(catches[0].binding.as_deref(), Some("err$loc"));
        let SNode::Stmts(catch_leaves) = &catches[0].body[0] else {
            panic!("expected catch Stmts");
        };
        assert_eq!(
            catch_leaves[0],
            Leaf::Raw(Stmt::Return(Some(add(
                Expr::Ident("err$loc".to_string()),
                Expr::Ident("err".to_string()),
            ))))
        );
    }
}
