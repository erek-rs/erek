//! Exhaustive zero-wildcard [`fmt::Display`] text printer for [`Op`].

use std::fmt;

use super::{EnvBase, Op, PropKey, SuperKey};
use crate::id::ValueId;

fn fmt_val_list(f: &mut fmt::Formatter<'_>, vals: &[ValueId]) -> fmt::Result {
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            f.write_str(", ")?;
        }
        write!(f, "{v}")?;
    }
    Ok(())
}

fn fmt_env_prefix(f: &mut fmt::Formatter<'_>, env: EnvBase) -> fmt::Result {
    match env {
        EnvBase::Current => f.write_str("cur"),
        EnvBase::Value(v) => write!(f, "{v}"),
    }
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use Op::*;
        match self {
            // ── Dynamic compute ────────────────────────────────────────
            BinaryOp { op, lhs, rhs } => write!(f, "binop.{op:?} {lhs}, {rhs}"),
            UnaryOp { op, operand } => write!(f, "unop.{op:?} {operand}"),
            Compare { op, lhs, rhs } => write!(f, "cmp.{op:?} {lhs}, {rhs}"),
            Mov { src } => write!(f, "mov {src}"),
            LoadConst(cid) => write!(f, "ldconst {cid}"),

            // ── Dynamic objects / arrays ───────────────────────────────
            AllocObject { shape } => write!(f, "alloc_obj {shape}"),
            AllocArray { shape: Some(shape) } => write!(f, "alloc_arr {shape}"),
            AllocArray { shape: None } => f.write_str("alloc_arr"),
            AllocRegExp { pattern, flags } => write!(f, "alloc_regexp {pattern}, 0x{flags:x}"),
            AllocClosure { func } => write!(f, "alloc_closure {func}"),
            LoadProp { object, name } => write!(f, "ldprop {object}.{name}"),
            StoreProp {
                object,
                name,
                value,
            } => write!(f, "stprop {object}.{name}, {value}"),
            LoadPropIdx { object, index } => write!(f, "ldprop_idx {object}[{index}]"),
            StorePropIdx {
                object,
                index,
                value,
            } => write!(f, "stprop_idx {object}[{index}], {value}"),
            LoadPropDyn { object, key } => write!(f, "ldprop_dyn {object}[{key}]"),
            StorePropDyn { object, key, value } => {
                write!(f, "stprop_dyn {object}[{key}], {value}")
            }
            StoreOwnPropName {
                object,
                name,
                value,
                kind,
            } => write!(f, "stown_name.{kind:?} {object}.{name}, {value}"),
            StoreOwnPropDyn {
                object,
                key,
                value,
                kind,
            } => write!(f, "stown_dyn.{kind:?} {object}[{key}], {value}"),
            StoreOwnPropIdx {
                object,
                index,
                value,
                kind,
            } => write!(f, "stown_idx.{kind:?} {object}[{index}], {value}"),
            DefineMethod {
                object,
                name,
                func,
                length,
            } => write!(f, "define_method {object}.{name}, {func}, len={length}"),
            DeleteProp { object, key } => write!(f, "delprop {object}[{key}]"),
            TestProp { object, key } => match key {
                PropKey::Name(s) => write!(f, "testprop.name {object}, {s}"),
                PropKey::Index(i) => write!(f, "testprop.idx {object}, {i}"),
                PropKey::Dynamic(k) => write!(f, "testprop.dyn {object}, {k}"),
            },
            CopyDataProps { dst, src } => write!(f, "copy_data_props {dst}, {src}"),
            SetObjectWithProto { proto, obj } => write!(f, "set_obj_proto {proto}, {obj}"),
            ArraySpread { dst, index, src } => write!(f, "arr_spread {dst}[{index}], {src}"),
            CreateObjectWithExcludedKeys { obj, keys } => {
                write!(f, "create_obj_excl {obj}, [")?;
                fmt_val_list(f, keys)?;
                f.write_str("]")
            }
            DefineGetterSetterByValue {
                obj,
                key,
                getter,
                setter,
                set_name,
            } => write!(
                f,
                "define_gs {obj}[{key}], get={getter}, set={setter}, set_name={set_name}"
            ),
            GetTemplateObject { literal } => write!(f, "get_template_obj {literal}"),
            CreateIterResultObj { value, done } => {
                write!(f, "create_iter_result {value}, {done}")
            }

            // ── Iteration ──────────────────────────────────────────────
            GetIterator { obj } => write!(f, "get_iter {obj}"),
            GetAsyncIterator { obj } => write!(f, "get_async_iter {obj}"),
            IteratorNext { iterator } => write!(f, "iter_next {iterator}"),
            IteratorReturn { iterator } => write!(f, "iter_return {iterator}"),
            IteratorThrow { iterator } => write!(f, "iter_throw {iterator}"),
            GetPropIterator { obj } => write!(f, "get_prop_iter {obj}"),
            NextPropName { iterator } => write!(f, "next_prop_name {iterator}"),

            // ── Lexical / global / module ──────────────────────────────
            NewLexEnv {
                parent,
                num_vars,
                kind,
            } => {
                write!(f, "new_lex_env.{kind:?} ")?;
                fmt_env_prefix(f, *parent)?;
                write!(f, ", vars={num_vars}")
            }
            NewLexEnvWithName {
                parent,
                num_vars,
                scope_names,
            } => {
                f.write_str("new_lex_env_named ")?;
                fmt_env_prefix(f, *parent)?;
                write!(f, ", vars={num_vars}, names={scope_names}")
            }
            PopLexEnv => f.write_str("pop_lex_env"),
            GetEnv { env, level } => {
                f.write_str("get_env ")?;
                fmt_env_prefix(f, *env)?;
                write!(f, ", level={level}")
            }
            GetLexVar {
                env,
                level,
                slot,
                kind,
            } => {
                write!(f, "ldlex.{kind:?} ")?;
                fmt_env_prefix(f, *env)?;
                write!(f, "[{level}:{slot}]")
            }
            PutLexVar {
                env,
                level,
                slot,
                value,
                kind,
            } => {
                write!(f, "stlex.{kind:?} ")?;
                fmt_env_prefix(f, *env)?;
                write!(f, "[{level}:{slot}], {value}")
            }
            TryGetGlobal {
                name,
                default: Some(def),
            } => write!(f, "try_ldglobal {name}, default={def}"),
            TryGetGlobal {
                name,
                default: None,
            } => write!(f, "try_ldglobal {name}"),
            StoreGlobal { name, value } => write!(f, "stglobal {name}, {value}"),
            StoreGlobalRecord {
                name,
                value,
                is_const,
            } => write!(f, "stglobal_rec {name}, {value}, const={is_const}"),
            TryStoreGlobal { name, value } => write!(f, "try_stglobal {name}, {value}"),
            LoadModuleVar { index, kind } => write!(f, "ldmodvar.{kind:?} #{index}"),
            StoreModuleVar { index, value } => write!(f, "stmodvar #{index}, {value}"),
            GetModuleNamespace { index } => write!(f, "get_mod_ns #{index}"),
            DynamicImport { specifier } => write!(f, "dyn_import {specifier}"),
            RequireModule { specifier } => write!(f, "require_mod {specifier}"),

            // ── Dynamic calls / definitions ────────────────────────────
            Call {
                callee,
                this,
                args,
                kind,
            } => {
                write!(f, "call.{kind:?} {callee}")?;
                if let Some(t) = this {
                    write!(f, ", this={t}")?;
                }
                f.write_str("(")?;
                fmt_val_list(f, args)?;
                f.write_str(")")
            }
            DefineFunc {
                body,
                env,
                captures,
                length,
            } => {
                write!(f, "define_func {body}, env=")?;
                fmt_env_prefix(f, *env)?;
                write!(f, ", len={length}, caps=[")?;
                for (i, cap) in captures.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{}:{}", cap.name, cap.value)?;
                }
                f.write_str("]")
            }
            DefineClass(d) => write!(
                f,
                "define_class ctor={}, heritage={:?}, members={}, count={}",
                d.ctor, d.heritage, d.members, d.count
            ),
            DefineSendableClass(d) => write!(
                f,
                "define_sendable_class ctor={}, heritage={:?}, members={}, count={}",
                d.ctor, d.heritage, d.members, d.count
            ),

            // ── Private properties ─────────────────────────────────────
            LoadPrivate { level, slot, obj } => write!(f, "ldpriv {obj}[{level}:{slot}]"),
            StorePrivate {
                level,
                slot,
                obj,
                value,
            } => write!(f, "stpriv {obj}[{level}:{slot}], {value}"),
            DefinePrivate {
                level,
                slot,
                obj,
                value,
            } => write!(f, "defpriv {obj}[{level}:{slot}], {value}"),
            TestPrivate { level, slot, obj } => write!(f, "testpriv {obj}[{level}:{slot}]"),
            CreatePrivateNames { count, names } => {
                write!(f, "create_priv_names count={count}, names={names}")
            }

            // ── Exceptions ─────────────────────────────────────────────
            Throw { value } => write!(f, "throw {value}"),
            ThrowIfSuperNotCalled { value, kind } => {
                write!(f, "throw_if_super.{kind:?} {value}")
            }
            ThrowUndefinedIfHole { name, value } => {
                write!(f, "throw_if_hole {value}, name={name}")
            }
            ThrowUndefinedIfHoleWithName { name, value } => {
                write!(f, "throw_if_hole_named {value}, name={name}")
            }
            ThrowNotExists => f.write_str("throw_not_exists"),
            ThrowPatternNonCoercible => f.write_str("throw_pattern_non_coercible"),
            ThrowDeleteSuperProperty => f.write_str("throw_delete_super_prop"),
            ThrowConstAssignment { name } => write!(f, "throw_const_assign {name}"),
            ThrowIfNotObject { value } => write!(f, "throw_if_not_obj {value}"),

            // ── Generator / async ──────────────────────────────────────
            CreateGenerator { func } => write!(f, "create_gen {func}"),
            CreateAsyncGenerator { func } => write!(f, "create_async_gen {func}"),
            SetGeneratorState { genobj, state } => {
                write!(f, "set_gen_state {genobj}, {state}")
            }
            SuspendGenerator { genobj, value } => write!(f, "suspend_gen {genobj}, {value}"),
            ResumeGenerator { genobj } => write!(f, "resume_gen {genobj}"),
            GetResumeMode { genobj } => write!(f, "get_resume_mode {genobj}"),
            Await { value } => write!(f, "await {value}"),
            AwaitUncaught { funcobj, value } => write!(f, "await_uncaught {funcobj}, {value}"),
            AsyncFunctionEnter => f.write_str("async_enter"),
            AsyncResolve { funcobj, value } => write!(f, "async_resolve {funcobj}, {value}"),
            AsyncReject { funcobj, value } => write!(f, "async_reject {funcobj}, {value}"),
            AsyncGeneratorResolve {
                genobj,
                value,
                done,
            } => write!(f, "async_gen_resolve {genobj}, {value}, {done}"),
            AsyncGeneratorReject { genobj, value } => {
                write!(f, "async_gen_reject {genobj}, {value}")
            }
            NotifyConcurrentResult { value } => write!(f, "notify_concurrent {value}"),

            // ── Frame / special value loaders ──────────────────────────
            LoadSymbol => f.write_str("ldsymbol"),
            LoadNewTarget => f.write_str("ldnewtarget"),
            LoadGlobalObject => f.write_str("ldglobal_obj"),
            LoadFunction => f.write_str("ldfunction"),
            GetUnmappedArgs => f.write_str("get_unmapped_args"),
            CopyRestArgs { start_index } => write!(f, "copy_rest_args {start_index}"),

            // ── Super ──────────────────────────────────────────────────
            LoadSuper { key, this_value } => match key {
                SuperKey::Name(s) => write!(f, "ldsuper.name {this_value}.{s}"),
                SuperKey::Dynamic(k) => write!(f, "ldsuper.dyn {this_value}[{k}]"),
            },
            StoreSuper {
                key,
                this_value,
                value,
            } => match key {
                SuperKey::Name(s) => write!(f, "stsuper.name {this_value}.{s}, {value}"),
                SuperKey::Dynamic(k) => write!(f, "stsuper.dyn {this_value}[{k}], {value}"),
            },

            // ── Static typed compute, OOP & ETS (`#65`) ────────────────
            StaticUnary { op, ty, src } => write!(f, "static.{op}.{ty} {src}"),
            StaticBinary { op, ty, lhs, rhs } => write!(f, "static.{op}.{ty} {lhs}, {rhs}"),
            StaticCompare { op, ty, lhs, rhs } => {
                write!(f, "static.cmp.{op}.{ty} {lhs}, {rhs}")
            }
            StaticCast { from, to, src } => write!(f, "static.cast.{from}_to_{to} {src}"),
            CheckCast {
                val,
                target,
                non_null,
            } => {
                if *non_null {
                    write!(f, "checkcast.nonnull {val}, {target}")
                } else {
                    write!(f, "checkcast {val}, {target}")
                }
            }
            StaticInstanceOf { val, target } => write!(f, "isinstance {val}, {target}"),
            LoadType { class } => write!(f, "load_type {class}"),
            NewObject { class } => write!(f, "new_obj {class}"),
            NewArray { array_class, len } => write!(f, "new_arr {array_class}, {len}"),
            ArrayLen { arr } => write!(f, "arr_len {arr}"),
            LoadField { obj, class, field } => write!(f, "load_field {obj}, {class}::{field}"),
            StoreField {
                obj,
                class,
                field,
                val,
            } => write!(f, "store_field {obj}, {class}::{field}, {val}"),
            LoadStaticField { class, field } => write!(f, "load_static {class}::{field}"),
            StoreStaticField { class, field, val } => {
                write!(f, "store_static {class}::{field}, {val}")
            }
            LoadElem { arr, idx, elem_ty } => write!(f, "load_elem.{elem_ty} {arr}[{idx}]"),
            StoreElem {
                arr,
                idx,
                val,
                elem_ty,
            } => write!(f, "store_elem.{elem_ty} {arr}[{idx}], {val}"),
            CallStatic { callee, args } => {
                write!(f, "call.static {callee}(")?;
                fmt_val_list(f, args)?;
                f.write_str(")")
            }
            CallVirt {
                callee,
                receiver,
                args,
            } => {
                write!(f, "call.virt {callee}({receiver}")?;
                if !args.is_empty() {
                    f.write_str(", ")?;
                    fmt_val_list(f, args)?;
                }
                f.write_str(")")
            }
            EtsLoadByName { obj, field } => write!(f, "ets.ldbyname {obj}.{field}"),
            EtsStoreByName { obj, field, val } => {
                write!(f, "ets.stbyname {obj}.{field}, {val}")
            }
            EtsCallByName {
                receiver,
                method,
                args,
            } => {
                write!(f, "ets.callbyname {receiver}.{method}(")?;
                fmt_val_list(f, args)?;
                f.write_str(")")
            }
            EtsNullCheck { val } => write!(f, "ets.nullcheck {val}"),
            EtsEquals { strict, lhs, rhs } => {
                if *strict {
                    write!(f, "ets.strictequals {lhs}, {rhs}")
                } else {
                    write!(f, "ets.equals {lhs}, {rhs}")
                }
            }
            EtsTypeOf { val } => write!(f, "ets.typeof {val}"),
            EtsIsTrue { val } => write!(f, "ets.istrue {val}"),
            EtsNullValue => f.write_str("ets.nullvalue"),
            EtsIsNullValue { val } => write!(f, "ets.isnullvalue {val}"),
            EtsAsyncOp {
                kind,
                arg: Some(val),
            } => write!(f, "ets.async.{kind} {val}"),
            EtsAsyncOp { kind, arg: None } => write!(f, "ets.async.{kind}"),

            // ── Control ────────────────────────────────────────────────
            Branch { dest } => write!(f, "br {dest}"),
            CondBranch {
                cond,
                true_dest,
                false_dest,
            } => write!(f, "br_if {cond}, {true_dest}, {false_dest}"),
            Switch(d) => {
                write!(
                    f,
                    "switch {}, default={}, [",
                    d.discriminant, d.default_dest
                )?;
                for (i, case) in d.cases.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{} -> {}", case.value, case.target)?;
                }
                f.write_str("]")
            }
            Return { value: Some(v) } => write!(f, "ret {v}"),
            Return { value: None } => f.write_str("ret"),
            Phi { entries } => {
                f.write_str("phi [")?;
                for (i, entry) in entries.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(
                        f,
                        "({}:{:?}, {})",
                        entry.edge.from, entry.edge.kind, entry.value
                    )?;
                }
                f.write_str("]")
            }
            Unreachable => f.write_str("unreachable"),

            // ── Debug ──────────────────────────────────────────────────
            Debugger => f.write_str("debugger"),
        }
    }
}
