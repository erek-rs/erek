//! Unified ArkUI V2 + V1 declarative decompilation (`@ComponentV2`, `@ReusableV2`,
//! `@Local`, `@Param`/`@Once`/`@Require`, `@Event`, `@Provider`/`@Consumer`,
//! `@Monitor`, `@Computed`, `@ObservedV2`/`@Trace`, `Repeat`, `SNode::Block`
//! `observedDeepRender`, `observeRecycleComponentCreation`, `@BuilderParam`,
//! `CustomDialogController`, `@Extend`, standalone `@Builder`, and `256 KiB`
//! thread-stack deep UI tree safety).

use erek_ir::function::DebugData;
use erek_ir::op::SuperCheck;
use erek_ir::{EnvBase, LexEnvKind, OwnStoreKind};

use super::dec_common::{add_exception_param, add_try, const_array, const_object, link};
use super::*;

fn load_undef(m: &mut Module, b: BlockId) -> ValueId {
    let cid = m.consts.push(Const::Undefined);
    emit_val(m, b, Op::LoadConst(cid))
}

fn load_null(m: &mut Module, b: BlockId) -> ValueId {
    let cid = m.consts.push(Const::Null);
    emit_val(m, b, Op::LoadConst(cid))
}

fn make_closure(m: &mut Module, b: BlockId, body: FuncId, length: u16) -> ValueId {
    let df = emit_val(
        m,
        b,
        Op::DefineFunc {
            env: EnvBase::Current,
            body,
            captures: Vec::new(),
            length,
        },
    );
    emit_val(m, b, Op::AllocClosure { func: df })
}

fn make_obj(m: &mut Module, b: BlockId, props: &[(&str, ValueId)]) -> ValueId {
    let shape = const_object(m, Vec::new(), Vec::new());
    let obj = emit_val(m, b, Op::AllocObject { shape });
    for &(k, v) in props {
        let k_sym = m.sym.intern(k);
        emit_void(
            m,
            b,
            Op::StoreOwnPropName {
                object: obj,
                name: k_sym,
                value: v,
                kind: OwnStoreKind::OwnProp,
            },
        );
    }
    obj
}

fn make_arr(m: &mut Module, b: BlockId, elems: &[ValueId]) -> ValueId {
    let arr = emit_val(m, b, Op::AllocArray { shape: None });
    for (idx, &elem) in elems.iter().enumerate() {
        let idx_v = load_num(m, b, idx as f64);
        emit_void(
            m,
            b,
            Op::StoreOwnPropIdx {
                object: arr,
                index: idx_v,
                value: elem,
                kind: OwnStoreKind::OwnProp,
            },
        );
    }
    arr
}

fn call_method(
    m: &mut Module,
    b: BlockId,
    recv: ValueId,
    method: &str,
    args: Vec<ValueId>,
) -> ValueId {
    let m_sym = m.sym.intern(method);
    let callee = emit_val(
        m,
        b,
        Op::LoadProp {
            object: recv,
            name: m_sym,
        },
    );
    emit_val(
        m,
        b,
        Op::Call {
            callee,
            this: Some(recv),
            args,
            kind: CallKind::Dynamic,
        },
    )
}

fn set_param_names(m: &mut Module, fid: FuncId, names: &[&str]) {
    let syms: Vec<Sym> = names.iter().map(|n| m.sym.intern(n)).collect();
    m.func_mut(fid).unwrap().debug = Some(DebugData {
        param_names: syms,
        ..DebugData::default()
    });
}

fn emit_tslib_decorate(
    m: &mut Module,
    b: BlockId,
    decorators: &[ValueId],
    target: ValueId,
    key: &str,
    desc: ValueId,
) {
    let dec_fn = try_global(m, b, "__decorate");
    let dec_arr = make_arr(m, b, decorators);
    let key_v = load_str(m, b, key);
    let _ = emit_val(
        m,
        b,
        Op::Call {
            callee: dec_fn,
            this: None,
            args: vec![dec_arr, target, key_v, desc],
            kind: CallKind::Direct,
        },
    );
}

/// Emit `this.initParam(prop, ("prop" in params) ? params.prop : defaultVal)` via
/// multi-block `CondBranch` + `Phi` so both branch/phi and Wave 2B conditional
/// unwrapping are exercised end-to-end.
fn emit_v2_init_param_branch(
    m: &mut Module,
    fid: FuncId,
    cur_b: BlockId,
    this_v: ValueId,
    params_v: ValueId,
    prop: &str,
    default_fn: impl FnOnce(&mut Module, BlockId) -> ValueId,
) -> BlockId {
    let prop_s = load_str(m, cur_b, prop);
    let cond = emit_val(
        m,
        cur_b,
        Op::Compare {
            op: CmpOp::In,
            lhs: prop_s,
            rhs: params_v,
        },
    );
    let b_then = add_block(m, fid);
    let b_else = add_block(m, fid);
    let b_join = add_block(m, fid);
    emit_void(
        m,
        cur_b,
        Op::CondBranch {
            cond,
            true_dest: b_then,
            false_dest: b_else,
        },
    );
    link(m, cur_b, b_then);
    link(m, cur_b, b_else);

    let prop_sym = m.sym.intern(prop);
    let then_val = emit_val(
        m,
        b_then,
        Op::LoadProp {
            object: params_v,
            name: prop_sym,
        },
    );
    emit_void(m, b_then, Op::Branch { dest: b_join });
    link(m, b_then, b_join);

    let else_val = default_fn(m, b_else);
    emit_void(m, b_else, Op::Branch { dest: b_join });
    link(m, b_else, b_join);

    let phi = emit_val(
        m,
        b_join,
        Op::Phi {
            entries: vec![
                erek_ir::PhiInput::new(
                    Edge {
                        from: b_then,
                        kind: EdgeKind::Normal,
                    },
                    then_val,
                ),
                erek_ir::PhiInput::new(
                    Edge {
                        from: b_else,
                        kind: EdgeKind::Normal,
                    },
                    else_val,
                ),
            ],
        },
    );
    let prop_s2 = load_str(m, b_join, prop);
    let _ = call_method(m, b_join, this_v, "initParam", vec![prop_s2, phi]);
    b_join
}

// ── Test 1: `@Entry @ReusableV2 @ComponentV2 struct` inside top-level `try` ─

#[test]
fn arkui_v2_reusable_entry_struct_inside_try_with_decorators_computed_monitor_and_child() {
    let mut m = Module::new();
    let cid = add_record_class(&mut m, "L@bundle:com.demo/entry/ets/pages/DashPage;");

    // ── ChildV2 (`@ComponentV2 struct ChildV2`, non-entry) ──────────────
    let f_child_ctor = add_fn_in_class(&mut m, cid, "ChildV2", FunctionKind::Constructor);
    {
        let parent_p = add_param(&mut m, f_child_ctor);
        let params_p = add_param(&mut m, f_child_ctor);
        set_param_names(&mut m, f_child_ctor, &["parent", "params"]);
        let b0 = entry_of(&m, f_child_ctor);
        let super_callee = m.func(f_child_ctor).unwrap().params[0];
        let this_v = emit_val(
            &mut m,
            b0,
            Op::Call {
                callee: super_callee,
                this: None,
                args: vec![parent_p],
                kind: CallKind::Super,
            },
        );
        emit_void(
            &mut m,
            b0,
            Op::ThrowIfSuperNotCalled {
                value: this_v,
                kind: SuperCheck::NotCalled,
            },
        );
        let b1 = emit_v2_init_param_branch(
            &mut m,
            f_child_ctor,
            b0,
            this_v,
            params_p,
            "label",
            |m, b| load_str(m, b, "fallback"),
        );
        emit_void(
            &mut m,
            b1,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    let f_child_txt = add_fn_in_class(&mut m, cid, "child_txt_obs", FunctionKind::Arrow);
    {
        let _elmt = add_param(&mut m, f_child_txt);
        let _init = add_param(&mut m, f_child_txt);
        let b = entry_of(&m, f_child_txt);
        let this_v = m.func(f_child_txt).unwrap().params[2];
        let txt = try_global(&mut m, b, "Text");
        let lbl_sym = m.sym.intern("label");
        let lbl_v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: lbl_sym,
            },
        );
        let _ = call_method(&mut m, b, txt, "create", vec![lbl_v]);
        let _ = call_method(&mut m, b, txt, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_child_render = add_fn_in_class(&mut m, cid, "initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_child_render);
        let this_v = m.func(f_child_render).unwrap().params[2];
        let cl = make_closure(&mut m, b, f_child_txt, 2);
        let txt = try_global(&mut m, b, "Text");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl, txt],
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // ── DashPage (`@Entry @ReusableV2 @ComponentV2 struct DashPage`) ────
    let f_noop = add_fn_in_class(&mut m, cid, "empty_cb", FunctionKind::Arrow);
    {
        let b = entry_of(&m, f_noop);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_dash_ctor = add_fn_in_class(&mut m, cid, "DashPage", FunctionKind::Constructor);
    {
        let parent_p = add_param(&mut m, f_dash_ctor);
        let params_p = add_param(&mut m, f_dash_ctor);
        set_param_names(&mut m, f_dash_ctor, &["parent", "params"]);
        let b0 = entry_of(&m, f_dash_ctor);
        let super_callee = m.func(f_dash_ctor).unwrap().params[0];
        let this_v = emit_val(
            &mut m,
            b0,
            Op::Call {
                callee: super_callee,
                this: None,
                args: vec![parent_p],
                kind: CallKind::Super,
            },
        );
        emit_void(
            &mut m,
            b0,
            Op::ThrowIfSuperNotCalled {
                value: this_v,
                kind: SuperCheck::NotCalled,
            },
        );

        // `@Local count = 0` (`this.__ob_count = 0`)
        let zero = load_num(&mut m, b0, 0.0);
        let ob_count_sym = m.sym.intern("__ob_count");
        emit_void(
            &mut m,
            b0,
            Op::StoreProp {
                object: this_v,
                name: ob_count_sym,
                value: zero,
            },
        );

        // `@Param title = "Home"`
        let b1 = emit_v2_init_param_branch(
            &mut m,
            f_dash_ctor,
            b0,
            this_v,
            params_p,
            "title",
            |m, b| load_str(m, b, "Home"),
        );

        // `@Param @Once seed = 42`
        let b2 =
            emit_v2_init_param_branch(&mut m, f_dash_ctor, b1, this_v, params_p, "seed", |m, b| {
                load_num(m, b, 42.0)
            });

        // `@Param @Require reqId` (default `undefined`)
        let b3 = emit_v2_init_param_branch(
            &mut m,
            f_dash_ctor,
            b2,
            this_v,
            params_p,
            "reqId",
            load_undef,
        );

        // `@Event onTap` (`this.onTap = () => {}` empty stub omitted)
        let noop_cl = make_closure(&mut m, b3, f_noop, 0);
        let ontap_sym = m.sym.intern("onTap");
        emit_void(
            &mut m,
            b3,
            Op::StoreProp {
                object: this_v,
                name: ontap_sym,
                value: noop_cl,
            },
        );

        // `@Provider("appTheme") theme = "dark"`
        let dark_s = load_str(&mut m, b3, "dark");
        let ob_theme_sym = m.sym.intern("__ob_theme");
        emit_void(
            &mut m,
            b3,
            Op::StoreProp {
                object: this_v,
                name: ob_theme_sym,
                value: dark_s,
            },
        );

        // `@Consumer("appLocale") locale = "zh"`
        let zh_s = load_str(&mut m, b3, "zh");
        let ob_locale_sym = m.sym.intern("__ob_locale");
        emit_void(
            &mut m,
            b3,
            Op::StoreProp {
                object: this_v,
                name: ob_locale_sym,
                value: zh_s,
            },
        );

        let _ = call_method(&mut m, b3, this_v, "finalizeConstruction", vec![]);
        emit_void(
            &mut m,
            b3,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // Synthetic V2 methods (`rerender`, `resetStateVarsOnReuse`) — must trigger
    // `@ReusableV2` and be omitted from the emitted `struct`.
    let f_rerender = add_fn_in_class(&mut m, cid, "rerender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_rerender);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_reuse = add_fn_in_class(&mut m, cid, "resetStateVarsOnReuse", FunctionKind::Function);
    {
        let b = entry_of(&m, f_reuse);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // Synthetic backing getter/setter for `@Local count` (must be filtered out).
    let f_get_count = add_fn_in_class(&mut m, cid, "get_count", FunctionKind::Getter);
    {
        let b = entry_of(&m, f_get_count);
        let this_v = m.func(f_get_count).unwrap().params[2];
        let s = m.sym.intern("__ob_count");
        let v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(v) });
    }
    let f_set_count = add_fn_in_class(&mut m, cid, "set_count", FunctionKind::Setter);
    {
        let val_p = add_param(&mut m, f_set_count);
        let b = entry_of(&m, f_set_count);
        let this_v = m.func(f_set_count).unwrap().params[2];
        let s = m.sym.intern("__ob_count");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s,
                value: val_p,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // `@Computed get doubleCount() { return this.__ob_count * 2; }`
    let f_double_get = add_fn_in_class(&mut m, cid, "doubleCount", FunctionKind::Getter);
    {
        let b = entry_of(&m, f_double_get);
        let this_v = m.func(f_double_get).unwrap().params[2];
        let s = m.sym.intern("__ob_count");
        let c = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s,
            },
        );
        let two = load_num(&mut m, b, 2.0);
        let prod = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Mul,
                lhs: c,
                rhs: two,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(prod) });
    }

    // `@Monitor("count") onCountChange(mon)` reading `this.__ob_count`
    let f_on_count = add_fn_in_class(&mut m, cid, "onCountChange", FunctionKind::Function);
    {
        let mon_p = add_param(&mut m, f_on_count);
        set_param_names(&mut m, f_on_count, &["mon"]);
        let b = entry_of(&m, f_on_count);
        let this_v = m.func(f_on_count).unwrap().params[2];
        let mon_sym = m.sym.intern("mon");
        emit_void(
            &mut m,
            b,
            Op::ThrowUndefinedIfHoleWithName {
                name: mon_sym,
                value: mon_p,
            },
        );
        let log_fn = try_global(&mut m, b, "hilogInfo");
        let s = m.sym.intern("__ob_count");
        let cur = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s,
            },
        );
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: log_fn,
                this: None,
                args: vec![mon_p, cur],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // `DashPage.initialRender`: `Column { Search({ value: this.theme }).width("90%"); ChildV2({ label: this.title }) }`
    let f_col_obs = add_fn_in_class(&mut m, cid, "dash_col_obs", FunctionKind::Arrow);
    {
        let _elmt = add_param(&mut m, f_col_obs);
        let _init = add_param(&mut m, f_col_obs);
        let b = entry_of(&m, f_col_obs);
        let col = try_global(&mut m, b, "Column");
        let _ = call_method(&mut m, b, col, "create", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    // Atomic `Search` with explicit `Search.pop()` inside observe closure.
    let f_search_obs = add_fn_in_class(&mut m, cid, "dash_search_obs", FunctionKind::Arrow);
    {
        let _elmt = add_param(&mut m, f_search_obs);
        let _init = add_param(&mut m, f_search_obs);
        let b = entry_of(&m, f_search_obs);
        let this_v = m.func(f_search_obs).unwrap().params[2];
        let search = try_global(&mut m, b, "Search");
        let ob_theme = m.sym.intern("__ob_theme");
        let theme_v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: ob_theme,
            },
        );
        let opts_obj = make_obj(&mut m, b, &[("value", theme_v)]);
        let _ = call_method(&mut m, b, search, "create", vec![opts_obj]);
        let w = load_str(&mut m, b, "90%");
        let _ = call_method(&mut m, b, search, "width", vec![w]);
        let _ = call_method(&mut m, b, search, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    // Custom V2 child creation via `ViewV2.create(new ChildV2(this, { label: this.title }, undefined, elmtId, () => {}))`
    let f_child_obs = add_fn_in_class(&mut m, cid, "dash_child_obs", FunctionKind::Arrow);
    {
        let elmt_p = add_param(&mut m, f_child_obs);
        let _init = add_param(&mut m, f_child_obs);
        let b = entry_of(&m, f_child_obs);
        let this_v = m.func(f_child_obs).unwrap().params[2];
        let child_cls = try_global(&mut m, b, "ChildV2");
        let title_sym = m.sym.intern("title");
        let title_v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: title_sym,
            },
        );
        let props_obj = make_obj(&mut m, b, &[("label", title_v)]);
        let u = load_undef(&mut m, b);
        let noop_cl = make_closure(&mut m, b, f_noop, 0);
        // Bind into a lexical local `let componentCall = new ChildV2(...)` via named lexenv
        // so `Leaf::Decl` custom child resolution is exercised too!
        let sn_comp = m.sym.intern("componentCall");
        let scope_names = const_array(&mut m, vec![Const::String(sn_comp)]);
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names,
            },
        );
        let inst_child = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: child_cls,
                this: None,
                args: vec![this_v, props_obj, u, elmt_p, noop_cl],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: inst_child,
                kind: LexEnvKind::Plain,
            },
        );
        let loaded_child = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let view_v2 = try_global(&mut m, b, "ViewV2");
        let _ = call_method(&mut m, b, view_v2, "create", vec![loaded_child]);
        emit_void(&mut m, b, Op::PopLexEnv);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_dash_render = add_fn_in_class(&mut m, cid, "initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_dash_render);
        let this_v = m.func(f_dash_render).unwrap().params[2];
        let cl_col = make_closure(&mut m, b, f_col_obs, 2);
        let col = try_global(&mut m, b, "Column");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl_col, col],
        );

        let cl_search = make_closure(&mut m, b, f_search_obs, 2);
        let search = try_global(&mut m, b, "Search");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl_search, search],
        );
        // Redundant outer `Search.pop()` after atomic flush — must be swallowed!
        let _ = call_method(&mut m, b, search, "pop", vec![]);

        let cl_child = make_closure(&mut m, b, f_child_obs, 2);
        let child_name = load_str(&mut m, b, "ChildV2");
        let meta_obj = make_obj(&mut m, b, &[("name", child_name)]);
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl_child, meta_obj],
        );

        let _ = call_method(&mut m, b, col, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // Route factory closure `() => new DashPage(undefined, {})`
    let f_route_factory = add_fn_in_class(&mut m, cid, "route_factory", FunctionKind::Arrow);
    {
        let b = entry_of(&m, f_route_factory);
        let dash_cls = try_global(&mut m, b, "DashPage");
        let u = load_undef(&mut m, b);
        let empty = make_obj(&mut m, b, &[]);
        let inst = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dash_cls,
                this: None,
                args: vec![u, empty],
                kind: CallKind::New,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(inst) });
    }

    // `func_main_0`: wraps `ViewV2` polyfill + `ChildV2` + `DashPage` + `__decorate`
    // + `Object.defineProperty` + `registerNamedRoute` inside a top-level `try { ... } catch (e) { console.error(e); }`!
    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b_entry = entry_of(&m, f_main);
        let b_try = add_block(&mut m, f_main);
        let b_poly_then = add_block(&mut m, f_main);
        let b_try_body = add_block(&mut m, f_main);
        let b_catch = add_block(&mut m, f_main);
        let b_exit = add_block(&mut m, f_main);

        emit_void(&mut m, b_entry, Op::Branch { dest: b_try });
        link(&mut m, b_entry, b_try);

        // `if (!("finalizeConstruction" in ViewV2.prototype)) { Reflect.set(ViewV2.prototype, "finalizeConstruction", () => {}); }`
        let view_v2 = try_global(&mut m, b_try, "ViewV2");
        let proto_sym = m.sym.intern("prototype");
        let v2_proto = emit_val(
            &mut m,
            b_try,
            Op::LoadProp {
                object: view_v2,
                name: proto_sym,
            },
        );
        let fc_s = load_str(&mut m, b_try, "finalizeConstruction");
        let has_fc = emit_val(
            &mut m,
            b_try,
            Op::Compare {
                op: CmpOp::In,
                lhs: fc_s,
                rhs: v2_proto,
            },
        );
        let not_fc = emit_val(
            &mut m,
            b_try,
            Op::UnaryOp {
                op: UnOp::LogicalNot,
                operand: has_fc,
            },
        );
        emit_void(
            &mut m,
            b_try,
            Op::CondBranch {
                cond: not_fc,
                true_dest: b_poly_then,
                false_dest: b_try_body,
            },
        );
        link(&mut m, b_try, b_poly_then);
        link(&mut m, b_try, b_try_body);

        let reflect = try_global(&mut m, b_poly_then, "Reflect");
        let fc_s2 = load_str(&mut m, b_poly_then, "finalizeConstruction");
        let noop_fc = make_closure(&mut m, b_poly_then, f_noop, 0);
        let _ = call_method(
            &mut m,
            b_poly_then,
            reflect,
            "set",
            vec![v2_proto, fc_s2, noop_fc],
        );
        emit_void(&mut m, b_poly_then, Op::Branch { dest: b_try_body });
        link(&mut m, b_poly_then, b_try_body);

        // Define `ChildV2 extends ViewV2`
        let s_render = m.sym.intern("initialRender");
        let child_members = const_array(
            &mut m,
            vec![Const::String(s_render), Const::method_ref(f_child_render)],
        );
        let child_cls = emit_val(
            &mut m,
            b_try_body,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_child_ctor,
                heritage: Some(view_v2),
                members: child_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let child_sym = m.sym.intern("ChildV2");
        emit_void(
            &mut m,
            b_try_body,
            Op::StoreGlobalRecord {
                name: child_sym,
                value: child_cls,
                is_const: false,
            },
        );
        let child_proto = emit_val(
            &mut m,
            b_try_body,
            Op::LoadProp {
                object: child_cls,
                name: proto_sym,
            },
        );
        let dec_param_c = try_global(&mut m, b_try_body, "Param");
        let u_c = load_undef(&mut m, b_try_body);
        emit_tslib_decorate(
            &mut m,
            b_try_body,
            &[dec_param_c],
            child_proto,
            "label",
            u_c,
        );

        // Define `DashPage extends ViewV2`
        let s_rerender = m.sym.intern("rerender");
        let s_reuse = m.sym.intern("resetStateVarsOnReuse");
        let dash_members = const_array(
            &mut m,
            vec![
                Const::String(s_rerender),
                Const::method_ref(f_rerender),
                Const::String(s_reuse),
                Const::method_ref(f_reuse),
                Const::String(s_render),
                Const::method_ref(f_dash_render),
            ],
        );
        let dash_cls = emit_val(
            &mut m,
            b_try_body,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_dash_ctor,
                heritage: Some(view_v2),
                members: dash_members,
                member_attrs: Vec::new(),
                count: 3,
            })),
        );
        let dash_sym = m.sym.intern("DashPage");
        emit_void(
            &mut m,
            b_try_body,
            Op::StoreGlobalRecord {
                name: dash_sym,
                value: dash_cls,
                is_const: false,
            },
        );

        let dash_proto = emit_val(
            &mut m,
            b_try_body,
            Op::LoadProp {
                object: dash_cls,
                name: proto_sym,
            },
        );

        // Attach synthetic backing getter/setter `count` + `@Computed` getter `doubleCount`
        // via `Object.defineProperty` and overflow method `onCountChange`.
        let obj_g = try_global(&mut m, b_try_body, "Object");
        let s_count = load_str(&mut m, b_try_body, "count");
        let cl_get_count = make_closure(&mut m, b_try_body, f_get_count, 0);
        let cl_set_count = make_closure(&mut m, b_try_body, f_set_count, 1);
        let desc_count = make_obj(
            &mut m,
            b_try_body,
            &[("get", cl_get_count), ("set", cl_set_count)],
        );
        let _ = call_method(
            &mut m,
            b_try_body,
            obj_g,
            "defineProperty",
            vec![dash_proto, s_count, desc_count],
        );

        let s_double = load_str(&mut m, b_try_body, "doubleCount");
        let cl_double = make_closure(&mut m, b_try_body, f_double_get, 0);
        let desc_double = make_obj(&mut m, b_try_body, &[("get", cl_double)]);
        let _ = call_method(
            &mut m,
            b_try_body,
            obj_g,
            "defineProperty",
            vec![dash_proto, s_double, desc_double],
        );

        let on_count_sym = m.sym.intern("onCountChange");
        let cl_on_count = make_closure(&mut m, b_try_body, f_on_count, 1);
        let _ = emit_val(
            &mut m,
            b_try_body,
            Op::DefineMethod {
                object: dash_proto,
                name: on_count_sym,
                func: cl_on_count,
                length: 1,
            },
        );

        // Decorators via `__decorate`
        let u = load_undef(&mut m, b_try_body);
        let null_v = load_null(&mut m, b_try_body);
        let dec_local = try_global(&mut m, b_try_body, "Local");
        emit_tslib_decorate(
            &mut m,
            b_try_body,
            &[dec_local],
            dash_proto,
            "__ob_count",
            u,
        );

        let dec_param = try_global(&mut m, b_try_body, "Param");
        emit_tslib_decorate(&mut m, b_try_body, &[dec_param], dash_proto, "title", u);

        let dec_once = try_global(&mut m, b_try_body, "Once");
        emit_tslib_decorate(
            &mut m,
            b_try_body,
            &[dec_param, dec_once],
            dash_proto,
            "seed",
            u,
        );

        let dec_req = try_global(&mut m, b_try_body, "Require");
        emit_tslib_decorate(
            &mut m,
            b_try_body,
            &[dec_param, dec_req],
            dash_proto,
            "reqId",
            u,
        );

        let dec_event = try_global(&mut m, b_try_body, "Event");
        emit_tslib_decorate(&mut m, b_try_body, &[dec_event], dash_proto, "onTap", u);

        let prov_fn = try_global(&mut m, b_try_body, "Provider");
        let app_theme = load_str(&mut m, b_try_body, "appTheme");
        let dec_prov = emit_val(
            &mut m,
            b_try_body,
            Op::Call {
                callee: prov_fn,
                this: None,
                args: vec![app_theme],
                kind: CallKind::Direct,
            },
        );
        emit_tslib_decorate(&mut m, b_try_body, &[dec_prov], dash_proto, "__ob_theme", u);

        let cons_fn = try_global(&mut m, b_try_body, "Consumer");
        let app_locale = load_str(&mut m, b_try_body, "appLocale");
        let dec_cons = emit_val(
            &mut m,
            b_try_body,
            Op::Call {
                callee: cons_fn,
                this: None,
                args: vec![app_locale],
                kind: CallKind::Direct,
            },
        );
        emit_tslib_decorate(
            &mut m,
            b_try_body,
            &[dec_cons],
            dash_proto,
            "__ob_locale",
            u,
        );

        let dec_computed = try_global(&mut m, b_try_body, "Computed");
        emit_tslib_decorate(
            &mut m,
            b_try_body,
            &[dec_computed],
            dash_proto,
            "doubleCount",
            null_v,
        );

        let mon_fn = try_global(&mut m, b_try_body, "Monitor");
        let s_mon_path = load_str(&mut m, b_try_body, "count");
        let dec_mon = emit_val(
            &mut m,
            b_try_body,
            Op::Call {
                callee: mon_fn,
                this: None,
                args: vec![s_mon_path],
                kind: CallKind::Direct,
            },
        );
        emit_tslib_decorate(
            &mut m,
            b_try_body,
            &[dec_mon],
            dash_proto,
            "onCountChange",
            null_v,
        );

        // `registerNamedRoute(() => new DashPage(undefined, {}), "", ...)`
        let reg_fn = try_global(&mut m, b_try_body, "registerNamedRoute");
        let route_cl = make_closure(&mut m, b_try_body, f_route_factory, 0);
        let empty_route = load_str(&mut m, b_try_body, "");
        let _ = emit_val(
            &mut m,
            b_try_body,
            Op::Call {
                callee: reg_fn,
                this: None,
                args: vec![route_cl, empty_route],
                kind: CallKind::Direct,
            },
        );

        emit_void(&mut m, b_try_body, Op::Branch { dest: b_exit });
        link(&mut m, b_try_body, b_exit);

        // Boilerplate ArkTS module-init pure-rethrow `catch (e) { throw e; }`
        let exc = add_exception_param(&mut m, b_catch);
        emit_void(&mut m, b_catch, Op::Throw { value: exc });

        add_try(
            &mut m,
            f_main,
            vec![b_try, b_poly_then, b_try_body],
            b_catch,
            exc,
        );
        emit_void(&mut m, b_exit, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;

    assert!(
        !out.lines()
            .any(|l| l.trim_start().starts_with("/* elided ")),
        "ArkUI mode must suppress elided guard comments:\n{out}"
    );
    assert!(
        !out.contains("try {")
            && !out.contains("try region ")
            && !out.contains("finalizeConstruction")
            && !out.contains("registerNamedRoute"),
        "ArkTS module-init try/polyfill/route boilerplate must be unwrapped:\n{out}"
    );
    assert!(
        out.contains("@ComponentV2\nstruct ChildV2 {\n  @Param label: any = \"fallback\";"),
        "non-entry ChildV2 must emit `@ComponentV2 struct ChildV2` without `@Entry`:\n{out}"
    );
    assert!(
        !out.contains("@Entry\n@ComponentV2\nstruct ChildV2"),
        "ChildV2 must NOT receive `@Entry`:\n{out}"
    );
    assert!(
        out.contains("@Entry\n@ReusableV2\n@ComponentV2\nstruct DashPage {"),
        "DashPage must emit `@Entry @ReusableV2 @ComponentV2 struct DashPage`:\n{out}"
    );
    assert!(
        out.contains("  @Local count = 0.0;"),
        "missing @Local count:\n{out}"
    );
    assert!(
        out.contains("  @Param title: any = \"Home\";"),
        "missing unwrapped @Param title:\n{out}"
    );
    assert!(
        out.contains("  @Param @Once seed: any = 42.0;"),
        "missing @Param @Once seed:\n{out}"
    );
    assert!(
        out.contains("  @Param @Require reqId: any;"),
        "missing @Param @Require reqId:\n{out}"
    );
    assert!(
        out.contains("  @Event onTap: any;"),
        "missing @Event onTap without stub:\n{out}"
    );
    assert!(
        out.contains("  @Provider(\"appTheme\") theme: any = \"dark\";"),
        "missing @Provider(\"appTheme\") theme:\n{out}"
    );
    assert!(
        out.contains("  @Consumer(\"appLocale\") locale: any = \"zh\";"),
        "missing @Consumer(\"appLocale\") locale:\n{out}"
    );
    assert!(
        !out.contains("get count(") && !out.contains("set count(") && !out.contains("set_count"),
        "synthetic @Local backing getter/setter must be dropped:\n{out}"
    );
    assert!(
        out.contains("  @Computed\n  get doubleCount()") && out.contains("this.count * 2.0"),
        "@Computed getter must be preserved with `__ob_count` rewritten to `this.count`:\n{out}"
    );
    assert!(
        out.contains("  @Monitor(\"count\")\n  onCountChange(mon)")
            && out.contains("hilogInfo$1(mon, __ob_count)")
            && out.contains("const __ob_count = this.count;"),
        "@Monitor method must be emitted with `__ob_count` rewritten to `this.count`:\n{out}"
    );
    assert!(
        out.contains("Search({ value: this.theme })\n        .width(\"90%\")\n      ChildV2({ label: this.title })"),
        "atomic Search must flush immediately before sibling ChildV2 with zero Search.pop():\n{out}"
    );
    assert!(
        !out.contains("Search.pop")
            && !out.contains("ViewV2.create")
            && !out.contains("this.__ob_")
            && !out.contains("__decorate"),
        "imperative ViewV2/Search.pop/this.__ob_/__decorate plumbing must not leak:\n{out}"
    );
}

// ── Test 2: `@ObservedV2 class` with `@Trace`, `@Computed`, and `@Monitor` ──

#[test]
fn arkui_v2_observed_model_class_recovers_trace_computed_and_monitor_without_view_class() {
    let mut m = Module::new();
    let cid = add_record_class(&mut m, "L@bundle:com.demo/entry/ets/model/UserStore;");

    let f_ctor = add_fn_in_class(&mut m, cid, "UserStore", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_ctor);
        let this_v = m.func(f_ctor).unwrap().params[2];
        let ten = load_num(&mut m, b, 10.0);
        let s_score = m.sym.intern("__ob_score");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_score,
                value: ten,
            },
        );
        let ada = load_str(&mut m, b, "Ada");
        let s_name = m.sym.intern("__ob_name");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_name,
                value: ada,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    let f_reset = add_fn_in_class(&mut m, cid, "reset", FunctionKind::Function);
    {
        let b = entry_of(&m, f_reset);
        let this_v = m.func(f_reset).unwrap().params[2];
        let zero = load_num(&mut m, b, 0.0);
        let s_score = m.sym.intern("__ob_score");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_score,
                value: zero,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // Synthetic backing getter/setter for `score` (must be filtered out).
    let f_get_score = add_fn_in_class(&mut m, cid, "get_score", FunctionKind::Getter);
    {
        let b = entry_of(&m, f_get_score);
        let this_v = m.func(f_get_score).unwrap().params[2];
        let s_score = m.sym.intern("__ob_score");
        let v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s_score,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(v) });
    }

    // `@Computed get badge() { return this.__ob_name + ":" + this.__ob_score; }`
    let f_get_badge = add_fn_in_class(&mut m, cid, "badge", FunctionKind::Getter);
    {
        let b = entry_of(&m, f_get_badge);
        let this_v = m.func(f_get_badge).unwrap().params[2];
        let s_name = m.sym.intern("__ob_name");
        let s_score = m.sym.intern("__ob_score");
        let n = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s_name,
            },
        );
        let colon = load_str(&mut m, b, ":");
        let p1 = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: n,
                rhs: colon,
            },
        );
        let sc = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s_score,
            },
        );
        let res = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: p1,
                rhs: sc,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(res) });
    }

    // `@Monitor("score") onScoreChange(m)`
    let f_on_score = add_fn_in_class(&mut m, cid, "onScoreChange", FunctionKind::Function);
    {
        let m_p = add_param(&mut m, f_on_score);
        set_param_names(&mut m, f_on_score, &["m"]);
        let b = entry_of(&m, f_on_score);
        let this_v = m.func(f_on_score).unwrap().params[2];
        let notify = try_global(&mut m, b, "notifyScore");
        let s_score = m.sym.intern("__ob_score");
        let sc = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s_score,
            },
        );
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: notify,
                this: None,
                args: vec![m_p, sc],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // Module-only `@ObservedV2` (zero `ViewPU`/`ViewV2` classes in this file — must still trigger `try_emit_arkui_main`!).
    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let s_reset = m.sym.intern("reset");
        let s_on_score = m.sym.intern("onScoreChange");
        let members = const_array(
            &mut m,
            vec![
                Const::String(s_reset),
                Const::method_ref(f_reset),
                Const::String(s_on_score),
                Const::method_ref(f_on_score),
            ],
        );
        let cls_v = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor,
                heritage: None,
                members,
                member_attrs: Vec::new(),
                count: 2,
            })),
        );
        let proto_sym = m.sym.intern("prototype");
        let proto = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_v,
                name: proto_sym,
            },
        );
        let obj_g = try_global(&mut m, b, "Object");

        // Backing getter for `score`
        let k_score = load_str(&mut m, b, "score");
        let cl_get_score = make_closure(&mut m, b, f_get_score, 0);
        let desc_score = make_obj(&mut m, b, &[("get", cl_get_score)]);
        let _ = call_method(
            &mut m,
            b,
            obj_g,
            "defineProperty",
            vec![proto, k_score, desc_score],
        );

        // `@Computed` getter for `badge` via `Object.defineProperty` + direct `Computed(proto, "badge", desc)`
        let k_badge = load_str(&mut m, b, "badge");
        let cl_get_badge = make_closure(&mut m, b, f_get_badge, 0);
        let desc_badge = make_obj(&mut m, b, &[("get", cl_get_badge)]);
        let _ = call_method(
            &mut m,
            b,
            obj_g,
            "defineProperty",
            vec![proto, k_badge, desc_badge],
        );

        // Direct `es2abc` inline decorator calls:
        // `Trace(proto, "__ob_score"); Trace(proto, "__ob_name");`
        let trace_fn = try_global(&mut m, b, "Trace");
        let ob_score_s = load_str(&mut m, b, "__ob_score");
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: trace_fn,
                this: None,
                args: vec![proto, ob_score_s],
                kind: CallKind::Direct,
            },
        );
        let ob_name_s = load_str(&mut m, b, "__ob_name");
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: trace_fn,
                this: None,
                args: vec![proto, ob_name_s],
                kind: CallKind::Direct,
            },
        );

        let computed_fn = try_global(&mut m, b, "Computed");
        let k_badge2 = load_str(&mut m, b, "badge");
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: computed_fn,
                this: None,
                args: vec![proto, k_badge2, desc_badge],
                kind: CallKind::Direct,
            },
        );

        let mon_fn = try_global(&mut m, b, "Monitor");
        let k_score2 = load_str(&mut m, b, "score");
        let mon_dec = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: mon_fn,
                this: None,
                args: vec![k_score2],
                kind: CallKind::Direct,
            },
        );
        let null_v = load_null(&mut m, b);
        emit_tslib_decorate(&mut m, b, &[mon_dec], proto, "onScoreChange", null_v);

        // Chained `ets_loader` class decorator `UserStore = ObservedV2(cls_v)` stored to module slot
        let obs_v2_fn = try_global(&mut m, b, "ObservedV2");
        let wrapped_cls = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: obs_v2_fn,
                this: None,
                args: vec![cls_v],
                kind: CallKind::Direct,
            },
        );
        let store_sym = m.sym.intern("UserStore");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: store_sym,
                value: wrapped_cls,
                is_const: false,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;

    assert!(
        out.contains("@ObservedV2\nclass UserStore {"),
        "must emit `@ObservedV2 class UserStore` at top-level without `func_main_0`:\n{out}"
    );
    assert!(
        !out.contains("function func_main_0"),
        "must unwrap `func_main_0` even when module has only `@ObservedV2` classes:\n{out}"
    );
    assert!(
        out.contains("  @Trace score = 10.0;") && out.contains("  @Trace name = \"Ada\";"),
        "must recover `@Trace` fields cleanly:\n{out}"
    );
    assert!(
        !out.contains("get score("),
        "synthetic `@Trace` backing getter must be omitted:\n{out}"
    );
    assert!(
        out.contains("  @Computed\n  get badge()")
            && out.contains("this.name + \":\"")
            && out.contains("this.score"),
        "`@Computed get badge()` must be preserved with `this.__ob_*` rewritten:\n{out}"
    );
    assert!(
        out.contains("  @Monitor(\"score\")\n  onScoreChange(m)") && out.contains("this.score"),
        "`@Monitor` method must be preserved with `this.__ob_*` rewritten:\n{out}"
    );
    assert!(
        out.contains("this.score = 0.0;"),
        "user method `reset()` must rewrite `this.__ob_score` to `this.score`:\n{out}"
    );
    assert!(
        !out.contains("this.__ob_") && !out.contains("__decorate"),
        "no `this.__ob_` backing property or raw `__decorate` should remain:\n{out}"
    );
}

// ── Test 3: V2 `Repeat(this.items, this)` fluent chain reconstruction ───────

#[test]
fn arkui_v2_repeat_fluent_chain_reconstructs_each_template_key_and_virtual_scroll() {
    let mut m = Module::new();
    let cid = add_record_class(&mut m, "L@bundle:com.demo/entry/ets/pages/FeedList;");

    let f_ctor = add_fn_in_class(&mut m, cid, "FeedList", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_ctor);
        let this_v = m.func(f_ctor).unwrap().params[2];
        let a = load_str(&mut m, b, "a");
        let b_s = load_str(&mut m, b, "b");
        let arr = make_arr(&mut m, b, &[a, b_s]);
        let s_items = m.sym.intern("__ob_items");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_items,
                value: arr,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // `.each((ri) => { ListItem { Text(ri.item) } })`
    let f_each_li = add_fn_in_class(&mut m, cid, "each_li_obs", FunctionKind::Arrow);
    {
        let _elmt = add_param(&mut m, f_each_li);
        let _init = add_param(&mut m, f_each_li);
        let b = entry_of(&m, f_each_li);
        let li = try_global(&mut m, b, "ListItem");
        let _ = call_method(&mut m, b, li, "create", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_each_txt = add_fn_in_class(&mut m, cid, "each_txt_obs", FunctionKind::Arrow);
    {
        let _elmt = add_param(&mut m, f_each_txt);
        let _init = add_param(&mut m, f_each_txt);
        let b = entry_of(&m, f_each_txt);
        let txt = try_global(&mut m, b, "Text");
        let ri = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let item_sym = m.sym.intern("item");
        let item_v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: ri,
                name: item_sym,
            },
        );
        let _ = call_method(&mut m, b, txt, "create", vec![item_v]);
        let _ = call_method(&mut m, b, txt, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_each_cb = add_fn_in_class(&mut m, cid, "repeat_each", FunctionKind::Arrow);
    {
        let ri_p = add_param(&mut m, f_each_cb);
        set_param_names(&mut m, f_each_cb, &["ri"]);
        let b = entry_of(&m, f_each_cb);
        let this_v = m.func(f_each_cb).unwrap().params[2];
        let sn_ri = m.sym.intern("riVal");
        let scope_names = const_array(&mut m, vec![Const::String(sn_ri)]);
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: ri_p,
                kind: LexEnvKind::Plain,
            },
        );
        let cl_li = make_closure(&mut m, b, f_each_li, 2);
        let li = try_global(&mut m, b, "ListItem");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl_li, li],
        );
        let cl_txt = make_closure(&mut m, b, f_each_txt, 2);
        let txt = try_global(&mut m, b, "Text");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl_txt, txt],
        );
        let _ = call_method(&mut m, b, li, "pop", vec![]);
        emit_void(&mut m, b, Op::PopLexEnv);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // `.key((item, idx) => idx)`
    let f_key_cb = add_fn_in_class(&mut m, cid, "repeat_key", FunctionKind::Arrow);
    {
        let _item_p = add_param(&mut m, f_key_cb);
        let idx_p = add_param(&mut m, f_key_cb);
        set_param_names(&mut m, f_key_cb, &["item", "idx"]);
        let b = entry_of(&m, f_key_cb);
        emit_void(&mut m, b, Op::Return { value: Some(idx_p) });
    }

    // `.templateId((item) => "vip")`
    let f_tid_cb = add_fn_in_class(&mut m, cid, "repeat_tid", FunctionKind::Arrow);
    {
        let _item_p = add_param(&mut m, f_tid_cb);
        set_param_names(&mut m, f_tid_cb, &["item"]);
        let b = entry_of(&m, f_tid_cb);
        let vip = load_str(&mut m, b, "vip");
        emit_void(&mut m, b, Op::Return { value: Some(vip) });
    }

    // `.template("vip", (ri) => { ListItem { Text("VIP") } }, { cachedCount: 2 })`
    let f_tpl_txt = add_fn_in_class(&mut m, cid, "tpl_txt_obs", FunctionKind::Arrow);
    {
        let _elmt = add_param(&mut m, f_tpl_txt);
        let _init = add_param(&mut m, f_tpl_txt);
        let b = entry_of(&m, f_tpl_txt);
        let txt = try_global(&mut m, b, "Text");
        let vip = load_str(&mut m, b, "VIP");
        let _ = call_method(&mut m, b, txt, "create", vec![vip]);
        let _ = call_method(&mut m, b, txt, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_tpl_cb = add_fn_in_class(&mut m, cid, "repeat_tpl", FunctionKind::Arrow);
    {
        let _ri_p = add_param(&mut m, f_tpl_cb);
        set_param_names(&mut m, f_tpl_cb, &["ri"]);
        let b = entry_of(&m, f_tpl_cb);
        let this_v = m.func(f_tpl_cb).unwrap().params[2];
        let cl_li = make_closure(&mut m, b, f_each_li, 2);
        let li = try_global(&mut m, b, "ListItem");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl_li, li],
        );
        let cl_txt = make_closure(&mut m, b, f_tpl_txt, 2);
        let txt = try_global(&mut m, b, "Text");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl_txt, txt],
        );
        let _ = call_method(&mut m, b, li, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // Observe closure wrapping `Repeat(this.__ob_items, this)...render(isInitialRender)`
    let f_repeat_obs = add_fn_in_class(&mut m, cid, "repeat_obs", FunctionKind::Arrow);
    {
        let _elmt = add_param(&mut m, f_repeat_obs);
        let is_init_p = add_param(&mut m, f_repeat_obs);
        set_param_names(&mut m, f_repeat_obs, &["elmtId", "isInitialRender"]);
        let b = entry_of(&m, f_repeat_obs);
        let this_v = m.func(f_repeat_obs).unwrap().params[2];
        let repeat_fn = try_global(&mut m, b, "Repeat");
        let s_items = m.sym.intern("__ob_items");
        let items_v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s_items,
            },
        );
        let c0 = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: repeat_fn,
                this: None,
                args: vec![items_v, this_v],
                kind: CallKind::Direct,
            },
        );
        let cl_each = make_closure(&mut m, b, f_each_cb, 1);
        let c1 = call_method(&mut m, b, c0, "each", vec![cl_each]);
        let cl_key = make_closure(&mut m, b, f_key_cb, 2);
        let c2 = call_method(&mut m, b, c1, "key", vec![cl_key]);
        let cl_tid = make_closure(&mut m, b, f_tid_cb, 1);
        let c3 = call_method(&mut m, b, c2, "templateId", vec![cl_tid]);
        let vip_s = load_str(&mut m, b, "vip");
        let cl_tpl = make_closure(&mut m, b, f_tpl_cb, 1);
        let two = load_num(&mut m, b, 2.0);
        let tpl_opts = make_obj(&mut m, b, &[("cachedCount", two)]);
        let c4 = call_method(&mut m, b, c3, "template", vec![vip_s, cl_tpl, tpl_opts]);
        let hundred = load_num(&mut m, b, 100.0);
        let vs_opts = make_obj(&mut m, b, &[("totalCount", hundred)]);
        let c5 = call_method(&mut m, b, c4, "virtualScroll", vec![vs_opts]);
        let _ = call_method(&mut m, b, c5, "render", vec![is_init_p]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_list_obs = add_fn_in_class(&mut m, cid, "list_obs", FunctionKind::Arrow);
    {
        let _elmt = add_param(&mut m, f_list_obs);
        let _init = add_param(&mut m, f_list_obs);
        let b = entry_of(&m, f_list_obs);
        let list = try_global(&mut m, b, "List");
        let _ = call_method(&mut m, b, list, "create", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_render = add_fn_in_class(&mut m, cid, "initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_render);
        let this_v = m.func(f_render).unwrap().params[2];
        let cl_list = make_closure(&mut m, b, f_list_obs, 2);
        let list = try_global(&mut m, b, "List");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl_list, list],
        );
        let cl_rep = make_closure(&mut m, b, f_repeat_obs, 2);
        let repeat_g = try_global(&mut m, b, "Repeat");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl_rep, repeat_g],
        );
        let _ = call_method(&mut m, b, list, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let view_v2 = try_global(&mut m, b, "ViewV2");
        let s_render = m.sym.intern("initialRender");
        let members = const_array(
            &mut m,
            vec![Const::String(s_render), Const::method_ref(f_render)],
        );
        let cls_v = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor,
                heritage: Some(view_v2),
                members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let proto_sym = m.sym.intern("prototype");
        let proto = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_v,
                name: proto_sym,
            },
        );
        let dec_local = try_global(&mut m, b, "Local");
        let u = load_undef(&mut m, b);
        emit_tslib_decorate(&mut m, b, &[dec_local], proto, "__ob_items", u);
        let feed_sym = m.sym.intern("FeedList");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: feed_sym,
                value: cls_v,
                is_const: false,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;

    assert!(
        out.contains("@ComponentV2\nstruct FeedList {\n  @Local items = [\"a\", \"b\"];"),
        "must emit `@ComponentV2 struct FeedList` with clean `@Local items = [\"a\", \"b\"]`:\n{out}"
    );
    assert!(
        out.contains("Repeat(this.items)"),
        "must strip synthetic 2nd `this` arg and `__ob_` prefix on `Repeat(this.items)`:\n{out}"
    );
    assert!(
        out.contains(".each((ri) => {\n          ListItem() {\n            Text("),
        "must reconstruct `.each` UI subtree iteratively:\n{out}"
    );
    assert!(
        out.contains(".key((item, idx) =>"),
        "must preserve `.key(...)`:\n{out}"
    );
    assert!(
        out.contains(".templateId((item) =>"),
        "must preserve `.templateId(...)`:\n{out}"
    );
    assert!(
        out.contains(".template(\"vip\", (ri) => {\n          ListItem() {\n            Text(\"VIP\")\n          }\n        }, { cachedCount: 2.0 })"),
        "must reconstruct `.template` UI subtree and options:\n{out}"
    );
    assert!(
        out.contains(".virtualScroll({ totalCount: 100.0 })"),
        "must preserve `.virtualScroll(...)`:\n{out}"
    );
    assert!(
        !out.contains("observeComponentCreation2")
            && !out.contains(".render(")
            && !out.contains("ListItem.pop")
            && !out.contains("__decorate"),
        "must leave zero imperative Repeat/observe/__decorate leaks:\n{out}"
    );
}

// ── Test 4: `SNode::Block` `observedDeepRender`, `observeRecycleComponentCreation`,
//            `@BuilderParam`, `CustomDialogController`, `@Extend(Text)`, & standalone `@Builder`

#[test]
fn arkui_block_deep_render_recycle_builder_param_dialog_extend_and_top_builder() {
    let mut m = Module::new();
    let cid = add_record_class(&mut m, "L@bundle:com.demo/entry/ets/pages/HostPage;");

    // 1. Top-level `@Extend(Text) function fancy(size)` (`_____Text__fancy`)
    let f_extend = add_fn_in_class(&mut m, cid, "_____Text__fancy", FunctionKind::Function);
    {
        let size_p = add_param(&mut m, f_extend);
        set_param_names(&mut m, f_extend, &["size"]);
        let b = entry_of(&m, f_extend);
        let txt = try_global(&mut m, b, "Text");
        let _ = call_method(&mut m, b, txt, "fontSize", vec![size_p]);
        let color = load_str(&mut m, b, "#333");
        let _ = call_method(&mut m, b, txt, "fontColor", vec![color]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // 2. Standalone top-level `@Builder function GlobalHeader(title, parent)`
    //    using `(parent ? parent : this).observeComponentCreation2(...)` — trailing
    //    synthetic `parent` parameter must be stripped!
    let f_hdr_txt = add_fn_in_class(&mut m, cid, "hdr_txt_obs", FunctionKind::Arrow);
    {
        let _elmt = add_param(&mut m, f_hdr_txt);
        let _init = add_param(&mut m, f_hdr_txt);
        let b = entry_of(&m, f_hdr_txt);
        let txt = try_global(&mut m, b, "Text");
        let title_v = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = call_method(&mut m, b, txt, "create", vec![title_v]);
        let _ = call_method(&mut m, b, txt, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_global_builder = add_fn_in_class(&mut m, cid, "GlobalHeader", FunctionKind::Function);
    {
        let title_p = add_param(&mut m, f_global_builder);
        let parent_p = add_param(&mut m, f_global_builder);
        set_param_names(&mut m, f_global_builder, &["title", "parent"]);
        let b0 = entry_of(&m, f_global_builder);
        let this_v = m.func(f_global_builder).unwrap().params[2];

        let sn_title = m.sym.intern("titleSlot");
        let scope_names = const_array(&mut m, vec![Const::String(sn_title)]);
        let _ = emit_val(
            &mut m,
            b0,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names,
            },
        );
        emit_void(
            &mut m,
            b0,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: title_p,
                kind: LexEnvKind::Plain,
            },
        );

        // `const recv = parent ? parent : this; recv.observeComponentCreation2(...)`
        let b_then = add_block(&mut m, f_global_builder);
        let b_else = add_block(&mut m, f_global_builder);
        let b_join = add_block(&mut m, f_global_builder);
        emit_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: parent_p,
                true_dest: b_then,
                false_dest: b_else,
            },
        );
        link(&mut m, b0, b_then);
        link(&mut m, b0, b_else);
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        link(&mut m, b_then, b_join);
        emit_void(&mut m, b_else, Op::Branch { dest: b_join });
        link(&mut m, b_else, b_join);

        let recv_phi = emit_val(
            &mut m,
            b_join,
            Op::Phi {
                entries: vec![
                    erek_ir::PhiInput::new(
                        Edge {
                            from: b_then,
                            kind: EdgeKind::Normal,
                        },
                        parent_p,
                    ),
                    erek_ir::PhiInput::new(
                        Edge {
                            from: b_else,
                            kind: EdgeKind::Normal,
                        },
                        this_v,
                    ),
                ],
            },
        );
        let cl_txt = make_closure(&mut m, b_join, f_hdr_txt, 2);
        let txt = try_global(&mut m, b_join, "Text");
        let _ = call_method(
            &mut m,
            b_join,
            recv_phi,
            "observeComponentCreation2",
            vec![cl_txt, txt],
        );
        emit_void(&mut m, b_join, Op::PopLexEnv);
        emit_void(&mut m, b_join, Op::Return { value: None });
    }

    // 3. `@CustomDialog @ComponentV2 struct ConfirmDlg` (`extends BaseCustomDialog`)
    let f_dlg_ctor = add_fn_in_class(&mut m, cid, "ConfirmDlg", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_dlg_ctor);
        let this_v = m.func(f_dlg_ctor).unwrap().params[2];
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }
    let f_dlg_set_ctrl = add_fn_in_class(&mut m, cid, "setController", FunctionKind::Function);
    {
        let b = entry_of(&m, f_dlg_set_ctrl);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_dlg_render = add_fn_in_class(&mut m, cid, "initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_dlg_render);
        let this_v = m.func(f_dlg_render).unwrap().params[2];
        let f_ok = add_fn_in_class(&mut m, cid, "dlg_txt_obs", FunctionKind::Arrow);
        {
            let _e = add_param(&mut m, f_ok);
            let _i = add_param(&mut m, f_ok);
            let bb = entry_of(&m, f_ok);
            let txt = try_global(&mut m, bb, "Text");
            let ok = load_str(&mut m, bb, "Confirm?");
            let _ = call_method(&mut m, bb, txt, "create", vec![ok]);
            let _ = call_method(&mut m, bb, txt, "pop", vec![]);
            emit_void(&mut m, bb, Op::Return { value: None });
        }
        let cl_ok = make_closure(&mut m, b, f_ok, 2);
        let txt = try_global(&mut m, b, "Text");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl_ok, txt],
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // 4. `HostPage` (`extends ViewPU`) with `@State @Watch`, `@BuilderParam`,
    //    `CustomDialogController`, `SNode::Block` `itemCreation2` + `observedDeepRender()`,
    //    and `observeRecycleComponentCreation`.
    let f_noop = add_fn_in_class(&mut m, cid, "host_noop", FunctionKind::Arrow);
    {
        let b = entry_of(&m, f_noop);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_bp_proxy_cb = add_fn_in_class(&mut m, cid, "bp_fallback", FunctionKind::Arrow);
    {
        let b = entry_of(&m, f_bp_proxy_cb);
        let this_v = m.func(f_bp_proxy_cb).unwrap().params[2];
        let s = m.sym.intern("defaultSlot");
        let v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(v) });
    }
    let f_dlg_builder_cb = add_fn_in_class(&mut m, cid, "dlg_builder_cb", FunctionKind::Arrow);
    {
        let b = entry_of(&m, f_dlg_builder_cb);
        let this_v = m.func(f_dlg_builder_cb).unwrap().params[2];
        let dlg_cls = try_global(&mut m, b, "ConfirmDlg");
        let tip = load_str(&mut m, b, "sure");
        let props = make_obj(&mut m, b, &[("tip", tip)]);
        let u = load_undef(&mut m, b);
        let minus_one = load_num(&mut m, b, -1.0);
        let noop_cl = make_closure(&mut m, b, f_noop, 0);
        let js_dlg = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dlg_cls,
                this: None,
                args: vec![this_v, props, u, minus_one, noop_cl],
                kind: CallKind::New,
            },
        );
        let ctrl_sym = m.sym.intern("dialogController");
        let ctrl_v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: ctrl_sym,
            },
        );
        let _ = call_method(&mut m, b, js_dlg, "setController", vec![ctrl_v]);
        let vpu = try_global(&mut m, b, "ViewPU");
        let _ = call_method(&mut m, b, vpu, "create", vec![js_dlg]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_host_ctor = add_fn_in_class(&mut m, cid, "HostPage", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_host_ctor);
        let this_v = m.func(f_host_ctor).unwrap().params[2];

        // `@State @Watch("onMsgChanged") msg = "hi"`
        let obs_cls = try_global(&mut m, b, "ObservedPropertySimplePU");
        let hi = load_str(&mut m, b, "hi");
        let msg_s = load_str(&mut m, b, "msg");
        let obs_msg = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: obs_cls,
                this: None,
                args: vec![hi, this_v, msg_s],
                kind: CallKind::New,
            },
        );
        let k_msg = m.sym.intern("__msg");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: k_msg,
                value: obs_msg,
            },
        );
        let msg_s2 = load_str(&mut m, b, "msg");
        let watch_s = load_str(&mut m, b, "onMsgChanged");
        let _ = call_method(&mut m, b, this_v, "declareWatch", vec![msg_s2, watch_s]);

        // `@BuilderParam headerSlot = this.defaultSlot`
        let slot_s = load_str(&mut m, b, "headerSlot");
        let bp_cl = make_closure(&mut m, b, f_bp_proxy_cb, 0);
        let bp_val = call_method(
            &mut m,
            b,
            this_v,
            "makeBuilderParameterProxy",
            vec![slot_s, bp_cl],
        );
        let k_slot = m.sym.intern("headerSlot");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: k_slot,
                value: bp_val,
            },
        );

        // `dialogController = new CustomDialogController({ builder: () => { ... ViewPU.create(jsDialog); }, autoCancel: true }, this)`
        let cdc_cls = try_global(&mut m, b, "CustomDialogController");
        let dlg_cl = make_closure(&mut m, b, f_dlg_builder_cb, 0);
        let t_bool = load_bool(&mut m, b, true);
        let cdc_opts = make_obj(&mut m, b, &[("builder", dlg_cl), ("autoCancel", t_bool)]);
        let cdc_inst = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: cdc_cls,
                this: None,
                args: vec![cdc_opts, this_v],
                kind: CallKind::New,
            },
        );
        let k_ctrl = m.sym.intern("dialogController");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: k_ctrl,
                value: cdc_inst,
            },
        );

        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // `ListItem.create(deepRenderFn, true)` lazy deep-render callback
    let f_li_inner_txt = add_fn_in_class(&mut m, cid, "li_inner_txt", FunctionKind::Arrow);
    {
        let _e = add_param(&mut m, f_li_inner_txt);
        let _i = add_param(&mut m, f_li_inner_txt);
        let b = entry_of(&m, f_li_inner_txt);
        let this_v = m.func(f_li_inner_txt).unwrap().params[2];
        let txt = try_global(&mut m, b, "Text");
        let k_msg = m.sym.intern("__msg");
        let raw_msg = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: k_msg,
            },
        );
        let msg_v = call_method(&mut m, b, raw_msg, "get", vec![]);
        let _ = call_method(&mut m, b, txt, "create", vec![msg_v]);
        let _ = call_method(&mut m, b, txt, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_li_lazy_cb = add_fn_in_class(&mut m, cid, "li_lazy_deep", FunctionKind::Arrow);
    {
        let _e = add_param(&mut m, f_li_lazy_cb);
        let _i = add_param(&mut m, f_li_lazy_cb);
        let b = entry_of(&m, f_li_lazy_cb);
        let this_v = m.func(f_li_lazy_cb).unwrap().params[2];
        let cl = make_closure(&mut m, b, f_li_inner_txt, 2);
        let txt = try_global(&mut m, b, "Text");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl, txt],
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_item_creation2 = add_fn_in_class(&mut m, cid, "itemCreation2", FunctionKind::Arrow);
    {
        let _e = add_param(&mut m, f_item_creation2);
        let _i = add_param(&mut m, f_item_creation2);
        let b = entry_of(&m, f_item_creation2);
        let li = try_global(&mut m, b, "ListItem");
        let lazy_cl = make_closure(&mut m, b, f_li_lazy_cb, 2);
        let is_lazy = load_bool(&mut m, b, true);
        let _ = call_method(&mut m, b, li, "create", vec![lazy_cl, is_lazy]);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_observed_deep = add_fn_in_class(&mut m, cid, "observedDeepRender", FunctionKind::Arrow);
    {
        let b = entry_of(&m, f_observed_deep);
        let this_v = m.func(f_observed_deep).unwrap().params[2];
        let item_cr = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let li = try_global(&mut m, b, "ListItem");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![item_cr, li],
        );
        let _ = call_method(&mut m, b, li, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // `observeRecycleComponentCreation("ReusableRow", (elmtId, isInitialRender, recycleNode) => {
    //    ViewPU.createRecycle(recycleNode ? recycleNode : new ReusableRow(this, { tag: this.msg }), ...);
    // })`
    let f_recycle_cb = add_fn_in_class(&mut m, cid, "recycle_obs", FunctionKind::Arrow);
    {
        let elmt_p = add_param(&mut m, f_recycle_cb);
        let _init_p = add_param(&mut m, f_recycle_cb);
        let recycle_p = add_param(&mut m, f_recycle_cb);
        set_param_names(
            &mut m,
            f_recycle_cb,
            &["elmtId", "isInitialRender", "recycleNode"],
        );
        let b0 = entry_of(&m, f_recycle_cb);
        let this_v = m.func(f_recycle_cb).unwrap().params[2];
        let b_then = add_block(&mut m, f_recycle_cb);
        let b_else = add_block(&mut m, f_recycle_cb);
        let b_join = add_block(&mut m, f_recycle_cb);
        emit_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: recycle_p,
                true_dest: b_then,
                false_dest: b_else,
            },
        );
        link(&mut m, b0, b_then);
        link(&mut m, b0, b_else);
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        link(&mut m, b_then, b_join);

        let row_cls = try_global(&mut m, b_else, "ReusableRow");
        let k_msg = m.sym.intern("__msg");
        let raw_msg = emit_val(
            &mut m,
            b_else,
            Op::LoadProp {
                object: this_v,
                name: k_msg,
            },
        );
        let msg_v = call_method(&mut m, b_else, raw_msg, "get", vec![]);
        let props = make_obj(&mut m, b_else, &[("tag", msg_v)]);
        let u = load_undef(&mut m, b_else);
        let noop_cl = make_closure(&mut m, b_else, f_noop, 0);
        let new_row = emit_val(
            &mut m,
            b_else,
            Op::Call {
                callee: row_cls,
                this: None,
                args: vec![this_v, props, u, elmt_p, noop_cl],
                kind: CallKind::New,
            },
        );
        emit_void(&mut m, b_else, Op::Branch { dest: b_join });
        link(&mut m, b_else, b_join);

        let node_phi = emit_val(
            &mut m,
            b_join,
            Op::Phi {
                entries: vec![
                    erek_ir::PhiInput::new(
                        Edge {
                            from: b_then,
                            kind: EdgeKind::Normal,
                        },
                        recycle_p,
                    ),
                    erek_ir::PhiInput::new(
                        Edge {
                            from: b_else,
                            kind: EdgeKind::Normal,
                        },
                        new_row,
                    ),
                ],
            },
        );
        let vpu = try_global(&mut m, b_join, "ViewPU");
        let t_flag = load_bool(&mut m, b_join, true);
        let rname = load_str(&mut m, b_join, "ReusableRow");
        let noop_cl2 = make_closure(&mut m, b_join, f_noop, 0);
        let _ = call_method(
            &mut m,
            b_join,
            vpu,
            "createRecycle",
            vec![node_phi, t_flag, rname, noop_cl2],
        );
        emit_void(&mut m, b_join, Op::Return { value: None });
    }

    let f_list_obs = add_fn_in_class(&mut m, cid, "host_list_obs", FunctionKind::Arrow);
    {
        let _e = add_param(&mut m, f_list_obs);
        let _i = add_param(&mut m, f_list_obs);
        let b = entry_of(&m, f_list_obs);
        let list = try_global(&mut m, b, "List");
        let _ = call_method(&mut m, b, list, "create", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_host_render = add_fn_in_class(&mut m, cid, "initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_host_render);
        let this_v = m.func(f_host_render).unwrap().params[2];

        // Statement BEFORE `NewLexEnvWithName` so Stage B wraps the balanced
        // `ScopePush .. ScopePop` span into an actual `SNode::Block`!
        let cl_list = make_closure(&mut m, b, f_list_obs, 2);
        let list = try_global(&mut m, b, "List");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl_list, list],
        );

        let vsp = try_global(&mut m, b, "ViewStackProcessor");
        let _ = call_method(&mut m, b, vsp, "implicitPopBeforeContinue", vec![]);

        // `{ let itemCreation2 = ...; let observedDeepRender = ...; observedDeepRender(); }`
        let sn0 = m.sym.intern("itemCreation2");
        let sn1 = m.sym.intern("observedDeepRender");
        let scope_names = const_array(&mut m, vec![Const::String(sn0), Const::String(sn1)]);
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 2,
                scope_names,
            },
        );
        let cl_ic2 = make_closure(&mut m, b, f_item_creation2, 2);
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: cl_ic2,
                kind: LexEnvKind::Plain,
            },
        );
        let cl_odr = make_closure(&mut m, b, f_observed_deep, 0);
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: cl_odr,
                kind: LexEnvKind::Plain,
            },
        );
        let odr_fn = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: odr_fn,
                this: None,
                args: Vec::new(),
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b, Op::PopLexEnv);

        // `this.observeRecycleComponentCreation("ReusableRow", recycle_cb)`
        let rname = load_str(&mut m, b, "ReusableRow");
        let cl_recycle = make_closure(&mut m, b, f_recycle_cb, 3);
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeRecycleComponentCreation",
            vec![rname, cl_recycle],
        );

        let _ = call_method(&mut m, b, list, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let base_dlg = try_global(&mut m, b, "BaseCustomDialog");
        let s_set_ctrl = m.sym.intern("setController");
        let s_render = m.sym.intern("initialRender");
        let dlg_members = const_array(
            &mut m,
            vec![
                Const::String(s_set_ctrl),
                Const::method_ref(f_dlg_set_ctrl),
                Const::String(s_render),
                Const::method_ref(f_dlg_render),
            ],
        );
        let dlg_cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_dlg_ctor,
                heritage: Some(base_dlg),
                members: dlg_members,
                member_attrs: Vec::new(),
                count: 2,
            })),
        );
        let dlg_sym = m.sym.intern("ConfirmDlg");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: dlg_sym,
                value: dlg_cls,
                is_const: false,
            },
        );

        let vpu = try_global(&mut m, b, "ViewPU");
        let host_members = const_array(
            &mut m,
            vec![Const::String(s_render), Const::method_ref(f_host_render)],
        );
        let host_cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_host_ctor,
                heritage: Some(vpu),
                members: host_members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let host_sym = m.sym.intern("HostPage");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: host_sym,
                value: host_cls,
                is_const: false,
            },
        );

        let load_doc = try_global(&mut m, b, "loadDocument");
        let u = load_undef(&mut m, b);
        let empty = make_obj(&mut m, b, &[]);
        let host_inst = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: host_cls,
                this: None,
                args: vec![u, empty],
                kind: CallKind::New,
            },
        );
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: load_doc,
                this: None,
                args: vec![host_inst],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;

    assert!(
        out.contains(
            "@Extend(Text)\nfunction fancy(size) {\n  .fontSize(size)\n  .fontColor(\"#333\")\n}"
        ),
        "must recover top-level `@Extend(Text) function fancy(size)`:\n{out}"
    );
    assert!(
        out.contains("@Builder\nfunction GlobalHeader(title) {\n  Text(titleSlot)\n}")
            || out.contains("@Builder\nfunction GlobalHeader(title) {\n  Text(title)\n}"),
        "must recover standalone `@Builder function GlobalHeader(title)` without synthetic `parent` param:\n{out}"
    );
    assert!(
        !out.contains("function GlobalHeader(title, parent)"),
        "trailing synthetic `parent` parameter must be stripped on standalone `@Builder`:\n{out}"
    );
    assert!(
        out.contains("@CustomDialog\n@Component\nstruct ConfirmDlg {"),
        "BaseCustomDialog subclass must emit `@CustomDialog @Component struct ConfirmDlg`:\n{out}"
    );
    assert!(
        out.contains("@Entry\n@Component\nstruct HostPage {"),
        "HostPage must emit `@Entry @Component struct HostPage`:\n{out}"
    );
    assert!(
        out.contains("  @State @Watch(\"onMsgChanged\") msg: any = \"hi\";"),
        "must attach `@Watch` to V1 `@State` field:\n{out}"
    );
    assert!(
        out.contains("  @BuilderParam headerSlot: any = this.defaultSlot;"),
        "must unwrap `makeBuilderParameterProxy` into `@BuilderParam`:\n{out}"
    );
    assert!(
        out.contains("  dialogController = new CustomDialogController({ builder: ConfirmDlg({ tip: \"sure\" }), autoCancel: true });"),
        "must rewrite `CustomDialogController` builder closure and strip trailing `this` arg:\n{out}"
    );
    assert!(
        out.contains("    List() {\n      ListItem() {\n        Text(this.msg)\n      }\n      ReusableRow({ tag: this.msg })\n    }"),
        "must unwrap `SNode::Block` `observedDeepRender()` + lazy `ListItem` + `observeRecycleComponentCreation`:\n{out}"
    );
    assert!(
        !out.contains("observedDeepRender")
            && !out.contains("itemCreation2")
            && !out.contains("observeRecycleComponentCreation")
            && !out.contains("ViewStackProcessor")
            && !out.contains("loadDocument"),
        "imperative deepRender/recycle/ViewStackProcessor/loadDocument plumbing must not leak:\n{out}"
    );
}

// ── Test 5: `256 KiB` thread-stack deep UI container + `Repeat` nesting test ─

#[test]
fn arkui_deep_520_nested_containers_and_repeat_decompile_on_256k_stack() {
    const DEPTH: usize = 520;

    let handle = std::thread::Builder::new()
        .name("arkui-e2e-256k".to_string())
        .stack_size(256 * 1024)
        .spawn(|| {
            let mut m = Module::new();
            let cid = add_record_class(&mut m, "L@bundle:com.demo/entry/ets/pages/DeepStackPage;");

            let f_ctor = add_fn_in_class(&mut m, cid, "DeepStackPage", FunctionKind::Constructor);
            {
                let b = entry_of(&m, f_ctor);
                let this_v = m.func(f_ctor).unwrap().params[2];
                let arr = make_arr(&mut m, b, &[]);
                let s_items = m.sym.intern("__ob_items");
                emit_void(
                    &mut m,
                    b,
                    Op::StoreProp {
                        object: this_v,
                        name: s_items,
                        value: arr,
                    },
                );
                emit_void(
                    &mut m,
                    b,
                    Op::Return {
                        value: Some(this_v),
                    },
                );
            }

            // Shared `Column.create()` observe body + leaf `Text.create("deep-leaf")` + `Repeat`
            let f_col_obs = add_fn_in_class(&mut m, cid, "deep_col_obs", FunctionKind::Arrow);
            {
                let _e = add_param(&mut m, f_col_obs);
                let _i = add_param(&mut m, f_col_obs);
                let b = entry_of(&m, f_col_obs);
                let col = try_global(&mut m, b, "Column");
                let _ = call_method(&mut m, b, col, "create", vec![]);
                emit_void(&mut m, b, Op::Return { value: None });
            }
            let f_leaf_txt = add_fn_in_class(&mut m, cid, "deep_leaf_txt", FunctionKind::Arrow);
            {
                let _e = add_param(&mut m, f_leaf_txt);
                let _i = add_param(&mut m, f_leaf_txt);
                let b = entry_of(&m, f_leaf_txt);
                let txt = try_global(&mut m, b, "Text");
                let leaf_s = load_str(&mut m, b, "deep-leaf");
                let _ = call_method(&mut m, b, txt, "create", vec![leaf_s]);
                let _ = call_method(&mut m, b, txt, "pop", vec![]);
                emit_void(&mut m, b, Op::Return { value: None });
            }
            let f_rep_each = add_fn_in_class(&mut m, cid, "deep_rep_each", FunctionKind::Arrow);
            {
                let _ri = add_param(&mut m, f_rep_each);
                set_param_names(&mut m, f_rep_each, &["ri"]);
                let b = entry_of(&m, f_rep_each);
                let this_v = m.func(f_rep_each).unwrap().params[2];
                let cl_txt = make_closure(&mut m, b, f_leaf_txt, 2);
                let txt = try_global(&mut m, b, "Text");
                let _ = call_method(
                    &mut m,
                    b,
                    this_v,
                    "observeComponentCreation2",
                    vec![cl_txt, txt],
                );
                emit_void(&mut m, b, Op::Return { value: None });
            }
            let f_rep_obs = add_fn_in_class(&mut m, cid, "deep_rep_obs", FunctionKind::Arrow);
            {
                let _e = add_param(&mut m, f_rep_obs);
                let init_p = add_param(&mut m, f_rep_obs);
                let b = entry_of(&m, f_rep_obs);
                let this_v = m.func(f_rep_obs).unwrap().params[2];
                let rep_fn = try_global(&mut m, b, "Repeat");
                let s_items = m.sym.intern("__ob_items");
                let items_v = emit_val(
                    &mut m,
                    b,
                    Op::LoadProp {
                        object: this_v,
                        name: s_items,
                    },
                );
                let c0 = emit_val(
                    &mut m,
                    b,
                    Op::Call {
                        callee: rep_fn,
                        this: None,
                        args: vec![items_v, this_v],
                        kind: CallKind::Direct,
                    },
                );
                let cl_each = make_closure(&mut m, b, f_rep_each, 1);
                let c1 = call_method(&mut m, b, c0, "each", vec![cl_each]);
                let _ = call_method(&mut m, b, c1, "render", vec![init_p]);
                emit_void(&mut m, b, Op::Return { value: None });
            }

            let f_render = add_fn_in_class(&mut m, cid, "initialRender", FunctionKind::Function);
            {
                let b = entry_of(&m, f_render);
                let this_v = m.func(f_render).unwrap().params[2];
                let col = try_global(&mut m, b, "Column");
                for _ in 0..DEPTH {
                    let cl_col = make_closure(&mut m, b, f_col_obs, 2);
                    let _ = call_method(
                        &mut m,
                        b,
                        this_v,
                        "observeComponentCreation2",
                        vec![cl_col, col],
                    );
                }
                let cl_rep = make_closure(&mut m, b, f_rep_obs, 2);
                let rep_g = try_global(&mut m, b, "Repeat");
                let _ = call_method(
                    &mut m,
                    b,
                    this_v,
                    "observeComponentCreation2",
                    vec![cl_rep, rep_g],
                );
                for _ in 0..DEPTH {
                    let _ = call_method(&mut m, b, col, "pop", vec![]);
                }
                emit_void(&mut m, b, Op::Return { value: None });
            }

            let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
            {
                let b = entry_of(&m, f_main);
                let view_v2 = try_global(&mut m, b, "ViewV2");
                let s_render = m.sym.intern("initialRender");
                let members = const_array(
                    &mut m,
                    vec![Const::String(s_render), Const::method_ref(f_render)],
                );
                let cls_v = emit_val(
                    &mut m,
                    b,
                    Op::DefineClass(Box::new(DefineClassData {
                        ctor: f_ctor,
                        heritage: Some(view_v2),
                        members,
                        member_attrs: Vec::new(),
                        count: 1,
                    })),
                );
                let proto_sym = m.sym.intern("prototype");
                let proto = emit_val(
                    &mut m,
                    b,
                    Op::LoadProp {
                        object: cls_v,
                        name: proto_sym,
                    },
                );
                let dec_local = try_global(&mut m, b, "Local");
                let u = load_undef(&mut m, b);
                emit_tslib_decorate(&mut m, b, &[dec_local], proto, "__ob_items", u);
                let deep_sym = m.sym.intern("DeepStackPage");
                emit_void(
                    &mut m,
                    b,
                    Op::StoreGlobalRecord {
                        name: deep_sym,
                        value: cls_v,
                        is_const: false,
                    },
                );
                emit_void(&mut m, b, Op::Return { value: None });
            }

            let opts = arkui_emit_options();
            let out = decompile_module(&m, &opts).text;
            assert!(out.contains("@ComponentV2\nstruct DeepStackPage {"));
            assert_eq!(out.matches("Column() {").count(), DEPTH);
            assert!(out.contains("Repeat(this.items)"));
            assert!(out.contains("Text(\"deep-leaf\")"));
            assert!(!out.contains("observeComponentCreation2"));

            let split = ohos_decompile_module_split(&m, &opts);
            assert_eq!(split.files.len(), 1);
            assert_eq!(
                split.files[0].rel_path,
                "com.demo/entry/ets/pages/DeepStackPage.ets"
            );
            assert_eq!(split.files[0].text.matches("Column() {").count(), DEPTH);
        })
        .expect("spawn 256 KiB deep ArkUI decompile thread");

    handle
        .join()
        .expect("256 KiB deep ArkUI decompile thread overflowed or panicked");
}

// ── Wave 4C Regressions: P0-7, P1-4, P1-5, P1-6, P1-7, P2-6 ────────────────

#[test]
fn arkui_try_unwrapping_preserves_swallowing_recovery_nested_try_notes_and_ui_catch_finally() {
    // 1. Module-init `try { ... } catch (e) { console.error(e); }` (no rethrow)
    //    AND `try { ... } catch (e) { const r = fallbackRecover(e); throw e; }`
    //    must NOT be unwrapped, while nested non-unwrapped `try` inside an outer
    //    pure-rethrow `try` preserves its `/* try region ... */` note and catch!
    let build_main_try_case = |mode: &str| -> String {
        let mut m = Module::new();
        let cid = add_record_class(&mut m, "L@bundle:com.demo/entry/ets/pages/TryPage;");

        let f_ctor = add_fn_in_class(&mut m, cid, "TryPage", FunctionKind::Constructor);
        {
            let b = entry_of(&m, f_ctor);
            let this_v = m.func(f_ctor).unwrap().params[2];
            let msg = load_str(&mut m, b, "ok");
            let s_msg = m.sym.intern("__ob_msg");
            emit_void(
                &mut m,
                b,
                Op::StoreProp {
                    object: this_v,
                    name: s_msg,
                    value: msg,
                },
            );
            emit_void(
                &mut m,
                b,
                Op::Return {
                    value: Some(this_v),
                },
            );
        }

        let f_ui_txt = add_fn_in_class(&mut m, cid, "try_txt_obs", FunctionKind::Arrow);
        {
            let _elmt = add_param(&mut m, f_ui_txt);
            let _init = add_param(&mut m, f_ui_txt);
            let b = entry_of(&m, f_ui_txt);
            let this_v = m.func(f_ui_txt).unwrap().params[2];
            let txt = try_global(&mut m, b, "Text");
            let s_msg = m.sym.intern("__ob_msg");
            let msg_v = emit_val(
                &mut m,
                b,
                Op::LoadProp {
                    object: this_v,
                    name: s_msg,
                },
            );
            let _ = call_method(&mut m, b, txt, "create", vec![msg_v]);
            let _ = call_method(&mut m, b, txt, "pop", vec![]);
            emit_void(&mut m, b, Op::Return { value: None });
        }

        // `build()` wraps UI creation inside `es2abc`'s duplicated-finally idiom:
        // `try { Text(this.msg); return; } catch (e) { this.__ob_msg = e; return; } finally { cleanupUi(); }`
        // so `erek-decompile`'s `finally` fold produces `SNode::Try` with BOTH a non-rethrow
        // `catch` AND `finally: Some(...)` inside `reconstruct_ui_body`!
        let f_render = add_fn_in_class(&mut m, cid, "initialRender", FunctionKind::Function);
        {
            let b_ui_try = entry_of(&m, f_render);
            let h0 = add_block(&mut m, f_render);
            let h1 = add_block(&mut m, f_render);
            let run = add_block(&mut m, f_render);
            let def = add_block(&mut m, f_render);
            let join = add_block(&mut m, f_render);
            let retb = add_block(&mut m, f_render);
            let thrb = add_block(&mut m, f_render);

            let this_v = m.func(f_render).unwrap().params[2];

            // `b_ui_try` (protected by R0): `Text(this.msg)`, inlined finally `cleanupUi()`, `return;`
            let cl1 = make_closure(&mut m, b_ui_try, f_ui_txt, 2);
            let txt1 = try_global(&mut m, b_ui_try, "Text");
            let _ = call_method(
                &mut m,
                b_ui_try,
                this_v,
                "observeComponentCreation2",
                vec![cl1, txt1],
            );
            let cleanup_try = try_global(&mut m, b_ui_try, "cleanupUi");
            let _ = emit_val(
                &mut m,
                b_ui_try,
                Op::Call {
                    callee: cleanup_try,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            let undef_b0 = load_undef(&mut m, b_ui_try);
            emit_void(&mut m, b_ui_try, Op::Return { value: None });

            // `h0` (R0's catch, R1-protected): `this.__ob_msg = e; cleanupUi(); return;`
            let exc0 = add_exception_param(&mut m, h0);
            let s_msg = m.sym.intern("__ob_msg");
            emit_void(
                &mut m,
                h0,
                Op::StoreProp {
                    object: this_v,
                    name: s_msg,
                    value: exc0,
                },
            );
            let cleanup_catch = try_global(&mut m, h0, "cleanupUi");
            let _ = emit_val(
                &mut m,
                h0,
                Op::Call {
                    callee: cleanup_catch,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            let hole_cid = m.consts.push(Const::Hole);
            let hole_h0 = emit_val(&mut m, h0, Op::LoadConst(hole_cid));
            emit_void(&mut m, h0, Op::Return { value: None });

            // `h1` (R1's handler): `es2abc` finally dispatch + rethrow-unless-hole
            let exc1 = add_exception_param(&mut m, h1);
            let v_tag = emit_val(
                &mut m,
                h1,
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput::new(
                            Edge {
                                from: b_ui_try,
                                kind: EdgeKind::Exceptional,
                            },
                            undef_b0,
                        ),
                        erek_ir::PhiInput::new(
                            Edge {
                                from: h0,
                                kind: EdgeKind::Exceptional,
                            },
                            hole_h0,
                        ),
                    ],
                },
            );
            let undef_h1 = load_undef(&mut m, h1);
            let eq = emit_val(
                &mut m,
                h1,
                Op::Compare {
                    op: CmpOp::StrictEq,
                    lhs: v_tag,
                    rhs: undef_h1,
                },
            );
            let eqt = emit_val(
                &mut m,
                h1,
                Op::UnaryOp {
                    op: UnOp::IsTrue,
                    operand: eq,
                },
            );
            emit_void(
                &mut m,
                h1,
                Op::CondBranch {
                    cond: eqt,
                    true_dest: run,
                    false_dest: def,
                },
            );
            link(&mut m, h1, run);
            link(&mut m, h1, def);

            let cleanup_disp = try_global(&mut m, run, "cleanupUi");
            let _ = emit_val(
                &mut m,
                run,
                Op::Call {
                    callee: cleanup_disp,
                    this: None,
                    args: vec![],
                    kind: CallKind::Direct,
                },
            );
            emit_void(&mut m, run, Op::Branch { dest: join });
            emit_void(&mut m, def, Op::Branch { dest: join });
            link(&mut m, run, join);
            link(&mut m, def, join);

            let _ = emit_val(
                &mut m,
                join,
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput::new(
                            Edge {
                                from: run,
                                kind: EdgeKind::Normal,
                            },
                            exc1,
                        ),
                        erek_ir::PhiInput::new(
                            Edge {
                                from: def,
                                kind: EdgeKind::Normal,
                            },
                            exc1,
                        ),
                    ],
                },
            );
            let hole_j_cid = m.consts.push(Const::Hole);
            let hole_j = emit_val(&mut m, join, Op::LoadConst(hole_j_cid));
            let neq = emit_val(
                &mut m,
                join,
                Op::Compare {
                    op: CmpOp::NotEq,
                    lhs: exc1,
                    rhs: hole_j,
                },
            );
            let neqt = emit_val(
                &mut m,
                join,
                Op::UnaryOp {
                    op: UnOp::IsTrue,
                    operand: neq,
                },
            );
            emit_void(
                &mut m,
                join,
                Op::CondBranch {
                    cond: neqt,
                    true_dest: thrb,
                    false_dest: retb,
                },
            );
            link(&mut m, join, thrb);
            link(&mut m, join, retb);
            emit_void(&mut m, thrb, Op::Throw { value: exc1 });
            emit_void(&mut m, retb, Op::Return { value: None });

            add_try(&mut m, f_render, vec![b_ui_try], h0, exc0);
            add_try(&mut m, f_render, vec![b_ui_try, h0], h1, exc1);
        }

        let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
        {
            let b_entry = entry_of(&m, f_main);
            let b_outer_try = add_block(&mut m, f_main);
            let b_inner_try = add_block(&mut m, f_main);
            let b_inner_catch = add_block(&mut m, f_main);
            let b_after_inner = add_block(&mut m, f_main);
            let b_outer_catch = add_block(&mut m, f_main);
            let b_exit = add_block(&mut m, f_main);

            emit_void(&mut m, b_entry, Op::Branch { dest: b_outer_try });
            link(&mut m, b_entry, b_outer_try);

            if mode == "nested_inside_pure_rethrow" {
                emit_void(&mut m, b_outer_try, Op::Branch { dest: b_inner_try });
                link(&mut m, b_outer_try, b_inner_try);

                let risky = try_global(&mut m, b_inner_try, "riskyInit");
                let _ = emit_val(
                    &mut m,
                    b_inner_try,
                    Op::Call {
                        callee: risky,
                        this: None,
                        args: vec![],
                        kind: CallKind::Direct,
                    },
                );
                emit_void(
                    &mut m,
                    b_inner_try,
                    Op::Branch {
                        dest: b_after_inner,
                    },
                );
                link(&mut m, b_inner_try, b_after_inner);

                let inner_exc = add_exception_param(&mut m, b_inner_catch);
                let rec_fn = try_global(&mut m, b_inner_catch, "recoverInner");
                let _ = emit_val(
                    &mut m,
                    b_inner_catch,
                    Op::Call {
                        callee: rec_fn,
                        this: None,
                        args: vec![inner_exc],
                        kind: CallKind::Direct,
                    },
                );
                emit_void(
                    &mut m,
                    b_inner_catch,
                    Op::Branch {
                        dest: b_after_inner,
                    },
                );
                link(&mut m, b_inner_catch, b_after_inner);

                add_try(&mut m, f_main, vec![b_inner_try], b_inner_catch, inner_exc);
            } else {
                emit_void(
                    &mut m,
                    b_outer_try,
                    Op::Branch {
                        dest: b_after_inner,
                    },
                );
                link(&mut m, b_outer_try, b_after_inner);
            }

            let view_v2 = try_global(&mut m, b_after_inner, "ViewV2");
            let s_render = m.sym.intern("initialRender");
            let members = const_array(
                &mut m,
                vec![Const::String(s_render), Const::method_ref(f_render)],
            );
            let cls_v = emit_val(
                &mut m,
                b_after_inner,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: f_ctor,
                    heritage: Some(view_v2),
                    members,
                    member_attrs: Vec::new(),
                    count: 1,
                })),
            );
            let proto_sym = m.sym.intern("prototype");
            let proto = emit_val(
                &mut m,
                b_after_inner,
                Op::LoadProp {
                    object: cls_v,
                    name: proto_sym,
                },
            );
            let dec_local = try_global(&mut m, b_after_inner, "Local");
            let u = load_undef(&mut m, b_after_inner);
            emit_tslib_decorate(&mut m, b_after_inner, &[dec_local], proto, "__ob_msg", u);
            let page_sym = m.sym.intern("TryPage");
            emit_void(
                &mut m,
                b_after_inner,
                Op::StoreGlobalRecord {
                    name: page_sym,
                    value: cls_v,
                    is_const: false,
                },
            );
            emit_void(&mut m, b_after_inner, Op::Branch { dest: b_exit });
            link(&mut m, b_after_inner, b_exit);

            let outer_exc = add_exception_param(&mut m, b_outer_catch);
            match mode {
                "swallow_console" => {
                    let console_g = try_global(&mut m, b_outer_catch, "console");
                    let _ = call_method(&mut m, b_outer_catch, console_g, "error", vec![outer_exc]);
                    emit_void(&mut m, b_outer_catch, Op::Branch { dest: b_exit });
                    link(&mut m, b_outer_catch, b_exit);
                }
                "decl_call_then_rethrow" => {
                    let fb_fn = try_global(&mut m, b_outer_catch, "fallbackRecover");
                    let rec_val = emit_val(
                        &mut m,
                        b_outer_catch,
                        Op::Call {
                            callee: fb_fn,
                            this: None,
                            args: vec![outer_exc],
                            kind: CallKind::Direct,
                        },
                    );
                    let s_recovered = m.sym.intern("recovered");
                    let sn = const_array(&mut m, vec![Const::String(s_recovered)]);
                    let _ = emit_val(
                        &mut m,
                        b_outer_catch,
                        Op::NewLexEnvWithName {
                            parent: EnvBase::Current,
                            num_vars: 1,
                            scope_names: sn,
                        },
                    );
                    emit_void(
                        &mut m,
                        b_outer_catch,
                        Op::PutLexVar {
                            env: EnvBase::Current,
                            level: 0,
                            slot: 0,
                            value: rec_val,
                            kind: LexEnvKind::Plain,
                        },
                    );
                    emit_void(&mut m, b_outer_catch, Op::Throw { value: outer_exc });
                }
                _ => {
                    emit_void(&mut m, b_outer_catch, Op::Throw { value: outer_exc });
                }
            }

            let mut protected = vec![b_outer_try, b_after_inner];
            if mode == "nested_inside_pure_rethrow" {
                protected.push(b_inner_try);
                protected.push(b_inner_catch);
            }
            add_try(&mut m, f_main, protected, b_outer_catch, outer_exc);
            emit_void(&mut m, b_exit, Op::Return { value: None });
        }

        decompile_module(&m, &arkui_emit_options()).text
    };

    let out_swallow = build_main_try_case("swallow_console");
    assert!(
        out_swallow.contains("console.error(") && out_swallow.contains("} catch ("),
        "exception-swallowing `catch (e) {{ console.error(e); }}` must NOT be unwrapped:\n{out_swallow}"
    );
    // Also check UI `build()` preserved its `try` + `catch` (with `this.msg = ...`) + `finally { cleanupUi(); }`!
    assert!(
        out_swallow.contains("Text(this.msg)")
            && out_swallow.contains("this.msg = ")
            && !out_swallow.contains("this.__ob_msg")
            && out_swallow.contains("} finally {")
            && out_swallow.contains("cleanupUi();"),
        "`SNode::Try` inside `build()` must preserve UI body, non-rethrow catch (with `__ob_` rewrite), and finally:\n{out_swallow}"
    );

    let out_decl_call = build_main_try_case("decl_call_then_rethrow");
    assert!(
        out_decl_call.contains("fallbackRecover("),
        "catch with side-effect initializer `fallbackRecover(e)` before `throw e` must NOT be unwrapped:\n{out_decl_call}"
    );

    let out_nested = build_main_try_case("nested_inside_pure_rethrow");
    assert!(
        out_nested.contains("riskyInit();") && out_nested.contains("recoverInner("),
        "outer pure-rethrow try must unwrap while preserving inner try/catch:\n{out_nested}"
    );
    assert!(
        out_nested.contains("/* try region "),
        "inner non-unwrapped try inside unwrapped outer try must preserve its `/* try region ... */` note:\n{out_nested}"
    );
}

#[test]
fn arkui_decorate_null_fourth_arg_field_decorators_and_inline_stacked_monitor_order() {
    let mut m = Module::new();
    let cid = add_record_class(&mut m, "L@bundle:com.demo/entry/ets/model/NullDecModel;");

    let f_ctor = add_fn_in_class(&mut m, cid, "NullDecModel", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_ctor);
        let this_v = m.func(f_ctor).unwrap().params[2];
        let v_init = load_num(&mut m, b, 7.0);
        let s_val = m.sym.intern("val");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_val,
                value: v_init,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    let f_on_changed = add_fn_in_class(&mut m, cid, "onChanged", FunctionKind::Function);
    {
        let _m_p = add_param(&mut m, f_on_changed);
        set_param_names(&mut m, f_on_changed, &["m"]);
        let b = entry_of(&m, f_on_changed);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let s_on_changed = m.sym.intern("onChanged");
        let members = const_array(
            &mut m,
            vec![Const::String(s_on_changed), Const::method_ref(f_on_changed)],
        );
        // Note: NO `@ObservedV2` class decorator and NO `__ob_` prefix on `val` —
        // class classification as `@ObservedV2` relies strictly on `__decorate([Trace], proto, "val", null)`!
        let cls_v = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor,
                heritage: None,
                members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let cls_sym = m.sym.intern("NullDecModel");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: cls_sym,
                value: cls_v,
                is_const: false,
            },
        );
        let proto_sym = m.sym.intern("prototype");
        let proto = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_v,
                name: proto_sym,
            },
        );
        let trace_fn = try_global(&mut m, b, "Trace");
        let null_v = load_null(&mut m, b);
        emit_tslib_decorate(&mut m, b, &[trace_fn], proto, "val", null_v);

        // Stacked inline `es2abc` bottom-up `@Monitor("first")` (outer) + `@Monitor("second")` (inner):
        // bytecode executes inner first (`Monitor("second")`), then outer (`Monitor("first")`).
        let mon_fn = try_global(&mut m, b, "Monitor");
        let s_second = load_str(&mut m, b, "second");
        let dec_second = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: mon_fn,
                this: None,
                args: vec![s_second],
                kind: CallKind::Direct,
            },
        );
        let k_on_chg1 = load_str(&mut m, b, "onChanged");
        let u1 = load_undef(&mut m, b);
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dec_second,
                this: None,
                args: vec![proto, k_on_chg1, u1],
                kind: CallKind::Direct,
            },
        );

        let s_first = load_str(&mut m, b, "first");
        let dec_first = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: mon_fn,
                this: None,
                args: vec![s_first],
                kind: CallKind::Direct,
            },
        );
        let k_on_chg2 = load_str(&mut m, b, "onChanged");
        let u2 = load_undef(&mut m, b);
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dec_first,
                this: None,
                args: vec![proto, k_on_chg2, u2],
                kind: CallKind::Direct,
            },
        );

        emit_void(&mut m, b, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;
    assert!(
        out.contains("@ObservedV2\nclass NullDecModel {"),
        "`__decorate([Trace], proto, \"val\", null)` must classify class as `@ObservedV2`:\n{out}"
    );
    assert!(
        out.contains("  @Trace val = 7.0;"),
        "`__decorate([Trace], proto, \"val\", null)` must route `Trace` to field decorators:\n{out}"
    );
    assert!(
        out.contains("  @Monitor(\"first\")\n  @Monitor(\"second\")\n  onChanged(m)"),
        "stacked inline es2abc @Monitor calls must emit in canonical top-to-bottom [Outer, Inner] order:\n{out}"
    );
}

#[test]
fn arkui_observed_v2_ctor_parameter_fields_stay_in_constructor_with_ob_rewrite() {
    let mut m = Module::new();
    let cid = add_record_class(&mut m, "L@bundle:com.demo/entry/ets/model/OrderItem;");

    let f_ctor = add_fn_in_class(&mut m, cid, "OrderItem", FunctionKind::Constructor);
    {
        let id_p = add_param(&mut m, f_ctor);
        let title_p = add_param(&mut m, f_ctor);
        set_param_names(&mut m, f_ctor, &["id", "title"]);
        let b = entry_of(&m, f_ctor);
        let this_v = m.func(f_ctor).unwrap().params[2];

        // Constant initializers (hoistable to class field declarations)
        let one = load_num(&mut m, b, 1.0);
        let s_ob_qty = m.sym.intern("__ob_qty");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_qty,
                value: one,
            },
        );
        let cny = load_str(&mut m, b, "CNY");
        let s_currency = m.sym.intern("currency");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_currency,
                value: cny,
            },
        );

        // Parameter-dependent initializers (must NOT hoist out of `constructor(id, title)`!)
        let s_ob_id = m.sym.intern("__ob_id");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_id,
                value: id_p,
            },
        );
        let s_title = m.sym.intern("title");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_title,
                value: title_p,
            },
        );

        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let empty_members = const_array(&mut m, Vec::new());
        let cls_v = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor,
                heritage: None,
                members: empty_members,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        let proto_sym = m.sym.intern("prototype");
        let proto = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_v,
                name: proto_sym,
            },
        );
        let trace_fn = try_global(&mut m, b, "Trace");
        let s_ob_qty = load_str(&mut m, b, "__ob_qty");
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: trace_fn,
                this: None,
                args: vec![proto, s_ob_qty],
                kind: CallKind::Direct,
            },
        );
        let s_ob_id = load_str(&mut m, b, "__ob_id");
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: trace_fn,
                this: None,
                args: vec![proto, s_ob_id],
                kind: CallKind::Direct,
            },
        );
        let obs_v2_fn = try_global(&mut m, b, "ObservedV2");
        let wrapped = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: obs_v2_fn,
                this: None,
                args: vec![cls_v],
                kind: CallKind::Direct,
            },
        );
        let cls_sym = m.sym.intern("OrderItem");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: cls_sym,
                value: wrapped,
                is_const: false,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;
    assert!(
        out.contains("@ObservedV2\nclass OrderItem {"),
        "must emit `@ObservedV2 class OrderItem`:\n{out}"
    );
    assert!(
        out.contains("  @Trace qty = 1.0;") && out.contains("  currency = \"CNY\";"),
        "parameter-free constant fields must still hoist onto class field declarations:\n{out}"
    );
    assert!(
        out.contains("  @Trace id: any;") && out.contains("  title: any;"),
        "parameter-dependent fields must emit declarations without out-of-scope `= id` / `= title`:\n{out}"
    );
    assert!(
        !out.contains("@Trace id = id;") && !out.contains("  title = title;"),
        "must never hoist constructor parameter onto class field initializer:\n{out}"
    );
    assert!(
        out.contains("  constructor(id, title) {\n    this.id = id;\n    this.title = title;\n  }"),
        "constructor must retain parameter-dependent assignments with `this.__ob_id` rewritten to `this.id` and hoisted stores stripped:\n{out}"
    );
    assert!(
        !out.contains("this.__ob_") && !out.contains("return this;"),
        "no `this.__ob_` or implicit `return this;` should leak in emitted constructor:\n{out}"
    );
}

#[test]
fn arkui_guard_comments_flag_and_namespace_self_reassigned_repeat_builder() {
    let mut m = Module::new();
    let cid = add_record_class(&mut m, "L@bundle:com.demo/entry/ets/pages/NsRepeatPage;");

    let f_ctor = add_fn_in_class(&mut m, cid, "NsRepeatPage", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_ctor);
        let this_v = m.func(f_ctor).unwrap().params[2];
        let a = load_str(&mut m, b, "x");
        let arr = make_arr(&mut m, b, &[a]);
        let s_items = m.sym.intern("__ob_items");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_items,
                value: arr,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    let f_each_txt = add_fn_in_class(&mut m, cid, "ns_each_txt", FunctionKind::Arrow);
    {
        let _elmt = add_param(&mut m, f_each_txt);
        let _init = add_param(&mut m, f_each_txt);
        let b = entry_of(&m, f_each_txt);
        let txt = try_global(&mut m, b, "Text");
        let hi = load_str(&mut m, b, "row");
        let _ = call_method(&mut m, b, txt, "create", vec![hi]);
        let _ = call_method(&mut m, b, txt, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_each_cb = add_fn_in_class(&mut m, cid, "ns_repeat_each", FunctionKind::Arrow);
    {
        let _ri = add_param(&mut m, f_each_cb);
        set_param_names(&mut m, f_each_cb, &["ri"]);
        let b = entry_of(&m, f_each_cb);
        let this_v = m.func(f_each_cb).unwrap().params[2];
        let cl_txt = make_closure(&mut m, b, f_each_txt, 2);
        let txt = try_global(&mut m, b, "Text");
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![cl_txt, txt],
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_key_cb = add_fn_in_class(&mut m, cid, "ns_repeat_key", FunctionKind::Arrow);
    {
        let item_p = add_param(&mut m, f_key_cb);
        set_param_names(&mut m, f_key_cb, &["item"]);
        let b = entry_of(&m, f_key_cb);
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(item_p),
            },
        );
    }

    // `build()` has an elided guard (`ThrowIfSuperNotCalled`) AND a mutable lexical
    // variable `r` initialized via namespace callee `StateMgmt.Repeat(this.items, this)`
    // and self-reassigned (`r = r.each(cb); r = r.key(kcb); r.render(false);`)!
    let f_render = add_fn_in_class(&mut m, cid, "initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_render);
        let this_v = m.func(f_render).unwrap().params[2];
        emit_void(
            &mut m,
            b,
            Op::ThrowIfSuperNotCalled {
                value: this_v,
                kind: SuperCheck::NotCalled,
            },
        );
        let s_r = m.sym.intern("r");
        let sn = const_array(&mut m, vec![Const::String(s_r)]);
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: sn,
            },
        );
        let state_mgmt = try_global(&mut m, b, "StateMgmt");
        let s_items = m.sym.intern("__ob_items");
        let items_v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s_items,
            },
        );
        let r0 = call_method(&mut m, b, state_mgmt, "Repeat", vec![items_v, this_v]);
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: r0,
                kind: LexEnvKind::Plain,
            },
        );

        let r_read1 = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let cl_each = make_closure(&mut m, b, f_each_cb, 1);
        let r1 = call_method(&mut m, b, r_read1, "each", vec![cl_each]);
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: r1,
                kind: LexEnvKind::Plain,
            },
        );

        let r_read2 = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let cl_key = make_closure(&mut m, b, f_key_cb, 1);
        let r2 = call_method(&mut m, b, r_read2, "key", vec![cl_key]);
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: r2,
                kind: LexEnvKind::Plain,
            },
        );

        let r_read3 = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let is_init = load_bool(&mut m, b, false);
        let _ = call_method(&mut m, b, r_read3, "render", vec![is_init]);
        emit_void(&mut m, b, Op::PopLexEnv);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let view_v2 = try_global(&mut m, b, "ViewV2");
        emit_void(
            &mut m,
            b,
            Op::ThrowIfSuperNotCalled {
                value: view_v2,
                kind: SuperCheck::NotCalled,
            },
        );
        let s_render = m.sym.intern("initialRender");
        let members = const_array(
            &mut m,
            vec![Const::String(s_render), Const::method_ref(f_render)],
        );
        let cls_v = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor,
                heritage: Some(view_v2),
                members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let proto_sym = m.sym.intern("prototype");
        let proto = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: cls_v,
                name: proto_sym,
            },
        );
        let dec_local = try_global(&mut m, b, "Local");
        let u = load_undef(&mut m, b);
        emit_tslib_decorate(&mut m, b, &[dec_local], proto, "__ob_items", u);
        let page_sym = m.sym.intern("NsRepeatPage");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: page_sym,
                value: cls_v,
                is_const: false,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // Default `arkui_emit_options()` suppresses `/* elided ... */` comments:
    let default_out = decompile_module(&m, &arkui_emit_options()).text;
    assert!(
        !default_out
            .lines()
            .any(|l| l.trim_start().starts_with("/* elided ")),
        "default arkui_emit_options() must suppress elided guard comments:\n{default_out}"
    );
    assert!(
        default_out.contains("Repeat(this.items)")
            && default_out.contains(".each((ri) => {")
            && default_out.contains("Text(\"row\")")
            && default_out.contains(".key((item) =>"),
        "namespace `StateMgmt.Repeat(...)` with self-reassigned builder temp `r = r.each(...)` must unwind cleanly:\n{default_out}"
    );
    assert!(
        !default_out.contains(".render("),
        "raw `.render(...)` call must be folded into declarative `Repeat(...)`:\n{default_out}"
    );

    // `--arkui --guard-comments` (`suppress_elided_comments: false`) MUST emit `/* elided ... */` comments!
    let mut guard_opts = arkui_emit_options();
    guard_opts.suppress_elided_comments = false;
    let guard_out = decompile_module(&m, &guard_opts).text;
    let elided_line_count = guard_out
        .lines()
        .filter(|l| l.trim_start().starts_with("/* elided "))
        .count();
    assert!(
        elided_line_count >= 2,
        "`--arkui --guard-comments` must emit elided guard comments in both top-level main and `build()` (got {elided_line_count}):\n{guard_out}"
    );
}

#[test]
fn arkui_static_getter_ob_instance_accessor_suppression_and_non_polyfill_if_preservation() {
    use erek_ir::op::MemberAttrs;

    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "L@bundle:com.demo/entry/ets/pages/StaticGetterPage;",
    );

    let f_ctor = add_fn_in_class(&mut m, cid, "StaticGetterPage", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_ctor);
        let this_v = m.func(f_ctor).unwrap().params[2];
        let obs_cls = try_global(&mut m, b, "ObservedPropertySimplePU");
        let zero = load_num(&mut m, b, 0.0);
        let s_count = load_str(&mut m, b, "count");
        let obs_count = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: obs_cls,
                this: None,
                args: vec![zero, this_v, s_count],
                kind: CallKind::New,
            },
        );
        let k_count = m.sym.intern("__count");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: k_count,
                value: obs_count,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // Synthetic instance `get count()` (must be suppressed)
    let f_inst_get_count = add_fn_in_class(&mut m, cid, "count", FunctionKind::Getter);
    {
        let b = entry_of(&m, f_inst_get_count);
        let v = load_num(&mut m, b, 1.0);
        emit_void(&mut m, b, Op::Return { value: Some(v) });
    }

    // Synthetic non-`@Computed` instance `get __ob_hidden()` (must be suppressed in `struct`)
    let f_inst_get_ob = add_fn_in_class(&mut m, cid, "__ob_hidden", FunctionKind::Getter);
    {
        let b = entry_of(&m, f_inst_get_ob);
        let v = load_num(&mut m, b, 2.0);
        emit_void(&mut m, b, Op::Return { value: Some(v) });
    }

    // User `static get count()` (must NOT be suppressed even though instance `@State count` exists!)
    let f_static_get_count = add_fn_in_class(&mut m, cid, "count", FunctionKind::Getter);
    {
        let b = entry_of(&m, f_static_get_count);
        let v = load_num(&mut m, b, 99.0);
        emit_void(&mut m, b, Op::Return { value: Some(v) });
    }

    let f_render = add_fn_in_class(&mut m, cid, "initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_render);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b_entry = entry_of(&m, f_main);
        let b_user_then = add_block(&mut m, f_main);
        let b_rest = add_block(&mut m, f_main);

        // User `if (!("finalizeConstruction" in ViewPU.prototype)) { userSideEffect(); }`
        // — does NOT install `Reflect.set(ViewPU.prototype, "finalizeConstruction", ...)`, so MUST NOT be elided!
        let view_pu = try_global(&mut m, b_entry, "ViewPU");
        let proto_sym = m.sym.intern("prototype");
        let vpu_proto = emit_val(
            &mut m,
            b_entry,
            Op::LoadProp {
                object: view_pu,
                name: proto_sym,
            },
        );
        let fc_s = load_str(&mut m, b_entry, "finalizeConstruction");
        let has_fc = emit_val(
            &mut m,
            b_entry,
            Op::Compare {
                op: CmpOp::In,
                lhs: fc_s,
                rhs: vpu_proto,
            },
        );
        let not_fc = emit_val(
            &mut m,
            b_entry,
            Op::UnaryOp {
                op: UnOp::LogicalNot,
                operand: has_fc,
            },
        );
        emit_void(
            &mut m,
            b_entry,
            Op::CondBranch {
                cond: not_fc,
                true_dest: b_user_then,
                false_dest: b_rest,
            },
        );
        link(&mut m, b_entry, b_user_then);
        link(&mut m, b_entry, b_rest);

        let user_fx = try_global(&mut m, b_user_then, "userSideEffect");
        let _ = emit_val(
            &mut m,
            b_user_then,
            Op::Call {
                callee: user_fx,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b_user_then, Op::Branch { dest: b_rest });
        link(&mut m, b_user_then, b_rest);

        let s_count = m.sym.intern("count");
        let s_ob_hidden = m.sym.intern("__ob_hidden");
        let s_render = m.sym.intern("initialRender");
        let members = const_array(
            &mut m,
            vec![
                Const::String(s_count),
                Const::method_ref(f_inst_get_count),
                Const::String(s_ob_hidden),
                Const::method_ref(f_inst_get_ob),
                Const::String(s_count),
                Const::method_ref(f_static_get_count),
                Const::String(s_render),
                Const::method_ref(f_render),
            ],
        );
        let attrs = vec![
            MemberAttrs {
                is_static: false,
                kind: FunctionKind::Getter,
            },
            MemberAttrs {
                is_static: false,
                kind: FunctionKind::Getter,
            },
            MemberAttrs {
                is_static: true,
                kind: FunctionKind::Getter,
            },
            MemberAttrs {
                is_static: false,
                kind: FunctionKind::Function,
            },
        ];
        let cls_v = emit_val(
            &mut m,
            b_rest,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor,
                heritage: Some(view_pu),
                members,
                member_attrs: attrs,
                count: 4,
            })),
        );
        let page_sym = m.sym.intern("StaticGetterPage");
        emit_void(
            &mut m,
            b_rest,
            Op::StoreGlobalRecord {
                name: page_sym,
                value: cls_v,
                is_const: false,
            },
        );
        emit_void(&mut m, b_rest, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;
    assert!(
        out.contains("userSideEffect();"),
        "`if (!(\"finalizeConstruction\" in ViewPU.prototype)) {{ userSideEffect(); }}` must NOT be elided:\n{out}"
    );
    assert!(
        out.contains("@Component\nstruct StaticGetterPage {")
            && out.contains("  @State count: any = 0.0;"),
        "struct StaticGetterPage and @State count must be emitted:\n{out}"
    );
    assert!(
        out.contains("  static get count()") && out.contains("return 99.0;"),
        "`static get count()` must NOT be suppressed by instance `@State count`:\n{out}"
    );
    assert!(
        !out.contains("  get count()") && !out.contains("__ob_hidden"),
        "instance synthetic `get count()` and non-`@Computed` `get __ob_hidden()` must be suppressed:\n{out}"
    );
}

#[test]
fn common_wrapper_pop_unwraps_single_child_and_preserves_siblings() {
    let mut m = Module::new();
    let cid = add_record_class(&mut m, "L@bundle:com.demo/entry/ets/pages/CommonPopPage;");

    let f_ctor = add_fn_in_class(&mut m, cid, "CommonPopPage", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_ctor);
        let this_v = m.func(f_ctor).unwrap().params[2];
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // `Column.create()`
    let f_col = add_fn_in_class(&mut m, cid, "obs_col", FunctionKind::Arrow);
    {
        let _ = add_param(&mut m, f_col);
        let _ = add_param(&mut m, f_col);
        let b = entry_of(&m, f_col);
        let col_g = try_global(&mut m, b, "Column");
        let _ = call_method(&mut m, b, col_g, "create", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // `__Common__.create(true); __Common__.width(100);` (reusable child `__Common__.create(true)` form)
    let f_common_open = add_fn_in_class(&mut m, cid, "obs_common", FunctionKind::Arrow);
    {
        let _ = add_param(&mut m, f_common_open);
        let _ = add_param(&mut m, f_common_open);
        let b = entry_of(&m, f_common_open);
        let cm_g = try_global(&mut m, b, "__Common__");
        let t_flag = load_bool(&mut m, b, true);
        let _ = call_method(&mut m, b, cm_g, "create", vec![t_flag]);
        let w100 = load_num(&mut m, b, 100.0);
        let _ = call_method(&mut m, b, cm_g, "width", vec![w100]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // `ViewPU.create(new Child(this, { label: "hi" }));`
    let f_child = add_fn_in_class(&mut m, cid, "obs_child", FunctionKind::Arrow);
    {
        let _ = add_param(&mut m, f_child);
        let _ = add_param(&mut m, f_child);
        let b = entry_of(&m, f_child);
        let vpu_g = try_global(&mut m, b, "ViewPU");
        let child_cls = try_global(&mut m, b, "Child");
        let u = load_undef(&mut m, b);
        let lbl = load_str(&mut m, b, "hi");
        let props = make_obj(&mut m, b, &[("label", lbl)]);
        let child_inst = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: child_cls,
                this: None,
                args: vec![u, props],
                kind: CallKind::New,
            },
        );
        let _ = call_method(&mut m, b, vpu_g, "create", vec![child_inst]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // `Text.create("x");`
    let f_text = add_fn_in_class(&mut m, cid, "obs_text", FunctionKind::Arrow);
    {
        let _ = add_param(&mut m, f_text);
        let _ = add_param(&mut m, f_text);
        let b = entry_of(&m, f_text);
        let txt_g = try_global(&mut m, b, "Text");
        let sx = load_str(&mut m, b, "x");
        let _ = call_method(&mut m, b, txt_g, "create", vec![sx]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_render = add_fn_in_class(&mut m, cid, "initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_render);
        let this_v = m.func(f_render).unwrap().params[2];
        let col_g = try_global(&mut m, b, "Column");
        let cm_g = try_global(&mut m, b, "__Common__");
        let txt_g = try_global(&mut m, b, "Text");

        let c_col = make_closure(&mut m, b, f_col, 2);
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![c_col, col_g],
        );

        let c_cm = make_closure(&mut m, b, f_common_open, 2);
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![c_cm, cm_g],
        );

        let c_child = make_closure(&mut m, b, f_child, 2);
        let child_name_s = load_str(&mut m, b, "Child");
        let meta_child = make_obj(&mut m, b, &[("name", child_name_s)]);
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![c_child, meta_child],
        );

        let _ = call_method(&mut m, b, cm_g, "pop", vec![]);

        let c_txt = make_closure(&mut m, b, f_text, 2);
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![c_txt, txt_g],
        );
        let _ = call_method(&mut m, b, txt_g, "pop", vec![]);
        let _ = call_method(&mut m, b, col_g, "pop", vec![]);

        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let vpu = try_global(&mut m, b, "ViewPU");
        let s_ren = m.sym.intern("initialRender");
        let items = [Const::String(s_ren), Const::method_ref(f_render)].map(|c| m.consts.intern(c));
        let members = m.consts.push_array(items);
        let cls_v = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor,
                heritage: Some(vpu),
                members,
                member_attrs: vec![],
                count: 1,
            })),
        );
        let comp_dec = try_global(&mut m, b, "Component");
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: comp_dec,
                this: None,
                args: vec![cls_v],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;
    assert!(
        !out.contains("__Common__"),
        "`__Common__` wrapper around single `Child` must unwrap cleanly:\n{out}"
    );
    assert!(
        out.contains("    Column() {\n      Child({ label: \"hi\" })\n        .width(100.0)\n      Text(\"x\")\n    }"),
        "`Child(...).width(100.0)` and `Text(\"x\")` must remain siblings inside `Column()`:\n{out}"
    );
}

#[test]
fn gesture_animation_statestyles_and_zero_arg_foreach_recovery() {
    let mut m = Module::new();
    let cid = add_record_class(&mut m, "L@bundle:com.demo/entry/ets/pages/GesturePage;");

    let f_ctor = add_fn_in_class(&mut m, cid, "GesturePage", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_ctor);
        let this_v = m.func(f_ctor).unwrap().params[2];
        let obs = try_global(&mut m, b, "ObservedPropertyObjectPU");
        let arr = make_arr(&mut m, b, &[]);
        let s_items = load_str(&mut m, b, "items");
        let w_items = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: obs,
                this: None,
                args: vec![arr, this_v, s_items],
                kind: CallKind::New,
            },
        );
        let k_items = m.sym.intern("__items");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: k_items,
                value: w_items,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    let f_handle_tap = add_fn_in_class(&mut m, cid, "handleTap", FunctionKind::Function);
    {
        let b = entry_of(&m, f_handle_tap);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // `() => { this.handleTap(); }`
    let f_tap_cb = add_fn_in_class(&mut m, cid, "on_tap_cb", FunctionKind::Arrow);
    {
        let b = entry_of(&m, f_tap_cb);
        let cap_this = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = call_method(&mut m, b, cap_this, "handleTap", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // `observeComponentCreation2` for `Button("Tap")` with `Context.animation`,
    // `Gesture` + `TapGesture.onAction`, and `ViewStackProcessor.visualState`.
    let f_btn = add_fn_in_class(&mut m, cid, "obs_btn", FunctionKind::Arrow);
    {
        let _ = add_param(&mut m, f_btn);
        let _ = add_param(&mut m, f_btn);
        let b = entry_of(&m, f_btn);
        let btn_g = try_global(&mut m, b, "Button");
        let ctx_g = try_global(&mut m, b, "Context");
        let vsp_g = try_global(&mut m, b, "ViewStackProcessor");
        let gest_g = try_global(&mut m, b, "Gesture");
        let tap_g = try_global(&mut m, b, "TapGesture");

        let lbl = load_str(&mut m, b, "Tap");
        let _ = call_method(&mut m, b, btn_g, "createWithLabel", vec![lbl]);

        // `Context.animation({ duration: 200 }); Button.width(120); Context.animation(null);`
        let dur = load_num(&mut m, b, 200.0);
        let anim_cfg = make_obj(&mut m, b, &[("duration", dur)]);
        let _ = call_method(&mut m, b, ctx_g, "animation", vec![anim_cfg]);
        let w120 = load_num(&mut m, b, 120.0);
        let _ = call_method(&mut m, b, btn_g, "width", vec![w120]);
        let null_v = load_null(&mut m, b);
        let _ = call_method(&mut m, b, ctx_g, "animation", vec![null_v]);

        // `Gesture.create(0); TapGesture.create(); TapGesture.onAction(() => { this.handleTap(); }); TapGesture.pop(); Gesture.pop();`
        let prio0 = load_num(&mut m, b, 0.0);
        let _ = call_method(&mut m, b, gest_g, "create", vec![prio0]);
        let _ = call_method(&mut m, b, tap_g, "create", vec![]);
        let tap_cb = make_closure(&mut m, b, f_tap_cb, 0);
        let _ = call_method(&mut m, b, tap_g, "onAction", vec![tap_cb]);
        let _ = call_method(&mut m, b, tap_g, "pop", vec![]);
        let _ = call_method(&mut m, b, gest_g, "pop", vec![]);

        // `ViewStackProcessor.visualState("normal"); Button.opacity(1); ViewStackProcessor.visualState("pressed"); Button.opacity(0.5); ViewStackProcessor.visualState();`
        let st_norm = load_str(&mut m, b, "normal");
        let _ = call_method(&mut m, b, vsp_g, "visualState", vec![st_norm]);
        let op1 = load_num(&mut m, b, 1.0);
        let _ = call_method(&mut m, b, btn_g, "opacity", vec![op1]);
        let st_press = load_str(&mut m, b, "pressed");
        let _ = call_method(&mut m, b, vsp_g, "visualState", vec![st_press]);
        let op_half = load_num(&mut m, b, 0.5);
        let _ = call_method(&mut m, b, btn_g, "opacity", vec![op_half]);
        let _ = call_method(&mut m, b, vsp_g, "visualState", vec![]);

        let _ = call_method(&mut m, b, btn_g, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // `ForEach` item generator `(item) => { Text.create(item); Text.pop(); }`
    let f_fe_item = add_fn_in_class(&mut m, cid, "fe_item_gen", FunctionKind::Arrow);
    let f_fe_txt = add_fn_in_class(&mut m, cid, "obs_fe_txt", FunctionKind::Arrow);
    {
        let _ = add_param(&mut m, f_fe_txt);
        let _ = add_param(&mut m, f_fe_txt);
        let b = entry_of(&m, f_fe_txt);
        let txt_g = try_global(&mut m, b, "Text");
        let sx = load_str(&mut m, b, "row");
        let _ = call_method(&mut m, b, txt_g, "create", vec![sx]);
        let _ = call_method(&mut m, b, txt_g, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    {
        let _ = add_param(&mut m, f_fe_item);
        set_param_names(&mut m, f_fe_item, &["item"]);
        let b = entry_of(&m, f_fe_item);
        let cap_this = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let txt_g = try_global(&mut m, b, "Text");
        let cb_t = make_closure(&mut m, b, f_fe_txt, 2);
        let _ = call_method(
            &mut m,
            b,
            cap_this,
            "observeComponentCreation2",
            vec![cb_t, txt_g],
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // `observeComponentCreation2` for `ForEach`: `ForEach.create(); this.forEachUpdateFunction(...); ForEach.pop();`
    let f_fe_obs = add_fn_in_class(&mut m, cid, "obs_foreach", FunctionKind::Arrow);
    {
        let elmt_p = add_param(&mut m, f_fe_obs);
        let _ = add_param(&mut m, f_fe_obs);
        let b = entry_of(&m, f_fe_obs);
        let cap_this = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let fe_g = try_global(&mut m, b, "ForEach");
        let _ = call_method(&mut m, b, fe_g, "create", vec![]);
        let k_items = m.sym.intern("__items");
        let w_items = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: cap_this,
                name: k_items,
            },
        );
        let items_v = call_method(&mut m, b, w_items, "get", vec![]);
        let item_cb = make_closure(&mut m, b, f_fe_item, 1);
        let _ = call_method(
            &mut m,
            b,
            cap_this,
            "forEachUpdateFunction",
            vec![elmt_p, items_v, item_cb],
        );
        let _ = call_method(&mut m, b, fe_g, "pop", vec![]);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_render = add_fn_in_class(&mut m, cid, "initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_render);
        let this_v = m.func(f_render).unwrap().params[2];
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: this_v,
                kind: LexEnvKind::Plain,
            },
        );
        let btn_g = try_global(&mut m, b, "Button");
        let c_btn = make_closure(&mut m, b, f_btn, 2);
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![c_btn, btn_g],
        );

        let fe_g = try_global(&mut m, b, "ForEach");
        let c_fe = make_closure(&mut m, b, f_fe_obs, 2);
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![c_fe, fe_g],
        );

        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let vpu = try_global(&mut m, b, "ViewPU");
        let s_ren = m.sym.intern("initialRender");
        let s_tap = m.sym.intern("handleTap");
        let items = [
            Const::String(s_ren),
            Const::method_ref(f_render),
            Const::String(s_tap),
            Const::method_ref(f_handle_tap),
        ]
        .map(|c| m.consts.intern(c));
        let members = m.consts.push_array(items);
        let cls_v = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor,
                heritage: Some(vpu),
                members,
                member_attrs: vec![],
                count: 2,
            })),
        );
        let comp_dec = try_global(&mut m, b, "Component");
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: comp_dec,
                this: None,
                args: vec![cls_v],
                kind: CallKind::Direct,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;
    assert!(
        out.contains(".animation({ duration: 200.0 })") && !out.contains("Context.animation"),
        "expected `.animation({{ duration: 200.0 }})` modifier without raw `Context.animation`:\n{out}"
    );
    assert!(
        out.contains(".gesture(TapGesture().onAction(") && out.contains("this.handleTap();"),
        "expected `.gesture(TapGesture().onAction(...))` preserving `this.handleTap()` callback body:\n{out}"
    );
    assert!(
        out.contains(".stateStyles({ normal: { .opacity(1.0) }, pressed: { .opacity(0.5) } })")
            && !out.contains("\n      .opacity("),
        "expected per-state `.stateStyles(...)` without flattened `.opacity(...)` on Button:\n{out}"
    );
    assert!(
        out.contains("ForEach(this.items, (item) => {") && !out.contains("ForEach.create"),
        "0-arg `ForEach.create()` must be consumed without leaking ahead of `ForEach(...)`:\n{out}"
    );
}

#[test]
fn field_decorator_precedence_observed_v2_conditional_ctor_and_v1_plain_dunder() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "L@bundle:com.demo/entry/ets/pages/FieldsRemediation;",
    );

    // 1. V1 `@Component struct V1Card`:
    //    - `@Require @BuilderParam header` (via `makeBuilderParameterProxy` + `Require` + `BuilderParam`)
    //    - `@Require @BuilderParam footer` (decorator-only `Require` + `BuilderParam`)
    //    - `@Require @Prop title` (`SynchedPropertySimpleOneWayPU` + `Require` + `Prop`)
    //    - `@Require subtitle = "sub"` (`Require` alone on V1 without `Prop`/`BuilderParam`/`Param`/`Once`)
    //    - `this.__helper = new Helper()` (plain user `__*` field, alongside `this.__localStorage_ = s` internal slot)
    let f_v1_ctor = add_fn_in_class(&mut m, cid, "V1Card", FunctionKind::Constructor);
    {
        let storage_p = add_param(&mut m, f_v1_ctor);
        let b = entry_of(&m, f_v1_ctor);
        let this_v = m.func(f_v1_ctor).unwrap().params[2];

        // `this.header = this.makeBuilderParameterProxy("header", ...)`
        let s_hdr = load_str(&mut m, b, "header");
        let proxy_hdr = call_method(&mut m, b, this_v, "makeBuilderParameterProxy", vec![s_hdr]);
        let k_hdr = m.sym.intern("header");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: k_hdr,
                value: proxy_hdr,
            },
        );

        // `this.__title = new SynchedPropertySimpleOneWayPU(undefined, this, "title")`
        let prop_cls = try_global(&mut m, b, "SynchedPropertySimpleOneWayPU");
        let u = load_undef(&mut m, b);
        let s_title = load_str(&mut m, b, "title");
        let syn_title = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: prop_cls,
                this: None,
                args: vec![u, this_v, s_title],
                kind: CallKind::New,
            },
        );
        let k_title = m.sym.intern("__title");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: k_title,
                value: syn_title,
            },
        );

        // `this.subtitle = "sub"`
        let s_sub = load_str(&mut m, b, "sub");
        let k_sub = m.sym.intern("subtitle");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: k_sub,
                value: s_sub,
            },
        );

        // `this.__helper = new Helper()` (non-wrapper user class!)
        let helper_cls = try_global(&mut m, b, "Helper");
        let helper_inst = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: helper_cls,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        let k_helper = m.sym.intern("__helper");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: k_helper,
                value: helper_inst,
            },
        );

        // `this.__localStorage_ = storage_p` (SDK internal slot — must NOT be emitted as user field!)
        let k_ls = m.sym.intern("__localStorage_");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: k_ls,
                value: storage_p,
            },
        );

        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }
    let f_v1_render = add_fn_in_class(&mut m, cid, "V1Card_initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_v1_render);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // 2. V2 `@ComponentV2 struct V2Card`:
    //    - `@Require @Param x: number = 1` (via `initParam` with default `1.0` + `Require` + `Param`)
    let f_v2_ctor = add_fn_in_class(&mut m, cid, "V2Card", FunctionKind::Constructor);
    {
        let _parent_p = add_param(&mut m, f_v2_ctor);
        let params_p = add_param(&mut m, f_v2_ctor);
        let b0 = entry_of(&m, f_v2_ctor);
        let this_v = m.func(f_v2_ctor).unwrap().params[2];
        let b1 = emit_v2_init_param_branch(&mut m, f_v2_ctor, b0, this_v, params_p, "x", |m, b| {
            load_num(m, b, 1.0)
        });
        emit_void(
            &mut m,
            b1,
            Op::Return {
                value: Some(this_v),
            },
        );
    }
    let f_v2_render = add_fn_in_class(&mut m, cid, "V2Card_initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_v2_render);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    // 3. `@ObservedV2 class CondModel`:
    //    - `this.__ob_hoisted = 10` (unconditional single top-level store -> hoisted)
    //    - `if (flag) { this.__ob_condX = 1; }` (conditional store -> NOT hoisted)
    //    - `this.__ob_multi = 1; this.__ob_multi = compute();` (assigned twice at top level -> NOT hoisted)
    let f_obs_ctor = add_fn_in_class(&mut m, cid, "CondModel", FunctionKind::Constructor);
    {
        let flag_p = add_param(&mut m, f_obs_ctor);
        set_param_names(&mut m, f_obs_ctor, &["flag"]);
        let b0 = entry_of(&m, f_obs_ctor);
        let this_v = m.func(f_obs_ctor).unwrap().params[2];

        let ten = load_num(&mut m, b0, 10.0);
        let s_ob_hoisted = m.sym.intern("__ob_hoisted");
        emit_void(
            &mut m,
            b0,
            Op::StoreProp {
                object: this_v,
                name: s_ob_hoisted,
                value: ten,
            },
        );

        let b_then = add_block(&mut m, f_obs_ctor);
        let b_join = add_block(&mut m, f_obs_ctor);
        emit_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: flag_p,
                true_dest: b_then,
                false_dest: b_join,
            },
        );
        link(&mut m, b0, b_then);
        link(&mut m, b0, b_join);

        let one_then = load_num(&mut m, b_then, 1.0);
        let s_ob_cond_x = m.sym.intern("__ob_condX");
        emit_void(
            &mut m,
            b_then,
            Op::StoreProp {
                object: this_v,
                name: s_ob_cond_x,
                value: one_then,
            },
        );
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        link(&mut m, b_then, b_join);

        let one_top = load_num(&mut m, b_join, 1.0);
        let s_ob_multi = m.sym.intern("__ob_multi");
        emit_void(
            &mut m,
            b_join,
            Op::StoreProp {
                object: this_v,
                name: s_ob_multi,
                value: one_top,
            },
        );
        let compute_fn = try_global(&mut m, b_join, "compute");
        let computed_v = emit_val(
            &mut m,
            b_join,
            Op::Call {
                callee: compute_fn,
                this: None,
                args: vec![],
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b_join,
            Op::StoreProp {
                object: this_v,
                name: s_ob_multi,
                value: computed_v,
            },
        );
        emit_void(
            &mut m,
            b_join,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let vpu = try_global(&mut m, b, "ViewPU");
        let vv2 = try_global(&mut m, b, "ViewV2");
        let u = load_undef(&mut m, b);
        let dec_comp = try_global(&mut m, b, "Component");
        let dec_comp_v2 = try_global(&mut m, b, "ComponentV2");
        let dec_obs_v2 = try_global(&mut m, b, "ObservedV2");
        let dec_req = try_global(&mut m, b, "Require");
        let dec_bp = try_global(&mut m, b, "BuilderParam");
        let dec_prop = try_global(&mut m, b, "Prop");
        let dec_param = try_global(&mut m, b, "Param");
        let dec_trace = try_global(&mut m, b, "Trace");
        let s_proto = m.sym.intern("prototype");
        let s_ren = m.sym.intern("initialRender");

        // Define & decorate `V1Card`
        let v1_items =
            [Const::String(s_ren), Const::method_ref(f_v1_render)].map(|c| m.consts.intern(c));
        let v1_members = m.consts.push_array(v1_items);
        let v1_cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_v1_ctor,
                heritage: Some(vpu),
                members: v1_members,
                member_attrs: vec![],
                count: 1,
            })),
        );
        let v1_proto = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: v1_cls,
                name: s_proto,
            },
        );
        emit_tslib_decorate(&mut m, b, &[dec_req, dec_bp], v1_proto, "header", u);
        emit_tslib_decorate(&mut m, b, &[dec_req, dec_bp], v1_proto, "footer", u);
        emit_tslib_decorate(&mut m, b, &[dec_req, dec_prop], v1_proto, "title", u);
        emit_tslib_decorate(&mut m, b, &[dec_req], v1_proto, "subtitle", u);
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dec_comp,
                this: None,
                args: vec![v1_cls],
                kind: CallKind::Direct,
            },
        );

        // Define & decorate `V2Card`
        let v2_items =
            [Const::String(s_ren), Const::method_ref(f_v2_render)].map(|c| m.consts.intern(c));
        let v2_members = m.consts.push_array(v2_items);
        let v2_cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_v2_ctor,
                heritage: Some(vv2),
                members: v2_members,
                member_attrs: vec![],
                count: 1,
            })),
        );
        let v2_proto = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: v2_cls,
                name: s_proto,
            },
        );
        emit_tslib_decorate(&mut m, b, &[dec_req, dec_param], v2_proto, "x", u);
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dec_comp_v2,
                this: None,
                args: vec![v2_cls],
                kind: CallKind::Direct,
            },
        );

        // Define & decorate `CondModel`
        let obs_members = m.consts.push_array(Vec::new());
        let obs_cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_obs_ctor,
                heritage: None,
                members: obs_members,
                member_attrs: vec![],
                count: 0,
            })),
        );
        let obs_proto = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: obs_cls,
                name: s_proto,
            },
        );
        emit_tslib_decorate(&mut m, b, &[dec_trace], obs_proto, "hoisted", u);
        emit_tslib_decorate(&mut m, b, &[dec_trace], obs_proto, "condX", u);
        emit_tslib_decorate(&mut m, b, &[dec_trace], obs_proto, "multi", u);
        let _ = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dec_obs_v2,
                this: None,
                args: vec![obs_cls],
                kind: CallKind::Direct,
            },
        );

        emit_void(&mut m, b, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;

    // V1Card checks:
    assert!(
        out.contains("  @Require @BuilderParam header: any;")
            && out.contains("  @Require @BuilderParam footer: any;"),
        "`@Require @BuilderParam` must not be misclassified as `@Param`:\n{out}"
    );
    assert!(
        out.contains("  @Require @Prop title: any;"),
        "`@Require @Prop` must not be misclassified as `@Param`:\n{out}"
    );
    assert!(
        out.contains("  @Require subtitle = \"sub\";") && !out.contains("@Param @Require subtitle"),
        "standalone `@Require` on V1 component must stay `@Require` field, never V2 `@Param`:\n{out}"
    );
    assert!(
        out.contains("  __helper = new Helper();") && !out.contains("__localStorage_"),
        "genuine user `this.__helper = new Helper()` must be preserved while SDK `__localStorage_` is omitted:\n{out}"
    );

    // V2Card checks:
    assert!(
        out.contains("  @Param @Require x: any = 1.0;"),
        "`@Require @Param x = 1` must preserve `@Require` even when default initializer is present:\n{out}"
    );

    // CondModel checks:
    assert!(
        out.contains("  @Trace hoisted = 10.0;"),
        "unconditional single-assigned `@ObservedV2` field must hoist:\n{out}"
    );
    assert!(
        out.contains("  @Trace condX: any;")
            && !out.contains("@Trace condX = 1.0")
            && out.contains("this.condX = 1.0;"),
        "conditional `if (flag) {{ this.condX = 1; }}` inside `@ObservedV2` ctor must NOT hoist:\n{out}"
    );
    assert!(
        out.contains("  @Trace multi: any;")
            && !out.contains("@Trace multi = 1.0")
            && out.contains("this.multi = 1.0;")
            && out.contains("this.multi = compute();"),
        "multi-assigned `this.multi` inside `@ObservedV2` ctor must NOT hoist or lose assignments:\n{out}"
    );
}

#[test]
fn observed_v2_ctor_unhoisted_prop_deps_and_branch_prefix_soundness() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "L@bundle:com.demo/entry/ets/model/CtorHoistSoundness;",
    );

    // 1. 0-param `ZeroParamMultiModel`:
    //    `constructor() { this.__ob_count = 1; this.__ob_count = 5; this.__ob_doubled = this.__ob_count * 2; }`
    let f_zero_ctor = add_fn_in_class(
        &mut m,
        cid,
        "ZeroParamMultiModel",
        FunctionKind::Constructor,
    );
    {
        let b = entry_of(&m, f_zero_ctor);
        let this_v = m.func(f_zero_ctor).unwrap().params[2];
        let s_ob_count = m.sym.intern("__ob_count");
        let s_ob_doubled = m.sym.intern("__ob_doubled");
        let one = load_num(&mut m, b, 1.0);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_count,
                value: one,
            },
        );
        let five = load_num(&mut m, b, 5.0);
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_count,
                value: five,
            },
        );
        let cur_count = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s_ob_count,
            },
        );
        let two = load_num(&mut m, b, 2.0);
        let prod = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Mul,
                lhs: cur_count,
                rhs: two,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_doubled,
                value: prod,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // 2. `BranchDepModel`:
    //    `constructor(flag) { if (flag) { this.__ob_level = 2; } else { this.__ob_level = 1; } this.__ob_label = "L" + this.__ob_level; }`
    let f_branch_ctor = add_fn_in_class(&mut m, cid, "BranchDepModel", FunctionKind::Constructor);
    {
        let flag_p = add_param(&mut m, f_branch_ctor);
        set_param_names(&mut m, f_branch_ctor, &["flag"]);
        let b0 = entry_of(&m, f_branch_ctor);
        let this_v = m.func(f_branch_ctor).unwrap().params[2];
        let b_then = add_block(&mut m, f_branch_ctor);
        let b_else = add_block(&mut m, f_branch_ctor);
        let b_join = add_block(&mut m, f_branch_ctor);
        emit_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: flag_p,
                true_dest: b_then,
                false_dest: b_else,
            },
        );
        link(&mut m, b0, b_then);
        link(&mut m, b0, b_else);

        let s_ob_level = m.sym.intern("__ob_level");
        let two = load_num(&mut m, b_then, 2.0);
        emit_void(
            &mut m,
            b_then,
            Op::StoreProp {
                object: this_v,
                name: s_ob_level,
                value: two,
            },
        );
        emit_void(&mut m, b_then, Op::Branch { dest: b_join });
        link(&mut m, b_then, b_join);

        let one = load_num(&mut m, b_else, 1.0);
        emit_void(
            &mut m,
            b_else,
            Op::StoreProp {
                object: this_v,
                name: s_ob_level,
                value: one,
            },
        );
        emit_void(&mut m, b_else, Op::Branch { dest: b_join });
        link(&mut m, b_else, b_join);

        let pfx = load_str(&mut m, b_join, "L");
        let lvl = emit_val(
            &mut m,
            b_join,
            Op::LoadProp {
                object: this_v,
                name: s_ob_level,
            },
        );
        let lbl = emit_val(
            &mut m,
            b_join,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: pfx,
                rhs: lvl,
            },
        );
        let s_ob_label = m.sym.intern("__ob_label");
        emit_void(
            &mut m,
            b_join,
            Op::StoreProp {
                object: this_v,
                name: s_ob_label,
                value: lbl,
            },
        );
        emit_void(
            &mut m,
            b_join,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // 3. `EarlyRetModel`:
    //    `constructor(early) { if (early) { return this; } this.__ob_x = 1; }`
    let f_early_ctor = add_fn_in_class(&mut m, cid, "EarlyRetModel", FunctionKind::Constructor);
    {
        let early_p = add_param(&mut m, f_early_ctor);
        set_param_names(&mut m, f_early_ctor, &["early"]);
        let b0 = entry_of(&m, f_early_ctor);
        let this_v = m.func(f_early_ctor).unwrap().params[2];
        let b_ret = add_block(&mut m, f_early_ctor);
        let b_after = add_block(&mut m, f_early_ctor);
        emit_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: early_p,
                true_dest: b_ret,
                false_dest: b_after,
            },
        );
        link(&mut m, b0, b_ret);
        link(&mut m, b0, b_after);

        emit_void(
            &mut m,
            b_ret,
            Op::Return {
                value: Some(this_v),
            },
        );

        let one = load_num(&mut m, b_after, 1.0);
        let s_ob_x = m.sym.intern("__ob_x");
        emit_void(
            &mut m,
            b_after,
            Op::StoreProp {
                object: this_v,
                name: s_ob_x,
                value: one,
            },
        );
        emit_void(
            &mut m,
            b_after,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // 4. `CallBeforeStoreModel`:
    //    `constructor() { this.init(); this.__ob_x = 1; }`
    let f_call_ctor = add_fn_in_class(
        &mut m,
        cid,
        "CallBeforeStoreModel",
        FunctionKind::Constructor,
    );
    {
        let b = entry_of(&m, f_call_ctor);
        let this_v = m.func(f_call_ctor).unwrap().params[2];
        let _ = call_method(&mut m, b, this_v, "init", vec![]);
        let one = load_num(&mut m, b, 1.0);
        let s_ob_x = m.sym.intern("__ob_x");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_x,
                value: one,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let dec_obs_v2 = try_global(&mut m, b, "ObservedV2");
        let empty_members = m.consts.push_array(Vec::new());
        for (cls_name, ctor_fid) in [
            ("ZeroParamMultiModel", f_zero_ctor),
            ("BranchDepModel", f_branch_ctor),
            ("EarlyRetModel", f_early_ctor),
            ("CallBeforeStoreModel", f_call_ctor),
        ] {
            let cls_v = emit_val(
                &mut m,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: ctor_fid,
                    heritage: None,
                    members: empty_members,
                    member_attrs: vec![],
                    count: 0,
                })),
            );
            let wrapped = emit_val(
                &mut m,
                b,
                Op::Call {
                    callee: dec_obs_v2,
                    this: None,
                    args: vec![cls_v],
                    kind: CallKind::Direct,
                },
            );
            let sym = m.sym.intern(cls_name);
            emit_void(
                &mut m,
                b,
                Op::StoreGlobalRecord {
                    name: sym,
                    value: wrapped,
                    is_const: false,
                },
            );
        }
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;

    // 1. P0-A: 0-param constructor with multi-assigned `count` and dependent `doubled`
    assert!(
        out.contains("@ObservedV2\nclass ZeroParamMultiModel {\n  @Trace count: any;\n  @Trace doubled: any;\n  constructor() {")
            && !out.contains("@Trace doubled =")
            && out.contains("this.count = 1.0;\n    this.count = 5.0;\n    this.doubled = this.count * 2.0;"),
        "0-param `@ObservedV2` ctor reading unhoisted `this.count` must NOT hoist `doubled`:\n{out}"
    );

    // 2. P0-B: branch-assigned `level` and post-branch `label = "L" + this.level`
    assert!(
        out.contains("@ObservedV2\nclass BranchDepModel {")
            && out.contains("  @Trace level: any;")
            && out.contains("  @Trace label: any;")
            && !out.contains("@Trace level =")
            && !out.contains("@Trace label =")
            && out.contains("this.level = 2.0;")
            && out.contains("this.level = 1.0;")
            && out.contains("const __ob_level = this.level;")
            && out.contains("this.label = ")
            && !out.contains("this.__ob_"),
        "post-branch `label` depending on branch-assigned `level` must NOT hoist:\n{out}"
    );

    // 3. P1-D (early return): `if (early) { return ...; } this.x = 1;`
    assert!(
        out.contains(
            "@ObservedV2\nclass EarlyRetModel {\n  @Trace x: any;\n  constructor(early) {"
        ) && !out.contains("class EarlyRetModel {\n  @Trace x =")
            && out.contains("this.x = 1.0;"),
        "store after conditional early return must NOT hoist above early return:\n{out}"
    );

    // 4. P1-D (side-effect call): `this.init(); this.x = 1;`
    assert!(
        out.contains("@ObservedV2\nclass CallBeforeStoreModel {\n  @Trace x: any;\n  constructor() {\n    this.init();\n    this.x = 1.0;\n  }")
            && !out.contains("class CallBeforeStoreModel {\n  @Trace x ="),
        "store after `this.init()` must NOT hoist above `this.init()`:\n{out}"
    );
}

#[test]
fn observed_v2_ctor_mutable_and_call_locals_side_effect_retention_and_closure_captures() {
    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "L@bundle:com.demo/entry/ets/model/CtorLocalSoundness;",
    );

    // 1. `MutableLocalModel`:
    //    `constructor() { let total = 0; total = total + 5; this.__ob_sum = total; }`
    let f_mut_ctor = add_fn_in_class(&mut m, cid, "MutableLocalModel", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_mut_ctor);
        let this_v = m.func(f_mut_ctor).unwrap().params[2];
        let s_total = m.sym.intern("total");
        let sn = const_array(&mut m, vec![Const::String(s_total)]);
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: sn,
            },
        );
        let zero = load_num(&mut m, b, 0.0);
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: zero,
                kind: LexEnvKind::Plain,
            },
        );
        let t0 = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let five = load_num(&mut m, b, 5.0);
        let t1 = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: t0,
                rhs: five,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: t1,
                kind: LexEnvKind::Plain,
            },
        );
        let t2 = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let s_ob_sum = m.sym.intern("__ob_sum");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_sum,
                value: t2,
            },
        );
        emit_void(&mut m, b, Op::PopLexEnv);
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // 2. `CallBoundLocalModel`:
    //    `constructor() { const id = IdGen.next(); this.__ob_id = id; this.__ob_key = "k_" + id; }`
    let f_id_ctor = add_fn_in_class(
        &mut m,
        cid,
        "CallBoundLocalModel",
        FunctionKind::Constructor,
    );
    {
        let b = entry_of(&m, f_id_ctor);
        let this_v = m.func(f_id_ctor).unwrap().params[2];
        let id_gen = try_global(&mut m, b, "IdGen");
        let id_val = call_method(&mut m, b, id_gen, "next", vec![]);
        let s_ob_id = m.sym.intern("__ob_id");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_id,
                value: id_val,
            },
        );
        let k_pfx = load_str(&mut m, b, "k_");
        let key_val = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: k_pfx,
                rhs: id_val,
            },
        );
        let s_ob_key = m.sym.intern("__ob_key");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_key,
                value: key_val,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // 3. `SideEffectDeclModel`:
    //    `constructor() { const _ = registerInstance(this); }` (0 params, 0 field stores!)
    let f_reg_ctor = add_fn_in_class(
        &mut m,
        cid,
        "SideEffectDeclModel",
        FunctionKind::Constructor,
    );
    {
        let b = entry_of(&m, f_reg_ctor);
        let this_v = m.func(f_reg_ctor).unwrap().params[2];
        let s_reg_slot = m.sym.intern("_reg");
        let sn = const_array(&mut m, vec![Const::String(s_reg_slot)]);
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: sn,
            },
        );
        let reg_fn = try_global(&mut m, b, "registerInstance");
        let reg_res = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: reg_fn,
                this: None,
                args: vec![this_v],
                kind: CallKind::Direct,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: reg_res,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b, Op::PopLexEnv);
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // 4. `ClosureCaptureModel`:
    //    `constructor(prefix) { this.__ob_fn = () => prefix; }`
    let f_cap_arrow = add_fn_in_class(&mut m, cid, "cap_arrow", FunctionKind::Arrow);
    {
        let b = entry_of(&m, f_cap_arrow);
        let cap_v = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(cap_v) });
    }
    let f_cap_ctor = add_fn_in_class(
        &mut m,
        cid,
        "ClosureCaptureModel",
        FunctionKind::Constructor,
    );
    {
        let prefix_p = add_param(&mut m, f_cap_ctor);
        set_param_names(&mut m, f_cap_ctor, &["prefix"]);
        let b = entry_of(&m, f_cap_ctor);
        let this_v = m.func(f_cap_ctor).unwrap().params[2];
        let s_prefix = m.sym.intern("prefix");
        let sn = const_array(&mut m, vec![Const::String(s_prefix)]);
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: sn,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: prefix_p,
                kind: LexEnvKind::Plain,
            },
        );
        let clos = make_closure(&mut m, b, f_cap_arrow, 0);
        let s_ob_fn = m.sym.intern("__ob_fn");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_fn,
                value: clos,
            },
        );
        emit_void(&mut m, b, Op::PopLexEnv);
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // 5. `CoercionTrapModel`:
    //    `constructor() { const _coerce = extObj + 1; }` (`valueOf`/`toString` trap -> NOT elided!)
    let f_coerce_ctor =
        add_fn_in_class(&mut m, cid, "CoercionTrapModel", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_coerce_ctor);
        let this_v = m.func(f_coerce_ctor).unwrap().params[2];
        let s_slot = m.sym.intern("_coerce");
        let sn = const_array(&mut m, vec![Const::String(s_slot)]);
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: sn,
            },
        );
        let ext_obj = try_global(&mut m, b, "extObj");
        let one = load_num(&mut m, b, 1.0);
        let coerced = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: ext_obj,
                rhs: one,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: coerced,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b, Op::PopLexEnv);
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let dec_obs_v2 = try_global(&mut m, b, "ObservedV2");
        let dec_trace = try_global(&mut m, b, "Trace");
        let s_proto = m.sym.intern("prototype");
        let u = load_undef(&mut m, b);
        let empty_members = m.consts.push_array(Vec::new());
        for (cls_name, ctor_fid, trace_prop) in [
            ("MutableLocalModel", f_mut_ctor, Some("sum")),
            ("CallBoundLocalModel", f_id_ctor, Some("id")),
            ("SideEffectDeclModel", f_reg_ctor, None),
            ("ClosureCaptureModel", f_cap_ctor, Some("fn")),
            ("CoercionTrapModel", f_coerce_ctor, None),
        ] {
            let cls_v = emit_val(
                &mut m,
                b,
                Op::DefineClass(Box::new(DefineClassData {
                    ctor: ctor_fid,
                    heritage: None,
                    members: empty_members,
                    member_attrs: vec![],
                    count: 0,
                })),
            );
            if let Some(tp) = trace_prop {
                let proto = emit_val(
                    &mut m,
                    b,
                    Op::LoadProp {
                        object: cls_v,
                        name: s_proto,
                    },
                );
                emit_tslib_decorate(&mut m, b, &[dec_trace], proto, tp, u);
            }
            let wrapped = emit_val(
                &mut m,
                b,
                Op::Call {
                    callee: dec_obs_v2,
                    this: None,
                    args: vec![cls_v],
                    kind: CallKind::Direct,
                },
            );
            let sym = m.sym.intern(cls_name);
            emit_void(
                &mut m,
                b,
                Op::StoreGlobalRecord {
                    name: sym,
                    value: wrapped,
                    is_const: false,
                },
            );
        }
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;

    // 1. Mutable local `total`: `sum` must NOT hoist `= 0.0`!
    assert!(
        out.contains(
            "@ObservedV2\nclass MutableLocalModel {\n  @Trace sum: any;\n  constructor() {"
        ) && !out.contains("@Trace sum =")
            && out.contains("total = 0.0;")
            && out.contains("this.sum = total;"),
        "mutable local `total` must NOT hoist initial `0` into `@Trace sum`:\n{out}"
    );

    // 2. Call-bound multi-use local `const id = IdGen.next()`: neither `id` nor `key` hoists!
    assert!(
        out.contains("@ObservedV2\nclass CallBoundLocalModel {\n  @Trace id: any;\n  @Trace key: any;\n  constructor() {")
            && !out.contains("@Trace id =")
            && !out.contains("@Trace key =")
            && out.matches(".next()").count() == 1,
        "call-bound multi-use local `IdGen.next()` must stay in constructor without duplicating `.next()` or leaking `id`:\n{out}"
    );

    // 3. Side-effecting local decl `const _reg = registerInstance(this);`: `constructor()` NOT elided!
    assert!(
        out.contains("@ObservedV2\nclass SideEffectDeclModel {")
            && out.contains("registerInstance(this)"),
        "side-effecting local declaration inside 0-param `@ObservedV2` constructor must NOT be elided:\n{out}"
    );

    // 4. Closure capturing `prefix` parameter: `fn` must NOT hoist out of `constructor(prefix)`!
    assert!(
        out.contains(
            "@ObservedV2\nclass ClosureCaptureModel {\n  @Trace fn: any;\n  constructor(prefix) {"
        ) && !out.contains("@Trace fn ="),
        "closure capturing constructor param `prefix` must NOT hoist to class-field scope:\n{out}"
    );

    // 5. Non-primitive binary coercion `extObj + 1`: `constructor()` must NOT be elided!
    assert!(
        out.contains("@ObservedV2\nclass CoercionTrapModel {\n  constructor() {")
            && out.contains("extObj + 1.0"),
        "potential `valueOf`/`toString` coercion `extObj + 1` must NOT be treated as dead pure boilerplate:\n{out}"
    );
}

#[test]
fn v1_plain_ob_field_multi_child_common_wrapper_and_view_child_helper_isolation() {
    let mut m = Module::new();
    let cid = add_record_class(&mut m, "L@bundle:com.demo/entry/ets/pages/P2HardeningPage;");

    // 1. V1 `@Observed class LegacyModel` with plain `this.__ob_custom = 1;`
    let f_obs1_ctor = add_fn_in_class(&mut m, cid, "LegacyModel", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_obs1_ctor);
        let this_v = m.func(f_obs1_ctor).unwrap().params[2];
        let one = load_num(&mut m, b, 1.0);
        let s_ob_custom = m.sym.intern("__ob_custom");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_custom,
                value: one,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // 2. V1 `@Component struct P2Page` with:
    //    - `this.__ob_plain = 2;` (V1 plain user field, not V2 `@Local`)
    //    - `__Common__.create(); __Common__.width(100); Text("a"); Text("b"); __Common__.pop();`
    //    - custom child closure with `const c = new Child(this, { label: "ok" }); ViewPU.create(c); const h = new Helper();`
    let f_page_ctor = add_fn_in_class(&mut m, cid, "P2Page", FunctionKind::Constructor);
    {
        let b = entry_of(&m, f_page_ctor);
        let this_v = m.func(f_page_ctor).unwrap().params[2];
        let two = load_num(&mut m, b, 2.0);
        let s_ob_plain = m.sym.intern("__ob_plain");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_plain,
                value: two,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    let f_common = add_fn_in_class(&mut m, cid, "obs_cm", FunctionKind::Arrow);
    {
        let _ = add_param(&mut m, f_common);
        let _ = add_param(&mut m, f_common);
        let b = entry_of(&m, f_common);
        let cm = try_global(&mut m, b, "__Common__");
        let _ = call_method(&mut m, b, cm, "create", vec![]);
        let w = load_num(&mut m, b, 100.0);
        let _ = call_method(&mut m, b, cm, "width", vec![w]);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_txt_a = add_fn_in_class(&mut m, cid, "obs_ta", FunctionKind::Arrow);
    {
        let _ = add_param(&mut m, f_txt_a);
        let _ = add_param(&mut m, f_txt_a);
        let b = entry_of(&m, f_txt_a);
        let txt = try_global(&mut m, b, "Text");
        let sa = load_str(&mut m, b, "a");
        let _ = call_method(&mut m, b, txt, "create", vec![sa]);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_txt_b = add_fn_in_class(&mut m, cid, "obs_tb", FunctionKind::Arrow);
    {
        let _ = add_param(&mut m, f_txt_b);
        let _ = add_param(&mut m, f_txt_b);
        let b = entry_of(&m, f_txt_b);
        let txt = try_global(&mut m, b, "Text");
        let sb = load_str(&mut m, b, "b");
        let _ = call_method(&mut m, b, txt, "create", vec![sb]);
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let f_child_with_helper = add_fn_in_class(&mut m, cid, "obs_child_helper", FunctionKind::Arrow);
    {
        let _ = add_param(&mut m, f_child_with_helper);
        let _ = add_param(&mut m, f_child_with_helper);
        let b = entry_of(&m, f_child_with_helper);
        let s_c = m.sym.intern("c");
        let s_h = m.sym.intern("h");
        let sn = const_array(&mut m, vec![Const::String(s_c), Const::String(s_h)]);
        let _ = emit_val(
            &mut m,
            b,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 2,
                scope_names: sn,
            },
        );
        let child_cls = try_global(&mut m, b, "ChildView");
        let u = load_undef(&mut m, b);
        let ok_s = load_str(&mut m, b, "ok");
        let props = make_obj(&mut m, b, &[("label", ok_s)]);
        let c_inst = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: child_cls,
                this: None,
                args: vec![u, props],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: c_inst,
                kind: LexEnvKind::Plain,
            },
        );
        let c_read = emit_val(
            &mut m,
            b,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let vpu = try_global(&mut m, b, "ViewPU");
        let _ = call_method(&mut m, b, vpu, "create", vec![c_read]);
        let helper_cls = try_global(&mut m, b, "TrailingHelper");
        let h_inst = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: helper_cls,
                this: None,
                args: vec![],
                kind: CallKind::New,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: h_inst,
                kind: LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, b, Op::PopLexEnv);
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_render = add_fn_in_class(&mut m, cid, "initialRender", FunctionKind::Function);
    {
        let b = entry_of(&m, f_render);
        let this_v = m.func(f_render).unwrap().params[2];
        let cm = try_global(&mut m, b, "__Common__");
        let txt = try_global(&mut m, b, "Text");

        let c_cm = make_closure(&mut m, b, f_common, 2);
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![c_cm, cm],
        );
        let c_ta = make_closure(&mut m, b, f_txt_a, 2);
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![c_ta, txt],
        );
        let _ = call_method(&mut m, b, txt, "pop", vec![]);
        let c_tb = make_closure(&mut m, b, f_txt_b, 2);
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![c_tb, txt],
        );
        let _ = call_method(&mut m, b, txt, "pop", vec![]);
        let _ = call_method(&mut m, b, cm, "pop", vec![]);

        let c_ch = make_closure(&mut m, b, f_child_with_helper, 2);
        let dummy_obj = make_obj(&mut m, b, &[]);
        let _ = call_method(
            &mut m,
            b,
            this_v,
            "observeComponentCreation2",
            vec![c_ch, dummy_obj],
        );

        emit_void(&mut m, b, Op::Return { value: None });
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let dec_obs = try_global(&mut m, b, "Observed");
        let dec_comp = try_global(&mut m, b, "Component");
        let vpu = try_global(&mut m, b, "ViewPU");

        let empty_members = m.consts.push_array(Vec::new());
        let obs_cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_obs1_ctor,
                heritage: None,
                members: empty_members,
                member_attrs: vec![],
                count: 0,
            })),
        );
        let obs_wrapped = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dec_obs,
                this: None,
                args: vec![obs_cls],
                kind: CallKind::Direct,
            },
        );
        let s_lm = m.sym.intern("LegacyModel");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: s_lm,
                value: obs_wrapped,
                is_const: false,
            },
        );

        let s_ren = m.sym.intern("initialRender");
        let items = [Const::String(s_ren), Const::method_ref(f_render)].map(|c| m.consts.intern(c));
        let page_members = m.consts.push_array(items);
        let page_cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_page_ctor,
                heritage: Some(vpu),
                members: page_members,
                member_attrs: vec![],
                count: 1,
            })),
        );
        let page_wrapped = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dec_comp,
                this: None,
                args: vec![page_cls],
                kind: CallKind::Direct,
            },
        );
        let s_p2 = m.sym.intern("P2Page");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: s_p2,
                value: page_wrapped,
                is_const: false,
            },
        );

        emit_void(&mut m, b, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;

    assert!(
        out.contains("@Observed\nclass LegacyModel {\n  __ob_custom = 1.0;\n}")
            && !out.contains("@Local custom")
            && !out.contains("@Trace custom"),
        "V1 `@Observed` class must preserve user plain `__ob_custom` field instead of V2 `@Local`/`@Trace`:\n{out}"
    );
    assert!(
        out.contains("@Component\nstruct P2Page {\n  __ob_plain = 2.0;")
            && !out.contains("@Local plain"),
        "V1 `@Component` struct must preserve user plain `__ob_plain` field instead of V2 `@Local`:\n{out}"
    );
    assert!(
        !out.contains("__Common__(")
            && out.contains("/* __Common__.width(100.0) */")
            && out.contains("Text(\"a\")")
            && out.contains("Text(\"b\")"),
        "multi-child `__Common__` wrapper must splice children with comment without emitting invalid `__Common__() {{ ... }}`:\n{out}"
    );
    assert!(
        out.contains("ChildView({ label: \"ok\" })") && !out.contains("TrailingHelper"),
        "`extract_view_child_from_body` must keep `ChildView` and ignore trailing `new TrailingHelper()`:\n{out}"
    );
}

#[test]
fn observed_v2_ctor_this_escape_getter_read_and_prior_hoisted_prop_read() {
    use erek_ir::op::MemberAttrs;

    let mut m = Module::new();
    let cid = add_record_class(
        &mut m,
        "L@bundle:com.demo/entry/ets/model/ThisEscapeAndGetter;",
    );

    // 1. `ThisEscapeModel`:
    //    `constructor(name) { this.__ob_name = name; this.__ob_ctrl = new Controller(this); }`
    let f_esc_ctor = add_fn_in_class(&mut m, cid, "ThisEscapeModel", FunctionKind::Constructor);
    {
        let name_p = add_param(&mut m, f_esc_ctor);
        set_param_names(&mut m, f_esc_ctor, &["name"]);
        let b = entry_of(&m, f_esc_ctor);
        let this_v = m.func(f_esc_ctor).unwrap().params[2];
        let s_ob_name = m.sym.intern("__ob_name");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_name,
                value: name_p,
            },
        );
        let ctrl_cls = try_global(&mut m, b, "Controller");
        let ctrl_inst = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: ctrl_cls,
                this: None,
                args: vec![this_v],
                kind: CallKind::New,
            },
        );
        let s_ob_ctrl = m.sym.intern("__ob_ctrl");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_ctrl,
                value: ctrl_inst,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // 2. `GetterReadModel`:
    //    `get fullName() { return this.__ob_name; }`
    //    `constructor(name) { this.__ob_name = name; this.__ob_label = this.fullName; }`
    let f_get_full_name = add_fn_in_class(&mut m, cid, "fullName", FunctionKind::Getter);
    {
        let b = entry_of(&m, f_get_full_name);
        let this_v = m.func(f_get_full_name).unwrap().params[2];
        let s_ob_name = m.sym.intern("__ob_name");
        let nv = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s_ob_name,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(nv) });
    }
    let f_get_ctor = add_fn_in_class(&mut m, cid, "GetterReadModel", FunctionKind::Constructor);
    {
        let name_p = add_param(&mut m, f_get_ctor);
        set_param_names(&mut m, f_get_ctor, &["name"]);
        let b = entry_of(&m, f_get_ctor);
        let this_v = m.func(f_get_ctor).unwrap().params[2];
        let s_ob_name = m.sym.intern("__ob_name");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_name,
                value: name_p,
            },
        );
        let s_full = m.sym.intern("fullName");
        let full_v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s_full,
            },
        );
        let s_ob_label = m.sym.intern("__ob_label");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_label,
                value: full_v,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    // 3. `PriorHoistedReadModel`:
    //    `constructor(name) { this.__ob_base = 10; this.__ob_name = name; this.__ob_derived = this.__ob_base + 1; }`
    let f_prior_ctor = add_fn_in_class(
        &mut m,
        cid,
        "PriorHoistedReadModel",
        FunctionKind::Constructor,
    );
    {
        let name_p = add_param(&mut m, f_prior_ctor);
        set_param_names(&mut m, f_prior_ctor, &["name"]);
        let b = entry_of(&m, f_prior_ctor);
        let this_v = m.func(f_prior_ctor).unwrap().params[2];
        let ten = load_num(&mut m, b, 10.0);
        let s_ob_base = m.sym.intern("__ob_base");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_base,
                value: ten,
            },
        );
        let s_ob_name = m.sym.intern("__ob_name");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_name,
                value: name_p,
            },
        );
        let base_v = emit_val(
            &mut m,
            b,
            Op::LoadProp {
                object: this_v,
                name: s_ob_base,
            },
        );
        let one = load_num(&mut m, b, 1.0);
        let derived_v = emit_val(
            &mut m,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: base_v,
                rhs: one,
            },
        );
        let s_ob_derived = m.sym.intern("__ob_derived");
        emit_void(
            &mut m,
            b,
            Op::StoreProp {
                object: this_v,
                name: s_ob_derived,
                value: derived_v,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(this_v),
            },
        );
    }

    let f_main = add_fn_in_class(&mut m, cid, "func_main_0", FunctionKind::Function);
    {
        let b = entry_of(&m, f_main);
        let dec_obs_v2 = try_global(&mut m, b, "ObservedV2");
        let empty_members = m.consts.push_array(Vec::new());

        let esc_cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_esc_ctor,
                heritage: None,
                members: empty_members,
                member_attrs: vec![],
                count: 0,
            })),
        );
        let esc_w = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dec_obs_v2,
                this: None,
                args: vec![esc_cls],
                kind: CallKind::Direct,
            },
        );
        let s_esc = m.sym.intern("ThisEscapeModel");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: s_esc,
                value: esc_w,
                is_const: false,
            },
        );

        let s_full = m.sym.intern("fullName");
        let get_members = const_array(
            &mut m,
            vec![Const::String(s_full), Const::method_ref(f_get_full_name)],
        );
        let get_cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_get_ctor,
                heritage: None,
                members: get_members,
                member_attrs: vec![MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Getter,
                }],
                count: 1,
            })),
        );
        let get_w = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dec_obs_v2,
                this: None,
                args: vec![get_cls],
                kind: CallKind::Direct,
            },
        );
        let s_get = m.sym.intern("GetterReadModel");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: s_get,
                value: get_w,
                is_const: false,
            },
        );

        let prior_cls = emit_val(
            &mut m,
            b,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_prior_ctor,
                heritage: None,
                members: empty_members,
                member_attrs: vec![],
                count: 0,
            })),
        );
        let prior_w = emit_val(
            &mut m,
            b,
            Op::Call {
                callee: dec_obs_v2,
                this: None,
                args: vec![prior_cls],
                kind: CallKind::Direct,
            },
        );
        let s_prior = m.sym.intern("PriorHoistedReadModel");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: s_prior,
                value: prior_w,
                is_const: false,
            },
        );

        emit_void(&mut m, b, Op::Return { value: None });
    }

    let out = decompile_module(&m, &arkui_emit_options()).text;

    // 1. `new Controller(this)` after unhoisted `this.name = name` must NOT hoist!
    assert!(
        out.contains(
            "@ObservedV2\nclass ThisEscapeModel {\n  @Trace name: any;\n  @Trace ctrl: any;\n  constructor(name) {\n    this.name = name;\n    const Controller$1 = Controller;\n    this.ctrl = new Controller$1(this);\n  }"
        ) && !out.contains("@Trace ctrl ="),
        "`new Controller(this)` after unhoisted `this.name = name` must stay in `constructor(name)` in order:\n{out}"
    );

    // 2. Getter read `this.fullName` after unhoisted `this.name = name` must NOT hoist!
    assert!(
        out.contains(
            "@ObservedV2\nclass GetterReadModel {\n  @Trace name: any;\n  @Trace label: any;\n  constructor(name) {"
        ) && !out.contains("@Trace label =")
            && out.contains("this.name = name;")
            && out.contains("this.label = ")
            && out.contains("get fullName()"),
        "getter read `this.fullName` after unhoisted `this.name = name` must NOT hoist above `this.name = name`:\n{out}"
    );

    // 3. Reading already-hoisted `this.base` (`base = 10`) after unhoisted `this.name = name` DOES hoist!
    assert!(
        out.contains(
            "@ObservedV2\nclass PriorHoistedReadModel {\n  @Trace base = 10.0;\n  @Trace name: any;\n  @Trace derived = this.base + 1.0;\n  constructor(name) {\n    this.name = name;\n  }"
        ),
        "reading already-hoisted `this.base` must hoist `@Trace derived = this.base + 1.0;` while keeping `this.name = name;` in `constructor(name)`:\n{out}"
    );
}
