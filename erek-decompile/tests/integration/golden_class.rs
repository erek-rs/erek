//! B2 golden tests (d-P6): the class member-buffer attribute payloads
//! (`MemberAttrs` — static/instance placement + the buffer-tag kind)
//! drive class-body reconstruction, and the es2abc instance-initializer
//! lowering folds back into `#field = <const>;` class-field
//! declarations.
//!
//! Vendor grounding (arkcompiler_ets_runtime-master,
//! `ecmascript/jspandafile/class_info_extractor.cpp:36-42,78`): the
//! buffer's trailing i32 is the non-static member count; pairs
//! at-or-past it install on the class object (static).

use crate::common;
use erek_decompile::emit::{EmitOptions, decompile_module};
use erek_ir::module::{FunctionKind, Modifiers};
use erek_ir::op::MemberAttrs;
use erek_ir::{Const, Op};

use common::*;

/// Decompile and strip the two-line header comment.
fn decompiled(m: &erek_ir::Module) -> String {
    let d = decompile_module(m, &EmitOptions::default());
    let mut lines: Vec<&str> = d.text.lines().collect();
    assert!(lines.len() >= 2, "header missing:\n{}", d.text);
    let mut out = lines.split_off(2).join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    out
}

/// A three-slot es2abc-shaped function (STATIC; params =
/// [func][new.target][this]) returning its this-role slot.
fn add_es2abc_fn(m: &mut erek_ir::Module, name: &str, kind: FunctionKind) -> erek_ir::FuncId {
    let f = add_func_kind(m, name, kind);
    m.func_mut(f).unwrap().modifiers = Modifiers::STATIC;
    let b = entry_of(m, f);
    add_param(m, f); // func
    add_param(m, f); // new.target
    let this = add_param(m, f); // this
    emit_void(m, b, Op::Return { value: Some(this) });
    f
}

/// b01 — static/instance placement from MemberAttrs: the member past
/// the buffer's nonStaticNum boundary prints with the `static` prefix.
#[test]
fn b01_static_method_placement() {
    let mut m = mk_module();
    let ctor = add_func_kind(&mut m, "A", FunctionKind::Constructor);
    {
        let b = entry_of(&m, ctor);
        let this = add_param(&mut m, ctor);
        emit_void(&mut m, b, Op::Return { value: Some(this) });
    }
    let method = add_func_kind(&mut m, "move", FunctionKind::Function);
    {
        let b = entry_of(&m, method);
        let this = add_param(&mut m, method);
        emit_void(&mut m, b, Op::Return { value: Some(this) });
    }
    let statik = add_func_kind(&mut m, "has", FunctionKind::Function);
    {
        let b = entry_of(&m, statik);
        let this = add_param(&mut m, statik);
        emit_void(&mut m, b, Op::Return { value: Some(this) });
    }
    let f = add_func_named(&mut m, "f");
    let b = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let move_sym = intern(&mut m, "move");
    let has_sym = intern(&mut m, "has");
    // { string:"move", method, affiliate, string:"has", method,
    //   affiliate, i32:1 } — one instance member (move), one static
    // (has).
    let members = const_array(
        &mut m,
        vec![
            Const::String(move_sym),
            Const::method_ref(method),
            Const::number(0.0),
            Const::String(has_sym),
            Const::method_ref(statik),
            Const::number(1.0),
            Const::number(1.0),
        ],
    );
    let cls = emit(
        &mut m,
        b,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor,
            heritage: None,
            members,
            member_attrs: vec![
                MemberAttrs {
                    is_static: false,
                    kind: FunctionKind::Function,
                },
                MemberAttrs {
                    is_static: true,
                    kind: FunctionKind::Function,
                },
            ],
            count: 0,
        })),
    );
    emit_void(&mut m, b, Op::Return { value: Some(cls) });

    let got = decompiled(&m);
    let want = r#"function f() {
  class A {
    constructor() {
      return this;
    }
    move() {
      return this;
    }
    static has() {
      return this;
    }
    /* 3 member-buffer metadata entries skipped (name/method pairs consumed; numeric payloads are runtime metadata) */
  }
  return A;
}
"#;
    assert_eq!(got, want);
}

/// b02 — the buffer-tag kind wins over the lifted FunctionData kind:
/// a member whose buffer entry carries the GETTER tag prints `get x()`.
#[test]
fn b02_getter_kind_from_buffer_tag() {
    let mut m = mk_module();
    let ctor = add_func_kind(&mut m, "A", FunctionKind::Constructor);
    {
        let b = entry_of(&m, ctor);
        let this = add_param(&mut m, ctor);
        emit_void(&mut m, b, Op::Return { value: Some(this) });
    }
    // The FunctionData kind is a plain Function — the BUFFER's getter
    // tag (the MemberAttrs projection) is the placement truth.
    let getter = add_func_kind(&mut m, "x", FunctionKind::Function);
    {
        let b = entry_of(&m, getter);
        let _this = add_param(&mut m, getter);
        let one = load_number(&mut m, b, 1.0);
        emit_void(&mut m, b, Op::Return { value: Some(one) });
    }
    let f = add_func_named(&mut m, "f");
    let b = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let x_sym = intern(&mut m, "x");
    let members = const_array(
        &mut m,
        vec![
            Const::String(x_sym),
            Const::method_ref(getter),
            Const::number(0.0),
            Const::number(1.0),
        ],
    );
    let cls = emit(
        &mut m,
        b,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor,
            heritage: None,
            members,
            member_attrs: vec![MemberAttrs {
                is_static: false,
                kind: FunctionKind::Getter,
            }],
            count: 0,
        })),
    );
    emit_void(&mut m, b, Op::Return { value: Some(cls) });

    let got = decompiled(&m);
    let want = r#"function f() {
  class A {
    constructor() {
      return this;
    }
    get x() {
      return 1.0;
    }
    /* 2 member-buffer metadata entries skipped (name/method pairs consumed; numeric payloads are runtime metadata) */
  }
  return A;
}
"#;
    assert_eq!(got, want);
}

/// b03 — the es2abc instance-initializer fold: a ctor invoking (via the
/// lexical environment) an initializer that is only constant
/// `DefinePrivate` definitions folds to `#field = <const>;`
/// declarations, and the ctor's call is elided (JS class fields
/// initialize at construction — when the ctor ran the initializer).
#[test]
fn b03_instance_initializer_class_field_fold() {
    let mut m = mk_module();
    // The initializer: `this.#p0_0 = 4.0; return;` (es2abc shape).
    let init = add_func_kind(&mut m, "instance_initializer", FunctionKind::Function);
    m.func_mut(init).unwrap().modifiers = Modifiers::STATIC;
    {
        let b = entry_of(&m, init);
        add_param(&mut m, init); // func
        add_param(&mut m, init); // new.target
        let this = add_param(&mut m, init); // this
        let four = load_number(&mut m, b, 4.0);
        emit_void(
            &mut m,
            b,
            Op::DefinePrivate {
                level: 0,
                slot: 0,
                obj: this,
                value: four,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }
    // The ctor: `v0_1.call(this); return this;` (the callinit shape).
    let ctor = add_func_kind(&mut m, "A", FunctionKind::Constructor);
    m.func_mut(ctor).unwrap().modifiers = Modifiers::STATIC;
    {
        let b = entry_of(&m, ctor);
        add_param(&mut m, ctor); // func
        add_param(&mut m, ctor); // new.target
        let this = add_param(&mut m, ctor); // this
        let callee = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let _unused = emit(
            &mut m,
            b,
            Op::Call {
                callee,
                this: Some(this),
                args: vec![],
                kind: erek_ir::op::CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(this) });
    }
    // The parent: wire the initializer into the lexenv slot and define
    // the class.
    let f = add_func_named(&mut m, "f");
    let b = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let df = emit(
        &mut m,
        b,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: init,
            captures: vec![],
            length: 0,
        },
    );
    let closure = emit(&mut m, b, Op::AllocClosure { func: df });
    emit_void(
        &mut m,
        b,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 1,
            value: closure,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let members = const_array(&mut m, vec![Const::number(0.0)]);
    let cls = emit(
        &mut m,
        b,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor,
            heritage: None,
            members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    emit_void(&mut m, b, Op::Return { value: Some(cls) });

    let got = decompiled(&m);
    // The class body carries the folded field declaration; the ctor's
    // initializer call is an elided comment, never a call.
    assert!(
        got.contains("#p0_0 = 4.0; /* es2abc instance-initializer fold */"),
        "folded field declaration:\n{got}"
    );
    assert!(
        got.contains("elided Call: instance-initializer call"),
        "the ctor call elided:\n{got}"
    );
    assert!(
        !got.contains(".call(this)"),
        "no residual initializer call:\n{got}"
    );
    // The class body must NOT declare the bare `#p0_0;` too (a
    // duplicate private declaration is a SyntaxError).
    let class_body = got.split("class A").nth(1).expect("class A");
    let class_body = class_body.split('}').next().unwrap();
    assert!(
        !class_body.contains("#p0_0;\n"),
        "no duplicate bare declaration:\n{class_body}"
    );
}

/// b04 — a private brand read by a member but never initialized keeps
/// the bare `#name;` declaration (no fold without the exact pattern).
#[test]
fn b04_private_brand_bare_declaration_without_fold() {
    let mut m = mk_module();
    let ctor = add_es2abc_fn(&mut m, "A", FunctionKind::Constructor);
    let _ = ctor;
    // `has(o) { return #p0_0 in o; }` — brand test, no initializer.
    let has = add_func_kind(&mut m, "has", FunctionKind::Function);
    m.func_mut(has).unwrap().modifiers = Modifiers::STATIC;
    let obj;
    {
        let b = entry_of(&m, has);
        add_param(&mut m, has); // func
        add_param(&mut m, has); // new.target
        let _this = add_param(&mut m, has); // this
        obj = add_param(&mut m, has); // o
        let t = emit(
            &mut m,
            b,
            Op::TestPrivate {
                level: 0,
                slot: 0,
                obj,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(t) });
    }
    let f = add_func_named(&mut m, "f");
    let b = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let has_sym = intern(&mut m, "has");
    let members = const_array(
        &mut m,
        vec![
            Const::String(has_sym),
            Const::method_ref(has),
            Const::number(1.0),
            Const::number(0.0),
        ],
    );
    let cls = emit(
        &mut m,
        b,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor,
            heritage: None,
            members,
            member_attrs: vec![MemberAttrs {
                is_static: true,
                kind: FunctionKind::Function,
            }],
            count: 0,
        })),
    );
    emit_void(&mut m, b, Op::Return { value: Some(cls) });

    let got = decompiled(&m);
    assert!(got.contains("#p0_0;"), "bare brand declaration:\n{got}");
    assert!(
        got.contains("static has(p3)"),
        "static placement + the formal:\n{got}"
    );
    assert!(
        got.contains("#p0_0 in p3"),
        "the brand test in class context:\n{got}"
    );
}

#[test]
fn sendable_class_directive_static_block_ldsendableclass_and_concurrent() {
    let mut m = mk_module();
    let ctor = add_func_kind(&mut m, "#~@0=#SendWorker", FunctionKind::Constructor);
    m.func_mut(ctor).unwrap().modifiers = Modifiers::STATIC | Modifiers::SENDABLE;
    {
        let b = entry_of(&m, ctor);
        add_param(&mut m, ctor); // func
        add_param(&mut m, ctor); // new.target
        let this = add_param(&mut m, ctor); // this
        emit_void(&mut m, b, Op::Return { value: Some(this) });
    }

    let run_fn = add_func_kind(&mut m, "#~@0>#run", FunctionKind::Function);
    m.func_mut(run_fn).unwrap().modifiers = Modifiers::STATIC | Modifiers::SENDABLE;
    {
        let b = entry_of(&m, run_fn);
        add_param(&mut m, run_fn);
        add_param(&mut m, run_fn);
        add_param(&mut m, run_fn);
        let cls_ref = emit(
            &mut m,
            b,
            Op::LoadModuleVar {
                index: 0,
                kind: erek_ir::op::ModuleVarKind::SendableClass,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::Return {
                value: Some(cls_ref),
            },
        );
    }

    let static_init = add_func_kind(&mut m, "#~@0>#static_initializer", FunctionKind::Function);
    m.func_mut(static_init).unwrap().modifiers = Modifiers::STATIC;
    {
        let b = entry_of(&m, static_init);
        add_param(&mut m, static_init);
        add_param(&mut m, static_init);
        let _this = add_param(&mut m, static_init);
        let tag_sym = intern(&mut m, "SENDABLE_READY");
        let seven = load_number(&mut m, b, 7.0);
        emit_void(
            &mut m,
            b,
            Op::StoreGlobal {
                name: tag_sym,
                value: seven,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let conc_fn = add_func_named(&mut m, "#*#workerTask");
    m.func_mut(conc_fn).unwrap().modifiers = Modifiers::STATIC | Modifiers::CONCURRENT;
    {
        let b = entry_of(&m, conc_fn);
        add_param(&mut m, conc_fn);
        add_param(&mut m, conc_fn);
        add_param(&mut m, conc_fn);
        let nine = load_number(&mut m, b, 9.0);
        emit_void(&mut m, b, Op::Return { value: Some(nine) });
    }

    let f = add_func_named(&mut m, "f");
    let b = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let run_sym = intern(&mut m, "run");
    let members = const_array(
        &mut m,
        vec![
            Const::String(run_sym),
            Const::method_ref(run_fn),
            Const::MethodAffiliate(0),
            Const::Int32(1),
        ],
    );
    let cls = emit(
        &mut m,
        b,
        Op::DefineSendableClass(Box::new(erek_ir::DefineClassData {
            ctor,
            heritage: None,
            members,
            member_attrs: vec![MemberAttrs {
                is_static: false,
                kind: FunctionKind::Function,
            }],
            count: 0,
        })),
    );
    let sinit_clos = emit(
        &mut m,
        b,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: static_init,
            captures: Vec::new(),
            length: 0,
        },
    );
    let _ = emit(
        &mut m,
        b,
        Op::Call {
            callee: sinit_clos,
            this: Some(cls),
            args: Vec::new(),
            kind: erek_ir::op::CallKind::Dynamic,
        },
    );
    let conc_clos = emit(
        &mut m,
        b,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: conc_fn,
            captures: Vec::new(),
            length: 0,
        },
    );
    let g_conc = intern(&mut m, "task");
    emit_void(
        &mut m,
        b,
        Op::StoreGlobal {
            name: g_conc,
            value: conc_clos,
        },
    );
    emit_void(&mut m, b, Op::Return { value: Some(cls) });

    assert!(erek_ir::verify_module(&m).is_ok());
    let res = decompile_module(&m, &EmitOptions::default());
    assert!(
        res.stats.fallback_comments.is_empty(),
        "sendable class must emit zero fallbacks: {:?}\n{}",
        res.stats.fallback_comments,
        res.text
    );
    assert!(
        res.text.contains("class SendWorker")
            && res.text.contains("\"use sendable\";")
            && res.text.contains("return SendWorker;")
            && res
                .text
                .contains("static {\n      SENDABLE_READY = 7.0;\n    }")
            && res.text.contains("function workerTask()")
            && res.text.contains("\"use concurrent\";"),
        "expected sendable class, static block, LoadSendableClass, and concurrent directive:\n{}",
        res.text
    );
}

#[test]
fn default_derived_ctor_elision_shared_slot_instance_init_and_private_methods() {
    let mut m = mk_module();

    // 1. Default derived ctor (`SuperForwardAllArgs` + `ThrowIfSuperNotCalled`) elides `constructor`.
    let derived_ctor = add_func_kind(&mut m, "#~@0=#Derived", FunctionKind::Constructor);
    m.func_mut(derived_ctor).unwrap().modifiers = Modifiers::STATIC;
    {
        let b = entry_of(&m, derived_ctor);
        let fn_obj = add_param(&mut m, derived_ctor);
        add_param(&mut m, derived_ctor);
        add_param(&mut m, derived_ctor);
        let dummy_arg = add_param(&mut m, derived_ctor);
        let sup = emit(
            &mut m,
            b,
            Op::Call {
                callee: fn_obj,
                this: None,
                args: vec![dummy_arg],
                kind: erek_ir::op::CallKind::SuperForwardAllArgs,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::ThrowIfSuperNotCalled {
                value: sup,
                kind: erek_ir::op::SuperCheck::NotCalled,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(sup) });
    }

    // 2. Two classes sharing lexenv slot `(0, 1)` for `#instance_initializer`
    //    (second class also has a non-const initializer + `CreatePrivateNames` private method).
    let init1 = add_func_kind(&mut m, "#~@1>#instance_initializer", FunctionKind::Function);
    m.func_mut(init1).unwrap().modifiers = Modifiers::STATIC;
    {
        let b = entry_of(&m, init1);
        add_param(&mut m, init1);
        add_param(&mut m, init1);
        let this = add_param(&mut m, init1);
        let ten = load_number(&mut m, b, 10.0);
        emit_void(
            &mut m,
            b,
            Op::DefinePrivate {
                level: 0,
                slot: 0,
                obj: this,
                value: ten,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let ctor1 = add_func_kind(&mut m, "#~@1=#FirstBox", FunctionKind::Constructor);
    m.func_mut(ctor1).unwrap().modifiers = Modifiers::STATIC;
    {
        let b = entry_of(&m, ctor1);
        add_param(&mut m, ctor1);
        add_param(&mut m, ctor1);
        let this = add_param(&mut m, ctor1);
        let callee = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee,
                this: Some(this),
                args: Vec::new(),
                kind: erek_ir::op::CallKind::ClassInit,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(this) });
    }

    let init2 = add_func_kind(&mut m, "#~@2>#instance_initializer", FunctionKind::Function);
    m.func_mut(init2).unwrap().modifiers = Modifiers::STATIC;
    {
        let b = entry_of(&m, init2);
        add_param(&mut m, init2);
        add_param(&mut m, init2);
        let this = add_param(&mut m, init2);
        let dyn_sym = intern(&mut m, "seed");
        let dyn_val = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: dyn_sym,
                default: None,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::DefinePrivate {
                level: 0,
                slot: 0,
                obj: this,
                value: dyn_val,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }
    let priv_method = add_func_kind(&mut m, "#~@2>#", FunctionKind::Function);
    m.func_mut(priv_method).unwrap().modifiers = Modifiers::STATIC;
    {
        let b = entry_of(&m, priv_method);
        add_param(&mut m, priv_method);
        add_param(&mut m, priv_method);
        let this = add_param(&mut m, priv_method);
        let v = emit(
            &mut m,
            b,
            Op::LoadPrivate {
                level: 0,
                slot: 0,
                obj: this,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(v) });
    }
    let pub_reader = add_func_kind(&mut m, "#~@2>#read", FunctionKind::Function);
    m.func_mut(pub_reader).unwrap().modifiers = Modifiers::STATIC;
    {
        let b = entry_of(&m, pub_reader);
        add_param(&mut m, pub_reader);
        add_param(&mut m, pub_reader);
        let this = add_param(&mut m, pub_reader);
        let pm = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 2,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let res = emit(
            &mut m,
            b,
            Op::Call {
                callee: pm,
                this: Some(this),
                args: Vec::new(),
                kind: erek_ir::op::CallKind::Dynamic,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(res) });
    }
    let ctor2 = add_func_kind(&mut m, "#~@2=#SecondBox", FunctionKind::Constructor);
    m.func_mut(ctor2).unwrap().modifiers = Modifiers::STATIC;
    {
        let b = entry_of(&m, ctor2);
        add_param(&mut m, ctor2);
        add_param(&mut m, ctor2);
        let this = add_param(&mut m, ctor2);
        let callee = emit(
            &mut m,
            b,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 1,
                kind: erek_ir::LexEnvKind::Plain,
            },
        );
        let _ = emit(
            &mut m,
            b,
            Op::Call {
                callee,
                this: Some(this),
                args: Vec::new(),
                kind: erek_ir::op::CallKind::ClassInit,
            },
        );
        emit_void(&mut m, b, Op::Return { value: Some(this) });
    }

    let f = add_func_named(&mut m, "f");
    let b = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let obj_sym = intern(&mut m, "Object");
    let base_cls = emit(
        &mut m,
        b,
        Op::TryGetGlobal {
            name: obj_sym,
            default: None,
        },
    );
    let empty_members = const_array(&mut m, vec![Const::Int32(0)]);
    let derived = emit(
        &mut m,
        b,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: derived_ctor,
            heritage: Some(base_cls),
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let g_d = intern(&mut m, "D");
    emit_void(
        &mut m,
        b,
        Op::StoreGlobal {
            name: g_d,
            value: derived,
        },
    );

    let _env1 = emit(
        &mut m,
        b,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 2,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let cls1 = emit(
        &mut m,
        b,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: ctor1,
            heritage: None,
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let ic1 = emit(
        &mut m,
        b,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: init1,
            captures: Vec::new(),
            length: 0,
        },
    );
    emit_void(
        &mut m,
        b,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 1,
            value: ic1,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    emit_void(&mut m, b, Op::PopLexEnv);

    let _env2 = emit(
        &mut m,
        b,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 3,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let read_sym = intern(&mut m, "read");
    let members2 = const_array(
        &mut m,
        vec![
            Const::String(read_sym),
            Const::method_ref(pub_reader),
            Const::MethodAffiliate(0),
            Const::Int32(1),
        ],
    );
    let cls2 = emit(
        &mut m,
        b,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor: ctor2,
            heritage: None,
            members: members2,
            member_attrs: vec![MemberAttrs {
                is_static: false,
                kind: FunctionKind::Function,
            }],
            count: 0,
        })),
    );
    let ic2 = emit(
        &mut m,
        b,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: init2,
            captures: Vec::new(),
            length: 0,
        },
    );
    emit_void(
        &mut m,
        b,
        Op::PutLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 1,
            value: ic2,
            kind: erek_ir::LexEnvKind::Plain,
        },
    );
    let priv_arr = const_array(
        &mut m,
        vec![
            Const::method_ref(priv_method),
            Const::MethodAffiliate(0),
            Const::Int32(1),
        ],
    );
    emit_void(
        &mut m,
        b,
        Op::CreatePrivateNames {
            count: 2,
            names: priv_arr,
        },
    );
    emit_void(&mut m, b, Op::PopLexEnv);
    let g_c1 = intern(&mut m, "B1");
    emit_void(
        &mut m,
        b,
        Op::StoreGlobal {
            name: g_c1,
            value: cls1,
        },
    );
    emit_void(&mut m, b, Op::Return { value: Some(cls2) });

    assert!(erek_ir::verify_module(&m).is_ok());
    let res = decompile_module(&m, &EmitOptions::default());
    assert!(
        res.stats.fallback_comments.is_empty(),
        "expected zero fallbacks (no out-of-class private store/load): {:?}\n{}",
        res.stats.fallback_comments,
        res.text
    );
    assert!(
        !res.text.contains("super(...arguments)"),
        "default derived constructor must be elided:\n{}",
        res.text
    );
    assert!(
        res.text.contains("this.#p0_0 = 10.0;")
            && res
                .text
                .contains("const seed$1 = seed;\n        this.#p0_0 = seed$1;")
            && res.text.contains("return this.#p0_0;"),
        "both shared-slot instance initializers and CreatePrivateNames method must emit inside class bodies:\n{}",
        res.text
    );
}

#[test]
fn class_tail_computed_methods_and_accessors_fold_into_class_body() {
    let mut m = mk_module();
    let ctor = add_es2abc_fn(&mut m, "#~@0=#Widget", FunctionKind::Constructor);
    let comp_m = add_func_kind(&mut m, "#~@0>#^1", FunctionKind::Function);
    m.func_mut(comp_m).unwrap().modifiers = Modifiers::STATIC;
    {
        let b = entry_of(&m, comp_m);
        add_param(&mut m, comp_m);
        add_param(&mut m, comp_m);
        add_param(&mut m, comp_m);
        let v = load_number(&mut m, b, 11.0);
        emit_void(&mut m, b, Op::Return { value: Some(v) });
    }
    let get_m = add_func_kind(&mut m, "#~@0<#label", FunctionKind::Getter);
    m.func_mut(get_m).unwrap().modifiers = Modifiers::STATIC;
    {
        let b = entry_of(&m, get_m);
        add_param(&mut m, get_m);
        add_param(&mut m, get_m);
        add_param(&mut m, get_m);
        let s = intern(&mut m, "ok");
        let v = load_const(&mut m, b, Const::String(s));
        emit_void(&mut m, b, Op::Return { value: Some(v) });
    }

    let f = add_func_named(&mut m, "f");
    let b = entry_of(&m, f);
    let _this = add_param(&mut m, f);
    let dyn_key = add_param(&mut m, f);
    let empty_members = const_array(&mut m, vec![Const::Int32(0)]);
    let cls = emit(
        &mut m,
        b,
        Op::DefineClass(Box::new(erek_ir::DefineClassData {
            ctor,
            heritage: None,
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let proto_sym = intern(&mut m, "prototype");
    let proto = emit(
        &mut m,
        b,
        Op::LoadProp {
            object: cls,
            name: proto_sym,
        },
    );
    let comp_clos = emit(
        &mut m,
        b,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: comp_m,
            captures: Vec::new(),
            length: 0,
        },
    );
    emit_void(
        &mut m,
        b,
        Op::StoreOwnPropDyn {
            object: proto,
            key: dyn_key,
            value: comp_clos,
            kind: erek_ir::op::OwnStoreKind::OwnPropWithNameSet,
        },
    );
    let get_clos = emit(
        &mut m,
        b,
        Op::DefineFunc {
            env: erek_ir::EnvBase::Current,
            body: get_m,
            captures: Vec::new(),
            length: 0,
        },
    );
    let label_sym = intern(&mut m, "label");
    let label_key = load_const(&mut m, b, Const::String(label_sym));
    let undef = load_const(&mut m, b, Const::Undefined);
    let set_name_false = load_const(&mut m, b, Const::Bool(false));
    let _ = emit(
        &mut m,
        b,
        Op::DefineGetterSetterByValue {
            obj: cls,
            key: label_key,
            getter: get_clos,
            setter: undef,
            set_name: set_name_false,
        },
    );
    emit_void(&mut m, b, Op::Return { value: Some(cls) });

    assert!(erek_ir::verify_module(&m).is_ok());
    let got = decompiled(&m);
    assert!(
        got.contains("[p1]()") && got.contains("static get label()"),
        "computed prototype method and static getter must fold into non-enumerable class syntax:\n{got}"
    );
    assert!(
        !got.contains(".prototype["),
        "must not emit enumerable `Widget.prototype[p1] = ...`:\n{got}"
    );
}
