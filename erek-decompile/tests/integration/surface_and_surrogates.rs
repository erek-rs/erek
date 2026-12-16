//! Pure in-memory L1 syntactic surface, lone-surrogate / BMP PUA string fidelity,
//! script entry `this` binding, and guard/coercion emission pins.

use crate::common::*;
use erek_decompile::consts::{render_mutf8_string, render_pool_string, render_sym_string};
use erek_decompile::emit::{EmitOptions, decompile_module};
use erek_ir::consts::Const;
use erek_ir::module::{FunctionKind, Module};
use erek_ir::op::{BinOp, DefineClassData, Op, UnOp};
use erek_ir::verify_module;

fn assert_verified_and_deterministic(m: &Module, opts: &EmitOptions) -> String {
    let report = verify_module(m);
    assert!(
        report.errors.is_empty(),
        "synthetic IR must pass verify_module: {:?}",
        report.errors
    );
    let d1 = decompile_module(m, opts);
    let d2 = decompile_module(m, opts);
    assert_eq!(d1.text, d2.text, "decompile_module must be deterministic");
    assert_eq!(d1.stats, d2.stats, "DecompileStats must be deterministic");
    d1.text
}

#[test]
fn render_mutf8_pool_and_sym_lone_surrogates_nul_and_pua() {
    // Lone low and high surrogates escape as `\uXXXX` (never U+FFFD).
    assert_eq!(render_mutf8_string(&[0xED, 0xBC, 0x86]), "\"\\uDF06\"");
    assert_eq!(render_mutf8_string(&[0xED, 0xA0, 0xB4]), "\"\\uD834\"");

    // Interleaved ASCII + lone surrogates.
    assert_eq!(
        render_mutf8_string(&[0x61, 0xED, 0xA0, 0x81, 0x62, 0xED, 0xA0, 0x81]),
        "\"a\\uD801b\\uD801\""
    );

    // Valid astral CESU-8 surrogate pair (U+10000) + trailing lone surrogate.
    assert_eq!(
        render_mutf8_string(&[0xED, 0xA0, 0x80, 0xED, 0xB0, 0x80, 0xED, 0xA0, 0x80]),
        "\"\u{10000}\\uD800\""
    );

    // MUTF-8 NUL (`C0 80`) alone, followed by quotes/backslash, and followed by an ASCII digit.
    assert_eq!(render_mutf8_string(&[0xC0, 0x80]), "\"\\0\"");
    assert_eq!(
        render_mutf8_string(&[0xC0, 0x80, 0x22, 0x5C]),
        "\"\\0\\\"\\\\\""
    );
    assert_eq!(render_mutf8_string(&[0xC0, 0x80, b'7']), "\"\\x007\"");

    // Genuine BMP Private Use Area (`U+E000..=U+F8FF`) passes through verbatim.
    assert_eq!(
        render_mutf8_string("\u{E000}pua\u{F8FF}".as_bytes()),
        "\"\u{E000}pua\u{F8FF}\""
    );

    // Truncated multi-byte lead degrades safely to U+FFFD per byte without panicking.
    assert_eq!(render_mutf8_string(&[0xED, 0xA0]), "\"\u{FFFD}\u{FFFD}\"");

    // SymbolTable + `render_sym_string` / `render_pool_string` keep colliding lone surrogates
    // and genuine BMP PUA strings distinct and unmangled.
    let mut m = Module::new();
    let sym_lo = m.sym.intern_raw_mutf8(&[0xED, 0xBC, 0x86]);
    let sym_hi = m.sym.intern_raw_mutf8(&[0xED, 0xA0, 0xB4]);
    let sym_pua = m.sym.intern("\u{E000}pua\u{F8FF}");
    let sym_mixed = m.sym.intern("\u{FFFD}\u{FFFD}\u{FFFD}\u{E000}edbc86");
    assert_ne!(sym_lo, sym_hi);

    assert_eq!(render_sym_string(&m, sym_lo), "\"\\uDF06\"");
    assert_eq!(render_sym_string(&m, sym_hi), "\"\\uD834\"");
    assert_eq!(render_sym_string(&m, sym_pua), "\"\u{E000}pua\u{F8FF}\"");
    assert_eq!(
        render_sym_string(&m, sym_mixed),
        "\"\u{FFFD}\u{FFFD}\u{FFFD}\u{E000}edbc86\""
    );
    assert_eq!(
        render_pool_string(&m, "\u{E000}pua\u{F8FF}"),
        "\"\u{E000}pua\u{F8FF}\""
    );
    assert_eq!(render_pool_string(&m, "plain"), "\"plain\"");
}

#[test]
fn decompile_module_lone_surrogate_utf16_strings_pua_and_alloc_regexp() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "surrogate_suite");
    let _this = add_param(&mut m, f);
    let b = entry_of(&m, f);

    // Lone-surrogate UTF-16 string constants (`SymbolTable::intern_raw_mutf8` -> `Lit::Utf16`)
    // plus genuine BMP PUA constant (`Lit::String`).
    let sym_lo = m.sym.intern_raw_mutf8(&[0xED, 0xBC, 0x86]);
    let sym_hi = m.sym.intern_raw_mutf8(&[0xED, 0xA0, 0xB4]);
    let sym_interleaved = m
        .sym
        .intern_raw_mutf8(&[0x61, 0xED, 0xA0, 0x81, 0x62, 0xED, 0xA0, 0x81]);
    let sym_pua = m.sym.intern("\u{E000}pua\u{F8FF}");

    for (global_name, sym) in [
        ("lo", sym_lo),
        ("hi", sym_hi),
        ("interleaved", sym_interleaved),
        ("pua", sym_pua),
    ] {
        let v = load_const(&mut m, b, Const::String(sym));
        let g = intern(&mut m, global_name);
        emit_void(&mut m, b, Op::StoreGlobal { name: g, value: v });
    }

    // `Op::AllocRegExp` whose pattern contains a valid astral pair + trailing lone surrogate.
    let re_pat = m
        .sym
        .intern_raw_mutf8(&[0xED, 0xA0, 0x80, 0xED, 0xB0, 0x80, 0xED, 0xA0, 0x80]);
    let re_val = emit(
        &mut m,
        b,
        Op::AllocRegExp {
            pattern: re_pat,
            flags: 1 << 4, // `u` flag
        },
    );
    emit_void(
        &mut m,
        b,
        Op::Return {
            value: Some(re_val),
        },
    );

    let text = assert_verified_and_deterministic(&m, &EmitOptions::default());
    assert!(
        !text.contains('\u{FFFD}'),
        "lone surrogates must never degrade to U+FFFD:\n{text}"
    );
    assert!(text.contains("\"\\uDF06\""), "missing \\uDF06:\n{text}");
    assert!(text.contains("\"\\uD834\""), "missing \\uD834:\n{text}");
    assert!(
        text.contains("\"a\\uD801b\\uD801\""),
        "missing interleaved lone surrogates:\n{text}"
    );
    assert!(
        text.contains("\"\u{E000}pua\u{F8FF}\""),
        "BMP PUA string must stay verbatim:\n{text}"
    );
    assert!(
        text.contains("/\u{10000}\\uD800/u;"),
        "AllocRegExp must preserve astral scalar and escape trailing lone surrogate:\n{text}"
    );
}

#[test]
fn script_call_entry_binds_top_level_this_vs_default_omission() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "func_main_0");
    let b = entry_of(&m, f);
    let this = add_param(&mut m, f);
    let forty_two = load_number(&mut m, b, 42.0);
    let answer = intern(&mut m, "answer");
    emit_void(
        &mut m,
        b,
        Op::StoreProp {
            object: this,
            name: answer,
            value: forty_two,
        },
    );
    emit_void(&mut m, b, Op::Return { value: None });

    let with_call = assert_verified_and_deterministic(
        &m,
        &EmitOptions {
            call_entry: true,
            ..EmitOptions::default()
        },
    );
    assert!(
        with_call.contains("this.answer = 42.0;"),
        "body must preserve `this.answer` store:\n{with_call}"
    );
    assert!(
        with_call.ends_with("func_main_0.call(this);\n"),
        "call_entry must pass script top-level `this` as receiver:\n{with_call}"
    );

    let without_call = assert_verified_and_deterministic(&m, &EmitOptions::default());
    assert!(without_call.contains("this.answer = 42.0;"));
    assert!(
        !without_call.contains("func_main_0.call(this)")
            && !without_call.contains("func_main_0();"),
        "default EmitOptions must omit entry invocation:\n{without_call}"
    );
}

#[test]
fn store_global_record_predeclares_let_never_var() {
    // (a) `Op::StoreGlobalRecord` (`let Array = undefined` at script top level)
    // predeclares `let Array;` above `function func_main_0`, NEVER `var Array;`.
    let mut m = mk_module();
    let f = add_func_named(&mut m, "func_main_0");
    let b = entry_of(&m, f);
    let this = add_param(&mut m, f);
    let undef = load_const(&mut m, b, Const::Undefined);
    let sym_array = intern(&mut m, "Array");
    emit_void(
        &mut m,
        b,
        Op::StoreGlobalRecord {
            name: sym_array,
            value: undef,
            is_const: false,
        },
    );
    let builtin_array = emit(
        &mut m,
        b,
        Op::LoadProp {
            object: this,
            name: sym_array,
        },
    );
    emit_void(
        &mut m,
        b,
        Op::Return {
            value: Some(builtin_array),
        },
    );

    let text = assert_verified_and_deterministic(&m, &EmitOptions::default());
    let pre = text
        .split("function func_main_0")
        .next()
        .expect("predeclaration section above func_main_0");
    assert!(
        !pre.lines().any(|l| l.trim() == "var Array;"),
        "StoreGlobalRecord-only binding must NEVER hoist as `var Array;`:\n{pre}"
    );
    assert!(
        pre.lines().any(|l| l.trim() == "let Array;"),
        "StoreGlobalRecord binding must predeclare `let Array;`:\n{pre}"
    );
    assert!(
        text.contains("let Array = undefined;"),
        "root-level lexical global store must emit `let Array = undefined;`:\n{text}"
    );
}

#[test]
fn throw_const_assignment_materializes_type_error_never_elided() {
    // (b) `Op::ThrowConstAssignment` materializes as `throw new TypeError(...)`, never elided.
    let mut m = mk_module();
    let f = add_func_named(&mut m, "assign_const");
    let _this = add_param(&mut m, f);
    let b = entry_of(&m, f);
    let cname = load_string(&mut m, b, "C");
    emit_void(&mut m, b, Op::ThrowConstAssignment { name: cname });
    emit_void(&mut m, b, Op::Return { value: None });

    let report = verify_module(&m);
    assert!(report.errors.is_empty(), "{:?}", report.errors);
    let decompiled = decompile_module(&m, &EmitOptions::default());
    assert!(
        decompiled
            .text
            .contains("throw new TypeError(\"Assignment to const variable C\");"),
        "ThrowConstAssignment must materialize as a real TypeError throw:\n{}",
        decompiled.text
    );
    assert!(
        !decompiled.text.contains("elided ThrowConstAssignment")
            && !decompiled
                .stats
                .elided_comments
                .contains_key("ThrowConstAssignment"),
        "ThrowConstAssignment must never be elided:\n{}",
        decompiled.text
    );
}

#[test]
fn define_class_with_hole_heritage_suppresses_extends() {
    // (c) `Op::DefineClass` whose `heritage` operand is `Const::Hole` suppresses `extends`
    // (never emits `extends undefined` or `extends v...`), whether single-use or shared.
    let mut m = mk_module();

    let ctor_a = add_func_kind(&mut m, "PlainA", FunctionKind::Constructor);
    {
        let b = entry_of(&m, ctor_a);
        let this = add_param(&mut m, ctor_a);
        emit_void(&mut m, b, Op::Return { value: Some(this) });
    }
    let ctor_b = add_func_kind(&mut m, "PlainB", FunctionKind::Constructor);
    {
        let b = entry_of(&m, ctor_b);
        let this = add_param(&mut m, ctor_b);
        emit_void(&mut m, b, Op::Return { value: Some(this) });
    }

    let f = add_func_named(&mut m, "make_classes");
    let _this = add_param(&mut m, f);
    let b = entry_of(&m, f);

    let single_hole = load_const(&mut m, b, Const::Hole);
    let shared_hole = load_const(&mut m, b, Const::Hole);
    let empty_members = const_array(&mut m, vec![Const::number(0.0)]);

    let cls_a = emit(
        &mut m,
        b,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_a,
            heritage: Some(single_hole),
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    let cls_b = emit(
        &mut m,
        b,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: ctor_b,
            heritage: Some(shared_hole),
            members: empty_members,
            member_attrs: Vec::new(),
            count: 0,
        })),
    );
    // Give `shared_hole` a second use so it is non-inlined; `provably_hole` still suppresses `extends`.
    let _pair = add(&mut m, b, cls_a, shared_hole);
    emit_void(&mut m, b, Op::Return { value: Some(cls_b) });

    let text = assert_verified_and_deterministic(&m, &EmitOptions::default());
    assert!(
        text.contains("class PlainA {") && text.contains("class PlainB {"),
        "classes must omit `extends` when heritage is Const::Hole:\n{text}"
    );
    assert!(
        !text.contains("extends"),
        "Const::Hole heritage must never emit `extends undefined` or `extends v...`:\n{text}"
    );
}

#[test]
fn nested_unary_plus_parenthesizes_and_never_emits_increment() {
    // (d) Nested unary plus `UnOp::ToNumber(UnOp::ToNumber(x))` parenthesizes `+(+...)`,
    // never emitting `++`.
    let mut m = mk_module();
    let f = add_func_named(&mut m, "double_plus");
    let _this = add_param(&mut m, f);
    let p1 = add_param(&mut m, f);
    let b = entry_of(&m, f);

    let inner_var = emit(
        &mut m,
        b,
        Op::UnaryOp {
            op: UnOp::ToNumber,
            operand: p1,
        },
    );
    let outer_var = emit(
        &mut m,
        b,
        Op::UnaryOp {
            op: UnOp::ToNumber,
            operand: inner_var,
        },
    );

    let one = load_number(&mut m, b, 1.0);
    let inner_lit = emit(
        &mut m,
        b,
        Op::UnaryOp {
            op: UnOp::ToNumber,
            operand: one,
        },
    );
    let outer_lit = emit(
        &mut m,
        b,
        Op::UnaryOp {
            op: UnOp::ToNumber,
            operand: inner_lit,
        },
    );

    let sum = add(&mut m, b, outer_var, outer_lit);
    emit_void(&mut m, b, Op::Return { value: Some(sum) });

    let text = assert_verified_and_deterministic(&m, &EmitOptions::default());
    assert!(
        text.contains("+(+p1)") && text.contains("+(+1.0)"),
        "nested unary plus must parenthesize inner operand:\n{text}"
    );
    assert!(
        !text.contains("++"),
        "nested unary plus must never emit `++`:\n{text}"
    );
}

#[test]
fn userless_dynamic_binary_add_survives_as_expression_statement() {
    // (e) Userless dynamic `Op::BinaryOp { op: BinOp::Add, .. }` on non-const operands
    // survives as an expression statement (`ToPrimitive` side effect preserved).
    let mut m = mk_module();
    let f = add_func_named(&mut m, "coerce_for_effect");
    let _this = add_param(&mut m, f);
    let lhs = add_param(&mut m, f);
    let rhs = add_param(&mut m, f);
    let b = entry_of(&m, f);

    let _unused = emit(
        &mut m,
        b,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs,
            rhs,
        },
    );
    emit_void(&mut m, b, Op::Return { value: None });

    let text = assert_verified_and_deterministic(&m, &EmitOptions::default());
    assert!(
        text.contains("  p1 + p2;\n"),
        "unused dynamic BinaryOp::Add must survive as an expression statement:\n{text}"
    );
}

#[test]
fn nonwritable_global_temp_hints_are_renamed_never_declared() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "readonly_hints");
    let _this = add_param(&mut m, f);
    let b = entry_of(&m, f);

    let sym_num = intern(&mut m, "Number");
    let sym_nan = intern(&mut m, "NaN");
    let sym_inf = intern(&mut m, "Infinity");
    let sym_undef = intern(&mut m, "undefined");

    let num_obj = emit(
        &mut m,
        b,
        Op::TryGetGlobal {
            name: sym_num,
            default: None,
        },
    );
    let nan_prop = emit(
        &mut m,
        b,
        Op::LoadProp {
            object: num_obj,
            name: sym_nan,
        },
    );
    let inf_glob = emit(
        &mut m,
        b,
        Op::TryGetGlobal {
            name: sym_inf,
            default: None,
        },
    );
    let num_obj2 = emit(
        &mut m,
        b,
        Op::TryGetGlobal {
            name: sym_num,
            default: None,
        },
    );
    let undef_prop = emit(
        &mut m,
        b,
        Op::LoadProp {
            object: num_obj2,
            name: sym_undef,
        },
    );

    let s1 = add(&mut m, b, nan_prop, nan_prop);
    let s2 = add(&mut m, b, inf_glob, inf_glob);
    let s3 = add(&mut m, b, undef_prop, undef_prop);
    let s12 = add(&mut m, b, s1, s2);
    let total = add(&mut m, b, s12, s3);
    emit_void(&mut m, b, Op::Return { value: Some(total) });

    let text = assert_verified_and_deterministic(&m, &EmitOptions::default());
    for forbidden in ["NaN", "Infinity", "undefined"] {
        for kw in ["const", "let", "var"] {
            assert!(
                !text.contains(&format!("{kw} {forbidden} ="))
                    && !text.contains(&format!("{kw} {forbidden};")),
                "must never declare read-only global `{forbidden}`:\n{text}"
            );
        }
    }
    assert!(text.contains("const NaN_ ="), "expected NaN_:\n{text}");
    assert!(
        text.contains("const Infinity_"),
        "expected Infinity_ temp:\n{text}"
    );
    assert!(
        text.contains("const undefined_ ="),
        "expected undefined_:\n{text}"
    );
    assert!(text.contains(".NaN"), "member access keeps `.NaN`:\n{text}");
}

#[test]
fn define_method_and_getter_setter_statement_consumers_evict_across_coercion() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "install_accessor");
    let _this = add_param(&mut m, f);
    let p_coerce = add_param(&mut m, f);
    let b = entry_of(&m, f);

    let _env = emit(
        &mut m,
        b,
        Op::NewLexEnv {
            parent: erek_ir::EnvBase::Current,
            num_vars: 1,
            kind: erek_ir::op::LexEnvKind::Plain,
        },
    );
    let empty_shape = const_object(&mut m, Vec::new(), Vec::new());
    let obj = emit(&mut m, b, Op::AllocObject { shape: empty_shape });

    let init_fn = add_func_named(&mut m, "getter_fn");
    {
        let _t = add_param(&mut m, init_fn);
        let bi = entry_of(&m, init_fn);
        let one = load_number(&mut m, bi, 1.0);
        emit_void(&mut m, bi, Op::Return { value: Some(one) });
    }
    let init_clos = emit(
        &mut m,
        b,
        Op::DefineFunc {
            body: init_fn,
            env: erek_ir::EnvBase::Current,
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
            slot: 0,
            value: init_clos,
            kind: erek_ir::op::LexEnvKind::Plain,
        },
    );
    let saved = emit(
        &mut m,
        b,
        Op::GetLexVar {
            env: erek_ir::EnvBase::Current,
            level: 0,
            slot: 0,
            kind: erek_ir::op::LexEnvKind::Plain,
        },
    );
    // `coerced_key = +p_coerce` is inlined into `DefineGetterSetterByValue`
    // (whose result aliases `obj` defined BEFORE `saved`). `exec_pos` of
    // `coerced_key` must stop at the `DefineGetterSetterByValue` statement
    // (never cycling through `alias[ures] -> obj`), evicting `saved` prior to
    // the accessor installation.
    let coerced_key = emit(
        &mut m,
        b,
        Op::UnaryOp {
            op: UnOp::ToNumber,
            operand: p_coerce,
        },
    );
    let undef = load_const(&mut m, b, Const::Undefined);
    let set_name = load_const(&mut m, b, Const::Bool(false));
    let _passthrough = emit(
        &mut m,
        b,
        Op::DefineGetterSetterByValue {
            obj,
            key: coerced_key,
            getter: init_clos,
            setter: undef,
            set_name,
        },
    );
    emit_void(&mut m, b, Op::Return { value: Some(saved) });

    let text = assert_verified_and_deterministic(&m, &EmitOptions::default());
    let saved_temp_pos = text
        .find("= v0_0;")
        .unwrap_or_else(|| panic!("`saved` must evict to a temp before `+p1`:\n{text}"));
    let coerce_pos = text
        .find("+p1")
        .unwrap_or_else(|| panic!("expected `+p1` computed accessor key:\n{text}"));
    assert!(
        saved_temp_pos < coerce_pos,
        "`saved` temp must materialize before `+p1` coercion runs:\n{text}"
    );
}

#[test]
fn es2abc_name_unmangling_inferred_name_and_default_param_length() {
    let mut m = mk_module();

    // `#*#alpha` with `length: 1` and 2 visible params (`p2 === undefined` default guard).
    let alpha = add_func_named(&mut m, "#*#alpha");
    m.func_mut(alpha).unwrap().modifiers = erek_ir::Modifiers::STATIC;
    {
        let b0 = entry_of(&m, alpha);
        let b_dflt = add_block(&mut m, alpha);
        let b_join = add_block(&mut m, alpha);
        add_param(&mut m, alpha); // func
        add_param(&mut m, alpha); // new.target
        add_param(&mut m, alpha); // this
        let p_a = add_param(&mut m, alpha);
        let p_b = add_param(&mut m, alpha);
        let undef = load_const(&mut m, b0, Const::Undefined);
        let is_undef = emit(
            &mut m,
            b0,
            Op::Compare {
                op: erek_ir::op::CmpOp::StrictEq,
                lhs: p_b,
                rhs: undef,
            },
        );
        emit_void(
            &mut m,
            b0,
            Op::CondBranch {
                cond: is_undef,
                true_dest: b_dflt,
                false_dest: b_join,
            },
        );
        let five = load_number(&mut m, b_dflt, 5.0);
        emit_void(&mut m, b_dflt, Op::Branch { dest: b_join });
        let merged = emit(
            &mut m,
            b_join,
            Op::Phi {
                entries: vec![
                    erek_ir::PhiInput::normal(b0, p_b),
                    erek_ir::PhiInput::normal(b_dflt, five),
                ],
            },
        );
        let sum = emit(
            &mut m,
            b_join,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: p_a,
                rhs: merged,
            },
        );
        emit_void(&mut m, b_join, Op::Return { value: Some(sum) });
        link(&mut m, b0, b_dflt);
        link(&mut m, b0, b_join);
        link(&mut m, b_dflt, b_join);
    }

    // `#*#` anonymous closure — emits without fabricated `#*#` / `___` identifier so JS infers `.name`.
    let anon = add_func_named(&mut m, "#*#");
    m.func_mut(anon).unwrap().modifiers = erek_ir::Modifiers::STATIC;
    {
        let b = entry_of(&m, anon);
        add_param(&mut m, anon);
        add_param(&mut m, anon);
        add_param(&mut m, anon);
        let one = load_number(&mut m, b, 1.0);
        emit_void(&mut m, b, Op::Return { value: Some(one) });
    }

    // `#*#^1` anonymous object-property closure — emits bare `function ()` inside `{ prop: function () {} }`
    // so JS assigns inferred `.name === "prop"`, while `#*#` assigned to `coverFn` gets `(0, function () {})`
    // so `coverFn.name === ""` (`fn-name-cover`).
    let obj_anon = add_func_named(&mut m, "#*#^1");
    m.func_mut(obj_anon).unwrap().modifiers = erek_ir::Modifiers::STATIC;
    {
        let b = entry_of(&m, obj_anon);
        add_param(&mut m, obj_anon);
        add_param(&mut m, obj_anon);
        add_param(&mut m, obj_anon);
        let two = load_number(&mut m, b, 2.0);
        emit_void(&mut m, b, Op::Return { value: Some(two) });
    }

    let main = add_func_named(&mut m, "func_main_0");
    {
        let b = entry_of(&m, main);
        add_param(&mut m, main);
        let c_cover = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: anon,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let c_alpha = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: alpha,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let g1 = intern(&mut m, "namedFn");
        let g2 = intern(&mut m, "holder");
        let g3 = intern(&mut m, "coverFn");
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: g1,
                value: c_alpha,
                is_const: true,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: g3,
                value: c_cover,
                is_const: false,
            },
        );
        let empty_shape = const_object(&mut m, Vec::new(), Vec::new());
        let obj = emit(&mut m, b, Op::AllocObject { shape: empty_shape });
        let c_prop = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: obj_anon,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let prop_sym = intern(&mut m, "dynKey");
        let prop_key = emit(
            &mut m,
            b,
            Op::TryGetGlobal {
                name: prop_sym,
                default: None,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreOwnPropDyn {
                object: obj,
                key: prop_key,
                value: c_prop,
                kind: erek_ir::op::OwnStoreKind::OwnPropWithNameSet,
            },
        );
        emit_void(
            &mut m,
            b,
            Op::StoreGlobalRecord {
                name: g2,
                value: obj,
                is_const: false,
            },
        );
        emit_void(&mut m, b, Op::Return { value: None });
    }

    let text = assert_verified_and_deterministic(
        &m,
        &EmitOptions {
            call_entry: true,
            ..EmitOptions::default()
        },
    );
    assert!(
        text.contains("const namedFn;") || text.contains("let namedFn;"),
        "expected global declarative binding:\n{text}"
    );
    assert!(
        text.contains("function alpha(p3, p4 = undefined)"),
        "expected unmangled `alpha` with `= undefined` default split for `.length === 1`:\n{text}"
    );
    assert!(
        !text.contains("___alpha"),
        "must not emit mangled `___alpha`:\n{text}"
    );
    assert!(
        (text.contains("[dynKey]: function ()") || text.contains("[dynKey$1]: function ()"))
            && text.contains("(0, function ()"),
        "expected computed `[dynKey]: function ()` name-set AND `(0, function ()` cover guard:\n{text}"
    );
    assert!(
        text.contains("const func_main_0 = function()"),
        "script `call_entry` must bind `const func_main_0` rather than polluting `Object.keys(globalThis)`:\n{text}"
    );
}

#[test]
fn dwarf_duplicate_local_names_disambiguated_within_same_lexical_block() {
    let mut m = mk_module();
    let f = add_func_named(&mut m, "dup_dwarf_locals");
    let _this = add_param(&mut m, f);
    let p_in = add_param(&mut m, f);
    let b = entry_of(&m, f);

    let call1 = emit(
        &mut m,
        b,
        Op::UnaryOp {
            op: UnOp::ToNumber,
            operand: p_in,
        },
    );
    let i1 = match m.values[call1.index()].def {
        erek_ir::ValueDef::Inst(iid) => iid,
        other => panic!("expected inst def: {other:?}"),
    };
    let call2 = emit(
        &mut m,
        b,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: call1,
            rhs: p_in,
        },
    );
    let i2 = match m.values[call2.index()].def {
        erek_ir::ValueDef::Inst(iid) => iid,
        other => panic!("expected inst def: {other:?}"),
    };
    let doubled = emit(
        &mut m,
        b,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: call2,
            rhs: call2,
        },
    );
    let sum = emit(
        &mut m,
        b,
        Op::BinaryOp {
            op: BinOp::Mul,
            lhs: call1,
            rhs: doubled,
        },
    );
    emit_void(&mut m, b, Op::Return { value: Some(sum) });

    let dup_sym = m.sym.intern("array1");
    m.func_mut(f).unwrap().debug = Some(erek_ir::function::DebugData {
        local_names: vec![
            erek_ir::function::LocalName {
                name: dup_sym,
                ty: None,
                scope: Some(erek_ir::function::LocalScope { start: i1, end: i1 }),
            },
            erek_ir::function::LocalName {
                name: dup_sym,
                ty: None,
                scope: Some(erek_ir::function::LocalScope { start: i2, end: i2 }),
            },
        ],
        ..Default::default()
    });

    let text = assert_verified_and_deterministic(&m, &EmitOptions::default());
    assert_eq!(
        text.matches("const array1 =").count(),
        1,
        "must not emit duplicate `const array1` in the same JS block:\n{text}"
    );
    assert!(
        text.contains("const array1$1 ="),
        "second colliding DWARF local in same block must disambiguate to `array1$1`:\n{text}"
    );
}

#[test]
fn unfolded_store_own_prop_uses_define_property_and_array_safe_length_and_accessor_replace() {
    let mut m = mk_module();
    let getter = add_func_kind(&mut m, "#*#^g", FunctionKind::Getter);
    m.func_mut(getter).unwrap().modifiers = erek_ir::Modifiers::STATIC;
    {
        let bg = entry_of(&m, getter);
        add_param(&mut m, getter);
        add_param(&mut m, getter);
        add_param(&mut m, getter);
        let three = load_number(&mut m, bg, 3.0);
        emit_void(&mut m, bg, Op::Return { value: Some(three) });
    }

    let f = add_func_named(&mut m, "own_prop_semantics");
    let _this = add_param(&mut m, f);
    let target_obj = add_param(&mut m, f);
    let b = entry_of(&m, f);

    // 1. Unfolded `StoreOwnPropName` on non-"length" uses `Object.defineProperty`.
    let k_ro = intern(&mut m, "readonlySlot");
    let v42 = load_number(&mut m, b, 42.0);
    emit_void(
        &mut m,
        b,
        Op::StoreOwnPropName {
            object: target_obj,
            name: k_ro,
            value: v42,
            kind: erek_ir::op::OwnStoreKind::DefineProperty,
        },
    );
    // 2. Unfolded `StoreOwnPropName` on `"length"` guards `Array.isArray` vs `Object.defineProperty`.
    let k_len = intern(&mut m, "length");
    let v0 = load_number(&mut m, b, 0.0);
    emit_void(
        &mut m,
        b,
        Op::StoreOwnPropName {
            object: target_obj,
            name: k_len,
            value: v0,
            kind: erek_ir::op::OwnStoreKind::DefineProperty,
        },
    );

    // 3. Object literal with `Const::AccessorPlaceholder` replaced by `DefineGetterSetterByValue`
    //    must fold without leaking an extra `#*#...` data key, while an unfolded
    //    `Const::AccessorPlaceholder` must emit `undefined` (never fake numeric `0` / `0.0`),
    //    and an `AllocObject` array buffer with a method without `MethodAffiliate` followed by
    //    numeric property key `2: "val"` must preserve `2.0: "val"`.
    let k_a = intern(&mut m, "a");
    let k_acc = intern(&mut m, "b");
    let c_ka = m.consts.push(Const::String(k_a));
    let c_kacc = m.consts.push(Const::String(k_acc));
    let c_v1 = m.consts.push(Const::number(1.0));
    let c_acc = m.consts.push(Const::AccessorPlaceholder);
    let shape = m.consts.push(Const::ObjectLiteral(vec![
        erek_ir::ObjectEntry::new(c_ka, c_v1),
        erek_ir::ObjectEntry::new(c_kacc, c_acc),
    ]));
    let lit_obj = emit(&mut m, b, Op::AllocObject { shape });
    let g_clos = emit(
        &mut m,
        b,
        Op::DefineFunc {
            body: getter,
            env: erek_ir::EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
    );
    let key_b = load_const(&mut m, b, Const::String(k_acc));
    let undef = load_const(&mut m, b, Const::Undefined);
    let set_name_false = load_const(&mut m, b, Const::Bool(false));
    let _ = emit(
        &mut m,
        b,
        Op::DefineGetterSetterByValue {
            obj: lit_obj,
            key: key_b,
            getter: g_clos,
            setter: undef,
            set_name: set_name_false,
        },
    );

    // Unfolded `Const::AccessorPlaceholder` (escaped before any folding store)
    let k_unfolded = intern(&mut m, "unfoldedAcc");
    let c_kunf = m.consts.push(Const::String(k_unfolded));
    let unfolded_shape = m
        .consts
        .push(Const::ObjectLiteral(vec![erek_ir::ObjectEntry::new(
            c_kunf, c_acc,
        )]));
    let unfolded_obj = emit(
        &mut m,
        b,
        Op::AllocObject {
            shape: unfolded_shape,
        },
    );
    let g_unf = intern(&mut m, "sinkUnfolded");
    emit_void(
        &mut m,
        b,
        Op::StoreGlobal {
            name: g_unf,
            value: unfolded_obj,
        },
    );

    // `AllocObject` array buffer with method without `MethodAffiliate` followed by numeric key `2: "val"`
    let obj_meth = add_func_named(&mut m, "m");
    {
        let _t = add_param(&mut m, obj_meth);
        let bm = entry_of(&m, obj_meth);
        let seven = load_number(&mut m, bm, 7.0);
        emit_void(&mut m, bm, Op::Return { value: Some(seven) });
    }
    let k_m = intern(&mut m, "m");
    let v_val = intern(&mut m, "val");
    let c_km = m.consts.intern(Const::String(k_m));
    let c_mref = m.consts.intern(Const::method_ref(obj_meth));
    let c_k2 = m.consts.intern(Const::Int32(2));
    let c_vval = m.consts.intern(Const::String(v_val));
    let num_key_shape = m.consts.push_array(vec![c_km, c_mref, c_k2, c_vval]);
    let num_key_obj = emit(
        &mut m,
        b,
        Op::AllocObject {
            shape: num_key_shape,
        },
    );
    let g_num = intern(&mut m, "sinkNumKey");
    emit_void(
        &mut m,
        b,
        Op::StoreGlobal {
            name: g_num,
            value: num_key_obj,
        },
    );

    emit_void(
        &mut m,
        b,
        Op::Return {
            value: Some(lit_obj),
        },
    );

    let text = assert_verified_and_deterministic(&m, &EmitOptions::default());
    assert!(
        text.contains(
            "Object.defineProperty(p1, \"readonlySlot\", { value: 42.0, writable: true, enumerable: true, configurable: true }); /*own*/"
        ),
        "expected [[DefineOwnProperty]] emission for unfolded StoreOwnPropName:\n{text}"
    );
    assert!(
        text.contains(
            "Array.isArray(_o) ? (_o.length = _v) : Object.defineProperty(_o, \"length\""
        ),
        "expected Array-vs-Function safe own-`length` emission:\n{text}"
    );
    assert!(
        text.contains("get b()") && !text.contains("b: undefined"),
        "Const::AccessorPlaceholder must fold cleanly into `get b()` without residual `b: undefined`:\n{text}"
    );
    assert!(
        text.contains("unfoldedAcc: undefined") && !text.contains("unfoldedAcc: 0"),
        "unfolded Const::AccessorPlaceholder must emit `undefined`, never fake numeric `0`:\n{text}"
    );
    assert!(
        text.contains("2.0: \"val\""),
        "method without MethodAffiliate followed by numeric property key must preserve `2.0: \"val\"`:\n{text}"
    );
}

#[test]
fn zero_user_define_func_preserved_as_parenthesized_closure_statement() {
    let mut m = mk_module();

    // `generateId` captures `lexenv(0, 0)` (`__generate__Id`) from `func_main_0`,
    // matching `ets_loader`'s uncalled `generateId` pattern in wild `.hap` bundles.
    let gen_id = add_func_named(&mut m, "generateId");
    m.func_mut(gen_id).unwrap().modifiers = erek_ir::Modifiers::STATIC;
    {
        let bg = entry_of(&m, gen_id);
        add_param(&mut m, gen_id);
        add_param(&mut m, gen_id);
        add_param(&mut m, gen_id);
        let cur = emit(
            &mut m,
            bg,
            Op::GetLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                kind: erek_ir::op::LexEnvKind::Plain,
            },
        );
        let one = load_number(&mut m, bg, 1.0);
        let next = add(&mut m, bg, cur, one);
        emit_void(
            &mut m,
            bg,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: next,
                kind: erek_ir::op::LexEnvKind::Plain,
            },
        );
        emit_void(&mut m, bg, Op::Return { value: Some(next) });
    }

    // `unusedHelper` has a `DefineFunc -> Mov` 0-user chain.
    let helper = add_func_named(&mut m, "#*#unusedHelper");
    m.func_mut(helper).unwrap().modifiers = erek_ir::Modifiers::STATIC;
    {
        let bh = entry_of(&m, helper);
        add_param(&mut m, helper);
        add_param(&mut m, helper);
        add_param(&mut m, helper);
        let seven = load_number(&mut m, bh, 7.0);
        emit_void(&mut m, bh, Op::Return { value: Some(seven) });
    }

    let main = add_func_named(&mut m, "func_main_0");
    {
        let b = entry_of(&m, main);
        add_param(&mut m, main);
        let _env = emit(
            &mut m,
            b,
            Op::NewLexEnv {
                parent: erek_ir::EnvBase::Current,
                num_vars: 1,
                kind: erek_ir::op::LexEnvKind::Plain,
            },
        );
        let zero = load_number(&mut m, b, 0.0);
        emit_void(
            &mut m,
            b,
            Op::PutLexVar {
                env: erek_ir::EnvBase::Current,
                level: 0,
                slot: 0,
                value: zero,
                kind: erek_ir::op::LexEnvKind::Plain,
            },
        );
        // Zero-user `Op::DefineFunc` (`acc` immediately overwritten in original bytecode).
        let _dead_gen = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: gen_id,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let raw_helper = emit(
            &mut m,
            b,
            Op::DefineFunc {
                body: helper,
                env: erek_ir::EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let _dead_mov = emit(&mut m, b, Op::Mov { src: raw_helper });
        emit_void(&mut m, b, Op::Return { value: Some(zero) });
    }

    let text = assert_verified_and_deterministic(&m, &EmitOptions::default());
    let dec = decompile_module(&m, &EmitOptions::default());
    assert!(
        dec.stats.fallback_comments.is_empty(),
        "preserved zero-user closures must emit zero fallbacks:\n{text}"
    );
    assert!(
        text.contains("(function generateId()") && text.contains("v0_0 + 1.0"),
        "zero-user `Op::DefineFunc` must be preserved at its lexical site as a parenthesized closure expression statement:\n{text}"
    );
    assert!(
        text.contains("(function unusedHelper()"),
        "zero-user `DefineFunc -> Mov` chain must also be preserved:\n{text}"
    );
}
