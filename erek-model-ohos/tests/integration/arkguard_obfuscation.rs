//! Integration tests for OpenHarmony `arkguard` black-box taint resilience and
//! gray-box `NameCache` (`nameCache.json`) restoration (`#70`).

#![allow(
    dead_code,
    unused_imports,
    reason = "shared IR builders across feature-gated taint/decompile test groups"
)]

use std::collections::BTreeSet;
use std::error::Error as StdError;

use erek_ir::consts::{Const, ConstView, ObjectEntry};
use erek_ir::function::{Block, DebugData, FunctionData, Inst, LineEntry, Loc, LocalName, Value};
use erek_ir::id::{BlockId, ClassId, ConstId, FieldId, FuncId, InstId, Sym, ValueId};
use erek_ir::module::{
    ClassData, ClassRole, EsModule, ExportDecl, FieldData, FuncRole, FunctionKind, ImportDecl,
    Modifiers, Module, ModuleRecord, ModuleRecordKind, ModuleRequest,
};
use erek_ir::op::{
    CallKind, CmpOp, DefineClassData, EnvBase, LexEnvKind, ModuleVarKind, Op, OwnStoreKind,
    PropKey, SuperKey, UnOp,
};
use erek_ir::ty::Ty;
use erek_ir::{Edge, EdgeKind, ValueDef};
use erek_model_ohos::{NameCache, NameCacheApplyStats, NameCacheError};

fn add_record(m: &mut Module, desc: &str) -> ClassId {
    let cid = ClassId::new(m.classes.len() as u32);
    let sym = m.sym.intern(desc);
    m.classes.push(ClassData::new(sym, sym));
    cid
}

fn add_func(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    total_params: usize,
    line_span: Option<(u32, u32)>,
) -> (FuncId, BlockId, Vec<ValueId>) {
    let sym = m.sym.intern(name);
    let fid = FuncId::new(m.functions.len() as u32);
    let mut fd = FunctionData::new(cid, sym, kind);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    if name == "func_main_0" {
        fd.role = FuncRole::ModuleInit;
    }
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd.blocks.push(bid);
    let mut params = Vec::with_capacity(total_params);
    for i in 0..total_params {
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(i as u16),
            ty: Ty::Any,
        });
        fd.params.push(vid);
        params.push(vid);
    }
    if let Some((s_line, e_line)) = line_span {
        fd.debug = Some(DebugData {
            line_table: vec![
                LineEntry {
                    inst: InstId::new(0),
                    line: s_line,
                },
                LineEntry {
                    inst: InstId::new(0),
                    line: e_line,
                },
            ],
            ..DebugData::default()
        });
    }
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);
    (fid, bid, params)
}

fn push_val_loc(m: &mut Module, b: BlockId, op: Op, line: Option<u32>) -> ValueId {
    let iid = InstId::new(m.insts.len() as u32);
    let vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op,
        result: Some(vid),
        block: b,
        loc: line.map(|l| Loc {
            line: l,
            column: None,
        }),
    });
    m.values.push(Value {
        def: ValueDef::Inst(iid),
        ty: Ty::Any,
    });
    m.blocks[b.index()].insts.push(iid);
    vid
}

fn push_val(m: &mut Module, b: BlockId, op: Op) -> ValueId {
    push_val_loc(m, b, op, None)
}

fn push_void(m: &mut Module, b: BlockId, op: Op) -> InstId {
    let iid = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op,
        result: None,
        block: b,
        loc: None,
    });
    m.blocks[b.index()].insts.push(iid);
    iid
}

fn push_str(m: &mut Module, b: BlockId, s: &str) -> ValueId {
    let sym = m.sym.intern(s);
    let cid = m.consts.push(Const::String(sym));
    push_val(m, b, Op::LoadConst(cid))
}

fn push_global(m: &mut Module, b: BlockId, name: &str) -> ValueId {
    let sym = m.sym.intern(name);
    let undef = m.consts.push(Const::Undefined);
    let def_v = push_val(m, b, Op::LoadConst(undef));
    push_val(
        m,
        b,
        Op::TryGetGlobal {
            name: sym,
            default: Some(def_v),
        },
    )
}

#[test]
fn name_cache_rejects_malformed_and_schema_invalid_inputs_honestly() {
    let bad_inputs: &[(&str, &str)] = &[
        ("", "invalid nameCache JSON:"),
        ("{unclosed", "invalid nameCache JSON:"),
        ("{} trailing", "invalid nameCache JSON:"),
        ("{} {}", "invalid nameCache JSON:"),
        ("[]", "nameCache.json root must be a JSON object"),
        ("42", "nameCache.json root must be a JSON object"),
        ("\"str\"", "nameCache.json root must be a JSON object"),
        ("null", "nameCache.json root must be a JSON object"),
        ("true", "nameCache.json root must be a JSON object"),
        (
            r##"{"compileSdkVersion": 12}"##,
            "compileSdkVersion must be a string or null",
        ),
        (
            r##"{"entryPackageInfo": ["entry"]}"##,
            "entryPackageInfo must be a string or null",
        ),
        (
            r##"{"PropertyCache": "not_an_obj"}"##,
            "PropertyCache must be a JSON object of string values",
        ),
        (
            r##"{"PropertyCache": null}"##,
            "PropertyCache must be a JSON object of string values",
        ),
        (
            r##"{"PropertyCache": {"orig": 123}}"##,
            r#"PropertyCache entry "orig" must have a string value"#,
        ),
        (
            r##"{"FileNameCache": []}"##,
            "FileNameCache must be a JSON object of string values",
        ),
        (
            r##"{"FileNameCache": {"Index": false}}"##,
            r#"FileNameCache entry "Index" must have a string value"#,
        ),
        (
            r##"{"entry/src/main/ets/Index.ets": [1, 2]}"##,
            r#"unexpected non-object top-level entry "entry/src/main/ets/Index.ets""#,
        ),
        (
            r##"{"entry/src/main/ets/Index.ets": 99}"##,
            r#"unexpected non-object top-level entry "entry/src/main/ets/Index.ets""#,
        ),
        (
            r##"{"entry/src/main/ets/Index.ets": true}"##,
            r#"unexpected non-object top-level entry "entry/src/main/ets/Index.ets""#,
        ),
        (r##"{"": {}}"##, "file entry path must not be empty"),
        (
            r##"{"./": {"obfName": "a.ets"}}"##,
            "file entry path must not be empty",
        ),
        (
            r##"{"entry/src/main/ets/Index.ets": {"obfName": 7}}"##,
            r#"obfName in "entry/src/main/ets/Index.ets" must be a string or null"#,
        ),
        (
            r##"{"entry/src/main/ets/Index.ets": {"IdentifierCache": "bad"}}"##,
            "IdentifierCache must be a JSON object of string values",
        ),
        (
            r##"{"entry/src/main/ets/Index.ets": {"IdentifierCache": {"#x": 1}}}"##,
            r##"IdentifierCache entry "#x" must have a string value"##,
        ),
        (
            r##"{"entry/src/main/ets/Index.ets": {"MemberMethodCache": null}}"##,
            "MemberMethodCache must be a JSON object of string values",
        ),
        (
            r##"{"entry/src/main/ets/Index.ets": {"MemberMethodCache": {"m": []}}}"##,
            r#"MemberMethodCache entry "m" must have a string value"#,
        ),
        (
            r##"{"entry/src/main/ets/Index.ets": {"unknownObj": {"nested": 1}}}"##,
            r#"invalid field "unknownObj" in file entry "entry/src/main/ets/Index.ets""#,
        ),
        (
            r##"{"entry/src/main/ets/Index.ets": {"unknownArr": [1, 2, 3]}}"##,
            r#"invalid field "unknownArr" in file entry "entry/src/main/ets/Index.ets""#,
        ),
    ];
    for &(raw, expected_msg) in bad_inputs {
        let err = NameCache::from_json_str(raw)
            .expect_err(&format!("expected Err for invalid nameCache input: {raw}"));
        assert!(
            !err.is_memory_limit(),
            "syntax/schema error must not set is_memory_limit: {raw}"
        );
        assert!(
            err.message().contains(expected_msg),
            "expected error containing {expected_msg:?} for {raw}, got {:?}",
            err.message()
        );
        assert_eq!(err.to_string(), err.message());
        let dyn_err: &dyn StdError = &err;
        assert!(dyn_err.source().is_none());

        let slice_err = NameCache::from_json_slice_with_max_heap_bytes(raw.as_bytes(), 64 * 1024)
            .expect_err(&format!(
                "expected bounded slice Err for invalid nameCache input: {raw}"
            ));
        assert!(!slice_err.is_memory_limit());
        assert!(
            slice_err.message().contains(expected_msg),
            "expected slice error containing {expected_msg:?} for {raw}, got {:?}",
            slice_err.message()
        );
    }
}

#[test]
fn name_cache_empty_partial_ambiguity_and_n20_shuffled_determinism() {
    // 1. Empty `{}` and metadata-only partial caches.
    let empty = NameCache::from_json_str("{}").expect("parse empty {}");
    assert!(empty.is_empty());
    assert_eq!(empty.compile_sdk_version(), None);
    assert_eq!(empty.entry_package_info(), None);

    let meta_only = NameCache::from_json_str(
        r##"{"compileSdkVersion": "5.0.0.71", "entryPackageInfo": "entry|1.0.0", "extraMeta": null}"##,
    )
    .expect("parse metadata-only nameCache");
    assert!(meta_only.is_empty());
    assert_eq!(meta_only.compile_sdk_version(), Some("5.0.0.71"));
    assert_eq!(meta_only.entry_package_info(), Some("entry|1.0.0"));

    // 2. Many-to-one ambiguity (including `"a": "a"` + `"bar": "a"` identity collision)
    //    plus N20 shuffled-key byte-exact determinism.
    let json_order_a = r##"{
        "compileSdkVersion": "5.0.1",
        "entryPackageInfo": "entry|1.0.0",
        "PropertyCache": {
            "a": "a",
            "bar": "a",
            "uniqueProp": "u",
            "superSecret": "s"
        },
        "FileNameCache": {
            "Index": "x",
            "CollideOne": "z",
            "CollideTwo": "z"
        },
        "entry/src/main/ets/pages/Index.ets": {
            "obfName": "entry/src/main/ets/pages/x.ts",
            "IdentifierCache": {
                "#UserCard": "c",
                "#ambigOne": "m",
                "#ambigTwo": "m",
                "#UserCard#localClean": "k",
                "#__function:1:5": "q"
            },
            "MemberMethodCache": {
                "UserCard#tieAlpha": "t",
                "UserCard#tieBeta": "t",
                "UserCard#renderItem:10:20": "r"
            }
        }
    }"##;

    let json_order_b = r##"{
        "entry/src/main/ets/pages/Index.ets": {
            "MemberMethodCache": {
                "UserCard#renderItem:10:20": "r",
                "UserCard#tieBeta": "t",
                "UserCard#tieAlpha": "t"
            },
            "IdentifierCache": {
                "#__function:1:5": "q",
                "#UserCard#localClean": "k",
                "#ambigTwo": "m",
                "#ambigOne": "m",
                "#UserCard": "c"
            },
            "obfName": "entry/src/main/ets/pages/x.ts"
        },
        "FileNameCache": {
            "CollideTwo": "z",
            "CollideOne": "z",
            "Index": "x"
        },
        "PropertyCache": {
            "superSecret": "s",
            "uniqueProp": "u",
            "bar": "a",
            "a": "a"
        },
        "entryPackageInfo": "entry|1.0.0",
        "compileSdkVersion": "5.0.1"
    }"##;

    let cache_a = NameCache::from_json_str(json_order_a).expect("parse order A");
    let cache_b = NameCache::from_json_str(json_order_b).expect("parse order B");
    assert_eq!(
        cache_a, cache_b,
        "N20: shuffled JSON keys must produce identical NameCache"
    );
    assert_eq!(cache_a.symbolicate_property("u"), Some("uniqueProp"));
    assert_eq!(
        cache_a.symbolicate_property("a"),
        None,
        "identity + bar collision must skip 'a'"
    );
    assert_eq!(cache_a.symbolicate_property("prototype"), None);

    let build_test_ir = || -> Module {
        let mut m = Module::new();
        let cid = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/pages/x;");
        let (f_ctor, b_ctor, p_ctor) = add_func(
            &mut m,
            cid,
            "#~@0=#c",
            FunctionKind::Constructor,
            3,
            Some((2, 8)),
        );
        {
            let k_ambig = m.sym.intern("a");
            let k_uniq = m.sym.intern("u");
            let k_sup = m.sym.intern("s");
            let v1 = push_val(
                &mut m,
                b_ctor,
                Op::LoadProp {
                    object: p_ctor[2],
                    name: k_ambig,
                },
            );
            let v2 = push_val(
                &mut m,
                b_ctor,
                Op::LoadSuper {
                    key: SuperKey::Name(k_sup),
                    this_value: p_ctor[2],
                },
            );
            push_void(
                &mut m,
                b_ctor,
                Op::StoreProp {
                    object: p_ctor[2],
                    name: k_uniq,
                    value: v1,
                },
            );
            let _ = v2;
            push_void(&mut m, b_ctor, Op::Return { value: None });
        }
        let (f_tie, b_tie, _) = add_func(&mut m, cid, "#~@0>#t", FunctionKind::Function, 3, None);
        push_void(&mut m, b_tie, Op::Return { value: None });
        let (f_ok, b_ok, _) = add_func(
            &mut m,
            cid,
            "#~@0>#r",
            FunctionKind::Function,
            3,
            Some((12, 18)),
        );
        push_void(&mut m, b_ok, Op::Return { value: None });

        let (_, b_main, _) = add_func(&mut m, cid, "func_main_0", FunctionKind::Function, 3, None);
        let sn_ambig = m.sym.intern("m");
        let c_sn = m.consts.push(Const::String(sn_ambig));
        let arr_sn = m.consts.push_array(vec![c_sn]);
        let _ = push_val(
            &mut m,
            b_main,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: arr_sn,
            },
        );
        let s_t = m.sym.intern("t");
        let s_r = m.sym.intern("r");
        let ct = m.consts.push(Const::String(s_t));
        let mt = m.consts.push(Const::method_ref(f_tie));
        let cr = m.consts.push(Const::String(s_r));
        let mr = m.consts.push(Const::method_ref(f_ok));
        let members = m.consts.push_array(vec![ct, mt, cr, mr]);
        let vpu = push_global(&mut m, b_main, "ViewPU");
        let _ = push_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor,
                heritage: Some(vpu),
                members,
                member_attrs: Vec::new(),
                count: 2,
            })),
        );
        push_void(&mut m, b_main, Op::Return { value: None });
        m
    };

    let mut m_empty = build_test_ir();
    assert_eq!(
        empty.apply_to_module(&mut m_empty),
        NameCacheApplyStats::default()
    );

    let mut m_a = build_test_ir();
    let mut m_b = build_test_ir();
    let stats_a = cache_a.apply_to_module(&mut m_a);
    let stats_b = cache_b.apply_to_module(&mut m_b);
    assert_eq!(stats_a, stats_b);
    assert_eq!(stats_a.matched_records, 1);
    assert_eq!(stats_a.restored_functions, 2); // UserCard + renderItem
    assert_eq!(stats_a.restored_properties, 2); // uniqueProp + superSecret
    assert!(
        stats_a.ambiguous_skipped >= 3,
        "expected prop 'a', method 't', and lex 'm' collisions counted: {stats_a:?}"
    );
    assert_eq!(m_a.functions, m_b.functions);
    assert_eq!(m_a.insts, m_b.insts);
    assert_eq!(m_a.consts, m_b.consts);
    assert_eq!(
        m_a.sym.resolve(m_a.functions[0].name),
        Some("#~@0=#UserCard")
    );
    assert_eq!(m_a.sym.resolve(m_a.functions[1].name), Some("#~@0>#t"));
    assert_eq!(
        m_a.sym.resolve(m_a.functions[2].name),
        Some("#~@0>#renderItem")
    );
}

#[cfg(feature = "taint")]
#[test]
fn arkguard_blackbox_same_record_sibling_viewpu_classes_isolate_obfuscated_prop_a() {
    use erek_model_ohos::ohos_preset;
    use erek_taint::driver::run_taint;

    let mut m = Module::new();
    let cid = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/pages/a;");
    let spec_wv = m.sym.intern("@ohos.web.webview");
    let local_wv = m.sym.intern("w");
    let def_sym = m.sym.intern("default");
    let rec_name = m.sym.intern("@bundle:com.demo.app/entry/ets/pages/a");
    m.add_module_record(ModuleRecord {
        name: rec_name,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            imports: vec![ImportDecl::Regular {
                local_name: local_wv,
                import_name: def_sym,
                module_request: spec_wv,
            }],
            exports: Vec::new(),
            module_requests: vec![ModuleRequest {
                specifier: spec_wv,
                lazy: false,
            }],
        }),
    });

    // Benign helper class `c` (`SafeBoxHelper`) with `.loadUrl(x) { return x; }`
    let (f_safe_ctor, b_sc, _) =
        add_func(&mut m, cid, "#~@2=#c", FunctionKind::Constructor, 3, None);
    push_void(&mut m, b_sc, Op::Return { value: None });
    let (f_safe_load, b_sl, p_sl) = add_func(
        &mut m,
        cid,
        "#~@2>#loadUrl",
        FunctionKind::Function,
        4,
        None,
    );
    push_void(
        &mut m,
        b_sl,
        Op::Return {
            value: Some(p_sl[3]),
        },
    );

    // Ability seeding tainted `want` into `AppStorage.setOrCreate("k", want)`
    let (f_ab_ctor, b_abc, _) =
        add_func(&mut m, cid, "#~@3=#d", FunctionKind::Constructor, 3, None);
    push_void(&mut m, b_abc, Op::Return { value: None });
    let (f_on_create, b_oc, p_oc) = add_func(
        &mut m,
        cid,
        "#~@3>#onCreate",
        FunctionKind::Function,
        4,
        None,
    );
    {
        let app_st = push_global(&mut m, b_oc, "AppStorage");
        let k_soc = m.sym.intern("setOrCreate");
        let soc_fn = push_val(
            &mut m,
            b_oc,
            Op::LoadProp {
                object: app_st,
                name: k_soc,
            },
        );
        let key_s = push_str(&mut m, b_oc, "k");
        let _ = push_val(
            &mut m,
            b_oc,
            Op::Call {
                callee: soc_fn,
                this: Some(app_st),
                args: vec![key_s, p_oc[3]],
                kind: CallKind::Dynamic,
            },
        );
        push_void(&mut m, b_oc, Op::Return { value: None });
    }

    // Sibling 1: `class a extends ViewPU` -> `this.a = new webview.WebviewController()`
    let (f_a_ctor, b_ac, p_ac) =
        add_func(&mut m, cid, "#~@0=#a", FunctionKind::Constructor, 3, None);
    {
        let wv_mod = push_val(
            &mut m,
            b_ac,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let k_wvc = m.sym.intern("WebviewController");
        let wvc_cls = push_val(
            &mut m,
            b_ac,
            Op::LoadProp {
                object: wv_mod,
                name: k_wvc,
            },
        );
        let ctrl = push_val(
            &mut m,
            b_ac,
            Op::Call {
                callee: wvc_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let k_a = m.sym.intern("a");
        push_void(
            &mut m,
            b_ac,
            Op::StoreProp {
                object: p_ac[2],
                name: k_a,
                value: ctrl,
            },
        );
        push_void(&mut m, b_ac, Op::Return { value: None });
    }
    let (f_a_appear, b_aa, p_aa) = add_func(
        &mut m,
        cid,
        "#~@0>#aboutToAppear",
        FunctionKind::Function,
        3,
        None,
    );
    let sink_call_a = {
        let app_st = push_global(&mut m, b_aa, "AppStorage");
        let k_get = m.sym.intern("get");
        let get_fn = push_val(
            &mut m,
            b_aa,
            Op::LoadProp {
                object: app_st,
                name: k_get,
            },
        );
        let key_s = push_str(&mut m, b_aa, "k");
        let tainted = push_val(
            &mut m,
            b_aa,
            Op::Call {
                callee: get_fn,
                this: Some(app_st),
                args: vec![key_s],
                kind: CallKind::Dynamic,
            },
        );
        let k_a = m.sym.intern("a");
        let recv = push_val(
            &mut m,
            b_aa,
            Op::LoadProp {
                object: p_aa[2],
                name: k_a,
            },
        );
        let k_lu = m.sym.intern("loadUrl");
        let lu_fn = push_val(
            &mut m,
            b_aa,
            Op::LoadProp {
                object: recv,
                name: k_lu,
            },
        );
        let v = push_val(
            &mut m,
            b_aa,
            Op::Call {
                callee: lu_fn,
                this: Some(recv),
                args: vec![tainted],
                kind: CallKind::Dynamic,
            },
        );
        let ValueDef::Inst(call_iid) = m.value(v).unwrap().def else {
            unreachable!()
        };
        push_void(&mut m, b_aa, Op::Return { value: None });
        call_iid
    };

    // Sibling 2: `class b extends ViewPU` -> `this.a = new c()` (SafeBoxHelper)
    let (f_b_ctor, b_bc, p_bc) =
        add_func(&mut m, cid, "#~@1=#b", FunctionKind::Constructor, 3, None);
    let (f_b_appear, b_ba, p_ba) = add_func(
        &mut m,
        cid,
        "#~@1>#aboutToAppear",
        FunctionKind::Function,
        3,
        None,
    );
    let safe_call_b = {
        let app_st = push_global(&mut m, b_ba, "AppStorage");
        let k_get = m.sym.intern("get");
        let get_fn = push_val(
            &mut m,
            b_ba,
            Op::LoadProp {
                object: app_st,
                name: k_get,
            },
        );
        let key_s = push_str(&mut m, b_ba, "k");
        let tainted = push_val(
            &mut m,
            b_ba,
            Op::Call {
                callee: get_fn,
                this: Some(app_st),
                args: vec![key_s],
                kind: CallKind::Dynamic,
            },
        );
        let k_a = m.sym.intern("a");
        let recv = push_val(
            &mut m,
            b_ba,
            Op::LoadProp {
                object: p_ba[2],
                name: k_a,
            },
        );
        let k_lu = m.sym.intern("loadUrl");
        let lu_fn = push_val(
            &mut m,
            b_ba,
            Op::LoadProp {
                object: recv,
                name: k_lu,
            },
        );
        let v = push_val(
            &mut m,
            b_ba,
            Op::Call {
                callee: lu_fn,
                this: Some(recv),
                args: vec![tainted],
                kind: CallKind::Dynamic,
            },
        );
        let ValueDef::Inst(call_iid) = m.value(v).unwrap().def else {
            unreachable!()
        };
        push_void(&mut m, b_ba, Op::Return { value: None });
        call_iid
    };

    let (f_main, b_main, _) = add_func(&mut m, cid, "func_main_0", FunctionKind::Function, 3, None);
    {
        // Lexical slot 0 holds `class c` so `b`'s ctor instantiates `new c()`.
        let _ = push_val(
            &mut m,
            b_main,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let s_lu = m.sym.intern("loadUrl");
        let c_lu = m.consts.push(Const::String(s_lu));
        let m_lu = m.consts.push(Const::method_ref(f_safe_load));
        let mem_safe = m.consts.push_array(vec![c_lu, m_lu]);
        let safe_cls = push_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_safe_ctor,
                heritage: None,
                members: mem_safe,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        push_void(
            &mut m,
            b_main,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: safe_cls,
                kind: LexEnvKind::Plain,
            },
        );

        // Populate `f_b_ctor`: `this.a = new c()`
        let safe_cls_in_b = push_val(
            &mut m,
            b_bc,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let safe_inst = push_val(
            &mut m,
            b_bc,
            Op::Call {
                callee: safe_cls_in_b,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let k_a = m.sym.intern("a");
        push_void(
            &mut m,
            b_bc,
            Op::StoreProp {
                object: p_bc[2],
                name: k_a,
                value: safe_inst,
            },
        );
        push_void(&mut m, b_bc, Op::Return { value: None });

        // Define Ability + sibling ViewPU classes `a` and `b`.
        let uiab = push_global(&mut m, b_main, "UIAbility");
        let s_oc = m.sym.intern("onCreate");
        let c_oc = m.consts.push(Const::String(s_oc));
        let m_oc = m.consts.push(Const::method_ref(f_on_create));
        let mem_ab = m.consts.push_array(vec![c_oc, m_oc]);
        let _ = push_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ab_ctor,
                heritage: Some(uiab),
                members: mem_ab,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );

        let vpu = push_global(&mut m, b_main, "ViewPU");
        let s_app = m.sym.intern("aboutToAppear");
        let c_app = m.consts.push(Const::String(s_app));
        let m_a_app = m.consts.push(Const::method_ref(f_a_appear));
        let mem_a = m.consts.push_array(vec![c_app, m_a_app]);
        let _ = push_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_a_ctor,
                heritage: Some(vpu),
                members: mem_a,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );

        let m_b_app = m.consts.push(Const::method_ref(f_b_appear));
        let mem_b = m.consts.push_array(vec![c_app, m_b_app]);
        let _ = push_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_b_ctor,
                heritage: Some(vpu),
                members: mem_b,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let _ = f_main;
        push_void(&mut m, b_main, Op::Return { value: None });
    }

    let rep = run_taint(&m, &ohos_preset());
    assert!(
        rep.hits.iter().any(|h| h.call == sink_call_a),
        "expected class `a` WebviewController.loadUrl sink hit: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == safe_call_b),
        "sibling class `b` SafeBox.a.loadUrl must NOT suffer false positive from class `a`'s `.a`: {:?}",
        rep.hits
    );
}

#[cfg(feature = "taint")]
#[test]
fn arkguard_blackbox_cross_record_uiability_base_http_viewv2_closure_and_symbolication() {
    use erek_model_ohos::ohos_preset;
    use erek_taint::driver::run_taint;

    let mut m = Module::new();

    // Record 0: Obfuscated UIAbility (`./ets/a/b.ets` in `module.json`, no `extends UIAbility`).
    let c_ab = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/a/b;");
    let (f_ab_ctor, b_abc, _) = add_func(
        &mut m,
        c_ab,
        "#~@0=#a",
        FunctionKind::Constructor,
        3,
        Some((3, 8)),
    );
    push_void(&mut m, b_abc, Op::Return { value: None });
    let (f_on_create, b_oc, p_oc) = add_func(
        &mut m,
        c_ab,
        "#~@0>#onCreate",
        FunctionKind::Function,
        4,
        Some((10, 18)),
    );
    {
        let app_st = push_global(&mut m, b_oc, "AppStorage");
        let k_soc = m.sym.intern("setOrCreate");
        let soc_fn = push_val(
            &mut m,
            b_oc,
            Op::LoadProp {
                object: app_st,
                name: k_soc,
            },
        );
        let key_s = push_str(&mut m, b_oc, "leakUrl");
        let _ = push_val(
            &mut m,
            b_oc,
            Op::Call {
                callee: soc_fn,
                this: Some(app_st),
                args: vec![key_s, p_oc[3]],
                kind: CallKind::Dynamic,
            },
        );
        push_void(&mut m, b_oc, Op::Return { value: None });
    }
    let (_, b_ab_main, _) = add_func(&mut m, c_ab, "func_main_0", FunctionKind::Function, 3, None);
    {
        let s_oc = m.sym.intern("onCreate");
        let c_oc = m.consts.push(Const::String(s_oc));
        let m_oc = m.consts.push(Const::method_ref(f_on_create));
        let mem = m.consts.push_array(vec![c_oc, m_oc]);
        let _ = push_val(
            &mut m,
            b_ab_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ab_ctor,
                heritage: None,
                members: mem,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        push_void(&mut m, b_ab_main, Op::Return { value: None });
    }

    // Record 1: Obfuscated base class `export class a extends ViewV2` (`this.a = http.createHttp()`).
    let c_base = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/c/d;");
    {
        let rec_sym = m.sym.intern("@bundle:com.demo.app/entry/ets/c/d");
        let spec_net = m.sym.intern("@kit.NetworkKit");
        let sym_http = m.sym.intern("http");
        let sym_b = m.sym.intern("b");
        let sym_a = m.sym.intern("a");
        m.add_module_record(ModuleRecord {
            name: rec_sym,
            owner_class: Some(c_base),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    local_name: sym_b,
                    import_name: sym_http,
                    module_request: spec_net,
                }],
                exports: vec![ExportDecl::Local {
                    local_name: sym_a,
                    export_name: sym_a,
                }],
                module_requests: vec![ModuleRequest {
                    specifier: spec_net,
                    lazy: false,
                }],
            }),
        });
    }
    let (f_base_ctor, b_bc, p_bc) = add_func(
        &mut m,
        c_base,
        "#~@0=#a",
        FunctionKind::Constructor,
        3,
        Some((4, 14)),
    );
    {
        let http_ns = push_val(
            &mut m,
            b_bc,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let k_ch = m.sym.intern("createHttp");
        let ch_fn = push_val(
            &mut m,
            b_bc,
            Op::LoadProp {
                object: http_ns,
                name: k_ch,
            },
        );
        let client = push_val(
            &mut m,
            b_bc,
            Op::Call {
                callee: ch_fn,
                this: Some(http_ns),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        let k_a = m.sym.intern("a");
        push_void(
            &mut m,
            b_bc,
            Op::StoreProp {
                object: p_bc[2],
                name: k_a,
                value: client,
            },
        );
        push_void(
            &mut m,
            b_bc,
            Op::Return {
                value: Some(p_bc[2]),
            },
        );
    }
    let (f_base_main, b_bm, _) = add_func(
        &mut m,
        c_base,
        "func_main_0",
        FunctionKind::Function,
        3,
        None,
    );
    {
        let mid = m.classes[c_base.index()].module_record.unwrap();
        m.module_records[mid.index()].entry_func = Some(f_base_main);
        let vv2 = push_global(&mut m, b_bm, "ViewV2");
        let mem = m.consts.push_array(Vec::new());
        let base_cls = push_val(
            &mut m,
            b_bm,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_base_ctor,
                heritage: Some(vv2),
                members: mem,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        push_void(
            &mut m,
            b_bm,
            Op::StoreModuleVar {
                index: 0,
                value: base_cls,
            },
        );
        push_void(&mut m, b_bm, Op::Return { value: None });
    }

    // Record 2: Obfuscated ViewV2 subclass `class b extends a` (`ViewV2.observeComponentCreation2`).
    let c_sub = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/e/f;");
    {
        let rec_sym = m.sym.intern("@bundle:com.demo.app/entry/ets/e/f");
        let spec_base = m.sym.intern("@bundle:com.demo.app/entry/ets/c/d");
        let sym_a = m.sym.intern("a");
        m.add_module_record(ModuleRecord {
            name: rec_sym,
            owner_class: Some(c_sub),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    local_name: sym_a,
                    import_name: sym_a,
                    module_request: spec_base,
                }],
                exports: Vec::new(),
                module_requests: vec![ModuleRequest {
                    specifier: spec_base,
                    lazy: false,
                }],
            }),
        });
    }
    let (f_sub_ctor, b_sc, p_sc) = add_func(
        &mut m,
        c_sub,
        "#~@0=#b",
        FunctionKind::Constructor,
        3,
        Some((5, 12)),
    );
    {
        let sub_this = push_val(
            &mut m,
            b_sc,
            Op::Call {
                callee: p_sc[0],
                this: None,
                args: Vec::new(),
                kind: CallKind::Super,
            },
        );
        push_void(
            &mut m,
            b_sc,
            Op::Return {
                value: Some(sub_this),
            },
        );
    }
    let (f_obs_cb, b_cb, _) = add_func(
        &mut m,
        c_sub,
        "#~@0>#^1",
        FunctionKind::Arrow,
        5,
        Some((18, 30)),
    );
    let sink_req_call = {
        let that = push_val(
            &mut m,
            b_cb,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let app_st = push_global(&mut m, b_cb, "AppStorage");
        let k_get = m.sym.intern("get");
        let get_fn = push_val(
            &mut m,
            b_cb,
            Op::LoadProp {
                object: app_st,
                name: k_get,
            },
        );
        let key_s = push_str(&mut m, b_cb, "leakUrl");
        let tainted = push_val(
            &mut m,
            b_cb,
            Op::Call {
                callee: get_fn,
                this: Some(app_st),
                args: vec![key_s],
                kind: CallKind::Dynamic,
            },
        );
        let k_a = m.sym.intern("a");
        let client = push_val(
            &mut m,
            b_cb,
            Op::LoadProp {
                object: that,
                name: k_a,
            },
        );
        let k_req = m.sym.intern("request");
        let req_fn = push_val(
            &mut m,
            b_cb,
            Op::LoadProp {
                object: client,
                name: k_req,
            },
        );
        let v = push_val(
            &mut m,
            b_cb,
            Op::Call {
                callee: req_fn,
                this: Some(client),
                args: vec![tainted],
                kind: CallKind::Dynamic,
            },
        );
        let ValueDef::Inst(call_iid) = m.value(v).unwrap().def else {
            unreachable!()
        };
        push_void(&mut m, b_cb, Op::Return { value: None });
        call_iid
    };
    let (f_render, b_ren, p_ren) = add_func(
        &mut m,
        c_sub,
        "#~@0>#initialRender",
        FunctionKind::Function,
        3,
        Some((15, 35)),
    );
    {
        let _ = push_val(
            &mut m,
            b_ren,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 1,
                kind: LexEnvKind::Plain,
            },
        );
        push_void(
            &mut m,
            b_ren,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: p_ren[2],
                kind: LexEnvKind::Plain,
            },
        );
        let df = push_val(
            &mut m,
            b_ren,
            Op::DefineFunc {
                body: f_obs_cb,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        let cl = push_val(&mut m, b_ren, Op::AllocClosure { func: df });
        let vv2 = push_global(&mut m, b_ren, "ViewV2");
        let k_obs = m.sym.intern("observeComponentCreation2");
        let obs_fn = push_val(
            &mut m,
            b_ren,
            Op::LoadProp {
                object: vv2,
                name: k_obs,
            },
        );
        let _ = push_val(
            &mut m,
            b_ren,
            Op::Call {
                callee: obs_fn,
                this: Some(vv2),
                args: vec![cl],
                kind: CallKind::Dynamic,
            },
        );
        push_void(&mut m, b_ren, Op::Return { value: None });
    }
    let (f_sub_main, b_sm, _) = add_func(
        &mut m,
        c_sub,
        "func_main_0",
        FunctionKind::Function,
        3,
        None,
    );
    {
        let mid = m.classes[c_sub.index()].module_record.unwrap();
        m.module_records[mid.index()].entry_func = Some(f_sub_main);
        let base_imp = push_val(
            &mut m,
            b_sm,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let s_ir = m.sym.intern("initialRender");
        let c_ir = m.consts.push(Const::String(s_ir));
        let m_ir = m.consts.push(Const::method_ref(f_render));
        let mem = m.consts.push_array(vec![c_ir, m_ir]);
        let _ = push_val(
            &mut m,
            b_sm,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_sub_ctor,
                heritage: Some(base_imp),
                members: mem,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        push_void(&mut m, b_sm, Op::Return { value: None });
    }

    let mut cfg = ohos_preset();
    cfg.manifest_json = Some(
        r##"{"module": {"abilities": [{"name": "EntryAbility", "srcEntry": "./ets/a/b.ets"}]}}"##
            .to_string(),
    );
    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.call == sink_req_call),
        "expected 100% black-box recall from obfuscated UIAbility -> AppStorage -> BaseNetView.a -> ViewV2.observeComponentCreation2 http.request: {:?}",
        rep.hits
    );

    let cache = NameCache::from_json_str(
        r##"{
            "entryPackageInfo": "entry|1.0.0",
            "PropertyCache": { "httpClient": "a" },
            "entry/src/main/ets/entryability/EntryAbility.ets": {
                "obfName": "entry/src/main/ets/a/b.ts",
                "IdentifierCache": { "#EntryAbility": "a" }
            },
            "entry/src/main/ets/base/BaseNetView.ets": {
                "obfName": "entry/src/main/ets/c/d.ts",
                "IdentifierCache": { "#BaseNetView": "a", "#http": "b" }
            },
            "entry/src/main/ets/pages/ProfileView.ets": {
                "obfName": "entry/src/main/ets/e/f.ts",
                "IdentifierCache": { "#ProfileView": "b" }
            }
        }"##,
    )
    .expect("parse multi-file NameCache");

    assert_eq!(cache.symbolicate_property("a"), Some("httpClient"));
    assert_eq!(
        cache.symbolicate_function(&m, f_on_create).as_deref(),
        Some("entry/src/main/ets/entryability/EntryAbility.ets:EntryAbility.onCreate")
    );
    assert_eq!(
        cache.symbolicate_function(&m, f_base_ctor).as_deref(),
        Some("entry/src/main/ets/base/BaseNetView.ets:BaseNetView")
    );
    assert_eq!(
        cache.symbolicate_function(&m, f_obs_cb).as_deref(),
        Some("entry/src/main/ets/pages/ProfileView.ets:ProfileView.initialRender")
    );
}

#[cfg(feature = "decompile")]
#[test]
fn arkguard_graybox_name_cache_split_modules_and_arkui_restoration_without_corrupting_literals() {
    use std::sync::Arc;

    use erek_decompile::split::{SplitFileKind, decompile_module_split};
    use erek_model_ohos::decompile::arkui_emit_options;

    let mut m = Module::new();

    // Record 0: Obfuscated utility module `L@bundle:com.demo.app/entry/ets/u/f;`
    // -> `entry/src/main/ets/utils/Format.ets`
    let c_util = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/u/f;");
    {
        let rec_sym = m.sym.intern("@bundle:com.demo.app/entry/ets/u/f");
        let sym_a = m.sym.intern("a");
        m.add_module_record(ModuleRecord {
            name: rec_sym,
            owner_class: Some(c_util),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: sym_a,
                    export_name: sym_a,
                }],
                module_requests: Vec::new(),
            }),
        });
    }
    let (f_fmt, b_fmt, p_fmt) = add_func(
        &mut m,
        c_util,
        "#*#a",
        FunctionKind::Function,
        4,
        Some((5, 14)),
    );
    {
        if let Some(dbg) = m.functions[f_fmt.index()].debug.as_mut() {
            dbg.param_names = vec![
                m.sym.intern("4funcObj"),
                m.sym.intern("new.target"),
                m.sym.intern("this"),
                m.sym.intern("x"),
            ];
        }
        let sn_sym = m.sym.intern("a");
        let c_sn = m.consts.push(Const::String(sn_sym));
        let arr_sn = m.consts.push_array(vec![c_sn]);
        let _ = push_val_loc(
            &mut m,
            b_fmt,
            Op::NewLexEnvWithName {
                parent: EnvBase::Current,
                num_vars: 1,
                scope_names: arr_sn,
            },
            Some(6),
        );
        let k_p = m.sym.intern("p");
        let k_q = m.sym.intern("q");
        let ck_p = m.consts.push(Const::String(k_p));
        let ck_q = m.consts.push(Const::String(k_q));
        let lit_a_sym = m.sym.intern("a");
        let cv_lit_a = m.consts.push(Const::String(lit_a_sym));
        let shape = m.consts.push_object([
            ObjectEntry::new(ck_p, cv_lit_a),
            ObjectEntry::new(ck_q, cv_lit_a),
        ]);
        let obj = push_val(&mut m, b_fmt, Op::AllocObject { shape });
        let del_key = push_str(&mut m, b_fmt, "q");
        let _ = push_val(
            &mut m,
            b_fmt,
            Op::DeleteProp {
                object: obj,
                key: del_key,
            },
        );
        push_void(
            &mut m,
            b_fmt,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: p_fmt[3],
                kind: LexEnvKind::Plain,
            },
        );
        let read_lex = push_val(
            &mut m,
            b_fmt,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let k_p2 = m.sym.intern("p");
        push_void(
            &mut m,
            b_fmt,
            Op::StoreProp {
                object: obj,
                name: k_p2,
                value: read_lex,
            },
        );
        push_void(&mut m, b_fmt, Op::Return { value: Some(obj) });
    }
    let (f_util_main, b_um, _) = add_func(
        &mut m,
        c_util,
        "func_main_0",
        FunctionKind::Function,
        3,
        None,
    );
    {
        let mid = m.classes[c_util.index()].module_record.unwrap();
        m.module_records[mid.index()].entry_func = Some(f_util_main);
        let df = push_val(
            &mut m,
            b_um,
            Op::DefineFunc {
                body: f_fmt,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let cl = push_val(&mut m, b_um, Op::AllocClosure { func: df });
        push_void(
            &mut m,
            b_um,
            Op::StoreModuleVar {
                index: 0,
                value: cl,
            },
        );
        push_void(&mut m, b_um, Op::Return { value: None });
    }

    // Record 1: Obfuscated ArkUI page `L@bundle:com.demo.app/entry/ets/g/c;`
    // -> `entry/src/main/ets/pages/UserCard.ets`
    let c_page = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/g/c;");
    {
        let rec_sym = m.sym.intern("@bundle:com.demo.app/entry/ets/g/c");
        let spec_util = m.sym.intern("@bundle:com.demo.app/entry/ets/u/f");
        let spec_net = m.sym.intern("@kit.NetworkKit");
        let sym_a = m.sym.intern("a");
        let sym_b = m.sym.intern("b");
        let sym_h = m.sym.intern("h");
        let sym_http = m.sym.intern("http");
        m.add_module_record(ModuleRecord {
            name: rec_sym,
            owner_class: Some(c_page),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![
                    ImportDecl::Regular {
                        local_name: sym_b,
                        import_name: sym_a,
                        module_request: spec_util,
                    },
                    ImportDecl::Regular {
                        local_name: sym_h,
                        import_name: sym_http,
                        module_request: spec_net,
                    },
                ],
                exports: Vec::new(),
                module_requests: vec![
                    ModuleRequest {
                        specifier: spec_util,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: spec_net,
                        lazy: false,
                    },
                ],
            }),
        });
    }
    let (f_card_ctor, b_cc, p_cc) = add_func(
        &mut m,
        c_page,
        "#~@0=#a",
        FunctionKind::Constructor,
        3,
        Some((4, 12)),
    );
    {
        let obs_cls = push_global(&mut m, b_cc, "ObservedPropertySimplePU");
        let init_str_a = push_str(&mut m, b_cc, "a");
        let tag_str_a = push_str(&mut m, b_cc, "a");
        let obs_inst = push_val(
            &mut m,
            b_cc,
            Op::Call {
                callee: obs_cls,
                this: None,
                args: vec![init_str_a, p_cc[2], tag_str_a],
                kind: CallKind::New,
            },
        );
        let k_d = m.sym.intern("d");
        push_void(
            &mut m,
            b_cc,
            Op::StoreProp {
                object: p_cc[2],
                name: k_d,
                value: obs_inst,
            },
        );
        push_void(&mut m, b_cc, Op::Return { value: None });
    }
    // Two methods BOTH obfuscated to `"a"` on different line ranges!
    let (f_m1, b_m1, _) = add_func(
        &mut m,
        c_page,
        "#~@0>#a",
        FunctionKind::Function,
        3,
        Some((20, 25)),
    );
    {
        let imp_fn = push_val(
            &mut m,
            b_m1,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let arg_a = push_str(&mut m, b_m1, "a");
        let res = push_val(
            &mut m,
            b_m1,
            Op::Call {
                callee: imp_fn,
                this: None,
                args: vec![arg_a],
                kind: CallKind::Direct,
            },
        );
        push_void(&mut m, b_m1, Op::Return { value: Some(res) });
    }
    let (f_m2, b_m2, _) = add_func(
        &mut m,
        c_page,
        "#~@0>#a",
        FunctionKind::Function,
        3,
        Some((30, 35)),
    );
    {
        // External SDK `@kit.NetworkKit` `http.createHttp()` must remain untouched even if
        // `"createHttp"` were never in PropertyCache (and `h` local import restores to `http`).
        let sdk_http = push_val(
            &mut m,
            b_m2,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::External,
            },
        );
        let k_ch = m.sym.intern("createHttp");
        let ch_fn = push_val(
            &mut m,
            b_m2,
            Op::LoadProp {
                object: sdk_http,
                name: k_ch,
            },
        );
        let client = push_val(
            &mut m,
            b_m2,
            Op::Call {
                callee: ch_fn,
                this: Some(sdk_http),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        push_void(
            &mut m,
            b_m2,
            Op::Return {
                value: Some(client),
            },
        );
    }
    let (f_txt_obs, b_tx, _) = add_func(
        &mut m,
        c_page,
        "#~@0>#^1",
        FunctionKind::Arrow,
        5,
        Some((40, 44)),
    );
    {
        let txt = push_global(&mut m, b_tx, "Text");
        let k_cr = m.sym.intern("create");
        let cr_fn = push_val(
            &mut m,
            b_tx,
            Op::LoadProp {
                object: txt,
                name: k_cr,
            },
        );
        let lit_a = push_str(&mut m, b_tx, "a");
        let _ = push_val(
            &mut m,
            b_tx,
            Op::Call {
                callee: cr_fn,
                this: Some(txt),
                args: vec![lit_a],
                kind: CallKind::Dynamic,
            },
        );
        let k_pop = m.sym.intern("pop");
        let pop_fn = push_val(
            &mut m,
            b_tx,
            Op::LoadProp {
                object: txt,
                name: k_pop,
            },
        );
        let _ = push_val(
            &mut m,
            b_tx,
            Op::Call {
                callee: pop_fn,
                this: Some(txt),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        push_void(&mut m, b_tx, Op::Return { value: None });
    }
    let (f_render, b_ir, p_ir) = add_func(
        &mut m,
        c_page,
        "#~@0>#initialRender",
        FunctionKind::Function,
        3,
        Some((38, 48)),
    );
    {
        let k_obs = m.sym.intern("observeComponentCreation2");
        let obs_fn = push_val(
            &mut m,
            b_ir,
            Op::LoadProp {
                object: p_ir[2],
                name: k_obs,
            },
        );
        let df = push_val(
            &mut m,
            b_ir,
            Op::DefineFunc {
                body: f_txt_obs,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        let cl = push_val(&mut m, b_ir, Op::AllocClosure { func: df });
        let txt_g = push_global(&mut m, b_ir, "Text");
        let _ = push_val(
            &mut m,
            b_ir,
            Op::Call {
                callee: obs_fn,
                this: Some(p_ir[2]),
                args: vec![cl, txt_g],
                kind: CallKind::Dynamic,
            },
        );
        push_void(&mut m, b_ir, Op::Return { value: None });
    }
    let (f_page_main, b_pm, _) = add_func(
        &mut m,
        c_page,
        "func_main_0",
        FunctionKind::Function,
        3,
        None,
    );
    {
        let mid = m.classes[c_page.index()].module_record.unwrap();
        m.module_records[mid.index()].entry_func = Some(f_page_main);
        let vpu = push_global(&mut m, b_pm, "ViewPU");
        let s_a = m.sym.intern("a");
        let s_ir = m.sym.intern("initialRender");
        let ca1 = m.consts.push(Const::String(s_a));
        let mm1 = m.consts.push(Const::method_ref(f_m1));
        let ca2 = m.consts.push(Const::String(s_a));
        let mm2 = m.consts.push(Const::method_ref(f_m2));
        let cir = m.consts.push(Const::String(s_ir));
        let mir = m.consts.push(Const::method_ref(f_render));
        let members = m.consts.push_array(vec![ca1, mm1, ca2, mm2, cir, mir]);
        let cls_val = push_val(
            &mut m,
            b_pm,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_card_ctor,
                heritage: Some(vpu),
                members,
                member_attrs: Vec::new(),
                count: 3,
            })),
        );
        let reg = push_global(&mut m, b_pm, "registerNamedRoute");
        let empty_s = push_str(&mut m, b_pm, "");
        let _ = push_val(
            &mut m,
            b_pm,
            Op::Call {
                callee: reg,
                this: None,
                args: vec![cls_val, empty_s],
                kind: CallKind::Direct,
            },
        );
        push_void(&mut m, b_pm, Op::Return { value: None });
    }

    // Record 2: `--merge-abc` JSON asset record (`jsonFileContent` must remain 100% untouched).
    let c_json = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/raw/cfg;");
    let raw_json_payload = r##"{"a": "a", "d": 1}"##;
    {
        let jf_name = m.sym.intern("jsonFileContent");
        let jf_val_sym = m.sym.intern(raw_json_payload);
        let jf_cid = m.consts.push(Const::String(jf_val_sym));
        m.classes[c_json.index()].fields.push(FieldData {
            name: jf_name,
            ty: Ty::Any,
            modifiers: Modifiers::STATIC,
            initial_value: Some(jf_cid),
            annotations: Vec::new(),
        });
    }

    let orig_consts_len = m.consts.len();
    let orig_consts_snapshot: Vec<Const> = (0..orig_consts_len)
        .map(|i| {
            m.consts
                .get(ConstId::new(i as u32))
                .unwrap()
                .to_owned_const()
        })
        .collect();

    let cache = NameCache::from_json_str(
        r##"{
            "entryPackageInfo": "entry|1.0.0",
            "PropertyCache": {
                "__count": "d",
                "badgeText": "p",
                "tempFlag": "q",
                "corruptedSdkIfApplied": "createHttp"
            },
            "FileNameCache": {
                "utils": "u",
                "Format": "f",
                "pages": "g",
                "UserCard": "c"
            },
            "entry/src/main/ets/utils/Format.ets": {
                "obfName": "entry/src/main/ets/u/f.ts",
                "IdentifierCache": {
                    "#formatLabel": "a",
                    "#formatLabel#rawText": "x",
                    "#formatLabel#formatted:6:12": "a"
                }
            },
            "entry/src/main/ets/pages/UserCard.ets": {
                "obfName": "entry/src/main/ets/g/c.ts",
                "IdentifierCache": {
                    "#UserCard": "a",
                    "#formatLabel": "b",
                    "#http": "h"
                },
                "MemberMethodCache": {
                    "UserCard#onPrimaryTap:20:25": "a",
                    "UserCard#onSecondaryTap:30:35": "a"
                }
            }
        }"##,
    )
    .expect("parse gray-box NameCache");

    let apply_stats = cache.apply_to_module(&mut m);
    assert_eq!(apply_stats.matched_records, 2);
    assert!(apply_stats.restored_functions >= 4);
    assert!(apply_stats.restored_locals >= 2);
    assert!(apply_stats.restored_properties >= 4);
    assert!(apply_stats.restored_exports_imports >= 2);

    // Non-corruption invariant: zero in-place mutation of pre-existing `module.consts`!
    for (idx, before) in orig_consts_snapshot.iter().enumerate() {
        assert_eq!(
            m.consts.get(ConstId::new(idx as u32)),
            Some(before.as_view()),
            "existing ConstId({idx}) was mutated in place!"
        );
    }

    let mut opts = arkui_emit_options();
    opts.record_path_map = Some(Arc::new(cache.to_record_path_map()));
    let split = decompile_module_split(&m, &opts);

    let util_file = split
        .files
        .iter()
        .find(|f| f.rel_path.ends_with("utils/Format.ets"))
        .unwrap_or_else(|| {
            panic!(
                "missing restored utils/Format.ets in {:?}",
                split.files.iter().map(|f| &f.rel_path).collect::<Vec<_>>()
            )
        });
    assert!(
        util_file.text.contains("formatLabel"),
        "Format.ets:\n{}",
        util_file.text
    );
    assert!(
        util_file.text.contains("rawText"),
        "Format.ets:\n{}",
        util_file.text
    );
    assert!(
        util_file.text.contains("formatted"),
        "Format.ets:\n{}",
        util_file.text
    );
    assert!(
        util_file.text.contains("badgeText"),
        "Format.ets:\n{}",
        util_file.text
    );
    assert!(
        util_file.text.contains("tempFlag"),
        "Format.ets:\n{}",
        util_file.text
    );
    assert!(
        util_file.text.contains("\"a\""),
        "string literal \"a\" in object value must stay untouched:\n{}",
        util_file.text
    );

    let page_file = split
        .files
        .iter()
        .find(|f| f.rel_path.ends_with("pages/UserCard.ets"))
        .unwrap_or_else(|| {
            panic!(
                "missing restored pages/UserCard.ets in {:?}",
                split.files.iter().map(|f| &f.rel_path).collect::<Vec<_>>()
            )
        });
    assert!(
        page_file.text.contains("../utils/Format"),
        "UserCard.ets:\n{}",
        page_file.text
    );
    assert!(
        page_file.text.contains("formatLabel"),
        "UserCard.ets:\n{}",
        page_file.text
    );
    assert!(
        page_file.text.contains("@Entry"),
        "UserCard.ets:\n{}",
        page_file.text
    );
    assert!(
        page_file.text.contains("@Component"),
        "UserCard.ets:\n{}",
        page_file.text
    );
    assert!(
        page_file.text.contains("struct UserCard"),
        "UserCard.ets:\n{}",
        page_file.text
    );
    assert!(
        page_file.text.contains("@State count: any = \"a\""),
        "UserCard.ets:\n{}",
        page_file.text
    );
    assert!(
        page_file.text.contains("onPrimaryTap"),
        "UserCard.ets:\n{}",
        page_file.text
    );
    assert!(
        page_file.text.contains("onSecondaryTap"),
        "UserCard.ets:\n{}",
        page_file.text
    );
    assert!(
        page_file.text.contains("Text(\"a\")"),
        "UserCard.ets:\n{}",
        page_file.text
    );
    assert!(
        page_file.text.contains("createHttp") && !page_file.text.contains("corruptedSdkIfApplied"),
        "external SDK LoadProp must never be corrupted by PropertyCache:\n{}",
        page_file.text
    );

    let json_file = split
        .files
        .iter()
        .find(|f| f.kind == SplitFileKind::Json)
        .expect("JSON asset record");
    assert_eq!(json_file.text.trim_end(), raw_json_payload);
}

#[test]
fn name_cache_isolates_uncovered_har_restores_getter_tdz_rel_import_and_skips_unmatched_module() {
    use erek_ir::function::LocalScope;

    // Omit `entryPackageInfo` to also verify `effective_entry_pkg()` infers `"entry"`
    // from the unique shared `<mod>` prefix across `self.files`.
    let cache = NameCache::from_json_str(
        r##"{
            "PropertyCache": {
                "userName": "a",
                "corruptedSdkReq": "request",
                "corruptedSdkCreate": "createHttp"
            },
            "entry/src/main/ets/utils/Format.ets": {
                "obfName": "entry/src/main/ets/u/f.ts",
                "IdentifierCache": { "#formatName": "a" }
            },
            "entry/src/main/ets/pages/Profile.ets": {
                "obfName": "entry/src/main/ets/a/b.ts",
                "IdentifierCache": {
                    "#ProfileCard": "c",
                    "#ProfileCard#tdzVal": "z",
                    "#dupHelper:40:45": "d",
                    "#dupHelper#scopedTmp:41:43": "v"
                },
                "MemberMethodCache": {
                    "ProfileCard#loadData": "m"
                }
            }
        }"##,
    )
    .expect("parse NameCache");

    let mut m = Module::new();

    // Record 0: `entry/ets/u/f` (utility exporting `a` -> `formatName`).
    let c_util = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/u/f;");
    {
        let rec_sym = m.sym.intern("@bundle:com.demo.app/entry/ets/u/f");
        let sym_a = m.sym.intern("a");
        m.add_module_record(ModuleRecord {
            name: rec_sym,
            owner_class: Some(c_util),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: sym_a,
                    export_name: sym_a,
                }],
                module_requests: Vec::new(),
            }),
        });
    }

    // Record 1: `entry/ets/a/b` (matched in NameCache -> `entry/src/main/ets/pages/Profile.ets`).
    let c_entry = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/a/b;");
    {
        let rec_sym = m.sym.intern("@bundle:com.demo.app/entry/ets/a/b");
        let rel_util = m.sym.intern("../u/f");
        let spec_net = m.sym.intern("@kit.NetworkKit");
        let sym_a = m.sym.intern("a");
        let sym_b = m.sym.intern("b");
        let sym_http = m.sym.intern("http");
        m.add_module_record(ModuleRecord {
            name: rec_sym,
            owner_class: Some(c_entry),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![
                    ImportDecl::Regular {
                        local_name: sym_b,
                        import_name: sym_a,
                        module_request: rel_util,
                    },
                    ImportDecl::Regular {
                        local_name: sym_http,
                        import_name: sym_http,
                        module_request: spec_net,
                    },
                ],
                exports: Vec::new(),
                module_requests: vec![
                    ModuleRequest {
                        specifier: rel_util,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: spec_net,
                        lazy: false,
                    },
                ],
            }),
        });
    }
    let (f_e_ctor, b_ec, _) = add_func(
        &mut m,
        c_entry,
        "#~@0=#c",
        FunctionKind::Constructor,
        3,
        None,
    );
    push_void(&mut m, b_ec, Op::Return { value: None });
    let (f_e_get, b_eg, p_eg) = add_func(&mut m, c_entry, "#~@0>#a", FunctionKind::Getter, 3, None);
    let e_load_prop_iid = {
        let k_a = m.sym.intern("a");
        let v = push_val(
            &mut m,
            b_eg,
            Op::LoadProp {
                object: p_eg[2],
                name: k_a,
            },
        );
        let ValueDef::Inst(iid) = m.value(v).unwrap().def else {
            unreachable!()
        };
        push_void(&mut m, b_eg, Op::Return { value: Some(v) });
        iid
    };
    let (f_e_m, b_em, p_em) = add_func(&mut m, c_entry, "#~@0>#m", FunctionKind::Function, 4, None);
    let (tdz_iid, sdk_req_load_iid, sdk_store_iid) = {
        let z_val = push_str(&mut m, b_em, "z");
        let tdz = push_void(
            &mut m,
            b_em,
            Op::ThrowUndefinedIfHole {
                name: z_val,
                value: p_em[3],
            },
        );
        let http_ns = push_val(
            &mut m,
            b_em,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::External,
            },
        );
        let k_ch = m.sym.intern("createHttp");
        let ch_fn = push_val(
            &mut m,
            b_em,
            Op::LoadProp {
                object: http_ns,
                name: k_ch,
            },
        );
        let raw_req = push_val(
            &mut m,
            b_em,
            Op::Call {
                callee: ch_fn,
                this: Some(http_ns),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        let req = push_val(&mut m, b_em, Op::Mov { src: raw_req });
        let k_req = m.sym.intern("request");
        let req_fn = push_val(
            &mut m,
            b_em,
            Op::LoadProp {
                object: req,
                name: k_req,
            },
        );
        let ValueDef::Inst(req_liid) = m.value(req_fn).unwrap().def else {
            unreachable!()
        };
        let k_a = m.sym.intern("a");
        let st_iid = push_void(
            &mut m,
            b_em,
            Op::StoreProp {
                object: req,
                name: k_a,
                value: p_em[3],
            },
        );
        push_void(&mut m, b_em, Op::Return { value: None });
        (tdz, req_liid, st_iid)
    };
    let (f_e_dup, b_ed, p_ed) = add_func(
        &mut m,
        c_entry,
        "#*#d^1",
        FunctionKind::Function,
        4,
        Some((40, 45)),
    );
    {
        let mv_v = push_val_loc(&mut m, b_ed, Op::Mov { src: p_ed[3] }, Some(42));
        let ValueDef::Inst(mv_iid) = m.value(mv_v).unwrap().def else {
            unreachable!()
        };
        let ret_iid = push_void(&mut m, b_ed, Op::Return { value: Some(mv_v) });
        if let Some(dbg) = m.functions[f_e_dup.index()].debug.as_mut() {
            dbg.local_names.push(LocalName {
                name: m.sym.intern("v"),
                ty: None,
                scope: Some(LocalScope {
                    start: mv_iid,
                    end: ret_iid,
                }),
            });
        }
    }
    let (_, b_e_main, _) = add_func(
        &mut m,
        c_entry,
        "func_main_0",
        FunctionKind::Function,
        3,
        None,
    );
    let e_gs_iid = {
        let s_m = m.sym.intern("m");
        let cm = m.consts.push(Const::String(s_m));
        let mm = m.consts.push(Const::method_ref(f_e_m));
        let mem = m.consts.push_array(vec![cm, mm]);
        let cls_v = push_val(
            &mut m,
            b_e_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_e_ctor,
                heritage: None,
                members: mem,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        let k_proto = m.sym.intern("prototype");
        let proto = push_val(
            &mut m,
            b_e_main,
            Op::LoadProp {
                object: cls_v,
                name: k_proto,
            },
        );
        let gs_key = push_str(&mut m, b_e_main, "a");
        let df_g = push_val(
            &mut m,
            b_e_main,
            Op::DefineFunc {
                body: f_e_get,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 0,
            },
        );
        let cl_g = push_val(&mut m, b_e_main, Op::AllocClosure { func: df_g });
        let undef_c = m.consts.push(Const::Undefined);
        let undef_v = push_val(&mut m, b_e_main, Op::LoadConst(undef_c));
        let true_c = m.consts.push(Const::Bool(true));
        let true_v = push_val(&mut m, b_e_main, Op::LoadConst(true_c));
        let gs_res = push_val(
            &mut m,
            b_e_main,
            Op::DefineGetterSetterByValue {
                obj: proto,
                key: gs_key,
                getter: cl_g,
                setter: undef_v,
                set_name: true_v,
            },
        );
        let ValueDef::Inst(gs_iid) = m.value(gs_res).unwrap().def else {
            unreachable!()
        };
        push_void(&mut m, b_e_main, Op::Return { value: None });
        gs_iid
    };

    // Record 2: Uncovered HAR `har1/src/main/ets/a/b` (NOT in NameCache; must stay 100% untouched!).
    let c_har = add_record(&mut m, "L@bundle:com.demo.app/har1/src/main/ets/a/b;");
    {
        let rec_sym = m.sym.intern("@bundle:com.demo.app/har1/src/main/ets/a/b");
        let sym_a = m.sym.intern("a");
        m.add_module_record(ModuleRecord {
            name: rec_sym,
            owner_class: Some(c_har),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: Vec::new(),
                exports: vec![ExportDecl::Local {
                    local_name: sym_a,
                    export_name: sym_a,
                }],
                module_requests: Vec::new(),
            }),
        });
    }
    let (f_h_ctor, b_hc, _) =
        add_func(&mut m, c_har, "#~@0=#c", FunctionKind::Constructor, 3, None);
    push_void(&mut m, b_hc, Op::Return { value: None });
    let (f_h_m, b_hm, p_hm) = add_func(&mut m, c_har, "#~@0>#a", FunctionKind::Function, 4, None);
    let (h_load_iid, h_store_iid) = {
        let k_a = m.sym.intern("a");
        let v = push_val(
            &mut m,
            b_hm,
            Op::LoadProp {
                object: p_hm[2],
                name: k_a,
            },
        );
        let ValueDef::Inst(liid) = m.value(v).unwrap().def else {
            unreachable!()
        };
        let siid = push_void(
            &mut m,
            b_hm,
            Op::StoreProp {
                object: p_hm[2],
                name: k_a,
                value: p_hm[3],
            },
        );
        push_void(&mut m, b_hm, Op::Return { value: Some(v) });
        (liid, siid)
    };

    let stats = cache.apply_to_module(&mut m);
    assert_eq!(stats.matched_records, 2, "only entry records may match");

    // Verify `entry` restorations: relative `../u/f` import, `get userName()`, `this.userName`,
    // `ThrowUndefinedIfHole` ("tdzVal"), `#*#d^1` -> `#*#dupHelper`, scoped `LocalName` ("scopedTmp"),
    // and SDK `http.createHttp().request` + SDK `StoreProp` protection.
    let entry_esm = m.class_es_module(c_entry).unwrap();
    let ImportDecl::Regular { import_name, .. } = entry_esm.imports[0] else {
        panic!("expected Regular import");
    };
    assert_eq!(m.sym.resolve(import_name), Some("formatName"));
    assert_eq!(
        m.sym.resolve(m.functions[f_e_ctor.index()].name),
        Some("#~@0=#ProfileCard")
    );
    assert_eq!(
        m.sym.resolve(m.functions[f_e_get.index()].name),
        Some("#~@0>#userName")
    );
    assert_eq!(
        m.sym.resolve(m.functions[f_e_dup.index()].name),
        Some("#*#dupHelper")
    );
    assert_eq!(
        m.sym.resolve(
            m.functions[f_e_dup.index()]
                .debug
                .as_ref()
                .unwrap()
                .local_names[0]
                .name
        ),
        Some("scopedTmp")
    );
    let Op::LoadProp { name: eg_prop, .. } = m.inst(e_load_prop_iid).unwrap().op else {
        panic!("expected LoadProp");
    };
    assert_eq!(m.sym.resolve(eg_prop), Some("userName"));
    let Op::DefineGetterSetterByValue { key: gs_k, .. } = m.inst(e_gs_iid).unwrap().op else {
        panic!("expected DefineGetterSetterByValue");
    };
    let ValueDef::Inst(gs_load_iid) = m.value(gs_k).unwrap().def else {
        panic!("expected single-use LoadConst");
    };
    let Op::LoadConst(gs_cid) = m.inst(gs_load_iid).unwrap().op else {
        panic!("expected LoadConst");
    };
    assert_eq!(
        m.consts.get(gs_cid).and_then(|c| match c {
            ConstView::String(s) => m.sym.resolve(s),
            _ => None,
        }),
        Some("userName")
    );
    let Op::ThrowUndefinedIfHole { name: tdz_k, .. } = m.inst(tdz_iid).unwrap().op else {
        panic!("expected ThrowUndefinedIfHole");
    };
    let ValueDef::Inst(tdz_load_iid) = m.value(tdz_k).unwrap().def else {
        panic!("expected single-use LoadConst");
    };
    let Op::LoadConst(tdz_cid) = m.inst(tdz_load_iid).unwrap().op else {
        panic!("expected LoadConst");
    };
    assert_eq!(
        m.consts.get(tdz_cid).and_then(|c| match c {
            ConstView::String(s) => m.sym.resolve(s),
            _ => None,
        }),
        Some("tdzVal")
    );
    let Op::LoadProp { name: req_prop, .. } = m.inst(sdk_req_load_iid).unwrap().op else {
        panic!("expected SDK LoadProp");
    };
    assert_eq!(m.sym.resolve(req_prop), Some("request"));
    let Op::StoreProp { name: sdk_st, .. } = m.inst(sdk_store_iid).unwrap().op else {
        panic!("expected SDK StoreProp");
    };
    assert_eq!(m.sym.resolve(sdk_st), Some("a"));

    // Verify uncovered `har1/src/main/ets/a/b` remained 100% untouched!
    assert_eq!(
        m.sym.resolve(m.functions[f_h_ctor.index()].name),
        Some("#~@0=#c")
    );
    assert_eq!(
        m.sym.resolve(m.functions[f_h_m.index()].name),
        Some("#~@0>#a")
    );
    assert_eq!(cache.symbolicate_function(&m, f_h_m), None);
    let har_esm = m.class_es_module(c_har).unwrap();
    let ExportDecl::Local {
        local_name: hl,
        export_name: he,
    } = har_esm.exports[0]
    else {
        panic!("expected Local export");
    };
    assert_eq!(
        (m.sym.resolve(hl), m.sym.resolve(he)),
        (Some("a"), Some("a"))
    );
    let Op::LoadProp { name: h_lp, .. } = m.inst(h_load_iid).unwrap().op else {
        panic!("expected har1 LoadProp");
    };
    let Op::StoreProp { name: h_sp, .. } = m.inst(h_store_iid).unwrap().op else {
        panic!("expected har1 StoreProp");
    };
    assert_eq!(
        (m.sym.resolve(h_lp), m.sym.resolve(h_sp)),
        (Some("a"), Some("a"))
    );
    #[cfg(feature = "decompile")]
    {
        let rpm = cache.to_record_path_map();
        assert_eq!(
            rpm.exact_paths.get("entry/ets/a/b").map(String::as_str),
            Some("entry/src/main/ets/pages/Profile.ets")
        );
        assert!(!rpm.exact_paths.contains_key("har1/src/main/ets/a/b"));
    }

    // Second module with `matched_records == 0`: must mutate 0 properties when `!cache.files.is_empty()`!
    let mut m_unmatched = Module::new();
    let c_other = add_record(&mut m_unmatched, "L@bundle:com.other.app/feature/ets/x/y;");
    let (_, b_om, p_om) = add_func(
        &mut m_unmatched,
        c_other,
        "#~@0>#a",
        FunctionKind::Function,
        3,
        None,
    );
    let k_a2 = m_unmatched.sym.intern("a");
    let v_om = push_val(
        &mut m_unmatched,
        b_om,
        Op::LoadProp {
            object: p_om[2],
            name: k_a2,
        },
    );
    push_void(&mut m_unmatched, b_om, Op::Return { value: Some(v_om) });
    let insts_before = m_unmatched.insts.clone();
    assert_eq!(
        cache.apply_to_module(&mut m_unmatched),
        NameCacheApplyStats::default()
    );
    assert_eq!(m_unmatched.insts, insts_before);

    // Pure `PropertyCache`-only JSON (`files.is_empty()`) continues applying across `m_unmatched`.
    let prop_only =
        NameCache::from_json_str(r##"{"PropertyCache": {"userName": "a"}}"##).expect("prop-only");
    let prop_stats = prop_only.apply_to_module(&mut m_unmatched);
    assert_eq!(prop_stats.restored_properties, 1);
    assert_eq!(prop_stats.restored_functions, 1);

    // Verify `covered_classes` mirrors `apply_to_module` per-record `PropertyCache` isolation.
    let covered = cache.covered_classes(&m);
    assert_eq!(covered.len(), m.classes.len());
    assert!(covered[c_util.index()]);
    assert!(covered[c_entry.index()]);
    assert!(!covered[c_har.index()]);
    assert_eq!(
        cache.covered_classes(&m_unmatched),
        vec![false; m_unmatched.classes.len()]
    );
    assert_eq!(prop_only.covered_classes(&m), vec![true; m.classes.len()]);
    assert_eq!(
        prop_only.covered_classes(&m_unmatched),
        vec![true; m_unmatched.classes.len()]
    );
    assert_eq!(
        NameCache::default().covered_classes(&m),
        vec![false; m.classes.len()]
    );

    let mut m_standalone = Module::new();
    let c_glob = add_record(&mut m_standalone, "L_GLOBAL;");
    m_standalone.classes[c_glob.index()].role = ClassRole::Global;
    let c_meta = add_record(&mut m_standalone, "L_ESScopeNamesRecord;");
    m_standalone.classes[c_meta.index()].role = ClassRole::Metadata;
    assert_eq!(cache.covered_classes(&m_standalone), vec![false, false]);
    m_standalone.classes[c_glob.index()].source_file =
        Some(m_standalone.sym.intern("entry/src/main/ets/a/b.ts"));
    assert_eq!(cache.covered_classes(&m_standalone), vec![true, true]);

    // Bare-`&` 2-field and 4-field normalized OHMUrls (`u.bundle_name == ""`) strip only
    // leading `<bundle_name>/` while keeping `<module_name>/...` isolated across HARs.
    let bare_cache = NameCache::from_json_str(
        r##"{
            "entryPackageInfo": "entry|1.0.0",
            "entry/src/main/ets/pages/Profile.ets": {
                "obfName": "entry/src/main/ets/a/b.ets",
                "IdentifierCache": { "#ProfileCard": "c" }
            }
        }"##,
    )
    .expect("parse bare-& OHMUrl NameCache");
    let mut m_bare = Module::new();
    let c_bare_e = add_record(&mut m_bare, "L&com.example.app/entry/ets/a/b&;");
    let (f_be, b_be, _) = add_func(
        &mut m_bare,
        c_bare_e,
        "#~@0=#c",
        FunctionKind::Constructor,
        3,
        None,
    );
    push_void(&mut m_bare, b_be, Op::Return { value: None });
    let _ = add_record(&mut m_bare, "L&com.example.app/entry/entry@1.0.0/ets/a/b&;");
    let _ = add_record(&mut m_bare, "L&com.other.pkg/har1/ets/a/b&;");
    assert_eq!(bare_cache.covered_classes(&m_bare), vec![true, true, false]);
    assert_eq!(bare_cache.apply_to_module(&mut m_bare).matched_records, 2);
    assert_eq!(
        m_bare.sym.resolve(m_bare.functions[f_be.index()].name),
        Some("#~@0=#ProfileCard")
    );

    // Slash-encoded Panda `.pa` descriptors (`erek::abc::asm` turns `.` in `com.example.app` into `/`)
    // match `<module_name>/ets/...` and `<module_name>/src/main/...` while preserving HAR isolation
    // and skipping `pkg_modules/` / `oh_modules/`.
    let mut m_slash = Module::new();
    let c_slash_e = add_record(&mut m_slash, "L&com/example/app/entry/ets/a/b&;");
    let (f_se, b_se, _) = add_func(
        &mut m_slash,
        c_slash_e,
        "#~@0=#c",
        FunctionKind::Constructor,
        3,
        None,
    );
    push_void(&mut m_slash, b_se, Op::Return { value: None });
    let _ = add_record(&mut m_slash, "L&com/example/app/entry/src/main/ets/a/b&;");
    let _ = add_record(&mut m_slash, "Lcom/example/app/entry/ets/a/b;");
    let _ = add_record(&mut m_slash, "L&com/other/pkg/har1/ets/a/b&;");
    let _ = add_record(
        &mut m_slash,
        "L&pkg_modules/.ohpm/@s+entry@1.0.0/pkg_modules/@s/entry/src/main/ets/a/b&;",
    );
    let _ = add_record(
        &mut m_slash,
        "L&oh_modules/.ohpm/@s+entry@1.0.0/oh_modules/@s/entry/ets/a/b&;",
    );
    assert_eq!(
        bare_cache.covered_classes(&m_slash),
        vec![true, true, true, false, false, false]
    );
    assert_eq!(bare_cache.apply_to_module(&mut m_slash).matched_records, 3);
    assert_eq!(
        m_slash.sym.resolve(m_slash.functions[f_se.index()].name),
        Some("#~@0=#ProfileCard")
    );

    let norm4_cache = NameCache::from_json_str(
        r##"{
            "har/src/main/ets/Api.ets": {
                "obfName": "har/src/main/ets/Api.ets",
                "IdentifierCache": { "#ApiClient": "k" }
            }
        }"##,
    )
    .expect("parse 4-field normalized OHMUrl NameCache");
    let mut m_norm4 = Module::new();
    let _ = add_record(
        &mut m_norm4,
        "L@normalized:N&har&com.demo.app/har/src/main/ets/Api&1.0.0;",
    );
    let _ = add_record(
        &mut m_norm4,
        "L@normalized:N&har2&com.demo.app/har2/src/main/ets/Api&1.0.0;",
    );
    assert_eq!(norm4_cache.covered_classes(&m_norm4), vec![true, false]);
}

#[test]
fn name_cache_preserves_sdk_subclass_super_and_uncovered_har_imports() {
    let cache = NameCache::from_json_str(
        r##"{
            "PropertyCache": { "userName": "a", "corruptedSdkReq": "request" },
            "entry/src/main/ets/a/b.ets": {
                "obfName": "entry/src/main/ets/a/b.ts",
                "IdentifierCache": { "#EntryAbility": "c" }
            }
        }"##,
    )
    .expect("parse NameCache");

    let mut m = Module::new();
    let cid = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/a/b;");
    let rec_s = m.sym.intern("@bundle:com.demo.app/entry/ets/a/b");
    let kit_s = m.sym.intern("@kit.AbilityKit");
    let har_s = m.sym.intern("@bundle:com.other/har1/ets/x");
    let uiab_s = m.sym.intern("UIAbility");
    let a_s = m.sym.intern("a");
    let re_s = m.sym.intern("re");
    let req_s = m.sym.intern("request");
    m.add_module_record(ModuleRecord {
        name: rec_s,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            imports: vec![
                ImportDecl::Regular {
                    local_name: uiab_s,
                    import_name: uiab_s,
                    module_request: kit_s,
                },
                ImportDecl::Regular {
                    local_name: a_s,
                    import_name: a_s,
                    module_request: har_s,
                },
            ],
            exports: vec![ExportDecl::Indirect {
                export_name: re_s,
                import_name: a_s,
                module_request: har_s,
            }],
            module_requests: vec![
                ModuleRequest {
                    specifier: kit_s,
                    lazy: false,
                },
                ModuleRequest {
                    specifier: har_s,
                    lazy: false,
                },
            ],
        }),
    });
    let (f_ctor, b_c, p_c) = add_func(&mut m, cid, "#~@0=#c", FunctionKind::Constructor, 3, None);
    let sup_st = push_void(
        &mut m,
        b_c,
        Op::StoreSuper {
            key: SuperKey::Name(req_s),
            this_value: p_c[2],
            value: p_c[2],
        },
    );
    push_void(&mut m, b_c, Op::Return { value: None });
    let (f_m, b_m, p_m) = add_func(
        &mut m,
        cid,
        "#~@0>#onCreate",
        FunctionKind::Function,
        3,
        None,
    );
    let v_sup = push_val(
        &mut m,
        b_m,
        Op::LoadSuper {
            key: SuperKey::Name(req_s),
            this_value: p_m[2],
        },
    );
    let ValueDef::Inst(sup_ld) = m.value(v_sup).unwrap().def else {
        unreachable!()
    };
    push_void(&mut m, b_m, Op::Return { value: Some(v_sup) });
    let (_, b_main, _) = add_func(&mut m, cid, "func_main_0", FunctionKind::Function, 3, None);
    let uiab_v = push_val(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
    );
    let oc_c = m.consts.push(Const::String(m.sym.intern("onCreate")));
    let mr_c = m.consts.push(Const::method_ref(f_m));
    let mem = m.consts.push_array(vec![oc_c, mr_c]);
    let _ = push_val(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor,
            heritage: Some(uiab_v),
            members: mem,
            member_attrs: Vec::new(),
            count: 1,
        })),
    );
    push_void(&mut m, b_main, Op::Return { value: None });

    assert_eq!(cache.apply_to_module(&mut m).matched_records, 1);
    let esm = m.class_es_module(cid).unwrap();
    assert_eq!(
        esm.imports[1],
        ImportDecl::Regular {
            local_name: a_s,
            import_name: a_s,
            module_request: har_s,
        }
    );
    assert_eq!(
        esm.exports[0],
        ExportDecl::Indirect {
            export_name: re_s,
            import_name: a_s,
            module_request: har_s,
        }
    );
    let Op::LoadSuper {
        key: SuperKey::Name(ls_sym),
        ..
    } = m.inst(sup_ld).unwrap().op
    else {
        panic!("expected LoadSuper");
    };
    assert_eq!(m.sym.resolve(ls_sym), Some("request"));
    let Op::StoreSuper {
        key: SuperKey::Name(ss_sym),
        ..
    } = m.inst(sup_st).unwrap().op
    else {
        panic!("expected StoreSuper");
    };
    assert_eq!(m.sym.resolve(ss_sym), Some("request"));
}

#[cfg(feature = "taint")]
#[test]
fn ohos_taint_catches_static_prefs_singleton_two_hop_http_and_standalone_webview_helper() {
    use erek_model_ohos::ohos_preset;
    use erek_taint::driver::run_taint;

    let mut m = Module::new();

    // Record 0: `PrefsUtil` singleton (`PrefsUtil.prefs = preferences.getPreferencesSync(...)`).
    let c_pu = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/utils/PrefsUtil;");
    {
        let rec_sym = m
            .sym
            .intern("@bundle:com.demo.app/entry/ets/utils/PrefsUtil");
        let spec_prefs = m.sym.intern("@ohos.data.preferences");
        let sym_prefs = m.sym.intern("preferences");
        let sym_def = m.sym.intern("default");
        let sym_pu = m.sym.intern("PrefsUtil");
        m.add_module_record(ModuleRecord {
            name: rec_sym,
            owner_class: Some(c_pu),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![ImportDecl::Regular {
                    local_name: sym_prefs,
                    import_name: sym_def,
                    module_request: spec_prefs,
                }],
                exports: vec![ExportDecl::Local {
                    local_name: sym_pu,
                    export_name: sym_pu,
                }],
                module_requests: vec![ModuleRequest {
                    specifier: spec_prefs,
                    lazy: false,
                }],
            }),
        });
    }
    let (f_pu_ctor, b_puc, _) = add_func(
        &mut m,
        c_pu,
        "#~@0=#PrefsUtil",
        FunctionKind::Constructor,
        3,
        None,
    );
    push_void(&mut m, b_puc, Op::Return { value: None });
    let (f_pu_main, b_pum, _) =
        add_func(&mut m, c_pu, "func_main_0", FunctionKind::Function, 3, None);
    {
        let mid = m.classes[c_pu.index()].module_record.unwrap();
        m.module_records[mid.index()].entry_func = Some(f_pu_main);
        let mem = m.consts.push_array(Vec::new());
        let cls_pu = push_val(
            &mut m,
            b_pum,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_pu_ctor,
                heritage: None,
                members: mem,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        push_void(
            &mut m,
            b_pum,
            Op::StoreModuleVar {
                index: 0,
                value: cls_pu,
            },
        );
        let prefs_ns = push_val(
            &mut m,
            b_pum,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let k_gps = m.sym.intern("getPreferencesSync");
        let gps_fn = push_val(
            &mut m,
            b_pum,
            Op::LoadProp {
                object: prefs_ns,
                name: k_gps,
            },
        );
        let ctx_g = push_global(&mut m, b_pum, "globalThis");
        let store_s = push_str(&mut m, b_pum, "app_prefs");
        let prefs_inst = push_val(
            &mut m,
            b_pum,
            Op::Call {
                callee: gps_fn,
                this: Some(prefs_ns),
                args: vec![ctx_g, store_s],
                kind: CallKind::Dynamic,
            },
        );
        let pu_loc = push_val(
            &mut m,
            b_pum,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::Local,
            },
        );
        let sym_pu = m.sym.intern("PrefsUtil");
        push_void(
            &mut m,
            b_pum,
            Op::ThrowUndefinedIfHoleWithName {
                name: sym_pu,
                value: pu_loc,
            },
        );
        let k_prefs = m.sym.intern("prefs");
        push_void(
            &mut m,
            b_pum,
            Op::StoreProp {
                object: pu_loc,
                name: k_prefs,
                value: prefs_inst,
            },
        );
        push_void(&mut m, b_pum, Op::Return { value: None });
    }

    // Record 1: `NetHelper`, `Page`, standalone `sendUrl(p, x)`, and `EntryAbility`.
    let c_ab = add_record(
        &mut m,
        "L@bundle:com.demo.app/entry/ets/entryability/EntryAbility;",
    );
    {
        let rec_sym = m
            .sym
            .intern("@bundle:com.demo.app/entry/ets/entryability/EntryAbility");
        let spec_pu = m
            .sym
            .intern("@bundle:com.demo.app/entry/ets/utils/PrefsUtil");
        let spec_net = m.sym.intern("@kit.NetworkKit");
        let spec_wv = m.sym.intern("@ohos.web.webview");
        let spec_hl = m.sym.intern("@ohos.hilog");
        let sym_pu = m.sym.intern("PrefsUtil");
        let sym_http = m.sym.intern("http");
        let sym_wv = m.sym.intern("webview");
        let sym_hl = m.sym.intern("hilog");
        let sym_def = m.sym.intern("default");
        m.add_module_record(ModuleRecord {
            name: rec_sym,
            owner_class: Some(c_ab),
            entry_func: None,
            kind: ModuleRecordKind::Esm(EsModule {
                imports: vec![
                    ImportDecl::Regular {
                        local_name: sym_pu,
                        import_name: sym_pu,
                        module_request: spec_pu,
                    },
                    ImportDecl::Regular {
                        local_name: sym_http,
                        import_name: sym_http,
                        module_request: spec_net,
                    },
                    ImportDecl::Regular {
                        local_name: sym_wv,
                        import_name: sym_def,
                        module_request: spec_wv,
                    },
                    ImportDecl::Regular {
                        local_name: sym_hl,
                        import_name: sym_def,
                        module_request: spec_hl,
                    },
                ],
                exports: Vec::new(),
                module_requests: vec![
                    ModuleRequest {
                        specifier: spec_pu,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: spec_net,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: spec_wv,
                        lazy: false,
                    },
                    ModuleRequest {
                        specifier: spec_hl,
                        lazy: false,
                    },
                ],
            }),
        });
    }
    // `NetHelper` ctor: `this.req = http.createHttp()`
    let (f_nh_ctor, b_nhc, p_nhc) = add_func(
        &mut m,
        c_ab,
        "#~@0=#NetHelper",
        FunctionKind::Constructor,
        3,
        None,
    );
    {
        let http_ns = push_val(
            &mut m,
            b_nhc,
            Op::LoadModuleVar {
                index: 1,
                kind: ModuleVarKind::External,
            },
        );
        let k_ch = m.sym.intern("createHttp");
        let ch_fn = push_val(
            &mut m,
            b_nhc,
            Op::LoadProp {
                object: http_ns,
                name: k_ch,
            },
        );
        let req = push_val(
            &mut m,
            b_nhc,
            Op::Call {
                callee: ch_fn,
                this: Some(http_ns),
                args: Vec::new(),
                kind: CallKind::Dynamic,
            },
        );
        let k_req = m.sym.intern("req");
        push_void(
            &mut m,
            b_nhc,
            Op::StoreProp {
                object: p_nhc[2],
                name: k_req,
                value: req,
            },
        );
        push_void(&mut m, b_nhc, Op::Return { value: None });
    }
    // `Page` ctor: `this.web = new webview.WebviewController()`
    let (f_pg_ctor, b_pgc, p_pgc) = add_func(
        &mut m,
        c_ab,
        "#~@1=#Page",
        FunctionKind::Constructor,
        3,
        None,
    );
    {
        let wv_ns = push_val(
            &mut m,
            b_pgc,
            Op::LoadModuleVar {
                index: 2,
                kind: ModuleVarKind::External,
            },
        );
        let k_wvc = m.sym.intern("WebviewController");
        let wvc_cls = push_val(
            &mut m,
            b_pgc,
            Op::LoadProp {
                object: wv_ns,
                name: k_wvc,
            },
        );
        let ctrl = push_val(
            &mut m,
            b_pgc,
            Op::Call {
                callee: wvc_cls,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let k_web = m.sym.intern("web");
        push_void(
            &mut m,
            b_pgc,
            Op::StoreProp {
                object: p_pgc[2],
                name: k_web,
                value: ctrl,
            },
        );
        push_void(&mut m, b_pgc, Op::Return { value: None });
    }
    // Standalone helper `function sendUrl(p, x) { p.web.loadUrl(x); }`
    let (f_send_url, b_su, p_su) =
        add_func(&mut m, c_ab, "#*#sendUrl", FunctionKind::Function, 5, None);
    let sink_web_call = {
        let k_web = m.sym.intern("web");
        let web_v = push_val(
            &mut m,
            b_su,
            Op::LoadProp {
                object: p_su[3],
                name: k_web,
            },
        );
        let k_lu = m.sym.intern("loadUrl");
        let lu_fn = push_val(
            &mut m,
            b_su,
            Op::LoadProp {
                object: web_v,
                name: k_lu,
            },
        );
        let call_v = push_val(
            &mut m,
            b_su,
            Op::Call {
                callee: lu_fn,
                this: Some(web_v),
                args: vec![p_su[4]],
                kind: CallKind::Dynamic,
            },
        );
        let ValueDef::Inst(call_iid) = m.value(call_v).unwrap().def else {
            unreachable!()
        };
        push_void(&mut m, b_su, Op::Return { value: None });
        call_iid
    };

    let (f_ab_ctor, b_abc, p_abc) = add_func(
        &mut m,
        c_ab,
        "#~@2=#EntryAbility",
        FunctionKind::Constructor,
        3,
        None,
    );
    let (f_on_create, b_oc, p_oc) = add_func(
        &mut m,
        c_ab,
        "#~@2>#onCreate",
        FunctionKind::Function,
        4,
        None,
    );
    let (sink_prefs_call, sink_http_call) = {
        // (a) `PrefsUtil.prefs.putSync("tok", want)` via `ThrowUndefinedIfHoleWithName(LoadModuleVar)`
        let pu_ext = push_val(
            &mut m,
            b_oc,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let sym_pu = m.sym.intern("PrefsUtil");
        push_void(
            &mut m,
            b_oc,
            Op::ThrowUndefinedIfHoleWithName {
                name: sym_pu,
                value: pu_ext,
            },
        );
        let k_prefs = m.sym.intern("prefs");
        let prefs_obj = push_val(
            &mut m,
            b_oc,
            Op::LoadProp {
                object: pu_ext,
                name: k_prefs,
            },
        );
        let k_ps = m.sym.intern("putSync");
        let ps_fn = push_val(
            &mut m,
            b_oc,
            Op::LoadProp {
                object: prefs_obj,
                name: k_ps,
            },
        );
        let tok_k = push_str(&mut m, b_oc, "tok");
        let _ = push_val(
            &mut m,
            b_oc,
            Op::Call {
                callee: ps_fn,
                this: Some(prefs_obj),
                args: vec![tok_k, p_oc[3]],
                kind: CallKind::Dynamic,
            },
        );
        let pu_ext2 = push_val(
            &mut m,
            b_oc,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        push_void(
            &mut m,
            b_oc,
            Op::ThrowUndefinedIfHoleWithName {
                name: sym_pu,
                value: pu_ext2,
            },
        );
        let prefs_obj2 = push_val(
            &mut m,
            b_oc,
            Op::LoadProp {
                object: pu_ext2,
                name: k_prefs,
            },
        );
        let k_gs = m.sym.intern("getSync");
        let gs_fn = push_val(
            &mut m,
            b_oc,
            Op::LoadProp {
                object: prefs_obj2,
                name: k_gs,
            },
        );
        let def_s = push_str(&mut m, b_oc, "");
        let leaked_pref = push_val(
            &mut m,
            b_oc,
            Op::Call {
                callee: gs_fn,
                this: Some(prefs_obj2),
                args: vec![tok_k, def_s],
                kind: CallKind::Dynamic,
            },
        );
        let hl_ns = push_val(
            &mut m,
            b_oc,
            Op::LoadModuleVar {
                index: 3,
                kind: ModuleVarKind::External,
            },
        );
        let k_info = m.sym.intern("info");
        let info_fn = push_val(
            &mut m,
            b_oc,
            Op::LoadProp {
                object: hl_ns,
                name: k_info,
            },
        );
        let dom_c = m.consts.push(Const::number(0.0));
        let dom_v = push_val(&mut m, b_oc, Op::LoadConst(dom_c));
        let tag_v = push_str(&mut m, b_oc, "prefs");
        let pv = push_val(
            &mut m,
            b_oc,
            Op::Call {
                callee: info_fn,
                this: Some(hl_ns),
                args: vec![dom_v, tag_v, leaked_pref],
                kind: CallKind::Dynamic,
            },
        );
        let ValueDef::Inst(prefs_iid) = m.value(pv).unwrap().def else {
            unreachable!()
        };

        // (b) `this.h.req.request(url, { extraData: want })`
        let k_h = m.sym.intern("h");
        let h_obj = push_val(
            &mut m,
            b_oc,
            Op::LoadProp {
                object: p_oc[2],
                name: k_h,
            },
        );
        let k_req = m.sym.intern("req");
        let req_obj = push_val(
            &mut m,
            b_oc,
            Op::LoadProp {
                object: h_obj,
                name: k_req,
            },
        );
        let k_request = m.sym.intern("request");
        let request_fn = push_val(
            &mut m,
            b_oc,
            Op::LoadProp {
                object: req_obj,
                name: k_request,
            },
        );
        let empty_shape = m.consts.push_object([]);
        let opts_obj = push_val(&mut m, b_oc, Op::AllocObject { shape: empty_shape });
        let k_ed = m.sym.intern("extraData");
        push_void(
            &mut m,
            b_oc,
            Op::StoreProp {
                object: opts_obj,
                name: k_ed,
                value: p_oc[3],
            },
        );
        let url_s = push_str(&mut m, b_oc, "https://api.example.test/upload");
        let hv = push_val(
            &mut m,
            b_oc,
            Op::Call {
                callee: request_fn,
                this: Some(req_obj),
                args: vec![url_s, opts_obj],
                kind: CallKind::Dynamic,
            },
        );
        let ValueDef::Inst(http_iid) = m.value(hv).unwrap().def else {
            unreachable!()
        };
        (prefs_iid, http_iid)
    };

    // Lexical slots in `func_main_0`: slot 0 = `NetHelper`, slot 1 = `Page`, slot 2 = `sendUrl`.
    {
        let nh_cls_in_ab = push_val(
            &mut m,
            b_abc,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                kind: LexEnvKind::Plain,
            },
        );
        let nh_inst = push_val(
            &mut m,
            b_abc,
            Op::Call {
                callee: nh_cls_in_ab,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let k_h = m.sym.intern("h");
        push_void(
            &mut m,
            b_abc,
            Op::StoreProp {
                object: p_abc[2],
                name: k_h,
                value: nh_inst,
            },
        );
        push_void(&mut m, b_abc, Op::Return { value: None });

        // (c) `sendUrl(new Page(), want)` inside `onCreate`
        let pg_cls_in_oc = push_val(
            &mut m,
            b_oc,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                kind: LexEnvKind::Plain,
            },
        );
        let pg_inst = push_val(
            &mut m,
            b_oc,
            Op::Call {
                callee: pg_cls_in_oc,
                this: None,
                args: Vec::new(),
                kind: CallKind::New,
            },
        );
        let su_fn_in_oc = push_val(
            &mut m,
            b_oc,
            Op::GetLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 2,
                kind: LexEnvKind::Plain,
            },
        );
        let _ = push_val(
            &mut m,
            b_oc,
            Op::Call {
                callee: su_fn_in_oc,
                this: None,
                args: vec![pg_inst, p_oc[3]],
                kind: CallKind::Dynamic,
            },
        );
        push_void(&mut m, b_oc, Op::Return { value: None });
    }

    let (f_ab_main, b_abm, _) =
        add_func(&mut m, c_ab, "func_main_0", FunctionKind::Function, 3, None);
    {
        let mid = m.classes[c_ab.index()].module_record.unwrap();
        m.module_records[mid.index()].entry_func = Some(f_ab_main);
        let _ = push_val(
            &mut m,
            b_abm,
            Op::NewLexEnv {
                parent: EnvBase::Current,
                num_vars: 3,
                kind: LexEnvKind::Plain,
            },
        );
        let empty_mem = m.consts.push_array(Vec::new());
        let cls_nh = push_val(
            &mut m,
            b_abm,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_nh_ctor,
                heritage: None,
                members: empty_mem,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        push_void(
            &mut m,
            b_abm,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 0,
                value: cls_nh,
                kind: LexEnvKind::Plain,
            },
        );
        let cls_pg = push_val(
            &mut m,
            b_abm,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_pg_ctor,
                heritage: None,
                members: empty_mem,
                member_attrs: Vec::new(),
                count: 0,
            })),
        );
        push_void(
            &mut m,
            b_abm,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 1,
                value: cls_pg,
                kind: LexEnvKind::Plain,
            },
        );
        let df_su = push_val(
            &mut m,
            b_abm,
            Op::DefineFunc {
                body: f_send_url,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 2,
            },
        );
        let cl_su = push_val(&mut m, b_abm, Op::AllocClosure { func: df_su });
        push_void(
            &mut m,
            b_abm,
            Op::PutLexVar {
                env: EnvBase::Current,
                level: 0,
                slot: 2,
                value: cl_su,
                kind: LexEnvKind::Plain,
            },
        );
        let uiab = push_global(&mut m, b_abm, "UIAbility");
        let s_oc = m.sym.intern("onCreate");
        let c_oc = m.consts.push(Const::String(s_oc));
        let m_oc = m.consts.push(Const::method_ref(f_on_create));
        let mem_ab = m.consts.push_array(vec![c_oc, m_oc]);
        let _ = push_val(
            &mut m,
            b_abm,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ab_ctor,
                heritage: Some(uiab),
                members: mem_ab,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        push_void(&mut m, b_abm, Op::Return { value: None });
    }

    let rep = run_taint(&m, &ohos_preset());
    assert!(
        rep.hits.iter().any(|h| h.call == sink_prefs_call),
        "expected static singleton PrefsUtil.prefs.putSync sink hit: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == sink_http_call),
        "expected 2-hop this.h.req.request(url, {{ extraData: tainted }}) sink hit: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == sink_web_call),
        "expected standalone sendUrl(p, x) -> p.web.loadUrl(x) sink hit: {:?}",
        rep.hits
    );
}

#[test]
fn name_cache_to_symbol_overlay_and_eligible_mask_isolate_uncovered_classes() {
    let raw_cache = r##"{
        "FileNameCache": {
            "net": "a",
            "AuthService": "b",
            "ui": "c",
            "LoginView": "d"
        },
        "PropertyCache": {
            "secretPayload": "p",
            "ambigAlpha": "z",
            "ambigBeta": "z"
        },
        "entry/src/main/ets/net/AuthService.ts": {
            "obfName": "entry/src/main/ets/a/b.ts",
            "IdentifierCache": {
                "#AuthService": "a",
                "#buildHeaders:28:35": "g"
            },
            "MemberMethodCache": {
                "AuthService#fetchToken:10:20": "m",
                "AuthService#tieOne": "t",
                "AuthService#tieTwo": "t"
            }
        },
        "entry/src/main/ets/ui/LoginView.ets": {
            "obfName": "entry/src/main/ets/c/d.ets",
            "IdentifierCache": {
                "#renderLogin:4:12": "k"
            }
        }
    }"##;
    let cache = NameCache::from_json_str(raw_cache).expect("parse mixed-module NameCache");

    let mut m = Module::new();
    let c_ohos = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/a/b;");
    let (f_ctor, b_ctor, p_ctor) = add_func(
        &mut m,
        c_ohos,
        "#~@0=#a",
        FunctionKind::Constructor,
        3,
        Some((3, 25)),
    );
    let sym_p = m.sym.intern("p");
    let sym_ambig = m.sym.intern("z");
    let _ = push_val(
        &mut m,
        b_ctor,
        Op::LoadProp {
            object: p_ctor[2],
            name: sym_p,
        },
    );
    let _ = push_val(
        &mut m,
        b_ctor,
        Op::LoadProp {
            object: p_ctor[2],
            name: sym_ambig,
        },
    );
    push_void(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(p_ctor[2]),
        },
    );

    let (f_method, b_method, _) = add_func(
        &mut m,
        c_ohos,
        "#~@0>#m",
        FunctionKind::Function,
        3,
        Some((10, 20)),
    );
    push_void(&mut m, b_method, Op::Return { value: None });

    let (f_ambig, b_ambig, _) =
        add_func(&mut m, c_ohos, "#~@0>#t", FunctionKind::Function, 3, None);
    push_void(&mut m, b_ambig, Op::Return { value: None });

    let (f_helper, b_helper, _) = add_func(
        &mut m,
        c_ohos,
        "#*#g",
        FunctionKind::Function,
        4,
        Some((28, 35)),
    );
    push_void(&mut m, b_helper, Op::Return { value: None });

    let (f_main, b_main, _) = add_func(
        &mut m,
        c_ohos,
        "func_main_0",
        FunctionKind::Function,
        3,
        None,
    );
    let s_m = m.sym.intern("m");
    let s_t = m.sym.intern("t");
    let cm = m.consts.push(Const::String(s_m));
    let mm = m.consts.push(Const::method_ref(f_method));
    let ct = m.consts.push(Const::String(s_t));
    let mt = m.consts.push(Const::method_ref(f_ambig));
    let members = m.consts.push_array(vec![cm, mm, ct, mt]);
    let _ = push_val(
        &mut m,
        b_main,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor,
            heritage: None,
            members,
            member_attrs: Vec::new(),
            count: 2,
        })),
    );
    push_void(&mut m, b_main, Op::Return { value: None });

    // Second OHOS record (to test `eligible_classes` masking on an otherwise-matched record):
    let c_ohos_second = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/c/d;");
    let (f_second_fn, b_second, _) = add_func(
        &mut m,
        c_ohos_second,
        "#*#k",
        FunctionKind::Function,
        3,
        Some((4, 12)),
    );
    push_void(&mut m, b_second, Op::Return { value: None });

    // Third class: uncovered foreign RN `.hbc` record merged alongside OHOS `.abc` records:
    let c_foreign_rn = add_record(&mut m, "Lrnoh_guest/bundle;");
    let (f_rn_collide, b_rn_collide, p_rn) = add_func(
        &mut m,
        c_foreign_rn,
        "#*#g",
        FunctionKind::Function,
        4,
        Some((28, 35)),
    );
    let _ = push_val(
        &mut m,
        b_rn_collide,
        Op::LoadProp {
            object: p_rn[3],
            name: sym_p,
        },
    );
    push_void(&mut m, b_rn_collide, Op::Return { value: None });

    let before = m.clone();
    let sym_len_before = m.sym.len();

    // 1. Default `to_symbol_overlay`: covers matched OHOS classes, excludes `c_foreign_rn`.
    let overlay = cache.to_symbol_overlay(&m);
    let expected_displays = cache.symbolicate_module_functions(&m);

    assert!(overlay.is_class_covered(c_ohos));
    assert!(overlay.is_class_covered(c_ohos_second));
    assert!(!overlay.is_class_covered(c_foreign_rn));

    for fid in [f_ctor, f_method, f_ambig, f_helper, f_main, f_second_fn] {
        assert_eq!(
            overlay.function_display_name(fid),
            expected_displays[fid.index()].as_deref(),
            "covered function {fid:?} display name mismatch"
        );
    }
    assert_eq!(overlay.function_leaf_name(f_ctor), Some("AuthService"));
    assert_eq!(overlay.function_leaf_name(f_method), Some("fetchToken"));
    assert_eq!(overlay.function_leaf_name(f_ambig), None);
    assert_eq!(overlay.function_leaf_name(f_helper), Some("buildHeaders"));
    assert_eq!(overlay.function_leaf_name(f_main), None);
    assert_eq!(overlay.function_leaf_name(f_second_fn), Some("renderLogin"));

    // Uncovered foreign RN class function MUST receive `None` in both display & leaf tables!
    assert_eq!(overlay.function_display_name(f_rn_collide), None);
    assert_eq!(overlay.function_leaf_name(f_rn_collide), None);

    // Property lookup applies only to covered classes and skips ambiguous `"z"`:
    assert_eq!(
        overlay.property_sym_in_class(&m.sym, c_ohos, sym_p),
        Some("secretPayload")
    );
    assert_eq!(
        overlay.property_sym_in_class(&m.sym, c_ohos, sym_ambig),
        None
    );
    assert_eq!(
        overlay.property_sym_in_class(&m.sym, c_foreign_rn, sym_p),
        None
    );

    // Exact and segment-fallback record path tables populate without `feature = "decompile"`:
    assert_eq!(
        overlay
            .exact_record_paths()
            .get("entry/src/main/ets/a/b.ts")
            .map(Box::as_ref),
        Some("entry/src/main/ets/net/AuthService.ts")
    );
    assert_eq!(
        overlay
            .exact_record_paths()
            .get("entry/ets/a/b")
            .map(Box::as_ref),
        Some("entry/src/main/ets/net/AuthService.ts")
    );
    assert_eq!(
        overlay.record_segment_fallbacks().get("b").map(Box::as_ref),
        Some("AuthService")
    );

    // 2. `to_symbol_overlay_for_classes` masks out `c_ohos_second` and `c_foreign_rn`:
    let masked = cache.to_symbol_overlay_for_classes(&m, Some(&[true, false, false]));
    assert!(masked.is_class_covered(c_ohos));
    assert!(!masked.is_class_covered(c_ohos_second));
    assert!(!masked.is_class_covered(c_foreign_rn));
    assert_eq!(masked.function_leaf_name(f_ctor), Some("AuthService"));
    assert_eq!(masked.function_display_name(f_second_fn), None);
    assert_eq!(masked.function_leaf_name(f_second_fn), None);
    assert_eq!(
        masked.property_sym_in_class(&m.sym, c_ohos_second, sym_p),
        None
    );

    // 3. `PropertyCache`-only `NameCache` masked via `eligible_classes` isolates foreign classes:
    let prop_only = NameCache::from_json_str(r##"{"PropertyCache":{"secretPayload":"p"}}"##)
        .expect("prop cache");
    let prop_masked = prop_only.to_symbol_overlay_for_classes(&m, Some(&[true, false, false]));
    assert!(prop_masked.is_class_covered(c_ohos));
    assert!(!prop_masked.is_class_covered(c_foreign_rn));
    assert_eq!(
        prop_masked.property_sym_in_class(&m.sym, c_ohos, sym_p),
        Some("secretPayload")
    );
    assert_eq!(
        prop_masked.property_sym_in_class(&m.sym, c_foreign_rn, sym_p),
        None
    );
    assert_eq!(prop_masked.function_display_name(f_rn_collide), None);
    assert_eq!(prop_masked.function_leaf_name(f_rn_collide), None);

    // 4. All-`false` `eligible_classes` (zero covered classes) emits an empty overlay
    //    with zero record-path entries and zero property/function overrides:
    let all_uncovered = cache.to_symbol_overlay_for_classes(&m, Some(&[false, false, false]));
    assert!(all_uncovered.is_empty());
    assert!(all_uncovered.properties().is_empty());
    assert!(all_uncovered.exact_record_paths().is_empty());
    assert!(all_uncovered.record_segment_fallbacks().is_empty());
    assert!(!all_uncovered.is_class_covered(c_ohos));
    assert_eq!(all_uncovered.function_display_name(f_ctor), None);
    assert_eq!(all_uncovered.function_leaf_name(f_ctor), None);

    assert_eq!(m.sym.len(), sym_len_before);
    erek_ir::modules_structurally_eq(&before, &m)
        .expect("to_symbol_overlay* must not mutate Module");
}

#[cfg(feature = "decompile")]
#[test]
fn name_cache_symbol_overlay_decompile_and_split_preserve_module_immutability() {
    use erek_decompile::{EmitOptions, decompile_module, decompile_module_split};
    use erek_model_ohos::decompile::OHOS_SPLIT_POLICY;
    use std::sync::Arc;

    let raw_cache = r##"{
        "FileNameCache": {
            "net": "a",
            "AuthService": "b"
        },
        "PropertyCache": {
            "secretPayload": "p"
        },
        "entry/src/main/ets/net/AuthService.ts": {
            "obfName": "entry/src/main/ets/a/b.ts",
            "IdentifierCache": {
                "#AuthService": "a",
                "#buildHeaders:28:35": "g"
            },
            "MemberMethodCache": {
                "AuthService#fetchToken:10:20": "m"
            }
        }
    }"##;
    let cache = NameCache::from_json_str(raw_cache).expect("parse NameCache");

    let mut m = Module::new();

    // Class 0: Covered OHOS ESM record (`@bundle:com.demo.app/entry/ets/a/b`)
    let c_ohos = add_record(&mut m, "L@bundle:com.demo.app/entry/ets/a/b;");
    m.classes[c_ohos.index()].role = ClassRole::ModuleRecord;
    let sym_p = m.sym.intern("p");

    let (f_ctor, b_ctor, p_ctor) = add_func(
        &mut m,
        c_ohos,
        "#~@0=#a",
        FunctionKind::Constructor,
        3,
        Some((3, 25)),
    );
    push_void(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(p_ctor[2]),
        },
    );

    let (f_method, b_method, p_method) = add_func(
        &mut m,
        c_ohos,
        "#~@0>#m",
        FunctionKind::Function,
        3,
        Some((10, 20)),
    );
    let loaded_prop = push_val(
        &mut m,
        b_method,
        Op::LoadProp {
            object: p_method[2],
            name: sym_p,
        },
    );
    push_void(
        &mut m,
        b_method,
        Op::Return {
            value: Some(loaded_prop),
        },
    );

    let (f_helper, b_helper, p_helper) = add_func(
        &mut m,
        c_ohos,
        "#*#g",
        FunctionKind::Function,
        4,
        Some((28, 35)),
    );
    let helper_prop = push_val(
        &mut m,
        b_helper,
        Op::LoadProp {
            object: p_helper[3],
            name: sym_p,
        },
    );
    push_void(
        &mut m,
        b_helper,
        Op::Return {
            value: Some(helper_prop),
        },
    );

    let (f_main, b_main, _) = add_func(
        &mut m,
        c_ohos,
        "func_main_0",
        FunctionKind::Function,
        3,
        None,
    );
    {
        let rec_sym = m.sym.intern("@bundle:com.demo.app/entry/ets/a/b");
        m.add_module_record(ModuleRecord {
            name: rec_sym,
            owner_class: Some(c_ohos),
            entry_func: Some(f_main),
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });
        let df_helper = push_val(
            &mut m,
            b_main,
            Op::DefineFunc {
                body: f_helper,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let _ = push_val(&mut m, b_main, Op::AllocClosure { func: df_helper });
        let s_m = m.sym.intern("m");
        let cm = m.consts.push(Const::String(s_m));
        let mm = m.consts.push(Const::method_ref(f_method));
        let members = m.consts.push_array(vec![cm, mm]);
        let _ = push_val(
            &mut m,
            b_main,
            Op::DefineClass(Box::new(DefineClassData {
                ctor: f_ctor,
                heritage: None,
                members,
                member_attrs: Vec::new(),
                count: 1,
            })),
        );
        push_void(&mut m, b_main, Op::Return { value: None });
    }

    // Class 1: Uncovered foreign RN record (`rnoh/guest`) whose `.p` property and
    // `rnGuestRead` function MUST remain untouched!
    let c_rn = add_record(&mut m, "Lrnoh/guest;");
    m.classes[c_rn.index()].role = ClassRole::ModuleRecord;
    let (f_rn_read, b_rn_read, p_rn_read) =
        add_func(&mut m, c_rn, "rnGuestRead", FunctionKind::Function, 4, None);
    let rn_prop = push_val(
        &mut m,
        b_rn_read,
        Op::LoadProp {
            object: p_rn_read[3],
            name: sym_p,
        },
    );
    push_void(
        &mut m,
        b_rn_read,
        Op::Return {
            value: Some(rn_prop),
        },
    );
    let (f_rn_main, b_rn_main, _) =
        add_func(&mut m, c_rn, "func_main_0", FunctionKind::Function, 3, None);
    {
        let rn_rec_sym = m.sym.intern("rnoh/guest");
        m.add_module_record(ModuleRecord {
            name: rn_rec_sym,
            owner_class: Some(c_rn),
            entry_func: Some(f_rn_main),
            kind: ModuleRecordKind::Esm(EsModule::default()),
        });
        let df_rn = push_val(
            &mut m,
            b_rn_main,
            Op::DefineFunc {
                body: f_rn_read,
                env: EnvBase::Current,
                captures: Vec::new(),
                length: 1,
            },
        );
        let _ = push_val(&mut m, b_rn_main, Op::AllocClosure { func: df_rn });
        push_void(&mut m, b_rn_main, Op::Return { value: None });
    }

    let before = m.clone();
    let sym_len_before = m.sym.len();
    let const_len_before = m.consts.len();

    let overlay = Arc::new(cache.to_symbol_overlay_for_classes(&m, Some(&[true, false])));
    let opts = EmitOptions {
        split_policy: Some(OHOS_SPLIT_POLICY),
        symbol_overlay: Some(overlay),
        ..EmitOptions::default()
    };

    let single = decompile_module(&m, &opts);
    assert!(
        single.text.contains("class AuthService"),
        "expected restored class AuthService in:\n{}",
        single.text
    );
    assert!(
        single.text.contains("fetchToken("),
        "expected restored method fetchToken in:\n{}",
        single.text
    );
    assert!(
        single.text.contains("this.secretPayload"),
        "expected restored property this.secretPayload in:\n{}",
        single.text
    );
    assert!(
        single.text.contains("function buildHeaders("),
        "expected restored top-level function buildHeaders in:\n{}",
        single.text
    );

    let split = decompile_module_split(&m, &opts);
    let ohos_file = split
        .files
        .iter()
        .find(|f| f.rel_path == "com.demo.app/entry/ets/net/AuthService.js")
        .unwrap_or_else(|| {
            panic!(
                "expected symbolicated split path com.demo.app/entry/ets/net/AuthService.js, got {:?}",
                split.files.iter().map(|f| &f.rel_path).collect::<Vec<_>>()
            )
        });
    assert!(ohos_file.text.contains("class AuthService"));
    assert!(ohos_file.text.contains("fetchToken("));
    assert!(ohos_file.text.contains(".secretPayload"));

    let rn_file = split
        .files
        .iter()
        .find(|f| f.rel_path == "rnoh/guest.js")
        .unwrap_or_else(|| {
            panic!(
                "expected uncovered RN split path rnoh/guest.js, got {:?}",
                split.files.iter().map(|f| &f.rel_path).collect::<Vec<_>>()
            )
        });
    assert!(
        rn_file.text.contains("function rnGuestRead("),
        "uncovered RN function must stay untouched:\n{}",
        rn_file.text
    );
    assert!(
        rn_file.text.contains(".p") && !rn_file.text.contains("secretPayload"),
        "uncovered RN property `.p` must NOT be rewritten to `.secretPayload`:\n{}",
        rn_file.text
    );

    // Module, SymbolTable, and ConstPool must remain 100% untouched!
    assert_eq!(m.sym.len(), sym_len_before);
    assert_eq!(m.consts.len(), const_len_before);
    erek_ir::modules_structurally_eq(&before, &m)
        .expect("EmitOptions::symbol_overlay decompilation must not mutate Module");
}

#[test]
fn name_cache_approx_heap_bytes_is_zero_when_empty_and_scales_monotonically() {
    assert_eq!(NameCache::default().approx_heap_bytes(), 0);

    let small = NameCache::from_json_str(
        r##"{
            "compileSdkVersion": "5.0.0.71",
            "entryPackageInfo": "entry|1.0.0",
            "PropertyCache": {
                "authToken": "a"
            },
            "entry/src/main/ets/net/Auth.ets": {
                "obfName": "entry/src/main/ets/a/b.ets",
                "IdentifierCache": {
                    "#AuthService": "c",
                    "#AuthService#login#token:1:20": "d"
                },
                "MemberMethodCache": {
                    "#AuthService#login:1:20": "e"
                }
            }
        }"##,
    )
    .expect("parse small nameCache");
    let small_bytes = small.approx_heap_bytes();
    assert!(small_bytes > 0);

    let larger = NameCache::from_json_str(
        r##"{
            "compileSdkVersion": "5.0.0.71",
            "entryPackageInfo": "entry|1.0.0",
            "PropertyCache": {
                "authToken": "a",
                "refreshToken": "b",
                "deviceFingerprint": "f"
            },
            "FileNameCache": {
                "SessionStore.ets": "g.ets"
            },
            "entry/src/main/ets/net/Auth.ets": {
                "obfName": "entry/src/main/ets/a/b.ets",
                "IdentifierCache": {
                    "#AuthService": "c",
                    "#AuthService#login#token:1:20": "d",
                    "#AuthService#refresh#header:22:45": "h"
                },
                "MemberMethodCache": {
                    "#AuthService#login:1:20": "e",
                    "#AuthService#refresh:22:45": "i"
                }
            },
            "entry/src/main/ets/store/SessionStore.ets": {
                "obfName": "entry/src/main/ets/s/g.ets",
                "IdentifierCache": {
                    "#SessionStore": "j",
                    "#persistSession:1:18": "k"
                },
                "MemberMethodCache": {
                    "#SessionStore#save:5:15": "l"
                }
            }
        }"##,
    )
    .expect("parse larger nameCache");
    let larger_bytes = larger.approx_heap_bytes();
    assert!(
        larger_bytes > small_bytes,
        "larger nameCache ({larger_bytes} B) must exceed smaller nameCache ({small_bytes} B)"
    );
}

#[test]
fn name_cache_streaming_entry_points_preserve_bit_exact_parity_and_escaped_strings() {
    let raw_json = r##"{
        "compileSdkVersion": "5.0.0.\u0037\u0031",
        "entryPackageInfo": "entry|1.0.0",
        "extraStringMeta": "ignored-top-level-string",
        "extraNullMeta": null,
        "PropertyCache": {
            "auth\u0054oken": "a",
            "refreshToken": "b",
            "collideOne": "z",
            "collideTwo": "z"
        },
        "FileNameCache": {
            "Session\u0053tore.ets": "g.ets"
        },
        "entry\/src\/main\/ets\/net\/Auth.ets": {
            "obfName": "entry\/src\/main\/ets\/a\/b.ets",
            "extraFileNote": "ignored-file-note",
            "extraFileNull": null,
            "IdentifierCache": {
                "#Auth\u0053ervice": "c",
                "#AuthService#login#token:1:20": "d",
                "#__function:1:5": "skip_me"
            },
            "MemberMethodCache": {
                "#AuthService#login:1:20": "e"
            }
        }
    }"##;

    let from_str = NameCache::from_json_str(raw_json).expect("from_json_str");
    let from_slice = NameCache::from_json_slice(raw_json.as_bytes()).expect("from_json_slice");
    let from_str_max =
        NameCache::from_json_str_with_max_heap_bytes(raw_json, u64::MAX).expect("str u64::MAX");
    let from_slice_max =
        NameCache::from_json_slice_with_max_heap_bytes(raw_json.as_bytes(), u64::MAX)
            .expect("slice u64::MAX");

    assert_eq!(from_str, from_slice);
    assert_eq!(from_str, from_str_max);
    assert_eq!(from_str, from_slice_max);
    assert_eq!(from_str.compile_sdk_version(), Some("5.0.0.71"));
    assert_eq!(from_str.symbolicate_property("a"), Some("authToken"));
    assert_eq!(from_str.symbolicate_property("z"), None);
    assert_eq!(
        from_str.approx_heap_bytes(),
        from_slice_max.approx_heap_bytes()
    );

    let exact_bytes = from_str.approx_heap_bytes();
    let from_exact =
        NameCache::from_json_slice_with_max_heap_bytes(raw_json.as_bytes(), exact_bytes)
            .expect("exact approx_heap_bytes budget must succeed");
    assert_eq!(from_exact, from_str);
    assert!(from_exact.approx_heap_bytes() <= exact_bytes);

    let too_tight =
        NameCache::from_json_slice_with_max_heap_bytes(raw_json.as_bytes(), exact_bytes - 1)
            .expect_err("1 byte under approx_heap_bytes must fail");
    assert!(too_tight.is_memory_limit());
}

#[test]
fn name_cache_entry_package_prefix_and_compact_map_amplification_obey_max_heap_bytes() {
    use std::fmt::Write as _;

    // 1. Adversarial `entryPackageInfo` prefix amplification:
    //    4 KiB `entryPackageInfo` prefix + 200 short `"ets/f{i}.ets": {"obfName": "ets/a{i}.ets"}`
    //    entries: raw JSON is ~11.7 KiB (< 16 KiB), while expanded `path_index` exceeds 6 MiB (> 2 MiB)!
    let long_pkg_prefix = "p".repeat(4096);
    let mut raw = String::with_capacity(14 * 1024);
    let _ = write!(raw, r#"{{"entryPackageInfo":"{long_pkg_prefix}|1.0.0""#);
    for i in 0..200usize {
        let _ = write!(raw, r#","ets/f{i}.ets":{{"obfName":"ets/a{i}.ets"}}"#);
    }
    raw.push('}');

    assert!(
        raw.len() < 16 * 1024,
        "expected raw JSON < 16 KiB, got {} B",
        raw.len()
    );

    let tight_limit = 64 * 1024;
    let slice_err = NameCache::from_json_slice_with_max_heap_bytes(raw.as_bytes(), tight_limit)
        .expect_err("64 KiB budget must reject > 2 MiB path_index amplification early");
    assert!(
        slice_err.is_memory_limit(),
        "expected is_memory_limit() == true, got: {slice_err}"
    );
    let str_err = NameCache::from_json_str_with_max_heap_bytes(&raw, tight_limit)
        .expect_err("64 KiB str budget must reject > 2 MiB path_index amplification early");
    assert!(str_err.is_memory_limit());

    let sufficient_limit = 16 * 1024 * 1024;
    let nc = NameCache::from_json_slice_with_max_heap_bytes(raw.as_bytes(), sufficient_limit)
        .expect("sufficient 16 MiB ceiling must succeed");
    let approx = nc.approx_heap_bytes();
    assert!(
        approx > 2 * 1024 * 1024,
        "expected expanded path_index heap > 2 MiB, got {approx} B"
    );
    assert!(
        approx <= sufficient_limit,
        "postcondition approx_heap_bytes ({approx}) <= limit ({sufficient_limit}) violated"
    );
    let nc_exact = NameCache::from_json_slice_with_max_heap_bytes(raw.as_bytes(), approx)
        .expect("exact approx_heap_bytes ceiling must succeed");
    assert_eq!(nc_exact, nc);
    assert!(
        NameCache::from_json_slice_with_max_heap_bytes(raw.as_bytes(), approx - 1)
            .expect_err("1 byte below approx_heap_bytes must fail")
            .is_memory_limit()
    );

    // 2. Compact `"k{i}":"v{i}"` map amplification (`PropertyCache` + `IdentifierCache`)
    //    aborts during streaming deserialization before building full maps.
    let mut compact_map_json = String::from(r#"{"PropertyCache":{"#);
    for i in 0..1500usize {
        if i > 0 {
            compact_map_json.push(',');
        }
        let _ = write!(compact_map_json, r#""orig{i}":"p{i}""#);
    }
    compact_map_json.push_str("}}");

    let map_err =
        NameCache::from_json_slice_with_max_heap_bytes(compact_map_json.as_bytes(), 32 * 1024)
            .expect_err("32 KiB ceiling must abort compact PropertyCache streaming early");
    assert!(map_err.is_memory_limit());

    // 3. 256 KiB worker-stack regression gate: deep bracket nesting (2,048 levels) and
    //    budget-bounded streaming parse run safely in O(1) stack frames without recursion.
    let handle = std::thread::Builder::new()
        .name("name-cache-256k-stack".to_owned())
        .stack_size(256 * 1024)
        .spawn(move || {
            let deep_root = format!("{}{}", "[".repeat(2048), "]".repeat(2048));
            let err_root =
                NameCache::from_json_slice_with_max_heap_bytes(deep_root.as_bytes(), 64 * 1024)
                    .expect_err("deep array root must fail cleanly on 256 KiB stack");
            assert!(!err_root.is_memory_limit());
            assert_eq!(
                err_root.message(),
                "nameCache.json root must be a JSON object"
            );

            let deep_field = format!(
                r#"{{"ets/a.ets":{{"unknown":{}{}}}}}"#,
                "[".repeat(2048),
                "]".repeat(2048)
            );
            let err_field =
                NameCache::from_json_slice_with_max_heap_bytes(deep_field.as_bytes(), 64 * 1024)
                    .expect_err("deep unknown field must fail cleanly on 256 KiB stack");
            assert!(!err_field.is_memory_limit());
            assert_eq!(
                err_field.message(),
                r#"invalid field "unknown" in file entry "ets/a.ets""#
            );

            let amp_err =
                NameCache::from_json_slice_with_max_heap_bytes(raw.as_bytes(), tight_limit)
                    .expect_err("prefix amplification must fail cleanly on 256 KiB stack");
            assert!(amp_err.is_memory_limit());
        })
        .expect("spawn 256 KiB stack worker");
    handle.join().expect("256 KiB stack worker panicked");
}

#[test]
fn name_cache_preflights_scoped_key_segments_single_file_path_variants_and_vec_growth() {
    use std::fmt::Write as _;

    // 1. Crafted `#a#a#a...` scoped key (`2,050` `#`-delimited scope segments + 1 leaf
    //    in `< 4.5 KiB` raw JSON expanding to `> 48 KiB` of `Vec<String>` headers on
    //    64-bit, `> 24 KiB` on 32-bit) must reject during preflight before allocating
    //    the segment `Vec<String>`.
    let scoped_key = "#a".repeat(2051);
    let raw_scoped = format!(r#"{{"a.ets":{{"IdentifierCache":{{"{scoped_key}":"b"}}}}}}"#);
    assert!(
        raw_scoped.len() < 4608,
        "expected raw scoped-key JSON < 4.5 KiB (4608 B), got {} B",
        raw_scoped.len()
    );

    let scoped_budget: u64 = if cfg!(target_pointer_width = "64") {
        40 * 1024
    } else {
        20 * 1024
    };
    let scoped_err =
        NameCache::from_json_slice_with_max_heap_bytes(raw_scoped.as_bytes(), scoped_budget)
            .expect_err("40 KiB budget must reject 2,050-segment `#a#a...` scoped-key expansion");
    assert!(
        scoped_err.is_memory_limit(),
        "expected memory-limit error on `#a#a...` preflight, got: {scoped_err}"
    );
    let scoped_full = NameCache::from_json_slice(raw_scoped.as_bytes())
        .expect("unbounded parse of 2,050-segment `#a#a...` key must succeed");
    let min_expected_scoped = (2050 * std::mem::size_of::<String>()) as u64;
    assert!(
        scoped_full.approx_heap_bytes() > min_expected_scoped,
        "expected expanded scoped-key heap ({}) > {min_expected_scoped} B",
        scoped_full.approx_heap_bytes()
    );

    // Also verify `MemberMethodCache` follows the exact same preflight path.
    let raw_method_scoped =
        format!(r#"{{"a.ets":{{"MemberMethodCache":{{"{scoped_key}":"m"}}}}}}"#);
    let method_scoped_err =
        NameCache::from_json_slice_with_max_heap_bytes(raw_method_scoped.as_bytes(), scoped_budget)
            .expect_err("MemberMethodCache `#a#a...` expansion must reject during preflight");
    assert!(method_scoped_err.is_memory_limit());

    // 2. Single `32 KiB` `entryPackageInfo` + 1 file entry (`< 33 KiB` raw JSON whose
    //    `expand_path_variants` strings exceed `192 KiB`):
    //    - Rejects at `40 KiB` (`EntryPackageInfo` prefix preflight before duplicating 32 KiB);
    //    - Rejects at `80 KiB` inside `expand_path_variants_bounded` preflight before
    //      materializing the 6-8 `32 KiB` path variant `String`s;
    //    - Inferred `32 KiB` module prefix (`effective_entry_pkg()` without `entryPackageInfo`,
    //      `< 33 KiB` JSON) also rejects at `40 KiB` inside `expand_path_variants_bounded`!
    let pkg_32k = "p".repeat(32 * 1024);
    let raw_single_entry_pkg = format!(
        r#"{{"entryPackageInfo":"{pkg_32k}|1.0.0","ets/a.ets":{{"obfName":"ets/b.ets"}}}}"#
    );
    assert!(
        raw_single_entry_pkg.len() < 33 * 1024,
        "expected raw single-file entryPackageInfo JSON < 33 KiB, got {} B",
        raw_single_entry_pkg.len()
    );

    let err_40k =
        NameCache::from_json_slice_with_max_heap_bytes(raw_single_entry_pkg.as_bytes(), 40 * 1024)
            .expect_err("40 KiB budget must reject 32 KiB entryPackageInfo + 1 file entry");
    assert!(
        err_40k.is_memory_limit(),
        "expected is_memory_limit() == true at 40 KiB, got: {err_40k}"
    );

    let err_80k =
        NameCache::from_json_slice_with_max_heap_bytes(raw_single_entry_pkg.as_bytes(), 80 * 1024)
            .expect_err(
                "80 KiB budget must reject > 192 KiB expand_path_variants_bounded preflight",
            );
    assert!(
        err_80k.is_memory_limit(),
        "expected is_memory_limit() == true at 80 KiB, got: {err_80k}"
    );

    let full_single_pkg = NameCache::from_json_slice(raw_single_entry_pkg.as_bytes())
        .expect("unbounded single-file 32 KiB entryPackageInfo must succeed");
    assert!(
        full_single_pkg.approx_heap_bytes() > 192 * 1024,
        "expected expanded variants > 192 KiB, got {} B",
        full_single_pkg.approx_heap_bytes()
    );

    let raw_inferred_pkg =
        format!(r#"{{"{pkg_32k}/src/main/ets/a.ets":{{"obfName":"ets/b.ets"}}}}"#);
    assert!(raw_inferred_pkg.len() < 33 * 1024);
    let err_inferred_40k =
        NameCache::from_json_slice_with_max_heap_bytes(raw_inferred_pkg.as_bytes(), 40 * 1024)
            .expect_err("40 KiB budget must reject inferred 32 KiB prefix variant expansion");
    assert!(err_inferred_40k.is_memory_limit());

    // 3. `push_vec_bounded` capacity-doubling preflight: 17 file entries force
    //    `Vec<FileCacheEntry>` capacity transitions `0 -> 4 -> 8 -> 16 -> 32`.
    //    A budget 1 byte below `approx_heap_bytes()` must fail cleanly with
    //    `is_memory_limit()`, while exact `approx_heap_bytes()` succeeds.
    let mut raw_17_files = String::from("{");
    for i in 0..17usize {
        if i > 0 {
            raw_17_files.push(',');
        }
        let _ = write!(
            raw_17_files,
            r##""ets/f{i}.ets":{{"MemberMethodCache":{{"#C#m0":"a","#C#m1":"a","#C#m2":"a","#C#m3":"a","#C#m4":"a"}}}}"##
        );
    }
    raw_17_files.push('}');

    let parsed_17 = NameCache::from_json_slice(raw_17_files.as_bytes()).expect("parse 17 files");
    let exact_17 = parsed_17.approx_heap_bytes();
    let ok_exact_17 =
        NameCache::from_json_slice_with_max_heap_bytes(raw_17_files.as_bytes(), exact_17)
            .expect("exact budget at Vec doubling boundary must succeed");
    assert_eq!(ok_exact_17, parsed_17);
    assert_eq!(ok_exact_17.approx_heap_bytes(), exact_17);
    let err_under_17 =
        NameCache::from_json_slice_with_max_heap_bytes(raw_17_files.as_bytes(), exact_17 - 1)
            .expect_err("1 byte below Vec doubling boundary must reject before reallocating");
    assert!(err_under_17.is_memory_limit());
}
