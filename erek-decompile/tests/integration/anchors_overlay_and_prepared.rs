//! Hermetic L1 integration tests for `#148` Wave 4 Stage 3B contracts:
//! - Zero-mutation [`erek_ir::SymbolOverlay`] symbolication across functions,
//!   covered vs uncovered classes (`DynamicEcma` & `StaticArkTS`), and
//!   `--split-modules` [`RecordPathMap::from_symbol_overlay`] / automatic path
//!   restoration;
//! - 3-way [`SourceAnchor`] (`Exact`, `Folded`, `FunctionHeader`),
//!   [`erek_ir::BytecodeProvenance`] correlation, [`TextSpan`] UTF-8 slicing,
//!   and total UTF-8 ↔ UTF-16 [`LineColIndex`] conversions;
//! - Snapshot-reusable [`PreparedDecompile`] (`Send + Sync`, `split_plan`,
//!   on-demand `decompile_function` and `decompile_split_entry` parity);
//! - Named extension return structs ([`EmittedParamsRet`], [`TopLevelSugarEmit`]).

use std::collections::BTreeMap;
use std::sync::Arc;

use erek_decompile::anchor::{
    anchors_for_bytecode_pc, anchors_for_func, anchors_for_inst, resolve_offset_anchor,
};
use erek_decompile::emit::{EmittedParamsRet, TopLevelSugarEmit};
use erek_decompile::split::{PlannedSplitFile, SplitFileKind};
use erek_decompile::{
    AnchorOverflowError, AnchorPrecision, AnchorTarget, DecompileExtension, EmitOptions, Emitter,
    LineCol, LineColIndex, PreparedDecompile, RecordPathMap, SourceAnchor, TextSpan,
    decompile_module, decompile_module_split, try_decompile_module, try_decompile_module_split,
};
use erek_ir::consts::Const;
use erek_ir::frame::FrameAbi;
use erek_ir::function::{Block, DebugData, FunctionData, Inst, Value, ValueDef};
use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, InstId, ModuleRecordId, ValueId};
use erek_ir::module::{
    ClassData, ClassRole, Dialect, EsModule, ExportDecl, FieldData, FuncRole, FunctionKind,
    ImportDecl, Modifiers, Module, ModuleRecord, ModuleRecordKind, ModuleRequest, Signature,
    SourceLang,
};
use erek_ir::op::{
    BinOp, CallKind, DefineClassData, EnvBase, MemberAttrs, ModuleVarKind, Op, OwnStoreKind,
    StaticBinOp, StaticScalarTy,
};
use erek_ir::symbol::{FunctionSymbolOverride, SymbolOverlayParts};
use erek_ir::ty::{StaticTy, Ty};
use erek_ir::{BytecodeProvenance, BytecodeSpan, SymbolOverlay, modules_structurally_eq};

// ── Hermetic IR Helpers ──────────────────────────────────────────────────────

fn add_record_class(m: &mut Module, desc: &str) -> ClassId {
    let cid = ClassId::new(m.classes.len() as u32);
    let sym = m.sym.intern(desc);
    let mut cls = ClassData::new(sym, sym);
    cls.role = ClassRole::ModuleRecord;
    m.classes.push(cls);
    cid
}

fn add_normal_class(m: &mut Module, desc: &str, short_name: &str) -> ClassId {
    let cid = ClassId::new(m.classes.len() as u32);
    let d_sym = m.sym.intern(desc);
    let n_sym = m.sym.intern(short_name);
    let mut cls = ClassData::new(d_sym, n_sym);
    cls.role = ClassRole::Normal;
    m.classes.push(cls);
    cid
}

fn add_dyn_fn(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    kind: FunctionKind,
    role: FuncRole,
    _is_static: bool,
    formal_params: usize,
) -> (FuncId, BlockId, Vec<ValueId>) {
    let sym = m.sym.intern(name);
    let fid = FuncId::new(m.functions.len() as u32);
    let mut fd = FunctionData::new(cid, sym, kind);
    fd.role = role;
    fd.modifiers |= Modifiers::STATIC;
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);

    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(fid).unwrap().blocks.push(bid);

    let total_params = 3 + formal_params;
    let mut params = Vec::with_capacity(total_params);
    for idx in 0..total_params {
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(idx as u16),
            ty: Ty::Any,
        });
        m.func_mut(fid).unwrap().params.push(vid);
        params.push(vid);
    }
    (fid, bid, params)
}

fn emit_val_with_id(m: &mut Module, b: BlockId, op: Op, ty: Ty) -> (InstId, ValueId) {
    assert!(op.has_result(), "{op:?} has no result");
    let iid = InstId::new(m.insts.len() as u32);
    let vid = ValueId::new(m.values.len() as u32);
    m.insts.push(Inst {
        op,
        result: Some(vid),
        block: b,
        loc: None,
    });
    m.values.push(Value {
        def: ValueDef::Inst(iid),
        ty,
    });
    m.block_mut(b).unwrap().insts.push(iid);
    (iid, vid)
}

fn emit_val(m: &mut Module, b: BlockId, op: Op) -> ValueId {
    emit_val_with_id(m, b, op, Ty::Any).1
}

fn emit_void_with_id(m: &mut Module, b: BlockId, op: Op) -> InstId {
    assert!(!op.has_result(), "{op:?} has a result");
    let iid = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op,
        result: None,
        block: b,
        loc: None,
    });
    m.block_mut(b).unwrap().insts.push(iid);
    iid
}

fn load_num(m: &mut Module, b: BlockId, n: f64) -> ValueId {
    let cid = m.consts.push(Const::number(n));
    emit_val(m, b, Op::LoadConst(cid))
}

fn load_undef(m: &mut Module, b: BlockId) -> ValueId {
    let cid = m.consts.push(Const::Undefined);
    emit_val(m, b, Op::LoadConst(cid))
}

fn try_global(m: &mut Module, b: BlockId, name: &str) -> (InstId, ValueId) {
    let sym = m.sym.intern(name);
    let undef = load_undef(m, b);
    emit_val_with_id(
        m,
        b,
        Op::TryGetGlobal {
            name: sym,
            default: Some(undef),
        },
        Ty::Any,
    )
}

fn define_func_op(body: FuncId, length: u16) -> Op {
    Op::DefineFunc {
        body,
        env: EnvBase::Current,
        captures: Vec::new(),
        length,
    }
}

fn assert_valid_sorted_anchors(text: &str, anchors: &[SourceAnchor]) {
    let mut prev_key = (0u32, 0u32);
    for (idx, a) in anchors.iter().enumerate() {
        let key = (a.text_span.start, a.text_span.end);
        if idx > 0 {
            assert!(
                prev_key <= key,
                "anchors must be sorted by (start, end): prev={prev_key:?}, cur={key:?}"
            );
        }
        prev_key = key;
        assert!(
            a.text_span.start <= a.text_span.end,
            "invalid inverted TextSpan: {a:?}"
        );
        let start = a.text_span.start as usize;
        let end = a.text_span.end as usize;
        assert!(
            end <= text.len(),
            "anchor end {end} exceeds text len {} ({a:?})",
            text.len()
        );
        assert!(
            text.is_char_boundary(start) && text.is_char_boundary(end),
            "anchor [{start}, {end}) is not on UTF-8 char boundaries"
        );
        let slice = &text[start..end];
        assert!(
            !slice.trim().is_empty(),
            "anchor [{start}, {end}) sliced only whitespace: {a:?}"
        );
    }
}

// ── 1. Zero-Mutation `SymbolOverlay` Tests ────────────────────────────────────

#[test]
fn symbol_overlay_zero_mutation_dynamic_functions_and_covered_vs_uncovered_classes() {
    let mut m = Module::new();
    let covered_rec = add_record_class(&mut m, "Lapp/covered;");
    let uncovered_rec = add_record_class(&mut m, "Lapp/uncovered;");

    // Covered top-level function `a0` -> leaf override `fetchAccount`, accessing
    // property `p0` -> `accountToken` and building `{ p0: x }`.
    let (f_cov, b_cov, params_cov) = add_dyn_fn(
        &mut m,
        covered_rec,
        "a0",
        FunctionKind::Function,
        FuncRole::Normal,
        true,
        1,
    );
    let p0_sym = m.sym.intern("p0");
    let loaded = emit_val(
        &mut m,
        b_cov,
        Op::LoadProp {
            object: params_cov[3],
            name: p0_sym,
        },
    );
    let _ = emit_void_with_id(
        &mut m,
        b_cov,
        Op::StoreProp {
            object: params_cov[3],
            name: p0_sym,
            value: loaded,
        },
    );
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let obj = emit_val(&mut m, b_cov, Op::AllocObject { shape: empty_shape });
    let _ = emit_void_with_id(
        &mut m,
        b_cov,
        Op::StoreOwnPropName {
            object: obj,
            name: p0_sym,
            value: loaded,
            kind: OwnStoreKind::OwnProp,
        },
    );
    let _ = emit_void_with_id(&mut m, b_cov, Op::Return { value: Some(obj) });

    // Covered function `a1` whose display-name fallback stem is a JS keyword (`class`),
    // verifying `Legalizer` produces valid JS identifier `class_`.
    let (f_kw, b_kw, params_kw) = add_dyn_fn(
        &mut m,
        covered_rec,
        "a1",
        FunctionKind::Function,
        FuncRole::Normal,
        true,
        1,
    );
    let _ = emit_void_with_id(
        &mut m,
        b_kw,
        Op::Return {
            value: Some(params_kw[3]),
        },
    );

    // Uncovered function `b0` in `uncovered_rec` accessing the EXACT SAME `p0_sym`:
    // because `uncovered_rec` is not covered in `SymbolOverlay`, `p0` must remain `p0`!
    let (_f_uncov, b_uncov, params_uncov) = add_dyn_fn(
        &mut m,
        uncovered_rec,
        "b0",
        FunctionKind::Function,
        FuncRole::Normal,
        true,
        1,
    );
    let raw_prop = emit_val(
        &mut m,
        b_uncov,
        Op::LoadProp {
            object: params_uncov[3],
            name: p0_sym,
        },
    );
    let _ = emit_void_with_id(
        &mut m,
        b_uncov,
        Op::Return {
            value: Some(raw_prop),
        },
    );

    // Entry init referencing `f_cov` and `f_kw` so top-level declarations render.
    let (_f_init, b_init, _) = add_dyn_fn(
        &mut m,
        covered_rec,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        true,
        0,
    );
    let c_cov = emit_val(&mut m, b_init, define_func_op(f_cov, 1));
    let g_cov = m.sym.intern("exportCov");
    let _ = emit_void_with_id(
        &mut m,
        b_init,
        Op::StoreGlobal {
            name: g_cov,
            value: c_cov,
        },
    );
    let c_kw = emit_val(&mut m, b_init, define_func_op(f_kw, 1));
    let g_kw = m.sym.intern("exportKw");
    let _ = emit_void_with_id(
        &mut m,
        b_init,
        Op::StoreGlobal {
            name: g_kw,
            value: c_kw,
        },
    );
    let undef = load_undef(&mut m, b_init);
    let _ = emit_void_with_id(&mut m, b_init, Op::Return { value: Some(undef) });

    let snapshot_before = m.clone();
    let sym_len_before = m.sym.len();

    let mut functions = vec![FunctionSymbolOverride::default(); m.functions.len()];
    functions[f_cov.index()] = FunctionSymbolOverride::new(None, Some("fetchAccount".to_owned()));
    functions[f_kw.index()] =
        FunctionSymbolOverride::new(Some("app/covered.class".to_owned()), None);

    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true, false],
        functions,
        properties: BTreeMap::from([("p0".to_owned(), "accountToken".to_owned())]),
        ..SymbolOverlayParts::default()
    }));

    let opts = EmitOptions {
        symbol_overlay: Some(overlay),
        ..EmitOptions::default()
    };
    let dm = decompile_module(&m, &opts);

    // Covered class function & property names are symbolicated and legalized:
    assert!(
        dm.text.contains("function fetchAccount("),
        "expected leaf override `fetchAccount` in:\n{}",
        dm.text
    );
    assert!(
        dm.text.contains("function class_("),
        "expected keyword display stem `class` to legalize as `class_` in:\n{}",
        dm.text
    );
    assert!(
        dm.text.contains(".accountToken"),
        "expected covered property `.accountToken` in:\n{}",
        dm.text
    );
    assert!(
        dm.text.contains("accountToken:"),
        "expected covered object-literal key `accountToken:` in:\n{}",
        dm.text
    );

    // Uncovered class function & property names remain untouched:
    assert!(
        dm.text.contains("function b0(") && dm.text.contains(".p0"),
        "expected uncovered class `b0` to retain `.p0` in:\n{}",
        dm.text
    );

    // Zero mutation of `&Module` and `SymbolTable`:
    assert_eq!(m.sym.len(), sym_len_before);
    assert_eq!(m.sym.resolve(p0_sym), Some("p0"));
    assert_eq!(modules_structurally_eq(&snapshot_before, &m), Ok(()));
}

#[test]
fn symbol_overlay_zero_mutation_static_arkts_covered_vs_uncovered_classes() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let make_static_class =
        |m: &mut Module, desc: &str, short: &str| -> (ClassId, FieldId, FuncId) {
            let cid = ClassId::new(m.classes.len() as u32);
            let d_sym = m.sym.intern(desc);
            let n_sym = m.sym.intern(short);
            let mut cls = ClassData::new(d_sym, n_sym);
            cls.role = ClassRole::Normal;
            cls.source_lang = SourceLang::ArkTS;
            cls.modifiers = Modifiers::PUBLIC;
            m.classes.push(cls);

            let f_sym = m.sym.intern("f0");
            let field_id = FieldId::new(0);
            m.classes[cid.index()].fields.push(FieldData {
                name: f_sym,
                ty: Ty::Static(StaticTy::I32),
                modifiers: Modifiers::PUBLIC,
                initial_value: None,
                annotations: Vec::new(),
            });

            let m_sym = m.sym.intern("m0");
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::with_dialect_and_modifiers(
                cid,
                m_sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                Modifiers::PUBLIC,
            );
            fd.frame_abi = FrameAbi::for_static_arkts(false);
            let self_ty = Ty::Static(StaticTy::Reference(cid));
            let i32_ty = Ty::Static(StaticTy::I32);
            fd.sig = Some(Signature {
                return_ty: Some(i32_ty.clone()),
                param_tys: vec![self_ty.clone(), i32_ty.clone()],
            });
            fd.debug = Some(DebugData {
                param_names: vec![m.sym.intern("this"), m.sym.intern("delta")],
                ..DebugData::default()
            });
            let p_this = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(0),
                ty: self_ty,
            });
            let p_delta = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(1),
                ty: i32_ty.clone(),
            });
            fd.params = vec![p_this, p_delta];

            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);

            let cur = emit_val_with_id(
                m,
                bid,
                Op::LoadField {
                    obj: p_this,
                    class: cid,
                    field: field_id,
                },
                i32_ty.clone(),
            )
            .1;
            let next = emit_val_with_id(
                m,
                bid,
                Op::StaticBinary {
                    op: StaticBinOp::Add,
                    ty: StaticScalarTy::I32,
                    lhs: cur,
                    rhs: p_delta,
                },
                i32_ty,
            )
            .1;
            let _ = emit_void_with_id(
                m,
                bid,
                Op::StoreField {
                    obj: p_this,
                    class: cid,
                    field: field_id,
                    val: next,
                },
            );
            let _ = emit_void_with_id(m, bid, Op::Return { value: Some(next) });

            (cid, field_id, fid)
        };

    let (cov_cls, _, cov_fn) = make_static_class(&mut m, "Lpkg/CoveredBox;", "CoveredBox");
    let (uncov_cls, _, uncov_fn) = make_static_class(&mut m, "Lpkg/RawBox;", "RawBox");
    assert_eq!(cov_cls.index(), 0);
    assert_eq!(uncov_cls.index(), 1);
    assert_ne!(cov_fn, uncov_fn);

    let snapshot_before = m.clone();

    let mut functions = vec![FunctionSymbolOverride::default(); m.functions.len()];
    functions[cov_fn.index()] = FunctionSymbolOverride::new(None, Some("addCount".to_owned()));

    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true, false],
        functions,
        properties: BTreeMap::from([("f0".to_owned(), "count".to_owned())]),
        ..SymbolOverlayParts::default()
    }));

    let dm = decompile_module(
        &m,
        &EmitOptions {
            symbol_overlay: Some(overlay),
            ..EmitOptions::default()
        },
    );

    assert!(
        dm.text.contains("class CoveredBox")
            && dm.text.contains("count: int")
            && dm.text.contains("addCount(delta: int): int")
            && dm.text.contains("this.count"),
        "expected symbolicated CoveredBox in:\n{}",
        dm.text
    );
    assert!(
        dm.text.contains("class RawBox")
            && dm.text.contains("f0: int")
            && dm.text.contains("m0(delta: int): int")
            && dm.text.contains("this.f0"),
        "expected untouched RawBox in:\n{}",
        dm.text
    );
    assert_eq!(modules_structurally_eq(&snapshot_before, &m), Ok(()));
}

#[test]
fn symbol_overlay_split_modules_record_path_map_and_auto_derivation() {
    let mut m = Module::new();
    let rec_home = add_record_class(&mut m, "Lapp/x1/y1;");
    let rec_client = add_record_class(&mut m, "Lapp/x1/y2;");

    // Attach ESM metadata on `rec_home` importing `./y2` (`rec_client`).
    let req_sym = m.sym.intern("./y2");
    let imp_name = m.sym.intern("runQuery");
    let esm_home = EsModule {
        imports: vec![ImportDecl::Regular {
            local_name: imp_name,
            import_name: imp_name,
            module_request: req_sym,
        }],
        exports: Vec::new(),
        module_requests: vec![ModuleRequest {
            specifier: req_sym,
            lazy: false,
        }],
    };
    let mr_home = ModuleRecordId::new(m.module_records.len() as u32);
    let home_name = m.sym.intern("app/x1/y1");
    m.module_records.push(ModuleRecord {
        name: home_name,
        owner_class: Some(rec_home),
        entry_func: None,
        kind: ModuleRecordKind::Esm(esm_home),
    });
    m.classes[rec_home.index()].module_record = Some(mr_home);

    let esm_client = EsModule {
        imports: Vec::new(),
        exports: vec![ExportDecl::Local {
            local_name: imp_name,
            export_name: imp_name,
        }],
        module_requests: Vec::new(),
    };
    let mr_client = ModuleRecordId::new(m.module_records.len() as u32);
    let client_name = m.sym.intern("app/x1/y2");
    m.module_records.push(ModuleRecord {
        name: client_name,
        owner_class: Some(rec_client),
        entry_func: None,
        kind: ModuleRecordKind::Esm(esm_client),
    });
    m.classes[rec_client.index()].module_record = Some(mr_client);

    // Populate entry functions for both records.
    let (f_home, b_home, _) = add_dyn_fn(
        &mut m,
        rec_home,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        true,
        0,
    );
    m.module_records[mr_home.index()].entry_func = Some(f_home);
    let imported_fn = emit_val(
        &mut m,
        b_home,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
    );
    let call_res = emit_val(
        &mut m,
        b_home,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: imported_fn,
            this: None,
            args: vec![],
        },
    );
    let _ = emit_void_with_id(
        &mut m,
        b_home,
        Op::Return {
            value: Some(call_res),
        },
    );

    let (f_client, b_client, _) = add_dyn_fn(
        &mut m,
        rec_client,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        true,
        0,
    );
    m.module_records[mr_client.index()].entry_func = Some(f_client);
    let n42 = load_num(&mut m, b_client, 42.0);
    let _ = emit_void_with_id(
        &mut m,
        b_client,
        Op::StoreModuleVar {
            index: 0,
            value: n42,
        },
    );
    let undef = load_undef(&mut m, b_client);
    let _ = emit_void_with_id(&mut m, b_client, Op::Return { value: Some(undef) });

    let snapshot_before = m.clone();

    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        exact_record_paths: BTreeMap::from([(
            "app/x1/y1".to_owned(),
            "app/pages/dashboard.ts".to_owned(),
        )]),
        record_segment_fallbacks: BTreeMap::from([
            ("x1".to_owned(), "services".to_owned()),
            ("y2".to_owned(), "apiClient".to_owned()),
        ]),
        ..SymbolOverlayParts::default()
    }));

    // 1) Explicit `RecordPathMap::from_symbol_overlay` (`ts: false` -> `.js`, `ts: true` -> `.ts`):
    let explicit_map = Arc::new(RecordPathMap::from_symbol_overlay(&overlay));
    let split_explicit_js = decompile_module_split(
        &m,
        &EmitOptions {
            record_path_map: Some(Arc::clone(&explicit_map)),
            ..EmitOptions::default()
        },
    );

    // 2) Auto-derived when `record_path_map` is `None` and `symbol_overlay` is `Some`:
    let split_auto_js = decompile_module_split(
        &m,
        &EmitOptions {
            symbol_overlay: Some(Arc::clone(&overlay)),
            ..EmitOptions::default()
        },
    );
    assert_eq!(split_explicit_js.files, split_auto_js.files);
    let paths_js: Vec<&str> = split_auto_js
        .files
        .iter()
        .map(|f| f.rel_path.as_str())
        .collect();
    assert_eq!(
        paths_js,
        vec!["app/pages/dashboard.js", "app/services/apiClient.js"]
    );

    let split_auto_ts = decompile_module_split(
        &m,
        &EmitOptions {
            ts: true,
            symbol_overlay: Some(overlay),
            ..EmitOptions::default()
        },
    );
    let paths_ts: Vec<&str> = split_auto_ts
        .files
        .iter()
        .map(|f| f.rel_path.as_str())
        .collect();
    assert_eq!(
        paths_ts,
        vec!["app/pages/dashboard.ts", "app/services/apiClient.ts"]
    );
    assert!(
        split_auto_js.files[0]
            .text
            .contains("from \"../services/apiClient\""),
        "expected rewritten relative import specifier in:\n{}",
        split_auto_js.files[0].text
    );
    assert_eq!(modules_structurally_eq(&snapshot_before, &m), Ok(()));
}

// ── 2. 3-Way `SourceAnchor`, `TextSpan` & `LineColIndex` Tests ────────────────

#[test]
fn source_anchors_disabled_by_default_and_sorted_valid_utf8_slices_when_enabled() {
    let mut m = Module::new();
    let rec = add_record_class(&mut m, "Lapp/anchors;");

    // Helper closure `innerFn(x)` -> `return x + 1`
    let (f_inner, b_inner, p_inner) = add_dyn_fn(
        &mut m,
        rec,
        "innerFn",
        FunctionKind::Function,
        FuncRole::Normal,
        true,
        1,
    );
    let one = load_num(&mut m, b_inner, 1.0);
    let (inst_inner_add, sum_inner) = emit_val_with_id(
        &mut m,
        b_inner,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: p_inner[3],
            rhs: one,
        },
        Ty::Any,
    );
    let inst_inner_ret = emit_void_with_id(
        &mut m,
        b_inner,
        Op::Return {
            value: Some(sum_inner),
        },
    );

    // Inline class `Counter` with constructor and method `step()`
    let cls_counter = add_normal_class(&mut m, "Lapp/Counter;", "Counter");
    let (f_ctor, b_ctor, p_ctor) = add_dyn_fn(
        &mut m,
        cls_counter,
        "Counter",
        FunctionKind::Constructor,
        FuncRole::Normal,
        false,
        1,
    );
    let val_sym = m.sym.intern("value");
    let inst_ctor_store = emit_void_with_id(
        &mut m,
        b_ctor,
        Op::StoreProp {
            object: p_ctor[2],
            name: val_sym,
            value: p_ctor[3],
        },
    );
    let _ = emit_void_with_id(
        &mut m,
        b_ctor,
        Op::Return {
            value: Some(p_ctor[2]),
        },
    );

    let (f_step, b_step, p_step) = add_dyn_fn(
        &mut m,
        cls_counter,
        "step",
        FunctionKind::Function,
        FuncRole::Normal,
        false,
        0,
    );
    let (inst_step_load, cur_v) = emit_val_with_id(
        &mut m,
        b_step,
        Op::LoadProp {
            object: p_step[2],
            name: val_sym,
        },
        Ty::Any,
    );
    let inst_step_ret = emit_void_with_id(&mut m, b_step, Op::Return { value: Some(cur_v) });

    // Top-level function `compute(a)`:
    // - multi-instruction folded object literal `{ k: a, n: 2 }` (`Folded`)
    // - inline closure `innerFn`
    // - inline class `Counter`
    // - global call `sink(obj, innerFn)` (`Exact`)
    let (f_top, b_top, p_top) = add_dyn_fn(
        &mut m,
        rec,
        "compute",
        FunctionKind::Function,
        FuncRole::Normal,
        true,
        1,
    );
    let empty_shape = m.consts.push(Const::ObjectLiteral(Vec::new()));
    let (inst_alloc_obj, obj) = emit_val_with_id(
        &mut m,
        b_top,
        Op::AllocObject { shape: empty_shape },
        Ty::Any,
    );
    let k_sym = m.sym.intern("k");
    let inst_store_k = emit_void_with_id(
        &mut m,
        b_top,
        Op::StoreOwnPropName {
            object: obj,
            name: k_sym,
            value: p_top[3],
            kind: OwnStoreKind::OwnProp,
        },
    );
    let n_sym = m.sym.intern("n");
    let two = load_num(&mut m, b_top, 2.0);
    let _ = emit_void_with_id(
        &mut m,
        b_top,
        Op::StoreOwnPropName {
            object: obj,
            name: n_sym,
            value: two,
            kind: OwnStoreKind::OwnProp,
        },
    );

    let closure_val = emit_val(&mut m, b_top, define_func_op(f_inner, 1));
    let (inst_sink_callee, sink_fn) = try_global(&mut m, b_top, "sink");
    let (inst_sink_call, _) = emit_val_with_id(
        &mut m,
        b_top,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: sink_fn,
            this: None,
            args: vec![obj, closure_val],
        },
        Ty::Any,
    );

    let step_key = m.consts.push(Const::String(m.sym.intern("step")));
    let step_ref = m.consts.push(Const::method_ref(f_step));
    let aff = m.consts.push(Const::MethodAffiliate(0));
    let count_lit = m.consts.push(Const::Int32(1));
    let buf = m.consts.push(Const::ArrayLiteral(vec![
        step_key, step_ref, aff, count_lit,
    ]));
    let hole_cid = m.consts.push(Const::Hole);
    let hole_v = emit_val(&mut m, b_top, Op::LoadConst(hole_cid));
    let cls_val = emit_val(
        &mut m,
        b_top,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_ctor,
            heritage: Some(hole_v),
            members: buf,
            member_attrs: vec![MemberAttrs {
                is_static: false,
                kind: FunctionKind::Function,
            }],
            count: 1,
        })),
    );
    let inst_top_ret = emit_void_with_id(
        &mut m,
        b_top,
        Op::Return {
            value: Some(cls_val),
        },
    );

    // ModuleInit referencing `compute` so it emits as a top-level function.
    let (_f_main, b_main, _) = add_dyn_fn(
        &mut m,
        rec,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        true,
        0,
    );
    let top_closure = emit_val(&mut m, b_main, define_func_op(f_top, 1));
    let g_compute = m.sym.intern("computeGlobal");
    let _ = emit_void_with_id(
        &mut m,
        b_main,
        Op::StoreGlobal {
            name: g_compute,
            value: top_closure,
        },
    );
    let undef = load_undef(&mut m, b_main);
    let _ = emit_void_with_id(&mut m, b_main, Op::Return { value: Some(undef) });

    // 1) Default `capture_anchors: false` emits zero anchors.
    let dm_off = decompile_module(&m, &EmitOptions::default());
    assert!(dm_off.anchors.is_empty());
    let split_off = decompile_module_split(&m, &EmitOptions::default());
    assert!(split_off.files.iter().all(|f| f.anchors.is_empty()));

    // 2) Populate `BytecodeProvenance` and enable `capture_anchors: true`.
    let mut prov = BytecodeProvenance::with_inst_capacity(m.insts.len());
    assert!(prov.set(inst_inner_add, BytecodeSpan::new(f_inner, 4, 8)));
    assert!(prov.set(inst_inner_ret, BytecodeSpan::new(f_inner, 8, 9)));
    assert!(prov.set(inst_ctor_store, BytecodeSpan::new(f_ctor, 2, 6)));
    assert!(prov.set(inst_step_load, BytecodeSpan::new(f_step, 0, 4)));
    assert!(prov.set(inst_step_ret, BytecodeSpan::new(f_step, 4, 5)));
    assert!(prov.set(inst_alloc_obj, BytecodeSpan::new(f_top, 0, 2)));
    assert!(prov.set(inst_store_k, BytecodeSpan::new(f_top, 2, 7)));
    assert!(prov.set(inst_sink_call, BytecodeSpan::new(f_top, 12, 18)));
    assert!(prov.set(inst_top_ret, BytecodeSpan::new(f_top, 24, 25)));

    let opts = EmitOptions {
        capture_anchors: true,
        bytecode_provenance: Some(Arc::new(prov)),
        ..EmitOptions::default()
    };
    let dm = try_decompile_module(&m, &opts).expect("anchor capture must not overflow");
    assert_eq!(
        dm.text, dm_off.text,
        "anchor capture must never perturb emitted text"
    );
    assert!(!dm.anchors.is_empty());
    assert_valid_sorted_anchors(&dm.text, &dm.anchors);

    // Verify `FunctionHeader` anchors exist for `f_top`, `f_inner`, `f_ctor`, and `f_step`:
    for expected_fn in [f_top, f_inner, f_ctor, f_step] {
        let has_hdr = anchors_for_func(&dm.anchors, expected_fn).any(|a| {
            a.target == AnchorTarget::Function(expected_fn)
                && a.precision == AnchorPrecision::FunctionHeader
        });
        assert!(
            has_hdr,
            "missing FunctionHeader anchor for {expected_fn:?} in:\n{}\nanchors={:#?}",
            dm.text, dm.anchors
        );
    }

    // Verify `Exact` instruction anchor + joined `BytecodeSpan` on `inst_sink_call`:
    let sink_anchors: Vec<&SourceAnchor> = anchors_for_inst(&dm.anchors, inst_sink_call).collect();
    assert!(
        !sink_anchors.is_empty(),
        "expected instruction anchor for sink() call"
    );
    assert!(sink_anchors.iter().any(|a| {
        a.precision == AnchorPrecision::Exact
            && a.bytecode_span == Some(BytecodeSpan::new(f_top, 12, 18))
            && dm.text[a.text_span.start as usize..a.text_span.end as usize].contains("sink(")
    }));

    // Verify `anchors_for_bytecode_pc` finds the instruction covering PC 5 in `f_inner`:
    let pc_hits: Vec<&SourceAnchor> = anchors_for_bytecode_pc(&dm.anchors, f_inner, 5).collect();
    assert!(
        pc_hits.iter().any(|a| {
            a.target
                == AnchorTarget::Instruction {
                    func: f_inner,
                    inst: inst_inner_add,
                }
        }),
        "expected PC=5 in {f_inner:?} to hit inst_inner_add: {pc_hits:?}"
    );

    // Verify folded object literal (`AllocObject` + `StoreOwnPropName`) carries `AnchorPrecision::Folded`
    // on the `{ k: ..., n: ... }` literal spans rather than fabricating `Exact`:
    let obj_lit_anchors: Vec<&SourceAnchor> = dm
        .anchors
        .iter()
        .filter(|a| {
            let slice = &dm.text[a.text_span.start as usize..a.text_span.end as usize];
            matches!(
                a.target,
                AnchorTarget::Instruction { inst, .. }
                    if inst == inst_alloc_obj || inst == inst_store_k
            ) && slice.contains('{')
                && slice.contains("k:")
        })
        .collect();
    assert!(
        !obj_lit_anchors.is_empty()
            && obj_lit_anchors
                .iter()
                .all(|a| a.precision == AnchorPrecision::Folded),
        "folded object literal spans must carry AnchorPrecision::Folded, got: {obj_lit_anchors:?}"
    );

    // Verify `resolve_offset_anchor` resolves the narrowest containing span:
    // - `sink_pos` (`'s'` of `sink`) hits the 4-byte callee `TryGetGlobal` (`inst_sink_callee`),
    // - `sink_pos + 4` (`'('` of `sink(...)`) hits the enclosing `Call` (`inst_sink_call`)!
    let sink_pos = dm.text.find("sink(").expect("sink call present") as u32;
    let resolved_callee =
        resolve_offset_anchor(&dm.anchors, sink_pos).expect("callee offset must resolve");
    assert_eq!(
        resolved_callee.text_span,
        TextSpan::new(sink_pos, sink_pos + 4)
    );
    assert_eq!(
        resolved_callee.target,
        AnchorTarget::Instruction {
            func: f_top,
            inst: inst_sink_callee
        }
    );
    let resolved_call =
        resolve_offset_anchor(&dm.anchors, sink_pos + 4).expect("call paren offset must resolve");
    assert!(resolved_call.text_span.contains_offset(sink_pos + 4));
    assert_eq!(
        resolved_call.target,
        AnchorTarget::Instruction {
            func: f_top,
            inst: inst_sink_call
        }
    );
}

#[derive(Debug)]
struct MockAnchorSugarExt {
    top_func: FuncId,
    comp_ctor: FuncId,
    comp_method: FuncId,
}

impl DecompileExtension for MockAnchorSugarExt {
    fn precompute_components(&self, em: &mut Emitter<'_>, _root_func: FuncId) {
        if em.has_sugar_component(self.comp_ctor, "DemoWidget") {
            return;
        }
        let saved_stats = std::mem::take(em.stats_mut());
        let saved_fb = em.current_fn_has_fallback();
        let saved_kind = em.current_kind();
        let saved_depth = em.class_depth();
        let saved_hoisted = std::mem::take(em.hoisted_mut());

        let (_rf, body) = em.func_nodes(self.comp_ctor, false);
        // Use `\r\n` on the sugar header lines to verify cached sugar line
        // splicing trims trailing `\r` as well as `\n` without perturbing anchors.
        let mut out = String::from("@ComponentWidget\r\nstruct DemoWidget {\r\n");
        for node in &body {
            em.emit_node(node, 1, &mut out);
        }
        let prev_depth = em.class_depth();
        em.set_class_depth(prev_depth + 1);
        em.emit_class_method("", 1, "renderView", self.comp_method, None, &mut out);
        em.set_class_depth(prev_depth);
        out.push_str("}\n");

        let delta_stats = std::mem::replace(em.stats_mut(), saved_stats);
        let had_fb = em.current_fn_has_fallback();
        em.set_current_fn_has_fallback(saved_fb);
        em.set_current_kind(saved_kind);
        em.set_class_depth(saved_depth);
        *em.hoisted_mut() = saved_hoisted;

        em.insert_sugar_component(
            self.comp_ctor,
            "DemoWidget".to_owned(),
            out,
            delta_stats,
            had_fb,
        );
    }

    fn try_emit_top_level_func(
        &self,
        em: &mut Emitter<'_>,
        fid: FuncId,
        out: &mut String,
    ) -> Option<TopLevelSugarEmit> {
        if fid != self.top_func {
            return None;
        }
        let (rf, body) = em.func_nodes(fid, true);
        let EmittedParamsRet {
            params,
            ret_annotation,
        } = em.params_ret(&rf);
        out.push_str(&format!(
            "@EntryBuilder\nfunction customRender({params}){ret_annotation} {{\n"
        ));
        for node in &body {
            em.emit_node(node, 1, out);
        }
        out.push_str("}\n");
        Some(TopLevelSugarEmit {
            emitted_name: "customRender".to_owned(),
            raw_name: "rawBuilder".to_owned(),
        })
    }
}

#[test]
fn source_anchors_across_static_arkts_extension_hooks_and_split_modules() {
    // Part A: `DecompileExtension` custom top-level sugar + precomputed component sugar
    let mut m_dyn = Module::new();
    let rec = add_record_class(&mut m_dyn, "Lapp/ui;");
    let cls_widget = add_normal_class(&mut m_dyn, "Lapp/DemoWidget;", "DemoWidget");

    let (f_top, b_top, p_top) = add_dyn_fn(
        &mut m_dyn,
        rec,
        "rawBuilder",
        FunctionKind::Function,
        FuncRole::Normal,
        true,
        1,
    );
    let ten = load_num(&mut m_dyn, b_top, 10.0);
    let (inst_top_add, top_sum) = emit_val_with_id(
        &mut m_dyn,
        b_top,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: p_top[3],
            rhs: ten,
        },
        Ty::Any,
    );
    let _ = emit_void_with_id(
        &mut m_dyn,
        b_top,
        Op::Return {
            value: Some(top_sum),
        },
    );

    let (f_wctor, b_wctor, p_wctor) = add_dyn_fn(
        &mut m_dyn,
        cls_widget,
        "DemoWidget",
        FunctionKind::Constructor,
        FuncRole::Normal,
        false,
        0,
    );
    let title_sym = m_dyn.sym.intern("title");
    let five = load_num(&mut m_dyn, b_wctor, 5.0);
    let inst_wctor_store = emit_void_with_id(
        &mut m_dyn,
        b_wctor,
        Op::StoreProp {
            object: p_wctor[2],
            name: title_sym,
            value: five,
        },
    );
    let _ = emit_void_with_id(
        &mut m_dyn,
        b_wctor,
        Op::Return {
            value: Some(p_wctor[2]),
        },
    );

    let (f_wmethod, b_wmethod, p_wmethod) = add_dyn_fn(
        &mut m_dyn,
        cls_widget,
        "renderView",
        FunctionKind::Function,
        FuncRole::Normal,
        false,
        0,
    );
    let (inst_wmethod_load, w_val) = emit_val_with_id(
        &mut m_dyn,
        b_wmethod,
        Op::LoadProp {
            object: p_wmethod[2],
            name: title_sym,
        },
        Ty::Any,
    );
    let _ = emit_void_with_id(&mut m_dyn, b_wmethod, Op::Return { value: Some(w_val) });

    let (_f_init, b_init, _) = add_dyn_fn(
        &mut m_dyn,
        rec,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        true,
        0,
    );
    // Keep `f_top` unconsumed at module top level so `emit_top_level_func` invokes
    // `DecompileExtension::try_emit_top_level_func` (`TopLevelSugarEmit`).

    let m_key = m_dyn
        .consts
        .push(Const::String(m_dyn.sym.intern("renderView")));
    let m_ref = m_dyn.consts.push(Const::method_ref(f_wmethod));
    let m_aff = m_dyn.consts.push(Const::MethodAffiliate(0));
    let m_cnt = m_dyn.consts.push(Const::Int32(1));
    let buf = m_dyn
        .consts
        .push(Const::ArrayLiteral(vec![m_key, m_ref, m_aff, m_cnt]));
    let hole_cid = m_dyn.consts.push(Const::Hole);
    let hole_v = emit_val(&mut m_dyn, b_init, Op::LoadConst(hole_cid));
    let cls_v = emit_val(
        &mut m_dyn,
        b_init,
        Op::DefineClass(Box::new(DefineClassData {
            ctor: f_wctor,
            heritage: Some(hole_v),
            members: buf,
            member_attrs: vec![MemberAttrs {
                is_static: false,
                kind: FunctionKind::Function,
            }],
            count: 0,
        })),
    );
    let g2 = m_dyn.sym.intern("DemoWidget");
    let _ = emit_void_with_id(
        &mut m_dyn,
        b_init,
        Op::StoreGlobal {
            name: g2,
            value: cls_v,
        },
    );
    let undef = load_undef(&mut m_dyn, b_init);
    let _ = emit_void_with_id(&mut m_dyn, b_init, Op::Return { value: Some(undef) });

    let ext = Arc::new(MockAnchorSugarExt {
        top_func: f_top,
        comp_ctor: f_wctor,
        comp_method: f_wmethod,
    });
    let ext_opts = EmitOptions {
        extension: Some(ext),
        capture_anchors: true,
        ..EmitOptions::default()
    };
    let dm_ext = try_decompile_module(&m_dyn, &ext_opts).expect("extension anchors");
    assert!(
        dm_ext
            .text
            .contains("@EntryBuilder\nfunction customRender("),
        "missing custom top-level sugar in:\n{}",
        dm_ext.text
    );
    assert!(
        !dm_ext.text.contains('\r'),
        "CRLF sugar component lines must never emit stray `\\r`:\n{:?}",
        dm_ext.text
    );
    assert!(
        dm_ext
            .text
            .contains("@ComponentWidget\nstruct DemoWidget {"),
        "missing precomputed sugar component in:\n{}",
        dm_ext.text
    );
    assert_valid_sorted_anchors(&dm_ext.text, &dm_ext.anchors);

    // Extension headers and inner instructions must all be anchored accurately:
    assert!(anchors_for_func(&dm_ext.anchors, f_top).any(|a| {
        a.precision == AnchorPrecision::FunctionHeader
            && dm_ext.text[a.text_span.start as usize..a.text_span.end as usize]
                .contains("function customRender")
    }));
    assert!(anchors_for_inst(&dm_ext.anchors, inst_top_add).any(|a| {
        dm_ext.text[a.text_span.start as usize..a.text_span.end as usize].contains("+ 10")
    }));
    assert!(
        anchors_for_inst(&dm_ext.anchors, inst_wctor_store).any(|a| {
            dm_ext.text[a.text_span.start as usize..a.text_span.end as usize]
                .contains("this.title = 5")
        })
    );
    assert!(
        anchors_for_inst(&dm_ext.anchors, inst_wmethod_load).any(|a| {
            dm_ext.text[a.text_span.start as usize..a.text_span.end as usize].contains("this.title")
        })
    );

    // `--split-modules` with extension + `capture_anchors: true`:
    let split_ext = try_decompile_module_split(&m_dyn, &ext_opts).expect("split extension anchors");
    assert_eq!(split_ext.files.len(), 1);
    assert!(!split_ext.files[0].anchors.is_empty());
    assert_valid_sorted_anchors(&split_ext.files[0].text, &split_ext.files[0].anchors);

    // Part B: `Dialect::StaticArkTS` single-file & `--split-modules` anchors
    let mut m_stat = Module::with_dialect(Dialect::StaticArkTS);
    let cid_stat = ClassId::new(0);
    let d_sym = m_stat.sym.intern("Lpkg/math/ETSGLOBAL;");
    let n_sym = m_stat.sym.intern("ETSGLOBAL");
    let mut cls_stat = ClassData::new(d_sym, n_sym);
    cls_stat.role = ClassRole::Global;
    cls_stat.source_lang = SourceLang::ArkTS;
    m_stat.classes.push(cls_stat);

    let f_stat = FuncId::new(0);
    let fn_sym = m_stat.sym.intern("doubleVal");
    let mut fd_stat = FunctionData::with_dialect_and_modifiers(
        cid_stat,
        fn_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC | Modifiers::STATIC,
    );
    fd_stat.frame_abi = FrameAbi::for_static_arkts(true);
    let i32_ty = Ty::Static(StaticTy::I32);
    fd_stat.sig = Some(Signature {
        return_ty: Some(i32_ty.clone()),
        param_tys: vec![i32_ty.clone()],
    });
    fd_stat.debug = Some(DebugData {
        param_names: vec![m_stat.sym.intern("x")],
        ..DebugData::default()
    });
    let p_x = ValueId::new(0);
    m_stat.values.push(Value {
        def: ValueDef::Param(0),
        ty: i32_ty.clone(),
    });
    fd_stat.params = vec![p_x];
    let b_stat = BlockId::new(0);
    m_stat.blocks.push(Block::default());
    fd_stat.blocks.push(b_stat);
    m_stat.functions.push(fd_stat);
    m_stat.classes[0].methods.push(f_stat);

    let (inst_stat_add, doubled) = emit_val_with_id(
        &mut m_stat,
        b_stat,
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: p_x,
            rhs: p_x,
        },
        i32_ty,
    );
    let inst_stat_ret = emit_void_with_id(
        &mut m_stat,
        b_stat,
        Op::Return {
            value: Some(doubled),
        },
    );

    let mut stat_prov = BytecodeProvenance::with_inst_capacity(m_stat.insts.len());
    assert!(stat_prov.set(inst_stat_add, BytecodeSpan::new(f_stat, 0, 4)));
    assert!(stat_prov.set(inst_stat_ret, BytecodeSpan::new(f_stat, 4, 5)));

    let stat_opts = EmitOptions {
        capture_anchors: true,
        bytecode_provenance: Some(Arc::new(stat_prov)),
        ..EmitOptions::default()
    };
    let dm_stat = try_decompile_module(&m_stat, &stat_opts).expect("static anchors");
    assert_valid_sorted_anchors(&dm_stat.text, &dm_stat.anchors);
    assert!(anchors_for_func(&dm_stat.anchors, f_stat).any(|a| {
        a.precision == AnchorPrecision::FunctionHeader
            && dm_stat.text[a.text_span.start as usize..a.text_span.end as usize]
                .contains("doubleVal")
    }));
    assert!(
        anchors_for_bytecode_pc(&dm_stat.anchors, f_stat, 2).any(|a| {
            a.target
                == AnchorTarget::Instruction {
                    func: f_stat,
                    inst: inst_stat_add,
                }
        })
    );

    let split_stat = try_decompile_module_split(&m_stat, &stat_opts).expect("static split anchors");
    assert_eq!(split_stat.files.len(), 1);
    assert_valid_sorted_anchors(&split_stat.files[0].text, &split_stat.files[0].anchors);
}

#[test]
fn line_col_index_total_utf8_utf16_surrogate_interior_crlf_and_eof() {
    let text = "aé中😀b\r\n𝄞!\n";
    let idx = LineColIndex::new(text);
    assert_eq!(idx.line_count(), 3);

    assert_eq!(
        idx.byte_offset_to_line_col(text, 0),
        LineCol {
            line: 0,
            utf16_col: 0
        }
    );
    assert_eq!(
        idx.byte_offset_to_line_col(text, 1),
        LineCol {
            line: 0,
            utf16_col: 1
        }
    );
    assert_eq!(
        idx.byte_offset_to_line_col(text, 3),
        LineCol {
            line: 0,
            utf16_col: 2
        }
    );
    assert_eq!(
        idx.byte_offset_to_line_col(text, 6),
        LineCol {
            line: 0,
            utf16_col: 3
        }
    );
    assert_eq!(
        idx.byte_offset_to_line_col(text, 10),
        LineCol {
            line: 0,
            utf16_col: 5
        }
    );

    // Non-char interior UTF-8 byte offsets clamp down to preceding scalar start:
    for interior in [7u32, 8, 9] {
        assert_eq!(
            idx.byte_offset_to_line_col(text, interior),
            LineCol {
                line: 0,
                utf16_col: 3
            },
            "interior UTF-8 byte {interior} of 😀 must clamp to scalar start col 3"
        );
    }

    // Surrogate-pair interior `utf16_col` clamps to scalar start byte:
    assert_eq!(
        idx.line_col_to_byte_offset(
            text,
            LineCol {
                line: 0,
                utf16_col: 4
            }
        ),
        6
    );
    assert_eq!(
        idx.line_col_to_byte_offset(
            text,
            LineCol {
                line: 0,
                utf16_col: 5
            }
        ),
        10
    );
    assert_eq!(
        idx.line_col_to_byte_offset(
            text,
            LineCol {
                line: 1,
                utf16_col: 1
            }
        ),
        13
    );
    assert_eq!(
        idx.line_col_to_byte_offset(
            text,
            LineCol {
                line: 1,
                utf16_col: 2
            }
        ),
        17
    );

    // CRLF `\r` is NOT counted past line content end:
    assert_eq!(
        idx.byte_offset_to_line_col(text, 11),
        LineCol {
            line: 0,
            utf16_col: 6
        }
    );
    assert_eq!(
        idx.byte_offset_to_line_col(text, 12),
        LineCol {
            line: 0,
            utf16_col: 6
        }
    );
    assert_eq!(
        idx.line_col_to_byte_offset(
            text,
            LineCol {
                line: 0,
                utf16_col: 99
            }
        ),
        11
    );

    // Trailing empty line & out-of-bounds EOF clamping:
    assert_eq!(
        idx.byte_offset_to_line_col(text, 19),
        LineCol {
            line: 2,
            utf16_col: 0
        }
    );
    assert_eq!(
        idx.byte_offset_to_line_col(text, u32::MAX),
        LineCol {
            line: 2,
            utf16_col: 0
        }
    );
    assert_eq!(
        idx.line_col_to_byte_offset(
            text,
            LineCol {
                line: 999,
                utf16_col: 999
            }
        ),
        text.len() as u32
    );

    // `TextSpan` & `AnchorOverflowError` display/error contract:
    let span = TextSpan::new(6, 10);
    assert_eq!(span.len(), 4);
    assert!(!span.is_empty());
    assert!(span.contains_offset(6));
    assert!(!span.contains_offset(10));
    let err = AnchorOverflowError::TextTooLarge {
        byte_len: usize::MAX,
    };
    let rendered_err = err.to_string();
    assert!(rendered_err.contains("u32::MAX"));
    let _: &dyn std::error::Error = &err;
}

// ── 3. Snapshot-Reusable `PreparedDecompile` Tests (`M1`) ────────────────────

#[test]
fn prepared_decompile_send_sync_concurrent_and_split_function_parity() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PreparedDecompile>();
    assert_send_sync::<LineColIndex>();
    assert_send_sync::<PlannedSplitFile>();

    let mut m = Module::new();
    let rec_a = add_record_class(&mut m, "Lapp/alpha;");
    let rec_b = add_record_class(&mut m, "Lapp/beta;");
    let rec_json = add_record_class(&mut m, "Lapp/config.json;");
    let json_sym = m.sym.intern("jsonFileContent");
    let json_payload = m.sym.intern("{\"version\":1}");
    m.classes[rec_json.index()].fields.push(FieldData {
        name: json_sym,
        ty: Ty::Any,
        modifiers: Modifiers::STATIC,
        initial_value: Some(m.consts.push(Const::String(json_payload))),
        annotations: Vec::new(),
    });

    // `rec_a`: top-level helper `alphaHelper(v)` + `func_main_0`
    let (f_alpha_helper, b_ah, p_ah) = add_dyn_fn(
        &mut m,
        rec_a,
        "alphaHelper",
        FunctionKind::Function,
        FuncRole::Normal,
        true,
        1,
    );
    let three = load_num(&mut m, b_ah, 3.0);
    let prod = emit_val(
        &mut m,
        b_ah,
        Op::BinaryOp {
            op: BinOp::Mul,
            lhs: p_ah[3],
            rhs: three,
        },
    );
    let _ = emit_void_with_id(&mut m, b_ah, Op::Return { value: Some(prod) });

    let (f_alpha_main, b_am, _) = add_dyn_fn(
        &mut m,
        rec_a,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        true,
        0,
    );
    let ah_closure = emit_val(&mut m, b_am, define_func_op(f_alpha_helper, 1));
    let g_ah = m.sym.intern("alphaExport");
    let _ = emit_void_with_id(
        &mut m,
        b_am,
        Op::StoreGlobal {
            name: g_ah,
            value: ah_closure,
        },
    );
    let undef_a = load_undef(&mut m, b_am);
    let _ = emit_void_with_id(
        &mut m,
        b_am,
        Op::Return {
            value: Some(undef_a),
        },
    );

    // `rec_b`: `func_main_0` calling `betaLog(7)`
    let (_f_beta_main, b_bm, _) = add_dyn_fn(
        &mut m,
        rec_b,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        true,
        0,
    );
    let (_, beta_log) = try_global(&mut m, b_bm, "betaLog");
    let seven = load_num(&mut m, b_bm, 7.0);
    let _ = emit_val(
        &mut m,
        b_bm,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: beta_log,
            this: None,
            args: vec![seven],
        },
    );
    let undef_b = load_undef(&mut m, b_bm);
    let _ = emit_void_with_id(
        &mut m,
        b_bm,
        Op::Return {
            value: Some(undef_b),
        },
    );

    let opts = EmitOptions {
        capture_anchors: true,
        ..EmitOptions::default()
    };

    let prepared = PreparedDecompile::new(&m, &opts);
    let full_single = try_decompile_module(&m, &opts).expect("full single");
    let full_split = try_decompile_module_split(&m, &opts).expect("full split");

    // Whole-module and full-split parity via `PreparedDecompile`:
    let prep_single = prepared.try_decompile_module(&m, &opts).unwrap();
    assert_eq!(prep_single.text, full_single.text);
    assert_eq!(prep_single.stats, full_single.stats);
    assert_eq!(prep_single.anchors, full_single.anchors);

    let prep_split = prepared.try_decompile_split(&m, &opts).unwrap();
    assert_eq!(prep_split.files, full_split.files);
    assert_eq!(prep_split.stats, full_split.stats);

    // `split_plan()` metadata parity:
    let plan = prepared.split_plan();
    assert_eq!(plan.len(), full_split.files.len());
    assert_eq!(
        plan.iter().map(|p| p.class_id).collect::<Vec<_>>(),
        vec![rec_a, rec_b, rec_json]
    );
    assert!(plan.iter().any(|p| p.kind == SplitFileKind::Json));
    for (idx, (planned, full_file)) in plan.iter().zip(&full_split.files).enumerate() {
        assert_eq!(planned.rel_path, full_file.rel_path);
        assert_eq!(planned.kind, full_file.kind);

        // On-demand `decompile_split_entry` parity (including `stats` and `anchors`):
        let single_entry = prepared
            .decompile_split_entry(&m, idx, &opts)
            .expect("no overflow")
            .expect("valid index");
        assert_eq!(single_entry, *full_file);
    }
    assert_eq!(
        prepared
            .decompile_split_entry(&m, plan.len(), &opts)
            .unwrap(),
        None
    );

    // On-demand `decompile_function` renders `f_alpha_helper` with valid anchors:
    let fn_dm = prepared
        .decompile_function(&m, f_alpha_helper, &opts)
        .expect("on-demand function decompile");
    assert!(
        fn_dm.text.contains("function alphaHelper(") && fn_dm.text.contains("* 3"),
        "unexpected single-function output:\n{}",
        fn_dm.text
    );
    assert!(!fn_dm.anchors.is_empty());
    assert_valid_sorted_anchors(&fn_dm.text, &fn_dm.anchors);

    let main_dm = prepared
        .decompile_function(&m, f_alpha_main, &opts)
        .expect("on-demand ModuleInit decompile");
    assert!(
        main_dm.text.contains("alphaExport"),
        "unexpected ModuleInit single-function output:\n{}",
        main_dm.text
    );
    assert_valid_sorted_anchors(&main_dm.text, &main_dm.anchors);

    // Concurrent multi-threaded queries sharing `&PreparedDecompile` + `&Module`:
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let prep_ref = &prepared;
            let mod_ref = &m;
            let opts_ref = &opts;
            handles.push(s.spawn(move || {
                let entry_idx = tid % prep_ref.split_plan().len();
                let f = prep_ref
                    .decompile_split_entry(mod_ref, entry_idx, opts_ref)
                    .unwrap()
                    .unwrap();
                let fn_out = prep_ref
                    .decompile_function(mod_ref, f_alpha_helper, opts_ref)
                    .unwrap();
                (entry_idx, f, fn_out)
            }));
        }
        for h in handles {
            let (entry_idx, f, fn_out) = h.join().expect("worker panicked");
            assert_eq!(f, full_split.files[entry_idx]);
            assert_eq!(fn_out.text, fn_dm.text);
            assert_eq!(fn_out.stats, fn_dm.stats);
            assert_eq!(fn_out.anchors, fn_dm.anchors);
        }
    });
}

#[test]
fn prepared_decompile_static_arkts_split_and_function_parity() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    for (idx, (desc, short, fn_name, addend)) in [
        ("Lpkg/one/ETSGLOBAL;", "ETSGLOBAL", "addTen", 10i32),
        ("Lpkg/two/ETSGLOBAL;", "ETSGLOBAL", "addTwenty", 20i32),
    ]
    .into_iter()
    .enumerate()
    {
        let cid = ClassId::new(idx as u32);
        let d_sym = m.sym.intern(desc);
        let n_sym = m.sym.intern(short);
        let mut cls = ClassData::new(d_sym, n_sym);
        cls.role = ClassRole::Global;
        cls.source_lang = SourceLang::ArkTS;
        m.classes.push(cls);

        let fid = FuncId::new(idx as u32);
        let f_sym = m.sym.intern(fn_name);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            cid,
            f_sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        let i32_ty = Ty::Static(StaticTy::I32);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![i32_ty.clone()],
        });
        fd.debug = Some(DebugData {
            param_names: vec![m.sym.intern("n")],
            ..DebugData::default()
        });
        let p_n = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: i32_ty.clone(),
        });
        fd.params = vec![p_n];
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);

        let c_add = m.consts.push(Const::Int32(addend as u32));
        let v_add = emit_val_with_id(&mut m, bid, Op::LoadConst(c_add), i32_ty.clone()).1;
        let sum = emit_val_with_id(
            &mut m,
            bid,
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: p_n,
                rhs: v_add,
            },
            i32_ty,
        )
        .1;
        let _ = emit_void_with_id(&mut m, bid, Op::Return { value: Some(sum) });
    }

    let opts = EmitOptions {
        capture_anchors: true,
        ..EmitOptions::default()
    };
    let prepared = PreparedDecompile::new(&m, &opts);
    let full_split = try_decompile_module_split(&m, &opts).expect("static split");

    assert_eq!(prepared.split_plan().len(), 2);
    assert_eq!(full_split.files.len(), 2);
    for (idx, expected_file) in full_split.files.iter().enumerate() {
        let entry = prepared
            .decompile_split_entry(&m, idx, &opts)
            .unwrap()
            .unwrap();
        assert_eq!(&entry, expected_file);
    }
    assert_eq!(prepared.decompile_split_entry(&m, 2, &opts).unwrap(), None);

    let fn0 = prepared
        .decompile_function(&m, FuncId::new(0), &opts)
        .expect("static single function");
    assert!(fn0.text.contains("addTen") && !fn0.text.contains("addTwenty"));
    assert_valid_sorted_anchors(&fn0.text, &fn0.anchors);
}

#[derive(Debug)]
struct UnwrapInitSugarExt;

impl DecompileExtension for UnwrapInitSugarExt {
    fn default_split_ext(&self) -> Option<&'static str> {
        Some("ets")
    }

    fn try_emit_module_init(&self, em: &mut Emitter<'_>, func: FuncId, out: &mut String) -> bool {
        let (_rf, body) = em.func_nodes(func, true);
        for node in &body {
            em.emit_node(node, 0, out);
        }
        true
    }
}

#[test]
fn prepared_decompile_static_arkts_forensic_toggle_rebuilds_split_plan() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let g_cid = ClassId::new(m.classes.len() as u32);
    let g_desc = m.sym.intern("Lpkg/one/ETSGLOBAL;");
    let g_name = m.sym.intern("ETSGLOBAL");
    let mut g_cls = ClassData::new(g_desc, g_name);
    g_cls.role = ClassRole::Global;
    g_cls.source_lang = SourceLang::ArkTS;
    m.classes.push(g_cls);

    let fid = FuncId::new(m.functions.len() as u32);
    let f_sym = m.sym.intern("ping");
    let mut fd = FunctionData::with_dialect_and_modifiers(
        g_cid,
        f_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC | Modifiers::STATIC,
    );
    fd.frame_abi = FrameAbi::for_static_arkts(true);
    let i32_ty = Ty::Static(StaticTy::I32);
    fd.sig = Some(Signature {
        return_ty: Some(i32_ty.clone()),
        param_tys: vec![i32_ty.clone()],
    });
    let p0 = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Param(0),
        ty: i32_ty.clone(),
    });
    fd.params = vec![p0];
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd.blocks.push(bid);
    m.functions.push(fd);
    m.classes[g_cid.index()].methods.push(fid);
    let _ = emit_void_with_id(&mut m, bid, Op::Return { value: Some(p0) });

    for (desc, short, field_name) in [
        ("Lpkg/one/__partial_Box;", "__partial_Box", "value"),
        ("Lpkg/extra/__partial_Only;", "__partial_Only", "tag"),
    ] {
        let d_sym = m.sym.intern(desc);
        let n_sym = m.sym.intern(short);
        let mut cls = ClassData::new(d_sym, n_sym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        let fld_sym = m.sym.intern(field_name);
        cls.fields.push(FieldData {
            name: fld_sym,
            ty: i32_ty.clone(),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        m.classes.push(cls);
    }

    let ext: Arc<dyn DecompileExtension> = Arc::new(UnwrapInitSugarExt);
    let opts_base = EmitOptions {
        extension: Some(ext),
        ..EmitOptions::default()
    };
    let opts_forensic = opts_base.clone().with_forensic(true);
    assert!(!opts_base.is_forensic() && opts_forensic.is_forensic());

    let prepared = PreparedDecompile::new(&m, &opts_base);
    let expected_non_forensic = decompile_module_split(&m, &opts_base);
    assert_eq!(prepared.split_plan().len(), 1);
    assert_eq!(expected_non_forensic.files.len(), 1);
    assert!(
        !expected_non_forensic.files[0]
            .text
            .contains("__partial_Box")
    );

    let expected_forensic = decompile_module_split(&m, &opts_forensic);
    assert_eq!(expected_forensic.files.len(), 2);
    assert!(
        expected_forensic.files[0]
            .text
            .contains("class __partial_Box")
    );
    assert_eq!(expected_forensic.files[1].rel_path, "pkg/extra.ets");
    assert!(
        expected_forensic.files[1]
            .text
            .contains("class __partial_Only")
    );

    let got_forensic = prepared.try_decompile_split(&m, &opts_forensic).unwrap();
    assert_eq!(got_forensic.files, expected_forensic.files);
    assert_eq!(got_forensic.stats, expected_forensic.stats);
    for (idx, expected) in expected_forensic.files.iter().enumerate() {
        let entry = prepared
            .decompile_split_entry(&m, idx, &opts_forensic)
            .unwrap()
            .unwrap();
        assert_eq!(&entry, expected);
    }
}

#[test]
fn prepared_decompile_rebuilds_split_plan_when_call_entry_toggles_with_sugar_extension() {
    use erek_ir::op::LexEnvKind;

    let mut m = Module::new();
    let rec = add_record_class(&mut m, "Lapp/page;");

    // Child helper reading an outer lexical slot `sharedSeed` created inside
    // `func_main_0`: when `call_entry: false` + sugar extension unwraps
    // `func_main_0`, `unwrapped_inits` contains `f_main`; when `call_entry: true`,
    // `func_main_0` stays wrapped (`const func_main_0 = function() { ... };\nfunc_main_0.call(this);`),
    // changing `unwrapped_inits` and `orphan_scope_table`.
    let (f_child, b_child, p_child) = add_dyn_fn(
        &mut m,
        rec,
        "useSeed",
        FunctionKind::Function,
        FuncRole::Normal,
        true,
        1,
    );
    let lex_read = emit_val(
        &mut m,
        b_child,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: LexEnvKind::Plain,
        },
    );
    let sum = emit_val(
        &mut m,
        b_child,
        Op::BinaryOp {
            op: BinOp::Add,
            lhs: p_child[3],
            rhs: lex_read,
        },
    );
    let _ = emit_void_with_id(&mut m, b_child, Op::Return { value: Some(sum) });

    let (_f_main, b_main, _) = add_dyn_fn(
        &mut m,
        rec,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        true,
        0,
    );
    let seed_sym = m.sym.intern("sharedSeed");
    let seed_cid = m.consts.intern(Const::String(seed_sym));
    let scope_arr = m.consts.push_array(vec![seed_cid]);
    let _ = emit_val(
        &mut m,
        b_main,
        Op::NewLexEnvWithName {
            parent: EnvBase::Current,
            num_vars: 1,
            scope_names: scope_arr,
        },
    );
    let nine = load_num(&mut m, b_main, 9.0);
    let _ = emit_void_with_id(
        &mut m,
        b_main,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: nine,
            kind: LexEnvKind::Plain,
        },
    );
    let child_fn = emit_val(&mut m, b_main, define_func_op(f_child, 1));
    let g_exp = m.sym.intern("exportedUseSeed");
    let _ = emit_void_with_id(
        &mut m,
        b_main,
        Op::StoreGlobal {
            name: g_exp,
            value: child_fn,
        },
    );
    let undef = load_undef(&mut m, b_main);
    let _ = emit_void_with_id(&mut m, b_main, Op::Return { value: Some(undef) });

    let ext: Arc<dyn DecompileExtension> = Arc::new(UnwrapInitSugarExt);
    let opts_unwrapped = EmitOptions {
        call_entry: false,
        extension: Some(Arc::clone(&ext)),
        ..EmitOptions::default()
    };
    let opts_call_entry = EmitOptions {
        call_entry: true,
        extension: Some(ext),
        ..EmitOptions::default()
    };

    let prepared = PreparedDecompile::new(&m, &opts_unwrapped);

    let baseline_unwrapped = decompile_module_split(&m, &opts_unwrapped);
    let baseline_call_entry = decompile_module_split(&m, &opts_call_entry);
    assert_ne!(
        baseline_unwrapped.files[0].text, baseline_call_entry.files[0].text,
        "toggling call_entry under sugar extension must alter emitted split output"
    );

    // Rendering split entries with `call_entry: true` on a `PreparedDecompile`
    // built with `call_entry: false` must match `decompile_module_split` byte-for-byte.
    for (idx, expected) in baseline_call_entry.files.iter().enumerate() {
        let got = prepared
            .decompile_split_entry(&m, idx, &opts_call_entry)
            .expect("no anchor overflow")
            .expect("entry exists");
        assert_eq!(&got, expected);
    }
    let full_from_prep = prepared
        .try_decompile_split(&m, &opts_call_entry)
        .expect("no anchor overflow");
    assert_eq!(full_from_prep.files, baseline_call_entry.files);
    assert_eq!(full_from_prep.stats, baseline_call_entry.stats);
}

#[test]
fn prepared_decompile_mismatched_smaller_module_delegates_cleanly_without_panic() {
    // Build `PreparedDecompile` on a larger 3-record, multi-function module.
    let mut m_large = Module::new();
    for idx in 0..3usize {
        let rec = add_record_class(&mut m_large, &format!("Lapp/large_{idx};"));
        let (_f, b, p) = add_dyn_fn(
            &mut m_large,
            rec,
            &format!("fn_large_{idx}"),
            FunctionKind::Function,
            FuncRole::Normal,
            true,
            1,
        );
        let addend = load_num(&mut m_large, b, (idx + 10) as f64);
        let sum = emit_val(
            &mut m_large,
            b,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: p[3],
                rhs: addend,
            },
        );
        let _ = emit_void_with_id(&mut m_large, b, Op::Return { value: Some(sum) });
    }
    let opts = EmitOptions {
        capture_anchors: true,
        ..EmitOptions::default()
    };
    let prepared_large = PreparedDecompile::new(&m_large, &opts);
    assert_eq!(prepared_large.split_plan().len(), 3);

    // Build a smaller distinct 1-record, 1-function `Module`.
    let mut m_small = Module::new();
    let rec_small = add_record_class(&mut m_small, "Lsmall/only;");
    let (f_small, b_small, p_small) = add_dyn_fn(
        &mut m_small,
        rec_small,
        "smallFn",
        FunctionKind::Function,
        FuncRole::Normal,
        true,
        1,
    );
    let _ = emit_void_with_id(
        &mut m_small,
        b_small,
        Op::Return {
            value: Some(p_small[3]),
        },
    );

    let expected_single = try_decompile_module(&m_small, &opts).expect("small single");
    let expected_split = try_decompile_module_split(&m_small, &opts).expect("small split");
    assert_eq!(expected_split.files.len(), 1);

    // Passing `m_small` into `prepared_large` must never panic on stale indices
    // and must match fresh decompilation of `m_small`.
    let got_fn = prepared_large
        .decompile_function(&m_small, f_small, &opts)
        .expect("small function");
    assert!(got_fn.text.contains("function smallFn("));
    assert_valid_sorted_anchors(&got_fn.text, &got_fn.anchors);
    let oob_fn = prepared_large
        .decompile_function(&m_small, FuncId::new(2), &opts)
        .expect("out-of-bounds FuncId on smaller module");
    assert!(oob_fn.text.is_empty());

    let got_entry0 = prepared_large
        .decompile_split_entry(&m_small, 0, &opts)
        .expect("small split entry 0")
        .expect("entry 0 exists");
    assert_eq!(got_entry0, expected_split.files[0]);
    assert_eq!(
        prepared_large
            .decompile_split_entry(&m_small, 2, &opts)
            .expect("entry 2 out of range on small module"),
        None
    );

    let got_mod = prepared_large
        .try_decompile_module(&m_small, &opts)
        .expect("small module via prepared_large");
    assert_eq!(got_mod.text, expected_single.text);
    assert_eq!(got_mod.stats, expected_single.stats);
    assert_eq!(got_mod.anchors, expected_single.anchors);

    let got_split = prepared_large
        .try_decompile_split(&m_small, &opts)
        .expect("small split via prepared_large");
    assert_eq!(got_split.files, expected_split.files);
    assert_eq!(got_split.stats, expected_split.stats);
}

#[test]
fn symbol_overlay_class_scoped_record_paths_and_imports_leave_uncovered_record_untouched() {
    let mut m = Module::new();
    // Record 0 (`ClassId(0)`): covered by `SymbolOverlay` (`covered_classes[0] = true`).
    // Record 1 (`ClassId(1)`): uncovered (`covered_classes[1] = false`), sharing the
    // obfuscated directory segment `"s1"` and relative import stems `"./h1"`, `"./s1/sub"`,
    // and `require("./s1/cjs")`.
    let rec_cov = add_record_class(&mut m, "Lpkg_a/s1/r0;");
    let rec_uncov = add_record_class(&mut m, "Lpkg_b/s1/r1;");

    let req_h1 = m.sym.intern("./h1");
    let req_sub = m.sym.intern("./s1/sub");
    let sym_run = m.sym.intern("runHelper");
    let sym_sub = m.sym.intern("runSub");

    for (cid, rec_name_str) in [(rec_cov, "pkg_a/s1/r0"), (rec_uncov, "pkg_b/s1/r1")] {
        let esm = EsModule {
            imports: vec![
                ImportDecl::Regular {
                    local_name: sym_run,
                    import_name: sym_run,
                    module_request: req_h1,
                },
                ImportDecl::Regular {
                    local_name: sym_sub,
                    import_name: sym_sub,
                    module_request: req_sub,
                },
            ],
            exports: Vec::new(),
            module_requests: vec![
                ModuleRequest {
                    specifier: req_h1,
                    lazy: false,
                },
                ModuleRequest {
                    specifier: req_sub,
                    lazy: false,
                },
            ],
        };
        let mr_id = ModuleRecordId::new(m.module_records.len() as u32);
        let rec_name = m.sym.intern(rec_name_str);
        let (f_main, b_main, _) = add_dyn_fn(
            &mut m,
            cid,
            "func_main_0",
            FunctionKind::Function,
            FuncRole::ModuleInit,
            true,
            0,
        );
        m.module_records.push(ModuleRecord {
            name: rec_name,
            owner_class: Some(cid),
            entry_func: Some(f_main),
            kind: ModuleRecordKind::Esm(esm),
        });
        m.classes[cid.index()].module_record = Some(mr_id);

        let imp0 = emit_val(
            &mut m,
            b_main,
            Op::LoadModuleVar {
                index: 0,
                kind: ModuleVarKind::External,
            },
        );
        let cjs_spec_sym = m.sym.intern("./s1/cjs");
        let cjs_spec_cid = m.consts.push(Const::String(cjs_spec_sym));
        let cjs_spec_val = emit_val(&mut m, b_main, Op::LoadConst(cjs_spec_cid));
        let req_val = emit_val(
            &mut m,
            b_main,
            Op::RequireModule {
                specifier: cjs_spec_val,
            },
        );
        let combined = emit_val(
            &mut m,
            b_main,
            Op::BinaryOp {
                op: BinOp::Add,
                lhs: imp0,
                rhs: req_val,
            },
        );
        let _ = emit_void_with_id(
            &mut m,
            b_main,
            Op::Return {
                value: Some(combined),
            },
        );
    }

    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true, false],
        exact_record_paths: BTreeMap::from([(
            "pkg_b/s1/r1".to_owned(),
            "pkg_b/exact/shouldNotApply.js".to_owned(),
        )]),
        record_segment_fallbacks: BTreeMap::from([
            ("s1".to_owned(), "services".to_owned()),
            ("r0".to_owned(), "client".to_owned()),
            ("r1".to_owned(), "worker".to_owned()),
            ("h1".to_owned(), "helper".to_owned()),
            ("cjs".to_owned(), "cjsHelper".to_owned()),
        ]),
        ..SymbolOverlayParts::default()
    }));

    let opts = EmitOptions {
        symbol_overlay: Some(overlay),
        ..EmitOptions::default()
    };
    let split = decompile_module_split(&m, &opts);
    assert_eq!(split.files.len(), 2);

    // Covered Record 0 (`ClassId(0)`): path and relative imports restore!
    assert_eq!(split.files[0].rel_path, "pkg_a/services/client.js");
    assert!(
        split.files[0]
            .text
            .contains("import { runHelper } from \"./helper\";"),
        "covered record 0 relative `./h1` import must restore to `./helper`:\n{}",
        split.files[0].text
    );
    assert!(
        split.files[0]
            .text
            .contains("import { runSub } from \"./services/sub\";"),
        "covered record 0 relative `./s1/sub` import must restore to `./services/sub`:\n{}",
        split.files[0].text
    );
    assert!(
        split.files[0]
            .text
            .contains("require(\"./services/cjsHelper\")"),
        "covered record 0 relative require must restore to `./services/cjsHelper`:\n{}",
        split.files[0].text
    );

    // Uncovered Record 1 (`ClassId(1)`): path and relative imports stay 100% untouched!
    assert_eq!(split.files[1].rel_path, "pkg_b/s1/r1.js");
    assert!(
        split.files[1]
            .text
            .contains("import { runHelper } from \"./h1\";"),
        "uncovered record 1 `./h1` import must stay untouched:\n{}",
        split.files[1].text
    );
    assert!(
        split.files[1]
            .text
            .contains("import { runSub } from \"./s1/sub\";"),
        "uncovered record 1 `./s1/sub` import must stay untouched:\n{}",
        split.files[1].text
    );
    assert!(
        split.files[1].text.contains("require(\"./s1/cjs\")"),
        "uncovered record 1 relative require must stay untouched:\n{}",
        split.files[1].text
    );

    // Also verify `PreparedDecompile` invalidates its cached split plan when
    // `overlay.covered_classes()` changes `[true, false]` -> `[false, true]`:
    let prep = PreparedDecompile::new(&m, &opts);
    assert_eq!(prep.split_plan()[0].rel_path, "pkg_a/services/client.js");
    assert_eq!(prep.split_plan()[1].rel_path, "pkg_b/s1/r1.js");

    let flipped_overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![false, true],
        record_segment_fallbacks: BTreeMap::from([
            ("s1".to_owned(), "services".to_owned()),
            ("r0".to_owned(), "client".to_owned()),
            ("r1".to_owned(), "worker".to_owned()),
        ]),
        ..SymbolOverlayParts::default()
    }));
    let flipped_opts = EmitOptions {
        symbol_overlay: Some(flipped_overlay),
        ..EmitOptions::default()
    };
    let expected_flipped = decompile_module_split(&m, &flipped_opts);
    assert_eq!(expected_flipped.files[0].rel_path, "pkg_a/s1/r0.js");
    assert_eq!(
        expected_flipped.files[1].rel_path,
        "pkg_b/services/worker.js"
    );
    let got_flipped = prep.try_decompile_split(&m, &flipped_opts).unwrap();
    assert_eq!(got_flipped.files, expected_flipped.files);

    // Also verify `Dialect::StaticArkTS` split planning respects `covered_classes`:
    let mut m_stat = Module::with_dialect(Dialect::StaticArkTS);
    for (idx, desc) in ["Lpkg_a/s1/ETSGLOBAL;", "Lpkg_b/s1/ETSGLOBAL;"]
        .into_iter()
        .enumerate()
    {
        let cid = ClassId::new(idx as u32);
        let d_sym = m_stat.sym.intern(desc);
        let n_sym = m_stat.sym.intern("ETSGLOBAL");
        let mut cls = ClassData::new(d_sym, n_sym);
        cls.role = ClassRole::Global;
        cls.source_lang = SourceLang::ArkTS;
        m_stat.classes.push(cls);

        let fid = FuncId::new(idx as u32);
        let f_sym = m_stat.sym.intern("ping");
        let mut fd = FunctionData::with_dialect_and_modifiers(
            cid,
            f_sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        let i32_ty = Ty::Static(StaticTy::I32);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![i32_ty.clone()],
        });
        let p0 = ValueId::new(m_stat.values.len() as u32);
        m_stat.values.push(Value {
            def: ValueDef::Param(0),
            ty: i32_ty,
        });
        fd.params = vec![p0];
        let bid = BlockId::new(m_stat.blocks.len() as u32);
        m_stat.blocks.push(Block::default());
        fd.blocks.push(bid);
        m_stat.functions.push(fd);
        m_stat.classes[cid.index()].methods.push(fid);
        let _ = emit_void_with_id(&mut m_stat, bid, Op::Return { value: Some(p0) });
    }
    let stat_split = decompile_module_split(&m_stat, &opts);
    assert_eq!(stat_split.files.len(), 2);
    assert_eq!(stat_split.files[0].rel_path, "pkg_a/services.ets");
    assert_eq!(stat_split.files[1].rel_path, "pkg_b/s1.ets");
}

#[test]
fn prepared_decompile_replan_split_dynamic_overlay_stability_and_heap_bytes() {
    let mut m = Module::new();
    let rec_entry = add_record_class(&mut m, "Lapp/x1/y1;");
    let rec_svc = add_record_class(&mut m, "Lapp/x1/y2;");
    let rec_cfg = add_record_class(&mut m, "Lapp/x1/cfg;");

    // Populate JSON asset field on `rec_cfg`.
    let jf_sym = m.sym.intern("jsonFileContent");
    let json_val_sym = m.sym.intern("{\"version\":1}");
    let json_cid = m.consts.push(Const::String(json_val_sym));
    m.classes[rec_cfg.index()].fields.push(FieldData {
        name: jf_sym,
        ty: Ty::Any,
        modifiers: Modifiers::PUBLIC | Modifiers::STATIC,
        initial_value: Some(json_cid),
        annotations: Vec::new(),
    });

    // Attach ESM metadata on `rec_entry` importing `./y2` (`rec_svc`).
    let req_sym = m.sym.intern("./y2");
    let imp_name = m.sym.intern("callSvc");
    let mr_entry = ModuleRecordId::new(m.module_records.len() as u32);
    let entry_rec_name = m.sym.intern("app/x1/y1");
    m.module_records.push(ModuleRecord {
        name: entry_rec_name,
        owner_class: Some(rec_entry),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            imports: vec![ImportDecl::Regular {
                local_name: imp_name,
                import_name: imp_name,
                module_request: req_sym,
            }],
            exports: Vec::new(),
            module_requests: vec![ModuleRequest {
                specifier: req_sym,
                lazy: false,
            }],
        }),
    });
    m.classes[rec_entry.index()].module_record = Some(mr_entry);

    let mr_svc = ModuleRecordId::new(m.module_records.len() as u32);
    let svc_rec_name = m.sym.intern("app/x1/y2");
    m.module_records.push(ModuleRecord {
        name: svc_rec_name,
        owner_class: Some(rec_svc),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            imports: Vec::new(),
            exports: vec![ExportDecl::Local {
                local_name: imp_name,
                export_name: imp_name,
            }],
            module_requests: Vec::new(),
        }),
    });
    m.classes[rec_svc.index()].module_record = Some(mr_svc);

    let (f_helper, b_helper, p_helper) = add_dyn_fn(
        &mut m,
        rec_entry,
        "a0",
        FunctionKind::Function,
        FuncRole::Normal,
        true,
        1,
    );
    let two = load_num(&mut m, b_helper, 2.0);
    let doubled = emit_val(
        &mut m,
        b_helper,
        Op::BinaryOp {
            op: BinOp::Mul,
            lhs: p_helper[3],
            rhs: two,
        },
    );
    let _ = emit_void_with_id(
        &mut m,
        b_helper,
        Op::Return {
            value: Some(doubled),
        },
    );

    let (f_entry, b_entry, _) = add_dyn_fn(
        &mut m,
        rec_entry,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        true,
        0,
    );
    m.module_records[mr_entry.index()].entry_func = Some(f_entry);
    let imported = emit_val(
        &mut m,
        b_entry,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
    );
    let sv_res = emit_val(
        &mut m,
        b_entry,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: imported,
            this: None,
            args: Vec::new(),
        },
    );
    let helper_fn = emit_val(&mut m, b_entry, define_func_op(f_helper, 1));
    let out_res = emit_val(
        &mut m,
        b_entry,
        Op::Call {
            kind: CallKind::Dynamic,
            callee: helper_fn,
            this: None,
            args: vec![sv_res],
        },
    );
    let _ = emit_void_with_id(
        &mut m,
        b_entry,
        Op::Return {
            value: Some(out_res),
        },
    );

    let (f_svc, b_svc, _) = add_dyn_fn(
        &mut m,
        rec_svc,
        "func_main_0",
        FunctionKind::Function,
        FuncRole::ModuleInit,
        true,
        0,
    );
    m.module_records[mr_svc.index()].entry_func = Some(f_svc);
    let n21 = load_num(&mut m, b_svc, 21.0);
    let _ = emit_void_with_id(
        &mut m,
        b_svc,
        Op::StoreModuleVar {
            index: 0,
            value: n21,
        },
    );
    let undef = load_undef(&mut m, b_svc);
    let _ = emit_void_with_id(&mut m, b_svc, Op::Return { value: Some(undef) });

    let snapshot_before = m.clone();

    let base_opts = EmitOptions {
        capture_anchors: true,
        ..EmitOptions::default()
    };
    let base = PreparedDecompile::new(&m, &base_opts);
    assert!(base.split_plan_approx_heap_bytes() > 0);
    assert!(base.split_plan_approx_heap_bytes() < base.approx_heap_bytes());
    let shared_index_bytes = base.approx_heap_bytes() - base.split_plan_approx_heap_bytes();

    let base_plan_keys: Vec<(ClassId, SplitFileKind)> = base
        .split_plan()
        .iter()
        .map(|p| (p.class_id, p.kind))
        .collect();
    assert_eq!(
        base_plan_keys,
        vec![
            (rec_entry, SplitFileKind::Module),
            (rec_svc, SplitFileKind::Module),
            (rec_cfg, SplitFileKind::Json),
        ]
    );
    assert_eq!(
        base.split_plan()
            .iter()
            .map(|p| p.rel_path.as_str())
            .collect::<Vec<_>>(),
        vec!["app/x1/y1.js", "app/x1/y2.js", "app/x1/cfg.json"]
    );

    // Overlay A: restores entry via exact path and svc/cfg via segment fallbacks.
    let make_overlay_a = || {
        let mut functions = vec![FunctionSymbolOverride::default(); m.functions.len()];
        functions[f_helper.index()] =
            FunctionSymbolOverride::new(None, Some("doubleResult".to_owned()));
        Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
            covered_classes: vec![true, true, false],
            functions,
            exact_record_paths: BTreeMap::from([(
                "app/x1/y1".to_owned(),
                "app/pages/Dashboard.js".to_owned(),
            )]),
            record_segment_fallbacks: BTreeMap::from([
                ("x1".to_owned(), "services".to_owned()),
                ("y2".to_owned(), "apiClient".to_owned()),
            ]),
            ..SymbolOverlayParts::default()
        }))
    };

    let overlay_a = make_overlay_a();
    let opts_a = EmitOptions {
        capture_anchors: true,
        symbol_overlay: Some(Arc::clone(&overlay_a)),
        ..EmitOptions::default()
    };
    let replanned_a = base.replan_split(&m, &opts_a);
    assert!(replanned_a.split_plan_approx_heap_bytes() > 0);
    assert!(replanned_a.split_plan_approx_heap_bytes() < replanned_a.approx_heap_bytes());
    assert_eq!(
        replanned_a.approx_heap_bytes() - replanned_a.split_plan_approx_heap_bytes(),
        shared_index_bytes
    );

    // `split_plan().len()`, ordering, `class_id`, and `kind` are strictly invariant:
    assert_eq!(replanned_a.split_plan().len(), base.split_plan().len());
    assert_eq!(
        replanned_a
            .split_plan()
            .iter()
            .map(|p| (p.class_id, p.kind))
            .collect::<Vec<_>>(),
        base_plan_keys
    );
    assert_eq!(
        replanned_a
            .split_plan()
            .iter()
            .map(|p| p.rel_path.as_str())
            .collect::<Vec<_>>(),
        vec![
            "app/pages/Dashboard.js",
            "app/services/apiClient.js",
            "app/x1/cfg.json",
        ]
    );

    let expected_a = try_decompile_module_split(&m, &opts_a).expect("full split A");
    let opts_a_distinct_arc = EmitOptions {
        capture_anchors: true,
        symbol_overlay: Some(make_overlay_a()),
        ..EmitOptions::default()
    };
    for (idx, expected_file) in expected_a.files.iter().enumerate() {
        let hit_same_arc = replanned_a
            .decompile_split_entry(&m, idx, &opts_a)
            .expect("no overflow")
            .expect("valid entry");
        assert_eq!(&hit_same_arc, expected_file);
        assert_valid_sorted_anchors(&hit_same_arc.text, &hit_same_arc.anchors);

        let hit_distinct_arc = replanned_a
            .decompile_split_entry(&m, idx, &opts_a_distinct_arc)
            .expect("no overflow")
            .expect("valid entry");
        assert_eq!(&hit_distinct_arc, expected_file);
    }
    assert!(
        expected_a.files[0]
            .text
            .contains("from \"../services/apiClient\"")
            && expected_a.files[0].text.contains("doubleResult")
    );

    // Overlay B: swap to a second display overlay directly from `replanned_a`.
    let mut functions_b = vec![FunctionSymbolOverride::default(); m.functions.len()];
    functions_b[f_helper.index()] =
        FunctionSymbolOverride::new(None, Some("scaleMetric".to_owned()));
    let overlay_b = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true, true, true],
        functions: functions_b,
        record_segment_fallbacks: BTreeMap::from([
            ("x1".to_owned(), "net".to_owned()),
            ("y1".to_owned(), "homeView".to_owned()),
            ("y2".to_owned(), "transport".to_owned()),
            ("cfg".to_owned(), "settings".to_owned()),
        ]),
        ..SymbolOverlayParts::default()
    }));
    let opts_b = EmitOptions {
        capture_anchors: true,
        symbol_overlay: Some(overlay_b),
        ..EmitOptions::default()
    };
    let replanned_b = replanned_a.replan_split(&m, &opts_b);
    assert!(replanned_b.split_plan_approx_heap_bytes() < replanned_b.approx_heap_bytes());
    assert_eq!(
        replanned_b.approx_heap_bytes() - replanned_b.split_plan_approx_heap_bytes(),
        shared_index_bytes
    );
    assert_eq!(
        replanned_b
            .split_plan()
            .iter()
            .map(|p| (p.class_id, p.kind))
            .collect::<Vec<_>>(),
        base_plan_keys
    );
    assert_eq!(
        replanned_b
            .split_plan()
            .iter()
            .map(|p| p.rel_path.as_str())
            .collect::<Vec<_>>(),
        vec![
            "app/net/homeView.js",
            "app/net/transport.js",
            "app/net/settings.json",
        ]
    );

    let expected_b = try_decompile_module_split(&m, &opts_b).expect("full split B");
    let full_b = replanned_b
        .try_decompile_split(&m, &opts_b)
        .expect("cached full split B");
    assert_eq!(full_b.files, expected_b.files);
    assert_eq!(full_b.stats, expected_b.stats);
    for (idx, expected_file) in expected_b.files.iter().enumerate() {
        let entry = replanned_b
            .decompile_split_entry(&m, idx, &opts_b)
            .expect("no overflow")
            .expect("valid entry");
        assert_eq!(&entry, expected_file);
    }

    assert_eq!(modules_structurally_eq(&snapshot_before, &m), Ok(()));
}

#[test]
fn prepared_decompile_replan_split_static_arkts_overlay_stability_and_mismatch_fallback() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    // Package 1 (`pkg/s1`): class `Helper` with field `f0: int`.
    let cid_helper = ClassId::new(m.classes.len() as u32);
    let h_desc = m.sym.intern("Lpkg/s1/Helper;");
    let h_name = m.sym.intern("Helper");
    let mut h_cls = ClassData::new(h_desc, h_name);
    h_cls.role = ClassRole::Normal;
    h_cls.source_lang = SourceLang::ArkTS;
    h_cls.modifiers = Modifiers::PUBLIC;
    let f0_sym = m.sym.intern("f0");
    h_cls.fields.push(FieldData {
        name: f0_sym,
        ty: Ty::Static(StaticTy::I32),
        modifiers: Modifiers::PUBLIC,
        initial_value: None,
        annotations: Vec::new(),
    });
    m.classes.push(h_cls);

    // Package 0 (`pkg/s0`): global carrier `ETSGLOBAL` with function `m0(h: Helper): int`
    // reading `h.f0` (creates a cross-unit import to package 1 + `direct_fields` entry).
    let cid_glob = ClassId::new(m.classes.len() as u32);
    let g_desc = m.sym.intern("Lpkg/s0/ETSGLOBAL;");
    let g_name = m.sym.intern("ETSGLOBAL");
    let mut g_cls = ClassData::new(g_desc, g_name);
    g_cls.role = ClassRole::Global;
    g_cls.source_lang = SourceLang::ArkTS;
    m.classes.push(g_cls);

    let fid = FuncId::new(m.functions.len() as u32);
    let m0_sym = m.sym.intern("m0");
    let mut fd = FunctionData::with_dialect_and_modifiers(
        cid_glob,
        m0_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        Modifiers::PUBLIC | Modifiers::STATIC,
    );
    fd.frame_abi = FrameAbi::for_static_arkts(true);
    let helper_ty = Ty::Static(StaticTy::Reference(cid_helper));
    let i32_ty = Ty::Static(StaticTy::I32);
    fd.sig = Some(Signature {
        return_ty: Some(i32_ty.clone()),
        param_tys: vec![helper_ty.clone()],
    });
    fd.debug = Some(DebugData {
        param_names: vec![m.sym.intern("h")],
        ..DebugData::default()
    });
    let p_h = ValueId::new(m.values.len() as u32);
    m.values.push(Value {
        def: ValueDef::Param(0),
        ty: helper_ty,
    });
    fd.params = vec![p_h];
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    fd.blocks.push(bid);
    m.functions.push(fd);
    m.classes[cid_glob.index()].methods.push(fid);

    let loaded = emit_val_with_id(
        &mut m,
        bid,
        Op::LoadField {
            obj: p_h,
            class: cid_helper,
            field: FieldId::new(0),
        },
        i32_ty,
    )
    .1;
    let _ = emit_void_with_id(
        &mut m,
        bid,
        Op::Return {
            value: Some(loaded),
        },
    );

    let base_opts = EmitOptions {
        capture_anchors: true,
        ..EmitOptions::default()
    };
    let base = PreparedDecompile::new(&m, &base_opts);
    assert!(base.split_plan_approx_heap_bytes() > 0);
    assert!(base.split_plan_approx_heap_bytes() < base.approx_heap_bytes());
    let shared_bytes = base.approx_heap_bytes() - base.split_plan_approx_heap_bytes();
    let base_keys: Vec<(ClassId, SplitFileKind)> = base
        .split_plan()
        .iter()
        .map(|p| (p.class_id, p.kind))
        .collect();
    assert_eq!(base.split_plan().len(), 2);
    assert_eq!(
        base.split_plan()
            .iter()
            .map(|p| p.rel_path.as_str())
            .collect::<Vec<_>>(),
        vec!["pkg/s1.ets", "pkg/s0.ets"]
    );

    let mut fn_overrides = vec![FunctionSymbolOverride::default(); m.functions.len()];
    fn_overrides[fid.index()] = FunctionSymbolOverride::new(None, Some("readCount".to_owned()));
    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true, true],
        functions: fn_overrides,
        properties: BTreeMap::from([("f0".to_owned(), "count".to_owned())]),
        exact_record_paths: BTreeMap::from([(
            "pkg/s0".to_owned(),
            "pkg/domain/account.ets".to_owned(),
        )]),
        record_segment_fallbacks: BTreeMap::from([("s1".to_owned(), "infra".to_owned())]),
    }));
    let opts_ov = EmitOptions {
        capture_anchors: true,
        symbol_overlay: Some(overlay),
        ..EmitOptions::default()
    };
    let replanned = base.replan_split(&m, &opts_ov);
    assert!(replanned.split_plan_approx_heap_bytes() < replanned.approx_heap_bytes());
    assert_eq!(
        replanned.approx_heap_bytes() - replanned.split_plan_approx_heap_bytes(),
        shared_bytes
    );
    assert_eq!(replanned.split_plan().len(), base.split_plan().len());
    assert_eq!(
        replanned
            .split_plan()
            .iter()
            .map(|p| (p.class_id, p.kind))
            .collect::<Vec<_>>(),
        base_keys
    );
    assert_eq!(
        replanned
            .split_plan()
            .iter()
            .map(|p| p.rel_path.as_str())
            .collect::<Vec<_>>(),
        vec!["pkg/infra.ets", "pkg/domain/account.ets"]
    );

    let expected_ov = try_decompile_module_split(&m, &opts_ov).expect("static overlay split");
    for (idx, expected_file) in expected_ov.files.iter().enumerate() {
        let entry = replanned
            .decompile_split_entry(&m, idx, &opts_ov)
            .expect("no overflow")
            .expect("valid static entry");
        assert_eq!(&entry, expected_file);
        assert_valid_sorted_anchors(&entry.text, &entry.anchors);
    }
    assert!(
        expected_ov.files[1].text.contains("from \"../infra\"")
            && expected_ov.files[1].text.contains("readCount(")
            && expected_ov.files[1].text.contains(".count"),
        "expected rewritten cross-unit static import and symbolicated names in:\n{}",
        expected_ov.files[1].text
    );

    // Mismatched `Module` passed to `replan_split` falls back cleanly to `PreparedDecompile::new`.
    let mut m_dyn_other = Module::new();
    let only_rec = add_record_class(&mut m_dyn_other, "Lother/single;");
    let (_f_only, b_only, p_only) = add_dyn_fn(
        &mut m_dyn_other,
        only_rec,
        "idFn",
        FunctionKind::Function,
        FuncRole::Normal,
        true,
        1,
    );
    let _ = emit_void_with_id(
        &mut m_dyn_other,
        b_only,
        Op::Return {
            value: Some(p_only[3]),
        },
    );
    let fallback_prep = replanned.replan_split(&m_dyn_other, &base_opts);
    assert_eq!(fallback_prep.split_plan().len(), 1);
    assert_eq!(fallback_prep.split_plan()[0].rel_path, "other/single.js");
    let expected_other =
        try_decompile_module_split(&m_dyn_other, &base_opts).expect("other module split");
    let got_other = fallback_prep
        .decompile_split_entry(&m_dyn_other, 0, &base_opts)
        .expect("no overflow")
        .expect("entry 0");
    assert_eq!(got_other, expected_other.files[0]);
}

// ── 4. Wave 4 Audit Remediations (`W4-B1`, `W4-B2`) ──────────────────────────

#[test]
fn symbol_overlay_colliding_static_functions_and_methods_route_calls_to_disambiguated_declarations()
{
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let make_class = |m: &mut Module, desc: &str, short: &str, role: ClassRole| -> ClassId {
        let cid = ClassId::new(m.classes.len() as u32);
        let d_sym = m.sym.intern(desc);
        let n_sym = m.sym.intern(short);
        let mut cls = ClassData::new(d_sym, n_sym);
        cls.role = role;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        m.classes.push(cls);
        cid
    };

    let str_cid = {
        let cid = ClassId::new(m.classes.len() as u32);
        let d_sym = m.sym.intern("Lstd/core/String;");
        let n_sym = m.sym.intern("String");
        let mut cls = ClassData::new(d_sym, n_sym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC | Modifiers::EXTERNAL;
        m.classes.push(cls);
        cid
    };

    let net_glob = make_class(
        &mut m,
        "Lpkg/net/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
    );
    let client_cls = make_class(&mut m, "Lpkg/net/Client;", "Client", ClassRole::Normal);
    let app_glob = make_class(
        &mut m,
        "Lpkg/app/ETSGLOBAL;",
        "ETSGLOBAL",
        ClassRole::Global,
    );

    let i32_ty = Ty::Static(StaticTy::I32);
    let str_ty = Ty::Static(StaticTy::Reference(str_cid));
    let client_ty = Ty::Static(StaticTy::Reference(client_cls));

    let add_static_fn = |m: &mut Module,
                         cid: ClassId,
                         name: &str,
                         is_static: bool,
                         param_tys: Vec<Ty>,
                         param_names: &[&str],
                         ret_ty: Ty|
     -> (FuncId, BlockId, Vec<ValueId>) {
        let sym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut mods = Modifiers::PUBLIC;
        if is_static {
            mods |= Modifiers::STATIC;
        }
        let mut fd = FunctionData::with_dialect_and_modifiers(
            cid,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            mods,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(is_static);
        fd.sig = Some(Signature {
            return_ty: Some(ret_ty),
            param_tys: param_tys.clone(),
        });
        fd.debug = Some(DebugData {
            param_names: param_names.iter().map(|s| m.sym.intern(s)).collect(),
            ..DebugData::default()
        });
        let mut p_vids = Vec::with_capacity(param_tys.len());
        for (i, ty) in param_tys.into_iter().enumerate() {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(i as u16),
                ty,
            });
            p_vids.push(vid);
        }
        fd.params = p_vids.clone();
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid, p_vids)
    };

    let const_i32 = |m: &mut Module, b: BlockId, v: i32| -> ValueId {
        let c = m.consts.push(Const::Int32(v as u32));
        emit_val_with_id(m, b, Op::LoadConst(c), Ty::Static(StaticTy::I32)).1
    };

    // Two distinct top-level functions `raw_a` and `raw_b` that will BOTH be
    // overridden to `"fetch"` in `SymbolOverlay`.
    let (f_fetch_a, b_fa, p_fa) = add_static_fn(
        &mut m,
        net_glob,
        "raw_a",
        true,
        vec![i32_ty.clone()],
        &["x"],
        i32_ty.clone(),
    );
    let c1 = const_i32(&mut m, b_fa, 1);
    let r_fa = emit_val_with_id(
        &mut m,
        b_fa,
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: p_fa[0],
            rhs: c1,
        },
        i32_ty.clone(),
    )
    .1;
    let _ = emit_void_with_id(&mut m, b_fa, Op::Return { value: Some(r_fa) });

    let (f_fetch_b, b_fb, p_fb) = add_static_fn(
        &mut m,
        net_glob,
        "raw_b",
        true,
        vec![i32_ty.clone()],
        &["x"],
        i32_ty.clone(),
    );
    let c2 = const_i32(&mut m, b_fb, 2);
    let r_fb = emit_val_with_id(
        &mut m,
        b_fb,
        Op::StaticBinary {
            op: StaticBinOp::Add,
            ty: StaticScalarTy::I32,
            lhs: p_fb[0],
            rhs: c2,
        },
        i32_ty.clone(),
    )
    .1;
    let _ = emit_void_with_id(&mut m, b_fb, Op::Return { value: Some(r_fb) });

    // Legitimate ArkTS 1.2 overload pair sharing raw IR name `"parse"` with
    // distinct parameter signatures (`(int): int` and `(string): int`):
    // must NOT be split into `parse$1`!
    let (f_parse_int, b_pi, p_pi) = add_static_fn(
        &mut m,
        net_glob,
        "parse",
        true,
        vec![i32_ty.clone()],
        &["n"],
        i32_ty.clone(),
    );
    let _ = emit_void_with_id(
        &mut m,
        b_pi,
        Op::Return {
            value: Some(p_pi[0]),
        },
    );

    let (f_parse_str, b_ps, _p_ps) = add_static_fn(
        &mut m,
        net_glob,
        "parse",
        true,
        vec![str_ty.clone()],
        &["s"],
        i32_ty.clone(),
    );
    let c0 = const_i32(&mut m, b_ps, 0);
    let _ = emit_void_with_id(&mut m, b_ps, Op::Return { value: Some(c0) });

    // Class `Client` with two instance methods `m0, m1` both overridden to `"send"`
    // and two static methods `s0, s1` both overridden to `"ping"`.
    let (m_send_a, b_ma, p_ma) = add_static_fn(
        &mut m,
        client_cls,
        "m0",
        false,
        vec![client_ty.clone(), i32_ty.clone()],
        &["this", "v"],
        i32_ty.clone(),
    );
    let _ = emit_void_with_id(
        &mut m,
        b_ma,
        Op::Return {
            value: Some(p_ma[1]),
        },
    );

    let (m_send_b, b_mb, p_mb) = add_static_fn(
        &mut m,
        client_cls,
        "m1",
        false,
        vec![client_ty.clone(), i32_ty.clone()],
        &["this", "v"],
        i32_ty.clone(),
    );
    let _ = emit_void_with_id(
        &mut m,
        b_mb,
        Op::Return {
            value: Some(p_mb[1]),
        },
    );

    let (m_ping_a, b_sa, p_sa) = add_static_fn(
        &mut m,
        client_cls,
        "s0",
        true,
        vec![i32_ty.clone()],
        &["v"],
        i32_ty.clone(),
    );
    let _ = emit_void_with_id(
        &mut m,
        b_sa,
        Op::Return {
            value: Some(p_sa[0]),
        },
    );

    let (m_ping_b, b_sb, p_sb) = add_static_fn(
        &mut m,
        client_cls,
        "s1",
        true,
        vec![i32_ty.clone()],
        &["v"],
        i32_ty.clone(),
    );
    let _ = emit_void_with_id(
        &mut m,
        b_sb,
        Op::Return {
            value: Some(p_sb[0]),
        },
    );

    // Caller in `Lpkg/app/ETSGLOBAL;` invoking all 8 functions/methods.
    let (_f_caller, b_call, p_call) = add_static_fn(
        &mut m,
        app_glob,
        "runAll",
        true,
        vec![client_ty, str_ty],
        &["client", "label"],
        i32_ty.clone(),
    );
    let a10 = const_i32(&mut m, b_call, 10);
    let a20 = const_i32(&mut m, b_call, 20);
    let a30 = const_i32(&mut m, b_call, 30);
    let a1 = const_i32(&mut m, b_call, 1);
    let a2 = const_i32(&mut m, b_call, 2);
    let a3 = const_i32(&mut m, b_call, 3);
    let a4 = const_i32(&mut m, b_call, 4);

    let v1 = emit_val_with_id(
        &mut m,
        b_call,
        Op::CallStatic {
            callee: f_fetch_a,
            args: Box::new([a10]),
        },
        i32_ty.clone(),
    )
    .1;
    let v2 = emit_val_with_id(
        &mut m,
        b_call,
        Op::CallStatic {
            callee: f_fetch_b,
            args: Box::new([a20]),
        },
        i32_ty.clone(),
    )
    .1;
    let v3 = emit_val_with_id(
        &mut m,
        b_call,
        Op::CallStatic {
            callee: f_parse_int,
            args: Box::new([a30]),
        },
        i32_ty.clone(),
    )
    .1;
    let v4 = emit_val_with_id(
        &mut m,
        b_call,
        Op::CallStatic {
            callee: f_parse_str,
            args: Box::new([p_call[1]]),
        },
        i32_ty.clone(),
    )
    .1;
    let v5 = emit_val_with_id(
        &mut m,
        b_call,
        Op::CallVirt {
            callee: m_send_a,
            receiver: p_call[0],
            args: Box::new([a1]),
        },
        i32_ty.clone(),
    )
    .1;
    let v6 = emit_val_with_id(
        &mut m,
        b_call,
        Op::CallVirt {
            callee: m_send_b,
            receiver: p_call[0],
            args: Box::new([a2]),
        },
        i32_ty.clone(),
    )
    .1;
    let v7 = emit_val_with_id(
        &mut m,
        b_call,
        Op::CallStatic {
            callee: m_ping_a,
            args: Box::new([a3]),
        },
        i32_ty.clone(),
    )
    .1;
    let v8 = emit_val_with_id(
        &mut m,
        b_call,
        Op::CallStatic {
            callee: m_ping_b,
            args: Box::new([a4]),
        },
        i32_ty.clone(),
    )
    .1;

    let mut acc = v1;
    for term in [v2, v3, v4, v5, v6, v7, v8] {
        acc = emit_val_with_id(
            &mut m,
            b_call,
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: acc,
                rhs: term,
            },
            i32_ty.clone(),
        )
        .1;
    }
    let _ = emit_void_with_id(&mut m, b_call, Op::Return { value: Some(acc) });

    let mut fn_overrides = vec![FunctionSymbolOverride::default(); m.functions.len()];
    fn_overrides[f_fetch_a.index()] = FunctionSymbolOverride::new(None, Some("fetch".to_owned()));
    fn_overrides[f_fetch_b.index()] = FunctionSymbolOverride::new(None, Some("fetch".to_owned()));
    fn_overrides[m_send_a.index()] = FunctionSymbolOverride::new(None, Some("send".to_owned()));
    fn_overrides[m_send_b.index()] = FunctionSymbolOverride::new(None, Some("send".to_owned()));
    fn_overrides[m_ping_a.index()] = FunctionSymbolOverride::new(None, Some("ping".to_owned()));
    fn_overrides[m_ping_b.index()] = FunctionSymbolOverride::new(None, Some("ping".to_owned()));

    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![false, true, true, true],
        functions: fn_overrides,
        ..SymbolOverlayParts::default()
    }));
    let opts = EmitOptions {
        symbol_overlay: Some(overlay),
        ..EmitOptions::default()
    };

    // 1. Single-file emission: declarations and call sites agree 100%, and
    //    legitimate `parse` overloads stay unified.
    let single = decompile_module(&m, &opts);
    assert!(
        single.text.contains("export function fetch(x: int): int")
            && single.text.contains("export function fetch$1(x: int): int"),
        "expected disambiguated `fetch` and `fetch$1` declarations in:\n{}",
        single.text
    );
    assert!(
        single.text.contains("export function parse(n: int): int")
            && single
                .text
                .contains("export function parse(s: string): int")
            && !single.text.contains("function parse$1")
            && !single.text.contains("parse$1("),
        "legitimate ArkTS 1.2 overloads must stay unified in:\n{}",
        single.text
    );
    assert!(
        single.text.contains("fetch(10)")
            && single.text.contains("fetch$1(20)")
            && !single.text.contains("fetch(20)")
            && !single.text.contains("const fetch =")
            && !single.text.contains("const fetch$1 ="),
        "call to second function must target `fetch$1(20)` without TDZ temp shadowing in:\n{}",
        single.text
    );
    assert!(
        single.text.contains("send(v: int): int")
            && single.text.contains("send$1(v: int): int")
            && single.text.contains("static ping(v: int): int")
            && single.text.contains("static ping$1(v: int): int")
            && single.text.contains("client.send(1)")
            && single.text.contains("client.send$1(2)")
            && single.text.contains("Client.ping(3)")
            && single.text.contains("Client.ping$1(4)"),
        "class instance/static method collisions must disambiguate declarations and calls in:\n{}",
        single.text
    );

    // 2. `PreparedDecompile::decompile_function` on `f_fetch_b` emits `fetch$1`.
    let prep = PreparedDecompile::new(&m, &opts);
    let fn_b_only = prep
        .decompile_function(&m, f_fetch_b, &opts)
        .expect("single fn b");
    assert!(
        fn_b_only
            .text
            .contains("export function fetch$1(x: int): int"),
        "PreparedDecompile::decompile_function must preserve disambiguated `fetch$1` in:\n{}",
        fn_b_only.text
    );

    // 3. `--split-modules`: `pkg/app.ets` imports `{ Client, fetch, fetch$1, parse }`
    //    and calls `fetch$1(20)`.
    let split = decompile_module_split(&m, &opts);
    assert_eq!(split.files.len(), 2);
    let net_file = split
        .files
        .iter()
        .find(|f| f.rel_path == "pkg/net.ets")
        .expect("pkg/net.ets");
    let app_file = split
        .files
        .iter()
        .find(|f| f.rel_path == "pkg/app.ets")
        .expect("pkg/app.ets");
    assert!(
        net_file.text.contains("export function fetch(x: int): int")
            && net_file
                .text
                .contains("export function fetch$1(x: int): int"),
        "unexpected pkg/net.ets:\n{}",
        net_file.text
    );
    assert!(
        app_file
            .text
            .contains("import { Client, fetch, fetch$1, parse } from \"./net\";")
            && app_file.text.contains("fetch(10)")
            && app_file.text.contains("fetch$1(20)")
            && !app_file.text.contains("fetch(20)"),
        "cross-unit split imports and calls must route to `fetch$1` in:\n{}",
        app_file.text
    );
}

#[test]
fn symbol_overlay_reserved_structural_tokens_never_displace_cctor_ctor_or_turn_methods_into_accessors()
 {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let vault_cls = {
        let cid = ClassId::new(m.classes.len() as u32);
        let d_sym = m.sym.intern("Lpkg/Vault;");
        let n_sym = m.sym.intern("Vault");
        let mut cls = ClassData::new(d_sym, n_sym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        let f_sym = m.sym.intern("state");
        cls.fields.push(FieldData {
            name: f_sym,
            ty: Ty::Static(StaticTy::I32),
            modifiers: Modifiers::PUBLIC | Modifiers::STATIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        m.classes.push(cls);
        cid
    };
    let glob_cls = {
        let cid = ClassId::new(m.classes.len() as u32);
        let d_sym = m.sym.intern("Lpkg/ETSGLOBAL;");
        let n_sym = m.sym.intern("ETSGLOBAL");
        let mut cls = ClassData::new(d_sym, n_sym);
        cls.role = ClassRole::Global;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        m.classes.push(cls);
        cid
    };

    let i32_ty = Ty::Static(StaticTy::I32);
    let void_ty = Ty::Static(StaticTy::Void);
    let vault_ty = Ty::Static(StaticTy::Reference(vault_cls));

    let const_i32 = |m: &mut Module, b: BlockId, v: i32| -> ValueId {
        let c = m.consts.push(Const::Int32(v as u32));
        emit_val_with_id(m, b, Op::LoadConst(c), Ty::Static(StaticTy::I32)).1
    };

    // Helper called inside `<cctor>` so `<cctor>` retains an executable statement
    // for `static { ... }` rather than hoisting a pure constant literal.
    let f_seed_helper = {
        let sym = m.sym.intern("computeInitialState");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_cls,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: Vec::new(),
        });
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[glob_cls.index()].methods.push(fid);
        let k77 = const_i32(&mut m, bid, 77);
        let _ = emit_void_with_id(&mut m, bid, Op::Return { value: Some(k77) });
        fid
    };

    // 1. Real `<cctor>` (`FuncRole::ClassStaticInit`) calling `computeInitialState()`.
    {
        let sym = m.sym.intern("<cctor>");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            vault_cls,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::STATIC,
        );
        fd.role = FuncRole::ClassStaticInit;
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: Some(void_ty.clone()),
            param_tys: Vec::new(),
        });
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[vault_cls.index()].methods.push(fid);

        let init_v = emit_val_with_id(
            &mut m,
            bid,
            Op::CallStatic {
                callee: f_seed_helper,
                args: Box::new([]),
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_val_with_id(
            &mut m,
            bid,
            Op::CallStatic {
                callee: f_seed_helper,
                args: Box::new([]),
            },
            i32_ty.clone(),
        );
        let _ = emit_void_with_id(
            &mut m,
            bid,
            Op::StoreStaticField {
                class: vault_cls,
                field: FieldId::new(0),
                val: init_v,
            },
        );
        let _ = emit_void_with_id(&mut m, bid, Op::Return { value: None });
    }

    // 2. Real `<ctor>` (`FunctionKind::Constructor`).
    {
        let sym = m.sym.intern("<ctor>");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            vault_cls,
            sym,
            FunctionKind::Constructor,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(false);
        fd.sig = Some(Signature {
            return_ty: Some(void_ty.clone()),
            param_tys: vec![vault_ty.clone(), i32_ty.clone()],
        });
        fd.debug = Some(DebugData {
            param_names: vec![m.sym.intern("this"), m.sym.intern("seed")],
            ..DebugData::default()
        });
        let p_this = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: vault_ty.clone(),
        });
        let p_seed = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(1),
            ty: i32_ty.clone(),
        });
        fd.params = vec![p_this, p_seed];
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[vault_cls.index()].methods.push(fid);
        let _ = emit_void_with_id(
            &mut m,
            bid,
            Op::StoreStaticField {
                class: vault_cls,
                field: FieldId::new(0),
                val: p_seed,
            },
        );
        let _ = emit_void_with_id(&mut m, bid, Op::Return { value: None });
    }

    let add_ordinary_method =
        |m: &mut Module, raw_name: &str, extra_i32_arg: bool, ret_val: i32| -> FuncId {
            let sym = m.sym.intern(raw_name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::with_dialect_and_modifiers(
                vault_cls,
                sym,
                FunctionKind::Function,
                Dialect::StaticArkTS,
                Modifiers::PUBLIC,
            );
            fd.frame_abi = FrameAbi::for_static_arkts(false);
            let mut param_tys = vec![vault_ty.clone()];
            let mut pnames = vec![m.sym.intern("this")];
            let p0 = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(0),
                ty: vault_ty.clone(),
            });
            let mut params = vec![p0];
            if extra_i32_arg {
                param_tys.push(i32_ty.clone());
                pnames.push(m.sym.intern("idx"));
                let p1 = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(1),
                    ty: i32_ty.clone(),
                });
                params.push(p1);
            }
            fd.sig = Some(Signature {
                return_ty: Some(i32_ty.clone()),
                param_tys,
            });
            fd.debug = Some(DebugData {
                param_names: pnames,
                ..DebugData::default()
            });
            fd.params = params;
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[vault_cls.index()].methods.push(fid);
            let k = const_i32(m, bid, ret_val);
            let _ = emit_void_with_id(m, bid, Op::Return { value: Some(k) });
            fid
        };

    // Ordinary methods placed AFTER `<cctor>` / `<ctor>` in `Vault.methods` and
    // maliciously/corruptly overridden to structural tokens in `SymbolOverlay`.
    let m_fake_cctor = add_ordinary_method(&mut m, "ord0", false, 101);
    let m_fake_ctor = add_ordinary_method(&mut m, "ord1", false, 102);
    let m_fake_constructor = add_ordinary_method(&mut m, "ord2", false, 103);
    let m_fake_getter = add_ordinary_method(&mut m, "ord3", false, 104);
    let m_fake_op = add_ordinary_method(&mut m, "ord4", true, 105);

    // Ordinary global 0-arg function overridden to `"%%get-globalSecret"`.
    let g_fake_getter = {
        let sym = m.sym.intern("ord_global");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_cls,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: Vec::new(),
        });
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[glob_cls.index()].methods.push(fid);
        let k9 = const_i32(&mut m, bid, 909);
        let _ = emit_void_with_id(&mut m, bid, Op::Return { value: Some(k9) });
        fid
    };

    // Caller invoking all overridden ordinary methods via both `CallStatic` and `CallVirt`.
    {
        let sym = m.sym.intern("exerciseVault");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_cls,
            sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![vault_ty.clone()],
        });
        fd.debug = Some(DebugData {
            param_names: vec![m.sym.intern("v")],
            ..DebugData::default()
        });
        let pv = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: vault_ty,
        });
        fd.params = vec![pv];
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[glob_cls.index()].methods.push(fid);

        let c0 = const_i32(&mut m, bid, 0);
        let r0 = emit_val_with_id(
            &mut m,
            bid,
            Op::CallVirt {
                callee: m_fake_cctor,
                receiver: pv,
                args: Box::new([]),
            },
            i32_ty.clone(),
        )
        .1;
        let r1 = emit_val_with_id(
            &mut m,
            bid,
            Op::CallStatic {
                callee: m_fake_ctor,
                args: Box::new([pv]),
            },
            i32_ty.clone(),
        )
        .1;
        let r2 = emit_val_with_id(
            &mut m,
            bid,
            Op::CallVirt {
                callee: m_fake_constructor,
                receiver: pv,
                args: Box::new([]),
            },
            i32_ty.clone(),
        )
        .1;
        let r3s = emit_val_with_id(
            &mut m,
            bid,
            Op::CallStatic {
                callee: m_fake_getter,
                args: Box::new([pv]),
            },
            i32_ty.clone(),
        )
        .1;
        let r3v = emit_val_with_id(
            &mut m,
            bid,
            Op::CallVirt {
                callee: m_fake_getter,
                receiver: pv,
                args: Box::new([]),
            },
            i32_ty.clone(),
        )
        .1;
        let r4 = emit_val_with_id(
            &mut m,
            bid,
            Op::CallVirt {
                callee: m_fake_op,
                receiver: pv,
                args: Box::new([c0]),
            },
            i32_ty.clone(),
        )
        .1;
        let r5 = emit_val_with_id(
            &mut m,
            bid,
            Op::CallStatic {
                callee: g_fake_getter,
                args: Box::new([]),
            },
            i32_ty.clone(),
        )
        .1;

        let mut sum = r0;
        for part in [r1, r2, r3s, r3v, r4, r5] {
            sum = emit_val_with_id(
                &mut m,
                bid,
                Op::StaticBinary {
                    op: StaticBinOp::Add,
                    ty: StaticScalarTy::I32,
                    lhs: sum,
                    rhs: part,
                },
                i32_ty.clone(),
            )
            .1;
        }
        let _ = emit_void_with_id(&mut m, bid, Op::Return { value: Some(sum) });
    }

    let mut fn_overrides = vec![FunctionSymbolOverride::default(); m.functions.len()];
    fn_overrides[m_fake_cctor.index()] =
        FunctionSymbolOverride::new(None, Some("<cctor>".to_owned()));
    fn_overrides[m_fake_ctor.index()] =
        FunctionSymbolOverride::new(None, Some("<ctor>".to_owned()));
    fn_overrides[m_fake_constructor.index()] =
        FunctionSymbolOverride::new(None, Some("constructor".to_owned()));
    fn_overrides[m_fake_getter.index()] =
        FunctionSymbolOverride::new(None, Some("%%get-secret".to_owned()));
    fn_overrides[m_fake_op.index()] = FunctionSymbolOverride::new(None, Some("$_get".to_owned()));
    fn_overrides[g_fake_getter.index()] =
        FunctionSymbolOverride::new(None, Some("%%get-globalSecret".to_owned()));

    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true, true],
        functions: fn_overrides,
        ..SymbolOverlayParts::default()
    }));
    let dm = decompile_module(
        &m,
        &EmitOptions {
            symbol_overlay: Some(overlay),
            ..EmitOptions::default()
        },
    );

    // (a) Real `<cctor>` is NOT displaced by `m_fake_cctor` and emits `static { ... }`
    //     referencing `computeInitialState()`, while `m_fake_cctor` emits as `_cctor_()`.
    assert!(
        dm.text.contains("  static {\n")
            && dm.text.contains("computeInitialState();")
            && dm.text.contains("Vault.state =")
            && dm.text.contains("_cctor_(): int")
            && !dm.text.contains("return 101;\n  }\n  constructor"),
        "ordinary method overridden to `<cctor>` must not displace real `<cctor>` or emit as `static {{}}` in:\n{}",
        dm.text
    );

    // (b) Only the real `<ctor>` emits as `constructor(...)`; `"<ctor>"` and `"constructor"`
    //     overrides on ordinary methods emit as `_ctor_()` and `constructor_()`.
    assert_eq!(
        dm.text.matches("constructor(").count(),
        1,
        "expected exactly one `constructor(` header in:\n{}",
        dm.text
    );
    assert!(
        dm.text.contains("constructor(seed: int)")
            && dm.text.contains("_ctor_(): int")
            && dm.text.contains("constructor_(): int")
            && dm.text.contains("v._cctor_()")
            && dm.text.contains("v._ctor_()")
            && dm.text.contains("v.constructor_()"),
        "expected legalized ordinary method declarations and calls in:\n{}",
        dm.text
    );

    // (c) `"%%get-secret"` and `"%%get-globalSecret"` overrides on ordinary methods/functions
    //     are NOT turned into getters or property accesses!
    assert!(
        !dm.text.contains("get secret(")
            && !dm.text.contains("v.secret")
            && dm.text.contains("__get_secret(): int")
            && dm.text.contains("v.__get_secret()")
            && dm
                .text
                .contains("export function __get_globalSecret(): int")
            && dm.text.contains("__get_globalSecret()"),
        "ordinary method/function overridden to `%%get-*` must remain a method/function call in:\n{}",
        dm.text
    );

    // (d) `"$_get"` override on an ordinary method is NOT turned into `v[0]` indexing!
    assert!(
        dm.text.contains("$_get_(idx: int): int")
            && dm.text.contains("v.$_get_(0)")
            && !dm.text.contains("v[0]"),
        "ordinary method overridden to `$_get` must not turn into index access in:\n{}",
        dm.text
    );
}

#[test]
fn static_arkts_param_does_not_shadow_overlay_renamed_callee_or_lambda_callee() {
    use erek_ir::consts::Const;
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::{Block, DebugData, FunctionData, Value, ValueDef};
    use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, ValueId};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FunctionKind, Modifiers, Signature, SourceLang,
    };
    use erek_ir::op::{Op, StaticBinOp, StaticScalarTy};
    use erek_ir::symbol::{FunctionSymbolOverride, SymbolOverlayParts};
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let i32_ty = Ty::Static(StaticTy::I32);

    let glob_cid = {
        let dsym = m.sym.intern("Lpkg/ETSGLOBAL;");
        let nsym = m.sym.intern("ETSGLOBAL");
        let cid = ClassId::new(0);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Global;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        m.classes.push(cls);
        cid
    };

    let fn1_cid = {
        let dsym = m.sym.intern("Lstd/core/Function1;");
        let nsym = m.sym.intern("Function1");
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers =
            Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ABSTRACT | Modifiers::EXTERNAL;
        m.classes.push(cls);
        cid
    };
    let fn1_ty = Ty::Static(StaticTy::Reference(fn1_cid));

    // Synthetic lambda carrier class `Lpkg/ETSGLOBAL$lambda$invoke$0;` capturing one `int` field.
    let lam_cid = {
        let dsym = m.sym.intern("Lpkg/ETSGLOBAL$lambda$invoke$0;");
        let nsym = m.sym.intern("ETSGLOBAL$lambda$invoke$0");
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC | Modifiers::FINAL | Modifiers::SYNTHETIC;
        cls.interfaces = vec![fn1_cid];
        let cap_sym = m.sym.intern("field0");
        cls.fields.push(FieldData {
            name: cap_sym,
            ty: i32_ty.clone(),
            modifiers: Modifiers::PRIVATE,
            initial_value: None,
            annotations: Vec::new(),
        });
        m.classes.push(cls);
        cid
    };
    let lam_ty = Ty::Static(StaticTy::Reference(lam_cid));

    let add_fn = |m: &mut Module,
                  cid: ClassId,
                  name: &str,
                  kind: FunctionKind,
                  is_static: bool,
                  param_tys: Vec<Ty>,
                  param_names: &[&str],
                  ret_ty: Option<Ty>|
     -> (FuncId, BlockId, Vec<ValueId>) {
        let fsym = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut mods = Modifiers::PUBLIC;
        if is_static {
            mods |= Modifiers::STATIC;
        }
        let mut fd =
            FunctionData::with_dialect_and_modifiers(cid, fsym, kind, Dialect::StaticArkTS, mods);
        fd.frame_abi = FrameAbi::for_static_arkts(is_static);
        fd.sig = Some(Signature {
            return_ty: ret_ty,
            param_tys: param_tys.clone(),
        });
        fd.debug = Some(DebugData {
            param_names: param_names.iter().map(|s| m.sym.intern(s)).collect(),
            ..DebugData::default()
        });
        let mut pv = Vec::with_capacity(param_tys.len());
        for (idx, ty) in param_tys.into_iter().enumerate() {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx as u16),
                ty,
            });
            pv.push(vid);
        }
        fd.params = pv.clone();
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid, pv)
    };

    // `raw_target(x: int): int` -> will be renamed `"fetch"` by `SymbolOverlay`.
    let (f_raw_target, b_rt, p_rt) = add_fn(
        &mut m,
        glob_cid,
        "raw_target",
        FunctionKind::Function,
        true,
        vec![i32_ty.clone()],
        &["x"],
        Some(i32_ty.clone()),
    );
    {
        let c1 = m.consts.push(Const::Int32(1));
        let v1 = emit_val_with_id(&mut m, b_rt, Op::LoadConst(c1), i32_ty.clone()).1;
        let sum = emit_val_with_id(
            &mut m,
            b_rt,
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: p_rt[0],
                rhs: v1,
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_void_with_id(&mut m, b_rt, Op::Return { value: Some(sum) });
    }

    // `raw_helper(x: int): int` -> will be renamed `"transform"` by `SymbolOverlay` and
    // called ONLY inside `caller`'s inline folded lambda!
    let (f_raw_helper, b_rh, p_rh) = add_fn(
        &mut m,
        glob_cid,
        "raw_helper",
        FunctionKind::Function,
        true,
        vec![i32_ty.clone()],
        &["x"],
        Some(i32_ty.clone()),
    );
    let _ = emit_void_with_id(
        &mut m,
        b_rh,
        Op::Return {
            value: Some(p_rh[0]),
        },
    );

    // `runCb(cb, v: int): int` helper taking `std.core.Function1` so the lambda carrier folds inline.
    let (f_run_cb, b_rc, p_rc) = add_fn(
        &mut m,
        glob_cid,
        "runCb",
        FunctionKind::Function,
        true,
        vec![fn1_ty, i32_ty.clone()],
        &["cb", "v"],
        Some(i32_ty.clone()),
    );
    let _ = emit_void_with_id(
        &mut m,
        b_rc,
        Op::Return {
            value: Some(p_rc[1]),
        },
    );

    // Lambda `<ctor>(this, cap0: int): void` storing `this.field0 = cap0`.
    let (f_lam_ctor, b_lctor, p_lctor) = add_fn(
        &mut m,
        lam_cid,
        "<ctor>",
        FunctionKind::Constructor,
        false,
        vec![lam_ty.clone(), i32_ty.clone()],
        &["this", "cap0"],
        None,
    );
    let _ = emit_void_with_id(
        &mut m,
        b_lctor,
        Op::StoreField {
            obj: p_lctor[0],
            class: lam_cid,
            field: FieldId::new(0),
            val: p_lctor[1],
        },
    );
    let _ = emit_void_with_id(&mut m, b_lctor, Op::Return { value: None });

    // Lambda `invoke0(this, y: int): int` returning `raw_helper(this.field0 + y)`.
    let (_f_lam_invoke, b_linv, p_linv) = add_fn(
        &mut m,
        lam_cid,
        "invoke0",
        FunctionKind::Function,
        false,
        vec![lam_ty.clone(), i32_ty.clone()],
        &["this", "y"],
        Some(i32_ty.clone()),
    );
    {
        let cap = emit_val_with_id(
            &mut m,
            b_linv,
            Op::LoadField {
                obj: p_linv[0],
                class: lam_cid,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        )
        .1;
        let sum = emit_val_with_id(
            &mut m,
            b_linv,
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: cap,
                rhs: p_linv[1],
            },
            i32_ty.clone(),
        )
        .1;
        let res = emit_val_with_id(
            &mut m,
            b_linv,
            Op::CallStatic {
                callee: f_raw_helper,
                args: Box::new([sum]),
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_void_with_id(&mut m, b_linv, Op::Return { value: Some(res) });
    }

    // `caller(fetch: int, transform: int): int`:
    // Both debug parameter names collide with `SymbolOverlay`-renamed callees
    // (`fetch` called directly; `transform` called inside the inline closure!).
    let (f_caller, b_call, p_call) = add_fn(
        &mut m,
        glob_cid,
        "caller",
        FunctionKind::Function,
        true,
        vec![i32_ty.clone(), i32_ty.clone()],
        &["fetch", "transform"],
        Some(i32_ty.clone()),
    );
    {
        let direct = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_raw_target,
                args: Box::new([p_call[0]]),
            },
            i32_ty.clone(),
        )
        .1;
        let lam_obj = emit_val_with_id(&mut m, b_call, Op::NewObject { class: lam_cid }, lam_ty).1;
        let _ = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_lam_ctor,
                args: Box::new([lam_obj, p_call[1]]),
            },
            Ty::Static(StaticTy::Void),
        );
        let via_lam = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_run_cb,
                args: Box::new([lam_obj, direct]),
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_void_with_id(
            &mut m,
            b_call,
            Op::Return {
                value: Some(via_lam),
            },
        );
    }

    let mut fn_overrides = vec![FunctionSymbolOverride::default(); m.functions.len()];
    fn_overrides[f_raw_target.index()] =
        FunctionSymbolOverride::new(None, Some("fetch".to_owned()));
    fn_overrides[f_raw_helper.index()] =
        FunctionSymbolOverride::new(None, Some("transform".to_owned()));

    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true, false, false],
        functions: fn_overrides,
        ..SymbolOverlayParts::default()
    }));
    let arc_m = Arc::new(m);
    let opts = EmitOptions {
        symbol_overlay: Some(overlay),
        ..EmitOptions::default()
    };

    let dm = decompile_module(&arc_m, &opts);
    // Parameters `fetch` and `transform` MUST be disambiguated to `fetch$1` and `transform$1`
    // while `fetch(fetch$1)` and `transform(transform$1 + y)` invoke the static functions!
    assert!(
        dm.text
            .contains("export function caller(fetch$1: int, transform$1: int): int")
            && dm.text.contains("fetch(fetch$1)")
            && dm.text.contains("transform(transform$1 + y)"),
        "expected parameters disambiguated (`fetch$1`, `transform$1`) without shadowing callees in:\n{}",
        dm.text
    );

    let prep = PreparedDecompile::from_arc(Arc::clone(&arc_m), &opts);
    let single_caller = prep
        .decompile_function(&arc_m, f_caller, &opts)
        .expect("single caller decompile");
    assert!(
        single_caller
            .text
            .contains("export function caller(fetch$1: int, transform$1: int): int")
            && single_caller.text.contains("fetch(fetch$1)")
            && single_caller.text.contains("transform(transform$1 + y)"),
        "PreparedDecompile::decompile_function must preserve parameter-vs-callee disambiguation:\n{}",
        single_caller.text
    );
}

#[test]
fn static_arkts_split_modules_disambiguates_colliding_cross_unit_imports_and_local_decls() {
    use erek_decompile::split::decompile_module_split;
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::{Block, DebugData, FunctionData, Value, ValueDef};
    use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, ValueId};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FunctionKind, Modifiers, Signature, SourceLang,
    };
    use erek_ir::op::{Op, StaticBinOp, StaticScalarTy};
    use erek_ir::symbol::{FunctionSymbolOverride, SymbolOverlayParts};
    use erek_ir::ty::{StaticTy, Ty};
    use std::collections::BTreeMap;

    // Three static ArkTS packages (`pkgA`, `pkgB`, `pkgC`):
    // - `pkgA` exports `class Box`, global `let LIMIT: int`, and `export function fetch(x: int): int`
    // - `pkgB` exports `class Box`, global `let LIMIT: int`, and `export function fetch(x: int): int`
    // - `pkgC` declares its OWN `class Box`, global `let LIMIT: int`, and `export function fetch(x: int): int`,
    //   PLUS `export function runAll(fetch: int): int` calling all three `fetch` functions, reading all
    //   three `LIMIT` globals, and instantiating all three `Box` classes!
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let i32_ty = Ty::Static(StaticTy::I32);

    let make_unit = |m: &mut Module,
                     pkg: &str,
                     raw_fn: &str,
                     raw_field: &str|
     -> (ClassId, ClassId, FuncId, FuncId) {
        let g_desc = format!("L{pkg}/ETSGLOBAL;");
        let g_dsym = m.sym.intern(&g_desc);
        let g_nsym = m.sym.intern("ETSGLOBAL");
        let g_cid = ClassId::new(m.classes.len() as u32);
        let mut g_cls = ClassData::new(g_dsym, g_nsym);
        g_cls.role = ClassRole::Global;
        g_cls.source_lang = SourceLang::ArkTS;
        g_cls.modifiers = Modifiers::PUBLIC;
        let f_sym = m.sym.intern(raw_field);
        g_cls.fields.push(FieldData {
            name: f_sym,
            ty: i32_ty.clone(),
            modifiers: Modifiers::PUBLIC | Modifiers::STATIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        m.classes.push(g_cls);

        let b_desc = format!("L{pkg}/Box;");
        let b_dsym = m.sym.intern(&b_desc);
        let b_nsym = m.sym.intern("Box");
        let b_cid = ClassId::new(m.classes.len() as u32);
        let mut b_cls = ClassData::new(b_dsym, b_nsym);
        b_cls.role = ClassRole::Normal;
        b_cls.source_lang = SourceLang::ArkTS;
        b_cls.modifiers = Modifiers::PUBLIC;
        let v_sym = m.sym.intern("val");
        b_cls.fields.push(FieldData {
            name: v_sym,
            ty: i32_ty.clone(),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        m.classes.push(b_cls);

        let b_ty = Ty::Static(StaticTy::Reference(b_cid));
        // `Box::<ctor>(this, v: int): void`
        let ctor_sym = m.sym.intern("<ctor>");
        let ctor_fid = FuncId::new(m.functions.len() as u32);
        let mut ctor_fd = FunctionData::with_dialect_and_modifiers(
            b_cid,
            ctor_sym,
            FunctionKind::Constructor,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC,
        );
        ctor_fd.frame_abi = FrameAbi::for_static_arkts(false);
        ctor_fd.sig = Some(Signature {
            return_ty: None,
            param_tys: vec![b_ty.clone(), i32_ty.clone()],
        });
        let p_this = m.sym.intern("this");
        let p_v = m.sym.intern("v");
        ctor_fd.debug = Some(DebugData {
            param_names: vec![p_this, p_v],
            ..DebugData::default()
        });
        let mut ctor_p = Vec::new();
        for (idx, ty) in [b_ty, i32_ty.clone()].into_iter().enumerate() {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx as u16),
                ty,
            });
            ctor_p.push(vid);
        }
        ctor_fd.params = ctor_p.clone();
        let ctor_bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        ctor_fd.blocks.push(ctor_bid);
        m.functions.push(ctor_fd);
        m.classes[b_cid.index()].methods.push(ctor_fid);
        let _ = emit_void_with_id(
            m,
            ctor_bid,
            Op::StoreField {
                obj: ctor_p[0],
                class: b_cid,
                field: FieldId::new(0),
                val: ctor_p[1],
            },
        );
        let _ = emit_void_with_id(m, ctor_bid, Op::Return { value: None });

        // Global function `raw_fn(x: int): int`
        let fn_sym = m.sym.intern(raw_fn);
        let fn_fid = FuncId::new(m.functions.len() as u32);
        let mut fn_fd = FunctionData::with_dialect_and_modifiers(
            g_cid,
            fn_sym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fn_fd.frame_abi = FrameAbi::for_static_arkts(true);
        fn_fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![i32_ty.clone()],
        });
        let p_x = m.sym.intern("x");
        fn_fd.debug = Some(DebugData {
            param_names: vec![p_x],
            ..DebugData::default()
        });
        let x_vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: i32_ty.clone(),
        });
        fn_fd.params.push(x_vid);
        let fn_bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fn_fd.blocks.push(fn_bid);
        m.functions.push(fn_fd);
        m.classes[g_cid.index()].methods.push(fn_fid);
        let _ = emit_void_with_id(m, fn_bid, Op::Return { value: Some(x_vid) });

        (g_cid, b_cid, ctor_fid, fn_fid)
    };

    let (glob_a, box_a, ctor_a, fn_a) = make_unit(&mut m, "pkgA", "raw_fetch_a", "raw_lim_a");
    let (glob_b, box_b, ctor_b, fn_b) = make_unit(&mut m, "pkgB", "raw_fetch_b", "raw_lim_b");
    let (glob_c, box_c, ctor_c, fn_c) = make_unit(&mut m, "pkgC", "fetch", "LIMIT");

    // Add `runAll(fetch: int, aBox: pkgA.Box, bBox: pkgB.Box, cBox: pkgC.Box): int` in `pkgC`.
    {
        let ty_ba = Ty::Static(StaticTy::Reference(box_a));
        let ty_bb = Ty::Static(StaticTy::Reference(box_b));
        let ty_bc = Ty::Static(StaticTy::Reference(box_c));
        let fsym = m.sym.intern("runAll");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_c,
            fsym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        let param_tys = vec![i32_ty.clone(), ty_ba.clone(), ty_bb.clone(), ty_bc.clone()];
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: param_tys.clone(),
        });
        fd.debug = Some(DebugData {
            param_names: ["fetch", "aBox", "bBox", "cBox"]
                .iter()
                .map(|s| m.sym.intern(s))
                .collect(),
            ..DebugData::default()
        });
        let mut pv = Vec::new();
        for (idx, ty) in param_tys.into_iter().enumerate() {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx as u16),
                ty,
            });
            pv.push(vid);
        }
        fd.params = pv.clone();
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[glob_c.index()].methods.push(fid);

        let lim_a = emit_val_with_id(
            &mut m,
            bid,
            Op::LoadStaticField {
                class: glob_a,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        )
        .1;
        let lim_b = emit_val_with_id(
            &mut m,
            bid,
            Op::LoadStaticField {
                class: glob_b,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        )
        .1;
        let lim_c = emit_val_with_id(
            &mut m,
            bid,
            Op::LoadStaticField {
                class: glob_c,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        )
        .1;

        let new_a = emit_val_with_id(&mut m, bid, Op::NewObject { class: box_a }, ty_ba).1;
        let _ = emit_val_with_id(
            &mut m,
            bid,
            Op::CallStatic {
                callee: ctor_a,
                args: Box::new([new_a, lim_a]),
            },
            Ty::Static(StaticTy::Void),
        );
        let new_b = emit_val_with_id(&mut m, bid, Op::NewObject { class: box_b }, ty_bb).1;
        let _ = emit_val_with_id(
            &mut m,
            bid,
            Op::CallStatic {
                callee: ctor_b,
                args: Box::new([new_b, lim_b]),
            },
            Ty::Static(StaticTy::Void),
        );
        let new_c = emit_val_with_id(&mut m, bid, Op::NewObject { class: box_c }, ty_bc).1;
        let _ = emit_val_with_id(
            &mut m,
            bid,
            Op::CallStatic {
                callee: ctor_c,
                args: Box::new([new_c, lim_c]),
            },
            Ty::Static(StaticTy::Void),
        );

        let va = emit_val_with_id(
            &mut m,
            bid,
            Op::LoadField {
                obj: new_a,
                class: box_a,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        )
        .1;
        let vb = emit_val_with_id(
            &mut m,
            bid,
            Op::LoadField {
                obj: new_b,
                class: box_b,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        )
        .1;
        let vc = emit_val_with_id(
            &mut m,
            bid,
            Op::LoadField {
                obj: new_c,
                class: box_c,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        )
        .1;

        let ca = emit_val_with_id(
            &mut m,
            bid,
            Op::CallStatic {
                callee: fn_a,
                args: Box::new([va]),
            },
            i32_ty.clone(),
        )
        .1;
        let cb = emit_val_with_id(
            &mut m,
            bid,
            Op::CallStatic {
                callee: fn_b,
                args: Box::new([vb]),
            },
            i32_ty.clone(),
        )
        .1;
        let cc = emit_val_with_id(
            &mut m,
            bid,
            Op::CallStatic {
                callee: fn_c,
                args: Box::new([vc]),
            },
            i32_ty.clone(),
        )
        .1;

        let mut acc = pv[0];
        for term in [ca, cb, cc] {
            acc = emit_val_with_id(
                &mut m,
                bid,
                Op::StaticBinary {
                    op: StaticBinOp::Add,
                    ty: StaticScalarTy::I32,
                    lhs: acc,
                    rhs: term,
                },
                i32_ty.clone(),
            )
            .1;
        }
        let _ = emit_void_with_id(&mut m, bid, Op::Return { value: Some(acc) });
    }

    // `SymbolOverlay` renames `pkgA` and `pkgB`'s exported functions to `"fetch"`
    // and their exported global fields to `"LIMIT"`, colliding with each other AND `pkgC`!
    let mut fn_overrides = vec![FunctionSymbolOverride::default(); m.functions.len()];
    fn_overrides[fn_a.index()] = FunctionSymbolOverride::new(None, Some("fetch".to_owned()));
    fn_overrides[fn_b.index()] = FunctionSymbolOverride::new(None, Some("fetch".to_owned()));

    let properties = BTreeMap::from([
        ("raw_lim_a".to_owned(), "LIMIT".to_owned()),
        ("raw_lim_b".to_owned(), "LIMIT".to_owned()),
    ]);

    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true; m.classes.len()],
        functions: fn_overrides,
        properties,
        ..SymbolOverlayParts::default()
    }));
    let arc_m = Arc::new(m);
    let opts = EmitOptions {
        symbol_overlay: Some(overlay),
        ..EmitOptions::default()
    };

    let split = decompile_module_split(&arc_m, &opts);
    assert_eq!(split.files.len(), 3);
    let file_a = split
        .files
        .iter()
        .find(|f| f.rel_path == "pkgA.ets")
        .expect("pkgA.ets");
    let file_b = split
        .files
        .iter()
        .find(|f| f.rel_path == "pkgB.ets")
        .expect("pkgB.ets");
    let file_c = split
        .files
        .iter()
        .find(|f| f.rel_path == "pkgC.ets")
        .expect("pkgC.ets");

    // Both `pkgA.ets` and `pkgB.ets` export their own clean `fetch`, `LIMIT`, and `Box`:
    assert!(
        file_a.text.contains("export class Box")
            && file_a.text.contains("export let LIMIT: int")
            && file_a.text.contains("export function fetch(x: int): int"),
        "unexpected pkgA.ets:\n{}",
        file_a.text
    );
    assert!(
        file_b.text.contains("export class Box")
            && file_b.text.contains("export let LIMIT: int")
            && file_b.text.contains("export function fetch(x: int): int"),
        "unexpected pkgB.ets:\n{}",
        file_b.text
    );

    // `pkgC.ets` declares its own `Box`, `LIMIT`, and `fetch`, aliases imports from
    // `./pkgA` (`Box as Box$1, LIMIT as LIMIT$1, fetch as fetch$1`) and `./pkgB`
    // (`Box as Box$2, LIMIT as LIMIT$2, fetch as fetch$2`), disambiguates `runAll`'s
    // parameter `fetch` to `fetch$3` (avoiding `fetch`, `fetch$1`, `fetch$2`), and
    // uses the aliased class/field/function identifiers everywhere!
    assert!(
        file_c.text.contains(
            "import { Box as Box$1, LIMIT as LIMIT$1, fetch as fetch$1 } from \"./pkgA\";"
        ) && file_c.text.contains(
            "import { Box as Box$2, LIMIT as LIMIT$2, fetch as fetch$2 } from \"./pkgB\";"
        ) && file_c.text.contains("export class Box")
            && file_c.text.contains("export let LIMIT: int")
            && file_c.text.contains("export function fetch(x: int): int")
            && file_c.text.contains(
                "export function runAll(fetch$3: int, aBox: Box$1, bBox: Box$2, cBox: Box): int"
            )
            && file_c.text.contains("= LIMIT$1;")
            && file_c.text.contains("= LIMIT$2;")
            && file_c.text.contains("= LIMIT;")
            && file_c.text.contains("new Box$1(")
            && file_c.text.contains("new Box$2(")
            && file_c.text.contains("new Box(")
            && file_c.text.contains("fetch$1(")
            && file_c.text.contains("fetch$2(")
            && file_c.text.contains("fetch("),
        "unexpected pkgC.ets:\n{}",
        file_c.text
    );

    // Verify `PreparedDecompile::from_arc` `decompile_split_entry` produces bit-exact output:
    let prep = PreparedDecompile::from_arc(Arc::clone(&arc_m), &opts);
    for (idx, expected) in split.files.iter().enumerate() {
        let got = prep
            .decompile_split_entry(&arc_m, idx, &opts)
            .expect("split entry ok")
            .expect("split entry present");
        assert_eq!(&got, expected);
    }
}

#[test]
fn static_arkts_function_kind_setter_without_raw_prefix_recovers_property_assignment() {
    use erek_ir::consts::Const;
    use erek_ir::frame::FrameAbi;
    use erek_ir::function::{Block, DebugData, FunctionData, Value, ValueDef};
    use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, ValueId};
    use erek_ir::module::{
        ClassData, ClassRole, Dialect, FieldData, FunctionKind, Modifiers, Signature, SourceLang,
    };
    use erek_ir::op::{Op, StaticBinOp, StaticScalarTy};
    use erek_ir::ty::{StaticTy, Ty};

    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let i32_ty = Ty::Static(StaticTy::I32);

    let counter_cid = {
        let dsym = m.sym.intern("Lpkg/Counter;");
        let nsym = m.sym.intern("Counter");
        let cid = ClassId::new(0);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        let fsym = m.sym.intern("_val");
        cls.fields.push(FieldData {
            name: fsym,
            ty: i32_ty.clone(),
            modifiers: Modifiers::PRIVATE,
            initial_value: None,
            annotations: Vec::new(),
        });
        m.classes.push(cls);
        cid
    };
    let counter_ty = Ty::Static(StaticTy::Reference(counter_cid));

    let glob_cid = {
        let dsym = m.sym.intern("Lpkg/ETSGLOBAL;");
        let nsym = m.sym.intern("ETSGLOBAL");
        let cid = ClassId::new(1);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Global;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        m.classes.push(cls);
        cid
    };

    // `FunctionKind::Getter` with ordinary raw name `"count"` (no `"%%get-"` prefix).
    let f_getter = {
        let fsym = m.sym.intern("count");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            counter_cid,
            fsym,
            FunctionKind::Getter,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(false);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![counter_ty.clone()],
        });
        let p_this = m.sym.intern("this");
        fd.debug = Some(DebugData {
            param_names: vec![p_this],
            ..DebugData::default()
        });
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: counter_ty.clone(),
        });
        fd.params.push(vid);
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[counter_cid.index()].methods.push(fid);

        let cur = emit_val_with_id(
            &mut m,
            bid,
            Op::LoadField {
                obj: vid,
                class: counter_cid,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_void_with_id(&mut m, bid, Op::Return { value: Some(cur) });
        fid
    };

    // `FunctionKind::Setter` with ordinary raw name `"count"` (no `"%%set-"` prefix!).
    let f_setter = {
        let fsym = m.sym.intern("count");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            counter_cid,
            fsym,
            FunctionKind::Setter,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(false);
        fd.sig = Some(Signature {
            return_ty: None,
            param_tys: vec![counter_ty.clone(), i32_ty.clone()],
        });
        let p_this = m.sym.intern("this");
        let p_v = m.sym.intern("v");
        fd.debug = Some(DebugData {
            param_names: vec![p_this, p_v],
            ..DebugData::default()
        });
        let mut pv = Vec::new();
        for (idx, ty) in [counter_ty.clone(), i32_ty.clone()].into_iter().enumerate() {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx as u16),
                ty,
            });
            pv.push(vid);
        }
        fd.params = pv.clone();
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[counter_cid.index()].methods.push(fid);

        let _ = emit_void_with_id(
            &mut m,
            bid,
            Op::StoreField {
                obj: pv[0],
                class: counter_cid,
                field: FieldId::new(0),
                val: pv[1],
            },
        );
        let _ = emit_void_with_id(&mut m, bid, Op::Return { value: None });
        fid
    };

    // `update(c: Counter, v: int): int` invoking `f_setter` via BOTH `Op::CallVirt` and `Op::CallStatic`.
    {
        let fsym = m.sym.intern("update");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_cid,
            fsym,
            FunctionKind::Function,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![counter_ty.clone(), i32_ty.clone()],
        });
        let p_c = m.sym.intern("c");
        let p_v = m.sym.intern("v");
        fd.debug = Some(DebugData {
            param_names: vec![p_c, p_v],
            ..DebugData::default()
        });
        let mut pv = Vec::new();
        for (idx, ty) in [counter_ty, i32_ty.clone()].into_iter().enumerate() {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx as u16),
                ty,
            });
            pv.push(vid);
        }
        fd.params = pv.clone();
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[glob_cid.index()].methods.push(fid);

        let _ = emit_val_with_id(
            &mut m,
            bid,
            Op::CallVirt {
                callee: f_setter,
                receiver: pv[0],
                args: Box::new([pv[1]]),
            },
            Ty::Static(StaticTy::Void),
        );
        let c1 = m.consts.push(Const::Int32(1));
        let v1 = emit_val_with_id(&mut m, bid, Op::LoadConst(c1), i32_ty.clone()).1;
        let plus1 = emit_val_with_id(
            &mut m,
            bid,
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: pv[1],
                rhs: v1,
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_val_with_id(
            &mut m,
            bid,
            Op::CallStatic {
                callee: f_setter,
                args: Box::new([pv[0], plus1]),
            },
            Ty::Static(StaticTy::Void),
        );
        let got = emit_val_with_id(
            &mut m,
            bid,
            Op::CallVirt {
                callee: f_getter,
                receiver: pv[0],
                args: Box::new([]),
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_void_with_id(&mut m, bid, Op::Return { value: Some(got) });
    }

    let dm = decompile_module(&m, &EmitOptions::default());
    assert!(
        dm.text.contains("get count(): int")
            && dm.text.contains("set count(v: int)")
            && dm.text.contains("c.count = v;")
            && dm.text.contains("c.count = v + 1;")
            && dm.text.contains("return c.count;")
            && !dm.text.contains("c.count("),
        "FunctionKind::Setter without raw `%%set-` prefix must recover property assignment in:\n{}",
        dm.text
    );
}

#[test]
fn static_arkts_global_etsglobal_accessors_declaration_and_call_site_parity() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let i32_ty = Ty::Static(StaticTy::I32);
    let void_ty = Ty::Static(StaticTy::Void);

    // Receiver class `Box` for top-level receiver-extension `get`/`set` accessors.
    let box_cid = {
        let dsym = m.sym.intern("Lpkg/Box;");
        let nsym = m.sym.intern("Box");
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        let fsym = m.sym.intern("n");
        cls.fields.push(FieldData {
            name: fsym,
            ty: i32_ty.clone(),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        m.classes.push(cls);
        cid
    };
    let box_ty = Ty::Static(StaticTy::Reference(box_cid));

    let glob_cid = {
        let dsym = m.sym.intern("Lpkg/ETSGLOBAL;");
        let nsym = m.sym.intern("ETSGLOBAL");
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Global;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        // Backing fields `_theme` (0), `_quota` (1), and top-level field `status` (2).
        for fname in ["_theme", "_quota", "status"] {
            let fsym = m.sym.intern(fname);
            cls.fields.push(FieldData {
                name: fsym,
                ty: i32_ty.clone(),
                modifiers: Modifiers::PUBLIC | Modifiers::STATIC,
                initial_value: None,
                annotations: Vec::new(),
            });
        }
        m.classes.push(cls);
        cid
    };

    let add_glob_fn = |m: &mut Module,
                       raw_name: &str,
                       kind: FunctionKind,
                       param_specs: &[(&str, Ty)],
                       ret_ty: Option<Ty>|
     -> (FuncId, BlockId, Vec<ValueId>) {
        let fsym = m.sym.intern(raw_name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_cid,
            fsym,
            kind,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: ret_ty,
            param_tys: param_specs.iter().map(|(_, t)| t.clone()).collect(),
        });
        let pnames: Vec<_> = param_specs.iter().map(|(n, _)| m.sym.intern(n)).collect();
        fd.debug = Some(DebugData {
            param_names: pnames,
            ..DebugData::default()
        });
        let mut pv = Vec::with_capacity(param_specs.len());
        for (idx, (_, ty)) in param_specs.iter().enumerate() {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(idx as u16),
                ty: ty.clone(),
            });
            pv.push(vid);
        }
        fd.params = pv.clone();
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[glob_cid.index()].methods.push(fid);
        (fid, bid, pv)
    };

    // 1) `%%get-theme` (`0`-param) + `%%set-theme` (`1`-param).
    let (f_get_theme, b_gt, _) = add_glob_fn(
        &mut m,
        "%%get-theme",
        FunctionKind::Function,
        &[],
        Some(i32_ty.clone()),
    );
    {
        let cur = emit_val_with_id(
            &mut m,
            b_gt,
            Op::LoadStaticField {
                class: glob_cid,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_void_with_id(&mut m, b_gt, Op::Return { value: Some(cur) });
    }
    let (f_set_theme, b_st, p_st) = add_glob_fn(
        &mut m,
        "%%set-theme",
        FunctionKind::Function,
        &[("v", i32_ty.clone())],
        None,
    );
    {
        let _ = emit_void_with_id(
            &mut m,
            b_st,
            Op::StoreStaticField {
                class: glob_cid,
                field: FieldId::new(0),
                val: p_st[0],
            },
        );
        let _ = emit_void_with_id(&mut m, b_st, Op::Return { value: None });
    }

    // 2) Ordinary-named (`"quota"`) `FunctionKind::Getter` (`0`-param) + `Setter` (`1`-param).
    let (f_get_quota, b_gq, _) = add_glob_fn(
        &mut m,
        "quota",
        FunctionKind::Getter,
        &[],
        Some(i32_ty.clone()),
    );
    {
        let cur = emit_val_with_id(
            &mut m,
            b_gq,
            Op::LoadStaticField {
                class: glob_cid,
                field: FieldId::new(1),
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_void_with_id(&mut m, b_gq, Op::Return { value: Some(cur) });
    }
    let (f_set_quota, b_sq, p_sq) = add_glob_fn(
        &mut m,
        "quota",
        FunctionKind::Setter,
        &[("v", i32_ty.clone())],
        None,
    );
    {
        let _ = emit_void_with_id(
            &mut m,
            b_sq,
            Op::StoreStaticField {
                class: glob_cid,
                field: FieldId::new(1),
                val: p_sq[0],
            },
        );
        let _ = emit_void_with_id(&mut m, b_sq, Op::Return { value: None });
    }

    // 3) Receiver-extension `1`-param global `Getter` (`get scaled(this: Box): int`)
    //    and `2`-param global `Setter` (`set scaled(this: Box, v: int)`).
    let (f_get_ext, b_ge, p_ge) = add_glob_fn(
        &mut m,
        "%%get-scaled",
        FunctionKind::Getter,
        &[("this", box_ty.clone())],
        Some(i32_ty.clone()),
    );
    {
        let cur = emit_val_with_id(
            &mut m,
            b_ge,
            Op::LoadField {
                obj: p_ge[0],
                class: box_cid,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_void_with_id(&mut m, b_ge, Op::Return { value: Some(cur) });
    }
    let (f_set_ext, b_se, p_se) = add_glob_fn(
        &mut m,
        "%%set-scaled",
        FunctionKind::Setter,
        &[("this", box_ty.clone()), ("v", i32_ty.clone())],
        None,
    );
    {
        let _ = emit_void_with_id(
            &mut m,
            b_se,
            Op::StoreField {
                obj: p_se[0],
                class: box_cid,
                field: FieldId::new(0),
                val: p_se[1],
            },
        );
        let _ = emit_void_with_id(&mut m, b_se, Op::Return { value: None });
    }

    // 4) Collision pair: `%%get-raw_stat` + `%%set-raw_stat` AND regular function `fn_stat`,
    //    all renamed to `"status"` via `SymbolOverlay` while global field `status` already exists!
    let (f_get_coll, b_gc, _) = add_glob_fn(
        &mut m,
        "%%get-raw_stat",
        FunctionKind::Getter,
        &[],
        Some(i32_ty.clone()),
    );
    {
        let cur = emit_val_with_id(
            &mut m,
            b_gc,
            Op::LoadStaticField {
                class: glob_cid,
                field: FieldId::new(2),
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_void_with_id(&mut m, b_gc, Op::Return { value: Some(cur) });
    }
    let (f_set_coll, b_sc, p_sc) = add_glob_fn(
        &mut m,
        "%%set-raw_stat",
        FunctionKind::Setter,
        &[("v", i32_ty.clone())],
        None,
    );
    {
        let _ = emit_void_with_id(
            &mut m,
            b_sc,
            Op::StoreStaticField {
                class: glob_cid,
                field: FieldId::new(2),
                val: p_sc[0],
            },
        );
        let _ = emit_void_with_id(&mut m, b_sc, Op::Return { value: None });
    }
    let (f_reg_coll, b_rc, _) = add_glob_fn(
        &mut m,
        "fn_stat",
        FunctionKind::Function,
        &[],
        Some(i32_ty.clone()),
    );
    {
        let c9 = m.consts.push(Const::Int32(9));
        let v9 = emit_val_with_id(&mut m, b_rc, Op::LoadConst(c9), i32_ty.clone()).1;
        let _ = emit_void_with_id(&mut m, b_rc, Op::Return { value: Some(v9) });
    }

    // 5) Out-of-arity global `FunctionKind::Getter` (`2` params) and `Setter` (`0` and `3` params):
    //    must degrade to `Regular` (`export function ...`) at BOTH declaration and call sites!
    let (f_bad_get, b_bg, p_bg) = add_glob_fn(
        &mut m,
        "badGet",
        FunctionKind::Getter,
        &[("a", i32_ty.clone()), ("b", i32_ty.clone())],
        Some(i32_ty.clone()),
    );
    {
        let sum = emit_val_with_id(
            &mut m,
            b_bg,
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: p_bg[0],
                rhs: p_bg[1],
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_void_with_id(&mut m, b_bg, Op::Return { value: Some(sum) });
    }
    let (f_bad_set0, b_bs0, _) = add_glob_fn(
        &mut m,
        "badSet0",
        FunctionKind::Setter,
        &[],
        Some(void_ty.clone()),
    );
    {
        let _ = emit_void_with_id(&mut m, b_bs0, Op::Return { value: None });
    }
    let (f_bad_set3, b_bs3, _) = add_glob_fn(
        &mut m,
        "badSet3",
        FunctionKind::Setter,
        &[
            ("a", i32_ty.clone()),
            ("b", i32_ty.clone()),
            ("c", i32_ty.clone()),
        ],
        Some(void_ty.clone()),
    );
    {
        let _ = emit_void_with_id(&mut m, b_bs3, Op::Return { value: None });
    }

    // 6) Caller `exercise(box: Box, x: int): int` invoking every accessor and fallback callable.
    let (f_caller, b_call, p_call) = add_glob_fn(
        &mut m,
        "exercise",
        FunctionKind::Function,
        &[("b", box_ty), ("x", i32_ty.clone())],
        Some(i32_ty.clone()),
    );
    {
        let _ = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_set_theme,
                args: Box::new([p_call[1]]),
            },
            void_ty.clone(),
        );
        let _ = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_set_quota,
                args: Box::new([p_call[1]]),
            },
            void_ty.clone(),
        );
        let _ = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_set_ext,
                args: Box::new([p_call[0], p_call[1]]),
            },
            void_ty.clone(),
        );
        let _ = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_set_coll,
                args: Box::new([p_call[1]]),
            },
            void_ty.clone(),
        );
        let _ = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_bad_set0,
                args: Box::new([]),
            },
            void_ty.clone(),
        );
        let _ = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_bad_set3,
                args: Box::new([p_call[1], p_call[1], p_call[1]]),
            },
            void_ty,
        );

        let v_t = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_get_theme,
                args: Box::new([]),
            },
            i32_ty.clone(),
        )
        .1;
        let v_q = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_get_quota,
                args: Box::new([]),
            },
            i32_ty.clone(),
        )
        .1;
        let v_e = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_get_ext,
                args: Box::new([p_call[0]]),
            },
            i32_ty.clone(),
        )
        .1;
        let v_c = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_get_coll,
                args: Box::new([]),
            },
            i32_ty.clone(),
        )
        .1;
        let v_rc = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_reg_coll,
                args: Box::new([]),
            },
            i32_ty.clone(),
        )
        .1;
        let v_bg = emit_val_with_id(
            &mut m,
            b_call,
            Op::CallStatic {
                callee: f_bad_get,
                args: Box::new([v_t, v_q]),
            },
            i32_ty.clone(),
        )
        .1;
        let mut acc = v_e;
        for term in [v_c, v_rc, v_bg] {
            acc = emit_val_with_id(
                &mut m,
                b_call,
                Op::StaticBinary {
                    op: StaticBinOp::Add,
                    ty: StaticScalarTy::I32,
                    lhs: acc,
                    rhs: term,
                },
                i32_ty.clone(),
            )
            .1;
        }
        let _ = emit_void_with_id(&mut m, b_call, Op::Return { value: Some(acc) });
    }

    let mut fn_overrides = vec![FunctionSymbolOverride::default(); m.functions.len()];
    fn_overrides[f_reg_coll.index()] = FunctionSymbolOverride::new(None, Some("status".to_owned()));
    let overlay = Arc::new(SymbolOverlay::from_parts(SymbolOverlayParts {
        covered_classes: vec![true; m.classes.len()],
        functions: fn_overrides,
        properties: BTreeMap::from([("raw_stat".to_owned(), "status".to_owned())]),
        ..SymbolOverlayParts::default()
    }));
    let opts = EmitOptions {
        symbol_overlay: Some(overlay),
        ..EmitOptions::default()
    };

    let arc_m = Arc::new(m);
    let dm = decompile_module(&arc_m, &opts);

    // Declarations:
    assert!(
        dm.text.contains("export get theme(): int {")
            && dm.text.contains("export set theme(v: int) {")
            && dm.text.contains("export get quota(): int {")
            && dm.text.contains("export set quota(v: int) {")
            && dm
                .text
                .contains("export get scaled(this: Box): int {\n  return this.n;\n}")
            && dm
                .text
                .contains("export set scaled(this: Box, v: int) {\n  this.n = v;\n}")
            && dm.text.contains("export let status: int;")
            && dm.text.contains("export get status$1(): int {")
            && dm.text.contains("export set status$1(v: int) {")
            && dm.text.contains("export function status$2(): int {")
            && dm
                .text
                .contains("export function badGet(a: int, b: int): int {")
            && dm.text.contains("export function badSet0(): void {")
            && dm
                .text
                .contains("export function badSet3(a: int, b: int, c: int): void {"),
        "unexpected global accessor/fallback declarations in:\n{}",
        dm.text
    );
    assert!(
        !dm.text.contains("set theme(v: int):")
            && !dm.text.contains("set quota(v: int):")
            && !dm.text.contains("set scaled(this: Box, v: int):"),
        "global setters must omit `: void` return annotation in:\n{}",
        dm.text
    );

    // Call sites inside `exercise` (must NOT turn `theme = x;` into `let theme = x;`!):
    assert!(
        dm.text.contains("  theme = x;\n")
            && dm.text.contains("  quota = x;\n")
            && dm.text.contains("  b.scaled = x;\n")
            && dm.text.contains("  status$1 = x;\n")
            && dm.text.contains("  badSet0();\n")
            && dm.text.contains("  badSet3(x, x, x);\n")
            && dm.text.contains("= theme;\n")
            && dm.text.contains("= quota;\n")
            && dm.text.contains("= b.scaled;\n")
            && dm.text.contains("= status$1;\n")
            && dm.text.contains("= status$2();\n")
            && dm.text.contains("= badGet(theme$1, quota$1);\n")
            && !dm.text.contains("let theme =")
            && !dm.text.contains("let quota ="),
        "unexpected global accessor/fallback call sites in:\n{}",
        dm.text
    );

    // `PreparedDecompile::decompile_function` parity on individual global accessors & caller:
    let prep = PreparedDecompile::from_arc(Arc::clone(&arc_m), &opts);
    let get_single = prep
        .decompile_function(&arc_m, f_get_ext, &opts)
        .expect("single global ext getter");
    assert!(
        get_single
            .text
            .contains("export get scaled(this: Box): int {\n  return this.n;\n}"),
        "single-function global getter mismatch:\n{}",
        get_single.text
    );
    let set_single = prep
        .decompile_function(&arc_m, f_set_coll, &opts)
        .expect("single global setter");
    assert!(
        set_single.text.contains("export set status$1(v: int) {"),
        "single-function global setter mismatch:\n{}",
        set_single.text
    );
    let caller_single = prep
        .decompile_function(&arc_m, f_caller, &opts)
        .expect("single caller");
    assert!(
        caller_single.text.contains("  theme = x;\n")
            && caller_single.text.contains("  b.scaled = x;\n")
            && caller_single.text.contains("= b.scaled;\n")
            && caller_single.text.contains("= status$2();\n")
            && caller_single.text.contains("= badGet(theme$1, quota$1);\n"),
        "single-function caller mismatch:\n{}",
        caller_single.text
    );
}

#[test]
fn static_global_extension_accessors_force_this_receiver_despite_non_this_debug_param_names() {
    // Global extension accessor receiver binding regression:
    // Top-level `*ETSGLOBAL;` extension getters (`1` formal parameter) and setters
    // (`2` formal parameters) must unconditionally bind parameter `0` to `"this"`
    // in BOTH `Recover` parameter minting (bodyful declarations & body `this.n`
    // references) AND bodyless `native`/`declare` header formatting, even when
    // `FunctionData::debug` supplies non-`this` names like `["recv", "val"]`.
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let i32_ty = Ty::Static(StaticTy::I32);
    let void_ty = Ty::Static(StaticTy::Void);

    let box_cid = {
        let dsym = m.sym.intern("Lpkg/Box;");
        let nsym = m.sym.intern("Box");
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Normal;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        let fsym = m.sym.intern("n");
        cls.fields.push(FieldData {
            name: fsym,
            ty: i32_ty.clone(),
            modifiers: Modifiers::PUBLIC,
            initial_value: None,
            annotations: Vec::new(),
        });
        m.classes.push(cls);
        cid
    };
    let box_ty = Ty::Static(StaticTy::Reference(box_cid));

    let glob_cid = {
        let dsym = m.sym.intern("Lpkg/ETSGLOBAL;");
        let nsym = m.sym.intern("ETSGLOBAL");
        let cid = ClassId::new(m.classes.len() as u32);
        let mut cls = ClassData::new(dsym, nsym);
        cls.role = ClassRole::Global;
        cls.source_lang = SourceLang::ArkTS;
        cls.modifiers = Modifiers::PUBLIC;
        m.classes.push(cls);
        cid
    };

    // Bodyful global extension getter & setter with debug `param_names = ["recv"]`
    // and `["recv", "val"]`:
    let f_get_body = {
        let fsym = m.sym.intern("%%get-extVal");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_cid,
            fsym,
            FunctionKind::Getter,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![box_ty.clone()],
        });
        fd.debug = Some(DebugData {
            param_names: vec![m.sym.intern("recv")],
            ..DebugData::default()
        });
        let p_recv = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: box_ty.clone(),
        });
        fd.params = vec![p_recv];
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[glob_cid.index()].methods.push(fid);

        let cur = emit_val_with_id(
            &mut m,
            bid,
            Op::LoadField {
                obj: p_recv,
                class: box_cid,
                field: FieldId::new(0),
            },
            i32_ty.clone(),
        )
        .1;
        let _ = emit_void_with_id(&mut m, bid, Op::Return { value: Some(cur) });
        fid
    };

    let f_set_body = {
        let fsym = m.sym.intern("%%set-extVal");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_cid,
            fsym,
            FunctionKind::Setter,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: Some(void_ty.clone()),
            param_tys: vec![box_ty.clone(), i32_ty.clone()],
        });
        fd.debug = Some(DebugData {
            param_names: vec![m.sym.intern("recv"), m.sym.intern("val")],
            ..DebugData::default()
        });
        let p_recv = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(0),
            ty: box_ty.clone(),
        });
        let p_val = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(1),
            ty: i32_ty.clone(),
        });
        fd.params = vec![p_recv, p_val];
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[glob_cid.index()].methods.push(fid);

        let _ = emit_void_with_id(
            &mut m,
            bid,
            Op::StoreField {
                obj: p_recv,
                class: box_cid,
                field: FieldId::new(0),
                val: p_val,
            },
        );
        let _ = emit_void_with_id(&mut m, bid, Op::Return { value: None });
        fid
    };

    // Bodyless `native` global extension getter & setter (`fd.params = []`,
    // `fd.blocks = []`) with debug `param_names = ["recv"]` and `["recv", "val"]`:
    let f_get_native = {
        let fsym = m.sym.intern("%%get-nativeExt");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_cid,
            fsym,
            FunctionKind::Getter,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::NATIVE,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: Some(i32_ty.clone()),
            param_tys: vec![box_ty.clone()],
        });
        fd.debug = Some(DebugData {
            param_names: vec![m.sym.intern("recv")],
            ..DebugData::default()
        });
        m.functions.push(fd);
        m.classes[glob_cid.index()].methods.push(fid);
        fid
    };

    let f_set_native = {
        let fsym = m.sym.intern("%%set-nativeExt");
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::with_dialect_and_modifiers(
            glob_cid,
            fsym,
            FunctionKind::Setter,
            Dialect::StaticArkTS,
            Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::NATIVE,
        );
        fd.frame_abi = FrameAbi::for_static_arkts(true);
        fd.sig = Some(Signature {
            return_ty: Some(void_ty),
            param_tys: vec![box_ty, i32_ty],
        });
        fd.debug = Some(DebugData {
            param_names: vec![m.sym.intern("recv"), m.sym.intern("val")],
            ..DebugData::default()
        });
        m.functions.push(fd);
        m.classes[glob_cid.index()].methods.push(fid);
        fid
    };

    let arc_m = Arc::new(m);
    let opts = EmitOptions::default();
    let dm = decompile_module(&arc_m, &opts);

    assert!(
        dm.text
            .contains("export get extVal(this: Box): int {\n  return this.n;\n}")
            && dm
                .text
                .contains("export set extVal(this: Box, val: int) {\n  this.n = val;\n}")
            && dm
                .text
                .contains("export native get nativeExt(this: Box): int;")
            && dm
                .text
                .contains("export native set nativeExt(this: Box, val: int);")
            && !dm.text.contains("recv"),
        "expected `this` receiver in global extension accessor headers & bodies despite debug `recv`:\n{}",
        dm.text
    );

    let prep = PreparedDecompile::from_arc(Arc::clone(&arc_m), &opts);
    for (fid, expected) in [
        (
            f_get_body,
            "export get extVal(this: Box): int {\n  return this.n;\n}",
        ),
        (
            f_set_body,
            "export set extVal(this: Box, val: int) {\n  this.n = val;\n}",
        ),
        (f_get_native, "export native get nativeExt(this: Box): int;"),
        (
            f_set_native,
            "export native set nativeExt(this: Box, val: int);",
        ),
    ] {
        let single = prep
            .decompile_function(&arc_m, fid, &opts)
            .expect("single global extension accessor");
        assert!(
            single.text.contains(expected) && !single.text.contains("recv"),
            "single-function global extension accessor mismatch for {fid:?}:\n{}",
            single.text
        );
    }
}
