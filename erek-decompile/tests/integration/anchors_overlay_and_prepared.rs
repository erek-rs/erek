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

// ── 1. Zero-Mutation `SymbolOverlay` Tests (`B4`) ────────────────────────────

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

// ── 2. 3-Way `SourceAnchor`, `TextSpan` & `LineColIndex` Tests (`B5`) ────────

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
