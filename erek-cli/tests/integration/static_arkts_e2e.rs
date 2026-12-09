//! End-to-end ArkTS 1.2 Static `.abc` (`0.0.0.6`–`0.1.0.7`) L1 CLI integration
//! tests across `info`, `dis`, `decompile` (baseline typed ArkTS 1.2, `--arkui`,
//! `--split-modules`, `--all`, `--forensic`), `analyze`, and `rewrite` (`#66`, `#68`).
//!
//! 100% synthetic programmatic fixtures via `erek::abc::StaticAbcBuilder`,
//! `erek::abc::Builder`, and `erek::pkg::StoredZipBuilder` — zero binary blobs,
//! zero recursion, bit-exact determinism (`N20`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use clap::Parser;
use erek::abc::isa::{
    Imm, Reg, STATIC_ETS_CTOR_NAME, STATIC_ETS_STRING_CLASS_DESCRIPTOR, StaticBytecode as S,
    Version, static_insn,
};
use erek::abc::static_builder::{
    StaticAbcBuilder, StaticCatchDef, StaticFieldInit, StaticMethodDebugDef, StaticTryDef,
    StaticType,
};
use erek::abc::{AccessFlags, Builder, Bytecode, SourceLang, Type, isa};
use erek::pkg::{MODULE_ABC, MODULE_JSON, MODULE_STATIC_ABC, StoredZipBuilder};
use erek_cli::cli::Cli;
use erek_cli::decompile::{self, DecompileOptions};
use erek_cli::input::{self, ModuleSelection};
use erek_cli::{CliError, ExecContext};

use crate::common;

const V0_1_0_7: Version = Version::new(0, 1, 0, 7);
const V0_0_0_6: Version = Version::new(0, 0, 0, 6);

fn tempdir(tag: &str) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "erek-static-arkts-e2e-{}-{tag}-{id}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create tempdir");
    dir
}

fn run_argv(argv: &[&str]) -> Result<(), CliError> {
    let cli = Cli::try_parse_from(argv).expect("argv must parse");
    erek_cli::run(cli)
}

fn run_erek(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_erek"))
        .args(args)
        .output()
        .expect("spawn erek binary")
}

fn run_erek_ok(args: &[&str]) -> std::process::Output {
    let out = run_erek(args);
    assert!(
        out.status.success(),
        "args={args:?}, status={:?}, stderr={}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

/// Iteratively collect all relative POSIX file paths under `root` in sorted order
/// (explicit heap workstack — zero recursion).
fn collect_rel_files_sorted(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("read_dir")
            .map(|e| e.expect("dir entry").path())
            .collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                stack.push(p);
            } else {
                let rel = p
                    .strip_prefix(root)
                    .expect("under root")
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                out.push(rel);
            }
        }
    }
    out.sort();
    out
}

/// Build an OpenHarmony `.hap` with `StoredZipBuilder` carrying `module.json`
/// and `ets/modules_static.abc`.
fn static_only_hap(module_name: &str, static_abc: &[u8]) -> Vec<u8> {
    let manifest = common::module_json(module_name);
    let mut zip = StoredZipBuilder::new();
    zip.add_file(MODULE_JSON, &manifest)
        .expect("add module.json");
    zip.add_file(MODULE_STATIC_ABC, static_abc)
        .expect("add ets/modules_static.abc");
    zip.finish().expect("finish static .hap")
}

/// Build a hybrid OpenHarmony `.hap` with `StoredZipBuilder` carrying
/// `module.json`, `ets/modules.abc`, and `ets/modules_static.abc`.
fn hybrid_arkts_hap(module_name: &str, dyn_abc: &[u8], static_abc: &[u8]) -> Vec<u8> {
    let manifest = common::module_json(module_name);
    let mut zip = StoredZipBuilder::new();
    zip.add_file(MODULE_JSON, &manifest)
        .expect("add module.json");
    zip.add_file(MODULE_STATIC_ABC, static_abc)
        .expect("add ets/modules_static.abc");
    zip.add_file(MODULE_ABC, dyn_abc)
        .expect("add ets/modules.abc");
    zip.finish().expect("finish hybrid .hap")
}

/// Minimal dynamic ArkTS 1.1 `.abc` (`12.x`) for hybrid `.hap` / `.app` pairing.
fn synth_dynamic_arkts_abc() -> Vec<u8> {
    let mut b = Builder::new();
    b.set_api(12, "");
    let cls = b.add_global_class();
    b.class_set_source_lang(cls, SourceLang::EcmaScript);
    let proto = b.create_proto(Type::Void, &[]);
    let (code, _) =
        isa::encode(&[Bytecode::Ldai(Imm(77)), Bytecode::Return]).expect("encode dynamic body");
    let main = b.class_add_method(cls, "func_main_0", proto, AccessFlags::STATIC, &code, 0, 3);
    b.method_set_source_lang(main, SourceLang::EcmaScript);
    b.deduplicate();
    b.finalize().expect("finalize dynamic .abc")
}

/// Programmatic typed ArkTS 1.2 static `.abc` (`0.0.0.6` or `0.1.0.7`) spanning
/// two packages (`com/example/model` and `com/example/service`) and exercising:
/// - `interface Measurable` with local `AccessFlags::ABSTRACT` method
/// - `abstract class BaseEntity` with `abstract` + `native` (ANI) methods
/// - `final class MetricItem extends BaseEntity implements Measurable` with typed
///   fields & methods and `super(...)` constructor chaining
/// - `new MetricItem(...)` allocation + constructor invocation
/// - typed `try { ... } catch (e: TaskFailure)` exception handler
/// - `ets2panda` synthetic `LambdaObject-scale` closure class folded to `(x: int): int => ...`
/// - stackless coroutine `@Async` (`ets.async.*`) folded to `async` / `await`
/// - top-level `static native aniRuntimeVersion(): int` ANI declaration
fn synth_static_arkts_core_abc(version: Version) -> Vec<u8> {
    let mut b = StaticAbcBuilder::with_version(version);

    // 5 external stdlib/runtime classes
    let obj_cls = b.add_external_class("Lstd/core/Object;");
    let str_cls = b.add_external_class(STATIC_ETS_STRING_CLASS_DESCRIPTOR);
    let promise_cls = b.add_external_class("Lstd/core/Promise;");
    let fn1_cls = b.add_external_class("Lstd/core/Function1;");
    let async_ann_cls = b.add_external_class("Larkruntime/annotation/Async;");

    // Package 1: `com/example/model`
    let iface_cls = b.add_class(
        "Lcom/example/model/Measurable;",
        AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
    );
    let base_cls = b.add_class(
        "Lcom/example/model/BaseEntity;",
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    b.class_set_super(base_cls, obj_cls);

    let item_cls = b.add_class(
        "Lcom/example/model/MetricItem;",
        AccessFlags::PUBLIC | AccessFlags::FINAL,
    );
    b.class_set_super(item_cls, base_cls);
    b.class_add_interface(item_cls, iface_cls);

    let err_cls = b.add_class("Lcom/example/model/TaskFailure;", AccessFlags::PUBLIC);
    b.class_set_super(err_cls, obj_cls);

    // Package 2: `com/example/service`
    let lambda_cls = b.add_class(
        "Lcom/example/service/LambdaObject-scale;",
        AccessFlags::FINAL | AccessFlags::SYNTHETIC,
    );
    b.class_set_super(lambda_cls, obj_cls);
    b.class_add_interface(lambda_cls, fn1_cls);

    let glob_cls = b.add_class("Lcom/example/service/ETSGLOBAL;", AccessFlags::PUBLIC);
    b.add_exported_class(glob_cls);
    b.add_exported_class(iface_cls);
    b.add_exported_class(base_cls);
    b.add_exported_class(item_cls);
    b.add_exported_class(err_cls);

    // 5 defined fields across classes
    let f_base_id = b.add_field(
        base_cls,
        "id",
        StaticType::I32,
        AccessFlags::PROTECTED,
        None,
    );
    let f_item_weight = b.add_field(
        item_cls,
        "weight",
        StaticType::I32,
        AccessFlags::PRIVATE,
        None,
    );
    let s_metric = b.intern_string("metric");
    let f_item_label = b.add_field(
        item_cls,
        "label",
        StaticType::Reference(str_cls),
        AccessFlags::PUBLIC | AccessFlags::FINAL,
        Some(StaticFieldInit::String(s_metric)),
    );
    let f_err_code = b.add_field(err_cls, "code", StaticType::I32, AccessFlags::PUBLIC, None);
    let f_lam_factor = b.add_field(
        lambda_cls,
        "factor",
        StaticType::I32,
        AccessFlags::PRIVATE | AccessFlags::SYNTHETIC,
        None,
    );

    // Prototypes
    let p_void_0 = b.add_proto(StaticType::Void, &[]);
    let p_void_i32 = b.add_proto(StaticType::Void, &[StaticType::I32]);
    let p_void_i32_i32 = b.add_proto(StaticType::Void, &[StaticType::I32, StaticType::I32]);
    let p_i32_0 = b.add_proto(StaticType::I32, &[]);
    let p_i32_i32 = b.add_proto(StaticType::I32, &[StaticType::I32]);
    let p_i32_3 = b.add_proto(
        StaticType::I32,
        &[StaticType::I32, StaticType::I32, StaticType::I32],
    );
    let p_str_0 = b.add_proto(StaticType::Reference(str_cls), &[]);
    let p_prom_prom = b.add_proto(
        StaticType::Reference(promise_cls),
        &[StaticType::Reference(promise_cls)],
    );

    // External Object.<ctor>
    let m_obj_ctor = b.add_external_method(
        obj_cls,
        STATIC_ETS_CTOR_NAME,
        p_void_0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );

    // 1. Interface abstract method: `Measurable.measure(scale: int): int`
    let m_iface_measure = b.add_method(
        iface_cls,
        "measure",
        p_i32_i32,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    let pn_scale = b.intern_string("scale");
    b.method_set_debug_info(
        m_iface_measure,
        StaticMethodDebugDef {
            line_start: 5,
            param_names: vec![pn_scale],
            ..StaticMethodDebugDef::default()
        },
    );

    // 2. Abstract base class: `<ctor>`, `abstract kindTag(): string`, `native nativeDigest(seed: int): int`
    let m_base_ctor = b.add_method(
        base_cls,
        STATIC_ETS_CTOR_NAME,
        p_void_i32,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    let pn_id = b.intern_string("id");
    b.method_set_debug_info(
        m_base_ctor,
        StaticMethodDebugDef {
            line_start: 10,
            param_names: vec![pn_id],
            ..StaticMethodDebugDef::default()
        },
    );
    b.method_set_body(
        m_base_ctor,
        0,
        2,
        &[
            S::CallShort(m_obj_ctor.entity_id(), Reg(0), Reg(0)),
            S::StobjV(Reg(1), Reg(0), f_base_id.entity_id()),
            S::ReturnVoid,
        ],
    )
    .expect("encode BaseEntity.<ctor>");

    let _m_base_kind = b.add_method(
        base_cls,
        "kindTag",
        p_str_0,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    let m_base_native = b.add_method(
        base_cls,
        "nativeDigest",
        p_i32_i32,
        AccessFlags::PUBLIC | AccessFlags::NATIVE,
    );
    let pn_seed = b.intern_string("seed");
    b.method_set_debug_info(
        m_base_native,
        StaticMethodDebugDef {
            line_start: 15,
            param_names: vec![pn_seed],
            ..StaticMethodDebugDef::default()
        },
    );

    // 3. Derived class `MetricItem extends BaseEntity implements Measurable`
    let m_item_ctor = b.add_method(
        item_cls,
        STATIC_ETS_CTOR_NAME,
        p_void_i32_i32,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    let pn_weight = b.intern_string("weight");
    b.method_set_debug_info(
        m_item_ctor,
        StaticMethodDebugDef {
            line_start: 22,
            param_names: vec![pn_id, pn_weight],
            ..StaticMethodDebugDef::default()
        },
    );
    b.method_set_body(
        m_item_ctor,
        0,
        3,
        &[
            S::CallShort(m_base_ctor.entity_id(), Reg(0), Reg(1)),
            S::StobjV(Reg(2), Reg(0), f_item_weight.entity_id()),
            S::ReturnVoid,
        ],
    )
    .expect("encode MetricItem.<ctor>");

    let m_item_measure = b.add_method(item_cls, "measure", p_i32_i32, AccessFlags::PUBLIC);
    b.method_set_debug_info(
        m_item_measure,
        StaticMethodDebugDef {
            line_start: 28,
            param_names: vec![pn_scale],
            ..StaticMethodDebugDef::default()
        },
    );
    b.method_set_body(
        m_item_measure,
        1,
        2,
        &[
            S::Ldobj(Reg(1), f_item_weight.entity_id()),
            S::Sta(Reg(0)),
            S::Mul(Reg(0), Reg(2)),
            S::Return,
        ],
    )
    .expect("encode MetricItem.measure");

    let m_item_kind = b.add_method(item_cls, "kindTag", p_str_0, AccessFlags::PUBLIC);
    b.method_set_body(
        m_item_kind,
        0,
        1,
        &[S::LdobjObj(Reg(0), f_item_label.entity_id()), S::ReturnObj],
    )
    .expect("encode MetricItem.kindTag");

    // 4. Synthetic `ets2panda` closure class `LambdaObject-scale`
    let m_lam_ctor = b.add_method(
        lambda_cls,
        STATIC_ETS_CTOR_NAME,
        p_void_i32,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(
        m_lam_ctor,
        0,
        2,
        &[
            S::CallShort(m_obj_ctor.entity_id(), Reg(0), Reg(0)),
            S::StobjV(Reg(1), Reg(0), f_lam_factor.entity_id()),
            S::ReturnVoid,
        ],
    )
    .expect("encode LambdaObject-scale.<ctor>");

    let m_lam_invoke = b.add_method(
        lambda_cls,
        "$_invoke",
        p_i32_i32,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    let pn_x = b.intern_string("x");
    b.method_set_debug_info(
        m_lam_invoke,
        StaticMethodDebugDef {
            line_start: 35,
            param_names: vec![pn_x],
            ..StaticMethodDebugDef::default()
        },
    );
    b.method_set_body(
        m_lam_invoke,
        1,
        2,
        &[
            S::Ldobj(Reg(1), f_lam_factor.entity_id()),
            S::Sta(Reg(0)),
            S::Mul(Reg(2), Reg(0)),
            S::Return,
        ],
    )
    .expect("encode LambdaObject-scale.$_invoke");

    // 5. `ETSGLOBAL`:
    //    - `aniRuntimeVersion(): int` (`STATIC | NATIVE` ANI declaration)
    //    - `evaluateItem(id: int, weight: int, factor: int): int` (`new MetricItem`, folded arrow, typed `catch (e: TaskFailure)`)
    //    - `awaitLabel(task: Promise): Promise<string>` (`@Async` coroutine `async` / `await`)
    let _m_ani_ver = b.add_method(
        glob_cls,
        "aniRuntimeVersion",
        p_i32_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::NATIVE,
    );

    let m_eval = b.add_method(
        glob_cls,
        "evaluateItem",
        p_i32_3,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let pn_factor = b.intern_string("factor");
    b.method_set_debug_info(
        m_eval,
        StaticMethodDebugDef {
            line_start: 42,
            param_names: vec![pn_id, pn_weight, pn_factor],
            ..StaticMethodDebugDef::default()
        },
    );
    // num_vregs = 4 (`v0..v3`), num_args = 3 (`v4 = id`, `v5 = weight`, `v6 = factor`)
    b.method_set_body(
        m_eval,
        4,
        3,
        &[
            // try [0..8):
            S::InitobjShort(m_item_ctor.entity_id(), Reg(4), Reg(5)), // 0: new MetricItem(id, weight)
            S::StaObj(Reg(0)),                                        // 1
            static_insn::Movi::new(Reg(1), Imm(2)),                   // 2
            S::CallVirtShort(m_item_measure.entity_id(), Reg(0), Reg(1)), // 3: item.measure(2)
            S::Sta(Reg(1)),                                           // 4
            S::InitobjShort(m_lam_ctor.entity_id(), Reg(6), Reg(6)), // 5: LambdaObject-scale(factor)
            S::StaObj(Reg(2)),                                       // 6
            S::CallVirtShort(m_lam_invoke.entity_id(), Reg(2), Reg(1)), // 7: lam.$_invoke(measured)
            S::Return,                                               // 8
            // catch (e: TaskFailure) [9..12):
            S::StaObj(Reg(3)),                        // 9
            S::Ldobj(Reg(3), f_err_code.entity_id()), // 10: e.code
            S::Return,                                // 11
        ],
    )
    .expect("encode evaluateItem");
    b.method_add_try_block(
        m_eval,
        StaticTryDef {
            start_insn: 0,
            end_insn: 8,
            catches: vec![StaticCatchDef {
                type_class: Some(err_cls),
                handler_insn: 9,
                end_insn: 12,
            }],
        },
    );

    let ann_async = b.add_annotation(async_ann_cls, Vec::new());
    let m_await = b.add_method(
        glob_cls,
        "awaitLabel",
        p_prom_prom,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_add_runtime_annotation(m_await, ann_async);
    let pn_task = b.intern_string("task");
    b.method_set_debug_info(
        m_await,
        StaticMethodDebugDef {
            line_start: 58,
            param_names: vec![pn_task],
            ..StaticMethodDebugDef::default()
        },
    );
    // num_vregs = 1 (`v0`), num_args = 1 (`v1 = task`)
    b.method_set_body(
        m_await,
        1,
        1,
        &[
            S::EtsAsyncDispatch,
            S::EtsAsyncAwait(Reg(1)),
            S::StaObj(Reg(0)),
            S::EtsAsyncUnpack(Reg(0)),
            S::Checkcast(str_cls.entity_id()),
            S::StaObj(Reg(0)),
            S::EtsAsyncResolve(Reg(0)),
            S::ReturnObj,
        ],
    )
    .expect("encode awaitLabel");

    b.finalize().expect("finalize static ArkTS 1.2 core .abc")
}

/// Programmatic static ArkUI 1.2 `@Entry @ComponentV2` `.abc` (`0.1.0.7` / `0.0.0.6`)
/// carrying `Larkui/annotations/index/Entry;`, `Larkui/annotations/index/ComponentV2;`,
/// `CustomComponentV2`, companion `__Options_CounterPage` interface, `__backing_count` +
/// `%%get-count` / `%%set-count` `@Local` reactive property, `_build` + `build`, and a
/// sibling `@ComponentV2 struct HeaderBadge` in a separate package (`com/example/components`)
/// for `--split-modules` verification.
fn synth_static_arkui_v2_abc(version: Version) -> Vec<u8> {
    let mut b = StaticAbcBuilder::with_version(version);

    let std_str = b.add_external_class(STATIC_ETS_STRING_CLASS_DESCRIPTOR);
    let base_comp_v2 = b.add_external_class("Larkui/component/customComponent/CustomComponentV2;");
    let state_var_cls = b.add_external_class(
        "Larkui/stateManagement/decoratorImpl/decoratorState/StateDecoratedVariable;",
    );
    let ui_column = b.add_external_class("Larkui/component/column/Column;");

    let ann_entry_cls = b.add_external_class("Larkui/annotations/index/Entry;");
    let ann_comp_v2_cls = b.add_external_class("Larkui/annotations/index/ComponentV2;");
    let ann_local_cls = b.add_external_class("Larkui/annotations/index/Local;");
    let ann_param_cls = b.add_external_class("Larkui/annotations/index/Param;");

    let p_void_0 = b.add_proto(StaticType::Void, &[]);
    let p_void_i32 = b.add_proto(StaticType::Void, &[StaticType::I32]);
    let p_i32_0 = b.add_proto(StaticType::I32, &[]);

    let ext_comp_v2_ctor = b.add_external_method(
        base_comp_v2,
        STATIC_ETS_CTOR_NAME,
        p_void_0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    let ext_col_create = b.add_external_method(
        ui_column,
        "create",
        p_void_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let ext_col_pop = b.add_external_method(
        ui_column,
        "pop",
        p_void_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );

    let ann_entry = b.add_annotation(ann_entry_cls, Vec::new());
    let ann_comp_v2 = b.add_annotation(ann_comp_v2_cls, Vec::new());
    let ann_local = b.add_annotation(ann_local_cls, Vec::new());
    let ann_param = b.add_annotation(ann_param_cls, Vec::new());

    // Package 1 (`com/example/components`): `__Options_HeaderBadge` + `@ComponentV2 struct HeaderBadge`
    let _opts_badge = b.add_class(
        "Lcom/example/components/__Options_HeaderBadge;",
        AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
    );
    let badge_cls = b.add_class("Lcom/example/components/HeaderBadge;", AccessFlags::PUBLIC);
    b.class_set_super(badge_cls, base_comp_v2);
    b.class_add_runtime_annotation(badge_cls, ann_comp_v2);
    b.add_exported_class(badge_cls);

    let s_title = b.intern_string("ArkTS 1.2");
    let f_badge_title = b.add_field(
        badge_cls,
        "title",
        StaticType::Reference(std_str),
        AccessFlags::PUBLIC,
        Some(StaticFieldInit::String(s_title)),
    );
    b.field_add_runtime_annotation(f_badge_title, ann_param);

    let m_badge_build = b.add_method(badge_cls, "build", p_void_0, AccessFlags::PUBLIC);
    b.method_set_body(
        m_badge_build,
        0,
        1,
        &[
            S::CallShort(ext_col_create.entity_id(), Reg(0), Reg(0)),
            S::CallShort(ext_col_pop.entity_id(), Reg(0), Reg(0)),
            S::ReturnVoid,
        ],
    )
    .expect("encode HeaderBadge.build");

    // Package 2 (`com/example/pages`): companion `__Options_CounterPage` + `@Entry @ComponentV2 struct CounterPage`
    let opts_counter = b.add_class(
        "Lcom/example/pages/__Options_CounterPage;",
        AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
    );
    let _ = b.add_method(
        opts_counter,
        "%%get-count",
        p_i32_0,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    let p_init_struct = b.add_proto(StaticType::Void, &[StaticType::Reference(opts_counter)]);

    let counter_cls = b.add_class("Lcom/example/pages/CounterPage;", AccessFlags::PUBLIC);
    b.class_set_super(counter_cls, base_comp_v2);
    // Attach `@ComponentV2` before `@Entry` to verify canonical `@Entry` -> `@ComponentV2` ordering.
    b.class_add_runtime_annotation(counter_cls, ann_comp_v2);
    b.class_add_runtime_annotation(counter_cls, ann_entry);
    b.add_exported_class(counter_cls);

    let f_backing_count = b.add_field(
        counter_cls,
        "__backing_count",
        StaticType::Reference(state_var_cls),
        AccessFlags::PRIVATE,
        None,
    );
    b.field_add_runtime_annotation(f_backing_count, ann_local);

    let _f_opts_has_count = b.add_field(
        counter_cls,
        "__options_has_count",
        StaticType::Bool,
        AccessFlags::PRIVATE | AccessFlags::SYNTHETIC,
        None,
    );
    let _f_badge_ref = b.add_field(
        counter_cls,
        "badge",
        StaticType::Reference(badge_cls),
        AccessFlags::PRIVATE,
        None,
    );

    let m_get_count = b.add_method(
        counter_cls,
        "%%get-count",
        p_i32_0,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_add_runtime_annotation(m_get_count, ann_local);
    b.method_set_body(
        m_get_count,
        0,
        1,
        &[static_insn::Ldai::new(Imm(0)), S::Return],
    )
    .expect("encode %%get-count");

    let m_set_count = b.add_method(
        counter_cls,
        "%%set-count",
        p_void_i32,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(m_set_count, 0, 2, &[S::ReturnVoid])
        .expect("encode %%set-count");

    let m_ctor = b.add_method(
        counter_cls,
        STATIC_ETS_CTOR_NAME,
        p_void_0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(
        m_ctor,
        1,
        1,
        &[
            S::CallShort(ext_comp_v2_ctor.entity_id(), Reg(1), Reg(0)),
            static_insn::Movi::new(Reg(0), Imm(0)),
            S::CallVirtShort(m_set_count.entity_id(), Reg(1), Reg(0)),
            S::ReturnVoid,
        ],
    )
    .expect("encode CounterPage.<ctor>");

    for (plumb_name, plumb_proto, num_args, plumb_flags) in [
        (
            "__initializeStruct",
            p_init_struct,
            2u32,
            AccessFlags::PUBLIC,
        ),
        ("__updateStruct", p_init_struct, 2u32, AccessFlags::PUBLIC),
        ("__toRecord", p_void_0, 1u32, AccessFlags::PUBLIC),
        (
            "rerender",
            p_void_0,
            1u32,
            AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
        ),
    ] {
        let m_plumb = b.add_method(counter_cls, plumb_name, plumb_proto, plumb_flags);
        b.method_set_body(m_plumb, 0, num_args, &[S::ReturnVoid])
            .expect("encode synthetic ArkUI struct plumbing");
    }

    // Non-synthetic heterogeneous user method `formatCount(prefix: string, step: int): string` (`P0-2` + `P1-4`).
    let p_str_str_i32 = b.add_proto(
        StaticType::Reference(std_str),
        &[StaticType::Reference(std_str), StaticType::I32],
    );
    let m_fmt = b.add_method(
        counter_cls,
        "formatCount",
        p_str_str_i32,
        AccessFlags::PUBLIC,
    );
    let pn_prefix = b.intern_string("prefix");
    let pn_step = b.intern_string("step");
    b.method_set_debug_info(
        m_fmt,
        StaticMethodDebugDef {
            line_start: 44,
            param_names: vec![pn_prefix, pn_step],
            ..StaticMethodDebugDef::default()
        },
    );
    b.method_set_body(m_fmt, 0, 3, &[S::LdaObj(Reg(1)), S::ReturnObj])
        .expect("encode CounterPage.formatCount");

    let m_ubuild = b.add_method(counter_cls, "_build", p_void_0, AccessFlags::PUBLIC);
    b.method_set_body(
        m_ubuild,
        1,
        1,
        &[
            S::CallShort(ext_col_create.entity_id(), Reg(0), Reg(0)),
            S::CallVirtShort(m_get_count.entity_id(), Reg(1), Reg(0)),
            S::Addi(Imm(1)),
            S::Sta(Reg(0)),
            S::CallVirtShort(m_set_count.entity_id(), Reg(1), Reg(0)),
            S::CallShort(ext_col_pop.entity_id(), Reg(0), Reg(0)),
            S::ReturnVoid,
        ],
    )
    .expect("encode CounterPage._build");

    let m_build = b.add_method(
        counter_cls,
        "build",
        p_void_0,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(
        m_build,
        0,
        1,
        &[
            S::CallVirtShort(m_ubuild.entity_id(), Reg(0), Reg(0)),
            S::ReturnVoid,
        ],
    )
    .expect("encode CounterPage.build trampoline");

    b.finalize().expect("finalize static ArkUI V2 .abc")
}

// ── 1. `erek info --verify --json` across `0.1.0.7`, `0.0.0.6`, static `.hap` & hybrid `.hap` ──

#[test]
fn info_verify_json_reports_static_v0_1_0_7_and_v0_0_0_6_and_hap_containers() {
    let dir = tempdir("info-static");

    for (ver, expected_ver) in [(V0_1_0_7, "0.1.0.7"), (V0_0_0_6, "0.0.0.6")] {
        let abc = synth_static_arkts_core_abc(ver);
        let decoded = erek::abc::decode(&abc).expect("decode static .abc");
        let expected_classes = decoded.classes.len();
        let expected_ext_classes = decoded.classes.values().filter(|c| c.is_external).count();
        let expected_methods = decoded.all_methods().count();
        let expected_methods_with_body = decoded
            .all_methods()
            .filter(|(_, m)| m.body.is_some())
            .count();
        let expected_fields: usize = decoded.classes.values().map(|c| c.fields.len()).sum();
        assert_eq!(expected_classes, 11);
        assert_eq!(expected_ext_classes, 5);
        assert_eq!(expected_methods, 13);
        assert_eq!(expected_methods_with_body, 8);
        assert_eq!(expected_fields, 5);

        let abc_path = dir.join(format!("core_{expected_ver}.abc"));
        std::fs::write(&abc_path, &abc).expect("write static .abc");

        // In-process `erek_cli::run` dispatch + subprocess JSON inspection.
        run_argv(&[
            "erek",
            "info",
            "--verify",
            "--json",
            abc_path.to_str().expect("utf8"),
        ])
        .expect("erek_cli::run info --verify --json");

        let out = run_erek_ok(&[
            "info",
            "--verify",
            "--json",
            abc_path.to_str().expect("utf8"),
        ]);
        assert!(out.stderr.is_empty());
        let val: serde_json::Value = serde_json::from_slice(&out.stdout).expect("parse info json");
        assert_eq!(val["file_type"], "static");
        assert_eq!(val["format_version"], expected_ver);
        assert_eq!(val["verify"]["verdict"], "ok");
        assert_eq!(val["verify"]["methods_checked"], expected_methods_with_body);
        assert!(
            val["verify"]["instructions_decoded"]
                .as_u64()
                .expect("instructions_decoded")
                >= 25
        );
        assert_eq!(val["counts"]["classes"], expected_classes);
        assert_eq!(val["counts"]["external_classes"], expected_ext_classes);
        assert_eq!(val["counts"]["methods"], expected_methods);
        assert_eq!(
            val["counts"]["methods_with_body"],
            expected_methods_with_body
        );
        assert_eq!(val["counts"]["fields"], expected_fields);
    }

    // Single-module OpenHarmony `.hap` carrying only `ets/modules_static.abc` via `StoredZipBuilder`.
    let static_abc = synth_static_arkts_core_abc(V0_1_0_7);
    let static_hap = static_only_hap("entry", &static_abc);
    let static_hap_path = dir.join("static_only.hap");
    std::fs::write(&static_hap_path, &static_hap).expect("write static_only.hap");

    let hap_out = run_erek_ok(&[
        "info",
        "--verify",
        "--json",
        static_hap_path.to_str().expect("utf8"),
    ]);
    let hap_val: serde_json::Value =
        serde_json::from_slice(&hap_out.stdout).expect("parse static hap info json");
    assert_eq!(hap_val["module"], "entry");
    assert!(
        hap_val["provenance"]
            .as_str()
            .is_some_and(|p| p.ends_with("static_only.hap::ets/modules_static.abc")),
        "provenance={}",
        hap_val["provenance"]
    );
    assert_eq!(hap_val["file_type"], "static");
    assert_eq!(hap_val["format_version"], "0.1.0.7");
    assert_eq!(hap_val["verify"]["verdict"], "ok");
    assert_eq!(hap_val["counts"]["methods"], 13);
    assert_eq!(hap_val["counts"]["fields"], 5);

    // Hybrid `.hap` carrying both `ets/modules.abc` and `ets/modules_static.abc`.
    let dyn_abc = synth_dynamic_arkts_abc();
    let hybrid_hap = hybrid_arkts_hap("entry", &dyn_abc, &static_abc);
    let hybrid_hap_path = dir.join("hybrid_arkts.hap");
    std::fs::write(&hybrid_hap_path, &hybrid_hap).expect("write hybrid_arkts.hap");

    let ambig = run_argv(&["erek", "info", hybrid_hap_path.to_str().expect("utf8")])
        .expect_err("hybrid .hap without --module/--all must require disambiguation");
    assert_eq!(ambig.exit_code(), 1);
    assert!(
        ambig.to_string().contains("entry, entry__modules_static"),
        "{ambig}"
    );

    let hyb_out = run_erek_ok(&[
        "info",
        "--all",
        "--verify",
        "--json",
        hybrid_hap_path.to_str().expect("utf8"),
    ]);
    let hyb_arr: serde_json::Value =
        serde_json::from_slice(&hyb_out.stdout).expect("parse hybrid info json array");
    let arr = hyb_arr.as_array().expect("2-element array");
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["module"], "entry");
    assert_eq!(arr[0]["file_type"], "dynamic");
    assert_eq!(arr[0]["verify"]["verdict"], "ok");
    assert_eq!(arr[1]["module"], "entry__modules_static");
    assert_eq!(arr[1]["file_type"], "static");
    assert_eq!(arr[1]["format_version"], "0.1.0.7");
    assert_eq!(arr[1]["verify"]["verdict"], "ok");
}

// ── 2. `erek dis` static pandasm `.language eTS` emission ───────────────────

#[test]
fn dis_emits_clean_static_ets_pandasm_for_v0_1_0_7_v0_0_0_6_and_static_hap() {
    let dir = tempdir("dis-static");

    for (ver, tag) in [(V0_1_0_7, "0_1_0_7"), (V0_0_0_6, "0_0_0_6")] {
        let abc = synth_static_arkts_core_abc(ver);
        let abc_path = dir.join(format!("mod_{tag}.abc"));
        let pa_path = dir.join(format!("mod_{tag}.pa"));
        std::fs::write(&abc_path, &abc).expect("write static .abc");

        run_argv(&[
            "erek",
            "dis",
            abc_path.to_str().expect("utf8"),
            "-o",
            pa_path.to_str().expect("utf8"),
        ])
        .expect("erek_cli::run dis -o");

        let file_pa = std::fs::read_to_string(&pa_path).expect("read emitted .pa");
        let stdout_out = run_erek_ok(&["dis", abc_path.to_str().expect("utf8")]);
        assert!(stdout_out.stderr.is_empty());
        let stdout_pa = String::from_utf8(stdout_out.stdout).expect("utf8 .pa");
        assert_eq!(file_pa, stdout_pa, "N20 file vs stdout .pa parity ({tag})");

        for needle in [
            ".language eTS",
            ".record com.example.model.Measurable",
            ".record com.example.model.MetricItem",
            "com.example.service.ETSGLOBAL.evaluateItem",
            "com.example.service.ETSGLOBAL.awaitLabel",
            "initobj.short",
            "ets.async.dispatch",
            "return.void",
        ] {
            assert!(
                file_pa.contains(needle),
                "missing {needle:?} in static .pa ({tag}):\n{file_pa}"
            );
        }
    }

    // `erek dis` directly on a single-module static `.hap` (`ets/modules_static.abc`).
    let hap_bytes = static_only_hap("entry", &synth_static_arkts_core_abc(V0_1_0_7));
    let hap_path = dir.join("entry_static.hap");
    std::fs::write(&hap_path, &hap_bytes).expect("write entry_static.hap");
    let hap_dis = run_erek_ok(&["dis", hap_path.to_str().expect("utf8")]);
    let hap_pa = String::from_utf8(hap_dis.stdout).expect("utf8 hap .pa");
    assert!(
        hap_pa.contains("# source binary: modules_static.abc"),
        "{hap_pa}"
    );
    assert!(hap_pa.contains(".language eTS"), "{hap_pa}");
}

// ── 3. `erek decompile` baseline typed ArkTS 1.2 (`0.1.0.7` & `0.0.0.6`) ────

#[test]
fn decompile_emits_typed_arkts_1_2_oop_try_catch_arrow_and_async_await() {
    let dir = tempdir("decompile-baseline");

    for (ver, tag) in [(V0_1_0_7, "0_1_0_7"), (V0_0_0_6, "0_0_0_6")] {
        let abc = synth_static_arkts_core_abc(ver);
        let mods = input::load_bytes(&abc, "service.abc", ModuleSelection::Single)
            .expect("load static .abc");
        let lib_dec =
            decompile::decompile(&mods[0], DecompileOptions::default()).expect("library decompile");
        assert!(
            lib_dec.stats.fallback_comments.is_empty(),
            "expected 0 fallback comments ({tag}), got {:?}:\n{}",
            lib_dec.stats.fallback_comments,
            lib_dec.text
        );

        let abc_path = dir.join(format!("service_{tag}.abc"));
        let out_ets = dir.join(format!("service_{tag}.ets"));
        std::fs::write(&abc_path, &abc).expect("write static .abc");

        run_argv(&[
            "erek",
            "decompile",
            abc_path.to_str().expect("utf8"),
            "-o",
            out_ets.to_str().expect("utf8"),
        ])
        .expect("erek_cli::run decompile -o");

        let file_text = std::fs::read_to_string(&out_ets).expect("read .ets");
        let bin_out = run_erek_ok(&["decompile", abc_path.to_str().expect("utf8")]);
        assert!(bin_out.stderr.is_empty());
        let stdout_text = String::from_utf8(bin_out.stdout).expect("utf8 stdout");
        assert_eq!(
            file_text, lib_dec.text,
            "N20 CLI -o vs library parity ({tag})"
        );
        assert_eq!(
            stdout_text, lib_dec.text,
            "N20 CLI stdout vs library parity ({tag})"
        );

        // Verify all required baseline typed ArkTS 1.2 constructs:
        // 1) `interface` with typed abstract method
        assert!(
            file_text.contains("export interface Measurable {\n  measure(p1: int): int;\n}"),
            "missing typed interface ({tag}):\n{file_text}"
        );
        // 2) `abstract class` + `class ... extends ... implements ...` + typed fields & methods
        assert!(
            file_text.contains("export abstract class BaseEntity {")
                && file_text.contains("  protected id: int;")
                && file_text.contains("  abstract kindTag(): string;")
                && file_text.contains("  native nativeDigest(p1: int): int;"),
            "missing abstract/native BaseEntity members ({tag}):\n{file_text}"
        );
        assert!(
            file_text.contains(
                "export final class MetricItem extends BaseEntity implements Measurable {"
            ) && file_text.contains("  private weight: int;")
                && file_text.contains("  readonly label: string = \"metric\";")
                && file_text.contains("  constructor(id: int, weight: int) {\n    super(id);\n    this.weight = weight;\n  }")
                && file_text.contains("  measure(scale: int): int {")
                && file_text.contains("  kindTag(): string {"),
            "missing typed MetricItem hierarchy/fields/methods ({tag}):\n{file_text}"
        );
        // 3) `new Cls(...)`
        assert!(
            file_text.contains("new MetricItem(id, weight)"),
            "missing `new MetricItem(id, weight)` ({tag}):\n{file_text}"
        );
        // 4) Typed `catch (e: TaskFailure)`
        assert!(
            file_text.contains("} catch (e: TaskFailure) {\n    return e.code;\n  }"),
            "missing typed `catch (e: TaskFailure)` ({tag}):\n{file_text}"
        );
        // 5) Folded `ets2panda` closure-class arrow `(x: int): int => ...` with carrier suppressed
        assert!(
            !file_text.contains("LambdaObject"),
            "synthetic LambdaObject closure carrier must be suppressed ({tag}):\n{file_text}"
        );
        assert!(
            file_text.contains("(x: int): int =>") && file_text.contains("return x * factor;"),
            "missing folded typed closure-class arrow ({tag}):\n{file_text}"
        );
        // 6) `async` / `await` coroutine recovery with internal `@Async` suppressed
        assert!(
            !file_text.contains("@Async"),
            "internal @Async runtime annotation must not leak ({tag}):\n{file_text}"
        );
        assert!(
            file_text
                .contains("export async function awaitLabel(task: Promise): Promise<string> {")
                && file_text.contains("await task"),
            "missing async/await coroutine output ({tag}):\n{file_text}"
        );
    }
}

// ── 4. `erek decompile --arkui` on static `@Entry @ComponentV2` ─────────────

#[test]
fn decompile_arkui_reconstructs_static_entry_component_v2_struct_and_suppresses_options() {
    let dir = tempdir("decompile-arkui-v2");

    for (ver, tag) in [(V0_1_0_7, "0_1_0_7"), (V0_0_0_6, "0_0_0_6")] {
        let abc = synth_static_arkui_v2_abc(ver);
        let hap = static_only_hap("entry", &abc);
        let hap_path = dir.join(format!("arkui_{tag}.hap"));
        let out_ets = dir.join(format!("arkui_{tag}.ets"));
        std::fs::write(&hap_path, &hap).expect("write static arkui .hap");

        run_argv(&[
            "erek",
            "decompile",
            "--arkui",
            hap_path.to_str().expect("utf8"),
            "-o",
            out_ets.to_str().expect("utf8"),
        ])
        .expect("erek_cli::run decompile --arkui");

        let text = std::fs::read_to_string(&out_ets).expect("read arkui .ets");
        let stdout_out = run_erek_ok(&["decompile", "--arkui", hap_path.to_str().expect("utf8")]);
        assert_eq!(String::from_utf8(stdout_out.stdout).expect("utf8"), text);

        // `@Entry` + `@ComponentV2` `struct CounterPage` with `@Local` and `build()`.
        assert!(
            text.contains("@Entry\n@ComponentV2\nexport struct CounterPage {"),
            "missing @Entry + @ComponentV2 struct header ({tag}):\n{text}"
        );
        assert!(
            text.contains("  @Local count: int = 0;"),
            "missing unwrapped @Local count: int = 0 ({tag}):\n{text}"
        );
        assert!(
            text.contains("  build() {\n    Column.create();")
                && text.contains("this.count")
                && text.contains("+ 1")
                && text.contains("    Column.pop();\n  }"),
            "missing folded `build()` body ({tag}):\n{text}"
        );
        assert!(
            text.contains(
                "  formatCount(prefix: string, step: int): string {\n    return prefix;\n  }"
            ),
            "missing non-synthetic heterogeneous user method formatCount(prefix: string, step: int): string ({tag}):\n{text}"
        );
        assert!(
            text.contains("@ComponentV2\nexport struct HeaderBadge {")
                && text.contains("  @Param title: string = \"ArkTS 1.2\";"),
            "missing sibling @ComponentV2 struct HeaderBadge ({tag}):\n{text}"
        );

        // `__Options_*` companion interfaces and synthetic struct plumbing must be suppressed.
        for forbidden in [
            "__Options_CounterPage",
            "__Options_HeaderBadge",
            "__backing_",
            "__options_has_",
            "%%get-",
            "%%set-",
            "__initializeStruct",
            "__updateStruct",
            "__toRecord",
            "rerender(",
            "_build(",
            "build():",
        ] {
            assert!(
                !text.contains(forbidden),
                "forbidden synthetic plumbing {forbidden:?} leaked ({tag}):\n{text}"
            );
        }
    }
}

// ── 5. `--split-modules`, `--all` (hybrid `.hap` & `.app`), and `--forensic` ──

#[test]
fn decompile_split_modules_writes_ets_packages_with_zero_fallback_comments() {
    let dir = tempdir("decompile-split-static");

    // 5a. Baseline multi-package static `.abc` -> `--split-modules -o <dir>`
    let core_abc = synth_static_arkts_core_abc(V0_1_0_7);
    let core_mods =
        input::load_bytes(&core_abc, "core.abc", ModuleSelection::Single).expect("load core.abc");
    let split_mem =
        decompile::decompile_split(&core_mods[0], DecompileOptions::default()).expect("split mem");
    assert!(
        split_mem.stats.fallback_comments.is_empty(),
        "expected 0 fallback comments, got {:?}",
        split_mem.stats.fallback_comments
    );

    let core_path = dir.join("core.abc");
    let core_out = dir.join("split_core");
    std::fs::write(&core_path, &core_abc).expect("write core.abc");
    run_argv(&[
        "erek",
        "decompile",
        "--split-modules",
        core_path.to_str().expect("utf8"),
        "-o",
        core_out.to_str().expect("utf8"),
    ])
    .expect("decompile --split-modules core.abc");

    let core_files = collect_rel_files_sorted(&core_out);
    assert_eq!(
        core_files,
        vec![
            "com/example/model.ets".to_string(),
            "com/example/service.ets".to_string(),
        ]
    );
    let model_ets =
        std::fs::read_to_string(core_out.join("com/example/model.ets")).expect("read model.ets");
    let service_ets = std::fs::read_to_string(core_out.join("com/example/service.ets"))
        .expect("read service.ets");
    assert!(model_ets.contains("export interface Measurable {"));
    assert!(
        model_ets
            .contains("export final class MetricItem extends BaseEntity implements Measurable {")
    );
    assert!(service_ets.contains("import { MetricItem, TaskFailure } from \"./model\";"));
    assert!(service_ets.contains("export function evaluateItem("));
    assert!(service_ets.contains("export async function awaitLabel("));
    for ftxt in [&model_ets, &service_ets] {
        assert!(
            !ftxt.contains("/* EREK:"),
            "unexpected fallback comment:\n{ftxt}"
        );
        assert!(
            !ftxt.contains("/* fallback"),
            "unexpected fallback comment:\n{ftxt}"
        );
    }

    // 5b. Multi-package static ArkUI V2 `.hap` -> `--arkui --split-modules -o <dir>`
    let arkui_hap = static_only_hap("entry", &synth_static_arkui_v2_abc(V0_0_0_6));
    let arkui_hap_path = dir.join("arkui_v0006.hap");
    let arkui_out = dir.join("split_arkui");
    std::fs::write(&arkui_hap_path, &arkui_hap).expect("write arkui_v0006.hap");

    run_erek_ok(&[
        "decompile",
        "--arkui",
        "--split-modules",
        arkui_hap_path.to_str().expect("utf8"),
        "-o",
        arkui_out.to_str().expect("utf8"),
    ]);

    let arkui_files = collect_rel_files_sorted(&arkui_out);
    assert_eq!(
        arkui_files,
        vec![
            "com/example/components.ets".to_string(),
            "com/example/pages.ets".to_string(),
        ]
    );
    let pages_ets =
        std::fs::read_to_string(arkui_out.join("com/example/pages.ets")).expect("read pages.ets");
    let comps_ets = std::fs::read_to_string(arkui_out.join("com/example/components.ets"))
        .expect("read components.ets");
    assert!(
        pages_ets.contains("import { HeaderBadge } from \"./components\";"),
        "{pages_ets}"
    );
    assert!(
        pages_ets.contains("@Entry\n@ComponentV2\nexport struct CounterPage {"),
        "{pages_ets}"
    );
    assert!(!pages_ets.contains("__Options_"), "{pages_ets}");
    assert!(
        comps_ets.contains("@ComponentV2\nexport struct HeaderBadge {"),
        "{comps_ets}"
    );
    assert!(!comps_ets.contains("__Options_"), "{comps_ets}");
}

#[test]
fn decompile_all_writes_js_for_dynamic_and_ets_for_static_in_hybrid_hap_and_app() {
    let dir = tempdir("decompile-all-hybrid");
    let dyn_abc = synth_dynamic_arkts_abc();
    let static_abc = synth_static_arkts_core_abc(V0_1_0_7);

    // 1) Hybrid `.hap` (`ets/modules.abc` + `ets/modules_static.abc`)
    let hybrid_hap = hybrid_arkts_hap("entry", &dyn_abc, &static_abc);
    let hybrid_path = dir.join("hybrid.hap");
    let hybrid_out = dir.join("out_hybrid");
    std::fs::write(&hybrid_path, &hybrid_hap).expect("write hybrid.hap");

    let cli_res = run_erek_ok(&[
        "decompile",
        "--all",
        hybrid_path.to_str().expect("utf8"),
        "-o",
        hybrid_out.to_str().expect("utf8"),
    ]);
    let summary = String::from_utf8(cli_res.stdout).expect("utf8 summary");
    assert!(summary.contains("entry.js"), "{summary}");
    assert!(summary.contains("entry__modules_static.ets"), "{summary}");

    assert_eq!(
        collect_rel_files_sorted(&hybrid_out),
        vec![
            "entry.js".to_string(),
            "entry__modules_static.ets".to_string(),
        ]
    );
    let dyn_js = std::fs::read_to_string(hybrid_out.join("entry.js")).expect("read entry.js");
    let static_ets = std::fs::read_to_string(hybrid_out.join("entry__modules_static.ets"))
        .expect("read entry__modules_static.ets");
    assert!(
        dyn_js.contains("function func_main_0(") && dyn_js.contains("77"),
        "{dyn_js}"
    );
    assert!(
        static_ets
            .contains("export final class MetricItem extends BaseEntity implements Measurable {"),
        "{static_ets}"
    );

    // 2) Multi-module `.app` carrying one dynamic `.hap` and one static `.hap` (`0.0.0.6`)
    let app_bytes = common::app(&[
        ("dyn_feature.hap", common::hap("dyn_feature", &dyn_abc)),
        (
            "static_feature.hap",
            static_only_hap("static_feature", &synth_static_arkts_core_abc(V0_0_0_6)),
        ),
    ]);
    let app_path = dir.join("mixed.app");
    let app_out = dir.join("out_app");
    std::fs::write(&app_path, &app_bytes).expect("write mixed.app");

    run_argv(&[
        "erek",
        "decompile",
        "--all",
        app_path.to_str().expect("utf8"),
        "-o",
        app_out.to_str().expect("utf8"),
    ])
    .expect("erek_cli::run decompile --all mixed.app");

    assert_eq!(
        collect_rel_files_sorted(&app_out),
        vec![
            "dyn_feature.js".to_string(),
            "static_feature.ets".to_string(),
        ]
    );
}

#[test]
fn decompile_forensic_preserves_local_abstract_interface_and_native_ani_declarations() {
    let dir = tempdir("decompile-forensic-static");
    let intact_abc = synth_static_arkts_core_abc(V0_1_0_7);

    // 1) Build a forensic static `.abc` combining:
    //    - local `AccessFlags::ABSTRACT` interface method (`IForensicContract.compute`)
    //    - local `AccessFlags::ABSTRACT` class method (`ForensicBase.describe`)
    //    - local `AccessFlags::NATIVE` ANI methods (`ForensicBase.nativeBind` & `ETSGLOBAL.aniInit`)
    //    - one genuinely damaged body (`ETSGLOBAL.corruptHelper` carrying truncated `0xf0` raw ISA)
    //    - corrupted Adler-32 header checksum (`bytes[8] ^= 0xff`)
    //    Strict `erek decompile` must exit `2`, whereas `erek --forensic decompile` must
    //    exit `0` with `warning:` on `stderr`, degrade ONLY `corruptHelper`, and preserve
    //    every `abstract` and `native` declaration!
    let damaged_abc = {
        let mut b = StaticAbcBuilder::with_version(V0_1_0_7);
        let obj_cls = b.add_external_class("Lstd/core/Object;");
        let str_cls = b.add_external_class(STATIC_ETS_STRING_CLASS_DESCRIPTOR);
        let iface_cls = b.add_class(
            "Lcom/example/forensic/IForensicContract;",
            AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
        );
        let base_cls = b.add_class(
            "Lcom/example/forensic/ForensicBase;",
            AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
        );
        b.class_set_super(base_cls, obj_cls);
        b.class_add_interface(base_cls, iface_cls);
        let glob_cls = b.add_class("Lcom/example/forensic/ETSGLOBAL;", AccessFlags::PUBLIC);
        b.add_exported_class(iface_cls);
        b.add_exported_class(base_cls);
        b.add_exported_class(glob_cls);

        let p_i32_0 = b.add_proto(StaticType::I32, &[]);
        let p_i32_i32 = b.add_proto(StaticType::I32, &[StaticType::I32]);
        let p_str_0 = b.add_proto(StaticType::Reference(str_cls), &[]);

        let _ = b.add_method(
            iface_cls,
            "compute",
            p_i32_i32,
            AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
        );
        let _ = b.add_method(
            base_cls,
            "describe",
            p_str_0,
            AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
        );
        let _ = b.add_method(
            base_cls,
            "nativeBind",
            p_i32_i32,
            AccessFlags::PUBLIC | AccessFlags::NATIVE,
        );
        let _ = b.add_method(
            glob_cls,
            "aniInit",
            p_i32_0,
            AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::NATIVE,
        );
        let m_healthy = b.add_method(
            glob_cls,
            "healthyPing",
            p_i32_0,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        b.method_set_body(
            m_healthy,
            0,
            0,
            &[static_insn::Ldai::new(Imm(99)), S::Return],
        )
        .expect("encode healthyPing");

        let m_corrupt = b.add_method(
            glob_cls,
            "corruptHelper",
            p_i32_0,
            AccessFlags::PUBLIC | AccessFlags::STATIC,
        );
        b.method_set_raw_body(m_corrupt, 1, 0, vec![0xf0]);
        b.class_set_raw_source_lang(glob_cls, Some(0x7f));

        let mut raw = b.finalize().expect("finalize forensic static .abc");
        raw[8] ^= 0xFF;
        raw
    };
    let damaged_path = dir.join("damaged_static.abc");
    std::fs::write(&damaged_path, &damaged_abc).expect("write damaged_static.abc");

    let strict_out = run_erek(&["decompile", damaged_path.to_str().expect("utf8")]);
    assert_eq!(
        strict_out.status.code(),
        Some(2),
        "strict decompile on corrupt static .abc must exit 2"
    );
    assert!(strict_out.stdout.is_empty());

    // Subprocess `erek --forensic decompile` on damaged static `.abc`:
    let forensic_out = run_erek_ok(&[
        "--forensic",
        "decompile",
        damaged_path.to_str().expect("utf8"),
    ]);
    let stderr_txt = String::from_utf8(forensic_out.stderr).expect("utf8 forensic stderr");
    assert!(
        stderr_txt.contains("warning:"),
        "expected forensic warning on stderr, got: {stderr_txt:?}"
    );
    let damaged_ets = String::from_utf8(forensic_out.stdout).expect("utf8 forensic stdout");
    assert!(
        damaged_ets.contains("export interface IForensicContract {\n  compute(p1: int): int;\n}"),
        "interface ABSTRACT method vanished under --forensic:\n{damaged_ets}"
    );
    assert!(
        damaged_ets.contains("  abstract describe(): string;"),
        "abstract class method vanished under --forensic:\n{damaged_ets}"
    );
    assert!(
        damaged_ets.contains("  native nativeBind(p1: int): int;"),
        "class-level NATIVE ANI method vanished under --forensic:\n{damaged_ets}"
    );
    assert!(
        damaged_ets.contains("export native function aniInit(): int;"),
        "top-level NATIVE ANI function vanished under --forensic:\n{damaged_ets}"
    );
    assert!(
        damaged_ets.contains("export function healthyPing(): int {"),
        "healthy sibling method must survive forensic recovery:\n{damaged_ets}"
    );
    assert!(
        !damaged_ets.contains("corruptHelper"),
        "broken non-abstract/non-native method must degrade to omitted stub:\n{damaged_ets}"
    );

    // 2) In-process owned pipeline with `ExecContext { forensic: true }` on intact static `.abc`
    //    must match strict output byte-for-byte with zero spurious empty-body degradation.
    let strict_mods = input::load_bytes(&intact_abc, "intact_static.abc", ModuleSelection::Single)
        .expect("load intact");
    let strict_ets = decompile::decompile(&strict_mods[0], DecompileOptions::default())
        .expect("strict decompile")
        .text;
    let mut buf = Vec::new();
    decompile::decompile_owned_to_writer(
        strict_mods.into_iter().next().expect("1 module"),
        DecompileOptions::default(),
        &mut buf,
        ExecContext {
            forensic: true,
            timings: false,
        },
    )
    .expect("in-process forensic decompile");
    let intact_forensic_ets = String::from_utf8(buf).expect("utf8");
    assert_eq!(
        intact_forensic_ets, strict_ets,
        "--forensic on intact static .abc must preserve all ABSTRACT/NATIVE declarations byte-identically"
    );
    assert!(
        intact_forensic_ets.contains("export interface Measurable {\n  measure(p1: int): int;\n}")
            && intact_forensic_ets.contains("  abstract kindTag(): string;")
            && intact_forensic_ets.contains("  native nativeDigest(p1: int): int;")
            && intact_forensic_ets.contains("export native function aniRuntimeVersion(): int;"),
        "{intact_forensic_ets}"
    );
}

// ── 6. `erek rewrite` Phase-A read-only diagnostic & `erek analyze` ──────────

#[test]
fn rewrite_rejects_static_arkts_with_exit_code_2_and_phase_a_readonly_diagnostic() {
    let dir = tempdir("rewrite-static-readonly");

    for (ver, expected_ver) in [(V0_1_0_7, "0.1.0.7"), (V0_0_0_6, "0.0.0.6")] {
        let abc = synth_static_arkts_core_abc(ver);
        let in_path = dir.join(format!("static_{expected_ver}.abc"));
        let out_path = dir.join(format!("never_written_{expected_ver}.abc"));
        std::fs::write(&in_path, &abc).expect("write static .abc");

        let in_proc_err = run_argv(&[
            "erek",
            "rewrite",
            in_path.to_str().expect("utf8"),
            "-o",
            out_path.to_str().expect("utf8"),
        ])
        .expect_err("rewrite must reject Dialect::Static in Phase A");
        assert_eq!(in_proc_err.exit_code(), 2, "{in_proc_err}");
        let msg = in_proc_err.to_string();
        assert!(msg.contains("read-only"), "expected `read-only` in: {msg}");
        assert!(
            msg.contains("Dialect::Static"),
            "expected `Dialect::Static` in: {msg}"
        );
        assert!(
            msg.contains(expected_ver),
            "expected version {expected_ver} in: {msg}"
        );
        assert!(
            !out_path.exists(),
            "rejected static rewrite must never leave a partial output file"
        );

        let bin_out = run_erek(&[
            "rewrite",
            "--opt",
            "--check",
            in_path.to_str().expect("utf8"),
        ]);
        assert_eq!(bin_out.status.code(), Some(2));
        assert!(bin_out.stdout.is_empty());
        let stderr_txt = String::from_utf8_lossy(&bin_out.stderr);
        assert!(
            stderr_txt.contains("read-only") && stderr_txt.contains("Dialect::Static"),
            "stderr={stderr_txt}"
        );
    }

    // Also verify `erek analyze --callgraph --dominators --pta --json` succeeds cleanly on static `.hap`.
    let static_hap = static_only_hap("entry", &synth_static_arkts_core_abc(V0_1_0_7));
    let static_hap_path = dir.join("analyze_static.hap");
    std::fs::write(&static_hap_path, &static_hap).expect("write analyze_static.hap");

    let an_out = run_erek_ok(&[
        "analyze",
        "--callgraph",
        "--dominators",
        "--pta",
        "--json",
        static_hap_path.to_str().expect("utf8"),
    ]);
    let an_val: serde_json::Value =
        serde_json::from_slice(&an_out.stdout).expect("parse analyze json");
    assert_eq!(an_val["module"], "entry");
    assert_eq!(an_val["summary"]["functions"], 13);
    assert_eq!(an_val["summary"]["external_functions"], 1);
    assert_eq!(an_val["pta"]["alias_rung_used"], 2);
}
