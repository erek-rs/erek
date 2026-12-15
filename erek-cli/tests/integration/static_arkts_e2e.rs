//! End-to-end ArkTS 1.2 Static `.abc` (`0.0.0.6`–`0.1.0.7`) L1 CLI integration
//! tests across `info`, `dis`, `asm` (`.language eTS` `0.1.0.7` default &
//! `--version 0.0.0.6`), `decompile` (baseline typed ArkTS 1.2, `--arkui`,
//! `--split-modules`, `--all`, `--forensic`), `analyze` (`--callgraph`,
//! `--dominators`, `--pta`), `taint` (static-only `.hap` `--preset ohos`
//! lifecycle + polymorphic `CallVirt`, and hybrid 1.1 ↔ 1.2 `.hap` `--all
//! --link-modules`), and `rewrite` (`--opt`, `--check`, `--all`, `#66`, `#67`,
//! `#68`, `#137`).
//!
//! 100% synthetic programmatic fixtures via `erek::abc::StaticAbcBuilder`,
//! `erek::abc::Builder`, and `erek::pkg::StoredZipBuilder` — zero binary blobs,
//! zero recursion, bit-exact determinism (`N20`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use clap::Parser;
use erek::abc::builder::{CodeEntity, ModuleRecordDef};
use erek::abc::isa::{
    Bytecode, EncodedCode, EntityId, Imm, Reg, STATIC_ETS_CTOR_NAME,
    STATIC_ETS_STRING_CLASS_DESCRIPTOR, StaticBytecode as S, Version, static_insn,
};
use erek::abc::static_builder::{
    StaticAbcBuilder, StaticCatchDef, StaticFieldInit, StaticMethodDebugDef, StaticTryDef,
    StaticType,
};
use erek::abc::{AccessFlags, Builder, SourceLang, Type, isa};
use erek::pkg::StoredZipBuilder;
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
    zip.add_file("module.json", &manifest)
        .expect("add module.json");
    zip.add_file("ets/modules_static.abc", static_abc)
        .expect("add ets/modules_static.abc");
    zip.finish().expect("finish static .hap")
}

/// Build a hybrid OpenHarmony `.hap` with `StoredZipBuilder` carrying
/// `module.json`, `ets/modules.abc`, and `ets/modules_static.abc`.
fn hybrid_arkts_hap(module_name: &str, dyn_abc: &[u8], static_abc: &[u8]) -> Vec<u8> {
    let manifest = common::module_json(module_name);
    let mut zip = StoredZipBuilder::new();
    zip.add_file("module.json", &manifest)
        .expect("add module.json");
    zip.add_file("ets/modules_static.abc", static_abc)
        .expect("add ets/modules_static.abc");
    zip.add_file("ets/modules.abc", dyn_abc)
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
    let code = isa::encode(&[Bytecode::Ldai(Imm(77)), Bytecode::Return])
        .expect("encode dynamic body")
        .code;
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
/// - `try { ... } catch (e)` with `if (e instanceof TaskFailure)` + `else { throw e; }`
/// - `ets2panda` synthetic `LambdaObject-scale` closure class folded to `(x: int): int => ...`
/// - stackless coroutine `@Async` (`ets.async.*`) folded to `async` / `await` (`Promise<Any>`)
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
        // 4) Untyped `catch (e)` (`ESE33781`) with guarded `if (e instanceof TaskFailure)` + `else { throw e; }`
        assert!(
            file_text.contains(
                "} catch (e) {\n    if (e instanceof TaskFailure) {\n      return e.code;\n    } else {\n      throw e;\n    }\n  }"
            ),
            "missing ets2panda-valid untyped `catch (e)` + `if (e instanceof TaskFailure)` guard ({tag}):\n{file_text}"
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
        // 6) `async` / `await` coroutine recovery with erased `Promise` rendered as `Promise<Any>` (`ESE0170`) and internal `@Async` suppressed
        assert!(
            !file_text.contains("@Async"),
            "internal @Async runtime annotation must not leak ({tag}):\n{file_text}"
        );
        assert!(
            file_text.contains(
                "export async function awaitLabel(task: Promise<Any>): Promise<string> {"
            ) && file_text.contains("await task"),
            "missing async/await coroutine output with `Promise<Any>` ({tag}):\n{file_text}"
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

    // 3) Synthetic `__partial_*` carrier suppression vs `--forensic` retention (`EmitOptions::with_forensic`):
    //    default `erek decompile` (and `--split-modules`) suppresses `ets2panda` `__partial_*`
    //    classes so emitted `.ets` recompiles cleanly, whereas `erek --forensic decompile`
    //    retains `__partial_*` carriers for low-level forensic inspection.
    let partial_abc = {
        let mut b = StaticAbcBuilder::with_version(V0_1_0_7);
        let obj_cls = b.add_external_class("Lstd/core/Object;");
        let partial_obj_cls = b.add_external_class("Lstd/core/%%partial-Object;");
        let str_cls = b.add_external_class(STATIC_ETS_STRING_CLASS_DESCRIPTOR);

        let user_cls = b.add_class("Lcom/example/forensic/UserModel;", AccessFlags::PUBLIC);
        b.class_set_super(user_cls, obj_cls);
        let _ = b.add_field(
            user_cls,
            "name",
            StaticType::Reference(str_cls),
            AccessFlags::PUBLIC,
            None,
        );

        let partial_cls = b.add_class(
            "Lcom/example/forensic/__partial_UserModel;",
            AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
        );
        b.class_set_super(partial_cls, partial_obj_cls);
        let _ = b.add_field(
            partial_cls,
            "name",
            StaticType::Reference(str_cls),
            AccessFlags::PUBLIC,
            None,
        );

        b.add_exported_class(user_cls);
        b.add_exported_class(partial_cls);
        b.finalize()
            .expect("finalize static __partial_* forensic .abc")
    };
    let partial_path = dir.join("partial_carrier.abc");
    std::fs::write(&partial_path, &partial_abc).expect("write partial_carrier.abc");

    let default_partial_out = run_erek_ok(&["decompile", partial_path.to_str().expect("utf8")]);
    let default_partial_ets =
        String::from_utf8(default_partial_out.stdout).expect("utf8 default decompile");
    assert!(
        default_partial_ets.contains("export class UserModel {"),
        "UserModel must be emitted in default decompile:\n{default_partial_ets}"
    );
    assert!(
        !default_partial_ets.contains("__partial_UserModel"),
        "synthetic __partial_UserModel must be suppressed in default decompile:\n{default_partial_ets}"
    );

    let forensic_partial_out = run_erek_ok(&[
        "--forensic",
        "decompile",
        partial_path.to_str().expect("utf8"),
    ]);
    let forensic_partial_ets =
        String::from_utf8(forensic_partial_out.stdout).expect("utf8 forensic decompile");
    assert!(
        forensic_partial_ets.contains("export class UserModel {")
            && forensic_partial_ets.contains("__partial_UserModel"),
        "synthetic __partial_UserModel must be retained under `erek --forensic decompile`:\n{forensic_partial_ets}"
    );

    let split_default_dir = dir.join("split_partial_default");
    let split_forensic_dir = dir.join("split_partial_forensic");
    run_erek_ok(&[
        "decompile",
        "--split-modules",
        partial_path.to_str().expect("utf8"),
        "-o",
        split_default_dir.to_str().expect("utf8"),
    ]);
    run_erek_ok(&[
        "--forensic",
        "decompile",
        "--split-modules",
        partial_path.to_str().expect("utf8"),
        "-o",
        split_forensic_dir.to_str().expect("utf8"),
    ]);
    let split_default_ets =
        std::fs::read_to_string(split_default_dir.join("com/example/forensic.ets"))
            .expect("read split default forensic.ets");
    let split_forensic_ets =
        std::fs::read_to_string(split_forensic_dir.join("com/example/forensic.ets"))
            .expect("read split --forensic forensic.ets");
    assert!(
        !split_default_ets.contains("__partial_UserModel"),
        "default --split-modules must suppress __partial_UserModel:\n{split_default_ets}"
    );
    assert!(
        split_forensic_ets.contains("__partial_UserModel"),
        "--forensic --split-modules must retain __partial_UserModel:\n{split_forensic_ets}"
    );
}

// ── 6. Phase B (`#137`): `erek rewrite` & `erek asm` on Static ArkTS 1.2 (`0.0.0.6`–`0.1.0.7`) ──

/// Minimal static ArkTS 1.2 `.abc` (`computeAnswer(): int` computing `19 + 23`)
/// for verifying constant folding under `erek rewrite --opt --check`.
fn synth_foldable_static_arith_abc(version: Version) -> Vec<u8> {
    let mut b = StaticAbcBuilder::with_version(version);
    let glob_cls = b.add_class("Lcom/example/math/ETSGLOBAL;", AccessFlags::PUBLIC);
    b.add_exported_class(glob_cls);
    let p_i32_0 = b.add_proto(StaticType::I32, &[]);
    let m_compute = b.add_method(
        glob_cls,
        "computeAnswer",
        p_i32_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_compute,
        1,
        0,
        &[
            static_insn::Movi::new(Reg(0), Imm(19)),
            S::Ldai(Imm(23)),
            S::Add2(Reg(0)),
            S::Return,
        ],
    )
    .expect("encode computeAnswer");
    b.finalize()
        .expect("finalize foldable static arithmetic .abc")
}

#[test]
fn rewrite_static_arkts_core_and_foldable_arithmetic_across_0_1_0_7_and_0_0_0_6() {
    let dir = tempdir("rewrite-static-phase-b");

    for (ver, expected_ver) in [(V0_1_0_7, "0.1.0.7"), (V0_0_0_6, "0.0.0.6")] {
        let abc = synth_static_arkts_core_abc(ver);
        let in_path = dir.join(format!("static_in_{expected_ver}.abc"));
        let unopt_j1_path = dir.join(format!("static_unopt_j1_{expected_ver}.abc"));
        let unopt_j2_path = dir.join(format!("static_unopt_j2_{expected_ver}.abc"));
        let opt_j1_path = dir.join(format!("static_opt_j1_{expected_ver}.abc"));
        let opt_j2_path = dir.join(format!("static_opt_j2_{expected_ver}.abc"));
        std::fs::write(&in_path, &abc).expect("write input static .abc");

        // In-process `erek_cli::run` unoptimized `--check` + subprocess `-j 2` repeatability.
        run_argv(&[
            "erek",
            "-j",
            "1",
            "rewrite",
            "--check",
            in_path.to_str().expect("utf8"),
            "-o",
            unopt_j1_path.to_str().expect("utf8"),
        ])
        .expect("in-process rewrite --check on static .abc");

        let unopt_j2_out = run_erek_ok(&[
            "-j",
            "2",
            "rewrite",
            "--check",
            in_path.to_str().expect("utf8"),
            "-o",
            unopt_j2_path.to_str().expect("utf8"),
        ]);
        assert!(
            unopt_j2_out.stderr.is_empty(),
            "stderr={}",
            String::from_utf8_lossy(&unopt_j2_out.stderr)
        );
        let unopt_j1_bytes = std::fs::read(&unopt_j1_path).expect("read unopt j1 .abc");
        let unopt_j2_bytes = std::fs::read(&unopt_j2_path).expect("read unopt j2 .abc");
        assert_eq!(
            unopt_j1_bytes, unopt_j2_bytes,
            "N20 bit-exact unoptimized static rewrite determinism (-j 1 vs -j 2) on {expected_ver}"
        );

        // Optimized `--opt --check` across `-j 1`, `-j 2`, and raw binary `stdout` emission.
        let opt_j1_out = run_erek_ok(&[
            "-j",
            "1",
            "rewrite",
            "--opt",
            "--check",
            in_path.to_str().expect("utf8"),
            "-o",
            opt_j1_path.to_str().expect("utf8"),
        ]);
        let opt_j2_out = run_erek_ok(&[
            "-j",
            "2",
            "rewrite",
            "--opt",
            "--check",
            in_path.to_str().expect("utf8"),
            "-o",
            opt_j2_path.to_str().expect("utf8"),
        ]);
        let stdout_bin_out = run_erek_ok(&[
            "rewrite",
            "--opt",
            "--check",
            in_path.to_str().expect("utf8"),
        ]);
        assert!(opt_j1_out.stderr.is_empty());
        assert!(opt_j2_out.stderr.is_empty());
        assert!(stdout_bin_out.stderr.is_empty());

        let opt_j1_bytes = std::fs::read(&opt_j1_path).expect("read opt j1 .abc");
        let opt_j2_bytes = std::fs::read(&opt_j2_path).expect("read opt j2 .abc");
        assert_eq!(
            opt_j1_bytes, opt_j2_bytes,
            "N20 bit-exact optimized static rewrite determinism (-j 1 vs -j 2) on {expected_ver}"
        );
        assert_eq!(
            stdout_bin_out.stdout, opt_j1_bytes,
            "stdout binary emission must match -o file byte-for-byte on {expected_ver}"
        );

        // Verify both unoptimized and optimized rewritten static `.abc` pass
        // `erek info --verify --json`, `erek decompile`, and `erek analyze`.
        for (label, rewritten_path) in [("unopt", &unopt_j1_path), ("opt", &opt_j1_path)] {
            let info_out = run_erek_ok(&[
                "info",
                "--verify",
                "--json",
                rewritten_path.to_str().expect("utf8"),
            ]);
            assert!(info_out.stderr.is_empty());
            let info_val: serde_json::Value =
                serde_json::from_slice(&info_out.stdout).expect("parse rewritten info json");
            assert_eq!(info_val["file_type"], "static", "{label} {expected_ver}");
            assert_eq!(
                info_val["format_version"], expected_ver,
                "{label} {expected_ver}"
            );
            assert_eq!(
                info_val["verify"]["verdict"], "ok",
                "{label} {expected_ver}"
            );
            assert_eq!(info_val["counts"]["methods"], 13, "{label} {expected_ver}");
            assert_eq!(
                info_val["counts"]["methods_with_body"], 8,
                "{label} {expected_ver}"
            );
            assert_eq!(info_val["counts"]["fields"], 5, "{label} {expected_ver}");

            let dec_out = run_erek_ok(&["decompile", rewritten_path.to_str().expect("utf8")]);
            assert!(dec_out.stderr.is_empty());
            let dec_ets = String::from_utf8(dec_out.stdout).expect("utf8 decompiled .ets");
            for needle in [
                "interface Measurable",
                "abstract class BaseEntity",
                "class MetricItem",
                "evaluateItem",
                "awaitLabel",
                "TaskFailure",
            ] {
                assert!(
                    dec_ets.contains(needle),
                    "missing {needle:?} in {label} ({expected_ver}) decompiled output:\n{dec_ets}"
                );
            }

            let an_out = run_erek_ok(&[
                "analyze",
                "--callgraph",
                "--dominators",
                "--pta",
                "--json",
                rewritten_path.to_str().expect("utf8"),
            ]);
            assert!(an_out.stderr.is_empty());
            let an_val: serde_json::Value =
                serde_json::from_slice(&an_out.stdout).expect("parse rewritten analyze json");
            assert_eq!(an_val["summary"]["functions"], 13);
            assert_eq!(an_val["summary"]["external_functions"], 1);
            assert_eq!(an_val["pta"]["alias_rung_used"], 2);
            assert_eq!(an_val["summary"]["resolution"]["unknown"], 0);
        }

        // Foldable static arithmetic (`19 + 23` -> `42`): verify `--opt` folds
        // the constant, reduces decoded instruction count, and surfaces `42` in `erek decompile`.
        let arith_in = synth_foldable_static_arith_abc(ver);
        let arith_in_path = dir.join(format!("arith_in_{expected_ver}.abc"));
        let arith_opt_path = dir.join(format!("arith_opt_{expected_ver}.abc"));
        std::fs::write(&arith_in_path, &arith_in).expect("write arith_in .abc");

        let arith_in_info: serde_json::Value = serde_json::from_slice(
            &run_erek_ok(&[
                "info",
                "--verify",
                "--json",
                arith_in_path.to_str().expect("utf8"),
            ])
            .stdout,
        )
        .expect("parse arith_in info json");
        let in_insns = arith_in_info["verify"]["instructions_decoded"]
            .as_u64()
            .expect("arith_in instructions_decoded");
        assert_eq!(in_insns, 4);

        let arith_rw_out = run_erek_ok(&[
            "rewrite",
            "--opt",
            "--check",
            arith_in_path.to_str().expect("utf8"),
            "-o",
            arith_opt_path.to_str().expect("utf8"),
        ]);
        assert!(arith_rw_out.stderr.is_empty());
        let rw_summary = String::from_utf8(arith_rw_out.stdout).expect("utf8 rewrite summary");
        assert!(
            rw_summary.contains(", optimized"),
            "expected `, optimized` in summary: {rw_summary}"
        );

        let arith_opt_info: serde_json::Value = serde_json::from_slice(
            &run_erek_ok(&[
                "info",
                "--verify",
                "--json",
                arith_opt_path.to_str().expect("utf8"),
            ])
            .stdout,
        )
        .expect("parse arith_opt info json");
        assert_eq!(arith_opt_info["format_version"], expected_ver);
        assert_eq!(arith_opt_info["verify"]["verdict"], "ok");
        let opt_insns = arith_opt_info["verify"]["instructions_decoded"]
            .as_u64()
            .expect("arith_opt instructions_decoded");
        assert!(
            opt_insns < in_insns,
            "expected constant folding to reduce instructions ({in_insns} -> {opt_insns}) on {expected_ver}"
        );

        let arith_dec_out = run_erek_ok(&["decompile", arith_opt_path.to_str().expect("utf8")]);
        let arith_dec_ets = String::from_utf8(arith_dec_out.stdout).expect("utf8 arith decompile");
        assert!(
            arith_dec_ets.contains("return 42;"),
            "expected folded `return 42;` in decompiled static output ({expected_ver}):\n{arith_dec_ets}"
        );
        assert!(
            !arith_dec_ets.contains("19") && !arith_dec_ets.contains("23"),
            "unfolded operands 19/23 must not remain after `--opt` ({expected_ver}):\n{arith_dec_ets}"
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

#[test]
fn rewrite_all_opt_check_rewrites_hybrid_1_1_and_1_2_hap_deterministically() {
    let dir = tempdir("rewrite-hybrid-hap-phase-b");
    let dyn_abc = synth_dynamic_arkts_abc();
    let static_abc = synth_static_arkts_core_abc(V0_1_0_7);
    let hap_bytes = hybrid_arkts_hap("entry", &dyn_abc, &static_abc);
    let hap_path = dir.join("hybrid_11_12.hap");
    std::fs::write(&hap_path, &hap_bytes).expect("write hybrid_11_12.hap");

    // Undisambiguated multi-module hybrid `.hap` must fail with exit code 1 and write nothing.
    let missing_sel_out = dir.join("never_written_hybrid.abc");
    let undisamb = run_erek(&[
        "rewrite",
        hap_path.to_str().expect("utf8"),
        "-o",
        missing_sel_out.to_str().expect("utf8"),
    ]);
    assert_eq!(undisamb.status.code(), Some(1));
    assert!(!missing_sel_out.exists());

    // `--all --opt --check -o <out_dir>` rewrites both `entry.abc` (12.x dynamic)
    // and `entry__modules_static.abc` (0.1.0.7 static) deterministically (`-j 1` vs `-j 2`).
    let out_dir_j1 = dir.join("rewritten_j1");
    let out_dir_j2 = dir.join("rewritten_j2");
    let rw_j1 = run_erek_ok(&[
        "-j",
        "1",
        "rewrite",
        hap_path.to_str().expect("utf8"),
        "--all",
        "--opt",
        "--check",
        "-o",
        out_dir_j1.to_str().expect("utf8"),
    ]);
    let rw_j2 = run_erek_ok(&[
        "-j",
        "2",
        "rewrite",
        hap_path.to_str().expect("utf8"),
        "--all",
        "--opt",
        "--check",
        "-o",
        out_dir_j2.to_str().expect("utf8"),
    ]);
    assert!(rw_j1.stderr.is_empty());
    assert!(rw_j2.stderr.is_empty());

    assert_eq!(
        collect_rel_files_sorted(&out_dir_j1),
        vec![
            "entry.abc".to_string(),
            "entry__modules_static.abc".to_string()
        ]
    );
    let dyn_j1 = std::fs::read(out_dir_j1.join("entry.abc")).expect("read entry.abc j1");
    let dyn_j2 = std::fs::read(out_dir_j2.join("entry.abc")).expect("read entry.abc j2");
    let st_j1 = std::fs::read(out_dir_j1.join("entry__modules_static.abc"))
        .expect("read entry__modules_static.abc j1");
    let st_j2 = std::fs::read(out_dir_j2.join("entry__modules_static.abc"))
        .expect("read entry__modules_static.abc j2");
    assert_eq!(dyn_j1, dyn_j2, "N20 determinism on dynamic module");
    assert_eq!(st_j1, st_j2, "N20 determinism on static module");

    // Verify both emitted `.abc` containers pass `erek info --verify --json`.
    let dyn_info: serde_json::Value = serde_json::from_slice(
        &run_erek_ok(&[
            "info",
            "--verify",
            "--json",
            out_dir_j1.join("entry.abc").to_str().expect("utf8"),
        ])
        .stdout,
    )
    .expect("parse entry.abc info json");
    assert_eq!(dyn_info["file_type"], "dynamic");
    assert!(
        dyn_info["format_version"]
            .as_str()
            .is_some_and(|v| v.starts_with("12.")),
        "expected 12.x dynamic version, got {dyn_info}"
    );
    assert_eq!(dyn_info["verify"]["verdict"], "ok");

    let st_info: serde_json::Value = serde_json::from_slice(
        &run_erek_ok(&[
            "info",
            "--verify",
            "--json",
            out_dir_j1
                .join("entry__modules_static.abc")
                .to_str()
                .expect("utf8"),
        ])
        .stdout,
    )
    .expect("parse entry__modules_static.abc info json");
    assert_eq!(st_info["file_type"], "static");
    assert_eq!(st_info["format_version"], "0.1.0.7");
    assert_eq!(st_info["verify"]["verdict"], "ok");
    assert_eq!(st_info["counts"]["methods"], 13);
    assert_eq!(st_info["counts"]["methods_with_body"], 8);

    // Single-module selection `--module entry__modules_static` matches `--all` output byte-for-byte.
    let single_static_path = dir.join("single_selected_static.abc");
    run_erek_ok(&[
        "rewrite",
        hap_path.to_str().expect("utf8"),
        "--module",
        "entry__modules_static",
        "--opt",
        "--check",
        "-o",
        single_static_path.to_str().expect("utf8"),
    ]);
    assert_eq!(
        std::fs::read(&single_static_path).expect("read single_selected_static.abc"),
        st_j1
    );
}

#[test]
fn rewrite_rejects_pre_0_0_0_6_static_abc_and_hybrid_hap_atomically_with_exit_code_2() {
    let dir = tempdir("rewrite-reject-0-0-0-5");

    // 1. Minimal static `.abc` with version bytes `[12..16]` patched to `[0, 0, 0, 5]`,
    //    plus a full `64B`-header `0.0.0.5` static container built via `StaticAbcBuilder`.
    let mut min_b = StaticAbcBuilder::with_version(V0_1_0_7);
    let min_cls = min_b.add_class("Lpkg/ETSGLOBAL;", AccessFlags::PUBLIC);
    let min_proto = min_b.add_proto(StaticType::Void, &[]);
    let min_m = min_b.add_method(
        min_cls,
        "main",
        min_proto,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    min_b
        .method_set_body(min_m, 0, 0, &[S::ReturnVoid])
        .expect("encode minimal static main");
    let mut patched_v0005 = min_b.finalize().expect("finalize minimal static .abc");
    patched_v0005[12..16].copy_from_slice(&[0, 0, 0, 5]);

    let built_v0005 = synth_static_arkts_core_abc(Version::new(0, 0, 0, 5));

    for (tag, bad_abc) in [("patched", &patched_v0005), ("built", &built_v0005)] {
        let in_path = dir.join(format!("static_0_0_0_5_{tag}.abc"));
        let out_path = dir.join(format!("never_written_0_0_0_5_{tag}.abc"));
        std::fs::write(&in_path, bad_abc).expect("write 0.0.0.5 static .abc");

        let in_proc_err = run_argv(&[
            "erek",
            "rewrite",
            "--opt",
            "--check",
            in_path.to_str().expect("utf8"),
            "-o",
            out_path.to_str().expect("utf8"),
        ])
        .expect_err("0.0.0.5 static .abc must be rejected");
        assert_eq!(in_proc_err.exit_code(), 2, "{tag}: {in_proc_err}");
        let msg = in_proc_err.to_string();
        assert!(
            msg.contains("0.0.0.5") && msg.contains("0.0.0.6"),
            "{tag}: expected 0.0.0.5 and 0.0.0.6 in diagnostic: {msg}"
        );
        assert!(
            !out_path.exists(),
            "{tag}: rejected 0.0.0.5 rewrite must never create -o output file"
        );

        let bin_out = run_erek(&[
            "rewrite",
            in_path.to_str().expect("utf8"),
            "-o",
            out_path.to_str().expect("utf8"),
        ]);
        assert_eq!(bin_out.status.code(), Some(2));
        assert!(bin_out.stdout.is_empty());
        let stderr_txt = String::from_utf8_lossy(&bin_out.stderr);
        assert!(
            stderr_txt.contains("0.0.0.5") && stderr_txt.contains("0.0.0.6"),
            "{tag}: stderr={stderr_txt}"
        );
        assert!(!out_path.exists());

        // 2. Hybrid 1.1 + 1.2 `.hap` containing a `0.0.0.5` static module must fail
        //    atomically before creating `-o <out_dir>` or emitting `entry.abc`.
        let bad_hap = hybrid_arkts_hap("entry", &synth_dynamic_arkts_abc(), bad_abc);
        let bad_hap_path = dir.join(format!("hybrid_0_0_0_5_{tag}.hap"));
        let bad_out_dir = dir.join(format!("never_created_dir_{tag}"));
        std::fs::write(&bad_hap_path, &bad_hap).expect("write hybrid 0.0.0.5 .hap");

        let hap_out = run_erek(&[
            "rewrite",
            bad_hap_path.to_str().expect("utf8"),
            "--all",
            "--opt",
            "--check",
            "-o",
            bad_out_dir.to_str().expect("utf8"),
        ]);
        assert_eq!(hap_out.status.code(), Some(2));
        assert!(hap_out.stdout.is_empty());
        let hap_stderr = String::from_utf8_lossy(&hap_out.stderr);
        assert!(
            hap_stderr.contains("0.0.0.5") && hap_stderr.contains("0.0.0.6"),
            "{tag}: hybrid stderr={hap_stderr}"
        );
        assert!(
            !bad_out_dir.exists(),
            "{tag}: atomic preflight rejection must not create -o <out_dir>"
        );
    }
}

#[test]
fn dis_to_asm_check_roundtrips_static_arkts_pa_across_0_1_0_7_default_and_0_0_0_6() {
    let dir = tempdir("dis-asm-static-phase-b");
    let src_abc = synth_static_arkts_core_abc(V0_1_0_7);
    let src_abc_path = dir.join("src_0_1_0_7.abc");
    let pa_path = dir.join("disassembled_static.pa");
    std::fs::write(&src_abc_path, &src_abc).expect("write src_0_1_0_7.abc");

    // 1. Disassemble static `0.1.0.7` `.abc` to `.pa` via `erek dis`.
    let dis_out = run_erek_ok(&[
        "dis",
        src_abc_path.to_str().expect("utf8"),
        "-o",
        pa_path.to_str().expect("utf8"),
    ]);
    assert!(dis_out.stderr.is_empty());
    let pa_text = std::fs::read_to_string(&pa_path).expect("read disassembled .pa");
    assert!(
        pa_text.contains(".language eTS"),
        "expected `.language eTS` in static .pa:\n{pa_text}"
    );

    // 2. Re-assemble without `--version` (`0.1.0.7` auto-selected on `.language eTS`)
    //    and with explicit `--version 0.0.0.6`.
    let out_0107_path = dir.join("assembled_default_0_1_0_7.abc");
    let out_0006_path = dir.join("assembled_explicit_0_0_0_6.abc");

    run_argv(&[
        "erek",
        "asm",
        "--check",
        pa_path.to_str().expect("utf8"),
        "-o",
        out_0107_path.to_str().expect("utf8"),
    ])
    .expect("in-process erek asm --check default 0.1.0.7");

    let asm_stdout_0107 = run_erek_ok(&["asm", "--check", pa_path.to_str().expect("utf8")]);
    assert!(asm_stdout_0107.stderr.is_empty());
    assert_eq!(
        asm_stdout_0107.stdout,
        std::fs::read(&out_0107_path).expect("read out_0107.abc"),
        "N20 bit-exact stdout vs -o emission for `erek asm --check`"
    );

    let asm_0006_out = run_erek_ok(&[
        "asm",
        "--check",
        "--version",
        "0.0.0.6",
        pa_path.to_str().expect("utf8"),
        "-o",
        out_0006_path.to_str().expect("utf8"),
    ]);
    assert!(asm_0006_out.stderr.is_empty());

    for (expected_ver, assembled_path) in [("0.1.0.7", &out_0107_path), ("0.0.0.6", &out_0006_path)]
    {
        let info_out = run_erek_ok(&[
            "info",
            "--verify",
            "--json",
            assembled_path.to_str().expect("utf8"),
        ]);
        assert!(info_out.stderr.is_empty());
        let info_val: serde_json::Value =
            serde_json::from_slice(&info_out.stdout).expect("parse assembled info json");
        assert_eq!(info_val["file_type"], "static");
        assert_eq!(info_val["format_version"], expected_ver);
        assert_eq!(info_val["verify"]["verdict"], "ok");
        assert_eq!(info_val["counts"]["methods"], 13);
        assert_eq!(info_val["counts"]["methods_with_body"], 8);
        assert_eq!(info_val["counts"]["fields"], 5);

        let dec_out = run_erek_ok(&["decompile", assembled_path.to_str().expect("utf8")]);
        assert!(dec_out.stderr.is_empty());
        let dec_ets = String::from_utf8(dec_out.stdout).expect("utf8 assembled decompile");
        assert!(
            dec_ets.contains("class MetricItem") && dec_ets.contains("evaluateItem"),
            "decompile on assembled {expected_ver} .abc missing expected declarations:\n{dec_ets}"
        );
    }

    // 3. Passing a dynamic `.abc` version (`--version 12.0.6.0`) on a `.language eTS`
    //    static `.pa` must fail cleanly as a User error (exit code 1) and write no file.
    let bad_dyn_out = dir.join("never_written_12_0_6_0.abc");
    let in_proc_err = run_argv(&[
        "erek",
        "asm",
        "--check",
        "--version",
        "12.0.6.0",
        pa_path.to_str().expect("utf8"),
        "-o",
        bad_dyn_out.to_str().expect("utf8"),
    ])
    .expect_err("asm --version 12.0.6.0 on static .pa must fail");
    assert_eq!(in_proc_err.exit_code(), 1, "{in_proc_err}");
    assert!(!bad_dyn_out.exists());

    let bin_bad_ver = run_erek(&[
        "asm",
        "--version",
        "12.0.6.0",
        pa_path.to_str().expect("utf8"),
        "-o",
        bad_dyn_out.to_str().expect("utf8"),
    ]);
    assert_eq!(bin_bad_ver.status.code(), Some(1));
    assert!(bin_bad_ver.stdout.is_empty());
    let stderr_txt = String::from_utf8_lossy(&bin_bad_ver.stderr);
    assert!(
        stderr_txt.contains("12.0.6.0") && stderr_txt.contains(".language eTS"),
        "stderr={stderr_txt}"
    );
    assert!(
        !bad_dyn_out.exists(),
        "failed `erek asm --version 12.0.6.0` must not write an output file"
    );
}

// ── 7. Wave 3B (`#67`): Static `.hap` Taint, Hybrid 1.1 ↔ 1.2 `.hap` Taint & Static Call-Graph ──

/// Synthesize a static `0.1.0.7` `.abc` exercising:
/// - `EntryAbility` extending external `L@ohos/app/ability/UIAbility/UIAbility;`
///   with `<ctor>` and 1-arg `onCreate(want: Want)` flowing `want` into
///   `UIAbilityContext.startAbility(want)` via `--preset ohos` lifecycle harness;
/// - polymorphic `BaseSender` -> `HttpSender` + sibling `NoopSender` hierarchy
///   where `@kit.TelephonyKit` (`L@kit/TelephonyKit/sim;::getSimTelephoneNumber`)
///   flows through `new HttpSender(secret)` -> `ETSGLOBAL.dispatchSender(BaseSender)`
///   -> `CallVirt(BaseSender.send)` -> `@ohos.net.http.HttpRequest.request` sink,
///   while sibling `NoopSender.send` (`WebviewController.loadUrl`) has 0 false-positive hits.
fn synth_static_ohos_taint_abc() -> Vec<u8> {
    let mut b = StaticAbcBuilder::with_version(V0_1_0_7);

    // External runtime & OpenHarmony SDK classes
    let obj_cls = b.add_external_class("Lstd/core/Object;");
    let str_cls = b.add_external_class(STATIC_ETS_STRING_CLASS_DESCRIPTOR);
    let ui_ability_cls = b.add_external_class("L@ohos/app/ability/UIAbility/UIAbility;");
    let want_cls = b.add_external_class("L@ohos/app/ability/Want/Want;");
    let ui_ctx_cls = b.add_external_class("L@ohos/app/ability/common/UIAbilityContext;");
    let sim_cls = b.add_external_class("L@kit/TelephonyKit/sim;");
    let http_glob_cls = b.add_external_class("L@ohos/net/http/ETSGLOBAL;");
    let http_req_cls = b.add_external_class("L@ohos/net/http/HttpRequest;");
    let webview_cls = b.add_external_class("L@ohos/web/webview/WebviewController;");

    // Polymorphic sender hierarchy + static UIAbility + ETSGLOBAL
    let base_sender_cls = b.add_class(
        "Lcom/example/app/BaseSender;",
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );
    b.class_set_super(base_sender_cls, obj_cls);

    let http_sender_cls = b.add_class(
        "Lcom/example/app/HttpSender;",
        AccessFlags::PUBLIC | AccessFlags::FINAL,
    );
    b.class_set_super(http_sender_cls, base_sender_cls);

    let noop_sender_cls = b.add_class(
        "Lcom/example/app/NoopSender;",
        AccessFlags::PUBLIC | AccessFlags::FINAL,
    );
    b.class_set_super(noop_sender_cls, base_sender_cls);

    let entry_ability_cls = b.add_class("Lcom/example/app/EntryAbility;", AccessFlags::PUBLIC);
    b.class_set_super(entry_ability_cls, ui_ability_cls);

    let glob_cls = b.add_class("Lcom/example/app/ETSGLOBAL;", AccessFlags::PUBLIC);
    for exported in [
        base_sender_cls,
        http_sender_cls,
        noop_sender_cls,
        entry_ability_cls,
        glob_cls,
    ] {
        b.add_exported_class(exported);
    }

    // Fields
    let f_base_secret = b.add_field(
        base_sender_cls,
        "secret",
        StaticType::Reference(str_cls),
        AccessFlags::PROTECTED,
        None,
    );
    let f_noop_ctrl = b.add_field(
        noop_sender_cls,
        "ctrl",
        StaticType::Reference(webview_cls),
        AccessFlags::PRIVATE,
        None,
    );
    let f_ab_ctx = b.add_field(
        entry_ability_cls,
        "context",
        StaticType::Reference(ui_ctx_cls),
        AccessFlags::PUBLIC,
        None,
    );

    // Prototypes
    let p_void_0 = b.add_proto(StaticType::Void, &[]);
    let p_void_str = b.add_proto(StaticType::Void, &[StaticType::Reference(str_cls)]);
    let p_void_want = b.add_proto(StaticType::Void, &[StaticType::Reference(want_cls)]);
    let p_void_sender = b.add_proto(StaticType::Void, &[StaticType::Reference(base_sender_cls)]);
    let p_str_i32 = b.add_proto(StaticType::Reference(str_cls), &[StaticType::I32]);
    let p_http_0 = b.add_proto(StaticType::Reference(http_req_cls), &[]);

    // External runtime & SDK methods
    let m_obj_ctor = b.add_external_method(
        obj_cls,
        STATIC_ETS_CTOR_NAME,
        p_void_0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    let m_ui_ability_ctor = b.add_external_method(
        ui_ability_cls,
        STATIC_ETS_CTOR_NAME,
        p_void_0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    let m_start_ability =
        b.add_external_method(ui_ctx_cls, "startAbility", p_void_want, AccessFlags::PUBLIC);
    let m_get_sim_phone = b.add_external_method(
        sim_cls,
        "getSimTelephoneNumber",
        p_str_i32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let m_create_http = b.add_external_method(
        http_glob_cls,
        "createHttp",
        p_http_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let m_http_request =
        b.add_external_method(http_req_cls, "request", p_void_str, AccessFlags::PUBLIC);
    let m_webview_load_url =
        b.add_external_method(webview_cls, "loadUrl", p_void_str, AccessFlags::PUBLIC);

    // `BaseSender`: `<ctor>(secret: string)` + `abstract send(): void`
    let m_base_ctor = b.add_method(
        base_sender_cls,
        STATIC_ETS_CTOR_NAME,
        p_void_str,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(
        m_base_ctor,
        0,
        2,
        &[
            S::CallShort(m_obj_ctor.entity_id(), Reg(0), Reg(0)),
            S::StobjVObj(Reg(1), Reg(0), f_base_secret.entity_id()),
            S::ReturnVoid,
        ],
    )
    .expect("encode BaseSender.<ctor>");

    let m_base_send = b.add_method(
        base_sender_cls,
        "send",
        p_void_0,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );

    // `HttpSender extends BaseSender`: `<ctor>(secret: string)` + `send()` -> `HttpRequest.request`
    let m_http_ctor = b.add_method(
        http_sender_cls,
        STATIC_ETS_CTOR_NAME,
        p_void_str,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(
        m_http_ctor,
        0,
        2,
        &[
            S::CallShort(m_base_ctor.entity_id(), Reg(0), Reg(1)),
            S::ReturnVoid,
        ],
    )
    .expect("encode HttpSender.<ctor>");

    let m_http_send = b.add_method(http_sender_cls, "send", p_void_0, AccessFlags::PUBLIC);
    // num_vregs = 2 (`v0`, `v1`), num_args = 1 (`v2 = this`)
    b.method_set_body(
        m_http_send,
        2,
        1,
        &[
            S::LdobjVObj(Reg(0), Reg(2), f_base_secret.entity_id()),
            S::CallShort(m_create_http.entity_id(), Reg(0), Reg(0)),
            S::StaObj(Reg(1)),
            S::CallVirtShort(m_http_request.entity_id(), Reg(1), Reg(0)),
            S::ReturnVoid,
        ],
    )
    .expect("encode HttpSender.send");

    // Sibling negative control `NoopSender extends BaseSender`: never instantiated with tainted
    // `secret`, so its `WebviewController.loadUrl` call must produce 0 false-positive hits.
    let m_noop_ctor = b.add_method(
        noop_sender_cls,
        STATIC_ETS_CTOR_NAME,
        p_void_str,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(
        m_noop_ctor,
        0,
        2,
        &[
            S::CallShort(m_base_ctor.entity_id(), Reg(0), Reg(1)),
            S::ReturnVoid,
        ],
    )
    .expect("encode NoopSender.<ctor>");

    let m_noop_send = b.add_method(noop_sender_cls, "send", p_void_0, AccessFlags::PUBLIC);
    b.method_set_body(
        m_noop_send,
        2,
        1,
        &[
            S::LdobjVObj(Reg(0), Reg(2), f_base_secret.entity_id()),
            S::LdobjVObj(Reg(1), Reg(2), f_noop_ctrl.entity_id()),
            S::CallVirtShort(m_webview_load_url.entity_id(), Reg(1), Reg(0)),
            S::ReturnVoid,
        ],
    )
    .expect("encode NoopSender.send");

    // `ETSGLOBAL.dispatchSender(sender: BaseSender)` -> polymorphic `CallVirt(BaseSender.send)`
    let m_dispatch_sender = b.add_method(
        glob_cls,
        "dispatchSender",
        p_void_sender,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_dispatch_sender,
        0,
        1,
        &[
            S::CallVirtShort(m_base_send.entity_id(), Reg(0), Reg(0)),
            S::ReturnVoid,
        ],
    )
    .expect("encode ETSGLOBAL.dispatchSender");

    // `EntryAbility extends UIAbility`: `<ctor>()` + 1-arg `onCreate(want: Want)`
    let m_ab_ctor = b.add_method(
        entry_ability_cls,
        STATIC_ETS_CTOR_NAME,
        p_void_0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(
        m_ab_ctor,
        0,
        1,
        &[
            S::CallShort(m_ui_ability_ctor.entity_id(), Reg(0), Reg(0)),
            S::ReturnVoid,
        ],
    )
    .expect("encode EntryAbility.<ctor>");

    let m_on_create = b.add_method(
        entry_ability_cls,
        "onCreate",
        p_void_want,
        AccessFlags::PUBLIC,
    );
    let pn_want = b.intern_string("want");
    b.method_set_debug_info(
        m_on_create,
        StaticMethodDebugDef {
            line_start: 20,
            param_names: vec![pn_want],
            ..StaticMethodDebugDef::default()
        },
    );
    // num_vregs = 2 (`v0`, `v1`), num_args = 2 (`v2 = this`, `v3 = want`)
    b.method_set_body(
        m_on_create,
        2,
        2,
        &[
            // 1) Lifecycle `want` -> `this.context.startAbility(want)`
            S::LdobjVObj(Reg(0), Reg(2), f_ab_ctx.entity_id()),
            S::CallVirtShort(m_start_ability.entity_id(), Reg(0), Reg(3)),
            // 2) `@kit.TelephonyKit` source -> `new HttpSender(secret)` -> `CallVirt(BaseSender.send)`
            static_insn::Movi::new(Reg(0), Imm(0)),
            S::CallShort(m_get_sim_phone.entity_id(), Reg(0), Reg(0)),
            S::StaObj(Reg(0)),
            S::InitobjShort(m_http_ctor.entity_id(), Reg(0), Reg(0)),
            S::StaObj(Reg(1)),
            S::CallShort(m_dispatch_sender.entity_id(), Reg(1), Reg(0)),
            S::ReturnVoid,
        ],
    )
    .expect("encode EntryAbility.onCreate");

    b.finalize()
        .expect("finalize static OHOS taint .abc (0.1.0.7)")
}

#[test]
fn taint_preset_ohos_analyzes_static_only_hap_lifecycle_and_polymorphic_callvirt() {
    let dir = tempdir("taint-static-ohos-hap");
    let static_abc = synth_static_ohos_taint_abc();
    let hap_bytes = static_only_hap("entry", &static_abc);
    let hap_path = dir.join("static_ohos.hap");
    std::fs::write(&hap_path, &hap_bytes).expect("write static_ohos.hap");

    let args = [
        "taint",
        hap_path.to_str().expect("utf8"),
        "--preset",
        "ohos",
        "--json",
    ];
    let out1 = run_erek_ok(&args);
    let out2 = run_erek_ok(&args);
    assert!(out1.stderr.is_empty(), "stderr={:?}", out1.stderr);
    assert_eq!(
        out1.stdout, out2.stdout,
        "N20 bit-exact deterministic JSON output across repeated runs"
    );

    let rep1: serde_json::Value =
        serde_json::from_slice(&out1.stdout).expect("parse static taint json");
    let rep2: serde_json::Value =
        serde_json::from_slice(&out2.stdout).expect("parse repeated static taint json");
    assert_eq!(rep1, rep2);
    assert_eq!(rep1["module"], "entry");
    assert_eq!(rep1["config"]["ohos_lifecycle"], true);

    let hits = rep1["hits"].as_array().expect("hits array");
    // Expected hit 1: `EntryAbility.onCreate(want)` -> `UIAbilityContext.startAbility`
    let start_ability_hit = hits
        .iter()
        .find(|h| {
            h["sink"]
                .as_str()
                .is_some_and(|s| s.contains("startAbility"))
        })
        .unwrap_or_else(|| {
            panic!("missing UIAbilityContext.startAbility lifecycle hit in: {rep1}")
        });
    assert!(
        !start_ability_hit["path"]
            .as_array()
            .expect("startAbility path")
            .is_empty(),
        "expected non-empty witness path for lifecycle startAbility hit: {start_ability_hit}"
    );

    // Expected hit 2: `@kit.TelephonyKit` -> `new HttpSender(secret)` -> `CallVirt(BaseSender.send)` -> `HttpRequest.request`
    let http_hit = hits
        .iter()
        .find(|h| {
            h["sink"]
                .as_str()
                .is_some_and(|s| s.contains("net.http") && s.contains("request"))
        })
        .unwrap_or_else(|| {
            panic!("missing @ohos.net.http.HttpRequest.request polymorphic CallVirt hit in: {rep1}")
        });
    assert!(
        !http_hit["path"]
            .as_array()
            .expect("http.request path")
            .is_empty(),
        "expected non-empty witness path for HttpSender.send hit: {http_hit}"
    );

    // Sibling negative control (`NoopSender.send` -> `WebviewController.loadUrl`) must have 0 hits.
    assert!(
        !hits.iter().any(|h| {
            h["sink"]
                .as_str()
                .is_some_and(|s| s.contains("loadUrl") || s.contains("WebviewController"))
        }),
        "sibling NoopSender must produce 0 false-positive hits, got: {hits:?}"
    );

    // Control check: disabling `ohos_lifecycle = false` drops ONLY the `EntryAbility.onCreate(want)`
    // lifecycle hit while preserving `@kit.TelephonyKit` -> `HttpSender` -> `HttpRequest.request`.
    let no_lh_cfg_path = dir.join("no_lifecycle.toml");
    std::fs::write(
        &no_lh_cfg_path,
        "preset = \"ohos\"\nohos_lifecycle = false\n",
    )
    .expect("write no_lifecycle.toml");
    let no_lh_out = run_erek_ok(&[
        "taint",
        hap_path.to_str().expect("utf8"),
        "--config",
        no_lh_cfg_path.to_str().expect("utf8"),
        "--json",
    ]);
    let no_lh_rep: serde_json::Value =
        serde_json::from_slice(&no_lh_out.stdout).expect("parse no-lifecycle taint json");
    let no_lh_hits = no_lh_rep["hits"].as_array().expect("no-lifecycle hits");
    assert!(
        !no_lh_hits.iter().any(|h| {
            h["sink"]
                .as_str()
                .is_some_and(|s| s.contains("startAbility"))
        }),
        "EntryAbility.onCreate(want) -> startAbility must require ohos_lifecycle harness: {no_lh_rep}"
    );
    assert!(
        no_lh_hits.iter().any(|h| {
            h["sink"]
                .as_str()
                .is_some_and(|s| s.contains("net.http") && s.contains("request"))
        }),
        "SDK source -> HttpSender CallVirt hit must persist without lifecycle harness: {no_lh_rep}"
    );
}

/// Synthesize dynamic `ets/modules.abc` (`12.x`) containing two ESM module records:
/// - `Ldyn_provider;` exporting `readDynamicSecret()` calling `__erek_dyn_source__()`
/// - `Ldyn_sink;` exporting `forwardToJsSink(x)` calling `__erek_dyn_sink__(x)`
fn synth_hybrid_dynamic_interop_abc() -> Vec<u8> {
    let mut b = Builder::new();
    b.set_api(12, "");
    let proto = b.create_proto(Type::Void, &[]);
    let placeholder = EntityId(u16::MAX as u32);

    // 1. ESM module `Ldyn_provider;` exporting `readDynamicSecret` in slot 0
    let prov_cls = b.add_class("Ldyn_provider;");
    b.class_set_source_lang(prov_cls, SourceLang::EcmaScript);
    let prov_mod_field = b.class_add_field(
        prov_cls,
        "moduleRecordIdx",
        Type::U32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let s_read_secret = b.add_string("readDynamicSecret");
    let prov_lit = b.add_literal_array("dyn_provider_mod");
    b.literal_array_add_module_data(
        prov_lit,
        &[],
        &[ModuleRecordDef::LocalExport {
            local_name: s_read_secret,
            export_name: s_read_secret,
        }],
    )
    .expect("dyn_provider module data");
    b.field_set_value_literalarray(prov_mod_field, prov_lit)
        .expect("bind dyn_provider moduleRecordIdx");

    let EncodedCode {
        code: read_code,
        inst_offsets: read_offsets,
    } = isa::encode(&[
        Bytecode::Tryldglobalbyname(Imm(0), placeholder), // 0: acc = __erek_dyn_source__
        Bytecode::Callarg0(Imm(1)),                       // 1: acc = __erek_dyn_source__()
        Bytecode::Return,                                 // 2: return acc
    ])
    .expect("encode readDynamicSecret");
    let m_read_secret = b.class_add_method(
        prov_cls,
        "readDynamicSecret",
        proto,
        AccessFlags::STATIC,
        &read_code,
        2,
        3,
    );
    b.method_set_source_lang(m_read_secret, SourceLang::EcmaScript);
    let s_dyn_src = b.add_string("__erek_dyn_source__");
    b.relocate_code_id(
        m_read_secret,
        read_offsets[0],
        0,
        CodeEntity::String(s_dyn_src),
    )
    .expect("relocate __erek_dyn_source__");

    let EncodedCode {
        code: prov_main_code,
        inst_offsets: prov_main_offsets,
    } = isa::encode(&[
        Bytecode::Definefunc(Imm(0), placeholder, Imm(0)),
        Bytecode::Stmodulevar(Imm(0)),
        Bytecode::Returnundefined,
    ])
    .expect("encode Ldyn_provider;::func_main_0");
    let m_prov_main = b.class_add_method(
        prov_cls,
        "func_main_0",
        proto,
        AccessFlags::STATIC,
        &prov_main_code,
        2,
        3,
    );
    b.method_set_source_lang(m_prov_main, SourceLang::EcmaScript);
    b.relocate_code_id(
        m_prov_main,
        prov_main_offsets[0],
        0,
        CodeEntity::Method(m_read_secret),
    )
    .expect("relocate readDynamicSecret");

    // 2. ESM module `Ldyn_sink;` exporting `forwardToJsSink(x)` in slot 0
    let sink_cls = b.add_class("Ldyn_sink;");
    b.class_set_source_lang(sink_cls, SourceLang::EcmaScript);
    let sink_mod_field = b.class_add_field(
        sink_cls,
        "moduleRecordIdx",
        Type::U32,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let s_fwd = b.add_string("forwardToJsSink");
    let sink_lit = b.add_literal_array("dyn_sink_mod");
    b.literal_array_add_module_data(
        sink_lit,
        &[],
        &[ModuleRecordDef::LocalExport {
            local_name: s_fwd,
            export_name: s_fwd,
        }],
    )
    .expect("dyn_sink module data");
    b.field_set_value_literalarray(sink_mod_field, sink_lit)
        .expect("bind dyn_sink moduleRecordIdx");

    // `num_vregs = 2, num_args = 4` -> `Reg(5)` is explicit JS formal parameter 0 (`x`).
    let EncodedCode {
        code: fwd_code,
        inst_offsets: fwd_offsets,
    } = isa::encode(&[
        Bytecode::Tryldglobalbyname(Imm(0), placeholder), // 0: acc = __erek_dyn_sink__
        Bytecode::Callarg1(Imm(1), Reg(5)),               // 1: __erek_dyn_sink__(x)
        Bytecode::Returnundefined,                        // 2
    ])
    .expect("encode forwardToJsSink");
    let m_fwd = b.class_add_method(
        sink_cls,
        "forwardToJsSink",
        proto,
        AccessFlags::STATIC,
        &fwd_code,
        2,
        4,
    );
    b.method_set_source_lang(m_fwd, SourceLang::EcmaScript);
    let s_dyn_sink = b.add_string("__erek_dyn_sink__");
    b.relocate_code_id(m_fwd, fwd_offsets[0], 0, CodeEntity::String(s_dyn_sink))
        .expect("relocate __erek_dyn_sink__");

    let EncodedCode {
        code: sink_main_code,
        inst_offsets: sink_main_offsets,
    } = isa::encode(&[
        Bytecode::Definefunc(Imm(0), placeholder, Imm(1)),
        Bytecode::Stmodulevar(Imm(0)),
        Bytecode::Returnundefined,
    ])
    .expect("encode Ldyn_sink;::func_main_0");
    let m_sink_main = b.class_add_method(
        sink_cls,
        "func_main_0",
        proto,
        AccessFlags::STATIC,
        &sink_main_code,
        2,
        3,
    );
    b.method_set_source_lang(m_sink_main, SourceLang::EcmaScript);
    b.relocate_code_id(
        m_sink_main,
        sink_main_offsets[0],
        0,
        CodeEntity::Method(m_fwd),
    )
    .expect("relocate forwardToJsSink");

    b.deduplicate();
    b.finalize().expect("finalize hybrid dynamic .abc")
}

/// Synthesize static `ets/modules_static.abc` (`0.1.0.7`) pairing with
/// [`synth_hybrid_dynamic_interop_abc`]:
/// - **Dynamic 1.1 -> Static 1.2**: `ETSGLOBAL.bridgeFromDynamic()` calling
///   `std.interop.ESValue.load("./dyn_provider", null)` -> `NewArray` +
///   `std.interop.ESValue.invokeMethod(mod, "readDynamicSecret", arr)` ->
///   `std.interop.ESValue.toString(res)` -> `<native, static>`
///   `StaticAuditSink.sendToNativeSink(s)`.
/// - **Static 1.2 -> Dynamic 1.1**: `ETSGLOBAL.bridgeToDynamic()` calling
///   `<native, static>` `StaticTokenSource.readDeviceSecret()` ->
///   `std.interop.ESValue.wrapString(secret)` -> `NewArray` + `StarrObj(0)` ->
///   `std.interop.ESValue.load("./dyn_sink", null)` ->
///   `std.interop.ESValue.invokeMethod(mod, "forwardToJsSink", arr)`.
fn synth_hybrid_static_interop_abc() -> Vec<u8> {
    let mut b = StaticAbcBuilder::with_version(V0_1_0_7);

    let obj_cls = b.add_external_class("Lstd/core/Object;");
    let str_cls = b.add_external_class(STATIC_ETS_STRING_CLASS_DESCRIPTOR);
    let esval_cls = b.add_external_class("Lstd/interop/ESValue;");
    let esval_arr_cls = b.add_external_class("[Lstd/interop/ESValue;");

    let audit_sink_cls = b.add_class("Lentry/StaticAuditSink;", AccessFlags::PUBLIC);
    b.class_set_super(audit_sink_cls, obj_cls);

    let token_src_cls = b.add_class("Lentry/StaticTokenSource;", AccessFlags::PUBLIC);
    b.class_set_super(token_src_cls, obj_cls);

    let glob_cls = b.add_class("Lentry/ETSGLOBAL;", AccessFlags::PUBLIC);
    b.add_exported_class(audit_sink_cls);
    b.add_exported_class(token_src_cls);
    b.add_exported_class(glob_cls);

    // Prototypes matching real `ets2panda` `0.1.0.7` `std.interop.ESValue` signatures
    let p_void_0 = b.add_proto(StaticType::Void, &[]);
    let p_void_str = b.add_proto(StaticType::Void, &[StaticType::Reference(str_cls)]);
    let p_str_0 = b.add_proto(StaticType::Reference(str_cls), &[]);
    let p_es_load = b.add_proto(
        StaticType::Reference(esval_cls),
        &[
            StaticType::Reference(str_cls),
            StaticType::Reference(obj_cls),
        ],
    );
    let p_es_wrap_str = b.add_proto(
        StaticType::Reference(esval_cls),
        &[StaticType::Reference(str_cls)],
    );
    let p_es_invoke_method = b.add_proto(
        StaticType::Reference(esval_cls),
        &[
            StaticType::Reference(str_cls),
            StaticType::Reference(esval_arr_cls),
        ],
    );

    let m_es_load = b.add_external_method(
        esval_cls,
        "load",
        p_es_load,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let m_es_wrap_str = b.add_external_method(
        esval_cls,
        "wrapString",
        p_es_wrap_str,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let m_es_invoke_method = b.add_external_method(
        esval_cls,
        "invokeMethod",
        p_es_invoke_method,
        AccessFlags::PUBLIC,
    );
    let m_es_to_string = b.add_external_method(esval_cls, "toString", p_str_0, AccessFlags::PUBLIC);

    // `<native, static>` static sink & static source
    let m_send_to_native_sink = b.add_method(
        audit_sink_cls,
        "sendToNativeSink",
        p_void_str,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::NATIVE,
    );
    let m_read_device_secret = b.add_method(
        token_src_cls,
        "readDeviceSecret",
        p_str_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::NATIVE,
    );

    // 1. Dynamic 1.1 -> Static 1.2: `ETSGLOBAL.bridgeFromDynamic()`
    let s_dyn_prov = b.intern_string("./dyn_provider");
    let s_read_dyn_secret = b.intern_string("readDynamicSecret");
    let m_from_dyn = b.add_method(
        glob_cls,
        "bridgeFromDynamic",
        p_void_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_from_dyn,
        3,
        0,
        &[
            S::LdaStr(s_dyn_prov.entity_id()),
            S::StaObj(Reg(0)),
            S::LdaNull,
            S::StaObj(Reg(1)),
            S::CallShort(m_es_load.entity_id(), Reg(0), Reg(1)),
            S::StaObj(Reg(0)),
            static_insn::Movi::new(Reg(1), Imm(0)),
            S::Newarr(Reg(2), Reg(1), esval_arr_cls.entity_id()),
            S::LdaStr(s_read_dyn_secret.entity_id()),
            S::StaObj(Reg(1)),
            S::Call(
                m_es_invoke_method.entity_id(),
                Reg(0),
                Reg(1),
                Reg(2),
                Reg(0),
            ),
            S::StaObj(Reg(0)),
            S::CallShort(m_es_to_string.entity_id(), Reg(0), Reg(0)),
            S::StaObj(Reg(0)),
            S::CallShort(m_send_to_native_sink.entity_id(), Reg(0), Reg(0)),
            S::ReturnVoid,
        ],
    )
    .expect("encode ETSGLOBAL.bridgeFromDynamic");

    // 2. Static 1.2 -> Dynamic 1.1: `ETSGLOBAL.bridgeToDynamic()`
    let s_dyn_sink = b.intern_string("./dyn_sink");
    let s_fwd_js_sink = b.intern_string("forwardToJsSink");
    let m_to_dyn = b.add_method(
        glob_cls,
        "bridgeToDynamic",
        p_void_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    b.method_set_body(
        m_to_dyn,
        3,
        0,
        &[
            S::CallShort(m_read_device_secret.entity_id(), Reg(0), Reg(0)),
            S::StaObj(Reg(0)),
            S::CallShort(m_es_wrap_str.entity_id(), Reg(0), Reg(0)),
            S::StaObj(Reg(0)),
            static_insn::Movi::new(Reg(1), Imm(1)),
            S::Newarr(Reg(2), Reg(1), esval_arr_cls.entity_id()),
            static_insn::Movi::new(Reg(1), Imm(0)),
            S::LdaObj(Reg(0)),
            S::StarrObj(Reg(2), Reg(1)),
            S::LdaStr(s_dyn_sink.entity_id()),
            S::StaObj(Reg(0)),
            S::LdaNull,
            S::StaObj(Reg(1)),
            S::CallShort(m_es_load.entity_id(), Reg(0), Reg(1)),
            S::StaObj(Reg(0)),
            S::LdaStr(s_fwd_js_sink.entity_id()),
            S::StaObj(Reg(1)),
            S::Call(
                m_es_invoke_method.entity_id(),
                Reg(0),
                Reg(1),
                Reg(2),
                Reg(0),
            ),
            S::ReturnVoid,
        ],
    )
    .expect("encode ETSGLOBAL.bridgeToDynamic");

    b.finalize()
        .expect("finalize hybrid static interop .abc (0.1.0.7)")
}

#[test]
fn taint_all_link_modules_bridges_hybrid_1_1_and_1_2_hap_both_directions() {
    let dir = tempdir("taint-hybrid-11-12-hap");
    let dyn_abc = synth_hybrid_dynamic_interop_abc();
    let static_abc = synth_hybrid_static_interop_abc();
    let hap_bytes = hybrid_arkts_hap("entry", &dyn_abc, &static_abc);
    let hap_path = dir.join("hybrid_interop.hap");
    std::fs::write(&hap_path, &hap_bytes).expect("write hybrid_interop.hap");

    let cfg_toml = r#"
[[sources]]
kind = "call_return"
name = "__erek_dyn_source__"

[[sources]]
kind = "call_return"
name = "StaticTokenSource.readDeviceSecret"

[[sinks]]
kind = "call"
name = "StaticAuditSink.sendToNativeSink"

[[sinks]]
kind = "call"
name = "__erek_dyn_sink__"
"#;
    let cfg_path = dir.join("hybrid_taint.toml");
    std::fs::write(&cfg_path, cfg_toml).expect("write hybrid_taint.toml");

    let args = [
        "taint",
        hap_path.to_str().expect("utf8"),
        "--all",
        "--link-modules",
        "--preset",
        "ohos",
        "--config",
        cfg_path.to_str().expect("utf8"),
        "--json",
    ];
    let out1 = run_erek_ok(&args);
    let out2 = run_erek_ok(&args);
    assert!(out1.stderr.is_empty(), "stderr={:?}", out1.stderr);
    assert_eq!(
        out1.stdout, out2.stdout,
        "N20 bit-exact repeatability across repeated hybrid taint runs"
    );

    let val: serde_json::Value =
        serde_json::from_slice(&out1.stdout).expect("parse hybrid taint json");
    assert_eq!(val["module"], "entry+entry__modules_static");

    let hits = val["hits"].as_array().expect("hits array");
    let dyn_to_static = hits
        .iter()
        .find(|h| h["sink"] == "StaticAuditSink.sendToNativeSink")
        .unwrap_or_else(|| {
            panic!(
                "missing Dynamic 1.1 -> Static 1.2 hit (`StaticAuditSink.sendToNativeSink`): {val}"
            )
        });
    assert!(
        dyn_to_static["path"]
            .as_array()
            .expect("dyn->static path")
            .len()
            >= 2,
        "expected multi-step witness path for Dynamic 1.1 -> Static 1.2 flow: {dyn_to_static}"
    );

    let static_to_dyn = hits
        .iter()
        .find(|h| h["sink"] == "__erek_dyn_sink__")
        .unwrap_or_else(|| {
            panic!("missing Static 1.2 -> Dynamic 1.1 hit (`__erek_dyn_sink__`): {val}")
        });
    assert!(
        static_to_dyn["path"]
            .as_array()
            .expect("static->dyn path")
            .len()
            >= 2,
        "expected multi-step witness path for Static 1.2 -> Dynamic 1.1 flow: {static_to_dyn}"
    );

    // Control check: without `--link-modules`, `entry` (`1.1`) and `entry__modules_static` (`1.2`)
    // are analyzed in isolation and neither cross-dialect flow can complete.
    let unlinked_out = run_erek_ok(&[
        "taint",
        hap_path.to_str().expect("utf8"),
        "--all",
        "--config",
        cfg_path.to_str().expect("utf8"),
        "--json",
    ]);
    let unlinked_arr: serde_json::Value =
        serde_json::from_slice(&unlinked_out.stdout).expect("parse unlinked hybrid taint json");
    let mod_reports = unlinked_arr.as_array().expect("2 per-module reports");
    assert_eq!(mod_reports.len(), 2);
    for mrep in mod_reports {
        assert!(
            mrep["hits"].as_array().expect("hits").is_empty(),
            "unlinked per-module analysis must not fire cross-dialect hits: {mrep}"
        );
    }
}

#[test]
fn analyze_callgraph_json_reports_static_call_edges_and_qualified_class_method_names() {
    let dir = tempdir("analyze-static-callgraph");
    let static_abc = synth_static_arkts_core_abc(V0_1_0_7);
    let abc_path = dir.join("static_core_0_1_0_7.abc");
    std::fs::write(&abc_path, &static_abc).expect("write static_core_0_1_0_7.abc");

    let args = [
        "analyze",
        abc_path.to_str().expect("utf8"),
        "--callgraph",
        "--json",
    ];
    let out1 = run_erek_ok(&args);
    let out2 = run_erek_ok(&args);
    assert!(out1.stderr.is_empty(), "stderr={:?}", out1.stderr);
    assert_eq!(out1.stdout, out2.stdout, "N20 deterministic callgraph JSON");

    let val: serde_json::Value =
        serde_json::from_slice(&out1.stdout).expect("parse static callgraph json");
    let call_sites = val["summary"]["call_sites"]
        .as_u64()
        .expect("summary.call_sites");
    let resolved_internal = val["summary"]["resolution"]["resolved_internal"]
        .as_u64()
        .expect("resolved_internal");
    let resolved_external = val["summary"]["resolution"]["resolved_external"]
        .as_u64()
        .expect("resolved_external");
    assert!(
        call_sites >= 6,
        "expected >= 6 static call sites, got {val}"
    );
    assert!(
        resolved_internal >= 4,
        "expected >= 4 resolved internal CallStatic/CallVirt sites, got {val}"
    );
    assert!(
        resolved_external >= 2,
        "expected >= 2 resolved external CallStatic sites, got {val}"
    );
    assert_eq!(val["summary"]["resolution"]["unknown"], 0);

    let funcs = val["callgraph"]["functions"]
        .as_array()
        .expect("callgraph.functions array");

    // Verify qualified `Class::method` caller & callee names across `CallStatic` (`<ctor>`)
    // and `CallVirt` (`MetricItem::measure`, `LambdaObject-scale::$_invoke`).
    let item_ctor_cg = funcs
        .iter()
        .find(|f| f["function"] == "com.example.model.MetricItem::<ctor>")
        .unwrap_or_else(|| panic!("missing qualified caller MetricItem::<ctor> in {funcs:?}"));
    let item_ctor_sites = item_ctor_cg["sites"]
        .as_array()
        .expect("MetricItem::<ctor> sites");
    assert!(
        item_ctor_sites.iter().any(|s| {
            s["targets"].as_array().is_some_and(|ts| {
                ts.iter()
                    .any(|t| t["name"] == "com.example.model.BaseEntity::<ctor>")
            })
        }),
        "expected CallStatic edge MetricItem::<ctor> -> BaseEntity::<ctor>, got {item_ctor_cg}"
    );

    let base_ctor_cg = funcs
        .iter()
        .find(|f| f["function"] == "com.example.model.BaseEntity::<ctor>")
        .unwrap_or_else(|| panic!("missing qualified caller BaseEntity::<ctor> in {funcs:?}"));
    assert!(
        base_ctor_cg["sites"]
            .as_array()
            .expect("sites")
            .iter()
            .any(|s| {
                s["targets"].as_array().is_some_and(|ts| {
                    ts.iter()
                        .any(|t| t["name"] == "std.core.Object::<ctor>" && t["external"] == true)
                })
            }),
        "expected external CallStatic edge BaseEntity::<ctor> -> std.core.Object::<ctor>, got {base_ctor_cg}"
    );

    let eval_cg = funcs
        .iter()
        .find(|f| f["function"] == "evaluateItem")
        .unwrap_or_else(|| panic!("missing ETSGLOBAL evaluateItem caller in {funcs:?}"));
    let eval_targets: Vec<&str> = eval_cg["sites"]
        .as_array()
        .expect("evaluateItem sites")
        .iter()
        .flat_map(|s| s["targets"].as_array().expect("targets"))
        .filter_map(|t| t["name"].as_str())
        .collect();
    for expected_callee in [
        "com.example.model.MetricItem::<ctor>",
        "com.example.model.MetricItem::measure",
        "com.example.service.LambdaObject-scale::<ctor>",
        "com.example.service.LambdaObject-scale::$_invoke",
    ] {
        assert!(
            eval_targets.contains(&expected_callee),
            "missing resolved CallStatic/CallVirt callee {expected_callee:?} in evaluateItem targets {eval_targets:?}"
        );
    }

    // Human-readable `--callgraph` text report also renders qualified `Class::method` names.
    let txt_out = run_erek_ok(&["analyze", abc_path.to_str().expect("utf8"), "--callgraph"]);
    let txt = String::from_utf8(txt_out.stdout).expect("utf8 callgraph text");
    for needle in [
        "call graph:",
        "com.example.model.MetricItem::<ctor>",
        "com.example.model.MetricItem::measure",
        "std.core.Object::<ctor> (external)",
    ] {
        assert!(txt.contains(needle), "missing {needle:?} in:\n{txt}");
    }
}
