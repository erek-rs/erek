//! Hermetic L1 tests for Static ArkTS 1.2 (`Dialect::StaticArkTS`, `#68` §3.3)
//! ArkUI component `struct` & `@ObservedV2` recovery, `__Options_*` suppression,
//! `__backing_*` / `%%get-*` / `%%set-*` reactive field folding, `_build` →
//! `build()` delegation, `--split-modules` `.ets` package splitting, slash-form
//! `OhmUrl` static SDK descriptors, and `256 KiB`-stack safety.

use erek_abc::AccessFlags;
use erek_abc::isa::{
    Imm, Label, Reg, STATIC_ETS_CTOR_NAME, STATIC_ETS_STRING_CLASS_DESCRIPTOR, StaticBytecode,
    static_insn,
};
use erek_abc::static_builder::{
    StaticAbcBuilder, StaticAnnotationElem, StaticAnnotationValue, StaticFieldInit,
    StaticMethodDebugDef, StaticType,
};
use erek_abc_ir::lift::lift_file;
use erek_decompile::{decompile_module, decompile_module_split};
use erek_ir::consts::Const;
use erek_ir::frame::FrameAbi;
use erek_ir::function::{Block, DebugData, Edge, EdgeKind, FunctionData, Inst, Value, ValueDef};
use erek_ir::id::{BlockId, ClassId, FieldId, FuncId, InstId, ValueId};
use erek_ir::module::{
    AnnValue, Annotation, ClassData, ClassRole, Dialect, FieldData, FuncRole, FunctionKind,
    Modifiers, Module, Signature, SourceLang,
};
use erek_ir::op::{Op, StaticBinOp, StaticCmpOp, StaticCmpTy, StaticScalarTy};
use erek_ir::ty::{StaticTy, Ty};
use erek_model_ohos::decompile::arkui_emit_options;
use erek_model_ohos::{OhmUrl, OhmUrlKind};

// ── 1. End-to-End `StaticAbcBuilder -> decode -> lift_file -> decompile_module` ──

#[test]
fn static_abc_e2e_entry_component_v2_struct_options_suppression_and_observed_v2() {
    let mut b = StaticAbcBuilder::new();

    // External standard & ArkUI 1.2 classes/annotations.
    let std_obj = b.add_external_class("Lstd/core/Object;");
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
    let ann_require_cls = b.add_external_class("Larkui/annotations/index/Require;");
    let ann_monitor_cls = b.add_external_class("Larkui/annotations/index/Monitor;");
    let ann_builder_cls = b.add_external_class("Larkui/annotations/index/Builder;");
    let ann_computed_cls = b.add_external_class("Larkui/annotations/index/Computed;");
    let ann_observed_v2_cls = b.add_external_class("Larkui/annotations/index/ObservedV2;");
    let ann_trace_cls = b.add_external_class("Larkui/annotations/index/Trace;");
    let ann_internal_rt = b.add_external_class("Larkruntime/annotation/InternalMeta;");

    // Prototypes.
    let proto_void_0 = b.add_proto(StaticType::Void, &[]);
    let proto_void_i32 = b.add_proto(StaticType::Void, &[StaticType::I32]);
    let proto_void_str = b.add_proto(StaticType::Void, &[StaticType::Reference(std_str)]);
    let proto_i32_0 = b.add_proto(StaticType::I32, &[]);
    let proto_i32_i32 = b.add_proto(StaticType::I32, &[StaticType::I32]);

    let ext_obj_ctor = b.add_external_method(
        std_obj,
        STATIC_ETS_CTOR_NAME,
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    let ext_comp_v2_ctor = b.add_external_method(
        base_comp_v2,
        STATIC_ETS_CTOR_NAME,
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    let ext_col_create = b.add_external_method(
        ui_column,
        "create",
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let ext_col_pop = b.add_external_method(
        ui_column,
        "pop",
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );

    // 1a. Companion option-carrier interface `__Options_CounterPage` (MUST be suppressed)
    //     + unrelated orphan `interface __Options_NotAComponent` (MUST NOT be suppressed!).
    let opts_counter = b.add_class(
        "Lcom/example/pages/__Options_CounterPage;",
        AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
    );
    let _ = b.add_method(
        opts_counter,
        "%%get-count",
        proto_i32_0,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );

    let opts_unrelated = b.add_class(
        "Lcom/example/pages/__Options_NotAComponent;",
        AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
    );
    let _ = b.add_method(
        opts_unrelated,
        "ping",
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );

    let proto_init_struct = b.add_proto(StaticType::Void, &[StaticType::Reference(opts_counter)]);

    // 1b. `@Entry @ComponentV2 export struct CounterPage`
    //     Attach `@ComponentV2` BEFORE `@Entry` + internal runtime annotation to verify
    //     canonical `@Entry` -> `@ComponentV2` ordering and internal-annotation elision.
    let counter_cls = b.add_class("Lcom/example/pages/CounterPage;", AccessFlags::PUBLIC);
    b.class_set_super(counter_cls, base_comp_v2);
    b.add_exported_class(counter_cls);

    let ann_comp_v2 = b.add_annotation(ann_comp_v2_cls, vec![]);
    let ann_entry = b.add_annotation(ann_entry_cls, vec![]);
    let ann_internal = b.add_annotation(ann_internal_rt, vec![]);
    let ann_local = b.add_annotation(ann_local_cls, vec![]);
    let ann_param = b.add_annotation(ann_param_cls, vec![]);
    let ann_require = b.add_annotation(ann_require_cls, vec![]);
    let ann_builder = b.add_annotation(ann_builder_cls, vec![]);
    let ann_computed = b.add_annotation(ann_computed_cls, vec![]);
    let k_value = b.intern_string("value");
    let s_count_key = b.intern_string("count");
    let ann_monitor_count = b.add_annotation(
        ann_monitor_cls,
        vec![StaticAnnotationElem {
            name: k_value,
            value: StaticAnnotationValue::String(s_count_key),
        }],
    );

    b.class_add_runtime_annotation(counter_cls, ann_comp_v2);
    b.class_add_runtime_annotation(counter_cls, ann_internal);
    b.class_add_runtime_annotation(counter_cls, ann_entry);

    // Reactive field 1: `__backing_count` (wrapper type `StateDecoratedVariable`) +
    // `%%get-count(): i32` / `%%set-count(v: i32): void` carrying `@Local`, initialized
    // to `0` in `<ctor>` via `%%set-count` (or backing store).
    let f_backing_count = b.add_field(
        counter_cls,
        "__backing_count",
        StaticType::Reference(state_var_cls),
        AccessFlags::PRIVATE,
        None,
    );
    b.field_add_runtime_annotation(f_backing_count, ann_local);

    // Synthetic `__options_has_count` flag (MUST be elided!).
    let _f_opts_has_count = b.add_field(
        counter_cls,
        "__options_has_count",
        StaticType::Bool,
        AccessFlags::PRIVATE | AccessFlags::SYNTHETIC,
        None,
    );

    // Reactive field 2: direct `@Param @Require title: string = "Counter";`
    let s_counter_title = b.intern_string("Counter");
    let f_title = b.add_field(
        counter_cls,
        "title",
        StaticType::Reference(std_str),
        AccessFlags::PUBLIC,
        Some(StaticFieldInit::String(s_counter_title)),
    );
    b.field_add_runtime_annotation(f_title, ann_require);
    b.field_add_runtime_annotation(f_title, ann_param);

    // Backing field for `@Computed get doubled(): int` (MUST be suppressed as a field!).
    let _f_backing_doubled = b.add_field(
        counter_cls,
        "__backing_doubled",
        StaticType::Reference(state_var_cls),
        AccessFlags::PRIVATE,
        None,
    );

    // Ordinary unannotated private user field: `private step: int = 2;`
    let f_step = b.add_field(
        counter_cls,
        "step",
        StaticType::I32,
        AccessFlags::PRIVATE,
        None,
    );

    // Synthetic accessors `%%get-count` and `%%set-count`.
    let m_get_count = b.add_method(
        counter_cls,
        "%%get-count",
        proto_i32_0,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_add_runtime_annotation(m_get_count, ann_local);
    b.method_set_body(
        m_get_count,
        0,
        1,
        &[static_insn::Ldai::new(Imm(0)), StaticBytecode::Return],
    )
    .expect("encode %%get-count");

    let m_set_count = b.add_method(
        counter_cls,
        "%%set-count",
        proto_void_i32,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(m_set_count, 0, 2, &[StaticBytecode::ReturnVoid])
        .expect("encode %%set-count");

    // `<ctor>(this)`: calls `CustomComponentV2.<ctor>(this)`, initializes `count = 0` and
    // `this.step = 2` (hoisted onto fields, `<ctor>` suppressed!).
    let m_ctor = b.add_method(
        counter_cls,
        STATIC_ETS_CTOR_NAME,
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    b.method_set_body(
        m_ctor,
        1,
        1,
        &[
            StaticBytecode::CallShort(ext_comp_v2_ctor.entity_id(), Reg(1), Reg(0)),
            static_insn::Movi::new(Reg(0), Imm(0)),
            StaticBytecode::CallVirtShort(m_set_count.entity_id(), Reg(1), Reg(0)),
            static_insn::Ldai::new(Imm(2)),
            StaticBytecode::Stobj(Reg(1), f_step.entity_id()),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode CounterPage.<ctor>");

    // Synthetic ArkUI struct lifecycle plumbing (`__initializeStruct`, `__updateStruct`,
    // `__toRecord` by ets2panda name, plus `Modifiers::SYNTHETIC` `rerender`) — ALL must be suppressed!
    for (plumb_name, plumb_proto, num_args, extra_flags) in [
        (
            "__initializeStruct",
            proto_init_struct,
            2u32,
            AccessFlags::empty(),
        ),
        (
            "__updateStruct",
            proto_init_struct,
            2u32,
            AccessFlags::empty(),
        ),
        ("__toRecord", proto_void_0, 1u32, AccessFlags::empty()),
        ("rerender", proto_void_0, 1u32, AccessFlags::SYNTHETIC),
    ] {
        let m_plumb = b.add_method(
            counter_cls,
            plumb_name,
            plumb_proto,
            AccessFlags::PUBLIC | extra_flags,
        );
        b.method_set_body(m_plumb, 0, num_args, &[StaticBytecode::ReturnVoid])
            .expect("encode synthetic plumbing method");
    }

    // `@Builder headerRow(label: string): void`
    let m_header = b.add_method(
        counter_cls,
        "headerRow",
        proto_void_str,
        AccessFlags::PUBLIC,
    );
    b.method_add_runtime_annotation(m_header, ann_builder);
    let p_label = b.intern_string("label");
    b.method_set_debug_info(
        m_header,
        StaticMethodDebugDef {
            line_start: 20,
            param_names: vec![p_label],
            ..StaticMethodDebugDef::default()
        },
    );
    b.method_set_body(
        m_header,
        0,
        2,
        &[
            StaticBytecode::CallShort(ext_col_create.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::CallShort(ext_col_pop.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode headerRow");

    // User helper method `increment(delta: int): int`
    let m_inc = b.add_method(counter_cls, "increment", proto_i32_i32, AccessFlags::PUBLIC);
    let p_delta = b.intern_string("delta");
    b.method_set_debug_info(
        m_inc,
        StaticMethodDebugDef {
            line_start: 30,
            param_names: vec![p_delta],
            ..StaticMethodDebugDef::default()
        },
    );
    // num_vregs = 1 (`v0`), num_args = 2 (`v1 = this`, `v2 = delta`).
    b.method_set_body(
        m_inc,
        1,
        2,
        &[
            StaticBytecode::CallVirtShort(m_get_count.entity_id(), Reg(1), Reg(0)),
            StaticBytecode::Sta(Reg(0)),
            StaticBytecode::Add(Reg(0), Reg(2)),
            StaticBytecode::Sta(Reg(0)),
            StaticBytecode::CallVirtShort(m_set_count.entity_id(), Reg(1), Reg(0)),
            StaticBytecode::Lda(Reg(0)),
            StaticBytecode::Return,
        ],
    )
    .expect("encode increment");

    // `_build(this): void` (contains the actual UI calls!) + `build(this): void`
    // (delegates to `this._build()`).
    let m_ubuild = b.add_method(counter_cls, "_build", proto_void_0, AccessFlags::PUBLIC);
    b.method_set_body(
        m_ubuild,
        1,
        1,
        &[
            StaticBytecode::CallShort(ext_col_create.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::LdobjObj(Reg(1), f_title.entity_id()),
            StaticBytecode::StaObj(Reg(0)),
            StaticBytecode::CallVirtShort(m_header.entity_id(), Reg(1), Reg(0)),
            StaticBytecode::CallShort(ext_col_pop.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode _build");

    let m_build = b.add_method(
        counter_cls,
        "build",
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(
        m_build,
        0,
        1,
        &[
            StaticBytecode::CallVirtShort(m_ubuild.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode build trampoline");

    // `@Monitor("count") onCountChanged(propName: string): void`
    let m_monitor = b.add_method(
        counter_cls,
        "onCountChanged",
        proto_void_str,
        AccessFlags::PUBLIC,
    );
    b.method_add_runtime_annotation(m_monitor, ann_monitor_count);
    let p_prop_name = b.intern_string("propName");
    b.method_set_debug_info(
        m_monitor,
        StaticMethodDebugDef {
            line_start: 40,
            param_names: vec![p_prop_name],
            ..StaticMethodDebugDef::default()
        },
    );
    b.method_set_body(
        m_monitor,
        1,
        2,
        &[
            static_insn::Movi::new(Reg(0), Imm(1)),
            StaticBytecode::CallVirtShort(m_inc.entity_id(), Reg(1), Reg(0)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode onCountChanged");

    // `@Computed get doubled(): int`
    let m_get_doubled = b.add_method(
        counter_cls,
        "%%get-doubled",
        proto_i32_0,
        AccessFlags::PUBLIC,
    );
    b.method_add_runtime_annotation(m_get_doubled, ann_computed);
    b.method_set_body(
        m_get_doubled,
        2,
        1,
        &[
            StaticBytecode::CallVirtShort(m_get_count.entity_id(), Reg(2), Reg(0)),
            StaticBytecode::Sta(Reg(0)),
            StaticBytecode::Ldobj(Reg(2), f_step.entity_id()),
            StaticBytecode::Sta(Reg(1)),
            StaticBytecode::Mul(Reg(0), Reg(1)),
            StaticBytecode::Return,
        ],
    )
    .expect("encode %%get-doubled");

    // Lifecycle hook `aboutToAppear(): void`
    let m_appear = b.add_method(
        counter_cls,
        "aboutToAppear",
        proto_void_0,
        AccessFlags::PUBLIC,
    );
    b.method_set_body(
        m_appear,
        1,
        1,
        &[
            static_insn::Movi::new(Reg(0), Imm(0)),
            StaticBytecode::CallVirtShort(m_set_count.entity_id(), Reg(1), Reg(0)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode aboutToAppear");

    // 1c. `@ObservedV2 export class CounterModel` with `__backing_total` + `@Trace`
    //     + `%%get-total`/`%%set-total` and a user `constructor(initial: int)`.
    let model_cls = b.add_class("Lcom/example/pages/CounterModel;", AccessFlags::PUBLIC);
    b.class_set_super(model_cls, std_obj);
    let ann_obs_v2 = b.add_annotation(ann_observed_v2_cls, vec![]);
    let ann_trace = b.add_annotation(ann_trace_cls, vec![]);
    b.class_add_runtime_annotation(model_cls, ann_obs_v2);

    let f_backing_total = b.add_field(
        model_cls,
        "__backing_total",
        StaticType::I32,
        AccessFlags::PRIVATE,
        Some(StaticFieldInit::I32(10)),
    );
    b.field_add_runtime_annotation(f_backing_total, ann_trace);

    let m_get_total = b.add_method(
        model_cls,
        "%%get-total",
        proto_i32_0,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(
        m_get_total,
        0,
        1,
        &[
            StaticBytecode::Ldobj(Reg(0), f_backing_total.entity_id()),
            StaticBytecode::Return,
        ],
    )
    .expect("encode %%get-total");

    let m_set_total = b.add_method(
        model_cls,
        "%%set-total",
        proto_void_i32,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(
        m_set_total,
        0,
        2,
        &[
            StaticBytecode::Lda(Reg(1)),
            StaticBytecode::Stobj(Reg(0), f_backing_total.entity_id()),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode %%set-total");

    let m_model_ctor = b.add_method(
        model_cls,
        STATIC_ETS_CTOR_NAME,
        proto_void_i32,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    let p_initial = b.intern_string("initial");
    b.method_set_debug_info(
        m_model_ctor,
        StaticMethodDebugDef {
            line_start: 60,
            param_names: vec![p_initial],
            ..StaticMethodDebugDef::default()
        },
    );
    b.method_set_body(
        m_model_ctor,
        1,
        2,
        &[
            StaticBytecode::CallShort(ext_obj_ctor.entity_id(), Reg(1), Reg(0)),
            StaticBytecode::CallVirtShort(m_set_total.entity_id(), Reg(1), Reg(2)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode CounterModel.<ctor>");

    // Encode -> decode -> lift_file -> verify_module -> decompile_module(&ir, &arkui_emit_options())
    let abc_bytes = b.finalize().expect("finalize static .abc");
    let decoded = erek_abc::decode(&abc_bytes).expect("decode static .abc");
    let ir = lift_file(&decoded).expect("lift_file static .abc");
    assert_eq!(ir.dialect, Dialect::StaticArkTS);
    let vr = erek_ir::verify_module(&ir);
    assert!(vr.errors.is_empty(), "IR verify errors: {:?}", vr.errors);

    let opts = arkui_emit_options();
    let dec1 = decompile_module(&ir, &opts);
    let dec2 = decompile_module(&ir, &opts);
    assert_eq!(dec1.text, dec2.text, "N20 determinism");
    assert_eq!(dec1.stats, dec2.stats, "N20 stats determinism");
    assert!(
        dec1.stats.fallback_comments.is_empty(),
        "expected 0 fallback comments, got {:?}:\n{}",
        dec1.stats.fallback_comments,
        dec1.text
    );

    let text = &dec1.text;
    // Companion `__Options_CounterPage` suppressed, unrelated `__Options_NotAComponent` preserved!
    assert!(
        !text.contains("__Options_CounterPage"),
        "companion __Options_CounterPage must be suppressed:\n{text}"
    );
    assert!(
        text.contains("export interface __Options_NotAComponent {"),
        "unrelated __Options_NotAComponent without a matching struct must not be blindly suppressed:\n{text}"
    );
    assert!(
        !text.contains("InternalMeta"),
        "internal runtime annotation Larkruntime/annotation/* must be skipped:\n{text}"
    );

    // Canonical `@Entry` before `@ComponentV2` before `export struct CounterPage {`.
    assert!(
        text.contains("@Entry\n@ComponentV2\nexport struct CounterPage {"),
        "expected canonical @Entry + @ComponentV2 struct header:\n{text}"
    );

    // Typed reactive fields folded with unwrapped types & hoisted initializers, zero raw backing leaks.
    assert!(
        text.contains("  @Local count: int = 0;"),
        "expected unwrapped @Local count: int = 0:\n{text}"
    );
    assert!(
        text.contains("  @Param @Require title: string = \"Counter\";"),
        "expected @Param @Require title: string = \"Counter\":\n{text}"
    );
    assert!(
        text.contains("  private step: int = 2;"),
        "expected ordinary private user field intact:\n{text}"
    );
    for forbidden in [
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
            "forbidden synthetic plumbing `{forbidden}` leaked into output:\n{text}"
        );
    }

    // `build()` emitted WITHOUT `: void` and containing `_build`'s real UI statements!
    assert!(
        text.contains("  build() {\n    Column.create();\n    this.headerRow(this.title);\n    Column.pop();\n  }"),
        "expected `_build` body folded into idiomatic `build()` without `: void`:\n{text}"
    );

    // `@Builder`, `@Monitor("count")`, `@Computed get`, lifecycle `aboutToAppear`, and user helper `increment`.
    assert!(
        text.contains("  @Builder\n  headerRow(label: string): void {\n    Column.create();\n    Column.pop();\n  }"),
        "expected @Builder headerRow(label: string): void:\n{text}"
    );
    assert!(
        text.contains("  @Monitor(\"count\")\n  onCountChanged(propName: string): void {"),
        "expected @Monitor(\"count\") method:\n{text}"
    );
    assert!(
        text.contains("  @Computed\n  get doubled(): int {"),
        "expected @Computed getter:\n{text}"
    );
    assert!(
        text.contains("  aboutToAppear(): void {\n    this.count = 0"),
        "expected lifecycle aboutToAppear():\n{text}"
    );
    assert!(
        text.contains("  increment(delta: int): int {\n    const ") && text.contains("+ delta"),
        "expected typed user helper method increment(delta: int): int:\n{text}"
    );

    // `@ObservedV2 class CounterModel` with folded `@Trace total: int = 10;` and preserved user constructor!
    assert!(
        text.contains("@ObservedV2\nexport class CounterModel {\n  @Trace total: int = 10;\n  constructor(initial: int) {\n    this.total = initial;\n  }\n}"),
        "expected @ObservedV2 class with folded @Trace field and user constructor:\n{text}"
    );
}

// ── 2. Multi-Package `--split-modules` on Static ArkUI 1.2 + `OHOS_SPLIT_POLICY` ──

#[test]
fn static_arkui_split_modules_ets_paths_cross_file_imports_and_sdk_filtering() {
    let mut b = StaticAbcBuilder::new();

    let std_str = b.add_external_class(STATIC_ETS_STRING_CLASS_DESCRIPTOR);
    let base_comp_v2 = b.add_external_class("Larkui/component/customComponent/CustomComponentV2;");
    let base_dialog = b.add_external_class("Larkui/component/customComponent/BaseCustomDialog;");
    let sdk_http_req = b.add_external_class("L@ohos/net/http/HttpRequest;");
    let sdk_kit_router = b.add_external_class("L@kit/ArkUI/Router;");
    let ann_entry_cls = b.add_external_class("Larkui/annotations/index/Entry;");
    let ann_comp_v2_cls = b.add_external_class("Larkui/annotations/index/ComponentV2;");
    let ann_param_cls = b.add_external_class("Larkui/annotations/index/Param;");
    let ann_local_cls = b.add_external_class("Larkui/annotations/index/Local;");

    let proto_void_0 = b.add_proto(StaticType::Void, &[]);
    let proto_str_0 = b.add_proto(StaticType::Reference(std_str), &[]);

    // Package 1: `com/example/components` -> `com/example/components.ets`
    // Defines `@ComponentV2 export struct BadgeCard` + suppressed `__Options_BadgeCard`.
    let _opts_badge = b.add_class(
        "Lcom/example/components/__Options_BadgeCard;",
        AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
    );
    let badge_cls = b.add_class("Lcom/example/components/BadgeCard;", AccessFlags::PUBLIC);
    b.class_set_super(badge_cls, base_comp_v2);
    let ann_comp_v2 = b.add_annotation(ann_comp_v2_cls, vec![]);
    let ann_param = b.add_annotation(ann_param_cls, vec![]);
    b.class_add_runtime_annotation(badge_cls, ann_comp_v2);

    let s_default_badge = b.intern_string("NEW");
    let f_badge_label = b.add_field(
        badge_cls,
        "label",
        StaticType::Reference(std_str),
        AccessFlags::PUBLIC,
        Some(StaticFieldInit::String(s_default_badge)),
    );
    b.field_add_runtime_annotation(f_badge_label, ann_param);

    let m_badge_label = b.add_method(badge_cls, "currentLabel", proto_str_0, AccessFlags::PUBLIC);
    b.method_set_body(
        m_badge_label,
        0,
        1,
        &[
            StaticBytecode::LdobjObj(Reg(0), f_badge_label.entity_id()),
            StaticBytecode::ReturnObj,
        ],
    )
    .expect("encode BadgeCard.currentLabel");

    let m_badge_build = b.add_method(badge_cls, "build", proto_void_0, AccessFlags::PUBLIC);
    b.method_set_body(m_badge_build, 0, 1, &[StaticBytecode::ReturnVoid])
        .expect("encode BadgeCard.build");

    // Package 2: `com/example/pages` -> `com/example/pages.ets`
    // Defines `@Entry({ routeName: "home" }) @ComponentV2 export struct HomePage`
    // referencing `BadgeCard`, `L@ohos/net/http/HttpRequest;`, and `L@kit/ArkUI/Router;`.
    let _opts_home = b.add_class(
        "Lcom/example/pages/__Options_HomePage;",
        AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
    );
    let home_cls = b.add_class("Lcom/example/pages/HomePage;", AccessFlags::PUBLIC);
    b.class_set_super(home_cls, base_comp_v2);
    let k_route = b.intern_string("routeName");
    let v_home = b.intern_string("home");
    let ann_entry_named = b.add_annotation(
        ann_entry_cls,
        vec![StaticAnnotationElem {
            name: k_route,
            value: StaticAnnotationValue::String(v_home),
        }],
    );
    let ann_local = b.add_annotation(ann_local_cls, vec![]);
    b.class_add_runtime_annotation(home_cls, ann_entry_named);
    b.class_add_runtime_annotation(home_cls, ann_comp_v2);

    let f_home_badge = b.add_field(
        home_cls,
        "badge",
        StaticType::Reference(badge_cls),
        AccessFlags::PRIVATE,
        None,
    );
    let _f_home_http = b.add_field(
        home_cls,
        "client",
        StaticType::Reference(sdk_http_req),
        AccessFlags::PRIVATE,
        None,
    );
    let _f_home_router = b.add_field(
        home_cls,
        "router",
        StaticType::Reference(sdk_kit_router),
        AccessFlags::PRIVATE,
        None,
    );
    let f_home_ready = b.add_field(
        home_cls,
        "ready",
        StaticType::Bool,
        AccessFlags::PUBLIC,
        Some(StaticFieldInit::I32(1)),
    );
    b.field_add_runtime_annotation(f_home_ready, ann_local);

    let m_home_build = b.add_method(home_cls, "_build", proto_void_0, AccessFlags::PUBLIC);
    b.method_set_body(
        m_home_build,
        1,
        1,
        &[
            StaticBytecode::LdobjObj(Reg(1), f_home_badge.entity_id()),
            StaticBytecode::StaObj(Reg(0)),
            StaticBytecode::CallVirtShort(m_badge_label.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode HomePage._build");

    // Package 3: `@normalized:N&...` OHMUrl static descriptor with superclass-inferred
    // `@CustomDialog` (`extends BaseCustomDialog` without explicit `@CustomDialog` annotation).
    let dialog_cls = b.add_class(
        "L@normalized:N&entry&com.example&entry/src/main/ets/dialogs/Confirm/ConfirmDialog&1.0.0;",
        AccessFlags::PUBLIC,
    );
    b.class_set_super(dialog_cls, base_dialog);
    let m_dlg_build = b.add_method(dialog_cls, "build", proto_void_0, AccessFlags::PUBLIC);
    b.method_set_body(m_dlg_build, 0, 1, &[StaticBytecode::ReturnVoid])
        .expect("encode ConfirmDialog.build");

    let abc_bytes = b.finalize().expect("finalize multi-pkg static .abc");
    let decoded = erek_abc::decode(&abc_bytes).expect("decode multi-pkg static .abc");
    let ir = lift_file(&decoded).expect("lift_file multi-pkg static .abc");
    assert!(erek_ir::verify_module(&ir).errors.is_empty());

    let opts = arkui_emit_options();
    let split1 = decompile_module_split(&ir, &opts);
    let split2 = decompile_module_split(&ir, &opts);
    assert_eq!(split1.files, split2.files, "N20 split determinism");
    assert_eq!(split1.stats, split2.stats);
    assert!(split1.stats.fallback_comments.is_empty());

    let rel_paths: Vec<&str> = split1.files.iter().map(|f| f.rel_path.as_str()).collect();
    assert_eq!(
        rel_paths,
        vec![
            "entry/src/main/ets/dialogs/Confirm.ets",
            "com/example/components.ets",
            "com/example/pages.ets",
        ]
    );

    let dlg_file = &split1.files[0];
    assert!(
        dlg_file
            .text
            .contains("@CustomDialog\nexport struct ConfirmDialog {\n  build() {\n  }\n}"),
        "expected BaseCustomDialog subclass to default to @CustomDialog struct:\n{}",
        dlg_file.text
    );

    let comp_file = &split1.files[1];
    assert!(
        comp_file
            .text
            .contains("@ComponentV2\nexport struct BadgeCard {\n  @Param label: string = \"NEW\";"),
        "unexpected components.ets:\n{}",
        comp_file.text
    );
    assert!(!comp_file.text.contains("__Options_BadgeCard"));

    let pages_file = &split1.files[2];
    assert!(
        pages_file
            .text
            .contains("import { BadgeCard } from \"./components\";"),
        "expected sibling-package relative import in com/example/pages.ets:\n{}",
        pages_file.text
    );
    assert!(
        pages_file
            .text
            .contains("@Entry({ routeName: \"home\" })\n@ComponentV2\nexport struct HomePage {"),
        "expected object-arg @Entry + @ComponentV2 struct in com/example/pages.ets:\n{}",
        pages_file.text
    );
    assert!(
        pages_file.text.contains("  @Local ready: boolean = true;"),
        "expected boolean @Local field with `true` initializer:\n{}",
        pages_file.text
    );
    assert!(
        pages_file
            .text
            .contains("  build() {\n    this.badge.currentLabel();\n  }"),
        "expected _build folded into build() without `: void`:\n{}",
        pages_file.text
    );
    assert!(!pages_file.text.contains("__Options_HomePage"));
}

// ── 3. Slash-Form Static SDK Descriptors on `OhmUrl` ─────────────────────────

#[test]
fn ohmurl_recognizes_slash_form_static_sdk_descriptors_and_preserves_ohpm_packages() {
    let parsed_http = OhmUrl::parse_descriptor("L@ohos/net/http/HttpRequest;")
        .expect("parse slash-form L@ohos/net/http/HttpRequest;");
    assert_eq!(parsed_http.kind, OhmUrlKind::OhosSdk);
    assert_eq!(parsed_http.import_path, "net/http/HttpRequest");
    assert!(parsed_http.is_external_sdk());
    assert!(OhmUrl::is_sdk_specifier("@ohos/net/http/HttpRequest"));

    for (desc, expected_kind, expected_path) in [
        (
            "L@ohos/hilog/ETSGLOBAL;",
            OhmUrlKind::OhosSdk,
            "hilog/ETSGLOBAL",
        ),
        (
            "L@ohos/arkui/stateManagement/Local;",
            OhmUrlKind::OhosSdk,
            "arkui/stateManagement/Local",
        ),
        ("L@kit/ArkUI/Router;", OhmUrlKind::KitSdk, "ArkUI/Router"),
        (
            "L@hms/core/push/PushService;",
            OhmUrlKind::HmsSdk,
            "core/push/PushService",
        ),
        (
            "L@arkts/collections/BitVector;",
            OhmUrlKind::ArktsSdk,
            "collections/BitVector",
        ),
        ("L@system/app/App;", OhmUrlKind::SystemSdk, "app/App"),
    ] {
        let parsed = OhmUrl::parse_descriptor(desc).expect(desc);
        assert_eq!(parsed.kind, expected_kind, "mismatch for {desc}");
        assert_eq!(
            parsed.import_path, expected_path,
            "path mismatch for {desc}"
        );
        assert!(parsed.is_external_sdk());
        assert!(OhmUrl::is_sdk_specifier(OhmUrl::strip_descriptor(desc)));
    }

    // OHPM third-party packages under `@ohos/`, `@hms/`, `@kit/`, `@arkts/`, `@system/`,
    // and `@hms-core/` must NOT be misclassified as external system SDK modules.
    for user_pkg in [
        "@ohos/hypium",
        "@ohos/axios",
        "@ohos/crypto/Crypto/index",
        "@ohos/net/custom-ohpm/index",
        "@hms/custom-pkg",
        "@kit/my-ui",
        "@arkts/custom-pkg",
        "@system/custom-pkg",
        "@hms-core/media",
    ] {
        assert!(
            !OhmUrl::is_sdk_specifier(user_pkg),
            "OHPM package `{user_pkg}` must remain an internal bundle candidate"
        );
    }

    #[cfg(feature = "taint")]
    {
        assert_eq!(
            erek_model_ohos::taint::normalize_sdk_specifier("@ohos/net/http"),
            "@ohos.net.http"
        );
        assert_eq!(
            erek_model_ohos::taint::normalize_sdk_specifier("@kit/NetworkKit"),
            "@kit.NetworkKit"
        );
        assert_eq!(
            erek_model_ohos::taint::normalize_sdk_specifier("@hms/core/push"),
            "@hms.core.push"
        );
        assert_eq!(
            erek_model_ohos::taint::normalize_sdk_specifier("@hms/custom-pkg"),
            "@hms/custom-pkg"
        );
        assert_eq!(
            erek_model_ohos::taint::normalize_sdk_specifier("@kit/my-ui"),
            "@kit/my-ui"
        );
    }
}

// ── 4. Annotation Elements (`AnnValue::{Const, Name, Class, Field}`) & `256 KiB` Stack ──

fn ir_add_static_class(
    m: &mut Module,
    descriptor: &str,
    name: &str,
    modifiers: Modifiers,
) -> ClassId {
    let cid = ClassId::new(m.classes.len() as u32);
    let d = m.sym.intern(descriptor);
    let n = m.sym.intern(name);
    let mut cls = ClassData::new(d, n);
    cls.role = ClassRole::Normal;
    cls.modifiers = modifiers;
    cls.source_lang = SourceLang::ArkTS;
    m.classes.push(cls);
    cid
}

fn ir_add_static_method(
    m: &mut Module,
    cid: ClassId,
    name: &str,
    modifiers: Modifiers,
    param_tys: Vec<Ty>,
    return_ty: Ty,
    param_names: &[&str],
) -> (FuncId, Vec<ValueId>) {
    let fid = FuncId::new(m.functions.len() as u32);
    let n_sym = m.sym.intern(name);
    let is_static = modifiers.contains(Modifiers::STATIC);
    let mut fd = FunctionData::with_dialect_and_modifiers(
        cid,
        n_sym,
        FunctionKind::Function,
        Dialect::StaticArkTS,
        modifiers,
    );
    fd.role = FuncRole::Normal;
    fd.is_external = modifiers.contains(Modifiers::EXTERNAL);
    fd.frame_abi = FrameAbi::for_static_arkts(is_static);
    fd.sig = Some(Signature {
        return_ty: Some(return_ty),
        param_tys: param_tys.clone(),
    });
    if !param_names.is_empty() {
        fd.debug = Some(DebugData {
            param_names: param_names.iter().map(|s| m.sym.intern(s)).collect(),
            ..DebugData::default()
        });
    }
    let mut vids = Vec::with_capacity(param_tys.len());
    for (i, pty) in param_tys.into_iter().enumerate() {
        let vid = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(i as u16),
            ty: pty,
        });
        fd.params.push(vid);
        vids.push(vid);
    }
    m.functions.push(fd);
    m.classes[cid.index()].methods.push(fid);
    (fid, vids)
}

fn ir_add_block(m: &mut Module, fid: FuncId) -> BlockId {
    let bid = BlockId::new(m.blocks.len() as u32);
    m.blocks.push(Block::default());
    m.func_mut(fid).unwrap().blocks.push(bid);
    bid
}

fn ir_push_val(m: &mut Module, b: BlockId, ty: Ty, op: Op) -> ValueId {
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
    vid
}

fn ir_push_void(m: &mut Module, b: BlockId, op: Op) {
    let iid = InstId::new(m.insts.len() as u32);
    m.insts.push(Inst {
        op,
        result: None,
        block: b,
        loc: None,
    });
    m.block_mut(b).unwrap().insts.push(iid);
}

#[test]
fn static_arkui_256k_stack_deep_build_cfg_and_rich_annotation_elements() {
    let mut m = Module::with_dialect(Dialect::StaticArkTS);

    let base_comp = ir_add_static_class(
        &mut m,
        "Larkui/component/customComponent/CustomComponent;",
        "CustomComponent",
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let ann_entry = ir_add_static_class(
        &mut m,
        "Larkui/annotations/index/Entry;",
        "Entry",
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ANNOTATION | Modifiers::EXTERNAL,
    );
    let ann_reusable = ir_add_static_class(
        &mut m,
        "Larkui/annotations/index/Reusable;",
        "Reusable",
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ANNOTATION | Modifiers::EXTERNAL,
    );
    let ann_provide = ir_add_static_class(
        &mut m,
        "Larkui/annotations/index/Provide;",
        "Provide",
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ANNOTATION | Modifiers::EXTERNAL,
    );
    let ann_type = ir_add_static_class(
        &mut m,
        "Larkui/annotations/index/Type;",
        "Type",
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ANNOTATION | Modifiers::EXTERNAL,
    );
    let ann_user_tag = ir_add_static_class(
        &mut m,
        "Lcom/example/meta/AuditTag;",
        "AuditTag",
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ANNOTATION | Modifiers::EXTERNAL,
    );
    let cls_theme_mode = ir_add_static_class(
        &mut m,
        "Lcom/example/meta/ThemeMode;",
        "ThemeMode",
        Modifiers::PUBLIC | Modifiers::ENUM | Modifiers::EXTERNAL,
    );
    let dark_sym = m.sym.intern("DARK");
    let fld_dark = FieldId::new(0);
    m.classes[cls_theme_mode.index()].fields.push(FieldData {
        name: dark_sym,
        ty: Ty::Static(StaticTy::Reference(cls_theme_mode)),
        modifiers: Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::FINAL | Modifiers::EXTERNAL,
        initial_value: None,
        annotations: Vec::new(),
    });

    // Nested component descriptor `Lcom/example/Outer$DeepPage;` extending `CustomComponent`
    // (no explicit `@Component` annotation -> defaults to `@Component`), with multi-key `@Entry`,
    // `@Reusable`, and a preserved non-ArkUI `@AuditTag({ mode: ThemeMode.DARK })`.
    let cls_deep = ir_add_static_class(
        &mut m,
        "Lcom/example/Outer$DeepPage;",
        "Outer$DeepPage",
        Modifiers::PUBLIC,
    );
    m.classes[cls_deep.index()].super_class = Some(base_comp);

    let sym_route = m.sym.intern("routeName");
    let sym_storage = m.sym.intern("storage");
    let sym_main = m.sym.intern("main");
    let sym_shared = m.sym.intern("sharedStore");
    let cid_main = m.consts.intern(Const::String(sym_main));
    let sym_mode = m.sym.intern("mode");
    let sym_value = m.sym.intern("value");
    let sym_theme_alias = m.sym.intern("appTheme");

    m.classes[cls_deep.index()].annotations.extend([
        Annotation {
            class: ann_reusable,
            elements: vec![],
        },
        Annotation {
            class: ann_entry,
            elements: vec![
                (sym_route, AnnValue::Const(cid_main)),
                (sym_storage, AnnValue::Name(sym_shared)),
            ],
        },
        Annotation {
            class: ann_user_tag,
            elements: vec![(sym_mode, AnnValue::Field(cls_theme_mode, fld_dark))],
        },
    ]);

    // Field `@Provide("appTheme") @Type(ThemeMode) acc: int = 0;` via `__backing_acc`
    let cid_zero = m.consts.intern(Const::Int64(0));
    let backing_sym = m.sym.intern("__backing_acc");
    let fld_backing_acc = FieldId::new(0);
    m.classes[cls_deep.index()].fields.push(FieldData {
        name: backing_sym,
        ty: Ty::Static(StaticTy::I32),
        modifiers: Modifiers::PRIVATE,
        initial_value: Some(cid_zero),
        annotations: vec![
            Annotation {
                class: ann_provide,
                elements: vec![(sym_value, AnnValue::Name(sym_theme_alias))],
            },
            Annotation {
                class: ann_type,
                elements: vec![(sym_value, AnnValue::Class(cls_theme_mode))],
            },
        ],
    });

    // `_build(this)` with 220 nested `if / else` + `Phi` diamonds and direct `__backing_acc` load/store!
    let (fn_ubuild, bp) = ir_add_static_method(
        &mut m,
        cls_deep,
        "_build",
        Modifiers::PUBLIC,
        vec![Ty::Static(StaticTy::Reference(cls_deep))],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let mut cur_b = ir_add_block(&mut m, fn_ubuild);
        let mut cur_v = ir_push_val(
            &mut m,
            cur_b,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: bp[0],
                class: cls_deep,
                field: fld_backing_acc,
            },
        );
        for step in 0..220i32 {
            let b_t = ir_add_block(&mut m, fn_ubuild);
            let b_f = ir_add_block(&mut m, fn_ubuild);
            let b_join = ir_add_block(&mut m, fn_ubuild);
            m.block_mut(b_t).unwrap().preds.push(Edge {
                from: cur_b,
                kind: EdgeKind::Normal,
            });
            m.block_mut(b_f).unwrap().preds.push(Edge {
                from: cur_b,
                kind: EdgeKind::Normal,
            });
            m.block_mut(b_join).unwrap().preds.push(Edge {
                from: b_t,
                kind: EdgeKind::Normal,
            });
            m.block_mut(b_join).unwrap().preds.push(Edge {
                from: b_f,
                kind: EdgeKind::Normal,
            });

            let cid_lim = m.consts.intern(Const::Int64(i64::from(step)));
            let v_lim = ir_push_val(
                &mut m,
                cur_b,
                Ty::Static(StaticTy::I32),
                Op::LoadConst(cid_lim),
            );
            let cond = ir_push_val(
                &mut m,
                cur_b,
                Ty::Static(StaticTy::U1),
                Op::StaticCompare {
                    op: StaticCmpOp::Gt,
                    ty: StaticCmpTy::I32,
                    lhs: cur_v,
                    rhs: v_lim,
                },
            );
            ir_push_void(
                &mut m,
                cur_b,
                Op::CondBranch {
                    cond,
                    true_dest: b_t,
                    false_dest: b_f,
                },
            );

            let cid_1 = m.consts.intern(Const::Int64(1));
            let v_1 = ir_push_val(&mut m, b_t, Ty::Static(StaticTy::I32), Op::LoadConst(cid_1));
            let vt = ir_push_val(
                &mut m,
                b_t,
                Ty::Static(StaticTy::I32),
                Op::StaticBinary {
                    op: StaticBinOp::Add,
                    ty: StaticScalarTy::I32,
                    lhs: cur_v,
                    rhs: v_1,
                },
            );
            ir_push_void(&mut m, b_t, Op::Branch { dest: b_join });

            let cid_2 = m.consts.intern(Const::Int64(2));
            let v_2 = ir_push_val(&mut m, b_f, Ty::Static(StaticTy::I32), Op::LoadConst(cid_2));
            let vf = ir_push_val(
                &mut m,
                b_f,
                Ty::Static(StaticTy::I32),
                Op::StaticBinary {
                    op: StaticBinOp::Sub,
                    ty: StaticScalarTy::I32,
                    lhs: cur_v,
                    rhs: v_2,
                },
            );
            ir_push_void(&mut m, b_f, Op::Branch { dest: b_join });

            cur_v = ir_push_val(
                &mut m,
                b_join,
                Ty::Static(StaticTy::I32),
                Op::Phi {
                    entries: vec![
                        erek_ir::PhiInput::new(
                            Edge {
                                from: b_t,
                                kind: EdgeKind::Normal,
                            },
                            vt,
                        ),
                        erek_ir::PhiInput::new(
                            Edge {
                                from: b_f,
                                kind: EdgeKind::Normal,
                            },
                            vf,
                        ),
                    ],
                },
            );
            cur_b = b_join;
        }
        ir_push_void(
            &mut m,
            cur_b,
            Op::StoreField {
                obj: bp[0],
                class: cls_deep,
                field: fld_backing_acc,
                val: cur_v,
            },
        );
        ir_push_void(&mut m, cur_b, Op::Return { value: None });
    }

    let (fn_build, build_p) = ir_add_static_method(
        &mut m,
        cls_deep,
        "build",
        Modifiers::PUBLIC | Modifiers::SYNTHETIC,
        vec![Ty::Static(StaticTy::Reference(cls_deep))],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b = ir_add_block(&mut m, fn_build);
        let _ = ir_push_val(
            &mut m,
            b,
            Ty::Static(StaticTy::Void),
            Op::CallVirt {
                callee: fn_ubuild,
                receiver: build_p[0],
                args: Box::new([]),
            },
        );
        ir_push_void(&mut m, b, Op::Return { value: None });
    }

    let vr = erek_ir::verify_module(&m);
    assert!(vr.errors.is_empty(), "IR verify failed: {:?}", vr.errors);

    std::thread::scope(|s| {
        let handle = std::thread::Builder::new()
            .name("static-arkui-256k".to_string())
            .stack_size(256 * 1024)
            .spawn_scoped(s, || {
                let dec = decompile_module(&m, &arkui_emit_options());
                assert!(
                    dec.stats.fallback_comments.is_empty(),
                    "unexpected fallbacks: {:?}",
                    dec.stats.fallback_comments
                );
                assert!(
                    dec.text.contains(
                        "@AuditTag({ mode: ThemeMode.DARK })\n@Entry({ routeName: \"main\", storage: \"sharedStore\" })\n@Reusable\n@Component\nexport struct DeepPage {"
                    ),
                    "unexpected header:\n{}",
                    &dec.text[..dec.text.len().min(600)]
                );
                assert!(
                    dec.text.contains("  @Provide(\"appTheme\") @Type(ThemeMode) acc: int = 0;"),
                    "unexpected field line:\n{}",
                    &dec.text[..dec.text.len().min(600)]
                );
                assert!(dec.text.contains("  build() {\n"));
                assert!(!dec.text.contains("this.__backing_acc"));
                assert!(!dec.text.contains("__backing_acc:"));
                assert!(dec.text.contains("this.acc"));
                assert!(!dec.text.contains("\n    var "));
            })
            .expect("spawn 256 KiB stack thread");
        handle
            .join()
            .expect("256 KiB stack thread must not overflow");
    });
}

// ── 5. Static ArkUI Soundness & Negative Boundary Regressions ─────────────────

#[test]
fn static_arkui_never_hoists_conditional_ctor_stores_into_unconditional_field_inits() {
    let mut b = StaticAbcBuilder::new();
    let std_obj = b.add_external_class("Lstd/core/Object;");
    let ann_observed_v2_cls = b.add_external_class("Larkui/annotations/index/ObservedV2;");
    let ann_trace_cls = b.add_external_class("Larkui/annotations/index/Trace;");

    let proto_void_0 = b.add_proto(StaticType::Void, &[]);
    let proto_void_bool = b.add_proto(StaticType::Void, &[StaticType::Bool]);
    let proto_i32_0 = b.add_proto(StaticType::I32, &[]);
    let proto_void_i32 = b.add_proto(StaticType::Void, &[StaticType::I32]);

    let ext_obj_ctor = b.add_external_method(
        std_obj,
        STATIC_ETS_CTOR_NAME,
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );

    let model_cls = b.add_class(
        "Lcom/example/model/ConditionalCounter;",
        AccessFlags::PUBLIC,
    );
    b.class_set_super(model_cls, std_obj);
    let ann_obs_v2 = b.add_annotation(ann_observed_v2_cls, vec![]);
    let ann_trace = b.add_annotation(ann_trace_cls, vec![]);
    b.class_add_runtime_annotation(model_cls, ann_obs_v2);

    let f_backing_count = b.add_field(
        model_cls,
        "__backing_count",
        StaticType::I32,
        AccessFlags::PRIVATE,
        None,
    );
    b.field_add_runtime_annotation(f_backing_count, ann_trace);

    let m_get_count = b.add_method(
        model_cls,
        "%%get-count",
        proto_i32_0,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(
        m_get_count,
        0,
        1,
        &[
            StaticBytecode::Ldobj(Reg(0), f_backing_count.entity_id()),
            StaticBytecode::Return,
        ],
    )
    .expect("encode %%get-count");

    let m_set_count = b.add_method(
        model_cls,
        "%%set-count",
        proto_void_i32,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(
        m_set_count,
        0,
        2,
        &[
            StaticBytecode::Lda(Reg(1)),
            StaticBytecode::Stobj(Reg(0), f_backing_count.entity_id()),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode %%set-count");

    // `constructor(flag: boolean) { super(); if (flag) { this.count = 10; } }`
    // `num_vregs = 1 (v0)`, `num_args = 2 (v1 = this, v2 = flag)`.
    // CallShort(4B) + Lda(2B) + Jeqz(+9 -> ReturnVoid)(2B) + Movi(3B) + CallVirtShort(4B) + ReturnVoid(1B)
    let m_ctor = b.add_method(
        model_cls,
        STATIC_ETS_CTOR_NAME,
        proto_void_bool,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    let p_flag = b.intern_string("flag");
    b.method_set_debug_info(
        m_ctor,
        StaticMethodDebugDef {
            line_start: 10,
            param_names: vec![p_flag],
            ..StaticMethodDebugDef::default()
        },
    );
    b.method_set_body(
        m_ctor,
        1,
        2,
        &[
            StaticBytecode::CallShort(ext_obj_ctor.entity_id(), Reg(1), Reg(0)),
            StaticBytecode::Lda(Reg(2)),
            StaticBytecode::Jeqz(Label(5)),
            static_insn::Movi::new(Reg(0), Imm(10)),
            StaticBytecode::CallVirtShort(m_set_count.entity_id(), Reg(1), Reg(0)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode conditional <ctor>");

    let abc_bytes = b.finalize().expect("finalize conditional ctor .abc");
    let decoded = erek_abc::decode(&abc_bytes).expect("decode conditional ctor .abc");
    let ir = lift_file(&decoded).expect("lift conditional ctor .abc");
    assert!(erek_ir::verify_module(&ir).errors.is_empty());

    let dec = decompile_module(&ir, &arkui_emit_options());
    assert!(dec.stats.fallback_comments.is_empty());
    let text = &dec.text;

    assert!(
        text.contains("  @Trace count: int;\n"),
        "conditional ctor assignment must NOT hoist `= 10` onto field declaration:\n{text}"
    );
    assert!(
        !text.contains("count: int = 10"),
        "must not fabricate unconditional `count: int = 10`:\n{text}"
    );
    assert!(
        text.contains("  constructor(flag: boolean) {\n")
            && text.contains("if (")
            && text.contains("this.count = 10"),
        "conditional `if (flag) {{ this.count = 10; }}` must remain inside constructor:\n{text}"
    );
}

#[test]
fn static_arkui_user_view_base_and_user_entry_annotation_stay_plain_class() {
    let mut b = StaticAbcBuilder::new();
    let std_obj = b.add_external_class("Lstd/core/Object;");
    let user_entry_ann_cls = b.add_external_class("Lcom/example/annotations/Entry;");
    let proto_void_0 = b.add_proto(StaticType::Void, &[]);

    // Local user-defined `Lcom/example/ui/View;` base class (NOT external ArkUI `Larkui/...`).
    let user_view = b.add_class("Lcom/example/ui/View;", AccessFlags::PUBLIC);
    b.class_set_super(user_view, std_obj);

    // Subclass `Lcom/example/ui/MyPanel;` extending local `View` with user `@Entry` annotation.
    let my_panel = b.add_class("Lcom/example/ui/MyPanel;", AccessFlags::PUBLIC);
    b.class_set_super(my_panel, user_view);
    let ann_user_entry = b.add_annotation(user_entry_ann_cls, vec![]);
    b.class_add_runtime_annotation(my_panel, ann_user_entry);

    let m_render = b.add_method(my_panel, "render", proto_void_0, AccessFlags::PUBLIC);
    b.method_set_body(m_render, 0, 1, &[StaticBytecode::ReturnVoid])
        .expect("encode MyPanel.render");

    let abc_bytes = b.finalize().expect("finalize user View .abc");
    let decoded = erek_abc::decode(&abc_bytes).expect("decode user View .abc");
    let ir = lift_file(&decoded).expect("lift user View .abc");
    assert!(erek_ir::verify_module(&ir).errors.is_empty());

    let dec = decompile_module(&ir, &arkui_emit_options());
    let text = &dec.text;

    assert!(
        text.contains("export class MyPanel extends View {"),
        "user class extending non-ArkUI `Lcom/example/ui/View;` must remain `class MyPanel extends View`:\n{text}"
    );
    assert!(
        !text.contains("struct MyPanel"),
        "must never misclassify user `View` subclass as an ArkUI `struct`:\n{text}"
    );
    assert!(
        !text.contains("@Component"),
        "must never fabricate `@Component` on user `View` subclass:\n{text}"
    );
}

#[test]
fn static_arkui_preserves_user_set_controller_get_params_and_heterogeneous_param_types() {
    let mut b = StaticAbcBuilder::new();
    let std_str = b.add_external_class(STATIC_ETS_STRING_CLASS_DESCRIPTOR);
    let base_comp_v2 = b.add_external_class("Larkui/component/customComponent/CustomComponentV2;");
    let ann_comp_v2_cls = b.add_external_class("Larkui/annotations/index/ComponentV2;");

    let proto_void_0 = b.add_proto(StaticType::Void, &[]);
    let proto_void_str = b.add_proto(StaticType::Void, &[StaticType::Reference(std_str)]);
    let proto_str_0 = b.add_proto(StaticType::Reference(std_str), &[]);
    let proto_str_i32_str = b.add_proto(
        StaticType::Reference(std_str),
        &[StaticType::I32, StaticType::Reference(std_str)],
    );

    let card_cls = b.add_class("Lcom/example/media/PlayerCard;", AccessFlags::PUBLIC);
    b.class_set_super(card_cls, base_comp_v2);
    let ann_comp_v2 = b.add_annotation(ann_comp_v2_cls, vec![]);
    b.class_add_runtime_annotation(card_cls, ann_comp_v2);

    let s_init_ctrl = b.intern_string("default");
    let f_ctrl = b.add_field(
        card_cls,
        "controllerId",
        StaticType::Reference(std_str),
        AccessFlags::PRIVATE,
        Some(StaticFieldInit::String(s_init_ctrl)),
    );

    // Non-synthetic user method `setController(ctrl: string): void` (name appears in dynamic
    // `ViewPU` tables, MUST be preserved on non-synthetic static ArkTS 1.2 struct!).
    let m_set_ctrl = b.add_method(
        card_cls,
        "setController",
        proto_void_str,
        AccessFlags::PUBLIC,
    );
    let p_ctrl = b.intern_string("ctrl");
    b.method_set_debug_info(
        m_set_ctrl,
        StaticMethodDebugDef {
            line_start: 12,
            param_names: vec![p_ctrl],
            ..StaticMethodDebugDef::default()
        },
    );
    b.method_set_body(
        m_set_ctrl,
        0,
        2,
        &[
            StaticBytecode::LdaObj(Reg(1)),
            StaticBytecode::StobjObj(Reg(0), f_ctrl.entity_id()),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode setController");

    // Non-synthetic user method `getParams(): string` (MUST also be preserved!).
    let m_get_params = b.add_method(card_cls, "getParams", proto_str_0, AccessFlags::PUBLIC);
    b.method_set_body(
        m_get_params,
        0,
        1,
        &[
            StaticBytecode::LdobjObj(Reg(0), f_ctrl.entity_id()),
            StaticBytecode::ReturnObj,
        ],
    )
    .expect("encode getParams");

    // Heterogeneous method parameter signature `(a: int, b: string): string` via `StaticAbcBuilder`!
    let m_hetero = b.add_method(
        card_cls,
        "formatTrack",
        proto_str_i32_str,
        AccessFlags::PUBLIC,
    );
    let p_a = b.intern_string("a");
    let p_b = b.intern_string("b");
    b.method_set_debug_info(
        m_hetero,
        StaticMethodDebugDef {
            line_start: 20,
            param_names: vec![p_a, p_b],
            ..StaticMethodDebugDef::default()
        },
    );
    // `num_vregs = 0`, `num_args = 3` (`v0 = this`, `v1 = a: int`, `v2 = b: string`).
    b.method_set_body(
        m_hetero,
        0,
        3,
        &[StaticBytecode::LdaObj(Reg(2)), StaticBytecode::ReturnObj],
    )
    .expect("encode formatTrack(a: int, b: string)");

    // `ets2panda` double-underscore internal plumbing + `SYNTHETIC` `rerender` MUST be suppressed.
    let m_reinit = b.add_method(
        card_cls,
        "__reInitializeConsume__Internal",
        proto_void_0,
        AccessFlags::PUBLIC,
    );
    b.method_set_body(m_reinit, 0, 1, &[StaticBytecode::ReturnVoid])
        .expect("encode __reInitializeConsume__Internal");

    let m_syn_rerender = b.add_method(
        card_cls,
        "rerender",
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(m_syn_rerender, 0, 1, &[StaticBytecode::ReturnVoid])
        .expect("encode synthetic rerender");

    let m_build = b.add_method(card_cls, "build", proto_void_0, AccessFlags::PUBLIC);
    b.method_set_body(m_build, 0, 1, &[StaticBytecode::ReturnVoid])
        .expect("encode build");

    let abc_bytes = b.finalize().expect("finalize PlayerCard .abc");
    let decoded = erek_abc::decode(&abc_bytes).expect("decode PlayerCard .abc");
    let ir = lift_file(&decoded).expect("lift PlayerCard .abc");
    assert!(erek_ir::verify_module(&ir).errors.is_empty());

    let dec = decompile_module(&ir, &arkui_emit_options());
    assert!(dec.stats.fallback_comments.is_empty());
    let text = &dec.text;

    assert!(
        text.contains("  setController(ctrl: string): void {\n    this.controllerId = ctrl;\n  }"),
        "non-synthetic `setController(ctrl: string): void` must be preserved:\n{text}"
    );
    assert!(
        text.contains("  getParams(): string {\n    return this.controllerId;\n  }"),
        "non-synthetic `getParams(): string` must be preserved:\n{text}"
    );
    assert!(
        text.contains("  formatTrack(a: int, b: string): string {\n    return b;\n  }"),
        "heterogeneous parameter types `(a: int, b: string)` must align 1-to-1 without shifting:\n{text}"
    );
    assert!(!text.contains("__reInitializeConsume__Internal"));
    assert!(!text.contains("rerender("));
}

#[test]
fn static_arkui_cross_package_and_non_interface_options_carriers_are_preserved() {
    let mut b = StaticAbcBuilder::new();
    let base_comp_v2 = b.add_external_class("Larkui/component/customComponent/CustomComponentV2;");
    let ann_comp_v2_cls = b.add_external_class("Larkui/annotations/index/ComponentV2;");
    let proto_void_0 = b.add_proto(StaticType::Void, &[]);
    let proto_i32_0 = b.add_proto(StaticType::I32, &[]);

    // Different package `pkg/a`: `Lpkg/a/__Options_Card;` MUST be preserved even though
    // `Lpkg/b/Card;` is a `@ComponentV2 struct`!
    let cross_pkg_opts = b.add_class(
        "Lpkg/a/__Options_Card;",
        AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
    );
    let _ = b.add_method(
        cross_pkg_opts,
        "%%get-id",
        proto_i32_0,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );

    // Same package `pkg/b`: `Lpkg/b/__Options_Card;` (INTERFACE) MUST be suppressed!
    let same_pkg_opts = b.add_class(
        "Lpkg/b/__Options_Card;",
        AccessFlags::PUBLIC | AccessFlags::INTERFACE | AccessFlags::ABSTRACT,
    );
    let _ = b.add_method(
        same_pkg_opts,
        "%%get-id",
        proto_i32_0,
        AccessFlags::PUBLIC | AccessFlags::ABSTRACT,
    );

    // Same package `pkg/b`, concrete non-synthetic user class `Lpkg/b/__Options_Card;` is tested
    // via `Lpkg/b/__Options_Widget;` alongside `@ComponentV2` `Lpkg/b/Widget;` (neither INTERFACE
    // nor SYNTHETIC nor referenced by `Widget` -> MUST be preserved!).
    let concrete_user_opts = b.add_class("Lpkg/b/__Options_Widget;", AccessFlags::PUBLIC);
    let m_ping = b.add_method(
        concrete_user_opts,
        "ping",
        proto_void_0,
        AccessFlags::PUBLIC,
    );
    b.method_set_body(m_ping, 0, 1, &[StaticBytecode::ReturnVoid])
        .expect("encode __Options_Widget.ping");

    let ann_comp_v2 = b.add_annotation(ann_comp_v2_cls, vec![]);
    for desc in ["Lpkg/b/Card;", "Lpkg/b/Widget;"] {
        let comp = b.add_class(desc, AccessFlags::PUBLIC);
        b.class_set_super(comp, base_comp_v2);
        b.class_add_runtime_annotation(comp, ann_comp_v2);
        let mb = b.add_method(comp, "build", proto_void_0, AccessFlags::PUBLIC);
        b.method_set_body(mb, 0, 1, &[StaticBytecode::ReturnVoid])
            .expect("encode build");
    }

    let abc_bytes = b.finalize().expect("finalize cross-pkg options .abc");
    let decoded = erek_abc::decode(&abc_bytes).expect("decode cross-pkg options .abc");
    let ir = lift_file(&decoded).expect("lift cross-pkg options .abc");
    assert!(erek_ir::verify_module(&ir).errors.is_empty());

    let opts = arkui_emit_options();
    let split = decompile_module_split(&ir, &opts);
    let paths: Vec<&str> = split.files.iter().map(|f| f.rel_path.as_str()).collect();
    assert_eq!(paths, vec!["pkg/a.ets", "pkg/b.ets"]);

    assert!(
        split.files[0]
            .text
            .contains("export interface __Options_Card {"),
        "cross-package `Lpkg/a/__Options_Card;` must be preserved in pkg/a.ets:\n{}",
        split.files[0].text
    );
    assert!(
        !split.files[1].text.contains("__Options_Card"),
        "same-package interface `Lpkg/b/__Options_Card;` must be suppressed in pkg/b.ets:\n{}",
        split.files[1].text
    );
    assert!(
        split.files[1]
            .text
            .contains("export class __Options_Widget {"),
        "non-interface, non-synthetic, unreferenced `Lpkg/b/__Options_Widget;` must be preserved:\n{}",
        split.files[1].text
    );
}

#[test]
fn static_arkui_preserves_non_trampoline_build_and_parameterized_underscore_build() {
    let mut b = StaticAbcBuilder::new();
    let std_str = b.add_external_class(STATIC_ETS_STRING_CLASS_DESCRIPTOR);
    let base_comp_v2 = b.add_external_class("Larkui/component/customComponent/CustomComponentV2;");
    let ui_column = b.add_external_class("Larkui/component/column/Column;");
    let ann_comp_v2_cls = b.add_external_class("Larkui/annotations/index/ComponentV2;");

    let proto_void_0 = b.add_proto(StaticType::Void, &[]);
    let proto_str_str = b.add_proto(
        StaticType::Reference(std_str),
        &[StaticType::Reference(std_str)],
    );

    let ext_col_create = b.add_external_method(
        ui_column,
        "create",
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );
    let ext_col_pop = b.add_external_method(
        ui_column,
        "pop",
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC,
    );

    let ann_comp_v2 = b.add_annotation(ann_comp_v2_cls, vec![]);

    // Case 1: `build()` executes extra statements around `this._build()` -> MUST NOT fold!
    let c1 = b.add_class(
        "Lcom/example/delegation/WrappedBuildCard;",
        AccessFlags::PUBLIC,
    );
    b.class_set_super(c1, base_comp_v2);
    b.class_add_runtime_annotation(c1, ann_comp_v2);

    let m_c1_ubuild = b.add_method(c1, "_build", proto_void_0, AccessFlags::PUBLIC);
    b.method_set_body(
        m_c1_ubuild,
        0,
        1,
        &[
            StaticBytecode::CallShort(ext_col_pop.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode c1._build");

    let m_c1_build = b.add_method(c1, "build", proto_void_0, AccessFlags::PUBLIC);
    b.method_set_body(
        m_c1_build,
        0,
        1,
        &[
            StaticBytecode::CallShort(ext_col_create.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::CallVirtShort(m_c1_ubuild.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode c1.build with extra Column.create()");

    // Case 2: `_build(ctx: string): string` uses formal parameter `ctx` -> MUST NOT fold into `build()`!
    let c2 = b.add_class(
        "Lcom/example/delegation/ParamUnderscoreBuildCard;",
        AccessFlags::PUBLIC,
    );
    b.class_set_super(c2, base_comp_v2);
    b.class_add_runtime_annotation(c2, ann_comp_v2);

    let m_c2_ubuild = b.add_method(c2, "_build", proto_str_str, AccessFlags::PUBLIC);
    let p_ctx = b.intern_string("ctx");
    b.method_set_debug_info(
        m_c2_ubuild,
        StaticMethodDebugDef {
            line_start: 30,
            param_names: vec![p_ctx],
            ..StaticMethodDebugDef::default()
        },
    );
    b.method_set_body(
        m_c2_ubuild,
        0,
        2,
        &[StaticBytecode::LdaObj(Reg(1)), StaticBytecode::ReturnObj],
    )
    .expect("encode c2._build(ctx)");

    let abc_bytes = b.finalize().expect("finalize build delegation .abc");
    let decoded = erek_abc::decode(&abc_bytes).expect("decode build delegation .abc");
    let ir = lift_file(&decoded).expect("lift build delegation .abc");
    assert!(erek_ir::verify_module(&ir).errors.is_empty());

    let dec = decompile_module(&ir, &arkui_emit_options());
    assert!(dec.stats.fallback_comments.is_empty());
    let text = &dec.text;

    assert!(
        text.contains("export struct WrappedBuildCard {\n  build() {\n    Column.create();\n    this._build();\n  }\n  _build(): void {\n    Column.pop();\n  }\n}"),
        "non-trampoline `build()` must keep both `build()` statements and `_build(): void`:\n{text}"
    );
    assert!(
        text.contains("export struct ParamUnderscoreBuildCard {\n  _build(ctx: string): string {\n    return ctx;\n  }\n}"),
        "parameter-using `_build(ctx: string)` must not fold into parameterless `build()`:\n{text}"
    );
}

#[test]
fn static_arkui_this_backing_local_var_and_custom_accessor_backing_retention() {
    // 1. Static IR with a string literal containing `"this.__backing_count"`, a `this.__backing_count`
    //    member read, and a bare local parameter named `__backing_count`:
    //    - `this.__backing_count` member read MUST rewrite to `this.count`
    //    - string literal and bare local `__backing_count` MUST NOT be renamed!
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let base_comp_v2 = ir_add_static_class(
        &mut m,
        "Larkui/component/customComponent/CustomComponentV2;",
        "CustomComponentV2",
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let ann_comp_v2 = ir_add_static_class(
        &mut m,
        "Larkui/annotations/index/ComponentV2;",
        "ComponentV2",
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ANNOTATION | Modifiers::EXTERNAL,
    );
    let ann_local = ir_add_static_class(
        &mut m,
        "Larkui/annotations/index/Local;",
        "Local",
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ANNOTATION | Modifiers::EXTERNAL,
    );
    let str_cls = ir_add_static_class(
        &mut m,
        "Lstd/core/String;",
        "String",
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let helper_cls = ir_add_static_class(
        &mut m,
        "Lcom/example/backing/Fmt;",
        "Fmt",
        Modifiers::PUBLIC | Modifiers::EXTERNAL,
    );
    let (fn_tag, _) = ir_add_static_method(
        &mut m,
        helper_cls,
        "tag",
        Modifiers::PUBLIC | Modifiers::STATIC | Modifiers::EXTERNAL,
        vec![
            Ty::Static(StaticTy::Reference(str_cls)),
            Ty::Static(StaticTy::I32),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Reference(str_cls)),
        &[],
    );

    let comp_cid = ir_add_static_class(
        &mut m,
        "Lcom/example/backing/TemplateCard;",
        "TemplateCard",
        Modifiers::PUBLIC,
    );
    m.classes[comp_cid.index()].super_class = Some(base_comp_v2);
    m.classes[comp_cid.index()].annotations.push(Annotation {
        class: ann_comp_v2,
        elements: vec![],
    });

    let cid_zero = m.consts.intern(Const::Int64(0));
    let sym_backing_count = m.sym.intern("__backing_count");
    let fld_backing_count = FieldId::new(0);
    m.classes[comp_cid.index()].fields.push(FieldData {
        name: sym_backing_count,
        ty: Ty::Static(StaticTy::I32),
        modifiers: Modifiers::PRIVATE,
        initial_value: Some(cid_zero),
        annotations: vec![Annotation {
            class: ann_local,
            elements: vec![],
        }],
    });

    // Method `renderText(__backing_count: int): string` returning
    // `Fmt.tag("literal=this.__backing_count", this.__backing_count, __backing_count)`:
    // - string literal `"literal=this.__backing_count"` MUST stay untouched
    // - member load `this.__backing_count` MUST rewrite to `this.count`
    // - local parameter `__backing_count` MUST stay `__backing_count`!
    let (fn_render_text, rparams) = ir_add_static_method(
        &mut m,
        comp_cid,
        "renderText",
        Modifiers::PUBLIC,
        vec![
            Ty::Static(StaticTy::Reference(comp_cid)),
            Ty::Static(StaticTy::I32),
        ],
        Ty::Static(StaticTy::Reference(str_cls)),
        &["__backing_count"],
    );
    {
        let b0 = ir_add_block(&mut m, fn_render_text);
        let s_lit = m.sym.intern("literal=this.__backing_count");
        let c_lit = m.consts.intern(Const::String(s_lit));
        let v_lit = ir_push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::Reference(str_cls)),
            Op::LoadConst(c_lit),
        );
        let v_field = ir_push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::I32),
            Op::LoadField {
                obj: rparams[0],
                class: comp_cid,
                field: fld_backing_count,
            },
        );
        let v_res = ir_push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::Reference(str_cls)),
            Op::CallStatic {
                callee: fn_tag,
                args: Box::new([v_lit, v_field, rparams[1]]),
            },
        );
        ir_push_void(&mut m, b0, Op::Return { value: Some(v_res) });
    }

    let (fn_build, _) = ir_add_static_method(
        &mut m,
        comp_cid,
        "build",
        Modifiers::PUBLIC,
        vec![Ty::Static(StaticTy::Reference(comp_cid))],
        Ty::Static(StaticTy::Void),
        &[],
    );
    {
        let b0 = ir_add_block(&mut m, fn_build);
        ir_push_void(&mut m, b0, Op::Return { value: None });
    }

    assert!(erek_ir::verify_module(&m).errors.is_empty());
    let dec_local = decompile_module(&m, &arkui_emit_options());
    assert!(
        dec_local.text.contains(
            "  renderText(__backing_count: int): string {\n    return Fmt.tag(\"literal=this.__backing_count\", this.count, __backing_count);\n  }"
        ),
        "expected `this.__backing_count` to rewrite to `this.count` while leaving string literal and bare local `__backing_count` untouched:\n{}",
        dec_local.text
    );

    // 2. `StaticAbcBuilder`: `@ObservedV2 class CustomAccessorModel` with
    //    `%%property-custom: int = 5` and non-trivial `%%get-custom(): int` returning
    //    `this.__property_custom + 1` -> MUST retain `private __property_custom: int = 5;`!
    let mut b = StaticAbcBuilder::new();
    let std_obj = b.add_external_class("Lstd/core/Object;");
    let ann_obs_v2_cls = b.add_external_class("Larkui/annotations/index/ObservedV2;");
    let ann_trace_cls = b.add_external_class("Larkui/annotations/index/Trace;");

    let proto_i32_0 = b.add_proto(StaticType::I32, &[]);
    let proto_void_i32 = b.add_proto(StaticType::Void, &[StaticType::I32]);

    let obs_cls = b.add_class(
        "Lcom/example/accessor/CustomAccessorModel;",
        AccessFlags::PUBLIC,
    );
    b.class_set_super(obs_cls, std_obj);
    let ann_obs_v2 = b.add_annotation(ann_obs_v2_cls, vec![]);
    let ann_trace = b.add_annotation(ann_trace_cls, vec![]);
    b.class_add_runtime_annotation(obs_cls, ann_obs_v2);

    // Folded `@Trace score: int = 7;` (backing field `__backing_score` MUST be elided).
    let f_backing_score = b.add_field(
        obs_cls,
        "__backing_score",
        StaticType::I32,
        AccessFlags::PRIVATE,
        Some(StaticFieldInit::I32(7)),
    );
    b.field_add_runtime_annotation(f_backing_score, ann_trace);
    let m_get_score = b.add_method(
        obs_cls,
        "%%get-score",
        proto_i32_0,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(
        m_get_score,
        0,
        1,
        &[
            StaticBytecode::Ldobj(Reg(0), f_backing_score.entity_id()),
            StaticBytecode::Return,
        ],
    )
    .expect("encode %%get-score");
    let m_set_score = b.add_method(
        obs_cls,
        "%%set-score",
        proto_void_i32,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(
        m_set_score,
        0,
        2,
        &[
            StaticBytecode::Lda(Reg(1)),
            StaticBytecode::Stobj(Reg(0), f_backing_score.entity_id()),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode %%set-score");

    // Unfolded custom property `%%property-custom: int = 5` + non-trivial `%%get-custom`
    // returning `this.__property_custom + 1` -> backing field MUST be retained!
    let f_prop_custom = b.add_field(
        obs_cls,
        "%%property-custom",
        StaticType::I32,
        AccessFlags::PRIVATE,
        Some(StaticFieldInit::I32(5)),
    );
    let m_get_custom = b.add_method(obs_cls, "%%get-custom", proto_i32_0, AccessFlags::PUBLIC);
    b.method_set_body(
        m_get_custom,
        2,
        1,
        &[
            StaticBytecode::Ldobj(Reg(2), f_prop_custom.entity_id()),
            StaticBytecode::Sta(Reg(0)),
            static_insn::Movi::new(Reg(1), Imm(1)),
            StaticBytecode::Add(Reg(0), Reg(1)),
            StaticBytecode::Return,
        ],
    )
    .expect("encode non-trivial %%get-custom");

    let abc_bytes = b.finalize().expect("finalize CustomAccessorModel .abc");
    let decoded = erek_abc::decode(&abc_bytes).expect("decode CustomAccessorModel .abc");
    let ir = lift_file(&decoded).expect("lift CustomAccessorModel .abc");
    assert!(erek_ir::verify_module(&ir).errors.is_empty());

    let dec_accessor = decompile_module(&ir, &arkui_emit_options());
    assert!(dec_accessor.stats.fallback_comments.is_empty());
    let text = &dec_accessor.text;

    assert!(
        text.contains("  @Trace score: int = 7;"),
        "expected folded @Trace score: int = 7:\n{text}"
    );
    assert!(
        !text.contains("__backing_score"),
        "folded __backing_score must be elided:\n{text}"
    );
    assert!(
        text.contains("  private __property_custom: int = 5;"),
        "backing field referenced by non-folded custom getter must remain declared:\n{text}"
    );
    assert!(
        text.contains("  get custom(): int {\n    return this.__property_custom + 1")
            && !text.contains("this.custom + 1"),
        "custom getter must read `this.__property_custom` without infinite self-recursion:\n{text}"
    );
}

#[test]
fn static_arkui_ctor_local_bindings_and_temps_never_leak_dangling_field_initializers() {
    // 1. `StaticAbcBuilder` end-to-end: `<ctor>` binds a multi-use local `const t = Cfg.load();`
    //    followed by `this.x = t.y; this.backup = t.y;` -> MUST NOT hoist `= t.y` onto `x` or
    //    `backup`, keeping the constructor body intact!
    let mut b = StaticAbcBuilder::new();
    let std_obj = b.add_external_class("Lstd/core/Object;");
    let ann_obs_v2_cls = b.add_external_class("Larkui/annotations/index/ObservedV2;");
    let ann_trace_cls = b.add_external_class("Larkui/annotations/index/Trace;");

    let cfg_cls = b.add_class("Lcom/example/cfg/Cfg;", AccessFlags::PUBLIC);
    b.class_set_super(cfg_cls, std_obj);
    let f_cfg_y = b.add_field(cfg_cls, "y", StaticType::I32, AccessFlags::PUBLIC, None);

    let proto_void_0 = b.add_proto(StaticType::Void, &[]);
    let proto_i32_0 = b.add_proto(StaticType::I32, &[]);
    let proto_void_i32 = b.add_proto(StaticType::Void, &[StaticType::I32]);
    let proto_cfg_0 = b.add_proto(StaticType::Reference(cfg_cls), &[]);

    let ext_obj_ctor = b.add_external_method(
        std_obj,
        STATIC_ETS_CTOR_NAME,
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    let m_cfg_load = b.add_method(
        cfg_cls,
        "load",
        proto_cfg_0,
        AccessFlags::PUBLIC | AccessFlags::STATIC | AccessFlags::NATIVE,
    );

    let model_cls = b.add_class("Lcom/example/cfg/LocalCfgModel;", AccessFlags::PUBLIC);
    b.class_set_super(model_cls, std_obj);
    let ann_obs_v2 = b.add_annotation(ann_obs_v2_cls, vec![]);
    let ann_trace = b.add_annotation(ann_trace_cls, vec![]);
    b.class_add_runtime_annotation(model_cls, ann_obs_v2);

    let f_backing_x = b.add_field(
        model_cls,
        "__backing_x",
        StaticType::I32,
        AccessFlags::PRIVATE,
        None,
    );
    b.field_add_runtime_annotation(f_backing_x, ann_trace);
    let f_backup = b.add_field(
        model_cls,
        "backup",
        StaticType::I32,
        AccessFlags::PUBLIC,
        None,
    );

    let m_get_x = b.add_method(
        model_cls,
        "%%get-x",
        proto_i32_0,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(
        m_get_x,
        0,
        1,
        &[
            StaticBytecode::Ldobj(Reg(0), f_backing_x.entity_id()),
            StaticBytecode::Return,
        ],
    )
    .expect("encode %%get-x");
    let m_set_x = b.add_method(
        model_cls,
        "%%set-x",
        proto_void_i32,
        AccessFlags::PUBLIC | AccessFlags::SYNTHETIC,
    );
    b.method_set_body(
        m_set_x,
        0,
        2,
        &[
            StaticBytecode::Lda(Reg(1)),
            StaticBytecode::Stobj(Reg(0), f_backing_x.entity_id()),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode %%set-x");

    let m_ctor = b.add_method(
        model_cls,
        STATIC_ETS_CTOR_NAME,
        proto_void_0,
        AccessFlags::PUBLIC | AccessFlags::CONSTRUCTOR,
    );
    // `v0 = t: Cfg`, `v1 = y_val: i32`, `v2 = this`
    b.method_set_body(
        m_ctor,
        2,
        1,
        &[
            StaticBytecode::CallShort(ext_obj_ctor.entity_id(), Reg(2), Reg(0)),
            StaticBytecode::CallShort(m_cfg_load.entity_id(), Reg(0), Reg(0)),
            StaticBytecode::StaObj(Reg(0)),
            StaticBytecode::Ldobj(Reg(0), f_cfg_y.entity_id()),
            StaticBytecode::Sta(Reg(1)),
            StaticBytecode::CallVirtShort(m_set_x.entity_id(), Reg(2), Reg(1)),
            StaticBytecode::Ldobj(Reg(0), f_cfg_y.entity_id()),
            StaticBytecode::Stobj(Reg(2), f_backup.entity_id()),
            StaticBytecode::ReturnVoid,
        ],
    )
    .expect("encode LocalCfgModel.<ctor>");

    let abc_bytes = b.finalize().expect("finalize LocalCfgModel .abc");
    let decoded = erek_abc::decode(&abc_bytes).expect("decode LocalCfgModel .abc");
    let ir = lift_file(&decoded).expect("lift LocalCfgModel .abc");
    assert!(erek_ir::verify_module(&ir).errors.is_empty());

    let dec = decompile_module(&ir, &arkui_emit_options());
    assert!(dec.stats.fallback_comments.is_empty());
    let text = &dec.text;

    assert!(
        text.contains("  @Trace x: int;\n") && text.contains("  backup: int;\n"),
        "ctor-local `t.y` must never hoist dangling local references onto class fields:\n{text}"
    );
    assert!(
        text.contains("  constructor() {\n") && text.contains("Cfg.load()"),
        "ctor-local binding and field stores must remain inside constructor():\n{text}"
    );

    // 2. Static IR test with two `<ctor>`-local `const` bindings:
    //    (a) `const base = 10;` used in subexpressions `this.sum = base + 5; this.twice = base + base;`
    //        -> substitutes `10` into subexpressions (`sum: int = 15;` or `10 + 5;`) with zero
    //           dangling `base` identifier!
    //    (b) `const obj = new Pair(); this.fromObj = obj.y;` on a second class -> refuses to
    //        hoist `obj.y`, keeping `constructor()` intact!
    let mut m = Module::with_dialect(Dialect::StaticArkTS);
    let ann_obs = ir_add_static_class(
        &mut m,
        "Larkui/annotations/index/ObservedV2;",
        "ObservedV2",
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ANNOTATION | Modifiers::EXTERNAL,
    );
    let ann_tr = ir_add_static_class(
        &mut m,
        "Larkui/annotations/index/Trace;",
        "Trace",
        Modifiers::PUBLIC | Modifiers::INTERFACE | Modifiers::ANNOTATION | Modifiers::EXTERNAL,
    );

    let pure_cls = ir_add_static_class(
        &mut m,
        "Lcom/example/cfg/PureSubexprModel;",
        "PureSubexprModel",
        Modifiers::PUBLIC,
    );
    m.classes[pure_cls.index()].annotations.push(Annotation {
        class: ann_obs,
        elements: vec![],
    });
    let sym_sum = m.sym.intern("sum");
    let sym_twice = m.sym.intern("twice");
    let fld_sum = FieldId::new(0);
    let fld_twice = FieldId::new(1);
    m.classes[pure_cls.index()].fields.push(FieldData {
        name: sym_sum,
        ty: Ty::Static(StaticTy::I32),
        modifiers: Modifiers::PUBLIC,
        initial_value: None,
        annotations: vec![Annotation {
            class: ann_tr,
            elements: vec![],
        }],
    });
    m.classes[pure_cls.index()].fields.push(FieldData {
        name: sym_twice,
        ty: Ty::Static(StaticTy::I32),
        modifiers: Modifiers::PUBLIC,
        initial_value: None,
        annotations: vec![],
    });
    let (fn_pure_ctor, cparams) = ir_add_static_method(
        &mut m,
        pure_cls,
        "<ctor>",
        Modifiers::PUBLIC,
        vec![Ty::Static(StaticTy::Reference(pure_cls))],
        Ty::Static(StaticTy::Void),
        &[],
    );
    m.func_mut(fn_pure_ctor).unwrap().kind = FunctionKind::Constructor;
    {
        let b0 = ir_add_block(&mut m, fn_pure_ctor);
        let c10 = m.consts.intern(Const::Int64(10));
        let c5 = m.consts.intern(Const::Int64(5));
        // Multi-use `v_base` forces Stage A to materialize a local temporary!
        let v_base = ir_push_val(&mut m, b0, Ty::Static(StaticTy::I32), Op::LoadConst(c10));
        let v_5 = ir_push_val(&mut m, b0, Ty::Static(StaticTy::I32), Op::LoadConst(c5));
        let v_sum = ir_push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: v_base,
                rhs: v_5,
            },
        );
        ir_push_void(
            &mut m,
            b0,
            Op::StoreField {
                obj: cparams[0],
                class: pure_cls,
                field: fld_sum,
                val: v_sum,
            },
        );
        let v_twice = ir_push_val(
            &mut m,
            b0,
            Ty::Static(StaticTy::I32),
            Op::StaticBinary {
                op: StaticBinOp::Add,
                ty: StaticScalarTy::I32,
                lhs: v_base,
                rhs: v_base,
            },
        );
        ir_push_void(
            &mut m,
            b0,
            Op::StoreField {
                obj: cparams[0],
                class: pure_cls,
                field: fld_twice,
                val: v_twice,
            },
        );
        ir_push_void(&mut m, b0, Op::Return { value: None });
    }

    assert!(erek_ir::verify_module(&m).errors.is_empty());
    let dec_pure = decompile_module(&m, &arkui_emit_options());
    assert!(
        dec_pure.text.contains("  @Trace sum: int = 10 + 5;\n")
            && dec_pure.text.contains("  twice: int = 10 + 10;\n")
            && !dec_pure.text.contains("constructor("),
        "multi-use pure local constant in <ctor> must substitute cleanly into subexpressions and elide the drained constructor:\n{}",
        dec_pure.text
    );
}
