//! Shared hermetic `.hap` ZIP, `.abc`, and `v99` `.hbc` synthesis helpers for
//! cross-VM hybrid RNOH (`.abc` OpenHarmony + `.hbc` React Native) L1
//! integration tests (`ADR-26` §3, `ADR-27`, `#111`, `#125`).

#![allow(
    dead_code,
    reason = "shared integration test helpers used selectively across hbc-pipeline suites"
)]

use std::sync::{Arc, OnceLock};

use erek_abc::decode as decode_abc;
use erek_abc_ir::lift::lift_file;
use erek_analysis::bridge::BridgeLinkReport;
use erek_analysis::callgraph::ReactiveModelIndex;
use erek_analysis::module_link::{ModuleLinkTable, SpecifierPolicyChain};
use erek_hbc::HbcFile;
use erek_hbc_ir::lift::lift_hbc;
use erek_ir::{Module, verify_module};
use erek_model_ohos::{OHOS_SPECIFIER_POLICY, ohos_bridge_host_platform_model, ohos_preset};
use erek_model_rn::{RN_SPECIFIER_POLICY, rn_platform_model, rn_preset};
use erek_pkg::{
    BytecodeKind, ContainerKind, ModulePartition, StoredZipBuilder, UnpackedPackage,
    unpack_and_partition,
};
use erek_taint::driver::{PreparedModule, TaintConfig, TaintReport, run_taint_prepared};
use erek_taint::platform::{
    CompositePlatform, TaintPlatformModel, apply_taint_config, compose_taint_configs,
};

pub const RNOH_MODULE_JSON: &[u8] = br#"{
  "module": {
    "name": "entry",
    "type": "entry",
    "srcEntry": "./ets/entryability/EntryAbility.ets",
    "abilities": [
      {
        "name": "EntryAbility",
        "srcEntry": "./ets/entryability/EntryAbility.ets"
      }
    ]
  }
}"#;

/// Build an in-memory STORED `.hap` ZIP archive from `(entry_name, bytes)` pairs.
pub fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut b = StoredZipBuilder::new();
    for &(name, data) in entries {
        b.add_file(name, data).expect("valid STORED zip entry");
    }
    b.finish().expect("finish STORED zip")
}

pub type NamedModule = (String, Module);
pub type LiftedRnohHap = (Vec<NamedModule>, Vec<NamedModule>, ModulePartition);

/// Shared channel-bound `CompositePlatform` pairing `ohos_bridge_host_platform_model()`
/// + `rn_platform_model()` with zero cross-model crate dependency.
pub fn rnoh_composite_platform() -> &'static Arc<CompositePlatform> {
    static PLATFORM: OnceLock<Arc<CompositePlatform>> = OnceLock::new();
    PLATFORM.get_or_init(|| {
        Arc::new(CompositePlatform::new(vec![
            ohos_bridge_host_platform_model(),
            rn_platform_model(),
        ]))
    })
}

/// Shared `Arc<dyn TaintPlatformModel>` view of [`rnoh_composite_platform`].
pub fn rnoh_platform_model() -> Arc<dyn TaintPlatformModel> {
    Arc::clone(rnoh_composite_platform()) as Arc<dyn TaintPlatformModel>
}

/// Composed `OHOS_SPECIFIER_POLICY` + `RN_SPECIFIER_POLICY` chain.
pub fn rnoh_specifier_chain() -> SpecifierPolicyChain {
    SpecifierPolicyChain::from_policies([OHOS_SPECIFIER_POLICY, RN_SPECIFIER_POLICY])
}

/// Build a `TaintConfig` combining `ohos_preset()` and `rn_preset()` under
/// `CompositePlatform(OhosBridgeHost + Rn)`.
pub fn rnoh_preset() -> TaintConfig {
    let mut cfg = compose_taint_configs(Vec::new(), &[ohos_preset(), rn_preset()]);
    cfg.platform_model = Some(rnoh_platform_model());
    cfg
}

/// Idempotently merge `ohos_preset()` + `rn_preset()` + `CompositePlatform(OhosBridgeHost + Rn)`
/// onto `config`.
pub fn apply_rnoh_preset(config: &mut TaintConfig) {
    config.lifecycle_harness = true;
    config.platform_model = Some(rnoh_platform_model());
    apply_taint_config(config, &ohos_preset());
    apply_taint_config(config, &rn_preset());
}

/// Build a merged `ReactiveModelIndex` through `CompositePlatform(OhosBridgeHost + Rn)`.
pub fn build_rnoh_reactive_index(module: &Module, links: &ModuleLinkTable) -> ReactiveModelIndex {
    rnoh_platform_model().build_reactive_model(module, links)
}

/// Link `.abc` host modules and `.hbc` guest modules via the shared `CompositePlatform`.
pub fn link_rnoh_modules(
    abc_modules: Vec<(String, Module)>,
    hbc_modules: Vec<(String, Module)>,
) -> (Module, BridgeLinkReport) {
    rnoh_composite_platform().link_bridge_modules(abc_modules, hbc_modules)
}

/// Link tagged `(name, BytecodeKind, Module)` modules via `link_rnoh_modules`.
pub fn link_rnoh_tagged_modules<I>(modules: I) -> (Module, BridgeLinkReport)
where
    I: IntoIterator<Item = (String, BytecodeKind, Module)>,
{
    let mut abc_modules = Vec::new();
    let mut hbc_modules = Vec::new();
    for (name, kind, m) in modules {
        match kind {
            BytecodeKind::Abc => abc_modules.push((name, m)),
            BytecodeKind::Hbc | BytecodeKind::HbcDelta => hbc_modules.push((name, m)),
        }
    }
    link_rnoh_modules(abc_modules, hbc_modules)
}

/// Link `.abc` + `.hbc` modules via `link_rnoh_modules` and run whole-program IFDS taint.
pub fn run_rnoh_taint(
    abc_modules: Vec<(String, Module)>,
    hbc_modules: Vec<(String, Module)>,
    config: &TaintConfig,
) -> (Module, TaintReport, BridgeLinkReport) {
    let (linked, link_report) = link_rnoh_modules(abc_modules, hbc_modules);
    let prepared = PreparedModule::owned(linked, config);
    let taint_report = run_taint_prepared(&prepared, config);
    (prepared.into_module(), taint_report, link_report)
}

/// Build a canonical RNOH Stage `.hap` (`module.json` + `ets/modules.abc` +
/// `resources/rawfile/bundle.harmony.js`), unpack via `erek_pkg::unpack_and_partition`,
/// and lift all `.abc` + `.hbc` payloads into verified `erek_ir::Module`s.
pub fn build_and_lift_rnoh_hap(abc_bytes: &[u8], hbc_bytes: &[u8]) -> LiftedRnohHap {
    let hap = build_stored_zip(&[
        ("module.json", RNOH_MODULE_JSON),
        ("ets/modules.abc", abc_bytes),
        ("resources/rawfile/bundle.harmony.js", hbc_bytes),
    ]);
    let UnpackedPackage {
        modules: pkg_mods,
        partition: layout,
    } = unpack_and_partition(&hap).expect("unpack RNOH .hap");
    assert!(
        layout.is_hybrid_abc_hbc(),
        "expected hybrid .abc + .hbc container layout: {layout:?}"
    );
    assert_eq!(layout.abc_indices.len(), 1);
    assert_eq!(layout.hbc_indices.len(), 1);

    let mut abc_ir = Vec::new();
    for &idx in &layout.abc_indices {
        let pm = &pkg_mods[idx];
        assert_eq!(pm.container_kind, ContainerKind::HarmonyModule);
        let decoded = decode_abc(pm.data.as_slice()).expect("decode .abc");
        let lifted = lift_file(&decoded).expect("lift .abc");
        assert!(
            verify_module(&lifted).is_ok(),
            "lifted .abc failed verify_module"
        );
        abc_ir.push((pm.entry_name.clone(), lifted));
    }
    let mut hbc_ir = Vec::new();
    for &idx in &layout.hbc_indices {
        let pm = &pkg_mods[idx];
        let decoded = HbcFile::decode(pm.data.as_slice()).expect("decode v99 .hbc");
        let lifted = lift_hbc(&decoded).expect("lift v99 .hbc");
        assert!(
            verify_module(&lifted).is_ok(),
            "lifted .hbc failed verify_module"
        );
        hbc_ir.push((pm.entry_name.clone(), lifted));
    }
    (abc_ir, hbc_ir, layout)
}

/// Assemble pandasm `.pa` text into a binary `.abc` container via
/// `erek_abc::pandasm::parse_file` + `erek_abc::encode`.
pub fn assemble_abc(pa_text: &str, async_methods: &[&str]) -> Vec<u8> {
    let mut file = erek_abc::pandasm::parse_file(pa_text.as_bytes()).expect("parse pandasm");
    if !async_methods.is_empty() {
        for cls in file.classes.values_mut() {
            for m in &mut cls.methods {
                if let Some(name) = file.strings.resolve(m.name)
                    && async_methods.contains(&name)
                {
                    m.function_kind = erek_abc::FunctionKind::AsyncFunction;
                }
            }
        }
    }
    erek_abc::encode(&file).expect("encode .abc")
}

/// Synthesize an in-memory ArkTS `.abc` container defining:
/// - `BridgeLauncherTurboModule` (`openWant(url)` -> `this.ctx.uiAbilityContext.startAbility(url)`
///   + `@ohos.file.fs.openSync(url)`), and
/// - `PushBridgeTurboModule` (`dispatchPush()` -> `@ohos.identifier.oaid.getOAID()`
///   -> `this.ctx.rnInstance.emitDeviceEvent("onPushSecret", secret)`).
pub fn synth_launcher_and_push_abc() -> Vec<u8> {
    const PA: &str = r#"# source binary: modules.abc

# ====================
# LITERALS

0 0x100 { 2 [
	MODULE_REQUEST_ARRAY: {
		0 : @ohos.file.fs,
		1 : @ohos.identifier.oaid,
	};
	ModuleTag: REGULAR_IMPORT, local_name: fs, import_name: default, module_request: @ohos.file.fs;
	ModuleTag: REGULAR_IMPORT, local_name: getOAID, import_name: getOAID, module_request: @ohos.identifier.oaid;
]}
1 0x200 { 4 [ string:"openWant", method:openWant, method_affiliate:1, i32:1, ]}
2 0x300 { 4 [ string:"dispatchPush", method:dispatchPush, method_affiliate:0, i32:1, ]}

# ====================
# RECORDS

.record _ESModuleRecord {
	u32 EntryArkTs = 0x100
}

# ====================
# METHODS

.language ECMAScript
.function any BridgeLauncherTurboModule(any a0, any a1, any a2, any a3) <static> {
	lda a2
	return
}

.language ECMAScript
.function any PushBridgeTurboModule(any a0, any a1, any a2, any a3) <static> {
	lda a2
	return
}

.language ECMAScript
.function any openWant(any a0, any a1, any a2, any a3) <static> {
	lda a2
	ldobjbyname 0x0, "ctx"
	ldobjbyname 0x1, "uiAbilityContext"
	sta v0
	ldobjbyname 0x2, "startAbility"
	callthis1 0x3, v0, a3
	ldexternalmodulevar 0x0
	sta v1
	ldobjbyname 0x4, "openSync"
	callthis1 0x5, v1, a3
	returnundefined
}

.language ECMAScript
.function any dispatchPush(any a0, any a1, any a2) <static> {
	ldexternalmodulevar 0x1
	callarg0 0x0
	sta v0
	lda.str "onPushSecret"
	sta v1
	lda a2
	ldobjbyname 0x1, "ctx"
	ldobjbyname 0x2, "rnInstance"
	sta v2
	ldobjbyname 0x3, "emitDeviceEvent"
	callthis2 0x4, v2, v1, v0
	returnundefined
}

.language ECMAScript
.function any func_main_0(any a0, any a1, any a2) <static> {
	tryldglobalbyname 0x0, "UITurboModule"
	sta v0
	defineclasswithbuffer 0x1, BridgeLauncherTurboModule:(any,any,any,any), { 4 [ string:"openWant", method:openWant, method_affiliate:1, i32:1, ]}, 0x0, v0
	defineclasswithbuffer 0x2, PushBridgeTurboModule:(any,any,any,any), { 4 [ string:"dispatchPush", method:dispatchPush, method_affiliate:0, i32:1, ]}, 0x0, v0
	returnundefined
}

# ====================
# STRING

"#;
    assemble_abc(PA, &[])
}
