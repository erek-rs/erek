use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use erek_ir::consts::Const;
use erek_ir::function::{Block, FunctionData, Inst, Value, ValueDef};
use erek_ir::id::{BlockId, ClassId, FuncId, InstId, ValueId};
use erek_ir::module::{
    ClassData, ClassRole, EsModule, FunctionKind, ImportDecl, Modifiers, Module, ModuleRecord,
    ModuleRecordKind, ModuleRequest,
};
use erek_ir::op::{CallKind, ModuleVarKind, Op};
use erek_ir::ty::Ty;

use super::{
    AnalysisPlatform, CallbackPayloadSlot, ChannelRegistry, JsBridgeRegistrationSpec,
    PlatformNameRules, TaintPlatformModel,
};
use crate::driver::{PreparedModule, SinkSpec, SourceSpec, TaintConfig, run_taint};
use crate::summary::{Endpoint, Summary};

#[derive(Debug)]
struct StubRules;

const BAG_PROPS: &[&str] = &["deviceId", "serialNo"];
const BRIDGE_SPECS: &[JsBridgeRegistrationSpec] = &[JsBridgeRegistrationSpec {
    leaf_name: "bindNativeBridge",
    canonical_callee: "HostWebView.bindNativeBridge",
    proxy_obj_arg: 0,
    method_list_arg: Some(2),
}];

impl PlatformNameRules for StubRules {
    fn normalize_specifier<'a>(&self, raw: &'a str) -> Cow<'a, str> {
        if let Some(rest) = raw.strip_prefix("@ext:") {
            Cow::Owned(format!("@ext.{rest}"))
        } else {
            Cow::Borrowed(raw)
        }
    }

    fn default_import_tainted_props(
        &self,
        canon_spec: &str,
        requested_import: Option<&str>,
        actual_binding: Option<&str>,
    ) -> Option<&'static [&'static str]> {
        if canon_spec == "@ext.deviceBag"
            && requested_import.is_none()
            && matches!(actual_binding, None | Some("default" | "*"))
        {
            Some(BAG_PROPS)
        } else {
            None
        }
    }

    fn is_non_escaping_call(&self, cand: &str, _arg_count: usize, _arg0_non_heap: bool) -> bool {
        cand == "@ext.telemetry.log"
    }

    fn returns_async_promise_unless_callback(&self, cand: &str) -> bool {
        cand == "@ext.asyncApi.fetchToken"
    }

    fn jsbridge_registrars(&self) -> &[JsBridgeRegistrationSpec] {
        BRIDGE_SPECS
    }

    fn is_channel_has_method_name(&self, method_name: &str) -> bool {
        matches!(method_name, "Has" | "hasProp" | "HasProp")
    }
}

#[derive(Debug)]
struct StubModel;

impl AnalysisPlatform for StubModel {}

impl TaintPlatformModel for StubModel {
    fn name_rules(&self) -> &dyn PlatformNameRules {
        &StubRules
    }

    fn framework_summaries(&self) -> Vec<crate::summary::SummaryRule> {
        vec![crate::summary::SummaryRule::exact(
            "@ext.json.encode",
            1,
            Summary::new("@ext.json.encode")
                .flow(Endpoint::Param(0), Endpoint::Return)
                .with_returns_primitive()
                .with_json_stringify_like(),
        )]
    }
}

#[test]
fn platform_name_rules_default_import_bag_and_json_stringify_like_summary() {
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lapp;");
    let mut cls = ClassData::new(d_rec, d_rec);
    cls.role = ClassRole::ModuleRecord;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let s_req = m.sym.intern("@ext:deviceBag");
    let s_def = m.sym.intern("default");
    let s_bag = m.sym.intern("bag");
    let s_dev_id = m.sym.intern("deviceId");
    let s_safe_ver = m.sym.intern("osVersion");
    let s_sink = m.sym.intern("sink");
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                module_request: s_req,
                import_name: s_def,
                local_name: s_bag,
            }],
            exports: Vec::new(),
        }),
    });

    let fname = m.sym.intern("func_main_0");
    let fid = FuncId::new(0);
    let mut fd = FunctionData::new(cid, fname, FunctionKind::Function);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    let b = BlockId::new(0);
    m.blocks.push(Block::default());
    fd.blocks.push(b);
    for i in 0..3 {
        let pv = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(i),
            ty: Ty::Any,
        });
        fd.params.push(pv);
    }
    m.functions.push(fd);
    m.classes[0].methods.push(fid);

    let push = |m: &mut Module, op: Op, has_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = has_res.then(|| {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            v
        });
        m.insts.push(Inst {
            op,
            result: rv,
            block: b,
            loc: None,
        });
        m.blocks[0].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    };

    let (_, v_bag) = push(
        &mut m,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_tainted) = push(
        &mut m,
        Op::LoadProp {
            object: v_bag,
            name: s_dev_id,
        },
        true,
    );
    let (_, v_clean) = push(
        &mut m,
        Op::LoadProp {
            object: v_bag,
            name: s_safe_ver,
        },
        true,
    );
    let (_, v_sink) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (hit_iid, _) = push(
        &mut m,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_tainted],
            kind: CallKind::Direct,
        },
        false,
    );
    let (clean_iid, _) = push(
        &mut m,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_clean],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push(&mut m, Op::Return { value: None }, false);
    let _ = Const::Undefined;

    let cfg = TaintConfig {
        sources: vec![SourceSpec::ModuleImport {
            specifier: "@ext.deviceBag".to_owned(),
            import_name: None,
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        platform_model: Some(Arc::new(StubModel)),
        ..TaintConfig::default()
    };
    let rep = run_taint(&m, &cfg);
    assert!(rep.hits.iter().any(|h| h.call == hit_iid));
    assert!(!rep.hits.iter().any(|h| h.call == clean_iid));
}

#[test]
fn jsbridge_registrars_async_promise_and_thin_channel_specialization() {
    use crate::reactive::{ChannelDomain, DOMAIN_0_ANY_SYM, ReactiveTaintIndex};
    use erek_ir::op::EnvBase;

    let mut m = Module::new();
    let d_rec = m.sym.intern("Lbridge_thin;");
    let mut cls = ClassData::new(d_rec, d_rec);
    cls.role = ClassRole::ModuleRecord;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let s_req = m.sym.intern("@ext.asyncApi");
    let s_fetch = m.sym.intern("fetchToken");
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_req,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                module_request: s_req,
                import_name: s_fetch,
                local_name: s_fetch,
            }],
            exports: Vec::new(),
        }),
    });

    let add_fn =
        |m: &mut Module, name: &str, kind: FunctionKind, n_params: u16| -> (FuncId, BlockId) {
            let fn_sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, fn_sym, kind);
            fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
            if name == "func_main_0" {
                fd.role = erek_ir::module::FuncRole::ModuleInit;
                if let Some(mrid) = m.classes[cid.index()].module_record
                    && let Some(rec) = m.module_record_mut(mrid)
                {
                    rec.entry_func = Some(fid);
                }
            }
            for i in 0..n_params {
                let pv = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(i),
                    ty: Ty::Any,
                });
                fd.params.push(pv);
            }
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[cid.index()].methods.push(fid);
            (fid, bid)
        };
    let push = |m: &mut Module, bid: BlockId, op: Op, has_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = has_res.then(|| {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            v
        });
        m.insts.push(Inst {
            op,
            result: rv,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    };

    let s_sink = m.sym.intern("sink");
    let s_wv = m.sym.intern("HostWebView");
    let s_bind = m.sym.intern("bindNativeBridge");
    let s_exposed = m.sym.intern("onBridgePayload");
    let s_hidden = m.sym.intern("unlistedMethod");
    let s_store = m.sym.intern("GlobalStore");
    let s_set = m.sym.intern("set");
    let s_get = m.sym.intern("get");
    let s_has_prop = m.sym.intern("hasProp");
    let s_then = m.sym.intern("then");
    let s_k1 = m.sym.intern("chanK1");
    let s_k2 = m.sym.intern("chanK2");
    let c_shape = m.consts.push_object([]);
    let c_bridge_name = m.consts.push(Const::String(s_bind));
    let c_exposed = m.consts.push(Const::String(s_exposed));
    let c_k1 = m.consts.push(Const::String(s_k1));
    let c_k2 = m.consts.push(Const::String(s_k2));
    let c_zero = m.consts.push(Const::Int32(0));

    // 1. JSBridge exposed method vs unlisted method:
    let (f_exposed, b_exp) = add_fn(&mut m, "onBridgePayload", FunctionKind::Function, 4);
    let p_exp_arg = m.functions[f_exposed.index()].params[3];
    let (_, v_sink_exp) = push(
        &mut m,
        b_exp,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (bridge_hit_iid, _) = push(
        &mut m,
        b_exp,
        Op::Call {
            callee: v_sink_exp,
            this: None,
            args: vec![p_exp_arg],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push(&mut m, b_exp, Op::Return { value: None }, false);

    let (f_hidden, b_hid) = add_fn(&mut m, "unlistedMethod", FunctionKind::Function, 4);
    let p_hid_arg = m.functions[f_hidden.index()].params[3];
    let (_, v_sink_hid) = push(
        &mut m,
        b_hid,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (bridge_clean_iid, _) = push(
        &mut m,
        b_hid,
        Op::Call {
            callee: v_sink_hid,
            this: None,
            args: vec![p_hid_arg],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push(&mut m, b_hid, Op::Return { value: None }, false);

    // 2. Thin channel writer/reader wrappers (including `GlobalStore.hasProp(k)` via `is_channel_has_method_name`):
    let (f_put, b_put) = add_fn(&mut m, "putHelper", FunctionKind::Function, 5);
    let p_put_k = m.functions[f_put.index()].params[3];
    let p_put_v = m.functions[f_put.index()].params[4];
    let (_, v_gs_w) = push(
        &mut m,
        b_put,
        Op::TryGetGlobal {
            name: s_store,
            default: None,
        },
        true,
    );
    let (_, fn_set) = push(
        &mut m,
        b_put,
        Op::LoadProp {
            object: v_gs_w,
            name: s_set,
        },
        true,
    );
    let (inner_write_iid, _) = push(
        &mut m,
        b_put,
        Op::Call {
            callee: fn_set,
            this: Some(v_gs_w),
            args: vec![p_put_k, p_put_v],
            kind: CallKind::Dynamic,
        },
        false,
    );
    let _ = push(&mut m, b_put, Op::Return { value: None }, false);

    let (f_get, b_get) = add_fn(&mut m, "getHelper", FunctionKind::Function, 4);
    let p_get_this = m.functions[f_get.index()].params[2];
    let p_get_k = m.functions[f_get.index()].params[3];
    let (_, v_gs_r) = push(
        &mut m,
        b_get,
        Op::LoadProp {
            object: p_get_this,
            name: s_store,
        },
        true,
    );
    let (_, fn_has_prop) = push(
        &mut m,
        b_get,
        Op::LoadProp {
            object: v_gs_r,
            name: s_has_prop,
        },
        true,
    );
    let _ = push(
        &mut m,
        b_get,
        Op::Call {
            callee: fn_has_prop,
            this: Some(v_gs_r),
            args: vec![p_get_k],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (_, fn_get) = push(
        &mut m,
        b_get,
        Op::LoadProp {
            object: v_gs_r,
            name: s_get,
        },
        true,
    );
    let (inner_read_iid, v_got) = push(
        &mut m,
        b_get,
        Op::Call {
            callee: fn_get,
            this: Some(v_gs_r),
            args: vec![p_get_k],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let _ = push(&mut m, b_get, Op::Return { value: Some(v_got) }, false);

    // 3. Promise `.then` callback receiving `@ext.asyncApi.fetchToken()` return taint:
    let (f_then_cb, b_tcb) = add_fn(&mut m, "onToken", FunctionKind::Arrow, 4);
    let p_tok = m.functions[f_then_cb.index()].params[3];
    let (_, v_put_fn) = push(
        &mut m,
        b_tcb,
        Op::DefineFunc {
            body: f_put,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 2,
        },
        true,
    );
    let (_, v_k1_cb) = push(&mut m, b_tcb, Op::LoadConst(c_k1), true);
    let _ = push(
        &mut m,
        b_tcb,
        Op::Call {
            callee: v_put_fn,
            this: None,
            args: vec![v_k1_cb, p_tok],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push(&mut m, b_tcb, Op::Return { value: None }, false);

    // 4. `func_main_0`: registers JSBridge proxy, invokes `fetchToken().then(onToken)`,
    //    and reads `getHelper("chanK1")` (tainted) vs `getHelper("chanK2")` (clean!).
    let (_f_main, b_main) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 3);
    let (_, v_proxy) = push(&mut m, b_main, Op::AllocObject { shape: c_shape }, true);
    let (_, v_exp_fn) = push(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_exposed,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (_, v_hid_fn) = push(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_hidden,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push(
        &mut m,
        b_main,
        Op::StoreProp {
            object: v_proxy,
            name: s_exposed,
            value: v_exp_fn,
        },
        false,
    );
    let _ = push(
        &mut m,
        b_main,
        Op::StoreProp {
            object: v_proxy,
            name: s_hidden,
            value: v_hid_fn,
        },
        false,
    );
    let c_methods_arr = m.consts.push_array(vec![c_exposed]);
    let (_, v_methods) = push(
        &mut m,
        b_main,
        Op::AllocArray {
            shape: Some(c_methods_arr),
        },
        true,
    );
    let _ = c_zero;
    let (_, v_wv) = push(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_wv,
            default: None,
        },
        true,
    );
    let (_, fn_bind) = push(
        &mut m,
        b_main,
        Op::LoadProp {
            object: v_wv,
            name: s_bind,
        },
        true,
    );
    let (_, v_bname) = push(&mut m, b_main, Op::LoadConst(c_bridge_name), true);
    let _ = push(
        &mut m,
        b_main,
        Op::Call {
            callee: fn_bind,
            this: Some(v_wv),
            args: vec![v_proxy, v_bname, v_methods],
            kind: CallKind::Dynamic,
        },
        false,
    );

    let (_, v_fetch_fn) = push(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_prom) = push(
        &mut m,
        b_main,
        Op::Call {
            callee: v_fetch_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (_, fn_then) = push(
        &mut m,
        b_main,
        Op::LoadProp {
            object: v_prom,
            name: s_then,
        },
        true,
    );
    let (_, v_tcb) = push(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_then_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push(
        &mut m,
        b_main,
        Op::Call {
            callee: fn_then,
            this: Some(v_prom),
            args: vec![v_tcb],
            kind: CallKind::Dynamic,
        },
        true,
    );

    let (_, v_get_fn) = push(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_get,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (_, v_k1) = push(&mut m, b_main, Op::LoadConst(c_k1), true);
    let (_, v_k2) = push(&mut m, b_main, Op::LoadConst(c_k2), true);
    let (_, v_r1) = push(
        &mut m,
        b_main,
        Op::Call {
            callee: v_get_fn,
            this: None,
            args: vec![v_k1],
            kind: CallKind::Direct,
        },
        true,
    );
    let (_, v_r2) = push(
        &mut m,
        b_main,
        Op::Call {
            callee: v_get_fn,
            this: None,
            args: vec![v_k2],
            kind: CallKind::Direct,
        },
        true,
    );
    let (_, v_sink_m) = push(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (chan_hit_iid, _) = push(
        &mut m,
        b_main,
        Op::Call {
            callee: v_sink_m,
            this: None,
            args: vec![v_r1],
            kind: CallKind::Direct,
        },
        false,
    );
    let (chan_clean_iid, _) = push(
        &mut m,
        b_main,
        Op::Call {
            callee: v_sink_m,
            this: None,
            args: vec![v_r2],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push(&mut m, b_main, Op::Return { value: None }, false);

    #[derive(Debug)]
    struct FullStubModel {
        inner_write_iid: InstId,
        inner_read_iid: InstId,
        p_put_v: ValueId,
        f_get: FuncId,
    }
    impl AnalysisPlatform for FullStubModel {}
    impl TaintPlatformModel for FullStubModel {
        fn name_rules(&self) -> &dyn PlatformNameRules {
            &StubRules
        }
        fn build_reactive_taint(
            &self,
            ctx: &super::ReactiveTaintBuildCtx<'_>,
        ) -> ReactiveTaintIndex {
            let mut idx =
                ReactiveTaintIndex::from_reactive_model_bridges(ctx.module, ctx.reactive_model);
            idx.channel_write_calls.insert(
                self.inner_write_iid,
                vec![crate::reactive::ChannelValueOperand::new(
                    DOMAIN_0_ANY_SYM,
                    self.p_put_v,
                )],
            );
            idx.channel_value_operands
                .push(crate::reactive::ChannelValueWrite::new(
                    DOMAIN_0_ANY_SYM,
                    self.inner_write_iid,
                    self.p_put_v,
                ));
            idx.confirmed_channel_writes
                .insert(self.inner_write_iid, ChannelDomain::DOMAIN_0);
            idx.channel_read_calls
                .insert(self.inner_read_iid, DOMAIN_0_ANY_SYM);
            idx.channel_global_readers
                .push((DOMAIN_0_ANY_SYM, self.f_get));
            idx.confirmed_channel_reads
                .insert(self.inner_read_iid, ChannelDomain::DOMAIN_0);
            idx
        }
    }

    let cfg = TaintConfig {
        sources: vec![SourceSpec::CallReturn {
            name: "@ext.asyncApi.fetchToken".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: true,
        platform_model: Some(Arc::new(FullStubModel {
            inner_write_iid,
            inner_read_iid,
            p_put_v,
            f_get,
        })),
        ..TaintConfig::default()
    };
    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.call == bridge_hit_iid),
        "JSBridge listed method must be tainted: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == bridge_clean_iid),
        "JSBridge unlisted method must stay clean: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == chan_hit_iid),
        "Promise .then + thin channel wrapper chanK1 must reach sink: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == chan_clean_iid),
        "specialize_thin_channel_wrappers must isolate chanK2 from chanK1: {:?}",
        rep.hits
    );
}

#[test]
fn view_ctx_cannot_be_user_heap_site_consults_live_reactive_index() {
    use crate::platform::test_support::{TestHostModel, channel_wrapper_site};
    use crate::reactive::{ChannelDomain, channel_sym};
    use erek_ir::op::EnvBase;

    let mut m = Module::new();
    let d_rec = m.sym.intern("Lview_ctx_guard;");
    let mut cls = ClassData::new(d_rec, d_rec);
    cls.role = ClassRole::ModuleRecord;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let add_fn = |m: &mut Module, name: &str, n_params: u16| -> (FuncId, BlockId) {
        let s = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, s, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        if name == "func_main_0" {
            fd.role = erek_ir::module::FuncRole::ModuleInit;
        }
        for i in 0..n_params {
            let pv = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(i),
                ty: Ty::Any,
            });
            fd.params.push(pv);
        }
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    };
    let push = |m: &mut Module, bid: BlockId, op: Op, has_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = has_res.then(|| {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            v
        });
        m.insts.push(Inst {
            op,
            result: rv,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    };

    let c_zero = m.consts.push(Const::Int32(0));
    let c_shape = m.consts.push_object([]);
    let s_key = m.sym.intern("sharedKey");

    // `wrapStub` returns primitive `0`, BUT its call site in `func_main_0` is modeled
    // as a channel-backed reactive read in Phase 1 (`channel_read_calls` + `wrapper_calls`),
    // so `is_modeled_reactive_ctr_call` MUST prevent `cannot_be_user_heap_site` from
    // misclassifying its result as primitive during `populate_reactive_view_edges`!
    let (f_wrap_stub, b_stub) = add_fn(&mut m, "wrapStub", 3);
    let (_, v_stub_ret) = push(&mut m, b_stub, Op::LoadConst(c_zero), true);
    let _ = push(
        &mut m,
        b_stub,
        Op::Return {
            value: Some(v_stub_ret),
        },
        false,
    );

    // `plainStub` and `wrapStub` have identical IR bodies (`return 0`), except `wrap_call_iid`
    // is registered in Phase 1 `channel_read_calls` (`is_modeled_reactive_ctr_call == true`).
    // Inside `populate_reactive_view_edges`, `plainStub()` is provably primitive (`true`),
    // whereas `wrapStub()` MUST return `false` because `self.reactive` is live and bitset-synced!
    let (f_plain_stub, b_plain) = add_fn(&mut m, "plainStub", 3);
    let (_, v_plain_ret) = push(&mut m, b_plain, Op::LoadConst(c_zero), true);
    let _ = push(
        &mut m,
        b_plain,
        Op::Return {
            value: Some(v_plain_ret),
        },
        false,
    );

    let (f_main, b_main) = add_fn(&mut m, "func_main_0", 3);
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: Some(f_main),
        kind: ModuleRecordKind::Esm(EsModule::default()),
    });
    let (_, v_const) = push(&mut m, b_main, Op::LoadConst(c_zero), true);
    let (_, v_obj) = push(&mut m, b_main, Op::AllocObject { shape: c_shape }, true);
    let (_, v_plain_fn) = push(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_plain_stub,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (_plain_call_iid, v_plain_res) = push(
        &mut m,
        b_main,
        Op::Call {
            callee: v_plain_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        true,
    );
    let (_, v_wrap_fn) = push(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_wrap_stub,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 0,
        },
        true,
    );
    let (wrap_call_iid, v_chan_res) = push(
        &mut m,
        b_main,
        Op::Call {
            callee: v_wrap_fn,
            this: None,
            args: Vec::new(),
            kind: CallKind::Direct,
        },
        true,
    );
    let _ = push(&mut m, b_main, Op::Return { value: None }, false);

    let ran_hook = Arc::new(AtomicBool::new(false));
    let ran_hook_ref = Arc::clone(&ran_hook);
    let chan_sym = channel_sym(ChannelDomain::DOMAIN_0, s_key);
    let model = TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            rm.wrapper_calls.insert(
                wrap_call_iid,
                channel_wrapper_site(f_main, ChannelDomain::DOMAIN_0, Some(s_key), None, false),
            );
        })
        .with_taint(move |_ctx, idx| {
            idx.channel_read_calls.insert(wrap_call_iid, chan_sym);
        })
        .with_view_edges(
            move |ctx, _idx, _edges: &mut BTreeMap<InstId, Vec<FuncId>>| {
                assert!(ctx.cannot_be_user_heap_site(v_const));
                assert!(!ctx.cannot_be_user_heap_site(v_obj));
                assert!(
                    ctx.cannot_be_user_heap_site(v_plain_res),
                    "unmodeled body returning 0 must be recognized as primitive"
                );
                assert!(
                    !ctx.cannot_be_user_heap_site(v_chan_res),
                    "modeled Phase-1 reactive CTR call must NOT be misclassified as primitive when self.reactive is live"
                );
                ran_hook_ref.store(true, Ordering::SeqCst);
            },
        )
        .into_arc();

    let cfg = TaintConfig {
        platform_model: Some(model),
        lifecycle_harness: false,
        ..TaintConfig::default()
    };
    let _ = run_taint(&m, &cfg);
    assert!(ran_hook.load(Ordering::SeqCst));
}

#[test]
fn domain_0_handle_new_inits_propagates_property_bag_symmetrically() {
    use crate::platform::test_support::TestHostModel;
    use crate::reactive::{ChannelDomain, channel_sym};
    use erek_analysis::callgraph::reactive::ChannelApiCall;

    let mut m = Module::new();
    let d_rec = m.sym.intern("Ld0_handle_init;");
    let mut cls = ClassData::new(d_rec, d_rec);
    cls.role = ClassRole::ModuleRecord;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let fname = m.sym.intern("func_main_0");
    let fid = FuncId::new(0);
    let mut fd = FunctionData::new(cid, fname, FunctionKind::Function);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    fd.role = erek_ir::module::FuncRole::ModuleInit;
    for i in 0..3 {
        let pv = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(i),
            ty: Ty::Any,
        });
        fd.params.push(pv);
    }
    let b0 = BlockId::new(0);
    m.blocks.push(Block::default());
    fd.blocks.push(b0);
    m.functions.push(fd);
    m.classes[0].methods.push(fid);

    let push = |m: &mut Module, op: Op, has_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = has_res.then(|| {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            v
        });
        m.insts.push(Inst {
            op,
            result: rv,
            block: b0,
            loc: None,
        });
        m.blocks[0].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    };

    let s_src = m.sym.intern("TAINT_SRC");
    let s_sink = m.sym.intern("sink");
    let s_handle_ctor = m.sym.intern("Domain0ChannelHandle");
    let s_store = m.sym.intern("GlobalChannel");
    let s_get = m.sym.intern("get");
    let s_tok = m.sym.intern("token");
    let s_clean = m.sym.intern("other");
    let c_shape = m.consts.push_object([]);
    let c_tok = m.consts.push(Const::String(s_tok));
    let c_clean = m.consts.push(Const::String(s_clean));

    let (_, v_src) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
        true,
    );
    let (_, v_bag) = push(&mut m, Op::AllocObject { shape: c_shape }, true);
    let _ = push(
        &mut m,
        Op::StoreProp {
            object: v_bag,
            name: s_tok,
            value: v_src,
        },
        false,
    );
    let (_, v_ctor) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_handle_ctor,
            default: None,
        },
        true,
    );
    let (new_iid, _) = push(
        &mut m,
        Op::Call {
            callee: v_ctor,
            this: None,
            args: vec![v_bag],
            kind: CallKind::New,
        },
        true,
    );
    let (_, v_store) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_store,
            default: None,
        },
        true,
    );
    let (_, fn_get) = push(
        &mut m,
        Op::LoadProp {
            object: v_store,
            name: s_get,
        },
        true,
    );
    let (_, v_k_tok) = push(&mut m, Op::LoadConst(c_tok), true);
    let (_, v_k_clean) = push(&mut m, Op::LoadConst(c_clean), true);
    let (read_tok_iid, v_got_tok) = push(
        &mut m,
        Op::Call {
            callee: fn_get,
            this: Some(v_store),
            args: vec![v_k_tok],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (read_clean_iid, v_got_clean) = push(
        &mut m,
        Op::Call {
            callee: fn_get,
            this: Some(v_store),
            args: vec![v_k_clean],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (_, v_sink) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (hit_iid, _) = push(
        &mut m,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_got_tok],
            kind: CallKind::Direct,
        },
        false,
    );
    let (clean_iid, _) = push(
        &mut m,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_got_clean],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push(&mut m, Op::Return { value: None }, false);

    let tok_chan = channel_sym(ChannelDomain::DOMAIN_0, s_tok);
    let clean_chan = channel_sym(ChannelDomain::DOMAIN_0, s_clean);
    let model = TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            rm.channel_api_calls.insert(
                new_iid,
                ChannelApiCall::NewHandle {
                    domain: ChannelDomain::DOMAIN_0,
                    init_obj: Some(v_bag),
                },
            );
            rm.channel_api_calls.insert(
                read_tok_iid,
                ChannelApiCall::Read {
                    domain: ChannelDomain::DOMAIN_0,
                    key: Some(s_tok),
                },
            );
            rm.channel_api_calls.insert(
                read_clean_iid,
                ChannelApiCall::Read {
                    domain: ChannelDomain::DOMAIN_0,
                    key: Some(s_clean),
                },
            );
            rm.all_channel_writer_funcs[0] = Box::new([fid]);
            rm.dyn_channel_writer_funcs[0] = Box::new([fid]);
            rm.channel_write_site_count[0] = 1;
            rm.dyn_channel_write_site_count[0] = 1;
        })
        .with_taint(move |_ctx, idx| {
            idx.handle_new_inits
                .insert(new_iid, (ChannelDomain::DOMAIN_0, v_bag));
            idx.channel_read_calls.insert(read_tok_iid, tok_chan);
            idx.channel_read_calls.insert(read_clean_iid, clean_chan);
            idx.channel_global_readers.push((tok_chan, fid));
            idx.channel_global_readers.push((clean_chan, fid));
        })
        .into_arc();

    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_SRC".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: false,
        platform_model: Some(model),
        ..TaintConfig::default()
    };
    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.call == hit_iid),
        "DOMAIN_0 handle_new_inits property `token` must reach DOMAIN_0 reader: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == clean_iid),
        "DOMAIN_0 handle_new_inits must keep unrelated `other` key clean: {:?}",
        rep.hits
    );
}

#[test]
fn all_sixteen_channel_domains_propagate_named_and_wildcard_without_cross_domain_leak() {
    use crate::platform::test_support::TestHostModel;
    use crate::reactive::{ChannelDomain, channel_any_sym, channel_sym};
    use erek_analysis::callgraph::reactive::ChannelApiCall;

    for lifecycle_harness in [false, true] {
        for write_dom in ChannelDomain::ALL {
            for use_dynamic_write in [false, true] {
                let mut m = Module::new();
                let d_rec0 = m.sym.intern("Lfour_domain_writer;");
                let mut cls0 = ClassData::new(d_rec0, d_rec0);
                cls0.role = ClassRole::ModuleRecord;
                let cid0 = ClassId::new(0);
                m.classes.push(cls0);

                let d_rec1 = m.sym.intern("Lfour_domain_reader;");
                let mut cls1 = ClassData::new(d_rec1, d_rec1);
                cls1.role = ClassRole::ModuleRecord;
                let cid1 = ClassId::new(1);
                m.classes.push(cls1);

                let mk_func = |m: &mut Module,
                               cid: ClassId,
                               name: &str,
                               role: erek_ir::module::FuncRole|
                 -> (FuncId, BlockId) {
                    let s = m.sym.intern(name);
                    let fid = FuncId::new(m.functions.len() as u32);
                    let mut fd = FunctionData::new(cid, s, FunctionKind::Function);
                    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
                    fd.role = role;
                    for i in 0..3 {
                        let pv = ValueId::new(m.values.len() as u32);
                        m.values.push(Value {
                            def: ValueDef::Param(i),
                            ty: Ty::Any,
                        });
                        fd.params.push(pv);
                    }
                    let bid = BlockId::new(m.blocks.len() as u32);
                    m.blocks.push(Block::default());
                    fd.blocks.push(bid);
                    m.functions.push(fd);
                    m.classes[cid.index()].methods.push(fid);
                    (fid, bid)
                };

                let (f_writer, b_writer) = mk_func(
                    &mut m,
                    cid0,
                    "entry_writer",
                    erek_ir::module::FuncRole::ModuleInit,
                );
                let (f_reader, b_reader) = mk_func(
                    &mut m,
                    cid1,
                    "entry_reader",
                    erek_ir::module::FuncRole::ModuleInit,
                );
                m.add_module_record(ModuleRecord {
                    name: d_rec0,
                    owner_class: Some(cid0),
                    entry_func: Some(f_writer),
                    kind: ModuleRecordKind::Esm(EsModule {
                        imports: Vec::new(),
                        exports: Vec::new(),
                        module_requests: Vec::new(),
                    }),
                });
                m.add_module_record(ModuleRecord {
                    name: d_rec1,
                    owner_class: Some(cid1),
                    entry_func: Some(f_reader),
                    kind: ModuleRecordKind::Esm(EsModule {
                        imports: Vec::new(),
                        exports: Vec::new(),
                        module_requests: Vec::new(),
                    }),
                });

                let push_in =
                    |m: &mut Module, block: BlockId, op: Op, has_res: bool| -> (InstId, ValueId) {
                        let iid = InstId::new(m.insts.len() as u32);
                        let rv = has_res.then(|| {
                            let v = ValueId::new(m.values.len() as u32);
                            m.values.push(Value {
                                def: ValueDef::Inst(iid),
                                ty: Ty::Any,
                            });
                            v
                        });
                        m.insts.push(Inst {
                            op,
                            result: rv,
                            block,
                            loc: None,
                        });
                        m.blocks[block.index()].insts.push(iid);
                        (iid, rv.unwrap_or(ValueId::new(0)))
                    };

                let s_src = m.sym.intern("TAINT_SRC");
                let s_sink = m.sym.intern("sink");
                let s_chan_api = m.sym.intern("ChanStoreApi");
                let s_put = m.sym.intern("put");
                let s_get = m.sym.intern("get");
                let s_dyn_k = m.sym.intern("DYN_KEY");
                let s_key = m.sym.intern("shared_key");
                let s_other = m.sym.intern("other_key");
                let c_key = m.consts.push(Const::String(s_key));
                let c_other = m.consts.push(Const::String(s_other));

                // Writer function: writes tainted value into `write_dom` under `s_key` or dynamic key.
                let (_, v_src) = push_in(
                    &mut m,
                    b_writer,
                    Op::TryGetGlobal {
                        name: s_src,
                        default: None,
                    },
                    true,
                );
                let (_, v_api_w) = push_in(
                    &mut m,
                    b_writer,
                    Op::TryGetGlobal {
                        name: s_chan_api,
                        default: None,
                    },
                    true,
                );
                let (_, fn_put) = push_in(
                    &mut m,
                    b_writer,
                    Op::LoadProp {
                        object: v_api_w,
                        name: s_put,
                    },
                    true,
                );
                let (_, v_wk) = if use_dynamic_write {
                    push_in(
                        &mut m,
                        b_writer,
                        Op::TryGetGlobal {
                            name: s_dyn_k,
                            default: None,
                        },
                        true,
                    )
                } else {
                    push_in(&mut m, b_writer, Op::LoadConst(c_key), true)
                };
                let (write_iid, _) = push_in(
                    &mut m,
                    b_writer,
                    Op::Call {
                        callee: fn_put,
                        this: Some(v_api_w),
                        args: vec![v_wk, v_src],
                        kind: CallKind::Dynamic,
                    },
                    false,
                );
                if !lifecycle_harness {
                    let (_, fn_reader_ref) = push_in(
                        &mut m,
                        b_writer,
                        Op::DefineFunc {
                            body: f_reader,
                            length: 0,
                            captures: Vec::new(),
                            env: erek_ir::EnvBase::Current,
                        },
                        true,
                    );
                    let _ = push_in(
                        &mut m,
                        b_writer,
                        Op::Call {
                            callee: fn_reader_ref,
                            this: None,
                            args: Vec::new(),
                            kind: CallKind::Direct,
                        },
                        false,
                    );
                }
                let _ = push_in(&mut m, b_writer, Op::Return { value: None }, false);

                // Reader function: probes named `s_key`, named `s_other`, and dynamic key across all 4 domains.
                let (_, v_api_r) = push_in(
                    &mut m,
                    b_reader,
                    Op::TryGetGlobal {
                        name: s_chan_api,
                        default: None,
                    },
                    true,
                );
                let (_, fn_get) = push_in(
                    &mut m,
                    b_reader,
                    Op::LoadProp {
                        object: v_api_r,
                        name: s_get,
                    },
                    true,
                );
                let (_, v_rk_same) = push_in(&mut m, b_reader, Op::LoadConst(c_key), true);
                let (_, v_rk_other) = push_in(&mut m, b_reader, Op::LoadConst(c_other), true);
                let (_, v_rk_dyn) = push_in(
                    &mut m,
                    b_reader,
                    Op::TryGetGlobal {
                        name: s_dyn_k,
                        default: None,
                    },
                    true,
                );
                let (_, v_sink) = push_in(
                    &mut m,
                    b_reader,
                    Op::TryGetGlobal {
                        name: s_sink,
                        default: None,
                    },
                    true,
                );

                let mut read_specs: Vec<(ChannelDomain, InstId, Option<erek_ir::Sym>, InstId)> =
                    Vec::new();
                for dom in ChannelDomain::ALL {
                    for (key_opt, key_val) in [
                        (Some(s_key), v_rk_same),
                        (Some(s_other), v_rk_other),
                        (None, v_rk_dyn),
                    ] {
                        let (read_iid, v_got) = push_in(
                            &mut m,
                            b_reader,
                            Op::Call {
                                callee: fn_get,
                                this: Some(v_api_r),
                                args: vec![key_val],
                                kind: CallKind::Dynamic,
                            },
                            true,
                        );
                        let (sink_iid, _) = push_in(
                            &mut m,
                            b_reader,
                            Op::Call {
                                callee: v_sink,
                                this: None,
                                args: vec![v_got],
                                kind: CallKind::Direct,
                            },
                            false,
                        );
                        read_specs.push((dom, read_iid, key_opt, sink_iid));
                    }
                }
                let _ = push_in(&mut m, b_reader, Op::Return { value: None }, false);

                let read_specs_rm = read_specs.clone();
                let read_specs_ti = read_specs.clone();
                let write_key_opt = (!use_dynamic_write).then_some(s_key);
                let write_csym = if use_dynamic_write {
                    channel_any_sym(write_dom)
                } else {
                    channel_sym(write_dom, s_key)
                };

                let model = TestHostModel::new()
                    .with_reactive_model(move |_m, _links, rm| {
                        rm.channel_api_calls.insert(
                            write_iid,
                            ChannelApiCall::Write {
                                domain: write_dom,
                                key: write_key_opt,
                                value: v_src,
                            },
                        );
                        rm.all_channel_writer_funcs[write_dom.idx()] = Box::new([f_writer]);
                        rm.channel_write_site_count[write_dom.idx()] = 1;
                        if use_dynamic_write {
                            rm.dyn_channel_writer_funcs[write_dom.idx()] = Box::new([f_writer]);
                            rm.dyn_channel_write_site_count[write_dom.idx()] = 1;
                        }
                        for &(dom, read_iid, key_opt, _) in &read_specs_rm {
                            rm.channel_api_calls.insert(
                                read_iid,
                                ChannelApiCall::Read {
                                    domain: dom,
                                    key: key_opt,
                                },
                            );
                            rm.has_any_dyn_channel_read[dom.idx()] = true;
                        }
                    })
                    .with_taint(move |_ctx, idx| {
                        idx.channel_write_calls.insert(
                            write_iid,
                            vec![crate::reactive::ChannelValueOperand::new(write_csym, v_src)],
                        );
                        idx.confirmed_channel_writes.insert(write_iid, write_dom);
                        idx.channel_value_operands
                            .push(crate::reactive::ChannelValueWrite::new(
                                write_csym, write_iid, v_src,
                            ));
                        if use_dynamic_write {
                            idx.set_dynamic_writer(write_dom);
                        }
                        for &(dom, read_iid, key_opt, _) in &read_specs_ti {
                            let rsym = key_opt
                                .map_or_else(|| channel_any_sym(dom), |k| channel_sym(dom, k));
                            idx.channel_read_calls.insert(read_iid, rsym);
                            idx.confirmed_channel_reads.insert(read_iid, dom);
                            idx.channel_global_readers.push((rsym, f_reader));
                            if key_opt.is_none() {
                                idx.push_dynamic_reader(dom, f_reader);
                            }
                        }
                    })
                    .into_arc();

                let cfg = TaintConfig {
                    sources: vec![SourceSpec::GlobalLoad {
                        name: "TAINT_SRC".to_owned(),
                    }],
                    sinks: vec![SinkSpec::Call {
                        name: "sink".to_owned(),
                    }],
                    lifecycle_harness,
                    platform_model: Some(model),
                    ..TaintConfig::default()
                };
                let rep = run_taint(&m, &cfg);

                for &(dom, _, key_opt, sink_iid) in &read_specs {
                    let expected_hit = dom == write_dom
                        && (use_dynamic_write || key_opt.is_none() || key_opt == Some(s_key));
                    let got_hit = rep.hits.iter().any(|h| h.call == sink_iid);
                    assert_eq!(
                        got_hit, expected_hit,
                        "mismatch for lifecycle_harness={lifecycle_harness}, write_dom={write_dom:?}, \
                         use_dynamic_write={use_dynamic_write}, read_dom={dom:?}, key_opt={key_opt:?}: hits={:?}",
                        rep.hits
                    );
                }
            }
        }
    }
}

#[test]
fn domain_3_scoped_handle_new_and_init_bag_propagates_without_domain_1_leak() {
    use crate::platform::test_support::TestHostModel;
    use crate::reactive::{ChannelDomain, channel_sym};
    use erek_analysis::callgraph::reactive::ChannelApiCall;

    let mut m = Module::new();
    let d_rec = m.sym.intern("Ld3_handle_init;");
    let mut cls = ClassData::new(d_rec, d_rec);
    cls.role = ClassRole::ModuleRecord;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let fname = m.sym.intern("entry_d3");
    let fid = FuncId::new(0);
    let mut fd = FunctionData::new(cid, fname, FunctionKind::Function);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    fd.role = erek_ir::module::FuncRole::ModuleInit;
    for i in 0..3 {
        let pv = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(i),
            ty: Ty::Any,
        });
        fd.params.push(pv);
    }
    let b0 = BlockId::new(0);
    m.blocks.push(Block::default());
    fd.blocks.push(b0);
    m.functions.push(fd);
    m.classes[0].methods.push(fid);

    let push = |m: &mut Module, op: Op, has_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = has_res.then(|| {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            v
        });
        m.insts.push(Inst {
            op,
            result: rv,
            block: b0,
            loc: None,
        });
        m.blocks[0].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    };

    let s_src = m.sym.intern("TAINT_SRC");
    let s_sink = m.sym.intern("sink");
    let s_handle_ctor = m.sym.intern("ScopedChan3");
    let s_get = m.sym.intern("get");
    let s_tok = m.sym.intern("token");
    let s_clean = m.sym.intern("other");
    let c_shape = m.consts.push_object([]);
    let c_tok = m.consts.push(Const::String(s_tok));
    let c_clean = m.consts.push(Const::String(s_clean));

    let (_, v_src) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
        true,
    );
    let (_, v_bag) = push(&mut m, Op::AllocObject { shape: c_shape }, true);
    let _ = push(
        &mut m,
        Op::StoreProp {
            object: v_bag,
            name: s_tok,
            value: v_src,
        },
        false,
    );
    let (_, fn_ctor) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_handle_ctor,
            default: None,
        },
        true,
    );
    let (new_iid, v_handle) = push(
        &mut m,
        Op::Call {
            callee: fn_ctor,
            this: None,
            args: vec![v_bag],
            kind: CallKind::New,
        },
        true,
    );
    let (_, fn_get) = push(
        &mut m,
        Op::LoadProp {
            object: v_handle,
            name: s_get,
        },
        true,
    );
    let (_, v_k_tok) = push(&mut m, Op::LoadConst(c_tok), true);
    let (_, v_k_clean) = push(&mut m, Op::LoadConst(c_clean), true);
    let (read_d3_tok, v_d3_tok) = push(
        &mut m,
        Op::Call {
            callee: fn_get,
            this: Some(v_handle),
            args: vec![v_k_tok],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (read_d3_clean, v_d3_clean) = push(
        &mut m,
        Op::Call {
            callee: fn_get,
            this: Some(v_handle),
            args: vec![v_k_clean],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (read_d1_tok, v_d1_tok) = push(
        &mut m,
        Op::Call {
            callee: fn_get,
            this: Some(v_handle),
            args: vec![v_k_tok],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (_, v_sink) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (hit_d3_iid, _) = push(
        &mut m,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_d3_tok],
            kind: CallKind::Direct,
        },
        false,
    );
    let (clean_d3_iid, _) = push(
        &mut m,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_d3_clean],
            kind: CallKind::Direct,
        },
        false,
    );
    let (clean_d1_iid, _) = push(
        &mut m,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_d1_tok],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push(&mut m, Op::Return { value: None }, false);

    let d3_tok = channel_sym(ChannelDomain::DOMAIN_3, s_tok);
    let d3_clean = channel_sym(ChannelDomain::DOMAIN_3, s_clean);
    let d1_tok = channel_sym(ChannelDomain::DOMAIN_1, s_tok);

    let model = TestHostModel::new()
        .with_reactive_model(move |_m, _links, rm| {
            rm.channel_api_calls.insert(
                new_iid,
                ChannelApiCall::NewHandle {
                    domain: ChannelDomain::DOMAIN_3,
                    init_obj: Some(v_bag),
                },
            );
            rm.channel_api_calls.insert(
                read_d3_tok,
                ChannelApiCall::Read {
                    domain: ChannelDomain::DOMAIN_3,
                    key: Some(s_tok),
                },
            );
            rm.channel_api_calls.insert(
                read_d3_clean,
                ChannelApiCall::Read {
                    domain: ChannelDomain::DOMAIN_3,
                    key: Some(s_clean),
                },
            );
            rm.channel_api_calls.insert(
                read_d1_tok,
                ChannelApiCall::Read {
                    domain: ChannelDomain::DOMAIN_1,
                    key: Some(s_tok),
                },
            );
            rm.all_channel_writer_funcs[ChannelDomain::DOMAIN_3.idx()] = Box::new([fid]);
            rm.dyn_channel_writer_funcs[ChannelDomain::DOMAIN_3.idx()] = Box::new([fid]);
            rm.channel_write_site_count[ChannelDomain::DOMAIN_3.idx()] = 1;
            rm.dyn_channel_write_site_count[ChannelDomain::DOMAIN_3.idx()] = 1;
        })
        .with_taint(move |_ctx, idx| {
            idx.insert_scoped_handle_new(ChannelDomain::DOMAIN_3, new_iid);
            assert!(idx.domain_handle_new_calls[ChannelDomain::DOMAIN_3.idx()].contains(&new_iid));
            assert!(idx.is_scoped_handle_new_call(new_iid));
            idx.handle_new_inits
                .insert(new_iid, (ChannelDomain::DOMAIN_3, v_bag));
            idx.channel_read_calls.insert(read_d3_tok, d3_tok);
            idx.channel_read_calls.insert(read_d3_clean, d3_clean);
            idx.channel_read_calls.insert(read_d1_tok, d1_tok);
            idx.channel_global_readers.push((d3_tok, fid));
            idx.channel_global_readers.push((d3_clean, fid));
            idx.channel_global_readers.push((d1_tok, fid));
        })
        .into_arc();

    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_SRC".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: true,
        platform_model: Some(model),
        ..TaintConfig::default()
    };
    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.call == hit_d3_iid),
        "DOMAIN_3 handle_new_inits `token` must reach DOMAIN_3 reader: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == clean_d3_iid),
        "DOMAIN_3 handle_new_inits must keep unrelated `other` key clean: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == clean_d1_iid),
        "DOMAIN_3 handle_new_inits must never leak into DOMAIN_1: {:?}",
        rep.hits
    );
}

#[test]
fn global_alias_cow_end_to_end_resolves_owned_synthetic_global_to_sink() {
    use crate::platform::test_support::TestHostModel;

    #[derive(Debug)]
    struct ExtBridgeRules;

    impl PlatformNameRules for ExtBridgeRules {
        fn global_alias_cow(&self, global_name: &str) -> Option<Cow<'static, str>> {
            global_name
                .strip_prefix("__synth_tm_")
                .map(|rest| Cow::Owned(format!("ExtBridge.{rest}")))
        }
    }

    let mut m = Module::new();
    let d_rec = m.sym.intern("Lowned_global_sink;");
    let mut cls = ClassData::new(d_rec, d_rec);
    cls.role = ClassRole::ModuleRecord;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let fname = m.sym.intern("entry_owned_alias");
    let fid = FuncId::new(0);
    let mut fd = FunctionData::new(cid, fname, FunctionKind::Function);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    fd.role = erek_ir::module::FuncRole::ModuleInit;
    let b0 = BlockId::new(0);
    m.blocks.push(Block::default());
    fd.blocks.push(b0);
    m.functions.push(fd);
    m.classes[0].methods.push(fid);

    let push = |m: &mut Module, op: Op, has_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = has_res.then(|| {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            v
        });
        m.insts.push(Inst {
            op,
            result: rv,
            block: b0,
            loc: None,
        });
        m.blocks[0].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    };

    let s_src = m.sym.intern("TAINT_SRC");
    let s_foo = m.sym.intern("__synth_tm_Foo");
    let s_bar = m.sym.intern("__synth_tm_Bar");
    let s_open = m.sym.intern("openLink");
    let s_noop = m.sym.intern("safeNoop");

    let (_, v_src) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_src,
            default: None,
        },
        true,
    );
    let (_, v_foo) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_foo,
            default: None,
        },
        true,
    );
    let (_, fn_foo_open) = push(
        &mut m,
        Op::LoadProp {
            object: v_foo,
            name: s_open,
        },
        true,
    );
    let (try_hit_iid, _) = push(
        &mut m,
        Op::Call {
            callee: fn_foo_open,
            this: Some(v_foo),
            args: vec![v_src],
            kind: CallKind::Dynamic,
        },
        false,
    );

    let (_, v_gobj) = push(&mut m, Op::LoadGlobalObject, true);
    let (_, v_gobj_foo) = push(
        &mut m,
        Op::LoadProp {
            object: v_gobj,
            name: s_foo,
        },
        true,
    );
    let (_, fn_gobj_open) = push(
        &mut m,
        Op::LoadProp {
            object: v_gobj_foo,
            name: s_open,
        },
        true,
    );
    let (gobj_hit_iid, _) = push(
        &mut m,
        Op::Call {
            callee: fn_gobj_open,
            this: Some(v_gobj_foo),
            args: vec![v_src],
            kind: CallKind::Dynamic,
        },
        false,
    );

    let (_, v_bar) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_bar,
            default: None,
        },
        true,
    );
    let (_, fn_bar_open) = push(
        &mut m,
        Op::LoadProp {
            object: v_bar,
            name: s_open,
        },
        true,
    );
    let (bar_clean_iid, _) = push(
        &mut m,
        Op::Call {
            callee: fn_bar_open,
            this: Some(v_bar),
            args: vec![v_src],
            kind: CallKind::Dynamic,
        },
        false,
    );

    let (_, fn_foo_noop) = push(
        &mut m,
        Op::LoadProp {
            object: v_foo,
            name: s_noop,
        },
        true,
    );
    let (noop_clean_iid, _) = push(
        &mut m,
        Op::Call {
            callee: fn_foo_noop,
            this: Some(v_foo),
            args: vec![v_src],
            kind: CallKind::Dynamic,
        },
        false,
    );
    let _ = push(&mut m, Op::Return { value: None }, false);

    let model = TestHostModel::new()
        .with_name_rules(Arc::new(ExtBridgeRules))
        .into_arc();

    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "TAINT_SRC".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "ExtBridge.Foo.openLink".to_owned(),
        }],
        lifecycle_harness: false,
        platform_model: Some(model),
        ..TaintConfig::default()
    };
    let rep = run_taint(&m, &cfg);

    assert!(
        rep.hits
            .iter()
            .any(|h| h.call == try_hit_iid && h.sink == "ExtBridge.Foo.openLink"),
        "TryGetGlobal(\"__synth_tm_Foo\").openLink(tainted) must hit sink: {:?}",
        rep.hits
    );
    assert!(
        rep.hits
            .iter()
            .any(|h| h.call == gobj_hit_iid && h.sink == "ExtBridge.Foo.openLink"),
        "globalThis.__synth_tm_Foo.openLink(tainted) must hit sink: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == bar_clean_iid),
        "__synth_tm_Bar.openLink must stay clean: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == noop_clean_iid),
        "__synth_tm_Foo.safeNoop must stay clean: {:?}",
        rep.hits
    );
}

#[test]
fn composite_name_rules_allocates_distinct_instance_ids_and_delegates_in_order() {
    use super::test_support::TestHostModel;
    use super::{CompositeNameRules, CompositePlatform, apply_taint_config, compose_taint_configs};

    #[derive(Debug)]
    struct RulesA;
    impl PlatformNameRules for RulesA {
        fn normalize_specifier<'a>(&self, raw: &'a str) -> Cow<'a, str> {
            if let Some(rest) = raw.strip_prefix("host:") {
                Cow::Owned(format!("@ext.host.{rest}"))
            } else {
                Cow::Borrowed(raw)
            }
        }
        fn canonical_import_alias(&self, norm_spec: &str, binding: &str) -> Option<&'static str> {
            (norm_spec == "@ext.shared" && binding == "api").then_some("HostApi")
        }
        fn global_source_wildcard_depth(&self, global_name: &str) -> u8 {
            if global_name == "__payload__" { 1 } else { 0 }
        }
        fn jsbridge_registrars(&self) -> &[JsBridgeRegistrationSpec] {
            BRIDGE_SPECS
        }
    }

    #[derive(Debug)]
    struct RulesB;
    impl PlatformNameRules for RulesB {
        fn normalize_specifier<'a>(&self, raw: &'a str) -> Cow<'a, str> {
            if let Some(rest) = raw.strip_prefix("guest:") {
                Cow::Owned(format!("@ext.guest.{rest}"))
            } else {
                Cow::Borrowed(raw)
            }
        }
        fn canonical_import_alias(&self, norm_spec: &str, binding: &str) -> Option<&'static str> {
            match (norm_spec, binding) {
                ("@ext.shared", "api") => Some("GuestApi"),
                ("@ext.guest.net", "send") => Some("GuestNet.send"),
                _ => None,
            }
        }
        fn global_alias_cow(&self, global_name: &str) -> Option<Cow<'static, str>> {
            global_name
                .strip_prefix("__erek_bridge_mod_")
                .map(|m| Cow::Owned(format!("BridgeMod.{m}")))
        }
        fn global_source_wildcard_depth(&self, global_name: &str) -> u8 {
            if global_name == "__payload__" { 3 } else { 0 }
        }
        fn jsbridge_registrars(&self) -> &[JsBridgeRegistrationSpec] {
            BRIDGE_SPECS
        }
    }

    let model_a = TestHostModel::new()
        .with_name_rules(Arc::new(RulesA))
        .with_summary("@ext.shared.fn", Some(1), Summary::new("HostFn"))
        .into_arc();
    let model_b = TestHostModel::new()
        .with_name_rules(Arc::new(RulesB))
        .with_summary("@ext.shared.fn", Some(1), Summary::new("GuestFn"))
        .with_summary("@ext.guest.only", None, Summary::new("GuestOnly"))
        .into_arc();

    let comp_ab = CompositePlatform::new(vec![Arc::clone(&model_a), Arc::clone(&model_b)]);
    let comp_ba = CompositePlatform::new(vec![Arc::clone(&model_b), Arc::clone(&model_a)]);
    assert_ne!(
        comp_ab.name_rules().cache_instance_id(),
        0,
        "CompositeNameRules must allocate non-zero instance IDs"
    );
    assert_ne!(
        comp_ab.name_rules().cache_instance_id(),
        comp_ba.name_rules().cache_instance_id(),
        "distinct CompositeNameRules instances must never collide on cache_instance_id"
    );
    let _ = CompositeNameRules::new(vec![model_a.clone()].into_boxed_slice());

    assert_eq!(
        comp_ab.name_rules().normalize_specifier("host:fs"),
        "@ext.host.fs"
    );
    assert_eq!(
        comp_ab.name_rules().normalize_specifier("guest:http"),
        "@ext.guest.http"
    );
    assert_eq!(
        comp_ab
            .name_rules()
            .canonical_import_alias("@ext.shared", "api"),
        Some("HostApi")
    );
    assert_eq!(
        comp_ba
            .name_rules()
            .canonical_import_alias("@ext.shared", "api"),
        Some("GuestApi")
    );
    assert_eq!(
        comp_ab
            .name_rules()
            .canonical_import_alias("@ext.guest.net", "send"),
        Some("GuestNet.send")
    );
    assert_eq!(
        comp_ab
            .name_rules()
            .global_alias_cow("__erek_bridge_mod_Auth")
            .as_deref(),
        Some("BridgeMod.Auth")
    );
    assert_eq!(
        comp_ab
            .name_rules()
            .global_source_wildcard_depth("__payload__"),
        3
    );
    assert_eq!(comp_ab.name_rules().jsbridge_registrars().len(), 1);

    let sums = comp_ab.framework_summaries();
    let shared_sum = sums
        .iter()
        .find(|r| r.name == "@ext.shared.fn" && r.arity == crate::summary::ArityMatch::Exact(1))
        .expect("shared summary present");
    assert_eq!(shared_sum.summary.doc, "HostFn");
    assert!(
        sums.iter()
            .any(|r| r.name == "@ext.guest.only" && r.arity == crate::summary::ArityMatch::Any)
    );

    let c1 = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "SRC_A".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "SINK_A".to_owned(),
        }],
        extra_summaries: vec![crate::summary::SummaryRule::exact(
            "custom.op",
            1,
            Summary::new("First"),
        )],
        lifecycle_harness: false,
        ..TaintConfig::default()
    };
    let c2 = TaintConfig {
        sources: vec![
            SourceSpec::GlobalLoad {
                name: "SRC_A".to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "SRC_B".to_owned(),
            },
        ],
        sinks: vec![
            SinkSpec::Call {
                name: "SINK_A".to_owned(),
            },
            SinkSpec::Call {
                name: "SINK_B".to_owned(),
            },
        ],
        extra_summaries: vec![
            crate::summary::SummaryRule::exact("custom.op", 1, Summary::new("Duplicate")),
            crate::summary::SummaryRule::any("custom.op2", Summary::new("Second")),
        ],
        lifecycle_harness: true,
        ..TaintConfig::default()
    };
    let mut composed = compose_taint_configs(vec![model_a, model_b], &[c1.clone(), c2.clone()]);
    apply_taint_config(&mut composed, &c2);
    assert!(composed.lifecycle_harness);
    assert!(composed.platform_model.is_some());
    assert_eq!(composed.sources.len(), 2);
    assert_eq!(composed.sinks.len(), 2);
    assert_eq!(composed.extra_summaries.len(), 2);
    assert_eq!(composed.extra_summaries[0].summary.doc, "First");
}

#[test]
fn composite_platform_wires_bridge_init_preamble_offsets_and_cross_vm_events_e2e() {
    use std::ops::Range;

    use erek_analysis::bridge::{
        BridgeEventEmitSite, BridgeEventListenerSite, BridgeEventPayload, BridgeModuleExport,
        BridgeSurface, wire_bridge_surfaces,
    };
    use erek_analysis::callgraph::ChannelDomain;
    use erek_analysis::lifecycle::{
        EntryPlan, LifecycleArgSpec, LifecycleComponentSpec, LifecycleHarnessConfig,
        LifecycleHookCall, SharedPreambleInit,
    };
    use erek_analysis::module_link::ModuleLinkTable;
    use erek_ir::op::EnvBase;

    use super::{CompositePlatform, ReactiveTaintViewCtx};

    const UNWIRED_EVT_GLOBAL: &str = "__guest_unwired_evt_payload__";

    let mut m = Module::new();
    let d_rec = m.sym.intern("Lcomposite_bridge;");
    let mut cls = ClassData::new(d_rec, d_rec);
    cls.role = ClassRole::Global;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let add_fn = |m: &mut Module,
                  name: &str,
                  kind: FunctionKind,
                  role: erek_ir::module::FuncRole,
                  n_params: u16|
     -> (FuncId, BlockId) {
        let s = m.sym.intern(name);
        let fid = FuncId::new(m.functions.len() as u32);
        let mut fd = FunctionData::new(cid, s, kind);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        fd.role = role;
        for i in 0..n_params {
            let pv = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Param(i),
                ty: Ty::Any,
            });
            fd.params.push(pv);
        }
        let bid = BlockId::new(m.blocks.len() as u32);
        m.blocks.push(Block::default());
        fd.blocks.push(bid);
        m.functions.push(fd);
        m.classes[cid.index()].methods.push(fid);
        (fid, bid)
    };
    let push_in = |m: &mut Module, bid: BlockId, op: Op, has_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = has_res.then(|| {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            v
        });
        m.insts.push(Inst {
            op,
            result: rv,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    };

    let s_host_src = m.sym.intern("HOST_SECRET");
    let s_preamble_b = m.sym.intern("GUEST_PREAMBLE_SRC");
    let s_unwired = m.sym.intern(UNWIRED_EVT_GLOBAL);
    let s_sink = m.sym.intern("sink");
    let s_emitter = m.sym.intern("HostBus");
    let s_emit = m.sym.intern("emitArray");
    let s_listen = m.sym.intern("subscribe");
    let s_ev_wired = m.sym.intern("auth_ready");
    let s_ev_unwired = m.sym.intern("offline_ping");
    let c_ev_wired = m.consts.push(Const::String(s_ev_wired));
    let c_ev_unwired = m.consts.push(Const::String(s_ev_unwired));
    let c_idx1 = m.consts.push(Const::Int32(1));
    let c_empty_arr = m.consts.push_array(Vec::new());

    // 1. Host exported bridge method (`surface.module_exports`): emits `auth_ready` via
    //    `ArrayElement { array, index: 1, .. }`.
    let (f_tm_method, b_tm) = add_fn(
        &mut m,
        "hostExportedTrigger",
        FunctionKind::Function,
        erek_ir::module::FuncRole::Normal,
        3,
    );
    let (_, v_hsrc) = push_in(
        &mut m,
        b_tm,
        Op::TryGetGlobal {
            name: s_host_src,
            default: None,
        },
        true,
    );
    let (_, v_arr) = push_in(
        &mut m,
        b_tm,
        Op::AllocArray {
            shape: Some(c_empty_arr),
        },
        true,
    );
    let (_, v_idx1) = push_in(&mut m, b_tm, Op::LoadConst(c_idx1), true);
    let _ = push_in(
        &mut m,
        b_tm,
        Op::StoreOwnPropIdx {
            object: v_arr,
            index: v_idx1,
            value: v_hsrc,
            kind: erek_ir::op::OwnStoreKind::OwnProp,
        },
        false,
    );
    let (_, v_bus_h) = push_in(
        &mut m,
        b_tm,
        Op::TryGetGlobal {
            name: s_emitter,
            default: None,
        },
        true,
    );
    let (_, fn_emit) = push_in(
        &mut m,
        b_tm,
        Op::LoadProp {
            object: v_bus_h,
            name: s_emit,
        },
        true,
    );
    let (_, v_ev_w_h) = push_in(&mut m, b_tm, Op::LoadConst(c_ev_wired), true);
    let (emit_iid, _) = push_in(
        &mut m,
        b_tm,
        Op::Call {
            callee: fn_emit,
            this: Some(v_bus_h),
            args: vec![v_ev_w_h, v_arr],
            kind: CallKind::Dynamic,
        },
        false,
    );
    let _ = push_in(&mut m, b_tm, Op::Return { value: None }, false);

    // Constructor on `BridgeModuleExport` must NOT be scheduled as a steady method.
    let (f_tm_ctor, b_tm_ctor) = add_fn(
        &mut m,
        "HostModCtor",
        FunctionKind::Constructor,
        erek_ir::module::FuncRole::Normal,
        3,
    );
    let _ = push_in(&mut m, b_tm_ctor, Op::Return { value: None }, false);

    // 3. Guest wired listener callback (`cb_wired`): receives `HOST_SECRET` from `emit_iid`,
    //    while its `GlobalLoad(UNWIRED_EVT_GLOBAL)` steady-call fallback MUST be scrubbed to `Undefined`!
    let (f_cb_wired, b_cb_w) = add_fn(
        &mut m,
        "onWiredReady",
        FunctionKind::Arrow,
        erek_ir::module::FuncRole::Normal,
        4,
    );
    let p_wired_payload = m.functions[f_cb_wired.index()].params[3];
    let (_, v_sink_w) = push_in(
        &mut m,
        b_cb_w,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (wired_sink_iid, _) = push_in(
        &mut m,
        b_cb_w,
        Op::Call {
            callee: v_sink_w,
            this: None,
            args: vec![p_wired_payload],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_in(&mut m, b_cb_w, Op::Return { value: None }, false);

    // 4. Guest unwired listener callback (`cb_unwired`): MUST keep `GlobalLoad(UNWIRED_EVT_GLOBAL)`!
    let (f_cb_unwired, b_cb_u) = add_fn(
        &mut m,
        "onUnwiredPing",
        FunctionKind::Arrow,
        erek_ir::module::FuncRole::Normal,
        4,
    );
    let p_unwired_payload = m.functions[f_cb_unwired.index()].params[3];
    let (_, v_sink_u) = push_in(
        &mut m,
        b_cb_u,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (unwired_sink_iid, _) = push_in(
        &mut m,
        b_cb_u,
        Op::Call {
            callee: v_sink_u,
            this: None,
            args: vec![p_unwired_payload],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_in(&mut m, b_cb_u, Op::Return { value: None }, false);

    // 5. Guest hook consuming `SharedPreamble(0)` in child plan B (shifted to `SharedPreamble(1)`!).
    let (f_guest_hook, b_gh) = add_fn(
        &mut m,
        "onGuestPreamble",
        FunctionKind::Function,
        erek_ir::module::FuncRole::Normal,
        4,
    );
    let p_guest_pre = m.functions[f_guest_hook.index()].params[3];
    let (_, v_sink_g) = push_in(
        &mut m,
        b_gh,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (preamble_sink_iid, _) = push_in(
        &mut m,
        b_gh,
        Op::Call {
            callee: v_sink_g,
            this: None,
            args: vec![p_guest_pre],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_in(&mut m, b_gh, Op::Return { value: None }, false);

    // 6. Guest module init (`guest_init`): registers `f_cb_wired` via `PutLexVar`/`GetLexVar`
    //    and `f_cb_unwired` directly via `DefineFunc`.
    let (f_guest_init, b_gi) = add_fn(
        &mut m,
        "guest_init",
        FunctionKind::Function,
        erek_ir::module::FuncRole::ModuleInit,
        3,
    );
    let _ = push_in(
        &mut m,
        b_gi,
        Op::NewLexEnv {
            parent: EnvBase::Current,
            num_vars: 1,
            kind: erek_ir::op::LexEnvKind::Plain,
        },
        true,
    );
    let (_, v_cb_w_def) = push_in(
        &mut m,
        b_gi,
        Op::DefineFunc {
            body: f_cb_wired,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push_in(
        &mut m,
        b_gi,
        Op::PutLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            value: v_cb_w_def,
            kind: erek_ir::op::LexEnvKind::Plain,
        },
        false,
    );
    let (_, v_cb_w_lex) = push_in(
        &mut m,
        b_gi,
        Op::GetLexVar {
            env: EnvBase::Current,
            level: 0,
            slot: 0,
            kind: erek_ir::op::LexEnvKind::Plain,
        },
        true,
    );
    let (_, v_bus_g) = push_in(
        &mut m,
        b_gi,
        Op::TryGetGlobal {
            name: s_emitter,
            default: None,
        },
        true,
    );
    let (_, fn_sub) = push_in(
        &mut m,
        b_gi,
        Op::LoadProp {
            object: v_bus_g,
            name: s_listen,
        },
        true,
    );
    let (_, v_ev_w_g) = push_in(&mut m, b_gi, Op::LoadConst(c_ev_wired), true);
    let (listen_wired_iid, _) = push_in(
        &mut m,
        b_gi,
        Op::Call {
            callee: fn_sub,
            this: Some(v_bus_g),
            args: vec![v_ev_w_g, v_cb_w_lex],
            kind: CallKind::Dynamic,
        },
        false,
    );
    let (_, v_ev_u_g) = push_in(&mut m, b_gi, Op::LoadConst(c_ev_unwired), true);
    let (_, v_cb_u_def) = push_in(
        &mut m,
        b_gi,
        Op::DefineFunc {
            body: f_cb_unwired,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (listen_unwired_iid, _) = push_in(
        &mut m,
        b_gi,
        Op::Call {
            callee: fn_sub,
            this: Some(v_bus_g),
            args: vec![v_ev_u_g, v_cb_u_def],
            kind: CallKind::Dynamic,
        },
        false,
    );
    let _ = push_in(&mut m, b_gi, Op::Return { value: None }, false);
    let _ = s_preamble_b;
    let _ = s_unwired;

    #[derive(Debug)]
    struct HostBridgeModel {
        f_tm_ctor: FuncId,
        f_tm_method: FuncId,
        b_tm: BlockId,
        emit_iid: InstId,
        s_ev_wired: erek_ir::Sym,
        v_arr: ValueId,
        direct_elem: Option<ValueId>,
    }
    impl AnalysisPlatform for HostBridgeModel {
        fn extract_bridge_surface_in_range(
            &self,
            _module: &Module,
            _links: &ModuleLinkTable,
            func_range: Range<usize>,
        ) -> BridgeSurface {
            let mut surf = BridgeSurface::default();
            if func_range.contains(&self.f_tm_method.index()) {
                let mut methods = BTreeMap::new();
                methods.insert("trigger".to_owned(), vec![self.f_tm_method, self.f_tm_ctor]);
                surf.module_exports.push(BridgeModuleExport {
                    class_name: "HostTriggerMod".to_owned(),
                    registered_names: vec!["HostTrigger".to_owned()],
                    ctor: Some(self.f_tm_ctor),
                    methods,
                    host_context: None,
                });
                surf.event_emits.push(BridgeEventEmitSite {
                    func: self.f_tm_method,
                    block: self.b_tm,
                    inst: self.emit_iid,
                    event_name: Some("auth_ready".to_owned()),
                    event_sym: Some(self.s_ev_wired),
                    payload: BridgeEventPayload::ArrayElement {
                        array: self.v_arr,
                        index: 1,
                        direct_elem: self.direct_elem,
                    },
                    from_host: true,
                });
            }
            surf
        }

        fn plan_entry(
            &self,
            module: &Module,
            _links: &ModuleLinkTable,
            _manifest_json: Option<&str>,
        ) -> EntryPlan {
            EntryPlan {
                config: LifecycleHarnessConfig::default(),
                init_funcs: Vec::new(),
                shared_preamble: vec![SharedPreambleInit::EmptyObject],
                pre_intern_syms: vec!["ctx"],
                components: Vec::new(),
                has_classes: !module.classes.is_empty(),
            }
        }
    }
    impl TaintPlatformModel for HostBridgeModel {}

    let dom9 = ChannelDomain::new(9).expect("domain 9");

    #[derive(Debug)]
    struct GuestBridgeModel {
        f_guest_init: FuncId,
        b_gi: BlockId,
        emit_iid: InstId,
        v_arr: ValueId,
        listen_wired_iid: InstId,
        v_cb_w_lex: ValueId,
        listen_unwired_iid: InstId,
        v_cb_u_def: ValueId,
        f_cb_wired: FuncId,
        f_cb_unwired: FuncId,
        f_guest_hook: FuncId,
        dom9: ChannelDomain,
    }
    impl AnalysisPlatform for GuestBridgeModel {
        fn extract_bridge_surface_in_range(
            &self,
            _module: &Module,
            _links: &ModuleLinkTable,
            func_range: Range<usize>,
        ) -> BridgeSurface {
            let mut surf = BridgeSurface::default();
            if func_range.contains(&self.f_guest_init.index()) {
                surf.event_listeners.push(BridgeEventListenerSite {
                    func: self.f_guest_init,
                    block: self.b_gi,
                    inst: self.listen_wired_iid,
                    event_name: Some("auth_ready".to_owned()),
                    callback: self.v_cb_w_lex,
                    unwired_payload_global: Some(UNWIRED_EVT_GLOBAL),
                    channel_domain: self.dom9,
                });
                surf.event_listeners.push(BridgeEventListenerSite {
                    func: self.f_guest_init,
                    block: self.b_gi,
                    inst: self.listen_unwired_iid,
                    event_name: Some("offline_ping".to_owned()),
                    callback: self.v_cb_u_def,
                    unwired_payload_global: Some(UNWIRED_EVT_GLOBAL),
                    channel_domain: self.dom9,
                });
            }
            surf
        }

        fn plan_entry(
            &self,
            module: &Module,
            _links: &ModuleLinkTable,
            _manifest_json: Option<&str>,
        ) -> EntryPlan {
            EntryPlan {
                config: LifecycleHarnessConfig::default(),
                init_funcs: vec![self.f_guest_init],
                shared_preamble: vec![SharedPreambleInit::GlobalLoad("GUEST_PREAMBLE_SRC")],
                pre_intern_syms: vec!["ctx", "props"],
                components: vec![LifecycleComponentSpec {
                    class_id: ClassId::new(0),
                    ctor: FuncId::new(u32::MAX),
                    ctor_args: Vec::new(),
                    context_prop: None,
                    creation_calls: Vec::new(),
                    steady_calls: vec![
                        LifecycleHookCall {
                            func: self.f_cb_wired,
                            args: vec![LifecycleArgSpec::GlobalLoad(UNWIRED_EVT_GLOBAL)],
                        },
                        LifecycleHookCall {
                            func: self.f_cb_unwired,
                            args: vec![LifecycleArgSpec::GlobalLoad(UNWIRED_EVT_GLOBAL)],
                        },
                        LifecycleHookCall {
                            func: self.f_guest_hook,
                            args: vec![LifecycleArgSpec::SharedPreamble(0)],
                        },
                    ],
                    teardown_calls: Vec::new(),
                }],
                has_classes: !module.classes.is_empty(),
            }
        }
    }
    impl TaintPlatformModel for GuestBridgeModel {
        fn populate_reactive_view_edges(
            &self,
            _ctx: &ReactiveTaintViewCtx<'_, '_>,
            index: &mut crate::reactive::ReactiveTaintIndex,
            _gap_edges: &mut BTreeMap<InstId, Vec<FuncId>>,
        ) {
            // Pre-seed raw `v_arr` on `emit_iid` so `CompositePlatform` MUST override
            // `existing.recv_this` and `existing.prop_arg` with the extracted element (`P2-10`).
            index.declare_watch_calls.insert(
                self.emit_iid,
                crate::reactive::DeclareWatchInfo {
                    recv_this: self.v_arr,
                    prop_arg: self.v_arr,
                    watch_funcs: Vec::new(),
                },
            );
        }
    }

    let guest_model: Arc<dyn TaintPlatformModel> = Arc::new(GuestBridgeModel {
        f_guest_init,
        b_gi,
        emit_iid,
        v_arr,
        listen_wired_iid,
        v_cb_w_lex,
        listen_unwired_iid,
        v_cb_u_def,
        f_cb_wired,
        f_cb_unwired,
        f_guest_hook,
        dom9,
    });

    // Unlinked path (`direct_elem: Some(v_hsrc)`): exercises `declare_watch_calls` directly at `emit_iid`.
    let unlinked_composite = CompositePlatform::arc(vec![
        Arc::new(HostBridgeModel {
            f_tm_ctor,
            f_tm_method,
            b_tm,
            emit_iid,
            s_ev_wired,
            v_arr,
            direct_elem: Some(v_hsrc),
        }),
        Arc::clone(&guest_model),
    ]);
    let rep_unlinked_direct = run_taint(
        &m,
        &TaintConfig {
            sources: vec![SourceSpec::GlobalLoad {
                name: "HOST_SECRET".to_owned(),
            }],
            sinks: vec![SinkSpec::Call {
                name: "sink".to_owned(),
            }],
            lifecycle_harness: true,
            platform_model: Some(unlinked_composite),
            ..TaintConfig::default()
        },
    );
    assert!(
        rep_unlinked_direct
            .hits
            .iter()
            .any(|h| h.call == wired_sink_iid),
        "unlinked direct_elem ArrayElement[1] must propagate via declare_watch_calls: {:?}",
        rep_unlinked_direct.hits
    );

    // Linked path (`direct_elem: None` + `wire_bridge_surfaces`): synthesizes `__erek_bridge_init__`,
    // `LoadPropIdx`, `StoreGlobal`/`TryGetGlobal`, and `Call(cb, [payload])` end-to-end!
    let composite = CompositePlatform::arc(vec![
        Arc::new(HostBridgeModel {
            f_tm_ctor,
            f_tm_method,
            b_tm,
            emit_iid,
            s_ev_wired,
            v_arr,
            direct_elem: None,
        }),
        guest_model,
    ]);
    let pre_links =
        ModuleLinkTable::build_with_policy_chain(&m, None, composite.specifier_policy_chain());
    let surface = composite.extract_bridge_surface(&m, &pre_links);
    let link_rep = wire_bridge_surfaces(&mut m, 1, 1, &surface);
    let f_bridge_init = link_rep
        .synthesized_init_func
        .expect("wire_bridge_surfaces synthesizes __erek_bridge_init__");

    let links =
        ModuleLinkTable::build_with_policy_chain(&m, None, composite.specifier_policy_chain());
    let plan = composite.plan_entry(&m, &links, None);
    assert_eq!(plan.init_funcs, vec![f_bridge_init, f_guest_init]);
    assert_eq!(plan.shared_preamble.len(), 2);
    assert_eq!(plan.pre_intern_syms, vec!["ctx", "props"]);
    assert_eq!(plan.components.len(), 2);
    assert_eq!(
        plan.components[0].steady_calls[0].args,
        vec![LifecycleArgSpec::Undefined],
        "wired host-emitted event callback must replace GlobalLoad(UNWIRED_EVT_GLOBAL) with Undefined"
    );
    assert_eq!(
        plan.components[0].steady_calls[1].args,
        vec![LifecycleArgSpec::GlobalLoad(UNWIRED_EVT_GLOBAL)],
        "unwired event callback must keep GlobalLoad(UNWIRED_EVT_GLOBAL)"
    );
    assert_eq!(
        plan.components[0].steady_calls[2].args,
        vec![LifecycleArgSpec::SharedPreamble(1)],
        "second child plan SharedPreamble(0) must shift by first plan's preamble length"
    );
    assert_eq!(
        plan.components[1]
            .steady_calls
            .iter()
            .map(|h| h.func)
            .collect::<Vec<_>>(),
        vec![f_tm_method],
        "exported bridge module methods (excluding Constructor) must be scheduled in steady_calls"
    );

    // Run 1: `UNWIRED_EVT_GLOBAL` + `GUEST_PREAMBLE_SRC` tainted, `HOST_SECRET` clean:
    // `unwired_sink_iid` and `preamble_sink_iid` must fire, while `wired_sink_iid` stays clean!
    let cfg_unwired = TaintConfig {
        sources: vec![
            SourceSpec::GlobalLoad {
                name: UNWIRED_EVT_GLOBAL.to_owned(),
            },
            SourceSpec::GlobalLoad {
                name: "GUEST_PREAMBLE_SRC".to_owned(),
            },
        ],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: true,
        platform_model: Some(Arc::clone(&composite)),
        ..TaintConfig::default()
    };
    let rep_unwired = run_taint(&m, &cfg_unwired);
    assert!(
        rep_unwired.hits.iter().any(|h| h.call == unwired_sink_iid),
        "unwired listener must receive UNWIRED_EVT_GLOBAL: {:?}",
        rep_unwired.hits
    );
    assert!(
        rep_unwired.hits.iter().any(|h| h.call == preamble_sink_iid),
        "shifted SharedPreamble(1) must deliver GUEST_PREAMBLE_SRC: {:?}",
        rep_unwired.hits
    );
    assert!(
        !rep_unwired.hits.iter().any(|h| h.call == wired_sink_iid),
        "wired listener must NOT be polluted by UNWIRED_EVT_GLOBAL: {:?}",
        rep_unwired.hits
    );

    // Run 2: `HOST_SECRET` tainted, `UNWIRED_EVT_GLOBAL` clean:
    // `f_tm_method` runs via exported module steady_calls, emits `auth_ready` array[1] -> `wired_sink_iid`!
    let cfg_host = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "HOST_SECRET".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: true,
        platform_model: Some(composite),
        ..TaintConfig::default()
    };
    let rep_host = run_taint(&m, &cfg_host);
    assert!(
        rep_host.hits.iter().any(|h| h.call == wired_sink_iid),
        "host-emitted ArrayElement[1] payload must reach wired listener sink: {:?}",
        rep_host.hits
    );
    assert!(
        !rep_host.hits.iter().any(|h| h.call == unwired_sink_iid),
        "host-emitted auth_ready event must NOT leak to offline_ping listener: {:?}",
        rep_host.hits
    );
}

#[test]
fn prepared_module_owned_and_borrowed_auto_invoke_prepare_module_without_unnecessary_clones() {
    use std::sync::atomic::AtomicUsize;

    #[derive(Debug)]
    struct NormalizingModel {
        needs_prep: bool,
        prep_calls: Arc<AtomicUsize>,
    }

    impl AnalysisPlatform for NormalizingModel {
        fn needs_prepare_module(&self, module: &Module) -> bool {
            self.needs_prep && module.sym.get("__unprepared_raw_src__").is_some()
        }

        fn prepare_module(&self, module: &mut Module) {
            self.prep_calls.fetch_add(1, Ordering::SeqCst);
            let Some(raw_sym) = module.sym.get("__unprepared_raw_src__") else {
                return;
            };
            let norm_sym = module.sym.intern("NORMALIZED_SECRET");
            for inst in &mut module.insts {
                if let Op::TryGetGlobal { name, .. } = &mut inst.op
                    && *name == raw_sym
                {
                    *name = norm_sym;
                }
            }
        }
    }

    impl TaintPlatformModel for NormalizingModel {}

    let mut m = Module::new();
    let d_rec = m.sym.intern("Lprep;");
    let mut cls = ClassData::new(d_rec, d_rec);
    cls.role = ClassRole::Global;
    m.classes.push(cls);

    let s_fn = m.sym.intern("entry");
    let s_raw = m.sym.intern("__unprepared_raw_src__");
    let s_sink = m.sym.intern("sink");

    let mut fd = FunctionData::new(ClassId::new(0), s_fn, FunctionKind::Function);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    let f_entry = FuncId::new(0);
    let b0 = BlockId::new(0);
    m.blocks.push(Block::default());
    fd.blocks.push(b0);
    m.functions.push(fd);

    let push_op = |m: &mut Module, op: Op, has_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let res = if has_res {
            let vid = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            Some(vid)
        } else {
            None
        };
        m.insts.push(Inst {
            op,
            result: res,
            block: b0,
            loc: None,
        });
        m.blocks[b0.index()].insts.push(iid);
        (iid, res.unwrap_or(ValueId::new(0)))
    };

    let (_, v_src) = push_op(
        &mut m,
        Op::TryGetGlobal {
            name: s_raw,
            default: None,
        },
        true,
    );
    let (_, v_sink) = push_op(
        &mut m,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (sink_iid, _) = push_op(
        &mut m,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_src],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push_op(&mut m, Op::Return { value: None }, false);
    let _ = f_entry;

    // 1a. When `needs_prepare_module` is `false` and `prepare_module` does not mutate
    //     the module, `PreparedModule::borrowed` retains the borrowed reference.
    let mut m_clean = Module::new();
    let d_clean = m_clean.sym.intern("Lclean;");
    let mut cls_clean = ClassData::new(d_clean, d_clean);
    cls_clean.role = ClassRole::Global;
    m_clean.classes.push(cls_clean);
    let prep_calls_clean = Arc::new(AtomicUsize::new(0));
    let cfg_clean = TaintConfig {
        lifecycle_harness: false,
        platform_model: Some(Arc::new(NormalizingModel {
            needs_prep: false,
            prep_calls: Arc::clone(&prep_calls_clean),
        })),
        ..TaintConfig::default()
    };
    let borrowed_clean = PreparedModule::borrowed(&m_clean, &cfg_clean);
    assert!(
        borrowed_clean.is_borrowed(),
        "PreparedModule::borrowed must stay borrowed when prepare_module makes no mutation"
    );
    assert_eq!(prep_calls_clean.load(Ordering::SeqCst), 1);

    // 1b. Even when `needs_prepare_module` returns `false`, default `prepare_module_cow`
    //     probes `prepare_module` on `Cow::Borrowed`, promoting to `Owned` when mutated
    //     without touching caller `&m`.
    let prep_calls_legacy = Arc::new(AtomicUsize::new(0));
    let cfg_legacy = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "NORMALIZED_SECRET".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: false,
        platform_model: Some(Arc::new(NormalizingModel {
            needs_prep: false,
            prep_calls: Arc::clone(&prep_calls_legacy),
        })),
        ..TaintConfig::default()
    };
    let borrowed_legacy = PreparedModule::borrowed(&m, &cfg_legacy);
    assert!(
        !borrowed_legacy.is_borrowed(),
        "PreparedModule::borrowed must promote to owned when legacy prepare_module mutates"
    );
    assert_eq!(prep_calls_legacy.load(Ordering::SeqCst), 1);
    assert!(m.sym.get("NORMALIZED_SECRET").is_none());
    let rep_legacy = crate::driver::run_taint_prepared(&borrowed_legacy, &cfg_legacy);
    assert!(rep_legacy.hits.iter().any(|h| h.call == sink_iid));

    // 2. When `needs_prepare_module` is `true`, both `PreparedModule::borrowed` (`run_taint`)
    //    and `PreparedModule::owned` invoke `prepare_module` automatically.
    let prep_calls_active = Arc::new(AtomicUsize::new(0));
    let cfg_active = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "NORMALIZED_SECRET".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        lifecycle_harness: false,
        platform_model: Some(Arc::new(NormalizingModel {
            needs_prep: true,
            prep_calls: Arc::clone(&prep_calls_active),
        })),
        ..TaintConfig::default()
    };
    let borrowed_active = PreparedModule::borrowed(&m, &cfg_active);
    assert!(
        !borrowed_active.is_borrowed(),
        "PreparedModule::borrowed must clone and prepare when needs_prepare_module is true"
    );
    assert_eq!(prep_calls_active.load(Ordering::SeqCst), 1);
    assert!(
        m.sym.get("NORMALIZED_SECRET").is_none(),
        "original borrowed Module must remain untouched"
    );

    let rep_borrowed = run_taint(&m, &cfg_active);
    assert_eq!(prep_calls_active.load(Ordering::SeqCst), 2);
    assert!(rep_borrowed.hits.iter().any(|h| h.call == sink_iid));

    let owned_active = PreparedModule::owned(m.clone(), &cfg_active);
    assert_eq!(prep_calls_active.load(Ordering::SeqCst), 3);
    let rep_owned = crate::driver::run_taint_prepared(&owned_active, &cfg_active);
    assert!(rep_owned.hits.iter().any(|h| h.call == sink_iid));
}

#[test]
fn composite_platform_flattens_nested_composites_binds_channels_shares_lex_env_and_links_bridges() {
    use std::ops::Range;
    use std::sync::atomic::AtomicUsize;

    use erek_analysis::bridge::{BridgeModuleExport, BridgeModuleImportSite, BridgeSurface};
    use erek_analysis::callgraph::{ChannelDomain, ReactiveModelIndex};
    use erek_analysis::dataflow::StaticLexEnvIndex;
    use erek_analysis::module_link::ModuleLinkTable;

    use super::CompositePlatform;

    #[derive(Debug)]
    struct ChannelLeafModel {
        tag: &'static str,
        requested_channels: &'static [&'static str],
        bound_domains: Vec<ChannelDomain>,
        lex_env_calls: Arc<AtomicUsize>,
        fallback_calls: Arc<AtomicUsize>,
        prep_calls: Arc<AtomicUsize>,
        export_mod: Option<&'static str>,
        import_mod: Option<&'static str>,
    }

    impl AnalysisPlatform for ChannelLeafModel {
        fn prepare_module(&self, _module: &mut Module) {
            self.prep_calls.fetch_add(1, Ordering::SeqCst);
        }

        fn build_reactive_model(
            &self,
            module: &Module,
            links: &ModuleLinkTable,
        ) -> ReactiveModelIndex {
            self.fallback_calls.fetch_add(1, Ordering::SeqCst);
            let lex_env = StaticLexEnvIndex::build(module, links);
            ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(module, links, &lex_env)
        }

        fn extract_bridge_surface_in_range(
            &self,
            module: &Module,
            _links: &ModuleLinkTable,
            func_range: Range<usize>,
        ) -> BridgeSurface {
            let mut surf = BridgeSurface::default();
            if let Some(exp_name) = self.export_mod {
                for fi in func_range.clone() {
                    let fid = FuncId::new(fi as u32);
                    if module.func(fid).and_then(|fd| module.sym.resolve(fd.name))
                        == Some("hostExportFn")
                    {
                        let mut methods = BTreeMap::new();
                        methods.insert("ping".to_owned(), vec![fid]);
                        surf.module_exports.push(BridgeModuleExport {
                            class_name: format!("{exp_name}Impl"),
                            registered_names: vec![exp_name.to_owned()],
                            ctor: None,
                            methods,
                            host_context: None,
                        });
                    }
                }
            }
            if let Some(imp_name) = self.import_mod {
                for fi in func_range {
                    let fid = FuncId::new(fi as u32);
                    let Some(fd) = module.func(fid) else {
                        continue;
                    };
                    for &b in &fd.blocks {
                        let Some(bb) = module.block(b) else { continue };
                        for &iid in &bb.insts {
                            if matches!(
                                module.inst(iid).map(|i| &i.op),
                                Some(Op::TryGetGlobal { .. })
                            ) && module.inst(iid).and_then(|i| i.result).is_some()
                            {
                                surf.module_imports.push(BridgeModuleImportSite {
                                    func: fid,
                                    block: b,
                                    inst: iid,
                                    module_name: imp_name.to_owned(),
                                });
                            }
                        }
                    }
                }
            }
            surf
        }
    }

    impl TaintPlatformModel for ChannelLeafModel {
        fn bind_channels(
            &self,
            registry: &mut ChannelRegistry,
        ) -> Option<Arc<dyn TaintPlatformModel>> {
            let mut bound_domains = Vec::with_capacity(self.requested_channels.len());
            for &ch in self.requested_channels {
                bound_domains.push(registry.register(ch).expect("free channel slot"));
            }
            Some(Arc::new(Self {
                tag: self.tag,
                requested_channels: self.requested_channels,
                bound_domains,
                lex_env_calls: Arc::clone(&self.lex_env_calls),
                fallback_calls: Arc::clone(&self.fallback_calls),
                prep_calls: Arc::clone(&self.prep_calls),
                export_mod: self.export_mod,
                import_mod: self.import_mod,
            }))
        }

        fn build_reactive_model_with_lex_env(
            &self,
            module: &Module,
            links: &ModuleLinkTable,
            lex_env: &StaticLexEnvIndex,
        ) -> ReactiveModelIndex {
            self.lex_env_calls.fetch_add(1, Ordering::SeqCst);
            assert_eq!(
                self.bound_domains.len(),
                self.requested_channels.len(),
                "leaf model {} must be invoked on its channel-bound clone",
                self.tag
            );
            ReactiveModelIndex::from_es_accessors_with_links_and_lex_env(module, links, lex_env)
        }
    }

    let lex_env_calls = Arc::new(AtomicUsize::new(0));
    let fallback_calls = Arc::new(AtomicUsize::new(0));
    let host_prep = Arc::new(AtomicUsize::new(0));
    let guest_prep = Arc::new(AtomicUsize::new(0));
    let plugin_prep = Arc::new(AtomicUsize::new(0));

    let leaf_host: Arc<dyn TaintPlatformModel> = Arc::new(ChannelLeafModel {
        tag: "host",
        requested_channels: &["host.singleton", "host.scoped"],
        bound_domains: Vec::new(),
        lex_env_calls: Arc::clone(&lex_env_calls),
        fallback_calls: Arc::clone(&fallback_calls),
        prep_calls: Arc::clone(&host_prep),
        export_mod: Some("BridgePay"),
        import_mod: None,
    });
    let leaf_guest: Arc<dyn TaintPlatformModel> = Arc::new(ChannelLeafModel {
        tag: "guest",
        requested_channels: &["guest.events", "guest.kv"],
        bound_domains: Vec::new(),
        lex_env_calls: Arc::clone(&lex_env_calls),
        fallback_calls: Arc::clone(&fallback_calls),
        prep_calls: Arc::clone(&guest_prep),
        export_mod: None,
        import_mod: Some("BridgePay"),
    });
    let leaf_plugin: Arc<dyn TaintPlatformModel> = Arc::new(ChannelLeafModel {
        tag: "plugin",
        requested_channels: &["host.singleton", "plugin.cache"],
        bound_domains: Vec::new(),
        lex_env_calls: Arc::clone(&lex_env_calls),
        fallback_calls: Arc::clone(&fallback_calls),
        prep_calls: Arc::clone(&plugin_prep),
        export_mod: None,
        import_mod: None,
    });

    // Deeply nested `CompositePlatform`s must flatten iteratively in left-to-right leaf order
    // AND re-run `bind_channels` across all flattened leaves so zero slots collide (`P1-2`, `P2-14`)!
    let inner = CompositePlatform::arc(vec![Arc::clone(&leaf_guest)]);
    let mid = CompositePlatform::arc(vec![inner, leaf_plugin]);
    let composite = CompositePlatform::new(vec![leaf_host, mid]);

    assert_eq!(composite.models().len(), 3);
    let assigned: Vec<(&str, u8)> = composite
        .channel_registry()
        .iter()
        .map(|(n, d)| (n, d.raw()))
        .collect();
    assert_eq!(
        assigned,
        vec![
            ("host.singleton", 0),
            ("host.scoped", 1),
            ("guest.events", 2),
            ("guest.kv", 3),
            ("plugin.cache", 4),
        ]
    );

    // `build_reactive_model` builds `StaticLexEnvIndex` once (`P1-3`) and copies
    // `CompositePlatform::channel_registry` into `ReactiveModelIndex::channel_registry`.
    let empty_mod = Module::new();
    let empty_links = ModuleLinkTable::build(&empty_mod);
    let rm = composite.build_reactive_model(&empty_mod, &empty_links);
    assert_eq!(lex_env_calls.load(Ordering::SeqCst), 3);
    assert_eq!(fallback_calls.load(Ordering::SeqCst), 0);
    assert_eq!(&rm.channel_registry, composite.channel_registry());

    // `CompositePlatform::link_bridge_modules` handles 0, 1, and >=2 models cleanly (`P1-5`).
    let empty_comp = CompositePlatform::new(Vec::new());
    let (m0, rep0) =
        empty_comp.link_bridge_modules(vec![("h0".to_owned(), Module::new())], Vec::new());
    assert!(m0.functions.is_empty());
    assert_eq!(rep0.linked_bridge_modules, Vec::<String>::new());

    let single_comp = CompositePlatform::new(vec![CompositePlatform::arc(vec![])]);
    let (_, rep_zero_flat) = single_comp.link_bridge_modules(Vec::new(), Vec::new());
    assert_eq!(rep_zero_flat.rewritten_import_sites, 0);

    let make_host_mod = || {
        let mut hm = Module::new();
        let d = hm.sym.intern("Lhost;");
        let mut c = ClassData::new(d, d);
        c.role = ClassRole::Global;
        hm.classes.push(c);
        let s_fn = hm.sym.intern("hostExportFn");
        let mut fd = FunctionData::new(ClassId::new(0), s_fn, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        let b = BlockId::new(0);
        hm.blocks.push(Block::default());
        fd.blocks.push(b);
        hm.functions.push(fd);
        let iid = InstId::new(0);
        hm.insts.push(Inst {
            op: Op::Return { value: None },
            result: None,
            block: b,
            loc: None,
        });
        hm.blocks[0].insts.push(iid);
        hm
    };
    let make_guest_mod = || {
        let mut gm = Module::new();
        let d = gm.sym.intern("Lguest;");
        let mut c = ClassData::new(d, d);
        c.role = ClassRole::Global;
        gm.classes.push(c);
        let s_fn = gm.sym.intern("guestEntry");
        let s_imp = gm.sym.intern("rawBridgeImport");
        let mut fd = FunctionData::new(ClassId::new(0), s_fn, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        let b = BlockId::new(0);
        gm.blocks.push(Block::default());
        fd.blocks.push(b);
        gm.functions.push(fd);
        let iid0 = InstId::new(0);
        let v0 = ValueId::new(0);
        gm.values.push(Value {
            def: ValueDef::Inst(iid0),
            ty: Ty::Any,
        });
        gm.insts.push(Inst {
            op: Op::TryGetGlobal {
                name: s_imp,
                default: None,
            },
            result: Some(v0),
            block: b,
            loc: None,
        });
        let iid1 = InstId::new(1);
        gm.insts.push(Inst {
            op: Op::Return { value: Some(v0) },
            result: None,
            block: b,
            loc: None,
        });
        gm.blocks[0].insts.extend([iid0, iid1]);
        gm
    };

    let one_model_comp = CompositePlatform::new(vec![Arc::new(ChannelLeafModel {
        tag: "solo",
        requested_channels: &["solo.ch"],
        bound_domains: Vec::new(),
        lex_env_calls: Arc::clone(&lex_env_calls),
        fallback_calls: Arc::clone(&fallback_calls),
        prep_calls: Arc::new(AtomicUsize::new(0)),
        export_mod: Some("BridgePay"),
        import_mod: Some("BridgePay"),
    })]);
    let (_, rep1) = one_model_comp.link_bridge_modules(
        vec![("host".to_owned(), make_host_mod())],
        vec![("guest".to_owned(), make_guest_mod())],
    );
    assert_eq!(rep1.linked_bridge_modules, vec!["BridgePay"]);
    assert_eq!(rep1.rewritten_import_sites, 1);

    let (linked, link_rep) = composite.link_bridge_modules(
        vec![("host".to_owned(), make_host_mod())],
        vec![("guest".to_owned(), make_guest_mod())],
    );
    assert_eq!(host_prep.load(Ordering::SeqCst), 1);
    assert_eq!(guest_prep.load(Ordering::SeqCst), 1);
    assert_eq!(link_rep.linked_bridge_modules, vec!["BridgePay"]);
    assert_eq!(link_rep.rewritten_import_sites, 1);
    assert!(link_rep.synthesized_init_func.is_some());
    assert!(!linked.functions.is_empty());
}

#[test]
fn composite_platform_forwards_zero_alloc_summaries_and_handle_rules_end_to_end() {
    use erek_analysis::dataflow::heap::FieldChain;
    use erek_ir::module::FuncRole;
    use erek_ir::op::EnvBase;

    use super::CompositePlatform;

    #[derive(Debug)]
    struct AlphaRules;

    impl PlatformNameRules for AlphaRules {
        fn this_prop_receiver_alias(&self, prop_leaf: &str) -> Option<&'static str> {
            (prop_leaf == "context").then_some("HostContext")
        }

        fn property_return_type(&self, qualified_prop: &str) -> Option<&'static str> {
            match qualified_prop {
                "HostContext.bus" => Some("@alpha.EventBus"),
                "Shared.prop" => Some("@alpha.SharedHandle"),
                _ => None,
            }
        }

        fn factory_callback_payload_formal(
            &self,
            callee_cand: &str,
            declared_visible_formals: usize,
        ) -> CallbackPayloadSlot {
            if callee_cand == "@shared.watch" {
                CallbackPayloadSlot::None
            } else if callee_cand == "@shared.open" && declared_visible_formals == 2 {
                CallbackPayloadSlot::Formal(0)
            } else {
                CallbackPayloadSlot::Unknown
            }
        }

        fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
            cand.starts_with("@alpha.") || cand == "HostContext"
        }
    }

    #[derive(Debug)]
    struct AlphaModel {
        pipe_with: Summary,
        shared_sum: Summary,
    }

    impl AlphaModel {
        fn build() -> Self {
            Self {
                pipe_with: Summary::new("alpha-pipe-with")
                    .callback(1)
                    .gap_enter(Endpoint::Param(0), 0)
                    .gap_return(FieldChain::new())
                    .exclusive(),
                shared_sum: Summary::new("alpha-shared-sum").exclusive(),
            }
        }
    }

    impl AnalysisPlatform for AlphaModel {}

    impl TaintPlatformModel for AlphaModel {
        fn name_rules(&self) -> &dyn PlatformNameRules {
            &AlphaRules
        }

        fn lookup_framework_summary(&self, name: &str, argc: usize) -> Option<&Summary> {
            match (name, argc) {
                ("@alpha.EventBus.pipeWith", 2) => Some(&self.pipe_with),
                ("@shared.sum", 1) => Some(&self.shared_sum),
                _ => None,
            }
        }

        fn has_any_framework_summary(&self, name: &str) -> bool {
            matches!(name, "@alpha.EventBus.pipeWith" | "@shared.sum")
        }

        fn has_framework_callback_leaf(&self, leaf: &str) -> bool {
            matches!(leaf, "@alpha.EventBus.pipeWith" | "pipeWith")
        }
    }

    #[derive(Debug)]
    struct BetaRules;

    impl PlatformNameRules for BetaRules {
        fn property_return_type(&self, qualified_prop: &str) -> Option<&'static str> {
            match qualified_prop {
                "GuestContext.channel" => Some("@beta.Channel"),
                "Shared.prop" => Some("@beta.SharedHandle"),
                _ => None,
            }
        }

        fn factory_return_type(&self, callee_cand: &str) -> Option<&'static str> {
            (callee_cand == "@beta.openStore").then_some("@beta.Store")
        }

        fn factory_callback_payload_formal(
            &self,
            callee_cand: &str,
            declared_visible_formals: usize,
        ) -> CallbackPayloadSlot {
            match (callee_cand, declared_visible_formals) {
                ("@beta.openStore", 2) => CallbackPayloadSlot::Formal(0),
                ("@shared.open", 2) => CallbackPayloadSlot::Formal(1),
                ("@shared.watch", _) => CallbackPayloadSlot::Formal(0),
                _ => CallbackPayloadSlot::Unknown,
            }
        }

        fn is_sdk_receiver_candidate(&self, cand: &str) -> bool {
            cand.starts_with("@beta.")
        }
    }

    #[derive(Debug)]
    struct BetaModel {
        open_store: Summary,
        on_item: Summary,
        only_two: Summary,
        shared_sum: Summary,
    }

    impl BetaModel {
        fn build() -> Self {
            Self {
                open_store: Summary::new("beta-open-store")
                    .spawn_callback(0)
                    .exclusive(),
                on_item: Summary::new("beta-store-on-item")
                    .callback(1)
                    .gap_enter(Endpoint::Param(0), 0)
                    .exclusive(),
                only_two: Summary::new("beta-only-two")
                    .flow(Endpoint::Param(0), Endpoint::Return)
                    .exclusive(),
                shared_sum: Summary::new("beta-shared-sum").exclusive(),
            }
        }
    }

    impl AnalysisPlatform for BetaModel {}

    impl TaintPlatformModel for BetaModel {
        fn name_rules(&self) -> &dyn PlatformNameRules {
            &BetaRules
        }

        fn lookup_framework_summary(&self, name: &str, argc: usize) -> Option<&Summary> {
            match (name, argc) {
                ("@beta.openStore", 1) => Some(&self.open_store),
                ("@beta.Store.onItem", 2) => Some(&self.on_item),
                ("@beta.onlyTwo", 2) => Some(&self.only_two),
                ("@shared.sum", 1) => Some(&self.shared_sum),
                _ => None,
            }
        }

        fn has_any_framework_summary(&self, name: &str) -> bool {
            matches!(
                name,
                "@beta.openStore" | "@beta.Store.onItem" | "@beta.onlyTwo" | "@shared.sum"
            )
        }

        fn has_framework_callback_leaf(&self, leaf: &str) -> bool {
            matches!(
                leaf,
                "@beta.openStore" | "openStore" | "@beta.Store.onItem" | "onItem"
            )
        }
    }

    let composite = CompositePlatform::arc(vec![
        Arc::new(AlphaModel::build()),
        Arc::new(BetaModel::build()),
    ]);

    // 1. Direct forwarding & left-to-right leaf precedence on `CompositeNameRules` / `CompositePlatform`.
    assert!(composite.framework_summaries().is_empty());
    let rules = composite.name_rules();
    assert_eq!(
        rules.property_return_type("HostContext.bus"),
        Some("@alpha.EventBus")
    );
    assert_eq!(
        rules.property_return_type("GuestContext.channel"),
        Some("@beta.Channel")
    );
    assert_eq!(
        rules.property_return_type("Shared.prop"),
        Some("@alpha.SharedHandle")
    );
    assert_eq!(rules.property_return_type("Missing.prop"), None);

    assert_eq!(
        rules.factory_callback_payload_formal("@beta.openStore", 2),
        CallbackPayloadSlot::Formal(0)
    );
    assert_eq!(
        rules.factory_callback_payload_formal("@shared.open", 2),
        CallbackPayloadSlot::Formal(0)
    );
    assert_eq!(
        rules.factory_callback_payload_formal("@shared.watch", 2),
        CallbackPayloadSlot::None
    );
    assert_eq!(
        rules.factory_callback_payload_formal("@beta.openStore", 1),
        CallbackPayloadSlot::Unknown
    );

    assert_eq!(
        composite
            .lookup_framework_summary("@alpha.EventBus.pipeWith", 2)
            .map(|s| s.doc.as_str()),
        Some("alpha-pipe-with")
    );
    assert_eq!(
        composite
            .lookup_framework_summary("@beta.onlyTwo", 2)
            .map(|s| s.doc.as_str()),
        Some("beta-only-two")
    );
    assert!(
        composite
            .lookup_framework_summary("@beta.onlyTwo", 1)
            .is_none()
    );
    assert_eq!(
        composite
            .lookup_framework_summary("@shared.sum", 1)
            .map(|s| s.doc.as_str()),
        Some("alpha-shared-sum")
    );

    assert!(composite.has_any_framework_summary("@alpha.EventBus.pipeWith"));
    assert!(composite.has_any_framework_summary("@beta.onlyTwo"));
    assert!(!composite.has_any_framework_summary("@missing.api"));

    assert!(composite.has_framework_callback_leaf("pipeWith"));
    assert!(composite.has_framework_callback_leaf("onItem"));
    assert!(composite.has_framework_callback_leaf("@beta.Store.onItem"));
    assert!(!composite.has_framework_callback_leaf("onlyTwo"));

    // 2. End-to-end `run_taint` with `extra_summaries` empty and `framework_summaries()` empty:
    //    - `this.context.bus.pipeWith(SECRET, cb)` flows through `property_return_type` +
    //      `lookup_framework_summary` callback-gap (`gap_enter` + `gap_return`) into `sink`;
    //    - `openStore((store, meta) => ...)` binds `store` (formal 0 via `factory_callback_payload_formal`)
    //      to `@beta.Store`, so `store.onItem(SECRET, cb)` enters `cb` and hits `sink`, while
    //      `meta.onItem(SECRET, cb)` stays clean.
    let mut m = Module::new();
    let d_rec = m.sym.intern("Lcomp_gap;");
    let mut cls = ClassData::new(d_rec, d_rec);
    cls.role = ClassRole::ModuleRecord;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let s_req_beta = m.sym.intern("@beta");
    let s_open_store = m.sym.intern("openStore");
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_req_beta,
                lazy: false,
            }],
            imports: vec![ImportDecl::Regular {
                module_request: s_req_beta,
                import_name: s_open_store,
                local_name: s_open_store,
            }],
            exports: Vec::new(),
        }),
    });

    let add_fn =
        |m: &mut Module, name: &str, kind: FunctionKind, visible: u16| -> (FuncId, BlockId) {
            let sym = m.sym.intern(name);
            let fid = FuncId::new(m.functions.len() as u32);
            let mut fd = FunctionData::new(cid, sym, kind);
            fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
            if name == "func_main_0" {
                fd.role = FuncRole::ModuleInit;
                m.module_records[0].entry_func = Some(fid);
            }
            for i in 0..(3 + visible) {
                let pv = ValueId::new(m.values.len() as u32);
                m.values.push(Value {
                    def: ValueDef::Param(i),
                    ty: Ty::Any,
                });
                fd.params.push(pv);
            }
            let bid = BlockId::new(m.blocks.len() as u32);
            m.blocks.push(Block::default());
            fd.blocks.push(bid);
            m.functions.push(fd);
            m.classes[0].methods.push(fid);
            (fid, bid)
        };
    let push = |m: &mut Module, bid: BlockId, op: Op, has_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = has_res.then(|| {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            v
        });
        m.insts.push(Inst {
            op,
            result: rv,
            block: bid,
            loc: None,
        });
        m.blocks[bid.index()].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    };

    let s_secret = m.sym.intern("SECRET");
    let s_sink = m.sym.intern("sink");
    let s_context = m.sym.intern("context");
    let s_bus = m.sym.intern("bus");
    let s_pipe_with = m.sym.intern("pipeWith");
    let s_on_item = m.sym.intern("onItem");
    let s_clean_lit = m.sym.intern("benign");
    let c_clean = m.consts.push(Const::String(s_clean_lit));

    // Callback `(x) => x` used by `bus.pipeWith(...)`.
    let (f_pipe_id, b_pid) = add_fn(&mut m, "cb_pipe_id", FunctionKind::Arrow, 1);
    let p_pid_x = m.functions[f_pipe_id.index()].params[3];
    let _ = push(
        &mut m,
        b_pid,
        Op::Return {
            value: Some(p_pid_x),
        },
        false,
    );

    // Callback `(item) => sink(item)` for `store.onItem(SECRET, cb)` (positive).
    let (f_store_cb, b_scb) = add_fn(&mut m, "cb_store_hit", FunctionKind::Arrow, 1);
    let p_scb_item = m.functions[f_store_cb.index()].params[3];
    let (_, v_sink_s) = push(
        &mut m,
        b_scb,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (store_hit_iid, _) = push(
        &mut m,
        b_scb,
        Op::Call {
            callee: v_sink_s,
            this: None,
            args: vec![p_scb_item],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push(&mut m, b_scb, Op::Return { value: None }, false);

    // Callback `(item) => sink(item)` for `meta.onItem(SECRET, cb)` (negative: `meta` is formal 1).
    let (f_meta_cb, b_mcb) = add_fn(&mut m, "cb_meta_clean", FunctionKind::Arrow, 1);
    let p_mcb_item = m.functions[f_meta_cb.index()].params[3];
    let (_, v_sink_m) = push(
        &mut m,
        b_mcb,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (meta_clean_iid, _) = push(
        &mut m,
        b_mcb,
        Op::Call {
            callee: v_sink_m,
            this: None,
            args: vec![p_mcb_item],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push(&mut m, b_mcb, Op::Return { value: None }, false);

    // Factory callback `(store, meta) => { store.onItem(SECRET, cb_store); meta.onItem(SECRET, cb_meta); }`.
    let (f_open_cb, b_ocb) = add_fn(&mut m, "cb_open_store", FunctionKind::Arrow, 2);
    let p_store = m.functions[f_open_cb.index()].params[3];
    let p_meta = m.functions[f_open_cb.index()].params[4];
    let (_, v_sec_ocb) = push(
        &mut m,
        b_ocb,
        Op::TryGetGlobal {
            name: s_secret,
            default: None,
        },
        true,
    );
    let (_, fn_store_on) = push(
        &mut m,
        b_ocb,
        Op::LoadProp {
            object: p_store,
            name: s_on_item,
        },
        true,
    );
    let (_, v_scb) = push(
        &mut m,
        b_ocb,
        Op::DefineFunc {
            body: f_store_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push(
        &mut m,
        b_ocb,
        Op::Call {
            callee: fn_store_on,
            this: Some(p_store),
            args: vec![v_sec_ocb, v_scb],
            kind: CallKind::Dynamic,
        },
        false,
    );
    let (_, fn_meta_on) = push(
        &mut m,
        b_ocb,
        Op::LoadProp {
            object: p_meta,
            name: s_on_item,
        },
        true,
    );
    let (_, v_mcb) = push(
        &mut m,
        b_ocb,
        Op::DefineFunc {
            body: f_meta_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let _ = push(
        &mut m,
        b_ocb,
        Op::Call {
            callee: fn_meta_on,
            this: Some(p_meta),
            args: vec![v_sec_ocb, v_mcb],
            kind: CallKind::Dynamic,
        },
        false,
    );
    let _ = push(&mut m, b_ocb, Op::Return { value: None }, false);

    // `func_main_0`: exercises `this.context.bus.pipeWith(...)` and `openStore(...)`.
    let (f_main, b_main) = add_fn(&mut m, "func_main_0", FunctionKind::Function, 0);
    let this_main = m.functions[f_main.index()].params[2];
    let (_, v_sec) = push(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_secret,
            default: None,
        },
        true,
    );
    let (_, v_clean) = push(&mut m, b_main, Op::LoadConst(c_clean), true);
    let (_, v_ctx) = push(
        &mut m,
        b_main,
        Op::LoadProp {
            object: this_main,
            name: s_context,
        },
        true,
    );
    let (_, v_bus) = push(
        &mut m,
        b_main,
        Op::LoadProp {
            object: v_ctx,
            name: s_bus,
        },
        true,
    );
    let (_, fn_pipe) = push(
        &mut m,
        b_main,
        Op::LoadProp {
            object: v_bus,
            name: s_pipe_with,
        },
        true,
    );
    let (_, v_pid_cb) = push(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_pipe_id,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 1,
        },
        true,
    );
    let (_, v_piped_tainted) = push(
        &mut m,
        b_main,
        Op::Call {
            callee: fn_pipe,
            this: Some(v_bus),
            args: vec![v_sec, v_pid_cb],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (_, v_piped_clean) = push(
        &mut m,
        b_main,
        Op::Call {
            callee: fn_pipe,
            this: Some(v_bus),
            args: vec![v_clean, v_pid_cb],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (_, v_sink_main) = push(
        &mut m,
        b_main,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );
    let (pipe_hit_iid, _) = push(
        &mut m,
        b_main,
        Op::Call {
            callee: v_sink_main,
            this: None,
            args: vec![v_piped_tainted],
            kind: CallKind::Direct,
        },
        false,
    );
    let (pipe_clean_iid, _) = push(
        &mut m,
        b_main,
        Op::Call {
            callee: v_sink_main,
            this: None,
            args: vec![v_piped_clean],
            kind: CallKind::Direct,
        },
        false,
    );

    let (_, fn_open_store) = push(
        &mut m,
        b_main,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_ocb) = push(
        &mut m,
        b_main,
        Op::DefineFunc {
            body: f_open_cb,
            env: EnvBase::Current,
            captures: Vec::new(),
            length: 2,
        },
        true,
    );
    let _ = push(
        &mut m,
        b_main,
        Op::Call {
            callee: fn_open_store,
            this: None,
            args: vec![v_ocb],
            kind: CallKind::Dynamic,
        },
        false,
    );
    let _ = push(&mut m, b_main, Op::Return { value: None }, false);

    let cfg = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "SECRET".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        platform_model: Some(composite),
        ..TaintConfig::default()
    };
    assert!(cfg.extra_summaries.is_empty());

    let rep = run_taint(&m, &cfg);
    assert!(
        rep.hits.iter().any(|h| h.call == pipe_hit_iid),
        "bus.pipeWith(SECRET, cb) gap return must reach sink: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == pipe_clean_iid),
        "bus.pipeWith(clean, cb) must stay clean: {:?}",
        rep.hits
    );
    assert!(
        rep.hits.iter().any(|h| h.call == store_hit_iid),
        "store.onItem(SECRET, cb) on formal 0 must reach sink: {:?}",
        rep.hits
    );
    assert!(
        !rep.hits.iter().any(|h| h.call == meta_clean_iid),
        "meta.onItem(SECRET, cb) on formal 1 must stay clean when payload formal is overridden to 0: {:?}",
        rep.hits
    );
    assert_eq!(rep.gap_sites_resolved, 3);
    assert_eq!(rep.summary_hits.get("@alpha.EventBus.pipeWith"), Some(&2));
    assert_eq!(rep.summary_hits.get("@beta.openStore"), Some(&1));
    assert_eq!(rep.summary_hits.get("@beta.Store.onItem"), Some(&1));
}

#[test]
fn builtin_summaries_false_keeps_platform_and_three_tier_precedence_in_driver() {
    use erek_ir::module::FuncRole;

    #[derive(Debug)]
    struct DriverTierPlatform {
        sdk_pipe: Summary,
        sdk_sanitize: Summary,
        raw_two_only_second: Summary,
    }

    impl DriverTierPlatform {
        fn build() -> Self {
            Self {
                sdk_pipe: Summary::new("sdk-pipe")
                    .flow(Endpoint::Param(0), Endpoint::Return)
                    .exclusive(),
                sdk_sanitize: Summary::new("sdk-sanitize").exclusive(),
                // Core JS builtin `String.raw` (variadic `None`) taints return from ANY param (`AnyParamFrom(0)`).
                // Platform overrides exact-arity 2 to propagate ONLY `Param(1) -> Return`!
                raw_two_only_second: Summary::new("platform-raw-2-param1-only")
                    .flow(Endpoint::Param(1), Endpoint::Return)
                    .exclusive(),
            }
        }
    }

    impl AnalysisPlatform for DriverTierPlatform {}

    // Relies on default `has_any_framework_summary() == true`!
    impl TaintPlatformModel for DriverTierPlatform {
        fn lookup_framework_summary(&self, name: &str, argc: usize) -> Option<&Summary> {
            match (name, argc) {
                ("@ext.codec.pipe", 1) => Some(&self.sdk_pipe),
                ("@ext.codec.sanitize", 1) => Some(&self.sdk_sanitize),
                ("String.raw", 2) => Some(&self.raw_two_only_second),
                _ => None,
            }
        }
    }

    let mut m = Module::new();
    let d_rec = m.sym.intern("Ldriver_tiers;");
    let mut cls = ClassData::new(d_rec, d_rec);
    cls.role = ClassRole::ModuleRecord;
    let cid = ClassId::new(0);
    m.classes.push(cls);

    let s_req = m.sym.intern("@ext.codec");
    let s_pipe = m.sym.intern("pipe");
    let s_sanitize = m.sym.intern("sanitize");
    m.add_module_record(ModuleRecord {
        name: d_rec,
        owner_class: Some(cid),
        entry_func: None,
        kind: ModuleRecordKind::Esm(EsModule {
            module_requests: vec![ModuleRequest {
                specifier: s_req,
                lazy: false,
            }],
            imports: vec![
                ImportDecl::Regular {
                    module_request: s_req,
                    import_name: s_pipe,
                    local_name: s_pipe,
                },
                ImportDecl::Regular {
                    module_request: s_req,
                    import_name: s_sanitize,
                    local_name: s_sanitize,
                },
            ],
            exports: Vec::new(),
        }),
    });

    let fname = m.sym.intern("func_main_0");
    let fid = FuncId::new(0);
    let mut fd = FunctionData::new(cid, fname, FunctionKind::Function);
    fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
    fd.role = FuncRole::ModuleInit;
    m.module_records[0].entry_func = Some(fid);
    let bid = BlockId::new(0);
    m.blocks.push(Block::default());
    fd.blocks.push(bid);
    for i in 0..3 {
        let pv = ValueId::new(m.values.len() as u32);
        m.values.push(Value {
            def: ValueDef::Param(i),
            ty: Ty::Any,
        });
        fd.params.push(pv);
    }
    m.functions.push(fd);
    m.classes[0].methods.push(fid);

    let push = |m: &mut Module, op: Op, has_res: bool| -> (InstId, ValueId) {
        let iid = InstId::new(m.insts.len() as u32);
        let rv = has_res.then(|| {
            let v = ValueId::new(m.values.len() as u32);
            m.values.push(Value {
                def: ValueDef::Inst(iid),
                ty: Ty::Any,
            });
            v
        });
        m.insts.push(Inst {
            op,
            result: rv,
            block: bid,
            loc: None,
        });
        m.blocks[0].insts.push(iid);
        (iid, rv.unwrap_or(ValueId::new(0)))
    };

    let s_secret = m.sym.intern("SECRET");
    let s_sink = m.sym.intern("sink");
    let s_isnan = m.sym.intern("isNaN");
    let s_string = m.sym.intern("String");
    let s_raw = m.sym.intern("raw");
    let s_lit = m.sym.intern("ok");
    let c_lit = m.consts.push(Const::String(s_lit));

    let (_, v_sec) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_secret,
            default: None,
        },
        true,
    );
    let (_, v_clean) = push(&mut m, Op::LoadConst(c_lit), true);
    let (_, v_sink) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_sink,
            default: None,
        },
        true,
    );

    // 1. `@ext.codec.pipe` called FIRST at wrong arity 2 (miss), THEN at valid arity 1!
    let (_, fn_pipe) = push(
        &mut m,
        Op::LoadModuleVar {
            index: 0,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let _ = push(
        &mut m,
        Op::Call {
            callee: fn_pipe,
            this: None,
            args: vec![v_clean, v_clean],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (_, v_piped) = push(
        &mut m,
        Op::Call {
            callee: fn_pipe,
            this: None,
            args: vec![v_sec],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (pipe_sink_iid, _) = push(
        &mut m,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_piped],
            kind: CallKind::Direct,
        },
        false,
    );

    // 2. `@ext.codec.sanitize(SECRET)` (exclusive no-flow platform summary).
    let (_, fn_san) = push(
        &mut m,
        Op::LoadModuleVar {
            index: 1,
            kind: ModuleVarKind::External,
        },
        true,
    );
    let (_, v_san) = push(
        &mut m,
        Op::Call {
            callee: fn_san,
            this: None,
            args: vec![v_sec],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (san_sink_iid, _) = push(
        &mut m,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_san],
            kind: CallKind::Direct,
        },
        false,
    );

    // 3. Core JS builtin `isNaN(SECRET)`: clean when `builtin_summaries: true`, tainted via
    //    `native_identity` when `builtin_summaries: false`!
    let (_, fn_isnan) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_isnan,
            default: None,
        },
        true,
    );
    let (_, v_isnan_res) = push(
        &mut m,
        Op::Call {
            callee: fn_isnan,
            this: None,
            args: vec![v_sec],
            kind: CallKind::Direct,
        },
        true,
    );
    let (isnan_sink_iid, _) = push(
        &mut m,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_isnan_res],
            kind: CallKind::Direct,
        },
        false,
    );

    // 4. `String.raw(SECRET, "ok")`: core JS builtin variadic taints from param 0,
    //    platform exact-arity 2 overrides to param 1 ONLY (so result stays clean unless
    //    user `extra_summaries` overrides `String.raw` to taint from param 0 again!).
    let (_, v_str_ns) = push(
        &mut m,
        Op::TryGetGlobal {
            name: s_string,
            default: None,
        },
        true,
    );
    let (_, fn_raw) = push(
        &mut m,
        Op::LoadProp {
            object: v_str_ns,
            name: s_raw,
        },
        true,
    );
    let (_, v_raw_res) = push(
        &mut m,
        Op::Call {
            callee: fn_raw,
            this: Some(v_str_ns),
            args: vec![v_sec, v_clean],
            kind: CallKind::Dynamic,
        },
        true,
    );
    let (raw_sink_iid, _) = push(
        &mut m,
        Op::Call {
            callee: v_sink,
            this: None,
            args: vec![v_raw_res],
            kind: CallKind::Direct,
        },
        false,
    );
    let _ = push(&mut m, Op::Return { value: None }, false);

    let model: Arc<dyn TaintPlatformModel> = Arc::new(DriverTierPlatform::build());

    // Run A: `builtin_summaries: false` + `platform_model: Some(...)`
    // - Platform summaries (`@ext.codec.pipe`, `@ext.codec.sanitize`, `String.raw` arity 2) ARE active!
    // - Core JS builtin `isNaN` is NOT active (`native_identity` taints `v_isnan_res`)!
    let cfg_no_builtins = TaintConfig {
        sources: vec![SourceSpec::GlobalLoad {
            name: "SECRET".to_owned(),
        }],
        sinks: vec![SinkSpec::Call {
            name: "sink".to_owned(),
        }],
        builtin_summaries: false,
        native_identity: true,
        platform_model: Some(Arc::clone(&model)),
        ..TaintConfig::default()
    };
    let rep_no_builtins = run_taint(&m, &cfg_no_builtins);
    assert!(
        rep_no_builtins.hits.iter().any(|h| h.call == pipe_sink_iid),
        "platform lookup_framework_summary(@ext.codec.pipe, 1) must apply with builtin_summaries=false even after arity-2 miss"
    );
    assert!(
        !rep_no_builtins.hits.iter().any(|h| h.call == san_sink_iid),
        "platform exclusive sanitizer summary must apply with builtin_summaries=false"
    );
    assert!(
        rep_no_builtins
            .hits
            .iter()
            .any(|h| h.call == isnan_sink_iid),
        "core JS builtin `isNaN` must be disabled when builtin_summaries=false"
    );
    assert!(!rep_no_builtins.summary_hits.contains_key("isNaN"));
    assert_eq!(
        rep_no_builtins.summary_hits.get("@ext.codec.pipe"),
        Some(&1)
    );
    assert_eq!(
        rep_no_builtins.summary_hits.get("@ext.codec.sanitize"),
        Some(&1)
    );

    // Run B: `builtin_summaries: true` + `platform_model: Some(...)` (no user override)
    // - Core JS `isNaN` is active (clean);
    // - Platform `String.raw` arity-2 beats core JS variadic `String.raw` (clean because param 1 is clean)!
    let cfg_with_builtins = TaintConfig {
        builtin_summaries: true,
        ..cfg_no_builtins.clone()
    };
    let rep_with_builtins = run_taint(&m, &cfg_with_builtins);
    assert!(
        !rep_with_builtins
            .hits
            .iter()
            .any(|h| h.call == isnan_sink_iid),
        "core JS builtin `isNaN` must suppress taint when builtin_summaries=true"
    );
    assert!(
        !rep_with_builtins
            .hits
            .iter()
            .any(|h| h.call == raw_sink_iid),
        "platform exact-arity `String.raw` must beat core JS variadic `String.raw`"
    );

    // Run C: User `extra_summaries` overrides platform `String.raw` arity-2 (`Param(0) -> Return`)!
    let cfg_user_override = TaintConfig {
        extra_summaries: vec![crate::summary::SummaryRule::exact(
            "String.raw",
            2,
            Summary::new("user-raw-param0")
                .flow(Endpoint::Param(0), Endpoint::Return)
                .exclusive(),
        )],
        ..cfg_with_builtins
    };
    let rep_user_override = run_taint(&m, &cfg_user_override);
    assert!(
        rep_user_override
            .hits
            .iter()
            .any(|h| h.call == raw_sink_iid),
        "user extra_summaries must beat platform lookup_framework_summary"
    );
}

#[test]
fn composite_platform_try_link_bridge_modules_preserves_origins_and_honors_cancel() {
    use std::ops::Range;
    use std::sync::atomic::AtomicUsize;

    use erek_analysis::bridge::{
        BridgeClassOrigin, BridgeFuncOrigin, BridgeInstOrigin, BridgeModuleExport,
        BridgeModuleImportSite, BridgeSide, BridgeSurface,
    };
    use erek_analysis::module_link::ModuleLinkTable;
    use erek_analysis::{CancelToken, ExecutionError};

    use super::CompositePlatform;

    #[derive(Debug)]
    struct OriginBridgeModel {
        append_prep_synth: bool,
        export_mod: Option<&'static str>,
        import_mod: Option<&'static str>,
    }

    impl AnalysisPlatform for OriginBridgeModel {
        fn needs_prepare_module(&self, _module: &Module) -> bool {
            self.append_prep_synth
        }

        fn prepare_module(&self, module: &mut Module) {
            if !self.append_prep_synth {
                return;
            }
            let d = module.sym.intern("L__prep_synth__;");
            let mut cls = ClassData::new(d, d);
            cls.role = ClassRole::Normal;
            let cid = ClassId::new(module.classes.len() as u32);
            module.classes.push(cls);

            let fname = module.sym.intern("__prep_synth_fn__");
            let fid = FuncId::new(module.functions.len() as u32);
            let mut fd = FunctionData::new(cid, fname, FunctionKind::Function);
            fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
            let bid = BlockId::new(module.blocks.len() as u32);
            module.blocks.push(Block::default());
            fd.blocks.push(bid);
            module.functions.push(fd);
            module.classes[cid.index()].methods.push(fid);

            let iid = InstId::new(module.insts.len() as u32);
            module.insts.push(Inst {
                op: Op::Return { value: None },
                result: None,
                block: bid,
                loc: None,
            });
            module.blocks[bid.index()].insts.push(iid);
        }

        fn extract_bridge_surface_in_range(
            &self,
            module: &Module,
            _links: &ModuleLinkTable,
            func_range: Range<usize>,
        ) -> BridgeSurface {
            let mut surf = BridgeSurface::default();
            if let Some(exp_name) = self.export_mod {
                for fi in func_range.clone() {
                    let fid = FuncId::new(fi as u32);
                    if module.func(fid).and_then(|fd| module.sym.resolve(fd.name))
                        == Some("hostExportFn")
                    {
                        let mut methods = BTreeMap::new();
                        methods.insert("ping".to_owned(), vec![fid]);
                        surf.module_exports.push(BridgeModuleExport {
                            class_name: format!("{exp_name}Impl"),
                            registered_names: vec![exp_name.to_owned()],
                            ctor: None,
                            methods,
                            host_context: None,
                        });
                    }
                }
            }
            if let Some(imp_name) = self.import_mod {
                for fi in func_range {
                    let fid = FuncId::new(fi as u32);
                    let Some(fd) = module.func(fid) else {
                        continue;
                    };
                    for &b in &fd.blocks {
                        let Some(bb) = module.block(b) else { continue };
                        for &iid in &bb.insts {
                            if matches!(
                                module.inst(iid).map(|i| &i.op),
                                Some(Op::TryGetGlobal { .. })
                            ) && module.inst(iid).and_then(|i| i.result).is_some()
                            {
                                surf.module_imports.push(BridgeModuleImportSite {
                                    func: fid,
                                    block: b,
                                    inst: iid,
                                    module_name: imp_name.to_owned(),
                                });
                            }
                        }
                    }
                }
            }
            surf
        }
    }

    impl TaintPlatformModel for OriginBridgeModel {}

    let make_host_mod = || {
        let mut hm = Module::new();
        let d = hm.sym.intern("Lhost;");
        let mut c = ClassData::new(d, d);
        c.role = ClassRole::Normal;
        hm.classes.push(c);
        let s_fn = hm.sym.intern("hostExportFn");
        let mut fd = FunctionData::new(ClassId::new(0), s_fn, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        let b = BlockId::new(0);
        hm.blocks.push(Block::default());
        fd.blocks.push(b);
        hm.functions.push(fd);
        hm.classes[0].methods.push(FuncId::new(0));
        let iid = InstId::new(0);
        hm.insts.push(Inst {
            op: Op::Return { value: None },
            result: None,
            block: b,
            loc: None,
        });
        hm.blocks[0].insts.push(iid);
        hm
    };
    let make_guest_mod = || {
        let mut gm = Module::new();
        let d = gm.sym.intern("Lguest;");
        let mut c = ClassData::new(d, d);
        c.role = ClassRole::Normal;
        gm.classes.push(c);
        let s_fn = gm.sym.intern("guestEntry");
        let s_imp = gm.sym.intern("rawBridgeImport");
        let mut fd = FunctionData::new(ClassId::new(0), s_fn, FunctionKind::Function);
        fd.modifiers = Modifiers::PUBLIC.union(Modifiers::STATIC);
        let b = BlockId::new(0);
        gm.blocks.push(Block::default());
        fd.blocks.push(b);
        gm.functions.push(fd);
        gm.classes[0].methods.push(FuncId::new(0));
        let iid0 = InstId::new(0);
        let v0 = ValueId::new(0);
        gm.values.push(Value {
            def: ValueDef::Inst(iid0),
            ty: Ty::Any,
        });
        gm.insts.push(Inst {
            op: Op::TryGetGlobal {
                name: s_imp,
                default: None,
            },
            result: Some(v0),
            block: b,
            loc: None,
        });
        let iid1 = InstId::new(1);
        gm.insts.push(Inst {
            op: Op::Return { value: Some(v0) },
            result: None,
            block: b,
            loc: None,
        });
        gm.blocks[0].insts.extend([iid0, iid1]);
        gm
    };

    // 1. Empty `[]` CompositePlatform still populates exact `origins` and `inputs`.
    let empty_comp = CompositePlatform::new(Vec::new());
    let empty_linked = empty_comp
        .try_link_bridge_modules(
            [("host_a", make_host_mod())],
            [("guest_a", make_guest_mod())],
            None,
        )
        .expect("empty composite try_link_bridge_modules");
    assert_eq!(empty_linked.inputs.len(), 2);
    assert_eq!(empty_linked.report.host_module_count, 1);
    assert_eq!(empty_linked.report.guest_module_count, 1);
    assert_eq!(
        empty_linked.resolve_class_origin(
            empty_linked
                .merged_class_id(BridgeSide::Host, 0, ClassId::new(0))
                .expect("host class")
        ),
        BridgeClassOrigin::Input {
            side: BridgeSide::Host,
            side_index: 0,
            class_id: ClassId::new(0),
        }
    );
    assert_eq!(
        empty_linked.resolve_func_origin(
            empty_linked
                .merged_func_id(BridgeSide::Guest, 0, FuncId::new(0))
                .expect("guest func")
        ),
        BridgeFuncOrigin::Input {
            side: BridgeSide::Guest,
            side_index: 0,
            func_id: FuncId::new(0),
        }
    );
    assert_eq!(
        empty_linked.resolve_inst_origin(
            empty_linked
                .merged_inst_id(BridgeSide::Guest, 0, InstId::new(1))
                .expect("guest inst 1")
        ),
        BridgeInstOrigin::Input {
            side: BridgeSide::Guest,
            side_index: 0,
            inst_id: InstId::new(1),
        }
    );

    // 2. Single-child `[only]` and multi-child `[host, guest]` preserve Input,
    //    PreparedSynthetic, and BridgeSynthetic origins end-to-end.
    let solo_comp = CompositePlatform::new(vec![Arc::new(OriginBridgeModel {
        append_prep_synth: false,
        export_mod: Some("BridgePay"),
        import_mod: Some("BridgePay"),
    })]);
    let solo_linked = solo_comp
        .try_link_bridge_modules(
            [("host", make_host_mod())],
            [("guest", make_guest_mod())],
            None,
        )
        .expect("solo composite try_link_bridge_modules");
    assert_eq!(solo_linked.report.linked_bridge_modules, vec!["BridgePay"]);
    assert_eq!(
        solo_linked.resolve_func_origin(
            solo_linked
                .merged_func_id(BridgeSide::Host, 0, FuncId::new(0))
                .expect("solo host func")
        ),
        BridgeFuncOrigin::Input {
            side: BridgeSide::Host,
            side_index: 0,
            func_id: FuncId::new(0),
        }
    );

    let pair_comp = CompositePlatform::new(vec![
        Arc::new(OriginBridgeModel {
            append_prep_synth: true,
            export_mod: Some("BridgePay"),
            import_mod: None,
        }),
        Arc::new(OriginBridgeModel {
            append_prep_synth: false,
            export_mod: None,
            import_mod: Some("BridgePay"),
        }),
    ]);
    let linked = pair_comp
        .try_link_bridge_modules(
            [("host", make_host_mod())],
            [("guest", make_guest_mod())],
            None,
        )
        .expect("pair composite try_link_bridge_modules");
    assert_eq!(linked.report.linked_bridge_modules, vec!["BridgePay"]);
    assert_eq!(linked.report.rewritten_import_sites, 1);

    let host_cid = linked
        .merged_class_id(BridgeSide::Host, 0, ClassId::new(0))
        .expect("merged host class");
    let host_fid = linked
        .merged_func_id(BridgeSide::Host, 0, FuncId::new(0))
        .expect("merged host func");
    let host_iid = linked
        .merged_inst_id(BridgeSide::Host, 0, InstId::new(0))
        .expect("merged host inst");
    assert_eq!(
        linked.resolve_class_origin(host_cid),
        BridgeClassOrigin::Input {
            side: BridgeSide::Host,
            side_index: 0,
            class_id: ClassId::new(0),
        }
    );
    assert_eq!(
        linked.resolve_func_origin(host_fid),
        BridgeFuncOrigin::Input {
            side: BridgeSide::Host,
            side_index: 0,
            func_id: FuncId::new(0),
        }
    );
    assert_eq!(
        linked.resolve_inst_origin(host_iid),
        BridgeInstOrigin::Input {
            side: BridgeSide::Host,
            side_index: 0,
            inst_id: InstId::new(0),
        }
    );

    let prep_cid = linked
        .origins
        .merged_class_id(0, ClassId::new(1))
        .expect("host prepared synthetic class");
    let prep_fid = linked
        .origins
        .merged_func_id(0, FuncId::new(1))
        .expect("host prepared synthetic func");
    let prep_iid = linked
        .origins
        .merged_inst_id(0, InstId::new(1))
        .expect("host prepared synthetic inst");
    assert_eq!(
        linked.resolve_class_origin(prep_cid),
        BridgeClassOrigin::PreparedSynthetic {
            side: BridgeSide::Host,
            side_index: 0,
        }
    );
    assert_eq!(
        linked.resolve_func_origin(prep_fid),
        BridgeFuncOrigin::PreparedSynthetic {
            side: BridgeSide::Host,
            side_index: 0,
        }
    );
    assert_eq!(
        linked.resolve_inst_origin(prep_iid),
        BridgeInstOrigin::PreparedSynthetic {
            side: BridgeSide::Host,
            side_index: 0,
        }
    );

    let guest_cid = linked
        .merged_class_id(BridgeSide::Guest, 0, ClassId::new(0))
        .expect("merged guest class");
    let guest_fid = linked
        .merged_func_id(BridgeSide::Guest, 0, FuncId::new(0))
        .expect("merged guest func");
    let guest_imp_iid = linked
        .merged_inst_id(BridgeSide::Guest, 0, InstId::new(0))
        .expect("merged guest rewritten import inst");
    assert_eq!(
        linked.resolve_class_origin(guest_cid),
        BridgeClassOrigin::Input {
            side: BridgeSide::Guest,
            side_index: 0,
            class_id: ClassId::new(0),
        }
    );
    assert_eq!(
        linked.resolve_func_origin(guest_fid),
        BridgeFuncOrigin::Input {
            side: BridgeSide::Guest,
            side_index: 0,
            func_id: FuncId::new(0),
        }
    );
    assert_eq!(
        linked.resolve_inst_origin(guest_imp_iid),
        BridgeInstOrigin::Input {
            side: BridgeSide::Guest,
            side_index: 0,
            inst_id: InstId::new(0),
        }
    );

    let synth_init_fid = linked
        .report
        .synthesized_init_func
        .expect("synthesized __erek_bridge_init__");
    let synth_init_fd = linked.module.func(synth_init_fid).expect("synth init data");
    let synth_init_iid = linked.module.blocks[synth_init_fd.blocks[0].index()].insts[0];
    assert_eq!(
        linked.resolve_class_origin(synth_init_fd.class_id),
        BridgeClassOrigin::BridgeSynthetic
    );
    assert_eq!(
        linked.resolve_func_origin(synth_init_fid),
        BridgeFuncOrigin::BridgeSynthetic
    );
    assert_eq!(
        linked.resolve_inst_origin(synth_init_iid),
        BridgeInstOrigin::BridgeSynthetic
    );

    // 3. Cooperative `CancelToken` cancellation (pre-cancelled and mid-stream).
    let pre_cancelled = CancelToken::new();
    pre_cancelled.cancel();
    let pulled = AtomicUsize::new(0);
    let pre_res = pair_comp.try_link_bridge_modules(
        std::iter::from_fn(|| {
            pulled.fetch_add(1, Ordering::SeqCst);
            Some(("host", make_host_mod()))
        }),
        std::iter::empty::<(&str, Module)>(),
        Some(&pre_cancelled),
    );
    assert!(matches!(pre_res, Err(ExecutionError::Cancelled)));
    assert_eq!(pulled.load(Ordering::SeqCst), 0);

    let mid_cancel = CancelToken::new();
    let guest_pulled = AtomicUsize::new(0);
    let mid_res = pair_comp.try_link_bridge_modules(
        std::iter::once_with(|| {
            mid_cancel.cancel();
            ("host", make_host_mod())
        }),
        std::iter::from_fn(|| {
            guest_pulled.fetch_add(1, Ordering::SeqCst);
            Some(("guest", make_guest_mod()))
        }),
        Some(&mid_cancel),
    );
    assert!(matches!(mid_res, Err(ExecutionError::Cancelled)));
    assert_eq!(guest_pulled.load(Ordering::SeqCst), 0);
}
