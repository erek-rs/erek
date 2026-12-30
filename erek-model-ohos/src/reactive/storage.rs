//! `AppStorage` (`DOMAIN_0`) / `LocalStorage` (`DOMAIN_1`) API call, wrapper
//! factory, dynamic candidate handle, and channel writer-function classification.

use std::collections::{BTreeMap, HashMap, HashSet};

use erek_analysis::callgraph::reactive::{
    CandChannelHandleCall, CandChannelOp, ChannelApiCall, ReactiveWrapperKind, WrapperCallSite,
    WrapperMethodSite,
};
use erek_analysis::dataflow::const_strings::ConstStringAnalysis;
use erek_analysis::dataflow::is_definitely_pure_primitive_val;
use erek_ir::{CallKind, FuncId, InstId, Modifiers, Module, Op, Sym, ValueDef, ValueId};

use crate::ohmurl::OhmUrl;

use super::sdk::{
    IndexedSdkAndStorage, SdkStorageCtx, init_and_index_sdk_super, is_local_storage_method_name,
    record_writer,
};
use super::storage_handles::{propagate_storage_handles, resolve_storage_global_with_carriers};
use super::view_methods::ViewFamilyMemberIndex;

fn is_arkui_storage_sdk_origin(stripped: &str) -> bool {
    stripped.starts_with("arkui/")
        || stripped.starts_with("arkui.")
        || stripped.starts_with("@ohos/")
        || stripped.starts_with("@ohos.")
        || stripped.starts_with("@ohos:")
        || stripped.starts_with("ohos/")
        || stripped.starts_with("@kit/")
        || stripped.starts_with("@kit.")
        || stripped.starts_with("@kit:")
        || stripped.starts_with("@arkoala/")
}

fn static_storage_class_leaf(raw: &str) -> &str {
    let stripped = OhmUrl::strip_descriptor(raw);
    let peeled = OhmUrl::peel_ohmurl_path(stripped);
    let leaf = peeled.rsplit(['/', '.', '$']).next().unwrap_or(peeled);
    leaf.split('<').next().unwrap_or(leaf)
}

/// Recognize static-dialect (`Op::CallStatic` / `Op::CallVirt`) invocations on
/// `AppStorage` / `InteropAppStorage` / `InteropStorageBase`, returning
/// `(method_name, explicit_args_after_this)`.
pub(crate) fn classify_static_app_storage_call<'m, 'a>(
    module: &'m Module,
    op: &'a Op,
) -> Option<(&'m str, &'a [ValueId])> {
    let (callee, explicit_args) = match op {
        Op::CallVirt { callee, args, .. } => (*callee, args.as_ref()),
        Op::CallStatic { callee, args } => {
            let non_static = module
                .func(*callee)
                .is_some_and(|fd| !fd.modifiers.contains(Modifiers::STATIC));
            if non_static {
                (*callee, args.get(1..).unwrap_or(&[]))
            } else {
                (*callee, args.as_ref())
            }
        }
        _ => return None,
    };
    let fd = module.func(callee)?;
    let raw_mname = module.sym.resolve(fd.name)?;
    let mname = raw_mname.rsplit(['#', '.']).next().unwrap_or(raw_mname);
    let cls = module.class(fd.class_id)?;
    let desc = module.sym.resolve(cls.descriptor).unwrap_or("");
    let cname = module.sym.resolve(cls.name).unwrap_or("");
    let is_app_storage_cls = matches!(
        static_storage_class_leaf(desc),
        "AppStorage" | "InteropAppStorage" | "InteropStorageBase"
    ) || matches!(
        static_storage_class_leaf(cname),
        "AppStorage" | "InteropAppStorage" | "InteropStorageBase"
    );
    if !is_app_storage_cls {
        return None;
    }
    let stripped_desc = OhmUrl::strip_descriptor(desc);
    if !cls.is_external() && !fd.is_bodyless() && !is_arkui_storage_sdk_origin(stripped_desc) {
        return None;
    }
    Some((mname, explicit_args))
}

pub(super) fn index_sdk_super_and_storage(
    ctx: SdkStorageCtx<'_>,
    sdk_lifecycle_class_sites: HashSet<InstId>,
    wrapper_calls: &mut BTreeMap<InstId, WrapperCallSite>,
    wrapper_method_calls: &mut BTreeMap<InstId, WrapperMethodSite>,
) -> IndexedSdkAndStorage {
    let mut sup = init_and_index_sdk_super(&ctx, sdk_lifecycle_class_sites);
    let handles = propagate_storage_handles(&ctx, &mut sup);
    classify_storage_calls(
        &ctx,
        &mut sup.out,
        sup.app_storage_explicitly_shadowed,
        sup.local_storage_explicitly_shadowed,
        handles.app_storage_shadowed,
        handles.local_storage_shadowed,
        &handles.confirmed_ls_vals,
        &handles.view_this_vals,
        &handles.family_idx,
        wrapper_calls,
        wrapper_method_calls,
    );
    sup.out
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal storage classification step over propagated handle state"
)]
fn classify_storage_calls(
    ctx: &SdkStorageCtx<'_>,
    out: &mut IndexedSdkAndStorage,
    app_storage_explicitly_shadowed: bool,
    local_storage_explicitly_shadowed: bool,
    app_storage_shadowed: bool,
    local_storage_shadowed: bool,
    confirmed_ls_vals: &HashSet<ValueId>,
    view_this_vals: &HashMap<ValueId, Vec<InstId>>,
    family_idx: &ViewFamilyMemberIndex,
    wrapper_calls: &mut BTreeMap<InstId, WrapperCallSite>,
    wrapper_method_calls: &mut BTreeMap<InstId, WrapperMethodSite>,
) {
    let peeled = ctx.peeled;
    let module = ctx.module;
    let links = ctx.links;
    let lex_env = ctx.lex_env;
    let class_super_site = ctx.class_super_site;
    let accessor_lookup = ctx.accessor_lookup;
    let observed_decorator_calls = ctx.observed_decorator_calls;
    let resolve_storage_global = |in_func: FuncId, v: ValueId| -> Option<&'static str> {
        resolve_storage_global_with_carriers(
            ctx,
            app_storage_explicitly_shadowed,
            local_storage_explicitly_shadowed,
            in_func,
            v,
        )
    };
    // 6. Classify `AppStorage.<m>(...)`, confirmed `LocalStorage.<m>(...)`,
    //    `ViewPU` `this.createStorage*` / `this.createLocalStorage*`, and dynamic
    //    `LocalStorage` candidate calls.
    let const_analysis = ConstStringAnalysis::build_with_lex_env(
        module,
        links,
        lex_env,
        class_super_site,
        accessor_lookup,
        observed_decorator_calls,
    );
    let app_dom = ctx.channels.app_storage;
    let ls_dom = ctx.channels.local_storage;
    let resolve_storage_key =
        |k: ValueId| -> Option<Sym> { const_analysis.const_string_sym(module, peeled.mov(k)) };
    let has_any_local_storage_source = !out.view_local_storage_loads.is_empty()
        || out.storage_api_calls.values().any(|sac| {
            matches!(
                sac,
                ChannelApiCall::NewHandle { domain, .. }
                    | ChannelApiCall::SharedHandle { domain }
                    if *domain == ls_dom
            )
        });

    let mut storage_wrapper_calls: BTreeMap<InstId, WrapperCallSite> = BTreeMap::new();

    for (fi, fd) in module.functions.iter().enumerate() {
        if fd.blocks.is_empty() {
            continue;
        }
        let fid = FuncId::new(fi as u32);
        for &b in &fd.blocks {
            let Some(bb) = module.block(b) else { continue };
            for &iid in &bb.insts {
                if out.storage_api_calls.contains_key(&iid) {
                    continue;
                }
                let Some(inst) = module.inst(iid) else {
                    continue;
                };
                if !app_storage_shadowed
                    && let Some((mname, s_args)) =
                        classify_static_app_storage_call(module, &inst.op)
                {
                    match mname {
                        "setOrCreate" | "SetOrCreate" | "set" | "Set" if s_args.len() >= 2 => {
                            let key = resolve_storage_key(s_args[0]);
                            if !is_definitely_pure_primitive_val(module, peeled.mov(s_args[1])) {
                                record_writer(out, app_dom, fid, key);
                            }
                            out.storage_api_calls.insert(
                                iid,
                                ChannelApiCall::Write {
                                    domain: app_dom,
                                    key,
                                    value: s_args[1],
                                },
                            );
                        }
                        "get" | "Get" if !s_args.is_empty() => {
                            let key = resolve_storage_key(s_args[0]);
                            out.storage_api_calls.insert(
                                iid,
                                ChannelApiCall::Read {
                                    domain: app_dom,
                                    key,
                                },
                            );
                        }
                        "prop" | "Prop" if !s_args.is_empty() => {
                            let key = resolve_storage_key(s_args[0]);
                            storage_wrapper_calls.insert(
                                iid,
                                WrapperCallSite {
                                    func: fid,
                                    kind: ReactiveWrapperKind::ChannelBacked,
                                    init_arg: None,
                                    channel_domain: Some(app_dom),
                                    channel_key_val: Some(s_args[0]),
                                    channel_key: key,
                                    channel_two_way: false,
                                },
                            );
                        }
                        "link" | "Link" | "ref" | "Ref" if !s_args.is_empty() => {
                            let key = resolve_storage_key(s_args[0]);
                            record_writer(out, app_dom, fid, key);
                            storage_wrapper_calls.insert(
                                iid,
                                WrapperCallSite {
                                    func: fid,
                                    kind: ReactiveWrapperKind::ChannelBacked,
                                    init_arg: None,
                                    channel_domain: Some(app_dom),
                                    channel_key_val: Some(s_args[0]),
                                    channel_key: key,
                                    channel_two_way: true,
                                },
                            );
                        }
                        "setAndProp" | "SetAndProp" if s_args.len() >= 2 => {
                            let key = resolve_storage_key(s_args[0]);
                            if !is_definitely_pure_primitive_val(module, peeled.mov(s_args[1])) {
                                record_writer(out, app_dom, fid, key);
                            }
                            storage_wrapper_calls.insert(
                                iid,
                                WrapperCallSite {
                                    func: fid,
                                    kind: ReactiveWrapperKind::ChannelBacked,
                                    init_arg: Some(s_args[1]),
                                    channel_domain: Some(app_dom),
                                    channel_key_val: Some(s_args[0]),
                                    channel_key: key,
                                    channel_two_way: false,
                                },
                            );
                        }
                        "setAndLink" | "SetAndLink" | "setAndRef" | "SetAndRef"
                            if s_args.len() >= 2 =>
                        {
                            let key = resolve_storage_key(s_args[0]);
                            record_writer(out, app_dom, fid, key);
                            storage_wrapper_calls.insert(
                                iid,
                                WrapperCallSite {
                                    func: fid,
                                    kind: ReactiveWrapperKind::ChannelBacked,
                                    init_arg: Some(s_args[1]),
                                    channel_domain: Some(app_dom),
                                    channel_key_val: Some(s_args[0]),
                                    channel_key: key,
                                    channel_two_way: true,
                                },
                            );
                        }
                        "keys" | "Keys" => {
                            out.storage_api_calls.insert(iid, ChannelApiCall::Keys);
                        }
                        "has" | "Has" | "hasProp" | "HasProp" | "delete" | "Delete" | "clear"
                        | "Clear" | "size" | "Size" | "aboutToBeDeleted" => {
                            out.storage_api_calls
                                .insert(iid, ChannelApiCall::PrimitiveNoop);
                        }
                        _ => {}
                    }
                    continue;
                }
                let Op::Call {
                    callee,
                    this,
                    args,
                    kind: CallKind::Direct | CallKind::Dynamic,
                } = &inst.op
                else {
                    continue;
                };
                let pcal = peeled.mov(*callee);
                let Some(ValueDef::Inst(load_iid)) = module.value(pcal).map(|v| v.def) else {
                    continue;
                };
                let Some(Op::LoadProp { object, name }) = module.inst(load_iid).map(|i| &i.op)
                else {
                    continue;
                };
                let recv = peeled.mov(*object);
                if !this.is_none_or(|t| peeled.mov(t) == recv) {
                    continue;
                }
                let Some(mname) = module.sym.resolve(*name) else {
                    continue;
                };

                // `ViewPU` `this.createStorageLink` / `createStorageProp` /
                // `createLocalStorageLink` / `createLocalStorageProp`
                if matches!(
                    mname,
                    "createStorageLink"
                        | "createStorageProp"
                        | "createLocalStorageLink"
                        | "createLocalStorageProp"
                ) {
                    let view_owners = view_this_vals
                        .get(object)
                        .or_else(|| view_this_vals.get(&recv));
                    if let Some(owners) = view_owners
                        && !owners.is_empty()
                    {
                        let overridden = owners
                            .iter()
                            .any(|&cs| family_idx.family_defines_member(cs, *name));
                        if overridden {
                            wrapper_calls.remove(&iid);
                        } else {
                            let ch = if mname.starts_with("createStorage") {
                                app_dom
                            } else {
                                ls_dom
                            };
                            let shadowed = if ch == app_dom {
                                app_storage_shadowed
                            } else {
                                local_storage_shadowed
                            };
                            let two_way = mname.ends_with("Link");
                            let key_val = args.first().copied();
                            let key = key_val.and_then(resolve_storage_key);
                            let init_arg = args.get(1).copied();
                            if !shadowed
                                && (two_way
                                    || init_arg.is_some_and(|iv| {
                                        !is_definitely_pure_primitive_val(module, peeled.mov(iv))
                                    }))
                            {
                                record_writer(out, ch, fid, key);
                            }
                            storage_wrapper_calls.insert(
                                iid,
                                WrapperCallSite {
                                    func: fid,
                                    kind: ReactiveWrapperKind::ChannelBacked,
                                    init_arg,
                                    channel_domain: (!shadowed).then_some(ch),
                                    channel_key_val: key_val,
                                    channel_key: key,
                                    channel_two_way: two_way,
                                },
                            );
                            continue;
                        }
                    }
                }

                let is_app_storage = !app_storage_shadowed
                    && resolve_storage_global(fid, *object) == Some("AppStorage");
                let is_confirmed_ls = !local_storage_shadowed
                    && (confirmed_ls_vals.contains(object)
                        || confirmed_ls_vals.contains(&recv)
                        || resolve_storage_global(fid, *object) == Some("LocalStorage"));

                if is_app_storage || is_confirmed_ls {
                    let ch = if is_app_storage { app_dom } else { ls_dom };
                    match mname {
                        "setOrCreate" | "SetOrCreate" | "set" | "Set" if args.len() >= 2 => {
                            let key = resolve_storage_key(args[0]);
                            if !is_definitely_pure_primitive_val(module, peeled.mov(args[1])) {
                                record_writer(out, ch, fid, key);
                            }
                            out.storage_api_calls.insert(
                                iid,
                                ChannelApiCall::Write {
                                    domain: ch,
                                    key,
                                    value: args[1],
                                },
                            );
                        }
                        "get" | "Get" if !args.is_empty() => {
                            let key = resolve_storage_key(args[0]);
                            out.storage_api_calls
                                .insert(iid, ChannelApiCall::Read { domain: ch, key });
                        }
                        "prop" | "Prop" if !args.is_empty() => {
                            let key = resolve_storage_key(args[0]);
                            storage_wrapper_calls.insert(
                                iid,
                                WrapperCallSite {
                                    func: fid,
                                    kind: ReactiveWrapperKind::ChannelBacked,
                                    init_arg: None,
                                    channel_domain: Some(ch),
                                    channel_key_val: Some(args[0]),
                                    channel_key: key,
                                    channel_two_way: false,
                                },
                            );
                        }
                        "link" | "Link" if !args.is_empty() => {
                            let key = resolve_storage_key(args[0]);
                            record_writer(out, ch, fid, key);
                            storage_wrapper_calls.insert(
                                iid,
                                WrapperCallSite {
                                    func: fid,
                                    kind: ReactiveWrapperKind::ChannelBacked,
                                    init_arg: None,
                                    channel_domain: Some(ch),
                                    channel_key_val: Some(args[0]),
                                    channel_key: key,
                                    channel_two_way: true,
                                },
                            );
                        }
                        "setAndProp" | "SetAndProp" if args.len() >= 2 => {
                            let key = resolve_storage_key(args[0]);
                            if !is_definitely_pure_primitive_val(module, peeled.mov(args[1])) {
                                record_writer(out, ch, fid, key);
                            }
                            storage_wrapper_calls.insert(
                                iid,
                                WrapperCallSite {
                                    func: fid,
                                    kind: ReactiveWrapperKind::ChannelBacked,
                                    init_arg: Some(args[1]),
                                    channel_domain: Some(ch),
                                    channel_key_val: Some(args[0]),
                                    channel_key: key,
                                    channel_two_way: false,
                                },
                            );
                        }
                        "setAndLink" | "SetAndLink" if args.len() >= 2 => {
                            let key = resolve_storage_key(args[0]);
                            record_writer(out, ch, fid, key);
                            storage_wrapper_calls.insert(
                                iid,
                                WrapperCallSite {
                                    func: fid,
                                    kind: ReactiveWrapperKind::ChannelBacked,
                                    init_arg: Some(args[1]),
                                    channel_domain: Some(ch),
                                    channel_key_val: Some(args[0]),
                                    channel_key: key,
                                    channel_two_way: true,
                                },
                            );
                        }
                        "keys" | "Keys" => {
                            out.storage_api_calls.insert(iid, ChannelApiCall::Keys);
                        }
                        "has" | "Has" | "delete" | "Delete" | "clear" | "Clear" | "size"
                        | "Size" | "aboutToBeDeleted" => {
                            out.storage_api_calls
                                .insert(iid, ChannelApiCall::PrimitiveNoop);
                        }
                        _ => {}
                    }
                    continue;
                }

                // Dynamic `LocalStorage` candidate (`fn helper(s: LocalStorage) { s.get("k") }`),
                // gated on the module actually creating/loading at least one `LocalStorage`
                // instance and never polluting `storage_writer_funcs`.
                let recv_definitely_not_ls = matches!(
                    module.value(recv).and_then(|v| match v.def {
                        ValueDef::Inst(riid) => module.inst(riid).map(|i| &i.op),
                        _ => None,
                    }),
                    Some(
                        Op::AllocObject { .. }
                            | Op::AllocArray { .. }
                            | Op::DefineClass(_)
                            | Op::DefineSendableClass(_)
                            | Op::LoadGlobalObject
                    )
                );
                if has_any_local_storage_source
                    && !local_storage_shadowed
                    && !recv_definitely_not_ls
                    && is_local_storage_method_name(mname)
                {
                    let cand_op = match mname {
                        "setOrCreate" | "SetOrCreate" | "set" | "Set" if args.len() >= 2 => {
                            Some(CandChannelOp::Write {
                                key: resolve_storage_key(args[0]),
                                value: args[1],
                            })
                        }
                        "get" | "Get" if !args.is_empty() => Some(CandChannelOp::Read {
                            key: resolve_storage_key(args[0]),
                        }),
                        "prop" | "Prop" if !args.is_empty() => Some(CandChannelOp::Wrapper {
                            key: resolve_storage_key(args[0]),
                            init_arg: None,
                            two_way: false,
                        }),
                        "link" | "Link" if !args.is_empty() => Some(CandChannelOp::Wrapper {
                            key: resolve_storage_key(args[0]),
                            init_arg: None,
                            two_way: true,
                        }),
                        "setAndProp" | "SetAndProp" if args.len() >= 2 => {
                            Some(CandChannelOp::Wrapper {
                                key: resolve_storage_key(args[0]),
                                init_arg: Some(args[1]),
                                two_way: false,
                            })
                        }
                        "setAndLink" | "SetAndLink" if args.len() >= 2 => {
                            Some(CandChannelOp::Wrapper {
                                key: resolve_storage_key(args[0]),
                                init_arg: Some(args[1]),
                                two_way: true,
                            })
                        }
                        "keys" | "Keys" => Some(CandChannelOp::Keys),
                        "has" | "Has" | "delete" | "Delete" | "clear" | "Clear" | "size"
                        | "Size" | "aboutToBeDeleted" => Some(CandChannelOp::PrimitiveNoop),
                        _ => None,
                    };
                    if let Some(op) = cand_op {
                        out.cand_local_storage_calls.insert(
                            iid,
                            CandChannelHandleCall {
                                func: fid,
                                domain: ls_dom,
                                load_inst: load_iid,
                                recv,
                                method_sym: *name,
                                op,
                            },
                        );
                        out.cand_local_storage_loads.insert(load_iid, recv);
                    }
                }
            }
        }
    }

    // Upgrade any pre-existing `WrapperKind::StorageBacked` entries in `wrapper_calls`
    // (e.g. `this.createStorageProp(IMPORTED_KEY)` or `(new LocalStorage()).setAndLink(...)`)
    // that were not superseded by `storage_wrapper_calls`, then merge `storage_wrapper_calls`.
    for (&wiid, wc) in wrapper_calls.iter_mut() {
        if storage_wrapper_calls.contains_key(&wiid)
            || wc.kind != ReactiveWrapperKind::ChannelBacked
        {
            continue;
        }
        let Some(ch) = wc.channel_domain else {
            continue;
        };
        let shadowed = if ch == app_dom {
            app_storage_shadowed
        } else {
            local_storage_shadowed
        };
        if shadowed {
            wc.channel_domain = None;
            continue;
        }
        if wc.channel_key.is_none() {
            wc.channel_key = wc.channel_key_val.and_then(resolve_storage_key);
        }
        if wc.channel_two_way
            || wc
                .init_arg
                .is_some_and(|iv| !is_definitely_pure_primitive_val(module, peeled.mov(iv)))
        {
            record_writer(out, ch, wc.func, wc.channel_key);
        }
    }
    for (wiid, wsite) in storage_wrapper_calls {
        wrapper_calls.insert(wiid, wsite);
        wrapper_method_calls.remove(&wiid);
    }

    // Compute per-channel static `has_any_dyn_storage_read` ONLY from confirmed
    // `storage_api_calls` and confirmed `wrapper_calls` (candidate `LocalStorage`
    // calls on dynamic receivers activate `dyn_storage_read_active` lazily in PTA).
    for sac in out.storage_api_calls.values() {
        if let ChannelApiCall::Read {
            domain: channel,
            key: None,
        } = *sac
        {
            out.has_any_dyn_storage_read[channel.idx()] = true;
        }
    }
    for wc in wrapper_calls.values() {
        if let Some(ch) = wc.channel_domain
            && wc.channel_key.is_none()
        {
            out.has_any_dyn_storage_read[ch.idx()] = true;
        }
    }
    out.const_strings = const_analysis;
}
