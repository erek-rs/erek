//! Unshadowed OpenHarmony SDK lifecycle (`UIAbility`, `*ExtensionAbility`,
//! `AbilityStage`) and ArkUI (`ViewPU`, `ViewV2`, `AppStorage`, `LocalStorage`)
//! identifier classification.

use std::collections::HashMap;

use erek_analysis::module_link::ModuleLinkTable;
use erek_ir::query::peel_movs_and_hole_checks;
use erek_ir::{CallKind, ClassId, Module, Op, Sym, ValueDef, ValueId};

/// Known OpenHarmony SDK base lifecycle hook names on `UIAbility`, `Ability`,
/// `AbilityStage`, and `*ExtensionAbility` prototypes (`super.<hook>(...)`).
#[inline]
pub(super) fn is_ohos_lifecycle_method_name(name: &str) -> bool {
    matches!(
        name,
        "onCreate"
            | "onDestroy"
            | "onDestroyAsync"
            | "onWindowStageCreate"
            | "onWindowStageWillDestroy"
            | "onWindowStageDestroy"
            | "onWindowStageRestore"
            | "onForeground"
            | "onBackground"
            | "onNewWant"
            | "onContinue"
            | "onSaveState"
            | "onSaveStateAsync"
            | "onShare"
            | "onCollaborate"
            | "onPrepareToTerminate"
            | "onPrepareToTerminateAsync"
            | "onBackPressed"
            | "onSessionCreate"
            | "onSessionDestroy"
            | "onDump"
            | "onConfigurationUpdate"
            | "onConfigurationUpdated"
            | "onMemoryLevel"
            | "onAcceptWant"
            | "onAcceptWantAsync"
            | "onNewProcessRequest"
            | "onNewProcessRequestAsync"
            | "onRequest"
            | "onConnect"
            | "onDisconnect"
            | "onDisconnectAsync"
            | "onReconnect"
            | "onAddForm"
            | "onCastToNormalForm"
            | "onUpdateForm"
            | "onChangeFormVisibility"
            | "onFormEvent"
            | "onRemoveForm"
            | "onAcquireFormState"
            | "onShareForm"
            | "onAcquireFormData"
            | "onStopExtension"
            | "onWorkStart"
            | "onWorkStop"
            | "onReceive"
            | "onBackup"
            | "onBackupEx"
            | "onRestore"
            | "onRestoreEx"
            | "onProcess"
            | "onRelease"
    )
}

#[inline]
pub(super) fn is_storage_bookkeeping_method_name(name: &str) -> bool {
    matches!(
        name,
        "has"
            | "Has"
            | "hasProp"
            | "HasProp"
            | "delete"
            | "Delete"
            | "clear"
            | "Clear"
            | "keys"
            | "Keys"
            | "size"
            | "Size"
            | "getShared"
            | "GetShared"
            | "IsMutable"
    )
}

#[inline]
pub(super) fn is_storage_api_prop_name(name: &str) -> bool {
    is_storage_bookkeeping_method_name(name)
        || matches!(
            name,
            "prototype"
                | "__proto__"
                | "constructor"
                | "get"
                | "Get"
                | "set"
                | "Set"
                | "setOrCreate"
                | "SetOrCreate"
                | "prop"
                | "Prop"
                | "link"
                | "Link"
                | "ref"
                | "Ref"
                | "setAndProp"
                | "SetAndProp"
                | "setAndLink"
                | "SetAndLink"
                | "subscribeToChangesOf"
                | "unsubscribeFromChangesOf"
                | "aboutToBeDeleted"
        )
}

#[inline]
pub(super) fn is_v2_storage_api_prop_name(name: &str) -> bool {
    matches!(
        name,
        "prototype"
            | "__proto__"
            | "constructor"
            | "connect"
            | "globalConnect"
            | "keys"
            | "remove"
            | "save"
            | "notifyOnError"
    )
}

pub(super) fn member_call_recv_and_name(
    module: &Module,
    callee: ValueId,
    this: Option<ValueId>,
) -> Option<(ValueId, &str)> {
    let pcal = peel_movs_and_hole_checks(module, callee);
    let ValueDef::Inst(load_iid) = module.value(pcal)?.def else {
        return None;
    };
    let Op::LoadProp { object, name } = &module.inst(load_iid)?.op else {
        return None;
    };
    let po = peel_movs_and_hole_checks(module, *object);
    if this.is_some_and(|t| peel_movs_and_hole_checks(module, t) != po) {
        return None;
    }
    Some((po, module.sym.resolve(*name)?))
}

pub(super) fn is_plausible_view_this_recv(module: &Module, recv: ValueId) -> bool {
    let pv = peel_movs_and_hole_checks(module, recv);
    let Some(vinfo) = module.value(pv) else {
        return false;
    };
    match vinfo.def {
        ValueDef::Param(_) => true,
        ValueDef::Inst(iid) => matches!(
            module.inst(iid).map(|i| &i.op),
            Some(
                Op::Call {
                    kind: CallKind::Super
                        | CallKind::SuperForwardAllArgs
                        | CallKind::SuperSpread
                        | CallKind::SuperArrow,
                    ..
                } | Op::GetLexVar { .. }
                    | Op::Phi { .. }
            )
        ),
        ValueDef::Const(_) | ValueDef::ExceptionParam(_) => false,
    }
}

/// Recognize unshadowed ArkUI runtime globals / SDK imports (`AppStorage`,
/// `LocalStorage`, `ViewPU`, `Observed`, `SubscriberManager`, `Context`, `LazyForEach`).
///
/// Core ArkUI engine globals are shadowed only when `global_stores` records a
/// direct write to that symbol (`globalThis.LocalStorage = ...` / `TryStoreGlobal`),
/// not by unrelated dynamic property stores on `globalThis` (`#98`).
#[inline]
pub(super) fn is_sdk_storage_ident<'m>(
    module: &'m Module,
    links: &ModuleLinkTable,
    global_stores: &HashMap<Sym, Vec<ValueId>>,
    f_cid: ClassId,
    val: ValueId,
) -> Option<&'m str> {
    crate::reactive::hierarchy::resolve_arkui_core_sdk_ident_with(
        module,
        links,
        f_cid,
        val,
        |sym| global_stores.contains_key(&sym),
    )
}

pub(super) fn is_observed_get_raw_object(
    module: &Module,
    links: &ModuleLinkTable,
    global_stores: &HashMap<Sym, Vec<ValueId>>,
    f_cid: ClassId,
    callee: ValueId,
) -> bool {
    let Some((po, mname)) = member_call_recv_and_name(module, callee, None) else {
        return false;
    };
    let want_recv = match mname {
        "GetRawObject" => "ObservedObject",
        "makeObserved" | "getTarget" | "makeV1Observed" => "UIUtils",
        _ => return false,
    };
    is_sdk_storage_ident(module, links, global_stores, f_cid, po) == Some(want_recv)
}
