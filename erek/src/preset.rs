//! Built-in taint security presets (`ohos`, `rn`, `rnoh`), shared cross-VM
//! [`CompositePlatform`] wiring, and `taint.toml` configuration parser
//! (`ADR-27`, `#125`, `#148`).

use std::path::Path;
use std::sync::{Arc, OnceLock};

use erek_taint::platform::{CompositePlatform, TaintPlatformModel, apply_taint_config};
use erek_taint::{ArityMatch, Endpoint, SinkSpec, SourceSpec, Summary, SummaryRule, TaintConfig};
use serde::{Deserialize, Serialize};

use crate::error::{ErekError, ErrorCode, ErrorStage, Result};

/// Built-in platform taint preset identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaintPreset {
    /// OpenHarmony / HarmonyOS NEXT (`@ohos.*` / `@kit.*` / ArkUI).
    Ohos,
    /// React Native / Meta Hermes / Metro (`RN001`–`RN008`).
    Rn,
    /// Hybrid React Native on OpenHarmony (`CompositePlatform(OhosBridgeHost + Rn)`).
    Rnoh,
}

impl TaintPreset {
    /// Parse `"ohos"`, `"rn"`, or `"rnoh"` into a [`TaintPreset`].
    pub fn parse_name(name: &str) -> Result<Self> {
        match name {
            "ohos" => Ok(Self::Ohos),
            "rn" => Ok(Self::Rn),
            "rnoh" => Ok(Self::Rnoh),
            other => Err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidConfig,
                format!("unknown taint preset {other:?} (expected \"ohos\", \"rn\", or \"rnoh\")"),
            )),
        }
    }

    /// Canonical CLI/TOML name (`"ohos"`, `"rn"`, or `"rnoh"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ohos => "ohos",
            Self::Rn => "rn",
            Self::Rnoh => "rnoh",
        }
    }
}

/// Shared channel-bound [`CompositePlatform`] pairing
/// [`erek_model_ohos::ohos_bridge_host_platform_model`] and
/// [`erek_model_rn::rn_platform_model`] with zero cross-model crate dependency.
#[must_use]
pub fn rnoh_composite_platform() -> &'static Arc<CompositePlatform> {
    static PLATFORM: OnceLock<Arc<CompositePlatform>> = OnceLock::new();
    PLATFORM.get_or_init(|| {
        Arc::new(CompositePlatform::new(vec![
            erek_model_ohos::ohos_bridge_host_platform_model(),
            erek_model_rn::rn_platform_model(),
        ]))
    })
}

/// Shared [`TaintPlatformModel`] handle backed by [`rnoh_composite_platform`].
#[must_use]
pub fn rnoh_composite_model() -> Arc<dyn TaintPlatformModel> {
    Arc::clone(rnoh_composite_platform()) as Arc<dyn TaintPlatformModel>
}

/// Construct a ready-to-run hybrid RNOH [`TaintConfig`] combining
/// [`erek_model_ohos::ohos_preset`] and [`erek_model_rn::rn_preset`] under
/// [`rnoh_composite_model`].
#[must_use]
pub fn rnoh_preset() -> TaintConfig {
    let mut cfg = TaintConfig::default();
    apply_preset(&mut cfg, TaintPreset::Rnoh);
    cfg
}

/// Apply a [`TaintPreset`] onto `config` idempotently.
pub fn apply_preset(config: &mut TaintConfig, preset: TaintPreset) {
    match preset {
        TaintPreset::Ohos => erek_model_ohos::apply_ohos_preset(config),
        TaintPreset::Rn => erek_model_rn::apply_rn_preset(config),
        TaintPreset::Rnoh => {
            config.lifecycle_harness = true;
            config.platform_model = Some(rnoh_composite_model());
            apply_taint_config(config, &erek_model_ohos::ohos_preset());
            apply_taint_config(config, &erek_model_rn::rn_preset());
        }
    }
}

/// Apply a named preset (`"ohos"`, `"rn"`, or `"rnoh"`) onto `config`, rejecting
/// unknown preset names with [`ErrorCode::InvalidConfig`].
pub fn apply_preset_by_name(config: &mut TaintConfig, preset: &str) -> Result<()> {
    let parsed = TaintPreset::parse_name(preset)?;
    apply_preset(config, parsed);
    Ok(())
}

/// Read and parse a `taint.toml` file from `path` into a [`TaintConfig`],
/// preserving typed [`std::io::Error`] / [`toml::de::Error`] causes.
pub fn load_taint_toml(path: &Path) -> Result<TaintConfig> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        ErekError::new(
            ErrorStage::Input,
            ErrorCode::InputIo,
            format!("cannot read {}: {e}", path.display()),
        )
        .with_source(e)
    })?;
    parse_taint_toml(&text).map_err(|e| {
        let msg = format!("{}: {}", path.display(), e.message());
        match std::error::Error::source(&e) {
            Some(_) => {
                ErekError::new(ErrorStage::Config, ErrorCode::InvalidConfig, msg).with_source(e)
            }
            None => ErekError::new(ErrorStage::Config, ErrorCode::InvalidConfig, msg),
        }
    })
}

/// Build an effective [`TaintConfig`] from optional `config_path` TOML and/or `preset`.
pub fn resolve_taint_config(
    config_path: Option<&Path>,
    preset: Option<&str>,
) -> Result<TaintConfig> {
    let mut cfg = match config_path {
        Some(p) => load_taint_toml(p)?,
        None => TaintConfig::default(),
    };
    if let Some(name) = preset {
        apply_preset_by_name(&mut cfg, name)?;
    }
    Ok(cfg)
}

fn default_max_field_chain() -> usize {
    erek_analysis::dataflow::heap::DEFAULT_MAX_FIELD_CHAIN
}

fn driver_default_true() -> bool {
    true
}

fn default_alias_rung() -> u8 {
    2
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TaintToml {
    preset: Option<String>,
    #[serde(default)]
    sources: Vec<SourceToml>,
    #[serde(default)]
    sinks: Vec<SinkToml>,
    #[serde(default = "driver_default_true")]
    builtin_summaries: bool,
    #[serde(default = "driver_default_true")]
    seed_all_functions: bool,
    #[serde(default = "driver_default_true")]
    follow_returns_past_seeds: bool,
    #[serde(default = "driver_default_true")]
    native_identity: bool,
    #[serde(default, alias = "lifecycle_harness", alias = "rn_lifecycle")]
    ohos_lifecycle: Option<bool>,
    #[serde(default = "default_max_field_chain")]
    max_field_chain: usize,
    #[serde(default = "default_alias_rung")]
    alias_rung: u8,
    pta_step_budget: Option<usize>,
    ifds_step_budget: Option<usize>,
    #[serde(default)]
    extra_summaries: Vec<SummaryToml>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum SourceToml {
    FunctionParams {
        name: String,
        params: Option<Vec<u16>>,
    },
    GlobalLoad {
        name: String,
    },
    CallReturn {
        name: String,
    },
    ModuleImport {
        specifier: String,
        import_name: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum SinkToml {
    Call { name: String },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SummaryToml {
    name: String,
    arity: Option<usize>,
    #[serde(default)]
    doc: String,
    #[serde(default)]
    exclusive: bool,
    #[serde(default)]
    flows: Vec<FlowToml>,
    #[serde(default)]
    alias_flows: Vec<FlowToml>,
    #[serde(default)]
    clears: Vec<String>,
    callback_param: Option<u16>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FlowToml {
    from: String,
    to: String,
}

fn endpoint(text: &str) -> Result<Endpoint> {
    Endpoint::parse(text).map_err(|e| {
        ErekError::new(
            ErrorStage::Config,
            ErrorCode::InvalidConfig,
            format!(
                "invalid summary endpoint {text:?}: {e} (expected \"param:N\", \"any_param_from:N\", \"base\", or \"return\")"
            ),
        )
    })
}

impl FlowToml {
    fn endpoints(&self) -> Result<(Endpoint, Endpoint)> {
        let from = endpoint(&self.from)?;
        let to = endpoint(&self.to)?;
        if !from.is_valid_flow_source() {
            return Err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidConfig,
                format!(
                    "invalid flow {:?} -> {:?}: \"return\" is never a flow source",
                    self.from, self.to
                ),
            ));
        }
        Ok((from, to))
    }
}

impl SummaryToml {
    fn build(&self) -> Result<SummaryRule> {
        let mut summary = Summary::new(&self.doc);
        for f in &self.flows {
            let (from, to) = f.endpoints()?;
            summary = summary.flow(from, to);
        }
        for f in &self.alias_flows {
            let (from, to) = f.endpoints()?;
            summary = summary.alias_flow(from, to);
        }
        for c in &self.clears {
            summary = summary.clear(endpoint(c)?);
        }
        if self.exclusive {
            summary = summary.exclusive();
        }
        if let Some(param) = self.callback_param {
            summary = summary.callback(param);
        }
        Ok(SummaryRule::new(
            self.name.clone(),
            ArityMatch::from_option(self.arity),
            summary,
        ))
    }
}

/// Parse a TOML taint configuration text into [`TaintConfig`], rejecting unknown
/// keys, out-of-range rungs, and invalid summary endpoints with [`ErrorCode::InvalidConfig`].
pub fn parse_taint_toml(text: &str) -> Result<TaintConfig> {
    let raw: TaintToml = toml::from_str(text).map_err(|e| {
        ErekError::new(
            ErrorStage::Config,
            ErrorCode::InvalidConfig,
            format!("invalid taint config: {e}"),
        )
        .with_source(e)
    })?;
    raw.into_config()
}

impl TaintToml {
    fn into_config(self) -> Result<TaintConfig> {
        if self.alias_rung > 2 {
            return Err(ErekError::new(
                ErrorStage::Config,
                ErrorCode::InvalidConfig,
                format!(
                    "invalid alias_rung {} (expected 0, 1, or 2)",
                    self.alias_rung
                ),
            ));
        }
        let sources = self
            .sources
            .into_iter()
            .map(|s| match s {
                SourceToml::FunctionParams { name, params } => {
                    SourceSpec::FunctionParams { name, params }
                }
                SourceToml::GlobalLoad { name } => SourceSpec::GlobalLoad { name },
                SourceToml::CallReturn { name } => SourceSpec::CallReturn { name },
                SourceToml::ModuleImport {
                    specifier,
                    import_name,
                } => SourceSpec::ModuleImport {
                    specifier,
                    import_name,
                },
            })
            .collect();
        let sinks = self
            .sinks
            .into_iter()
            .map(|s| match s {
                SinkToml::Call { name } => SinkSpec::Call { name },
            })
            .collect();
        let mut extra_summaries = Vec::with_capacity(self.extra_summaries.len());
        for s in &self.extra_summaries {
            extra_summaries.push(s.build()?);
        }
        let mut cfg = TaintConfig {
            sources,
            sinks,
            builtin_summaries: self.builtin_summaries,
            extra_summaries,
            seed_all_functions: self.seed_all_functions,
            follow_returns_past_seeds: self.follow_returns_past_seeds,
            native_identity: self.native_identity,
            max_field_chain: self.max_field_chain,
            alias_rung: self.alias_rung,
            pta_step_budget: self.pta_step_budget,
            lifecycle_harness: self.ohos_lifecycle.unwrap_or_else(driver_default_true),
            manifest_json: None,
            ifds_step_budget: self.ifds_step_budget,
            platform_model: None,
            cancel: None,
        };
        if let Some(preset) = &self.preset {
            apply_preset_by_name(&mut cfg, preset)?;
        }
        if let Some(explicit_lh) = self.ohos_lifecycle {
            cfg.lifecycle_harness = explicit_lh;
        }
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn preset_and_toml_roundtrip_and_typed_source() {
        let cfg = parse_taint_toml("").unwrap();
        assert!(cfg.sources.is_empty() && cfg.sinks.is_empty());
        assert_eq!(cfg.alias_rung, 2);
        assert!(cfg.lifecycle_harness);
        assert!(cfg.platform_model.is_none());

        let rnoh = parse_taint_toml("preset = \"rnoh\"").unwrap();
        assert!(
            rnoh.platform_model
                .as_ref()
                .is_some_and(|pm| Arc::ptr_eq(pm, &rnoh_composite_model()))
        );
        assert!(!rnoh_composite_platform().channel_registry().is_empty());

        let bad = parse_taint_toml("preset = \"bogus\"").unwrap_err();
        assert_eq!(bad.kind(), ErrorKind::User);

        let bad_toml = parse_taint_toml("not = [valid").unwrap_err();
        assert_eq!(bad_toml.code(), ErrorCode::InvalidConfig);
        assert!(
            bad_toml
                .source()
                .and_then(|s| s.downcast_ref::<toml::de::Error>())
                .is_some()
        );
    }
}
