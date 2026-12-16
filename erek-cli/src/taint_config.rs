//! TOML configuration and built-in presets for `erek taint`, delegating to
//! [`erek::preset`] (`design/cli.md` §2, `design/analysis.md` §3, `ADR-27`, `#125`).

pub use erek::preset::{rnoh_composite_model, rnoh_composite_platform, rnoh_preset};

use crate::CliError;

/// Parse a TOML taint configuration into [`erek::taint::TaintConfig`].
///
/// Errors are [`CliError::User`] (exit 1): TOML parse failures carry the
/// `toml` crate's `line N, column M` position verbatim; semantic failures
/// (bad endpoint strings, `alias_rung` outside `0..=2`) name the offending value.
pub fn parse(text: &str) -> Result<erek::taint::TaintConfig, CliError> {
    Ok(erek::preset::parse_taint_toml(text)?)
}

/// Apply a named preset (`"ohos"`, `"rn"`, or `"rnoh"`) onto `config`,
/// rejecting unknown preset names with [`CliError::User`].
pub fn apply_preset_by_name(
    config: &mut erek::taint::TaintConfig,
    preset: &str,
) -> Result<(), CliError> {
    Ok(erek::preset::apply_preset_by_name(config, preset)?)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use erek::analysis as erek_analysis;
    use erek::taint::platform::TaintPlatformModel;
    use erek::taint::{ArityMatch, Endpoint, SinkSpec, SourceSpec, SummaryRule};

    use super::*;

    #[test]
    fn empty_config_is_the_driver_defaults() {
        let cfg = parse("").unwrap();
        assert!(cfg.sources.is_empty() && cfg.sinks.is_empty());
        assert!(cfg.builtin_summaries);
        assert!(cfg.seed_all_functions);
        assert!(cfg.follow_returns_past_seeds);
        assert!(cfg.native_identity);
        assert_eq!(
            cfg.max_field_chain,
            erek_analysis::dataflow::heap::DEFAULT_MAX_FIELD_CHAIN
        );
        assert_eq!(cfg.alias_rung, 2);
        assert_eq!(cfg.pta_step_budget, None);
        assert_eq!(cfg.ifds_step_budget, None);
        assert!(cfg.lifecycle_harness);
        assert!(cfg.platform_model.is_none());
    }

    #[test]
    fn lifecycle_harness_alias_and_preset_override() {
        let aliased = parse("lifecycle_harness = false").unwrap();
        assert!(!aliased.lifecycle_harness);
        assert!(aliased.platform_model.is_none());

        let preset_only = parse("preset = \"ohos\"").unwrap();
        assert!(preset_only.lifecycle_harness);
        assert!(preset_only.platform_model.is_some());
        assert!(!preset_only.sources.is_empty());
        assert!(!preset_only.sinks.is_empty());

        let preset_override_legacy = parse("preset = \"ohos\"\nohos_lifecycle = false\n").unwrap();
        assert!(!preset_override_legacy.lifecycle_harness);
        assert!(preset_override_legacy.platform_model.is_some());

        let preset_override_alias =
            parse("preset = \"ohos\"\nlifecycle_harness = false\n").unwrap();
        assert!(!preset_override_alias.lifecycle_harness);
        assert!(preset_override_alias.platform_model.is_some());

        let rn_preset_cfg = parse("preset = \"rn\"").unwrap();
        assert!(rn_preset_cfg.lifecycle_harness);
        assert!(rn_preset_cfg.platform_model.is_some());
        assert!(!rn_preset_cfg.sources.is_empty());
        assert!(!rn_preset_cfg.sinks.is_empty());

        let rn_override = parse("preset = \"rn\"\nrn_lifecycle = false\n").unwrap();
        assert!(!rn_override.lifecycle_harness);
        assert!(rn_override.platform_model.is_some());

        let mut rnoh_preset_cfg = parse("preset = \"rnoh\"").unwrap();
        assert!(rnoh_preset_cfg.lifecycle_harness);
        assert!(
            rnoh_preset_cfg
                .platform_model
                .as_ref()
                .is_some_and(|pm| Arc::ptr_eq(pm, &rnoh_composite_model()))
        );
        let shared_composite = Arc::clone(rnoh_composite_platform()) as Arc<dyn TaintPlatformModel>;
        assert!(Arc::ptr_eq(&shared_composite, &rnoh_composite_model()));
        assert!(
            rnoh_composite_platform()
                .name_rules()
                .is_sdk_receiver_candidate("RNOHTurboModuleContext")
        );
        assert!(!rnoh_composite_platform().channel_registry().is_empty());
        assert!(rnoh_preset_cfg.sources.len() >= preset_only.sources.len());
        assert!(rnoh_preset_cfg.sources.len() >= rn_preset_cfg.sources.len());
        assert!(rnoh_preset_cfg.sinks.len() >= preset_only.sinks.len());
        assert!(rnoh_preset_cfg.sinks.len() >= rn_preset_cfg.sinks.len());
        let (src_len, sink_len, sum_len) = (
            rnoh_preset_cfg.sources.len(),
            rnoh_preset_cfg.sinks.len(),
            rnoh_preset_cfg.extra_summaries.len(),
        );
        apply_preset_by_name(&mut rnoh_preset_cfg, "rnoh").unwrap();
        assert_eq!(rnoh_preset_cfg.sources.len(), src_len);
        assert_eq!(rnoh_preset_cfg.sinks.len(), sink_len);
        assert_eq!(rnoh_preset_cfg.extra_summaries.len(), sum_len);

        let standalone_rnoh = rnoh_preset();
        assert_eq!(standalone_rnoh.sources.len(), src_len);
        assert_eq!(standalone_rnoh.sinks.len(), sink_len);

        let bad = parse("preset = \"bogus\"").unwrap_err();
        assert_eq!(bad.exit_code(), 1);
        assert!(
            bad.to_string()
                .contains("expected \"ohos\", \"rn\", or \"rnoh\""),
            "{bad}"
        );
    }

    #[test]
    fn full_config_round_trips() {
        let cfg = parse(
            r##"
            builtin_summaries = false
            alias_rung = 1
            pta_step_budget = 12345
            ifds_step_budget = 67890
            max_field_chain = 3

            [[sources]]
            kind = "function_params"
            name = "func_main_0"
            params = [3, 4]

            [[sources]]
            kind = "global_load"
            name = "TAINT"

            [[sinks]]
            kind = "call"
            name = "print"

            [[extra_summaries]]
            name = "sanitize"
            arity = 1
            doc = "identity"
            flows = [ { from = "param:0", to = "return" } ]
            clears = [ "base" ]
            exclusive = true
            callback_param = 2
            "##,
        )
        .unwrap();
        assert_eq!(cfg.sources.len(), 2);
        assert_eq!(
            cfg.sources[0],
            SourceSpec::FunctionParams {
                name: "func_main_0".to_string(),
                params: Some(vec![3, 4]),
            }
        );
        assert_eq!(
            cfg.sources[1],
            SourceSpec::GlobalLoad {
                name: "TAINT".to_string()
            }
        );
        assert_eq!(
            cfg.sinks,
            vec![SinkSpec::Call {
                name: "print".to_string()
            }]
        );
        assert!(!cfg.builtin_summaries);
        assert_eq!(cfg.alias_rung, 1);
        assert_eq!(cfg.pta_step_budget, Some(12345));
        assert_eq!(cfg.ifds_step_budget, Some(67890));
        assert_eq!(cfg.max_field_chain, 3);
        let SummaryRule {
            name,
            arity,
            summary,
        } = &cfg.extra_summaries[0];
        assert_eq!(name, "sanitize");
        assert_eq!(*arity, ArityMatch::Exact(1));
        assert_eq!(summary.doc, "identity");
        assert!(summary.exclusive);
        assert_eq!(summary.flows.len(), 1);
        assert_eq!(summary.clears, vec![Endpoint::Base]);
        assert!(summary.callback.is_some());
    }

    #[test]
    fn bad_toml_is_a_user_error_with_position() {
        let err = parse("kind = [").unwrap_err();
        assert_eq!(err.exit_code(), 1);
        let msg = err.to_string();
        assert!(msg.contains("line"), "{msg}");
        assert!(msg.contains("column"), "{msg}");
    }

    #[test]
    fn wrong_field_type_is_a_user_error_with_position() {
        let err = parse("max_field_chain = \"five\"").unwrap_err();
        assert_eq!(err.exit_code(), 1);
        let msg = err.to_string();
        assert!(msg.contains("line"), "{msg}");
    }

    #[test]
    fn unknown_keys_are_rejected() {
        let err = parse("surces = []").unwrap_err();
        assert_eq!(err.exit_code(), 1);
        assert!(err.to_string().contains("surces"), "{err}");
    }

    #[test]
    fn unknown_source_kind_is_rejected() {
        let err = parse("[[sources]]\nkind = \"env\"\nname = \"x\"").unwrap_err();
        assert_eq!(err.exit_code(), 1);
    }

    #[test]
    fn alias_rung_out_of_range_is_a_user_error() {
        let err = parse("alias_rung = 3").unwrap_err();
        assert_eq!(err.exit_code(), 1);
        assert!(err.to_string().contains("alias_rung"), "{err}");
    }

    #[test]
    fn pta_step_budget_rejects_bad_types() {
        let err = parse("pta_step_budget = -1").unwrap_err();
        assert_eq!(err.exit_code(), 1);
        let err = parse("pta_step_budget = \"lots\"").unwrap_err();
        assert_eq!(err.exit_code(), 1);
    }

    #[test]
    fn ifds_step_budget_rejects_bad_types() {
        let err = parse("ifds_step_budget = -1").unwrap_err();
        assert_eq!(err.exit_code(), 1);
        let err = parse("ifds_step_budget = \"lots\"").unwrap_err();
        assert_eq!(err.exit_code(), 1);
    }

    #[test]
    fn return_as_flow_source_is_rejected() {
        let err = parse(
            r#"[[extra_summaries]]
            name = "x"
            flows = [ { from = "return", to = "base" } ]
            "#,
        )
        .unwrap_err();
        assert_eq!(err.exit_code(), 1);
        assert!(err.to_string().contains("never a flow source"), "{err}");
    }

    #[test]
    fn bad_endpoint_string_is_a_user_error() {
        let err = parse(
            r#"[[extra_summaries]]
            name = "x"
            flows = [ { from = "param:0", to = "result" } ]
            "#,
        )
        .unwrap_err();
        assert_eq!(err.exit_code(), 1);
        let msg = err.to_string();
        assert!(msg.contains("invalid summary endpoint"), "{msg}");
        assert!(msg.contains("any_param_from:N"), "{msg}");
    }

    #[test]
    fn any_param_from_endpoint_parses_and_rejects_bad_indices() {
        let cfg = parse(
            r#"[[extra_summaries]]
            name = "variadic"
            flows = [ { from = "any_param_from:0", to = "return" } ]
            alias_flows = [ { from = "any_param_from:1", to = "param:0" } ]
            clears = [ "any_param_from:2" ]
            "#,
        )
        .unwrap();
        let summary = &cfg.extra_summaries[0].summary;
        assert_eq!(summary.flows.len(), 2);
        assert_eq!(summary.flows[0].from, Endpoint::AnyParamFrom(0));
        assert_eq!(summary.flows[0].to, Endpoint::Return);
        assert!(!summary.flows[0].is_alias);
        assert_eq!(summary.flows[1].from, Endpoint::AnyParamFrom(1));
        assert_eq!(summary.flows[1].to, Endpoint::Param(0));
        assert!(summary.flows[1].is_alias);
        assert_eq!(summary.clears, vec![Endpoint::AnyParamFrom(2)]);

        for bad in [
            "any_param_from:",
            "any_param_from:-1",
            "any_param_from:65536",
            "any_param_from:abc",
        ] {
            let err = parse(&format!(
                "[[extra_summaries]]\nname = \"x\"\nflows = [ {{ from = {bad:?}, to = \"return\" }} ]\n"
            ))
            .unwrap_err();
            assert_eq!(err.exit_code(), 1);
            assert!(err.to_string().contains("any_param_from:N"), "{err}");
        }
    }
}
