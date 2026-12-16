//! Metro bundler & React Native `--split-modules` path policy
//! (`feature = "decompile"`).
//!
//! Supplies [`RN_SPLIT_POLICY`] ([`SplitPathPolicy`]) and [`rn_emit_options`]
//! ([`EmitOptions`]) for [`erek_decompile::decompile_module_split`] and
//! [`erek_decompile::decompile_module_split_each`] without pulling in
//! `erek-analysis` or `erek-taint`:
//! - Strips `L...;` class descriptors and peels `metro://`, `./`, and `/` logical
//!   path prefixes via [`strip_rn_descriptor`] and [`peel_rn_logical_path`];
//! - Excludes synthetic external native stubs (`native://*`, `turbomodule://*`,
//!   `rn-native://*`) via [`is_rn_external_sdk`];
//! - Indexes extra record lookup keys for `/index` directory shorthands, React
//!   Native `.ios` / `.android` / `.native` platform-specific file stems, nested
//!   `node_modules/` / pnpm package subpaths, and collapsed intra-package build
//!   roots (`lib/module/`, `lib/commonjs/`, `dist/`, `build/`, `src/`);
//! - Rewrites intra-bundle `metro://` specifiers, bare/deep package specifiers,
//!   and numeric Metro module IDs (`"42"` -> `"metro_module_42"`) into relative
//!   POSIX imports across recovered [`erek_ir::ModuleRecordKind::Metro`] and ESM
//!   records.

use erek_decompile::split::strip_known_ext;
use erek_decompile::{EmitOptions, SplitPathPolicy};

use crate::{
    collapse_rn_package_subpath, extract_rn_package_subpath, is_rn_external_sdk,
    peel_rn_logical_path, strip_rn_descriptor,
};

fn push_unique_non_empty(out: &mut Vec<String>, candidate: &str) {
    if !candidate.is_empty() && !out.iter().any(|existing| existing == candidate) {
        out.push(candidate.to_owned());
    }
}

fn strip_rn_platform_stem(stem: &str) -> Option<&str> {
    for suffix in [".ios", ".android", ".native"] {
        if let Some(base) = stem.strip_suffix(suffix)
            && !base.is_empty()
        {
            return Some(base);
        }
    }
    None
}

fn append_stripped_and_index_keys(path: &str, out: &mut Vec<String>) {
    let stripped = strip_known_ext(path);
    push_unique_non_empty(out, stripped);
    if let Some(dir) = stripped.strip_suffix("/index") {
        push_unique_non_empty(out, dir);
    }
    if let Some(plat_base) = strip_rn_platform_stem(stripped) {
        push_unique_non_empty(out, plat_base);
        if let Some(dir) = plat_base.strip_suffix("/index") {
            push_unique_non_empty(out, dir);
        }
    }
}

fn rn_extra_record_keys(record_name: &str, out: &mut Vec<String>) {
    let peeled = peel_rn_logical_path(record_name);
    append_stripped_and_index_keys(peeled, out);
    if peeled != record_name {
        append_stripped_and_index_keys(record_name, out);
    }
    if let Some(sub) = extract_rn_package_subpath(peeled) {
        push_unique_non_empty(out, sub);
        let stripped = strip_known_ext(sub);
        push_unique_non_empty(out, stripped);
        if let Some(dir) = stripped.strip_suffix("/index") {
            push_unique_non_empty(out, dir);
        }
        append_stripped_and_index_keys(sub, out);
        if let Some(collapsed) = collapse_rn_package_subpath(sub) {
            let col_stripped = strip_known_ext(&collapsed);
            if let Some(dir) = col_stripped.strip_suffix("/index") {
                push_unique_non_empty(out, dir);
            }
            push_unique_non_empty(out, col_stripped);
            push_unique_non_empty(out, &collapsed);
            append_stripped_and_index_keys(&collapsed, out);
        }
    }
}

fn rn_internal_bundle_lookup_keys(raw_spec: &str) -> Option<Vec<String>> {
    if is_rn_external_sdk(raw_spec) {
        return None;
    }
    let trimmed = strip_rn_descriptor(raw_spec).trim();
    let peeled = peel_rn_logical_path(trimmed);
    if peeled.is_empty() {
        return None;
    }

    let stripped = strip_known_ext(peeled);
    let mut keys = Vec::with_capacity(4);
    push_unique_non_empty(&mut keys, peeled);
    if stripped != peeled {
        push_unique_non_empty(&mut keys, stripped);
    }
    push_unique_non_empty(&mut keys, &format!("{stripped}/index"));
    if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) {
        push_unique_non_empty(&mut keys, &format!("metro_module_{trimmed}"));
    }
    Some(keys)
}

/// Metro / React Native [`SplitPathPolicy`] for `erek-decompile` `--split-modules`
/// directory-tree emission.
pub const RN_SPLIT_POLICY: SplitPathPolicy = SplitPathPolicy {
    strip_descriptor: strip_rn_descriptor,
    is_external_sdk: is_rn_external_sdk,
    peel_logical_path: peel_rn_logical_path,
    extra_record_keys: rn_extra_record_keys,
    internal_bundle_lookup_keys: rn_internal_bundle_lookup_keys,
};

/// Build [`EmitOptions`] preconfigured with [`RN_SPLIT_POLICY`].
#[must_use]
pub fn rn_emit_options() -> EmitOptions {
    EmitOptions {
        split_policy: Some(RN_SPLIT_POLICY),
        ..EmitOptions::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rn_split_policy_extra_and_internal_lookup_keys() {
        let mut extra = Vec::new();
        (RN_SPLIT_POLICY.extra_record_keys)(
            "metro://./src/components/Button/index.ios.tsx",
            &mut extra,
        );
        assert!(extra.iter().any(|k| k == "src/components/Button/index.ios"));
        assert!(extra.iter().any(|k| k == "src/components/Button/index"));
        assert!(extra.iter().any(|k| k == "src/components/Button"));

        let mut pkg_extra = Vec::new();
        (RN_SPLIT_POLICY.extra_record_keys)("node_modules/lodash/debounce.js", &mut pkg_extra);
        assert!(pkg_extra.iter().any(|k| k == "lodash/debounce.js"));
        assert!(pkg_extra.iter().any(|k| k == "lodash/debounce"));

        let mut nested_extra = Vec::new();
        (RN_SPLIT_POLICY.extra_record_keys)(
            "node_modules/foo/node_modules/bar/index.js",
            &mut nested_extra,
        );
        assert!(nested_extra.iter().any(|k| k == "bar/index.js"));
        assert!(nested_extra.iter().any(|k| k == "bar/index"));
        assert!(nested_extra.iter().any(|k| k == "bar"));

        let mut collapsed_extra = Vec::new();
        (RN_SPLIT_POLICY.extra_record_keys)(
            "node_modules/@scope/pkg/lib/module/foo.js",
            &mut collapsed_extra,
        );
        assert!(
            collapsed_extra
                .iter()
                .any(|k| k == "@scope/pkg/lib/module/foo")
        );
        assert!(collapsed_extra.iter().any(|k| k == "@scope/pkg/foo"));

        let metro_keys = (RN_SPLIT_POLICY.internal_bundle_lookup_keys)("metro://src/App.tsx")
            .expect("metro:// spec must resolve internally");
        assert_eq!(metro_keys, vec!["src/App.tsx", "src/App", "src/App/index"]);

        let bare_pkg_keys = (RN_SPLIT_POLICY.internal_bundle_lookup_keys)("lodash/debounce")
            .expect("bare package subpath must produce candidate keys");
        assert_eq!(
            bare_pkg_keys,
            vec!["lodash/debounce", "lodash/debounce/index"]
        );

        let bare_root_keys = (RN_SPLIT_POLICY.internal_bundle_lookup_keys)("bar")
            .expect("bare package root must produce candidate keys");
        assert_eq!(bare_root_keys, vec!["bar", "bar/index"]);

        let num_keys = (RN_SPLIT_POLICY.internal_bundle_lookup_keys)("42")
            .expect("numeric Metro ID must resolve internally");
        assert_eq!(num_keys, vec!["42", "42/index", "metro_module_42"]);

        for ext_sdk in [
            "native://TurboModule/Clipboard",
            "turbomodule://NativeClipboard",
            "rn-native://IntentAndroid",
            "",
        ] {
            assert!(
                (RN_SPLIT_POLICY.internal_bundle_lookup_keys)(ext_sdk).is_none(),
                "external/empty SDK `{ext_sdk}` must return None"
            );
        }
    }
}
