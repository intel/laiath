// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `laiath-test-macros` — proc-macro implementation of `#[laiath_test(...)]`.
//!
//! Purely additive: emits a sibling `static __LAIATH_META_<krate>_<fn>_S<seq>` that
//! is collected into `laiath_test_meta::LINKME_REGISTRY` via
//! `linkme::distributed_slice`. Never wraps or modifies the annotated
//! function; the user keeps their `#[test]` / `#[tokio::test]` / `#[rstest]`.
//!
//! Validation is compile-time only and uses the YAML schema staged into
//! `OUT_DIR` by `build.rs`. Errors carry the offending `LitStr`'s own span so
//! the `rustc` caret lands on the bad token, not on `Span::call_site()`.

extern crate proc_macro;

use proc_macro::TokenStream;
use proc_macro2::Span;
use quote::quote;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use syn::{
    parse::{Parse, ParseStream},
    parse_macro_input,
    punctuated::Punctuated,
    Ident, LitStr, Token,
};

// =============================================================================
// YAML schema (compile-time)
// =============================================================================

const MARKERS_YAML: &str =
    include_str!(concat!(env!("OUT_DIR"), "/test_markers.yaml"));

#[derive(Debug, serde::Deserialize)]
struct MarkerSpec {
    #[serde(default)]
    required: bool,
    #[serde(rename = "type")]
    ty: String,
    #[serde(default)]
    values: Vec<String>,
}

#[derive(Debug, serde::Deserialize)]
struct MarkersDoc {
    markers: BTreeMap<String, MarkerSpec>,
}

fn schema() -> &'static MarkersDoc {
    static SCHEMA: OnceLock<MarkersDoc> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        yaml_serde::from_str(MARKERS_YAML)
            .expect("laiath-test-macros: failed to parse staged test_markers.yaml")
    })
}

// =============================================================================
// Attribute parsing
// =============================================================================

/// Parsed `key="value"` pair from inside `#[laiath_test(...)]`.
struct KeyVal {
    key: Ident,
    value: LitStr,
}

impl Parse for KeyVal {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let key: Ident = input.parse()?;
        let _: Token![=] = input.parse()?;
        let value: LitStr = input.parse()?;
        Ok(KeyVal { key, value })
    }
}

struct Args {
    pairs: Vec<KeyVal>,
}

impl Parse for Args {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let pairs: Punctuated<KeyVal, Token![,]> =
            Punctuated::parse_terminated(input)?;
        Ok(Args { pairs: pairs.into_iter().collect() })
    }
}

// =============================================================================
// Validation helpers
// =============================================================================

/// Split a comma-joined attribute value into individual tokens, enforcing the
/// LOCKED rules from plan §3:
///
/// - Empty token (`"WL-04,,WL-05"`) → `compile_error!`.
/// - Trailing comma (`"WL-04,"`) → `compile_error!`.
/// - Inner whitespace (`"WL-04 , WL-05"`) is trimmed silently.
///
/// Spans are derived from the input `LitStr`'s own span so the diagnostic
/// caret lands on the offending literal (best-effort within stable proc-macro;
/// per-substring spans are not portable across rustc versions).
fn split_csv(lit: &LitStr) -> Result<Vec<String>, syn::Error> {
    let raw = lit.value();
    if raw.trim_end().ends_with(',') {
        return Err(syn::Error::new(
            lit.span(),
            format!(
                "trailing comma in value `{raw}` is not allowed (plan §3 LOCKED)"
            ),
        ));
    }
    let mut out = Vec::new();
    for tok in raw.split(',') {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            return Err(syn::Error::new(
                lit.span(),
                format!(
                    "empty token in value `{raw}` (consecutive or leading commas not allowed; plan §3 LOCKED)"
                ),
            ));
        }
        out.push(trimmed.to_string());
    }
    Ok(out)
}

fn check_enum(
    key: &str,
    values: &[String],
    allowed: &[String],
    span: Span,
) -> Result<(), syn::Error> {
    for v in values {
        if !allowed.iter().any(|a| a == v) {
            return Err(syn::Error::new(
                span,
                format!(
                    "`{key}=\"{v}\"` is not in the allowed set; permitted values per marker vocabulary (test-markers-schema): {}",
                    allowed.join(", ")
                ),
            ));
        }
    }
    Ok(())
}

// =============================================================================
// Emission helper: turn `Vec<String>` into `&'static [&'static str]` literal.
// =============================================================================

fn slice_lit(values: &[String]) -> proc_macro2::TokenStream {
    let items = values.iter().map(|v| quote! { #v });
    quote! { &[ #( #items ),* ] }
}

// =============================================================================
// Proc-macro entry point
// =============================================================================

/// `#[laiath_test(wl="WL-04", suite="CI", tier="T2", status="active",
/// needs_gpu="no", ...)]`
///
/// Validates each key against the marker vocabulary YAML at compile time and
/// emits a sibling `static __LAIATH_META_<krate>_<fn>_S<seq>` linked into
/// `laiath_test_meta::LINKME_REGISTRY`. Does not emit `#[test]`; the caller
/// retains their `#[test]` / `#[tokio::test]` attribute.
#[proc_macro_attribute]
pub fn laiath_test(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr as Args);
    let item_ts: proc_macro2::TokenStream = item.into();

    match expand(args, item_ts) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

/// Locate the `fn <ident>` token pair and return the ident.
///
/// Hand-rolled scan: avoids depending on syn's `full` feature (saves ~2 s of
/// proc-macro cold build per plan §7 / D16). Cfg attrs etc. are not parsed —
/// they pass through verbatim in the emitted token stream.
fn find_fn_ident(ts: &proc_macro2::TokenStream) -> Option<proc_macro2::Ident> {
    use proc_macro2::TokenTree;
    let mut prev_was_fn = false;
    for tt in ts.clone().into_iter() {
        match tt {
            TokenTree::Ident(id) => {
                if prev_was_fn {
                    return Some(id);
                }
                prev_was_fn = id == "fn";
            }
            TokenTree::Group(g) => {
                // Recurse into groups (e.g. attribute brackets) but reset the
                // adjacency tracker — `fn` followed by a group is not a fn
                // signature.
                if let Some(found) = find_fn_ident(&g.stream()) {
                    // Only accept if outer scan had not already locked onto
                    // `fn`; group contents aren't the fn name we want.
                    if prev_was_fn {
                        return Some(found);
                    }
                }
                prev_was_fn = false;
            }
            _ => prev_was_fn = false,
        }
    }
    None
}

fn expand(args: Args, item_ts: proc_macro2::TokenStream) -> Result<proc_macro2::TokenStream, syn::Error> {
    let schema = schema();

    // Collect raw values keyed by attribute name, retaining the LitStr for span.
    let mut raw: BTreeMap<String, (LitStr, Vec<String>)> = BTreeMap::new();
    for kv in &args.pairs {
        let key_str = kv.key.to_string();
        let key_clean = key_str.strip_prefix("r#").unwrap_or(&key_str).to_string();

        let spec = match schema.markers.get(&key_clean) {
            Some(s) => s,
            None => {
                return Err(syn::Error::new(
                    kv.key.span(),
                    format!(
                        "unknown `#[laiath_test]` key `{key_clean}`; allowed keys: {}",
                        schema.markers.keys().cloned().collect::<Vec<_>>().join(", ")
                    ),
                ));
            }
        };

        let values = match spec.ty.as_str() {
            "enum" => {
                let v = kv.value.value();
                if v.contains(',') {
                    return Err(syn::Error::new(
                        kv.value.span(),
                        format!(
                            "`{key_clean}` is type=enum (single value); got comma-joined `{v}`"
                        ),
                    ));
                }
                vec![v]
            }
            "enum-list" => split_csv(&kv.value)?,
            "free-text" => vec![kv.value.value()],
            other => {
                return Err(syn::Error::new(
                    kv.key.span(),
                    format!("internal: unknown marker type `{other}` in YAML schema for key `{key_clean}`"),
                ));
            }
        };

        if matches!(spec.ty.as_str(), "enum" | "enum-list") {
            check_enum(&key_clean, &values, &spec.values, kv.value.span())?;
        }

        if raw.insert(key_clean.clone(), (kv.value.clone(), values)).is_some() {
            return Err(syn::Error::new(
                kv.key.span(),
                format!("duplicate key `{key_clean}` in `#[laiath_test(...)]`"),
            ));
        }
    }

    // Required-marker check, with the default-T2 carve-out for `tier`.
    for (k, spec) in &schema.markers {
        if spec.required && !raw.contains_key(k) && k != "tier" {
            return Err(syn::Error::new(
                Span::call_site(),
                format!("`#[laiath_test]` missing required key `{k}` (per marker vocabulary test-markers-schema)"),
            ));
        }
    }

    // Resolve fields with defaults.
    let take_list = |k: &str| -> Vec<String> {
        raw.get(k).map(|(_, v)| v.clone()).unwrap_or_default()
    };
    let take_one = |k: &str, default: &str| -> String {
        raw.get(k)
            .map(|(_, v)| v.first().cloned().unwrap_or_default())
            .unwrap_or_else(|| default.to_string())
    };

    let wl = take_list("wl");
    let suite = take_list("suite");
    let (tier, tier_explicit) = match raw.get("tier") {
        Some((_, v)) => (v.first().cloned().unwrap_or_else(|| "T2".to_string()), true),
        None => ("T2".to_string(), false),
    };
    let status = take_one("status", "");
    let needs_gpu = take_one("needs_gpu", "");
    let model = take_list("model");
    let feature = take_list("feature");

    // -------------------------------------------------------------------
    // Cross-axis semantic validation (ADR-4 / ADR-5 / `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §2.5).
    // Spec source: .laiath/tasks/04-29-k082-marker-semantics-review/
    //              synthesis-plan.md §7 ADR-4 & ADR-5.
    // -------------------------------------------------------------------

    // Rule 2 — meta-values (`model-agnostic`, `server-bound`) are each mutually
    // exclusive with specific model names AND mutually exclusive with each other.
    // `server-bound` introduced in `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` R2 follow-ups (see ADR-K082-server-bound).
    if let Some((lit, _)) = raw.get("model") {
        let meta_values = ["model-agnostic", "server-bound"];
        let has_meta = model.iter().any(|m| meta_values.contains(&m.as_str()));
        let has_specific = model.iter().any(|m| !meta_values.contains(&m.as_str()));
        let has_agnostic = model.iter().any(|m| m == "model-agnostic");
        let has_server_bound = model.iter().any(|m| m == "server-bound");
        if has_meta && has_specific {
            return Err(syn::Error::new(
                lit.span(),
                "`model=\"model-agnostic\"` and `model=\"server-bound\"` are each mutually \
                 exclusive with specific model names; pick one path (ADR-4 §7; \
                 `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` R2 follow-ups for `server-bound`)",
            ));
        }
        if has_agnostic && has_server_bound {
            return Err(syn::Error::new(
                lit.span(),
                "`model=\"model-agnostic\"` and `model=\"server-bound\"` are mutually \
                 exclusive meta-values; pick one (`laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` R2 follow-ups)",
            ));
        }
    }

    // Rule 3 — Tier→model implication (ADR-4).
    // Strict by default after `04-29-wl-retag-stage1` Stage-1 closure
    // (synthesis-plan §7 ADR-1, §8 A9). Set `LAIATH_MARKER_STRICT=0` to
    // temporarily disable while remediating future mistags. Rules 1+2 stay
    // unconditional because they are pure-syntax checks.
    if tier_explicit
        && std::env::var("LAIATH_MARKER_STRICT").ok().as_deref() != Some("0")
    {
        if let Some((lit, _)) = raw.get("model") {
            match tier.as_str() {
                "T1" => {
                    if model.len() != 1 || model.first().map(|s| s.as_str()) != Some("model-agnostic") {
                        return Err(syn::Error::new(
                            lit.span(),
                            "T1 tests must be `model=\"model-agnostic\"` (single value) per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P6 (ADR-4)",
                        ));
                    }
                }
                "T3" => {
                    if needs_gpu == "inference"
                        && model.iter().any(|m| m == "model-agnostic" || m == "server-bound")
                    {
                        return Err(syn::Error::new(
                            lit.span(),
                            "T3 inference tests cannot be `model=\"model-agnostic\"` or \
                             `model=\"server-bound\"` — they load a specific GGUF (ADR-4; \
                             `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` R2 follow-ups for `server-bound`)",
                        ));
                    }
                }
                _ => {}
            }
        }
    }

    // Rule 4 — ADR-5 gate: wl="ALL" ∧ feature="none"
    // rejected unless tier="T1" ∧ needs_gpu="no".
    // Strict by default after `04-29-wl-retag-stage1` Stage-1 closure
    // (synthesis-plan §7 ADR-5, §8 A9). Set `LAIATH_MARKER_STRICT=0` to
    // temporarily disable while triaging future regressions.
    {
        let wl_is_all = wl.len() == 1 && wl.first().map(|s| s.as_str()) == Some("ALL");
        let feature_is_none =
            feature.is_empty() || (feature.len() == 1 && feature.first().map(|s| s.as_str()) == Some("none"));
        let exempt = tier == "T1" && needs_gpu == "no";
        if wl_is_all && feature_is_none && !exempt {
            let strict = std::env::var("LAIATH_MARKER_STRICT").ok().as_deref() != Some("0");
            if strict {
                let span = raw
                    .get("wl")
                    .map(|(l, _)| l.span())
                    .unwrap_or_else(Span::call_site);
                return Err(syn::Error::new(
                    span,
                    "ADR-5: `wl=\"ALL\"` ∧ `feature=\"none\"` is only allowed for \
                     `tier=\"T1\"` ∧ `needs_gpu=\"no\"` tests; re-tag with a specific WL \
                     and/or feature (synthesis-plan §7 ADR-5)",
                ));
            }
            // else: silent pending Stage-1 remediation. (compile_warning! is
            // not stable; we intentionally skip the diagnostic here.)
        }
    }
    let exe = take_one("exe", "none");
    let api = take_one("api", "none");
    let judgment = take_one("judgment", "");

    // Identity fields. `proc_macro::Span::line()` / `source_file()` are
    // unstable on rustc 1.95.0, so we (a) put `::core::file!()` /
    // `::core::line!()` into the emitted static (they expand at the static's
    // own site, immediately adjacent to the fn) and (b) disambiguate the
    // static identifier via a per-compile-process counter. The plan's
    // `_L<line>` suffix is realised here as `_L<seq>` — a monotonic seq is a
    // strict superset of "unique per (fn_name, line)" within a single
    // proc-macro server lifetime, which is the only collision domain that
    // matters for symbol naming.
    let fn_ident = find_fn_ident(&item_ts).ok_or_else(|| {
        syn::Error::new(
            Span::call_site(),
            "`#[laiath_test]` must be applied to a `fn` item",
        )
    })?;
    let fn_name = fn_ident.to_string();

    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);

    // Disambiguator includes the consuming crate name (sanitized) so symbols
    // are unique per (crate, fn-name, seq). Combined with `#[cfg(test)]
    // mod tests { ... }` scoping and Rust's intra-module hard-error on
    // duplicate fn names, this eliminates cross-rustc-session collision risk
    // (red-team HIGH #1: per-process AtomicU64 seq order can differ between
    // `cargo check` and `cargo test`).
    let krate = std::env::var("CARGO_PKG_NAME").unwrap_or_default();
    let krate_sanitized = krate.replace('-', "_");
    let static_ident = syn::Ident::new(
        &format!("__LAIATH_META_{krate_sanitized}_{fn_name}_S{seq}"),
        Span::call_site(),
    );

    let wl_lit = slice_lit(&wl);
    let suite_lit = slice_lit(&suite);
    let model_lit = slice_lit(&model);
    let feature_lit = slice_lit(&feature);

    // The emitted static is gated by `#[cfg(test)]` so it only links into
    // the registry for `cargo test` invocations, not release builds. Cfg
    // attributes the user attached to the fn (e.g. `#[cfg(feature = "...")]`)
    // are preserved on the fn itself via the verbatim `#item_ts` emit; if a
    // future need arises to mirror them onto the static, the syn `full`
    // feature can be enabled then.

    let expanded = quote! {
        #item_ts

        #[cfg(test)]
        #[allow(non_upper_case_globals)]
        #[doc(hidden)]
        #[::linkme::distributed_slice(::laiath_test_meta::LINKME_REGISTRY)]
        static #static_ident: ::laiath_test_meta::TestMeta =
            ::laiath_test_meta::TestMeta {
                krate:         #krate,
                module_path:   ::core::module_path!(),
                fn_name:       #fn_name,
                file:          ::core::file!(),
                line:          ::core::line!(),
                wl:            #wl_lit,
                suite:         #suite_lit,
                tier:          #tier,
                tier_explicit: #tier_explicit,
                status:        #status,
                needs_gpu:     #needs_gpu,
                model:         #model_lit,
                feature:       #feature_lit,
                exe:           #exe,
                api:           #api,
                judgment:      #judgment,
            };
    };

    Ok(expanded)
}
