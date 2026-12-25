// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Shared per-arch default-thinking policy (D2, enable-thinking HLD).
//!
//! Both the OpenAI (`chat_completions`) and Anthropic (`messages`) handlers
//! need the exact same "no explicit client intent → arch-gated default"
//! behaviour, so the pure `(env, arch) -> Option<Thinking>` decision lives
//! here once rather than being copy-pasted (and risking drift) across the
//! two wire surfaces.

use crate::protocol::openai::schema::Thinking;

/// Per-arch default thinking policy (D2, enable-thinking HLD; flipped by
/// #1402 C3). Reads env `LAIATH_DEFAULT_THINKING` (`on`/`true`/`1` vs
/// `off`/`false`/`0`, case-insensitive). When the env var is UNSET (or an
/// unrecognised non-empty value is given -- see below), this returns `None`
/// rather than a forced `Some(Thinking::On)`: `None` means "omit the
/// `enable_thinking` key from the render context entirely", letting the
/// GGUF chat template's own `{% if enable_thinking is not defined %}`
/// fallback decide, exactly like HF `apply_chat_template`/vLLM/SGLang do
/// when the caller doesn't pass the kwarg. For today's Qwen3.x templates
/// this is behaviour-preserving (their own template default is "on"), but
/// the model's template is now the source of truth, not this policy.
/// An unrecognised NON-EMPTY value (typo, e.g. `disabled`) is treated the
/// same as unset (defer to template) but emits a `tracing::warn!` so the
/// mistake is visible rather than silently swallowed.
/// Gated by `laiath_model::arches::supports_thinking`: non-thinking arches
/// (e.g. Gemma4) get `None` -- no injection, behaviour unchanged.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))] // only the sycl-gated handlers call this
pub(crate) fn default_thinking(arch: &str) -> Option<Thinking> {
    resolve_default_thinking(std::env::var("LAIATH_DEFAULT_THINKING").ok().as_deref(), arch)
}

/// Pure helper behind [`default_thinking`], split out so tests can exercise
/// every `(env, arch)` combination without mutating process-global env vars
/// (avoids the cross-test env-var race a real `std::env::set_var` would
/// introduce under parallel `cargo test`).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))] // only the sycl-gated handlers call this
pub(crate) fn resolve_default_thinking(env_val: Option<&str>, arch: &str) -> Option<Thinking> {
    let supported = laiath_model::arches::supports_thinking(arch);
    // MiniCPM5-2B refuses thinking=on (RV-11) but "off ... unchanged": an env default of off still renders
    // enable_thinking=false there (requirements.md:73); an env default of on yields None (no injected default).
    let off_only = laiath_model::arches::thinking_off_only(arch);
    if !supported && !off_only {
        return None;
    }
    match env_val.map(|s| s.to_ascii_lowercase()) {
        Some(v) if v == "off" || v == "false" || v == "0" => Some(Thinking::Off),
        Some(v) if v == "on" || v == "true" || v == "1" => {
            if supported { Some(Thinking::On) } else { None }
        }
        Some(v) if !v.is_empty() => {
            // Typo/unrecognised non-empty value (e.g. "disabled", "no") --
            // treated the same as unset (defer to the chat template via
            // key-omission) rather than forcing a fixed default, but still
            // warns so the mistake is visible.
            tracing::warn!(
                value = %v,
                "LAIATH_DEFAULT_THINKING: unrecognised value, deferring to chat template default (omitting enable_thinking)"
            );
            None
        }
        _ => None, // unset -> defer to chat template (omit enable_thinking)
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: pure
    // framework-level thinking-default-policy logic with no workload
    // coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption.

    use super::*;

    const THINKING_ARCH: &str = "qwen35moe";
    const NON_THINKING_ARCH: &str = "llama";

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="shared:thinking_policy",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolve_default_thinking_on_for_thinking_arch_variants() {
        for env in [Some("on"), Some("ON"), Some("true"), Some("1")] {
            assert_eq!(
                resolve_default_thinking(env, THINKING_ARCH),
                Some(Thinking::On),
                "env={env:?}"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="shared:thinking_policy",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolve_default_thinking_none_for_unset_or_unrecognised_env_thinking_arch() {
        // #1402 C3: unset (and typo/unrecognised) env now DEFERS to the chat
        // template via key-omission (`None`), rather than forcing ON.
        for env in [None, Some("bogus")] {
            assert_eq!(
                resolve_default_thinking(env, THINKING_ARCH),
                None,
                "env={env:?}"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="shared:thinking_policy",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolve_default_thinking_off_variants() {
        for env in [Some("off"), Some("OFF"), Some("false"), Some("0")] {
            assert_eq!(
                resolve_default_thinking(env, THINKING_ARCH),
                Some(Thinking::Off),
                "env={env:?}"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="shared:thinking_policy",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolve_default_thinking_minicpm5_dense_off_only() {
        let a = laiath_model::arches::MINICPM5_DENSE;
        for env in [Some("off"), Some("false"), Some("0")] {
            assert_eq!(resolve_default_thinking(env, a), Some(Thinking::Off), "env={env:?}");
        }
        for env in [None, Some("on"), Some("1"), Some("bogus")] {
            assert_eq!(resolve_default_thinking(env, a), None, "env={env:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="shared:thinking_policy",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolve_default_thinking_none_for_non_thinking_arch() {
        for env in [None, Some("on"), Some("off")] {
            assert_eq!(
                resolve_default_thinking(env, NON_THINKING_ARCH),
                None,
                "non-thinking arch must never get an injected default; env={env:?}"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="shared:thinking_policy",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_default_policy() {
        assert_eq!(resolve_default_thinking(None, "gemma4"), None);
        assert_eq!(resolve_default_thinking(Some("on"), "gemma4"), Some(Thinking::On));
        assert_eq!(resolve_default_thinking(Some("off"), "gemma4"), Some(Thinking::Off));
    }
}
