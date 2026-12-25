// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Pure, sycl-free policy for the SSD/host MoE expert offload default.
//!
//! One function ([`resolve_offload`]) decides offload / SMOE substitution /
//! prefill arena from (request, platform, weights-fit, `LAIATH_SMOE_ENABLE`,
//! `LAIATH_SMOE_PREFILL_ARENA`); offload turns on for an explicit request, or by
//! default on a discrete GPU when the weights do not fit (`no_fit`). The engine
//! computes `weights_fit` for qwen4exp only and every other arch passes `true`,
//! so outside qwen4exp offload stays explicit-only. The
//! engine installs the decision once (see
//! `expert_ssd_store::install_offload_decision`); the three legacy getters
//! (`moe_ssd_enabled`, `smoe_enabled`, `prefill_arena_enabled`) read it.
//! Task `10-16-dgpu-smoe-default`, plan §2.1.

use std::sync::OnceLock;

/// `LAIATH_MOE_SSD_ENABLE` tri-state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffloadRequest {
    On,
    Off,
    Default,
}

/// "1" -> On; unset | "" -> Default (offload stays off); anything else -> Off.
pub fn parse_offload_request(raw: Option<&str>) -> OffloadRequest {
    match raw {
        Some("1") => OffloadRequest::On,
        None | Some("") => OffloadRequest::Default,
        Some(_) => OffloadRequest::Off,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffloadInputs {
    pub request: OffloadRequest,
    /// `gpu.platform_kind() == DiscreteVRAM`.
    pub discrete: bool,
    /// Weights + KV headroom fit the device memory (the engine computes this for qwen4exp; other arches pass `true`).
    pub weights_fit: bool,
    /// `LAIATH_SMOE_ENABLE` raw.
    pub smoe_env: Option<String>,
    /// `LAIATH_SMOE_PREFILL_ARENA` raw.
    pub arena_env: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OffloadDecision {
    pub offload: bool,
    pub substitution: bool,
    pub prefill_arena: bool,
    /// Legacy host top-16 substitution gate, base `== "1"` semantics; not
    /// printed, not in metrics.
    pub legacy_substitution: bool,
    /// `explicit` | `default-dGPU` | `default-iGPU`.
    pub source: &'static str,
    /// `explicit` | `not_requested` | `no_fit`.
    pub reason: &'static str,
}

fn env_is_one(v: &Option<String>) -> bool {
    v.as_deref() == Some("1")
}

fn env_is_not_zero(v: &Option<String>) -> bool {
    v.as_deref() != Some("0")
}

/// Pure, total, deterministic. Offload turns on for an explicit request, or by
/// default on a discrete GPU when the weights do not fit. The engine computes
/// `weights_fit` for qwen4exp only and every other arch passes `true`, so
/// outside qwen4exp offload stays explicit-only.
pub fn resolve_offload(i: &OffloadInputs) -> OffloadDecision {
    let (offload, source, reason): (bool, &'static str, &'static str) = match i.request {
        OffloadRequest::On => (true, "explicit", "explicit"),
        OffloadRequest::Off => (false, "explicit", "explicit"),
        OffloadRequest::Default if i.discrete && !i.weights_fit => (true, "default-dGPU", "no_fit"),
        OffloadRequest::Default => (
            false,
            if i.discrete { "default-dGPU" } else { "default-iGPU" },
            "not_requested",
        ),
    };
    let (substitution, prefill_arena) = if i.discrete {
        (
            offload && env_is_not_zero(&i.smoe_env),
            offload && env_is_not_zero(&i.arena_env),
        )
    } else {
        (env_is_one(&i.smoe_env), env_is_one(&i.arena_env))
    };
    OffloadDecision {
        offload,
        substitution,
        prefill_arena,
        legacy_substitution: env_is_one(&i.smoe_env),
        source,
        reason,
    }
}

/// The single `[smoe] resolved ...` startup line.
pub fn format_resolved_line(d: &OffloadDecision) -> String {
    format!(
        "[smoe] resolved offload={} source={} reason={} substitution={} prefill_arena={}",
        d.offload as u8, d.source, d.reason, d.substitution as u8, d.prefill_arena as u8,
    )
}

/// Metrics view of a decision (`moe_offload` object served by laiath-api,
/// WP-E2). Produced engine-side so it reflects the installed decision, never
/// the api process's own OnceLock copy. Values equal the `[smoe] resolved` line.
pub fn offload_metrics_json(d: &OffloadDecision) -> serde_json::Value {
    serde_json::json!({
        "enabled": d.offload,
        "source": d.source,
        "reason": d.reason,
        "substitution": d.substitution,
        "prefill_arena": d.prefill_arena,
    })
}

/// Today's env semantics (`== "1"` for each of the three flags), used by
/// processes that never install a decision (bench bins, unit tests).
pub fn legacy_decision(ssd: Option<&str>, smoe: Option<&str>, arena: Option<&str>) -> OffloadDecision {
    OffloadDecision {
        offload: ssd == Some("1"),
        substitution: smoe == Some("1"),
        prefill_arena: arena == Some("1"),
        legacy_substitution: smoe == Some("1"),
        source: "legacy-env",
        reason: "legacy",
    }
}

/// Install `d` into `cell`: Ok if unset or equal to the installed value, Err
/// if a different value was already installed (or legacy-initialised).
pub fn install_into(cell: &OnceLock<OffloadDecision>, d: OffloadDecision) -> anyhow::Result<()> {
    if cell.set(d).is_ok() {
        return Ok(());
    }
    let Some(cur) = cell.get() else {
        anyhow::bail!("offload decision cell neither settable nor initialised");
    };
    if *cur == d {
        Ok(())
    } else {
        anyhow::bail!("offload decision already installed with a different value: {cur:?} vs {d:?}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> OffloadInputs {
        OffloadInputs {
            request: OffloadRequest::On,
            discrete: true,
            weights_fit: true,
            smoe_env: None,
            arena_env: None,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe,moe-ssd-offload,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parse_request_tristate() {
        assert_eq!(parse_offload_request(None), OffloadRequest::Default);
        assert_eq!(parse_offload_request(Some("")), OffloadRequest::Default);
        assert_eq!(parse_offload_request(Some("auto")), OffloadRequest::Off);
        assert_eq!(parse_offload_request(Some("1")), OffloadRequest::On);
        assert_eq!(parse_offload_request(Some("0")), OffloadRequest::Off);
        assert_eq!(parse_offload_request(Some("true")), OffloadRequest::Off);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe,moe-ssd-offload,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolve_offload_matrix() {
        // (name, inputs, offload, substitution, arena, source, reason)
        type Row = (&'static str, OffloadInputs, bool, bool, bool, &'static str, &'static str);
        let mut rows: Vec<Row> = Vec::new();
        let m = |f: &dyn Fn(&mut OffloadInputs)| {
            let mut i = base();
            f(&mut i);
            i
        };
        let e = "explicit";
        rows.push(("explicit_on", base(), true, true, true, e, e));
        rows.push(("explicit_off", m(&|i| i.request = OffloadRequest::Off), false, false, false, e, e));
        rows.push((
            "dgpu_unset_off",
            m(&|i| i.request = OffloadRequest::Default),
            false, false, false, "default-dGPU", "not_requested",
        ));
        rows.push((
            "igpu_unset_off",
            m(&|i| {
                i.request = OffloadRequest::Default;
                i.discrete = false;
            }),
            false, false, false, "default-iGPU", "not_requested",
        ));
        rows.push((
            "auto_string_is_off",
            m(&|i| i.request = parse_offload_request(Some("auto"))),
            false, false, false, e, e,
        ));
        rows.push(("dgpu_explicit_smoe_env0", m(&|i| i.smoe_env = Some("0".into())), true, false, true, e, e));
        rows.push(("dgpu_explicit_arena_env0", m(&|i| i.arena_env = Some("0".into())), true, true, false, e, e));
        rows.push((
            "dgpu_unset_smoe_env1_no_subst",
            m(&|i| {
                i.request = OffloadRequest::Default;
                i.smoe_env = Some("1".into());
            }),
            false, false, false, "default-dGPU", "not_requested",
        ));
        rows.push((
            "igpu_unset_smoe_env1",
            m(&|i| {
                i.request = OffloadRequest::Default;
                i.discrete = false;
                i.smoe_env = Some("1".into());
            }),
            false, true, false, "default-iGPU", "not_requested",
        ));
        rows.push(("igpu_explicit_on_env_unset_no_subst", m(&|i| i.discrete = false), true, false, false, e, e));
        rows.push((
            "igpu_explicit_on_arena_env",
            m(&|i| {
                i.discrete = false;
                i.smoe_env = Some("1".into());
                i.arena_env = Some("1".into());
            }),
            true, true, true, e, e,
        ));

        for (name, inp, off, sub, arena, src, reason) in rows {
            let d = resolve_offload(&inp);
            let want = OffloadDecision {
                offload: off,
                substitution: sub,
                prefill_arena: arena,
                legacy_substitution: inp.smoe_env.as_deref() == Some("1"),
                source: src,
                reason,
            };
            assert_eq!(d, want, "row {name}");
            // total + deterministic
            assert_eq!(resolve_offload(&inp), d, "row {name} deterministic");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe,moe-ssd-offload,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn metrics_json_carries_decision_fields() {
        let d = resolve_offload(&base());
        let j = offload_metrics_json(&d);
        assert_eq!(j["enabled"], d.offload);
        assert_eq!(j["source"], d.source);
        assert_eq!(j["reason"], d.reason);
        assert_eq!(j["substitution"], d.substitution);
        assert_eq!(j["prefill_arena"], d.prefill_arena);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe,moe-ssd-offload,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn install_conflict_errs() {
        let cell: OnceLock<OffloadDecision> = OnceLock::new();
        let a = resolve_offload(&base());
        let mut off = base();
        off.request = OffloadRequest::Off;
        let b = resolve_offload(&off);
        assert!(install_into(&cell, a).is_ok());
        assert!(install_into(&cell, a).is_ok(), "equal re-install is Ok");
        assert!(install_into(&cell, b).is_err(), "differing install is Err");
        assert_eq!(cell.get(), Some(&a), "first value is kept");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe,moe-ssd-offload,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn install_after_legacy_init_conflicts_unless_equal() {
        let cell: OnceLock<OffloadDecision> = OnceLock::new();
        let legacy = *cell.get_or_init(|| legacy_decision(None, None, None));
        assert!(!legacy.offload);
        let mut on = base();
        on.request = OffloadRequest::On;
        assert!(install_into(&cell, resolve_offload(&on)).is_err());
        assert!(install_into(&cell, legacy).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe,moe-ssd-offload,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn legacy_fallback_matches_env() {
        // today: each flag is on iff the env value is exactly "1".
        for ssd in [None, Some(""), Some("0"), Some("1"), Some("auto"), Some("true")] {
            for smoe in [None, Some("0"), Some("1"), Some("true")] {
                for arena in [None, Some("0"), Some("1"), Some("yes")] {
                    let d = legacy_decision(ssd, smoe, arena);
                    assert_eq!(d.offload, ssd == Some("1"), "ssd={ssd:?}");
                    assert_eq!(d.substitution, smoe == Some("1"), "smoe={smoe:?}");
                    assert_eq!(d.legacy_substitution, smoe == Some("1"), "smoe={smoe:?}");
                    assert_eq!(d.prefill_arena, arena == Some("1"), "arena={arena:?}");
                }
            }
        }
        // an uninstalled process reads the legacy value through the cell
        let cell: OnceLock<OffloadDecision> = OnceLock::new();
        let d = *cell.get_or_init(|| legacy_decision(Some("1"), None, Some("1")));
        assert!(d.offload && !d.substitution && d.prefill_arena);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M7-ssd-moe,moe-ssd-offload,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn legacy_smoe_gate_base_semantics() {
        use super::super::expert_table::{smoe_substitution_active, table_smoe_substitution_active};
        for discrete in [true, false] {
            for request in [OffloadRequest::On, OffloadRequest::Off, OffloadRequest::Default] {
                for smoe in [None, Some("0"), Some("1"), Some("true")] {
                    let d = resolve_offload(&OffloadInputs {
                        request,
                        discrete,
                        weights_fit: true,
                        smoe_env: smoe.map(String::from),
                        arena_env: None,
                    });
                    assert_eq!(
                        d.legacy_substitution,
                        smoe == Some("1"),
                        "discrete={discrete} request={request:?} smoe={smoe:?}"
                    );
                }
            }
        }
        let row = |smoe: Option<&str>| {
            resolve_offload(&OffloadInputs {
                request: OffloadRequest::On,
                discrete: true,
                weights_fit: true,
                smoe_env: smoe.map(String::from),
                arena_env: None,
            })
        };
        // dgpu_env_only_table_off: device default-on, legacy host branch stays off.
        let d = row(None);
        assert!(!smoe_substitution_active(d.legacy_substitution, false));
        assert!(table_smoe_substitution_active(d.substitution, true, true));
        assert!(d.substitution);
        // dgpu_cli_enable_table_off: --ssd-moe-enable wrote LAIATH_SMOE_ENABLE=1.
        let d = row(Some("1"));
        assert!(smoe_substitution_active(d.legacy_substitution, false));
        // dgpu_nosub
        let d = row(Some("0"));
        assert!(!d.legacy_substitution && !d.substitution);
        // single source through install_into
        let cell: OnceLock<OffloadDecision> = OnceLock::new();
        assert!(install_into(&cell, row(None)).is_ok());
        assert!(!cell.get().unwrap().legacy_substitution);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn default_no_fit_offloads_on_dgpu() {
        let mk = |request, discrete, weights_fit| {
            resolve_offload(&OffloadInputs { request, discrete, weights_fit, smoe_env: None, arena_env: None })
        };
        let d = mk(OffloadRequest::Default, true, false);
        assert!(d.offload && d.source == "default-dGPU" && d.reason == "no_fit");
        let d = mk(OffloadRequest::Default, true, true);
        assert!(!d.offload && d.reason == "not_requested");
        let d = mk(OffloadRequest::Default, false, false);
        assert!(!d.offload && d.source == "default-iGPU" && d.reason == "not_requested");
        for fit in [true, false] {
            let on = mk(OffloadRequest::On, true, fit);
            assert!(on.offload && on.source == "explicit" && on.reason == "explicit");
            let off = mk(OffloadRequest::Off, true, fit);
            assert!(!off.offload && off.source == "explicit" && off.reason == "explicit");
        }
        assert_eq!(
            format_resolved_line(&mk(OffloadRequest::Default, true, false)),
            "[smoe] resolved offload=1 source=default-dGPU reason=no_fit substitution=1 prefill_arena=1"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload,smoe-substitution", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolved_line_format() {
        let l = format_resolved_line(&resolve_offload(&base()));
        assert_eq!(
            l,
            "[smoe] resolved offload=1 source=explicit reason=explicit substitution=1 prefill_arena=1"
        );
        let mut i = base();
        i.request = OffloadRequest::Default;
        assert_eq!(
            format_resolved_line(&resolve_offload(&i)),
            "[smoe] resolved offload=0 source=default-dGPU reason=not_requested substitution=0 prefill_arena=0"
        );
    }
}
