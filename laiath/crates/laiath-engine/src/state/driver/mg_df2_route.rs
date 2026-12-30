// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Route decision of the solo DFlash2 speculative decode of a muse-glimmer target.
//!
//! A child module of `state.rs` `mod driver` (precedent: `q4m_df2_round.rs`, `df2_route_reason`). The decision is pure
//! so a table test pins every reason and the order. One `MG-SPEC-ROUTE` line per request names the result.
//!
//! Also holds the mid-request action for a round error (a declined verify continues the request on the
//! single-token decode, any other error fails it) and the tap-capture guard wrapper of the muse prefill arm.

/// Inputs of the route decision of one muse-glimmer request on a server that loaded the DFlash2 drafter.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MgRouteIn {
    /// The request opted out of speculative decode (`disable_mtp`).
    pub disable_mtp: bool,
    pub needs_grammar: bool,
    /// Images or video attached (the muse prefill functions take none).
    pub images: bool,
    /// [`mg_greedy`]; the verify is greedy-only.
    pub greedy: bool,
    pub logprobs: bool,
    /// `crate::dropkv_gate::dflash2_force_scheduler(env, radix_active, dropkv_on, priority)` as admission computes it.
    pub scheduler: bool,
    /// `max_concurrent > 1` or another request is active (see [`mg_concurrent`]).
    pub concurrent: bool,
    /// No drafter scratch slot is free.
    pub pool_full: bool,
}

/// `None` = the request takes the solo spec route (`route=spec reason=ok`); `Some(reason)` = the AR arm with that
/// `reason=` of the `MG-SPEC-ROUTE` line. Order: `disable_mtp`, `grammar`, `images`, `sampling`, `logprobs`,
/// `scheduler`, `concurrent`, `pool_full`.
pub(crate) fn mg_df2_route_reason(i: &MgRouteIn) -> Option<&'static str> {
    if i.disable_mtp {
        return Some("disable_mtp");
    }
    if i.needs_grammar {
        return Some("grammar");
    }
    if i.images {
        return Some("images");
    }
    if !i.greedy {
        return Some("sampling");
    }
    if i.logprobs {
        return Some("logprobs");
    }
    if i.scheduler {
        return Some("scheduler");
    }
    if i.concurrent {
        return Some("concurrent");
    }
    if i.pool_full {
        return Some("pool_full");
    }
    None
}

/// The `greedy` input: the verify is greedy-only. AR takes the TopP path when `temperature > 0` and applies the two
/// penalties there before top-k (`laiath-sampling/src/lib.rs` `apply_penalties`, `Sampling::from_request` in
/// `state.rs`), so `top_k == 1` is greedy only without a presence or frequency penalty.
pub(crate) fn mg_greedy(temperature: f32, top_k: u32, presence_penalty: f32, frequency_penalty: f32) -> bool {
    temperature <= 0.0 || (top_k == 1 && presence_penalty == 0.0 && frequency_penalty == 0.0)
}

/// The `concurrent` input: a server that admits more than one request, or another request already active.
pub(crate) fn mg_concurrent(max_concurrent: usize, active: usize) -> bool {
    max_concurrent > 1 || active > 0
}

/// What the speculative driver does with an error of its round loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MgRoundErrAction {
    /// A verify declined (nothing committed by that round): the request continues on the single-token decode.
    ContinueAr,
    /// Any other error ends the request with finish reason Error.
    Fail,
}

pub(crate) fn mg_round_error_action(declined: bool) -> MgRoundErrAction {
    if declined {
        MgRoundErrAction::ContinueAr
    } else {
        MgRoundErrAction::Fail
    }
}

/// Runs a muse prefill chunk with the tap-capture target (already installed by the caller) held by a guard, so an
/// error exit clears the target as every other exit does.
pub(crate) fn mg_prefill_guarded<T>(run: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
    let _taps = laiath_engine_base::spec_decode::dflash2::ExtractLayersGuard::armed();
    run()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Route table: every reason, the order, and `None` only for the all-clear row. The `scheduler` input comes from
    /// `dflash2_force_scheduler` for each force input alone (env, radix, dropkv, priority). Positive control: a
    /// predicate that ignores one flag routes that row to spec and fails the row's assertion.
    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn mg_df2_route_reason_table() {
        let ok = MgRouteIn {
            disable_mtp: false,
            needs_grammar: false,
            images: false,
            greedy: true,
            logprobs: false,
            scheduler: false,
            concurrent: false,
            pool_full: false,
        };
        assert_eq!(mg_df2_route_reason(&ok), None, "all-clear row takes the spec route");

        let table: Vec<(MgRouteIn, &str)> = vec![
            (MgRouteIn { disable_mtp: true, ..ok }, "disable_mtp"),
            (MgRouteIn { needs_grammar: true, ..ok }, "grammar"),
            (MgRouteIn { images: true, ..ok }, "images"),
            (MgRouteIn { greedy: false, ..ok }, "sampling"),
            (MgRouteIn { logprobs: true, ..ok }, "logprobs"),
            (MgRouteIn { scheduler: true, ..ok }, "scheduler"),
            (MgRouteIn { concurrent: true, ..ok }, "concurrent"),
            (MgRouteIn { pool_full: true, ..ok }, "pool_full"),
        ];
        for (i, want) in &table {
            assert_eq!(mg_df2_route_reason(i), Some(*want));
        }

        // Order: each reason wins over every later one.
        let all = MgRouteIn {
            disable_mtp: true,
            needs_grammar: true,
            images: true,
            greedy: false,
            logprobs: true,
            scheduler: true,
            concurrent: true,
            pool_full: true,
        };
        let mut cur = all;
        for want in ["disable_mtp", "grammar", "images", "sampling", "logprobs", "scheduler", "concurrent", "pool_full"] {
            assert_eq!(mg_df2_route_reason(&cur), Some(want), "order at {want}");
            match want {
                "disable_mtp" => cur.disable_mtp = false,
                "grammar" => cur.needs_grammar = false,
                "images" => cur.images = false,
                "sampling" => cur.greedy = true,
                "logprobs" => cur.logprobs = false,
                "scheduler" => cur.scheduler = false,
                "concurrent" => cur.concurrent = false,
                _ => cur.pool_full = false,
            }
        }
        assert_eq!(mg_df2_route_reason(&cur), None);

        // Greedy by temperature 0, by top_k 1 without penalties; penalties are ignored by greedy AR.
        let rows: [(f32, u32, f32, f32, Option<&str>); 6] = [
            (0.0, 0, 0.0, 0.0, None),
            (0.7, 1, 0.0, 0.0, None),
            (0.7, 40, 0.0, 0.0, Some("sampling")),
            (0.7, 1, 0.5, 0.0, Some("sampling")),
            (0.7, 1, 0.0, 0.5, Some("sampling")),
            (0.0, 0, 0.5, 0.5, None),
        ];
        for (t, k, pp, fp, want) in rows {
            assert_eq!(
                mg_df2_route_reason(&MgRouteIn { greedy: mg_greedy(t, k, pp, fp), ..ok }),
                want,
                "row t={t} top_k={k} presence={pp} frequency={fp}"
            );
        }

        // `scheduler`: each force input alone through the admission's function, all else spec-eligible.
        let force = crate::dropkv_gate::dflash2_force_scheduler;
        assert!(!force(None, false, false, false));
        let cases = [
            ("env", force(Some("1"), false, false, false)),
            ("radix", force(None, true, false, false)),
            ("dropkv", force(None, false, true, false)),
            ("priority", force(None, false, false, true)),
        ];
        for (name, sched) in cases {
            assert!(sched, "force input {name} alone sets the scheduler input");
            assert_eq!(
                mg_df2_route_reason(&MgRouteIn { scheduler: sched, ..ok }),
                Some("scheduler"),
                "force input {name}"
            );
        }

        // `concurrent`: max_concurrent 2, or one other active request.
        assert!(mg_concurrent(2, 0));
        assert!(mg_concurrent(1, 1));
        assert!(!mg_concurrent(1, 0));
        assert_eq!(mg_df2_route_reason(&MgRouteIn { concurrent: mg_concurrent(2, 0), ..ok }), Some("concurrent"));
        assert_eq!(mg_df2_route_reason(&MgRouteIn { concurrent: mg_concurrent(1, 1), ..ok }), Some("concurrent"));
    }

    /// A prefill closure that returns Err while the tap target is installed leaves no target behind.
    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn mg_prefill_error_clears_extract() {
        use laiath_engine_base::model::forward::qwen::phase_state::{clear_extract_layers, set_extract_layers_gpu_bf16};
        use laiath_engine_base::spec_decode::dflash2::extract_layers_installed;
        clear_extract_layers();
        // The pointer is never dereferenced: only the install flag is observed.
        set_extract_layers_gpu_bf16(&[1, 2, 3], std::ptr::null_mut(), 0);
        assert!(extract_layers_installed(), "positive control: the target is installed");
        let r: anyhow::Result<()> = mg_prefill_guarded(|| {
            assert!(extract_layers_installed(), "installed while the prefill runs");
            Err(anyhow::anyhow!("prefill failed"))
        });
        assert!(r.is_err());
        assert!(!extract_layers_installed(), "an error exit clears the capture target");
    }

    /// A declined verify continues on AR; every other error fails the request.
    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="M5-spec-decode", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn mg_round_error_action_table() {
        assert_eq!(mg_round_error_action(true), MgRoundErrAction::ContinueAr);
        assert_eq!(mg_round_error_action(false), MgRoundErrAction::Fail);
        let other = anyhow::anyhow!("device fault");
        assert_eq!(
            mg_round_error_action(laiath_engine_base::spec_decode::dflash2::mg_is_verify_declined(&other).is_some()),
            MgRoundErrAction::Fail
        );
    }
}
