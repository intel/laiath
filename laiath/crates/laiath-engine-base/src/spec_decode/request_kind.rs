// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Request-kind gate of the speculative paths: which requests the draft-based drivers do not serve, the
//! `SPEC-ROUTE` line that names an AR-routed request and the `SPEC-DONE` line of a request a path served. Pure host
//! logic (no `sycl` cfg).
//!
//! Reuse before new: `q4m_dflash2_bypass_reason` (`model/mtp_qwen4moe_policy.rs`) was considered as the shared entry
//! and rejected, because it is Qwen4Moe-only and carries two extra terms (`stop_strings`, `eos_mask`). It calls
//! [`request_kind_ar_reason`] for its first two terms.

use crate::model::mtp_qwen4moe_policy::q4m_dflash2_bypass_reason;

/// Speculative path named by the `path=` word of the `SPEC-ROUTE` line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecArPath {
    QwenMtp,
    Gemma4Mtp,
    DFlash2,
    DSpark,
    DSpine,
}

impl SpecArPath {
    /// The `path=<..>` word.
    pub fn as_str(self) -> &'static str {
        match self {
            SpecArPath::QwenMtp => "qwen_mtp",
            SpecArPath::Gemma4Mtp => "gemma4_mtp",
            SpecArPath::DFlash2 => "dflash2",
            SpecArPath::DSpark => "dspark",
            SpecArPath::DSpine => "dspine",
        }
    }
}

/// Why the request's kind keeps it off a speculative path: `sampling` (not greedy) first, then `logprobs`;
/// `None` when neither applies.
pub fn request_kind_ar_reason(greedy: bool, want_logprobs: bool) -> Option<&'static str> {
    if !greedy {
        Some("sampling")
    } else if want_logprobs {
        Some("logprobs")
    } else {
        None
    }
}

/// The reason a `SPEC-ROUTE` line is due: `kind`, only when the path is loaded and nothing but the request kind
/// (`other_ok`) keeps the request off it; else `None` (no line).
pub fn spec_route_line_reason(loaded: bool, other_ok: bool, kind: Option<&'static str>) -> Option<&'static str> {
    if loaded && other_ok {
        kind
    } else {
        None
    }
}

/// The line of a request routed to AR instead of `path`. Test drivers match this text byte for byte.
pub fn spec_route_ar_line(req: &str, path: SpecArPath, reason: &str) -> String {
    format!("SPEC-ROUTE req={req} path={} route=ar reason={reason}", path.as_str())
}

/// Why a DFlash2 target routes the request to AR. A Qwen4Moe target also refuses stop strings and an EOS mask
/// (`q4m_dflash2_bypass_reason`); every other architecture looks at the request kind only.
pub fn dflash2_kind_reason(
    qwen4moe: bool,
    greedy: bool,
    want_logprobs: bool,
    has_stop_strings: bool,
    eos_mask_min: usize,
) -> Option<&'static str> {
    if qwen4moe {
        q4m_dflash2_bypass_reason(greedy, want_logprobs, has_stop_strings, eos_mask_min)
    } else {
        request_kind_ar_reason(greedy, want_logprobs)
    }
}

/// A single-session speculative path, as far as its request-kind gate differs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecSoloPath {
    QwenMtpLegacy,
    Gemma4Standalone,
    DFlash2Qwen35,
    DFlash2Qwen4Moe,
    DSpark,
    DSpine,
}

/// Why a single-session path that serves sampling, logprobs and stop strings still routes the request to AR;
/// `None` = the path serves it. Only a Qwen4Moe DFlash2 target with an EOS mask refuses.
pub fn spec_solo_kind_reason(
    path: SpecSoloPath,
    greedy: bool,
    want_logprobs: bool,
    has_stop_strings: bool,
    eos_mask_min: usize,
) -> Option<&'static str> {
    // Taken so a caller states the whole request kind; no solo path refuses on these.
    let _ = (greedy, want_logprobs, has_stop_strings);
    (path == SpecSoloPath::DFlash2Qwen4Moe && eos_mask_min > 0).then_some("eos_mask")
}

/// The line of a request that `path` served, printed once at its finish. Test drivers match this text byte for byte.
pub fn spec_done_line(
    req: &str,
    path: SpecArPath,
    finish: &str,
    tokens: usize,
    drafted: usize,
    accepted: usize,
) -> String {
    format!(
        "SPEC-DONE req={req} path={} finish={finish} tokens={tokens} drafted={drafted} accepted={accepted}",
        path.as_str()
    )
}

/// The `SPEC-DONE` line of a request a scheduler arm served: [`spec_done_line`] plus the most sessions of any verify
/// call that included the request. Test drivers match this text byte for byte.
pub fn spec_done_line_batch(
    req: &str,
    path: SpecArPath,
    finish: &str,
    tokens: usize,
    drafted: usize,
    accepted: usize,
    batch: usize,
) -> String {
    format!("{} batch={batch}", spec_done_line(req, path, finish, tokens, drafted, accepted))
}

/// Served-kind term of the Qwen MTP scheduler route: a greedy request without logprobs (`kind_none`) always passes,
/// any other kind only when the legacy single-session bypass cannot take it: the scheduler runs more than one session,
/// or priority scheduling is on (the bypass is then skipped for every kind, so without this term a sampled, logprobs
/// or stop-string request would decode as plain AR).
pub fn qwen_mtp_sched_kind_ok(kind_none: bool, multi_session: bool, priority_on: bool) -> bool {
    kind_none || multi_session || priority_on
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn request_kind_table() {
        // (greedy, want_logprobs, reason)
        let rows = [
            (true, false, None),
            (true, true, Some("logprobs")),
            (false, false, Some("sampling")),
            (false, true, Some("sampling")),
        ];
        for (greedy, lp, want) in rows {
            assert_eq!(request_kind_ar_reason(greedy, lp), want, "greedy={greedy} logprobs={lp}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn spec_route_line_format() {
        let rows = [
            (SpecArPath::QwenMtp, "SPEC-ROUTE req=r1 path=qwen_mtp route=ar reason=sampling"),
            (SpecArPath::Gemma4Mtp, "SPEC-ROUTE req=r1 path=gemma4_mtp route=ar reason=sampling"),
            (SpecArPath::DFlash2, "SPEC-ROUTE req=r1 path=dflash2 route=ar reason=sampling"),
            (SpecArPath::DSpark, "SPEC-ROUTE req=r1 path=dspark route=ar reason=sampling"),
        ];
        for (path, want) in rows {
            assert_eq!(spec_route_ar_line("r1", path, "sampling"), want);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn spec_route_line_reason_table() {
        let k = Some("sampling");
        // (loaded, other_ok, kind, reason)
        let rows = [
            (false, false, None, None),
            (false, false, k, None),
            (false, true, None, None),
            (false, true, k, None),
            (true, false, None, None),
            (true, false, k, None),
            (true, true, None, None),
            (true, true, k, k),
        ];
        for (loaded, other_ok, kind, want) in rows {
            assert_eq!(spec_route_line_reason(loaded, other_ok, kind), want, "{loaded} {other_ok} {kind:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode,dflash2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dflash2_kind_reason_table() {
        // (qwen4moe, greedy, want_logprobs, has_stop_strings, eos_mask_min, reason); the first failing term wins.
        let rows = [
            (true, true, false, false, 0, None),
            (true, false, true, true, 4, Some("sampling")),
            (true, true, true, true, 4, Some("logprobs")),
            (true, true, false, true, 4, Some("stop_strings")),
            (true, true, false, false, 4, Some("eos_mask")),
            (false, true, false, false, 0, None),
            (false, false, true, true, 4, Some("sampling")),
            (false, true, true, true, 4, Some("logprobs")),
            (false, true, false, true, 0, None),
            (false, true, false, false, 4, None),
        ];
        for (q4m, greedy, lp, stops, eos, want) in rows {
            let got = dflash2_kind_reason(q4m, greedy, lp, stops, eos);
            assert_eq!(got, want, "qwen4moe={q4m} greedy={greedy} logprobs={lp} stops={stops} eos={eos}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn spec_solo_kind_reason_table() {
        use SpecSoloPath::*;
        for path in [QwenMtpLegacy, Gemma4Standalone, DFlash2Qwen35, DFlash2Qwen4Moe, DSpark, DSpine] {
            for greedy in [false, true] {
                for lp in [false, true] {
                    for stops in [false, true] {
                        for eos in [0, 4] {
                            let want = (path == DFlash2Qwen4Moe && eos == 4).then_some("eos_mask");
                            let got = spec_solo_kind_reason(path, greedy, lp, stops, eos);
                            assert_eq!(got, want, "{path:?} greedy={greedy} logprobs={lp} stops={stops} eos={eos}");
                        }
                    }
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn spec_done_line_format() {
        assert_eq!(
            spec_done_line("r1", SpecArPath::DFlash2, "stop", 48, 90, 30),
            "SPEC-DONE req=r1 path=dflash2 finish=stop tokens=48 drafted=90 accepted=30"
        );
        assert_eq!(
            spec_done_line("r2", SpecArPath::DSpine, "cancelled", 0, 0, 0),
            "SPEC-DONE req=r2 path=dspine finish=cancelled tokens=0 drafted=0 accepted=0"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn spec_done_line_batch_format() {
        assert_eq!(
            spec_done_line_batch("r1", SpecArPath::QwenMtp, "stop", 48, 90, 30, 2),
            "SPEC-DONE req=r1 path=qwen_mtp finish=stop tokens=48 drafted=90 accepted=30 batch=2"
        );
        assert_eq!(
            spec_done_line_batch("r2", SpecArPath::Gemma4Mtp, "length", 37, 40, 12, 1),
            "SPEC-DONE req=r2 path=gemma4_mtp finish=length tokens=37 drafted=40 accepted=12 batch=1"
        );
        assert_eq!(
            spec_done_line_batch("r3", SpecArPath::DFlash2, "cancelled", 0, 0, 0, 2),
            "SPEC-DONE req=r3 path=dflash2 finish=cancelled tokens=0 drafted=0 accepted=0 batch=2"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen_mtp_sched_kind_ok_table() {
        // (kind_none, multi_session, priority_on, ok)
        for (kind_none, multi, prio, ok) in [
            (true, false, false, true),
            (true, true, false, true),
            (false, true, false, true),
            (false, false, false, false),
            // priority scheduling skips the legacy bypass, so the scheduler arm takes every kind at pool size 1
            (false, false, true, true),
            (true, false, true, true),
        ] {
            assert_eq!(
                qwen_mtp_sched_kind_ok(kind_none, multi, prio),
                ok,
                "kind_none={kind_none} multi={multi} prio={prio}"
            );
        }
    }
}
