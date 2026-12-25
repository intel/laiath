// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DropKV engine gating helpers (plan.md D-4..D-6, C-6, C-9). Pure functions, no GPU: the
//! startup reject table, the radix publish gate, the round schedule and the protected prefix.

#![cfg_attr(not(feature = "sycl"), allow(dead_code))]

use laiath_cache::dropkv::DropKvState;
use laiath_engine_base::model::dropkv_round::DropKvPhase;

/// Decode steps between two decode-phase rounds (D-5).
pub(crate) const DECODE_ROUND_STEPS: usize = 8;
/// Radix block granularity used for `protected_prefix` (C-9).
pub(crate) const RADIX_PAGE: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RejectReason {
    Mtp,
    KvDtype,
    MaxConcurrent,
    Arch,
    MoeOffload,
}

impl RejectReason {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            RejectReason::Mtp => "mtp",
            RejectReason::KvDtype => "kv-dtype",
            RejectReason::MaxConcurrent => "max-concurrent",
            RejectReason::Arch => "arch",
            RejectReason::MoeOffload => "moe-offload",
        }
    }
}

/// Speculative-decode path the engine will run, as far as DropKV cares (plan.md M-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpecPath {
    /// No speculative-decode flag or weights.
    None,
    /// Loaded Qwen MTP head (embedded or external) on the scheduler path.
    QwenMtpScheduler,
    /// DFlash2 draft alone (no MTP/DSpark/Gemma4 source) on the scheduler path.
    QwenDFlash2Scheduler,
    /// Any other spec path (DSpark, combined spec sources, Gemma4 MTP, external --mtp-gguf, scheduler off).
    Other,
}

/// Classify the spec path. `QwenMtpScheduler` only for a loaded Qwen MTP head (embedded or
/// external `--mtp-gguf`) with no other spec source and the scheduler MTP path on; `None` when no
/// spec flag is set; else `Other` (incl. `mtp_gguf` with no loaded Qwen head).
pub(crate) fn dropkv_spec_path(
    mtp_qwen_head: bool,
    mtp_gguf: bool,
    dspark: bool,
    dflash2: bool,
    gemma4_mtp: bool,
    mtp_scheduler_on: bool,
) -> SpecPath {
    if !(mtp_qwen_head || mtp_gguf || dspark || dflash2 || gemma4_mtp) {
        return SpecPath::None;
    }
    if mtp_qwen_head && !dspark && !dflash2 && !gemma4_mtp && mtp_scheduler_on {
        SpecPath::QwenMtpScheduler
    } else if dflash2 && !mtp_qwen_head && !mtp_gguf && !dspark && !gemma4_mtp && mtp_scheduler_on {
        SpecPath::QwenDFlash2Scheduler
    } else {
        SpecPath::Other
    }
}

/// The env part of the scheduler-MTP predicate (`LAIATH_MTP_SCHEDULER`): on unless exactly "0".
/// Shared by `handle_open` and the DropKV init block (never a second env parse).
pub(crate) fn scheduler_mtp_enabled(env: Option<&str>) -> bool {
    env != Some("0")
}

/// Init-side input builder: reads the scheduler env value through the shared predicate.
pub(crate) fn dropkv_startup_spec_path(
    mtp_qwen_head: bool,
    mtp_gguf: bool,
    dspark: bool,
    dflash2: bool,
    gemma4_mtp: bool,
    scheduler_env: Option<&str>,
) -> SpecPath {
    dropkv_spec_path(
        mtp_qwen_head,
        mtp_gguf,
        dspark,
        dflash2,
        gemma4_mtp,
        scheduler_mtp_enabled(scheduler_env),
    )
}

pub(crate) struct DropKvStartup<'a> {
    /// `--dropkv-budget` ratio; `None` = flag absent.
    pub budget: Option<f32>,
    /// Speculative-decode path classification.
    pub spec: SpecPath,
    /// `LAIATH_KV_FORMAT` (empty = engine default, bf16).
    pub kv_format: &'a str,
    pub max_concurrent: usize,
    /// Loaded model arch class.
    pub arch: DropKvArch,
    /// Installed MoE expert offload decision (`OffloadDecision.offload`, `LAIATH_MOE_SSD_ENABLE=1`).
    pub moe_offload: bool,
}

/// Arch class for the admission table (G-D1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DropKvArch {
    Qwen35Dense,
    Qwen35Moe,
    Other,
}

/// Arch x spec admission table: dense admits None / MTP / DFlash2, MoE admits None / MTP, Other nothing.
pub(crate) fn dropkv_arch_admits(arch: DropKvArch, spec: SpecPath) -> bool {
    match arch {
        DropKvArch::Qwen35Dense => matches!(
            spec,
            SpecPath::None | SpecPath::QwenMtpScheduler | SpecPath::QwenDFlash2Scheduler
        ),
        DropKvArch::Qwen35Moe => matches!(spec, SpecPath::None | SpecPath::QwenMtpScheduler),
        DropKvArch::Other => false,
    }
}

/// D-6: flag absent -> Ok. Flag present -> first failing check in the order mtp, kv-dtype,
/// max-concurrent, arch, moe-offload (DropKV with MoE expert offload is refused).
pub(crate) fn dropkv_validate(c: &DropKvStartup) -> Result<(), RejectReason> {
    if c.budget.is_none() {
        return Ok(());
    }
    if c.spec == SpecPath::Other {
        return Err(RejectReason::Mtp);
    }
    if !(c.kv_format.is_empty() || c.kv_format.eq_ignore_ascii_case("bf16")) {
        return Err(RejectReason::KvDtype);
    }
    if c.max_concurrent > 1 {
        return Err(RejectReason::MaxConcurrent);
    }
    if !dropkv_arch_admits(c.arch, c.spec) {
        return Err(RejectReason::Arch);
    }
    if c.moe_offload {
        return Err(RejectReason::MoeOffload);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PublishKind {
    MidPrefill,
    ChunkSnapshot,
    FinalizeInsert,
}

/// D-4 / DA-5: a request that will evict publishes nothing to radix, whatever the kind.
pub(crate) fn dropkv_publish_allowed(will_evict: bool, _kind: PublishKind) -> bool {
    !will_evict
}

/// Whether a `dropkv_round` is due now. Prefill: once at prefill end when the prompt exceeds the
/// budget. Decode: every 8 steps while `kv_len >= budget + 8`.
pub(crate) fn dropkv_round_due(st: &DropKvState, phase: DropKvPhase, kv_len: usize, budget: usize) -> bool {
    if st.budget_tokens.is_none() {
        return false;
    }
    match phase {
        DropKvPhase::Prefill => kv_len > budget,
        DropKvPhase::Decode => {
            st.steps_since_round >= DECODE_ROUND_STEPS && kv_len >= budget + DECODE_ROUND_STEPS
        }
    }
}

/// Local mirror of `SpecPhase` (that enum is sycl-only), so the round-boundary rule is testable
/// without the sycl feature. The call site maps `ms.phase` onto it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) enum MtpCycle {
    AwaitMtpPrefill,
    ReadyToDraft,
    ReadyToVerify,
    ReadyToEmit,
}

/// M-D2 / DA-3: an MTP-path round runs only at a cycle boundary, i.e. once the slot is back in
/// `ReadyToDraft` (after the MTP prefill write, or after a verify commit). Never mid-cycle.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn dropkv_mtp_round_allowed(c: MtpCycle) -> bool {
    c == MtpCycle::ReadyToDraft
}

/// Local mirror of `DFlash2Phase` (sycl-only) so the round-boundary rule is testable without sycl.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) enum DFlash2Cycle {
    ReadyToDraft,
    ReadyToVerify,
    Done,
}

/// F-3: a DFlash2-path round runs only at a cycle boundary (`ReadyToDraft`), never mid-cycle.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn dropkv_dflash2_round_allowed(c: DFlash2Cycle) -> bool {
    c == DFlash2Cycle::ReadyToDraft
}

/// F-2: DFlash2 N=1 traffic takes the scheduler path when forced by env, radix, DropKV, or
/// (priority scheduling on, qwen35 target) `priority_qwen35`.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn dflash2_force_scheduler(
    env: Option<&str>,
    radix_active: bool,
    dropkv_on: bool,
    priority_qwen35: bool,
) -> bool {
    env == Some("1") || radix_active || dropkv_on || priority_qwen35
}

/// C-9 / DA-10: `protected_prefix = min(prompt_len, round_up(reuse_len, page_size))`.
pub(crate) fn dropkv_protected_prefix(prompt_len: usize, reuse_len: usize, page_size: usize) -> usize {
    if page_size == 0 {
        return reuse_len.min(prompt_len);
    }
    (reuse_len.div_ceil(page_size) * page_size).min(prompt_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! gate_test {
        ($name:ident, $body:block) => {
            #[laiath_test_macros::laiath_test(
                wl = "ALL",
                suite = "Pre-Checkin,CI",
                tier = "T1",
                status = "active",
                needs_gpu = "no",
                model = "model-agnostic",
                feature = "dropkv",
                exe = "none",
                api = "none",
                judgment = "deterministic-assert"
            )]
            #[test]
            fn $name() $body
        };
    }

    fn ok_cfg() -> DropKvStartup<'static> {
        DropKvStartup {
            budget: Some(0.25),
            spec: SpecPath::None,
            kv_format: "bf16",
            max_concurrent: 1,
            arch: DropKvArch::Qwen35Dense,
            moe_offload: false,
        }
    }

    gate_test!(dropkv_reject_table, {
        assert_eq!(dropkv_validate(&ok_cfg()), Ok(()));
        let mut c = ok_cfg();
        c.spec = SpecPath::Other;
        assert_eq!(dropkv_validate(&c), Err(RejectReason::Mtp));
        c.spec = SpecPath::QwenMtpScheduler;
        assert_eq!(dropkv_validate(&c), Ok(()));
        c.spec = SpecPath::QwenDFlash2Scheduler;
        assert_eq!(dropkv_validate(&c), Ok(()));
        c.max_concurrent = 2;
        assert_eq!(dropkv_validate(&c), Err(RejectReason::MaxConcurrent));
        c.max_concurrent = 1;
        c.kv_format = "q8_0";
        assert_eq!(dropkv_validate(&c), Err(RejectReason::KvDtype));
        assert_eq!(RejectReason::Mtp.as_str(), "mtp");
        let mut c = ok_cfg();
        c.kv_format = "q8_0";
        assert_eq!(dropkv_validate(&c), Err(RejectReason::KvDtype));
        assert_eq!(RejectReason::KvDtype.as_str(), "kv-dtype");
        let mut c = ok_cfg();
        c.max_concurrent = 2;
        assert_eq!(dropkv_validate(&c), Err(RejectReason::MaxConcurrent));
        assert_eq!(RejectReason::MaxConcurrent.as_str(), "max-concurrent");
        let mut c = ok_cfg();
        c.arch = DropKvArch::Other;
        assert_eq!(dropkv_validate(&c), Err(RejectReason::Arch));
        for spec in [SpecPath::None, SpecPath::QwenMtpScheduler, SpecPath::QwenDFlash2Scheduler] {
            let mut c = ok_cfg();
            c.spec = spec;
            assert_eq!(dropkv_validate(&c), Ok(()), "dense {spec:?}");
            c.arch = DropKvArch::Other;
            assert_eq!(dropkv_validate(&c), Err(RejectReason::Arch), "other {spec:?}");
        }
        // Qwen35Moe: None and MTP pass, DFlash2 rejects arch; other checks still apply.
        let mut c = ok_cfg();
        c.arch = DropKvArch::Qwen35Moe;
        assert_eq!(dropkv_validate(&c), Ok(()));
        c.spec = SpecPath::QwenMtpScheduler;
        assert_eq!(dropkv_validate(&c), Ok(()));
        c.spec = SpecPath::QwenDFlash2Scheduler;
        assert_eq!(dropkv_validate(&c), Err(RejectReason::Arch));
        c.spec = SpecPath::Other;
        assert_eq!(dropkv_validate(&c), Err(RejectReason::Mtp));
        c.spec = SpecPath::None;
        c.kv_format = "q8_0";
        assert_eq!(dropkv_validate(&c), Err(RejectReason::KvDtype));
        c.kv_format = "bf16";
        c.max_concurrent = 2;
        assert_eq!(dropkv_validate(&c), Err(RejectReason::MaxConcurrent));
        assert!(dropkv_arch_admits(DropKvArch::Qwen35Moe, SpecPath::QwenMtpScheduler));
        assert!(!dropkv_arch_admits(DropKvArch::Qwen35Moe, SpecPath::QwenDFlash2Scheduler));
        assert!(!dropkv_arch_admits(DropKvArch::Other, SpecPath::None));
        assert_eq!(RejectReason::Arch.as_str(), "arch");
        // flag off: nothing is rejected, whatever else is configured.
        let c = DropKvStartup {
            budget: None,
            spec: SpecPath::Other,
            kv_format: "q8_0",
            max_concurrent: 4,
            arch: DropKvArch::Other,
            moe_offload: true,
        };
        assert_eq!(dropkv_validate(&c), Ok(()));
        for arch in [DropKvArch::Qwen35Dense, DropKvArch::Qwen35Moe, DropKvArch::Other] {
            for moe_offload in [false, true] {
                let c = DropKvStartup {
                    budget: None,
                    spec: SpecPath::Other,
                    kv_format: "q8_0",
                    max_concurrent: 4,
                    arch,
                    moe_offload,
                };
                assert_eq!(dropkv_validate(&c), Ok(()), "flag off {arch:?} offload={moe_offload}");
            }
        }
    });

    gate_test!(dropkv_reject_moe_offload, {
        assert_eq!(RejectReason::MoeOffload.as_str(), "moe-offload");
        // Offload on rejects every otherwise-admitted (arch, spec) pair; offload off admits it.
        for (arch, spec) in [
            (DropKvArch::Qwen35Moe, SpecPath::None),
            (DropKvArch::Qwen35Moe, SpecPath::QwenMtpScheduler),
            (DropKvArch::Qwen35Dense, SpecPath::None),
            (DropKvArch::Qwen35Dense, SpecPath::QwenMtpScheduler),
            (DropKvArch::Qwen35Dense, SpecPath::QwenDFlash2Scheduler),
        ] {
            let mut c = ok_cfg();
            c.arch = arch;
            c.spec = spec;
            assert_eq!(dropkv_validate(&c), Ok(()), "{arch:?} {spec:?} offload off");
            c.moe_offload = true;
            assert_eq!(dropkv_validate(&c), Err(RejectReason::MoeOffload), "{arch:?} {spec:?} offload on");
        }
        // Order: the earlier reasons still win when combined with offload.
        let mut c = ok_cfg();
        c.arch = DropKvArch::Qwen35Moe;
        c.moe_offload = true;
        c.spec = SpecPath::Other;
        assert_eq!(dropkv_validate(&c), Err(RejectReason::Mtp));
        c.spec = SpecPath::None;
        c.kv_format = "q8_0";
        assert_eq!(dropkv_validate(&c), Err(RejectReason::KvDtype));
        c.kv_format = "bf16";
        c.max_concurrent = 2;
        assert_eq!(dropkv_validate(&c), Err(RejectReason::MaxConcurrent));
        c.max_concurrent = 1;
        c.spec = SpecPath::QwenDFlash2Scheduler;
        assert_eq!(dropkv_validate(&c), Err(RejectReason::Arch));
        c.arch = DropKvArch::Other;
        c.spec = SpecPath::None;
        assert_eq!(dropkv_validate(&c), Err(RejectReason::Arch));
    });

    gate_test!(dropkv_spec_path_table, {
        // (qwen_head, gguf, dspark, dflash2, gemma4, sched_on)
        assert_eq!(dropkv_spec_path(false, false, false, false, false, true), SpecPath::None);
        assert_eq!(dropkv_spec_path(false, false, false, false, false, false), SpecPath::None);
        assert_eq!(dropkv_spec_path(true, false, false, false, false, true), SpecPath::QwenMtpScheduler);
        assert_eq!(dropkv_spec_path(true, false, false, false, false, false), SpecPath::Other);
        // loaded Qwen head with --mtp-gguf (external) is the same runtime; gguf without a head is Other.
        assert_eq!(dropkv_spec_path(true, true, false, false, false, true), SpecPath::QwenMtpScheduler);
        assert_eq!(dropkv_spec_path(true, true, false, false, false, false), SpecPath::Other);
        assert_eq!(dropkv_spec_path(true, true, true, false, false, true), SpecPath::Other);
        assert_eq!(dropkv_spec_path(true, true, false, true, false, true), SpecPath::Other);
        assert_eq!(dropkv_spec_path(true, true, false, false, true, true), SpecPath::Other);
        assert_eq!(dropkv_spec_path(true, false, true, false, false, true), SpecPath::Other);
        assert_eq!(dropkv_spec_path(true, false, false, true, false, true), SpecPath::Other);
        assert_eq!(dropkv_spec_path(true, false, false, false, true, true), SpecPath::Other);
        assert_eq!(dropkv_spec_path(false, true, false, false, false, true), SpecPath::Other);
        assert_eq!(dropkv_spec_path(false, false, true, false, false, true), SpecPath::Other);
        assert_eq!(dropkv_spec_path(false, false, false, false, true, true), SpecPath::Other);
        // DFlash2 alone on the scheduler path is accepted; any combination or scheduler off is not.
        assert_eq!(dropkv_spec_path(false, false, false, true, false, true), SpecPath::QwenDFlash2Scheduler);
        assert_eq!(dropkv_spec_path(false, false, false, true, false, false), SpecPath::Other);
        assert_eq!(dropkv_spec_path(true, false, false, true, false, true), SpecPath::Other);
        assert_eq!(dropkv_spec_path(false, true, false, true, false, true), SpecPath::Other);
        assert_eq!(dropkv_spec_path(false, false, true, true, false, true), SpecPath::Other);
        assert_eq!(dropkv_spec_path(false, false, false, true, true, true), SpecPath::Other);
    });

    gate_test!(dropkv_scheduler_predicate, {
        assert!(!scheduler_mtp_enabled(Some("0")));
        assert!(scheduler_mtp_enabled(None));
        assert!(scheduler_mtp_enabled(Some("1")));
        let b = dropkv_startup_spec_path;
        assert_eq!(b(true, false, false, false, false, None), SpecPath::QwenMtpScheduler);
        assert_eq!(b(true, false, false, false, false, Some("0")), SpecPath::Other);
        assert_eq!(b(true, true, false, false, false, None), SpecPath::QwenMtpScheduler);
        assert_eq!(b(false, true, false, false, false, None), SpecPath::Other);
        assert_eq!(b(true, false, true, false, false, None), SpecPath::Other);
        assert_eq!(b(true, false, false, true, false, None), SpecPath::Other);
    });

    gate_test!(dropkv_round_due_mtp_steps, {
        // M-D2 / DA-5: a verify adds `committed` (1..=9) tokens; the decode round is due at the
        // first cumulative >= 8 (given kv_len >= B + 8), never before, and evicts 8..8+k tokens.
        let budget = 1000usize;
        for committed in 1usize..=9 {
            let mut st = DropKvState::new(64, 0);
            st.budget_tokens = Some(budget);
            let mut steps = 0usize;
            let mut first_due = None;
            for i in 1..=20usize {
                st.steps_since_round += committed;
                steps += committed;
                let due = super::dropkv_round_due(&st, DropKvPhase::Decode, budget + 4000, budget);
                assert_eq!(due, steps >= 8, "committed={committed} verify={i} cumulative={steps}");
                if due && first_due.is_none() {
                    first_due = Some((i, steps));
                    // tokens evicted by this round equal the cumulative count (8..=16, 8..8+k).
                    assert!((8..8 + committed).contains(&steps), "committed={committed} steps={steps}");
                    // below B + 8 the round is still not due.
                    assert!(!super::dropkv_round_due(&st, DropKvPhase::Decode, budget + 7, budget));
                    break;
                }
            }
            let (i, _) = first_due.expect("round never due");
            assert_eq!(i, 8usize.div_ceil(committed), "committed={committed}");
        }
    });

    gate_test!(dropkv_mtp_round_boundary, {
        assert!(dropkv_mtp_round_allowed(MtpCycle::ReadyToDraft));
        assert!(!dropkv_mtp_round_allowed(MtpCycle::ReadyToVerify));
        assert!(!dropkv_mtp_round_allowed(MtpCycle::ReadyToEmit));
        assert!(!dropkv_mtp_round_allowed(MtpCycle::AwaitMtpPrefill));
        // DA-20: after a round the MTP offset and the next RoPE position are unchanged.
        use laiath_engine_base::model::dropkv_round::mtp_after_round;
        for (session_pos, o) in [(5000usize, 0usize), (5000, 1)] {
            let kv_pos = session_pos - o;
            let delta = 17i64;
            let (kv_after, delta_after) = mtp_after_round(kv_pos, session_pos, delta, 10).unwrap();
            let session_after = session_pos - 10;
            assert_eq!(session_after - kv_after, o);
            assert_eq!(kv_after as i64 + delta_after, kv_pos as i64 + delta);
        }
        assert!(mtp_after_round(5000, 5002, 0, 10).is_err());
    });

    gate_test!(dflash2_force_scheduler_table, {
        assert!(!dflash2_force_scheduler(None, false, false, false));
        assert!(!dflash2_force_scheduler(Some("0"), false, false, false));
        assert!(!dflash2_force_scheduler(Some(""), false, false, false));
        assert!(dflash2_force_scheduler(Some("1"), false, false, false));
        assert!(dflash2_force_scheduler(None, true, false, false));
        assert!(dflash2_force_scheduler(None, false, true, false));
        assert!(dflash2_force_scheduler(Some("1"), true, true, false));
    });

    gate_test!(dflash2_force_scheduler_priority_input, {
        for env in [None, Some("0"), Some("1")] {
            for radix in [false, true] {
                for dropkv in [false, true] {
                    // oracle: the pre-change 3-input expression
                    let pre = env == Some("1") || radix || dropkv;
                    assert_eq!(dflash2_force_scheduler(env, radix, dropkv, false), pre);
                    assert!(dflash2_force_scheduler(env, radix, dropkv, true));
                }
            }
        }
        // Non-vacuous: the priority input flips an otherwise false result.
        assert!(!dflash2_force_scheduler(None, false, false, false));
        assert!(dflash2_force_scheduler(None, false, false, true));
    });

    gate_test!(dropkv_dflash2_round_boundary, {
        assert!(dropkv_dflash2_round_allowed(DFlash2Cycle::ReadyToDraft));
        assert!(!dropkv_dflash2_round_allowed(DFlash2Cycle::ReadyToVerify));
        assert!(!dropkv_dflash2_round_allowed(DFlash2Cycle::Done));
    });

    gate_test!(dropkv_round_due_dflash2_steps, {
        // A DFlash2 verify commits `committed` (1..=8) tokens; the decode round is due at the first
        // cumulative >= 8 (given kv_len >= B + 8), never before.
        let budget = 1000usize;
        for committed in 1usize..=8 {
            let mut st = DropKvState::new(64, 0);
            st.budget_tokens = Some(budget);
            let mut steps = 0usize;
            let mut first = None;
            for i in 1..=20usize {
                st.steps_since_round += committed;
                steps += committed;
                let due = super::dropkv_round_due(&st, DropKvPhase::Decode, budget + 4000, budget);
                assert_eq!(due, steps >= 8, "committed={committed} verify={i}");
                if due {
                    assert!(!super::dropkv_round_due(&st, DropKvPhase::Decode, budget + 7, budget));
                    first = Some(i);
                    break;
                }
            }
            assert_eq!(first.expect("round never due"), 8usize.div_ceil(committed), "committed={committed}");
        }
    });

    gate_test!(dropkv_publish_gate, {
        for k in [PublishKind::MidPrefill, PublishKind::ChunkSnapshot, PublishKind::FinalizeInsert] {
            assert!(!dropkv_publish_allowed(true, k), "{k:?} must be skipped when will_evict");
            assert!(dropkv_publish_allowed(false, k), "{k:?} must stay on when flag off / no eviction");
        }
        // C-9 / DA-10: reuse rounds up to the page, 0 stays 0.
        assert_eq!(dropkv_protected_prefix(4000, 100, 64), 128);
        assert_eq!(dropkv_protected_prefix(4000, 0, 64), 0);
        assert_eq!(dropkv_protected_prefix(4000, 128, 64), 128);
        assert_eq!(dropkv_protected_prefix(4000, 129, 64), 192);
        assert_eq!(dropkv_protected_prefix(105, 100, 64), 105);
    });

    gate_test!(dropkv_round_due, {
        let mut st = DropKvState::new(64, 0);
        // no budget -> never due.
        assert!(!super::dropkv_round_due(&st, DropKvPhase::Prefill, 4000, 1000));
        st.budget_tokens = Some(1000);
        assert!(super::dropkv_round_due(&st, DropKvPhase::Prefill, 4000, 1000));
        assert!(!super::dropkv_round_due(&st, DropKvPhase::Prefill, 1000, 1000));
        // decode: every 8 steps while kv_len >= B + 8.
        st.steps_since_round = 7;
        assert!(!super::dropkv_round_due(&st, DropKvPhase::Decode, 1008, 1000));
        st.steps_since_round = 8;
        assert!(super::dropkv_round_due(&st, DropKvPhase::Decode, 1008, 1000));
        assert!(!super::dropkv_round_due(&st, DropKvPhase::Decode, 1007, 1000));
        st.steps_since_round = 0;
        assert!(!super::dropkv_round_due(&st, DropKvPhase::Decode, 2000, 1000));
    });
}
