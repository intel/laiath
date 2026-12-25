// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ABI v0.3 telemetry-batch fields on `RFeatureTrace`.
//!
//! Verifies that the new MTP cycle-timing fields (`m5_draft_ms_total`,
//! `m5_verify_ms_total`, `m5_cycles`) and radix prefix-cache hit fields
//! (`m2_radix_hit`, `m2_radix_matched_tokens`, `m2_radix_replayed_tokens`)
//! are reachable, default to 0, and round-trip through `Clone`/`Copy` —
//! i.e. they really are part of the `repr(C)` ABI surface and not just
//! accessor-shim code.

#![cfg(test)]

use laiath_engine_abi::RFeatureTrace;

#[test]
fn feature_trace_v03_mtp_cycle_fields_round_trip() {
    let trace = RFeatureTrace {
        m5_mtp_drafted: 8,
        m5_mtp_accepted: 5,
        m5_draft_ms_total: 42,
        m5_verify_ms_total: 137,
        m5_cycles: 4,
        ..RFeatureTrace::default()
    };

    // Clone (Copy) preserves the new fields exactly.
    let clone = trace;
    assert_eq!(clone.m5_draft_ms_total, 42);
    assert_eq!(clone.m5_verify_ms_total, 137);
    assert_eq!(clone.m5_cycles, 4);

    // Existing M5 fields are untouched.
    assert_eq!(clone.m5_mtp_drafted, 8);
    assert_eq!(clone.m5_mtp_accepted, 5);

    // Default still zeroes the new fields ("0 when MTP didn't fire").
    let default_trace = RFeatureTrace::default();
    assert_eq!(default_trace.m5_draft_ms_total, 0);
    assert_eq!(default_trace.m5_verify_ms_total, 0);
    assert_eq!(default_trace.m5_cycles, 0);
}

#[test]
fn feature_trace_v03_radix_hit_fields_round_trip() {
    // Hit case: 100-token prompt, snap at 64 → matched=64, replayed=36.
    let hit = RFeatureTrace {
        m2_radix_hit: 1,
        m2_radix_matched_tokens: 64,
        m2_radix_replayed_tokens: 36,
        ..RFeatureTrace::default()
    };
    let clone = hit;
    assert_eq!(clone.m2_radix_hit, 1);
    assert_eq!(clone.m2_radix_matched_tokens, 64);
    assert_eq!(clone.m2_radix_replayed_tokens, 36);

    // Miss case: defaults represent "no hit / radix disabled".
    let miss = RFeatureTrace::default();
    assert_eq!(miss.m2_radix_hit, 0);
    assert_eq!(miss.m2_radix_matched_tokens, 0);
    assert_eq!(miss.m2_radix_replayed_tokens, 0);
}

#[test]
fn feature_trace_v011_batched_draft_field_round_trip() {
    // ABI v0.11 — batched-MTP-draft observability counter.
    let trace = RFeatureTrace {
        m3_batched_draft_steps: 7,
        ..RFeatureTrace::default()
    };
    let clone = trace;
    assert_eq!(clone.m3_batched_draft_steps, 7);

    // Default = 0 ("batched-draft path didn't fire for this request").
    let default_trace = RFeatureTrace::default();
    assert_eq!(default_trace.m3_batched_draft_steps, 0);
}

#[test]
fn feature_trace_v014_sysman_memory_fields_round_trip() {
    // ABI v0.14 — sysman memory state + bandwidth telemetry. Verifies the
    // six new fields are part of the repr(C) surface (reachable, default
    // to 0, round-trip through Copy) — not just shim accessors.
    let trace = RFeatureTrace {
        mem_sys_used_mb: 1234,
        mem_sys_total_mb: 16384,
        mem_bw_read_delta: 9_000_000,
        mem_bw_write_delta: 3_500_000,
        mem_bw_max_bytes_per_s: 105_000_000_000,
        mem_bw_elapsed_us: 250_000,
        ..RFeatureTrace::default()
    };
    let clone = trace;
    assert_eq!(clone.mem_sys_used_mb, 1234);
    assert_eq!(clone.mem_sys_total_mb, 16384);
    assert_eq!(clone.mem_bw_read_delta, 9_000_000);
    assert_eq!(clone.mem_bw_write_delta, 3_500_000);
    assert_eq!(clone.mem_bw_max_bytes_per_s, 105_000_000_000);
    assert_eq!(clone.mem_bw_elapsed_us, 250_000);

    // Pre-existing frequency fields (v0.10) are untouched by the append.
    assert_eq!(clone.peak_gpu_freq_mhz, 0);
    assert_eq!(clone.gpu_freq_buckets, [0u32; 7]);

    // Default zeroes the new fields ("0 == no observation").
    let d = RFeatureTrace::default();
    assert_eq!(d.mem_sys_used_mb, 0);
    assert_eq!(d.mem_sys_total_mb, 0);
    assert_eq!(d.mem_bw_read_delta, 0);
    assert_eq!(d.mem_bw_write_delta, 0);
    assert_eq!(d.mem_bw_max_bytes_per_s, 0);
    assert_eq!(d.mem_bw_elapsed_us, 0);
}

#[test]
fn feature_trace_adr008_r6_step_survival_fields_round_trip() {
    // ADR-008 R6 — per-draft-step accept-rate discriminator fields.
    let trace = RFeatureTrace {
        m5_mtp_step0_survived: 93,
        m5_mtp_step1_survived: 81,
        ..RFeatureTrace::default()
    };
    let clone = trace;
    assert_eq!(clone.m5_mtp_step0_survived, 93);
    assert_eq!(clone.m5_mtp_step1_survived, 81);

    // Default zeroes the new fields (MTP didn't fire).
    let d = RFeatureTrace::default();
    assert_eq!(d.m5_mtp_step0_survived, 0);
    assert_eq!(d.m5_mtp_step1_survived, 0);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
