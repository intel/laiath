// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ABI v0.26 GDN snapshot policy fields on `RFeatureTrace`.

#![cfg(test)]

use laiath_engine_abi::{RFeatureTrace, RSchedulerSnapshot, ENGINE_ABI_VERSION};
use std::mem::offset_of;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn abi_version_is_v032() {
    // v0.35.0 appended RMessage.reasoning_content; the v0.26 policy fields are unchanged.
    // v0.36.0 appended RContentPartVariant::VideoFrames
    // v0.37.0 appended request priority fields and scheduler preemption metrics
    assert_eq!(ENGINE_ABI_VERSION, "0.38.0");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn abi_version_is_0_37_0() {
    assert_eq!(ENGINE_ABI_VERSION, "0.38.0");
    let s = RSchedulerSnapshot::default();
    assert_eq!(s.preemptions_slot_total, 0);
    assert_eq!(s.preemptions_kv_total, 0);
    assert_eq!(s.request_preemptions_bucket_counts, [0u64; 6]);
    assert_eq!(s.resume_replayed_tokens_total, 0);
    assert_eq!(s.resume_tier_counts, [0u64; 4]);
    assert_eq!(s.snapshot_capture_refused_total, 0);
    assert!(s.queue_wait_by_priority_bucket_counts.iter().all(|l| l.iter().all(|&v| v == 0)));
    assert_eq!(s.queue_wait_by_priority_sum_ms, [0u64; 3]);
    assert_eq!(s.queue_wait_by_priority_count, [0u64; 3]);
}

#[test]
fn policy_fields_appended_last() {
    let last_old = offset_of!(RFeatureTrace, m1_state_tier);
    assert!(offset_of!(RFeatureTrace, m1_gdn_snapshot_policy) > last_old);
    assert!(offset_of!(RFeatureTrace, m1_gdn_snapshot_policy_src) > last_old);

    let d = RFeatureTrace::default();
    assert_eq!(d.m1_gdn_snapshot_policy, 0);
    assert_eq!(d.m1_gdn_snapshot_policy_src, 0);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn route_fields_pack_and_read_back() {
    use laiath_engine_abi::{pack_route_str, route_str};
    let t = RFeatureTrace::default();
    assert_eq!(route_str(&t.route), None);
    assert_eq!(route_str(&t.route_reason), None);
    let r: [u8; 16] = pack_route_str("df2_batch");
    let why: [u8; 24] = pack_route_str("igpu_no_ragged");
    assert_eq!(route_str(&r).as_deref(), Some("df2_batch"));
    assert_eq!(route_str(&why).as_deref(), Some("igpu_no_ragged"));
    // longer than the buffer: cut, never panics
    let long: [u8; 24] = pack_route_str(&"x".repeat(40));
    assert_eq!(route_str(&long).map(|s| s.len()), Some(24));
}
