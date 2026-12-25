// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Golden logits-delta tests for `apply_penalties`.
//!
//! Deterministic table-driven assertions: fixed input logits + history +
//! (presence, frequency) → exact expected delta. No PRNG dependence (no
//! E2E sampling test — that would be non-deterministic and is therefore
//! out of scope per Plan v3 PR-2b).

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use laiath_sampling::apply_penalties;

fn baseline() -> Vec<f32> {
    vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn empty_history_is_noop() {
    let mut l = baseline();
    apply_penalties(&mut l, &[], 1.0, 1.0);
    assert_eq!(l, baseline());
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn zero_penalties_are_noop() {
    let mut l = baseline();
    apply_penalties(&mut l, &[1, 2, 3, 3, 3], 0.0, 0.0);
    assert_eq!(l, baseline());
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn presence_only_subtracts_once_per_unique_token() {
    // p=0.5, f=0.0 — token 5 appears twice but presence subtracts once.
    let mut l = baseline();
    apply_penalties(&mut l, &[5, 5, 3], 0.5, 0.0);
    // logits[3] (token id 3) -= 0.5; logits[5] (token id 5) -= 0.5.
    let expected = vec![1.0, 2.0, 3.0, 4.0 - 0.5, 5.0, 6.0 - 0.5];
    assert_eq!(l, expected);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn frequency_only_scales_with_count() {
    // p=0.0, f=0.5 — token 5 appears twice → -1.0; token 3 once → -0.5.
    let mut l = baseline();
    apply_penalties(&mut l, &[5, 5, 3], 0.0, 0.5);
    let expected = vec![1.0, 2.0, 3.0, 4.0 - 0.5, 5.0, 6.0 - 1.0];
    assert_eq!(l, expected);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn presence_plus_frequency_combined() {
    // History [5, 5, 3], p=1.0, f=0.5
    //   token id 5 → logits[5]: -(1.0 + 0.5*2) = -2.0  →  6.0 - 2.0 = 4.0
    //   token id 3 → logits[3]: -(1.0 + 0.5*1) = -1.5  →  4.0 - 1.5 = 2.5
    let mut l = baseline();
    apply_penalties(&mut l, &[5, 5, 3], 1.0, 0.5);
    let expected = vec![1.0, 2.0, 3.0, 2.5, 5.0, 4.0];
    assert_eq!(l, expected);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn out_of_range_token_id_is_ignored() {
    // Token id beyond vocab — must not panic, must not modify anything.
    let mut l = baseline();
    apply_penalties(&mut l, &[99], 1.0, 1.0);
    assert_eq!(l, baseline());
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
