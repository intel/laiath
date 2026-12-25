// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `SamplingParams::from(&GenerateConfig)` value-preservation test.

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use laiath_sampling::{GenerateConfig, SamplingParams};

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn from_generate_config_preserves_penalties() {
    let cfg = GenerateConfig {
        max_new_tokens: 100,
        stop_on_eos: true,
        presence_penalty: 0.5,
        frequency_penalty: 0.3,
    };
    let p: SamplingParams = (&cfg).into();
    assert_eq!(p.presence_penalty, 0.5);
    assert_eq!(p.frequency_penalty, 0.3);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn from_default_generate_config_yields_zero_penalties() {
    let cfg = GenerateConfig::default();
    let p: SamplingParams = (&cfg).into();
    assert_eq!(p.presence_penalty, 0.0);
    assert_eq!(p.frequency_penalty, 0.0);
    assert!(p.penalties_are_noop());
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
