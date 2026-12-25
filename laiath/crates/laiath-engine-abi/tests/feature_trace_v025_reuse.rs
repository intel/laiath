// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ABI v0.25 reuse-tier fields on `RFeatureTrace`.

#![cfg(test)]

use laiath_engine_abi::RFeatureTrace;
use std::mem::offset_of;

#[test]
fn reuse_fields_appended_last() {
    let last_old = offset_of!(RFeatureTrace, m5_mtp_step1_survived);
    assert!(offset_of!(RFeatureTrace, m2_radix_kv_matched_tokens) > last_old);
    assert!(offset_of!(RFeatureTrace, m1_state_tier) > last_old);

    let d = RFeatureTrace::default();
    assert_eq!(d.m2_radix_kv_matched_tokens, 0);
    assert_eq!(d.m1_state_tier, 0);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
