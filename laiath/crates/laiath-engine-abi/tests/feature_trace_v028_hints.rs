// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ABI v0.28 placement-hint fields on `RFeatureTrace` and `RCacheControlVariant::PlanHint`.

#![cfg(test)]

use abi_stable::nonexhaustive_enum::NonExhaustive;
use abi_stable::std_types::RString;
use laiath_engine_abi::{RCacheControl, RCacheControlVariant, RFeatureTrace};
use std::mem::offset_of;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hint_fields_appended_last() {
    let last_old = offset_of!(RFeatureTrace, m1_gdn_snapshot_policy_src);
    let req = offset_of!(RFeatureTrace, hint_tier_requested_code);
    let app = offset_of!(RFeatureTrace, hint_tier_applied_code);
    assert!(req > last_old);
    assert!(app > req);
    assert!(offset_of!(RFeatureTrace, hint_p3_degraded_total) > app);
    assert!(
        offset_of!(RFeatureTrace, pin_budget_bytes)
            > offset_of!(RFeatureTrace, hint_p3_degraded_total)
    );
    assert!(
        offset_of!(RFeatureTrace, pinned_bytes) > offset_of!(RFeatureTrace, pin_budget_bytes)
    );

    let d = RFeatureTrace::default();
    assert_eq!(d.hint_tier_requested_code, 0);
    assert_eq!(d.hint_tier_applied_code, 0);
    assert_eq!(d.hint_p3_degraded_total, 0);
    assert_eq!(d.pin_budget_bytes, 0);
    assert_eq!(d.pinned_bytes, 0);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="A4-session-mgmt", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn plan_hint_round_trips() {
    let v: RCacheControl = NonExhaustive::new(RCacheControlVariant::PlanHint {
        plan_id: RString::from("plan-1"),
        tier: 3,
        scope: 1,
    });
    assert!(v.is_valid_discriminant());
    match v.as_enum() {
        Ok(RCacheControlVariant::PlanHint { plan_id, tier, scope }) => {
            assert_eq!(plan_id.as_str(), "plan-1");
            assert_eq!(*tier, 3);
            assert_eq!(*scope, 1);
        }
        other => panic!("unexpected: {other:?}"),
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
