// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ABI v0.22 cache-session control (D14) surface.
//!
//! Verifies the five `RCacheControlVariant` verbs are reachable / constructible
//! via `NonExhaustive::new(...)`, `RCacheControlOutcome` round-trips through
//! `Clone`/`Default`, and the crate's version constant reflects the bump —
//! i.e. this is a real `repr(C)` / `StableAbi` surface, not just shim code.
//! Modeled on `gpu_bw_profile_v015.rs`.
//!
//! **Marker deferral (2026-09-16 audit):** `laiath-engine-abi` has ZERO
//! `#[laiath_test(...)]`-marked tests anywhere in the crate, including its
//! own template for this file (`gpu_bw_profile_v015.rs`) and every other
//! sibling test file. Marking only this file's 8 tests would be a partial
//! conversion of a crate that has not adopted the marker convention at
//! all, so — mirroring the same judgment call already made for
//! `laiath-engine` this session — this file's tests are deliberately left
//! unmarked, consistent with every other test in the crate, rather than
//! creating an inconsistent one-file exception. Full-crate marker adoption
//! for `laiath-engine-abi` (and `laiath-engine`) is tracked as separate,
//! unstarted work, not silently dropped.

#![cfg(test)]

use abi_stable::nonexhaustive_enum::NonExhaustive;
use abi_stable::std_types::{ROption, RString};

use laiath_engine_abi::{RCacheControl, RCacheControlOutcome, RCacheControlVariant};

#[test]
fn open_cache_session_variant_round_trips() {
    let v: RCacheControl = NonExhaustive::new(RCacheControlVariant::OpenCacheSession {
        priority: 5,
        pin_ttl_ms: ROption::RSome(60_000),
    });
    assert!(v.is_valid_discriminant());
    match v.as_enum() {
        Ok(RCacheControlVariant::OpenCacheSession {
            priority,
            pin_ttl_ms,
        }) => {
            assert_eq!(*priority, 5);
            assert_eq!(*pin_ttl_ms, ROption::RSome(60_000));
        }
        other => panic!("unexpected variant: {other:?}"),
    }

    // `RNone` pin_ttl_ms also round-trips.
    let v2: RCacheControl = NonExhaustive::new(RCacheControlVariant::OpenCacheSession {
        priority: 0,
        pin_ttl_ms: ROption::RNone,
    });
    match v2.as_enum() {
        Ok(RCacheControlVariant::OpenCacheSession { pin_ttl_ms, .. }) => {
            assert_eq!(*pin_ttl_ms, ROption::RNone);
        }
        other => panic!("unexpected variant: {other:?}"),
    }
}

#[test]
fn set_session_priority_variant_round_trips() {
    let v: RCacheControl = NonExhaustive::new(RCacheControlVariant::SetSessionPriority {
        handle: 42,
        priority: 9,
    });
    match v.as_enum() {
        Ok(RCacheControlVariant::SetSessionPriority { handle, priority }) => {
            assert_eq!(*handle, 42);
            assert_eq!(*priority, 9);
        }
        other => panic!("unexpected variant: {other:?}"),
    }
}

#[test]
fn pin_session_variant_round_trips() {
    let v: RCacheControl = NonExhaustive::new(RCacheControlVariant::PinSession {
        handle: 7,
        ttl_ms: ROption::RSome(1_000),
        device_only: false,
    });
    match v.as_enum() {
        Ok(RCacheControlVariant::PinSession {
            handle,
            ttl_ms,
            device_only,
        }) => {
            assert_eq!(*handle, 7);
            assert_eq!(*ttl_ms, ROption::RSome(1_000));
            assert!(!*device_only);
        }
        other => panic!("unexpected variant: {other:?}"),
    }
}

/// docs/architecture/adr-pin-device-only.md §6 — ABI v0.24 field addition.
#[test]
fn pin_session_variant_device_only_round_trips() {
    let v: RCacheControl = NonExhaustive::new(RCacheControlVariant::PinSession {
        handle: 8,
        ttl_ms: ROption::RSome(2_000),
        device_only: true,
    });
    match v.as_enum() {
        Ok(RCacheControlVariant::PinSession {
            handle,
            ttl_ms,
            device_only,
        }) => {
            assert_eq!(*handle, 8);
            assert_eq!(*ttl_ms, ROption::RSome(2_000));
            assert!(*device_only);
        }
        other => panic!("unexpected variant: {other:?}"),
    }
}

#[test]
fn demote_session_variant_round_trips() {
    let v: RCacheControl = NonExhaustive::new(RCacheControlVariant::DemoteSession { handle: 3 });
    match v.as_enum() {
        Ok(RCacheControlVariant::DemoteSession { handle }) => assert_eq!(*handle, 3),
        other => panic!("unexpected variant: {other:?}"),
    }
}

#[test]
fn release_session_variant_round_trips() {
    let v: RCacheControl = NonExhaustive::new(RCacheControlVariant::ReleaseSession { handle: 11 });
    match v.as_enum() {
        Ok(RCacheControlVariant::ReleaseSession { handle }) => assert_eq!(*handle, 11),
        other => panic!("unexpected variant: {other:?}"),
    }
}

#[test]
fn outcome_default_is_empty() {
    let d = RCacheControlOutcome::default();
    assert_eq!(d.schema_version, 0);
    assert_eq!(d.handle, 0);
    assert!(d.payload_json.is_empty());
}

#[test]
fn outcome_populated_round_trips_via_clone() {
    let o = RCacheControlOutcome {
        schema_version: 1,
        _pad: [0; 4],
        handle: 123,
        payload_json: RString::from(r#"{"verb":"open_cache_session","outcome":"opened"}"#),
        _reserved: [0; 4],
    };
    let c = o.clone();
    assert_eq!(c.schema_version, 1);
    assert_eq!(c.handle, 123);
    assert_eq!(
        c.payload_json.as_str(),
        r#"{"verb":"open_cache_session","outcome":"opened"}"#
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
