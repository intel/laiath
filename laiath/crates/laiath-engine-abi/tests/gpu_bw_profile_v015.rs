// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! ABI v0.15 `RGpuBwProfile` struct.
//!
//! Verifies the new GPU memory-bandwidth profile struct (returned by the
//! `engine_gpu_bw_profile` verb) is reachable, defaults sanely, and
//! round-trips through `Clone` — i.e. it's a real `repr(C)` / `StableAbi`
//! surface, not just shim code.

#![cfg(test)]

use abi_stable::std_types::{ROption, RString};
use laiath_engine_abi::RGpuBwProfile;

#[test]
fn gpu_bw_profile_default_is_empty() {
    let d = RGpuBwProfile::default();
    assert!(!d.ok);
    assert_eq!(d.reports, 0);
    assert_eq!(d.read_gbps, 0.0);
    assert_eq!(d.write_gbps, 0.0);
    assert_eq!(d.read_bytes, 0);
    assert_eq!(d.write_bytes, 0);
    assert_eq!(d.window_us, 0);
    assert!(d.group.is_empty());
    assert!(matches!(d.error, ROption::RNone));
}

#[test]
fn gpu_bw_profile_populated_round_trips() {
    let p = RGpuBwProfile {
        ok: true,
        _pad: [0; 3],
        reports: 401,
        read_gbps: 51.88,
        write_gbps: 1.30,
        read_bytes: 17_388_075_008,
        write_bytes: 344_859_648,
        window_us: 300_000,
        group: RString::from("MemoryProfile"),
        error: ROption::RNone,
        _reserved: [0; 2],
    };
    let c = p.clone();
    assert!(c.ok);
    assert_eq!(c.reports, 401);
    assert_eq!(c.read_bytes, 17_388_075_008);
    assert_eq!(c.window_us, 300_000);
    assert_eq!(c.group.as_str(), "MemoryProfile");

    // Failure shape: ok=false + an error string.
    let err = RGpuBwProfile {
        ok: false,
        error: ROption::RSome(RString::from("OA unit busy")),
        ..RGpuBwProfile::default()
    };
    assert!(!err.ok);
    match err.error {
        ROption::RSome(ref s) => assert_eq!(s.as_str(), "OA unit busy"),
        ROption::RNone => panic!("expected an error string"),
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
