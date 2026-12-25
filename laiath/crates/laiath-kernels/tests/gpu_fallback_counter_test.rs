// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Integration test for issue #224 item 3 — deliberately trigger an ESIMD
//! shape-gate fallback and assert the K-084 (cache-observability — deleted, no replacement, issue #1177) §7 fallback counter increments.
//!
//! The bf16 GDN entry points gate on `s_k != 128 || s_v != 128` at the very
//! first line of the function (no pointer deref, no GPU submission). Passing
//! `s_k = 64` deterministically hits site #2 (and the verify variant hits
//! site #4) with kind=2 (`esimd_shape`).
//!
//! Run: cargo test -p laiath-kernels --features sycl --release \
//!      --test gpu_fallback_counter_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::fallback;
use laiath_kernels::gated_delta_net;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn esimd_shape_fallback_increments_counter() {
    fallback::init();

    let (u0, a0, s0, t0) = fallback::snapshot();
    println!("before: unsupported={u0} alignment={a0} shape={s0} total={t0}");

    let rc1 = unsafe {
        gated_delta_net::laiath_esimd_gated_delta_net_bf16(
            std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null(), std::ptr::null(),
            std::ptr::null_mut(), std::ptr::null_mut(),
            1, 1, 1,
            64, 64,
            1.0,
        )
    };
    assert_eq!(rc1, -1, "bf16 GDN shape gate should return -1 for s_k=64");

    let rc2 = unsafe {
        gated_delta_net::laiath_esimd_gated_delta_net_bf16_verify(
            std::ptr::null(), std::ptr::null(), std::ptr::null(),
            std::ptr::null(), std::ptr::null(),
            std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
            1, 1, 1,
            64, 64,
            1.0,
        )
    };
    assert_eq!(rc2, -1, "bf16 GDN verify shape gate should return -1 for s_k=64");

    let (u1, a1, s1, t1) = fallback::snapshot();
    println!("after:  unsupported={u1} alignment={a1} shape={s1} total={t1}");

    assert_eq!(s1 - s0, 2, "expected esimd_shape +=2");
    assert_eq!(t1 - t0, 2, "expected total +=2");
    assert_eq!(u1 - u0, 0, "esimd_unsupported should not change");
    assert_eq!(a1 - a0, 0, "esimd_alignment should not change");
    println!("*** PASS ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
