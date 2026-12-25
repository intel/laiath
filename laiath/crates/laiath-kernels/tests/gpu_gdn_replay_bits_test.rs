// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! t309 (task 12-12-bonsai27b-batch-decode, kernel-design/gdn-deferred-replay.md 5):
//! bitwise contract of the deferred-replay GDN entry
//! `laiath_esimd_gated_delta_net_verify_f32_batch_n_replay` against the plain batched entry
//! with per-token snapshots (H-bit), plus the negative controls and the ROW sizing helper.
//!
//! Run: `cd laiath && cargo test --release -p laiath-kernels --features sycl
//!       --test gpu_gdn_replay_bits_test -- --test-threads=1`
#![cfg(feature = "sycl")]

use laiath_kernels::gated_delta_net as gdn;
use laiath_kernels::gpu::GpuDevice;

#[allow(dead_code)]
mod fx {
    include!("fixtures/gdn_replay_fixture.rs");
}

fn gpu() -> GpuDevice {
    GpuDevice::init().expect("GPU init")
}

/// Design 5 (a)-(d): three seq_q configurations of batch 4, round r+1 = reversed round r.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert"
)]
#[test]
fn gdn_replay_matches_snapshot_oracle_bits() {
    let gpu = gpu();
    for (i, seq0) in fx::CASES.iter().enumerate() {
        let seq1: Vec<usize> = seq0.iter().rev().copied().collect();
        let rep = fx::check_case(&gpu, seq0, &seq1, 0x309 + i as u64);
        eprintln!("[t309] case {i} seq0={seq0:?} seq1={seq1:?}: {rep:?} all bit-equal");
    }
}

/// ROW helper: Rust const fn == exported C helper, n_heads = 48 -> 18528 (74112 B).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert"
)]
#[test]
fn gdn_replay_row_floats_matches_c_helper() {
    assert_eq!(gdn::gdn_replay_row_floats(48), 18528);
    for nh in [1usize, 3, 7, 16, 32, 48, 64] {
        let c = gdn::laiath_gdn_replay_row_floats(nh as i32);
        assert_eq!(c as usize, gdn::gdn_replay_row_floats(nh), "n_heads={nh}");
        assert_eq!(c % 16, 0, "ROW must be 16-float aligned (n_heads={nh})");
    }
    assert_eq!(gdn::laiath_gdn_replay_row_floats(0), -1);
}

/// Negative control: pend_in == pend_out (same parity) must panic in the checked wrapper.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert"
)]
#[test]
#[should_panic(expected = "parity must alternate")]
fn gdn_replay_rejects_aliased_pend() {
    let gpu = gpu();
    let rig = fx::ReplayRig::new(&gpu, 4, 1);
    let r = fx::upload_round(&gpu, &fx::round_inputs(&[1, 1, 1, 1], 7));
    let alias = &rig.h_arr[0][..];
    unsafe {
        gdn::gdn_verify_f32_batch_n_replay(
            r.d_q.as_ptr(), r.d_k.as_ptr(), r.d_v.as_ptr(), r.d_g.as_ptr(), r.d_b.as_ptr(),
            rig.d_state_arr.as_ptr() as *const *mut f32,
            rig.d_arr[0].as_ptr() as *const *const f32, std::ptr::null(),
            rig.d_arr[0].as_ptr() as *const *mut f32, rig.d_dst.as_mut_ptr(),
            r.d_seq.as_ptr(), r.d_cum.as_ptr(),
            4, fx::NV as i32, fx::NQK as i32, fx::D as i32, fx::D as i32, fx::scale(),
            r.total, Some((alias, alias)));
    }
}

/// Negative controls: null dst with new rows -> -1 (wrapper, no launch); pend_n set with a
/// null pend_in array -> -1 (C entry).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert"
)]
#[test]
fn gdn_replay_rejects_bad_args() {
    let gpu = gpu();
    let rig = fx::ReplayRig::new(&gpu, 4, 1);
    let r = fx::upload_round(&gpu, &fx::round_inputs(&[1, 1, 1, 1], 8));
    let d_pn = fx::upload(&gpu, &[0i32; 4]);
    let rc = unsafe {
        gdn::gdn_verify_f32_batch_n_replay(
            r.d_q.as_ptr(), r.d_k.as_ptr(), r.d_v.as_ptr(), r.d_g.as_ptr(), r.d_b.as_ptr(),
            rig.d_state_arr.as_ptr() as *const *mut f32,
            rig.d_arr[0].as_ptr() as *const *const f32, d_pn.as_ptr(),
            rig.d_arr[1].as_ptr() as *const *mut f32, std::ptr::null_mut(),
            r.d_seq.as_ptr(), r.d_cum.as_ptr(),
            4, fx::NV as i32, fx::NQK as i32, fx::D as i32, fx::D as i32, fx::scale(),
            r.total, None)
    };
    assert_eq!(rc, -1, "null dst with total_rows > 0 must be refused");
    let rc = unsafe {
        gdn::gdn_verify_f32_batch_n_replay(
            r.d_q.as_ptr(), r.d_k.as_ptr(), r.d_v.as_ptr(), r.d_g.as_ptr(), r.d_b.as_ptr(),
            rig.d_state_arr.as_ptr() as *const *mut f32,
            std::ptr::null(), d_pn.as_ptr(),
            std::ptr::null(), rig.d_dst.as_mut_ptr(),
            r.d_seq.as_ptr(), r.d_cum.as_ptr(),
            4, fx::NV as i32, fx::NQK as i32, fx::D as i32, fx::D as i32, fx::scale(),
            r.total, None)
    };
    assert_eq!(rc, -1, "pend_n set with a null pend_in array must be refused");
}
