// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-P2 ULT: `laiath_argmax_f32` writing its token into host USM (pinned `HostBuffer`, one queue wait)
//! equals the same kernel writing into a device buffer read back with `copy_to_host`.
//! Vectors: random; a tie at the max (lower index wins); max at `eos_id` with `mask_eos` 1.
//! Positive control: the host slot starts at a sentinel that no argmax can return, so a launch that
//! never writes the host slot fails the sentinel check.
//!
//! cargo test --release -p laiath-kernels --features sycl --test argmax_host_usm_ult -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::elementwise_q4_0::laiath_argmax_f32;
use laiath_kernels::gpu::{laiath_gpu_sync, GpuDevice, HostBuffer};

const N: usize = 4096;
const EOS: i32 = 17;
const SENTINEL: i32 = -7;

fn run_case(gpu: &GpuDevice, name: &str, logits: &[f32], mask_eos: i32) -> i32 {
    let lbuf = gpu.alloc::<f32>(N).expect("alloc logits");
    lbuf.copy_from_host(logits).expect("h2d logits");
    gpu.sync();

    // Device-buffer reference.
    let dev_out = gpu.alloc::<i32>(1).expect("alloc out");
    let rc = unsafe { laiath_argmax_f32(lbuf.as_ptr(), N as i32, EOS, mask_eos, dev_out.as_mut_ptr()) };
    assert_eq!(rc, 0, "{name}: argmax (device) rc");
    let mut a = [SENTINEL; 1];
    dev_out.copy_to_host(&mut a).expect("d2h out");

    // Host USM: the token lands at stage+16.
    let stage = HostBuffer::new(16 * 1024).expect("HostBuffer");
    let slot = unsafe { stage.as_mut_ptr().add(16) as *mut i32 };
    unsafe { slot.write_volatile(SENTINEL) };
    let rc = unsafe { laiath_argmax_f32(lbuf.as_ptr(), N as i32, EOS, mask_eos, slot) };
    assert_eq!(rc, 0, "{name}: argmax (host usm) rc");
    let rc = unsafe { laiath_gpu_sync() };
    assert_eq!(rc, 0, "{name}: laiath_gpu_sync rc");
    let h = unsafe { slot.read_volatile() };

    assert_ne!(h, SENTINEL, "{name}: host slot never written");
    assert_eq!(h, a[0], "{name}: host-USM argmax {h} != device-buffer argmax {}", a[0]);
    println!("ARGMAX-HOST-USM {name} token={h}");
    h
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="qwen4moe-arch", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn argmax_host_usm_matches_device() {
    let gpu = GpuDevice::init().expect("GPU init");

    // random
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let rnd: Vec<f32> = (0..N)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 40) as f32) / (1u64 << 24) as f32 * 20.0 - 10.0
        })
        .collect();
    run_case(&gpu, "random", &rnd, 0);

    // tie at the max: indices 100 and 3000 equal -> lower index wins
    let mut tie = rnd.clone();
    tie[100] = 50.0;
    tie[3000] = 50.0;
    let t = run_case(&gpu, "tie", &tie, 0);
    assert_eq!(t, 100, "tie: lower index must win");

    // max at eos with mask_eos 1 -> eos must not be returned
    let mut eos = rnd.clone();
    eos[EOS as usize] = 99.0;
    let e = run_case(&gpu, "eos_masked", &eos, 1);
    assert_ne!(e, EOS, "eos_masked: eos returned despite mask_eos");
}
