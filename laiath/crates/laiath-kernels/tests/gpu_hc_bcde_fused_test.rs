// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Task 12-11-qwen38-flash-iq2-mtp, perf item F4: microbenchmark of the qwen4exp hc steps B-E, four-launch
//! chain (`laiath_bf16w_matvec_f32io_m` down, `laiath_esimd_hc_lowrank_act`, `laiath_bf16w_matvec_f32io_m` up,
//! `laiath_esimd_hc_pre`) vs `laiath_esimd_hc_bcde_fused` (two launches), at the decode (m = 1) and verify
//! (m = 3) row counts, plus a bit check of the timed outputs. Correctness / oracle: `pytorch_reference_test.rs`
//! `test_hc_mix_qwen4exp_vs_cpu_ref`; determinism: `gpu_r2r_determinism_test.rs` `r2r_hc_bcde_fused_qwen4exp_rows`.
//! Prints `HC-BENCH m=<m> chain_us=<x> fused_us=<y>` (back-to-back launches, wall / iterations).
//!
//! Run: cargo test --release -p laiath-kernels --features sycl --test gpu_hc_bcde_fused_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::hc_mix as k5;
use std::time::Instant;

const H: usize = 2560;
const W: usize = 4 * H;
const LR: usize = 320;
const MM: usize = 8;

fn rnd(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}
fn bf(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}
fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let b = gpu.alloc::<T>(v.len()).expect("alloc");
    b.copy_from_host(v).expect("h2d");
    b
}
fn bits(gpu: &GpuDevice, d: &DeviceBuffer<f32>, n: usize) -> Vec<u32> {
    gpu.sync();
    let mut v = vec![0f32; d.len()];
    d.copy_to_host(&mut v).expect("d2h");
    v[..n].iter().map(|x| x.to_bits()).collect()
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hc_bcde_fused_vs_chain_bench() {
    let Ok(gpu) = GpuDevice::init() else {
        eprintln!("SKIP: no GPU");
        return;
    };
    println!("Device: {}", gpu.device_name());
    let wd: Vec<u16> = rnd(LR * W, 0.05, 0xD1).iter().map(|&v| bf(v)).collect();
    let wu: Vec<u16> = rnd(W * LR, 0.05, 0xD2).iter().map(|&v| bf(v)).collect();
    let (dx, dwd, dwu) = (up(&gpu, &rnd(MM * W, 1.0, 0xD3)), up(&gpu, &wd), up(&gpu, &wu));
    let (lo, gate, mix) = (up(&gpu, &vec![0f32; MM * LR]), up(&gpu, &vec![0f32; MM * W]), up(&gpu, &vec![0f32; MM * H]));
    let (lo_f, mix_f) = (up(&gpu, &vec![0f32; MM * LR]), up(&gpu, &vec![0f32; MM * H]));
    let chain = |m: i32| unsafe {
        assert_eq!(laiath_bf16w_matvec_f32io_m(dwd.as_ptr() as *const _, dx.as_ptr(), lo.as_mut_ptr(), m, LR as i32, W as i32), 0);
        assert_eq!(k5::laiath_esimd_hc_lowrank_act(lo.as_mut_ptr(), std::ptr::null_mut(), m * LR as i32, 4), 0);
        assert_eq!(laiath_bf16w_matvec_f32io_m(dwu.as_ptr() as *const _, lo.as_ptr(), gate.as_mut_ptr(), m, W as i32, LR as i32), 0);
        assert_eq!(k5::laiath_esimd_hc_pre(dx.as_ptr(), gate.as_ptr(), mix.as_mut_ptr(), std::ptr::null_mut(), m, 4, H as i32), 0);
    };
    let fused = |m: i32| unsafe {
        assert_eq!(k5::laiath_esimd_hc_bcde_fused(dx.as_ptr(), dwd.as_ptr(), dwu.as_ptr(), lo_f.as_mut_ptr(), mix_f.as_mut_ptr(), m, 4, H as i32, LR as i32), 0);
    };
    const IT: usize = 400;
    for m in [1usize, 2, 3, 5] {
        let mi = m as i32;
        for _ in 0..20 {
            chain(mi);
            fused(mi);
        }
        gpu.sync();
        let t = Instant::now();
        for _ in 0..IT {
            chain(mi);
        }
        gpu.sync();
        let c_us = t.elapsed().as_secs_f64() * 1e6 / IT as f64;
        let t = Instant::now();
        for _ in 0..IT {
            fused(mi);
        }
        gpu.sync();
        let f_us = t.elapsed().as_secs_f64() * 1e6 / IT as f64;
        let same = bits(&gpu, &mix, m * H) == bits(&gpu, &mix_f, m * H) && bits(&gpu, &lo, m * LR) == bits(&gpu, &lo_f, m * LR);
        // weight bytes per call: w_down + w_up (bf16), 13.1 MB
        let gbs = (2.0 * (LR * W) as f64 * 2.0) / (f_us * 1e3);
        println!("HC-BENCH m={m} chain_us={c_us:.2} fused_us={f_us:.2} speedup={:.2}x fused_weight_GBps={gbs:.0} identical={same}", c_us / f_us);
        assert!(same, "m={m}: fused != chain");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
