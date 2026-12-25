// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe MTP verify LM head (sycl/esimd_qwen4moe_lm_head_rows.cpp): bit-identity, argmax
//! equality and micro-benchmark against the per-row loop it replaces
//! (M=1 Q8_0 SOA aosparity matvec + laiath_argmax_f32, once per row).
//!
//! Shape = the Qwen4Moe output weight: 248320 x 2048 Q8_0 (540 MB, far above L2/L3: every call
//! streams it from DRAM). m = 1..8 (the solo verify chunk is m = K + 1 <= 5; the batched verify N x M reaches 8
//! at N = 4, M = 2). Every m runs the default entry.
//!
//! Run (box with a GPU):
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_qwen4moe_lm_head_rows_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd;
use laiath_kernels::elementwise_q4_0::laiath_argmax_f32;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4moe_lm_head::laiath_qwen4moe_lm_head_rows_q8_0;
use std::time::Instant;

const NROWS: usize = 248320;
const NCOLS: usize = 2048;
const BPR: usize = NCOLS / 32;
const M_MAX: usize = 8;

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s
}

struct Weight {
    sc: DeviceBuffer<u16>,
    va: DeviceBuffer<i8>,
}

/// Random Q8_0 SOA weight; rows `dup` copy row `dup_src` exactly (equal logits -> argmax ties).
fn make_weight(gpu: &GpuDevice, dup_src: usize, dup: &[usize]) -> (Weight, Vec<i8>) {
    let mut s = 0x4c4d48u64;
    let mut sc = vec![0u16; NROWS * BPR];
    for v in sc.iter_mut() {
        let d = 0.002f32 + ((lcg(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 0.01;
        *v = half::f16::from_f32(d).to_bits();
    }
    let mut va = vec![0i8; NROWS * NCOLS];
    for v in va.iter_mut() {
        *v = (lcg(&mut s) >> 56) as u8 as i8;
    }
    // A strong row so the duplicates are the maximum for row-0-like inputs.
    for b in 0..BPR {
        sc[dup_src * BPR + b] = half::f16::from_f32(0.05).to_bits();
    }
    for &r in dup {
        let (a, b) = (dup_src * BPR, r * BPR);
        let src: Vec<u16> = sc[a..a + BPR].to_vec();
        sc[b..b + BPR].copy_from_slice(&src);
        let src: Vec<i8> = va[dup_src * NCOLS..(dup_src + 1) * NCOLS].to_vec();
        va[r * NCOLS..(r + 1) * NCOLS].copy_from_slice(&src);
    }
    let d_sc = gpu.alloc::<u16>(sc.len()).unwrap();
    d_sc.copy_from_host(&sc).unwrap();
    let d_va = gpu.alloc::<i8>(va.len()).unwrap();
    d_va.copy_from_host(&va).unwrap();
    let signs = va[dup_src * NCOLS..(dup_src + 1) * NCOLS].to_vec();
    (Weight { sc: d_sc, va: d_va }, signs)
}

/// Inputs [M_MAX, NCOLS]: row 0 aligned with the strong row's sign pattern (its duplicates become
/// the argmax, exercising the tie rule); the other rows are hidden-state-like noise.
fn make_x(gpu: &GpuDevice, strong_signs: &[i8]) -> (DeviceBuffer<f32>, Vec<f32>) {
    let mut s = 0x78u64;
    let mut x = vec![0f32; M_MAX * NCOLS];
    for (i, v) in x.iter_mut().enumerate() {
        let u = (lcg(&mut s) >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        *v = if i < NCOLS { u * 0.1 + 0.5 * (strong_signs[i] as f32).signum() } else { u * 2.0 };
    }
    let d = gpu.alloc::<f32>(x.len()).unwrap();
    d.copy_from_host(&x).unwrap();
    (d, x)
}

/// The loop the kernel replaces: per row, M=1 aosparity matvec then laiath_argmax_f32.
fn reference(gpu: &GpuDevice, w: &Weight, x: &DeviceBuffer<f32>, m: usize, logits: &DeviceBuffer<f32>,
             am: &DeviceBuffer<i32>) {
    for r in 0..m {
        unsafe {
            let rc = laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd(
                w.sc.as_ptr() as *const u8, w.va.as_ptr() as *const u8, x.as_ptr().add(r * NCOLS),
                logits.as_mut_ptr().add(r * NROWS), NROWS as i32, NCOLS as i32);
            assert_eq!(rc, 0);
            let rc = laiath_argmax_f32(logits.as_ptr().add(r * NROWS), NROWS as i32, 0, 0, am.as_mut_ptr().add(r));
            assert_eq!(rc, 0);
        }
    }
    let _ = gpu;
}

fn time_us<F: FnMut()>(gpu: &GpuDevice, iters: usize, mut f: F) -> f64 {
    for _ in 0..3 {
        f();
    }
    gpu.sync();
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    gpu.sync();
    t.elapsed().as_secs_f64() * 1e6 / iters as f64
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Nightly",
    tier = "T2",
    status = "active",
    needs_gpu = "inference",
    model = "model-agnostic",
    feature = "M3-batching",
    exe = "none",
    api = "none",
    judgment = "deterministic-assert"
)]
#[test]
fn qwen4moe_lm_head_rows_bit_identical_and_faster() {
    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[lmh_rows] device: {}", gpu.device_name());
    // Duplicates of row 1000: inside the same work-item (1001..1003), in other work-items and at
    // the last row (tail of the grid).
    let dup_src = 1000usize;
    let dups = [1001usize, 1002, 1003, 77777, 200000, NROWS - 1];
    let (w, signs) = make_weight(&gpu, dup_src, &dups);
    let (x, _) = make_x(&gpu, &signs);

    let ref_logits = gpu.alloc::<f32>(M_MAX * NROWS).unwrap();
    let ref_am = gpu.alloc::<i32>(M_MAX).unwrap();
    let out_logits = gpu.alloc::<f32>(M_MAX * NROWS).unwrap();
    let out_am = gpu.alloc::<i32>(M_MAX).unwrap();

    let mut fails = Vec::new();
    for m in 1..=M_MAX {
        reference(&gpu, &w, &x, m, &ref_logits, &ref_am);
        gpu.sync();
        let mut rl = vec![0f32; m * NROWS];
        ref_logits.copy_to_host(&mut rl).unwrap();
        let mut ra = vec![0i32; M_MAX];
        ref_am.copy_to_host(&mut ra).unwrap();
        if m == 1 {
            assert_eq!(ra[0], dup_src as i32, "tie fixture: reference argmax row 0 is not the duplicated row");
        }

        let mut variants: Vec<(String, Box<dyn Fn() -> i32>)> = Vec::new();
        let (sc, va, xp, lo, ao) = (w.sc.as_ptr(), w.va.as_ptr(), x.as_ptr(), out_logits.as_mut_ptr(), out_am.as_mut_ptr());
        variants.push(("default".into(), Box::new(move || unsafe {
            laiath_qwen4moe_lm_head_rows_q8_0(sc, va, xp, lo, ao, NROWS as i32, NCOLS as i32, m as i32)
        })));

        let t_ref = time_us(&gpu, 10, || reference(&gpu, &w, &x, m, &ref_logits, &ref_am));
        eprintln!("[lmh_rows] m={m} per-row loop (matvec+argmax) x{m}: {t_ref:.1} us  ({:.0} GB/s eff)",
            (NROWS * (NCOLS + BPR * 2)) as f64 / (t_ref / m as f64) / 1e3);
        for (name, f) in &variants {
            out_logits.copy_from_host(&vec![0f32; m * NROWS]).unwrap();
            assert_eq!(f(), 0, "m={m} {name} rc");
            gpu.sync();
            let mut ol = vec![0f32; m * NROWS];
            out_logits.copy_to_host(&mut ol).unwrap();
            let mut oa = vec![0i32; M_MAX];
            out_am.copy_to_host(&mut oa).unwrap();
            let mism = ol.iter().zip(rl.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let am_ok = oa[..m] == ra[..m];
            let t = time_us(&gpu, 10, || { f(); });
            eprintln!("[lmh_rows] m={m} {name:>9}: {t:7.1} us  {:.0} GB/s  speedup {:.2}x  logit_bit_mism={mism}  argmax_eq={am_ok} {:?}",
                (NROWS * (NCOLS + BPR * 2)) as f64 / t / 1e3, t_ref / t, &oa[..m]);
            if mism != 0 || !am_ok {
                fails.push(format!("m={m} {name}: mism={mism} argmax {:?} vs {:?}", &oa[..m], &ra[..m]));
            }
        }
        // Null logits: argmax only.
        unsafe {
            assert_eq!(laiath_qwen4moe_lm_head_rows_q8_0(sc, va, xp, std::ptr::null_mut(), ao, NROWS as i32, NCOLS as i32, m as i32), 0);
        }
        gpu.sync();
        let mut oa = vec![0i32; M_MAX];
        out_am.copy_to_host(&mut oa).unwrap();
        if oa[..m] != ra[..m] {
            fails.push(format!("m={m} null-logits argmax {:?} vs {:?}", &oa[..m], &ra[..m]));
        }
    }
    // Bad args are refused without launching.
    unsafe {
        let (sc, va, xp, ao) = (w.sc.as_ptr(), w.va.as_ptr(), x.as_ptr(), out_am.as_mut_ptr());
        assert_eq!(laiath_qwen4moe_lm_head_rows_q8_0(sc, va, xp, std::ptr::null_mut(), ao, NROWS as i32, NCOLS as i32, 81), -4);
        // d-b70-igpu-dgpu-split: main's kernel (`*_dgpu`, every device but PTL) keeps main's 1..=20 contract.
        if !laiath_kernels::gpu::q4m_igpu_batch_kernels() {
            assert_eq!(laiath_qwen4moe_lm_head_rows_q8_0(sc, va, xp, std::ptr::null_mut(), ao, NROWS as i32, NCOLS as i32, 21), -4);
        }
        assert_eq!(laiath_qwen4moe_lm_head_rows_q8_0(sc, va, xp, std::ptr::null_mut(), ao, NROWS as i32, 2000, 2), -4);
        assert_eq!(laiath_qwen4moe_lm_head_rows_q8_0(sc, va, xp.add(1), std::ptr::null_mut(), ao, NROWS as i32, NCOLS as i32, 2), -4);
    }
    assert!(fails.is_empty(), "lm_head rows kernel differs from the per-row loop:\n{}", fails.join("\n"));
}
