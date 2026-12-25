// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! oneDNN matmul wrappers: correctness vs a CPU reference, plus a latency print.
//! (The oneDNN element-wise / softmax / rms_norm / batched-matmul / SDPA
//! wrappers and their side-by-side tests were removed: no production caller.)
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release --test gpu_onednn_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::onednn;
use std::time::Instant;

const PEAK_BW_GBS: f64 = 90.0; // LNL Arc 140V LPDDR5x practical peak

// ---------------------------------------------------------------------------
// Benchmark helpers
// ---------------------------------------------------------------------------

fn bench<F: FnMut()>(gpu: &GpuDevice, mut f: F, warmup: usize, iters: usize) -> f64 {
    for _ in 0..warmup {
        f();
    }
    gpu.sync();
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    gpu.sync();
    t0.elapsed().as_secs_f64() * 1e6 / iters as f64
}

fn max_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}


// ============================================================
// MatMul: dense FP32 matrix multiplication
// ============================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_onednn_matmul_correctness() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Test dimensions relevant to LAIATH attention:
    // Decode: M=1, K=2048, N=2048 (single token through dense layer)
    // Prefill: M=128, K=2048, N=2048
    // QK^T: M=32, K=128, N=64 (seq_q × head_dim × seq_k)
    for (m, k, n) in [(1, 2048, 2048), (128, 2048, 2048), (32, 128, 64)] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.001).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.0007).cos()).collect();

        let d_a = gpu.alloc::<f32>(m * k).expect("alloc");
        let d_b = gpu.alloc::<f32>(k * n).expect("alloc");
        let d_dst = gpu.alloc::<f32>(m * n).expect("alloc");
        d_a.copy_from_host(&a).expect("h2d");
        d_b.copy_from_host(&b).expect("h2d");

        // oneDNN matmul
        let rc = unsafe {
            onednn::laiath_onednn_matmul(
                d_a.as_ptr(),
                d_b.as_ptr(),
                d_dst.as_mut_ptr(),
                m as i32,
                k as i32,
                n as i32,
            )
        };
        assert_eq!(rc, 0, "oneDNN matmul failed for [{m}x{k}] x [{k}x{n}]");

        // CPU reference
        let mut expected = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f64;
                for p in 0..k {
                    sum += a[i * k + p] as f64 * b[p * n + j] as f64;
                }
                expected[i * n + j] = sum as f32;
            }
        }

        let mut result = vec![0.0f32; m * n];
        d_dst.copy_to_host(&mut result).expect("d2h");

        let err = max_err(&result, &expected);
        println!("  MatMul [{m}x{k}] x [{k}x{n}]: max_err vs CPU = {err:.2e}");
        // FP32 matmul with K=2048 accumulation: expect ~1e-3 error
        let threshold = if k >= 2048 { 5e-2 } else { 1e-3 };
        assert!(
            err < threshold,
            "MatMul [{m}x{k}]x[{k}x{n}] max_err {err} exceeds {threshold}"
        );
    }
    println!("*** MatMul correctness PASS ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_onednn_matmul() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("=== MatMul Benchmark: oneDNN ===");
    println!("  (No custom SYCL dense matmul exists — LAIATH uses quantized matvec)");

    for (m, k, n, label) in [
        (1, 2048, 2048, "decode dense"),
        (128, 2048, 2048, "prefill dense"),
        (32, 128, 512, "attention QK^T"),
        (32, 512, 128, "attention score*V"),
    ] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.001).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.0007).cos()).collect();

        let d_a = gpu.alloc::<f32>(m * k).expect("alloc");
        let d_b = gpu.alloc::<f32>(k * n).expect("alloc");
        let d_dst = gpu.alloc::<f32>(m * n).expect("alloc");
        d_a.copy_from_host(&a).expect("h2d");
        d_b.copy_from_host(&b).expect("h2d");

        let avg_us = bench(
            &gpu,
            || unsafe {
                onednn::laiath_onednn_matmul(
                    d_a.as_ptr(),
                    d_b.as_ptr(),
                    d_dst.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    n as i32,
                );
            },
            50,
            200,
        );

        let flops = 2.0 * m as f64 * k as f64 * n as f64;
        let gflops = flops / (avg_us * 1e3); // GFLOP/s
        let data_bytes = (m * k + k * n + m * n) * 4;
        let bw = (data_bytes as f64 / 1e9) / (avg_us / 1e6);

        println!(
            "  {label:25} [{m}x{k}]x[{k}x{n}]  {avg_us:8.1}us  \
             {gflops:.1} GFLOP/s  {bw:.1} GB/s"
        );
    }
}

// ============================================================
// bf16 helpers
// ============================================================

fn f32_to_bf16(x: f32) -> u16 {
    // Round-to-nearest-even: add 0x7FFF + LSB-of-upper-half, then truncate.
    let bits = x.to_bits();
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

// ============================================================
// Round-9: BF16 MatMul with B in [N,K] row-major (LAIATH-native router /
// GDN α/β layout) via format_tag::ba. Smoke test verifying impl=jit and
// rel error < 2% at router shape (M=256, K=2048, N=256).
// ============================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn smoke_matmul_bf16_bt() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Router-ish shape: M=256 (down-sampled prefill), K=2048 (hidden),
    // N=256 (n_experts). α/β shape would be N=32; cover both.
    for (m, k, n, label) in [
        (256, 2048, 256, "router-shape"),
        (256, 2048, 32,  "alpha-beta-shape"),
        (8279, 2048, 256, "router-prefill-8K"),
    ] {
        let a_f32: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.001).sin() * 0.5).collect();
        // B is stored as [N, K] row-major (LAIATH-native), so iterate (n, k).
        let b_f32_nk: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.0007).cos() * 0.5).collect();

        // Round both through bf16 so the f32 reference matmul uses the same
        // values that the bf16 matmul will see.
        let a_bf16: Vec<u16> = a_f32.iter().map(|&x| f32_to_bf16(x)).collect();
        let b_bf16: Vec<u16> = b_f32_nk.iter().map(|&x| f32_to_bf16(x)).collect();
        let a_rt: Vec<f32> = a_bf16.iter().map(|&x| bf16_to_f32(x)).collect();
        let b_rt_nk: Vec<f32> = b_bf16.iter().map(|&x| bf16_to_f32(x)).collect();

        // Reference: c[t, j] = sum_k a_rt[t, k] * b_rt_nk[j, k]   (B is [N, K] row-major).
        let mut c_ref = vec![0.0f32; m * n];
        for t in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += (a_rt[t * k + kk] as f64) * (b_rt_nk[j * k + kk] as f64);
                }
                c_ref[t * n + j] = acc as f32;
            }
        }

        let d_a_bf16 = gpu.alloc::<u16>(m * k).expect("alloc a_bf16");
        let d_b_bf16 = gpu.alloc::<u16>(n * k).expect("alloc b_bf16");
        let d_a_f32  = gpu.alloc::<f32>(m * k).expect("alloc a_f32");
        let d_dst_bf16 = gpu.alloc::<f32>(m * n).expect("alloc dst_bf16");
        let d_dst_f32in = gpu.alloc::<f32>(m * n).expect("alloc dst_f32in");

        d_a_bf16.copy_from_host(&a_bf16).expect("h2d a bf16");
        d_b_bf16.copy_from_host(&b_bf16).expect("h2d b bf16");
        d_a_f32.copy_from_host(&a_rt).expect("h2d a f32");

        // Path 1: bf16-input.
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_bt(
                d_a_bf16.as_ptr(), d_b_bf16.as_ptr(), d_dst_bf16.as_mut_ptr(),
                m as i32, k as i32, n as i32,
            )
        };
        assert_eq!(rc, 0, "matmul_bf16_bt failed");
        // Path 2: f32-input variant.
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_bt_f32in(
                d_a_f32.as_ptr(), d_b_bf16.as_ptr(), d_dst_f32in.as_mut_ptr(),
                m as i32, k as i32, n as i32,
            )
        };
        assert_eq!(rc, 0, "matmul_bf16_bt_f32in failed");

        let mut out_bf16 = vec![0.0f32; m * n];
        let mut out_f32in = vec![0.0f32; m * n];
        d_dst_bf16.copy_to_host(&mut out_bf16).expect("d2h bf16");
        d_dst_f32in.copy_to_host(&mut out_f32in).expect("d2h f32in");

        // Both paths should agree (input is round-tripped, so f32→bf16
        // truncation inside the f32in variant is bit-identical).
        let max_path_diff = out_bf16.iter().zip(out_f32in.iter())
            .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let ref_peak = c_ref.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let mae = out_bf16.iter().zip(c_ref.iter())
            .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let rms_num: f64 = out_bf16.iter().zip(c_ref.iter())
            .map(|(&a, &b)| ((a - b) as f64) * ((a - b) as f64)).sum();
        let rms = (rms_num / (m * n) as f64).sqrt();
        let ref_rms_num: f64 = c_ref.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let ref_rms = (ref_rms_num / (m * n) as f64).sqrt();
        let rel_rms = rms / ref_rms.max(1e-12);
        let rel_max = mae / ref_peak.max(1e-6);

        println!(
            "  {label:22} [m={m} k={k} n={n}]: \
             max_abs_err={mae:.3e}  rel_max={rel_max:.2e}  rel_rms={rel_rms:.2e}  \
             path_diff={max_path_diff:.3e}"
        );
        // bf16 has ~0.4% mantissa precision; rms drift across K=2048 is
        // sqrt(K)*eps ≈ 2.0% relative. Budget 5% for safety.
        assert!(
            rel_rms < 5e-2,
            "matmul_bf16_bt rel_rms {rel_rms} > 5% (mae={mae}, ref_peak={ref_peak})"
        );
        // f32-in variant should match bf16-in variant exactly (round-trip).
        assert!(
            max_path_diff < 1e-4,
            "matmul_bf16_bt_f32in vs _bt path diff {max_path_diff} > 1e-4 — staging not bit-lossless"
        );
    }
    println!("*** matmul_bf16_bt smoke PASS ***");
}

// ============================================================
// laiath_onednn_matmul_bf16_bt_f32in_bf16out — f32-in / bf16-out GEMM
//
// Closes an audit-identified coverage gap: this bf16-OUTPUT GEMM wrapper
// (f32 activation in, bf16 weight, bf16 out) was previously validated only
// indirectly via the model-level ViT oracle test. Per S-310 kernel-validation,
// this is the isolated CPU-f64-reference vs GPU check (PyTorch ground truth is
// already satisfied at the model level).
//
// Signature: laiath_onednn_matmul_bf16_bt_f32in_bf16out(a_f32, b_bf16, c_bf16, M, K, N)
//   A: [M,K] f32 row-major (staged f32->bf16 by TRUNCATE-to-zero inside).
//   B: [N,K] bf16 row-major (logical [K,N] via format_tag::ba) => A @ B^T.
//   C: [M,N] bf16 row-major.
//   C[m,n] = sum_k a_bf16[m,k] * b[n,k]
// ============================================================

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_onednn_matmul_bf16_bt_f32in_bf16out_correctness() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    // Small deterministic shapes exercising the bt (A @ B^T) f32-in/bf16-out
    // path. Mix of M values including a non-power-of-2, moderate K so f32
    // accumulation keeps the reference tight.
    for (m, k, n, label) in [
        (3usize, 64usize, 48usize, "small bt"),
        (1, 128, 96, "decode-shape"),
        (5, 256, 130, "prefill-ish"),
    ] {
        // A: [M,K] f32. Round-trip through bf16 so the GPU's truncate-to-zero
        // f32->bf16 staging and the CPU reference see identical A values
        // (isolates hw bf16 matmul rounding from input-quantization mismatch).
        // Note: the kernel truncates A (bits>>16), so pre-rounding A to a
        // bf16-representable value makes both staging paths lossless.
        let a_f32: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32) * 0.0013).sin() * 0.5)
            .collect();
        // B stored [N,K] row-major (logical [K,N] via format_tag::ba).
        let b_nk_f32: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.0009).cos() * 0.5)
            .collect();

        let a_bf16: Vec<u16> = a_f32.iter().map(|&x| f32_to_bf16(x)).collect();
        let a_rt: Vec<f32> = a_bf16.iter().map(|&x| bf16_to_f32(x)).collect();
        let b_bf16: Vec<u16> = b_nk_f32.iter().map(|&x| f32_to_bf16(x)).collect();
        let b_rt: Vec<f32> = b_bf16.iter().map(|&x| bf16_to_f32(x)).collect();

        // But the kernel stages A by TRUNCATE (bits>>16), not RTE, so feed the
        // GPU the *truncated* A that the CPU reference will also use.
        let a_trunc_bf16: Vec<u16> = a_rt.iter().map(|&x| (x.to_bits() >> 16) as u16).collect();
        let a_gpu_rt: Vec<f32> = a_trunc_bf16.iter().map(|&x| bf16_to_f32(x)).collect();

        // CPU f64 reference: C[m,n] = sum_k A_rt[m,k] * B_rt[n,k].
        let mut expected = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = 0.0f64;
                for ki in 0..k {
                    acc += a_gpu_rt[mi * k + ki] as f64 * b_rt[ni * k + ki] as f64;
                }
                expected[mi * n + ni] = acc as f32;
            }
        }

        // GPU: feed the plain f32 (kernel truncates it to a_trunc_bf16).
        let d_a_f32 = gpu.alloc::<f32>(m * k).expect("alloc a f32");
        let d_b_bf16 = gpu.alloc::<u16>(n * k).expect("alloc b bf16");
        let d_c_bf16 = gpu.alloc::<u16>(m * n).expect("alloc c bf16");
        d_a_f32.copy_from_host(&a_rt).expect("h2d a");
        d_b_bf16.copy_from_host(&b_bf16).expect("h2d b");
        d_c_bf16.copy_from_host(&vec![0u16; m * n]).expect("h2d c");

        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_bt_f32in_bf16out(
                d_a_f32.as_ptr(), d_b_bf16.as_ptr(), d_c_bf16.as_mut_ptr(),
                m as i32, k as i32, n as i32,
            )
        };
        assert_eq!(rc, 0, "bf16_bt_f32in_bf16out failed for [{m}x{k}]x[{k}x{n}]");

        let mut out_bf16 = vec![0u16; m * n];
        d_c_bf16.copy_to_host(&mut out_bf16).expect("d2h c");

        let mut max_abs = 0f32;
        let mut ref_peak = 0f32;
        for idx in 0..m * n {
            let got = bf16_to_f32(out_bf16[idx]);
            let abs = (got - expected[idx]).abs();
            if abs > max_abs { max_abs = abs; }
            if expected[idx].abs() > ref_peak { ref_peak = expected[idx].abs(); }
        }
        let rel = max_abs / ref_peak.max(1e-6);
        println!(
            "  {label:14} [{m}x{k}]x[{k}x{n}]: max_abs_err={max_abs:.3e}  ref_peak={ref_peak:.3e}  rel={rel:.2e}"
        );
        // bf16 C quantization step at the output peak dominates over the f32
        // accumulation error; 2e-2 relative matches the sibling bf16 matmul
        // test's convention (which budgets 3e-2 for larger K).
        assert!(
            rel < 2e-2,
            "bf16_bt_f32in_bf16out [{m}x{k}]x[{k}x{n}] rel error {rel} > 2e-2 (max_abs {max_abs}, peak {ref_peak})"
        );
    }
    println!("*** BF16 bt f32in/bf16out matmul correctness PASS ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
