// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! T4 correctness + perf harness for the GDN alpha/beta f32-weight bf16io
//! matvec kernel — called per GDN layer per decode step for ssm_alpha and
//! ssm_beta projections in Qwen3.6 (both are stored as plain f32).
//!
//! Kernel: `laiath_matvec_f32w_bf16io` (element_wise_int4.cpp:814)
//!   Structure: nd_range<1>(nrows * 16, 16) — one warp (WARP_SIZE=16) per row
//!   bf16 input auto-upcast to f32, f32 accumulator, bf16 rounded store
//!
//! Also benches the multi-M (verify) variant:
//!   `laiath_matvec_f32w_bf16io_m` (element_wise_int4.cpp:842)
//!
//! Production shape for Qwen3.6:
//!   nrows = n_v_heads = 32
//!   ncols = hidden_size = 2048
//! Per-launch weight = 32 * 2048 * 4 B = 256 KB (tiny!)
//! Call rate = 60/step (30 GDN layers × 2 projections) for m=1 AR decode,
//! same 60/step for m=3 MTP verify (via the _m variant).
//!
//! At 112 GB/s roofline, BW-limit = 256 KB / 112 GB/s = **2.3 µs**. The
//! unitrace E2E shows ~24 us/call — 10× above ideal — so there's likely
//! launch overhead or occupancy issues.
//!
//! Run:
//!   . <path-to>/oneapi_env.sh
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test gdn_f32w_bf16io_harness -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use std::time::Instant;

const HIDDEN:    usize = 2048;
const N_V_HEADS: usize = 32;

const PEAK_BW_GBS: f64 = 112.0;

fn f32_to_bf16(x: f32) -> u16 { half::bf16::from_f32(x).to_bits() }
fn bf16_to_f32(bits: u16) -> f32 { half::bf16::from_bits(bits).to_f32() }

// ---------- CPU references ----------
fn cpu_matvec_f32w_bf16io(
    weight: &[f32], input_bf16: &[u16],
    nrows: usize, ncols: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; nrows];
    for row in 0..nrows {
        let mut sum = 0f32;
        for j in 0..ncols {
            sum += weight[row * ncols + j] * bf16_to_f32(input_bf16[j]);
        }
        out[row] = f32_to_bf16(sum);
    }
    out
}

fn cpu_matvec_f32w_bf16io_m(
    weight: &[f32], input_bf16: &[u16],
    nrows: usize, ncols: usize, m: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; m * nrows];
    for t in 0..m {
        for row in 0..nrows {
            let mut sum = 0f32;
            for j in 0..ncols {
                sum += weight[row * ncols + j] * bf16_to_f32(input_bf16[t * ncols + j]);
            }
            out[t * nrows + row] = f32_to_bf16(sum);
        }
    }
    out
}

// ---------- bench helper ----------
fn bench_sweep<F: FnMut(usize)>(
    gpu: &GpuDevice,
    mut f: F, warmup_sweeps: usize, sweeps: usize, nbuf: usize,
) -> f64 {
    for _ in 0..warmup_sweeps {
        for bi in 0..nbuf { f(bi); }
        gpu.sync();
    }
    let mut per_call_us: Vec<f64> = Vec::with_capacity(sweeps);
    for _ in 0..sweeps {
        let t0 = Instant::now();
        for bi in 0..nbuf { f(bi); }
        gpu.sync();
        let el = t0.elapsed();
        per_call_us.push(el.as_secs_f64() * 1e6 / nbuf as f64);
    }
    per_call_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    per_call_us[sweeps / 2]
}

fn report(name: &str, avg_us: f64, weight_bytes: usize, act_in: usize, act_out: usize) {
    let data = weight_bytes + act_in + act_out;
    let bw = (data as f64 / 1e9) / (avg_us / 1e6);
    let pct = bw / PEAK_BW_GBS * 100.0;
    let bw_limit = (data as f64 / (PEAK_BW_GBS * 1e9)) * 1e6;
    println!();
    println!("=== {name} ===");
    println!("  weight/launch: {} KB", weight_bytes / 1024);
    println!("  avg time:      {:.2} us", avg_us);
    println!("  BW:            {:.1} GB/s ({:.1}% of {})", bw, pct, PEAK_BW_GBS as u32);
    println!("  BW-limit:      {:.2} us   ratio {:.2}x", bw_limit, avg_us / bw_limit);
}

fn accuracy_check_bf16(name: &str, gpu: &[u16], cpu: &[u16]) {
    let mut diffs = 0usize;
    let mut max_abs = 0f32;
    let mut max_idx = 0usize;
    for i in 0..gpu.len() {
        if gpu[i] != cpu[i] {
            diffs += 1;
            let abs = (bf16_to_f32(gpu[i]) - bf16_to_f32(cpu[i])).abs();
            if abs > max_abs { max_abs = abs; max_idx = i; }
        }
    }
    println!("  [{name}] bf16 diffs={}/{}  max_abs={:.3e}  idx={} gpu=0x{:04x} cpu=0x{:04x}",
        diffs, gpu.len(), max_abs, max_idx, gpu[max_idx], cpu[max_idx]);
    let bad = diffs as f64 / gpu.len() as f64;
    assert!(bad < 0.01, "[{name}] bf16 diff rate {:.3}% > 1%", bad * 100.0);
    assert!(max_abs < 1e-2, "[{name}] bf16 max_abs {max_abs} > 1e-2");
}

// ============================================================
// Correctness m=1
// ============================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_f32w_bf16io_m1() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 32usize; let ncols = 512usize;
    let weight: Vec<f32> = (0..nrows*ncols).map(|i| ((i as f32) * 0.001).sin() * 0.1).collect();
    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.02).cos())).collect();

    let d_w = gpu.alloc::<f32>(weight.len()).unwrap(); d_w.copy_from_host(&weight).unwrap();
    let d_in = gpu.alloc::<u16>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_out = gpu.alloc::<u16>(nrows).unwrap();

    unsafe {
        let rc = laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io(
            d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
            nrows as i32, ncols as i32);
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0u16; nrows];
    d_out.copy_to_host(&mut gpu_out).unwrap();

    let cpu_out = cpu_matvec_f32w_bf16io(&weight, &input, nrows, ncols);
    accuracy_check_bf16("f32w_bf16io_m1", &gpu_out, &cpu_out);
}

// ============================================================
// Correctness m=1 @ production shape (exercises ESIMD fast path)
// ============================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_f32w_bf16io_m1_prod_shape() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = N_V_HEADS; let ncols = HIDDEN;     // 32 x 2048
    let weight: Vec<f32> = (0..nrows*ncols).map(|i| ((i as f32) * 0.001).sin() * 0.1).collect();
    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.02).cos())).collect();

    let d_w = gpu.alloc::<f32>(weight.len()).unwrap(); d_w.copy_from_host(&weight).unwrap();
    let d_in = gpu.alloc::<u16>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_out = gpu.alloc::<u16>(nrows).unwrap();

    unsafe {
        let rc = laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io(
            d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
            nrows as i32, ncols as i32);
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0u16; nrows];
    d_out.copy_to_host(&mut gpu_out).unwrap();

    let cpu_out = cpu_matvec_f32w_bf16io(&weight, &input, nrows, ncols);
    accuracy_check_bf16("f32w_bf16io_m1_prod", &gpu_out, &cpu_out);
}

// ============================================================
// Correctness m=3 (MTP verify)
// ============================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_f32w_bf16io_m3() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 32usize; let ncols = 512usize; let m = 3usize;
    let weight: Vec<f32> = (0..nrows*ncols).map(|i| ((i as f32) * 0.001).sin() * 0.1).collect();
    let input: Vec<u16> = (0..m*ncols).map(|i| f32_to_bf16(((i as f32) * 0.02).cos())).collect();

    let d_w = gpu.alloc::<f32>(weight.len()).unwrap(); d_w.copy_from_host(&weight).unwrap();
    let d_in = gpu.alloc::<u16>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_out = gpu.alloc::<u16>(m * nrows).unwrap();

    unsafe {
        let rc = laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io_m(
            d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
            nrows as i32, ncols as i32, m as i32);
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0u16; m * nrows];
    d_out.copy_to_host(&mut gpu_out).unwrap();

    let cpu_out = cpu_matvec_f32w_bf16io_m(&weight, &input, nrows, ncols, m);
    accuracy_check_bf16("f32w_bf16io_m3", &gpu_out, &cpu_out);
}

// ============================================================
// Correctness m=3 @ production shape (exercises ESIMD fast path)
// ============================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_f32w_bf16io_m3_prod_shape() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = N_V_HEADS; let ncols = HIDDEN; let m = 3usize;
    let weight: Vec<f32> = (0..nrows*ncols).map(|i| ((i as f32) * 0.001).sin() * 0.1).collect();
    let input: Vec<u16> = (0..m*ncols).map(|i| f32_to_bf16(((i as f32) * 0.02).cos())).collect();

    let d_w = gpu.alloc::<f32>(weight.len()).unwrap(); d_w.copy_from_host(&weight).unwrap();
    let d_in = gpu.alloc::<u16>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_out = gpu.alloc::<u16>(m * nrows).unwrap();

    unsafe {
        let rc = laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io_m(
            d_w.as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
            nrows as i32, ncols as i32, m as i32);
        assert_eq!(rc, 0);
    }
    let mut gpu_out = vec![0u16; m * nrows];
    d_out.copy_to_host(&mut gpu_out).unwrap();

    let cpu_out = cpu_matvec_f32w_bf16io_m(&weight, &input, nrows, ncols, m);
    accuracy_check_bf16("f32w_bf16io_m3_prod", &gpu_out, &cpu_out);
}

// ============================================================
// Correctness: fused α+β multi-M @ Qwen3.8-27B-Dense shape
// nrows = n_v_heads = 48, ncols = hidden_size = 5120 (NOT a multiple of
// 2048 → exercises the scalar sub-group FALLBACK inside
// laiath_matvec_f32w_bf16io_m_ab, which no prior test covered).
// ============================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn correctness_f32w_bf16io_m_ab_qwen38_shape() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = 48usize; let ncols = 5120usize; let m = 64usize;
    let wa: Vec<f32> = (0..nrows*ncols).map(|i| ((i as f32) * 0.001).sin() * 0.1).collect();
    let wb: Vec<f32> = (0..nrows*ncols).map(|i| ((i as f32) * 0.0013).cos() * 0.1).collect();
    let input: Vec<u16> = (0..m*ncols).map(|i| f32_to_bf16(((i as f32) * 0.02).cos())).collect();

    let d_wa = gpu.alloc::<f32>(wa.len()).unwrap(); d_wa.copy_from_host(&wa).unwrap();
    let d_wb = gpu.alloc::<f32>(wb.len()).unwrap(); d_wb.copy_from_host(&wb).unwrap();
    let d_in = gpu.alloc::<u16>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_a = gpu.alloc::<u16>(m * nrows).unwrap();
    let d_b = gpu.alloc::<u16>(m * nrows).unwrap();

    unsafe {
        let rc = laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io_m_ab(
            d_wa.as_ptr(), d_wb.as_ptr(), d_in.as_ptr(),
            d_a.as_mut_ptr(), d_b.as_mut_ptr(),
            nrows as i32, ncols as i32, m as i32);
        assert_eq!(rc, 0);
    }
    gpu.sync();
    let mut ga = vec![0u16; m * nrows]; d_a.copy_to_host(&mut ga).unwrap();
    let mut gb = vec![0u16; m * nrows]; d_b.copy_to_host(&mut gb).unwrap();
    let nz_a = ga.iter().filter(|&&x| x != 0).count();
    let nz_b = gb.iter().filter(|&&x| x != 0).count();
    println!("  [m_ab_qwen38] nonzero alpha={}/{} beta={}/{}", nz_a, ga.len(), nz_b, gb.len());
    assert!(nz_a > 0, "alpha output is ALL ZERO");
    assert!(nz_b > 0, "beta output is ALL ZERO");

    let ca = cpu_matvec_f32w_bf16io_m(&wa, &input, nrows, ncols, m);
    let cb = cpu_matvec_f32w_bf16io_m(&wb, &input, nrows, ncols, m);
    accuracy_check_bf16("m_ab_qwen38_alpha", &ga, &ca);
    accuracy_check_bf16("m_ab_qwen38_beta",  &gb, &cb);
}

// ============================================================
// Perf m=1
// ============================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_f32w_bf16io_m1_production_shape() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = N_V_HEADS;     // 32
    let ncols = HIDDEN;        // 2048

    // Per-launch weight = 256 KB — tiny. NBUF needs to be large enough that
    // NBUF * 256 KB >> BMG L3 (~16 MB). NBUF=1024 → 256 MB working set.
    const NBUF: usize = 1024;
    let mut bufs: Vec<laiath_kernels::gpu::DeviceBuffer<f32>> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let weight: Vec<f32> = (0..nrows*ncols)
            .map(|k| (((k + i * 1000) as f32) * 0.001).sin() * 0.1)
            .collect();
        let d_w = gpu.alloc::<f32>(weight.len()).unwrap();
        d_w.copy_from_host(&weight).unwrap();
        bufs.push(d_w);
    }

    let input: Vec<u16> = (0..ncols).map(|i| f32_to_bf16(((i as f32) * 0.001).sin())).collect();
    let d_in = gpu.alloc::<u16>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_out = gpu.alloc::<u16>(nrows).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        unsafe {
            let rc = laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io(
                bufs[bi].as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                nrows as i32, ncols as i32);
            assert_eq!(rc, 0);
        }
    }, 2, 20, NBUF);

    let weight_bytes = nrows * ncols * 4;
    let act_in  = ncols * 2;
    let act_out = nrows * 2;
    report("T4.a: GDN alpha/beta f32w bf16io m=1 (32 x 2048)",
           avg_us, weight_bytes, act_in, act_out);
}

// ============================================================
// Perf m=3 (MTP verify)
// ============================================================
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bench_f32w_bf16io_m3_production_shape() {
    let gpu = GpuDevice::init().unwrap();
    let nrows = N_V_HEADS;
    let ncols = HIDDEN;
    let m = 3usize;

    const NBUF: usize = 1024;
    let mut bufs: Vec<laiath_kernels::gpu::DeviceBuffer<f32>> = Vec::with_capacity(NBUF);
    for i in 0..NBUF {
        let weight: Vec<f32> = (0..nrows*ncols)
            .map(|k| (((k + i * 1000) as f32) * 0.001).sin() * 0.1)
            .collect();
        let d_w = gpu.alloc::<f32>(weight.len()).unwrap();
        d_w.copy_from_host(&weight).unwrap();
        bufs.push(d_w);
    }

    let input: Vec<u16> = (0..m*ncols).map(|i| f32_to_bf16(((i as f32) * 0.001).sin())).collect();
    let d_in = gpu.alloc::<u16>(input.len()).unwrap(); d_in.copy_from_host(&input).unwrap();
    let d_out = gpu.alloc::<u16>(m * nrows).unwrap();

    let avg_us = bench_sweep(&gpu, |bi| {
        unsafe {
            let rc = laiath_kernels::elementwise_q4_0::laiath_matvec_f32w_bf16io_m(
                bufs[bi].as_ptr(), d_in.as_ptr(), d_out.as_mut_ptr(),
                nrows as i32, ncols as i32, m as i32);
            assert_eq!(rc, 0);
        }
    }, 2, 20, NBUF);

    let weight_bytes = nrows * ncols * 4;
    let act_in  = m * ncols * 2;
    let act_out = m * nrows * 2;
    report("T4.b: GDN alpha/beta f32w bf16io m=3 (32 x 2048)",
           avg_us, weight_bytes, act_in, act_out);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
