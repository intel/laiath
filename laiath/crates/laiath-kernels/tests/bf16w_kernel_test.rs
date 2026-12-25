// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! BF16-weight (ggml type 30) matvec / GEMM vs a CPU oracle (task
//! 11-10-qwen38-flash-next-iq2xs-s1-quality, plan.md s7 K4; design doc
//! LAIATH PR #1795, K4-bf16.md).
//!
//! Oracle: weight bf16 -> f32 (exact), activations RNE-rounded to bf16 (the
//! kernels' documented operand rounding), f64 dot. Gates per token row:
//! rel-L2 err <= 1e-3 and cosine >= 0.9999; NaN guard; a guard row past m keeps
//! its sentinel; run-to-run bit-exact (8 runs); shape-guard rc = -4.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test bf16w_kernel_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::bf16w::{laiath_bf16w_gemm_dpas_f32io, laiath_bf16w_gemm_f32io, laiath_bf16w_matvec_f32io_m};
use laiath_kernels::gpu::GpuDevice;

const R2R_RUNS: usize = 8;

// Qwen3.8 flash-next BF16 tensors, (nrows = ne1, ncols = ne0).
const TARGET_SHAPES: &[(usize, usize, &str)] = &[
    (320, 10240, "hc_down"),
    (10240, 320, "hc_up"),
    (4, 10240, "hc_inject"),
    (512, 2560, "indexer_q / router"),
    (128, 2560, "indexer_k"),
    (10240, 2560, "ple_key"),
    (2560, 2560, "ple_value"),
    (48, 2560, "ssm_alpha/beta"),
    (1, 2560, "ffn_gate_inp_shexp"),
];

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1) }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 { ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
    fn f32s(&mut self, n: usize) -> Vec<f32> { (0..n).map(|_| self.unit()).collect() }
}

fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}
fn bf16_val(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

/// ref[t, r] = sum_k W[r, k] * bf16(x[t, k]) in f64.
fn ref_gemm(w: &[u16], x: &[f32], m: usize, nrows: usize, ncols: usize) -> Vec<f64> {
    let wf: Vec<f64> = w.iter().map(|&b| bf16_val(b) as f64).collect();
    let xr: Vec<f64> = x.iter().map(|&v| bf16_val(bf16_bits(v)) as f64).collect();
    let mut out = vec![0f64; m * nrows];
    for t in 0..m {
        let xt = &xr[t * ncols..(t + 1) * ncols];
        for r in 0..nrows {
            let wr = &wf[r * ncols..(r + 1) * ncols];
            out[t * nrows + r] = wr.iter().zip(xt).map(|(a, b)| a * b).sum();
        }
    }
    out
}

fn check_rows(tag: &str, gpu: &[f32], refv: &[f64], m: usize, nrows: usize) {
    let nan = gpu.iter().filter(|v| !v.is_finite()).count();
    assert_eq!(nan, 0, "{tag}: {nan} non-finite outputs");
    let (mut worst_rel, mut worst_cos) = (0f64, 1f64);
    for t in 0..m {
        let g = &gpu[t * nrows..(t + 1) * nrows];
        let r = &refv[t * nrows..(t + 1) * nrows];
        let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
        for i in 0..nrows {
            let gi = g[i] as f64;
            e2 += (gi - r[i]) * (gi - r[i]);
            r2 += r[i] * r[i];
            g2 += gi * gi;
            gr += gi * r[i];
        }
        let rel = (e2 / r2.max(1e-30)).sqrt();
        let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
        worst_rel = worst_rel.max(rel);
        worst_cos = worst_cos.min(cos);
        assert!(rel <= 1e-3, "{tag}: token {t} rel-L2 err {rel:.3e} > 1e-3");
        assert!(cos >= 0.9999, "{tag}: token {t} cosine {cos:.6} < 0.9999");
    }
    println!("  {tag}: worst rel-L2 {worst_rel:.3e} worst cosine {worst_cos:.8}");
}

fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() }

type Entry = unsafe fn(*const u16, *const f32, *mut f32, i32, i32, i32) -> i32;

/// The GEMM entry at grain 0 (pre-KD-18 path; row U22).
unsafe fn gemm_grain0(w: *const u16, x: *const f32, y: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    unsafe { laiath_bf16w_gemm_f32io(w, x, y, m, nrows, ncols, 0) }
}

/// Run one (entry, shape, m) case: oracle gates, guard row, R2R.
fn run_case(gpu: &GpuDevice, rng: &mut Rng, entry: Entry, name: &str,
            w: &[u16], dw: &laiath_kernels::gpu::DeviceBuffer<u16>, nrows: usize, ncols: usize, m: usize) {
    let x = rng.f32s(m * ncols);
    let refv = ref_gemm(w, &x, m, nrows, ncols);
    let dx = gpu.alloc::<f32>(m * ncols).unwrap();
    let dy = gpu.alloc::<f32>((m + 1) * nrows).unwrap();
    dx.copy_from_host(&x).unwrap();
    let sentinel = f32::from_bits(0x7F80_00A5);
    dy.copy_from_host(&vec![sentinel; (m + 1) * nrows]).unwrap();
    let run = || {
        let rc = unsafe { entry(dw.as_ptr(), dx.as_ptr(), dy.as_mut_ptr(), m as i32, nrows as i32, ncols as i32) };
        assert_eq!(rc, 0, "{name} rc");
        let mut h = vec![0f32; (m + 1) * nrows];
        dy.copy_to_host(&mut h).unwrap();
        h
    };
    let h = run();
    assert!(h[m * nrows..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "{name} wrote past m rows");
    check_rows(&format!("{name} {nrows}x{ncols} m={m}"), &h[..m * nrows], &refv, m, nrows);
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || f32_bytes(&run()));
}

fn upload_weight(gpu: &GpuDevice, rng: &mut Rng, nrows: usize, ncols: usize)
    -> (Vec<u16>, laiath_kernels::gpu::DeviceBuffer<u16>) {
    let w: Vec<u16> = (0..nrows * ncols).map(|_| bf16_bits(rng.unit())).collect();
    let dw = gpu.alloc::<u16>(w.len()).unwrap();
    dw.copy_from_host(&w).unwrap();
    (w, dw)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bf16w_matvec_vs_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(30);
    for &(nrows, ncols, label) in TARGET_SHAPES {
        println!(" shape {label}");
        let (w, dw) = upload_weight(&gpu, &mut rng, nrows, ncols);
        for &m in &[1usize, 2, 3, 8] {
            run_case(&gpu, &mut rng, laiath_bf16w_matvec_f32io_m, "matvec_m", &w, &dw, nrows, ncols, m);
        }
    }
    // Shape guards: m out of [1,80] (KB7: cap 8 -> 80), ncols % 64 != 0, nrows < 1.
    let d = gpu.alloc::<f32>(4096).unwrap();
    let p = d.as_ptr() as *const u16;
    let rcs = unsafe { [
        laiath_bf16w_matvec_f32io_m(p, d.as_ptr(), d.as_mut_ptr(), 0, 4, 64),
        laiath_bf16w_matvec_f32io_m(p, d.as_ptr(), d.as_mut_ptr(), 81, 4, 64),
        laiath_bf16w_matvec_f32io_m(p, d.as_ptr(), d.as_mut_ptr(), 1, 4, 96),
        laiath_bf16w_matvec_f32io_m(p, d.as_ptr(), d.as_mut_ptr(), 1, 0, 64),
    ] };
    assert_eq!(rcs, [-4, -4, -4, -4], "matvec shape guard rc");
    println!("*** PASS bf16w matvec ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bf16w_gemm_vs_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(31);
    // m = 513 crosses the 512-row staging chunk; capped to the cheaper shapes
    // to bound the f64 CPU oracle time.
    for &(nrows, ncols, label) in TARGET_SHAPES {
        println!(" shape {label}");
        let (w, dw) = upload_weight(&gpu, &mut rng, nrows, ncols);
        let big = nrows * ncols <= 512 * 10240;
        let ms: &[usize] = if big { &[2, 9, 64, 513] } else { &[2, 9, 64] };
        for &m in ms {
            run_case(&gpu, &mut rng, gemm_grain0, "gemm", &w, &dw, nrows, ncols, m);
        }
    }
    // m == 0 is a no-op; shape guards.
    let d = gpu.alloc::<f32>(4096).unwrap();
    let p = d.as_ptr() as *const u16;
    let rcs = unsafe { [
        laiath_bf16w_gemm_f32io(p, d.as_ptr(), d.as_mut_ptr(), 0, 4, 64, 0),
        laiath_bf16w_gemm_f32io(p, d.as_ptr(), d.as_mut_ptr(), -1, 4, 64, 0),
        laiath_bf16w_gemm_f32io(p, d.as_ptr(), d.as_mut_ptr(), 16, 4, 96, 0),
        laiath_bf16w_gemm_f32io(p, d.as_ptr(), d.as_mut_ptr(), 16, 0, 64, 0),
    ] };
    assert_eq!(rcs, [0, -4, -4, -4], "gemm shape guard rc");
    println!("*** PASS bf16w gemm ***");
}

// ─── KD-18 part B (C-GRAIN-ALL, plan.md s18.22/s18.23 B1, DA-37; kd/KD-18-design.md part B) ───

/// The shipped grain: equals `KD16_GRAIN` in gpu_iq4_xs_gemm_test.rs and the host `IQ_GEMM_GRAIN`.
const KD18_GRAIN: usize = 256;

/// qwen4exp BF16 (dtype 30) GEMM shapes reached with m > 1 (N = nrows, K = ncols).
const KD18_BF16_SHAPES: &[(usize, usize, &str)] = &[
    (48, 2560, "ssm_alpha/beta"),
    (320, 10240, "hc_down"),
    (10240, 320, "hc_up"),
    (10240, 2560, "ple_key"),
    (2560, 2560, "ple_value"),
    (512, 2560, "indexer_q"),
    (128, 2560, "indexer_k"),
];

/// U-K2b sub-call row counts: the KD-16 set plus 8 / 9 (the grain-0 ESIMD m <= 8 edge), plus (t549) 4 (MTP
/// verify), 61 (8K prompt tail), 128 / 129 (the DPAS core's small / large tile switch) and 1152 (ssm_alpha m).
const KD18_MS: [usize; 14] = [2, 4, 8, 9, 15, 61, 63, 64, 112, 128, 129, 315, 653, 1152];

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> laiath_kernels::gpu::DeviceBuffer<T> {
    let d = gpu.alloc_device_only::<T>(v.len().max(1)).unwrap();
    if !v.is_empty() { d.copy_from_host(v).unwrap(); }
    d
}

/// Entry call into a fresh output with a NaN-pattern sentinel tail of at least one full row; asserts
/// the tail is untouched (no row written past m) and returns the m*n outputs as u32 bits.
fn sent_call(gpu: &GpuDevice, what: &str, m: usize, n: usize, f: impl FnOnce(*mut f32) -> i32) -> Vec<u32> {
    const SENT: u32 = 0x7FC0_A5A5;
    let pad = n.max(4096);
    let y = upload(gpu, &vec![f32::from_bits(SENT); m * n + pad]);
    let rc = f(y.as_mut_ptr());
    assert_eq!(rc, 0, "{what} m={m}: rc");
    let mut h = vec![0f32; m * n + pad];
    y.copy_to_host(&mut h).unwrap();
    assert!(h[m * n..].iter().all(|v| v.to_bits() == SENT), "{what} m={m}: wrote past row m");
    h[..m * n].iter().map(|v| v.to_bits()).collect()
}

/// Row-invariance matrix for one (entry, shape): `call(r0, m)` vs the m = 2048 reference `r_ref`;
/// m in KD18_MS x r0 in {0,112,1001}; m = 4096 vs its two halves; R2R 8x of (r0 112, m 315). One
/// `KD18-ROW <row> m=<m> r0=<r0> equal=<0|1>` line per compared call. Returns (calls, failing calls).
fn kd18_matrix(row: &str, r_ref: &[u32], n: usize, call: &dyn Fn(usize, usize) -> Vec<u32>) -> (usize, Vec<String>) {
    let (mut calls, mut bad_calls) = (0usize, Vec::<String>::new());
    for &m in &KD18_MS {
        for &r0 in &[0usize, 112, 1001] {
            if r0 + m > 2048 { continue; }
            let got = call(r0, m);
            let bad = got.iter().zip(&r_ref[r0 * n..(r0 + m) * n]).filter(|(a, b)| a != b).count();
            println!("KD18-ROW {row} m={m} r0={r0} equal={}", (bad == 0) as u8);
            if bad > 0 { bad_calls.push(format!("m={m} r0={r0} ({bad} words)")); }
            calls += 1;
        }
    }
    let big = call(0, 4096);
    let hi = call(2048, 2048);
    let (eq_lo, eq_hi) = (big[..2048 * n] == r_ref[..], big[2048 * n..] == hi[..]);
    println!("KD18-ROW {row} m=4096 r0=0 equal={}", eq_lo as u8);
    println!("KD18-ROW {row} m=4096 r0=2048 equal={}", eq_hi as u8);
    if !eq_lo { bad_calls.push("m=4096 first half".into()); }
    if !eq_hi { bad_calls.push("m=4096 second half".into()); }
    r2r_util::assert_r2r_bitexact(R2R_RUNS, || call(112, 315).iter().flat_map(|b| b.to_le_bytes()).collect());
    (calls, bad_calls)
}

/// The base GEMM entry at grain KD18_GRAIN (origin/main oneDNN G-row tiles).
unsafe fn gemm_base_g(w: *const u16, x: *const f32, y: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    unsafe { laiath_bf16w_gemm_f32io(w, x, y, m, nrows, ncols, KD18_GRAIN as i32) }
}

/// The row-invariant entries checked by `kd18_bf16w_grain_bit_invariance` (task 12-11-qwen38-flash-iq2-mtp,
/// d-t1122-isolate): the base entry at grain G (qwen4moe) and the qwen4exp DPAS entry (no grain).
const KD18_ENTRIES: [(&str, Entry); 2] = [
    ("bf16w_gemm_f32io_g256", gemm_base_g),
    ("bf16w_gemm_dpas_f32io", laiath_bf16w_gemm_dpas_f32io),
];

/// U-K2b `kd18_bf16w_grain_bit_invariance` (row U19): output row r of each KD18_ENTRIES entry
/// (`laiath_bf16w_gemm_f32io` at G = KD18_GRAIN, and `laiath_bf16w_gemm_dpas_f32io`) is bit-identical
/// (u32) for any m, start row r0 and tile position, on every qwen4exp BF16 shape (kd18_matrix); R vs
/// the f64 oracle on sampled rows (cosine >= 0.9999, rel-L2 <= 1e-3); R2R 8x; grain < 0 returns -4.
/// Witness: F32 batched 512x2560 (no grain) over the same matrix. Positive control: grain 0 at
/// m = 112 vs m = 2048 differs in bits on at least one shape. All results print before the asserts;
/// every failure names its entry.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd18_bf16w_grain_bit_invariance() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(1830);
    let mut failures: Vec<String> = Vec::new();
    let mut control_total = 0usize;
    for &(n, k, label) in KD18_BF16_SHAPES {
        let (wh, w) = upload_weight(&gpu, &mut rng, n, k);
        let xh = rng.f32s(4096 * k);
        let x = upload(&gpu, &xh);
        let c_call = |m: usize| {
            sent_call(&gpu, &format!("bf16w {label} N={n} K={k} G=0"), m, n, |y| unsafe {
                laiath_bf16w_gemm_f32io(w.as_ptr(), x.as_ptr(), y, m as i32, n as i32, k as i32, 0)
            })
        };
        let c_ref = c_call(2048);
        let c_112 = c_call(112);
        let c_bad = c_112.iter().zip(&c_ref[..112 * n]).filter(|(a, b)| a != b).count();
        control_total += c_bad;
        println!("KD18-CONTROL bf16w {label} N={n} K={k} grain=0 m=112 vs 2048: {c_bad} words differ (of {})", 112 * n);
        for &(ename, entry) in &KD18_ENTRIES {
            let call = |r0: usize, m: usize| {
                sent_call(&gpu, &format!("{ename} {label} N={n} K={k}"), m, n, |y| unsafe {
                    entry(w.as_ptr(), x.as_ptr().add(r0 * k), y, m as i32, n as i32, k as i32)
                })
            };
            let r_ref = call(0, 2048);
            let (mut worst_cos, mut worst_rel) = (1f64, 0f64);
            for &t in &[0usize, 1, 511, 1001, 2047] {
                let r = ref_gemm(&wh, &xh[t * k..(t + 1) * k], 1, n, k);
                let gv: Vec<f64> = r_ref[t * n..(t + 1) * n].iter().map(|&b| f32::from_bits(b) as f64).collect();
                assert!(gv.iter().all(|v| v.is_finite()), "{ename} {label}: non-finite output");
                let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
                for (a, b) in gv.iter().zip(&r) { e2 += (a - b) * (a - b); r2 += b * b; g2 += a * a; gr += a * b; }
                worst_rel = worst_rel.max((e2 / r2.max(1e-30)).sqrt());
                worst_cos = worst_cos.min(gr / (g2.sqrt() * r2.sqrt()).max(1e-30));
            }
            if !(worst_cos >= 0.9999 && worst_rel <= 1e-3) {
                failures.push(format!("{ename} {label}: oracle cos {worst_cos} rel {worst_rel}"));
            }
            let row = format!("{ename} dtype=BF16 in=f32 shape={n}x{k}");
            let (calls, bad_calls) = kd18_matrix(&row, &r_ref, n, &call);
            let verdict = if bad_calls.is_empty() { "PASS" } else { "FAIL" };
            println!("KD18-UK2b {verdict} {ename} {label} N={n} K={k}: {} of {calls} sub-calls + m=4096 halves \
                      differ from the m=2048 reference {:?}; oracle worst cosine {worst_cos:.9} rel-L2 {worst_rel:.3e}; \
                      R2R x{R2R_RUNS} bit-exact", bad_calls.len(), bad_calls);
            if !bad_calls.is_empty() { failures.push(format!("{ename} {label}: {bad_calls:?}")); }
        }
    }
    // Witness: an entry with no grain, expected M-invariant as it is (F32 batched, router shape).
    {
        let (n, k) = (512usize, 2560usize);
        let w = upload(&gpu, &rng.f32s(n * k));
        let x = upload(&gpu, &rng.f32s(4096 * k));
        let call = |r0: usize, m: usize| {
            sent_call(&gpu, "F32 witness", m, n, |y| unsafe {
                laiath_kernels::elementwise_q4_0::laiath_matvec_f32_batched(
                    w.as_ptr(), x.as_ptr().add(r0 * k), y, m as i32, n as i32, k as i32)
            })
        };
        let r_ref = call(0, 2048);
        let (calls, bad) = kd18_matrix(&format!("dtype=F32 in=f32 shape={n}x{k}"), &r_ref, n, &call);
        println!("KD18-WITNESS {} F32 batched N={n} K={k}: {} of {calls} sub-calls + halves differ {:?}",
                 if bad.is_empty() { "PASS" } else { "FAIL" }, bad.len(), bad);
        if !bad.is_empty() { failures.push(format!("witness F32 {n}x{k}: {bad:?}")); }
    }
    // Grain guard.
    let d = gpu.alloc::<f32>(4096).unwrap();
    let rc = unsafe { laiath_bf16w_gemm_f32io(d.as_ptr() as *const u16, d.as_ptr(), d.as_mut_ptr(), 16, 4, 64, -1) };
    if rc != -4 { failures.push(format!("grain -1 rc {rc} (want -4)")); }
    println!("KD18-CONTROL bf16w grain 0 total: {control_total} words differ (m=112 vs 2048, all shapes)");
    assert!(control_total > 0, "positive control: the grain-0 path was M-invariant on every shape");
    assert!(failures.is_empty(), "U-K2b failures: {failures:#?}");
}

/// KD-18 part B perf table: ms per call, grain 0 (legacy) vs KD18_GRAIN, at KD18_BENCH_M rows
/// (default 2048, 315).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd18_bf16w_grain_bench() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(1831);
    let ms: Vec<usize> = std::env::var("KD18_BENCH_M").ok()
        .map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![2048, 315]);
    let time_ms = |iters: usize, f: &mut dyn FnMut()| {
        f();
        gpu.sync();
        let t = std::time::Instant::now();
        for _ in 0..iters { f(); }
        gpu.sync();
        t.elapsed().as_secs_f64() * 1e3 / iters as f64
    };
    {
        // Clock ramp.
        let (n, k, m) = (10240usize, 2560usize, 1024usize);
        let (_, w) = upload_weight(&gpu, &mut rng, n, k);
        let x = upload(&gpu, &rng.f32s(m * k));
        let y = gpu.alloc_device_only::<f32>(m * n).unwrap();
        time_ms(200, &mut || unsafe {
            assert_eq!(laiath_bf16w_gemm_f32io(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32, 0), 0);
        });
    }
    for &(n, k, label) in KD18_BF16_SHAPES {
        let (_, w) = upload_weight(&gpu, &mut rng, n, k);
        for &m in &ms {
            let x = upload(&gpu, &rng.f32s(m * k));
            let y = gpu.alloc_device_only::<f32>(m * n).unwrap();
            let mut line = format!("KD18-BENCH bf16w {label} N={n} K={k} m={m}:");
            for g in [0usize, KD18_GRAIN] {
                let t = time_ms(30, &mut || unsafe {
                    assert_eq!(laiath_bf16w_gemm_f32io(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32,
                        k as i32, g as i32), 0);
                });
                line += &format!(" g{g}={t:.4}ms");
            }
            println!("{line}");
        }
    }
}

// ─── t549: grain > 0 DPAS core (kernel_optimizer ko-q4e-bf16w-r1 node 3) ───

/// (N, K, m, label): the six kernel_optimizer contract shapes, then N % 16 != 0 shapes (masked-scatter store).
const T549_SHAPES: &[(usize, usize, usize, &str)] = &[
    (320, 10240, 2048, "hc_down_focus"),
    (10240, 320, 2048, "hc_up"),
    (48, 2560, 1152, "ssm_alpha"),
    (2560, 2560, 8192, "ple_value"),
    (320, 10240, 61, "tail_m61"),
    (320, 10240, 4, "verify_m4"),
    (1, 2560, 61, "n1_shexp_gate"),
    (4, 10240, 9, "n4_hc_inject"),
    (40, 2560, 130, "n40"),
];

/// Activations with RNE ties (exact bf16 midpoints, both parities), f32 denormals, -0.0 and plain values.
fn t549_x(rng: &mut Rng, m: usize, k: usize) -> Vec<f32> {
    let mut x = rng.f32s(m * k);
    for (i, v) in x.iter_mut().enumerate() {
        match i % 61 {
            0 => *v = f32::from_bits(0x3F80_8000 | ((i as u32 & 1) << 16)), // tie, even / odd lsb
            7 => *v = f32::from_bits(0x0000_0001 + (i as u32 % 0x7F_FFFF)),  // denormal
            13 => *v = -0.0,
            29 => *v = -f32::from_bits(0x4040_8000 | ((i as u32 & 1) << 16)),
            _ => {}
        }
    }
    x
}

/// DPAS entry `laiath_bf16w_gemm_dpas_f32io` (qwen4exp only, d-t1122-isolate): oracle (cosine >= 0.9999, rel-L2
/// <= 1e-3 vs the f64 scalar oracle on sampled rows, incl. row m-1), no write past m rows on every T549 shape;
/// verify / tail rows bit-equal to the focus rows they come from (rows 0..61 and 61..65); alignment / K guards
/// -> -4. Base contract on the shapes with m >= KD18_GRAIN: the bf16-in entry (`laiath_qwen4moe_bf16w_gemm_bf16in`,
/// G = KD18_GRAIN, input staged by `laiath_qwen4moe_f32_to_bf16_rne`) bit-equal to the base
/// `laiath_bf16w_gemm_f32io(.., KD18_GRAIN)` (same G-row tiles on the same RNE-staged input); base grain < 0 and
/// bf16in m < G -> -4.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t549_bf16w_dpas_oracle_bf16in_guards() {
    use laiath_kernels::qwen4moe::{laiath_qwen4moe_bf16w_gemm_bf16in, laiath_qwen4moe_f32_to_bf16_rne};
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(549);
    let g = KD18_GRAIN as i32;
    let mut failures: Vec<String> = Vec::new();
    let (mut bf_total, mut bf_shapes) = (0usize, 0usize);
    // (weight host, weight device, focus output bits, focus input) of the hc_down_focus call.
    let mut focus: Option<(Vec<u16>, laiath_kernels::gpu::DeviceBuffer<u16>, Vec<u32>, Vec<f32>)> = None;
    for &(n, k, m, label) in T549_SHAPES {
        let sub = matches!(label, "tail_m61" | "verify_m4");
        let r0 = if label == "verify_m4" { 61 } else { 0 };
        // tail / verify reuse the focus weight and input rows 0..61 / 61..65 (as the contract buffers do).
        let own = if sub { None } else { Some(upload_weight(&gpu, &mut rng, n, k)) };
        let (wh, w_dev): (&[u16], &laiath_kernels::gpu::DeviceBuffer<u16>) = match (&own, &focus) {
            (Some((h, d)), _) => (h, d),
            (None, Some((h, d, _, _))) => (h, d),
            (None, None) => panic!("{label} before hc_down_focus"),
        };
        let xh: Vec<f32> = match &focus {
            Some((_, _, _, fx)) if sub => fx[r0 * k..(r0 + m) * k].to_vec(),
            _ => t549_x(&mut rng, m, k),
        };
        let x = upload(&gpu, &xh);
        let y32 = sent_call(&gpu, &format!("t549 dpas {label}"), m, n, |y| unsafe {
            laiath_bf16w_gemm_dpas_f32io(w_dev.as_ptr(), x.as_ptr(), y, m as i32, n as i32, k as i32)
        });
        // Oracle on sampled rows.
        let (mut worst_cos, mut worst_rel) = (1f64, 0f64);
        let mut rows: Vec<usize> = vec![0, 1, m / 2, m - 1];
        rows.dedup();
        for &t in &rows {
            let r = ref_gemm(wh, &xh[t * k..(t + 1) * k], 1, n, k);
            let gv: Vec<f64> = y32[t * n..(t + 1) * n].iter().map(|&b| f32::from_bits(b) as f64).collect();
            if !gv.iter().all(|v| v.is_finite()) { failures.push(format!("{label}: non-finite row {t}")); }
            let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
            for (a, b) in gv.iter().zip(&r) { e2 += (a - b) * (a - b); r2 += b * b; g2 += a * a; gr += a * b; }
            worst_rel = worst_rel.max((e2 / r2.max(1e-30)).sqrt());
            worst_cos = worst_cos.min(gr / (g2.sqrt() * r2.sqrt()).max(1e-30));
        }
        // Base contract (m >= G only): bf16-in entry on the RNE-staged input vs the base f32 entry at grain G.
        let bf_bad = if m >= KD18_GRAIN {
            let xb = gpu.alloc_device_only::<u16>(m * k).unwrap();
            assert_eq!(unsafe { laiath_qwen4moe_f32_to_bf16_rne(x.as_ptr(), xb.as_mut_ptr(), (m * k) as i64) }, 0);
            let yb = sent_call(&gpu, &format!("t549 bf16in {label}"), m, n, |y| unsafe {
                laiath_qwen4moe_bf16w_gemm_bf16in(w_dev.as_ptr(), xb.as_ptr(), y, m as i32, n as i32, k as i32, g)
            });
            let ybase = sent_call(&gpu, &format!("t549 base g{g} {label}"), m, n, |y| unsafe {
                laiath_bf16w_gemm_f32io(w_dev.as_ptr(), x.as_ptr(), y, m as i32, n as i32, k as i32, g)
            });
            let bad = yb.iter().zip(&ybase).filter(|(a, b)| a != b).count();
            bf_total += bad;
            bf_shapes += 1;
            format!("{bad}")
        } else {
            String::from("- (m < G)")
        };
        // Verify / tail rows vs the focus call.
        let mut inv = String::from("-");
        if let (true, Some((_, _, fy, _))) = (sub, &focus) {
            let bad = y32.iter().zip(&fy[r0 * n..(r0 + m) * n]).filter(|(a, b)| a != b).count();
            inv = format!("{bad}");
            if bad > 0 { failures.push(format!("{label}: {bad} words differ from focus rows {r0}..{}", r0 + m)); }
        }
        println!("T549-SHAPE {label} N={n} K={k} m={m}: oracle worst cosine {worst_cos:.9} rel-L2 {worst_rel:.3e}; \
                  bf16in-vs-base differ={bf_bad}; vs-focus differ={inv}");
        if !(worst_cos >= 0.9999 && worst_rel <= 1e-3) { failures.push(format!("{label}: cos {worst_cos} rel {worst_rel}")); }
        if !(bf_bad == "0" || bf_bad.starts_with('-')) {
            failures.push(format!("{label}: bf16in differs from base g{g} in {bf_bad} words"));
        }
        if label == "hc_down_focus" {
            let (h, d) = own.expect("own weight");
            focus = Some((h, d, y32, xh));
        }
    }
    println!("T549-BF16IN bf16in-vs-base differ={bf_total} over {bf_shapes} shapes with m >= G={g}");
    if bf_shapes == 0 { failures.push("no shape with m >= G compared bf16in vs base".into()); }
    // Guards: DPAS entry misaligned weight / input / output (2D surface bases) and K % 64 != 0; base grain < 0;
    // bf16in m < G.
    let d = gpu.alloc_device_only::<f32>(1 << 16).unwrap();
    let wp = d.as_ptr() as *const u16;
    // Output in the upper half of the buffer: the one launching call below must not alias its inputs.
    let (xp, yp) = (d.as_ptr(), unsafe { d.as_mut_ptr().add(1 << 15) });
    let rcs = unsafe { [
        laiath_bf16w_gemm_dpas_f32io(wp.add(2), xp, yp, 16, 32, 64),         // weight 4 B off
        laiath_bf16w_gemm_dpas_f32io(wp, xp.add(1), yp, 16, 32, 64),         // input 4 B off
        laiath_bf16w_gemm_dpas_f32io(wp, xp, yp.add(1), 16, 32, 64),         // output 4 B off, N % 16 == 0
        laiath_bf16w_gemm_dpas_f32io(wp, xp, yp, 16, 32, 96),                // K % 64 != 0
        laiath_bf16w_gemm_f32io(wp, xp, yp, 16, 32, 64, -1),                 // base grain < 0
        laiath_qwen4moe_bf16w_gemm_bf16in(wp, wp, yp, 15, 32, 64, 16),       // bf16in m < G
    ] };
    println!("T549-GUARDS rc={rcs:?}");
    if rcs != [-4; 6] { failures.push(format!("guard rcs {rcs:?} (want all -4)")); }
    // N % 16 != 0 output only needs 4 B alignment (DPAS entry).
    let rc = unsafe { laiath_bf16w_gemm_dpas_f32io(wp, xp, yp.add(1), 16, 40, 64) };
    if rc != 0 { failures.push(format!("N=40 output 4 B aligned rc {rc} (want 0)")); }
    assert!(failures.is_empty(), "t549 failures: {failures:#?}");
    println!("*** PASS t549 bf16w dpas oracle / bf16in / guards ***");
}

/// Base behaviour of the shared entries (task 12-11-qwen38-flash-iq2-mtp, d-t1122-isolate): the origin/main
/// oneDNN bodies have no alignment contract. Weight, input and output each at +4 B (N % 16 == 0, logical data
/// unchanged): `laiath_bf16w_gemm_f32io(.., KD18_GRAIN)` and `laiath_qwen4moe_bf16w_gemm_bf16in` (G = KD18_GRAIN,
/// m >= G, bf16 input at +4 B) return 0, every output row passes the f64 oracle (cosine >= 0.9999, rel-L2 <= 1e-3)
/// and nothing is written outside the m x N output. Prints `BASE-UNALIGNED rc=[base, bf16in] cos=.. rel=..`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn bf16w_base_entries_unaligned_run() {
    use laiath_kernels::qwen4moe::laiath_qwen4moe_bf16w_gemm_bf16in;
    const SENT: u32 = 0x7FC0_A5A5;
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(1622);
    let (n, k, m) = (320usize, 2560usize, 300usize);
    let g = KD18_GRAIN as i32;
    assert!(m >= KD18_GRAIN && n % 16 == 0);
    let w: Vec<u16> = (0..n * k).map(|_| bf16_bits(rng.unit())).collect();
    let x = rng.f32s(m * k);
    let refv = ref_gemm(&w, &x, m, n, k);
    // +4 B: 2 leading u16 / 1 leading f32 element in front of the logical data.
    let w_pad: Vec<u16> = [0u16, 0].iter().copied().chain(w.iter().copied()).collect();
    let x_pad: Vec<f32> = std::iter::once(0f32).chain(x.iter().copied()).collect();
    let xb_pad: Vec<u16> = [0u16, 0].iter().copied().chain(x.iter().map(|&v| bf16_bits(v))).collect();
    let dw = upload(&gpu, &w_pad);
    let dx = upload(&gpu, &x_pad);
    let dxb = upload(&gpu, &xb_pad);
    let (wp, xp, xbp) = unsafe { (dw.as_ptr().add(2), dx.as_ptr().add(1), dxb.as_ptr().add(2)) };
    println!("BASE-UNALIGNED ptr mod 64: weight {} input {} bf16 input {}",
             wp as usize % 64, xp as usize % 64, xbp as usize % 64);
    // Output at +4 B with a sentinel word in front and a sentinel row behind.
    let run = |f: &dyn Fn(*mut f32) -> i32| -> (i32, Vec<f32>, bool) {
        let dy = upload(&gpu, &vec![f32::from_bits(SENT); 1 + m * n + n]);
        let yp = unsafe { dy.as_mut_ptr().add(1) };
        let rc = f(yp);
        let mut h = vec![0f32; 1 + m * n + n];
        dy.copy_to_host(&mut h).unwrap();
        let guard_ok = h[0].to_bits() == SENT && h[1 + m * n..].iter().all(|v| v.to_bits() == SENT);
        (rc, h[1..1 + m * n].to_vec(), guard_ok)
    };
    let base = run(&|y| unsafe { laiath_bf16w_gemm_f32io(wp, xp, y, m as i32, n as i32, k as i32, g) });
    let bf16in = run(&|y| unsafe { laiath_qwen4moe_bf16w_gemm_bf16in(wp, xbp, y, m as i32, n as i32, k as i32, g) });
    // Worst row cosine / rel-L2 of one output vs the oracle; NaN-safe (a non-finite row gives cos 0, rel inf).
    let worst = |y: &[f32]| -> (f64, f64) {
        let (mut wc, mut wr) = (1f64, 0f64);
        for t in 0..m {
            let (mut e2, mut r2, mut g2, mut gr) = (0f64, 0f64, 0f64, 0f64);
            for i in 0..n {
                let (a, b) = (y[t * n + i] as f64, refv[t * n + i]);
                e2 += (a - b) * (a - b); r2 += b * b; g2 += a * a; gr += a * b;
            }
            let rel = (e2 / r2.max(1e-30)).sqrt();
            let cos = gr / (g2.sqrt() * r2.sqrt()).max(1e-30);
            if !(rel.is_finite() && cos.is_finite()) { return (0.0, f64::INFINITY); }
            wc = wc.min(cos);
            wr = wr.max(rel);
        }
        (wc, wr)
    };
    let (cb, rb) = if base.0 == 0 { worst(&base.1) } else { (0.0, f64::INFINITY) };
    let (cf, rf) = if bf16in.0 == 0 { worst(&bf16in.1) } else { (0.0, f64::INFINITY) };
    println!("BASE-UNALIGNED rc=[{}, {}] cos={:.9} rel={:.3e} (base cos {cb:.9} rel {rb:.3e}; bf16in cos {cf:.9} \
              rel {rf:.3e}; guard words untouched base={} bf16in={}) N={n} K={k} m={m} G={g}",
             base.0, bf16in.0, cb.min(cf), rb.max(rf), base.2, bf16in.2);
    assert_eq!([base.0, bf16in.0], [0, 0], "base entries rc on +4 B weight / input / output");
    assert!(base.2 && bf16in.2, "base entries wrote outside the m x N output");
    assert!(cb >= 0.9999 && rb <= 1e-3, "base f32io g{g}: cos {cb} rel {rb}");
    assert!(cf >= 0.9999 && rf <= 1e-3, "bf16in g{g}: cos {cf} rel {rf}");
    println!("*** PASS bf16w base entries unaligned run ***");
}

/// t549 perf table: ms per call of the DPAS entry `laiath_bf16w_gemm_dpas_f32io` at the six contract shapes (the
/// base `laiath_bf16w_gemm_f32io` grain 256 runs the per-256-row oneDNN tiles). `T549-BENCH <label> N K m
/// ms=<median of 5 x iters>`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn t549_bf16w_grain_bench_six() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(5491);
    let time_ms = |iters: usize, f: &mut dyn FnMut()| {
        f();
        gpu.sync();
        let t = std::time::Instant::now();
        for _ in 0..iters { f(); }
        gpu.sync();
        t.elapsed().as_secs_f64() * 1e3 / iters as f64
    };
    {
        // Clock ramp (~1 s of the largest shape).
        let (n, k, m) = (2560usize, 2560usize, 8192usize);
        let (_, w) = upload_weight(&gpu, &mut rng, n, k);
        let x = upload(&gpu, &rng.f32s(m * k));
        let y = gpu.alloc_device_only::<f32>(m * n).unwrap();
        time_ms(300, &mut || unsafe {
            assert_eq!(laiath_bf16w_gemm_dpas_f32io(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32), 0);
        });
    }
    // The six contract shapes, then the other engine-reached grain shapes (informational rows).
    let extra: [(usize, usize, usize, &str); 3] =
        [(512, 2560, 2048, "x_indexer_q"), (128, 2560, 2048, "x_indexer_k"), (10240, 2560, 2048, "x_ple_key")];
    for &(n, k, m, label) in T549_SHAPES[..6].iter().chain(extra.iter()) {
        let (_, w) = upload_weight(&gpu, &mut rng, n, k);
        let x = upload(&gpu, &rng.f32s(m * k));
        let y = gpu.alloc_device_only::<f32>(m * n).unwrap();
        let iters = if m >= 1024 { 100 } else { 400 };
        let mut v: Vec<f64> = (0..5).map(|_| time_ms(iters, &mut || unsafe {
            assert_eq!(laiath_bf16w_gemm_dpas_f32io(w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32), 0);
        })).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("T549-BENCH {label} N={n} K={k} m={m} ms={:.4} (min {:.4} max {:.4})", v[2], v[0], v[4]);
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
