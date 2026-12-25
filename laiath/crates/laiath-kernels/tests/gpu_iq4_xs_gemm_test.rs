// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! KD-5 IQ4_XS prefill GEMM (task 11-10-qwen38-flash-next-iq2xs-s1-perf, design doc
//! KD-5-design.md of LAIATH PR #1795).
//!
//! `kd5_baseline_bench`: times the paths that exist today for qwen4exp IQ4_XS projection shapes:
//! the per-token GEMV loop (`laiath_dequant_matvec_iq4_xs`), the bf16 staging decode alone
//! (`laiath_dequant_iq_to_bf16`) and the oneDNN arm `laiath_onednn_prefill_dense_iq_f32in`
//! (decode to bf16 + input stage + bf16 GEMM). Prints raw ms / TFLOPS; asserts rc only.
//! It also times the KD-5 staging decode (`IqXsBf16Kernel`, aligned pointers) against the old
//! `IqDequantKernel` (reached by a 2-byte-offset output pointer, which the fast path refuses).
//!
//! `kd5_iq4xs_bf16_staging_vs_oracle`: the fast staging decode must be bit-identical to the old
//! kernel's values (old f32 rows path -> host bf16 RNE), the misaligned fallback must give the same
//! bits, words past the output stay untouched, cosine >= 0.9999 vs `dequant_ref`, R2R bit-exact.
//! `kd5_iq4xs_gemm_arm_vs_oracle`: the oneDNN arm (now fed by the fast staging) vs an f64 oracle
//! over the same bf16 inputs at m = 64 / 67 / 300, cosine >= 0.9999, R2R bit-exact.
//!
//! `kd5d_iq4xs_gemv_bench` (KD-5d U1): decode GEMV base vs KD-5d paths on the 7 served shapes.
//! `kd5d_iq4xs_gemv_vs_oracle_and_bound` (KD-5d U2): every path vs a per-row f64 oracle with the
//! gamma_n bound, cosine / rel-L2, KD-5d paths bit-equal to the base body, IQ3_S / IQ4_NL checked.
//!
//! Needs a GPU (fails at `GpuDevice::init` otherwise, never self-skips).
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_iq4_xs_gemm_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

#[path = "r2r_util.rs"]
mod r2r_util;

use laiath_kernels::dequant_iq::{
    laiath_dequant_iq_rows_f32, laiath_dequant_iq_to_bf16, laiath_dequant_matvec_iq3_s,
    laiath_dequant_matvec_iq4_nl, laiath_dequant_matvec_iq4_xs, laiath_onednn_prefill_dense_iq_f32in,
};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_model::dequant_ref::dequant_row;

const R2R_RUNS: usize = 8;

const QK: usize = 256;
const BB: usize = 136;

/// qwen4exp IQ4_XS projection shapes (name, N = nrows, K = ncols); hidden 2560.
const SHAPES: [(&str, usize, usize); 6] = [
    ("gdn_qkv", 10240, 2560),
    ("gdn_gate", 6144, 2560),
    ("ssm_out", 2560, 6144),
    ("fa_q", 12288, 2560),
    ("fa_kv", 512, 2560),
    ("shexp_gu", 640, 2560),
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
    /// Signed normal fp16 with |d| in 2^-7..2^-3.
    fn f16_bits(&mut self) -> u16 {
        let e = 8 + (self.next() % 5) as u16;
        let m = (self.next() & 0x3FF) as u16;
        let s = ((self.next() & 1) as u16) << 15;
        s | (e << 10) | m
    }
}

/// Random IQ4_XS blocks: random scales / nibbles, d a finite normal fp16.
fn gen_iq4_xs(rng: &mut Rng, nrows: usize, ncols: usize) -> Vec<u8> {
    let mut w = vec![0u8; nrows * ncols / QK * BB];
    for c in w.chunks_mut(8) {
        let v = rng.next().to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
    for blk in w.chunks_mut(BB) {
        blk[..2].copy_from_slice(&rng.f16_bits().to_le_bytes());
    }
    w
}

fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
    let d = gpu.alloc_device_only::<T>(v.len().max(1)).unwrap();
    if !v.is_empty() { d.copy_from_host(v).unwrap(); }
    d
}

fn time_ms<F: FnMut()>(gpu: &GpuDevice, iters: usize, mut f: F) -> f64 {
    f();
    gpu.sync();
    let t = std::time::Instant::now();
    for _ in 0..iters { f(); }
    gpu.sync();
    t.elapsed().as_secs_f64() * 1e3 / iters as f64
}

fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) as u16
}
fn bf16_val(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }
fn u16_bytes(v: &[u16]) -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() }
fn f32_bytes(v: &[f32]) -> Vec<u8> { v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect() }

fn dequant_matrix(w: &[u8], nrows: usize, ncols: usize) -> Vec<f32> {
    let rb = ncols / QK * BB;
    let mut out = vec![0f32; nrows * ncols];
    for r in 0..nrows {
        dequant_row(23, &w[r * rb..(r + 1) * rb], &mut out[r * ncols..(r + 1) * ncols]).expect("dequant_row");
    }
    out
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) { ab += x * y; aa += x * x; bb += y * y; }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

fn d2h<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
    let mut h = vec![T::default(); n];
    b.copy_to_host(&mut h).unwrap();
    h
}

fn env_list(name: &str, default: &[usize]) -> Vec<usize> {
    std::env::var(name)
        .ok()
        .map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect())
        .unwrap_or_else(|| default.to_vec())
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd5_baseline_bench() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(5);
    let ms = env_list("KD5_BENCH_M", &[64, 1024, 8192]);
    {
        // Clock ramp: GEMM work before the first timed shape.
        let (n, k, m) = (6144usize, 2560usize, 1024usize);
        let w = upload(&gpu, &gen_iq4_xs(&mut rng, n, k));
        let x = upload(&gpu, &rng.f32s(m * k));
        let y = gpu.alloc_device_only::<f32>(m * n).unwrap();
        time_ms(&gpu, 200, || unsafe {
            assert_eq!(laiath_onednn_prefill_dense_iq_f32in(23, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32, 0), 0);
        });
    }
    for &(name, n, k) in &SHAPES {
        let w = upload(&gpu, &gen_iq4_xs(&mut rng, n, k));
        let wb = gpu.alloc_device_only::<u16>(n * k + 8).unwrap();
        let t_deq = time_ms(&gpu, 20, || {
            assert_eq!(unsafe { laiath_dequant_iq_to_bf16(23, w.as_ptr(), wb.as_mut_ptr(), n as i32, k as i32) }, 0);
        });
        // Old IqDequantKernel: a 2-byte-offset output fails the fast path's 16-byte alignment check.
        let t_old = time_ms(&gpu, 20, || {
            assert_eq!(unsafe { laiath_dequant_iq_to_bf16(23, w.as_ptr(), wb.as_mut_ptr().add(1), n as i32, k as i32) }, 0);
        });
        let traffic = (n * k * 2 + n * k / QK * BB) as f64;
        println!("STAGE {name} N={n} K={k}: old {t_old:.4} ms ({:.1} GB/s rd+wr) | new {t_deq:.4} ms ({:.1} GB/s rd+wr) | {:.2}x",
                 traffic / t_old / 1e6, traffic / t_deq / 1e6, t_old / t_deq);
        // Per-token GEMV: 64 tokens, reported per token.
        let x64 = upload(&gpu, &rng.f32s(64 * k));
        let y64 = gpu.alloc_device_only::<f32>(64 * n).unwrap();
        let t_loop64 = time_ms(&gpu, 3, || {
            for t in 0..64 {
                let rc = unsafe {
                    laiath_dequant_matvec_iq4_xs(w.as_ptr(), x64.as_ptr().add(t * k), y64.as_mut_ptr().add(t * n),
                        n as i32, k as i32)
                };
                assert_eq!(rc, 0);
            }
        });
        let per_tok_us = t_loop64 * 1e3 / 64.0;
        println!("BASE {name} N={n} K={k}: dequant_to_bf16 {t_deq:.4} ms ({:.1} GB/s wr), per-token gemv {per_tok_us:.2} us/token",
                 (n * k * 2) as f64 / t_deq / 1e6);
        for &m in &ms {
            let x = upload(&gpu, &rng.f32s(m * k));
            let y = gpu.alloc_device_only::<f32>(m * n).unwrap();
            let it = if m >= 4096 { 5 } else { 20 };
            let t_dnn = time_ms(&gpu, it, || {
                let rc = unsafe {
                    laiath_onednn_prefill_dense_iq_f32in(23, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32, 0)
                };
                assert_eq!(rc, 0);
            });
            let gflop = 2.0 * (m * n * k) as f64 / 1e9;
            println!("BASE {name} m={m} N={n} K={k}: onednn_arm {t_dnn:.4} ms ({:.1} TFLOPS) | per-token loop est {:.3} ms | arm/loop {:.1}x",
                     gflop / t_dnn, per_tok_us * m as f64 / 1e3, per_tok_us * m as f64 / 1e3 / t_dnn);
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd5_iq4xs_bf16_staging_vs_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(51);
    // (nrows, ncols): single block, odd block counts, production shapes.
    for &(n, k) in &[(1usize, 256usize), (3, 768), (37, 2560), (640, 2560), (2560, 6144), (10240, 2560)] {
        let wh = gen_iq4_xs(&mut rng, n, k);
        let w = upload(&gpu, &wh);
        let nk = n * k;
        const PAD: usize = 64;
        let sentinel = vec![0xA5A5u16; nk + PAD];
        // Old kernel values: f32 rows path (IqDequantKernel), host RNE to bf16.
        let of = gpu.alloc_device_only::<f32>(nk).unwrap();
        let rc = unsafe { laiath_dequant_iq_rows_f32(23, w.as_ptr(), std::ptr::null(), of.as_mut_ptr(), n as i32, n as i32, k as i32) };
        assert_eq!(rc, 0);
        let old: Vec<u16> = d2h(&of, nk).iter().map(|&v| bf16_bits(v)).collect();
        // New fast path (aligned output) with a sentinel tail.
        let nb = upload(&gpu, &sentinel);
        assert_eq!(unsafe { laiath_dequant_iq_to_bf16(23, w.as_ptr(), nb.as_mut_ptr(), n as i32, k as i32) }, 0);
        let newv = d2h(&nb, nk + PAD);
        let mism = (0..nk).filter(|&i| newv[i] != old[i]).count();
        assert_eq!(mism, 0, "N={n} K={k}: fast staging differs from the old kernel at {mism} elements");
        assert!(newv[nk..].iter().all(|&v| v == 0xA5A5), "N={n} K={k}: wrote past the output end");
        // Misaligned output -> old kernel, same bits; element 0 and the tail untouched.
        let mb = upload(&gpu, &sentinel);
        assert_eq!(unsafe { laiath_dequant_iq_to_bf16(23, w.as_ptr(), mb.as_mut_ptr().add(1), n as i32, k as i32) }, 0);
        let mv = d2h(&mb, nk + PAD);
        assert_eq!(mv[0], 0xA5A5);
        assert!((0..nk).all(|i| mv[1 + i] == old[i]), "N={n} K={k}: fallback path differs");
        assert!(mv[nk + 1..].iter().all(|&v| v == 0xA5A5));
        // Oracle (dequant_ref f32).
        let refv = dequant_matrix(&wh, n, k);
        let g: Vec<f64> = newv[..nk].iter().map(|&b| bf16_val(b) as f64).collect();
        let r: Vec<f64> = refv.iter().map(|&v| v as f64).collect();
        let eq = (0..nk).filter(|&i| newv[i] == bf16_bits(refv[i])).count();
        let cos = cosine(&g, &r);
        println!("  staging N={n} K={k}: bit-equal to old kernel; cosine vs dequant_ref {cos:.9}; bf16(ref) equal fraction {:.6}",
                 eq as f64 / nk as f64);
        assert!(cos >= 0.9999, "N={n} K={k}: cosine {cos}");
        // R2R without re-initialising the output.
        r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
            assert_eq!(unsafe { laiath_dequant_iq_to_bf16(23, w.as_ptr(), nb.as_mut_ptr(), n as i32, k as i32) }, 0);
            u16_bytes(&d2h(&nb, nk))
        });
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd5_iq4xs_gemm_arm_vs_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(52);
    for &(n, k) in &[(640usize, 2560usize), (520, 1536)] {
        let wh = gen_iq4_xs(&mut rng, n, k);
        let w = upload(&gpu, &wh);
        let wq: Vec<f32> = dequant_matrix(&wh, n, k).iter().map(|&v| bf16_val(bf16_bits(v))).collect();
        for &m in &[16usize, 17, 64, 67, 300] {
            let xh = rng.f32s(m * k);
            let xq: Vec<f32> = xh.iter().map(|&v| bf16_val(bf16_bits(v))).collect();
            let x = upload(&gpu, &xh);
            let y = gpu.alloc_device_only::<f32>(m * n).unwrap();
            let run = || {
                let rc = unsafe {
                    laiath_onednn_prefill_dense_iq_f32in(23, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32, 0)
                };
                assert_eq!(rc, 0);
                d2h(&y, m * n)
            };
            let yg = run();
            let (mut worst_cos, mut worst_rel) = (1f64, 0f64);
            for t in 0..m {
                let xr = &xq[t * k..(t + 1) * k];
                let r: Vec<f64> = (0..n)
                    .map(|c| wq[c * k..(c + 1) * k].iter().zip(xr).map(|(&a, &b)| a as f64 * b as f64).sum())
                    .collect();
                let g: Vec<f64> = yg[t * n..(t + 1) * n].iter().map(|&v| v as f64).collect();
                assert!(g.iter().all(|v| v.is_finite()), "m={m}: non-finite output");
                let e2: f64 = g.iter().zip(&r).map(|(a, b)| (a - b) * (a - b)).sum();
                let r2: f64 = r.iter().map(|b| b * b).sum();
                worst_rel = worst_rel.max((e2 / r2.max(1e-30)).sqrt());
                worst_cos = worst_cos.min(cosine(&g, &r));
            }
            println!("  arm N={n} K={k} m={m}: worst cosine {worst_cos:.9} worst rel-L2 {worst_rel:.3e}");
            assert!(worst_cos >= 0.9999 && worst_rel <= 2e-3, "N={n} K={k} m={m}: cos {worst_cos} rel {worst_rel}");
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || f32_bytes(&run()));
        }
    }
}

// ─── KD-16 (C-GRAIN, plan.md s18.19, kd/KD-16-design.md) ─────────────────────────────────────

/// The shipped grain (WP14 sets `IQ_GEMM_GRAIN` to this value). U-K1 checks it by default;
/// `KD16_GRAINS=256,512,1024` reproduces the selection matrix of the design doc.
const KD16_GRAIN: usize = 256;
const KD16_GRAINS_ALL: [usize; 3] = [256, 512, 1024];

/// (name, ggml dtype, block elements, block bytes, N, K). Every distinct GEMM shape (N, K) of the
/// qwen4exp IQ (20/21/23) projection tensors (GGUF tensor table, kd/KD-16-design.md s0). The oneDNN
/// primitive sees only (G, K, N) bf16, so one dtype per shape is enough; all 3 decoders appear.
const KD16_SHAPES: [(&str, u32, usize, usize, usize, usize); 7] = [
    ("attn_q IQ4_XS", 23, 256, 136, 12288, 2560),
    ("attn_qkv IQ3_S", 21, 256, 110, 10240, 2560),
    ("attn_gate IQ3_S", 21, 256, 110, 6144, 2560),
    ("ssm_out IQ4_XS", 23, 256, 136, 2560, 6144),
    ("shexp_gu IQ3_S", 21, 256, 110, 640, 2560),
    ("attn_kv IQ4_XS", 23, 256, 136, 512, 2560),
    ("shexp_down IQ4_NL", 20, 32, 18, 2560, 640),
];

/// Random IQ blocks of any layout whose first 2 bytes are the fp16 super-scale d.
fn gen_iq_blocks(rng: &mut Rng, nrows: usize, ncols: usize, qk: usize, bb: usize) -> Vec<u8> {
    let mut w = vec![0u8; nrows * ncols / qk * bb];
    for c in w.chunks_mut(8) {
        let v = rng.next().to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
    for blk in w.chunks_mut(bb) {
        blk[..2].copy_from_slice(&rng.f16_bits().to_le_bytes());
    }
    w
}

/// Grain call into a fresh output with a NaN-pattern sentinel tail; asserts the tail is untouched
/// (no row written past m) and returns the m*n outputs as u32 bits.
fn kd16_call(gpu: &GpuDevice, dtype: u32, w: &DeviceBuffer<u8>, x: *const f32, m: usize, n: usize, k: usize,
             grain: usize) -> Vec<u32> {
    const PAD: usize = 4096;
    const SENT: u32 = 0x7FC0_A5A5;
    let y = upload(gpu, &vec![f32::from_bits(SENT); m * n + PAD]);
    let rc = unsafe {
        laiath_onednn_prefill_dense_iq_f32in(dtype as i32, w.as_ptr(), x, y.as_mut_ptr(), m as i32, n as i32, k as i32,
            grain as i32)
    };
    assert_eq!(rc, 0, "dtype={dtype} m={m} grain={grain}: rc");
    let h = d2h(&y, m * n + PAD);
    assert!(h[m * n..].iter().all(|v| v.to_bits() == SENT), "dtype={dtype} m={m} grain={grain}: wrote past row m");
    h[..m * n].iter().map(|v| v.to_bits()).collect()
}

/// Synthetic positive control (d-kd16-kd18-igpu-control), used only when the grain-0 path is
/// M-invariant on the device: one bit flipped in a copy of a real grain-0 output must be counted
/// as exactly one differing word by the same u32 compare the U-K1 / U-K2a rows use.
fn synthetic_bit_control(tag: &str, reference: &[u32]) {
    assert!(!reference.is_empty(), "{tag}: synthetic control has no reference output");
    let mut flipped = reference.to_vec();
    let i = flipped.len() / 2;
    flipped[i] ^= 1;
    let bad = flipped.iter().zip(reference).filter(|(a, b)| a != b).count();
    println!("{tag}-CONTROL synthetic: 1 bit flipped at word {i}, compare counts {bad} differing words");
    assert_eq!(bad, 1, "{tag}: synthetic positive control: the bit compare missed a 1-bit change");
}

/// U-K1 (plan.md s18.19 item 2, DA-35): output row r of a grain-G call is bit-identical (u32) for
/// any m, any start row r0 of the call and any position of r inside its tile. Reference R = grain-G
/// call at m = 2048; sub-calls m in {2,15,63,64,112,315,653} x r0 in {0,112,1001} (r0+m <= 2048);
/// m = 4096 equals its two 2048 halves; R vs an f64 oracle on sampled rows (KD-5 arm tolerance);
/// R2R 8x. Positive control: grain 0 (legacy, M-keyed) at m = 112 differs in bits from grain 0 at
/// m = 2048 for at least one shape, so the bit compare can fail. All (shape, G) results are printed
/// before the single assert, so one run gives the whole matrix.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd16_grain_bit_invariance() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(16);
    let grains = env_list("KD16_GRAINS", &[KD16_GRAIN]);
    let mut failures: Vec<String> = Vec::new();
    let mut control_diff_shapes = 0usize;
    let mut ctl_ref: Vec<u32> = Vec::new();
    for &(name, dtype, qk, bb, n, k) in &KD16_SHAPES {
        let wh = gen_iq_blocks(&mut rng, n, k, qk, bb);
        let w = upload(&gpu, &wh);
        let xh = rng.f32s(4096 * k);
        let x = upload(&gpu, &xh);
        // Positive control on the legacy path.
        let c_ref = kd16_call(&gpu, dtype, &w, x.as_ptr(), 2048, n, k, 0);
        let c_112 = kd16_call(&gpu, dtype, &w, x.as_ptr(), 112, n, k, 0);
        let c_bad = c_112.iter().zip(&c_ref[..112 * n]).filter(|(a, b)| a != b).count();
        if c_bad > 0 { control_diff_shapes += 1; }
        if ctl_ref.is_empty() { ctl_ref = c_ref[..112 * n].to_vec(); }
        println!("KD16-CONTROL {name} N={n} K={k} grain=0 m=112 vs 2048: {c_bad} words differ (of {})", 112 * n);
        // f64 oracle over the bf16-rounded weight and input (sampled rows).
        let rb = k / qk * bb;
        let mut wq = vec![0f32; n * k];
        for r in 0..n {
            dequant_row(dtype, &wh[r * rb..(r + 1) * rb], &mut wq[r * k..(r + 1) * k]).expect("dequant_row");
        }
        for v in wq.iter_mut() { *v = bf16_val(bf16_bits(*v)); }
        for &g in &grains {
            let r_ref = kd16_call(&gpu, dtype, &w, x.as_ptr(), 2048, n, k, g);
            let (mut worst_cos, mut worst_rel) = (1f64, 0f64);
            for &t in &[0usize, 1, 511, 1001, 2047] {
                let xr: Vec<f32> = xh[t * k..(t + 1) * k].iter().map(|&v| bf16_val(bf16_bits(v))).collect();
                let r: Vec<f64> = (0..n)
                    .map(|c| wq[c * k..(c + 1) * k].iter().zip(&xr).map(|(&a, &b)| a as f64 * b as f64).sum())
                    .collect();
                let gv: Vec<f64> = r_ref[t * n..(t + 1) * n].iter().map(|&b| f32::from_bits(b) as f64).collect();
                assert!(gv.iter().all(|v| v.is_finite()), "{name} G={g}: non-finite output");
                let e2: f64 = gv.iter().zip(&r).map(|(a, b)| (a - b) * (a - b)).sum();
                let r2: f64 = r.iter().map(|b| b * b).sum();
                worst_rel = worst_rel.max((e2 / r2.max(1e-30)).sqrt());
                worst_cos = worst_cos.min(cosine(&gv, &r));
            }
            if !(worst_cos >= 0.9999 && worst_rel <= 2e-3) {
                failures.push(format!("{name} G={g}: oracle cos {worst_cos} rel {worst_rel}"));
            }
            let (mut calls, mut bad_calls) = (0usize, Vec::<String>::new());
            for &m in &[2usize, 15, 63, 64, 112, 315, 653] {
                for &r0 in &[0usize, 112, 1001] {
                    if r0 + m > 2048 { continue; }
                    let got = kd16_call(&gpu, dtype, &w, unsafe { x.as_ptr().add(r0 * k) }, m, n, k, g);
                    let want = &r_ref[r0 * n..(r0 + m) * n];
                    let bad = got.iter().zip(want).filter(|(a, b)| a != b).count();
                    if bad > 0 { bad_calls.push(format!("m={m} r0={r0} ({bad} words)")); }
                    calls += 1;
                }
            }
            let big = kd16_call(&gpu, dtype, &w, x.as_ptr(), 4096, n, k, g);
            let hi = kd16_call(&gpu, dtype, &w, unsafe { x.as_ptr().add(2048 * k) }, 2048, n, k, g);
            if big[..2048 * n] != r_ref[..] { bad_calls.push("m=4096 first half".into()); }
            if big[2048 * n..] != hi[..] { bad_calls.push("m=4096 second half".into()); }
            r2r_util::assert_r2r_bitexact(R2R_RUNS, || {
                let v = kd16_call(&gpu, dtype, &w, unsafe { x.as_ptr().add(112 * k) }, 315, n, k, g);
                v.iter().flat_map(|b| b.to_le_bytes()).collect()
            });
            let verdict = if bad_calls.is_empty() { "PASS" } else { "FAIL" };
            println!("KD16-UK1 {verdict} {name} N={n} K={k} G={g}: {} of {calls} sub-calls + m=4096 halves differ \
                      from the m=2048 reference {:?}; oracle worst cosine {worst_cos:.9} rel-L2 {worst_rel:.3e}; \
                      R2R x{R2R_RUNS} bit-exact", bad_calls.len(), bad_calls);
            if !bad_calls.is_empty() { failures.push(format!("{name} G={g}: {:?}", bad_calls)); }
        }
    }
    println!("KD16-CONTROL grain 0 m-dependent on {control_diff_shapes} of {} shapes", KD16_SHAPES.len());
    if control_diff_shapes == 0 && gpu.platform_kind() == laiath_kernels::gpu::PlatformKind::IntegratedUMA {
        // d-kd16-kd18-igpu-control: oneDNN's grain-0 primitive is M-invariant on this device
        // (Arc 130V iGPU), so the real control cannot fire; prove the compare with a synthetic one.
        println!("KD16-CONTROL BLOCKED platform=igpu reason=grain-0 M-invariant");
        synthetic_bit_control("KD16", &ctl_ref);
    } else {
        assert!(control_diff_shapes > 0, "positive control: the legacy path was M-invariant on every shape");
    }
    assert!(failures.is_empty(), "U-K1 failures: {failures:#?}");
}

/// KD-16 perf table: ms per call for grain 0 (legacy, M-keyed) and each G, at KD16_BENCH_M rows.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd16_grain_bench() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(161);
    let ms = env_list("KD16_BENCH_M", &[2048, 653, 315, 112, 63]);
    let mut grains = vec![0usize];
    grains.extend(env_list("KD16_GRAINS", &KD16_GRAINS_ALL));
    {
        // Clock ramp.
        let (n, k, m) = (6144usize, 2560usize, 1024usize);
        let w = upload(&gpu, &gen_iq4_xs(&mut rng, n, k));
        let x = upload(&gpu, &rng.f32s(m * k));
        let y = gpu.alloc_device_only::<f32>(m * n).unwrap();
        time_ms(&gpu, 200, || unsafe {
            assert_eq!(laiath_onednn_prefill_dense_iq_f32in(23, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as i32, n as i32, k as i32, 0), 0);
        });
    }
    for &(name, dtype, qk, bb, n, k) in &KD16_SHAPES {
        let w = upload(&gpu, &gen_iq_blocks(&mut rng, n, k, qk, bb));
        for &m in &ms {
            let x = upload(&gpu, &rng.f32s(m * k));
            let y = gpu.alloc_device_only::<f32>(m * n).unwrap();
            let mut line = format!("KD16-BENCH {name} N={n} K={k} m={m}:");
            for &g in &grains {
                let t = time_ms(&gpu, 30, || {
                    let rc = unsafe {
                        laiath_onednn_prefill_dense_iq_f32in(dtype as i32, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(),
                            m as i32, n as i32, k as i32, g as i32)
                    };
                    assert_eq!(rc, 0);
                });
                line += &format!(" g{g}={t:.4}ms");
            }
            println!("{line}");
        }
    }
}

// ─── KD-18 part A (C-GRAIN-ALL, plan.md s18.22, kd/KD-18-design.md) ───────────────────────────

use laiath_kernels::onednn::{
    laiath_onednn_prefill_dense_q6_k, laiath_onednn_prefill_dense_q6_k_f32in, laiath_onednn_prefill_dense_q8_0,
    laiath_onednn_prefill_dense_q8_0_f32in,
};

/// Quant formats of the KD-18 dense entries.
#[derive(Clone, Copy, PartialEq)]
enum Kq { Q6K, Q8_0 }

/// (name, format, N, K): every distinct GEMM shape of the qwen4exp Q6_K (dtype 14) and Q8_0
/// (dtype 8) 2D tensors (GGUF tensor table, kd/KD-18-design.md s0).
const KD18_SHAPES: [(&str, Kq, usize, usize); 5] = [
    ("shexp_gu Q6_K", Kq::Q6K, 640, 2560),
    ("attn_kv Q6_K", Kq::Q6K, 512, 2560),
    ("ssm_out Q6_K", Kq::Q6K, 2560, 6144),
    ("attn_gate Q6_K", Kq::Q6K, 6144, 2560),
    ("shexp_down Q8_0", Kq::Q8_0, 2560, 640),
];

/// Device weight planes (SOA, as the engine uploads them) plus the host bf16-rounded dequant.
struct KqW {
    fmt: Kq,
    p: [DeviceBuffer<u8>; 4], // Q6_K: ql, qh, scales_i8, d(fp16) / Q8_0: scales(fp16), values_i8, -, -
    wq: Vec<f32>,
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as u32;
    if e == 0 { let v = m as f32 * 2f32.powi(-24); return if s != 0 { -v } else { v }; }
    f32::from_bits(s | (((e - 15 + 127) as u32) << 23) | (m << 13))
}

fn gen_kq(gpu: &GpuDevice, rng: &mut Rng, fmt: Kq, n: usize, k: usize) -> KqW {
    let bytes = |rng: &mut Rng, len: usize| -> Vec<u8> { (0..len).map(|_| rng.next() as u8).collect() };
    let mut wq = vec![0f32; n * k];
    match fmt {
        Kq::Q6K => {
            let nb = n * k / 256;
            let (ql, qh, sc) = (bytes(rng, nb * 128), bytes(rng, nb * 64), bytes(rng, nb * 16));
            let d: Vec<u16> = (0..nb).map(|_| rng.f16_bits()).collect();
            // Host mirror of dequant_q6k_to_bf16 (prefill_gemm_quant.cpp): y = q * (d * sc) in f32.
            for b in 0..nb {
                let df = f16_to_f32(d[b]);
                let y = &mut wq[b * 256..(b + 1) * 256];
                for it in 0..2 {
                    let (l_, h_, s_) = (&ql[b * 128 + it * 64..], &qh[b * 64 + it * 32..], &sc[b * 16 + it * 8..]);
                    let f = |s: usize| df * (s_[s] as i8) as f32;
                    for l in 0..32 {
                        let q1 = ((l_[l] & 0xF) | ((h_[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((l_[l + 32] & 0xF) | (((h_[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((l_[l] >> 4) | (((h_[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((l_[l + 32] >> 4) | (((h_[l] >> 6) & 3) << 4)) as i32 - 32;
                        let o = it * 128;
                        y[o + l] = q1 as f32 * f(l / 16);
                        y[o + 32 + l] = q2 as f32 * f(2 + l / 16);
                        y[o + 64 + l] = q3 as f32 * f(4 + l / 16);
                        y[o + 96 + l] = q4 as f32 * f(6 + l / 16);
                    }
                }
            }
            for v in wq.iter_mut() { *v = bf16_val(bf16_bits(*v)); }
            KqW { fmt, p: [upload(gpu, &ql), upload(gpu, &qh), upload(gpu, &sc), upload(gpu, &u16_bytes(&d))], wq }
        }
        Kq::Q8_0 => {
            let ns = n * k / 32;
            let s: Vec<u16> = (0..ns).map(|_| rng.f16_bits()).collect();
            let v = bytes(rng, n * k);
            for i in 0..n * k { wq[i] = f16_to_f32(s[i / 32]) * (v[i] as i8) as f32; }
            KqW { fmt, p: [upload(gpu, &u16_bytes(&s)), upload(gpu, &v), upload(gpu, &[0u8]), upload(gpu, &[0u8])], wq }
        }
    }
}

/// Runs `f` into a fresh m x n output with a NaN-pattern sentinel tail; asserts rc == 0 and the
/// tail untouched (no row written past m); returns the m*n outputs as u32 bits.
fn sent_call(gpu: &GpuDevice, what: &str, m: usize, n: usize, f: impl FnOnce(*mut f32) -> i32) -> Vec<u32> {
    const PAD: usize = 4096;
    const SENT: u32 = 0x7FC0_A5A5;
    let y = upload(gpu, &vec![f32::from_bits(SENT); m * n + PAD]);
    let rc = f(y.as_mut_ptr());
    assert_eq!(rc, 0, "{what} m={m}: rc");
    let h = d2h(&y, m * n + PAD);
    assert!(h[m * n..].iter().all(|v| v.to_bits() == SENT), "{what} m={m}: wrote past row m");
    h[..m * n].iter().map(|v| v.to_bits()).collect()
}

/// One KD-18 entry call on input rows [r0, r0+m) (f32 input when `bf16_in` is false).
fn kd18_call(gpu: &GpuDevice, w: &KqW, bf16_in: bool, x: &DeviceBuffer<f32>, xb: &DeviceBuffer<u16>, r0: usize,
             m: usize, n: usize, k: usize, g: usize) -> Vec<u32> {
    let (mi, ni, ki, gi) = (m as i32, n as i32, k as i32, g as i32);
    let xf = unsafe { x.as_ptr().add(r0 * k) };
    let xh = unsafe { xb.as_ptr().add(r0 * k) };
    let p = |i: usize| w.p[i].as_ptr();
    sent_call(gpu, &format!("KD18 bf16_in={bf16_in} N={n} K={k} G={g}"), m, n, |y| unsafe {
        match (w.fmt, bf16_in) {
            (Kq::Q6K, false) => laiath_onednn_prefill_dense_q6_k_f32in(
                p(0), p(1), p(2) as *const i8, p(3) as *const u16, xf, y, mi, ni, ki, gi),
            (Kq::Q6K, true) => laiath_onednn_prefill_dense_q6_k(
                p(0), p(1), p(2) as *const i8, p(3) as *const u16, xh, y, mi, ni, ki, gi),
            (Kq::Q8_0, false) => laiath_onednn_prefill_dense_q8_0_f32in(
                p(0) as *const u16, p(1) as *const i8, xf, y, mi, ni, ki, gi),
            (Kq::Q8_0, true) => laiath_onednn_prefill_dense_q8_0(
                p(0) as *const u16, p(1) as *const i8, xh, y, mi, ni, ki, gi),
        }
    })
}

/// The U-K1 / U-K2a row-invariance matrix for one (entry, shape): `call(r0, m)` vs the m = 2048
/// reference `r_ref`; sub-calls m in {2,15,63,64,112,315,653} x r0 in {0,112,1001}; m = 4096 vs its
/// two halves; R2R 8x of the m = 315, r0 = 112 call. Prints one
/// `KD18-ROW dtype=<D> in=<f32|bf16> shape=<NxK> m=<m> r0=<r0> equal=<0|1>` line per compared call
/// (the m = 4096 halves print as m=4096 r0=0 / r0=2048). `row` = "dtype=<D> in=<I> shape=<NxK>".
/// Returns (sub-call count, failing calls).
fn kd18_matrix(row: &str, r_ref: &[u32], n: usize, call: &dyn Fn(usize, usize) -> Vec<u32>) -> (usize, Vec<String>) {
    let (mut calls, mut bad_calls) = (0usize, Vec::<String>::new());
    for &m in &[2usize, 15, 63, 64, 112, 315, 653] {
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

/// U-K2a `kd18_kq_grain_bit_invariance` (plan.md s18.22 part A, DA-37): for each qwen4exp Q6_K /
/// Q8_0 shape and each input flavour (f32 in = soa_kq arm, bf16 in = soa_kq_bf16in arm), output row
/// r of a grain-G call (G = KD16_GRAIN) is bit-identical (u32) for any m, start row r0 and tile
/// position (kd18_matrix); R vs an f64 oracle on sampled rows (cosine >= 0.9999); R2R 8x. Witness
/// rows: Q2_0 dense (ESIMD batched matvec) and F32 batched at their qwen4exp shapes must already be
/// M-invariant with no grain (exp9-2: equal across M). Positive control: grain 0 at m = 112 vs
/// m = 2048 differs in bits on at least one entry, so the compare can fail. All results print
/// before the asserts.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd18_kq_grain_bit_invariance() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(18);
    let g = KD16_GRAIN;
    let mut failures: Vec<String> = Vec::new();
    let mut control_total = 0usize;
    let mut ctl_ref: Vec<u32> = Vec::new();
    for &(name, fmt, n, k) in &KD18_SHAPES {
        let w = gen_kq(&gpu, &mut rng, fmt, n, k);
        let xh = rng.f32s(4096 * k);
        let x = upload(&gpu, &xh);
        let xbh: Vec<u16> = xh.iter().map(|&v| bf16_bits(v)).collect();
        let xb = upload(&gpu, &xbh);
        let mut refs: Vec<Vec<u32>> = Vec::new();
        for bf16_in in [false, true] {
            let tag = if bf16_in { "bf16in" } else { "f32in" };
            let c_ref = kd18_call(&gpu, &w, bf16_in, &x, &xb, 0, 2048, n, k, 0);
            let c_112 = kd18_call(&gpu, &w, bf16_in, &x, &xb, 0, 112, n, k, 0);
            let c_bad = c_112.iter().zip(&c_ref[..112 * n]).filter(|(a, b)| a != b).count();
            control_total += c_bad;
            if ctl_ref.is_empty() { ctl_ref = c_ref[..112 * n].to_vec(); }
            println!("KD18-CONTROL {name} {tag} N={n} K={k} grain=0 m=112 vs 2048: {c_bad} words differ (of {})", 112 * n);
            let r_ref = kd18_call(&gpu, &w, bf16_in, &x, &xb, 0, 2048, n, k, g);
            let mut worst_cos = 1f64;
            let mut worst_rel = 0f64;
            for &t in &[0usize, 1, 511, 1001, 2047] {
                let xr: Vec<f32> = xbh[t * k..(t + 1) * k].iter().map(|&b| bf16_val(b)).collect();
                let r: Vec<f64> = (0..n)
                    .map(|c| w.wq[c * k..(c + 1) * k].iter().zip(&xr).map(|(&a, &b)| a as f64 * b as f64).sum())
                    .collect();
                let gv: Vec<f64> = r_ref[t * n..(t + 1) * n].iter().map(|&b| f32::from_bits(b) as f64).collect();
                assert!(gv.iter().all(|v| v.is_finite()), "{name} {tag}: non-finite output");
                let e2: f64 = gv.iter().zip(&r).map(|(a, b)| (a - b) * (a - b)).sum();
                let r2: f64 = r.iter().map(|b| b * b).sum();
                worst_rel = worst_rel.max((e2 / r2.max(1e-30)).sqrt());
                worst_cos = worst_cos.min(cosine(&gv, &r));
            }
            if !(worst_cos >= 0.9999) { failures.push(format!("{name} {tag}: oracle cos {worst_cos} rel {worst_rel}")); }
            let dt = if fmt == Kq::Q6K { "Q6_K" } else { "Q8_0" };
            let row = format!("dtype={dt} in={} shape={n}x{k}", if bf16_in { "bf16" } else { "f32" });
            let (calls, bad_calls) =
                kd18_matrix(&row, &r_ref, n, &|r0, m| kd18_call(&gpu, &w, bf16_in, &x, &xb, r0, m, n, k, g));
            let verdict = if bad_calls.is_empty() { "PASS" } else { "FAIL" };
            println!("KD18-UK2a {verdict} {name} {tag} N={n} K={k} G={g}: {} of {calls} sub-calls + m=4096 halves \
                      differ from the m=2048 reference {:?}; oracle worst cosine {worst_cos:.9} rel-L2 {worst_rel:.3e}; \
                      R2R x{R2R_RUNS} bit-exact", bad_calls.len(), bad_calls);
            if !bad_calls.is_empty() { failures.push(format!("{name} {tag} G={g}: {:?}", bad_calls)); }
            refs.push(r_ref);
        }
        let fb = refs[0].iter().zip(&refs[1]).filter(|(a, b)| a != b).count();
        println!("KD18-INFO {name} G={g}: f32in vs bf16in (same bf16-rounded input) {fb} words differ");
    }
    // Witness rows: entries with no grain, expected M-invariant as they are.
    {
        let (n, k) = (2560usize, 640usize);
        let mut wb = vec![0u8; n * k / 64 * 18];
        for blk in wb.chunks_mut(18) {
            blk[..2].copy_from_slice(&rng.f16_bits().to_le_bytes());
            for b in &mut blk[2..] { *b = rng.next() as u8; }
        }
        let w = upload(&gpu, &wb);
        let x = upload(&gpu, &rng.f32s(4096 * k));
        let call = |r0: usize, m: usize| {
            sent_call(&gpu, "Q2_0 witness", m, n, |y| unsafe {
                laiath_kernels::dequant_q2_0::laiath_esimd_dequant_matvec_q2_0_m(
                    w.as_ptr(), x.as_ptr().add(r0 * k), y, m as i32, n as i32, k as i32)
            })
        };
        let r_ref = call(0, 2048);
        let (calls, bad) = kd18_matrix(&format!("dtype=Q2_0 in=f32 shape={n}x{k}"), &r_ref, n, &call);
        println!("KD18-WITNESS {} shexp_down Q2_0 N={n} K={k}: {} of {calls} sub-calls + halves differ {:?}",
                 if bad.is_empty() { "PASS" } else { "FAIL" }, bad.len(), bad);
        if !bad.is_empty() { failures.push(format!("witness Q2_0: {bad:?}")); }
    }
    for &(n, k) in &[(512usize, 2560usize), (1, 2560)] {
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
    println!("KD18-CONTROL grain 0 total: {control_total} words differ (m=112 vs 2048, all entries)");
    if control_total == 0 && gpu.platform_kind() == laiath_kernels::gpu::PlatformKind::IntegratedUMA {
        // d-kd16-kd18-igpu-control: see kd16_grain_bit_invariance.
        println!("KD18-CONTROL BLOCKED platform=igpu reason=grain-0 M-invariant");
        synthetic_bit_control("KD18", &ctl_ref);
    } else {
        assert!(control_total > 0, "positive control: the grain-0 path was M-invariant on every entry");
    }
    assert!(failures.is_empty(), "U-K2a failures: {failures:#?}");
}

/// KD-18 perf table: ms per call, grain 0 (legacy) vs KD16_GRAIN, at KD18_BENCH_M rows (2048, 315).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd18_kq_grain_bench() {
    let gpu = GpuDevice::init().expect("GPU init");
    let mut rng = Rng::new(181);
    let ms = env_list("KD18_BENCH_M", &[2048, 315]);
    {
        // Clock ramp.
        let (n, k, m) = (6144usize, 2560usize, 1024usize);
        let w = gen_kq(&gpu, &mut rng, Kq::Q6K, n, k);
        let x = upload(&gpu, &rng.f32s(m * k));
        let y = gpu.alloc_device_only::<f32>(m * n).unwrap();
        time_ms(&gpu, 200, || unsafe {
            assert_eq!(laiath_onednn_prefill_dense_q6_k_f32in(w.p[0].as_ptr(), w.p[1].as_ptr(),
                w.p[2].as_ptr() as *const i8, w.p[3].as_ptr() as *const u16, x.as_ptr(), y.as_mut_ptr(),
                m as i32, n as i32, k as i32, 0), 0);
        });
    }
    for &(name, fmt, n, k) in &KD18_SHAPES {
        let w = gen_kq(&gpu, &mut rng, fmt, n, k);
        for &m in &ms {
            let xh = rng.f32s(m * k);
            let x = upload(&gpu, &xh);
            let xb = upload(&gpu, &xh.iter().map(|&v| bf16_bits(v)).collect::<Vec<u16>>());
            let y = gpu.alloc_device_only::<f32>(m * n).unwrap();
            for bf16_in in [false, true] {
                let mut line = format!("KD18-BENCH {name} {} N={n} K={k} m={m}:", if bf16_in { "bf16in" } else { "f32in" });
                for g in [0usize, KD16_GRAIN] {
                    let (mi, ni, ki, gi) = (m as i32, n as i32, k as i32, g as i32);
                    let p = |i: usize| w.p[i].as_ptr();
                    let t = time_ms(&gpu, 30, || {
                        let rc = unsafe {
                            match (fmt, bf16_in) {
                                (Kq::Q6K, false) => laiath_onednn_prefill_dense_q6_k_f32in(p(0), p(1),
                                    p(2) as *const i8, p(3) as *const u16, x.as_ptr(), y.as_mut_ptr(), mi, ni, ki, gi),
                                (Kq::Q6K, true) => laiath_onednn_prefill_dense_q6_k(p(0), p(1),
                                    p(2) as *const i8, p(3) as *const u16, xb.as_ptr(), y.as_mut_ptr(), mi, ni, ki, gi),
                                (Kq::Q8_0, false) => laiath_onednn_prefill_dense_q8_0_f32in(p(0) as *const u16,
                                    p(1) as *const i8, x.as_ptr(), y.as_mut_ptr(), mi, ni, ki, gi),
                                (Kq::Q8_0, true) => laiath_onednn_prefill_dense_q8_0(p(0) as *const u16,
                                    p(1) as *const i8, xb.as_ptr(), y.as_mut_ptr(), mi, ni, ki, gi),
                            }
                        };
                        assert_eq!(rc, 0);
                    });
                    line += &format!(" g{g}={t:.4}ms");
                }
                println!("{line}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// KD-5d IQ4_XS decode GEMV (design doc kd/KD-5d-design.md). The kernel reads
// LAIATH_IQ4XS_GEMV per call: auto (default) | base | r1 | r2.
// ---------------------------------------------------------------------------

/// The 7 served IQ4_XS decode GEMV shapes (name, nrows, ncols).
const KD5D_SHAPES: [(&str, usize, usize); 7] = [
    ("gdn_qkv", 10240, 2560),
    ("ssm_out", 2560, 6144),
    ("gdn_gate", 6144, 2560),
    ("fa_q", 12288, 2560),
    ("lm_head", 248320, 2560),
    ("shexp_gu", 640, 2560),
    ("fa_kv", 512, 2560),
];
const KD5D_PATHS: [&str; 4] = ["base", "auto", "r1", "r2"];
const PEAK_GBPS: f64 = 590.754;

#[allow(unused_unsafe)]
fn set_iq4xs_gemv(mode: &str) {
    // SAFETY: single-threaded test (--test-threads=1); the kernel reads LAIATH_IQ4XS_GEMV per call.
    unsafe { std::env::set_var("LAIATH_IQ4XS_GEMV", mode) }
}

fn gemv(dtype: u32, w: *const u8, x: *const f32, y: *mut f32, n: usize, k: usize) {
    let rc = unsafe {
        match dtype {
            23 => laiath_dequant_matvec_iq4_xs(w, x, y, n as i32, k as i32),
            21 => laiath_dequant_matvec_iq3_s(w, x, y, n as i32, k as i32),
            20 => laiath_dequant_matvec_iq4_nl(w, x, y, n as i32, k as i32),
            _ => unreachable!(),
        }
    };
    assert_eq!(rc, 0, "gemv dtype {dtype} {n}x{k}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd5d_iq4xs_gemv_bench() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(5);
    for &(name, n, k) in &KD5D_SHAPES {
        let bytes = n * k / QK * BB;
        // Rotate over enough weight copies that the working set exceeds the L3 (>= 512 MB).
        let copies = ((512usize << 20) / bytes).max(1);
        let one = gen_iq4_xs(&mut rng, n, k);
        let mut all = Vec::with_capacity(bytes * copies);
        for _ in 0..copies { all.extend_from_slice(&one); }
        let w = upload(&gpu, &all);
        drop(all);
        let x = upload(&gpu, &rng.f32s(k));
        let y = gpu.alloc_device_only::<f32>(n).unwrap();
        let iters = if n > 100_000 { 30 } else { 400 };
        for path in KD5D_PATHS {
            set_iq4xs_gemv(path);
            let mut c = 0usize;
            for _ in 0..20 {
                gemv(23, unsafe { w.as_ptr().add((c % copies) * bytes) }, x.as_ptr(), y.as_mut_ptr(), n, k);
                c += 1;
            }
            let ms = time_ms(&gpu, iters, || {
                gemv(23, unsafe { w.as_ptr().add((c % copies) * bytes) }, x.as_ptr(), y.as_mut_ptr(), n, k);
                c += 1;
            });
            let us = ms * 1e3;
            let gbps = bytes as f64 / us / 1e3;
            let label = if path == "auto" { "new" } else { path };
            println!("KD5D-BENCH shape={n}x{k} path={label} us={us:.2} gbps={gbps:.1} bw_pct={:.1} ({name}, LAIATH_IQ4XS_GEMV={path})",
                     100.0 * gbps / PEAK_GBPS);
        }
    }
    set_iq4xs_gemv("auto");
}

/// Per-row f64 oracle over the dequantized weights (row by row, so lm_head needs no full matrix):
/// returns (y_exact, sum_i |w_i x_i|).
fn oracle_rows(dtype: u32, w: &[u8], x: &[f32], n: usize, k: usize, bb: usize, be: usize) -> (Vec<f64>, Vec<f64>) {
    let rb = k / be * bb;
    let mut row = vec![0f32; k];
    let mut ex = vec![0f64; n];
    let mut ab = vec![0f64; n];
    for r in 0..n {
        dequant_row(dtype, &w[r * rb..(r + 1) * rb], &mut row).expect("dequant_row");
        let (mut e, mut a) = (0f64, 0f64);
        for (&wi, &xi) in row.iter().zip(x) {
            let p = wi as f64 * xi as f64;
            e += p;
            a += p.abs();
        }
        ex[r] = e;
        ab[r] = a;
    }
    (ex, ab)
}

/// DA-52 bound and the file's f64-oracle tolerance; returns (cosine, rel-L2, worst err / bound).
fn check_vs_oracle(tag: &str, y: &[f32], ex: &[f64], ab: &[f64], k: usize) -> (f64, f64, f64) {
    let u = 1.0 / (1u64 << 24) as f64;
    let gamma = k as f64 * u / (1.0 - k as f64 * u);
    let mut worst = 0f64;
    for r in 0..y.len() {
        assert!(y[r].is_finite(), "{tag}: row {r} not finite");
        let err = (y[r] as f64 - ex[r]).abs();
        let bound = gamma * ab[r];
        assert!(err <= bound, "{tag}: row {r} |y - y_exact| = {err:e} > gamma_n * sum|w x| = {bound:e}");
        if bound > 0.0 { worst = worst.max(err / bound); }
    }
    let yd: Vec<f64> = y.iter().map(|&v| v as f64).collect();
    let cos = cosine(&yd, ex);
    let num: f64 = yd.iter().zip(ex).map(|(a, b)| (a - b) * (a - b)).sum();
    let den: f64 = ex.iter().map(|b| b * b).sum();
    let rel = (num / den.max(1e-30)).sqrt();
    assert!(cos >= 0.9999, "{tag}: cosine {cos}");
    assert!(rel <= 2e-3, "{tag}: rel-L2 {rel}");
    (cos, rel, worst)
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="dgpu-moe-3tier", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn kd5d_iq4xs_gemv_vs_oracle_and_bound() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut rng = Rng::new(0x5D);
    // Served shapes + tails (nrows not a multiple of the 8 / 16-row work-group tiles).
    let mut shapes: Vec<(usize, usize)> = KD5D_SHAPES.iter().map(|&(_, n, k)| (n, k)).collect();
    shapes.extend_from_slice(&[(641, 2560), (8191, 2560), (641, 6144), (1, 2560), (13, 6144)]);
    for &(n, k) in &shapes {
        let wh = gen_iq4_xs(&mut rng, n, k);
        let xh = rng.f32s(k);
        let (ex, ab) = oracle_rows(23, &wh, &xh, n, k, BB, QK);
        let w = upload(&gpu, &wh);
        let x = upload(&gpu, &xh);
        // One guard float past the output: no path may write beyond y[n).
        let y = gpu.alloc_device_only::<f32>(n + 1).unwrap();
        let mut base_bits: Vec<u32> = Vec::new();
        for path in KD5D_PATHS {
            set_iq4xs_gemv(path);
            y.copy_from_host(&vec![f32::from_bits(0x7FC0_DEAD); n + 1]).unwrap();
            gemv(23, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), n, k);
            let out = d2h(&y, n + 1);
            assert_eq!(out[n].to_bits(), 0x7FC0_DEAD, "{n}x{k} {path}: wrote past y[{n}]");
            let yv = &out[..n];
            let (cos, rel, worst) = check_vs_oracle(&format!("iq4_xs {n}x{k} {path}"), yv, &ex, &ab, k);
            let bits: Vec<u32> = yv.iter().map(|v| v.to_bits()).collect();
            if path == "base" {
                base_bits = bits;
            } else {
                let nd = bits.iter().zip(&base_bits).filter(|(a, b)| a != b).count();
                assert_eq!(nd, 0, "{n}x{k} {path}: {nd} rows differ bitwise from the base body");
            }
            println!("KD5D-U2 iq4_xs {n}x{k} path={path}: cos={cos:.7} relL2={rel:.2e} worst_err/bound={worst:.3e} bit==base");
        }
    }
    set_iq4xs_gemv("auto");
    // IQ3_S / IQ4_NL keep the base body: oracle bound here; the design doc compares the hashes
    // printed at base cc56005ac and at head.
    let other: [(u32, &str, usize, usize, usize, usize); 5] = [
        (21, "iq3_s", 6144, 2560, 110, 256),
        (21, "iq3_s", 2560, 6144, 110, 256),
        (21, "iq3_s", 640, 2560, 110, 256),
        (21, "iq3_s", 12288, 2560, 110, 256),
        (20, "iq4_nl", 2560, 640, 18, 32),
    ];
    for &(dtype, name, n, k, bb, be) in &other {
        let mut wh: Vec<u8> = (0..n * k / be * bb).map(|_| rng.next() as u8).collect();
        for blk in wh.chunks_mut(bb) {
            blk[..2].copy_from_slice(&rng.f16_bits().to_le_bytes());
        }
        let xh = rng.f32s(k);
        let (ex, ab) = oracle_rows(dtype, &wh, &xh, n, k, bb, be);
        let w = upload(&gpu, &wh);
        let x = upload(&gpu, &xh);
        let y = gpu.alloc_device_only::<f32>(n).unwrap();
        gemv(dtype, w.as_ptr(), x.as_ptr(), y.as_mut_ptr(), n, k);
        let yv = d2h(&y, n);
        let (cos, rel, worst) = check_vs_oracle(&format!("{name} {n}x{k}"), &yv, &ex, &ab, k);
        println!("KD5D-U2-OTHER {name} {n}x{k}: cos={cos:.7} relL2={rel:.2e} worst_err/bound={worst:.3e} hash={:016x}",
                 fnv(&f32_bytes(&yv)));
    }
    println!("*** PASS (KD-5d IQ4_XS GEMV vs oracle + bound) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
