// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! oneDNN dense prefill GEMM (`sycl/prefill_gemm_quant.cpp`, M > 64 path):
//! run-to-run determinism and accuracy of `laiath_onednn_prefill_dense_q6_k_f32in`
//! at the qwen4exp layer-3 FA attn_k shape (M=637, N=512, K=2560).
//!
//! 1. `pgq_dense_q6k_f32in_bitexact_across_launches`: >= 16 launches on the same
//!    inputs (output buffer allocated once, never reset), with an unrelated
//!    pgq GEMM at another M in between, must give identical output hashes.
//!    Without `set_deterministic(true)` oneDNN may use a split-K kernel with
//!    atomic f32 reductions, whose sum order changes per launch.
//! 2. `pgq_dense_q6k_f32in_accuracy_vs_oracle`: the bf16-staged oneDNN arm vs a
//!    host f64 oracle (exact Q6_K dequant, f32 activations) and vs the per-token
//!    f32 ESIMD arm (`laiath_esimd_dequant_matvec_q6_k_soa_aosparity`, the arm
//!    taken with LAIATH_PREFILL_M64_ONEDNN=0). Gate: cosine >= 0.9999 per
//!    output row for both arms; the error numbers are printed.
//!
//! The `grain == 0` dense entries ask oneDNN for the deterministic kernel by default (issue 301;
//! `LAIATH_PREFILL_ONEDNN_DETERMINISTIC=0` opts out, read once per process by
//! prefill_gemm_quant.cpp), so this test runs in the default env and guards that default; run it
//! with the knob unset. Fixed-grain calls (grain > 0) are always deterministic.
//!
//! Run:
//!   cargo test --release -p laiath-kernels --features sycl \
//!     --test gpu_pgq_dense_determinism_test -- --test-threads=1 --nocapture

#![cfg(feature = "sycl")]

use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_aosparity;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::onednn::laiath_onednn_prefill_dense_q6_k_f32in;

const M: usize = 637;
const N: usize = 512;
const K: usize = 2560;
const QK_K: usize = 256;
const BPR: usize = K / QK_K;
const RUNS: usize = 16;
/// Perturbing GEMM between target launches (a different primitive).
const M_ALT: usize = 300;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

struct Q6k {
    ql: Vec<u8>,
    qh: Vec<u8>,
    sc: Vec<i8>,
    d: Vec<u16>,
}

fn q6k_fixture(seed: u64) -> Q6k {
    let mut r = Rng(seed);
    let blocks = N * BPR;
    Q6k {
        ql: (0..blocks * 128).map(|_| r.next_u64() as u8).collect(),
        qh: (0..blocks * 64).map(|_| r.next_u64() as u8).collect(),
        sc: (0..blocks * 16).map(|_| ((r.next_u64() % 127) as i32 - 63) as i8).collect(),
        d: (0..blocks)
            .map(|_| half::f16::from_f32(0.0005 + 0.002 * r.unit()).to_bits())
            .collect(),
    }
}

/// Exact Q6_K dequant of the SOA layout (same block mapping as
/// `dequant_q6k_to_bf16`), row-major [N][K] f64.
fn q6k_dequant_host(w: &Q6k) -> Vec<f64> {
    let mut out = vec![0f64; N * K];
    for n in 0..N {
        for b in 0..BPR {
            let blk = n * BPR + b;
            let ql = &w.ql[blk * 128..blk * 128 + 128];
            let qh = &w.qh[blk * 64..blk * 64 + 64];
            let sc = &w.sc[blk * 16..blk * 16 + 16];
            let d = half::f16::from_bits(w.d[blk]).to_f64();
            let o = &mut out[n * K + b * QK_K..n * K + b * QK_K + QK_K];
            for it in 0..2 {
                let ql_i = &ql[it * 64..];
                let qh_i = &qh[it * 32..];
                let sc_i = &sc[it * 8..];
                for l in 0..32 {
                    let q1 = ((ql_i[l] & 0x0F) | (((qh_i[l] >> 0) & 3) << 4)) as i32 - 32;
                    let q2 = ((ql_i[l + 32] & 0x0F) | (((qh_i[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql_i[l] >> 4) | (((qh_i[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql_i[l + 32] >> 4) | (((qh_i[l] >> 6) & 3) << 4)) as i32 - 32;
                    let s = l / 16;
                    let y = it * 128;
                    o[y + l] = d * sc_i[s] as f64 * q1 as f64;
                    o[y + 32 + l] = d * sc_i[2 + s] as f64 * q2 as f64;
                    o[y + 64 + l] = d * sc_i[4 + s] as f64 * q3 as f64;
                    o[y + 96 + l] = d * sc_i[6 + s] as f64 * q4 as f64;
                }
            }
        }
    }
    out
}

/// Activations: uniform [-1, 1) with every 97th channel scaled x16 (outlier
/// channels, as in LLM hidden states).
fn activations(m: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..m * K)
        .map(|i| {
            let v = 2.0 * r.unit() - 1.0;
            if (i % K) % 97 == 5 { v * 16.0 } else { v }
        })
        .collect()
}

struct Dev {
    ql: DeviceBuffer<u8>,
    qh: DeviceBuffer<u8>,
    sc: DeviceBuffer<i8>,
    d: DeviceBuffer<u16>,
}

fn upload(gpu: &GpuDevice, w: &Q6k) -> Dev {
    let dev = Dev {
        ql: gpu.alloc::<u8>(w.ql.len()).expect("alloc ql"),
        qh: gpu.alloc::<u8>(w.qh.len()).expect("alloc qh"),
        sc: gpu.alloc::<i8>(w.sc.len()).expect("alloc sc"),
        d: gpu.alloc::<u16>(w.d.len()).expect("alloc d"),
    };
    dev.ql.copy_from_host(&w.ql).expect("h2d ql");
    dev.qh.copy_from_host(&w.qh).expect("h2d qh");
    dev.sc.copy_from_host(&w.sc).expect("h2d sc");
    dev.d.copy_from_host(&w.d).expect("h2d d");
    dev
}

fn pgq(w: &Dev, x: &DeviceBuffer<f32>, y: &DeviceBuffer<f32>, m: usize) {
    let rc = unsafe {
        laiath_onednn_prefill_dense_q6_k_f32in(
            w.ql.as_ptr(), w.qh.as_ptr(), w.sc.as_ptr(), w.d.as_ptr(),
            x.as_ptr(), y.as_mut_ptr(), m as i32, N as i32, K as i32, 0,
        )
    };
    assert_eq!(rc, 0, "laiath_onednn_prefill_dense_q6_k_f32in rc={rc} m={m}");
}

fn fnv1a(v: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pgq_dense_q6k_f32in_bitexact_across_launches() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let w = upload(&gpu, &q6k_fixture(0x6b_0637));
    let xh = activations(M, 0xa11ce);
    let xalt_h = activations(M_ALT, 0xb0b);
    let x = gpu.alloc::<f32>(M * K).expect("alloc x");
    x.copy_from_host(&xh).expect("h2d x");
    let xalt = gpu.alloc::<f32>(M_ALT * K).expect("alloc xalt");
    xalt.copy_from_host(&xalt_h).expect("h2d xalt");
    // Allocated once, never reset between launches (R2R residue convention).
    let y = gpu.alloc::<f32>(M * N).expect("alloc y");
    let yalt = gpu.alloc::<f32>(M_ALT * N).expect("alloc yalt");

    let mut hashes = Vec::with_capacity(RUNS);
    let mut first: Vec<f32> = Vec::new();
    let mut first_diff: Option<(usize, usize, f32, f32)> = None;
    for run in 0..RUNS {
        pgq(&w, &x, &y, M);
        pgq(&w, &xalt, &yalt, M_ALT);
        gpu.sync();
        let mut h = vec![0f32; M * N];
        y.copy_to_host(&mut h).expect("d2h y");
        let hv = fnv1a(&h);
        println!("  run {run:2}: hash {hv:016x}");
        if run == 0 {
            first = h;
        } else if first_diff.is_none() && hv != hashes[0] {
            let i = first.iter().zip(&h).position(|(a, b)| a.to_bits() != b.to_bits()).unwrap();
            first_diff = Some((run, i, first[i], h[i]));
        }
        hashes.push(hv);
    }
    let mut distinct = hashes.clone();
    distinct.sort_unstable();
    distinct.dedup();
    println!("PGQ-DET M={M} N={N} K={K} runs={RUNS} distinct_hashes={}", distinct.len());
    if let Some((run, i, a, b)) = first_diff {
        panic!(
            "pgq dense Q6_K f32in not bit-exact: {} distinct hashes over {RUNS} runs; \
             first diff run {run} idx {i} (row {} col {}): {a:e} vs {b:e}",
            distinct.len(), i / N, i % N
        );
    }
    println!("pgq_dense_q6k_f32in_bitexact_across_launches GPU_RAN=1 PASS");
}

fn cos_and_rel(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (mut dot, mut na, mut nb, mut err) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
        err += (x - y) * (x - y);
    }
    (dot / (na.sqrt() * nb.sqrt()), (err / nb).sqrt())
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn pgq_dense_q6k_f32in_accuracy_vs_oracle() {
    let gpu = GpuDevice::init().expect("GPU init");
    let wh = q6k_fixture(0x6b_0637);
    let w = upload(&gpu, &wh);
    let xh = activations(M, 0xa11ce);
    let x = gpu.alloc::<f32>(M * K).expect("alloc x");
    x.copy_from_host(&xh).expect("h2d x");
    let y = gpu.alloc::<f32>(M * N).expect("alloc y");
    pgq(&w, &x, &y, M);
    gpu.sync();
    let mut y_pgq = vec![0f32; M * N];
    y.copy_to_host(&mut y_pgq).expect("d2h y");

    // Per-token f32 ESIMD arm, one matvec per row.
    let yt = gpu.alloc::<f32>(M * N).expect("alloc yt");
    for m in 0..M {
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q6_k_soa_aosparity(
                w.ql.as_ptr(), w.qh.as_ptr(), w.sc.as_ptr() as *const u8,
                w.d.as_ptr() as *const u8,
                x.as_ptr().add(m * K), yt.as_mut_ptr().add(m * N),
                N as i32, K as i32,
            )
        };
        assert_eq!(rc, 0, "aosparity rc={rc} row {m}");
    }
    gpu.sync();
    let mut y_tok = vec![0f32; M * N];
    yt.copy_to_host(&mut y_tok).expect("d2h yt");

    let wd = q6k_dequant_host(&wh);
    let (mut worst_pgq, mut worst_tok) = ((1f64, 0f64, 0usize), (1f64, 0f64, 0usize));
    let (mut max_abs_pgq_tok, mut sum_cos_pgq) = (0f64, 0f64);
    for m in 0..M {
        let xr = &xh[m * K..m * K + K];
        let oracle: Vec<f64> = (0..N)
            .map(|n| {
                let wr = &wd[n * K..n * K + K];
                xr.iter().zip(wr).map(|(a, b)| *a as f64 * b).sum()
            })
            .collect();
        let p: Vec<f64> = y_pgq[m * N..m * N + N].iter().map(|v| *v as f64).collect();
        let t: Vec<f64> = y_tok[m * N..m * N + N].iter().map(|v| *v as f64).collect();
        let (cp, rp) = cos_and_rel(&p, &oracle);
        let (ct, rt) = cos_and_rel(&t, &oracle);
        sum_cos_pgq += cp;
        if cp < worst_pgq.0 { worst_pgq = (cp, rp, m); }
        if ct < worst_tok.0 { worst_tok = (ct, rt, m); }
        for (a, b) in p.iter().zip(&t) {
            max_abs_pgq_tok = max_abs_pgq_tok.max((a - b).abs());
        }
    }
    println!(
        "PGQ-ACC pgq(bf16-staged) vs f64 oracle: worst row cos={:.7} rel_l2={:.3e} (row {}), mean cos={:.7}",
        worst_pgq.0, worst_pgq.1, worst_pgq.2, sum_cos_pgq / M as f64
    );
    println!(
        "PGQ-ACC per-token f32 ESIMD vs f64 oracle: worst row cos={:.9} rel_l2={:.3e} (row {})",
        worst_tok.0, worst_tok.1, worst_tok.2
    );
    println!("PGQ-ACC max|pgq - per_token| = {max_abs_pgq_tok:.4e}");
    assert!(worst_tok.0 >= 0.9999, "per-token arm cos {} < 0.9999", worst_tok.0);
    assert!(worst_pgq.0 >= 0.9999, "pgq arm cos {} < 0.9999", worst_pgq.0);
    println!("pgq_dense_q6k_f32in_accuracy_vs_oracle GPU_RAN=1 PASS");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
