// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Correctness tests for `laiath_gqa_attention_noncausal`:
//!
//!   M3 — `test_gpu_noncausal_vs_cpu_ref`
//!     Feeds the SYCL kernel the same bf16-rounded inputs as the f64 CPU
//!     reference and asserts tight agreement (< 5e-3 abs + rel). Runs on
//!     two small shapes (`tiny`, `small`). Isolates kernel error from
//!     PyTorch quantization.
//!
//!   M4 — `test_gpu_noncausal_vs_pytorch`
//!     Loads the Phase-0 PyTorch `.npy` fixtures for the three production
//!     Qwen3-8B-DFlash shapes (n_heads=32, n_kv=8, head_dim=128, q_len ∈
//!     {4, 16}, kv_len ∈ {16, 128, 32}), rounds inputs to bf16 on host,
//!     and compares the GPU output against `out_*.npy` within the bf16
//!     tolerance from K-026 (deleted, no replacement, issue #1177) (rel < 1.5e-2).
//!
//! Layout: the kernel takes head-major BF16 (`[n_heads, seq, head_dim]`)
//! for Q/K/V — K/V are GQA-expanded in host code before upload. The CPU
//! reference and PyTorch `.npy`s use `[seq, n_heads, head_dim]`; the tests
//! transpose between them.
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test gpu_attention_noncausal_test -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use std::path::{Path, PathBuf};

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;

// ---------------------------------------------------------------------------
// BF16 helpers (host-side, match the SYCL kernel's round-to-nearest-even)
// ---------------------------------------------------------------------------

fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

fn roundtrip_bf16(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect()
}

// Transpose `[seq, n_heads, head_dim]` -> `[n_heads, seq, head_dim]`, then
// bf16-round. Also returns a GQA-expanded variant if `n_src_heads != n_dst_heads`.
fn to_htd_bf16(src_thd: &[f32], t: usize, h: usize, d: usize) -> Vec<u16> {
    assert_eq!(src_thd.len(), t * h * d);
    let mut out = vec![0u16; h * t * d];
    for ti in 0..t {
        for hi in 0..h {
            for di in 0..d {
                let src = ti * h * d + hi * d + di;
                let dst = hi * t * d + ti * d + di;
                out[dst] = f32_to_bf16(src_thd[src]);
            }
        }
    }
    out
}

// Expand `[kv_len, n_kv, d]` -> `[n_q, kv_len, d]` with `n_q = n_kv * heads_per_kv`.
// Row `h` of the output reads from kv head `h / heads_per_kv`.
fn expand_kv_htd_bf16(
    kv_thd: &[f32], kv_len: usize, n_kv: usize, d: usize, n_q: usize,
) -> Vec<u16> {
    assert_eq!(kv_thd.len(), kv_len * n_kv * d);
    assert!(n_q % n_kv == 0);
    let heads_per_kv = n_q / n_kv;
    let mut out = vec![0u16; n_q * kv_len * d];
    for qh in 0..n_q {
        let kvh = qh / heads_per_kv;
        for kj in 0..kv_len {
            for di in 0..d {
                let src = kj * n_kv * d + kvh * d + di;
                let dst = qh * kv_len * d + kj * d + di;
                out[dst] = f32_to_bf16(kv_thd[src]);
            }
        }
    }
    out
}

// Convert head-major F32 output back to `[seq, n_heads, head_dim]`.
fn from_htd_f32(src_htd: &[f32], t: usize, h: usize, d: usize) -> Vec<f32> {
    assert_eq!(src_htd.len(), h * t * d);
    let mut out = vec![0f32; t * h * d];
    for hi in 0..h {
        for ti in 0..t {
            for di in 0..d {
                let src = hi * t * d + ti * d + di;
                let dst = ti * h * d + hi * d + di;
                out[dst] = src_htd[src];
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// CPU f64 reference — mirrors laiath_kernels::attention::gqa_noncausal_ref
// (which is `#[cfg(test)]` in the crate and therefore not importable from an
// integration test). Same math, replicated here so this integration test
// stays self-contained.
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn gqa_noncausal_ref_f64(
    q: &[f32], k: &[f32], v: &[f32], out: &mut [f32],
    q_len: usize, kv_len: usize,
    n_q_heads: usize, n_kv_heads: usize, head_dim: usize,
    scale: f32,
) {
    assert_eq!(n_q_heads % n_kv_heads, 0);
    let heads_per_kv = n_q_heads / n_kv_heads;
    let scale = scale as f64;
    let mut scores = vec![0f64; kv_len];
    for qi in 0..q_len {
        for qh in 0..n_q_heads {
            let kv_h = qh / heads_per_kv;
            let q_off = (qi * n_q_heads + qh) * head_dim;
            let mut max_s = f64::NEG_INFINITY;
            for kj in 0..kv_len {
                let k_off = (kj * n_kv_heads + kv_h) * head_dim;
                let mut dot = 0f64;
                for d in 0..head_dim {
                    dot += q[q_off + d] as f64 * k[k_off + d] as f64;
                }
                let s = dot * scale;
                scores[kj] = s;
                if s > max_s { max_s = s; }
            }
            let mut denom = 0f64;
            for kj in 0..kv_len {
                let e = (scores[kj] - max_s).exp();
                scores[kj] = e;
                denom += e;
            }
            let inv = 1f64 / denom;
            for kj in 0..kv_len {
                scores[kj] *= inv;
            }
            let dst_off = (qi * n_q_heads + qh) * head_dim;
            for d in 0..head_dim {
                let mut acc = 0f64;
                for kj in 0..kv_len {
                    let v_off = (kj * n_kv_heads + kv_h) * head_dim;
                    acc += scores[kj] * v[v_off + d] as f64;
                }
                out[dst_off + d] = acc as f32;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shape matrix (subset of Phase-0 fixtures; two smallest shapes only).
// ---------------------------------------------------------------------------

struct Shape {
    tag: &'static str,
    n_q: usize, n_kv: usize, hd: usize, q_len: usize, kv_len: usize,
    seed: u64,
}

const SHAPES: &[Shape] = &[
    Shape {
        tag: "tiny_h4_kv2_d16_q3_kv5",
        n_q: 4, n_kv: 2, hd: 16, q_len: 3, kv_len: 5, seed: 1000,
    },
    Shape {
        tag: "small_h8_kv2_d32_q4_kv16",
        n_q: 8, n_kv: 2, hd: 32, q_len: 4, kv_len: 16, seed: 1001,
    },
];

// Tiny xorshift64 for deterministic N(0, 0.5^2)-ish inputs without pulling a
// dep. Matches the spirit of the Phase-0 script's torch.randn * 0.5 (but the
// exact values differ — this test is GPU-vs-CPU only, not PyTorch-compared).
fn synth(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15);
    let mut out = Vec::with_capacity(n);
    // Box-Muller with two xorshift uniforms -> N(0,1), scaled by 0.5.
    while out.len() < n {
        let mut next_u = || -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Uniform in (0, 1). Avoid zero for log() below.
            (((state >> 11) as f64 / (1u64 << 53) as f64) as f32).max(1e-9)
        };
        let u1 = next_u();
        let u2 = next_u();
        let r  = (-2.0f32 * u1.ln()).sqrt();
        let th = 2.0f32 * std::f32::consts::PI * u2;
        out.push(r * th.cos() * 0.5);
        if out.len() < n { out.push(r * th.sin() * 0.5); }
    }
    out
}

// ---------------------------------------------------------------------------
// Main test
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,dflash2,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_noncausal_vs_cpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());

    for s in SHAPES {
        let q_size = s.q_len * s.n_q * s.hd;
        let kv_size = s.kv_len * s.n_kv * s.hd;

        let q_f32 = synth(q_size, s.seed);
        let k_f32 = synth(kv_size, s.seed.wrapping_add(17));
        let v_f32 = synth(kv_size, s.seed.wrapping_add(29));

        // BF16 round-trip on host so BOTH sides see the identical numerical
        // values. This isolates kernel error from quantization error.
        let q_rt = roundtrip_bf16(&q_f32);
        let k_rt = roundtrip_bf16(&k_f32);
        let v_rt = roundtrip_bf16(&v_f32);

        let scale = 1.0f32 / (s.hd as f32).sqrt();

        // CPU f64 reference on THD layout, rounded values.
        let mut cpu_out_thd = vec![0f32; q_size];
        gqa_noncausal_ref_f64(
            &q_rt, &k_rt, &v_rt, &mut cpu_out_thd,
            s.q_len, s.kv_len, s.n_q, s.n_kv, s.hd, scale);

        // GPU kernel requires head-major BF16 with K/V pre-expanded.
        let q_bf16_htd = to_htd_bf16(&q_rt, s.q_len, s.n_q, s.hd);
        let k_bf16_htd = expand_kv_htd_bf16(&k_rt, s.kv_len, s.n_kv, s.hd, s.n_q);
        let v_bf16_htd = expand_kv_htd_bf16(&v_rt, s.kv_len, s.n_kv, s.hd, s.n_q);

        let d_q = gpu.alloc::<u16>(s.n_q * s.q_len * s.hd).expect("alloc q");
        let d_k = gpu.alloc::<u16>(s.n_q * s.kv_len * s.hd).expect("alloc k");
        let d_v = gpu.alloc::<u16>(s.n_q * s.kv_len * s.hd).expect("alloc v");
        let d_o = gpu.alloc::<f32>(s.n_q * s.q_len * s.hd).expect("alloc out");
        d_q.copy_from_host(&q_bf16_htd).expect("h2d q");
        d_k.copy_from_host(&k_bf16_htd).expect("h2d k");
        d_v.copy_from_host(&v_bf16_htd).expect("h2d v");

        let rc = unsafe {
            attention::laiath_gqa_attention_noncausal(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_o.as_mut_ptr(),
                s.q_len as i32, s.kv_len as i32,
                s.n_q as i32, s.n_kv as i32, s.hd as i32,
                scale,
            )
        };
        assert_eq!(rc, 0, "[{}] kernel rc={rc}", s.tag);

        let mut gpu_out_htd = vec![0f32; s.n_q * s.q_len * s.hd];
        d_o.copy_to_host(&mut gpu_out_htd).expect("d2h");
        let gpu_out_thd = from_htd_f32(&gpu_out_htd, s.q_len, s.n_q, s.hd);

        // Errors vs CPU f64 ref.
        let mut max_err = 0f32;
        let mut max_err_idx = 0usize;
        let mut sum_sq = 0f64;
        for i in 0..q_size {
            let e = (gpu_out_thd[i] - cpu_out_thd[i]).abs();
            if e > max_err { max_err = e; max_err_idx = i; }
            sum_sq += (e as f64) * (e as f64);
        }
        let rms = (sum_sq / q_size as f64).sqrt() as f32;
        let ref_peak = cpu_out_thd.iter().cloned()
            .fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
        let rel = max_err / ref_peak;

        println!(
            "[{}] q_size={q_size}  max_err={max_err:.3e} @ {max_err_idx}  \
             rms={rms:.3e}  |ref|_inf={ref_peak:.3e}  rel={rel:.3e}",
            s.tag);

        // Dominant error source is the ONE intermediate BF16 round-trip
        // between the two matmuls (softmax output is cast to BF16 before
        // the second GEMM), which is worth ~1 bf16 ULP ≈ 0.39% relative.
        // Empirical numbers on the tiny + small shapes: max_abs ≈ 1.3e-3,
        // rel ≈ 2.5e-3 — plenty below the bf16 gate in K-026 (deleted, no replacement, issue #1177)
        // (~1e-2 for bf16 paths). Gate at 5e-3 abs + 5e-3 rel; anything
        // larger points at a real kernel bug.
        assert!(max_err < 5e-3 && rel < 5e-3,
            "[{}] max_err {max_err:.3e} / rel {rel:.3e} exceeds 5e-3 gate",
            s.tag);
    }
    println!("*** PASS ***");
}

// ===========================================================================
// M4 — GPU vs PyTorch fixtures (bf16 tolerance)
// ===========================================================================

// Minimal .npy reader (float32 only). Copy of the pattern used by
// `laiath-core/tests/qwen3_8b_prefill_test.rs::load_npy_f32`.
fn read_npy_header(data: &[u8]) -> (usize, String) {
    assert_eq!(&data[..6], b"\x93NUMPY", "not a .npy file");
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&data[header_offset..header_offset + header_len])
        .unwrap()
        .to_string();
    (header_offset + header_len, header)
}

fn load_npy_f32(path: &Path) -> Vec<f32> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let (data_start, header) = read_npy_header(&data);
    assert!(
        header.contains("'<f4'") || header.contains("'float32'"),
        "{path:?} expected float32, got: {header}"
    );
    data[data_start..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn fixtures_dir() -> PathBuf {
    // tests/ -> laiath-kernels/ -> crates/ -> laiath/ -> repo root/laiath/
    // cargo sets CARGO_MANIFEST_DIR = .../laiath/crates/laiath-kernels
    let manifest = laiath_test_meta::manifest_dir!();
    manifest
        .parent().unwrap()  // crates/
        .parent().unwrap()  // laiath/
        .join("reference_data_dflash")
        .join("attn_noncausal")
}

const PROD_SHAPES: &[Shape] = &[
    Shape { tag: "prod_h32_kv8_d128_q4_kv16",
            n_q: 32, n_kv: 8, hd: 128, q_len: 4,  kv_len: 16,  seed: 0 },
    Shape { tag: "prod_h32_kv8_d128_q4_kv128",
            n_q: 32, n_kv: 8, hd: 128, q_len: 4,  kv_len: 128, seed: 0 },
    Shape { tag: "prod_h32_kv8_d128_q16_kv32",
            n_q: 32, n_kv: 8, hd: 128, q_len: 16, kv_len: 32,  seed: 0 },
];

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching,dflash2,dspark", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn test_gpu_noncausal_vs_pytorch() {
    let dir = fixtures_dir();
    let meta = dir.join("meta.json");
    if !meta.exists() {
        eprintln!(
            "SKIP: fixtures missing at {dir:?}. Regenerate with \
             a PyTorch export script (hook Qwen3-8B noncausal attention layer, capture Q/K/V/output as .npy with NeoX RoPE reference)."
        );
        return;
    }

    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    println!(
        "Error floor decomposition (per-element):\n  \
         ~0.4% rel from Q/K/V input bf16 cast (RNE, 1 ULP),\n  \
         ~0.4% rel from intermediate softmax→bf16 cast between the two matmuls,\n  \
         kernel + oneDNN BF16 GEMM ≈ 0.\n  \
         Expected total rel ≈ 5-8e-3; bf16 gate per K-026 (deleted, no replacement, issue #1177) is 1.5e-2."
    );

    for s in PROD_SHAPES {
        let q_thd = load_npy_f32(&dir.join(format!("q_{}.npy",   s.tag)));
        let k_thd = load_npy_f32(&dir.join(format!("k_{}.npy",   s.tag)));
        let v_thd = load_npy_f32(&dir.join(format!("v_{}.npy",   s.tag)));
        let out_ref = load_npy_f32(&dir.join(format!("out_{}.npy", s.tag)));

        let q_size = s.q_len * s.n_q * s.hd;
        let kv_size = s.kv_len * s.n_kv * s.hd;
        assert_eq!(q_thd.len(),   q_size,  "[{}] q shape mismatch",   s.tag);
        assert_eq!(k_thd.len(),   kv_size, "[{}] k shape mismatch",   s.tag);
        assert_eq!(v_thd.len(),   kv_size, "[{}] v shape mismatch",   s.tag);
        assert_eq!(out_ref.len(), q_size,  "[{}] out shape mismatch", s.tag);

        let scale = 1.0f32 / (s.hd as f32).sqrt();

        // Host-side bf16 round-trip (PyTorch fixtures are f32, our kernel
        // consumes bf16). The intermediate softmax→bf16 cast happens inside
        // the kernel.
        let q_bf16_htd = to_htd_bf16(&q_thd, s.q_len, s.n_q, s.hd);
        let k_bf16_htd = expand_kv_htd_bf16(&k_thd, s.kv_len, s.n_kv, s.hd, s.n_q);
        let v_bf16_htd = expand_kv_htd_bf16(&v_thd, s.kv_len, s.n_kv, s.hd, s.n_q);

        let d_q = gpu.alloc::<u16>(s.n_q * s.q_len * s.hd).expect("alloc q");
        let d_k = gpu.alloc::<u16>(s.n_q * s.kv_len * s.hd).expect("alloc k");
        let d_v = gpu.alloc::<u16>(s.n_q * s.kv_len * s.hd).expect("alloc v");
        let d_o = gpu.alloc::<f32>(s.n_q * s.q_len * s.hd).expect("alloc out");
        d_q.copy_from_host(&q_bf16_htd).expect("h2d q");
        d_k.copy_from_host(&k_bf16_htd).expect("h2d k");
        d_v.copy_from_host(&v_bf16_htd).expect("h2d v");

        let rc = unsafe {
            attention::laiath_gqa_attention_noncausal(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_o.as_mut_ptr(),
                s.q_len as i32, s.kv_len as i32,
                s.n_q as i32, s.n_kv as i32, s.hd as i32,
                scale,
            )
        };
        assert_eq!(rc, 0, "[{}] kernel rc={rc}", s.tag);

        let mut gpu_out_htd = vec![0f32; s.n_q * s.q_len * s.hd];
        d_o.copy_to_host(&mut gpu_out_htd).expect("d2h");
        let gpu_out_thd = from_htd_f32(&gpu_out_htd, s.q_len, s.n_q, s.hd);

        let mut max_err = 0f32;
        let mut max_err_idx = 0usize;
        let mut sum_sq = 0f64;
        for i in 0..q_size {
            let e = (gpu_out_thd[i] - out_ref[i]).abs();
            if e > max_err { max_err = e; max_err_idx = i; }
            sum_sq += (e as f64) * (e as f64);
        }
        let rms = (sum_sq / q_size as f64).sqrt() as f32;
        let ref_peak = out_ref.iter().cloned()
            .fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
        let rel = max_err / ref_peak;

        println!(
            "[{}] q_size={q_size}  max_err={max_err:.3e} @ {max_err_idx}  \
             rms={rms:.3e}  |ref|_inf={ref_peak:.3e}  rel={rel:.3e}",
            s.tag);

        // bf16 tolerance gate per K-026 (deleted, no replacement, issue #1177).
        assert!(rel < 1.5e-2,
            "[{}] rel {rel:.3e} exceeds bf16 gate 1.5e-2 \
             (max_err {max_err:.3e}, peak {ref_peak:.3e})",
            s.tag);
        // Secondary alarm — if observed rel creeps above 1e-2 we want to
        // know even though we haven't failed the spec gate.
        if rel > 1.0e-2 {
            eprintln!(
                "  WARN: [{}] rel {rel:.3e} exceeds 1e-2 soft alarm — \
                 investigate if this grows across kernel revisions.",
                s.tag);
        }
    }
    println!("*** PASS (bf16 tol, 3/3 production shapes) ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
