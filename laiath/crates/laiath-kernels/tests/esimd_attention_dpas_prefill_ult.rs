// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DPAS prefill attention — kernel ULT.
//!
//! Tests DPAS prefill entry points against a GPU reference:
//!   1. `laiath_gqa_attention_prefill_dpas`        (f32 I/O)
//!   2. `laiath_gqa_attention_prefill_dpas_bf16_paged` (bf16 paged)
//!
//! Reference = onednn matmul (Q*K^T + attn*V) + ESIMD causal softmax.
//! All combos: ~1 second total GPU time (no slow CPU f64 reference).
//!
//! Run:
//! ```cmd
//! cargo build -p laiath-kernels --release --features sycl
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test esimd_attention_dpas_prefill_ult -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::onednn;

include!("fixtures/prefill_dpas_hd256_fixture.rs");

const PAGE_SIZE: usize = 64;
const COSSIM_GATE_DPAS: f64 = 0.9999;

// ---------------------------------------------------------------------------
// Lcg + bf16 helpers
// ---------------------------------------------------------------------------

struct Lcg(u64);
impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32_normal(&mut self) -> f32 {
        let u1 = (self.next_u64() as f64) / (u64::MAX as f64) + 1e-12;
        let u2 = (self.next_u64() as f64) / (u64::MAX as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let z = r * (2.0 * std::f64::consts::PI * u2).cos();
        (z * 0.0625) as f32
    }
    fn next_f32_uniform(&mut self) -> f32 {
        let u = (self.next_u64() as f64) / (u64::MAX as f64);
        ((u - 0.5) * 1.0) as f32
    }
}

fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let rounding_bias = 0x7fff_u32.wrapping_add((bits >> 16) & 1);
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

// ---------------------------------------------------------------------------
// Cosine similarity
// ---------------------------------------------------------------------------

fn cossim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let xx = *x as f64;
        let yy = *y as f64;
        dot += xx * yy;
        na += xx * xx;
        nb += yy * yy;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    dot / denom
}

fn compare(label: &str, gpu: &[f32], ref_out: &[f32], gate: f64) {
    let cs = cossim(gpu, ref_out);
    let n_nan = gpu.iter().filter(|x| x.is_nan() || x.is_infinite()).count();
    let max_err = gpu.iter().zip(ref_out.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    println!("  {label}: cossim={cs:.6} max_err={max_err:.3e} n_nan/inf={n_nan}");
    assert!(cs >= gate, "{label}: cossim {cs:.6} < gate {gate:.6}");
    assert_eq!(n_nan, 0, "{label}: {n_nan} NaN/Inf in GPU output");
}

// ---------------------------------------------------------------------------
// Scrambled-paged KV pool builder
// ---------------------------------------------------------------------------

/// Run `f(row_index, row)` for every `row`-sized chunk of `out`, rows dealt round-robin to one thread per core.
fn par_rows<T: Send>(out: &mut [T], row: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let n = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut work: Vec<Vec<(usize, &mut [T])>> = (0..n).map(|_| Vec::new()).collect();
    for (i, o) in out.chunks_mut(row).enumerate() {
        work[i % n].push((i, o));
    }
    std::thread::scope(|s| {
        for part in work {
            let f = &f;
            s.spawn(move || part.into_iter().for_each(|(i, o)| f(i, o)));
        }
    });
}

fn scramble_block_table(n_blocks: usize, seed: u64) -> Vec<i32> {
    let mut rng = Lcg(seed);
    let mut bt: Vec<i32> = (0..n_blocks as i32).collect();
    for i in (1..n_blocks).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        bt.swap(i, j);
    }
    bt
}

fn make_scrambled_pool(kv_bf16: &[u16], kv_len: usize, page_size: usize) -> (Vec<u16>, Vec<i32>) {
    let per_row = N_KV_HEADS * HEAD_DIM;
    let n_blocks = kv_len.div_ceil(page_size);
    let pool_rows = n_blocks * page_size;
    let mut pool = vec![0u16; pool_rows * per_row];
    let bt = scramble_block_table(n_blocks, 0xC0FFEE_B16_u64);
    let per_page = page_size * per_row;
    for lp in 0..n_blocks {
        let pp = bt[lp] as usize;
        let src_start = lp * per_page;
        let dst_start = pp * per_page;
        let copy_elems = std::cmp::min(per_page, kv_len * per_row - src_start);
        pool[dst_start..dst_start + copy_elems].copy_from_slice(&kv_bf16[src_start..src_start + copy_elems]);
    }
    (pool, bt)
}

// ---------------------------------------------------------------------------
// GPU reference: onednn Q*K^T + ESIMD causal softmax + onednn attn*V
// ---------------------------------------------------------------------------

struct RefCase {
    q_len: usize,
    kv_len: usize,
    label: &'static str,
}

/// All valid (q_len, kv_len) combos with q_len <= kv_len.
const REF_CASES: &[RefCase] = &[
    // Fresh prefill (q_len == kv_len, q_start_pos = 0)
    RefCase { q_len: 512,  kv_len: 512,   label: "fresh_512" },
    RefCase { q_len: 3001, kv_len: 3001,  label: "tile_bdy_3001" },
    RefCase { q_len: 4096, kv_len: 4096,  label: "fresh_4096" },
    // Continuation (kv_len > q_len, q_start_pos = kv_len - q_len)
    RefCase { q_len: 512,  kv_len: 32768, label: "cont_512_32k" },
    RefCase { q_len: 3001, kv_len: 8192,  label: "cont_3001_8k" },
    // Unaligned kv_len (not a multiple of page_size=64)
    RefCase { q_len: 64,   kv_len: 1050,  label: "cont_unaligned_1050" },
];

/// Max GPU memory (in bytes) for the intermediate scores tensor.
/// Arc B390 has 12 GB; we leave room for Q/K/V/scratch.
const MAX_SCORES_BYTES: usize = 4 << 30; // 4 GB

struct RefData {
    q_f32: Vec<f32>,
    k_bf16: Vec<u16>,
    v_bf16: Vec<u16>,
}

/// Generate fixture data for one (q_len, kv_len) combo.
fn gen_fixture(q_len: usize, kv_len: usize) -> RefData {
    let nq = q_len * N_Q_HEADS * HEAD_DIM;
    let nkv = kv_len * N_KV_HEADS * HEAD_DIM;
    let mut rng = Lcg(FIXTURE_SEED);
    let q: Vec<f32> = (0..nq).map(|_| rng.next_f32_normal()).collect();
    let k_raw: Vec<f32> = (0..nkv).map(|_| rng.next_f32_normal()).collect();
    let v_raw: Vec<f32> = (0..nkv).map(|_| rng.next_f32_uniform()).collect();
    let k_bf16: Vec<u16> = k_raw.iter().map(|&x| f32_to_bf16_rne(x)).collect();
    let v_bf16: Vec<u16> = v_raw.iter().map(|&x| f32_to_bf16_rne(x)).collect();
    RefData { q_f32: q, k_bf16, v_bf16 }
}

/// Build GPU reference output for one (q_len, kv_len) combo.
///
/// Steps:
///   1. Reorder Q to [N_Q_HEADS, q_len, HEAD_DIM] bf16
///   2. Replicate K,V to [N_Q_HEADS, kv_len, HEAD_DIM] bf16
///   3. scores = onednn_batched_bt(Q, K)     -> [NQ, q_len, kv_len] f32
///   4. attn   = esimd_ref_causal_softmax(scores) -> [NQ, q_len, kv_len] bf16
///   5. output = onednn_batched(attn, V)     -> [NQ, q_len, HEAD_DIM] f32
///   6. Transpose output to [q_len, N_Q_HEADS, HEAD_DIM]
fn gpu_sdp_reference(gpu: &GpuDevice, data: &RefData, q_len: usize, kv_len: usize) -> Vec<f32> {
    let nq = N_Q_HEADS;
    let nkv = N_KV_HEADS;
    let hd = HEAD_DIM;
    let gqa = nq / nkv;
    let scale = 1.0f32 / (hd as f32).sqrt();

    // ---- Prepare reordered/replicated tensors on CPU ----

    // Q: [q_len, nq, hd] -> [nq, q_len, hd] bf16
    let q_bf16_batch: Vec<u16> = {
        let mut buf = vec![0u16; nq * q_len * hd];
        for qh in 0..nq {
            for qi in 0..q_len {
                for d in 0..hd {
                    let src = qi * nq * hd + qh * hd + d;
                    let dst = qh * q_len * hd + qi * hd + d;
                    buf[dst] = f32_to_bf16_rne(data.q_f32[src]);
                }
            }
        }
        buf
    };

    // K: [kv_len, nkv, hd] -> [nq, kv_len, hd] bf16 (replicate each kv_h)
    let k_bf16_rep: Vec<u16> = {
        let mut buf = vec![0u16; nq * kv_len * hd];
        for qh in 0..nq {
            let kv_h = qh / gqa;
            for ki in 0..kv_len {
                let src = ki * nkv * hd + kv_h * hd;
                let dst = qh * kv_len * hd + ki * hd;
                buf[dst..dst + hd].copy_from_slice(&data.k_bf16[src..src + hd]);
            }
        }
        buf
    };

    // V: same replication
    let v_bf16_rep: Vec<u16> = {
        let mut buf = vec![0u16; nq * kv_len * hd];
        for qh in 0..nq {
            let kv_h = qh / gqa;
            for ki in 0..kv_len {
                let src = ki * nkv * hd + kv_h * hd;
                let dst = qh * kv_len * hd + ki * hd;
                buf[dst..dst + hd].copy_from_slice(&data.v_bf16[src..src + hd]);
            }
        }
        buf
    };

    // ---- Allocate GPU buffers ----
    let d_q = gpu.alloc::<u16>(q_bf16_batch.len()).unwrap();
    let d_k = gpu.alloc::<u16>(k_bf16_rep.len()).unwrap();
    let d_v = gpu.alloc::<u16>(v_bf16_rep.len()).unwrap();
    let d_scores = gpu.alloc::<f32>(nq * q_len * kv_len).unwrap();
    let d_attn = gpu.alloc::<u16>(nq * q_len * kv_len).unwrap();
    let d_out = gpu.alloc::<f32>(nq * q_len * hd).unwrap();

    d_q.copy_from_host(&q_bf16_batch).unwrap();
    d_k.copy_from_host(&k_bf16_rep).unwrap();
    d_v.copy_from_host(&v_bf16_rep).unwrap();

    // ---- Step 1: Q @ K^T -> scores (bf16 batched matmul with B^T) ----
    let rc = unsafe {
        onednn::laiath_onednn_matmul_bf16_batched_bt(
            d_q.as_ptr(), d_k.as_ptr(), d_scores.as_mut_ptr(),
            nq as i32, q_len as i32, hd as i32, kv_len as i32,
        )
    };
    assert_eq!(rc, 0, "onednn_batched_bt rc={rc}");

    // ---- Step 2: causal softmax (scale + mask + softmax -> bf16) ----
    let rc = unsafe {
        attention::laiath_esimd_ref_causal_softmax(
            d_scores.as_mut_ptr(), d_attn.as_mut_ptr(),
            q_len as i32, nq as i32, kv_len as i32,
            scale, q_start_pos(q_len, kv_len).unwrap() as i32,
        )
    };
    assert_eq!(rc, 0, "ref_causal_softmax rc={rc}");

    // ---- Step 3: attn @ V -> output (bf16 batched matmul) ----
    let rc = unsafe {
        onednn::laiath_onednn_matmul_bf16_batched(
            d_attn.as_ptr(), d_v.as_ptr(), d_out.as_mut_ptr(),
            nq as i32, q_len as i32, kv_len as i32, hd as i32,
        )
    };
    assert_eq!(rc, 0, "onednn_batched rc={rc}");
    gpu.sync();

    // ---- Download, transpose [nq, q_len, hd] -> [q_len, nq, hd] ----
    let mut out_batched = vec![0.0f32; nq * q_len * hd];
    d_out.copy_to_host(&mut out_batched).unwrap();

    let mut result = vec![0.0f32; q_len * nq * hd];
    for qh in 0..nq {
        for qi in 0..q_len {
            for d in 0..hd {
                let src = qh * q_len * hd + qi * hd + d;
                let dst = qi * nq * hd + qh * hd + d;
                result[dst] = out_batched[src];
            }
        }
    }
    result
}

/// Check if this combo's scores tensor fits in GPU memory.
fn ref_fits(q_len: usize, kv_len: usize) -> bool {
    let scores_bytes = N_Q_HEADS * q_len * kv_len * 4; // f32
    scores_bytes <= MAX_SCORES_BYTES
}

/// Print combo info before computing.
fn print_combo(label: &str, q_len: usize, kv_len: usize) {
    let scores_mb = (N_Q_HEADS * q_len * kv_len * 4) as f64 / (1024.0 * 1024.0);
    println!("\n--- {label}: q_len={q_len} kv_len={kv_len} (scores={scores_mb:.0} MB) ---");
}

// ---------------------------------------------------------------------------
// Test the DPAS kernels for one case against the GPU reference
// ---------------------------------------------------------------------------

fn test_dpas_entry(
    gpu: &GpuDevice,
    case: &RefCase,
    data: &RefData,
    ref_out: &[f32],
) {
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let q_len = case.q_len;
    let kv_len = case.kv_len;
    let q_start_pos_val = kv_len - q_len;
    let per_q = q_len * N_Q_HEADS * HEAD_DIM;
    let per_kv = kv_len * N_KV_HEADS * HEAD_DIM;

    // Entry 1: f32 I/O
    {
        let k_f32: Vec<f32> = data.k_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
        let v_f32: Vec<f32> = data.v_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
        let d_q = gpu.alloc::<f32>(per_q).unwrap();
        let d_k = gpu.alloc::<f32>(per_kv).unwrap();
        let d_v = gpu.alloc::<f32>(per_kv).unwrap();
        let d_dst = gpu.alloc::<f32>(per_q).unwrap();
        d_q.copy_from_host(&data.q_f32).unwrap();
        d_k.copy_from_host(&k_f32).unwrap();
        d_v.copy_from_host(&v_f32).unwrap();
        let rc = unsafe {
            attention::laiath_gqa_attention_prefill_dpas(
                d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_dst.as_mut_ptr(),
                q_len as i32, kv_len as i32,
                N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                scale, q_start_pos_val as i32,
            )
        };
        gpu.sync();
        assert_eq!(rc, 0, "dpas_f32 rc={rc} ({})", case.label);
        let mut result = vec![0.0f32; per_q];
        d_dst.copy_to_host(&mut result).unwrap();
        compare(&format!("dpas_f32/{}", case.label), &result, ref_out, COSSIM_GATE_DPAS);
    }

    // Entry 2: bf16 paged (scrambled block_table)
    {
        let (k_pool, bt) = make_scrambled_pool(&data.k_bf16, kv_len, PAGE_SIZE);
        let (v_pool, _) = make_scrambled_pool(&data.v_bf16, kv_len, PAGE_SIZE);
        let d_q = gpu.alloc::<f32>(per_q).unwrap();
        let d_dst = gpu.alloc::<f32>(per_q).unwrap();
        let d_kp = gpu.alloc::<u16>(k_pool.len()).unwrap();
        let d_vp = gpu.alloc::<u16>(v_pool.len()).unwrap();
        let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
        d_q.copy_from_host(&data.q_f32).unwrap();
        d_kp.copy_from_host(&k_pool).unwrap();
        d_vp.copy_from_host(&v_pool).unwrap();
        d_bt.copy_from_host(&bt).unwrap();
        let rc = unsafe {
            attention::laiath_gqa_attention_prefill_dpas_bf16_paged(
                d_q.as_ptr(), d_dst.as_mut_ptr(),
                q_len as i32, kv_len as i32,
                N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                scale, q_start_pos_val as i32,
                d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
                PAGE_SIZE as i32, 0,
            )
        };
        gpu.sync();
        assert_eq!(rc, 0, "dpas_bf16_paged rc={rc} ({})", case.label);
        let mut result = vec![0.0f32; per_q];
        d_dst.copy_to_host(&mut result).unwrap();
        compare(&format!("dpas_bf16_paged/{}", case.label), &result, ref_out, COSSIM_GATE_DPAS);
    }
}

// ---------------------------------------------------------------------------
// Test: DPAS kernels against GPU reference
// ---------------------------------------------------------------------------

#[test]
fn dpas_prefill_vs_gpu_ref() {
    let gpu = GpuDevice::init().expect("GPU init");
    for case in REF_CASES {
        if !ref_fits(case.q_len, case.kv_len) {
            println!("\n--- SKIP {}: scores too large for GPU memory ---", case.label);
            continue;
        }
        print_combo(case.label, case.q_len, case.kv_len);
        let data = gen_fixture(case.q_len, case.kv_len);
        let ref_out = gpu_sdp_reference(&gpu, &data, case.q_len, case.kv_len);
        test_dpas_entry(&gpu, case, &data, &ref_out);
    }
}

// ---------------------------------------------------------------------------
// HD128 rows (MiniCPM5: 32 q heads, 2 kv heads) for the paged DPAS prefill kernel
// used by chunks 2+ of prefill_from_pos (WP-PF3).
// ---------------------------------------------------------------------------

#[allow(dead_code)]
mod hd128 {
    use super::*;

    include!("fixtures/prefill_dpas_hd128_fixture.rs");

    /// (label, q_len, kv_len); q_start_pos = kv_len - q_len.
    const ROWS: &[(&str, usize, usize)] = &[
        ("fresh_512", 512, 512),
        ("cont_2048_8k", 2048, 8192),
        ("cont_unaligned", 1511, 7655),
        ("cont_64_1050", 64, 1050),
        // Review additions (kernel-design-impl, hd128 node-2 integration):
        ("cont_1_1050", 1, 1050),       // single query row, 15 idle lanes of the WG
        ("cont_170_4266", 170, 4266),   // last partial chunk, unaligned seq_k
        ("fresh_100", 100, 100),        // q_start_pos 0, seq_q == seq_k, unaligned
        ("cont_16_64", 16, 64),         // exactly one KV page
    ];

    /// bf16 quiet-NaN bit pattern used to poison every pool element the kernel must not use.
    const BF16_NAN: u16 = 0x7FC0;
    /// Unused pool pages appended after the live ones (also NaN-poisoned).
    const EXTRA_PAGES: usize = 3;

    const GATE_GLOBAL: f64 = 0.9999;
    const GATE_ROW: f64 = 0.999;

    struct Data {
        q_f32: Vec<f32>,
        k_bf16: Vec<u16>,
        v_bf16: Vec<u16>,
    }

    fn gen_data(q_len: usize, kv_len: usize) -> Data {
        let nq = q_len * N_Q_HEADS * HEAD_DIM;
        let nkv = kv_len * N_KV_HEADS * HEAD_DIM;
        let mut rng = Lcg(FIXTURE_SEED);
        let q_f32: Vec<f32> = (0..nq).map(|_| rng.next_f32_normal()).collect();
        let k_bf16: Vec<u16> = (0..nkv).map(|_| f32_to_bf16_rne(rng.next_f32_normal())).collect();
        let v_bf16: Vec<u16> = (0..nkv).map(|_| f32_to_bf16_rne(rng.next_f32_uniform())).collect();
        Data { q_f32, k_bf16, v_bf16 }
    }

    fn scrambled_pool(kv_bf16: &[u16], kv_len: usize) -> (Vec<u16>, Vec<i32>) {
        let per_row = N_KV_HEADS * HEAD_DIM;
        let n_blocks = kv_len.div_ceil(PAGE_SIZE);
        // Pool = live pages + EXTRA_PAGES unused pages, all NaN before the live rows are copied in,
        // so the tail rows of the last live page and every unused page hold NaN.
        let mut pool = vec![BF16_NAN; (n_blocks + EXTRA_PAGES) * PAGE_SIZE * per_row];
        // Scramble over the whole pool so live pages land between unused (NaN) pages.
        let mut bt = scramble_block_table(n_blocks + EXTRA_PAGES, 0xC0FFEE_B16_u64);
        bt.truncate(n_blocks);
        let per_page = PAGE_SIZE * per_row;
        for lp in 0..n_blocks {
            let src = lp * per_page;
            let dst = bt[lp] as usize * per_page;
            let n = std::cmp::min(per_page, kv_len * per_row - src);
            pool[dst..dst + n].copy_from_slice(&kv_bf16[src..src + n]);
        }
        (pool, bt)
    }

    /// GPU reference (onednn QK^T + ESIMD causal softmax + onednn attn*V), [q_len, nq*hd] f32.
    fn reference(gpu: &GpuDevice, d: &Data, q_len: usize, kv_len: usize) -> Vec<f32> {
        let (nq, nkv, hd) = (N_Q_HEADS, N_KV_HEADS, HEAD_DIM);
        let gqa = nq / nkv;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut qb = vec![0u16; nq * q_len * hd];
        for qh in 0..nq {
            for qi in 0..q_len {
                for x in 0..hd {
                    qb[qh * q_len * hd + qi * hd + x] =
                        f32_to_bf16_rne(d.q_f32[qi * nq * hd + qh * hd + x]);
                }
            }
        }
        let rep = |src: &[u16]| -> Vec<u16> {
            let mut b = vec![0u16; nq * kv_len * hd];
            for qh in 0..nq {
                let kvh = qh / gqa;
                for ki in 0..kv_len {
                    let s = ki * nkv * hd + kvh * hd;
                    let t = qh * kv_len * hd + ki * hd;
                    b[t..t + hd].copy_from_slice(&src[s..s + hd]);
                }
            }
            b
        };
        let (kr, vr) = (rep(&d.k_bf16), rep(&d.v_bf16));
        let d_q = gpu.alloc::<u16>(qb.len()).unwrap();
        let d_k = gpu.alloc::<u16>(kr.len()).unwrap();
        let d_v = gpu.alloc::<u16>(vr.len()).unwrap();
        let d_scores = gpu.alloc::<f32>(nq * q_len * kv_len).unwrap();
        let d_attn = gpu.alloc::<u16>(nq * q_len * kv_len).unwrap();
        let d_out = gpu.alloc::<f32>(nq * q_len * hd).unwrap();
        d_q.copy_from_host(&qb).unwrap();
        d_k.copy_from_host(&kr).unwrap();
        d_v.copy_from_host(&vr).unwrap();
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched_bt(
                d_q.as_ptr(), d_k.as_ptr(), d_scores.as_mut_ptr(),
                nq as i32, q_len as i32, hd as i32, kv_len as i32,
            )
        };
        assert_eq!(rc, 0, "onednn_batched_bt rc={rc}");
        let rc = unsafe {
            attention::laiath_esimd_ref_causal_softmax(
                d_scores.as_mut_ptr(), d_attn.as_mut_ptr(),
                q_len as i32, nq as i32, kv_len as i32,
                scale, (kv_len - q_len) as i32,
            )
        };
        assert_eq!(rc, 0, "ref_causal_softmax rc={rc}");
        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched(
                d_attn.as_ptr(), d_v.as_ptr(), d_out.as_mut_ptr(),
                nq as i32, q_len as i32, kv_len as i32, hd as i32,
            )
        };
        assert_eq!(rc, 0, "onednn_batched rc={rc}");
        gpu.sync();
        let mut ob = vec![0.0f32; nq * q_len * hd];
        d_out.copy_to_host(&mut ob).unwrap();
        let mut res = vec![0.0f32; q_len * nq * hd];
        for qh in 0..nq {
            for qi in 0..q_len {
                let s = qh * q_len * hd + qi * hd;
                let t = qi * nq * hd + qh * hd;
                res[t..t + hd].copy_from_slice(&ob[s..s + hd]);
            }
        }
        res
    }

    /// Run the paged DPAS prefill kernel with the given q_start_pos.
    fn run_kernel(gpu: &GpuDevice, d: &Data, q_len: usize, kv_len: usize, qsp: usize) -> Vec<f32> {
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let per_q = q_len * N_Q_HEADS * HEAD_DIM;
        let (kp, bt) = scrambled_pool(&d.k_bf16, kv_len);
        let (vp, _) = scrambled_pool(&d.v_bf16, kv_len);
        let d_q = gpu.alloc::<f32>(per_q).unwrap();
        let d_dst = gpu.alloc::<f32>(per_q).unwrap();
        let d_kp = gpu.alloc::<u16>(kp.len()).unwrap();
        let d_vp = gpu.alloc::<u16>(vp.len()).unwrap();
        let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
        d_q.copy_from_host(&d.q_f32).unwrap();
        d_kp.copy_from_host(&kp).unwrap();
        d_vp.copy_from_host(&vp).unwrap();
        d_bt.copy_from_host(&bt).unwrap();
        let launch = |direct: bool| -> i32 {
            unsafe {
                if direct {
                    attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128(
                        d_q.as_ptr(), d_dst.as_mut_ptr(),
                        q_len as i32, kv_len as i32,
                        N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                        scale, qsp as i32,
                        d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
                        PAGE_SIZE as i32, 0,
                    )
                } else {
                    attention::laiath_gqa_attention_prefill_dpas_bf16_paged(
                        d_q.as_ptr(), d_dst.as_mut_ptr(),
                        q_len as i32, kv_len as i32,
                        N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                        scale, qsp as i32,
                        d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
                        PAGE_SIZE as i32, 0,
                    )
                }
            }
        };
        // Dispatching wrapper (the engine's entry point).
        let t0 = std::time::Instant::now();
        let rc = launch(false);
        gpu.sync();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(rc, 0, "hd128 dpas_bf16_paged rc={rc}");
        let mut out = vec![0.0f32; per_q];
        d_dst.copy_to_host(&mut out).unwrap();
        // Direct hd128 entry: a bit-identical result proves the wrapper reached the new kernel.
        let rc = launch(true);
        gpu.sync();
        assert_eq!(rc, 0, "hd128 direct entry rc={rc}");
        let mut direct = vec![0.0f32; per_q];
        d_dst.copy_to_host(&mut direct).unwrap();
        let ndiff = out.iter().zip(direct.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!("  entry: wrapper vs direct hd128 differing={ndiff} (0 => wrapper hit _hd128); wrapper call {ms:.3} ms (incl. first-launch)");
        assert_eq!(ndiff, 0, "wrapper output differs from direct hd128 entry: wrapper did not route to the hd128 kernel");
        out
    }

    /// Min cosine over every (token, q-head) row of HEAD_DIM values; returns (min, row index).
    fn row_min_cos(a: &[f32], b: &[f32]) -> (f64, usize) {
        let mut worst = (f64::INFINITY, 0usize);
        for (i, (ra, rb)) in a.chunks(HEAD_DIM).zip(b.chunks(HEAD_DIM)).enumerate() {
            let c = cossim(ra, rb);
            if c < worst.0 {
                worst = (c, i);
            }
        }
        worst
    }

    #[test]
    fn hd128_paged_vs_gpu_ref() {
        let gpu = GpuDevice::init().expect("GPU init");
        for &(label, q_len, kv_len) in ROWS {
            println!("\n--- hd128 {label}: q_len={q_len} kv_len={kv_len} ---");
            let d = gen_data(q_len, kv_len);
            let ref_out = reference(&gpu, &d, q_len, kv_len);
            let qsp = kv_len - q_len;
            let out = run_kernel(&gpu, &d, q_len, kv_len, qsp);
            let n_bad = out.iter().filter(|x| !x.is_finite()).count();
            let g = cossim(&out, &ref_out);
            let (rmin, ridx) = row_min_cos(&out, &ref_out);
            println!(
                "  hd128/{label}: global_cos={g:.6} row_min_cos={rmin:.6} worst_row=(token {}, qhead {}) nan/inf={n_bad}",
                ridx / N_Q_HEADS, ridx % N_Q_HEADS
            );
            assert_eq!(n_bad, 0, "hd128/{label}: NaN/Inf in output");
            assert!(g >= GATE_GLOBAL, "hd128/{label}: global cos {g:.6} < {GATE_GLOBAL}");
            assert!(rmin >= GATE_ROW, "hd128/{label}: row min cos {rmin:.6} < {GATE_ROW}");

            // Negative control (RT-22, RT-28): shifted q_start_pos must FAIL the per-row gate.
            if label == "fresh_512" {
                let shifted = run_kernel(&gpu, &d, q_len, kv_len, qsp + 1);
                let (smin, sidx) = row_min_cos(&shifted, &ref_out);
                println!("  hd128/{label} NEG-CONTROL q_start_pos+1: row_min_cos={smin:.6} worst_row_idx={sidx}");
                assert!(
                    smin < GATE_ROW,
                    "negative control not detected: per-row min cos {smin:.6} >= {GATE_ROW} with q_start_pos+1"
                );
            }
        }
    }

    /// WP-PF4A U2: chunk 0 (q_start_pos 0, seq_q == seq_k) through the paged hd128 kernel vs the
    /// non-paged `laiath_gqa_attention_prefill_dpas` fed identical (bf16-valued) K/V.
    #[test]
    fn paged_prefill_start0_vs_nonpaged() {
        let gpu = GpuDevice::init().expect("GPU init");
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        for &seq in &[100usize, 4095, 8192] {
            println!("\n--- pf4a start0 seq={seq} ---");
            let d = gen_data(seq, seq);
            let per_q = seq * N_Q_HEADS * HEAD_DIM;
            let kf: Vec<f32> = d.k_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
            let vf: Vec<f32> = d.v_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
            let d_q = gpu.alloc::<f32>(per_q).unwrap();
            let d_kf = gpu.alloc::<f32>(kf.len()).unwrap();
            let d_vf = gpu.alloc::<f32>(vf.len()).unwrap();
            let d_ref = gpu.alloc::<f32>(per_q).unwrap();
            d_q.copy_from_host(&d.q_f32).unwrap();
            d_kf.copy_from_host(&kf).unwrap();
            d_vf.copy_from_host(&vf).unwrap();
            let rc = unsafe {
                attention::laiath_gqa_attention_prefill_dpas(
                    d_q.as_ptr(), d_kf.as_ptr(), d_vf.as_ptr(), d_ref.as_mut_ptr(),
                    seq as i32, seq as i32, N_Q_HEADS as i32, N_KV_HEADS as i32,
                    HEAD_DIM as i32, scale, 0,
                )
            };
            gpu.sync();
            assert_eq!(rc, 0, "non-paged hd128 dpas rc={rc} seq={seq}");
            let mut ref_out = vec![0.0f32; per_q];
            d_ref.copy_to_host(&mut ref_out).unwrap();

            // Pool with a non-contiguous table (NaN-poisoned unused rows/pages).
            let (kp, bt) = scrambled_pool(&d.k_bf16, seq);
            let (vp, _) = scrambled_pool(&d.v_bf16, seq);
            let d_kp = gpu.alloc::<u16>(kp.len()).unwrap();
            let d_vp = gpu.alloc::<u16>(vp.len()).unwrap();
            d_kp.copy_from_host(&kp).unwrap();
            d_vp.copy_from_host(&vp).unwrap();
            let d_dst = gpu.alloc::<f32>(per_q).unwrap();
            let launch = |table: &[i32]| -> Vec<f32> {
                let d_bt = gpu.alloc::<i32>(table.len()).unwrap();
                d_bt.copy_from_host(table).unwrap();
                let rc = unsafe {
                    attention::laiath_gqa_attention_prefill_dpas_bf16_paged(
                        d_q.as_ptr(), d_dst.as_mut_ptr(),
                        seq as i32, seq as i32,
                        N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                        scale, 0,
                        d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
                        PAGE_SIZE as i32, 0,
                    )
                };
                gpu.sync();
                assert_eq!(rc, 0, "paged hd128 rc={rc} seq={seq}");
                let mut o = vec![0.0f32; per_q];
                d_dst.copy_to_host(&mut o).unwrap();
                o
            };
            let out = launch(&bt);
            let n_bad = out.iter().filter(|x| !x.is_finite()).count();
            let g = cossim(&out, &ref_out);
            let (rmin, ridx) = row_min_cos(&out, &ref_out);
            println!(
                "  pf4a/seq{seq}: global_cos={g:.6} row_min_cos={rmin:.6} worst_row=(token {}, qhead {}) nan/inf={n_bad}",
                ridx / N_Q_HEADS, ridx % N_Q_HEADS
            );
            assert_eq!(n_bad, 0, "pf4a/seq{seq}: NaN/Inf in paged output");
            assert!(g >= GATE_GLOBAL, "pf4a/seq{seq}: global cos {g:.6} < {GATE_GLOBAL}");
            assert!(rmin >= GATE_ROW, "pf4a/seq{seq}: row min cos {rmin:.6} < {GATE_ROW}");

            // R2R: a second paged launch is bit-identical.
            let out2 = launch(&bt);
            let ndiff = out.iter().zip(out2.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(ndiff, 0, "pf4a/seq{seq}: paged r2r differs in {ndiff} elements");

            // Negative control: same pool, rotated table (every logical page reads another
            // live page; seq >= 100 gives >= 2 pages so the table really differs) must fail.
            let n = bt.len();
            assert!(n >= 2);
            let bt2: Vec<i32> = (0..n).map(|i| bt[(i + 1) % n]).collect();
            assert_ne!(bt, bt2);
            let shuf = launch(&bt2);
            let s_bad = shuf.iter().filter(|x| !x.is_finite()).count();
            let sg = cossim(&shuf, &ref_out);
            let (smin, _) = row_min_cos(&shuf, &ref_out);
            println!("  pf4a/seq{seq} NEG-CONTROL shuffled table: global_cos={sg:.6} row_min_cos={smin:.6} nan/inf={s_bad}");
            assert!(
                s_bad > 0 || sg < GATE_GLOBAL || smin < GATE_ROW,
                "pf4a/seq{seq}: negative control (shuffled table) not detected by the bound"
            );
        }
    }

    /// f64 causal attention on the exact inputs the paged kernels see (f32 Q, bf16 K/V), start 0,
    /// for the query rows `rows`; returns [rows.len(), nq*hd].
    fn cpu_ref_start0(d: &Data, seq: usize, rows: &[usize]) -> Vec<f64> {
        let (nq, nkv, hd) = (N_Q_HEADS, N_KV_HEADS, HEAD_DIM);
        let gqa = nq / nkv;
        let scale = 1.0f64 / (hd as f64).sqrt();
        let kf: Vec<f64> = d.k_bf16.iter().map(|&b| bf16_to_f32(b) as f64).collect();
        let vf: Vec<f64> = d.v_bf16.iter().map(|&b| bf16_to_f32(b) as f64).collect();
        let mut res = vec![0.0f64; rows.len() * nq * hd];
        par_rows(&mut res, nq * hd, |ri, row| {
            let qi = rows[ri];
            let mut s = vec![0.0f64; seq];
            for qh in 0..nq {
                let kvh = qh / gqa;
                let q = &d.q_f32[qi * nq * hd + qh * hd..][..hd];
                let mut m = f64::NEG_INFINITY;
                for (ki, sv) in s.iter_mut().enumerate().take(qi + 1) {
                    let k = &kf[ki * nkv * hd + kvh * hd..][..hd];
                    let dot: f64 = q.iter().zip(k).map(|(a, b)| *a as f64 * b).sum();
                    *sv = dot * scale;
                    m = m.max(*sv);
                }
                let mut l = 0.0f64;
                let o = &mut row[qh * hd..][..hd];
                for ki in 0..=qi {
                    let p = (s[ki] - m).exp();
                    l += p;
                    let v = &vf[ki * nkv * hd + kvh * hd..][..hd];
                    for x in 0..hd {
                        o[x] += p * v[x];
                    }
                }
                for x in o.iter_mut() {
                    *x /= l;
                }
            }
        });
        res
    }

    /// Max |a - ref| over the given rows of a [seq, nq*hd] output.
    fn max_abs_err_rows(out: &[f32], rows: &[usize], r: &[f64]) -> f64 {
        let w = N_Q_HEADS * HEAD_DIM;
        let mut e = 0.0f64;
        for (ri, &qi) in rows.iter().enumerate() {
            for x in 0..w {
                e = e.max((out[qi * w + x] as f64 - r[ri * w + x]).abs());
            }
        }
        e
    }

    /// WP-PF4A HP variant (V04 fix): chunk 0 through `_hd128_hp` (f32 P*V accumulator, bf16 hi+lo Q)
    /// vs the non-paged f32 `laiath_gqa_attention_prefill_dpas` at a tight bound, vs an f64 CPU
    /// reference on sampled rows (HP error must be below the fp16-accumulator kernel's), r2r
    /// bit-identity, and two negative controls (shuffled table must fail; q == dst must return -1).
    #[test]
    fn paged_prefill_start0_hp_vs_nonpaged() {
        const HP_GATE_GLOBAL: f64 = 0.999_999;
        const HP_GATE_ROW: f64 = 0.999_99;
        let gpu = GpuDevice::init().expect("GPU init");
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        for &seq in &[100usize, 4095, 8192] {
            println!("\n--- pf4a-hp start0 seq={seq} ---");
            let d = gen_data(seq, seq);
            let per_q = seq * N_Q_HEADS * HEAD_DIM;
            let kf: Vec<f32> = d.k_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
            let vf: Vec<f32> = d.v_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
            let d_q = gpu.alloc::<f32>(per_q).unwrap();
            let d_kf = gpu.alloc::<f32>(kf.len()).unwrap();
            let d_vf = gpu.alloc::<f32>(vf.len()).unwrap();
            let d_ref = gpu.alloc::<f32>(per_q).unwrap();
            d_q.copy_from_host(&d.q_f32).unwrap();
            d_kf.copy_from_host(&kf).unwrap();
            d_vf.copy_from_host(&vf).unwrap();
            let rc = unsafe {
                attention::laiath_gqa_attention_prefill_dpas(
                    d_q.as_ptr(), d_kf.as_ptr(), d_vf.as_ptr(), d_ref.as_mut_ptr(),
                    seq as i32, seq as i32, N_Q_HEADS as i32, N_KV_HEADS as i32,
                    HEAD_DIM as i32, scale, 0,
                )
            };
            gpu.sync();
            assert_eq!(rc, 0, "non-paged hd128 dpas rc={rc} seq={seq}");
            let mut ref_out = vec![0.0f32; per_q];
            d_ref.copy_to_host(&mut ref_out).unwrap();

            let (kp, bt) = scrambled_pool(&d.k_bf16, seq);
            let (vp, _) = scrambled_pool(&d.v_bf16, seq);
            let d_kp = gpu.alloc::<u16>(kp.len()).unwrap();
            let d_vp = gpu.alloc::<u16>(vp.len()).unwrap();
            d_kp.copy_from_host(&kp).unwrap();
            d_vp.copy_from_host(&vp).unwrap();
            let d_dst = gpu.alloc::<f32>(per_q).unwrap();
            let launch = |table: &[i32], hp: bool| -> Vec<f32> {
                let d_bt = gpu.alloc::<i32>(table.len()).unwrap();
                d_bt.copy_from_host(table).unwrap();
                // NaN-poison dst first: the HP kernel uses dst rows as its Q image scratch.
                d_dst.copy_from_host(&vec![f32::NAN; per_q]).unwrap();
                let rc = unsafe {
                    if hp {
                        attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(
                            d_q.as_ptr(), d_dst.as_mut_ptr(),
                            seq as i32, seq as i32,
                            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                            scale, 0,
                            d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
                            PAGE_SIZE as i32, 0,
                        )
                    } else {
                        attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128(
                            d_q.as_ptr(), d_dst.as_mut_ptr(),
                            seq as i32, seq as i32,
                            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                            scale, 0,
                            d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
                            PAGE_SIZE as i32, 0,
                        )
                    }
                };
                gpu.sync();
                assert_eq!(rc, 0, "paged hd128 (hp={hp}) rc={rc} seq={seq}");
                let mut o = vec![0.0f32; per_q];
                d_dst.copy_to_host(&mut o).unwrap();
                o
            };
            let hp = launch(&bt, true);
            let lp = launch(&bt, false);
            let n_bad = hp.iter().filter(|x| !x.is_finite()).count();
            let g = cossim(&hp, &ref_out);
            let (rmin, ridx) = row_min_cos(&hp, &ref_out);
            let gl = cossim(&lp, &ref_out);
            let (lmin, _) = row_min_cos(&lp, &ref_out);
            println!(
                "  hp/seq{seq}: vs nonpaged global_cos={g:.8} row_min_cos={rmin:.8} worst_row=(token {}, qhead {}) nan/inf={n_bad} | fp16-acc: global_cos={gl:.8} row_min_cos={lmin:.8}",
                ridx / N_Q_HEADS, ridx % N_Q_HEADS
            );
            assert_eq!(n_bad, 0, "hp/seq{seq}: NaN/Inf in output");
            assert!(g >= HP_GATE_GLOBAL, "hp/seq{seq}: global cos {g:.8} < {HP_GATE_GLOBAL}");
            assert!(rmin >= HP_GATE_ROW, "hp/seq{seq}: row min cos {rmin:.8} < {HP_GATE_ROW}");

            // f64 CPU reference on sampled rows (first, page boundaries, last).
            let mut rows: Vec<usize> = vec![0, 1, 15, 16, 63, 64, seq / 2, seq - 2, seq - 1];
            rows.retain(|&r| r < seq);
            rows.sort_unstable();
            rows.dedup();
            let cref = cpu_ref_start0(&d, seq, &rows);
            let e_hp = max_abs_err_rows(&hp, &rows, &cref);
            let e_lp = max_abs_err_rows(&lp, &rows, &cref);
            let e_np = max_abs_err_rows(&ref_out, &rows, &cref);
            println!("  hp/seq{seq}: max_abs_err vs f64 (rows {rows:?}): hp={e_hp:.3e} fp16-acc={e_lp:.3e} nonpaged={e_np:.3e}");
            assert!(e_hp < e_lp, "hp/seq{seq}: HP error {e_hp:.3e} not below fp16-acc error {e_lp:.3e}");
            assert!(e_hp <= 2.0e-3, "hp/seq{seq}: HP error {e_hp:.3e} > 2e-3");

            // R2R bit identity.
            let hp2 = launch(&bt, true);
            let ndiff = hp.iter().zip(hp2.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(ndiff, 0, "hp/seq{seq}: r2r differs in {ndiff} elements");

            // Negative control 1: rotated table must fail the bound.
            let n = bt.len();
            let bt2: Vec<i32> = (0..n).map(|i| bt[(i + 1) % n]).collect();
            assert_ne!(bt, bt2);
            let shuf = launch(&bt2, true);
            let s_bad = shuf.iter().filter(|x| !x.is_finite()).count();
            let sg = cossim(&shuf, &ref_out);
            let (smin, _) = row_min_cos(&shuf, &ref_out);
            println!("  hp/seq{seq} NEG-CONTROL shuffled table: global_cos={sg:.6} row_min_cos={smin:.6} nan/inf={s_bad}");
            assert!(
                s_bad > 0 || sg < HP_GATE_GLOBAL || smin < HP_GATE_ROW,
                "hp/seq{seq}: negative control (shuffled table) not detected by the bound"
            );
        }
        // Negative control 2: dst aliasing q is refused with -1 (engine falls back to the fp16-acc entry).
        let d = gen_data(16, 64);
        let d_q = gpu.alloc::<f32>(d.q_f32.len()).unwrap();
        d_q.copy_from_host(&d.q_f32).unwrap();
        let (kp, bt) = scrambled_pool(&d.k_bf16, 64);
        let d_kp = gpu.alloc::<u16>(kp.len()).unwrap();
        let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
        d_kp.copy_from_host(&kp).unwrap();
        d_bt.copy_from_host(&bt).unwrap();
        let rc = unsafe {
            attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(
                d_q.as_ptr(), d_q.as_mut_ptr(), 16, 64,
                N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                scale, 48, d_kp.as_ptr(), d_kp.as_ptr(), d_bt.as_ptr(), PAGE_SIZE as i32, 0,
            )
        };
        println!("  hp NEG-CONTROL q==dst rc={rc}");
        assert_eq!(rc, -1, "hp entry accepted dst aliasing q");
    }

    #[test]
    fn hd128_r2r_bit_identical() {
        let gpu = GpuDevice::init().expect("GPU init");
        let (q_len, kv_len) = (2048usize, 8192usize);
        let d = gen_data(q_len, kv_len);
        let a = run_kernel(&gpu, &d, q_len, kv_len, kv_len - q_len);
        let b = run_kernel(&gpu, &d, q_len, kv_len, kv_len - q_len);
        let diff = a.iter().zip(b.iter()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        println!("  hd128/cont_2048_8k r2r: differing elements = {diff} of {}", a.len());
        assert_eq!(diff, 0, "hd128 cont_2048_8k run-to-run outputs differ");
    }

    // ---- WP-PF3D: default-on route guards ------------------------------------------

    /// Numerics at the engine's seq_k cap (32768): the fp16 P*V accumulator must still match
    /// the GPU reference for random data.
    #[test]
    fn hd128_long_seqk_vs_gpu_ref() {
        let gpu = GpuDevice::init().expect("GPU init");
        let (q_len, kv_len) = (64usize, 32768usize);
        let d = gen_data(q_len, kv_len);
        let ref_out = reference(&gpu, &d, q_len, kv_len);
        let out = run_kernel(&gpu, &d, q_len, kv_len, kv_len - q_len);
        let n_bad = out.iter().filter(|x| !x.is_finite()).count();
        let g = cossim(&out, &ref_out);
        let (rmin, ridx) = row_min_cos(&out, &ref_out);
        println!(
            "  hd128/long_seqk: global_cos={g:.6} row_min_cos={rmin:.6} worst_row=(token {}, qhead {}) nan/inf={n_bad}",
            ridx / N_Q_HEADS, ridx % N_Q_HEADS
        );
        assert_eq!(n_bad, 0, "NaN/Inf in output at seq_k {kv_len}");
        assert!(g >= GATE_GLOBAL, "global cos {g:.6} < {GATE_GLOBAL}");
        assert!(rmin >= GATE_ROW, "row min cos {rmin:.6} < {GATE_ROW}");
    }

    /// Uniform attention (Q = 0): the P*V accumulator grows about seq_k x |v| before the final
    /// normalisation, the worst case for the fp16 accumulator.
    #[test]
    fn hd128_uniform_attention() {
        let gpu = GpuDevice::init().expect("GPU init");
        let q_len = 64usize;
        let per_row = N_KV_HEADS * HEAD_DIM;
        // (a) V = 1.0 constant: every output must be 1.0.
        for &kv_len in &[16384usize, 32768] {
            let nq = q_len * N_Q_HEADS * HEAD_DIM;
            let base = gen_data(q_len, kv_len);
            let d = Data {
                q_f32: vec![0.0f32; nq],
                k_bf16: base.k_bf16,
                v_bf16: vec![f32_to_bf16_rne(1.0); kv_len * per_row],
            };
            let out = run_kernel(&gpu, &d, q_len, kv_len, kv_len - q_len);
            let n_bad = out.iter().filter(|x| !x.is_finite()).count();
            let max_dev = out.iter().map(|x| (x - 1.0).abs()).fold(0.0f32, f32::max);
            println!("  hd128/uniform V=1 seq_k={kv_len}: nan/inf={n_bad} max|out-1|={max_dev:.6}");
            assert_eq!(n_bad, 0, "NaN/Inf with V=1 at seq_k {kv_len}");
            assert!(max_dev <= 1e-3, "V=1 seq_k {kv_len}: max |out-1| {max_dev} > 1e-3");
        }
        // (b) V random [0,1): expected = causal mean of V per row (CPU f64).
        let kv_len = 32768usize;
        let qsp = kv_len - q_len;
        let mut rng = Lcg(FIXTURE_SEED ^ 0x5151);
        let v_bf16: Vec<u16> = (0..kv_len * per_row)
            .map(|_| f32_to_bf16_rne(rng.next_f32_uniform() + 0.5))
            .collect();
        let base = gen_data(q_len, kv_len);
        let d = Data {
            q_f32: vec![0.0f32; q_len * N_Q_HEADS * HEAD_DIM],
            k_bf16: base.k_bf16,
            v_bf16,
        };
        let out = run_kernel(&gpu, &d, q_len, kv_len, qsp);
        let mut expected = vec![0.0f32; q_len * N_Q_HEADS * HEAD_DIM];
        let mut acc = vec![0.0f64; per_row];
        for k in 0..kv_len {
            for j in 0..per_row {
                acc[j] += bf16_to_f32(d.v_bf16[k * per_row + j]) as f64;
            }
            if k >= qsp {
                let i = k - qsp;
                let n = (k + 1) as f64;
                for qh in 0..N_Q_HEADS {
                    let kvh = qh / (N_Q_HEADS / N_KV_HEADS);
                    for x in 0..HEAD_DIM {
                        expected[(i * N_Q_HEADS + qh) * HEAD_DIM + x] =
                            (acc[kvh * HEAD_DIM + x] / n) as f32;
                    }
                }
            }
        }
        let n_bad = out.iter().filter(|x| !x.is_finite()).count();
        let max_abs = out.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("  hd128/uniform V~U[0,1) seq_k={kv_len}: nan/inf={n_bad} max_abs_vs_mean={max_abs:.6}");
        assert_eq!(n_bad, 0, "NaN/Inf with random V at seq_k {kv_len}");
        assert!(max_abs <= 2e-2, "random V seq_k {kv_len}: max-abs {max_abs} > 2e-2");
    }

    /// Chunking invariance: 4 chunks of 512 (each with its own seq_k) vs one call of 2048.
    #[test]
    fn hd128_chunk_invariance() {
        let gpu = GpuDevice::init().expect("GPU init");
        let (q_total, kv_total, chunk) = (2048usize, 4096usize, 512usize);
        let d = gen_data(q_total, kv_total);
        let qsp0 = kv_total - q_total;
        let whole = run_kernel(&gpu, &d, q_total, kv_total, qsp0);
        let row = N_Q_HEADS * HEAD_DIM;
        let mut chunked: Vec<f32> = Vec::with_capacity(q_total * row);
        for c in 0..(q_total / chunk) {
            let qsp = qsp0 + c * chunk;
            let kv_len = qsp + chunk;
            let dc = Data {
                q_f32: d.q_f32[c * chunk * row..(c + 1) * chunk * row].to_vec(),
                k_bf16: d.k_bf16.clone(),
                v_bf16: d.v_bf16.clone(),
            };
            chunked.extend(run_kernel(&gpu, &dc, chunk, kv_len, qsp));
        }
        let g = cossim(&chunked, &whole);
        let (rmin, ridx) = row_min_cos(&chunked, &whole);
        let bitdiff = chunked.iter().zip(&whole).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!("  hd128/chunk_invariance: global_cos={g:.7} row_min_cos={rmin:.7} (row {ridx}) bit-diff={bitdiff} of {}", whole.len());
        assert!(g >= 0.99999, "global cos {g:.7} < 0.99999");
        assert!(rmin >= 0.9999, "row min cos {rmin:.7} < 0.9999");
    }

    /// The route this WP replaces (attention_qwen.rs Tier-2 micro-batch loop): groups of 4
    /// queries through `..._multiq_v2_lgrf_paged` with the engine's qhpt / cs ladder.
    fn run_multiq_route(gpu: &GpuDevice, d: &Data, q_len: usize, kv_len: usize, qsp: usize) -> Vec<f32> {
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let stride = N_Q_HEADS * HEAD_DIM;
        let (kp, bt) = scrambled_pool(&d.k_bf16, kv_len);
        let (vp, _) = scrambled_pool(&d.v_bf16, kv_len);
        let d_q = gpu.alloc::<f32>(q_len * stride).unwrap();
        let d_dst = gpu.alloc::<f32>(q_len * stride).unwrap();
        let d_kp = gpu.alloc::<u16>(kp.len()).unwrap();
        let d_vp = gpu.alloc::<u16>(vp.len()).unwrap();
        let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
        d_q.copy_from_host(&d.q_f32).unwrap();
        d_kp.copy_from_host(&kp).unwrap();
        d_vp.copy_from_host(&vp).unwrap();
        d_bt.copy_from_host(&bt).unwrap();
        // chunk_num <= 64 (engine bails past it), batch <= 4.
        let d_po = gpu.alloc::<f32>(64 * 4 * stride).unwrap();
        let d_pm = gpu.alloc::<f32>(64 * 4 * N_Q_HEADS).unwrap();
        let d_pl = gpu.alloc::<f32>(64 * 4 * N_Q_HEADS).unwrap();
        let mut qi_off = 0usize;
        while qi_off < q_len {
            let batch = (q_len - qi_off).min(4);
            let batch_pos_start = qsp + qi_off;
            let attend_len = (batch_pos_start + batch) as i32;
            // v2_lgrf_decode_cs ladder for (32, 2, 128) (cs4096 shape).
            let cs: i32 = if attend_len <= 4096 { 128 }
                else if attend_len <= 8192 { 256 }
                else if attend_len <= 24000 { 512 }
                else if attend_len <= 48000 { 1024 }
                else if attend_len <= 131072 { 2048 }
                else { 4096 };
            let chunk_num = (attend_len + cs - 1) / cs;
            assert!(chunk_num <= 64, "chunk_num {chunk_num} > 64");
            let qhpt = match batch { 1 => 2, 2 => 4, 3 => 6, 4 => 4, _ => 2 };
            let rc = unsafe {
                attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                    d_q.as_ptr().add(qi_off * stride), d_dst.as_mut_ptr().add(qi_off * stride),
                    d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                    batch as i32, kv_len as i32,
                    N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                    scale, batch_pos_start as i32,
                    qhpt, cs, cs,
                    d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(),
                    PAGE_SIZE as i32, 0, 0,
                )
            };
            assert_eq!(rc, 0, "multiq rc={rc} batch={batch} qi_off={qi_off} qhpt={qhpt} cs={cs}");
            qi_off += batch;
        }
        gpu.sync();
        let mut out = vec![0.0f32; q_len * stride];
        d_dst.copy_to_host(&mut out).unwrap();
        out
    }

    /// Numerics of the new route against the multiq route it replaces for MiniCPM5.
    #[test]
    fn hd128_vs_multiq_route() {
        let gpu = GpuDevice::init().expect("GPU init");
        for &(label, q_len, kv_len) in &[("cont_512_8192", 512usize, 8192usize), ("cont_64_1050", 64, 1050)] {
            let d = gen_data(q_len, kv_len);
            let qsp = kv_len - q_len;
            let new = run_kernel(&gpu, &d, q_len, kv_len, qsp);
            let old = run_multiq_route(&gpu, &d, q_len, kv_len, qsp);
            let n_bad = new.iter().chain(old.iter()).filter(|x| !x.is_finite()).count();
            let g = cossim(&new, &old);
            let (rmin, ridx) = row_min_cos(&new, &old);
            let max_abs = new.iter().zip(&old).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!(
                "  hd128/vs_multiq/{label}: global_cos={g:.6} row_min_cos={rmin:.6} (row {ridx}) max_abs={max_abs:.5} nan/inf={n_bad}"
            );
            assert_eq!(n_bad, 0, "{label}: NaN/Inf");
            assert!(g >= GATE_GLOBAL, "{label}: global cos {g:.6} < {GATE_GLOBAL}");
            assert!(rmin >= GATE_ROW, "{label}: row min cos {rmin:.6} < {GATE_ROW}");
            assert!(max_abs <= 2e-2, "{label}: max-abs {max_abs} > 2e-2");
        }
    }

    /// In-situ timing of the dispatching wrapper (hd128 kernel) at the kernel_optimizer
    /// bench shape (seq_q 512 at q_start_pos 3584, seq_k 4096) and the 8K last chunk.
    /// Run explicitly: `-- --ignored hd128_bench --nocapture --test-threads=1`.
    #[test]
    #[ignore]
    fn hd128_bench() {
        let gpu = GpuDevice::init().expect("GPU init");
        for &(q_len, kv_len) in &[(512usize, 4096usize), (512, 8192), (2048, 8192)] {
            let d = gen_data(q_len, kv_len);
            let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
            let per_q = q_len * N_Q_HEADS * HEAD_DIM;
            let (kp, bt) = scrambled_pool(&d.k_bf16, kv_len);
            let (vp, _) = scrambled_pool(&d.v_bf16, kv_len);
            let d_q = gpu.alloc::<f32>(per_q).unwrap();
            let d_dst = gpu.alloc::<f32>(per_q).unwrap();
            let d_kp = gpu.alloc::<u16>(kp.len()).unwrap();
            let d_vp = gpu.alloc::<u16>(vp.len()).unwrap();
            let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
            d_q.copy_from_host(&d.q_f32).unwrap();
            d_kp.copy_from_host(&kp).unwrap();
            d_vp.copy_from_host(&vp).unwrap();
            d_bt.copy_from_host(&bt).unwrap();
            let qsp = kv_len - q_len;
            let call = || unsafe {
                attention::laiath_gqa_attention_prefill_dpas_bf16_paged(
                    d_q.as_ptr(), d_dst.as_mut_ptr(), q_len as i32, kv_len as i32,
                    N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32, scale, qsp as i32,
                    d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(), PAGE_SIZE as i32, 0,
                )
            };
            for _ in 0..20 {
                assert_eq!(call(), 0);
            }
            gpu.sync();
            let iters = 200;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                call();
            }
            gpu.sync();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            // Causal work: query i (absolute qsp+i) attends qsp+i+1 keys.
            let kv_eff: f64 = (0..q_len).map(|i| (qsp + i + 1) as f64).sum::<f64>() / q_len as f64;
            let flops = 4.0 * (N_Q_HEADS * HEAD_DIM * q_len) as f64 * kv_eff;
            println!(
                "  BENCH hd128 seq_q={q_len} seq_k={kv_len} qsp={qsp}: {ms:.4} ms/call  causal_flops={:.3} GFLOP  {:.2} TFLOPS  (dense {:.3} GFLOP)",
                flops / 1e9, flops / (ms * 1e-3) / 1e12,
                4.0 * (N_Q_HEADS * HEAD_DIM * q_len * kv_len) as f64 / 1e9
            );
        }
    }

    /// WP-PF4A chunk-0 timing: regular hd128 entry vs the HP entry at q_start_pos 0, seq_q == seq_k.
    /// Run explicitly: `-- --ignored hd128_hp_bench --nocapture --test-threads=1`.
    #[test]
    #[ignore]
    fn hd128_hp_bench() {
        let gpu = GpuDevice::init().expect("GPU init");
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        for &seq in &[512usize, 2048, 4096, 8192] {
            let d = gen_data(seq, seq);
            let per_q = seq * N_Q_HEADS * HEAD_DIM;
            let (kp, bt) = scrambled_pool(&d.k_bf16, seq);
            let (vp, _) = scrambled_pool(&d.v_bf16, seq);
            let d_q = gpu.alloc::<f32>(per_q).unwrap();
            let d_dst = gpu.alloc::<f32>(per_q).unwrap();
            let d_kp = gpu.alloc::<u16>(kp.len()).unwrap();
            let d_vp = gpu.alloc::<u16>(vp.len()).unwrap();
            let d_bt = gpu.alloc::<i32>(bt.len()).unwrap();
            d_q.copy_from_host(&d.q_f32).unwrap();
            d_kp.copy_from_host(&kp).unwrap();
            d_vp.copy_from_host(&vp).unwrap();
            d_bt.copy_from_host(&bt).unwrap();
            let call = |hp: bool| unsafe {
                if hp {
                    attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(
                        d_q.as_ptr(), d_dst.as_mut_ptr(), seq as i32, seq as i32,
                        N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32, scale, 0,
                        d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(), PAGE_SIZE as i32, 0,
                    )
                } else {
                    attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128(
                        d_q.as_ptr(), d_dst.as_mut_ptr(), seq as i32, seq as i32,
                        N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32, scale, 0,
                        d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(), PAGE_SIZE as i32, 0,
                    )
                }
            };
            let mut ms = [0.0f64; 2];
            for (i, hp) in [false, true].into_iter().enumerate() {
                for _ in 0..10 {
                    assert_eq!(call(hp), 0);
                }
                gpu.sync();
                let iters = if seq >= 4096 { 50 } else { 200 };
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    call(hp);
                }
                gpu.sync();
                ms[i] = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            }
            let flops = 4.0 * (N_Q_HEADS * HEAD_DIM) as f64 * (seq as f64) * (seq as f64 + 1.0) / 2.0;
            println!(
                "  BENCH hd128 start0 seq={seq}: fp16-acc {:.4} ms ({:.2} TFLOPS) | hp {:.4} ms ({:.2} TFLOPS) | hp/fp16 {:.3}x",
                ms[0], flops / (ms[0] * 1e-3) / 1e12, ms[1], flops / (ms[1] * 1e-3) / 1e12, ms[1] / ms[0]
            );
        }
    }

    // -----------------------------------------------------------------------
    // Round LS, WP-LS-A: above-cap row-split HP launches (`..._hd128_hp_rows`).
    // -----------------------------------------------------------------------

    use laiath_kernels::gpu::DeviceBuffer;

    /// Mirror of `hp_split_rows` in laiath-engine-base attention_qwen.rs (that crate is not a
    /// dependency of this test) at the default budget 134217728 pairs.
    fn ls_rows(q_len: usize, kv_len: usize) -> usize {
        const BUDGET: usize = 134_217_728;
        let mut r = 1usize;
        while r * 2 * kv_len <= BUDGET {
            r *= 2;
        }
        if r * kv_len > BUDGET {
            r = 1;
        }
        r.max(16).min(q_len.div_ceil(16) * 16)
    }

    struct Dev {
        d_q: DeviceBuffer<f32>,
        d_dst: DeviceBuffer<f32>,
        d_kp: DeviceBuffer<u16>,
        d_vp: DeviceBuffer<u16>,
        d_bt: DeviceBuffer<i32>,
    }

    fn upload(gpu: &GpuDevice, q: &[f32], k: &[u16], v: &[u16], q_len: usize, kv_len: usize) -> Dev {
        let (kp, bt) = scrambled_pool(k, kv_len);
        let (vp, _) = scrambled_pool(v, kv_len);
        let n = q_len * N_Q_HEADS * HEAD_DIM;
        assert_eq!(q.len(), n);
        let dev = Dev {
            d_q: gpu.alloc::<f32>(n).unwrap(),
            d_dst: gpu.alloc::<f32>(n).unwrap(),
            d_kp: gpu.alloc::<u16>(kp.len()).unwrap(),
            d_vp: gpu.alloc::<u16>(vp.len()).unwrap(),
            d_bt: gpu.alloc::<i32>(bt.len()).unwrap(),
        };
        dev.d_q.copy_from_host(q).unwrap();
        dev.d_kp.copy_from_host(&kp).unwrap();
        dev.d_vp.copy_from_host(&vp).unwrap();
        dev.d_bt.copy_from_host(&bt).unwrap();
        dev
    }

    fn scale128() -> f32 {
        1.0f32 / (HEAD_DIM as f32).sqrt()
    }

    fn fill_nan(dev: &Dev, n: usize) {
        dev.d_dst.copy_from_host(&vec![f32::NAN; n]).unwrap();
    }

    /// Rows helper over the whole `q_len`; dst is NaN-filled first so a skipped slice is visible.
    fn hp_rows(gpu: &GpuDevice, dev: &Dev, q_len: usize, kv_len: usize, qsp: usize, rows: i32) -> (i32, Vec<f32>) {
        let n = q_len * N_Q_HEADS * HEAD_DIM;
        fill_nan(dev, n);
        gpu.sync();
        let rc = unsafe {
            attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp_rows(
                dev.d_q.as_ptr(), dev.d_dst.as_mut_ptr(),
                q_len as i32, kv_len as i32,
                N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                scale128(), qsp as i32,
                dev.d_kp.as_ptr(), dev.d_vp.as_ptr(), dev.d_bt.as_ptr(),
                PAGE_SIZE as i32, 0, rows,
            )
        };
        gpu.sync();
        let mut out = vec![0.0f32; n];
        dev.d_dst.copy_to_host(&mut out).unwrap();
        (rc, out)
    }

    /// One unsplit HP launch (the existing wrapper) over `q_len` rows with an explicit q_start_pos.
    fn hp_one(gpu: &GpuDevice, dev: &Dev, q_len: usize, kv_len: usize, qsp: usize) -> (i32, Vec<f32>) {
        let n = q_len * N_Q_HEADS * HEAD_DIM;
        fill_nan(dev, n);
        gpu.sync();
        let rc = unsafe {
            attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(
                dev.d_q.as_ptr(), dev.d_dst.as_mut_ptr(),
                q_len as i32, kv_len as i32,
                N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                scale128(), qsp as i32,
                dev.d_kp.as_ptr(), dev.d_vp.as_ptr(), dev.d_bt.as_ptr(),
                PAGE_SIZE as i32, 0,
            )
        };
        gpu.sync();
        let mut out = vec![0.0f32; n];
        dev.d_dst.copy_to_host(&mut out).unwrap();
        (rc, out)
    }

    fn bit_diff(a: &[f32], b: &[f32]) -> usize {
        a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
    }

    /// Slice-wise split with `q_start_pos` deliberately NOT advanced by the row offset (negative control).
    fn hp_split_no_advance(gpu: &GpuDevice, dev: &Dev, q_len: usize, kv_len: usize, qsp: usize, rows: usize) -> Vec<f32> {
        let stride = N_Q_HEADS * HEAD_DIM;
        let n = q_len * stride;
        fill_nan(dev, n);
        gpu.sync();
        let mut r0 = 0usize;
        while r0 < q_len {
            let nr = rows.min(q_len - r0);
            let rc = unsafe {
                attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(
                    dev.d_q.as_ptr().add(r0 * stride), dev.d_dst.as_mut_ptr().add(r0 * stride),
                    nr as i32, kv_len as i32,
                    N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                    scale128(), qsp as i32,
                    dev.d_kp.as_ptr(), dev.d_vp.as_ptr(), dev.d_bt.as_ptr(),
                    PAGE_SIZE as i32, 0,
                )
            };
            assert_eq!(rc, 0, "neg-control slice rc={rc}");
            r0 += rows;
        }
        gpu.sync();
        let mut out = vec![0.0f32; n];
        dev.d_dst.copy_to_host(&mut out).unwrap();
        out
    }

    fn max_abs_f32(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    }

    /// Above-cap HP rows route vs the multiq route it replaces (RT-LS-2: multi-launch rows included).
    #[test]
    fn hd128_longseq_hp_vs_multiq() {
        let gpu = GpuDevice::init().expect("GPU init");
        let stride = N_Q_HEADS * HEAD_DIM;
        let cases: &[(usize, &[usize])] = &[
            (34816, &[64]),
            (65536, &[2048, 1510]),
            (262144, &[64]),
        ];
        for &(kv, qs) in cases {
            let mut d = gen_data(qs[0], kv);
            for &q in qs {
                d.q_f32.truncate(q * stride);
                let qsp = kv - q;
                let rows = ls_rows(q, kv);
                let dev = upload(&gpu, &d.q_f32, &d.k_bf16, &d.v_bf16, q, kv);
                let (rc, new) = hp_rows(&gpu, &dev, q, kv, qsp, rows as i32);
                assert_eq!(rc, 0, "hp_rows rc={rc} kv={kv} q={q}");
                drop(dev);
                let old = run_multiq_route(&gpu, &d, q, kv, qsp);
                let nonfinite = new.iter().chain(old.iter()).filter(|x| !x.is_finite()).count();
                let g = cossim(&new, &old);
                let (rmin, ridx) = row_min_cos(&new, &old);
                let max_abs = max_abs_f32(&new, &old);
                println!(
                    "LS-U1B kv={kv} q={q} n_launch={} global_cos={g:.7} row_min={rmin:.7} max_abs={max_abs:.6} nonfinite={nonfinite}",
                    q.div_ceil(rows)
                );
                assert_eq!(nonfinite, 0, "kv={kv} q={q}: NaN/Inf");
                assert!(g >= 0.999999, "kv={kv} q={q}: global cos {g:.7}");
                assert!(rmin >= 0.99999, "kv={kv} q={q}: row min cos {rmin:.7} (row {ridx})");
                assert!(max_abs <= 2e-3, "kv={kv} q={q}: max_abs {max_abs}");
            }
        }
    }

    /// Q = 0 makes every causal row a plain mean of V: closed-form CPU f64 reference.
    #[test]
    fn hd128_longseq_uniform_analytic() {
        let gpu = GpuDevice::init().expect("GPU init");
        let per_row = N_KV_HEADS * HEAD_DIM;
        let q_len = 64usize;
        for &kv in &[65536usize, 262144] {
            let mut rng = Lcg(FIXTURE_SEED ^ 0x5151);
            let k: Vec<u16> = (0..kv * per_row).map(|_| f32_to_bf16_rne(rng.next_f32_normal())).collect();
            let v: Vec<u16> = (0..kv * per_row)
                .map(|_| f32_to_bf16_rne(rng.next_f32_uniform() + 1.0))
                .collect();
            let q = vec![0.0f32; q_len * N_Q_HEADS * HEAD_DIM];
            let qsp = kv - q_len;
            let dev = upload(&gpu, &q, &k, &v, q_len, kv);
            let (rc, out) = hp_rows(&gpu, &dev, q_len, kv, qsp, ls_rows(q_len, kv) as i32);
            assert_eq!(rc, 0, "hp_rows rc={rc} kv={kv}");
            // Running f64 prefix sum of V over positions; row i needs positions 0..=qsp+i.
            let mut sum = vec![0.0f64; per_row];
            let mut ref_rows = vec![vec![0.0f64; per_row]; q_len];
            for p in 0..kv {
                for x in 0..per_row {
                    sum[x] += bf16_to_f32(v[p * per_row + x]) as f64;
                }
                if p >= qsp {
                    let cnt = (p + 1) as f64;
                    for x in 0..per_row {
                        ref_rows[p - qsp][x] = sum[x] / cnt;
                    }
                }
            }
            let mut max_abs = 0.0f64;
            let mut max_ref = 0.0f64;
            for i in 0..q_len {
                for h in 0..N_Q_HEADS {
                    let kvh = h / (N_Q_HEADS / N_KV_HEADS);
                    for x in 0..HEAD_DIM {
                        let r = ref_rows[i][kvh * HEAD_DIM + x];
                        let o = out[(i * N_Q_HEADS + h) * HEAD_DIM + x] as f64;
                        assert!(o.is_finite(), "kv={kv}: non-finite output");
                        max_abs = max_abs.max((o - r).abs());
                        max_ref = max_ref.max(r.abs());
                    }
                }
            }
            assert!(max_abs <= 2e-3, "kv={kv}: max_abs {max_abs} max_ref {max_ref}");
            assert!(max_abs / max_ref <= 2e-3, "kv={kv}: rel {}", max_abs / max_ref);
            println!("LS-UNIF kv={kv} max_abs={max_abs:.6}");
        }
    }

    /// Peaked rows (RT-LS-3): one dominant needle key per row at depth 0.1/0.5/0.9 of the causal span,
    /// plus a needle placed past row 0's causal limit that must contribute nothing.
    #[test]
    fn hd128_longseq_needle() {
        let gpu = GpuDevice::init().expect("GPU init");
        let per_row = N_KV_HEADS * HEAD_DIM;
        let (kv, q_len) = (262144usize, 64usize);
        let qsp = kv - q_len;
        let scale = scale128();
        let mut rng = Lcg(FIXTURE_SEED ^ 0x7777);
        // Background N(0,1) * 0.1 (Lcg normal is scaled 0.0625).
        let bg = 0.1f32 / 0.0625f32;
        let mut q: Vec<f32> = (0..q_len * N_Q_HEADS * HEAD_DIM).map(|_| rng.next_f32_normal() * bg).collect();
        let mut kf: Vec<f32> = (0..kv * per_row).map(|_| f32_to_bf16_rne(rng.next_f32_normal() * bg)).map(bf16_to_f32).collect();
        let mut vf: Vec<f32> = (0..kv * per_row)
            .map(|_| bf16_to_f32(f32_to_bf16_rne(rng.next_f32_uniform() * 0.02)))
            .collect();
        // Needle logit (after the 1/sqrt(hd) scale) = 20: q one-hot magnitude A on column c_i, K[p_i][c_i] = KV.
        const A: f32 = 4.0;
        let kvv = 20.0f32 / (scale * A);
        let depths = [0.1f64, 0.5, 0.9];
        let mut needle_pos = vec![0usize; q_len];
        let mut needle_dim = vec![0usize; q_len];
        for i in 0..q_len {
            let c = i; // column 0..63; column 127 stays free for the negative needle
            let p = (depths[i % 3] * qsp as f64) as usize + i / 3;
            assert!(p <= qsp + i, "needle {i} not visible");
            needle_pos[i] = p;
            needle_dim[i] = (3 * i + 1) % 126;
            for h in 0..N_Q_HEADS {
                q[(i * N_Q_HEADS + h) * HEAD_DIM + c] += A;
            }
            let kvh_cols = [c, HEAD_DIM + c];
            for &cc in &kvh_cols {
                kf[p * per_row + cc] = bf16_to_f32(f32_to_bf16_rne(kvv));
            }
            for kvh in 0..N_KV_HEADS {
                vf[p * per_row + kvh * HEAD_DIM + needle_dim[i]] = 1.0;
                // Dim 127 is the negative-control readout: a visible needle carries ~all of its
                // row's mass, so its own background V[127] (up to 0.01) would read as a leak.
                vf[p * per_row + kvh * HEAD_DIM + 127] = 0.0;
            }
        }
        // Negative needle: position kv-1 (> row 0's causal limit qsp), strong on row 0's column 0, V on dim 127.
        for kvh in 0..N_KV_HEADS {
            kf[(kv - 1) * per_row + kvh * HEAD_DIM] = bf16_to_f32(f32_to_bf16_rne(kvv));
            vf[(kv - 1) * per_row + kvh * HEAD_DIM + 127] = 1.0;
        }
        let k: Vec<u16> = kf.iter().map(|&x| f32_to_bf16_rne(x)).collect();
        let v: Vec<u16> = vf.iter().map(|&x| f32_to_bf16_rne(x)).collect();
        let dev = upload(&gpu, &q, &k, &v, q_len, kv);
        let (rc, out) = hp_rows(&gpu, &dev, q_len, kv, qsp, ls_rows(q_len, kv) as i32);
        assert_eq!(rc, 0, "hp_rows rc={rc}");
        assert!(out.iter().all(|x| x.is_finite()), "non-finite output");
        // CPU f64 softmax over all causal keys for heads 0 (kv head 0) and 17 (kv head 1), every row.
        let mut worst = [0.0f64; 3];
        let mut min_cos = 1.0f64;
        for i in 0..q_len {
            for &h in &[0usize, 17] {
                let kvh = h / (N_Q_HEADS / N_KV_HEADS);
                let qv = &q[(i * N_Q_HEADS + h) * HEAD_DIM..][..HEAD_DIM];
                let n_keys = qsp + i + 1;
                let mut logits = vec![0.0f64; n_keys];
                let mut mx = f64::NEG_INFINITY;
                for p in 0..n_keys {
                    let kr = &kf[p * per_row + kvh * HEAD_DIM..][..HEAD_DIM];
                    let mut s = 0.0f64;
                    for x in 0..HEAD_DIM {
                        s += qv[x] as f64 * kr[x] as f64;
                    }
                    logits[p] = s * scale as f64;
                    mx = mx.max(logits[p]);
                }
                let mut denom = 0.0f64;
                let mut acc = vec![0.0f64; HEAD_DIM];
                for p in 0..n_keys {
                    let w = (logits[p] - mx).exp();
                    denom += w;
                    let vr = &vf[p * per_row + kvh * HEAD_DIM..][..HEAD_DIM];
                    for x in 0..HEAD_DIM {
                        acc[x] += w * vr[x] as f64;
                    }
                }
                let o = &out[(i * N_Q_HEADS + h) * HEAD_DIM..][..HEAD_DIM];
                let refv: Vec<f32> = acc.iter().map(|a| (a / denom) as f32).collect();
                let m = max_abs_f32(o, &refv) as f64;
                worst[i % 3] = worst[i % 3].max(m);
                let c = cossim(o, &refv);
                min_cos = min_cos.min(c);
                // The needle dominates: its V dim carries almost all the mass.
                assert!(o[needle_dim[i]] > 0.9, "row {i} head {h}: needle dim {} = {}", needle_dim[i], o[needle_dim[i]]);
            }
        }
        for (j, d) in depths.iter().enumerate() {
            println!("LS-NEEDLE kv={kv} depth={d} max_abs={:.6}", worst[j]);
            assert!(worst[j] <= 2e-3, "depth {d}: max_abs {}", worst[j]);
        }
        assert!(min_cos >= 0.9999, "needle-row output cos {min_cos:.7} < 0.9999");
        // Negative control: row 0 must show nothing from the needle key at kv-1 (dim 127).
        let contrib = (0..N_Q_HEADS)
            .map(|h| out[h * HEAD_DIM + 127].abs() as f64)
            .fold(0.0f64, f64::max);
        println!("LS-NEEDLE-NEG contrib={contrib:.6}");
        assert!(contrib <= 1e-3, "masked needle leaked into row 0: {contrib}");
    }

    /// Split boundary identity (RT-LS-2): rows 512 and 16 vs one unsplit HP launch, bitwise.
    #[test]
    fn hd128_longseq_split_identity() {
        let gpu = GpuDevice::init().expect("GPU init");
        let stride = N_Q_HEADS * HEAD_DIM;
        let kv = 65536usize;
        let mut d = gen_data(2048, kv);
        for &q in &[2048usize, 1510] {
            d.q_f32.truncate(q * stride);
            let qsp = kv - q;
            assert!(qsp < kv - 1, "rows must lie below the diagonal");
            let dev = upload(&gpu, &d.q_f32, &d.k_bf16, &d.v_bf16, q, kv);
            let (rc, whole) = hp_one(&gpu, &dev, q, kv, qsp);
            assert_eq!(rc, 0, "unsplit rc={rc}");
            for &rows in &[512i32, 16] {
                let (rc, split) = hp_rows(&gpu, &dev, q, kv, qsp, rows);
                assert_eq!(rc, 0, "rows={rows} rc={rc}");
                let diff = bit_diff(&whole, &split);
                println!("LS-SPLIT q={q} rows={rows} qsp={qsp} diff={diff}");
                assert_eq!(diff, 0, "q={q} rows={rows}: split differs from unsplit");
            }
            // Positive control: one flipped bit in a copy counts exactly 1.
            let mut flipped = whole.clone();
            flipped[0] = f32::from_bits(flipped[0].to_bits() ^ 1);
            assert_eq!(bit_diff(&whole, &flipped), 1, "bit_diff positive control");
            // Negative control: q_start_pos not advanced by r0 must differ.
            let neg = hp_split_no_advance(&gpu, &dev, q, kv, qsp, 512);
            let nd = bit_diff(&whole, &neg);
            println!("LS-SPLIT-NEG diff={nd}");
            assert!(nd > 0, "negative control (no q_start_pos advance) produced no difference");
            // Rows not a multiple of 16 -> -1, nothing launched.
            let (rc24, _) = hp_rows(&gpu, &dev, q, kv, qsp, 24);
            assert_eq!(rc24, -1, "rows 24 must return -1");
            let (rc0, _) = hp_rows(&gpu, &dev, q, kv, qsp, 0);
            assert_eq!(rc0, -1, "rows 0 must return -1");
        }
    }

    /// Run-to-run determinism of the rows route at the largest context.
    #[test]
    fn hd128_longseq_r2r() {
        let gpu = GpuDevice::init().expect("GPU init");
        let (q, kv) = (64usize, 262144usize);
        let d = gen_data(q, kv);
        let qsp = kv - q;
        let dev = upload(&gpu, &d.q_f32, &d.k_bf16, &d.v_bf16, q, kv);
        let rows = ls_rows(q, kv) as i32;
        let (rc1, a) = hp_rows(&gpu, &dev, q, kv, qsp, rows);
        let (rc2, b) = hp_rows(&gpu, &dev, q, kv, qsp, rows);
        assert_eq!((rc1, rc2), (0, 0));
        let diff = bit_diff(&a, &b);
        println!("LS-R2R kv={kv} diff={diff}");
        assert_eq!(diff, 0);
    }

    /// Multiq route over preallocated buffers, no sync (bench only; same ladder as `run_multiq_route`).
    fn multiq_launch(dev: &Dev, po: &DeviceBuffer<f32>, pm: &DeviceBuffer<f32>, pl: &DeviceBuffer<f32>, q_len: usize, kv_len: usize, qsp: usize) {
        let stride = N_Q_HEADS * HEAD_DIM;
        let mut qi_off = 0usize;
        while qi_off < q_len {
            let batch = (q_len - qi_off).min(4);
            let batch_pos_start = qsp + qi_off;
            let attend_len = (batch_pos_start + batch) as i32;
            let cs: i32 = if attend_len <= 4096 { 128 }
                else if attend_len <= 8192 { 256 }
                else if attend_len <= 24000 { 512 }
                else if attend_len <= 48000 { 1024 }
                else if attend_len <= 131072 { 2048 }
                else { 4096 };
            let qhpt = match batch { 1 => 2, 2 => 4, 3 => 6, 4 => 4, _ => 2 };
            let rc = unsafe {
                attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                    dev.d_q.as_ptr().add(qi_off * stride), dev.d_dst.as_mut_ptr().add(qi_off * stride),
                    po.as_mut_ptr(), pm.as_mut_ptr(), pl.as_mut_ptr(),
                    batch as i32, kv_len as i32,
                    N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                    scale128(), batch_pos_start as i32,
                    qhpt, cs, cs,
                    dev.d_kp.as_ptr(), dev.d_vp.as_ptr(), dev.d_bt.as_ptr(),
                    PAGE_SIZE as i32, 0, 0,
                )
            };
            assert_eq!(rc, 0, "multiq rc={rc} qi_off={qi_off}");
            qi_off += batch;
        }
    }

    fn median3(mut v: [f64; 3]) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[1]
    }

    /// WP-LS-A keep rule and TDR PROXY re-measure: multiq vs HP rows at q 2048, per-slice device time.
    /// Run explicitly: `-- --ignored hd128_longseq_bench --nocapture --test-threads=1`.
    #[test]
    #[ignore]
    fn hd128_longseq_bench() {
        let gpu = GpuDevice::init().expect("GPU init");
        let stride = N_Q_HEADS * HEAD_DIM;
        let q_len = 2048usize;
        // Small device-alive probe (kv 34816, q 64): output recorded before the big rows.
        let small_q = 64usize;
        let small_kv = 34816usize;
        let small = gen_data(small_q, small_kv);
        let small_dev = upload(&gpu, &small.q_f32, &small.k_bf16, &small.v_bf16, small_q, small_kv);
        let (rc0, small_ref) = hp_rows(&gpu, &small_dev, small_q, small_kv, small_kv - small_q, 64);
        assert_eq!(rc0, 0);
        let mut ratio_65536 = 0.0f64;
        let mut max_launch_262144 = 0.0f64;
        for &kv in &[34816usize, 65536, 131072, 262144] {
            let d = gen_data(q_len, kv);
            let qsp = kv - q_len;
            let rows = ls_rows(q_len, kv);
            let dev = upload(&gpu, &d.q_f32, &d.k_bf16, &d.v_bf16, q_len, kv);
            let po = gpu.alloc::<f32>(64 * 4 * stride).unwrap();
            let pm = gpu.alloc::<f32>(64 * 4 * N_Q_HEADS).unwrap();
            let pl = gpu.alloc::<f32>(64 * 4 * N_Q_HEADS).unwrap();
            let time = |f: &dyn Fn()| -> f64 {
                f();
                gpu.sync();
                let mut t = [0.0f64; 3];
                for x in t.iter_mut() {
                    let t0 = std::time::Instant::now();
                    f();
                    gpu.sync();
                    *x = t0.elapsed().as_secs_f64() * 1e3;
                }
                median3(t)
            };
            let multiq_ms = time(&|| multiq_launch(&dev, &po, &pm, &pl, q_len, kv, qsp));
            let hp_ms = time(&|| {
                let rc = unsafe {
                    attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp_rows(
                        dev.d_q.as_ptr(), dev.d_dst.as_mut_ptr(),
                        q_len as i32, kv as i32,
                        N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                        scale128(), qsp as i32,
                        dev.d_kp.as_ptr(), dev.d_vp.as_ptr(), dev.d_bt.as_ptr(),
                        PAGE_SIZE as i32, 0, rows as i32,
                    )
                };
                assert_eq!(rc, 0, "hp_rows rc={rc} kv={kv}");
            });
            // Device time of one launch: queue wait after each slice.
            let mut max_launch = 0.0f64;
            let mut r0 = 0usize;
            while r0 < q_len {
                let nr = rows.min(q_len - r0);
                let t0 = std::time::Instant::now();
                let rc = unsafe {
                    attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(
                        dev.d_q.as_ptr().add(r0 * stride), dev.d_dst.as_mut_ptr().add(r0 * stride),
                        nr as i32, kv as i32,
                        N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
                        scale128(), (qsp + r0) as i32,
                        dev.d_kp.as_ptr(), dev.d_vp.as_ptr(), dev.d_bt.as_ptr(),
                        PAGE_SIZE as i32, 0,
                    )
                };
                gpu.sync();
                assert_eq!(rc, 0, "slice rc={rc} kv={kv} r0={r0}");
                max_launch = max_launch.max(t0.elapsed().as_secs_f64() * 1e3);
                r0 += rows;
            }
            let ratio = multiq_ms / hp_ms;
            println!("LS_BENCH kv={kv} multiq_ms={multiq_ms:.3} hp_ms={hp_ms:.3} ratio={ratio:.3} max_launch_ms={max_launch:.3}");
            if kv == 65536 {
                ratio_65536 = ratio;
            }
            if kv == 262144 {
                max_launch_262144 = max_launch;
            }
        }
        let (rc1, small_again) = hp_rows(&gpu, &small_dev, small_q, small_kv, small_kv - small_q, 64);
        assert_eq!(rc1, 0, "device not alive after the 262144 row: rc={rc1}");
        assert_eq!(bit_diff(&small_ref, &small_again), 0, "small HP launch changed after the 262144 row");
        let keep = ratio_65536 >= 3.0 && max_launch_262144 <= 500.0;
        println!("LS-KEEP-A ratio_65536={ratio_65536:.3} max_launch_ms={max_launch_262144:.3} keep={keep}");
    }
}

// ---------------------------------------------------------------------------
// Group-8 (n_q_heads == 8 * n_kv_heads) f32-accumulate paged prefill, direct `_hd128` entry.
// Productized as the llama prefill default (LAIATH_LLAMA_PREFILL_G8). Oracle = scalar CPU
// f32-input / f64-accumulate causal attention on a sampled row set.
// ---------------------------------------------------------------------------

#[allow(dead_code)]
mod hd128_g8 {
    use super::*;
    use laiath_kernels::gpu::DeviceBuffer;
    use std::collections::BTreeSet;

    const N_Q: usize = 16;
    const N_KV: usize = 2;
    const HD: usize = 128;
    const SEED: u64 = 0x6738_A11C_E5EE_D001;
    /// bf16 quiet-NaN bit pattern used to poison every pool element the kernel must not read.
    const BF16_NAN: u16 = 0x7FC0;
    const EXTRA_PAGES: usize = 3;
    /// The old fp16-accumulate path errs by ~6e-3 against this oracle; passing 1e-3 proves the
    /// f32-accumulate group-8 path engaged.
    const MAX_ABS_GATE: f32 = 1e-3;
    const COS_GATE: f64 = 0.9999;

    /// (label, seq_q, seq_k, q_start_pos)
    const CASES: &[(&str, usize, usize, usize)] = &[
        ("1_1_0", 1, 1, 0),
        ("7_7_0", 7, 7, 0),
        ("31_31_0", 31, 31, 0),
        ("33_33_0", 33, 33, 0),
        ("100_100_0", 100, 100, 0),
        ("1000_1000_0", 1000, 1000, 0),
        ("4096_4096_0", 4096, 4096, 0),
        ("4049_8145_4096", 4049, 8145, 4096),
        ("4097_8193_4096", 4097, 8193, 4096),
        ("77_4173_4096", 77, 4173, 4096),
        ("33_12321_12288", 33, 12321, 12288),
    ];

    struct Data {
        q: Vec<f32>,
        k: Vec<u16>,
        v: Vec<u16>,
    }

    /// Q, K ~ N(0, 0.5^2): `next_f32_normal` already multiplies by 0.0625, so the x8 here gives
    /// std 0.5 per element; a q.k dot over 128 dims has std sqrt(128) * 0.25 = 2.83, and the
    /// 1/sqrt(128) scale brings the scores to std ~0.25 (non-trivial softmax). V ~ U[-0.5, 0.5].
    fn gen_g8(seq_q: usize, seq_k: usize, n_q: usize, n_kv: usize, hd: usize) -> Data {
        let mut rng = Lcg(SEED);
        let q = (0..seq_q * n_q * hd).map(|_| rng.next_f32_normal() * 8.0).collect();
        let k = (0..seq_k * n_kv * hd).map(|_| f32_to_bf16_rne(rng.next_f32_normal() * 8.0)).collect();
        let v = (0..seq_k * n_kv * hd).map(|_| f32_to_bf16_rne(rng.next_f32_uniform())).collect();
        Data { q, k, v }
    }

    /// Scrambled pool: live pages shuffled among NaN-poisoned unused pages; tail rows of the last
    /// live page are NaN too.
    fn pool(src: &[u16], seq_k: usize, n_kv: usize, hd: usize) -> (Vec<u16>, Vec<i32>) {
        let per_row = n_kv * hd;
        let n_blocks = seq_k.div_ceil(PAGE_SIZE);
        let mut pool = vec![BF16_NAN; (n_blocks + EXTRA_PAGES) * PAGE_SIZE * per_row];
        let mut bt = scramble_block_table(n_blocks + EXTRA_PAGES, 0xC0FFEE_B16_u64);
        bt.truncate(n_blocks);
        let per_page = PAGE_SIZE * per_row;
        for lp in 0..n_blocks {
            let s = lp * per_page;
            let d = bt[lp] as usize * per_page;
            let n = std::cmp::min(per_page, seq_k * per_row - s);
            pool[d..d + n].copy_from_slice(&src[s..s + n]);
        }
        (pool, bt)
    }

    struct Dev {
        q: DeviceBuffer<f32>,
        dst: DeviceBuffer<f32>,
        kp: DeviceBuffer<u16>,
        vp: DeviceBuffer<u16>,
        bt: DeviceBuffer<i32>,
        n_out: usize,
    }

    /// Guard region after the `n_out` dst floats: 64 KiB of a finite sentinel bit pattern. Any
    /// kernel write past `seq_q * nQH * 128` floats changes it (see `launch`).
    const GUARD_F32: usize = 16 * 1024;
    const GUARD_BITS: u32 = 0xA5A5_A5A5;

    fn upload(gpu: &GpuDevice, d: &Data, seq_q: usize, seq_k: usize, n_q: usize, n_kv: usize, hd: usize) -> Dev {
        upload_ex(gpu, d, seq_q, seq_k, n_q, n_kv, hd, 0)
    }

    /// `q_pad_rows` NaN rows (n_q * hd floats each) are appended after the valid Q rows.
    fn upload_ex(gpu: &GpuDevice, d: &Data, seq_q: usize, seq_k: usize, n_q: usize, n_kv: usize, hd: usize,
                 q_pad_rows: usize) -> Dev {
        let (kp, bt) = pool(&d.k, seq_k, n_kv, hd);
        let (vp, _) = pool(&d.v, seq_k, n_kv, hd);
        let n_out = seq_q * n_q * hd;
        let mut q_host = d.q.clone();
        q_host.resize(n_out + q_pad_rows * n_q * hd, f32::NAN);
        let dev = Dev {
            q: gpu.alloc::<f32>(q_host.len()).unwrap(),
            dst: gpu.alloc::<f32>(n_out + GUARD_F32).unwrap(),
            kp: gpu.alloc::<u16>(kp.len()).unwrap(),
            vp: gpu.alloc::<u16>(vp.len()).unwrap(),
            bt: gpu.alloc::<i32>(bt.len()).unwrap(),
            n_out,
        };
        dev.q.copy_from_host(&q_host).unwrap();
        dev.kp.copy_from_host(&kp).unwrap();
        dev.vp.copy_from_host(&vp).unwrap();
        dev.bt.copy_from_host(&bt).unwrap();
        dev
    }

    /// Fill dst (n_out floats NaN, then the sentinel guard), launch the direct `_hd128` entry with
    /// dst = base + `dst_off` floats, return (rc, the whole n_out + GUARD_F32 dst allocation).
    fn launch_raw(gpu: &GpuDevice, dev: &Dev, seq_q: usize, seq_k: usize, qsp: usize,
                  n_q: usize, n_kv: usize, hd: usize, alias_dst_to_q: bool, dst_off: usize) -> (i32, Vec<f32>) {
        let mut fill = vec![f32::NAN; dev.n_out];
        fill.resize(dev.n_out + GUARD_F32, f32::from_bits(GUARD_BITS));
        dev.dst.copy_from_host(&fill).unwrap();
        gpu.sync();
        let dst_ptr = if alias_dst_to_q { dev.q.as_mut_ptr() } else { unsafe { dev.dst.as_mut_ptr().add(dst_off) } };
        let rc = unsafe {
            attention::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128(
                dev.q.as_ptr(), dst_ptr,
                seq_q as i32, seq_k as i32,
                n_q as i32, n_kv as i32, hd as i32,
                1.0f32 / (HD as f32).sqrt(), qsp as i32,
                dev.kp.as_ptr(), dev.vp.as_ptr(), dev.bt.as_ptr(),
                PAGE_SIZE as i32, 0,
            )
        };
        gpu.sync();
        let mut full = vec![0.0f32; dev.n_out + GUARD_F32];
        dev.dst.copy_to_host(&mut full).unwrap();
        (rc, full)
    }

    fn guard_intact(full: &[f32], n_out: usize) -> bool {
        full[n_out..].iter().all(|x| x.to_bits() == GUARD_BITS)
    }

    /// `launch_raw` at dst offset 0 plus the dst canary check: the guard after the `n_out` dst
    /// floats must be untouched (every launch of every test, accepted or rejected, runs it).
    /// Returns (rc, the n_out floats read back; Q instead of dst when `alias_dst_to_q`).
    fn launch(gpu: &GpuDevice, dev: &Dev, seq_q: usize, seq_k: usize, qsp: usize,
              n_q: usize, n_kv: usize, hd: usize, alias_dst_to_q: bool) -> (i32, Vec<f32>) {
        let (rc, full) = launch_raw(gpu, dev, seq_q, seq_k, qsp, n_q, n_kv, hd, alias_dst_to_q, 0);
        assert!(guard_intact(&full, dev.n_out),
                "dst canary overwritten: write past {} floats (seq_q={seq_q} seq_k={seq_k} n_q={n_q})", dev.n_out);
        let mut out = vec![0.0f32; dev.n_out];
        if alias_dst_to_q {
            dev.q.copy_to_host(&mut out).unwrap();
        } else {
            out.copy_from_slice(&full[..dev.n_out]);
        }
        (rc, out)
    }

    /// First, middle and last query rows (consecutive runs spanning the first, middle and last
    /// 32-row blocks); all rows when seq_q <= 64.
    fn sample_rows(seq_q: usize) -> Vec<usize> {
        if seq_q <= 64 {
            return (0..seq_q).collect();
        }
        let mut s = BTreeSet::new();
        for r in 0..24 { s.insert(r); }
        let mid = seq_q / 2;
        for r in mid..mid + 16 { s.insert(r); }
        for r in seq_q - 24..seq_q { s.insert(r); }
        s.into_iter().collect()
    }

    /// Causal attention for the given rows, all heads: [rows.len(), n_q, hd] (f64 accumulate).
    fn oracle(d: &Data, n_q: usize, n_kv: usize, qsp: usize, rows: &[usize], seq_k: usize) -> Vec<f32> {
        let group = n_q / n_kv;
        let scale = 1.0f64 / (HD as f64).sqrt();
        let kf: Vec<f32> = d.k.iter().map(|&b| bf16_to_f32(b)).collect();
        let vf: Vec<f32> = d.v.iter().map(|&b| bf16_to_f32(b)).collect();
        let mut out = vec![0.0f32; rows.len() * n_q * HD];
        par_rows(&mut out, n_q * HD, |ri, row| {
            let r = rows[ri];
            let mut sc: Vec<f64> = Vec::new();
            let n_vis = (qsp + r + 1).min(seq_k);
            for h in 0..n_q {
                let kvh = h / group;
                let qv = &d.q[(r * n_q + h) * HD..(r * n_q + h + 1) * HD];
                sc.clear();
                let mut mx = f64::NEG_INFINITY;
                for j in 0..n_vis {
                    let kr = &kf[(j * n_kv + kvh) * HD..(j * n_kv + kvh + 1) * HD];
                    let mut dot = 0.0f64;
                    for x in 0..HD {
                        dot += qv[x] as f64 * kr[x] as f64;
                    }
                    let s = dot * scale;
                    mx = mx.max(s);
                    sc.push(s);
                }
                let mut denom = 0.0f64;
                let mut acc = [0.0f64; HD];
                for j in 0..n_vis {
                    let p = (sc[j] - mx).exp();
                    denom += p;
                    let vr = &vf[(j * n_kv + kvh) * HD..(j * n_kv + kvh + 1) * HD];
                    for x in 0..HD {
                        acc[x] += p * vr[x] as f64;
                    }
                }
                let o = &mut row[h * HD..(h + 1) * HD];
                for x in 0..HD {
                    o[x] = (acc[x] / denom) as f32;
                }
            }
        });
        out
    }

    /// Check sampled rows of `out` against the oracle; returns (max_abs, min_cos).
    fn check_rows(label: &str, out: &[f32], d: &Data, n_q: usize, n_kv: usize, qsp: usize,
                  seq_q: usize, seq_k: usize) -> (f32, f64) {
        check_rows_on(label, out, d, n_q, n_kv, qsp, seq_k, &sample_rows(seq_q))
    }

    /// 256 evenly spaced rows including the last 32 (second check for the 4096-row shapes).
    fn spaced_rows(seq_q: usize) -> Vec<usize> {
        let mut s = BTreeSet::new();
        for i in 0..224 {
            s.insert(i * seq_q / 224);
        }
        for r in seq_q.saturating_sub(32)..seq_q { s.insert(r); }
        s.into_iter().collect()
    }

    /// Check the given rows of `out` against the oracle; returns (max_abs, min_cos).
    fn check_rows_on(label: &str, out: &[f32], d: &Data, n_q: usize, n_kv: usize, qsp: usize,
                     seq_k: usize, rows: &[usize]) -> (f32, f64) {
        // Whole output must be finite: dst was NaN-filled, so a skipped row or a poisoned-pool
        // leak shows up as NaN/Inf.
        let bad = out.iter().filter(|x| !x.is_finite()).count();
        assert_eq!(bad, 0, "{label}: {bad} NaN/Inf in dst (unwritten row or poisoned pool leak)");
        let r = oracle(d, n_q, n_kv, qsp, rows, seq_k);
        let mut max_abs = 0.0f32;
        let mut min_cos = f64::INFINITY;
        for (ri, &row) in rows.iter().enumerate() {
            for h in 0..n_q {
                let g = &out[(row * n_q + h) * HD..(row * n_q + h + 1) * HD];
                let o = &r[(ri * n_q + h) * HD..(ri * n_q + h + 1) * HD];
                max_abs = max_abs.max(g.iter().zip(o).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max));
                min_cos = min_cos.min(cossim(g, o));
            }
        }
        println!("  {label}: rows={} max_abs={max_abs:.3e} min_cos={min_cos:.7}", rows.len());
        (max_abs, min_cos)
    }

    #[test]
    fn hd128_g8_vs_cpu_oracle() {
        let gpu = GpuDevice::init().expect("GPU init");
        for &(label, seq_q, seq_k, qsp) in CASES {
            let d = gen_g8(seq_q, seq_k, N_Q, N_KV, HD);
            let dev = upload(&gpu, &d, seq_q, seq_k, N_Q, N_KV, HD);
            let (rc, out) = launch(&gpu, &dev, seq_q, seq_k, qsp, N_Q, N_KV, HD, false);
            assert_eq!(rc, 0, "{label}: g8 direct entry rc={rc}");
            let (max_abs, min_cos) = check_rows(label, &out, &d, N_Q, N_KV, qsp, seq_q, seq_k);
            assert!(max_abs <= MAX_ABS_GATE, "{label}: max_abs {max_abs:.3e} > {MAX_ABS_GATE:.0e}");
            assert!(min_cos >= COS_GATE, "{label}: min cosine {min_cos:.7} < {COS_GATE}");
            if seq_q >= 4000 {
                // Second check: 256 evenly spaced rows including the last 32.
                let rows = spaced_rows(seq_q);
                let (m2, c2) = check_rows_on(&format!("{label}/spaced"), &out, &d, N_Q, N_KV, qsp, seq_k, &rows);
                assert!(m2 <= MAX_ABS_GATE, "{label}/spaced: max_abs {m2:.3e} > {MAX_ABS_GATE:.0e}");
                assert!(c2 >= COS_GATE, "{label}/spaced: min cosine {c2:.7} < {COS_GATE}");
            }
        }
    }

    /// Q buffer with NaN rows after the valid rows: output must be finite, canary intact, and
    /// bit-identical to the run with an unpadded Q (the kernel must not read past seq_q rows).
    #[test]
    fn hd128_g8_poisoned_q_padding() {
        let gpu = GpuDevice::init().expect("GPU init");
        for &(label, seq_q, seq_k, qsp) in &[("33_33_0", 33usize, 33usize, 0usize), ("77_4173_4096", 77, 4173, 4096), ("100_100_0", 100, 100, 0)] {
            let d = gen_g8(seq_q, seq_k, N_Q, N_KV, HD);
            let clean = upload(&gpu, &d, seq_q, seq_k, N_Q, N_KV, HD);
            let (rc0, ref_out) = launch(&gpu, &clean, seq_q, seq_k, qsp, N_Q, N_KV, HD, false);
            assert_eq!(rc0, 0, "{label}: clean rc={rc0}");
            let padded = upload_ex(&gpu, &d, seq_q, seq_k, N_Q, N_KV, HD, 64);
            let (rc, out) = launch(&gpu, &padded, seq_q, seq_k, qsp, N_Q, N_KV, HD, false);
            assert_eq!(rc, 0, "{label}: padded rc={rc}");
            let (max_abs, min_cos) = check_rows(&format!("{label}/qpad"), &out, &d, N_Q, N_KV, qsp, seq_q, seq_k);
            assert!(max_abs <= MAX_ABS_GATE && min_cos >= COS_GATE, "{label}: padded-Q output off the oracle");
            let nd = ref_out.iter().zip(&out).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(nd, 0, "{label}: NaN Q padding changed {nd} output elements");
        }
    }

    /// seq_q + q_start_pos > seq_k: the kernel clips the causal limit to seq_k - 1 (the oracle's
    /// `min(qsp + r + 1, seq_k)` visible keys). The model never produces it.
    #[test]
    fn hd128_g8_clip_q_start_beyond_seq_k() {
        let gpu = GpuDevice::init().expect("GPU init");
        let (label, seq_q, seq_k, qsp) = ("clip_64_100_100", 64usize, 100usize, 100usize);
        let d = gen_g8(seq_q, seq_k, N_Q, N_KV, HD);
        let dev = upload(&gpu, &d, seq_q, seq_k, N_Q, N_KV, HD);
        let (rc, out) = launch(&gpu, &dev, seq_q, seq_k, qsp, N_Q, N_KV, HD, false);
        assert_eq!(rc, 0, "{label}: rc={rc}");
        let (max_abs, min_cos) = check_rows(label, &out, &d, N_Q, N_KV, qsp, seq_q, seq_k);
        assert!(max_abs <= MAX_ABS_GATE, "{label}: max_abs {max_abs:.3e} > {MAX_ABS_GATE:.0e}");
        assert!(min_cos >= COS_GATE, "{label}: min cosine {min_cos:.7} < {COS_GATE}");
    }

    /// Other group-8 shapes (n_q/n_kv = 8/1 and 32/4): every row compared, same tolerances.
    #[test]
    fn hd128_g8_other_group8_shapes_all_rows() {
        let gpu = GpuDevice::init().expect("GPU init");
        for &(n_q, n_kv) in &[(8usize, 1usize), (32, 4)] {
            for &(seq_q, seq_k, qsp) in &[(33usize, 33usize, 0usize), (100, 4173, 4073)] {
                let label = format!("g8_{n_q}_{n_kv}_{seq_q}_{seq_k}_{qsp}");
                let d = gen_g8(seq_q, seq_k, n_q, n_kv, HD);
                let dev = upload(&gpu, &d, seq_q, seq_k, n_q, n_kv, HD);
                let (rc, out) = launch(&gpu, &dev, seq_q, seq_k, qsp, n_q, n_kv, HD, false);
                assert_eq!(rc, 0, "{label}: rc={rc}");
                let rows: Vec<usize> = (0..seq_q).collect();
                let (max_abs, min_cos) = check_rows_on(&label, &out, &d, n_q, n_kv, qsp, seq_k, &rows);
                assert!(max_abs <= MAX_ABS_GATE, "{label}: max_abs {max_abs:.3e} > {MAX_ABS_GATE:.0e}");
                assert!(min_cos >= COS_GATE, "{label}: min cosine {min_cos:.7} < {COS_GATE}");
            }
        }
    }

    /// Negative control: dst offset by 64 bytes inside a larger allocation is not 256 B aligned;
    /// the kernel must return rc != 0 and leave the whole allocation untouched. Needs the kernel
    /// alignment check.
    #[test]
    fn hd128_g8_neg_misaligned_dst_rejected() {
        let gpu = GpuDevice::init().expect("GPU init");
        let (seq_q, seq_k) = (64usize, 64usize);
        let d = gen_g8(seq_q, seq_k, N_Q, N_KV, HD);
        let dev = upload(&gpu, &d, seq_q, seq_k, N_Q, N_KV, HD);
        let (rc, full) = launch_raw(&gpu, &dev, seq_q, seq_k, 0, N_Q, N_KV, HD, false, 16);
        assert_ne!(rc, 0, "dst offset by 64 bytes must be rejected");
        assert!(all_nan(&full[..dev.n_out]), "rejected misaligned launch wrote dst");
        assert!(guard_intact(&full, dev.n_out), "rejected misaligned launch wrote the guard");
    }

    /// Positive control for the canary: a launch whose dst starts 256 B (64 floats) into the
    /// allocation overruns the n_out region by 64 floats into the guard; `guard_intact` must
    /// report it (so the canary check in `launch` is not vacuous).
    #[test]
    fn hd128_g8_canary_detects_overrun() {
        let gpu = GpuDevice::init().expect("GPU init");
        let (seq_q, seq_k) = (64usize, 64usize);
        let d = gen_g8(seq_q, seq_k, N_Q, N_KV, HD);
        let dev = upload(&gpu, &d, seq_q, seq_k, N_Q, N_KV, HD);
        let (rc, full) = launch_raw(&gpu, &dev, seq_q, seq_k, 0, N_Q, N_KV, HD, false, 64);
        assert_eq!(rc, 0, "256 B aligned shifted dst must be accepted (rc={rc})");
        assert!(!guard_intact(&full, dev.n_out), "the guard check missed a deliberate 64-float overrun");
    }

    #[test]
    fn hd128_g8_r2r_bit_exact() {
        let gpu = GpuDevice::init().expect("GPU init");
        for &(label, seq_q, seq_k, qsp) in
            &[CASES[2], CASES[7], CASES[10]]
        {
            let d = gen_g8(seq_q, seq_k, N_Q, N_KV, HD);
            let dev = upload(&gpu, &d, seq_q, seq_k, N_Q, N_KV, HD);
            let (rc0, first) = launch(&gpu, &dev, seq_q, seq_k, qsp, N_Q, N_KV, HD, false);
            assert_eq!(rc0, 0, "{label}: rc={rc0}");
            for run in 1..3 {
                let (rc, again) = launch(&gpu, &dev, seq_q, seq_k, qsp, N_Q, N_KV, HD, false);
                assert_eq!(rc, 0, "{label} run {run}: rc={rc}");
                let nd = first.iter().zip(&again).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(nd, 0, "{label} run {run}: {nd} elements differ from run 0");
            }
            println!("  {label}: 3 runs bit-identical");
        }
    }

    /// Group-16 (32/2) non-regression: the same direct entry on the existing 32/2 shape stays
    /// correct (cosine gate of the existing hd128 tests) and run-to-run bit-exact.
    #[test]
    fn hd128_g16_direct_nonregression() {
        let gpu = GpuDevice::init().expect("GPU init");
        for &(label, seq_q, seq_k, qsp) in &[("g16_100_100_0", 100usize, 100usize, 0usize), ("g16_77_4173_4096", 77, 4173, 4096)] {
            let d = gen_g8(seq_q, seq_k, 32, 2, HD);
            let dev = upload(&gpu, &d, seq_q, seq_k, 32, 2, HD);
            let (rc, out) = launch(&gpu, &dev, seq_q, seq_k, qsp, 32, 2, HD, false);
            assert_eq!(rc, 0, "{label}: rc={rc}");
            let (_, min_cos) = check_rows(label, &out, &d, 32, 2, qsp, seq_q, seq_k);
            assert!(min_cos >= COS_GATE, "{label}: min cosine {min_cos:.7} < {COS_GATE}");
            let (rc2, again) = launch(&gpu, &dev, seq_q, seq_k, qsp, 32, 2, HD, false);
            assert_eq!(rc2, 0);
            let nd = out.iter().zip(&again).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(nd, 0, "{label}: G=16 not bit-exact run to run ({nd} differ)");
        }
    }

    fn all_nan(v: &[f32]) -> bool {
        v.iter().all(|x| x.is_nan())
    }

    /// Negative control: group 6 (24/4) is not a supported group; rc != 0 and dst untouched.
    #[test]
    fn hd128_g8_neg_group6_rejected() {
        let gpu = GpuDevice::init().expect("GPU init");
        let (seq_q, seq_k) = (64usize, 64usize);
        let d = gen_g8(seq_q, seq_k, 24, 4, HD);
        let dev = upload(&gpu, &d, seq_q, seq_k, 24, 4, HD);
        let (rc, out) = launch(&gpu, &dev, seq_q, seq_k, 0, 24, 4, HD, false);
        assert_ne!(rc, 0, "group-6 shape must be rejected");
        assert!(all_nan(&out), "rejected group-6 launch wrote dst");
    }

    /// Negative control: dst == q is rejected (the kernel uses dst rows as scratch); Q unchanged.
    #[test]
    fn hd128_g8_neg_dst_aliases_q_rejected() {
        let gpu = GpuDevice::init().expect("GPU init");
        let (seq_q, seq_k) = (64usize, 64usize);
        let d = gen_g8(seq_q, seq_k, N_Q, N_KV, HD);
        let dev = upload(&gpu, &d, seq_q, seq_k, N_Q, N_KV, HD);
        let (rc, q_after) = launch(&gpu, &dev, seq_q, seq_k, 0, N_Q, N_KV, HD, true);
        assert_ne!(rc, 0, "dst == q must be rejected");
        // launch() NaN-fills dev.dst (not q); q must still equal the uploaded Q.
        let same = q_after.iter().zip(&d.q).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "rejected dst==q launch modified Q");
    }

    /// Negative control: head_dim 64 is rejected; dst untouched.
    #[test]
    fn hd128_g8_neg_head_dim64_rejected() {
        let gpu = GpuDevice::init().expect("GPU init");
        let (seq_q, seq_k) = (64usize, 64usize);
        let d = gen_g8(seq_q, seq_k, N_Q, N_KV, HD);
        let dev = upload(&gpu, &d, seq_q, seq_k, N_Q, N_KV, HD);
        let (rc, out) = launch(&gpu, &dev, seq_q, seq_k, 0, N_Q, N_KV, 64, false);
        assert_ne!(rc, 0, "head_dim 64 must be rejected");
        assert!(all_nan(&out), "rejected head_dim-64 launch wrote dst");
    }

    /// Positive control for the oracle gate: a deliberately perturbed output must fail the
    /// 1e-3 max-abs check (so the gate is not vacuous).
    #[test]
    fn hd128_g8_oracle_gate_not_vacuous() {
        let gpu = GpuDevice::init().expect("GPU init");
        let (label, seq_q, seq_k, qsp) = CASES[3];
        let d = gen_g8(seq_q, seq_k, N_Q, N_KV, HD);
        let dev = upload(&gpu, &d, seq_q, seq_k, N_Q, N_KV, HD);
        let (rc, mut out) = launch(&gpu, &dev, seq_q, seq_k, qsp, N_Q, N_KV, HD, false);
        assert_eq!(rc, 0);
        for x in out.iter_mut().take(HD) {
            *x += 6e-3; // the old fp16-accumulate error magnitude
        }
        let (max_abs, _) = check_rows(label, &out, &d, N_Q, N_KV, qsp, seq_q, seq_k);
        assert!(max_abs > MAX_ABS_GATE, "perturbed output still passed the max-abs gate ({max_abs:.3e})");
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
