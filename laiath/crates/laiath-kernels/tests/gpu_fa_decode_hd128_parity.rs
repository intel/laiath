// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! HD=128 FA-decode ESIMD fast-path correctness harness — MiniCPM5 llama FA
//! (`n_q_heads=16`, `n_kv_heads=2`, `head_dim=128`, GQA ratio 8, page 64).
//!
//! Validates the HD=128 dispatch rows added to
//! `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged`
//! (`sdp_decode_multiq_v2_lgrf.cpp`, task 11-25-minicpm5-2b-enable-s1-quality
//! K2, design `.laiath/tasks/11-25-minicpm5-2b-enable-s1-quality/kernel-k2-design.md`).
//!
//! Gates:
//!   1. cosine similarity >= 0.9999 and max |err| <= 2e-3 against a CPU f64
//!      oracle (exact softmax over the bf16-decoded K/V) for single-session
//!      AR decode (seq_q=1, qhpt=2) at attend_len values on every page
//!      boundary class and in every CS bucket up to 131072 (the model's
//!      context_length). The GPU scalar oracle is not used: it rejects
//!      attend_len > 16384.
//!   2. rc==0 from the fast entry on every case (positive proof that the
//!      HD=128 rows are engaged, not a fallback).
//!   3. Declines: HD=128 with seq_q=2 and with a cs that has no dispatch row
//!      return rc=1 (no launch), never a wrong-HD phase2.
//!
//! R2R determinism: `r2r_hd128_fa_decode_multiq_v2_lgrf_paged` in
//! `gpu_r2r_determinism_test.rs`.
//!
//! Run:
//! ```sh
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test gpu_fa_decode_hd128_parity -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;

const HEAD_DIM: usize = 128;
const N_Q_HEADS: usize = 16;
const N_KV_HEADS: usize = 2;
const PAGE_SIZE: usize = 64;
const QHPT: i32 = 2;

const COSSIM_GATE: f64 = 0.9999;
const MAX_ABS_GATE: f64 = 2e-3;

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
        (z * 0.5) as f32
    }
}

fn f32_to_bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}
fn bf16_to_f64(b: u16) -> f64 {
    f32::from_bits((b as u32) << 16) as f64
}

/// CS ladder: the Rust `v2_lgrf_decode_cs` buckets
/// (`laiath-engine-base/src/model/layers/attention_qwen.rs`) for attend_len <= 131072.
fn cs_for_attend_len(attend_len: i32) -> i32 {
    if attend_len <= 4096 {
        128
    } else if attend_len <= 8192 {
        256
    } else if attend_len <= 24000 {
        512
    } else if attend_len <= 48000 {
        1024
    } else {
        2048
    }
}

/// Paged pool: logical K/V rows [pos][kv_head][hd] scattered to pool blocks by
/// a scrambled block table, plus the logical copy the oracle reads.
struct Kv {
    k_pool: Vec<u16>,
    v_pool: Vec<u16>,
    block_table: Vec<i32>,
    k_log: Vec<u16>,
    v_log: Vec<u16>,
    pool_pos: usize,
}

fn make_kv(n_pos: usize, seed: u64) -> Kv {
    let mut rng_k = Lcg(seed);
    let mut rng_v = Lcg(seed ^ 0x5555_5555);
    let n_blocks = n_pos.div_ceil(PAGE_SIZE);
    let pool_pos = n_blocks * PAGE_SIZE;
    let per_pos = N_KV_HEADS * HEAD_DIM;
    let total = pool_pos * per_pos;
    let mut k = vec![0u16; total];
    let mut v = vec![0u16; total];
    for i in 0..n_pos * per_pos {
        k[i] = f32_to_bf16(rng_k.next_f32_normal());
        v[i] = f32_to_bf16(rng_v.next_f32_normal());
    }
    // Poison the unused tail of the last page: a kernel that reads past
    // attend_len would pick these up and fail the oracle compare.
    for i in n_pos * per_pos..total {
        k[i] = f32_to_bf16(1.0e4);
        v[i] = f32_to_bf16(1.0e4);
    }
    let mut rng = Lcg(seed ^ 0xDEAD_BEEF);
    let mut bt: Vec<i32> = (0..n_blocks as i32).collect();
    for i in (1..n_blocks).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        bt.swap(i, j);
    }
    let per_page = PAGE_SIZE * per_pos;
    let mut ks = vec![0u16; total];
    let mut vs = vec![0u16; total];
    for lp in 0..n_blocks {
        let pp = bt[lp] as usize;
        ks[pp * per_page..(pp + 1) * per_page].copy_from_slice(&k[lp * per_page..(lp + 1) * per_page]);
        vs[pp * per_page..(pp + 1) * per_page].copy_from_slice(&v[lp * per_page..(lp + 1) * per_page]);
    }
    Kv { k_pool: ks, v_pool: vs, block_table: bt, k_log: k, v_log: v, pool_pos }
}

/// Exact softmax attention in f64 over positions [0, attend_len).
fn cpu_oracle(q: &[f32], kv: &Kv, attend_len: usize, scale: f64) -> Vec<f64> {
    let heads_per_kv = N_Q_HEADS / N_KV_HEADS;
    let per_pos = N_KV_HEADS * HEAD_DIM;
    let mut out = vec![0f64; N_Q_HEADS * HEAD_DIM];
    let mut scores = vec![0f64; attend_len];
    for qh in 0..N_Q_HEADS {
        let kvh = qh / heads_per_kv;
        let qv = &q[qh * HEAD_DIM..(qh + 1) * HEAD_DIM];
        let mut mx = f64::NEG_INFINITY;
        for (t, s) in scores.iter_mut().enumerate() {
            let base = t * per_pos + kvh * HEAD_DIM;
            let mut d = 0f64;
            for c in 0..HEAD_DIM {
                d += qv[c] as f64 * bf16_to_f64(kv.k_log[base + c]);
            }
            *s = d * scale;
            if *s > mx {
                mx = *s;
            }
        }
        let mut sum = 0f64;
        let o = &mut out[qh * HEAD_DIM..(qh + 1) * HEAD_DIM];
        for (t, s) in scores.iter().enumerate() {
            let w = (s - mx).exp();
            sum += w;
            let base = t * per_pos + kvh * HEAD_DIM;
            for c in 0..HEAD_DIM {
                o[c] += w * bf16_to_f64(kv.v_log[base + c]);
            }
        }
        for x in o.iter_mut() {
            *x /= sum;
        }
    }
    out
}

/// One fast-entry call. Returns (rc, output).
fn run_fast(gpu: &GpuDevice, q: &[f32], kv: &Kv, seq_q: usize, pos_start: i32, scale: f32, qhpt: i32, cs: i32) -> (i32, Vec<f32>) {
    let sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let d_q = gpu.alloc::<f32>(sz).unwrap();
    d_q.copy_from_host(q).unwrap();
    let d_k = gpu.alloc::<u16>(kv.k_pool.len()).unwrap();
    d_k.copy_from_host(&kv.k_pool).unwrap();
    let d_v = gpu.alloc::<u16>(kv.v_pool.len()).unwrap();
    d_v.copy_from_host(&kv.v_pool).unwrap();
    let d_bt = gpu.alloc::<i32>(kv.block_table.len()).unwrap();
    d_bt.copy_from_host(&kv.block_table).unwrap();
    let d_out = gpu.alloc::<f32>(sz).unwrap();
    // part_* sized for the 64-chunk launch ceiling, as the engine scratch is.
    let part_slots = 64 * seq_q * N_Q_HEADS;
    let d_po = gpu.alloc::<f32>(part_slots * HEAD_DIM).unwrap();
    let d_pm = gpu.alloc::<f32>(part_slots).unwrap();
    let d_pl = gpu.alloc::<f32>(part_slots).unwrap();
    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
            d_q.as_ptr(), d_out.as_mut_ptr(),
            d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
            seq_q as i32, kv.pool_pos as i32,
            N_Q_HEADS as i32, N_KV_HEADS as i32, HEAD_DIM as i32,
            scale, pos_start, qhpt, cs, cs,
            d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), PAGE_SIZE as i32, 0, 0,
        )
    };
    gpu.sync();
    let mut out = vec![0f32; sz];
    d_out.copy_to_host(&mut out).unwrap();
    (rc, out)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hd128_fa_decode_vs_cpu_oracle() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    // Page-boundary classes (1, 63, 64, 65, 128, 129) and each CS bucket's
    // edges, up to the model's context_length 131072 (= 64 chunks x 2048).
    let lens: [usize; 15] = [1, 63, 64, 65, 128, 129, 4096, 4097, 8192, 8193, 24001, 48000, 48001, 100_003, 131_072];
    for &attend_len in &lens {
        // Each pool covers exactly attend_len positions so the poisoned tail
        // of the last page is live.
        let kv = make_kv(attend_len, 0x1234_5678 ^ attend_len as u64);
        let mut rng = Lcg(0xABCD_1000 ^ attend_len as u64);
        let q: Vec<f32> = (0..N_Q_HEADS * HEAD_DIM).map(|_| rng.next_f32_normal()).collect();
        let pos_start = attend_len as i32 - 1;
        let cs = cs_for_attend_len(attend_len as i32);
        let (rc, got) = run_fast(&gpu, &q, &kv, 1, pos_start, scale, QHPT, cs);
        assert_eq!(rc, 0, "HD=128 fast entry declined attend_len={attend_len} cs={cs} (rc={rc})");
        let want = cpu_oracle(&q, &kv, attend_len, scale as f64);
        let (mut dot, mut na, mut nb, mut max_abs) = (0f64, 0f64, 0f64, 0f64);
        for (g, w) in got.iter().zip(want.iter()) {
            let g = *g as f64;
            assert!(g.is_finite(), "non-finite output at attend_len={attend_len}");
            dot += g * w;
            na += g * g;
            nb += w * w;
            max_abs = max_abs.max((g - w).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
        println!("[hd128] attend_len={attend_len} cs={cs} chunks={} cossim={cos:.7} max_abs={max_abs:.3e} rc=0 tier=v2_lgrf",
                 (attend_len as i32 + cs - 1) / cs);
        assert!(cos >= COSSIM_GATE, "attend_len={attend_len}: cossim {cos:.7} < {COSSIM_GATE}");
        assert!(max_abs <= MAX_ABS_GATE, "attend_len={attend_len}: max_abs {max_abs:.3e} > {MAX_ABS_GATE}");
    }
    println!("*** PASS (HD=128 FA decode v2_lgrf vs CPU f64 oracle, up to 131072) ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hd128_fa_decode_declines_unlisted_shapes() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let kv = make_kv(256, 0x77);
    let q: Vec<f32> = vec![0.01; 2 * N_Q_HEADS * HEAD_DIM];
    // seq_q=2 at HD=128: no row, no phase2 instance -> rc=1.
    let (rc, _) = run_fast(&gpu, &q, &kv, 2, 254, scale, 4, 128);
    assert_eq!(rc, 1, "HD=128 seq_q=2 must be declined (rc={rc})");
    // cs=64 has no HD=128 row -> rc=1.
    let (rc, _) = run_fast(&gpu, &q[..N_Q_HEADS * HEAD_DIM], &kv, 1, 255, scale, QHPT, 64);
    assert_eq!(rc, 1, "HD=128 cs=64 must be declined (rc={rc})");
    // qhpt=4 has no HD=128 row -> rc=1.
    let (rc, _) = run_fast(&gpu, &q[..N_Q_HEADS * HEAD_DIM], &kv, 1, 255, scale, 4, 128);
    assert_eq!(rc, 1, "HD=128 qhpt=4 must be declined (rc={rc})");
    println!("*** PASS (HD=128 declines unlisted shapes) ***");
}

/// `laiath_rope_neox` at the MiniCPM5 shape (16 Q heads, head_dim 128,
/// n_rot 128, theta 5e6): rc==0 and match with a CPU f64 NEOX reference
/// (pairs (i, i + n_rot/2), freq = pos * theta^(-2i/n_rot)).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="model-agnostic", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn hd128_rope_neox_nrot128() {
    use laiath_kernels::elementwise;
    let gpu = GpuDevice::init().expect("GPU init failed");
    let (n_tokens, n_heads, head_dim, n_rot) = (4usize, N_Q_HEADS, HEAD_DIM, HEAD_DIM);
    let theta = 5_000_000.0f32;
    let positions: Vec<i32> = vec![0, 1, 4097, 131_071];
    let n = n_tokens * n_heads * head_dim;
    let mut rng = Lcg(0x0517);
    let x: Vec<f32> = (0..n).map(|_| rng.next_f32_normal()).collect();
    let half = n_rot / 2;
    let mut want = x.iter().map(|v| *v as f64).collect::<Vec<f64>>();
    for t in 0..n_tokens {
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..half {
                let f = positions[t] as f64 * (theta as f64).powf(-2.0 * i as f64 / n_rot as f64);
                let (x0, x1) = (x[base + i] as f64, x[base + i + half] as f64);
                want[base + i] = x0 * f.cos() - x1 * f.sin();
                want[base + i + half] = x0 * f.sin() + x1 * f.cos();
            }
        }
    }
    let d_x = gpu.alloc::<f32>(n).unwrap();
    d_x.copy_from_host(&x).unwrap();
    let d_dst = gpu.alloc::<f32>(n).unwrap();
    d_dst.copy_from_host(&vec![0.0f32; n]).unwrap();
    let d_pos = gpu.alloc::<i32>(n_tokens).unwrap();
    d_pos.copy_from_host(&positions).unwrap();
    let rc = unsafe {
        elementwise::laiath_rope_neox(
            d_x.as_ptr(), d_dst.as_mut_ptr(), d_pos.as_ptr(),
            n_tokens as i32, n_heads as i32, head_dim as i32, n_rot as i32, theta,
        )
    };
    gpu.sync();
    assert_eq!(rc, 0, "laiath_rope_neox head_dim=128 n_rot=128 rc={rc}");
    let mut got = vec![0f32; n];
    d_dst.copy_to_host(&mut got).unwrap();
    // f32 sin/cos of pos*freq up to 131071 rad: absolute tolerance 2e-2
    // (argument rounding at |arg| ~1.3e5 is ~8e-3 rad).
    let max_abs = got.iter().zip(want.iter()).map(|(g, w)| (*g as f64 - w).abs()).fold(0f64, f64::max);
    println!("[rope] head_dim=128 n_rot=128 theta=5e6 rc={rc} max_abs={max_abs:.3e}");
    assert!(max_abs <= 2e-2, "rope max_abs {max_abs:.3e}");
    println!("*** PASS (laiath_rope_neox head_dim=128 n_rot=128) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
