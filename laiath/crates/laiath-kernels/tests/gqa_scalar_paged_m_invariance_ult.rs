// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Scalar paged bf16-KV GQA (`laiath_gqa_attention_bf16_kv_paged`,
//! `sycl/esimd_attention_int4.cpp:1108`) — kernel ULT.
//!
//! This is the Tier-3 fallback that EVERY SDP call of a GQA-ratio-6 model
//! (Qwen3.8-27B: n_heads=24, n_kv=4, head_dim=256) lands on, because all
//! ESIMD decode tiers hard-gate on `heads_per_kv == 8`.
//!
//! Two contracts under test:
//!
//!   1. **M-invariance / AR-equivalence.** One call with `seq_q = M` must be
//!      BIT-IDENTICAL, row for row, to M calls with `seq_q = 1` (each with
//!      its own `q_start_pos`). This is the lossless spec-decode contract:
//!      a verify of M tokens must reproduce M sequential AR decodes exactly.
//!
//!   2. **SLM bound.** The kernel keeps the whole attention-weight row in
//!      SLM (`INT4_MAX_SEQ_LEN = 16384` floats = 64 KB). `attend_len` past
//!      that bound must be REJECTED with rc != 0 so the caller can fall back
//!      — silently writing past the local_accessor corrupts SLM / faults.
//!
//! Run:
//! ```cmd
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test gqa_scalar_paged_m_invariance_ult -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;

const HEAD_DIM: usize = 256;
const N_Q_HEADS: usize = 24; // Qwen3.8-27B FA shape (GQA ratio 6)
const N_KV_HEADS: usize = 4;
const PAGE_SIZE: usize = 64;

// Deterministic LCG (per-file duplication convention; copied from
// esimd_attention_int4_chunked_ult.rs).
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
}

fn f32_to_bf16(x: f32) -> u16 {
    half::bf16::from_f32(x).to_bits()
}

struct Kv {
    k_bf16: Vec<u16>,
    v_bf16: Vec<u16>,
    block_table: Vec<i32>,
    pool_pos: usize,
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

fn make_kv(n_pos: usize, seed: u64) -> Kv {
    let mut rng_k = Lcg(seed);
    let mut rng_v = Lcg(seed ^ 0x5555_5555);
    let n_blocks = n_pos.div_ceil(PAGE_SIZE);
    let pool_pos = n_blocks * PAGE_SIZE;
    let per_pos = N_KV_HEADS * HEAD_DIM;
    let total = pool_pos * per_pos;
    let mut k = vec![0u16; total];
    let mut v = vec![0u16; total];
    for pos in 0..n_pos {
        for i in 0..per_pos {
            k[pos * per_pos + i] = f32_to_bf16(rng_k.next_f32_normal());
            v[pos * per_pos + i] = f32_to_bf16(rng_v.next_f32_normal());
        }
    }
    let block_table = scramble_block_table(n_blocks, 0xDEAD_BEEF);
    let per_page = PAGE_SIZE * per_pos;
    let mut ks = vec![0u16; total];
    let mut vs = vec![0u16; total];
    for lp in 0..n_blocks {
        let pp = block_table[lp] as usize;
        let s = lp * per_page;
        let d = pp * per_page;
        ks[d..d + per_page].copy_from_slice(&k[s..s + per_page]);
        vs[d..d + per_page].copy_from_slice(&v[s..s + per_page]);
    }
    Kv { k_bf16: ks, v_bf16: vs, block_table, pool_pos }
}

/// One `laiath_gqa_attention_bf16_kv_paged` call. Returns (rc, out).
fn run_scalar(
    gpu: &GpuDevice,
    q_host: &[f32],
    kv: &Kv,
    seq_q: usize,
    q_start_pos: i32,
    scale: f32,
) -> (i32, Vec<f32>) {
    let sz = seq_q * N_Q_HEADS * HEAD_DIM;
    let d_q = gpu.alloc::<f32>(sz).unwrap();
    d_q.copy_from_host(q_host).unwrap();
    let d_k = gpu.alloc::<u16>(kv.k_bf16.len()).unwrap();
    d_k.copy_from_host(&kv.k_bf16).unwrap();
    let d_v = gpu.alloc::<u16>(kv.v_bf16.len()).unwrap();
    d_v.copy_from_host(&kv.v_bf16).unwrap();
    let d_bt = gpu.alloc::<i32>(kv.block_table.len()).unwrap();
    d_bt.copy_from_host(&kv.block_table).unwrap();
    let d_out = gpu.alloc::<f32>(sz).unwrap();

    let rc = unsafe {
        attention::laiath_gqa_attention_bf16_kv_paged(
            d_q.as_ptr(),
            d_out.as_mut_ptr(),
            seq_q as i32,
            kv.pool_pos as i32,
            N_Q_HEADS as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
            scale,
            q_start_pos,
            d_k.as_ptr(),
            d_v.as_ptr(),
            d_bt.as_ptr(),
            PAGE_SIZE as i32,
            0,
            0,
        )
    };
    gpu.sync();
    let mut out = vec![0.0f32; sz];
    if rc == 0 {
        d_out.copy_to_host(&mut out).unwrap();
    }
    (rc, out)
}

/// Contract 1: `seq_q = M` must be bit-identical, row for row, to M calls
/// with `seq_q = 1`.
#[test]
fn scalar_paged_sdp_is_m_invariant() {
    let gpu = GpuDevice::init().expect("GPU init");
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let pos_start = 2048i32;
    let m_max = 8usize;
    let row = N_Q_HEADS * HEAD_DIM;

    let kv = make_kv(pos_start as usize + m_max, 0x1234_5678);
    let mut rng = Lcg(0xABCD_0001);
    let q: Vec<f32> = (0..m_max * row).map(|_| rng.next_f32_normal()).collect();

    // AR reference: M independent seq_q=1 calls.
    let mut ar = vec![0.0f32; m_max * row];
    for i in 0..m_max {
        let (rc, o) = run_scalar(&gpu, &q[i * row..(i + 1) * row], &kv, 1, pos_start + i as i32, scale);
        assert_eq!(rc, 0, "seq_q=1 call {i} rc={rc}");
        ar[i * row..(i + 1) * row].copy_from_slice(&o);
    }

    let mut fail = false;
    for m in [2usize, 3, 4, 5, 6, 7, 8] {
        let (rc, o) = run_scalar(&gpu, &q[..m * row], &kv, m, pos_start, scale);
        assert_eq!(rc, 0, "seq_q={m} rc={rc}");
        for i in 0..m {
            let a = &ar[i * row..(i + 1) * row];
            let b = &o[i * row..(i + 1) * row];
            let mut max_abs = 0.0f32;
            let mut n_bitdiff = 0usize;
            for (x, y) in a.iter().zip(b.iter()) {
                let d = (x - y).abs();
                if d > max_abs { max_abs = d; }
                if x.to_bits() != y.to_bits() { n_bitdiff += 1; }
            }
            println!("  M={m} row{i}: vs AR(seq_q=1) max_abs={max_abs:.6e} bitdiff={n_bitdiff}/{row}");
            if n_bitdiff != 0 { fail = true; }
        }
    }
    assert!(!fail, "scalar paged SDP is NOT M-invariant (see per-row bitdiff above)");
}

/// Contract 2: `attend_len` past the 16384-entry SLM attention-weight array
/// must be rejected (rc != 0), not silently written out of bounds.
#[test]
fn scalar_paged_sdp_rejects_attend_len_over_slm_bound() {
    let gpu = GpuDevice::init().expect("GPU init");
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let row = N_Q_HEADS * HEAD_DIM;

    // In-bound control: attend_len = 16384 exactly (largest legal).
    let ok_pos = 16383i32;
    let kv_ok = make_kv(ok_pos as usize + 1, 0x2222);
    let mut rng = Lcg(0xABCD_0002);
    let q: Vec<f32> = (0..row).map(|_| rng.next_f32_normal()).collect();
    let (rc_ok, _) = run_scalar(&gpu, &q, &kv_ok, 1, ok_pos, scale);
    assert_eq!(rc_ok, 0, "attend_len=16384 must be ACCEPTED, got rc={rc_ok}");

    // Out-of-bound: attend_len = 16385.
    let bad_pos = 16384i32;
    let kv_bad = make_kv(bad_pos as usize + 1, 0x3333);
    let (rc_bad, _) = run_scalar(&gpu, &q, &kv_bad, 1, bad_pos, scale);
    assert_ne!(
        rc_bad, 0,
        "attend_len=16385 exceeds INT4_MAX_SEQ_LEN=16384 and MUST be rejected \
         with rc!=0 (else the kernel writes past its 64 KB SLM allocation)");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
