// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! MiniCPM5 FA-decode ESIMD fast-path correctness harness
//! (`n_q_heads=32`, `n_kv_heads=2`, `head_dim=128`, GQA ratio 16).
//!
//! Validates the ratio-16 HEADQ=32 / HD=128 dispatch rows (and the HD=128
//! phase-2 instances) of
//! `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged`
//! (`sdp_decode_multiq_v2_lgrf.cpp`), task 11-24-minicpm5-15b-a25b-enable-s1-quality K3.
//! Derived from `gpu_fa_decode_gqa6_parity.rs` (per-file duplication convention).
//!
//! Gates:
//!   1. cossim >= 0.9999 vs the scalar Tier-3 oracle
//!      `laiath_gqa_attention_bf16_kv_paged`, seq_k {1024, 8192, 16384} x
//!      seq_q {1,2,3,4} (oracle self-rejects above 16384).
//!   2. Bit-exact seq_q parity (MTP lossless-verify contract).
//!   3. cs=4096 top tier: cossim >= 0.9999 of the cs=4096 decomposition vs the
//!      cs=2048 decomposition at seq_k 131072 (both admitted at chunk_num<=64),
//!      plus an rc==0 / finite check at the 262144 ceiling edge.
//!
//! Run:
//! ```cmd
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test gpu_fa_decode_minicpm5_parity -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;

const HEAD_DIM: usize = 128;
const N_Q_HEADS: usize = 32; // MiniCPM5 FA shape (GQA ratio 16)
const N_KV_HEADS: usize = 2;
const PAGE_SIZE: usize = 64;

// Hard cossim gate. Adopted verbatim from `gpu_turboquant_paged_sdp_ult.rs:610`
// per design doc §9 gate 1 — do not invent a different threshold.
const COSSIM_GATE: f32 = 0.9999;

// Deterministic LCG (per-file duplication convention; copied from
// `gqa_scalar_paged_m_invariance_ult.rs`).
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

fn cossim(a: &[f32], b: &[f32]) -> f32 {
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
    (dot / denom) as f32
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

// Build a paged bf16 K/V pool covering `n_pos` logical positions with a
// scrambled (non-identity) block table, mirroring
// `gqa_scalar_paged_m_invariance_ult.rs::make_kv` so both harnesses exercise
// the same paged-KV realism for the (32, 2, 128) shape.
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
    let block_table = scramble_block_table(n_blocks, seed ^ 0xDEAD_BEEF);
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

// Production qhpt mapping — incumbent HD=256 mapping, verbatim from
// `attention_qwen.rs:1606`. Ratio-16 falls through the same `else` arm
// (design doc §4/§11 item 6): do not invent a different mapping here.
fn qhpt_for_seq_q(seq_q: usize) -> i32 {
    match seq_q {
        1 => 2,
        2 => 4,
        3 => 6,
        4 => 4,
        _ => unreachable!("decode seq_q out of range [1,4]: {seq_q}"),
    }
}

// CS ladder — copied verbatim from `attention_qwen.rs:1567-1571` (design doc
// §11 item 5: do not change the CS ladder). Depends only on `attend_len`.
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

/// One `laiath_gqa_attention_bf16_kv_paged` (scalar Tier-3 oracle) call.
/// Asserts the oracle's own rc==0 — this harness never calls it above 16K,
/// so a non-zero rc here would mean the oracle silently self-rejected the
/// shape (design doc §0/§9), which must never be mistaken for a pass.
fn run_oracle(
    gpu: &GpuDevice,
    q_host: &[f32],
    kv: &Kv,
    seq_q: usize,
    pos_start: i32,
    scale: f32,
) -> Vec<f32> {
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
            pos_start,
            d_k.as_ptr(),
            d_v.as_ptr(),
            d_bt.as_ptr(),
            PAGE_SIZE as i32,
            0,
            0,
        )
    };
    gpu.sync();
    assert_eq!(
        rc, 0,
        "oracle laiath_gqa_attention_bf16_kv_paged rejected the shape (rc={rc}, \
         seq_q={seq_q} pos_start={pos_start}); this harness must never compare \
         against a silently-rejected oracle"
    );
    let mut out = vec![0f32; sz];
    d_out.copy_to_host(&mut out).unwrap();
    out
}

/// One `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged`
/// (ratio-16 MiniCPM5 ESIMD fast-path rows) call.
fn run_new_kernel(
    gpu: &GpuDevice,
    q_host: &[f32],
    kv: &Kv,
    seq_q: usize,
    pos_start: i32,
    scale: f32,
    qhpt: i32,
    cs: i32,
) -> Vec<f32> {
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

    let attend_len = pos_start + seq_q as i32;
    let chunk_num = ((attend_len + cs - 1) / cs) as usize;
    assert!(chunk_num <= 64, "chunk_num={chunk_num} > 64 — out of dispatch table");
    let part_out_sz = chunk_num * seq_q * N_Q_HEADS * HEAD_DIM;
    let part_scalar_sz = chunk_num * seq_q * N_Q_HEADS;
    let d_part_out = gpu.alloc::<f32>(part_out_sz).unwrap();
    let d_part_max = gpu.alloc::<f32>(part_scalar_sz).unwrap();
    let d_part_lse = gpu.alloc::<f32>(part_scalar_sz).unwrap();

    let rc = unsafe {
        attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
            d_q.as_ptr(),
            d_out.as_mut_ptr(),
            d_part_out.as_mut_ptr(),
            d_part_max.as_mut_ptr(),
            d_part_lse.as_mut_ptr(),
            seq_q as i32,
            kv.pool_pos as i32,
            N_Q_HEADS as i32,
            N_KV_HEADS as i32,
            HEAD_DIM as i32,
            scale,
            pos_start,
            qhpt,
            cs,
            cs,
            d_k.as_ptr(),
            d_v.as_ptr(),
            d_bt.as_ptr(),
            PAGE_SIZE as i32,
            0,
            0,
        )
    };
    gpu.sync();
    assert_eq!(
        rc, 0,
        "MiniCPM5 v2 LGRF decode rc={rc} (seq_q={seq_q} pos_start={pos_start} qhpt={qhpt} cs={cs})"
    );
    let mut out = vec![0f32; sz];
    d_out.copy_to_host(&mut out).unwrap();
    out
}

// ============================================================================
// Gate 1: cosine-similarity vs scalar oracle.
// ============================================================================

#[test]
fn minicpm5_fa_decode_cossim_vs_scalar_oracle() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    // seq_k ∈ {1024, 8192, 16384} — capped at 16384 (design doc §0/§9/§12):
    // the scalar oracle self-rejects above INT4_MAX_SEQ_LEN=16384, so a
    // 32768 case is deliberately NOT included here.
    for &seq_k in &[1024usize, 8192, 16384] {
        for &seq_q in &[1usize, 2, 3, 4] {
            let pos_start = (seq_k - seq_q) as i32;
            let attend_len = pos_start + seq_q as i32;
            let qhpt = qhpt_for_seq_q(seq_q);
            let cs = cs_for_attend_len(attend_len);
            println!(
                "\n[cossim] seq_k={seq_k} seq_q={seq_q} qhpt={qhpt} cs={cs} pos_start={pos_start}"
            );

            let kv = make_kv(seq_k, 0x1234_5678 ^ (seq_k as u64) ^ ((seq_q as u64) << 32));
            let mut rng = Lcg(0xABCD_1000 ^ (seq_k as u64) ^ ((seq_q as u64) << 16));
            let q_host: Vec<f32> = (0..seq_q * N_Q_HEADS * HEAD_DIM)
                .map(|_| rng.next_f32_normal())
                .collect();

            let oracle_out = run_oracle(&gpu, &q_host, &kv, seq_q, pos_start, scale);
            let new_out = run_new_kernel(&gpu, &q_host, &kv, seq_q, pos_start, scale, qhpt, cs);

            let nan_new = new_out.iter().filter(|x| x.is_nan() || x.is_infinite()).count();
            assert_eq!(
                nan_new, 0,
                "new kernel output has {nan_new} NaN/Inf (seq_k={seq_k} seq_q={seq_q})"
            );

            let cs_val = cossim(&oracle_out, &new_out);
            println!("  cossim={cs_val:.6}");
            assert!(
                cs_val >= COSSIM_GATE,
                "seq_k={seq_k} seq_q={seq_q} qhpt={qhpt} cs={cs}: cossim {cs_val:.6} < gate {COSSIM_GATE}"
            );
        }
    }
    println!("*** PASS (MiniCPM5 cossim vs scalar oracle, seq_k<=16384) ***");
}

// ============================================================================
// Gate 2: bit-exact seq_q parity (MTP lossless-verify contract) — NEW kernel.
// ============================================================================

#[test]
fn minicpm5_fa_decode_seq_q_bitexact_parity() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let row = N_Q_HEADS * HEAD_DIM;

    // Fixed pos_start deep enough to be realistic, chosen so attend_len for
    // every AR row (pos_start+1 .. pos_start+m_max) and the M-call
    // (pos_start+m_max) all stay in the SAME cs ladder bucket
    // (attend_len <= 4096 -> cs=128), matching the design doc's "fixed
    // pos_start and CS bucket" requirement (§9 gate 2 / §12).
    let pos_start = 2048i32;
    let m_max = 4usize;
    assert_eq!(cs_for_attend_len(pos_start + 1), cs_for_attend_len(pos_start + m_max as i32));

    let kv = make_kv(pos_start as usize + m_max, 0xFEED_BEEF);
    let mut rng = Lcg(0xAAAA_5555);
    let q: Vec<f32> = (0..m_max * row).map(|_| rng.next_f32_normal()).collect();

    // AR reference: m_max independent seq_q=1 calls, each with its own
    // pos_start+i.
    let mut ar = vec![0.0f32; m_max * row];
    for i in 0..m_max {
        let this_pos_start = pos_start + i as i32;
        let cs = cs_for_attend_len(this_pos_start + 1);
        let out = run_new_kernel(
            &gpu,
            &q[i * row..(i + 1) * row],
            &kv,
            1,
            this_pos_start,
            scale,
            qhpt_for_seq_q(1),
            cs,
        );
        ar[i * row..(i + 1) * row].copy_from_slice(&out);
    }

    let mut fail = false;
    for m in 2..=m_max {
        let cs = cs_for_attend_len(pos_start + m as i32);
        let out = run_new_kernel(
            &gpu,
            &q[..m * row],
            &kv,
            m,
            pos_start,
            scale,
            qhpt_for_seq_q(m),
            cs,
        );
        for i in 0..m {
            let a = &ar[i * row..(i + 1) * row];
            let b = &out[i * row..(i + 1) * row];
            let mut n_bitdiff = 0usize;
            let mut first_diff: Option<usize> = None;
            for (j, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                if x.to_bits() != y.to_bits() {
                    n_bitdiff += 1;
                    if first_diff.is_none() {
                        first_diff = Some(j);
                    }
                }
            }
            println!("  M={m} row{i}: bitdiff={n_bitdiff}/{row}");
            if n_bitdiff != 0 {
                fail = true;
                let j = first_diff.unwrap();
                println!(
                    "    first diff at [{j}]: AR=0x{:08x} ({}) M-call=0x{:08x} ({})",
                    a[j].to_bits(),
                    a[j],
                    b[j].to_bits(),
                    b[j],
                );
            }
        }
    }
    assert!(
        !fail,
        "MiniCPM5 v2 LGRF decode is NOT seq_q bit-exact (MTP lossless-verify contract broken) \
         — see per-row bitdiff above"
    );
    println!("*** PASS (MiniCPM5 seq_q bit-exact parity) ***");
}


// ============================================================================
// Gate 3: cs=4096 top tier (64 x 4096 = 262144 ceiling).
// ============================================================================

#[test]
fn minicpm5_fa_decode_cs4096_tier() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    // (a) cs=4096 vs cs=2048 at seq_k=131072: both decompositions valid
    // (chunk_num 32 vs 64); only the chunk split differs.
    let seq_k = 131072usize;
    for &seq_q in &[1usize, 2, 3, 4] {
        let pos_start = (seq_k - seq_q) as i32;
        let qhpt = qhpt_for_seq_q(seq_q);
        let kv = make_kv(seq_k, 0x4096_0000 ^ (seq_q as u64));
        let mut rng = Lcg(0x4096_1000 ^ (seq_q as u64));
        let q_host: Vec<f32> = (0..seq_q * N_Q_HEADS * HEAD_DIM)
            .map(|_| rng.next_f32_normal())
            .collect();
        let a = run_new_kernel(&gpu, &q_host, &kv, seq_q, pos_start, scale, qhpt, 2048);
        let b = run_new_kernel(&gpu, &q_host, &kv, seq_q, pos_start, scale, qhpt, 4096);
        assert!(b.iter().all(|x| x.is_finite()), "cs=4096 output non-finite (seq_q={seq_q})");
        let c = cossim(&a, &b);
        println!("[cs4096] seq_k={seq_k} seq_q={seq_q} cossim(cs2048,cs4096)={c:.7}");
        assert!(c >= COSSIM_GATE, "seq_q={seq_q}: cs4096 vs cs2048 cossim {c:.6} < {COSSIM_GATE}");
    }

    // (b) ceiling edge: attend_len = 262144 -> chunk_num = 64 at cs=4096.
    let seq_k = 262144usize;
    let kv = make_kv(seq_k, 0x4096_2000);
    for &seq_q in &[1usize, 4] {
        let pos_start = (seq_k - seq_q) as i32;
        let mut rng = Lcg(0x4096_3000 ^ (seq_q as u64));
        let q_host: Vec<f32> = (0..seq_q * N_Q_HEADS * HEAD_DIM)
            .map(|_| rng.next_f32_normal())
            .collect();
        let out = run_new_kernel(&gpu, &q_host, &kv, seq_q, pos_start, scale, qhpt_for_seq_q(seq_q), 4096);
        assert!(out.iter().all(|x| x.is_finite()), "262144 edge output non-finite (seq_q={seq_q})");
        println!("[cs4096] seq_k=262144 seq_q={seq_q}: rc=0, finite");
    }
    println!("*** PASS (MiniCPM5 cs=4096 tier) ***");
}

// ============================================================================
// WP-R5-S1: MiniCPM5-2B (16 q / 2 kv / HD 128) decode SDP, cs=128 fast row
// (`submit_mq_fast_phase1<128,16,2,1,QHPT=4,NSPLIT=8,CS=128,TB=4>`).
// REORDER numerics: checked against a CPU f32 oracle (softmax in f64, bf16 K/V
// widened) on the E0 inputs and on peaked / empty-split inputs; the row
// selection is proven by to_bits difference against the E0 base fixtures.
// ============================================================================

#[path = "fixtures/r5_base_reader.rs"]
mod r5_base;

mod s1 {
    use super::r5_base::{self, SdpInputs, HEAD_DIM as HD, N_KV_HEADS as HKV, N_Q_HEADS as HQ, PAGE_SIZE as PAGE};
    use laiath_kernels::attention;
    use laiath_kernels::gpu::GpuDevice;

    pub const REL_FLOOR: f64 = 1e-5;
    pub const ABS_CAP: f64 = 1e-6;
    pub const ABS_CAP_OUT_LE: f64 = 0.3;

    /// CPU oracle: f64 softmax over bf16-widened K/V. Returns (dst[16*128], max score span over q heads).
    pub fn oracle(inp: &SdpInputs) -> (Vec<f32>, f64) {
        let scale = 1.0f64 / (HD as f64).sqrt();
        let gqa = HQ / HKV;
        let al = inp.attend_len;
        let mut out = vec![0f32; HQ * HD];
        let mut span = 0f64;
        for h in 0..HQ {
            let g = h / gqa;
            let qh = &inp.q[h * HD..(h + 1) * HD];
            let row_of = |t: usize| (inp.block_table[t / PAGE] as usize * PAGE + t % PAGE) * HKV + g;
            let mut s = vec![0f64; al];
            for t in 0..al {
                let kb = &inp.k[row_of(t) * HD..(row_of(t) + 1) * HD];
                let mut a = 0f64;
                for d in 0..HD {
                    a += qh[d] as f64 * half::bf16::from_bits(kb[d]).to_f64();
                }
                s[t] = a * scale;
            }
            let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mn = s.iter().cloned().fold(f64::INFINITY, f64::min);
            span = span.max(mx - mn);
            let mut acc = vec![0f64; HD];
            let mut den = 0f64;
            for t in 0..al {
                let w = (s[t] - mx).exp();
                den += w;
                let vb = &inp.v[row_of(t) * HD..(row_of(t) + 1) * HD];
                for d in 0..HD {
                    acc[d] += w * half::bf16::from_bits(vb[d]).to_f64();
                }
            }
            for d in 0..HD {
                out[h * HD + d] = (acc[d] / den) as f32;
            }
        }
        (out, span)
    }

    /// err = max over dst of |d| / (|ref| + 1e-3 * row_rms), row = one q head.
    pub fn err(got: &[f32], refv: &[f32]) -> f64 {
        assert_eq!(got.len(), refv.len());
        let mut m = 0f64;
        for r in 0..HQ {
            let rr = &refv[r * HD..(r + 1) * HD];
            let rms = (rr.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / HD as f64).sqrt();
            for d in 0..HD {
                let e = (got[r * HD + d] as f64 - rr[d] as f64).abs() / (rr[d].abs() as f64 + 1e-3 * rms);
                m = m.max(e);
            }
        }
        m
    }

    pub fn finite(v: &[f32]) -> bool {
        v.iter().all(|x| x.is_finite())
    }

    /// absolute cap: |d| <= 1e-6 on outputs with |ref| <= 0.3.
    pub fn abs_cap_ok(got: &[f32], refv: &[f32]) -> bool {
        got.iter().zip(refv).all(|(g, r)| (r.abs() as f64) > ABS_CAP_OUT_LE || ((*g - *r).abs() as f64) <= ABS_CAP)
    }

    pub fn rel_ok(err_new: f64, err_old: Option<f64>) -> bool {
        let bound = match err_old {
            Some(o) => (2.0 * o).max(REL_FLOOR),
            None => REL_FLOOR,
        };
        err_new <= bound
    }

    /// Peaked input: all 8 q heads of a kv head share one q row; the LAST token's K of each kv head is 1000 x that
    /// q row so its score dominates (span >= 30). The last token is in the last non-empty token split.
    pub fn peaked_inputs(al: usize) -> SdpInputs {
        let mut inp = r5_base::sdp_inputs(al);
        let gqa = HQ / HKV;
        for g in 0..HKV {
            let base: Vec<f32> = inp.q[(g * gqa) * HD..(g * gqa + 1) * HD].to_vec();
            for h in g * gqa..(g + 1) * gqa {
                inp.q[h * HD..(h + 1) * HD].copy_from_slice(&base);
            }
            let t = al - 1;
            let row = (inp.block_table[t / PAGE] as usize * PAGE + t % PAGE) * HKV + g;
            for d in 0..HD {
                inp.k[row * HD + d] = half::bf16::from_f32(1000.0 * base[d]).to_bits();
            }
        }
        inp
    }

    /// Count of differing `to_bits` words.
    pub fn bitdiff(a: &[f32], b: &[f32]) -> usize {
        r5_base::n_bitdiff(a, b)
    }

    /// Entry call at seq_q = 2..4, 16/2/128, cs=128: the entry declines (rc = 1) before any launch.
    pub fn declined_rc(gpu: &GpuDevice, seq_q: usize) -> (i32, Vec<f32>) {
        let al = 1140usize;
        let inp = r5_base::sdp_inputs(al);
        let sz = seq_q * HQ * HD;
        let q: Vec<f32> = (0..sz).map(|i| inp.q[i % inp.q.len()]).collect();
        let d_q = gpu.alloc::<f32>(sz).unwrap();
        d_q.copy_from_host(&q).unwrap();
        let d_k = gpu.alloc::<u16>(inp.k.len()).unwrap();
        d_k.copy_from_host(&inp.k).unwrap();
        let d_v = gpu.alloc::<u16>(inp.v.len()).unwrap();
        d_v.copy_from_host(&inp.v).unwrap();
        let d_bt = gpu.alloc::<i32>(inp.block_table.len()).unwrap();
        d_bt.copy_from_host(&inp.block_table).unwrap();
        let d_out = gpu.alloc::<f32>(sz).unwrap();
        d_out.copy_from_host(&vec![f32::NAN; sz]).unwrap();
        let chunks = 9usize;
        let d_po = gpu.alloc::<f32>(chunks * sz).unwrap();
        let d_pm = gpu.alloc::<f32>(chunks * seq_q * HQ).unwrap();
        let d_pl = gpu.alloc::<f32>(chunks * seq_q * HQ).unwrap();
        let rc = unsafe {
            attention::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(
                d_q.as_ptr(), d_out.as_mut_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                seq_q as i32, inp.pool_pos as i32, HQ as i32, HKV as i32, HD as i32,
                1.0 / (HD as f32).sqrt(), (al - seq_q) as i32, 4, 128, 128,
                d_k.as_ptr(), d_v.as_ptr(), d_bt.as_ptr(), PAGE as i32, 0, 0,
            )
        };
        gpu.sync();
        let mut out = vec![0f32; sz];
        d_out.copy_to_host(&mut out).unwrap();
        (rc, out)
    }
}

/// E0 inputs: new row vs CPU f32 oracle (ORACLE lines) and selection proof (to_bits differs from the base fixture
/// at attend_len 1140 / 4096; the cs>=256 row stays bit-equal).
#[test]
fn s1_16_2_128_cs128_oracle_and_selection() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    println!("device={}", gpu.device_name());
    for &al in &[1usize, 127, 128, 129, 1140, 4096] {
        let inp = r5_base::sdp_inputs(al);
        let (refv, _) = s1::oracle(&inp);
        let new = r5_base::run_sdp(&gpu, &inp).dst;
        let old = r5_base::read_f32(&format!("sdp_al{al}_dst.f32")).expect("E0 fixture");
        let (en, eo) = (s1::err(&new, &refv), s1::err(&old, &refv));
        let nd = s1::bitdiff(&new, &old);
        println!("ORACLE al{al} err_new={en:.3e} err_old={eo:.3e} bitdiff_vs_old_fixture={nd}/{}", new.len());
        assert!(s1::finite(&new), "al={al}: NaN/Inf in new output");
        assert!(s1::rel_ok(en, Some(eo)), "al={al}: err_new {en:e} > max(2*err_old {eo:e}, 1e-5)");
        assert!(s1::abs_cap_ok(&new, &refv), "al={al}: |d| > 1e-6 on an output <= 0.3");
        if al == 1140 || al == 4096 {
            assert!(nd > 0, "SELECTION al={al}: output is bit-equal to the old-kernel fixture, so the new row was not taken");
        }
    }
    // cs >= 256 (attend 16384 -> cs 512) stays on the old rows: part_* and dst bit-equal to the E0 fixture.
    let n = r5_base::check_sdp(&gpu, 16384);
    assert_eq!(n, 0, "SELECTION al=16384 (cs=512) changed: {n} differing words vs the E0 fixture");
    println!("*** PASS (S1 oracle + selection) ***");
}

/// Peaked inputs (score span >= 30, dominant token in the last non-empty split), incl. splits 1..7 / 2..7 empty.
#[test]
fn s1_16_2_128_cs128_oracle_peaked_and_empty_splits() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    for &al in &[1usize, 2, 16, 17, 128, 4096] {
        let inp = s1::peaked_inputs(al);
        let (refv, span) = s1::oracle(&inp);
        if al > 1 {
            assert!(span >= 30.0, "al={al}: peaked score span {span} < 30");
        }
        let new = r5_base::run_sdp(&gpu, &inp).dst;
        let en = s1::err(&new, &refv);
        let maxabs = new.iter().zip(&refv).map(|(a, b)| (*a - *b).abs() as f64).fold(0.0, f64::max);
        println!("ORACLE peaked_al{al} span={span:.1} err_new={en:.3e} maxabs={maxabs:.3e}");
        assert!(s1::finite(&new), "peaked al={al}: NaN/Inf");
        assert!(s1::rel_ok(en, None), "peaked al={al}: err_new {en:e} > 1e-5");
        assert!(s1::abs_cap_ok(&new, &refv), "peaked al={al}: max|d| {maxabs:e} > 1e-6 on an output <= 0.3");
    }
    println!("*** PASS (S1 peaked / empty-split oracle) ***");
}

/// Negative controls: a perturbation just above the cap / bound must FAIL the checks; the to_bits selection
/// detector must see an unchanged output as equal and a one-ulp change as different.
#[test]
fn s1_16_2_128_cs128_negative_controls() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    let inp = r5_base::sdp_inputs(1140);
    let (refv, _) = s1::oracle(&inp);
    let new = r5_base::run_sdp(&gpu, &inp).dst;
    let old = r5_base::read_f32("sdp_al1140_dst.f32").unwrap();
    let eo = s1::err(&old, &refv);
    assert!(s1::abs_cap_ok(&new, &refv) && s1::rel_ok(s1::err(&new, &refv), Some(eo)), "unperturbed output must pass");
    // (a) absolute cap: +1.5e-6 on one output with |ref| <= 0.3.
    let i = refv.iter().position(|r| r.abs() as f64 <= s1::ABS_CAP_OUT_LE).unwrap();
    let mut p = refv.clone();
    p[i] += 1.5e-6;
    assert!(!s1::abs_cap_ok(&p, &refv), "NEG-CONTROL abs cap: +1.5e-6 was not rejected");
    // (b) relative bound: err just above max(2*err_old, 1e-5) on one element.
    let bound = (2.0 * eo).max(s1::REL_FLOOR);
    let row = i / 128;
    let rr = &refv[row * 128..(row + 1) * 128];
    let rms = (rr.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / 128.0).sqrt();
    let mut p2 = refv.clone();
    p2[i] = (refv[i] as f64 + 1.1 * bound * (refv[i].abs() as f64 + 1e-3 * rms)) as f32;
    let e2 = s1::err(&p2, &refv);
    assert!(!s1::rel_ok(e2, Some(eo)), "NEG-CONTROL rel bound: err {e2:e} vs bound {bound:e} was not rejected");
    // (c) selection detector: unchanged output reads as bit-equal (the `differs` assertion would fail on it).
    assert_eq!(s1::bitdiff(&new, &new), 0);
    // (d) a single flipped ulp is seen by the selection detector.
    let mut f = new.clone();
    f[0] = f32::from_bits(f[0].to_bits() ^ 1);
    assert_eq!(s1::bitdiff(&new, &f), 1);
    println!("NEG_CONTROL abs_cap rejected, rel_bound rejected (err {e2:.3e} > {bound:.3e}), selection detector ok");
    println!("*** PASS (S1 negative controls) ***");
}

/// QLEN 2..4 at 16/2/128 has no dispatch row: the entry declines (rc = 1) before any launch, so no 16/2/128
/// seq_q > 1 caller exists or changed behavior (caller audit RT-67/RT-76, documented by a test).
#[test]
fn s1_16_2_128_seq_q_2_to_4_declined_unchanged() {
    let gpu = GpuDevice::init().expect("GPU init failed");
    for seq_q in 2..=4usize {
        let (rc, out) = s1::declined_rc(&gpu, seq_q);
        println!("QLEN_DECLINED seq_q={seq_q} rc={rc} dst_untouched={}", out.iter().all(|x| x.is_nan()));
        assert_eq!(rc, 1, "16/2/128 seq_q={seq_q} must stay declined at the entry");
        assert!(out.iter().all(|x| x.is_nan()), "declined call wrote dst (seq_q={seq_q})");
    }
    println!("*** PASS (S1 QLEN 2..4 unchanged) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
