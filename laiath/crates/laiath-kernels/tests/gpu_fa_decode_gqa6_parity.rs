// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! GQA ratio-6 FA-decode ESIMD fast-path correctness harness — Qwen3.8-27B
//! (`n_q_heads=24`, `n_kv_heads=4`, `head_dim=256`, `heads_per_kv=6`).
//!
//! Validates the new ratio-6 dispatch ladder added to
//! `laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged`
//! (`sdp_decode_multiq_v2_lgrf.cpp`) per
//! `2026-08-19-qwen38-fa-decode-gqa6-esimd-fastpath-design`.
//!
//! Two contracts under test (design doc §9 "Required gates" / §12):
//!
//!   1. **Cosine-similarity gate ≥ 0.9999** against the runtime-generic
//!      scalar Tier-3 oracle `laiath_gqa_attention_bf16_kv_paged`
//!      (`esimd_attention_int4.cpp:1109`), across
//!      `seq_k ∈ {1024, 8192, 16384} × seq_q ∈ {1,2,3,4}`.
//!
//!      **No 32768/32K case is included.** The oracle self-rejects above
//!      `INT4_MAX_SEQ_LEN = 16384` (`esimd_attention_int4.cpp:953`,
//!      `:1137`), so 16384 is the top of this harness's coverage by design
//!      (see the accepted limitation in the design doc §9). `run_oracle`
//!      below asserts the oracle's own return code is 0, so a silently
//!      rejected oracle call can never be mistaken for a pass.
//!
//!   2. **Bit-exact seq_q parity** (MTP lossless-verify contract): for a
//!      fixed `pos_start` and CS bucket, row `j` of a `seq_q=M` call to the
//!      NEW kernel must be bit-identical (fp32 bit pattern) to the
//!      `seq_q=1` call at that row's position. Mirrors the hand-rolled
//!      bit-compare pattern in `gpu_swa_clip_parity.rs:736` and the
//!      M-invariance contract already proven for the scalar oracle in
//!      `gqa_scalar_paged_m_invariance_ult.rs`, applied here to the NEW
//!      ratio-6 ESIMD kernel path instead of the scalar fallback.
//!
//! Also registered in the R2R determinism harness
//! (`gpu_r2r_determinism_test.rs`) — see `r2r_gqa6_fa_decode_multiq_v2_lgrf_paged`
//! there (design doc §10 V4).
//!
//! Run:
//! ```cmd
//! cargo test -p laiath-kernels --release --features sycl \
//!   --test gpu_fa_decode_gqa6_parity -- --nocapture --test-threads=1
//! ```

#![cfg(feature = "sycl")]
#![allow(clippy::too_many_arguments)]

use laiath_kernels::attention;
use laiath_kernels::gpu::GpuDevice;

const HEAD_DIM: usize = 256;
const N_Q_HEADS: usize = 24; // Qwen3.8-27B FA shape (GQA ratio 6)
const N_KV_HEADS: usize = 4;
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
// the same paged-KV realism for the (24, 4, 256) shape.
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
// `attention_qwen.rs:1606`. Ratio-6 falls through the same `else` arm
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
/// (NEW ratio-6 ESIMD fast-path kernel) call.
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
        "GQA-6 v2 LGRF decode rc={rc} (seq_q={seq_q} pos_start={pos_start} qhpt={qhpt} cs={cs})"
    );
    let mut out = vec![0f32; sz];
    d_out.copy_to_host(&mut out).unwrap();
    out
}

// ============================================================================
// Gate 1: cosine-similarity vs scalar oracle.
// ============================================================================

#[test]
fn gqa6_fa_decode_cossim_vs_scalar_oracle() {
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
    println!("*** PASS (GQA-6 cossim vs scalar oracle, seq_k<=16384) ***");
}

// ============================================================================
// Gate 2: bit-exact seq_q parity (MTP lossless-verify contract) — NEW kernel.
// ============================================================================

#[test]
fn gqa6_fa_decode_seq_q_bitexact_parity() {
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
        "GQA-6 v2 LGRF decode is NOT seq_q bit-exact (MTP lossless-verify contract broken) \
         — see per-row bitdiff above"
    );
    println!("*** PASS (GQA-6 seq_q bit-exact parity) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
