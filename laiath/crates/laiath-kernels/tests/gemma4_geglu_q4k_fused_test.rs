// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Stage B.3 acceptance — `laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in`.
//!
//! Gemma 4 ships routed gate and up as a SINGLE fused Q4_K tensor
//! `ffn_gate_up_exps.weight` with shape [hidden, 2*intermediate, n_experts].
//! The kernel walks both gate-half (rows [0, intermediate)) and up-half
//! (rows [intermediate, 2*intermediate)) of the same SOA buffer, applies
//! GeGLU activation `output = gelu_tanh(gate) * up` per output row.
//!
//! Test approach mirrors `moe_q4k_fused_harness.rs` (same Q4_K block
//! synthesis + CPU dequant reference), with two changes:
//!   - one fused weight tensor instead of two separate gate/up
//!   - GeGLU instead of SwiGLU activation

#![cfg(feature = "sycl")]

use laiath_kernels::dequant_q4_0 as dq;
use laiath_kernels::gpu::GpuDevice;

const QK_K: usize = 256;
const Q4K_BLK: usize = 144;

/// GGUF Q4_K sub-block scale decode (matches `decode_q4k_scales` in
/// esimd_moe_batched.cpp:37 bit-for-bit).
fn decode_q4k_scales(scales: &[u8]) -> ([f32; 8], [f32; 8]) {
    let mut sc = [0f32; 8];
    let mut mn = [0f32; 8];
    for j in 0..4 {
        sc[j] = (scales[j] & 63) as f32;
        mn[j] = (scales[j + 4] & 63) as f32;
    }
    for j in 4..8 {
        let j4 = j - 4;
        sc[j] = (((scales[j + 4] & 0x0F) | ((scales[j4] >> 6) << 4)) & 0xFF) as f32;
        mn[j] = (((scales[j + 4] >> 4)   | ((scales[j  ] >> 6) << 4)) & 0xFF) as f32;
    }
    (sc, mn)
}

/// Synthesize one Q4_K block (144 bytes) deterministically.
fn make_q4k_block(seed: u64) -> [u8; 144] {
    let mut s = seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
    let mut out = [0u8; 144];
    let dbits: u16 = 0x3000 + (seed as u16 & 0x01FF);
    let dminbits: u16 = 0x2E00 + (seed as u16 & 0x01FF);
    out[0..2].copy_from_slice(&dbits.to_le_bytes());
    out[2..4].copy_from_slice(&dminbits.to_le_bytes());
    for i in 0..12 {
        s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
        out[4 + i] = (s >> 33) as u8;
    }
    for i in 0..128 {
        s = s.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
        out[16 + i] = (s >> 33) as u8;
    }
    out
}

/// Pack a [n_experts, nrows, ncols] Q4_K weight tensor (raw GGUF layout).
fn make_packed_tensor(n_experts: usize, nrows: usize, ncols: usize, seed_base: u64) -> Vec<u8> {
    let blocks_per_row = ncols / QK_K;
    let n_blocks = n_experts * nrows * blocks_per_row;
    let mut out = vec![0u8; n_blocks * Q4K_BLK];
    for b in 0..n_blocks {
        let blk = make_q4k_block(seed_base.wrapping_add(b as u64));
        out[b * Q4K_BLK..(b + 1) * Q4K_BLK].copy_from_slice(&blk);
    }
    out
}

/// Split packed Q4_K bytes into 4 SOA streams (d, dmin, scales, qs).
fn split_q4k_to_soa(packed: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let n_blk = packed.len() / Q4K_BLK;
    let mut d    = Vec::with_capacity(n_blk * 2);
    let mut dmin = Vec::with_capacity(n_blk * 2);
    let mut sc   = Vec::with_capacity(n_blk * 12);
    let mut qs   = Vec::with_capacity(n_blk * 128);
    for b in 0..n_blk {
        let src = &packed[b * Q4K_BLK..(b + 1) * Q4K_BLK];
        d   .extend_from_slice(&src[0..2]);
        dmin.extend_from_slice(&src[2..4]);
        sc  .extend_from_slice(&src[4..16]);
        qs  .extend_from_slice(&src[16..144]);
    }
    (d, dmin, sc, qs)
}

fn f16_to_f32(bits: u16) -> f32 { half::f16::from_bits(bits).to_f32() }
fn f32_to_bf16(x: f32) -> u16   { half::bf16::from_f32(x).to_bits() }
fn bf16_to_f32(bits: u16) -> f32 { half::bf16::from_bits(bits).to_f32() }

/// PyTorch's `gelu(approximate="tanh")` (identical to vLLM's `gelu_pytorch_tanh`).
fn gelu_tanh_ref(x: f32) -> f32 {
    let k = 0.7978845608028654_f32;
    let c = 0.044715_f32;
    0.5 * x * (1.0 + (k * (x + c * x * x * x)).tanh())
}

/// CPU reference for `fused gate+up + GeGLU`.
///
/// Fused tensor layout: `[n_experts, 2*rows_half, ncols]` Q4_K.
/// Gate row r ∈ [0, rows_half): tensor row r.
/// Up row   r ∈ [0, rows_half): tensor row r + rows_half.
/// Activation: out = gelu_tanh(gate_dot) * up_dot.
///
/// Input is `[n_batch, ncols]` bf16 — each batch slot reads its own row
/// (`input[batch * ncols + col]`). The single-token convention used by
/// the AR per-token caller is achieved by replicating the same row across
/// all `n_batch` slots.
fn cpu_reference(
    fused_packed: &[u8],
    expert_indices: &[i32],
    input_bf16: &[u16],
    rows_half: usize, ncols: usize, n_batch: usize,
) -> Vec<f32> {
    let rows_full = 2 * rows_half;
    let blocks_per_row = ncols / QK_K;
    assert_eq!(input_bf16.len(), n_batch * ncols,
        "input is per-batch; expected {} bf16 elements", n_batch * ncols);

    let input: Vec<f32> = input_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut out = vec![0f32; n_batch * rows_half];

    for batch in 0..n_batch {
        let eidx = expert_indices[batch] as usize;
        for row in 0..rows_half {
            let in_row: &[f32] = &input[batch * ncols .. (batch + 1) * ncols];
            let mut g_sum = 0.0f32;
            let mut u_sum = 0.0f32;

            for (which, acc) in [(0usize, &mut g_sum), (1usize, &mut u_sum)] {
                let abs_row = if which == 0 { row } else { row + rows_half };
                let row_blk_base = (eidx * rows_full + abs_row) * blocks_per_row;
                for b in 0..blocks_per_row {
                    let blk = row_blk_base + b;
                    let src = &fused_packed[blk * Q4K_BLK..(blk + 1) * Q4K_BLK];
                    let d    = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
                    let dmin = f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
                    let (sc, mn) = decode_q4k_scales(&src[4..16]);
                    let qs = &src[16..144];
                    let col = b * QK_K;
                    for chunk in 0..4usize {
                        let is_lo = 2 * chunk;
                        let is_hi = 2 * chunk + 1;
                        let d_sc_lo = d * sc[is_lo]; let d_mn_lo = dmin * mn[is_lo];
                        let d_sc_hi = d * sc[is_hi]; let d_mn_hi = dmin * mn[is_hi];
                        for l in 0..32 {
                            let byte = qs[chunk * 32 + l];
                            let lo = (byte & 0x0F) as f32;
                            let hi = (byte >> 4)  as f32;
                            let w_lo = lo * d_sc_lo - d_mn_lo;
                            let w_hi = hi * d_sc_hi - d_mn_hi;
                            *acc += w_lo * in_row[col + is_lo * 32 + l];
                            *acc += w_hi * in_row[col + is_hi * 32 + l];
                        }
                    }
                }
            }

            // GeGLU: out = gelu_tanh(gate) * up, the kernel's convention since
            // d327d09b0 (vLLM GeluAndMul: gelu(x[:d]) * x[d:], x[:d] = gate).
            out[batch * rows_half + row] = gelu_tanh_ref(g_sum) * u_sum;
        }
    }
    out
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn gemma4_geglu_q4k_fused_matches_cpu_reference() {
    let gpu = GpuDevice::init().expect("GPU init");

    // Smaller-than-production shape (still exercises the fused-tensor path):
    //   N_EXP=4 experts, ROWS_HALF=64 (= per-expert intermediate), HIDDEN=512,
    //   N_BATCH=2 (top-k experts active per token).
    // Shape requirement: HIDDEN must be a multiple of QK_K=256.
    const N_EXP: usize = 4;
    const ROWS_HALF: usize = 64;
    const HIDDEN: usize = 512;
    const N_BATCH: usize = 2;
    const ROWS_FULL: usize = 2 * ROWS_HALF;

    let fused_packed = make_packed_tensor(N_EXP, ROWS_FULL, HIDDEN, 0xDEADBEEF);
    let (fd, fdmin, fsc, fqs) = split_q4k_to_soa(&fused_packed);

    // Per-batch bf16 input (n_batch × HIDDEN). For this AR-style test we
    // replicate the same row across both slots — this matches the original
    // single-token-shared-input semantics, but exercised through the new
    // per-batch input layout that the prefill batched path requires.
    let single_row: Vec<u16> = (0..HIDDEN)
        .map(|i| f32_to_bf16(((i as f32) * 0.013).sin() * 0.05))
        .collect();
    let mut input_bf16: Vec<u16> = Vec::with_capacity(N_BATCH * HIDDEN);
    for _ in 0..N_BATCH { input_bf16.extend_from_slice(&single_row); }
    let expert_indices: Vec<i32> = vec![0, 2];

    let fd_dev    = gpu.alloc::<u8>(fd.len()).unwrap();
    let fdmin_dev = gpu.alloc::<u8>(fdmin.len()).unwrap();
    let fsc_dev   = gpu.alloc::<u8>(fsc.len()).unwrap();
    let fqs_dev   = gpu.alloc::<u8>(fqs.len()).unwrap();
    let ei_dev    = gpu.alloc::<i32>(N_BATCH).unwrap();
    let in_dev    = gpu.alloc::<u16>(input_bf16.len()).unwrap();
    let out_dev   = gpu.alloc::<f32>(N_BATCH * ROWS_HALF).unwrap();
    fd_dev.copy_from_host(&fd).unwrap();
    fdmin_dev.copy_from_host(&fdmin).unwrap();
    fsc_dev.copy_from_host(&fsc).unwrap();
    fqs_dev.copy_from_host(&fqs).unwrap();
    ei_dev.copy_from_host(&expert_indices).unwrap();
    in_dev.copy_from_host(&input_bf16).unwrap();

    let rc = unsafe {
        dq::laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in(
            fd_dev.as_ptr(), fdmin_dev.as_ptr(),
            fsc_dev.as_ptr(), fqs_dev.as_ptr(),
            ei_dev.as_ptr(),
            in_dev.as_ptr(), out_dev.as_mut_ptr(),
            ROWS_HALF as i32, HIDDEN as i32, N_BATCH as i32,
        )
    };
    assert_eq!(rc, 0, "kernel rc={rc}");
    gpu.sync();

    let mut got = vec![0.0f32; N_BATCH * ROWS_HALF];
    out_dev.copy_to_host(&mut got).unwrap();

    let want = cpu_reference(
        &fused_packed, &expert_indices, &input_bf16,
        ROWS_HALF, HIDDEN, N_BATCH,
    );

    let mut max_abs: f32 = 0.0;
    let mut max_rel: f32 = 0.0;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let abs = (g - w).abs();
        let rel = abs / w.abs().max(1e-3);
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(rel);
        // GeGLU is non-linear, so error budget is looser than pure matvec.
        // Tail of dequant + bf16 input + tanh approx → ~1e-2 abs typical.
        assert!(
            abs < 5e-2 || rel < 5e-3,
            "mismatch at i={i}: got={g} want={w} abs={abs} rel={rel}"
        );
    }
    eprintln!("[gemma4_geglu_q4k_fused] max_abs={max_abs:.6} max_rel={max_rel:.6}");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="blocked", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none")]
#[test]
fn gemma4_geglu_q4k_fused_gemma_production_shape() {
    // Gemma 4 26B-A4B production shape:
    //   rows_half = 704 (moe_intermediate_size)
    //   ncols     = 2816 (hidden_size)
    //   n_batch   = 8 (top_k experts)
    //
    // Use a small expert pool (4) — the kernel works the same for any
    // n_experts ≥ 1 (just changes total SOA buffer size).
    let gpu = GpuDevice::init().expect("GPU init");

    const N_EXP: usize = 4;
    const ROWS_HALF: usize = 704;
    const HIDDEN: usize = 2816;
    const N_BATCH: usize = 8;
    const ROWS_FULL: usize = 2 * ROWS_HALF;

    // Skip if total memory would be too large for the test (this allocates
    // ~46 MB of fused weights — small, but worth a sanity print).
    let weight_mb =
        (N_EXP * ROWS_FULL * (HIDDEN / QK_K) * Q4K_BLK) as f64 / 1024.0 / 1024.0;
    eprintln!("[gemma4_geglu_q4k_fused] weight tensor {:.1} MB", weight_mb);

    let fused_packed = make_packed_tensor(N_EXP, ROWS_FULL, HIDDEN, 0xCAFEBABE);
    let (fd, fdmin, fsc, fqs) = split_q4k_to_soa(&fused_packed);

    // Per-batch input (n_batch × HIDDEN bf16 elements). For this test we
    // replicate one row across all 8 batch slots — exercising the
    // single-token-replicated convention through the new per-batch layout.
    let single_row: Vec<u16> = (0..HIDDEN)
        .map(|i| f32_to_bf16(((i as f32) * 0.0019).cos() * 0.03))
        .collect();
    let mut input_bf16: Vec<u16> = Vec::with_capacity(N_BATCH * HIDDEN);
    for _ in 0..N_BATCH { input_bf16.extend_from_slice(&single_row); }
    let expert_indices: Vec<i32> = vec![0, 1, 2, 3, 0, 1, 2, 3];

    let fd_dev    = gpu.alloc::<u8>(fd.len()).unwrap();
    let fdmin_dev = gpu.alloc::<u8>(fdmin.len()).unwrap();
    let fsc_dev   = gpu.alloc::<u8>(fsc.len()).unwrap();
    let fqs_dev   = gpu.alloc::<u8>(fqs.len()).unwrap();
    let ei_dev    = gpu.alloc::<i32>(N_BATCH).unwrap();
    let in_dev    = gpu.alloc::<u16>(input_bf16.len()).unwrap();
    let out_dev   = gpu.alloc::<f32>(N_BATCH * ROWS_HALF).unwrap();
    fd_dev.copy_from_host(&fd).unwrap();
    fdmin_dev.copy_from_host(&fdmin).unwrap();
    fsc_dev.copy_from_host(&fsc).unwrap();
    fqs_dev.copy_from_host(&fqs).unwrap();
    ei_dev.copy_from_host(&expert_indices).unwrap();
    in_dev.copy_from_host(&input_bf16).unwrap();

    let rc = unsafe {
        dq::laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in(
            fd_dev.as_ptr(), fdmin_dev.as_ptr(),
            fsc_dev.as_ptr(), fqs_dev.as_ptr(),
            ei_dev.as_ptr(),
            in_dev.as_ptr(), out_dev.as_mut_ptr(),
            ROWS_HALF as i32, HIDDEN as i32, N_BATCH as i32,
        )
    };
    assert_eq!(rc, 0, "kernel rc={rc}");
    gpu.sync();

    let mut got = vec![0.0f32; N_BATCH * ROWS_HALF];
    out_dev.copy_to_host(&mut got).unwrap();

    // Spot-check a handful of rows against CPU reference (full reference
    // over all 8 batches × 704 rows × 11 blocks would take a long time).
    let want = cpu_reference(
        &fused_packed, &expert_indices, &input_bf16,
        ROWS_HALF, HIDDEN, N_BATCH,
    );

    let mut max_abs: f32 = 0.0;
    let mut max_rel: f32 = 0.0;
    let mut errs = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let abs = (g - w).abs();
        let rel = abs / w.abs().max(1e-3);
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(rel);
        if !(abs < 5e-2 || rel < 5e-3) {
            errs += 1;
            if errs <= 5 {
                eprintln!(
                    "  mismatch i={i}: got={g} want={w} abs={abs} rel={rel}"
                );
            }
        }
    }
    eprintln!(
        "[gemma4_geglu_q4k_fused production] max_abs={max_abs:.6} max_rel={max_rel:.6} errs={errs}"
    );
    assert_eq!(errs, 0, "saw {errs} mismatches at production shape");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
