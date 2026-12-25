// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! OSCAR fused-decode KERNEL PARITY ULT (#528 perf path, STAGE 1).
//!
//! Validates `laiath_esimd_gqa_attention_oscar_decode_paged_lgrf` against a CPU
//! reference that performs the SAME single-token attention using the proven
//! fused identities (`reference::oscar::oscar_fused_score` / `oscar_fused_av`).
//! The CPU ref reads the EXACT stored INT2 indices + (scale,zero) back from the
//! pool (filled by the production compress kernel), so quantization is identical
//! on both sides and any divergence is a kernel bug, not a quant mismatch.
//!
//! Run (B390):
//!   cargo test -p laiath-kernels --features "sycl,laiath-core/sycl" --release \
//!     --test oscar_fused_kernel_parity -- --nocapture --test-threads=1
#![cfg(feature = "sycl")]

use laiath_kernels::attention::laiath_esimd_gqa_attention_oscar_decode_paged_lgrf;
use laiath_kernels::gpu::GpuDevice;
use laiath_kernels::oscar::{laiath_oscar_compress_paged, OSCAR_INT2_PACKED_BYTES};
use laiath_model::reference::oscar as ref_oscar;

const HD: usize = 256;
const N_KV_HEADS: usize = 2;
const N_Q_HEADS: usize = 4; // small for a fast CPU ref; q%kv==0
const PAGE_SIZE: usize = 16;

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 { sign << 31 } else {
            let mut e = -1i32; let mut m = mant;
            while m & 0x400 == 0 { m <<= 1; e -= 1; }
            m &= 0x3ff;
            (sign << 31) | (((e + 127 + 15) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f { (sign << 31) | 0x7f80_0000 | (mant << 13) }
    else { (sign << 31) | ((exp + 112) << 23) | (mant << 13) };
    f32::from_bits(bits)
}

fn unpack_int2(packed: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HD);
    for &b in &packed[..OSCAR_INT2_PACKED_BYTES] {
        out.push(b & 3); out.push((b >> 2) & 3); out.push((b >> 4) & 3); out.push((b >> 6) & 3);
    }
    out
}

/// Identity rotation as flat row-major f32 (kernel input) + nested f64 (ref).
fn identity() -> (Vec<f32>, Vec<Vec<f64>>) {
    let mut flat = vec![0.0f32; HD * HD];
    let mut nested = vec![vec![0.0f64; HD]; HD];
    for i in 0..HD { flat[i * HD + i] = 1.0; nested[i][i] = 1.0; }
    (flat, nested)
}

/// A REAL orthogonal rotation (not identity): block-diagonal 2x2 Givens
/// rotations with per-block angles, composed with a fixed cyclic-shift
/// permutation so every output coordinate mixes two distinct input coords AND
/// the coordinate identity is scrambled. Orthogonal by construction (product of
/// an orthogonal block-diagonal and a permutation), so the OSCAR rotate->INT2->
/// unrotate roundtrip stays well-conditioned. Exercises the kernel's dense
/// 256x256 q-rotation + value-unrotation matmul numerics, which the identity
/// case cannot. Returns (flat row-major f32 for the kernel, nested f64 for ref);
/// both encode the SAME matrix R with R[j][i] at flat[j*HD + i].
fn real_orthogonal() -> (Vec<f32>, Vec<Vec<f64>>) {
    let mut r = vec![vec![0.0f64; HD]; HD];
    // Step 1: cyclic-shift permutation P (P[j][(j+1)%HD] = 1).
    let mut perm = vec![vec![0.0f64; HD]; HD];
    for j in 0..HD { perm[j][(j + 1) % HD] = 1.0; }
    // Step 2: block-diagonal Givens G over pairs (2k, 2k+1) with varied angles.
    let mut giv = vec![vec![0.0f64; HD]; HD];
    for k in 0..HD / 2 {
        let theta = 0.3 + 0.05 * (k as f64); // distinct, non-trivial angles
        let (c, s) = (theta.cos(), theta.sin());
        let (a, b) = (2 * k, 2 * k + 1);
        giv[a][a] = c; giv[a][b] = -s;
        giv[b][a] = s; giv[b][b] = c;
    }
    // R = P · G (row-major matmul: R[j][i] = sum_m perm[j][m] * giv[m][i]).
    for j in 0..HD {
        for i in 0..HD {
            let mut acc = 0.0f64;
            for m in 0..HD { acc += perm[j][m] * giv[m][i]; }
            r[j][i] = acc;
        }
    }
    let mut flat = vec![0.0f32; HD * HD];
    for j in 0..HD { for i in 0..HD { flat[j * HD + i] = r[j][i] as f32; } }
    (flat, r)
}

#[test]
fn oscar_fused_kernel_matches_cpu_reference() {
    run_parity_case(identity(), "identity");
}

#[test]
fn oscar_fused_kernel_matches_cpu_reference_real_rotation() {
    run_parity_case(real_orthogonal(), "real_orthogonal");
}

fn run_parity_case((rot_flat, rot_nested): (Vec<f32>, Vec<Vec<f64>>), label: &str) {
    let gpu = GpuDevice::init().expect("GPU init (B390)");
    let seq_k = 48usize; // small; exercises >1 page (page=16)
    let n_pages = seq_k.div_ceil(PAGE_SIZE);
    let pool_rows = n_pages * PAGE_SIZE;
    let kv_stride = N_KV_HEADS * HD;

    // Rotation supplied by the caller: `identity` isolates the kernel's fusion
    // bookkeeping (rotate-q, accumulate, unrotate); `real_orthogonal` adds the
    // dense 256x256 rotation-matmul numerics (STAGE 2).
    let d_rot = gpu.alloc::<f32>(HD * HD).unwrap();
    d_rot.copy_from_host(&rot_flat).unwrap();

    let block_table: Vec<i32> = (0..n_pages as i32).collect();
    let d_blk = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_blk.copy_from_host(&block_table).unwrap();

    // --- synthetic K and V in ORIGINAL space, per (pos, kv_head) ---
    let mut k_orig = vec![0.0f32; seq_k * kv_stride];
    let mut v_orig = vec![0.0f32; seq_k * kv_stride];
    for pos in 0..seq_k {
        for h in 0..N_KV_HEADS {
            for i in 0..HD {
                let base = pos * kv_stride + h * HD + i;
                k_orig[base] = (((pos * 7 + h * 3 + i) as f32) * 0.011).sin() * 0.3;
                v_orig[base] = (((pos * 5 + h * 2 + i) as f32) * 0.013).cos() * 0.25;
            }
        }
    }

    // --- fill packed pools via the production compress kernel (per position) ---
    let d_pk = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_pv = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_sk = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_sv = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_src = gpu.alloc::<f32>(kv_stride).unwrap();
    for pos in 0..seq_k {
        d_src.copy_from_host(&k_orig[pos * kv_stride..(pos + 1) * kv_stride]).unwrap();
        unsafe { laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_pk.as_mut_ptr(), d_sk.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HD as i32, kv_stride as i32); }
        d_src.copy_from_host(&v_orig[pos * kv_stride..(pos + 1) * kv_stride]).unwrap();
        unsafe { laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_pv.as_mut_ptr(), d_sv.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HD as i32, kv_stride as i32); }
    }
    gpu.sync();

    // read pools back for the CPU reference (exact same stored bits)
    let mut h_pk = vec![0u8; pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES];
    let mut h_pv = vec![0u8; pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES];
    let mut h_sk = vec![0u16; pool_rows * N_KV_HEADS * 2];
    let mut h_sv = vec![0u16; pool_rows * N_KV_HEADS * 2];
    d_pk.copy_to_host(&mut h_pk).unwrap(); d_pv.copy_to_host(&mut h_pv).unwrap();
    d_sk.copy_to_host(&mut h_sk).unwrap(); d_sv.copy_to_host(&mut h_sv).unwrap();

    // --- query (single decode token), per q-head ---
    let mut q = vec![0.0f32; N_Q_HEADS * HD];
    for h in 0..N_Q_HEADS { for i in 0..HD { q[h * HD + i] = (((h * 4 + i) as f32) * 0.017).cos() * 0.2; } }
    let d_q = gpu.alloc::<f32>(q.len()).unwrap();
    d_q.copy_from_host(&q).unwrap();
    let d_dst = gpu.alloc::<f32>(N_Q_HEADS * HD).unwrap();

    // --- run the fused kernel (full dequant path) ---
    let scale = 1.0f32 / (HD as f32).sqrt();
    let rc = unsafe {
        laiath_esimd_gqa_attention_oscar_decode_paged_lgrf(
            d_q.as_ptr(), d_dst.as_mut_ptr(),
            d_pk.as_ptr(), d_pv.as_ptr(), d_sk.as_ptr(), d_sv.as_ptr(),
            d_rot.as_ptr(), d_rot.as_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32,
            seq_k as i32, N_Q_HEADS as i32, N_KV_HEADS as i32, HD as i32, scale, 0,
        )
    };
    assert_eq!(rc, 0, "oscar fused decode kernel rc={rc}");
    let mut gpu_out = vec![0.0f32; N_Q_HEADS * HD];
    d_dst.copy_to_host(&mut gpu_out).unwrap();

    // --- CPU reference: same online-softmax attention via fused identities ---
    let q_per_kv = N_Q_HEADS / N_KV_HEADS;
    let mut worst_cos = 1.0f64;
    for qh in 0..N_Q_HEADS {
        let kvh = qh / q_per_kv;
        let qf: Vec<f64> = (0..HD).map(|i| q[qh * HD + i] as f64).collect();

        // scores via fused K-score against stored indices
        let mut scores = vec![0.0f64; seq_k];
        let mut v_idx_all: Vec<Vec<u8>> = Vec::with_capacity(seq_k);
        let mut sv_all = Vec::with_capacity(seq_k);
        let mut zv_all = Vec::with_capacity(seq_k);
        for pos in 0..seq_k {
            let phys = block_table[pos / PAGE_SIZE] as usize * PAGE_SIZE + (pos % PAGE_SIZE);
            let off = phys * N_KV_HEADS + kvh;
            let kidx = unpack_int2(&h_pk[off * OSCAR_INT2_PACKED_BYTES..]);
            let sk = f16_to_f32(h_sk[off * 2]) as f64;
            let zk = f16_to_f32(h_sk[off * 2 + 1]) as f64;
            scores[pos] = ref_oscar::oscar_fused_score(&qf, &kidx, sk, zk, &rot_nested) * scale as f64;
            v_idx_all.push(unpack_int2(&h_pv[off * OSCAR_INT2_PACKED_BYTES..]));
            sv_all.push(f16_to_f32(h_sv[off * 2]) as f64);
            zv_all.push(f16_to_f32(h_sv[off * 2 + 1]) as f64);
        }
        // softmax
        let mmax = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|s| (s - mmax).exp()).collect();
        let denom: f64 = exps.iter().sum();
        let weights: Vec<f64> = exps.iter().map(|e| e / denom).collect();
        // fused AV: accumulate in rotated space, unrotate once
        let out_ref = ref_oscar::oscar_fused_av(&weights, &v_idx_all, &sv_all, &zv_all, &rot_nested);

        let out_gpu: Vec<f64> = (0..HD).map(|i| gpu_out[qh * HD + i] as f64).collect();
        let cos = ref_oscar::cosine_similarity(&out_ref, &out_gpu);
        worst_cos = worst_cos.min(cos);
        println!("[oscar fused parity {label}] qh={qh} cos(gpu,ref)={cos:.6}");
    }
    println!("[oscar fused parity {label}] worst cos-sim over {N_Q_HEADS} q-heads = {worst_cos:.6}");
    assert!(worst_cos > 0.99, "fused kernel ({label}) diverges from CPU fused reference: worst cos {worst_cos}");
}

use laiath_kernels::attention::laiath_esimd_gqa_attention_oscar_decode_paged_lgrf_mq;

/// Multi-query CAUSAL parity (#528 STAGE 2 verify + #584 fused prefill). seq_q
/// query rows, row r attends causally to keys [0..pos_start+r]. Validates the
/// `_mq` kernel (incl. the q-hoist) against the fused CPU reference with the
/// causal cutoff per row. seq_q=4 exercises MTP-verify; seq_q=64 exercises the
/// prefill shape where the q-hoist matters.
#[test]
fn oscar_fused_mq_causal_matches_cpu_reference() {
    run_mq_parity(4, 48);   // MTP-verify shape
    run_mq_parity(64, 96);  // prefill shape (q-hoist path, seq_q >> 4)
}

fn run_mq_parity(seq_q: usize, seq_k: usize) {
    let gpu = GpuDevice::init().expect("GPU init (B390)");
    let (rot_flat, rot_nested) = real_orthogonal();
    let pos_start = seq_k - seq_q;       // rows occupy the last seq_q positions
    let n_pages = seq_k.div_ceil(PAGE_SIZE);
    let pool_rows = n_pages * PAGE_SIZE;
    let kv_stride = N_KV_HEADS * HD;

    let d_rot = gpu.alloc::<f32>(HD * HD).unwrap();
    d_rot.copy_from_host(&rot_flat).unwrap();
    let block_table: Vec<i32> = (0..n_pages as i32).collect();
    let d_blk = gpu.alloc::<i32>(block_table.len()).unwrap();
    d_blk.copy_from_host(&block_table).unwrap();

    let mut k_orig = vec![0.0f32; seq_k * kv_stride];
    let mut v_orig = vec![0.0f32; seq_k * kv_stride];
    for pos in 0..seq_k { for h in 0..N_KV_HEADS { for i in 0..HD {
        let base = pos * kv_stride + h * HD + i;
        k_orig[base] = (((pos * 7 + h * 3 + i) as f32) * 0.011).sin() * 0.3;
        v_orig[base] = (((pos * 5 + h * 2 + i) as f32) * 0.013).cos() * 0.25;
    }}}
    let d_pk = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_pv = gpu.alloc::<u8>(pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES).unwrap();
    let d_sk = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_sv = gpu.alloc::<u16>(pool_rows * N_KV_HEADS * 2).unwrap();
    let d_src = gpu.alloc::<f32>(kv_stride).unwrap();
    for pos in 0..seq_k {
        d_src.copy_from_host(&k_orig[pos * kv_stride..(pos + 1) * kv_stride]).unwrap();
        unsafe { laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_pk.as_mut_ptr(), d_sk.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HD as i32, kv_stride as i32); }
        d_src.copy_from_host(&v_orig[pos * kv_stride..(pos + 1) * kv_stride]).unwrap();
        unsafe { laiath_oscar_compress_paged(d_src.as_ptr(), d_rot.as_ptr(), d_pv.as_mut_ptr(), d_sv.as_mut_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32, pos as i32, N_KV_HEADS as i32, HD as i32, kv_stride as i32); }
    }
    gpu.sync();
    let mut h_pk = vec![0u8; pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES];
    let mut h_pv = vec![0u8; pool_rows * N_KV_HEADS * OSCAR_INT2_PACKED_BYTES];
    let mut h_sk = vec![0u16; pool_rows * N_KV_HEADS * 2];
    let mut h_sv = vec![0u16; pool_rows * N_KV_HEADS * 2];
    d_pk.copy_to_host(&mut h_pk).unwrap(); d_pv.copy_to_host(&mut h_pv).unwrap();
    d_sk.copy_to_host(&mut h_sk).unwrap(); d_sv.copy_to_host(&mut h_sv).unwrap();

    // q: [seq_q, n_q_heads, HD] row-major
    let mut q = vec![0.0f32; seq_q * N_Q_HEADS * HD];
    for r in 0..seq_q { for h in 0..N_Q_HEADS { for i in 0..HD {
        q[(r * N_Q_HEADS + h) * HD + i] = (((r * 11 + h * 4 + i) as f32) * 0.017).cos() * 0.2;
    }}}
    let d_q = gpu.alloc::<f32>(q.len()).unwrap();
    d_q.copy_from_host(&q).unwrap();
    let d_dst = gpu.alloc::<f32>(seq_q * N_Q_HEADS * HD).unwrap();

    let scale = 1.0f32 / (HD as f32).sqrt();
    let rc = unsafe {
        laiath_esimd_gqa_attention_oscar_decode_paged_lgrf_mq(
            d_q.as_ptr(), d_dst.as_mut_ptr(),
            d_pk.as_ptr(), d_pv.as_ptr(), d_sk.as_ptr(), d_sv.as_ptr(),
            d_rot.as_ptr(), d_rot.as_ptr(), d_blk.as_ptr(), PAGE_SIZE as i32,
            seq_q as i32, seq_k as i32, pos_start as i32,
            N_Q_HEADS as i32, N_KV_HEADS as i32, HD as i32, scale, 0,
        )
    };
    assert_eq!(rc, 0, "oscar fused mq kernel rc={rc}");
    let mut gpu_out = vec![0.0f32; seq_q * N_Q_HEADS * HD];
    d_dst.copy_to_host(&mut gpu_out).unwrap();

    let q_per_kv = N_Q_HEADS / N_KV_HEADS;
    let mut worst_cos = 1.0f64;
    for r in 0..seq_q {
        let key_max = pos_start + r; // causal: attend [0..=key_max]
        for qh in 0..N_Q_HEADS {
            let kvh = qh / q_per_kv;
            let qf: Vec<f64> = (0..HD).map(|i| q[(r * N_Q_HEADS + qh) * HD + i] as f64).collect();
            let n = key_max + 1;
            let mut scores = vec![0.0f64; n];
            let mut v_idx_all: Vec<Vec<u8>> = Vec::with_capacity(n);
            let mut sv_all = Vec::with_capacity(n);
            let mut zv_all = Vec::with_capacity(n);
            for pos in 0..n {
                let phys = block_table[pos / PAGE_SIZE] as usize * PAGE_SIZE + (pos % PAGE_SIZE);
                let off = phys * N_KV_HEADS + kvh;
                let kidx = unpack_int2(&h_pk[off * OSCAR_INT2_PACKED_BYTES..]);
                let sk = f16_to_f32(h_sk[off * 2]) as f64;
                let zk = f16_to_f32(h_sk[off * 2 + 1]) as f64;
                scores[pos] = ref_oscar::oscar_fused_score(&qf, &kidx, sk, zk, &rot_nested) * scale as f64;
                v_idx_all.push(unpack_int2(&h_pv[off * OSCAR_INT2_PACKED_BYTES..]));
                sv_all.push(f16_to_f32(h_sv[off * 2]) as f64);
                zv_all.push(f16_to_f32(h_sv[off * 2 + 1]) as f64);
            }
            let mmax = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|s| (s - mmax).exp()).collect();
            let denom: f64 = exps.iter().sum();
            let weights: Vec<f64> = exps.iter().map(|e| e / denom).collect();
            let out_ref = ref_oscar::oscar_fused_av(&weights, &v_idx_all, &sv_all, &zv_all, &rot_nested);
            let out_gpu: Vec<f64> = (0..HD).map(|i| gpu_out[(r * N_Q_HEADS + qh) * HD + i] as f64).collect();
            let cos = ref_oscar::cosine_similarity(&out_ref, &out_gpu);
            worst_cos = worst_cos.min(cos);
        }
    }
    println!("[oscar fused mq causal] seq_q={seq_q} pos_start={pos_start} worst cos = {worst_cos:.6}");
    assert!(worst_cos > 0.99, "fused mq causal kernel diverges: worst cos {worst_cos}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
