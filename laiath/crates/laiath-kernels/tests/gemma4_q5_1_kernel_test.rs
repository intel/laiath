// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Stage B.3 acceptance — `laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch`.
//!
//! Q5_1 SOA matvec used by Gemma 4 26B-A4B's `ffn_down_exps.weight` on
//! layers 0..28 (layer 29 uses Q8_0 — existing path).
//!
//! Q5_1 block layout (24 bytes / 32 elements):
//!   [0..2]    d   (fp16)
//!   [2..4]    m   (fp16)
//!   [4..8]    qh  (4 bytes — bit i = element i high bit)
//!   [8..24]   qs  (16 bytes — byte b: lo nibble = elem b, hi = elem b+16)
//!
//! Dequant: q5 = qs_4bit | (qh_bit << 4); weight = q5 * d + m.

#![cfg(feature = "sycl")]

use laiath_kernels::dequant as dq;
use laiath_kernels::gpu::GpuDevice;

const QK5_1: usize = 32;

/// Convert host f32 weight matrix `[n_experts, nrows, ncols]` (column-major
/// in the cols dim, blocks of QK5_1 contiguous) into packed Q5_1 bytes.
///
/// The packed layout this function produces is THE GGUF Q5_1 layout
/// flattened by block index — precisely what `Q5_1SoaExperts::convert_moe_q5_1_to_soa`
/// will then split into 4 SOA streams.
fn quantize_q5_1_packed(
    weights: &[f32],
    n_experts: usize, nrows: usize, ncols: usize,
) -> Vec<u8> {
    assert_eq!(ncols % QK5_1, 0);
    assert_eq!(weights.len(), n_experts * nrows * ncols);
    let blocks_per_row = ncols / QK5_1;
    let total_blocks = n_experts * nrows * blocks_per_row;
    let mut out = vec![0u8; total_blocks * 24];

    for e in 0..n_experts {
        for r in 0..nrows {
            for b in 0..blocks_per_row {
                let blk_idx = (e * nrows + r) * blocks_per_row + b;
                let src_start = (e * nrows + r) * ncols + b * QK5_1;
                let block = &weights[src_start..src_start + QK5_1];

                // Q5_1 quant: pick d = (max - min) / 31, m = min.
                // Each element gets q5 = round((w - m) / d), clamped to [0, 31].
                let mut wmin = f32::INFINITY;
                let mut wmax = f32::NEG_INFINITY;
                for &w in block {
                    if w < wmin { wmin = w; }
                    if w > wmax { wmax = w; }
                }
                let d = if wmax == wmin { 1.0 } else { (wmax - wmin) / 31.0 };
                let m = wmin;
                let inv_d = 1.0 / d;

                // Pack 32 q5 values into qs (16 bytes, low nibble = elem i,
                // high nibble = elem i+16) + qh (4 bytes, bit i = elem i high bit).
                let mut q5 = [0u8; 32];
                for i in 0..32 {
                    let v = ((block[i] - m) * inv_d).round() as i32;
                    q5[i] = v.clamp(0, 31) as u8;
                }

                // d (fp16 LE) + m (fp16 LE) + qh (4B LE) + qs (16B)
                let dst = &mut out[blk_idx * 24..(blk_idx + 1) * 24];
                let d_h = half::f16::from_f32(d);
                let m_h = half::f16::from_f32(m);
                dst[0..2].copy_from_slice(&d_h.to_le_bytes());
                dst[2..4].copy_from_slice(&m_h.to_le_bytes());
                // qh: pack 32 high bits into 4 bytes (bit i → element i)
                let mut qh: u32 = 0;
                for i in 0..32 {
                    if (q5[i] & 0x10) != 0 { qh |= 1 << i; }
                }
                dst[4..8].copy_from_slice(&qh.to_le_bytes());
                // qs: byte b = (q5[b] & 0xF) | ((q5[b+16] & 0xF) << 4)
                for b in 0..16 {
                    let lo = q5[b] & 0x0F;
                    let hi = q5[b + 16] & 0x0F;
                    dst[8 + b] = lo | (hi << 4);
                }
            }
        }
    }
    out
}

/// Reference dequant: bytes → f32 weight matrix.
/// Bit-exact mirror of the kernel's intended math.
fn dequantize_q5_1_packed(
    packed: &[u8],
    n_experts: usize, nrows: usize, ncols: usize,
) -> Vec<f32> {
    assert_eq!(ncols % QK5_1, 0);
    let blocks_per_row = ncols / QK5_1;
    let total_blocks = n_experts * nrows * blocks_per_row;
    assert_eq!(packed.len(), total_blocks * 24);
    let mut out = vec![0.0f32; n_experts * nrows * ncols];

    for e in 0..n_experts {
        for r in 0..nrows {
            for b in 0..blocks_per_row {
                let blk_idx = (e * nrows + r) * blocks_per_row + b;
                let src = &packed[blk_idx * 24..(blk_idx + 1) * 24];
                let d = half::f16::from_le_bytes([src[0], src[1]]).to_f32();
                let m = half::f16::from_le_bytes([src[2], src[3]]).to_f32();
                let qh = u32::from_le_bytes([src[4], src[5], src[6], src[7]]);
                for i in 0..32 {
                    let byte_off = 8 + (i % 16);
                    let nibble = if i < 16 {
                        src[byte_off] & 0x0F
                    } else {
                        (src[byte_off] >> 4) & 0x0F
                    };
                    let qh_bit = ((qh >> i) & 0x01) as u8;
                    let q5 = (nibble | (qh_bit << 4)) as f32;
                    let dst_idx = (e * nrows + r) * ncols + b * QK5_1 + i;
                    out[dst_idx] = q5 * d + m;
                }
            }
        }
    }
    out
}

/// Run the kernel against a small synthetic fixture and compare to a pure-CPU
/// matmul of the dequantized weights.
#[test]
fn gemma4_q5_1_matvec_matches_cpu_reference() {
    let gpu = GpuDevice::init().expect("GPU init");

    // Small but realistic shape: 4 experts, 16 rows (output dim), 256 ncols
    // (input dim). 256 is the smallest multiple of 32 ≥ 128 that the
    // kernel's VL=256/128 dispatcher accepts.
    const N_EXPERTS: usize = 4;
    const NROWS: usize = 16;
    const NCOLS: usize = 256;
    const N_BATCH: usize = 2;
    const BLOCKS_PER_ROW: usize = NCOLS / QK5_1;

    // Synthesize weights with mild structure so quantization noise stays
    // predictable.
    let mut weights_f32 = vec![0.0f32; N_EXPERTS * NROWS * NCOLS];
    for e in 0..N_EXPERTS {
        for r in 0..NROWS {
            for c in 0..NCOLS {
                let v = ((e * 7 + r * 3 + c) as f32 * 0.011).sin() * 0.5;
                weights_f32[(e * NROWS + r) * NCOLS + c] = v;
            }
        }
    }

    // Quantize.
    let packed = quantize_q5_1_packed(&weights_f32, N_EXPERTS, NROWS, NCOLS);
    let weights_dq = dequantize_q5_1_packed(&packed, N_EXPERTS, NROWS, NCOLS);

    // Split packed bytes into SOA streams matching Q5_1SoaExperts:
    //   d[total_blocks * 2], m[..*2], qh[..*4], qs[..*16]
    let total_blocks = N_EXPERTS * NROWS * BLOCKS_PER_ROW;
    let mut d_buf  = Vec::with_capacity(total_blocks * 2);
    let mut m_buf  = Vec::with_capacity(total_blocks * 2);
    let mut qh_buf = Vec::with_capacity(total_blocks * 4);
    let mut qs_buf = Vec::with_capacity(total_blocks * 16);
    for blk in 0..total_blocks {
        let s = &packed[blk * 24..(blk + 1) * 24];
        d_buf.extend_from_slice(&s[0..2]);
        m_buf.extend_from_slice(&s[2..4]);
        qh_buf.extend_from_slice(&s[4..8]);
        qs_buf.extend_from_slice(&s[8..24]);
    }

    // Inputs: per-batch.
    let mut input = vec![0.0f32; N_BATCH * NCOLS];
    for b in 0..N_BATCH {
        for c in 0..NCOLS {
            input[b * NCOLS + c] = ((b * 11 + c) as f32 * 0.013).cos();
        }
    }

    // Per-batch expert assignments.
    let expert_indices: Vec<i32> = vec![0, 2]; // batch 0 → expert 0, batch 1 → expert 2

    // Upload to device.
    let d_dev  = gpu.alloc::<u8>(d_buf.len()).expect("alloc d");
    let m_dev  = gpu.alloc::<u8>(m_buf.len()).expect("alloc m");
    let qh_dev = gpu.alloc::<u8>(qh_buf.len()).expect("alloc qh");
    let qs_dev = gpu.alloc::<u8>(qs_buf.len()).expect("alloc qs");
    let ei_dev = gpu.alloc::<i32>(N_BATCH).expect("alloc ei");
    let in_dev = gpu.alloc::<f32>(input.len()).expect("alloc in");
    let out_dev = gpu.alloc::<f32>(N_BATCH * NROWS).expect("alloc out");
    d_dev.copy_from_host(&d_buf).unwrap();
    m_dev.copy_from_host(&m_buf).unwrap();
    qh_dev.copy_from_host(&qh_buf).unwrap();
    qs_dev.copy_from_host(&qs_buf).unwrap();
    ei_dev.copy_from_host(&expert_indices).unwrap();
    in_dev.copy_from_host(&input).unwrap();

    let rc = unsafe {
        dq::laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch(
            d_dev.as_ptr(),  m_dev.as_ptr(),
            qh_dev.as_ptr(), qs_dev.as_ptr(),
            ei_dev.as_ptr(),
            in_dev.as_ptr(), out_dev.as_mut_ptr(),
            NROWS as i32, NCOLS as i32, N_BATCH as i32,
        )
    };
    assert_eq!(rc, 0, "q5_1 kernel rc={rc}");
    gpu.sync();

    let mut got = vec![0.0f32; N_BATCH * NROWS];
    out_dev.copy_to_host(&mut got).unwrap();

    // CPU reference: matmul against the DEQUANTIZED weights (so we're
    // checking the kernel's matmul + dequant logic, not the quant/dequant
    // round-trip).
    for b in 0..N_BATCH {
        let eidx = expert_indices[b] as usize;
        let in_row = &input[b * NCOLS..(b + 1) * NCOLS];
        for r in 0..NROWS {
            let row_start = (eidx * NROWS + r) * NCOLS;
            let row = &weights_dq[row_start..row_start + NCOLS];
            let mut acc = 0.0f64;
            for c in 0..NCOLS { acc += (row[c] as f64) * (in_row[c] as f64); }
            let want = acc as f32;
            let g = got[b * NROWS + r];
            let abs = (g - want).abs();
            let rel = abs / want.abs().max(1e-3);
            assert!(
                abs < 1e-3 || rel < 1e-4,
                "q5_1 mismatch batch={b} expert={eidx} r={r}: got={g} want={want} (abs={abs} rel={rel})"
            );
        }
    }
}

#[test]
fn gemma4_q5_1_matvec_ncols_512() {
    // Same logic, larger ncols to exercise the VL=512 dispatcher arm.
    let gpu = GpuDevice::init().expect("GPU init");
    const N_EXPERTS: usize = 2;
    const NROWS: usize = 8;
    const NCOLS: usize = 512;
    const N_BATCH: usize = 1;
    const BLOCKS_PER_ROW: usize = NCOLS / QK5_1;

    let mut weights_f32 = vec![0.0f32; N_EXPERTS * NROWS * NCOLS];
    for i in 0..weights_f32.len() {
        weights_f32[i] = ((i as f32) * 0.0013).sin() * 0.4;
    }
    let packed = quantize_q5_1_packed(&weights_f32, N_EXPERTS, NROWS, NCOLS);
    let weights_dq = dequantize_q5_1_packed(&packed, N_EXPERTS, NROWS, NCOLS);

    let total_blocks = N_EXPERTS * NROWS * BLOCKS_PER_ROW;
    let mut d_buf  = Vec::with_capacity(total_blocks * 2);
    let mut m_buf  = Vec::with_capacity(total_blocks * 2);
    let mut qh_buf = Vec::with_capacity(total_blocks * 4);
    let mut qs_buf = Vec::with_capacity(total_blocks * 16);
    for blk in 0..total_blocks {
        let s = &packed[blk * 24..(blk + 1) * 24];
        d_buf.extend_from_slice(&s[0..2]);
        m_buf.extend_from_slice(&s[2..4]);
        qh_buf.extend_from_slice(&s[4..8]);
        qs_buf.extend_from_slice(&s[8..24]);
    }

    let input: Vec<f32> = (0..N_BATCH * NCOLS)
        .map(|i| ((i as f32) * 0.007).cos())
        .collect();
    let expert_indices: Vec<i32> = vec![1]; // batch 0 → expert 1

    let d_dev  = gpu.alloc::<u8>(d_buf.len()).unwrap();
    let m_dev  = gpu.alloc::<u8>(m_buf.len()).unwrap();
    let qh_dev = gpu.alloc::<u8>(qh_buf.len()).unwrap();
    let qs_dev = gpu.alloc::<u8>(qs_buf.len()).unwrap();
    let ei_dev = gpu.alloc::<i32>(N_BATCH).unwrap();
    let in_dev = gpu.alloc::<f32>(input.len()).unwrap();
    let out_dev = gpu.alloc::<f32>(N_BATCH * NROWS).unwrap();
    d_dev.copy_from_host(&d_buf).unwrap();
    m_dev.copy_from_host(&m_buf).unwrap();
    qh_dev.copy_from_host(&qh_buf).unwrap();
    qs_dev.copy_from_host(&qs_buf).unwrap();
    ei_dev.copy_from_host(&expert_indices).unwrap();
    in_dev.copy_from_host(&input).unwrap();

    let rc = unsafe {
        dq::laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch(
            d_dev.as_ptr(), m_dev.as_ptr(),
            qh_dev.as_ptr(), qs_dev.as_ptr(),
            ei_dev.as_ptr(),
            in_dev.as_ptr(), out_dev.as_mut_ptr(),
            NROWS as i32, NCOLS as i32, N_BATCH as i32,
        )
    };
    assert_eq!(rc, 0);
    gpu.sync();

    let mut got = vec![0.0f32; N_BATCH * NROWS];
    out_dev.copy_to_host(&mut got).unwrap();

    let eidx = 1usize;
    for r in 0..NROWS {
        let row_start = (eidx * NROWS + r) * NCOLS;
        let row = &weights_dq[row_start..row_start + NCOLS];
        let mut acc = 0.0f64;
        for c in 0..NCOLS { acc += (row[c] as f64) * (input[c] as f64); }
        let want = acc as f32;
        let g = got[r];
        let abs = (g - want).abs();
        let rel = abs / want.abs().max(1e-3);
        assert!(
            abs < 2e-3 || rel < 2e-4,
            "ncols=512 q5_1 mismatch r={r}: got={g} want={want} abs={abs} rel={rel}"
        );
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
