// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// CPU reference: dequantization and dequant-matvec for Q4_0, Q8_0, Q4_K.
//
// These are naive implementations for correctness validation.
// Performance is irrelevant — we use f64 internally for maximum precision.
//
// Block structures match llama.cpp ggml-common.h exactly.

/// Q4_0 block: 32 weights packed as 16 bytes of nibbles + 1 FP16 scale.
/// Layout: [d: f16 (2 bytes)][qs: u8 × 16 (16 bytes)] = 18 bytes total.
pub const QK4_0: usize = 32;
pub const BLOCK_Q4_0_SIZE: usize = 18; // 2 + 16

/// Q8_0 block: 32 weights as int8 + 1 FP16 scale.
/// Layout: [d: f16 (2 bytes)][qs: i8 × 32 (32 bytes)] = 34 bytes total.
pub const QK8_0: usize = 32;
pub const BLOCK_Q8_0_SIZE: usize = 34; // 2 + 32

/// Q4_K super-block: 256 weights in 8 sub-blocks.
/// Layout: [d: f16 (2)][dmin: f16 (2)][scales: u8 × 12 (12)][qs: u8 × 128 (128)] = 144 bytes.
pub const QK_K: usize = 256;
pub const K_SCALE_SIZE: usize = 12;
pub const BLOCK_Q4_K_SIZE: usize = 144; // 4 + 12 + 128

// ---------------------------------------------------------------------------
// FP16 helpers
// ---------------------------------------------------------------------------

/// Decode a little-endian IEEE 754 half-precision float to f64.
fn f16_to_f64(bytes: [u8; 2]) -> f64 {
    let bits = u16::from_le_bytes(bytes);
    let sign = if bits >> 15 != 0 { -1.0_f64 } else { 1.0_f64 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x3FF) as f64;

    if exp == 0 {
        // subnormal
        sign * (2.0_f64).powi(-14) * (frac / 1024.0)
    } else if exp == 31 {
        if frac == 0.0 {
            sign * f64::INFINITY
        } else {
            f64::NAN
        }
    } else {
        sign * (2.0_f64).powi(exp - 15) * (1.0 + frac / 1024.0)
    }
}

// ---------------------------------------------------------------------------
// Q8_0 dequantization
// ---------------------------------------------------------------------------

/// Dequantize a Q8_0 block (32 weights).
///
/// Formula: `x[i] = qs[i] * d`
pub fn dequantize_q8_0(block: &[u8], out: &mut [f64]) {
    assert!(block.len() >= BLOCK_Q8_0_SIZE);
    assert!(out.len() >= QK8_0);

    let d = f16_to_f64([block[0], block[1]]);

    for i in 0..QK8_0 {
        let q = block[2 + i] as i8;
        out[i] = q as f64 * d;
    }
}

/// Q8_0 dequant-matvec: y = W_q8 × x
///
/// `weight`: packed Q8_0 blocks, row-major. `nrows × ncols` weights total.
/// `x`: input vector of length `ncols`.
/// `y`: output vector of length `nrows`.
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn dequant_matvec_q8_0(weight: &[u8], x: &[f32], y: &mut [f32], nrows: usize, ncols: usize) {
    assert_eq!(ncols % QK8_0, 0);
    let blocks_per_row = ncols / QK8_0;

    for row in 0..nrows {
        let mut acc = 0.0_f64;
        for b in 0..blocks_per_row {
            let block_offset = (row * blocks_per_row + b) * BLOCK_Q8_0_SIZE;
            let block = &weight[block_offset..block_offset + BLOCK_Q8_0_SIZE];
            let d = f16_to_f64([block[0], block[1]]);

            for i in 0..QK8_0 {
                let q = block[2 + i] as i8;
                let w = q as f64 * d;
                acc += w * x[b * QK8_0 + i] as f64;
            }
        }
        y[row] = acc as f32;
    }
}

// ---------------------------------------------------------------------------
// Q4_0 dequantization
// ---------------------------------------------------------------------------

/// Dequantize a Q4_0 block (32 weights).
///
/// Formula: `x[i] = (nibble - 8) * d`
///
/// GGML quantization_version=2 layout: lo nibbles first, then hi nibbles.
/// `qs[i] & 0xF → out[i]`, `qs[i] >> 4 → out[16+i]`
pub fn dequantize_q4_0(block: &[u8], out: &mut [f64]) {
    assert!(block.len() >= BLOCK_Q4_0_SIZE);
    assert!(out.len() >= QK4_0);

    let d = f16_to_f64([block[0], block[1]]);

    for i in 0..QK4_0 / 2 {
        let byte = block[2 + i];
        let lo = (byte & 0x0F) as f64;
        let hi = (byte >> 4) as f64;
        out[i] = (lo - 8.0) * d;
        out[i + 16] = (hi - 8.0) * d;
    }
}

/// Q4_0 dequant-matvec: y = W_q4 × x
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn dequant_matvec_q4_0(weight: &[u8], x: &[f32], y: &mut [f32], nrows: usize, ncols: usize) {
    assert_eq!(ncols % QK4_0, 0);
    let blocks_per_row = ncols / QK4_0;

    for row in 0..nrows {
        let mut acc = 0.0_f64;
        for b in 0..blocks_per_row {
            let block_offset = (row * blocks_per_row + b) * BLOCK_Q4_0_SIZE;
            let block = &weight[block_offset..block_offset + BLOCK_Q4_0_SIZE];
            let d = f16_to_f64([block[0], block[1]]);

            for i in 0..QK4_0 / 2 {
                let byte = block[2 + i];
                let lo = (byte & 0x0F) as f64;
                let hi = (byte >> 4) as f64;
                let w0 = (lo - 8.0) * d;
                let w1 = (hi - 8.0) * d;
                // quantization_version=2: lo nibbles → [0..15], hi → [16..31]
                acc += w0 * x[b * QK4_0 + i] as f64;
                acc += w1 * x[b * QK4_0 + 16 + i] as f64;
            }
        }
        y[row] = acc as f32;
    }
}

// ---------------------------------------------------------------------------
// Q4_K dequantization
// ---------------------------------------------------------------------------

/// Decode 6-bit scale and min from the packed `scales[12]` array.
///
/// Q4_K has 8 sub-blocks of 32 weights each.
/// Each sub-block has a 6-bit scale and 6-bit min packed into 12 bytes.
fn decode_q4k_scales(scales: &[u8], sub_block: usize) -> (f64, f64) {
    // Lower 4 bits of scale/min are in scales[sub_block] and scales[sub_block + 8]
    // (when sub_block < 4). Upper 2 bits are packed into scales[8..12].
    //
    // Encoding from ggml-common.h / ggml-quants.c:
    //   For j < 4:
    //     sc = (scales[j] & 0x3F)
    //     mn = (scales[j + 4] & 0x3F)
    //   For j >= 4 (j' = j - 4):
    //     sc = (scales[j + 4] & 0xF) | ((scales[j' + 8] & 0xC0) >> 2)
    //     mn = (scales[j + 4] >> 4)  | ((scales[j' + 8] & 0x30) >> 0) ... complex
    //
    // Simplified: use the standard decoding from llama.cpp

    let j = sub_block;
    let (sc, mn);

    if j < 4 {
        sc = (scales[j] & 63) as f64;
        mn = (scales[j + 4] & 63) as f64;
    } else {
        // For j>=4: d high bits from byte j-4, m high bits from byte j
        let j4 = j - 4;
        sc = ((scales[j + 4] & 0x0F) | ((scales[j4] >> 6) << 4)) as f64;
        mn = ((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)) as f64;
    }

    (sc, mn)
}

/// Dequantize a Q4_K super-block (256 weights).
///
/// Formula: `x[i] = d * sc[j] * q[i] - dmin * mn[j]`
/// where j = sub-block index (i / 32)
pub fn dequantize_q4_k(block: &[u8], out: &mut [f64]) {
    assert!(block.len() >= BLOCK_Q4_K_SIZE);
    assert!(out.len() >= QK_K);

    let d = f16_to_f64([block[0], block[1]]);
    let dmin = f16_to_f64([block[2], block[3]]);
    let scales = &block[4..4 + K_SCALE_SIZE];
    let qs = &block[4 + K_SCALE_SIZE..];

    // Q4_K layout: 4 chunks of 32 bytes, each chunk covers 2 sub-blocks.
    // qs[chunk*32 + l] low nibble → sub-block 2*chunk element l
    // qs[chunk*32 + l] high nibble → sub-block 2*chunk+1 element l
    for chunk in 0..4 {
        let is_lo = 2 * chunk;
        let is_hi = 2 * chunk + 1;
        let (sc_lo, mn_lo) = decode_q4k_scales(scales, is_lo);
        let (sc_hi, mn_hi) = decode_q4k_scales(scales, is_hi);
        for l in 0..32 {
            let byte = qs[chunk * 32 + l];
            out[is_lo * 32 + l] = d * sc_lo * (byte & 0x0F) as f64 - dmin * mn_lo;
            out[is_hi * 32 + l] = d * sc_hi * (byte >> 4) as f64 - dmin * mn_hi;
        }
    }
}

/// Q4_K dequant-matvec: y = W_q4k × x
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn dequant_matvec_q4_k(weight: &[u8], x: &[f32], y: &mut [f32], nrows: usize, ncols: usize) {
    assert_eq!(ncols % QK_K, 0);
    let blocks_per_row = ncols / QK_K;

    for row in 0..nrows {
        let mut acc = 0.0_f64;
        for b in 0..blocks_per_row {
            let block_offset = (row * blocks_per_row + b) * BLOCK_Q4_K_SIZE;
            let block = &weight[block_offset..block_offset + BLOCK_Q4_K_SIZE];

            let d = f16_to_f64([block[0], block[1]]);
            let dmin = f16_to_f64([block[2], block[3]]);
            let scales = &block[4..4 + K_SCALE_SIZE];
            let qs = &block[4 + K_SCALE_SIZE..];

            for chunk in 0..4 {
                let is_lo = 2 * chunk;
                let is_hi = 2 * chunk + 1;
                let (sc_lo, mn_lo) = decode_q4k_scales(scales, is_lo);
                let (sc_hi, mn_hi) = decode_q4k_scales(scales, is_hi);
                for l in 0..32 {
                    let byte = qs[chunk * 32 + l];
                    let w_lo = d * sc_lo * (byte & 0x0F) as f64 - dmin * mn_lo;
                    let w_hi = d * sc_hi * (byte >> 4) as f64 - dmin * mn_hi;
                    let col_lo = b * QK_K + is_lo * 32 + l;
                    let col_hi = b * QK_K + is_hi * 32 + l;
                    acc += w_lo * x[col_lo] as f64 + w_hi * x[col_hi] as f64;
                }
            }
        }
        y[row] = acc as f32;
    }
}

// ---------------------------------------------------------------------------
// Q5_K dequantization
// ---------------------------------------------------------------------------

/// Q5_K super-block: 256 weights with 5-bit quants.
/// Layout: [d: f16 (2)][dmin: f16 (2)][scales: u8 × 12 (12)][qh: u8 × 32 (32)][qs: u8 × 128 (128)] = 176 bytes.
pub const BLOCK_Q5_K_SIZE: usize = 176; // 2 + 2 + 12 + 32 + 128

/// Dequantize a Q5_K super-block (256 weights).
///
/// Layout: 4 chunks of 64 weights. Within each chunk, qs[32] provides low 4 bits,
/// qh[32] provides the 5th bit via rotating bit masks.
/// Scales/mins are packed in scales[12] identically to Q4_K.
///
/// Formula: `x[i] = d * sc * (lo4 + hi_bit*16) - dmin * mn`
pub fn dequantize_q5_k(block: &[u8], out: &mut [f64]) {
    assert!(block.len() >= BLOCK_Q5_K_SIZE);
    assert!(out.len() >= QK_K);

    let d = f16_to_f64([block[0], block[1]]);
    let dmin = f16_to_f64([block[2], block[3]]);
    let scales = &block[4..4 + K_SCALE_SIZE];
    let qh = &block[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + 32];
    let qs = &block[4 + K_SCALE_SIZE + 32..];

    let mut ql_off = 0usize;

    for chunk in 0..4 {
        let is = chunk * 2;
        let u1: u8 = 1 << (chunk * 2);
        let u2: u8 = 2 << (chunk * 2);

        let (sc0, mn0) = decode_q4k_scales(scales, is);
        let (sc1, mn1) = decode_q4k_scales(scales, is + 1);
        let d1 = d * sc0;
        let m1 = dmin * mn0;
        let d2 = d * sc1;
        let m2 = dmin * mn1;

        // lo nibble → sub-block is, element l; hi nibble → sub-block is+1, element l
        for l in 0..32 {
            let lo = (qs[ql_off + l] & 0x0F) as f64;
            let hi_lo = if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
            out[is * 32 + l] = d1 * (lo + hi_lo) - m1;

            let hi = (qs[ql_off + l] >> 4) as f64;
            let hi_hi = if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
            out[(is + 1) * 32 + l] = d2 * (hi + hi_hi) - m2;
        }

        ql_off += 32;
    }
}

/// Q5_K dequant-matvec: y = W_q5k × x
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn dequant_matvec_q5_k(weight: &[u8], x: &[f32], y: &mut [f32], nrows: usize, ncols: usize) {
    assert_eq!(ncols % QK_K, 0);
    let blocks_per_row = ncols / QK_K;

    for row in 0..nrows {
        let mut acc = 0.0_f64;
        for b in 0..blocks_per_row {
            let block_offset = (row * blocks_per_row + b) * BLOCK_Q5_K_SIZE;
            let block = &weight[block_offset..block_offset + BLOCK_Q5_K_SIZE];

            let mut tmp = [0.0_f64; QK_K];
            dequantize_q5_k(block, &mut tmp);

            let col_base = b * QK_K;
            for i in 0..QK_K {
                acc += tmp[i] * x[col_base + i] as f64;
            }
        }
        y[row] = acc as f32;
    }
}

// ---------------------------------------------------------------------------
// Q6_K dequantization
// ---------------------------------------------------------------------------

/// Q6_K super-block: 256 weights with 6-bit quants.
/// Layout: [ql: u8 × 128 (128)][qh: u8 × 64 (64)][scales: i8 × 16 (16)][d: f16 (2)] = 210 bytes.
pub const BLOCK_Q6_K_SIZE: usize = 210; // 128 + 64 + 16 + 2

/// Dequantize a Q6_K super-block (256 weights).
///
/// 2 chunks of 128. Each chunk: ql[64] low 4 bits, qh[32] upper 2 bits.
/// 16 signed int8 scales, each covering 16 weights.
/// Formula: `x[i] = d * scales[i/16] * (q6 - 32)`
pub fn dequantize_q6_k(block: &[u8], out: &mut [f64]) {
    assert!(block.len() >= BLOCK_Q6_K_SIZE);
    assert!(out.len() >= QK_K);

    // Q6_K layout: ql[128], qh[64], scales[16], d[2]
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = f16_to_f64([block[208], block[209]]);

    let mut out_off = 0usize;

    for n_chunk in 0..2 {
        let ql_base = n_chunk * 64;
        let qh_base = n_chunk * 32;
        let sc_base = n_chunk * 8; // 128 weights / 16 per scale = 8 scales per chunk

        for l in 0..32 {
            let is = sc_base;

            // 4 weights decoded from each (ql, qh) pair
            let q1 = ((ql[ql_base + l] & 0x0F) | ((qh[qh_base + l] & 3) << 4)) as i8 as i32 - 32;
            let q2 = ((ql[ql_base + l + 32] & 0x0F) | (((qh[qh_base + l] >> 2) & 3) << 4)) as i8 as i32 - 32;
            let q3 = ((ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4)) as i8 as i32 - 32;
            let q4 = ((ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4)) as i8 as i32 - 32;

            let s0 = scales[is + l / 16] as i8 as f64;
            let s2 = scales[is + 2 + l / 16] as i8 as f64;
            let s4 = scales[is + 4 + l / 16] as i8 as f64;
            let s6 = scales[is + 6 + l / 16] as i8 as f64;

            out[out_off + l] = d * s0 * q1 as f64;
            out[out_off + l + 32] = d * s2 * q2 as f64;
            out[out_off + l + 64] = d * s4 * q3 as f64;
            out[out_off + l + 96] = d * s6 * q4 as f64;
        }

        out_off += 128;
    }
}

/// Q6_K dequant-matvec: y = W_q6k × x
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn dequant_matvec_q6_k(weight: &[u8], x: &[f32], y: &mut [f32], nrows: usize, ncols: usize) {
    assert_eq!(ncols % QK_K, 0);
    let blocks_per_row = ncols / QK_K;

    for row in 0..nrows {
        let mut acc = 0.0_f64;
        for b in 0..blocks_per_row {
            let block_offset = (row * blocks_per_row + b) * BLOCK_Q6_K_SIZE;
            let block = &weight[block_offset..block_offset + BLOCK_Q6_K_SIZE];

            let mut tmp = [0.0_f64; QK_K];
            dequantize_q6_k(block, &mut tmp);

            let col_base = b * QK_K;
            for i in 0..QK_K {
                acc += tmp[i] * x[col_base + i] as f64;
            }
        }
        y[row] = acc as f32;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;

    /// Helper: encode f32 to f16 bytes (round to nearest).
    fn f32_to_f16_bytes(val: f32) -> [u8; 2] {
        let bits = half::f16::from_f32(val).to_bits();
        bits.to_le_bytes()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_q8_0_roundtrip() {
        // Create a Q8_0 block with known values
        let scale: f32 = 0.1;
        let mut block = vec![0u8; BLOCK_Q8_0_SIZE];
        let d_bytes = f32_to_f16_bytes(scale);
        block[0] = d_bytes[0];
        block[1] = d_bytes[1];

        // Fill quants: -128 to 127 pattern
        for i in 0..QK8_0 {
            block[2 + i] = (i as i8).wrapping_mul(4) as u8;
        }

        let mut out = vec![0.0_f64; QK8_0];
        dequantize_q8_0(&block, &mut out);

        // Verify: each output should be qs[i] * scale
        let d = f16_to_f64(d_bytes);
        for i in 0..QK8_0 {
            let q = block[2 + i] as i8;
            let expected = q as f64 * d;
            assert!(
                (out[i] - expected).abs() < 1e-10,
                "q8_0 mismatch at {i}: got {}, expected {}",
                out[i],
                expected
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_q4_0_roundtrip() {
        let scale: f32 = 0.05;
        let mut block = vec![0u8; BLOCK_Q4_0_SIZE];
        let d_bytes = f32_to_f16_bytes(scale);
        block[0] = d_bytes[0];
        block[1] = d_bytes[1];

        // Fill: nibbles 0x37 = lo=7, hi=3
        for i in 0..QK4_0 / 2 {
            block[2 + i] = 0x37;
        }

        let mut out = vec![0.0_f64; QK4_0];
        dequantize_q4_0(&block, &mut out);

        let d = f16_to_f64(d_bytes);
        // GGML quantization_version=2 layout:
        //   lo nibbles (7) → out[0..16] = (7-8)*d = -d
        //   hi nibbles (3) → out[16..32] = (3-8)*d = -5d
        let expected_lo = (7.0 - 8.0) * d;
        let expected_hi = (3.0 - 8.0) * d;
        for i in 0..QK4_0 / 2 {
            assert!(
                (out[i] - expected_lo).abs() < 1e-10,
                "q4_0 lo mismatch at {}: got {}, expected {}",
                i, out[i], expected_lo
            );
            assert!(
                (out[i + 16] - expected_hi).abs() < 1e-10,
                "q4_0 hi mismatch at {}: got {}, expected {}",
                i + 16, out[i + 16], expected_hi
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_q8_0_matvec_identity() {
        // 1x32 matrix (single Q8_0 block), input = all 1.0
        // Result should be sum of dequantized weights
        let nrows = 1;
        let ncols = QK8_0;
        let scale: f32 = 0.01;

        let mut block = vec![0u8; BLOCK_Q8_0_SIZE];
        let d_bytes = f32_to_f16_bytes(scale);
        block[0] = d_bytes[0];
        block[1] = d_bytes[1];
        for i in 0..QK8_0 {
            block[2 + i] = (i as i8) as u8;
        }

        let x = vec![1.0_f32; ncols];
        let mut y = vec![0.0_f32; nrows];
        dequant_matvec_q8_0(&block, &x, &mut y, nrows, ncols);

        // Expected: sum of (i * scale) for i in 0..32
        let d = f16_to_f64(d_bytes);
        let expected: f64 = (0..QK8_0 as i8).map(|i| i as f64 * d).sum();
        assert!(
            (y[0] as f64 - expected).abs() < 1e-4,
            "matvec mismatch: got {}, expected {}",
            y[0],
            expected
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_q5_k_roundtrip() {
        // Build a Q5_K block with known pattern
        let mut block = vec![0u8; BLOCK_Q5_K_SIZE];
        let d_bytes = f32_to_f16_bytes(0.1);
        let dmin_bytes = f32_to_f16_bytes(0.01);
        block[0] = d_bytes[0]; block[1] = d_bytes[1];
        block[2] = dmin_bytes[0]; block[3] = dmin_bytes[1];

        // Simple scales: first 4 sub-blocks sc=2, mn=1 (in lower 6 bits)
        for j in 0..4 {
            block[4 + j] = 2;       // sc for sub-block j
            block[4 + j + 4] = 1;   // mn for sub-block j
        }
        // Sub-blocks 4-7: scales[8..12] = 0 means sc=0, mn=0

        let qh_off = 4 + K_SCALE_SIZE;
        let qs_off = qh_off + 32;

        // Set all qs to 0x53: lo=3, hi=5
        for i in 0..128 {
            block[qs_off + i] = 0x53;
        }
        // Set all qh to 0: no 5th bits set

        let mut out = vec![0.0_f64; QK_K];
        dequantize_q5_k(&block, &mut out);

        let d = f16_to_f64(d_bytes);
        let dmin = f16_to_f64(dmin_bytes);
        // First chunk (64 weights), sub-block 0 (even): d*2*3 - dmin*1 = 0.6 - 0.01
        // sub-block 1 (odd): d*2*5 - dmin*1 = 1.0 - 0.01
        let expected_even = d * 2.0 * 3.0 - dmin * 1.0;
        let expected_odd = d * 2.0 * 5.0 - dmin * 1.0;
        // sub-block 0 element 0 = even, sub-block 1 element 0 = odd (at offset 32)
        assert!((out[0] - expected_even).abs() < 1e-6, "q5_k sub0: got {}, expected {}", out[0], expected_even);
        assert!((out[32] - expected_odd).abs() < 1e-6, "q5_k sub1: got {}, expected {}", out[32], expected_odd);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_q6_k_roundtrip() {
        // Build a Q6_K block with known pattern
        let mut block = vec![0u8; BLOCK_Q6_K_SIZE];

        // ql[128]: all zeros → low 4 bits = 0
        // qh[64]: all zeros → upper 2 bits = 0
        // scales[16]: all set to 2 (signed int8)
        for i in 0..16 {
            block[192 + i] = 2u8; // scales[i] = 2 as i8
        }
        // d at offset 208
        let d_bytes = f32_to_f16_bytes(0.5);
        block[208] = d_bytes[0];
        block[209] = d_bytes[1];

        // All quants = 0, so q6 = 0, centered = 0 - 32 = -32
        // x[i] = d * scale * (0 - 32) = 0.5 * 2 * (-32) = -32.0
        let mut out = vec![0.0_f64; QK_K];
        dequantize_q6_k(&block, &mut out);

        let d = f16_to_f64(d_bytes);
        let expected = d * 2.0 * (-32.0);
        assert!((out[0] - expected).abs() < 1e-4, "q6_k: got {}, expected {}", out[0], expected);
        assert!((out[255] - expected).abs() < 1e-4, "q6_k last: got {}, expected {}", out[255], expected);

        // Now test with non-zero quants
        // ql[0] = 0x35: first chunk, l=0 → q1 low4 = 5, q3 high4 = 3
        block[0] = 0x35; // ql[0]
        block[128] = 0x01; // qh[0] = 0b00000001 → q1 gets bits 0,1 = 01 → +16
        // q1 = (5 | (1 << 4)) - 32 = 21 - 32 = -11
        dequantize_q6_k(&block, &mut out);
        let expected_q1 = d * 2.0 * (-11.0);
        assert!((out[0] - expected_q1).abs() < 1e-4, "q6_k nonzero: got {}, expected {}", out[0], expected_q1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_q5_k_matvec() {
        let ncols = QK_K;
        let nrows = 1;
        let mut block = vec![0u8; BLOCK_Q5_K_SIZE];
        let d_bytes = f32_to_f16_bytes(0.01);
        block[0] = d_bytes[0]; block[1] = d_bytes[1];
        // dmin = 0
        block[2] = 0; block[3] = 0;
        // scale = 1 for sub-block 0
        block[4] = 1;
        // All qs = 0x11 → lo=1, hi=1
        let qs_off = 4 + K_SCALE_SIZE + 32;
        for i in 0..128 { block[qs_off + i] = 0x11; }

        let x = vec![1.0_f32; ncols];
        let mut y = vec![0.0_f32; nrows];
        dequant_matvec_q5_k(&block, &x, &mut y, nrows, ncols);

        // First 64 weights: even uses sc=1, odd uses sc=0 (scales[1]=0)
        // Even: d*1*1 = 0.01, 32 even weights in first chunk
        // The rest have sc=0 so contribute 0
        let d = f16_to_f64(d_bytes);
        let expected = 32.0 * d * 1.0; // 32 even weights with q=1, sc=1
        assert!((y[0] as f64 - expected).abs() < 0.01,
            "q5_k matvec: got {}, expected {}", y[0], expected);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    // Oracle: IEEE 754 binary16 values fixed by construction.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28q_f16_to_f64_subnormal_inf_nan_negative() {
        // 0x0001 = smallest subnormal = 2^-24
        assert_eq!(f16_to_f64(0x0001u16.to_le_bytes()), 2.0_f64.powi(-24));
        assert_eq!(f16_to_f64(0x8001u16.to_le_bytes()), -(2.0_f64.powi(-24)));
        assert_eq!(f16_to_f64(0x7C00u16.to_le_bytes()), f64::INFINITY);
        assert_eq!(f16_to_f64(0xFC00u16.to_le_bytes()), f64::NEG_INFINITY);
        assert!(f16_to_f64(0x7C01u16.to_le_bytes()).is_nan());
        assert_eq!(f16_to_f64(0x3C00u16.to_le_bytes()), 1.0);
        assert_eq!(f16_to_f64(0xC000u16.to_le_bytes()), -2.0);
    }
}
