// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// CPU reference dequantizer for GGUF type 143 (PTQ1_0, ternary).
//
// On-disk block (28 B, 128 elements; read natively, never repacked):
//   bytes  0..24  qs[24]  5 trits per byte (120 values)
//   bytes 24..26  qh[2]   4 trits per byte (8 values)
//   bytes 26..28  d       f16 scale
// Trit n of a byte (n = 0 is the most significant): q = (byte * 3^n) mod 256,
// xi = (q * 3) >> 8 in {0,1,2}, value = (xi - 1) * d.
// Layout: qs[0..16]  -> y[n*16 + m]       (n in 0..5, m in 0..16)
//         qs[16..24] -> y[80 + n*8 + m]   (n in 0..5, m in 0..8)
//         qh[0..2]   -> y[120 + n*2 + h]  (n in 0..4, h in 0..2)

pub const QK_PTQ1_0: usize = 128;
pub const PTQ1_0_BLOCK_BYTES: usize = 28;

const POW3: [u32; 6] = [1, 3, 9, 27, 81, 243];

#[inline]
fn trit(byte: u8, n: usize) -> f32 {
    let q = (byte as u32 * POW3[n]) & 0xFF;
    let xi = (q * 3) >> 8;
    xi as f32 - 1.0
}

/// Dequantize one 28-byte block into 128 f32 values.
pub fn dequant_block(block: &[u8; PTQ1_0_BLOCK_BYTES]) -> [f32; QK_PTQ1_0] {
    let d = half::f16::from_bits(u16::from_le_bytes([block[26], block[27]])).to_f32();
    let mut y = [0f32; QK_PTQ1_0];
    for n in 0..5 {
        for m in 0..16 {
            y[n * 16 + m] = trit(block[m], n) * d;
        }
        for m in 0..8 {
            y[80 + n * 8 + m] = trit(block[16 + m], n) * d;
        }
    }
    for n in 0..4 {
        for h in 0..2 {
            y[120 + n * 2 + h] = trit(block[24 + h], n) * d;
        }
    }
    y
}

/// Dequantize a row of `n_blocks` consecutive blocks into `out` (len = n_blocks * 128).
pub fn dequant_row(row: &[u8], out: &mut [f32]) {
    assert_eq!(row.len() % PTQ1_0_BLOCK_BYTES, 0, "ptq1_0 row bytes not a block multiple");
    assert_eq!(out.len(), row.len() / PTQ1_0_BLOCK_BYTES * QK_PTQ1_0, "ptq1_0 out len mismatch");
    for (b, o) in row.chunks_exact(PTQ1_0_BLOCK_BYTES).zip(out.chunks_exact_mut(QK_PTQ1_0)) {
        let blk: &[u8; PTQ1_0_BLOCK_BYTES] = b.try_into().unwrap();
        o.copy_from_slice(&dequant_block(blk));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::weight_util::{ggml_block_size, ggml_type_size};

    // f16 bits: 0.5 = 0x3800, 2.0 = 0x4000
    const D_HALF: u16 = 0x3800;
    const D_TWO: u16 = 0x4000;

    fn block(qs: [u8; 24], qh: [u8; 2], d: u16) -> [u8; 28] {
        let mut b = [0u8; 28];
        b[..24].copy_from_slice(&qs);
        b[24..26].copy_from_slice(&qh);
        b[26..28].copy_from_slice(&d.to_le_bytes());
        b
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dequant_block_patterns() {
        // all -1 / 0 / +1 with scale 0.5
        let neg = dequant_block(&block([0x00; 24], [0x00; 2], D_HALF));
        assert!(neg.iter().all(|&v| v == -0.5));
        let zero = dequant_block(&block([128; 24], [127; 2], D_HALF));
        assert!(zero.iter().all(|&v| v == 0.0));
        let pos = dequant_block(&block([255; 24], [253; 2], D_HALF));
        assert!(pos.iter().all(|&v| v == 0.5));

        // 5th trit (n=4): qs 129 -> +d, qs 127 -> -d, only at the n=4 positions.
        for (byte, want) in [(129u8, 2.0f32), (127u8, -2.0f32)] {
            for j in 0..24 {
                let mut qs = [128u8; 24];
                qs[j] = byte;
                let y = dequant_block(&block(qs, [127; 2], D_TWO));
                let pos5 = if j < 16 { 64 + j } else { 112 + (j - 16) };
                for (i, &v) in y.iter().enumerate() {
                    let expect = if i == pos5 { want } else { 0.0 };
                    assert_eq!(v, expect, "byte {byte} j {j} element {i}");
                }
            }
        }

        // mixed: encode pseudo-random trits with the encoder formula, expect exact decode
        let mut seed = 12345u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) % 3
        };
        let mut want = [0f32; 128];
        let mut qs = [0u8; 24];
        let mut qh = [0u8; 2];
        for m in 0..16 {
            let t: Vec<u32> = (0..5).map(|_| next()).collect();
            let v = t[0] * 81 + t[1] * 27 + t[2] * 9 + t[3] * 3 + t[4];
            qs[m] = (256 * v).div_ceil(243) as u8;
            for n in 0..5 { want[n * 16 + m] = t[n] as f32 - 1.0; }
        }
        for m in 0..8 {
            let t: Vec<u32> = (0..5).map(|_| next()).collect();
            let v = t[0] * 81 + t[1] * 27 + t[2] * 9 + t[3] * 3 + t[4];
            qs[16 + m] = (256 * v).div_ceil(243) as u8;
            for n in 0..5 { want[80 + n * 8 + m] = t[n] as f32 - 1.0; }
        }
        for h in 0..2 {
            let t: Vec<u32> = (0..4).map(|_| next()).collect();
            let v = t[0] * 27 + t[1] * 9 + t[2] * 3 + t[3];
            qh[h] = (768 * v).div_ceil(243) as u8;
            for n in 0..4 { want[120 + n * 2 + h] = t[n] as f32 - 1.0; }
        }
        let y = dequant_block(&block(qs, qh, D_TWO));
        for i in 0..128 {
            assert_eq!(y[i], want[i] * 2.0, "mixed element {i}");
        }

        // dequant_row over 2 blocks
        let mut row = block([0x00; 24], [0x00; 2], D_HALF).to_vec();
        row.extend_from_slice(&block([255; 24], [253; 2], D_TWO));
        let mut out = vec![0f32; 256];
        dequant_row(&row, &mut out);
        assert!(out[..128].iter().all(|&v| v == -0.5));
        assert!(out[128..].iter().all(|&v| v == 2.0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn type_143_sizes() {
        assert_eq!(ggml_type_size(143), 28);
        assert_eq!(ggml_block_size(143), 128);
        let info = crate::model::gguf::TensorInfo {
            name: "t".into(),
            n_dims: 1,
            dims: vec![128],
            dtype: 143,
            offset: 0,
            n_elements: 128,
            shard: 0,
        };
        assert_eq!(info.dtype_name(), "PTQ1_0");
    }
}
