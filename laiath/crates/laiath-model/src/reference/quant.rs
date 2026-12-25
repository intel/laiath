// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Q4_K / Q6_K block encoders producing the byte layout that `reference::dequant`
//! (`dequantize_q4_k`, `dequantize_q6_k`) decodes. Deterministic, CPU only.
//!
//! Q4_K block (144 B, 256 weights): f16 `d`, f16 `dmin`, 12 B packed 6-bit scales and mins
//! (8 sub-blocks of 32), 128 B nibbles; `x = d*sc*q - dmin*mn`.
//! Q6_K block (210 B): 128 B low nibbles, 64 B high 2-bit pairs, 16 i8 scales (16 weights each),
//! f16 `d`; `x = d*scale*(q - 32)`.

use super::dequant::{BLOCK_Q4_K_SIZE, BLOCK_Q6_K_SIZE, QK_K};

/// f32 -> IEEE half bits, round to nearest even.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut h = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (h & 1) == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

/// IEEE half bits -> f32.
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    match exp {
        0 => {
            let v = man as f32 * (1.0 / 16_777_216.0);
            if sign != 0 { -v } else { v }
        }
        31 => f32::from_bits(sign | 0x7F80_0000 | (man << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (man << 13)),
    }
}

/// BF16 bits -> f32 (exact).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round to f16 precision and return (bits, value as f32).
fn round_f16(x: f32) -> (u16, f32) {
    let bits = f32_to_f16_bits(x);
    (bits, f16_bits_to_f32(bits))
}

/// Quantize `row` (length a multiple of 256) to Q4_K blocks (144 B per 256 weights).
pub fn quantize_q4_k(row: &[f32]) -> Vec<u8> {
    assert!(row.len() % QK_K == 0, "quantize_q4_k: length {} not a multiple of {QK_K}", row.len());
    let mut out = vec![0u8; row.len() / QK_K * BLOCK_Q4_K_SIZE];
    for (src, dst) in row.chunks_exact(QK_K).zip(out.chunks_exact_mut(BLOCK_Q4_K_SIZE)) {
        // Sub-block range: x = scale*q - minv with minv >= 0, q in 0..=15.
        let mut scale = [0f32; 8];
        let mut minv = [0f32; 8];
        for j in 0..8 {
            let s = &src[j * 32..(j + 1) * 32];
            let lo = s.iter().cloned().fold(0f32, f32::min);
            let hi = s.iter().cloned().fold(lo, f32::max);
            scale[j] = (hi - lo) / 15.0;
            minv[j] = -lo;
        }
        let max_scale = scale.iter().cloned().fold(0f32, f32::max);
        let max_min = minv.iter().cloned().fold(0f32, f32::max);
        let (d_bits, d) = round_f16(max_scale / 63.0);
        let (dmin_bits, dmin) = round_f16(max_min / 63.0);
        let mut sc = [0u8; 8];
        let mut mn = [0u8; 8];
        for j in 0..8 {
            if d > 0.0 {
                sc[j] = (scale[j] / d).round().clamp(0.0, 63.0) as u8;
            }
            if dmin > 0.0 {
                mn[j] = (minv[j] / dmin).round().clamp(0.0, 63.0) as u8;
            }
        }
        dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
        dst[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
        let scales = &mut dst[4..16];
        for j in 0..8 {
            if j < 4 {
                scales[j] |= sc[j];
                scales[j + 4] |= mn[j];
            } else {
                scales[j + 4] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4);
                scales[j - 4] |= (sc[j] >> 4) << 6;
                scales[j] |= (mn[j] >> 4) << 6;
            }
        }
        let mut q = [0u8; QK_K];
        for j in 0..8 {
            let step = d * sc[j] as f32;
            let off = dmin * mn[j] as f32;
            if step > 0.0 {
                for l in 0..32 {
                    q[j * 32 + l] = ((src[j * 32 + l] + off) / step).round().clamp(0.0, 15.0) as u8;
                }
            }
        }
        let qs = &mut dst[16..];
        for chunk in 0..4 {
            for l in 0..32 {
                qs[chunk * 32 + l] = q[2 * chunk * 32 + l] | (q[(2 * chunk + 1) * 32 + l] << 4);
            }
        }
    }
    out
}

/// Quantize `row` (length a multiple of 256) to Q6_K blocks (210 B per 256 weights).
pub fn quantize_q6_k(row: &[f32]) -> Vec<u8> {
    assert!(row.len() % QK_K == 0, "quantize_q6_k: length {} not a multiple of {QK_K}", row.len());
    let mut out = vec![0u8; row.len() / QK_K * BLOCK_Q6_K_SIZE];
    for (src, dst) in row.chunks_exact(QK_K).zip(out.chunks_exact_mut(BLOCK_Q6_K_SIZE)) {
        // Sub-block (16 weights) scale: the signed max-abs value maps to q - 32 = -32.
        let mut scale = [0f32; 16];
        for j in 0..16 {
            let s = &src[j * 16..(j + 1) * 16];
            // Seeded with s[0], not 0.0: rustc 1.88.0 at opt-level 3 drops a negative first element
            // from the 0.0-seeded fold, so the sub-block max is lost and its weights clamp.
            let amax = s.iter().cloned().fold(s[0], |a, v| if v.abs() > a.abs() { v } else { a });
            scale[j] = amax / -32.0;
        }
        let max_abs = scale.iter().fold(0f32, |a, v| a.max(v.abs()));
        let (d_bits, d) = round_f16(max_abs / 127.0);
        let mut sc = [0i8; 16];
        if d > 0.0 {
            for j in 0..16 {
                sc[j] = (scale[j] / d).round().clamp(-127.0, 127.0) as i8;
            }
        }
        let mut q = [32u8; QK_K];
        for i in 0..QK_K {
            let step = d * sc[i / 16] as f32;
            if step != 0.0 {
                q[i] = ((src[i] / step).round().clamp(-32.0, 31.0) as i32 + 32) as u8;
            }
        }
        for n in 0..2 {
            for l in 0..32 {
                let q1 = q[128 * n + l];
                let q2 = q[128 * n + l + 32];
                let q3 = q[128 * n + l + 64];
                let q4 = q[128 * n + l + 96];
                dst[64 * n + l] = (q1 & 0xF) | ((q3 & 0xF) << 4);
                dst[64 * n + l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4);
                dst[128 + 32 * n + l] = (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
            }
        }
        for j in 0..16 {
            dst[192 + j] = sc[j] as u8;
        }
        dst[208..210].copy_from_slice(&d_bits.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    // Framework-level reference tests: no workload coupling (same exemption as `dequant.rs` tests).
    use super::*;
    use crate::reference::dequant::{dequantize_q4_k, dequantize_q6_k};

    /// Seeded standard-normal samples (xorshift64 + Box-Muller).
    fn gaussian(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0)
        };
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            let (u1, u2) = (next(), next());
            let r = (-2.0 * u1.ln()).sqrt();
            v.push((r * (2.0 * std::f64::consts::PI * u2).cos()) as f32);
            if v.len() < n {
                v.push((r * (2.0 * std::f64::consts::PI * u2).sin()) as f32);
            }
        }
        v
    }

    fn rel_rmse(dec: &[f64], r: &[f32]) -> f64 {
        let (mut e, mut d) = (0f64, 0f64);
        for (a, b) in dec.iter().zip(r) {
            let b = *b as f64;
            e += (a - b) * (a - b);
            d += b * b;
        }
        if d == 0.0 { if e == 0.0 { 0.0 } else { f64::INFINITY } } else { (e / d).sqrt() }
    }

    fn decode(bytes: &[u8], bsz: usize, q6: bool) -> Vec<f64> {
        let mut out = Vec::new();
        let mut buf = [0f64; QK_K];
        for blk in bytes.chunks_exact(bsz) {
            if q6 { dequantize_q6_k(blk, &mut buf) } else { dequantize_q4_k(blk, &mut buf) }
            out.extend_from_slice(&buf);
        }
        out
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn quant_q4k_roundtrip() {
        let row = gaussian(4 * QK_K, 0x9E37_79B9_7F4A_7C15);
        let bytes = quantize_q4_k(&row);
        assert_eq!(bytes.len(), 4 * BLOCK_Q4_K_SIZE);
        assert_eq!(bytes, quantize_q4_k(&row), "deterministic");
        let rel = rel_rmse(&decode(&bytes, BLOCK_Q4_K_SIZE, false), &row);
        eprintln!("quant_q4k rel_rmse={rel:.6}");
        assert!(rel > 0.0 && rel <= 0.10, "rel_rmse {rel}");
        // 945 = 15 * 63: d = 1, sc = 63, q = 15 are all exact.
        let c = vec![945f32; QK_K];
        assert_eq!(decode(&quantize_q4_k(&c), BLOCK_Q4_K_SIZE, false), vec![945f64; QK_K]);
        let z = vec![0f32; QK_K];
        assert_eq!(decode(&quantize_q4_k(&z), BLOCK_Q4_K_SIZE, false), vec![0f64; QK_K]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn quant_q6k_roundtrip() {
        let row = gaussian(4 * QK_K, 0x1234_5678_9ABC_DEF1);
        let bytes = quantize_q6_k(&row);
        assert_eq!(bytes.len(), 4 * BLOCK_Q6_K_SIZE);
        assert_eq!(bytes, quantize_q6_k(&row), "deterministic");
        let rel = rel_rmse(&decode(&bytes, BLOCK_Q6_K_SIZE, true), &row);
        eprintln!("quant_q6k rel_rmse={rel:.6}");
        assert!(rel > 0.0 && rel <= 0.0235, "rel_rmse {rel}");
        // 4064 = 32 * 127: d = 1, scale = -127, q = 0 are all exact.
        let c = vec![4064f32; QK_K];
        assert_eq!(decode(&quantize_q6_k(&c), BLOCK_Q6_K_SIZE, true), vec![4064f64; QK_K]);
        let z = vec![0f32; QK_K];
        assert_eq!(decode(&quantize_q6_k(&z), BLOCK_Q6_K_SIZE, true), vec![0f64; QK_K]);
        // Negative sub-block max as the first element (dropped by the 0.0-seeded fold under
        // rustc 1.88.0 -O3): -4064 = 127 * -32 decodes exactly with d = 1, sc = 127, q - 32 = -32.
        let mut f = vec![1f32; QK_K];
        for j in 0..16 {
            f[j * 16] = -4064.0;
        }
        let dec = decode(&quantize_q6_k(&f), BLOCK_Q6_K_SIZE, true);
        for j in 0..16 {
            assert_eq!(dec[j * 16], f[j * 16] as f64, "sub-block {j} first element");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn quant_f16_helpers_match_half() {
        for &x in &[0.0f32, -0.0, 1.0, -1.5, 3.14159, 1e-6, 6e-8, 65504.0, 70000.0, 1e-9, 0.333333] {
            assert_eq!(f32_to_f16_bits(x), half::f16::from_f32(x).to_bits(), "x={x}");
        }
        for h in [0u16, 1, 0x3C00, 0x7BFF, 0x0400, 0x83FF, 0xC000] {
            assert_eq!(f16_bits_to_f32(h), half::f16::from_bits(h).to_f32(), "h={h:#x}");
        }
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
    }
}
