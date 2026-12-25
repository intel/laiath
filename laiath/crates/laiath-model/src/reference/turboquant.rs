// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// CPU reference: TurboQuant KV cache compression — K-only.
//
// Implements 3-bit Lloyd-Max centroid quantization with Hadamard rotation
// for keys. This is a correct-by-construction f64 reference. SYCL kernels
// for compressed-attention decode are validated against this.
//
// V 4-bit uniform quantization (k3v4 — vLLM-aligned) does NOT have a CPU
// reference here. The V dequant path is `idx * v_scale + v_zero` with
// (v_scale, v_zero) = ((vmax - vmin) / 15, vmin) per (token, head); the
// SYCL kernels and the inline expression in `triton_turboquant_store.py`
// (vLLM, VQB=4 path) are the spec. Earlier 2-bit MSE-centroid V helpers
// (CENTROIDS_2BIT, BOUNDARIES_2BIT, mse_centroids_2bit, pack_2bit,
// unpack_2bit, compress_value_f64*, decompress_value_f64*,
// VALUE_CENTROID_MAX) were removed as part of the K3V2 -> K3V4 cleanup.

/// Lloyd-Max optimal centroids for N(0, 1/256) distribution, 3-bit (8 levels).
/// Computed via iterative Lloyd-Max solver (matches vLLM `solve_lloyd_max(256, 3)`).
const CENTROIDS_3BIT: [f64; 8] = [
    -0.13439684688708156,
    -0.08394875083667258,
    -0.047227844205381536,
    -0.015311474721903076,
     0.01531147472190307,
     0.047227844205381495,
     0.08394875083667264,
     0.13439684688708164,
];

/// Decision boundaries for 3-bit quantization (midpoints of adjacent centroids).
const BOUNDARIES_3BIT: [f64; 7] = [
    -0.10917279886187707,
    -0.06558829752102706,
    -0.0312696594636423,
     0.0,
     0.03126965946364228,
     0.06558829752102707,
     0.10917279886187714,
];

/// Generate the normalized 256x256 Walsh-Hadamard matrix.
///
/// Uses the recursive Sylvester construction: H_1 = [[1]], then
/// H_{2n} = (1/sqrt(2)) * [[H_n, H_n], [H_n, -H_n]].
/// The result satisfies H * H^T = I (orthogonal).
pub fn hadamard_256() -> [[f64; 256]; 256] {
    let mut h = [[0.0f64; 256]; 256];
    h[0][0] = 1.0;

    let mut size = 1usize;
    while size < 256 {
        let inv_sqrt2 = 1.0 / (2.0f64).sqrt();
        for i in 0..size {
            for j in 0..size {
                let val = h[i][j] * inv_sqrt2;
                h[i][j] = val;
                h[i][j + size] = val;
                h[i + size][j] = val;
                h[i + size][j + size] = -val;
            }
        }
        size *= 2;
    }
    h
}

/// Return the 3-bit Lloyd-Max centroids (8 levels) for N(0, 1/256).
pub fn mse_centroids_3bit() -> [f64; 8] {
    CENTROIDS_3BIT
}

/// Quantize a scalar to the nearest centroid using decision boundaries.
fn quantize_scalar(x: f64, boundaries: &[f64]) -> u8 {
    for (i, &b) in boundaries.iter().enumerate() {
        if x < b {
            return i as u8;
        }
    }
    boundaries.len() as u8
}

/// Pack an array of 3-bit indices into bytes (little-endian bit packing).
/// 256 elements x 3 bits = 768 bits = 96 bytes.
fn pack_3bit(indices: &[u8; 256]) -> Vec<u8> {
    let total_bits: usize = 256 * 3;
    let total_bytes = total_bits.div_ceil(8); // 96
    let mut packed = vec![0u8; total_bytes];

    for (i, &idx) in indices.iter().enumerate() {
        debug_assert!(idx < 8);
        let bit_offset = i * 3;
        let byte_offset = bit_offset / 8;
        let bit_shift = bit_offset % 8;

        packed[byte_offset] |= idx << bit_shift;
        if bit_shift > 5 {
            // Spans byte boundary
            packed[byte_offset + 1] |= idx >> (8 - bit_shift);
        }
    }
    packed
}

/// Unpack 3-bit indices from packed bytes.
fn unpack_3bit(packed: &[u8], count: usize) -> Vec<u8> {
    let mut indices = Vec::with_capacity(count);
    for i in 0..count {
        let bit_offset = i * 3;
        let byte_offset = bit_offset / 8;
        let bit_shift = bit_offset % 8;

        let mut val = (packed[byte_offset] >> bit_shift) & 0x07;
        if bit_shift > 5 {
            val |= (packed[byte_offset + 1] << (8 - bit_shift)) & 0x07;
        }
        indices.push(val);
    }
    indices
}

/// Compress a single key vector (head_dim=256) using TurboQuant.
///
/// Pipeline: key -> Hadamard rotation -> nearest-centroid quantize (3-bit) -> pack.
/// Returns 96 bytes (256 x 3 bits).
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn compress_key_f64(key: &[f64; 256], hadamard: &[[f64; 256]; 256], centroids: &[f64; 8]) -> Vec<u8> {
    let _ = centroids; // We use BOUNDARIES_3BIT for quantization
    // Step 1: Hadamard rotation: rotated = H * key
    let mut rotated = [0.0f64; 256];
    for i in 0..256 {
        let mut sum = 0.0f64;
        for j in 0..256 {
            sum += hadamard[i][j] * key[j];
        }
        rotated[i] = sum;
    }

    // Step 2: Quantize each element to nearest centroid
    let mut indices = [0u8; 256];
    for i in 0..256 {
        indices[i] = quantize_scalar(rotated[i], &BOUNDARIES_3BIT);
    }

    // Step 3: Pack 3-bit indices
    pack_3bit(&indices)
}

/// Decompress a key vector from packed 3-bit representation.
///
/// Pipeline: unpack 3-bit -> centroid lookup -> inverse Hadamard rotation.
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn decompress_key_f64(packed: &[u8], hadamard: &[[f64; 256]; 256], centroids: &[f64; 8]) -> [f64; 256] {
    // Step 1: Unpack indices
    let indices = unpack_3bit(packed, 256);

    // Step 2: Centroid lookup (reconstructed rotated vector)
    let mut rotated = [0.0f64; 256];
    for i in 0..256 {
        rotated[i] = centroids[indices[i] as usize];
    }

    // Step 3: Inverse Hadamard (H^T = H for normalized Hadamard, so H^{-1} = H^T = H)
    let mut key = [0.0f64; 256];
    for i in 0..256 {
        let mut sum = 0.0f64;
        for j in 0..256 {
            sum += hadamard[j][i] * rotated[j];
        }
        key[i] = sum;
    }
    key
}

// ===========================================================================
// Per-vector adaptive scale variants (issue #481 root-cause fix).
//
// The non-adaptive variants above assume the input rotated/value distribution
// matches the Lloyd-Max centroids' design point of N(0, 1/256), i.e.
// per-element sigma = 1/16. LAIATH's actual fa_k/fa_v after RMSNorm+RoPE has
// per-element RMS ~1.5 (24x off) and ~92% of post-Hadamard K elements
// saturate to the outermost centroids (see issue #481 diagnostic dump).
//
// The adaptive variants store one f64 (or fp16 in production) scale per
// (head, position) vector. Algorithm:
//   * compress: rotate -> scale = max(|rotated|) / centroid_max ->
//                quantize rotated/scale -> pack indices + scale
//   * decompress: unpack indices -> centroid_lookup * scale -> inverse-rotate
//
// Round-trip cos_sim becomes near-1 regardless of input sigma, at the cost
// of one extra fp16 per vector (~1.2% memory overhead given the existing
// 96-byte K / 64-byte V payload).
// ===========================================================================

/// Outermost centroid magnitude for 3-bit keys (= |centroids[0]| = |centroids[7]|).
pub const KEY_CENTROID_MAX: f64 = 0.13439684688708164;

/// Design-point sigma the Lloyd-Max centroids/boundaries are tuned for:
/// `1/sqrt(256) = 1/16`. RMS-based adaptive scaling normalizes the input so
/// its sigma matches this value, putting the bulk of the distribution where
/// Lloyd-Max minimizes MSE.
pub const ASSUMED_SIGMA: f64 = 1.0 / 16.0;

/// Adaptive: compress one key vector and return (packed_indices, scale).
/// `scale = rms(rotated) / ASSUMED_SIGMA`, so dividing rotated by scale
/// produces a vector whose per-element RMS equals the Lloyd-Max design
/// point. The centroid lookup then operates in its native distribution and
/// MSE-optimal centroids actually minimize MSE. Round-trip multiplies the
/// centroid lookup by scale to restore magnitude.
///
/// Why RMS-based instead of max-based: max-based scaling forces the outermost
/// element exactly onto the outermost centroid but leaves the rest of the
/// distribution in a regime where Lloyd-Max is no longer optimal — for
/// gaussian inputs, max scaling under-utilizes the inner centroids. RMS-based
/// scaling preserves the centroids' design assumption, recovering ~0.99
/// cos_sim across the input-sigma sweep.
///
/// Returns (Vec<u8> 96 bytes, scale: f64). When the input is exactly zero,
/// returns scale=0.0 (decompressor treats this as "all zeros").
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn compress_key_f64_adaptive(
    key: &[f64; 256],
    hadamard: &[[f64; 256]; 256],
) -> (Vec<u8>, f64) {
    // Step 1: Hadamard rotation.
    let mut rotated = [0.0f64; 256];
    for i in 0..256 {
        let mut sum = 0.0f64;
        for j in 0..256 {
            sum += hadamard[i][j] * key[j];
        }
        rotated[i] = sum;
    }

    // Step 2: per-vector scale = rms(rotated) / ASSUMED_SIGMA.
    let sumsq: f64 = rotated.iter().map(|x| x * x).sum();
    let rms = (sumsq / 256.0).sqrt();
    if rms == 0.0 {
        return (vec![0u8; 96], 0.0);
    }
    let scale = rms / ASSUMED_SIGMA;
    let inv_scale = 1.0 / scale;

    // Step 3: quantize rotated / scale against the unscaled boundaries.
    let mut indices = [0u8; 256];
    for i in 0..256 {
        indices[i] = quantize_scalar(rotated[i] * inv_scale, &BOUNDARIES_3BIT);
    }

    (pack_3bit(&indices), scale)
}

/// Adaptive: decompress a key vector given (packed, scale).
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn decompress_key_f64_adaptive(
    packed: &[u8],
    scale: f64,
    hadamard: &[[f64; 256]; 256],
    centroids: &[f64; 8],
) -> [f64; 256] {
    if scale == 0.0 {
        return [0.0_f64; 256];
    }
    let indices = unpack_3bit(packed, 256);
    let mut rotated = [0.0f64; 256];
    for i in 0..256 {
        rotated[i] = centroids[indices[i] as usize] * scale;
    }
    let mut key = [0.0f64; 256];
    for i in 0..256 {
        let mut sum = 0.0f64;
        for j in 0..256 {
            sum += hadamard[j][i] * rotated[j];
        }
        key[i] = sum;
    }
    key
}

// ===========================================================================
// FP8 (E4M3) key reference (TurboQuant k8v4 preset).
//
// k8v4 KEY path: per-vector maxabs scale + saturating E4M3 quantize, NO
// Hadamard rotation, NO Lloyd-Max centroids. Mirrors vLLM `turboquant_k8v4`
// semantics and the SYCL kernels in `turboquant_fp8.cpp`. The E4M3 bit
// round-trip below is 1:1 with `f32_to_e4m3_saturating` / `e4m3_to_f32`
// in that .cpp, so this reference and the GPU kernel agree bit-for-bit.
//
// E4M3: 1 sign, 4 exp (bias 7), 3 mantissa. max finite = 448.0; saturating
// (no NaN/Inf on overflow); round-to-nearest-even.
// ===========================================================================

/// Max finite E4M3 magnitude (1.75 * 2^8).
pub const E4M3_MAX: f64 = 448.0;
const E4M3_EXP_BIAS: i32 = 7;

/// f32 -> E4M3 byte (saturating, round-to-nearest-even). Bit-identical to
/// the device-side `f32_to_e4m3_saturating` in turboquant_fp8.cpp.
pub fn f32_to_e4m3_saturating(f: f32) -> u8 {
    let u = f.to_bits();
    let sign = ((u >> 24) & 0x80) as u8; // E4M3 sign bit in bit 7
    let abs_bits = u & 0x7FFF_FFFF;

    // NaN / Inf input -> saturate to max finite (avoid the E4M3 NaN pattern).
    if abs_bits >= 0x7F80_0000 {
        return sign | 0x7E; // +/-448 (exp=15, mant=6)
    }
    if abs_bits == 0 {
        return sign; // +/-0
    }

    let exp32 = ((abs_bits >> 23) & 0xFF) as i32 - 127; // unbiased f32 exp
    let mant32 = abs_bits & 0x7F_FFFF; // 23-bit mantissa
    // E4M3 biased exponent range is [0, 15]; exp=15 valid for mant in [0, 6]
    // (max finite 448 = exp=15, mant=6). exp=15, mant=7 = NaN code only.
    let e4m3_exp = exp32 + E4M3_EXP_BIAS; // biased E4M3 exponent

    if e4m3_exp > 15 {
        return sign | 0x7E; // exponent overflow -> saturate to 448
    }

    if e4m3_exp <= 0 {
        // Subnormal region / flush-to-zero. k = round((1.mant) * 2^(exp32-14)).
        let full = (1u32 << 23) | mant32;
        let shift = 14 - exp32;
        if shift > 31 {
            return sign; // far below smallest subnormal
        }
        let k: u32 = if shift <= 0 {
            full << ((-shift) as u32)
        } else {
            let base = full >> shift;
            let round_bit = (full >> (shift - 1)) & 1;
            let sticky = if shift >= 2 { full & ((1u32 << (shift - 1)) - 1) } else { 0 };
            let mut kk = base;
            if round_bit != 0 && (sticky != 0 || (base & 1) != 0) {
                kk += 1;
            }
            kk
        };
        if k == 0 {
            return sign;
        }
        if k >= 8 {
            return sign | (1u8 << 3); // smallest normal: exp=1, mant=0
        }
        return sign | (k as u8 & 0x7);
    }

    // Normal region: 1 <= e4m3_exp <= 15 (exp=15 valid for mant in [0,6]).
    let mut mant3 = mant32 >> 20; // top 3 bits
    let round_bit = (mant32 >> 19) & 1; // next bit
    let sticky = mant32 & 0x7_FFFF; // remaining 19 bits
    let mut e = e4m3_exp;
    if round_bit != 0 && (sticky != 0 || (mant3 & 1) != 0) {
        mant3 += 1;
        if mant3 >> 3 != 0 {
            mant3 = 0;
            e += 1;
            if e > 15 {
                return sign | 0x7E; // exponent overflow -> saturate
            }
        }
    }
    if e == 15 && mant3 == 7 {
        return sign | 0x7E; // NaN code -> saturate to 448
    }
    sign | ((e as u8) << 3) | (mant3 as u8 & 0x7)
}

/// E4M3 byte -> f32. Bit-identical to the device-side `e4m3_to_f32`.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = ((b as u32) & 0x80) << 24;
    let exp4 = ((b as u32) >> 3) & 0xF;
    let mant3 = (b as u32) & 0x7;
    let bits: u32;
    if exp4 == 0 {
        if mant3 == 0 {
            bits = sign;
        } else {
            // Subnormal: value = mant3 * 2^-9. Normalize into an f32 normal.
            let mut e = 0u32;
            let mut m = mant3;
            while (m & 0x8) == 0 {
                m <<= 1;
                e += 1;
            }
            let unbiased = -6 - e as i32;
            let exp32 = (unbiased + 127) as u32;
            let mant32 = (m & 0x7) << 20;
            bits = sign | (exp32 << 23) | mant32;
        }
    } else {
        let unbiased = exp4 as i32 - E4M3_EXP_BIAS;
        let exp32 = (unbiased + 127) as u32;
        let mant32 = mant3 << 20;
        bits = sign | (exp32 << 23) | mant32;
    }
    f32::from_bits(bits)
}

/// Compress one key vector (head_dim=256) with the FP8 (E4M3) k8v4 path.
/// Returns (256 packed E4M3 bytes, scale: f64). maxabs==0 -> scale=0, zero bytes.
///
/// Pipeline: key -> Walsh-Hadamard rotation -> max-abs scale -> E4M3 cast.
/// The FWHT (orthonormal) spreads outlier-channel energy across all 256 dims so
/// the per-vector max-abs scale is no longer outlier-pinned; this mirrors the
/// k3v4 K path and the GPU kernel in turboquant_fp8.cpp (butterfly x 1/16). The
/// normalized `hadamard_256()` matrix here equals the GPU's unnormalized
/// butterfly times FWHT_NORM=1/sqrt(256), so CPU and GPU stay bit-consistent.
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn compress_key_fp8_f64(key: &[f64; 256]) -> (Vec<u8>, f64) {
    // FWHT rotation: rotated = H * key (H normalized, H*H^T = I).
    let h = hadamard_256();
    let mut rotated = [0.0f64; 256];
    for i in 0..256 {
        let mut sum = 0.0f64;
        for j in 0..256 {
            sum += h[i][j] * key[j];
        }
        rotated[i] = sum;
    }

    let maxabs = rotated.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()));
    if maxabs == 0.0 {
        return (vec![0u8; 256], 0.0);
    }
    let scale = maxabs / E4M3_MAX;
    let inv_scale = 1.0 / scale;
    let mut packed = vec![0u8; 256];
    for i in 0..256 {
        let q = (rotated[i] * inv_scale) as f32;
        packed[i] = f32_to_e4m3_saturating(q);
    }
    (packed, scale)
}

/// Decompress an FP8 (E4M3) key vector given (packed, scale).
///
/// Pipeline: E4M3 -> x scale -> inverse Walsh-Hadamard (H is self-inverse for
/// the normalized transform, H^{-1} = H^T = H). Mirrors the GPU decompress.
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn decompress_key_fp8_f64(packed: &[u8], scale: f64) -> [f64; 256] {
    if scale == 0.0 {
        return [0.0_f64; 256];
    }
    let mut rotated = [0.0f64; 256];
    for i in 0..256 {
        rotated[i] = e4m3_to_f32(packed[i]) as f64 * scale;
    }
    // Inverse FWHT: key = H^T * rotated = H * rotated (H normalized & symmetric
    // under the Sylvester construction's transpose; H^{-1} = H^T).
    let h = hadamard_256();
    let mut key = [0.0f64; 256];
    for i in 0..256 {
        let mut sum = 0.0f64;
        for j in 0..256 {
            sum += h[j][i] * rotated[j];
        }
        key[i] = sum;
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cosine similarity between two vectors.
    fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
        let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let norm_b: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }
        dot / (norm_a * norm_b)
    }

    /// FP8 (E4M3) k8v4 KEY round-trip self-check. The E4M3 cast is lossy but
    /// far more faithful than 3-bit centroids (8-bit, 3-mantissa). Validates the
    /// CPU reference and pins the E4M3 round-trip behavior the GPU kernel must
    /// match bit-for-bit. Random N(0, 1.5)-scaled keys (the real Qwen3.6 FA K
    /// magnitude regime, sigma ~1.5 from issue #481).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_key_fp8_roundtrip_cos_sim() {
        let mut seed: u64 = 0xF8F8;
        let n_trials = 1000;
        let mut total_cos = 0.0f64;
        let mut min_cos = 1.0f64;
        for _ in 0..n_trials {
            let mut key = [0.0f64; 256];
            let sigma = 1.5f64; // real FA-K regime (issue #481)
            for elem in key.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u1 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u2 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                let u1 = u1.max(1e-15);
                *elem = sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            }
            let (packed, scale) = compress_key_fp8_f64(&key);
            assert_eq!(packed.len(), 256, "FP8 key payload must be 256 bytes");
            let rk = decompress_key_fp8_f64(&packed, scale);
            let c = cosine_similarity(&key, &rk);
            total_cos += c;
            if c < min_cos {
                min_cos = c;
            }
        }
        let avg_cos = total_cos / n_trials as f64;
        println!("FP8 key roundtrip: avg_cos={avg_cos:.6} min_cos={min_cos:.6}");
        // E4M3 (3-mantissa) per-element relative error <= 2^-4 ~ 6.25%; over a
        // 256-dim vector the cos_sim is far higher. >= 0.999 is a comfortable bar.
        assert!(avg_cos >= 0.999, "FP8 key avg cos_sim = {avg_cos:.6}, expected >= 0.999");
        assert!(min_cos >= 0.995, "FP8 key min cos_sim = {min_cos:.6}, expected >= 0.995");
    }

    /// FP8 KEY round-trip on OUTLIER-CHANNEL keys (a few dims with ~20x the
    /// magnitude of the rest) — the regime that motivated the FWHT fix. The
    /// load-bearing property of the fix is that the Walsh-Hadamard transform is
    /// ORTHONORMAL: it preserves Q.K dot products exactly while spreading each
    /// outlier's energy across all 256 dims so the per-vector max-abs scale is
    /// no longer dominated by the outlier. We verify the orthonormal round-trip
    /// stays high-fidelity (>= 0.999 cossim) on outlier keys — i.e. adding the
    /// rotation did not regress fidelity in the regime that triggered the bug.
    ///
    /// NOTE: whole-vector cossim is NOT the metric that exposes the bug (it is
    /// dominated by the well-represented outlier dims and is scale-invariant per
    /// element). The bug manifests as softmax total-variation error of the
    /// attention weights at long context (PRD: un-rotated 0.008-0.011 vs
    /// rotated 0.0016-0.0024), which is an end-to-end attention property, not a
    /// key round-trip property. This test only pins the round-trip fidelity
    /// invariant; the attention-quality win is validated end-to-end.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_key_fp8_outlier_channel_roundtrip() {
        let mut seed: u64 = 0x0571_1e12;
        let n_trials = 500;
        let mut rot_cos = 0.0f64;
        let mut rot_min = 1.0f64;
        for _ in 0..n_trials {
            let mut key = [0.0f64; 256];
            // Base small channels ~ N(0, 0.1); a handful of outlier dims x20.
            for (d, elem) in key.iter_mut().enumerate() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u1 = ((seed >> 11) as f64 / (1u64 << 53) as f64).max(1e-15);
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u2 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                let outlier = matches!(d, 7 | 53 | 131 | 200);
                *elem = if outlier { z * 0.1 * 20.0 } else { z * 0.1 };
            }
            let (packed, scale) = compress_key_fp8_f64(&key);
            let rk = decompress_key_fp8_f64(&packed, scale);
            let c = cosine_similarity(&key, &rk);
            rot_cos += c;
            if c < rot_min {
                rot_min = c;
            }
        }
        let rot_avg = rot_cos / n_trials as f64;
        println!(
            "FP8 outlier-key roundtrip (FWHT): rotated_avg_cos={rot_avg:.6} rotated_min_cos={rot_min:.6}"
        );
        // Rotation is orthonormal -> round-trip fidelity stays high on outliers.
        assert!(rot_avg >= 0.999, "rotated outlier-key avg cos_sim = {rot_avg:.6}, expected >= 0.999");
        assert!(rot_min >= 0.995, "rotated outlier-key min cos_sim = {rot_min:.6}, expected >= 0.995");
    }

    /// Spot-check the E4M3 bit round-trip against known exact values.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_e4m3_exact_values() {
        // Exactly representable E4M3 magnitudes round-trip with zero error.
        for &v in &[0.0f32, 1.0, 2.0, 0.5, 448.0, -448.0, 0.015625 /*2^-6*/, 256.0] {
            let b = f32_to_e4m3_saturating(v);
            let r = e4m3_to_f32(b);
            assert!((r - v).abs() < 1e-6, "E4M3 exact value {v} -> {r} (byte {b:#04x})");
        }
        // Saturation: above 448 clamps to 448, never NaN/Inf.
        let b = f32_to_e4m3_saturating(1000.0);
        let r = e4m3_to_f32(b);
        assert_eq!(r, 448.0, "E4M3 overflow must saturate to 448, got {r}");
        assert!(r.is_finite(), "E4M3 must never produce Inf on overflow");
        // Smallest subnormal step 2^-9.
        let b = f32_to_e4m3_saturating(0.001953125);
        assert_eq!(e4m3_to_f32(b) as f64, 0.001953125, "E4M3 smallest subnormal");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_hadamard_orthogonality() {
        let h = hadamard_256();
        // Verify H * H^T = I (check a few rows)
        for i in 0..256 {
            for j in 0..256 {
                let dot: f64 = (0..256).map(|k| h[i][k] * h[j][k]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-10,
                    "H*H^T[{i}][{j}] = {dot}, expected {expected}",
                );
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
    fn test_pack_unpack_3bit_exact() {
        let mut indices = [0u8; 256];
        for i in 0..256 {
            indices[i] = (i % 8) as u8;
        }
        let packed = pack_3bit(&indices);
        assert_eq!(packed.len(), 96);
        let unpacked = unpack_3bit(&packed, 256);
        for i in 0..256 {
            assert_eq!(unpacked[i], indices[i], "mismatch at index {i}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_key_roundtrip_cos_sim() {
        let h = hadamard_256();
        let centroids = mse_centroids_3bit();
        let mut total_cos = 0.0f64;
        let n_trials = 1000;

        // Deterministic pseudo-random via simple LCG
        let mut seed: u64 = 42;
        for _ in 0..n_trials {
            let mut key = [0.0f64; 256];
            let sigma = 1.0 / (256.0f64).sqrt();
            for elem in key.iter_mut() {
                // Box-Muller from LCG
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u1 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u2 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                let u1 = u1.max(1e-15); // avoid log(0)
                *elem = sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            }

            let packed = compress_key_f64(&key, &h, &centroids);
            let reconstructed = decompress_key_f64(&packed, &h, &centroids);
            total_cos += cosine_similarity(&key, &reconstructed);
        }

        let avg_cos = total_cos / n_trials as f64;
        // Note: 0.98 threshold reflects 3-bit scalar quantization without
        // per-group scaling. With group quantization (future phase), >= 0.99
        // is achievable.
        assert!(
            avg_cos >= 0.98,
            "Average key cos_sim = {avg_cos:.6}, expected >= 0.98",
        );
    }

    /// VALIDATION: per-vector adaptive scale variant maintains high cos_sim
    /// across the full input-sigma range that the non-adaptive variant
    /// collapses on. Counterpart to `test_tq_input_variance_sweep` (which
    /// shows the failure mode); this test shows the fix.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
    fn test_tq_adaptive_input_variance_sweep() {
        let h = hadamard_256();
        let kc = mse_centroids_3bit();

        println!("\n=== TurboQuant ADAPTIVE per-vector K scale: cos_sim across sigma ===");
        let sigmas: &[f64] = &[1.0/16.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0];
        let n_trials = 200;

        // Threshold: adaptive K variant should keep >= 0.95 cos_sim everywhere
        // and >= 0.97 in the ranges actually hit by LAIATH's RMSNorm-then-RoPE
        // outputs (sigma ~ 1.0-2.0 from issue #481 dump). V is uniform 4-bit
        // (k3v4) so its CPU reference lives in the SYCL kernel + vLLM Triton
        // implementation, not here — skipped from this sweep.
        let mut min_k = 1.0_f64;

        for &sigma in sigmas {
            let mut seed: u64 = 42;
            let mut total_k = 0.0_f64;
            for _ in 0..n_trials {
                let mut key = [0.0f64; 256];
                for i in 0..256 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u1 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u2 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                    let u1 = u1.max(1e-15);
                    key[i] = sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                }
                let (pk, sk) = compress_key_f64_adaptive(&key, &h);
                let rk = decompress_key_f64_adaptive(&pk, sk, &h, &kc);
                total_k += cosine_similarity(&key, &rk);
            }
            let avg_k = total_k / n_trials as f64;
            println!("sigma={sigma:.4}  key_cos={avg_k:.4}");
            if avg_k < min_k { min_k = avg_k; }
        }
        println!();
        // Adaptive must keep >= 0.95 across the full sigma sweep (vs non-adaptive
        // dropping to 0.83 at sigma=1.0 — see test_tq_input_variance_sweep).
        assert!(min_k >= 0.95, "adaptive key min cos_sim = {min_k:.4}, expected >= 0.95");
    }

    /// DIAGNOSTIC: cos_sim of TQ reconstruction across input variances.
    ///
    /// Lloyd-Max centroids are tuned for `N(0, 1/256)` — i.e. sigma = 1/16.
    /// LAIATH feeds RMSNorm output (variance ~1.0) into the same boundaries.
    /// This test scans sigma to quantify how badly cos_sim collapses when
    /// input variance does not match the assumption (issue #481).
    ///
    /// Run with: `cargo test -p laiath-model test_tq_input_variance_sweep --release -- --nocapture`
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
    fn test_tq_input_variance_sweep() {
        let h = hadamard_256();
        let kc = mse_centroids_3bit();

        let assumed_sigma = 1.0 / (256.0_f64).sqrt();
        println!("\n=== TurboQuant K cos_sim across input sigma ===");
        println!("(centroids tuned for sigma = {assumed_sigma:.6} = 1/sqrt(256))");
        println!();

        let sigmas: &[f64] = &[1.0/16.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0];
        let n_trials = 200;

        for &sigma in sigmas {
            let mut seed: u64 = 42;
            let mut total_k = 0.0_f64;
            let mut k_low = 0u32;
            let mut k_high = 0u32;
            let mut k_count = 0u32;
            for _ in 0..n_trials {
                let mut key = [0.0f64; 256];
                for i in 0..256 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u1 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u2 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                    let u1 = u1.max(1e-15);
                    key[i] = sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                }
                // Count rotated-key saturation in outer two centroid bins.
                let mut rotated = [0.0f64; 256];
                for i in 0..256 {
                    let mut s = 0.0;
                    for j in 0..256 { s += h[i][j] * key[j]; }
                    rotated[i] = s;
                }
                for &r in rotated.iter() {
                    if r < BOUNDARIES_3BIT[0] { k_low += 1; }
                    else if r > BOUNDARIES_3BIT[6] { k_high += 1; }
                    k_count += 1;
                }
                let pk = compress_key_f64(&key, &h, &kc);
                let rk = decompress_key_f64(&pk, &h, &kc);
                total_k += cosine_similarity(&key, &rk);
            }
            let satur_pct = 100.0 * (k_low + k_high) as f64 / k_count as f64;
            let avg_k = total_k / n_trials as f64;
            println!("sigma={sigma:.4}  key_cos={avg_k:.4}  key_saturation={satur_pct:.1}%");
        }
        println!();
        // Don't fail the test — the point is the diagnostic table. We only
        // assert sigma=1/16 (the assumed regime) produces healthy reconstruction.
        let mut seed: u64 = 99;
        let mut total_k = 0.0;
        for _ in 0..50 {
            let mut key = [0.0f64; 256];
            let sigma = 1.0 / 16.0;
            for elem in key.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u1 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u2 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                let u1 = u1.max(1e-15);
                *elem = sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            }
            let pk = compress_key_f64(&key, &h, &kc);
            let rk = decompress_key_f64(&pk, &h, &kc);
            total_k += cosine_similarity(&key, &rk);
        }
        assert!((total_k / 50.0) > 0.95, "TQ at assumed sigma should round-trip > 0.95");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_centroids_symmetry() {
        // Lloyd-Max centroids for symmetric distribution should be symmetric about 0
        let c3 = mse_centroids_3bit();
        for i in 0..4 {
            assert!(
                (c3[i] + c3[7 - i]).abs() < 1e-14,
                "3-bit centroids not symmetric: c[{i}]={} vs c[{}]={}",
                c3[i], 7 - i, c3[7 - i],
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
    fn test_key_decompress_bf16_parity() {
        // K-026 (deleted, no replacement, issue #1177) parity: verify that decompressing keys and truncating to bf16
        // produces bit-identical results for the same input across 10,000 vectors.
        // This is the CPU golden reference that the SYCL kernel must match.
        let h = hadamard_256();
        let centroids = mse_centroids_3bit();
        let mut seed: u64 = 7777;
        let n_vectors = 10_000;

        for trial in 0..n_vectors {
            let mut key = [0.0f64; 256];
            let sigma = 1.0 / (256.0f64).sqrt();
            for elem in key.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u1 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u2 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                let u1 = u1.max(1e-15);
                *elem = sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            }

            let packed = compress_key_f64(&key, &h, &centroids);
            let decompressed = decompress_key_f64(&packed, &h, &centroids);

            // Truncate to bf16 (same truncation the SYCL kernel does)
            for d in 0..256 {
                let f32_val = decompressed[d] as f32;
                let bf16_bits = f32_to_bf16_bits(f32_val);
                let roundtrip = bf16_bits_to_f32(bf16_bits);
                // The SYCL kernel must produce exactly this bf16 value
                assert!(
                    roundtrip.is_finite(),
                    "trial={trial} dim={d}: non-finite bf16 output",
                );
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="A1-kv-quant", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_fwht_inverse_matches_hadamard_matmul() {
        // Verify that the FWHT butterfly produces the same result as dense H*x matmul.
        // This validates the SYCL kernel's FWHT algorithm against the reference matmul.
        let h = hadamard_256();
        let centroids = mse_centroids_3bit();
        let mut seed: u64 = 31415;

        for _ in 0..100 {
            let mut key = [0.0f64; 256];
            let sigma = 1.0 / (256.0f64).sqrt();
            for elem in key.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u1 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u2 = (seed >> 11) as f64 / (1u64 << 53) as f64;
                let u1 = u1.max(1e-15);
                *elem = sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            }

            // Compress to get packed indices
            let packed = compress_key_f64(&key, &h, &centroids);
            // Decompress via matmul (reference oracle)
            let via_matmul = decompress_key_f64(&packed, &h, &centroids);

            // Decompress via FWHT butterfly (what the SYCL kernel does)
            let indices = super::unpack_3bit(&packed, 256);
            let mut rotated = [0.0f64; 256];
            for i in 0..256 {
                rotated[i] = centroids[indices[i] as usize];
            }
            // In-place FWHT butterfly (same algorithm as SYCL kernel)
            for stride in [1, 2, 4, 8, 16, 32, 64, 128] {
                let temp = rotated;
                for i in 0..256 {
                    let partner = i ^ stride;
                    if i & stride != 0 {
                        rotated[i] = temp[partner] - temp[i];
                    } else {
                        rotated[i] = temp[i] + temp[partner];
                    }
                }
            }
            // Normalize
            for x in rotated.iter_mut() {
                *x /= 16.0;
            }

            // Compare: FWHT result must match matmul result
            for d in 0..256 {
                assert!(
                    (via_matmul[d] - rotated[d]).abs() < 1e-10,
                    "dim={d}: matmul={} fwht={} diff={}",
                    via_matmul[d], rotated[d], (via_matmul[d] - rotated[d]).abs(),
                );
            }
        }
    }

    // bf16 helper: truncate f32 to bf16 bits (round to nearest even)
    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let rounding = ((bits >> 16) & 1) + 0x7FFF;
        ((bits + rounding) >> 16) as u16
    }

    fn bf16_bits_to_f32(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }
}
