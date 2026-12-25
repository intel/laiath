// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// CPU reference: OSCAR INT2 KV-cache quantization.
//
// OSCAR = Offline Spectral Covariance-Aware Rotation for 2-bit KV Cache
// Quantization (arXiv 2605.17757, FutureMLS-Lab). This is a naive,
// correct-by-construction f64 reference; the SYCL kernel (oscar_compress.cpp /
// the adapted LGRF decode kernel) is validated against it.
//
// Relationship to `reference::turboquant`: OSCAR is structurally TurboQuant
// with two changes —
//   1. The fixed Walsh-Hadamard rotation is replaced by a data-derived,
//      per-layer, per-{K,V} orthogonal rotation matrix R (head_dim x head_dim)
//      computed offline (eigvecs of an attention-aware covariance, composed
//      with a Hadamard + bit-reversal permutation). Here R is an INPUT.
//   2. The quantizer is asymmetric INT2 (4 levels) instead of 3-bit
//      Lloyd-Max, applied per-vector.
//
// The INT2 math is OSCAR's `simulate_int2_asym`
// (rotation/compute_kv_rotation.py). Do NOT "improve" it — the reference must
// reproduce the published method exactly so kernel parity is meaningful.

/// Asymmetric per-vector INT2 quantize -> dequantize (4 levels, max_quant_val=3).
/// OSCAR `simulate_int2_asym`. Operates on one vector (one
/// (head, position) row); returns the dequantized reconstruction in the SAME
/// (rotated) space. f64 throughout for reference fidelity.
pub fn simulate_int2_asym_f64(x: &[f64]) -> Vec<f64> {
    const MAX_QUANT_VAL: f64 = 3.0;
    let val_min = x.iter().cloned().fold(f64::INFINITY, f64::min);
    let val_max = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let scale = ((val_max - val_min).max(1e-8)) / MAX_QUANT_VAL;
    let zero = -val_min / scale;
    x.iter()
        .map(|&v| {
            // q = clamp(round_via_+0.5_trunc(v/scale + zero), 0, 3)
            let q = ((v / scale + zero + 0.5).floor()).clamp(0.0, MAX_QUANT_VAL);
            (q - zero) * scale
        })
        .collect()
}

/// Quantize one vector to packed INT2 indices + (scale, zero) for storage.
/// Returns (indices[head_dim] each in 0..=3, scale, zero). The packed wire
/// form (2 indices interleaved is NOT done here — packing is the kernel's job;
/// the reference keeps indices explicit so tests can inspect them).
pub fn quantize_int2_asym_indices(x: &[f64]) -> (Vec<u8>, f64, f64) {
    const MAX_QUANT_VAL: f64 = 3.0;
    let val_min = x.iter().cloned().fold(f64::INFINITY, f64::min);
    let val_max = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let scale = ((val_max - val_min).max(1e-8)) / MAX_QUANT_VAL;
    let zero = -val_min / scale;
    let indices = x
        .iter()
        .map(|&v| ((v / scale + zero + 0.5).floor()).clamp(0.0, MAX_QUANT_VAL) as u8)
        .collect();
    (indices, scale, zero)
}

/// Reconstruct a vector from INT2 indices + (scale, zero). Inverse of
/// `quantize_int2_asym_indices` in the rotated space.
pub fn dequantize_int2_asym(indices: &[u8], scale: f64, zero: f64) -> Vec<f64> {
    indices
        .iter()
        .map(|&q| (q as f64 - zero) * scale)
        .collect()
}

/// Apply a head_dim x head_dim rotation to a single vector: out = R^T-style
/// right-multiply matching OSCAR `x @ R` (x is a row vector, R is [d, d]).
/// `rotation` is row-major `[d][d]` so out[i] = sum_j x[j] * rotation[j][i].
pub fn apply_rotation_f64(x: &[f64], rotation: &[Vec<f64>]) -> Vec<f64> {
    let d = x.len();
    debug_assert_eq!(rotation.len(), d);
    let mut out = vec![0.0f64; d];
    for j in 0..d {
        let xj = x[j];
        if xj == 0.0 {
            continue;
        }
        let row = &rotation[j];
        for i in 0..d {
            out[i] += xj * row[i];
        }
    }
    out
}

/// Apply the transpose of the rotation: out = x @ R^T, i.e.
/// out[i] = sum_j x[j] * rotation[i][j]. Used to map a rotated-space vector
/// back to the original space (R orthogonal => R^T = R^-1).
pub fn apply_rotation_transpose_f64(x: &[f64], rotation: &[Vec<f64>]) -> Vec<f64> {
    let d = x.len();
    debug_assert_eq!(rotation.len(), d);
    let mut out = vec![0.0f64; d];
    for (i, row) in rotation.iter().enumerate() {
        let mut sum = 0.0f64;
        for j in 0..d {
            sum += x[j] * row[j];
        }
        out[i] = sum;
    }
    out
}

/// Full OSCAR roundtrip for one vector (K or V): rotate -> INT2 -> dequant ->
/// unrotate, returning the reconstruction in the ORIGINAL space. This is what
/// reconstruction cos-sim is measured against. Uses the OFFLINE quantizer
/// (whole-row, no clip) — verbatim from `compute_kv_rotation.py`.
pub fn oscar_roundtrip_f64(x: &[f64], rotation: &[Vec<f64>]) -> Vec<f64> {
    let rotated = apply_rotation_f64(x, rotation);
    let dequant = simulate_int2_asym_f64(&rotated);
    apply_rotation_transpose_f64(&dequant, rotation)
}

/// Grouped + clipped asymmetric INT2 — the OSCAR SERVING-path quantizer
/// (SGLang `--kv-cache-quant-group-size 128`, `SGLANG_OSCAR_{K,V}_CLIP_RATIO`).
/// Splits the rotated vector into contiguous groups of `group_size` and
/// quantizes each independently with its own (scale, zero). Within each group,
/// the asymmetric min/max range is shrunk toward its midpoint by `clip_ratio`
/// (∈(0,1]) before quantizing — outlier suppression that lets the 4 INT2 levels
/// cover the bulk of the mass. `clip_ratio = 1.0` and `group_size = x.len()`
/// reduce this EXACTLY to `simulate_int2_asym_f64` (asserted in tests).
///
/// NOTE: the precise serving clip formula is not published; this uses the
/// standard symmetric-range-shrink interpretation. Reported results that use
/// it are labeled "serving-approx".
pub fn simulate_int2_asym_grouped_clipped_f64(
    x: &[f64],
    group_size: usize,
    clip_ratio: f64,
) -> Vec<f64> {
    const MAX_QUANT_VAL: f64 = 3.0;
    let n = x.len();
    let gs = group_size.min(n).max(1);
    let mut out = vec![0.0f64; n];
    let mut start = 0;
    while start < n {
        let end = (start + gs).min(n);
        let g = &x[start..end];
        let raw_min = g.iter().cloned().fold(f64::INFINITY, f64::min);
        let raw_max = g.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        // Shrink the range toward its midpoint by clip_ratio.
        let mid = 0.5 * (raw_min + raw_max);
        let half = 0.5 * (raw_max - raw_min) * clip_ratio;
        let val_min = mid - half;
        let val_max = mid + half;
        let scale = ((val_max - val_min).max(1e-8)) / MAX_QUANT_VAL;
        let zero = -val_min / scale;
        for (k, &v) in g.iter().enumerate() {
            let q = ((v / scale + zero + 0.5).floor()).clamp(0.0, MAX_QUANT_VAL);
            out[start + k] = (q - zero) * scale;
        }
        start = end;
    }
    out
}

/// Serving-path OSCAR roundtrip: rotate -> grouped+clipped INT2 -> unrotate.
/// With `group_size >= head_dim` and `clip_ratio = 1.0` this equals
/// `oscar_roundtrip_f64`.
pub fn oscar_roundtrip_grouped_clipped_f64(
    x: &[f64],
    rotation: &[Vec<f64>],
    group_size: usize,
    clip_ratio: f64,
) -> Vec<f64> {
    let rotated = apply_rotation_f64(x, rotation);
    let dequant = simulate_int2_asym_grouped_clipped_f64(&rotated, group_size, clip_ratio);
    apply_rotation_transpose_f64(&dequant, rotation)
}

/// Fused OSCAR K-score reference (the decode-kernel fast path).
///
/// Computes `dot(q, R_k · dequant(k_idx))` — the attention score against a
/// stored rotated+INT2 key — WITHOUT materializing the unrotated key, by
/// exploiting orthogonality of `R_k`:
///
/// The non-fused path unrotates the key as `k_recon = c_k · Rᵀ`
/// (`apply_rotation_transpose_f64`) and scores `⟨q, k_recon⟩`. By the adjoint:
///
///   ⟨q, c_k Rᵀ⟩ = ⟨q R, c_k⟩
///
/// so the query is rotated ONCE by the FORWARD rotation (`apply_rotation_f64`
/// gives `q R`) — NOT the transpose — then dotted directly against the
/// dequantized-in-rotated-space key `c_k`. (Getting this transpose direction
/// wrong silently corrupts every score; it is the convention the fused kernel
/// must match exactly.) `rotation` is the same `[d][d]` row-major R the compress
/// path used.
pub fn oscar_fused_score(
    q: &[f64],
    k_indices: &[u8],
    scale: f64,
    zero: f64,
    rotation: &[Vec<f64>],
) -> f64 {
    // q_rot = q R  (rotate the query once, forward direction — adjoint of the
    // key's R^T unrotation)
    let q_rot = apply_rotation_f64(q, rotation);
    // c_k = dequant in rotated space; dot directly (no inverse rotation of k)
    let c_k = dequantize_int2_asym(k_indices, scale, zero);
    q_rot.iter().zip(c_k.iter()).map(|(a, b)| a * b).sum()
}

/// Fused OSCAR attention·V reference (the decode-kernel fast path).
///
/// Computes `Σ_t w_t · (R_v · dequant(v_idx_t))` — the weighted sum of stored
/// rotated+INT2 values — applying the inverse rotation ONCE at the end instead
/// of per token, by linearity:
///
///   Σ_t w_t R_v c_{v,t} = R_v ( Σ_t w_t c_{v,t} )
///
/// The kernel accumulates `acc = Σ_t w_t c_{v,t}` in rotated space (cheap,
/// per-token dequant + multiply-add) and applies `R_v` once. (In the engine,
/// `R_v` is instead absorbed into `o_proj` offline so even this final rotation
/// is free at decode; this reference applies it explicitly for parity.)
///
/// Returns the attention output in ORIGINAL space, `[head_dim]`.
pub fn oscar_fused_av(
    weights: &[f64],
    v_indices: &[Vec<u8>],
    scales: &[f64],
    zeros: &[f64],
    rotation: &[Vec<f64>],
) -> Vec<f64> {
    let d = rotation.len();
    // Accumulate the weighted sum in ROTATED space.
    let mut acc = vec![0.0f64; d];
    for (t, idx) in v_indices.iter().enumerate() {
        let c_v = dequantize_int2_asym(idx, scales[t], zeros[t]);
        let w = weights[t];
        for i in 0..d {
            acc[i] += w * c_v[i];
        }
    }
    // Apply R_v once: out = R_v · acc, i.e. unrotate the accumulated vector.
    apply_rotation_transpose_f64(&acc, rotation)
}

/// Cosine similarity between two equal-length vectors (f64).
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

/// V-absorption residual — the load-bearing OSCAR risk metric (#528 gate G0).
///
/// OSCAR rotates V too, but V multiplies the attention OUTPUT (not the score),
/// so the "rotate the query once" trick that makes K cheap does NOT apply.
/// OSCAR's reference absorbs R_v into the output projection o_proj offline
/// (ABSORB_V_ROTATION=1). This function quantifies how lossy that absorption
/// is on a given (V, R_v, o_proj):
///
///   direct   = V @ o_proj
///   absorbed = dequant(INT2(V @ R_v)) @ R_v^T @ o_proj
///   residual = ||absorbed - direct|| / ||direct||
///
/// With R_v orthogonal and no quantization, residual == 0 exactly (validates
/// the algebra). With INT2 on, the residual IS the quality cost of storing V
/// rotated+quantized. A small residual => V-absorption is safe on this model;
/// a large one => OSCAR's V path erodes the win on LAIATH's MoE. This is the
/// measurement #528 gates kernel work on.
///
/// `v`: [n_tokens][head_dim] for one head. `rotation_v`: [head_dim][head_dim].
/// `o_proj`: [head_dim][hidden] (the per-head slice of the output projection).
/// `quantize`: when false, skips INT2 (algebra check); when true, full path.
pub fn v_absorption_residual_f64(
    v: &[Vec<f64>],
    rotation_v: &[Vec<f64>],
    o_proj: &[Vec<f64>],
    quantize: bool,
) -> f64 {
    let hidden = o_proj.first().map(|r| r.len()).unwrap_or(0);
    let mut num_sq = 0.0f64;
    let mut den_sq = 0.0f64;
    for row in v {
        // direct = row @ o_proj
        let direct = matvec_rowmajor(row, o_proj, hidden);
        // absorbed path
        let rotated = apply_rotation_f64(row, rotation_v);
        let recon_rotated = if quantize {
            simulate_int2_asym_f64(&rotated)
        } else {
            rotated
        };
        let recon = apply_rotation_transpose_f64(&recon_rotated, rotation_v);
        let absorbed = matvec_rowmajor(&recon, o_proj, hidden);
        for k in 0..hidden {
            let d = absorbed[k] - direct[k];
            num_sq += d * d;
            den_sq += direct[k] * direct[k];
        }
    }
    num_sq.sqrt() / (den_sq.sqrt() + 1e-12)
}

/// out[k] = sum_j row[j] * mat[j][k], mat is [d][hidden] row-major.
fn matvec_rowmajor(row: &[f64], mat: &[Vec<f64>], hidden: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; hidden];
    for (j, &rj) in row.iter().enumerate() {
        if rj == 0.0 {
            continue;
        }
        let mrow = &mat[j];
        for k in 0..hidden {
            out[k] += rj * mrow[k];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a real orthogonal matrix via Gram-Schmidt on a deterministic seed,
    /// so tests don't depend on rand. Small dims only (test use).
    fn orthogonal(d: usize, seed: u64) -> Vec<Vec<f64>> {
        // Deterministic pseudo-random fill (xorshift), then Gram-Schmidt.
        let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // map to [-1, 1)
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut m: Vec<Vec<f64>> = (0..d).map(|_| (0..d).map(|_| next()).collect()).collect();
        // Gram-Schmidt rows.
        for i in 0..d {
            for k in 0..i {
                let dot: f64 = (0..d).map(|j| m[i][j] * m[k][j]).sum();
                for j in 0..d {
                    m[i][j] -= dot * m[k][j];
                }
            }
            let norm: f64 = (0..d).map(|j| m[i][j] * m[i][j]).sum::<f64>().sqrt();
            for j in 0..d {
                m[i][j] /= norm;
            }
        }
        m
    }

    #[test]
    fn test_int2_asym_four_levels_only() {
        // A monotone ramp must reconstruct to at most 4 distinct values.
        let x: Vec<f64> = (0..256).map(|i| -2.0 + 4.0 * (i as f64) / 255.0).collect();
        let out = simulate_int2_asym_f64(&x);
        let mut uniq: Vec<f64> = out.clone();
        uniq.sort_by(|a, b| a.partial_cmp(b).unwrap());
        uniq.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        assert!(uniq.len() <= 4, "INT2 must yield <=4 levels, got {}", uniq.len());
    }

    #[test]
    fn test_int2_asym_constant_row_is_finite() {
        let x = vec![0.7f64; 256];
        let out = simulate_int2_asym_f64(&x);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_quantize_dequantize_indices_match_simulate() {
        // The index path and the fused simulate path must agree exactly.
        let x: Vec<f64> = (0..256).map(|i| ((i as f64) * 0.013).sin()).collect();
        let (idx, scale, zero) = quantize_int2_asym_indices(&x);
        let via_idx = dequantize_int2_asym(&idx, scale, zero);
        let via_sim = simulate_int2_asym_f64(&x);
        for (a, b) in via_idx.iter().zip(via_sim.iter()) {
            assert!((a - b).abs() < 1e-9, "{a} vs {b}");
        }
        assert!(idx.iter().all(|&q| q <= 3));
    }

    #[test]
    fn test_rotation_then_transpose_is_identity_for_orthogonal() {
        // R^T(R x) == x when R is orthogonal (no quantization).
        let d = 32;
        let r = orthogonal(d, 42);
        let x: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.31).cos()).collect();
        let back = apply_rotation_transpose_f64(&apply_rotation_f64(&x, &r), &r);
        for (a, b) in x.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-9, "roundtrip drift {a} vs {b}");
        }
    }

    #[test]
    fn test_oscar_roundtrip_cos_sim_reasonable() {
        // Rotate->INT2->unrotate on well-scaled data keeps cos-sim above a
        // sanity floor (INT2 is lossy but not destructive on gaussian-ish data).
        let d = 64;
        let r = orthogonal(d, 7);
        let x: Vec<f64> = (0..d).map(|i| ((i as f64 * 1.7).sin()) * 0.1).collect();
        let recon = oscar_roundtrip_f64(&x, &r);
        let cs = cosine_similarity(&x, &recon);
        assert!(cs > 0.5, "INT2 roundtrip cos-sim too low: {cs}");
    }

    #[test]
    fn test_v_absorption_zero_residual_without_quant() {
        // The algebra check: orthogonal R_v, no quantization => exact absorption.
        let d = 32;
        let hidden = 48;
        let r = orthogonal(d, 99);
        let v: Vec<Vec<f64>> = (0..16)
            .map(|t| (0..d).map(|i| ((t * d + i) as f64 * 0.07).sin() * 0.1).collect())
            .collect();
        let o_proj: Vec<Vec<f64>> = (0..d)
            .map(|i| (0..hidden).map(|k| ((i * hidden + k) as f64 * 0.011).cos() * 0.02).collect())
            .collect();
        let resid = v_absorption_residual_f64(&v, &r, &o_proj, false);
        assert!(resid < 1e-9, "no-quant absorption must be exact, got {resid}");
    }

    #[test]
    fn test_grouped_clipped_reduces_to_wholerow() {
        // group_size >= len AND clip_ratio = 1.0 must reproduce the plain
        // whole-row simulate_int2_asym exactly.
        let x: Vec<f64> = (0..256).map(|i| ((i as f64) * 0.017).sin() * 0.3).collect();
        let plain = simulate_int2_asym_f64(&x);
        let grouped = simulate_int2_asym_grouped_clipped_f64(&x, 256, 1.0);
        for (a, b) in plain.iter().zip(grouped.iter()) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
        // group_size larger than len also clamps to whole-row.
        let grouped2 = simulate_int2_asym_grouped_clipped_f64(&x, 999, 1.0);
        for (a, b) in plain.iter().zip(grouped2.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn test_grouped_clipped_groups_are_independent() {
        // 256 elems, group 128 -> 2 groups, each with its own (scale, zero).
        // A group of all-equal values must reconstruct to itself (clip=1).
        let mut x = vec![0.5f64; 256];
        for v in x.iter_mut().take(128) { *v = 0.5; }
        for v in x.iter_mut().skip(128) { *v = -2.0; }
        let out = simulate_int2_asym_grouped_clipped_f64(&x, 128, 1.0);
        // First group constant 0.5 -> stays ~0.5; second constant -2.0 -> ~-2.0.
        assert!((out[0] - 0.5).abs() < 1e-6, "{}", out[0]);
        assert!((out[200] + 2.0).abs() < 1e-6, "{}", out[200]);
    }

    #[test]
    fn test_clip_shrinks_range() {
        // With an outlier, clip_ratio<1 should pull the reconstructed extreme
        // inward vs no clip (the outlier is no longer perfectly represented).
        let mut x: Vec<f64> = (0..256).map(|i| ((i as f64) * 0.01).cos() * 0.1).collect();
        x[0] = 5.0; // outlier
        let noclip = simulate_int2_asym_grouped_clipped_f64(&x, 256, 1.0);
        let clipped = simulate_int2_asym_grouped_clipped_f64(&x, 256, 0.9);
        // Clipped reconstruction of the outlier is smaller in magnitude.
        assert!(clipped[0].abs() < noclip[0].abs(), "{} !< {}", clipped[0], noclip[0]);
    }

    // ── Fused-decode path identities (the perf-thesis go/no-go) ──────────────
    // The fused kernel must produce the SAME attention math as the current
    // non-fused (decompress -> bf16 -> standard SDP) path, by exploiting that R
    // is orthogonal. These tests pin the two identities the kernel relies on.

    #[test]
    fn test_fused_score_equals_nonfused_k() {
        // K-side: the fused score rotates the QUERY once (R_k^T q) and dots it
        // against the STORED rotated+dequantized key c_k, with NO per-key inverse
        // rotation. It must equal the non-fused score: dot(q, unrotate(c_k)).
        let d = 64;
        let r = orthogonal(d, 11);
        let q: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.23).sin() * 0.4).collect();
        // A key in original space; store it OSCAR-style: rotate -> INT2 indices.
        let k_orig: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.41).cos() * 0.3).collect();
        let k_rot = apply_rotation_f64(&k_orig, &r);
        let (k_idx, scale, zero) = quantize_int2_asym_indices(&k_rot);

        // Non-fused reference: dequant in rotated space, unrotate to original,
        // then dot with q.
        let c_k = dequantize_int2_asym(&k_idx, scale, zero);
        let k_recon = apply_rotation_transpose_f64(&c_k, &r);
        let nonfused: f64 = q.iter().zip(k_recon.iter()).map(|(a, b)| a * b).sum();

        // Fused: rotate q once (R_k^T q), dot against stored c_k directly.
        let fused = oscar_fused_score(&q, &k_idx, scale, zero, &r);

        assert!(
            (fused - nonfused).abs() < 1e-9,
            "fused K score {fused} != non-fused {nonfused}"
        );
    }

    #[test]
    fn test_fused_av_equals_nonfused_v() {
        // V-side: accumulate weighted stored (rotated) values in rotated space,
        // apply R_v ONCE at the end. Must equal non-fused: sum_t w_t * unrotate(c_v_t).
        let d = 48;
        let r = orthogonal(d, 23);
        let n = 5;
        let weights: Vec<f64> = vec![0.05, 0.10, 0.30, 0.40, 0.15];
        // Store n values OSCAR-style.
        let mut v_idx: Vec<Vec<u8>> = Vec::new();
        let mut scales = Vec::new();
        let mut zeros = Vec::new();
        let mut v_orig: Vec<Vec<f64>> = Vec::new();
        for t in 0..n {
            let vt: Vec<f64> = (0..d).map(|i| (((t * d + i) as f64) * 0.07).sin() * 0.2).collect();
            let (idx, s, z) = quantize_int2_asym_indices(&apply_rotation_f64(&vt, &r));
            v_idx.push(idx);
            scales.push(s);
            zeros.push(z);
            v_orig.push(vt);
        }

        // Non-fused reference: per token unrotate(dequant), then weighted sum.
        let mut nonfused = vec![0.0f64; d];
        for t in 0..n {
            let c_v = dequantize_int2_asym(&v_idx[t], scales[t], zeros[t]);
            let v_recon = apply_rotation_transpose_f64(&c_v, &r);
            for i in 0..d {
                nonfused[i] += weights[t] * v_recon[i];
            }
        }

        // Fused: accumulate in rotated space, single R_v at the end.
        let fused = oscar_fused_av(&weights, &v_idx, &scales, &zeros, &r);

        for i in 0..d {
            assert!(
                (fused[i] - nonfused[i]).abs() < 1e-9,
                "fused AV[{i}]={} != non-fused {}",
                fused[i],
                nonfused[i]
            );
        }
    }

    #[test]
    fn test_v_absorption_quantized_is_finite_nonneg() {
        let d = 32;
        let hidden = 48;
        let r = orthogonal(d, 123);
        let v: Vec<Vec<f64>> = (0..16)
            .map(|t| (0..d).map(|i| ((t * d + i) as f64 * 0.07).cos() * 0.1).collect())
            .collect();
        let o_proj: Vec<Vec<f64>> = (0..d)
            .map(|i| (0..hidden).map(|k| ((i * hidden + k) as f64 * 0.013).sin() * 0.02).collect())
            .collect();
        let resid = v_absorption_residual_f64(&v, &r, &o_proj, true);
        assert!(resid.is_finite() && resid >= 0.0, "residual {resid}");
    }
}
