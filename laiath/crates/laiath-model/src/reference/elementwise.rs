// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// CPU reference: element-wise operations for kernel correctness validation.

/// RMSNorm: dst[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]
///
/// x: input [ncols], weight: learned scale [ncols], dst: output [ncols]
pub fn rms_norm(x: &[f32], weight: &[f32], dst: &mut [f32], eps: f32) {
    let ncols = x.len();
    assert_eq!(weight.len(), ncols);
    assert_eq!(dst.len(), ncols);

    // Sum of squares (use f64 for precision)
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let mean = ss / ncols as f64;
    let scale = 1.0 / (mean + eps as f64).sqrt();

    // GGUF stores norm weights as (1 + original_weight), so no +1 needed here.
    for i in 0..ncols {
        dst[i] = (x[i] as f64 * scale * weight[i] as f64) as f32;
    }
}

/// RoPE (NeoX-style): apply rotary position embedding.
///
/// For each head, the first `n_rot` dimensions are rotated in pairs:
///   pair (i, i + n_rot/2) for i in 0..n_rot/2:
///     dst[i]           = x[i] * cos(theta) - x[i + n_rot/2] * sin(theta)
///     dst[i + n_rot/2] = x[i] * sin(theta) + x[i + n_rot/2] * cos(theta)
///   where theta = pos * theta_base^(-2i / n_rot)
/// Remaining dimensions (n_rot..head_dim) are passed through unchanged.
///
/// x: [n_tokens * n_heads, head_dim], positions: [n_tokens]
/// n_rot = head_dim * partial_rotary_factor (e.g., 64 for Qwen3.5)
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn rope_neox(
    x: &[f32],
    dst: &mut [f32],
    head_dim: usize,
    n_rot: usize,
    positions: &[i32],
    n_heads: usize,
    theta_base: f64,
) {
    let n_tokens = positions.len();
    let half_rot = n_rot / 2;
    assert_eq!(x.len(), n_tokens * n_heads * head_dim);
    assert_eq!(dst.len(), x.len());
    assert!(n_rot <= head_dim);
    assert!(n_rot % 2 == 0);

    for t in 0..n_tokens {
        let pos = positions[t] as f64;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;

            // Rotate first n_rot dims (NeoX pairing: i with i + half_rot)
            for i in 0..half_rot {
                let freq = pos * theta_base.powf(-2.0 * i as f64 / n_rot as f64);
                let cos_t = freq.cos();
                let sin_t = freq.sin();

                let x0 = x[base + i] as f64;
                let x1 = x[base + i + half_rot] as f64;

                dst[base + i] = (x0 * cos_t - x1 * sin_t) as f32;
                dst[base + i + half_rot] = (x0 * sin_t + x1 * cos_t) as f32;
            }

            // Pass through remaining dims unchanged
            dst[(n_rot + base)..(head_dim + base)].copy_from_slice(&x[(n_rot + base)..(head_dim + base)]);
        }
    }
}

/// Softmax (row-wise): dst[i] = exp(x[i] - max) / sum(exp(x[j] - max))
///
/// x: [nrows, ncols], dst: [nrows, ncols]. Each row independently normalized.
/// Numerically stable: subtracts row max before exp.
#[allow(clippy::needless_range_loop)] // index-literal loops mirror the reference math (oracle code)
pub fn softmax(x: &[f32], dst: &mut [f32], nrows: usize, ncols: usize) {
    assert_eq!(x.len(), nrows * ncols);
    assert_eq!(dst.len(), nrows * ncols);

    for row in 0..nrows {
        let start = row * ncols;
        let end = start + ncols;
        let row_x = &x[start..end];
        let row_dst = &mut dst[start..end];

        // Find max (f64 for stability)
        let max_val = row_x.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));

        // Exp and sum
        let mut sum: f64 = 0.0;
        for i in 0..ncols {
            let e = (row_x[i] as f64 - max_val).exp();
            row_dst[i] = e as f32;
            sum += e;
        }

        // Normalize
        let inv_sum = 1.0 / sum;
        for i in 0..ncols {
            row_dst[i] = (row_dst[i] as f64 * inv_sum) as f32;
        }
    }
}

/// SiLU (Swish): dst[i] = x[i] * sigmoid(x[i]) = x[i] / (1 + exp(-x[i]))
pub fn silu(x: &[f32], dst: &mut [f32]) {
    for i in 0..x.len() {
        let v = x[i] as f64;
        dst[i] = (v / (1.0 + (-v).exp())) as f32;
    }
}

/// Element-wise add: dst[i] = a[i] + b[i]
pub fn add(a: &[f32], b: &[f32], dst: &mut [f32]) {
    for i in 0..a.len() {
        dst[i] = a[i] + b[i];
    }
}

/// Element-wise multiply: dst[i] = a[i] * b[i]
pub fn mul(a: &[f32], b: &[f32], dst: &mut [f32]) {
    for i in 0..a.len() {
        dst[i] = a[i] * b[i];
    }
}

/// SwiGLU: dst[i] = silu(gate[i]) * up[i]
pub fn swiglu(gate: &[f32], up: &[f32], dst: &mut [f32]) {
    for i in 0..gate.len() {
        let g = gate[i] as f64;
        let s = g / (1.0 + (-g).exp());
        dst[i] = (s * up[i] as f64) as f32;
    }
}

/// Sigmoid: dst[i] = 1 / (1 + exp(-x[i]))
pub fn sigmoid(x: &[f32], dst: &mut [f32]) {
    for i in 0..x.len() {
        let v = x[i] as f64;
        dst[i] = (1.0 / (1.0 + (-v).exp())) as f32;
    }
}

/// Softplus: dst[i] = log(1 + exp(x[i]))
pub fn softplus(x: &[f32], dst: &mut [f32]) {
    for i in 0..x.len() {
        let v = x[i] as f64;
        dst[i] = if v > 20.0 { v as f32 } else { ((1.0 + v.exp()).ln()) as f32 };
    }
}

/// Depthwise causal conv1d.
/// input: [channels, seq_len], weight: [channels, kernel_size]
/// output: [channels, seq_len]. Causal: left zero-padded.
pub fn conv1d_depthwise(
    input: &[f32], weight: &[f32], output: &mut [f32],
    channels: usize, seq_len: usize, kernel_size: usize,
) {
    assert_eq!(input.len(), channels * seq_len);
    assert_eq!(weight.len(), channels * kernel_size);
    assert_eq!(output.len(), channels * seq_len);

    for c in 0..channels {
        for t in 0..seq_len {
            let mut acc = 0.0_f64;
            for k in 0..kernel_size {
                let src_t = t as isize - kernel_size as isize + 1 + k as isize;
                if src_t >= 0 {
                    acc += weight[c * kernel_size + k] as f64 * input[c * seq_len + src_t as usize] as f64;
                }
            }
            output[c * seq_len + t] = acc as f32;
        }
    }
}

/// Repeat KV heads: expand n_src_heads → n_dst_heads.
/// src: [n_tokens, n_src_heads, head_dim], dst: [n_tokens, n_dst_heads, head_dim]
pub fn repeat_kv(
    src: &[f32], dst: &mut [f32],
    n_tokens: usize, n_src_heads: usize, n_dst_heads: usize, head_dim: usize,
) {
    assert_eq!(src.len(), n_tokens * n_src_heads * head_dim);
    assert_eq!(dst.len(), n_tokens * n_dst_heads * head_dim);
    assert_eq!(n_dst_heads % n_src_heads, 0);
    let repeat = n_dst_heads / n_src_heads;

    for t in 0..n_tokens {
        for dh in 0..n_dst_heads {
            let sh = dh / repeat;
            let src_off = (t * n_src_heads + sh) * head_dim;
            let dst_off = (t * n_dst_heads + dh) * head_dim;
            dst[dst_off..dst_off + head_dim].copy_from_slice(&src[src_off..src_off + head_dim]);
        }
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_rms_norm() {
        let x = vec![1.0, 2.0, 3.0, 4.0];
        let w = vec![1.0, 1.0, 1.0, 1.0]; // weight applied directly (GGUF has +1 baked in)
        let mut dst = vec![0.0; 4];
        let eps = 1e-6;

        rms_norm(&x, &w, &mut dst, eps);

        // RMS = sqrt((1+4+9+16)/4) = sqrt(7.5) ≈ 2.7386
        // output = x / RMS * weight
        let rms = (7.5_f64).sqrt();
        for i in 0..4 {
            let expected = x[i] as f64 / rms * 1.0;
            assert!((dst[i] as f64 - expected).abs() < 1e-5, "rms_norm[{i}]: {}, expected {}", dst[i], expected);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_silu() {
        let x = vec![0.0, 1.0, -1.0, 5.0];
        let mut dst = vec![0.0; 4];
        silu(&x, &mut dst);

        // silu(0) = 0, silu(1) ≈ 0.7311, silu(-1) ≈ -0.2689
        assert!((dst[0]).abs() < 1e-6);
        assert!((dst[1] - 0.7311).abs() < 0.001);
        assert!((dst[2] - (-0.2689)).abs() < 0.001);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_softmax() {
        let x = vec![1.0, 2.0, 3.0, 4.0,   // row 0
                     -1.0, 0.0, 1.0, 2.0];  // row 1
        let mut dst = vec![0.0; 8];
        softmax(&x, &mut dst, 2, 4);

        // Each row should sum to 1.0
        let sum0: f32 = dst[0..4].iter().sum();
        let sum1: f32 = dst[4..8].iter().sum();
        assert!((sum0 - 1.0).abs() < 1e-6, "row0 sum={sum0}");
        assert!((sum1 - 1.0).abs() < 1e-6, "row1 sum={sum1}");

        // Row 0: softmax([1,2,3,4]) - largest element gets highest prob
        assert!(dst[3] > dst[2] && dst[2] > dst[1] && dst[1] > dst[0]);

        // Verify against manual calculation
        let max0 = 4.0_f64;
        let exps: Vec<f64> = [1.0, 2.0, 3.0, 4.0].iter()
            .map(|&v| (v - max0).exp()).collect();
        let sum_exp: f64 = exps.iter().sum();
        for i in 0..4 {
            let expected = (exps[i] / sum_exp) as f32;
            assert!((dst[i] - expected).abs() < 1e-6, "softmax[{i}]");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_rope_neox() {
        // 1 token, 1 head, head_dim=8, n_rot=4 (partial_rotary_factor=0.5)
        let head_dim = 8;
        let n_rot = 4;
        let half = n_rot / 2; // 2
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut dst = vec![0.0; 8];
        let positions = vec![3_i32]; // position 3
        let theta_base = 10000.0_f64;

        rope_neox(&x, &mut dst, head_dim, n_rot, &positions, 1, theta_base);

        // Verify rotated dims manually
        for i in 0..half {
            let freq = 3.0 * theta_base.powf(-2.0 * i as f64 / n_rot as f64);
            let (sin_t, cos_t) = freq.sin_cos();
            let x0 = x[i] as f64;
            let x1 = x[i + half] as f64;
            let expected_0 = (x0 * cos_t - x1 * sin_t) as f32;
            let expected_1 = (x0 * sin_t + x1 * cos_t) as f32;
            assert!((dst[i] - expected_0).abs() < 1e-5, "rope[{i}]");
            assert!((dst[i + half] - expected_1).abs() < 1e-5, "rope[{i}+half]");
        }

        // Verify pass-through dims unchanged
        for i in n_rot..head_dim {
            assert_eq!(dst[i], x[i], "pass-through dim {i}");
        }
    }
}
