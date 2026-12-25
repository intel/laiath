// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// CPU reference: Grouped Query Attention (GQA) for kernel correctness validation.
//
// Qwen3.5: 16 Q heads, 2 KV heads (ratio 8:1), head_dim=256, causal masking.

/// GQA Attention: fused Q*K^T → scale → causal mask → softmax → *V
///
/// Layout (all contiguous):
///   Q:   [seq_q, n_q_heads, head_dim]   — query subsequence starting at q_start_pos
///   K:   [seq_k, n_kv_heads, head_dim]  — full key cache from position 0
///   V:   [seq_k, n_kv_heads, head_dim]  — full value cache from position 0
///   dst: [seq_q, n_q_heads, head_dim]
///
/// Each Q head maps to KV head: kv_head = q_head / (n_q_heads / n_kv_heads)
/// scale = 1.0 / sqrt(head_dim)
/// Causal mask: Q position (q_start_pos + qi) can only attend to K positions
///   <= (q_start_pos + qi).
/// When q_start_pos = 0, this reduces to standard causal (qi attends to 0..=qi).
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)] // index-literal loops mirror the reference math (oracle code)
pub fn gqa_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dst: &mut [f32],
    seq_q: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    q_start_pos: usize,
) {
    let scale = 1.0 / (head_dim as f64).sqrt();
    let heads_per_kv = n_q_heads / n_kv_heads;
    let seq_k = k.len() / (n_kv_heads * head_dim);

    assert_eq!(q.len(), seq_q * n_q_heads * head_dim);
    assert_eq!(k.len(), seq_k * n_kv_heads * head_dim);
    assert_eq!(v.len(), seq_k * n_kv_heads * head_dim);
    assert_eq!(dst.len(), seq_q * n_q_heads * head_dim);

    for qh in 0..n_q_heads {
        let kv_h = qh / heads_per_kv;

        for qi in 0..seq_q {
            // Q vector for this (head, position)
            let q_off = (qi * n_q_heads + qh) * head_dim;

            // Step 1: compute attention scores Q[qi] · K[ki] for ki <= q_start_pos + qi
            let attend_len = q_start_pos + qi + 1; // causal: attend to 0..=(q_start_pos+qi)
            let mut scores = vec![0.0_f64; attend_len];

            for ki in 0..attend_len {
                let k_off = (ki * n_kv_heads + kv_h) * head_dim;
                let mut dot: f64 = 0.0;
                for d in 0..head_dim {
                    dot += q[q_off + d] as f64 * k[k_off + d] as f64;
                }
                scores[ki] = dot * scale;
            }

            // Step 2: softmax over scores
            let max_score = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut exp_scores = vec![0.0_f64; attend_len];
            let mut sum_exp: f64 = 0.0;
            for ki in 0..attend_len {
                let e = (scores[ki] - max_score).exp();
                exp_scores[ki] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;
            for ki in 0..attend_len {
                exp_scores[ki] *= inv_sum;
            }

            // Step 3: weighted sum of V
            let dst_off = (qi * n_q_heads + qh) * head_dim;
            for d in 0..head_dim {
                let mut acc: f64 = 0.0;
                for ki in 0..attend_len {
                    let v_off = (ki * n_kv_heads + kv_h) * head_dim;
                    acc += exp_scores[ki] * v[v_off + d] as f64;
                }
                dst[dst_off + d] = acc as f32;
            }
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
    fn test_gqa_attention_single_token() {
        // 1 token: attention is just softmax(Q·K*scale) * V = V (single element softmax = 1)
        let head_dim = 4;
        let q = vec![1.0, 0.0, 0.0, 0.0]; // 1 token, 1 head
        let k = vec![1.0, 0.0, 0.0, 0.0]; // 1 token, 1 kv_head
        let v = vec![0.5, 0.6, 0.7, 0.8];
        let mut dst = vec![0.0; 4];

        gqa_attention(&q, &k, &v, &mut dst, 1, 1, 1, head_dim, 0);

        // Single token: output should equal V
        for d in 0..head_dim {
            assert!((dst[d] - v[d]).abs() < 1e-5, "dim {d}: {} vs {}", dst[d], v[d]);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_gqa_attention_causal() {
        // 2 tokens, 1 head: token 0 sees only itself, token 1 sees both
        let head_dim = 2;
        // Q: [seq=2, heads=1, dim=2]
        let q = vec![1.0, 0.0,   // token 0
                     1.0, 0.0];  // token 1
        let k = vec![1.0, 0.0,   // token 0
                     0.0, 1.0];  // token 1
        let v = vec![1.0, 2.0,   // token 0
                     3.0, 4.0];  // token 1
        let mut dst = vec![0.0; 4];

        gqa_attention(&q, &k, &v, &mut dst, 2, 1, 1, head_dim, 0);

        // Token 0: only attends to token 0 → output = V[0]
        assert!((dst[0] - 1.0).abs() < 1e-5);
        assert!((dst[1] - 2.0).abs() < 1e-5);

        // Token 1: attends to [0, 1]
        // score[0] = Q1·K0 * scale = 1.0 * 1/sqrt(2)
        // score[1] = Q1·K1 * scale = 0.0 * 1/sqrt(2)
        // softmax: exp(1/√2) and exp(0) → token 0 gets higher weight
        let scale = 1.0 / (2.0_f64).sqrt();
        let s0 = (1.0 * scale).exp();
        let s1 = (0.0 * scale).exp();
        let total = s0 + s1;
        let w0 = s0 / total;
        let w1 = s1 / total;
        let expected_d0 = (w0 * 1.0 + w1 * 3.0) as f32;
        let expected_d1 = (w0 * 2.0 + w1 * 4.0) as f32;
        assert!((dst[2] - expected_d0).abs() < 1e-5, "token1 d0: {} vs {}", dst[2], expected_d0);
        assert!((dst[3] - expected_d1).abs() < 1e-5, "token1 d1: {} vs {}", dst[3], expected_d1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_gqa_attention_grouped() {
        // GQA: 2 Q heads share 1 KV head
        let head_dim = 2;
        let seq_len = 1;
        // Q: [1, 2, 2] - 2 Q heads
        let q = vec![1.0, 0.0,   // head 0
                     0.0, 1.0];  // head 1
        // K: [1, 1, 2] - 1 KV head
        let k = vec![1.0, 1.0];
        // V: [1, 1, 2] - 1 KV head
        let v = vec![3.0, 5.0];
        let mut dst = vec![0.0; 4]; // [1, 2, 2]

        gqa_attention(&q, &k, &v, &mut dst, seq_len, 2, 1, head_dim, 0);

        // Both heads use same KV, single token → output = V for both
        assert!((dst[0] - 3.0).abs() < 1e-5);
        assert!((dst[1] - 5.0).abs() < 1e-5);
        assert!((dst[2] - 3.0).abs() < 1e-5);
        assert!((dst[3] - 5.0).abs() < 1e-5);
    }
}
