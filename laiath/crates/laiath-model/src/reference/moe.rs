// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// CPU reference: Mixture of Experts (MoE) for Qwen3.5-35B-A3B.
//
// 256 experts, top-8 selection, softmax gating, + shared expert with sigmoid gate.
// Expert FFN: SwiGLU (gate_proj + up_proj → SwiGLU → down_proj).

/// Top-K router: select top-k experts from logits, return indices and softmax weights.
///
/// logits: [n_experts], k: number of experts to select
/// Returns: (indices[k], weights[k]) where weights are softmax-normalized over selected experts.
pub fn top_k_router(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let n = logits.len();
    assert!(k <= n);

    // Find top-k indices
    let mut indexed: Vec<(usize, f64)> = logits.iter()
        .enumerate()
        .map(|(i, &v)| (i, v as f64))
        .collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let top_k: Vec<(usize, f64)> = indexed[..k].to_vec();
    let indices: Vec<usize> = top_k.iter().map(|&(i, _)| i).collect();

    // Softmax over selected logits
    let max_val = top_k.iter().map(|&(_, v)| v).fold(f64::NEG_INFINITY, f64::max);
    let exp_vals: Vec<f64> = top_k.iter().map(|&(_, v)| (v - max_val).exp()).collect();
    let sum_exp: f64 = exp_vals.iter().sum();
    let weights: Vec<f32> = exp_vals.iter().map(|&e| (e / sum_exp) as f32).collect();

    (indices, weights)
}

/// Single expert SwiGLU FFN (f32, for reference only).
///
/// gate_w: [intermediate, hidden], up_w: [intermediate, hidden], down_w: [hidden, intermediate]
/// x: [hidden] → output: [hidden]
pub fn expert_ffn_f32(
    x: &[f32],
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
    hidden_size: usize,
    intermediate_size: usize,
) -> Vec<f32> {
    // gate = gate_w @ x
    let mut gate = vec![0.0f32; intermediate_size];
    for i in 0..intermediate_size {
        let mut acc = 0.0_f64;
        for j in 0..hidden_size {
            acc += gate_w[i * hidden_size + j] as f64 * x[j] as f64;
        }
        gate[i] = acc as f32;
    }

    // up = up_w @ x
    let mut up = vec![0.0f32; intermediate_size];
    for i in 0..intermediate_size {
        let mut acc = 0.0_f64;
        for j in 0..hidden_size {
            acc += up_w[i * hidden_size + j] as f64 * x[j] as f64;
        }
        up[i] = acc as f32;
    }

    // hidden = SwiGLU(gate, up)
    let mut hidden = vec![0.0f32; intermediate_size];
    super::elementwise::swiglu(&gate, &up, &mut hidden);

    // output = down_w @ hidden
    let mut output = vec![0.0f32; hidden_size];
    for i in 0..hidden_size {
        let mut acc = 0.0_f64;
        for j in 0..intermediate_size {
            acc += down_w[i * intermediate_size + j] as f64 * hidden[j] as f64;
        }
        output[i] = acc as f32;
    }

    output
}

/// MoE forward: router + top-k experts + shared expert.
///
/// x: [hidden_size] — single token
/// router_w: [n_experts, hidden_size] — router weights (f32)
/// expert_gate_w, expert_up_w: [n_experts, intermediate, hidden]
/// expert_down_w: [n_experts, hidden, intermediate]
/// shared_gate_w, shared_up_w: [intermediate, hidden]
/// shared_down_w: [hidden, intermediate]
/// shared_gate_proj_w: [1, hidden] — shared expert gating projection
///
/// Returns: output [hidden_size]
#[allow(clippy::too_many_arguments)] // mirrors the kernel argument list
pub fn moe_forward_f32(
    x: &[f32],
    router_w: &[f32],
    expert_gate_w: &[f32],
    expert_up_w: &[f32],
    expert_down_w: &[f32],
    shared_gate_w: &[f32],
    shared_up_w: &[f32],
    shared_down_w: &[f32],
    shared_gate_proj_w: &[f32],
    hidden_size: usize,
    intermediate_size: usize,
    n_experts: usize,
    top_k: usize,
) -> Vec<f32> {
    // Step 1: Router logits
    let mut logits = vec![0.0f32; n_experts];
    for i in 0..n_experts {
        let mut acc = 0.0_f64;
        for j in 0..hidden_size {
            acc += router_w[i * hidden_size + j] as f64 * x[j] as f64;
        }
        logits[i] = acc as f32;
    }

    // Step 2: Top-K selection + softmax
    let (indices, weights) = top_k_router(&logits, top_k);

    // Step 3: Compute selected expert outputs and combine
    let mut moe_out = vec![0.0f32; hidden_size];
    for (idx, &expert_id) in indices.iter().enumerate() {
        let gate_off = expert_id * intermediate_size * hidden_size;
        let up_off = gate_off;
        let down_off = expert_id * hidden_size * intermediate_size;

        let expert_out = expert_ffn_f32(
            x,
            &expert_gate_w[gate_off..gate_off + intermediate_size * hidden_size],
            &expert_up_w[up_off..up_off + intermediate_size * hidden_size],
            &expert_down_w[down_off..down_off + hidden_size * intermediate_size],
            hidden_size,
            intermediate_size,
        );

        let w = weights[idx];
        for j in 0..hidden_size {
            moe_out[j] += expert_out[j] * w;
        }
    }

    // Step 4: Shared expert
    let shared_out = expert_ffn_f32(
        x, shared_gate_w, shared_up_w, shared_down_w,
        hidden_size, intermediate_size,
    );

    // Shared expert gate: sigmoid(shared_gate_proj_w @ x)
    let mut shared_gate_logit = 0.0_f64;
    for j in 0..hidden_size {
        shared_gate_logit += shared_gate_proj_w[j] as f64 * x[j] as f64;
    }
    let shared_gate_val = (1.0 / (1.0 + (-shared_gate_logit).exp())) as f32;

    // Combine: moe_out + shared_out * gate
    let mut output = vec![0.0f32; hidden_size];
    for j in 0..hidden_size {
        output[j] = moe_out[j] + shared_out[j] * shared_gate_val;
    }

    output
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
    fn test_top_k_router() {
        let logits = vec![1.0, 5.0, 3.0, 0.5, 4.0, 2.0, 6.0, 1.5];
        let (indices, weights) = top_k_router(&logits, 3);

        // Top-3: indices 6(6.0), 1(5.0), 4(4.0)
        assert_eq!(indices, vec![6, 1, 4]);

        // Weights should sum to ~1
        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "weights sum={sum}");

        // Largest logit gets largest weight
        assert!(weights[0] > weights[1] && weights[1] > weights[2]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_expert_ffn_identity() {
        // With identity-like weights, output ≈ input scaled
        let hidden = 4;
        let inter = 2;

        // gate_w = up_w: extract first 2 dims
        let gate_w = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
        ];
        let up_w = gate_w.clone();

        // down_w: project back
        let down_w = vec![
            1.0, 0.0,
            0.0, 1.0,
            0.0, 0.0,
            0.0, 0.0,
        ];

        let x = vec![2.0, 3.0, 0.0, 0.0];
        let out = expert_ffn_f32(&x, &gate_w, &up_w, &down_w, hidden, inter);

        // gate = [2, 3], up = [2, 3]
        // swiglu = silu([2,3]) * [2,3] = [1.762, 2.858] * [2, 3] = [3.524, 8.574]
        // down_proj: [3.524, 8.574, 0, 0]
        assert!(out[0] > 3.0 && out[0] < 4.0);
        assert!(out[1] > 8.0 && out[1] < 9.0);
    }
}
