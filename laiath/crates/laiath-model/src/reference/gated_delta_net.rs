// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// CPU reference: Gated DeltaNet (GDN) recurrent kernel.
//
// Qwen3.5: Q/K/V all have n_heads=32 (GQA expansion done before recurrence).
// S_k=S_v=128. State S[S_k, S_v] per head, stored as [S_k, S_v] (non-transposed).
//
// Per timestep t, per head h:
//   1. S *= exp(g)                          (scalar gate decay)
//   2. q_n = L2Norm(q), k_n = L2Norm(k)    (per-head L2 normalization)
//   3. kv[j] = k_n · S[:,j]                (k_n @ S → [S_v])
//   4. delta[j] = (v[j] - kv[j]) * beta    (delta rule)
//   5. S[:,j] += k_n * delta[j]             (outer product: S += k_n ⊗ delta)
//   6. out[j] = q_n · S[:,j] * scale        (q_n @ S * scale → [S_v])
//
// scale = 1 / sqrt(S_k)

/// Gated DeltaNet forward (recurrent, single sequence, scalar gating).
///
/// Layout (all contiguous):
///   q:     [n_tokens, n_heads, s_k]        (Q/K/V all share same n_heads)
///   k:     [n_tokens, n_heads, s_k]
///   v:     [n_tokens, n_heads, s_v]
///   g:     [n_tokens, n_heads]              (log-space gate, exp'd internally)
///   beta:  [n_tokens, n_heads]              (already sigmoid'd)
///   state: [n_heads, s_k, s_v]             (in/out, non-transposed: state[h][i][j] = S[i][j])
///   dst:   [n_tokens, n_heads, s_v]
///
/// Q and K are L2-normalized per head internally.
/// scale = 1 / sqrt(s_k)
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)] // index-literal loops mirror the reference math (oracle code)
pub fn gated_delta_net(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    state: &mut [f32],
    dst: &mut [f32],
    n_tokens: usize,
    n_heads: usize,
    s_k: usize,
    s_v: usize,
) {
    let scale = 1.0 / (s_k as f64).sqrt();

    assert_eq!(q.len(), n_tokens * n_heads * s_k);
    assert_eq!(k.len(), n_tokens * n_heads * s_k);
    assert_eq!(v.len(), n_tokens * n_heads * s_v);
    assert_eq!(g.len(), n_tokens * n_heads);
    assert_eq!(beta.len(), n_tokens * n_heads);
    assert_eq!(state.len(), n_heads * s_k * s_v);
    assert_eq!(dst.len(), n_tokens * n_heads * s_v);

    // Pre-allocate buffers
    let mut q_norm = vec![0.0_f64; s_k];
    let mut k_norm = vec![0.0_f64; s_k];

    for h in 0..n_heads {
        let state_base = h * s_k * s_v; // state[h] is [s_k, s_v]

        for t in 0..n_tokens {
            let q_off = (t * n_heads + h) * s_k;
            let k_off = (t * n_heads + h) * s_k;
            let v_off = (t * n_heads + h) * s_v;
            let g_val = (g[t * n_heads + h] as f64).exp();
            let b_val = beta[t * n_heads + h] as f64;
            let dst_off = (t * n_heads + h) * s_v;

            // L2 normalize Q and K
            let q_len: f64 = (0..s_k).map(|i| {
                let v = q[q_off + i] as f64;
                v * v
            }).sum::<f64>().sqrt();
            let k_len: f64 = (0..s_k).map(|i| {
                let v = k[k_off + i] as f64;
                v * v
            }).sum::<f64>().sqrt();

            let q_inv = if q_len > 0.0 { 1.0 / q_len } else { 0.0 };
            let k_inv = if k_len > 0.0 { 1.0 / k_len } else { 0.0 };

            for i in 0..s_k {
                q_norm[i] = q[q_off + i] as f64 * q_inv;
                k_norm[i] = k[k_off + i] as f64 * k_inv;
            }

            // Step 1: gate decay — S *= exp(g)
            for idx in 0..(s_k * s_v) {
                state[state_base + idx] = (state[state_base + idx] as f64 * g_val) as f32;
            }

            // Step 2-3: kv = k_n @ S, delta = (v - kv) * beta
            // kv[j] = sum_i k_n[i] * state[h][i][j]
            // state[h] layout: [s_k, s_v], so state[h][i][j] = state[state_base + i * s_v + j]
            for j in 0..s_v {
                let mut kv: f64 = 0.0;
                for i in 0..s_k {
                    kv += k_norm[i] * state[state_base + i * s_v + j] as f64;
                }
                let delta_j = (v[v_off + j] as f64 - kv) * b_val;

                // Step 4: S[i][j] += k_n[i] * delta[j]
                for i in 0..s_k {
                    let idx = state_base + i * s_v + j;
                    state[idx] = (state[idx] as f64 + k_norm[i] * delta_j) as f32;
                }
            }

            // Step 5: out[j] = q_n @ S[:,j] * scale
            for j in 0..s_v {
                let mut dot: f64 = 0.0;
                for i in 0..s_k {
                    dot += q_norm[i] * state[state_base + i * s_v + j] as f64;
                }
                dst[dst_off + j] = (dot * scale) as f32;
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
    fn test_gdn_single_token_zero_state() {
        // With zero state, L2Norm, scale:
        // delta[j] = v[j] * beta, S = k_n ⊗ delta, out = (q_n · k_n) * delta * scale
        let s_k = 4;
        let s_v = 4;
        let q = vec![1.0, 0.0, 0.0, 0.0];
        let k = vec![1.0, 0.0, 0.0, 0.0]; // L2Norm → [1,0,0,0]
        let v = vec![2.0, 3.0, 4.0, 5.0];
        let g = vec![0.0_f32]; // exp(0)=1
        let beta = vec![1.0_f32];
        let mut state = vec![0.0_f32; s_k * s_v];
        let mut dst = vec![0.0_f32; s_v];

        gated_delta_net(&q, &k, &v, &g, &beta, &mut state, &mut dst, 1, 1, s_k, s_v);

        // q_n = [1,0,0,0], k_n = [1,0,0,0], q_n·k_n = 1.0
        // delta = v * 1 = v, S[0][j] = v[j], S[i>0][j] = 0
        // out[j] = q_n · S[:,j] * scale = S[0][j] * scale = v[j] / sqrt(4) = v[j] / 2
        let scale = 1.0 / (s_k as f64).sqrt();
        for j in 0..s_v {
            let expected = (v[j] as f64 * scale) as f32;
            assert!((dst[j] - expected).abs() < 1e-5, "j={j}: {} vs {}", dst[j], expected);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_gdn_gate_decay() {
        let s_k = 2;
        let s_v = 2;
        let q = vec![1.0, 0.0];
        let k = vec![0.0, 0.0]; // zero k → k_n is zero, no update
        let v = vec![0.0, 0.0];
        let g = vec![-std::f32::consts::LN_2]; // ln(0.5)
        let beta = vec![1.0_f32];

        // State [s_k=2, s_v=2], all 1.0
        let mut state = vec![1.0_f32; s_k * s_v];
        let mut dst = vec![0.0_f32; s_v];

        gated_delta_net(&q, &k, &v, &g, &beta, &mut state, &mut dst, 1, 1, s_k, s_v);

        // After gating: S *= 0.5. k_n = [0,0] so no update.
        // q_n = [1,0], out[j] = S[0][j] * scale = 0.5 * 1/sqrt(2)
        for s in &state {
            assert!((*s - 0.5).abs() < 1e-5, "state={s}");
        }
    }
}
