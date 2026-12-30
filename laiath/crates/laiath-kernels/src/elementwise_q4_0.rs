// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for element-wise SYCL kernels.
// @laiath-trace-BEGIN (auto-generated; regenerate by parsing extern "C" blocks and generating mod raw + timing wrappers)
#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_rms_norm(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        pub fn laiath_silu(x: *const f32, dst: *mut f32, n: i32) -> i32;
        /// In-place BF16 round-trip for Step-1 bf16-activation simulation.
        /// Gated at call sites by LAIATH_BF16_ACT (see crate::model::bf16_act).
        pub fn laiath_bf16_roundtrip(buf: *mut f32, n: i32) -> i32;
        pub fn laiath_add(a: *const f32, b: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_mul(a: *const f32, b: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_swiglu(gate: *const f32, up: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_softmax(x: *const f32, dst: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_rope_neox(x: *const f32, dst: *mut f32, positions: *const i32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32) -> i32;
        /// Gemma 4 proportional NeoX RoPE (FA layers). See `elementwise.rs`
        /// for the doc.
        pub fn laiath_rope_neox_proportional(x: *const f32, dst: *mut f32, positions: *const i32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32) -> i32;
        /// M-RoPE (Qwen3.5/3.6-VL) standalone variant. See `elementwise.rs`
        /// for the doc.
        pub fn laiath_rope_neox_mrope(x: *const f32, dst: *mut f32, positions: *const i32, mrope_section: *const i32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32) -> i32;
        /// M-RoPE variant of the fused per-head rms_norm + rope_neox kernel
        /// (f32 I/O). `positions` is `[3*n_tokens]`, `mrope_section` is `[3]`.
        /// See `element_wise.cpp`'s `laiath_rms_norm_rope_neox_per_head_mrope`
        /// doc for the 3-axis pos_vec merge construction.
        pub fn laiath_rms_norm_rope_neox_per_head_mrope(
            x: *const f32, weight: *const f32, positions: *const i32, mrope_section: *const i32,
            dst: *mut f32,
            n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32,
            eps: f32,
        ) -> i32;
        /// bf16 I/O variant of `laiath_rms_norm_rope_neox_per_head_mrope`.
        pub fn laiath_rms_norm_rope_neox_per_head_mrope_bf16(
            x: *const u16, weight: *const f32, positions: *const i32, mrope_section: *const i32,
            dst: *mut u16,
            n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32,
            eps: f32,
        ) -> i32;
        pub fn laiath_sigmoid(x: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_esimd_add(a: *const f32, b: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_esimd_mul(a: *const f32, b: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_esimd_silu(x: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_esimd_sigmoid(x: *const f32, dst: *mut f32, n: i32) -> i32;
        /// Fused FA gate-apply (bf16 I/O): dst[i] = sigmoid(gate[i]) * attn_out[i].
        /// In-place safe (dst may alias attn_out). f32 compute, single bf16 store.
        pub fn laiath_fa_gate_apply_bf16(gate: *const u16, attn_out: *const u16, dst: *mut u16, n: i32) -> i32;
        pub fn laiath_esimd_swiglu(gate: *const f32, up: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_esimd_rms_norm(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// Multi-thread RMSNorm (f32 in/out). Same math as `laiath_esimd_rms_norm`
        /// but one workgroup per row with T threads reducing via SLM. Drop-in for
        /// any `ncols > 0` / `nrows >= 1`; fixes the decode `nrows=1` single-thread
        /// reduction anti-pattern.
        pub fn laiath_esimd_rms_norm_mt(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// Muse-Glimmer decode RMSNorm (f32 in/out), only `nrows == 1`, `ncols == 6656` with `x`,
        /// `weight` and `dst` 16-byte aligned; anything else returns -1 and launches nothing (the caller
        /// then runs `laiath_esimd_rms_norm_mt`). One 16-thread work-group, `x` read once, fixed
        /// reduction order: bit-exact run to run, summation order differs from `laiath_esimd_rms_norm_mt`.
        /// `dst` may alias `x`; `dst` must not overlap `weight`.
        pub fn laiath_muse_glimmer_rms_norm_f32_6656(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// Muse-Glimmer verify RMSNorm (f32 in/out), `nrows >= 1` rows of width 6656 with `x`, `weight` and `dst`
        /// 16-byte aligned; anything else returns -1 and launches nothing. Row r is bit-identical to
        /// `laiath_muse_glimmer_rms_norm_f32_6656` on row r. `dst` may alias `x`; `dst` must not overlap `weight`.
        pub fn laiath_muse_glimmer_verify_rms_norm_f32_6656(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// Fused residual-add + RMSNorm (f32 in/out): one launch for
        ///   hidden[i] += addend[i] (stored back);
        ///   normed[i] = hidden[i] * rms_inv * weight[i].
        /// Bit-identical to `laiath_esimd_add(hidden, addend, hidden)` then
        /// `laiath_esimd_rms_norm_mt(hidden, weight, normed)`. `normed` may
        /// alias `hidden` (in-place fuse site).
        pub fn laiath_esimd_fused_add_rms_norm_f32(hidden: *mut f32, addend: *const f32, weight: *const f32, normed: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        pub fn laiath_conv1d_depthwise(input: *const f32, weight: *const f32, output: *mut f32, channels: i32, seq_len: i32, kernel_size: i32) -> i32;
        pub fn laiath_matvec_f32(weight: *const f32, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// KB5: row-invariant M-token `laiath_matvec_f32` (one launch); token t bit-identical to the m = 1 call. -4 on bad args.
        pub fn laiath_matvec_f32_m(weight: *const f32, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_matvec_f32_m2(weight_a: *const f32, weight_b: *const f32, input: *const f32, output_a: *mut f32, output_b: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// Batched f32 matvec: one launch for M tokens × nrows outputs.
        pub fn laiath_matvec_f32_batched(weight: *const f32, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// WP-PF5K: token x row tiled `laiath_matvec_f32_batched`, bit-identical output; -4 on bad args.
        pub fn laiath_matvec_f32_batched_tiled(weight: *const f32, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_top_k_softmax(logits: *const f32, indices: *mut i32, weights: *mut f32, n: i32, k: i32) -> i32;
        /// Batched top-k+softmax: one launch for M tokens (n in {192,256}, k=8).
        pub fn laiath_top_k_softmax_batched(logits: *const f32, indices: *mut i32, weights: *mut f32, m: i32, n: i32, k: i32) -> i32;
        /// WP-F2 dual router (plan §17.11.4): one launch of the batched f32 matvec on (w0 -> out0)
        /// and (w1 -> out1) with the same input; bit-identical to two `laiath_matvec_f32_batched`.
        pub fn laiath_matvec_f32_batched_dual(w0: *const f32, w1: *const f32, input: *const f32, out0: *mut f32, out1: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// WP-F2 dual router: one launch of the batched top-k+softmax on (l0 -> idx0, wgt0) and
        /// (l1 -> idx1, wgt1); bit-identical to two `laiath_top_k_softmax_batched` calls.
        pub fn laiath_top_k_softmax_batched_dual(l0: *const f32, idx0: *mut i32, wgt0: *mut f32, l1: *const f32, idx1: *mut i32, wgt1: *mut f32, m: i32, n: i32, k: i32) -> i32;
        /// SMOE top-16 ESIMD kernel: returns top-16 indices, softmax weights,
        /// AND raw logits (pre-softmax) for SMOE substitute scanning.
        pub fn laiath_top_k_softmax_batched_smoe(logits: *const f32, indices: *mut i32, weights: *mut f32, raw_logits: *mut f32, m: i32, n: i32) -> i32;
        /// Top-K router with a gating mode (K2). See the safe-side doc on `laiath_top_k_gating`.
        pub fn laiath_top_k_gating(logits: *const f32, bias: *const f32, indices: *mut i32, weights: *mut f32, m: i32, n: i32, k: i32, mode: i32, scale: f32) -> i32;
        /// KD4 row-strided gated activation with a mode. See the safe-side doc on `laiath_esimd_gated_act`.
        pub fn laiath_esimd_gated_act(gate: *const f32, up: *const f32, dst: *mut f32, rows: i32, inter: i32, in_stride: i32, mode: i32, gate_cap: f32, up_cap: f32) -> i32;
        /// WP-PERF-R10K: bf16-io sibling of `laiath_esimd_gated_act`. See the safe-side doc on `laiath_esimd_gated_act_bf16io`.
        pub fn laiath_esimd_gated_act_bf16io(gate: *const u16, up: *const u16, dst: *mut u16, rows: i32, inter: i32, in_stride: i32, mode: i32, gate_cap: f32, up_cap: f32) -> i32;
        /// S4 perf r8 R1: `laiath_esimd_gated_act_bf16io` with the packed-word geometry; same contract, bit-identical.
        pub fn laiath_esimd_gated_act_bf16io_pk(gate: *const u16, up: *const u16, dst: *mut u16, rows: i32, inter: i32, in_stride: i32, mode: i32, gate_cap: f32, up_cap: f32) -> i32;
        /// R97h: GPU-side MoE bucket pass. Replaces the host
        /// D2H+CPU-bucket+H2D round-trip in moe_forward_prefill_kquant_hybrid.
        /// All output buffers are device USM, caller-allocated. Limit:
        /// n_experts <= 256.
        pub fn laiath_moe_bucket_topk(
            topk_idx: *const i32, topk_wgt: *const f32,
            flat_tokidx: *mut i32, flat_wgt: *mut f32,
            inv_perm: *mut i32, inv_wgt: *mut f32,
            expert_offset: *mut i32, expert_counts: *mut i32,
            // Optional: when non-null, also writes
            // expert_indices_per_row[pos] = e for each gathered (token,
            // expert) pair at position `pos`. Pass null to skip.
            expert_indices_per_row: *mut i32,
            m: i32, k: i32, n_experts: i32,
        ) -> i32;
        /// `laiath_moe_bucket_topk` plus the hit-expert list (ascending expert
        /// id) and its length, written in the same pass 3; both nullable.
        pub fn laiath_moe_bucket_topk_active(
            topk_idx: *const i32, topk_wgt: *const f32,
            flat_tokidx: *mut i32, flat_wgt: *mut f32,
            inv_perm: *mut i32, inv_wgt: *mut f32,
            expert_offset: *mut i32, expert_counts: *mut i32,
            expert_indices_per_row: *mut i32,
            active_experts: *mut i32, active_count: *mut i32,
            m: i32, k: i32, n_experts: i32,
        ) -> i32;
        /// Total global work-items of the bucket launches (C-ITEMS).
        pub fn laiath_moe_bucket_topk_active_items(m: i32, k: i32, n_experts: i32) -> i64;
        /// Gemma 4 routing: softmax over ALL n experts → top-k by weight →
        /// renormalize → optional `per_expert_scale` fold.
        ///
        /// Different from `laiath_top_k_softmax_batched` (which does top-k
        /// FIRST and softmax over only the surviving k weights).
        ///
        /// `per_expert_scale` is `[n]` F32; pass null pointer to skip the
        /// fold. When non-null, `weights[m, j] *= per_expert_scale[indices[m, j]]`
        /// after the renorm.
        ///
        /// Stage B.3 fast-path: `n=128, k=8` (Gemma 4 26B-A4B). Other shapes
        /// return -1.
        pub fn laiath_softmax_then_topk_renorm_batched(
            logits: *const f32,
            per_expert_scale: *const f32,
            indices: *mut i32,
            weights: *mut f32,
            m: i32, n: i32, k: i32,
        ) -> i32;
        /// GPU argmax over `logits[0..n]`. Writes the winning index to `out_token[0]`.
        /// When `mask_eos != 0`, treats `logits[eos_id]` as -inf. Tie-break: lower
        /// index wins on equal values (matches CPU `argmax` in generate.rs).
        pub fn laiath_argmax_f32(logits: *const f32, n: i32, eos_id: i32, mask_eos: i32, out_token: *mut i32) -> i32;
        /// Multi-row argmax. `logits` is `[m, n]` row-major; writes
        /// `out_tokens[row]` for each of the `m` rows. Same tie-break (lower index
        /// wins) and same EOS masking as `laiath_argmax_f32`. Single SYCL launch,
        /// one workgroup per row.
        pub fn laiath_argmax_f32_m(logits: *const f32, n: i32, eos_id: i32, mask_eos: i32, out_tokens: *mut i32, m: i32) -> i32;
        /// Multi-row argmax over the pooled rows of co-batched sessions (S3 KD):
        /// row r is session r / rows_per_sess and masks EOS when that bit of
        /// `mask_bits` is set (bit index clamped to 63). Per-row result ==
        /// `laiath_argmax_f32_m` on that row.
        pub fn laiath_argmax_f32_m_sessmask(logits: *const f32, n: i32, eos_id: i32, mask_bits: u64, rows_per_sess: i32, out_tokens: *mut i32, m: i32) -> i32;
        /// Streaming logprobs (issue #512). For each of `m` rows of `logits[m, n]`
        /// (row-major) writes `out_logsumexp[row]` (full-vocab log-sum-exp
        /// normalizer) and the descending top-`k` `(out_topk_ids, out_topk_logits)`
        /// per row. Same EOS masking + tie-break (lower index wins) as
        /// `laiath_argmax_f32_m`. `k` is capped at 20. Host derives any token's
        /// logprob as `logit - logsumexp`.
        pub fn laiath_logprobs_topk_rows(logits: *const f32, n: i32, eos_id: i32, mask_eos: i32, k: i32, out_logsumexp: *mut f32, out_topk_ids: *mut i32, out_topk_logits: *mut f32, m: i32) -> i32;
        pub fn laiath_topk_rows_k16(logits: *const f32, n: i32, k: i32, out_topk_ids: *mut i32, out_topk_logits: *mut f32, m: i32) -> i32;
        pub fn laiath_scaled_add(dst: *mut f32, src: *const f32, scale: f32, n: i32) -> i32;
        pub fn laiath_zero(dst: *mut f32, n: i32) -> i32;
        pub fn laiath_dot_sigmoid(weight: *const f32, input: *const f32, output: *mut f32, n: i32) -> i32;
        /// Task 3: ESIMD-vectorized dot-sigmoid for bf16 input. block_load<float,64>
        /// + block_load<uint16_t,64> + bit-shift. Single thread per workgroup,
        /// 8 rotating accumulators. ~5× faster than the former scalar bf16 kernel
        /// for n=2048.
        pub fn laiath_esimd_dot_sigmoid_bf16(weight: *const f32, input_bf16: *const u16, output: *mut f32, n: i32) -> i32;
        pub fn laiath_scaled_add_ptr(dst: *mut f32, src: *const f32, scale_ptr: *const f32, n: i32) -> i32;
        pub fn laiath_scaled_add_ptr_m(dst: *mut f32, src: *const f32, scale_vec: *const f32, m: i32, n: i32) -> i32;
        /// MoE routed-expert weighted sum in one launch (round 5):
        /// `dst[t,i] = sum_j w[t*k+j] * src[(t*k+j)*n+i]` (j ascending), then
        /// `+ add[t*n+i]` when `add` is non-null; `dst_bf16` (nullable) gets the
        /// RNE bf16 mirror. Bit-identical to zero + k x `laiath_scaled_add`
        /// (+ `laiath_scaled_add(add, 1.0)`). Returns -4 on bad args.
        pub fn laiath_moe_weighted_sum_f32_m(src: *const f32, w: *const f32, add: *const f32, dst: *mut f32, dst_bf16: *mut u16, m: i32, k: i32, n: i32) -> i32;
        /// WP-PF5K: `laiath_moe_weighted_sum_f32_m` reading src row `row_idx[t*k+j]` instead of
        /// `t*k+j`; bit-identical to the old entry on the gathered rows. `row_idx` non-null (-4).
        pub fn laiath_moe_weighted_sum_f32_m_rows(src: *const f32, row_idx: *const i32, w: *const f32, add: *const f32, dst: *mut f32, dst_bf16: *mut u16, m: i32, k: i32, n: i32) -> i32;
        /// WP-PERF-R10K: `laiath_moe_weighted_sum_f32_m_rows` with bf16 src rows. See the safe-side doc.
        pub fn laiath_moe_weighted_sum_m_rows_bf16src(src: *const u16, row_idx: *const i32, w: *const f32, add: *const f32, dst: *mut f32, dst_bf16: *mut u16, m: i32, k: i32, n: i32) -> i32;
        /// S4 perf r8 M1: multi-query `laiath_moe_weighted_sum_f32_m_rows` (nq 1..=4, k 1..=8, no add, no bf16
        /// mirror): `dst_q = _m_rows(src, row_idx, w + q*w_qstride)`, each src value read once. `d1..d3` may be
        /// null past `nq`. Returns -4 on bad args.
        pub fn laiath_mix_wsum_f32_mq_rows(src: *const f32, row_idx: *const i32, w: *const f32, w_qstride: i32, d0: *mut f32, d1: *mut f32, d2: *mut f32, d3: *mut f32, nq: i32, m: i32, k: i32, n: i32) -> i32;
        /// In-place M-RoPE of Q (`n_q_heads`) and K (`n_k_heads`) in one launch;
        /// bit-identical to two `laiath_rope_neox_mrope` calls. Returns -4 on bad args.
        pub fn laiath_rope_neox_mrope_qk(q: *mut f32, k: *mut f32, positions: *const i32, mrope_section: *const i32, n_tokens: i32, n_q_heads: i32, n_k_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32) -> i32;
        /// WP-DK2KB K4: decode (one token) `laiath_rope_neox_mrope_qk` plus the
        /// paged bf16 K/V write of `laiath_kv_write_pos_bf16_paged_m_nsess`
        /// (n_sessions 1, m 1) in one launch; q, k and pool bytes bit-identical
        /// to that two-call sequence. `*_arr` are the device u64 bundle slots
        /// (k_pool, v_pool, block table, pos_start, n_blocks) of the FA layer.
        /// Returns -4 on bad args.
        pub fn laiath_rope_neox_mrope_qk_kvw(q: *mut f32, k: *mut f32, v: *const f32, positions: *const i32, mrope_section: *const i32, n_q_heads: i32, n_k_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32, k_pool_arr: *const u64, v_pool_arr: *const u64, bt_arr: *const u64, pos_arr: *const u64, nblk_arr: *const u64, page_size: i32, kv_stride: i32) -> i32;
        /// `dst = sigmoid(gate) * x` in one launch (`gate` not overwritten).
        pub fn laiath_esimd_sigmoid_mul(gate: *const f32, x: *const f32, dst: *mut f32, n: i32) -> i32;
        /// `dst = f32_to_bf16_copy(sigmoid_mul(gate, x))` bit for bit in one launch
        /// (no f32 result written; `dst` must not alias `gate`/`x`). Returns -4 on bad args.
        pub fn laiath_esimd_sigmoid_mul_bf16out(gate: *const f32, x: *const f32, dst: *mut u16, n: i32) -> i32;
        /// S4 perf r4 (F3): `dst = sigmoid_mul(gate, bf16_to_f32_copy(x))` bit for bit in one launch
        /// (`dst` must not overlap `x`). Returns -4 on bad args.
        pub fn laiath_esimd_sigmoid_mul_bf16in(gate: *const f32, x: *const u16, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_dequant_matvec_q4_k_batched(weight_base: *const u8, expert_indices: *const i32, expert_stride: i64, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32;
        pub fn laiath_dequant_matvec_q5_k_batched(weight_base: *const u8, expert_indices: *const i32, expert_stride: i64, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32;
        pub fn laiath_conv1d_decode_silu(state: *const f32, input: *const f32, weight: *const f32, output: *mut f32, new_state: *mut f32, channels: i32) -> i32;
        /// KB2: N-session x M-row f32 form of `laiath_conv1d_decode_silu`.
        pub fn laiath_conv1d_decode_silu_batch_n(conv_state_ptrs: *const *mut f32, conv_pertok_ptrs: *const *mut f32, input: *const f32, weight: *const f32, output: *mut f32, seq_q: *const i32, cumsum: *const i32, batch_n: i32, channels: i32) -> i32;
        pub fn laiath_qkv_split_expand(qkv: *const f32, q_exp: *mut f32, k_exp: *mut f32, v: *mut f32, n_qk_heads: i32, n_v_heads: i32, s_k: i32) -> i32;
        /// KB4: row-major M-row f32 `laiath_qkv_split_expand` (one launch); each row bit-identical to the solo call. -4 on bad args.
        pub fn laiath_qkv_split_expand_m(qkv: *const f32, q_exp: *mut f32, k_exp: *mut f32, v: *mut f32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, m: i32) -> i32;
        pub fn laiath_gdn_gate(alpha: *const f32, ssm_a: *const f32, dt_bias: *const f32, gate: *mut f32, total: i32, n_heads: i32) -> i32;
        pub fn laiath_interleaved_split(qg: *const f32, q: *mut f32, gate: *mut f32, n_heads: i32, head_dim: i32) -> i32;
        pub fn laiath_interleaved_split_qg(src: *const f32, q_out: *mut f32, gate_out: *mut f32, seq: i32, n_heads: i32, head_dim: i32) -> i32;
        pub fn laiath_concat_halves_2h(e_src: *const f32, h_src: *const f32, dst: *mut f32, seq: i32, h: i32, e_off: i32, h_off: i32) -> i32;
        pub fn laiath_kv_write_pos(dst: *mut f32, src: *const f32, pos: i32, stride: i32) -> i32;
        /// Step-2.1 bf16 KV append: convert one token's f32 K/V to bf16 and
        /// write at slot `pos` of a `[max_ctx, stride]` u16 cache.
        pub fn laiath_kv_write_pos_bf16_out(dst: *mut u16, src: *const f32, pos: i32, stride: i32) -> i32;
        /// Multi-M variant of `laiath_kv_write_pos_bf16_out`. Writes M consecutive
        /// positions in ONE launch. `src` is `[M, stride]` f32 (row t is the K or V
        /// for slot `pos_start + t`); `dst` is the persistent `[max_ctx, stride]` u16
        /// cache. Bit-identical to a seq loop of M `laiath_kv_write_pos_bf16_out`
        /// calls, but amortizes launch overhead for fast_batched_verify.
        pub fn laiath_kv_write_pos_bf16_out_m(dst: *mut u16, src: *const f32, pos_start: i32, stride: i32, m: i32) -> i32;
        /// P2.2-b paged KV write: write one token's f32 K or V into a multi-layer
        /// paged pool at logical position `pos`. Pool layout is
        /// `[n_fa_layers × n_blocks_per_session × page_size × kv_stride]` (u16 bf16).
        /// The kernel resolves `block_table[pos/page_size]` and applies the
        /// `fa_layer_rank` offset internally — caller passes the shared pool base.
        pub fn laiath_kv_write_pos_bf16_paged(kv_pool: *mut u16, block_table: *const i32, fa_layer_rank: i32, n_blocks_per_session: i32, page_size: i32, pos: i32, kv_stride: i32, src_f32: *const f32) -> i32;
        /// Multi-M variant of `laiath_kv_write_pos_bf16_paged`. Writes M consecutive
        /// positions starting at `pos_start` in ONE launch. Bit-identical to a seq
        /// loop of M paged writes; amortizes launch overhead for MTP verify batched
        /// and prefill-continuation writes.
        pub fn laiath_kv_write_pos_bf16_paged_m(kv_pool: *mut u16, block_table: *const i32, fa_layer_rank: i32, n_blocks_per_session: i32, page_size: i32, pos_start: i32, kv_stride: i32, m: i32, src_f32: *const f32) -> i32;
        /// N-session paged K+V write in one launch (S3 KD). Device u64 arrays
        /// per session: K pool, V pool (layer-sliced), block table, pos_start,
        /// n_blocks. Rows of session s are src rows [s*m, s*m+m). A row past
        /// n_blocks is skipped on device (the caller checks the bound first).
        pub fn laiath_kv_write_pos_bf16_paged_m_nsess(k_pool_arr: *const u64, v_pool_arr: *const u64, bt_arr: *const u64, pos_arr: *const u64, nblk_arr: *const u64, n_sessions: i32, page_size: i32, kv_stride: i32, m: i32, k_src: *const f32, v_src: *const f32) -> i32;
        /// Ragged form of `laiath_kv_write_pos_bf16_paged_m_nsess` (Gemma 4 batched verify / draft).
        /// `m_valid_arr` / `skip_row0_arr`: nullable device u64 arrays of `n_sessions`; row j of session s
        /// (source row `s*mx + j`) is written at `pos[s] + j` only when `j < m_valid[s]` and not
        /// (`j == 0` and `skip_row0[s] != 0`). Null = all `mx` rows / no skip.
        pub fn laiath_kv_write_pos_bf16_paged_m_nsess_ragged(k_pool_arr: *const u64, v_pool_arr: *const u64, bt_arr: *const u64, pos_arr: *const u64, nblk_arr: *const u64, m_valid_arr: *const u64, skip_row0_arr: *const u64, n_sessions: i32, page_size: i32, kv_stride: i32, mx: i32, k_src: *const f32, v_src: *const f32) -> i32;
        /// Global work-item count the ragged write submits for these args (0 = no launch, < 0 = bad args).
        pub fn laiath_kv_write_pos_bf16_paged_m_nsess_ragged_items(k_pool_arr: *const u64, v_pool_arr: *const u64, bt_arr: *const u64, pos_arr: *const u64, nblk_arr: *const u64, m_valid_arr: *const u64, skip_row0_arr: *const u64, n_sessions: i32, page_size: i32, kv_stride: i32, mx: i32, k_src: *const f32, v_src: *const f32) -> i64;
        /// Paged-KV gather: read `kv_pool` for absolute positions `[0, seq_k)`
        /// (each row resolved via `block_table` + `fa_layer_rank`) and write a
        /// contiguous bf16 head-major buffer `dst_htd_bf16[n_kv, seq_k, head_dim]`.
        /// Used by Gemma 4 chunk-N FA-layer attention to feed the chunk-0 oneDNN
        /// BMM ladder instead of the per-token paged-decode SDP fallback.
        pub fn laiath_kv_read_paged_to_htd_bf16(kv_pool: *const u16, block_table: *const i32, fa_layer_rank: i32, n_blocks_per_session: i32, page_size: i32, seq_k: i32, n_kv: i32, head_dim: i32, dst_htd_bf16: *mut u16) -> i32;
        /// THD-output sibling of `laiath_kv_read_paged_to_htd_bf16`. Writes
        /// `dst_thd_bf16[seq_k, n_kv, head_dim]` instead of `[n_kv, seq_k, head_dim]`.
        /// Used by chunk-N SWA fast path to feed chunk-0's contiguous-K/V
        /// `laiath_esimd_sdp_hd256_bf16_band_swa` (which expects THD layout).
        pub fn laiath_kv_read_paged_to_thd_bf16(kv_pool: *const u16, block_table: *const i32, fa_layer_rank: i32, n_blocks_per_session: i32, page_size: i32, seq_k: i32, n_kv: i32, head_dim: i32, dst_thd_bf16: *mut u16) -> i32;
        /// DropKV KD1: per-FA-layer eviction scores (WRITES `scores[n_kv, kv_len]`).
        /// See `sycl/dropkv_kernels.cpp` / ffi.h for the contract.
        pub fn laiath_dropkv_score_paged_bf16(q_win: *const f32, a_win: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32, page_size: i32, total_pool_blocks: i32, kv_len: i32, w: i32, n_heads: i32, n_kv: i32, head_dim: i32, scale: f32, scores: *mut f32, scratch: *mut f32) -> i32;
        pub fn laiath_dropkv_score_scratch_bytes(kv_len: i32, n_kv: i32) -> usize;
        /// DropKV KD2: per-KV-head token-segment moves `(kv_head, src, dst)` in one FA layer slice.
        pub fn laiath_kv_move_tokens_paged_bf16(k_pool: *mut u16, v_pool: *mut u16, block_table: *const i32, page_size: i32, total_pool_blocks: i32, moves: *const i32, n_moves: i32, n_kv: i32, head_dim: i32) -> i32;
        /// Step-2.2 inverse of laiath_esimd_f32_to_bf16_copy.
        pub fn laiath_bf16_to_f32_copy(src: *const u16, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_esimd_rms_norm_bf16(x: *const u16, weight: *const f32, dst: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32;
        pub fn laiath_esimd_add_bf16(a: *const u16, b: *const u16, dst: *mut u16, n: i32) -> i32;
        pub fn laiath_esimd_f32_to_bf16_copy(src: *const f32, dst: *mut u16, n: i32) -> i32;
        /// `n_arrays` f32 -> bf16 copies of `n` elements each in one launch
        /// (S3 KD). `src_ptrs` / `dst_ptrs` are device arrays of pointers.
        pub fn laiath_esimd_f32_to_bf16_copy_nptr(src_ptrs: *const u64, dst_ptrs: *const u64, n_arrays: i32, n: i32) -> i32;
        /// `f32_to_bf16_copy(x -> dst16)` then `bf16_to_f32_copy(dst16 -> x)` in one launch, same bytes.
        pub fn laiath_esimd_f32_bf16_roundtrip_dual(x: *mut f32, dst16: *mut u16, n: i32) -> i32;
        pub fn laiath_esimd_bf16_to_f32_copy(src: *const u16, dst: *mut f32, n: i32) -> i32;
        /// K-M20: `f32_to_bf16_copy(x, dst)` then `bf16_to_f32_copy(dst, x)` in one launch (same bytes).
        pub fn laiath_esimd_f32_bf16_round_dual(x: *mut f32, dst: *mut u16, n: i32) -> i32;
        /// f32 weight × bf16 input → f32 output. For router matvec.
        pub fn laiath_matvec_f32w_bf16in(weight: *const f32, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// WP-F2 dual router (plan §17.11.4): one launch of `laiath_matvec_f32w_bf16in` on
        /// (w0 -> out0) and (w1 -> out1) with the same bf16 input; bit-identical to two calls.
        pub fn laiath_matvec_f32w_bf16in_dual(w0: *const f32, w1: *const f32, input: *const u16, out0: *mut f32, out1: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// f32 weight × bf16 input → bf16 output. No conversion needed.
        pub fn laiath_matvec_f32w_bf16io(weight: *const f32, input: *const u16, output: *mut u16, nrows: i32, ncols: i32) -> i32;
        /// Multi-M variant: one launch handles m tokens. weight [nrows, ncols]
        /// shared; input [m, ncols] bf16; output [m, nrows] bf16. Bit-identical
        /// to m sequential `laiath_matvec_f32w_bf16io` calls (same warp reduction).
        /// Used by fast_batched_verify GDN alpha/beta projections to eliminate
        /// the per-token submit launch overhead.
        pub fn laiath_matvec_f32w_bf16io_m(weight: *const f32, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32;
        /// T6-β: fused GDN alpha + beta projections, multi-M. One launch,
        /// separate weights, separate outputs, shared bf16 input. Bit-identical to two _m calls.
        pub fn laiath_matvec_f32w_bf16io_m_ab(alpha_weight: *const f32, beta_weight: *const f32, input: *const u16, alpha_out: *mut u16, beta_out: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Single-dispatch fuse of the SCALAR sub-group fallback inside
        /// `laiath_matvec_f32w_bf16io_m_ab`. Bit-identical to it (same
        /// per-lane accumulate order, same butterfly, same bf16 cast) — only
        /// the group-id → (row, which) mapping differs. Delegates to
        /// `..._m_ab` when `ncols % 2048 == 0` so that shape keeps the
        /// baseline's ESIMD arm. See `sycl/gdn_matvec_f32w_ab_fused.cpp`.
        pub fn laiath_matvec_f32w_bf16io_m_ab_fused1(alpha_weight: *const f32, beta_weight: *const f32, input: *const u16, alpha_out: *mut u16, beta_out: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Prefill-row form of `..._m_ab_fused1` (token x row register tile);
        /// bit-identical to fused1 for every shape fused1 accepts, same
        /// delegation. See `sycl/gdn_matvec_f32w_ab_fused.cpp`.
        pub fn laiath_matvec_f32w_bf16io_m_ab_prefill(alpha_weight: *const f32, beta_weight: *const f32, input: *const u16, alpha_out: *mut u16, beta_out: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32;
        /// Task 2: ESIMD-vectorized bf16-weight × bf16-input router matvec,
        /// f32 output. block_load<uint16_t, 64> + VL=512/K_SPLIT=2 pattern.
        /// Tuned for the [256, 2048] router shapes.
        pub fn laiath_esimd_matvec_bf16(weight: *const u16, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        /// Multi-M variant: ONE launch computes M router matvecs sharing the
        /// same weight `[nrows, ncols]` bf16. `input` is `[M, ncols]` bf16,
        /// `output` is `[M, nrows]` f32 row-major. Math-identical to looping
        /// the seq=1 kernel over t in 0..M with per-token offsets.
        pub fn laiath_esimd_matvec_bf16_m(weight: *const u16, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32;
        /// WP-P16b: one exact DSpark markov step (pruned matvec_bf16 +
        /// scaled_add + argmax_f32_m, same id, base_row untouched). See
        /// `sycl/markov_pruned_argmax.cpp` / ffi.h for the contract.
        pub fn laiath_markov_pruned_argmax(base_row: *const f32, w2_bf16: *const u16, w2_bound: *const f32, h_bf16: *const u16, vocab: i32, rank: i32, bound_kind: i32, cap: i32, out_id: *mut i32, scratch: *mut u8) -> i32;
        pub fn laiath_markov_pruned_scratch_bytes(vocab: i32, cap: i32) -> usize;
        /// Full-vocabulary sampled draw of m logits rows; see `sycl/sample_rows.cpp` / ffi.h.
        pub fn laiath_sample_rows(logits: *const f32, work: *mut f32, n: i32, m: i32, params: *const u32, inv_t: f32, top_p: f32, top_k: i32, out: *mut u32, scratch: *mut u8) -> i32;
        pub fn laiath_sample_rows_scratch_bytes(n: i32, m: i32) -> usize;
        pub fn laiath_conv1d_decode_silu_bf16(state: *const u16, input: *const u16, weight: *const f32, output: *mut u16, new_state: *mut u16, channels: i32) -> i32;
        /// Mega-fuse Stage 1: conv1d_decode_silu + QKV split + GQA expand.
        /// Replaces 3 kernel launches (conv1d + 2 qkv_split_expand lambdas)
        /// with a single elementwise kernel over qkv_dim lanes.
        pub fn laiath_conv1d_decode_silu_split_expand_bf16(
            state: *const u16, input: *const u16, weight: *const f32,
            new_state: *mut u16,
            q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
            n_qk_heads: i32, n_v_heads: i32, s_k: i32,
        ) -> i32;
        /// Mega-fuse Stage 2: conv1d_silu + split + gate + beta_sigmoid.
        pub fn laiath_conv1d_silu_split_gate_sigmoid_bf16(
            state: *const u16, input: *const u16, conv_weight: *const f32,
            new_state: *mut u16,
            q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
            alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
            gate_out: *mut u16,
            beta_in: *const u16, beta_out: *mut u16,
            n_qk_heads: i32, n_v_heads: i32, s_k: i32,
        ) -> i32;
        /// Conv1d+SiLU bf16 multi-token verify: ONE launch processes M tokens.
        /// Replaces the M-call inner loop. Emits per-token state snapshots into
        /// `state_per_tok` [M, channels, 3] bf16 so rollback can memcpy.
        pub fn laiath_conv1d_decode_silu_bf16_verify_m(state: *const u16, input: *const u16, weight: *const f32, output: *mut u16, new_state: *mut u16, state_per_tok: *mut u16, channels: i32, m: i32) -> i32;
        /// Mega-fuse Stage 2 verify_m: conv1d_silu + qkv_split_expand + gate +
        /// beta_sigmoid in ONE launch over M tokens. Per-token conv-state
        /// snapshots written to state_per_tok for rollback.
        pub fn laiath_conv1d_silu_split_gate_sigmoid_bf16_verify_m(
            state: *const u16, input: *const u16, conv_weight: *const f32,
            new_state: *mut u16, state_per_tok: *mut u16,
            q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
            alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
            gate_out: *mut u16,
            beta_in: *const u16, beta_out: *mut u16,
            n_qk_heads: i32, n_v_heads: i32, s_k: i32, m: i32,
        ) -> i32;
        /// Mega-fuse Stage 2 BATCH-N: N independent sessions, ONE launch.
        /// Per-session conv state passed as ARRAY of N base pointers (since
        /// each session's state is an independent USM allocation).
        /// QKV input, q_exp/k_exp/v, alpha, beta_in/out, gate_out are
        /// contiguous `[N, ...]` buffers (caller packs after projection).
        /// conv_weight, ssm_a, dt_bias are SHARED.
        /// Math per session is bit-identical to the M=1 mega-fuse.
        pub fn laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n(
            state_ptrs: *const *const u16, input: *const u16, conv_weight: *const f32,
            new_state_ptrs: *const *mut u16,
            q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
            alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
            gate_out: *mut u16,
            beta_in: *const u16, beta_out: *mut u16,
            n_qk_heads: i32, n_v_heads: i32, s_k: i32, batch_n: i32,
        ) -> i32;
        /// CB Phase 4b Step 9: BATCH-N + multi-M variant. Each session
        /// runs `seq_q[i]` tokens through the mega-fuse with rolling
        /// 4-tap conv1d window. State written back is the final (last 3
        /// inputs) of each session's stream. Math per session
        /// bit-identical to running `_bf16` mega-fuse `seq_q[i]` times.
        pub fn laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m(
            state_ptrs: *const *const u16, input: *const u16, conv_weight: *const f32,
            new_state_ptrs: *const *mut u16,
            q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
            alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
            gate_out: *mut u16,
            beta_in: *const u16, beta_out: *mut u16,
            seq_q: *const i32, cumsum: *const i32,
            n_qk_heads: i32, n_v_heads: i32, s_k: i32, batch_n: i32,
        ) -> i32;
        /// CB Phase 4b: BATCH-N + multi-M conv1d mega-fuse VERIFY variant.
        /// Same as `_batch_n_m`, additionally writes per-token rolling-window
        /// 3-tap conv state into `state_per_tok_ptrs[b]` so MTP rejection
        /// rollback can D→D memcpy from a committed position.
        pub fn laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify(
            state_ptrs: *const *const u16, input: *const u16, conv_weight: *const f32,
            new_state_ptrs: *const *mut u16,
            state_per_tok_ptrs: *const *mut u16,
            q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
            alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
            gate_out: *mut u16,
            beta_in: *const u16, beta_out: *mut u16,
            seq_q: *const i32, cumsum: *const i32,
            n_qk_heads: i32, n_v_heads: i32, s_k: i32, batch_n: i32,
        ) -> i32;
        pub fn laiath_qkv_split_expand_bf16(qkv: *const u16, q_exp: *mut u16, k_exp: *mut u16, v: *mut u16, n_qk_heads: i32, n_v_heads: i32, s_k: i32) -> i32;
        /// Multi-token variant: processes M tokens in ONE launch.
        /// qkv: [M, qkv_dim] (qkv_dim = 2*n_qk_heads*s_k + n_v_heads*s_k).
        /// q_exp / k_exp / v: [M, n_v_heads, s_k].
        /// Math-identity: m=1 is bit-identical to laiath_qkv_split_expand_bf16.
        pub fn laiath_qkv_split_expand_bf16_m(qkv: *const u16, q_exp: *mut u16, k_exp: *mut u16, v: *mut u16, n_qk_heads: i32, n_v_heads: i32, s_k: i32, m: i32) -> i32;
        pub fn laiath_gdn_gate_bf16(alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32, gate: *mut u16, total: i32, n_heads: i32) -> i32;
        pub fn laiath_sigmoid_bf16(x: *const u16, dst: *mut u16, n: i32) -> i32;
        /// Fuse A: GDN alpha-gate + beta-sigmoid in one kernel submit.
        pub fn laiath_gdn_gate_sigmoid_bf16(
            alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
            gate: *mut u16, total: i32,
            beta_in: *const u16, beta_out: *mut u16, n: i32,
            n_heads: i32,
        ) -> i32;
        pub fn laiath_swiglu_bf16(gate: *const u16, up: *const u16, dst: *mut u16, n: i32) -> i32;
        /// GeGLU bf16: dst[i] = gate[i] * gelu_tanh(up[i]).
        /// Gemma 4 GeluAndMul convention (gelu applied to UP, not GATE).
        pub fn laiath_geglu_bf16(gate: *const u16, up: *const u16, dst: *mut u16, n: i32) -> i32;
        pub fn laiath_rms_norm_bf16_gdn(x: *const u16, weight: *const f32, dst: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// Fuse B: rms_norm_bf16_gdn + SwiGLU in one kernel.
        /// dst[r,c] = silu(gate[r,c]) * (x[r,c] * rsqrt(ss/ncols+eps) * weight[c]).
        pub fn laiath_rms_norm_swiglu_bf16_gdn(x: *const u16, weight: *const f32, gate: *const u16, dst: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// Round-31: F32 variant of Fuse B for GDN prefill.
        /// Same math as bf16_gdn but f32 throughout. Bit-identical to
        /// (laiath_esimd_rms_norm + laiath_esimd_swiglu) sequence; replaces
        /// 2 launches with 1.
        pub fn laiath_rms_norm_swiglu_f32_gdn(x: *const f32, weight: *const f32, gate: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// Fused residual add + RMSNorm (bf16 I/O, f32 weight).
        /// hidden[i] += attn_out[i]; normed[i] = rms_norm(hidden, weight, eps).
        /// Saves one kernel launch + one read of hidden vs separate add + norm.
        pub fn laiath_fused_add_rms_norm_bf16(hidden: *mut u16, attn_out: *const u16, weight: *const f32, normed: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// `laiath_fused_add_rms_norm_bf16` (bit-identical hidden/normed) plus
        /// `normed_f32[i] = (float)normed[i]` exactly (bf16 bits << 16). Returns -4 on null `normed_f32`.
        pub fn laiath_fused_add_rms_norm_bf16_f32out(hidden: *mut u16, attn_out: *const u16, weight: *const f32, normed: *mut u16, normed_f32: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// f32_to_bf16_copy(add_f32 -> add_bf16) + fused_add_rms_norm_bf16_f32out, one launch.
        pub fn laiath_fused_add_rms_norm_f32add_bf16_f32out(hidden: *mut u16, add_f32: *const f32, weight: *const f32, normed: *mut u16, normed_f32: *mut f32, add_bf16: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// fused_add_rms_norm_bf16_f32out + hadamard_rotate_oop(normed_f32 -> rot), one launch (t265).
        pub fn laiath_fused_add_rms_norm_bf16_f32out_rot(hidden: *mut u16, attn_out: *const u16, weight: *const f32, normed: *mut u16, normed_f32: *mut f32, rot: *mut f32, signs: *const f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// fused_add_rms_norm_f32add_bf16_f32out + hadamard_rotate_oop(normed_f32 -> rot), one launch (t265).
        pub fn laiath_fused_add_rms_norm_f32add_bf16_f32out_rot(hidden: *mut u16, add_f32: *const f32, weight: *const f32, normed: *mut u16, normed_f32: *mut f32, add_bf16: *mut u16, rot: *mut f32, signs: *const f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// Fused f32 add to bf16: dst[i] = bf16(f32(dst[i]) + src[i]).
        /// Replaces separate f32->bf16 copy + bf16 add with one kernel launch.
        /// Used for FA output projection (f32) added into hidden_bf16.
        pub fn laiath_fused_f32_add_to_bf16(dst_bf16: *mut u16, src_f32: *const f32, n: i32) -> i32;
        pub fn laiath_fused_f32_add_rms_norm_bf16(hidden: *mut u16, addend_f32: *const f32, weight: *const f32, normed: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// Fused GDN 4-projection (Q4_0 SOA, bf16 I/O). One kernel launch replacing
        /// QKV/gate/alpha/beta Q4_0 SOA bf16 GEMVs. All 4 share the same bf16 input.
        pub fn laiath_fused_gdn_4proj_q4_0_bf16(qkv_scales: *const u8, qkv_qs: *const u8, qkv_rows: i32, qkv_out: *mut u16, gate_scales: *const u8, gate_qs: *const u8, gate_rows: i32, gate_out: *mut u16, alpha_scales: *const u8, alpha_qs: *const u8, alpha_rows: i32, alpha_out: *mut u16, beta_scales: *const u8, beta_qs: *const u8, beta_rows: i32, beta_out: *mut u16, input_bf16: *const u16, ncols: i32) -> i32;
        pub fn laiath_moe_fused_int4(gate_exps: *const u8, up_exps: *const u8, down_exps: *const u8, gate_shexp: *const u8, up_shexp: *const u8, down_shexp: *const u8, gate_inp_shexp: *const f32, input: *const f32, accum: *mut f32, expert_indices: *const i32, expert_weights: *const f32, n_used: i32, intermediate: i32, hidden_size: i32, shared_intermediate: i32, gate_exp_bytes: i64, up_exp_bytes: i64, down_exp_bytes: i64, s_gate: *mut f32, s_up: *mut f32, s_act: *mut f32, s_down: *mut f32, s_sg: *mut f32, s_su: *mut f32, s_sa: *mut f32, s_sd: *mut f32, s_scalar: *mut f32, down_dtype: i32, shexp_dtype: i32, gate_up_dtype: i32, down_shexp_dtype: i32, gate_shexp_sc: *const u8, gate_shexp_qs: *const u8, up_shexp_sc: *const u8, up_shexp_qs: *const u8, down_shexp_sc: *const u8, down_shexp_qs: *const u8, gate_exps_sc: *const u8, gate_exps_qs: *const u8, up_exps_sc: *const u8, up_exps_qs: *const u8, down_exps_sc: *const u8, down_exps_qs: *const u8, input_bf16: *const u16, accum_bf16: *mut u16, gate_exps_q4k_d: *const u8, gate_exps_q4k_dmin: *const u8, gate_exps_q4k_scales: *const u8, gate_exps_q4k_qs: *const u8, up_exps_q4k_d: *const u8, up_exps_q4k_dmin: *const u8, up_exps_q4k_scales: *const u8, up_exps_q4k_qs: *const u8, gate_exps_q5k_d: *const u8, gate_exps_q5k_dmin: *const u8, gate_exps_q5k_scales: *const u8, gate_exps_q5k_qh: *const u8, gate_exps_q5k_qs: *const u8, up_exps_q5k_d: *const u8, up_exps_q5k_dmin: *const u8, up_exps_q5k_scales: *const u8, up_exps_q5k_qh: *const u8, up_exps_q5k_qs: *const u8, gate_shexp_q8_scales: *const u8, gate_shexp_q8_values: *const u8, up_shexp_q8_scales: *const u8, up_shexp_q8_values: *const u8, down_shexp_q8_scales: *const u8, down_shexp_q8_values: *const u8, gate_shexp_q6k_ql: *const u8, gate_shexp_q6k_qh: *const u8, gate_shexp_q6k_scales: *const u8, gate_shexp_q6k_d: *const u8, up_shexp_q6k_ql: *const u8, up_shexp_q6k_qh: *const u8, up_shexp_q6k_scales: *const u8, up_shexp_q6k_d: *const u8, down_shexp_q6k_ql: *const u8, down_shexp_q6k_qh: *const u8, down_shexp_q6k_scales: *const u8, down_shexp_q6k_d: *const u8, down_exps_q4k_d: *const u8, down_exps_q4k_dmin: *const u8, down_exps_q4k_scales: *const u8, down_exps_q4k_qs: *const u8, down_exps_q6k_ql: *const u8, down_exps_q6k_qh: *const u8, down_exps_q6k_scales: *const u8, down_exps_q6k_d: *const u8, down_exps_q8_0_scales: *const u8, down_exps_q8_0_values: *const u8, down_exps_q5k_d: *const u8, down_exps_q5k_dmin: *const u8, down_exps_q5k_scales: *const u8, down_exps_q5k_qh: *const u8, down_exps_q5k_qs: *const u8, skip_shexp: i32, gate_shexp_q4k_d: *const u8, gate_shexp_q4k_dmin: *const u8, gate_shexp_q4k_scales: *const u8, gate_shexp_q4k_qs: *const u8, up_shexp_q4k_d: *const u8, up_shexp_q4k_dmin: *const u8, up_shexp_q4k_scales: *const u8, up_shexp_q4k_qs: *const u8, down_shexp_q4k_d: *const u8, down_shexp_q4k_dmin: *const u8, down_shexp_q4k_scales: *const u8, down_shexp_q4k_qs: *const u8) -> i32;
        pub fn laiath_moe_fused_m(gate_exps_sc: *const u8, gate_exps_qs: *const u8, up_exps_sc: *const u8, up_exps_qs: *const u8, down_exps_sc: *const u8, down_exps_qs: *const u8, gate_shexp: *const u8, up_shexp: *const u8, down_shexp: *const u8, gate_inp_shexp: *const f32, gate_shexp_sc: *const u8, gate_shexp_qs: *const u8, up_shexp_sc: *const u8, up_shexp_qs: *const u8, down_shexp_sc: *const u8, down_shexp_qs: *const u8, input_bf16: *const u16, accum_bf16: *mut u16, expert_indices: *const i32, expert_weights: *const f32, n_used: i32, intermediate: i32, hidden_size: i32, shared_intermediate: i32, shexp_dtype: i32, s_sg: *mut f32, s_su: *mut f32, s_sa: *mut f32, s_sd: *mut f32, s_scalar: *mut f32, m: i32) -> i32;
        /// Multi-M fused MoE for Q4_K_M models (Q4_K SOA routed experts).
        /// Loops over M tokens internally, calling Q4_K SOA gate+up+SwiGLU and
        /// Q4_K/Q6_K SOA/AOS down per token, then batches the f32->bf16 conversion
        /// and weighted accumulate across all M tokens. Shared expert handled externally.
        pub fn laiath_moe_fused_q4km_m(
            gate_exps_q4k_d: *const u8, gate_exps_q4k_dmin: *const u8,
            gate_exps_q4k_scales: *const u8, gate_exps_q4k_qs: *const u8,
            up_exps_q4k_d: *const u8, up_exps_q4k_dmin: *const u8,
            up_exps_q4k_scales: *const u8, up_exps_q4k_qs: *const u8,
            gate_exps_q5k_d: *const u8, gate_exps_q5k_dmin: *const u8,
            gate_exps_q5k_scales: *const u8, gate_exps_q5k_qh: *const u8,
            gate_exps_q5k_qs: *const u8,
            up_exps_q5k_d: *const u8, up_exps_q5k_dmin: *const u8,
            up_exps_q5k_scales: *const u8, up_exps_q5k_qh: *const u8,
            up_exps_q5k_qs: *const u8,
            down_exps: *const u8, down_exp_bytes: i64,
            down_exps_q4k_d: *const u8, down_exps_q4k_dmin: *const u8,
            down_exps_q4k_scales: *const u8, down_exps_q4k_qs: *const u8,
            down_exps_q6k_ql: *const u8, down_exps_q6k_qh: *const u8,
            down_exps_q6k_scales: *const u8, down_exps_q6k_d: *const u8,
            down_exps_q8_0_scales: *const u8, down_exps_q8_0_values: *const u8,
            down_exps_q5k_d: *const u8, down_exps_q5k_dmin: *const u8,
            down_exps_q5k_scales: *const u8, down_exps_q5k_qh: *const u8,
            down_exps_q5k_qs: *const u8,
            input_bf16: *const u16, accum_bf16: *mut u16,
            expert_indices: *const i32, expert_weights: *const f32,
            n_used: i32,
            intermediate: i32, hidden_size: i32,
            gate_up_dtype: i32,
            down_dtype: i32,
            m: i32,
        ) -> i32;
        /// R2R decode-order m-row top-8 + softmax (n=256): row r bit-equal to
        /// `laiath_top_k_softmax` on row r (same heap slot order and softmax).
        pub fn laiath_top_k_softmax_decode_order_m(logits: *const f32, indices: *mut i32, weights: *mut f32, n: i32, k: i32, m: i32) -> i32;
        /// R2R decode-order m-row MoE (Q4_K gate/up, Q5_K|Q6_K down, Q8_0
        /// shexp): token t's accum_bf16 row bit-equal to `laiath_moe_fused`
        /// (bf16 I/O) on token t. Returns <0 for an unsupported dtype set.
        pub fn laiath_moe_fused_decode_order_m(
            gate_exps_q4k_d: *const u8, gate_exps_q4k_dmin: *const u8,
            gate_exps_q4k_scales: *const u8, gate_exps_q4k_qs: *const u8,
            up_exps_q4k_d: *const u8, up_exps_q4k_dmin: *const u8,
            up_exps_q4k_scales: *const u8, up_exps_q4k_qs: *const u8,
            down_exps_q5k_d: *const u8, down_exps_q5k_dmin: *const u8,
            down_exps_q5k_scales: *const u8, down_exps_q5k_qh: *const u8,
            down_exps_q5k_qs: *const u8,
            down_exps_q6k_ql: *const u8, down_exps_q6k_qh: *const u8,
            down_exps_q6k_scales: *const u8, down_exps_q6k_d: *const u8,
            gate_shexp_q8_scales: *const u8, gate_shexp_q8_values: *const u8,
            up_shexp_q8_scales: *const u8, up_shexp_q8_values: *const u8,
            down_shexp_q8_scales: *const u8, down_shexp_q8_values: *const u8,
            gate_inp_shexp: *const f32,
            input_bf16: *const u16, accum_bf16: *mut u16,
            expert_indices: *const i32, expert_weights: *const f32,
            n_used: i32, intermediate: i32, hidden_size: i32, shared_intermediate: i32,
            gate_up_dtype: i32, down_dtype: i32, shexp_dtype: i32,
            m: i32,
        ) -> i32;
    }
}

/// R2R decode-order m-row top-8 + softmax. See the raw declaration.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_top_k_softmax_decode_order_m(logits: *const f32, indices: *mut i32, weights: *mut f32, n: i32, k: i32, m: i32) -> i32 {
    unsafe { raw::laiath_top_k_softmax_decode_order_m(logits, indices, weights, n, k, m) }
}

/// R2R decode-order m-row MoE. See the raw declaration.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_fused_decode_order_m(
    gate_exps_q4k_d: *const u8, gate_exps_q4k_dmin: *const u8,
    gate_exps_q4k_scales: *const u8, gate_exps_q4k_qs: *const u8,
    up_exps_q4k_d: *const u8, up_exps_q4k_dmin: *const u8,
    up_exps_q4k_scales: *const u8, up_exps_q4k_qs: *const u8,
    down_exps_q5k_d: *const u8, down_exps_q5k_dmin: *const u8,
    down_exps_q5k_scales: *const u8, down_exps_q5k_qh: *const u8,
    down_exps_q5k_qs: *const u8,
    down_exps_q6k_ql: *const u8, down_exps_q6k_qh: *const u8,
    down_exps_q6k_scales: *const u8, down_exps_q6k_d: *const u8,
    gate_shexp_q8_scales: *const u8, gate_shexp_q8_values: *const u8,
    up_shexp_q8_scales: *const u8, up_shexp_q8_values: *const u8,
    down_shexp_q8_scales: *const u8, down_shexp_q8_values: *const u8,
    gate_inp_shexp: *const f32,
    input_bf16: *const u16, accum_bf16: *mut u16,
    expert_indices: *const i32, expert_weights: *const f32,
    n_used: i32, intermediate: i32, hidden_size: i32, shared_intermediate: i32,
    gate_up_dtype: i32, down_dtype: i32, shexp_dtype: i32,
    m: i32,
) -> i32 {
    unsafe { raw::laiath_moe_fused_decode_order_m(
        gate_exps_q4k_d, gate_exps_q4k_dmin, gate_exps_q4k_scales, gate_exps_q4k_qs,
        up_exps_q4k_d, up_exps_q4k_dmin, up_exps_q4k_scales, up_exps_q4k_qs,
        down_exps_q5k_d, down_exps_q5k_dmin, down_exps_q5k_scales, down_exps_q5k_qh, down_exps_q5k_qs,
        down_exps_q6k_ql, down_exps_q6k_qh, down_exps_q6k_scales, down_exps_q6k_d,
        gate_shexp_q8_scales, gate_shexp_q8_values, up_shexp_q8_scales, up_shexp_q8_values,
        down_shexp_q8_scales, down_shexp_q8_values, gate_inp_shexp,
        input_bf16, accum_bf16, expert_indices, expert_weights,
        n_used, intermediate, hidden_size, shared_intermediate,
        gate_up_dtype, down_dtype, shexp_dtype, m) }
}

#[cfg(not(feature = "sycl"))]
#[allow(dead_code)]
mod raw {}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rms_norm(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rms_norm(x, weight, dst, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rms_norm(x, weight, dst, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_rms_norm", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_silu(x: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_silu(x, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_silu(x, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_silu", "f32", "f32", &shape, t0, dur);
    rc
}

    /// In-place BF16 round-trip for Step-1 bf16-activation simulation.
    /// Gated at call sites by LAIATH_BF16_ACT (see crate::model::bf16_act).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_bf16_roundtrip(buf: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_bf16_roundtrip(buf, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_bf16_roundtrip(buf, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_bf16_roundtrip", "", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_add(a: *const f32, b: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_add(a, b, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_add(a, b, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_add", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_mul(a: *const f32, b: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_mul(a, b, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_mul(a, b, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_mul", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_swiglu(gate: *const f32, up: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_swiglu(gate, up, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_swiglu(gate, up, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_swiglu", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_softmax(x: *const f32, dst: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_softmax(x, dst, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_softmax(x, dst, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_softmax", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rope_neox(x: *const f32, dst: *mut f32, positions: *const i32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rope_neox(x, dst, positions, n_tokens, n_heads, head_dim, n_rot, theta_base) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rope_neox(x, dst, positions, n_tokens, n_heads, head_dim, n_rot, theta_base) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_heads={n_heads} head_dim={head_dim} n_rot={n_rot} theta_base={theta_base}");
    crate::trace::record("laiath_rope_neox", "f32,i32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rope_neox_proportional(x: *const f32, dst: *mut f32, positions: *const i32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rope_neox_proportional(x, dst, positions, n_tokens, n_heads, head_dim, n_rot, theta_base) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rope_neox_proportional(x, dst, positions, n_tokens, n_heads, head_dim, n_rot, theta_base) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_heads={n_heads} head_dim={head_dim} n_rot={n_rot} theta_base={theta_base}");
    crate::trace::record("laiath_rope_neox_proportional", "f32,i32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rope_neox_mrope(x: *const f32, dst: *mut f32, positions: *const i32, mrope_section: *const i32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rope_neox_mrope(x, dst, positions, mrope_section, n_tokens, n_heads, head_dim, n_rot, theta_base) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rope_neox_mrope(x, dst, positions, mrope_section, n_tokens, n_heads, head_dim, n_rot, theta_base) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_heads={n_heads} head_dim={head_dim} n_rot={n_rot} theta_base={theta_base}");
    crate::trace::record("laiath_rope_neox_mrope", "f32,i32,i32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rms_norm_rope_neox_per_head_mrope(
    x: *const f32, weight: *const f32, positions: *const i32, mrope_section: *const i32,
    dst: *mut f32,
    n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32,
    eps: f32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rms_norm_rope_neox_per_head_mrope(x, weight, positions, mrope_section, dst, n_tokens, n_heads, head_dim, n_rot, theta_base, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rms_norm_rope_neox_per_head_mrope(x, weight, positions, mrope_section, dst, n_tokens, n_heads, head_dim, n_rot, theta_base, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_heads={n_heads} head_dim={head_dim} n_rot={n_rot} theta_base={theta_base} eps={eps}");
    crate::trace::record("laiath_rms_norm_rope_neox_per_head_mrope", "f32,i32,i32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rms_norm_rope_neox_per_head_mrope_bf16(
    x: *const u16, weight: *const f32, positions: *const i32, mrope_section: *const i32,
    dst: *mut u16,
    n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32,
    eps: f32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rms_norm_rope_neox_per_head_mrope_bf16(x, weight, positions, mrope_section, dst, n_tokens, n_heads, head_dim, n_rot, theta_base, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rms_norm_rope_neox_per_head_mrope_bf16(x, weight, positions, mrope_section, dst, n_tokens, n_heads, head_dim, n_rot, theta_base, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_heads={n_heads} head_dim={head_dim} n_rot={n_rot} theta_base={theta_base} eps={eps}");
    crate::trace::record("laiath_rms_norm_rope_neox_per_head_mrope_bf16", "bf16,f32,i32,i32", "bf16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_fa_gate_apply_bf16(gate: *const u16, attn_out: *const u16, dst: *mut u16, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_fa_gate_apply_bf16(gate, attn_out, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_fa_gate_apply_bf16(gate, attn_out, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_fa_gate_apply_bf16", "bf16", "bf16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_sigmoid(x: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_sigmoid(x, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_sigmoid(x, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_sigmoid", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_add(a: *const f32, b: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_add(a, b, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_add(a, b, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_add", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_mul(a: *const f32, b: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_mul(a, b, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_mul(a, b, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_mul", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_silu(x: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_silu(x, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_silu(x, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_silu", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_sigmoid(x: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_sigmoid(x, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_sigmoid(x, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_sigmoid", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_swiglu(gate: *const f32, up: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_swiglu(gate, up, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_swiglu(gate, up, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_swiglu", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_rms_norm(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_rms_norm(x, weight, dst, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_rms_norm(x, weight, dst, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_esimd_rms_norm", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_rms_norm_mt(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_rms_norm_mt(x, weight, dst, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_rms_norm_mt(x, weight, dst, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_esimd_rms_norm_mt", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_rms_norm_f32_6656(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_rms_norm_f32_6656(x, weight, dst, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_rms_norm_f32_6656(x, weight, dst, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_muse_glimmer_rms_norm_f32_6656", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_rms_norm_f32_6656(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_rms_norm_f32_6656(x, weight, dst, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_rms_norm_f32_6656(x, weight, dst, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_muse_glimmer_verify_rms_norm_f32_6656", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_fused_add_rms_norm_f32(hidden: *mut f32, addend: *const f32, weight: *const f32, normed: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_fused_add_rms_norm_f32(hidden, addend, weight, normed, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_fused_add_rms_norm_f32(hidden, addend, weight, normed, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_esimd_fused_add_rms_norm_f32", "f32", "f32", &shape, t0, dur);
    rc
}


#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_conv1d_depthwise(input: *const f32, weight: *const f32, output: *mut f32, channels: i32, seq_len: i32, kernel_size: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_depthwise(input, weight, output, channels, seq_len, kernel_size) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_depthwise(input, weight, output, channels, seq_len, kernel_size) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("channels={channels} seq_len={seq_len} kernel_size={kernel_size}");
    crate::trace::record("laiath_conv1d_depthwise", "f32", "f32", &shape, t0, dur);
    rc
}


#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32(weight: *const f32, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_matvec_f32", "f32", "f32", &shape, t0, dur);
    rc
}

/// KB5 (task 12-12-bonsai27b-batch-decode): `output[t, :] = weight @ input[t, :]` for
/// t in [0, m) in ONE launch. Row-invariant: token t is bit-identical to
/// `laiath_matvec_f32(weight, input + t*ncols, output + t*nrows, nrows, ncols)` (same
/// per-row body; unlike `laiath_matvec_f32_batched`). rc: 0 ok, -4 bad args, -1/-2/-3 launch error.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32_m(weight: *const f32, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32_m(weight, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32_m(weight, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_matvec_f32_m", "f32", "f32", &shape, t0, dur);
    rc
}

/// t265 (task 12-12-bonsai27b-batch-decode): two same-shape f32 matrices on one input in
/// ONE launch (GDN ssm_alpha + ssm_beta). Bit-identical to
/// `laiath_matvec_f32_m(weight_a, input, output_a, ..)` + `laiath_matvec_f32_m(weight_b, input, output_b, ..)`.
/// `output_a != output_b`. rc: 0 ok, -4 bad args, -1/-2/-3 launch error.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32_m2(weight_a: *const f32, weight_b: *const f32, input: *const f32, output_a: *mut f32, output_b: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32_m2(weight_a, weight_b, input, output_a, output_b, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32_m2(weight_a, weight_b, input, output_a, output_b, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_matvec_f32_m2", "f32", "f32", &shape, t0, dur);
    rc
}

    /// Batched f32 matvec: one launch for M tokens × nrows outputs.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32_batched(weight: *const f32, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32_batched(weight, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32_batched(weight, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_matvec_f32_batched", "f32", "f32", &shape, t0, dur);
    rc
}

/// WP-PF5K: token x row tiled [`laiath_matvec_f32_batched`]; same signature, bit-identical output.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32_batched_tiled(weight: *const f32, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32_batched_tiled(weight, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32_batched_tiled(weight, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_matvec_f32_batched_tiled", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_top_k_softmax(logits: *const f32, indices: *mut i32, weights: *mut f32, n: i32, k: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_top_k_softmax(logits, indices, weights, n, k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_top_k_softmax(logits, indices, weights, n, k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n} k={k}");
    crate::trace::record("laiath_top_k_softmax", "f32", "i32,f32", &shape, t0, dur);
    rc
}

    /// Batched top-k+softmax: one launch for M tokens (n in {192,256}, k=8).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_top_k_softmax_batched(logits: *const f32, indices: *mut i32, weights: *mut f32, m: i32, n: i32, k: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_top_k_softmax_batched(logits, indices, weights, m, n, k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_top_k_softmax_batched(logits, indices, weights, m, n, k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} n={n} k={k}");
    crate::trace::record("laiath_top_k_softmax_batched", "f32", "i32,f32", &shape, t0, dur);
    rc
}

/// WP-F2 dual router (plan §17.11.4, DA-28): batched f32 matvec on (w0 -> out0) and (w1 -> out1),
/// same input `[m, ncols]`, ONE launch; bit-identical to two [`laiath_matvec_f32_batched`] calls.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32_batched_dual(
    w0: *const f32, w1: *const f32, input: *const f32,
    out0: *mut f32, out1: *mut f32,
    m: i32, nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32_batched_dual(w0, w1, input, out0, out1, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32_batched_dual(w0, w1, input, out0, out1, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_matvec_f32_batched_dual", "f32", "f32", &shape, t0, dur);
    rc
}

/// WP-F2 dual router: batched top-k+softmax on (l0 -> idx0, wgt0) and (l1 -> idx1, wgt1), ONE
/// launch; bit-identical to two [`laiath_top_k_softmax_batched`] calls (n in {144,192,256}, k=8).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_top_k_softmax_batched_dual(
    l0: *const f32, idx0: *mut i32, wgt0: *mut f32,
    l1: *const f32, idx1: *mut i32, wgt1: *mut f32,
    m: i32, n: i32, k: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_top_k_softmax_batched_dual(l0, idx0, wgt0, l1, idx1, wgt1, m, n, k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_top_k_softmax_batched_dual(l0, idx0, wgt0, l1, idx1, wgt1, m, n, k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} n={n} k={k}");
    crate::trace::record("laiath_top_k_softmax_batched_dual", "f32", "i32,f32", &shape, t0, dur);
    rc
}

/// SMOE top-16 ESIMD kernel: returns raw logits + softmax weights.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case)]
pub unsafe fn laiath_top_k_softmax_batched_smoe(
    logits: *const f32, indices: *mut i32, weights: *mut f32,
    raw_logits: *mut f32, m: i32, n: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_top_k_softmax_batched_smoe(logits, indices, weights, raw_logits, m, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_top_k_softmax_batched_smoe(logits, indices, weights, raw_logits, m, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_top_k_softmax_batched_smoe", "f32", "i32,f32,f32", &format!("m={m} n={n}"), t0, dur);
    rc
}

/// `laiath_top_k_gating` mode: top-K by logit, softmax over the K survivors (n=256, k=8 only;
/// `bias` and `scale` ignored, `bias` may be null). Bit-equal to `laiath_top_k_softmax_decode_order_m`.
pub const TOP_K_GATING_SOFTMAX: i32 = 0;
/// `laiath_top_k_gating` mode: `s = sigmoid(logit)`; top-K selected by `s + bias` (bias for
/// selection only); `weight = s / (sum of the K selected s + 1e-20) * scale` ((n=160, k=16) or
/// (n=128, k=8, Inkling-2 KD4) only; `bias` [n] f32 device pointer required).
pub const TOP_K_GATING_SIGMOID_BIAS: i32 = 1;

/// Top-K MoE router with a gating mode (K2, task 11-24-minicpm5-15b-a25b-enable-s1-quality).
///
/// `logits` [m, n] f32, `bias` [n] f32 (shared by every row), `indices` [m, k] i32,
/// `weights` [m, k] f32; all device USM. One ESIMD work-item per row: a row's output does not
/// depend on `m`, so decode (m=1) and prefill (m>1) rows are bit-equal for equal logits.
/// Output slots are in heap order, not sorted by value. Supported calls:
/// `(TOP_K_GATING_SOFTMAX, n=256, k=8)` and `(TOP_K_GATING_SIGMOID_BIAS, n=160, k=16 | n=128, k=8,
/// bias non-null)`; anything else (or `m <= 0`) returns -1 without launching.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_top_k_gating(
    logits: *const f32, bias: *const f32, indices: *mut i32, weights: *mut f32,
    m: i32, n: i32, k: i32, mode: i32, scale: f32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_top_k_gating(logits, bias, indices, weights, m, n, k, mode, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_top_k_gating(logits, bias, indices, weights, m, n, k, mode, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_top_k_gating", "f32", "i32,f32", &format!("m={m} n={n} k={k} mode={mode}"), t0, dur);
    rc
}

/// `laiath_esimd_gated_act` mode: `silu(g) * u` (`gate_cap` / `up_cap` ignored).
pub const GATED_ACT_SWIGLU: i32 = 0;
/// `laiath_esimd_gated_act` mode (SITU, Inkling-2 KD4):
/// `gate_cap*tanh(g/gate_cap) * sigmoid(g) * (up_cap > 0 ? up_cap*tanh(u/up_cap) : u)`;
/// `gate_cap > 0` required (Inkling-2: situ_beta = 4, situ_linear_beta = 25).
pub const GATED_ACT_SITU: i32 = 1;

/// Row-strided gated activation (KD4, task 12-08-inkling-2-mini-enable-s1-quality).
///
/// `dst[r*inter + i] = act(gate[r*in_stride + i], up[r*in_stride + i])`, all f32 device USM.
/// Fused gate_up `[rows, 2*inter]` (gate first): `gate = gu`, `up = gu + inter`,
/// `in_stride = 2*inter`. A row's output does not depend on `rows`. Returns -4 without launching
/// when a pointer is null or not 16-byte aligned, `rows`/`inter` <= 0, `in_stride < inter`,
/// `inter` or `in_stride` not a multiple of 4, the mode is unknown, SITU has `gate_cap <= 0`,
/// or `dst` overlaps an input span (exact in-place `dst == gate` with `in_stride == inter` allowed).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_act(
    gate: *const f32, up: *const f32, dst: *mut f32,
    rows: i32, inter: i32, in_stride: i32, mode: i32, gate_cap: f32, up_cap: f32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_act(gate, up, dst, rows, inter, in_stride, mode, gate_cap, up_cap) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_act(gate, up, dst, rows, inter, in_stride, mode, gate_cap, up_cap) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_esimd_gated_act", "f32", "f32", &format!("rows={rows} inter={inter} mode={mode}"), t0, dur);
    rc
}

/// bf16-io row-strided gated activation (WP-PERF-R10K, plan §29.2 C-ACTBF).
///
/// Same operation as [`laiath_esimd_gated_act`] on bf16 (u16) gate / up / dst device USM:
/// bit-identical to `laiath_esimd_bf16_to_f32_copy` of gate / up + `laiath_esimd_gated_act` +
/// `laiath_esimd_f32_to_bf16_copy` of the result (exact `<< 16` widening, same f32 body, integer
/// RNE narrowing). Returns -4 without launching on the checks of [`laiath_esimd_gated_act`],
/// with `inter` and `in_stride` multiples of 8 and the overlap spans counted in u16 elements.
///
/// Existing entry considered (C-NEWFFI): [`laiath_esimd_gated_act`] is f32-only; a dtype
/// argument would change its signature for its decode caller and tests, and the f32 entry in the
/// bf16 MoE prefill chain needs two widening copies and one narrowing copy around it.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_act_bf16io(
    gate: *const u16, up: *const u16, dst: *mut u16,
    rows: i32, inter: i32, in_stride: i32, mode: i32, gate_cap: f32, up_cap: f32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_act_bf16io(gate, up, dst, rows, inter, in_stride, mode, gate_cap, up_cap) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_act_bf16io(gate, up, dst, rows, inter, in_stride, mode, gate_cap, up_cap) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_esimd_gated_act_bf16io", "u16", "u16", &format!("rows={rows} inter={inter} mode={mode}"), t0, dur);
    rc
}

/// S4 perf r8 R1: [`laiath_esimd_gated_act_bf16io`] with the packed-word geometry (bf16 pairs moved as
/// u32 words, 128 elements per work-item). Same arguments and `-4` contract; output bit-identical.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gated_act_bf16io_pk(
    gate: *const u16, up: *const u16, dst: *mut u16,
    rows: i32, inter: i32, in_stride: i32, mode: i32, gate_cap: f32, up_cap: f32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gated_act_bf16io_pk(gate, up, dst, rows, inter, in_stride, mode, gate_cap, up_cap) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gated_act_bf16io_pk(gate, up, dst, rows, inter, in_stride, mode, gate_cap, up_cap) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_esimd_gated_act_bf16io_pk", "u16", "u16", &format!("rows={rows} inter={inter} mode={mode}"), t0, dur);
    rc
}

/// R97h: GPU-side MoE bucket pass.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_bucket_topk(
    topk_idx: *const i32, topk_wgt: *const f32,
    flat_tokidx: *mut i32, flat_wgt: *mut f32,
    inv_perm: *mut i32, inv_wgt: *mut f32,
    expert_offset: *mut i32, expert_counts: *mut i32,
    expert_indices_per_row: *mut i32,
    m: i32, k: i32, n_experts: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_moe_bucket_topk(
            topk_idx, topk_wgt, flat_tokidx, flat_wgt,
            inv_perm, inv_wgt, expert_offset, expert_counts,
            expert_indices_per_row,
            m, k, n_experts,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let gi = unsafe { raw::laiath_moe_bucket_topk_active_items(m, k, n_experts) };
    crate::trace::record("laiath_moe_bucket_topk", "i32,f32", "i32,f32", &format!("n=1 m={m} gi={gi}"), t0, dur);
    rc
}

/// `laiath_moe_bucket_topk` plus the device list of hit experts for the
/// Gemma 4 grouped MoE: `active_experts[0..active_count[0])` holds the experts
/// with at least one routed pair in ascending expert id; both outputs are
/// nullable (null = not written). Same five launches as the old entry, no host
/// read. Records one trace event per call (`n=1 m=<M> gi=<items>`).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_bucket_topk_active(
    topk_idx: *const i32, topk_wgt: *const f32,
    flat_tokidx: *mut i32, flat_wgt: *mut f32,
    inv_perm: *mut i32, inv_wgt: *mut f32,
    expert_offset: *mut i32, expert_counts: *mut i32,
    expert_indices_per_row: *mut i32,
    active_experts: *mut i32, active_count: *mut i32,
    m: i32, k: i32, n_experts: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_moe_bucket_topk_active(
            topk_idx, topk_wgt, flat_tokidx, flat_wgt,
            inv_perm, inv_wgt, expert_offset, expert_counts,
            expert_indices_per_row, active_experts, active_count,
            m, k, n_experts,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let gi = unsafe { raw::laiath_moe_bucket_topk_active_items(m, k, n_experts) };
    crate::trace::record("laiath_moe_bucket_topk_active", "i32,f32", "i32,f32", &format!("n=1 m={m} gi={gi}"), t0, dur);
    rc
}

/// Total global work-items of the bucket launches:
/// `2*round256(n_experts) + 2*round256(m*k) + 256` (-1 on refused arguments).
#[cfg(feature = "sycl")]
#[inline]
pub fn laiath_moe_bucket_topk_active_items(m: i32, k: i32, n_experts: i32) -> i64 {
    unsafe { raw::laiath_moe_bucket_topk_active_items(m, k, n_experts) }
}

/// Gemma 4 routing kernel — see raw decl above.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_softmax_then_topk_renorm_batched(
    logits: *const f32,
    per_expert_scale: *const f32,
    indices: *mut i32,
    weights: *mut f32,
    m: i32, n: i32, k: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_softmax_then_topk_renorm_batched(logits, per_expert_scale, indices, weights, m, n, k)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_softmax_then_topk_renorm_batched(logits, per_expert_scale, indices, weights, m, n, k)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let scale_arg = if per_expert_scale.is_null() { "no_scale" } else { "with_scale" };
    let shape = format!("m={m} n={n} k={k} {scale_arg}");
    crate::trace::record("laiath_softmax_then_topk_renorm_batched", "f32", "i32,f32", &shape, t0, dur);
    rc
}

    /// GPU argmax over `logits[0..n]`. Writes the winning index to `out_token[0]`.
    /// When `mask_eos != 0`, treats `logits[eos_id]` as -inf. Tie-break: lower
    /// index wins on equal values (matches CPU `argmax` in generate.rs).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_argmax_f32(logits: *const f32, n: i32, eos_id: i32, mask_eos: i32, out_token: *mut i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_argmax_f32(logits, n, eos_id, mask_eos, out_token) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_argmax_f32(logits, n, eos_id, mask_eos, out_token) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n} eos_id={eos_id} mask_eos={mask_eos}");
    crate::trace::record("laiath_argmax_f32", "f32", "i32", &shape, t0, dur);
    rc
}

    /// Multi-row argmax. `logits` is `[m, n]` row-major; writes
    /// `out_tokens[row]` for each of the `m` rows. Same tie-break (lower index
    /// wins) and same EOS masking as `laiath_argmax_f32`. Single SYCL launch,
    /// one workgroup per row.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_argmax_f32_m(logits: *const f32, n: i32, eos_id: i32, mask_eos: i32, out_tokens: *mut i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_argmax_f32_m(logits, n, eos_id, mask_eos, out_tokens, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_argmax_f32_m(logits, n, eos_id, mask_eos, out_tokens, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n} eos_id={eos_id} mask_eos={mask_eos} m={m}");
    crate::trace::record("laiath_argmax_f32_m", "f32", "i32", &shape, t0, dur);
    rc
}

/// Multi-row argmax with a per-session EOS mask bitset (S3 KD). Trace-instrumented
/// (the event closes a round, like `laiath_argmax_f32_m`).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_argmax_f32_m_sessmask(logits: *const f32, n: i32, eos_id: i32, mask_bits: u64, rows_per_sess: i32, out_tokens: *mut i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_argmax_f32_m_sessmask(logits, n, eos_id, mask_bits, rows_per_sess, out_tokens, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_argmax_f32_m_sessmask(logits, n, eos_id, mask_bits, rows_per_sess, out_tokens, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n} eos_id={eos_id} mask_bits={mask_bits:#x} rows_per_sess={rows_per_sess} m={m}");
    crate::trace::record("laiath_argmax_f32_m_sessmask", "f32", "i32", &shape, t0, dur);
    rc
}

    /// Streaming logprobs (issue #512). For each of `m` rows of `logits[m, n]`
    /// (row-major) writes `out_logsumexp[row]` and the descending top-`k`
    /// `(out_topk_ids, out_topk_logits)` per row. Same EOS masking + tie-break
    /// as `laiath_argmax_f32_m`. `k` is capped at 20.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_logprobs_topk_rows(logits: *const f32, n: i32, eos_id: i32, mask_eos: i32, k: i32, out_logsumexp: *mut f32, out_topk_ids: *mut i32, out_topk_logits: *mut f32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_logprobs_topk_rows(logits, n, eos_id, mask_eos, k, out_logsumexp, out_topk_ids, out_topk_logits, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_logprobs_topk_rows(logits, n, eos_id, mask_eos, k, out_logsumexp, out_topk_ids, out_topk_logits, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n} eos_id={eos_id} mask_eos={mask_eos} k={k} m={m}");
    crate::trace::record("laiath_logprobs_topk_rows", "f32", "i32", &shape, t0, dur);
    rc
}

/// Top-16 ids + logits per row of `logits[m, n]`, no log-sum-exp (S1/perf
/// t267, DFlash2 draft selector). Ids/logits are bit-identical to
/// [`laiath_logprobs_topk_rows`] with `mask_eos = 0`, `k = 16`; multi-WG per
/// row (two launches). Returns 1 (nothing submitted) when `k != 16`.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_topk_rows_k16(logits: *const f32, n: i32, k: i32, out_topk_ids: *mut i32, out_topk_logits: *mut f32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_topk_rows_k16(logits, n, k, out_topk_ids, out_topk_logits, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_topk_rows_k16(logits, n, k, out_topk_ids, out_topk_logits, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n} k={k} m={m}");
    crate::trace::record("laiath_topk_rows_k16", "f32", "i32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_scaled_add(dst: *mut f32, src: *const f32, scale: f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_scaled_add(dst, src, scale, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_scaled_add(dst, src, scale, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("scale={scale} n={n}");
    crate::trace::record("laiath_scaled_add", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_zero(dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_zero(dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_zero(dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_zero", "", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dot_sigmoid(weight: *const f32, input: *const f32, output: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dot_sigmoid(weight, input, output, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dot_sigmoid(weight, input, output, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_dot_sigmoid", "f32", "f32", &shape, t0, dur);
    rc
}

    /// Task 3: ESIMD-vectorized dot-sigmoid for bf16 input. block_load<float,64>
    /// + block_load<uint16_t,64> + bit-shift. Single thread per workgroup,
    /// 8 rotating accumulators. ~5× faster than the former scalar bf16 kernel
    /// for n=2048.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dot_sigmoid_bf16(weight: *const f32, input_bf16: *const u16, output: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_dot_sigmoid_bf16(weight, input_bf16, output, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_dot_sigmoid_bf16(weight, input_bf16, output, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_dot_sigmoid_bf16", "f32,u16", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_scaled_add_ptr(dst: *mut f32, src: *const f32, scale_ptr: *const f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_scaled_add_ptr(dst, src, scale_ptr, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_scaled_add_ptr(dst, src, scale_ptr, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_scaled_add_ptr", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_scaled_add_ptr_m(dst: *mut f32, src: *const f32, scale_vec: *const f32, m: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_scaled_add_ptr_m(dst, src, scale_vec, m, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_scaled_add_ptr_m(dst, src, scale_vec, m, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} n={n}");
    crate::trace::record("laiath_scaled_add_ptr_m", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_weighted_sum_f32_m(src: *const f32, w: *const f32, add: *const f32, dst: *mut f32, dst_bf16: *mut u16, m: i32, k: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_weighted_sum_f32_m(src, w, add, dst, dst_bf16, m, k, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_weighted_sum_f32_m(src, w, add, dst, dst_bf16, m, k, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} k={k} n={n}");
    crate::trace::record("laiath_moe_weighted_sum_f32_m", "f32", "f32", &shape, t0, dur);
    rc
}

/// WP-PF5K: [`laiath_moe_weighted_sum_f32_m`] reading src row `row_idx[t*k+j]`; bit-identical to
/// the old entry applied to the gathered rows. `row_idx` must be non-null (-4).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_weighted_sum_f32_m_rows(src: *const f32, row_idx: *const i32, w: *const f32, add: *const f32, dst: *mut f32, dst_bf16: *mut u16, m: i32, k: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_weighted_sum_f32_m_rows(src, row_idx, w, add, dst, dst_bf16, m, k, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_weighted_sum_f32_m_rows(src, row_idx, w, add, dst, dst_bf16, m, k, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} k={k} n={n}");
    crate::trace::record("laiath_moe_weighted_sum_f32_m_rows", "f32", "f32", &shape, t0, dur);
    rc
}

/// WP-PERF-R10K (plan §29.2 C-WSBF): [`laiath_moe_weighted_sum_f32_m_rows`] reading bf16 (u16)
/// src rows; same arguments, `-4` checks and semantics otherwise. Bit-identical to
/// `laiath_esimd_bf16_to_f32_copy(src)` followed by [`laiath_moe_weighted_sum_f32_m_rows`].
///
/// Existing entry considered (C-NEWFFI): [`laiath_moe_weighted_sum_f32_m_rows`] is f32-src only;
/// a dtype argument would change its signature for the qwen, inkling2 decode and mix callers,
/// and keeping it costs the bf16 -> f32 widening copy of the whole down output per wave.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_weighted_sum_m_rows_bf16src(src: *const u16, row_idx: *const i32, w: *const f32, add: *const f32, dst: *mut f32, dst_bf16: *mut u16, m: i32, k: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_weighted_sum_m_rows_bf16src(src, row_idx, w, add, dst, dst_bf16, m, k, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_weighted_sum_m_rows_bf16src(src, row_idx, w, add, dst, dst_bf16, m, k, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} k={k} n={n}");
    crate::trace::record("laiath_moe_weighted_sum_m_rows_bf16src", "u16", "f32", &shape, t0, dur);
    rc
}

/// S4 perf r8 M1: multi-query form of [`laiath_moe_weighted_sum_f32_m_rows`] for the inkling2 prefill
/// mix; `dst_q` is bit-identical to `_m_rows(src, row_idx, w + q*w_qstride, null, dst_q, null, m, k, n)`.
/// `dst_q` must not overlap `src`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_mix_wsum_f32_mq_rows(src: *const f32, row_idx: *const i32, w: *const f32, w_qstride: i32, d0: *mut f32, d1: *mut f32, d2: *mut f32, d3: *mut f32, nq: i32, m: i32, k: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_mix_wsum_f32_mq_rows(src, row_idx, w, w_qstride, d0, d1, d2, d3, nq, m, k, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_mix_wsum_f32_mq_rows(src, row_idx, w, w_qstride, d0, d1, d2, d3, nq, m, k, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("q={nq} m={m} k={k} n={n}");
    crate::trace::record("laiath_mix_wsum_f32_mq_rows", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rope_neox_mrope_qk(q: *mut f32, k: *mut f32, positions: *const i32, mrope_section: *const i32, n_tokens: i32, n_q_heads: i32, n_k_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rope_neox_mrope_qk(q, k, positions, mrope_section, n_tokens, n_q_heads, n_k_heads, head_dim, n_rot, theta_base) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rope_neox_mrope_qk(q, k, positions, mrope_section, n_tokens, n_q_heads, n_k_heads, head_dim, n_rot, theta_base) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_q_heads={n_q_heads} n_k_heads={n_k_heads} head_dim={head_dim} n_rot={n_rot}");
    crate::trace::record("laiath_rope_neox_mrope_qk", "f32,i32,i32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rope_neox_mrope_qk_kvw(q: *mut f32, k: *mut f32, v: *const f32, positions: *const i32, mrope_section: *const i32, n_q_heads: i32, n_k_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32, k_pool_arr: *const u64, v_pool_arr: *const u64, bt_arr: *const u64, pos_arr: *const u64, nblk_arr: *const u64, page_size: i32, kv_stride: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rope_neox_mrope_qk_kvw(q, k, v, positions, mrope_section, n_q_heads, n_k_heads, head_dim, n_rot, theta_base, k_pool_arr, v_pool_arr, bt_arr, pos_arr, nblk_arr, page_size, kv_stride) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rope_neox_mrope_qk_kvw(q, k, v, positions, mrope_section, n_q_heads, n_k_heads, head_dim, n_rot, theta_base, k_pool_arr, v_pool_arr, bt_arr, pos_arr, nblk_arr, page_size, kv_stride) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_q_heads={n_q_heads} n_k_heads={n_k_heads} head_dim={head_dim} n_rot={n_rot} page_size={page_size} kv_stride={kv_stride}");
    crate::trace::record("laiath_rope_neox_mrope_qk_kvw", "f32,i32,u64", "f32,u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_sigmoid_mul(gate: *const f32, x: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_sigmoid_mul(gate, x, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_sigmoid_mul(gate, x, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_sigmoid_mul", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_sigmoid_mul_bf16out(gate: *const f32, x: *const f32, dst: *mut u16, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_sigmoid_mul_bf16out(gate, x, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_sigmoid_mul_bf16out(gate, x, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_sigmoid_mul_bf16out", "f32", "u16", &shape, t0, dur);
    rc
}

/// S4 perf r4 (F3): `dst = sigmoid_mul(gate, bf16_to_f32_copy(x))` bit for bit in one launch; `x` is
/// widened by the exact `<< 16`. `dst` must not overlap `x` (-4).
///
/// # Safety
/// Device pointers valid for `n` elements.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_sigmoid_mul_bf16in(gate: *const f32, x: *const u16, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_sigmoid_mul_bf16in(gate, x, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_sigmoid_mul_bf16in(gate, x, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_sigmoid_mul_bf16in", "u16", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q4_k_batched(weight_base: *const u8, expert_indices: *const i32, expert_stride: i64, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q4_k_batched(weight_base, expert_indices, expert_stride, input, output, rows_per_batch, ncols, n_batch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q4_k_batched(weight_base, expert_indices, expert_stride, input, output, rows_per_batch, ncols, n_batch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("expert_stride={expert_stride} rows_per_batch={rows_per_batch} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_dequant_matvec_q4_k_batched", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}


#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dequant_matvec_q5_k_batched(weight_base: *const u8, expert_indices: *const i32, expert_stride: i64, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dequant_matvec_q5_k_batched(weight_base, expert_indices, expert_stride, input, output, rows_per_batch, ncols, n_batch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dequant_matvec_q5_k_batched(weight_base, expert_indices, expert_stride, input, output, rows_per_batch, ncols, n_batch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("expert_stride={expert_stride} rows_per_batch={rows_per_batch} ncols={ncols} n_batch={n_batch}");
    crate::trace::record("laiath_dequant_matvec_q5_k_batched", "u8,i32,f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_conv1d_decode_silu(state: *const f32, input: *const f32, weight: *const f32, output: *mut f32, new_state: *mut f32, channels: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_decode_silu(state, input, weight, output, new_state, channels) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_decode_silu(state, input, weight, output, new_state, channels) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("channels={channels}");
    crate::trace::record("laiath_conv1d_decode_silu", "f32", "f32", &shape, t0, dur);
    rc
}

/// KB2 (task 12-12-bonsai27b-batch-decode): N-session x M-row f32 conv1d(k=4)
/// + SiLU decode, ONE launch. Work-item (session b, channel c) reads the
/// history `conv_state_ptrs[b]` (`[channels, 3]` f32) once, walks rows
/// `cumsum[b] .. cumsum[b] + seq_q[b]` of `input`/`output` (`[rows, channels]`),
/// writes the post-row window of row j to `conv_pertok_ptrs[b] + j*channels*3`
/// when `conv_pertok_ptrs` (and its entry b) is non-null (GdnPertokPool f32 conv
/// row layout), and finally writes the post-last-row window back into
/// `conv_state_ptrs[b]` (replaces the solo route's d2d copy of row m-1; at
/// seq_q[b] = 1 it is the in-place AR update). Pointer/seq arrays are DEVICE
/// arrays. Per row bit-identical to the solo per-token `laiath_conv1d_decode_silu`
/// loop. rc: 0 ok, -1 bad args, -1/-2/-3 launch error.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_conv1d_decode_silu_batch_n(conv_state_ptrs: *const *mut f32, conv_pertok_ptrs: *const *mut f32, input: *const f32, weight: *const f32, output: *mut f32, seq_q: *const i32, cumsum: *const i32, batch_n: i32, channels: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_decode_silu_batch_n(conv_state_ptrs, conv_pertok_ptrs, input, weight, output, seq_q, cumsum, batch_n, channels) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_decode_silu_batch_n(conv_state_ptrs, conv_pertok_ptrs, input, weight, output, seq_q, cumsum, batch_n, channels) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("batch_n={batch_n} channels={channels} pertok={}", !conv_pertok_ptrs.is_null());
    crate::trace::record("laiath_conv1d_decode_silu_batch_n", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_qkv_split_expand(qkv: *const f32, q_exp: *mut f32, k_exp: *mut f32, v: *mut f32, n_qk_heads: i32, n_v_heads: i32, s_k: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_qkv_split_expand(qkv, q_exp, k_exp, v, n_qk_heads, n_v_heads, s_k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_qkv_split_expand(qkv, q_exp, k_exp, v, n_qk_heads, n_v_heads, s_k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_qk_heads={n_qk_heads} n_v_heads={n_v_heads} s_k={s_k}");
    crate::trace::record("laiath_qkv_split_expand", "f32", "f32", &shape, t0, dur);
    rc
}

/// KB4 (task 12-12-bonsai27b-batch-decode): row-major `[m, qkv_dim]` f32 split + Q/K
/// expand in ONE launch; outputs `[m, n_v_heads, s_k]` each. Row t is bit-identical to
/// `laiath_qkv_split_expand` on row t. rc: 0 ok, -4 bad args, -1/-2/-3 launch error.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_qkv_split_expand_m(qkv: *const f32, q_exp: *mut f32, k_exp: *mut f32, v: *mut f32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_qkv_split_expand_m(qkv, q_exp, k_exp, v, n_qk_heads, n_v_heads, s_k, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_qkv_split_expand_m(qkv, q_exp, k_exp, v, n_qk_heads, n_v_heads, s_k, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_qk_heads={n_qk_heads} n_v_heads={n_v_heads} s_k={s_k} m={m}");
    crate::trace::record("laiath_qkv_split_expand_m", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gdn_gate(alpha: *const f32, ssm_a: *const f32, dt_bias: *const f32, gate: *mut f32, total: i32, n_heads: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gdn_gate(alpha, ssm_a, dt_bias, gate, total, n_heads) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gdn_gate(alpha, ssm_a, dt_bias, gate, total, n_heads) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("total={total} n_heads={n_heads}");
    crate::trace::record("laiath_gdn_gate", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_interleaved_split(qg: *const f32, q: *mut f32, gate: *mut f32, n_heads: i32, head_dim: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_interleaved_split(qg, q, gate, n_heads, head_dim) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_interleaved_split(qg, q, gate, n_heads, head_dim) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_heads={n_heads} head_dim={head_dim}");
    crate::trace::record("laiath_interleaved_split", "f32", "f32", &shape, t0, dur);
    rc
}

// Batched MTP-prefill helpers.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_interleaved_split_qg(src: *const f32, q_out: *mut f32, gate_out: *mut f32, seq: i32, n_heads: i32, head_dim: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_interleaved_split_qg(src, q_out, gate_out, seq, n_heads, head_dim) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_interleaved_split_qg(src, q_out, gate_out, seq, n_heads, head_dim) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq={seq} n_heads={n_heads} head_dim={head_dim}");
    crate::trace::record("laiath_interleaved_split_qg", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_concat_halves_2h(e_src: *const f32, h_src: *const f32, dst: *mut f32, seq: i32, h: i32, e_off: i32, h_off: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_concat_halves_2h(e_src, h_src, dst, seq, h, e_off, h_off) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_concat_halves_2h(e_src, h_src, dst, seq, h, e_off, h_off) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq={seq} h={h}");
    crate::trace::record("laiath_concat_halves_2h", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_kv_write_pos(dst: *mut f32, src: *const f32, pos: i32, stride: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_kv_write_pos(dst, src, pos, stride) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_kv_write_pos(dst, src, pos, stride) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos={pos} stride={stride}");
    crate::trace::record("laiath_kv_write_pos", "f32", "f32", &shape, t0, dur);
    rc
}

    /// Step-2.1 bf16 KV append: convert one token's f32 K/V to bf16 and
    /// write at slot `pos` of a `[max_ctx, stride]` u16 cache.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_kv_write_pos_bf16_out(dst: *mut u16, src: *const f32, pos: i32, stride: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_kv_write_pos_bf16_out(dst, src, pos, stride) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_kv_write_pos_bf16_out(dst, src, pos, stride) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos={pos} stride={stride}");
    crate::trace::record("laiath_kv_write_pos_bf16_out", "f32", "u16", &shape, t0, dur);
    rc
}

    /// Multi-M variant of `laiath_kv_write_pos_bf16_out`. Writes M consecutive
    /// positions in ONE launch. `src` is `[M, stride]` f32 (row t is the K or V
    /// for slot `pos_start + t`); `dst` is the persistent `[max_ctx, stride]` u16
    /// cache. Bit-identical to a seq loop of M `laiath_kv_write_pos_bf16_out`
    /// calls, but amortizes launch overhead for fast_batched_verify.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_kv_write_pos_bf16_out_m(dst: *mut u16, src: *const f32, pos_start: i32, stride: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_kv_write_pos_bf16_out_m(dst, src, pos_start, stride, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_kv_write_pos_bf16_out_m(dst, src, pos_start, stride, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("pos_start={pos_start} stride={stride} m={m}");
    crate::trace::record("laiath_kv_write_pos_bf16_out_m", "f32", "u16", &shape, t0, dur);
    rc
}

    /// P2.2-b paged KV write: write one token's f32 K or V into a multi-layer
    /// paged pool at logical position `pos`. Pool layout is
    /// `[n_fa_layers × n_blocks_per_session × page_size × kv_stride]` (u16 bf16).
    /// The kernel resolves `block_table[pos/page_size]` and applies the
    /// `fa_layer_rank` offset internally — caller passes the shared pool base.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_kv_write_pos_bf16_paged(kv_pool: *mut u16, block_table: *const i32, fa_layer_rank: i32, n_blocks_per_session: i32, page_size: i32, pos: i32, kv_stride: i32, src_f32: *const f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_kv_write_pos_bf16_paged(kv_pool, block_table, fa_layer_rank, n_blocks_per_session, page_size, pos, kv_stride, src_f32) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_kv_write_pos_bf16_paged(kv_pool, block_table, fa_layer_rank, n_blocks_per_session, page_size, pos, kv_stride, src_f32) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("fa_layer_rank={fa_layer_rank} n_blocks_per_session={n_blocks_per_session} page_size={page_size} pos={pos} kv_stride={kv_stride}");
    crate::trace::record("laiath_kv_write_pos_bf16_paged", "f32,i32", "u16", &shape, t0, dur);
    rc
}

    /// Multi-M variant of `laiath_kv_write_pos_bf16_paged`. Writes M consecutive
    /// positions starting at `pos_start` in ONE launch. Bit-identical to a seq
    /// loop of M paged writes; amortizes launch overhead for MTP verify batched
    /// and prefill-continuation writes.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_kv_write_pos_bf16_paged_m(kv_pool: *mut u16, block_table: *const i32, fa_layer_rank: i32, n_blocks_per_session: i32, page_size: i32, pos_start: i32, kv_stride: i32, m: i32, src_f32: *const f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_kv_write_pos_bf16_paged_m(kv_pool, block_table, fa_layer_rank, n_blocks_per_session, page_size, pos_start, kv_stride, m, src_f32) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_kv_write_pos_bf16_paged_m(kv_pool, block_table, fa_layer_rank, n_blocks_per_session, page_size, pos_start, kv_stride, m, src_f32) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("fa_layer_rank={fa_layer_rank} n_blocks_per_session={n_blocks_per_session} page_size={page_size} pos_start={pos_start} kv_stride={kv_stride} m={m}");
    crate::trace::record("laiath_kv_write_pos_bf16_paged_m", "f32,i32", "u16", &shape, t0, dur);
    rc
}

/// N-session paged K+V write (one launch, S3 KD). Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_kv_write_pos_bf16_paged_m_nsess(k_pool_arr: *const u64, v_pool_arr: *const u64, bt_arr: *const u64, pos_arr: *const u64, nblk_arr: *const u64, n_sessions: i32, page_size: i32, kv_stride: i32, m: i32, k_src: *const f32, v_src: *const f32) -> i32 {
    let call = || unsafe { raw::laiath_kv_write_pos_bf16_paged_m_nsess(k_pool_arr, v_pool_arr, bt_arr, pos_arr, nblk_arr, n_sessions, page_size, kv_stride, m, k_src, v_src) };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_sessions={n_sessions} page_size={page_size} kv_stride={kv_stride} m={m}");
    crate::trace::record("laiath_kv_write_pos_bf16_paged_m_nsess", "f32,u64", "u16", &shape, t0, dur);
    rc
}

/// Ragged N-session paged K+V write (one launch, Gemma 4 batched speculative path). Trace shape
/// `n=<sessions> m=<mx> gi=<items>`, `gi` from the C++ `_items` query of the same geometry.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_kv_write_pos_bf16_paged_m_nsess_ragged(k_pool_arr: *const u64, v_pool_arr: *const u64, bt_arr: *const u64, pos_arr: *const u64, nblk_arr: *const u64, m_valid_arr: *const u64, skip_row0_arr: *const u64, n_sessions: i32, page_size: i32, kv_stride: i32, mx: i32, k_src: *const f32, v_src: *const f32) -> i32 {
    let call = || unsafe { raw::laiath_kv_write_pos_bf16_paged_m_nsess_ragged(k_pool_arr, v_pool_arr, bt_arr, pos_arr, nblk_arr, m_valid_arr, skip_row0_arr, n_sessions, page_size, kv_stride, mx, k_src, v_src) };
    if !crate::trace::enabled() {
        return call();
    }
    let gi = unsafe { raw::laiath_kv_write_pos_bf16_paged_m_nsess_ragged_items(k_pool_arr, v_pool_arr, bt_arr, pos_arr, nblk_arr, m_valid_arr, skip_row0_arr, n_sessions, page_size, kv_stride, mx, k_src, v_src) };
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n_sessions} m={mx} gi={gi}");
    crate::trace::record("laiath_kv_write_pos_bf16_paged_m_nsess_ragged", "f32,u64", "u16", &shape, t0, dur);
    rc
}

/// Global work-item count `laiath_kv_write_pos_bf16_paged_m_nsess_ragged` submits for the same args
/// (0 = no launch, negative = the entry's bad-args rc). Host query, no device work.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_kv_write_pos_bf16_paged_m_nsess_ragged_items(k_pool_arr: *const u64, v_pool_arr: *const u64, bt_arr: *const u64, pos_arr: *const u64, nblk_arr: *const u64, m_valid_arr: *const u64, skip_row0_arr: *const u64, n_sessions: i32, page_size: i32, kv_stride: i32, mx: i32, k_src: *const f32, v_src: *const f32) -> i64 {
    unsafe { raw::laiath_kv_write_pos_bf16_paged_m_nsess_ragged_items(k_pool_arr, v_pool_arr, bt_arr, pos_arr, nblk_arr, m_valid_arr, skip_row0_arr, n_sessions, page_size, kv_stride, mx, k_src, v_src) }
}

    /// Paged-KV gather: read `kv_pool` for absolute positions `[0, seq_k)` and
    /// write contiguous bf16 head-major `dst_htd_bf16[n_kv, seq_k, head_dim]`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_kv_read_paged_to_htd_bf16(kv_pool: *const u16, block_table: *const i32, fa_layer_rank: i32, n_blocks_per_session: i32, page_size: i32, seq_k: i32, n_kv: i32, head_dim: i32, dst_htd_bf16: *mut u16) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_kv_read_paged_to_htd_bf16(kv_pool, block_table, fa_layer_rank, n_blocks_per_session, page_size, seq_k, n_kv, head_dim, dst_htd_bf16) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_kv_read_paged_to_htd_bf16(kv_pool, block_table, fa_layer_rank, n_blocks_per_session, page_size, seq_k, n_kv, head_dim, dst_htd_bf16) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("fa_layer_rank={fa_layer_rank} n_blocks_per_session={n_blocks_per_session} page_size={page_size} seq_k={seq_k} n_kv={n_kv} head_dim={head_dim}");
    crate::trace::record("laiath_kv_read_paged_to_htd_bf16", "u16,i32", "u16", &shape, t0, dur);
    rc
}

    /// Paged-KV gather: read `kv_pool` for absolute positions `[0, seq_k)` and
    /// write contiguous bf16 token-major `dst_thd_bf16[seq_k, n_kv, head_dim]`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_kv_read_paged_to_thd_bf16(kv_pool: *const u16, block_table: *const i32, fa_layer_rank: i32, n_blocks_per_session: i32, page_size: i32, seq_k: i32, n_kv: i32, head_dim: i32, dst_thd_bf16: *mut u16) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_kv_read_paged_to_thd_bf16(kv_pool, block_table, fa_layer_rank, n_blocks_per_session, page_size, seq_k, n_kv, head_dim, dst_thd_bf16) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_kv_read_paged_to_thd_bf16(kv_pool, block_table, fa_layer_rank, n_blocks_per_session, page_size, seq_k, n_kv, head_dim, dst_thd_bf16) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("fa_layer_rank={fa_layer_rank} n_blocks_per_session={n_blocks_per_session} page_size={page_size} seq_k={seq_k} n_kv={n_kv} head_dim={head_dim}");
    crate::trace::record("laiath_kv_read_paged_to_thd_bf16", "u16,i32", "u16", &shape, t0, dur);
    rc
}

/// DropKV KD1 (plan C-3 rev.): WRITES `scores[n_kv, kv_len]` for one FA layer,
/// `scores[g][j] = sum_{h in group g} sum_{t: j < kv_len-(w-1-t)} (p/max(1-p,1e-6))^2 * ||a(t,h) - v_j(g)||^2`.
/// `q_win`/`a_win` f32 `[w, n_heads, 256]`; `k_pool`/`v_pool` pre-offset to the
/// layer slice; `scratch` = `laiath_dropkv_score_scratch_bytes(kv_len, n_kv)`
/// device bytes. Limits: head_dim 256, `(n_heads/n_kv)*w <= 64`, `kv_len >= w`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dropkv_score_paged_bf16(q_win: *const f32, a_win: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32, page_size: i32, total_pool_blocks: i32, kv_len: i32, w: i32, n_heads: i32, n_kv: i32, head_dim: i32, scale: f32, scores: *mut f32, scratch: *mut f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_dropkv_score_paged_bf16(q_win, a_win, k_pool, v_pool, block_table, page_size, total_pool_blocks, kv_len, w, n_heads, n_kv, head_dim, scale, scores, scratch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_dropkv_score_paged_bf16(q_win, a_win, k_pool, v_pool, block_table, page_size, total_pool_blocks, kv_len, w, n_heads, n_kv, head_dim, scale, scores, scratch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("kv_len={kv_len} w={w} n_heads={n_heads} n_kv={n_kv} head_dim={head_dim} page_size={page_size}");
    crate::trace::record("laiath_dropkv_score_paged_bf16", "f32,u16,i32", "f32", &shape, t0, dur);
    rc
}

/// Scratch bytes for `laiath_dropkv_score_paged_bf16` (host-only, no GPU work).
#[cfg(feature = "sycl")]
#[inline]
pub fn laiath_dropkv_score_scratch_bytes(kv_len: i32, n_kv: i32) -> usize {
    unsafe { raw::laiath_dropkv_score_scratch_bytes(kv_len, n_kv) }
}

/// DropKV KD2 (plan C-4 rev.): `moves` device i32 `[n_moves, 3]` = `(kv_head, src, dst)`;
/// copies the head_dim K and V segments of slot src to slot dst in one FA layer's
/// pre-offset pool slice. Host guarantees per kv_head every src >= L' > every dst.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_kv_move_tokens_paged_bf16(k_pool: *mut u16, v_pool: *mut u16, block_table: *const i32, page_size: i32, total_pool_blocks: i32, moves: *const i32, n_moves: i32, n_kv: i32, head_dim: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_kv_move_tokens_paged_bf16(k_pool, v_pool, block_table, page_size, total_pool_blocks, moves, n_moves, n_kv, head_dim) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_kv_move_tokens_paged_bf16(k_pool, v_pool, block_table, page_size, total_pool_blocks, moves, n_moves, n_kv, head_dim) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_moves={n_moves} n_kv={n_kv} head_dim={head_dim} page_size={page_size}");
    crate::trace::record("laiath_kv_move_tokens_paged_bf16", "u16,i32", "u16", &shape, t0, dur);
    rc
}


    /// Step-2.2 inverse of laiath_esimd_f32_to_bf16_copy.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_bf16_to_f32_copy(src: *const u16, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_bf16_to_f32_copy(src, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_bf16_to_f32_copy(src, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_bf16_to_f32_copy", "u16", "f32", &shape, t0, dur);
    rc
}



#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_rms_norm_bf16(x: *const u16, weight: *const f32, dst: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_rms_norm_bf16(x, weight, dst, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_rms_norm_bf16(x, weight, dst, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_esimd_rms_norm_bf16", "u16,f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_add_bf16(a: *const u16, b: *const u16, dst: *mut u16, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_add_bf16(a, b, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_add_bf16(a, b, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_add_bf16", "u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_f32_to_bf16_copy(src: *const f32, dst: *mut u16, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_f32_to_bf16_copy(src, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_f32_to_bf16_copy(src, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_f32_to_bf16_copy", "f32", "u16", &shape, t0, dur);
    rc
}

/// N-array f32 -> bf16 copy (one launch, S3 KD). Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_f32_to_bf16_copy_nptr(src_ptrs: *const u64, dst_ptrs: *const u64, n_arrays: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_f32_to_bf16_copy_nptr(src_ptrs, dst_ptrs, n_arrays, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_f32_to_bf16_copy_nptr(src_ptrs, dst_ptrs, n_arrays, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_arrays={n_arrays} n={n}");
    crate::trace::record("laiath_esimd_f32_to_bf16_copy_nptr", "f32", "u16", &shape, t0, dur);
    rc
}

/// bf16 round trip of an f32 buffer, also writing the bf16 shadow (one launch). Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_f32_bf16_roundtrip_dual(x: *mut f32, dst16: *mut u16, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_f32_bf16_roundtrip_dual(x, dst16, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_f32_bf16_roundtrip_dual(x, dst16, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_f32_bf16_roundtrip_dual", "f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_bf16_to_f32_copy(src: *const u16, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_bf16_to_f32_copy(src, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_bf16_to_f32_copy(src, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_bf16_to_f32_copy", "u16", "f32", &shape, t0, dur);
    rc
}

/// K-M20: the bf16 rounding pair `laiath_esimd_f32_to_bf16_copy(x, dst, n)` +
/// `laiath_esimd_bf16_to_f32_copy(dst, x, n)` in one launch; `dst` and `x` end with the same bytes.
/// `x` and `dst` must not overlap.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_f32_bf16_round_dual(x: *mut f32, dst: *mut u16, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_f32_bf16_round_dual(x, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_f32_bf16_round_dual(x, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_f32_bf16_round_dual", "f32", "u16,f32", &shape, t0, dur);
    rc
}

    /// f32 weight × bf16 input → f32 output. For router matvec.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32w_bf16in(weight: *const f32, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32w_bf16in(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32w_bf16in(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_matvec_f32w_bf16in", "f32,u16", "f32", &shape, t0, dur);
    rc
}

/// WP-F2 dual router (plan §17.11.4, DA-28): f32 weight x bf16 input -> f32 on (w0 -> out0) and
/// (w1 -> out1), same input, ONE launch; bit-identical to two [`laiath_matvec_f32w_bf16in`] calls.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32w_bf16in_dual(
    w0: *const f32, w1: *const f32, input: *const u16,
    out0: *mut f32, out1: *mut f32,
    nrows: i32, ncols: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32w_bf16in_dual(w0, w1, input, out0, out1, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32w_bf16in_dual(w0, w1, input, out0, out1, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_matvec_f32w_bf16in_dual", "f32,u16", "f32", &shape, t0, dur);
    rc
}

    /// f32 weight × bf16 input → bf16 output. No conversion needed.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32w_bf16io(weight: *const f32, input: *const u16, output: *mut u16, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32w_bf16io(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32w_bf16io(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_matvec_f32w_bf16io", "f32,u16", "u16", &shape, t0, dur);
    rc
}

    /// Multi-M variant: one launch handles m tokens. weight [nrows, ncols]
    /// shared; input [m, ncols] bf16; output [m, nrows] bf16. Bit-identical
    /// to m sequential `laiath_matvec_f32w_bf16io` calls (same warp reduction).
    /// Used by fast_batched_verify GDN alpha/beta projections to eliminate
    /// the per-token submit launch overhead.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32w_bf16io_m(weight: *const f32, input: *const u16, output: *mut u16, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32w_bf16io_m(weight, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32w_bf16io_m(weight, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_matvec_f32w_bf16io_m", "f32,u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32w_bf16io_m_ab(
    alpha_weight: *const f32, beta_weight: *const f32,
    input: *const u16,
    alpha_out: *mut u16, beta_out: *mut u16,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    unsafe { raw::laiath_matvec_f32w_bf16io_m_ab(
        alpha_weight, beta_weight, input, alpha_out, beta_out, nrows, ncols, m) }
}

/// Bit-identical single-dispatch fuse of `laiath_matvec_f32w_bf16io_m_ab`'s
/// scalar fallback; delegates to `laiath_matvec_f32w_bf16io_m_ab` for
/// `ncols % 2048 == 0` shapes (which have a shipping ESIMD arm this variant
/// does not reproduce). See `sycl/gdn_matvec_f32w_ab_fused.cpp`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32w_bf16io_m_ab_fused1(
    alpha_weight: *const f32, beta_weight: *const f32,
    input: *const u16,
    alpha_out: *mut u16, beta_out: *mut u16,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    // Trace-instrumented (S3 KD, plan RT-21 / C-LAUNCH coverage): the fused N x M
    // verify calls this per GDN layer, and an uninstrumented FFI would hide a
    // launch from the per-layer count.
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32w_bf16io_m_ab_fused1(
            alpha_weight, beta_weight, input, alpha_out, beta_out, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32w_bf16io_m_ab_fused1(
        alpha_weight, beta_weight, input, alpha_out, beta_out, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_matvec_f32w_bf16io_m_ab_fused1", "f32", "u16", &shape, t0, dur);
    rc
}

/// Prefill-row form of `laiath_matvec_f32w_bf16io_m_ab_fused1`: bit-identical
/// to it for every (nrows, ncols, m) it accepts (same per-output summation
/// order, same `ncols % 2048 == 0` delegation; fused1 itself below its token
/// threshold). See `sycl/gdn_matvec_f32w_ab_fused.cpp`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_matvec_f32w_bf16io_m_ab_prefill(
    alpha_weight: *const f32, beta_weight: *const f32,
    input: *const u16,
    alpha_out: *mut u16, beta_out: *mut u16,
    nrows: i32, ncols: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32w_bf16io_m_ab_prefill(
            alpha_weight, beta_weight, input, alpha_out, beta_out, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32w_bf16io_m_ab_prefill(
        alpha_weight, beta_weight, input, alpha_out, beta_out, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_matvec_f32w_bf16io_m_ab_prefill", "f32", "u16", &shape, t0, dur);
    rc
}



    /// Task 2: ESIMD-vectorized bf16-weight × bf16-input router matvec,
    /// f32 output. block_load<uint16_t, 64> + VL=512/K_SPLIT=2 pattern.
    /// Tuned for the [256, 2048] router shapes.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_matvec_bf16(weight: *const u16, input: *const u16, output: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_matvec_bf16(weight, input, output, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_matvec_bf16(weight, input, output, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_esimd_matvec_bf16", "u16", "f32", &shape, t0, dur);
    rc
}

    /// Multi-M variant: ONE launch computes M router matvecs sharing the
    /// same weight `[nrows, ncols]` bf16. `input` is `[M, ncols]` bf16,
    /// `output` is `[M, nrows]` f32 row-major. Math-identical to looping
    /// the seq=1 kernel over t in 0..M with per-token offsets.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_matvec_bf16_m(weight: *const u16, input: *const u16, output: *mut f32, nrows: i32, ncols: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_matvec_bf16_m(weight, input, output, nrows, ncols, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_matvec_bf16_m(weight, input, output, nrows, ncols, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} m={m}");
    crate::trace::record("laiath_esimd_matvec_bf16_m", "u16", "f32", &shape, t0, dur);
    rc
}

/// WP-P16b: one exact DSpark markov step. Writes to `out_id` (device) the id
/// that `laiath_esimd_matvec_bf16(w2, h)` -> `laiath_scaled_add(base_row, bias,
/// 1.0)` -> `laiath_argmax_f32_m(base_row, vocab, 0, 0, out_id, 1)` writes,
/// WITHOUT modifying `base_row`. `w2_bound[v] = ||w2_v||_2` (`bound_kind` 0
/// only), `rank` 256. `cap <= 0` forces the dense path. `scratch` is
/// `laiath_markov_pruned_scratch_bytes(vocab, cap)` device bytes. Same
/// in-order queue, no host sync.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_markov_pruned_argmax(base_row: *const f32, w2_bf16: *const u16, w2_bound: *const f32, h_bf16: *const u16, vocab: i32, rank: i32, bound_kind: i32, cap: i32, out_id: *mut i32, scratch: *mut u8) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_markov_pruned_argmax(base_row, w2_bf16, w2_bound, h_bf16, vocab, rank, bound_kind, cap, out_id, scratch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_markov_pruned_argmax(base_row, w2_bf16, w2_bound, h_bf16, vocab, rank, bound_kind, cap, out_id, scratch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("vocab={vocab} rank={rank} bound_kind={bound_kind} cap={cap}");
    crate::trace::record("laiath_markov_pruned_argmax", "f32,u16", "i32", &shape, t0, dur);
    rc
}

/// Full-vocabulary sampled draw of `m` rows of `n` logits: per row the token the host sampler (temperature, top_k,
/// top_p, one uniform) returns for the same edited row. `work` (`m * n`) receives each row after its edits; `params`
/// is `rand[m] | off[m + 1] | ids[E] | sub[E]` (u32 words, f32 bits for rand and sub); `out` (`2 * m`) is the token
/// and the edited logit bits of each row. `work` may be `logits` (cast) when no row has an edit: the rows are then
/// read in place. `scratch` is [`laiath_sample_rows_scratch_bytes`] device bytes. All device pointers, in-order
/// queue, no host sync. See `sycl/sample_rows.cpp`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_sample_rows(logits: *const f32, work: *mut f32, n: i32, m: i32, params: *const u32, inv_t: f32, top_p: f32, top_k: i32, out: *mut u32, scratch: *mut u8) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_sample_rows(logits, work, n, m, params, inv_t, top_p, top_k, out, scratch) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_sample_rows(logits, work, n, m, params, inv_t, top_p, top_k, out, scratch) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n} m={m} top_p={top_p} top_k={top_k}");
    crate::trace::record("laiath_sample_rows", "f32", "u32", &shape, t0, dur);
    rc
}

/// Scratch size in bytes for [`laiath_sample_rows`] (host-only, no GPU work).
#[cfg(feature = "sycl")]
#[inline]
pub fn laiath_sample_rows_scratch_bytes(n: i32, m: i32) -> usize {
    unsafe { raw::laiath_sample_rows_scratch_bytes(n, m) }
}

/// The `params` words of [`laiath_sample_rows`] for `rand.len()` rows: `rand[i]` is row `i`'s uniform in [0, 1),
/// `edits[i]` its `(id, sub)` pairs (ids unique within a row; `sub = f32::INFINITY` masks the id to `-inf`, any other
/// value is subtracted from the logit). `edits.len()` must equal `rand.len()`.
pub fn sample_rows_params(rand: &[f32], edits: &[Vec<(u32, f32)>]) -> Vec<u32> {
    assert_eq!(rand.len(), edits.len(), "sample_rows_params: one edit list per row");
    let m = rand.len();
    let total: usize = edits.iter().map(Vec::len).sum();
    let mut words = Vec::with_capacity(m + m + 1 + 2 * total);
    words.extend(rand.iter().map(|r| r.to_bits()));
    let mut at = 0u32;
    words.push(0);
    for row in edits {
        at += row.len() as u32;
        words.push(at);
    }
    words.extend(edits.iter().flatten().map(|&(id, _)| id));
    words.extend(edits.iter().flatten().map(|&(_, sub)| sub.to_bits()));
    words
}

/// Scratch size in bytes for `laiath_markov_pruned_argmax` (host-only, no GPU work).
#[cfg(feature = "sycl")]
#[inline]
pub fn laiath_markov_pruned_scratch_bytes(vocab: i32, cap: i32) -> usize {
    unsafe { raw::laiath_markov_pruned_scratch_bytes(vocab, cap) }
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_conv1d_decode_silu_bf16(state: *const u16, input: *const u16, weight: *const f32, output: *mut u16, new_state: *mut u16, channels: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_decode_silu_bf16(state, input, weight, output, new_state, channels) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_decode_silu_bf16(state, input, weight, output, new_state, channels) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("channels={channels}");
    crate::trace::record("laiath_conv1d_decode_silu_bf16", "u16,f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_conv1d_decode_silu_split_expand_bf16(
    state: *const u16, input: *const u16, weight: *const f32,
    new_state: *mut u16,
    q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
    n_qk_heads: i32, n_v_heads: i32, s_k: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_decode_silu_split_expand_bf16(state, input, weight, new_state, q_exp, k_exp, v, n_qk_heads, n_v_heads, s_k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_decode_silu_split_expand_bf16(state, input, weight, new_state, q_exp, k_exp, v, n_qk_heads, n_v_heads, s_k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_qk={n_qk_heads} n_v={n_v_heads} s_k={s_k}");
    crate::trace::record("laiath_conv1d_decode_silu_split_expand_bf16", "u16,f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_conv1d_silu_split_gate_sigmoid_bf16(
    state: *const u16, input: *const u16, conv_weight: *const f32,
    new_state: *mut u16,
    q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
    alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
    gate_out: *mut u16,
    beta_in: *const u16, beta_out: *mut u16,
    n_qk_heads: i32, n_v_heads: i32, s_k: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_silu_split_gate_sigmoid_bf16(
            state, input, conv_weight, new_state, q_exp, k_exp, v,
            alpha, ssm_a, dt_bias, gate_out, beta_in, beta_out,
            n_qk_heads, n_v_heads, s_k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_silu_split_gate_sigmoid_bf16(
        state, input, conv_weight, new_state, q_exp, k_exp, v,
        alpha, ssm_a, dt_bias, gate_out, beta_in, beta_out,
        n_qk_heads, n_v_heads, s_k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_qk={n_qk_heads} n_v={n_v_heads} s_k={s_k}");
    crate::trace::record("laiath_conv1d_silu_split_gate_sigmoid_bf16", "u16,f32", "u16", &shape, t0, dur);
    rc
}

/// Mega-fuse Stage 2 verify_m wrapper.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_conv1d_silu_split_gate_sigmoid_bf16_verify_m(
    state: *const u16, input: *const u16, conv_weight: *const f32,
    new_state: *mut u16, state_per_tok: *mut u16,
    q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
    alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
    gate_out: *mut u16,
    beta_in: *const u16, beta_out: *mut u16,
    n_qk_heads: i32, n_v_heads: i32, s_k: i32, m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_silu_split_gate_sigmoid_bf16_verify_m(
            state, input, conv_weight, new_state, state_per_tok,
            q_exp, k_exp, v, alpha, ssm_a, dt_bias, gate_out, beta_in, beta_out,
            n_qk_heads, n_v_heads, s_k, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_silu_split_gate_sigmoid_bf16_verify_m(
        state, input, conv_weight, new_state, state_per_tok,
        q_exp, k_exp, v, alpha, ssm_a, dt_bias, gate_out, beta_in, beta_out,
        n_qk_heads, n_v_heads, s_k, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_qk={n_qk_heads} n_v={n_v_heads} s_k={s_k} m={m}");
    crate::trace::record("laiath_conv1d_silu_split_gate_sigmoid_bf16_verify_m", "u16,f32", "u16", &shape, t0, dur);
    rc
}

/// Mega-fuse Stage 2 BATCH-N wrapper. N independent sessions, ONE launch.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n(
    state_ptrs: *const *const u16, input: *const u16, conv_weight: *const f32,
    new_state_ptrs: *const *mut u16,
    q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
    alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
    gate_out: *mut u16,
    beta_in: *const u16, beta_out: *mut u16,
    n_qk_heads: i32, n_v_heads: i32, s_k: i32, batch_n: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n(
            state_ptrs, input, conv_weight, new_state_ptrs,
            q_exp, k_exp, v, alpha, ssm_a, dt_bias, gate_out, beta_in, beta_out,
            n_qk_heads, n_v_heads, s_k, batch_n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n(
        state_ptrs, input, conv_weight, new_state_ptrs,
        q_exp, k_exp, v, alpha, ssm_a, dt_bias, gate_out, beta_in, beta_out,
        n_qk_heads, n_v_heads, s_k, batch_n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_qk={n_qk_heads} n_v={n_v_heads} s_k={s_k} batch_n={batch_n}");
    crate::trace::record("laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n", "u16,f32", "u16", &shape, t0, dur);
    rc
}

/// CB Phase 4b Step 9: Mega-fuse Stage 2 BATCH-N + multi-M wrapper.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m(
    state_ptrs: *const *const u16, input: *const u16, conv_weight: *const f32,
    new_state_ptrs: *const *mut u16,
    q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
    alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
    gate_out: *mut u16,
    beta_in: *const u16, beta_out: *mut u16,
    seq_q: *const i32, cumsum: *const i32,
    n_qk_heads: i32, n_v_heads: i32, s_k: i32, batch_n: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m(
            state_ptrs, input, conv_weight, new_state_ptrs,
            q_exp, k_exp, v, alpha, ssm_a, dt_bias, gate_out, beta_in, beta_out,
            seq_q, cumsum, n_qk_heads, n_v_heads, s_k, batch_n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m(
        state_ptrs, input, conv_weight, new_state_ptrs,
        q_exp, k_exp, v, alpha, ssm_a, dt_bias, gate_out, beta_in, beta_out,
        seq_q, cumsum, n_qk_heads, n_v_heads, s_k, batch_n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_qk={n_qk_heads} n_v={n_v_heads} s_k={s_k} batch_n={batch_n}");
    crate::trace::record("laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m", "u16,f32", "u16", &shape, t0, dur);
    rc
}

/// CB Phase 4b: BATCH-N + multi-M conv1d mega-fuse VERIFY variant.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify(
    state_ptrs: *const *const u16, input: *const u16, conv_weight: *const f32,
    new_state_ptrs: *const *mut u16,
    state_per_tok_ptrs: *const *mut u16,
    q_exp: *mut u16, k_exp: *mut u16, v: *mut u16,
    alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
    gate_out: *mut u16,
    beta_in: *const u16, beta_out: *mut u16,
    seq_q: *const i32, cumsum: *const i32,
    n_qk_heads: i32, n_v_heads: i32, s_k: i32, batch_n: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify(
            state_ptrs, input, conv_weight, new_state_ptrs, state_per_tok_ptrs,
            q_exp, k_exp, v, alpha, ssm_a, dt_bias, gate_out, beta_in, beta_out,
            seq_q, cumsum, n_qk_heads, n_v_heads, s_k, batch_n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify(
        state_ptrs, input, conv_weight, new_state_ptrs, state_per_tok_ptrs,
        q_exp, k_exp, v, alpha, ssm_a, dt_bias, gate_out, beta_in, beta_out,
        seq_q, cumsum, n_qk_heads, n_v_heads, s_k, batch_n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_qk={n_qk_heads} n_v={n_v_heads} s_k={s_k} batch_n={batch_n}");
    crate::trace::record("laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify", "u16,f32", "u16", &shape, t0, dur);
    rc
}

    /// Conv1d+SiLU bf16 multi-token verify: ONE launch processes M tokens.
    /// Replaces the M-call inner loop. Emits per-token state snapshots into
    /// `state_per_tok` [M, channels, 3] bf16 so rollback can memcpy.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_conv1d_decode_silu_bf16_verify_m(state: *const u16, input: *const u16, weight: *const f32, output: *mut u16, new_state: *mut u16, state_per_tok: *mut u16, channels: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_decode_silu_bf16_verify_m(state, input, weight, output, new_state, state_per_tok, channels, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_decode_silu_bf16_verify_m(state, input, weight, output, new_state, state_per_tok, channels, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("channels={channels} m={m}");
    crate::trace::record("laiath_conv1d_decode_silu_bf16_verify_m", "u16,f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_qkv_split_expand_bf16(qkv: *const u16, q_exp: *mut u16, k_exp: *mut u16, v: *mut u16, n_qk_heads: i32, n_v_heads: i32, s_k: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_qkv_split_expand_bf16(qkv, q_exp, k_exp, v, n_qk_heads, n_v_heads, s_k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_qkv_split_expand_bf16(qkv, q_exp, k_exp, v, n_qk_heads, n_v_heads, s_k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_qk_heads={n_qk_heads} n_v_heads={n_v_heads} s_k={s_k}");
    crate::trace::record("laiath_qkv_split_expand_bf16", "u16", "u16", &shape, t0, dur);
    rc
}

    /// Multi-token variant: processes M tokens in ONE launch.
    /// qkv: [M, qkv_dim] (qkv_dim = 2*n_qk_heads*s_k + n_v_heads*s_k).
    /// q_exp / k_exp / v: [M, n_v_heads, s_k].
    /// Math-identity: m=1 is bit-identical to laiath_qkv_split_expand_bf16.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_qkv_split_expand_bf16_m(qkv: *const u16, q_exp: *mut u16, k_exp: *mut u16, v: *mut u16, n_qk_heads: i32, n_v_heads: i32, s_k: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_qkv_split_expand_bf16_m(qkv, q_exp, k_exp, v, n_qk_heads, n_v_heads, s_k, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_qkv_split_expand_bf16_m(qkv, q_exp, k_exp, v, n_qk_heads, n_v_heads, s_k, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_qk_heads={n_qk_heads} n_v_heads={n_v_heads} s_k={s_k} m={m}");
    crate::trace::record("laiath_qkv_split_expand_bf16_m", "u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gdn_gate_bf16(alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32, gate: *mut u16, total: i32, n_heads: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gdn_gate_bf16(alpha, ssm_a, dt_bias, gate, total, n_heads) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gdn_gate_bf16(alpha, ssm_a, dt_bias, gate, total, n_heads) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("total={total} n_heads={n_heads}");
    crate::trace::record("laiath_gdn_gate_bf16", "u16,f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_sigmoid_bf16(x: *const u16, dst: *mut u16, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_sigmoid_bf16(x, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_sigmoid_bf16(x, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_sigmoid_bf16", "u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gdn_gate_sigmoid_bf16(
    alpha: *const u16, ssm_a: *const f32, dt_bias: *const f32,
    gate: *mut u16, total: i32,
    beta_in: *const u16, beta_out: *mut u16, n: i32,
    n_heads: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gdn_gate_sigmoid_bf16(alpha, ssm_a, dt_bias, gate, total, beta_in, beta_out, n, n_heads) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gdn_gate_sigmoid_bf16(alpha, ssm_a, dt_bias, gate, total, beta_in, beta_out, n, n_heads) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("total={total} n={n} n_heads={n_heads}");
    crate::trace::record("laiath_gdn_gate_sigmoid_bf16", "u16,f32,u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_swiglu_bf16(gate: *const u16, up: *const u16, dst: *mut u16, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_swiglu_bf16(gate, up, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_swiglu_bf16(gate, up, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_swiglu_bf16", "u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_geglu_bf16(gate: *const u16, up: *const u16, dst: *mut u16, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_geglu_bf16(gate, up, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_geglu_bf16(gate, up, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_geglu_bf16", "u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rms_norm_bf16_gdn(x: *const u16, weight: *const f32, dst: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rms_norm_bf16_gdn(x, weight, dst, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rms_norm_bf16_gdn(x, weight, dst, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_rms_norm_bf16_gdn", "u16,f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rms_norm_swiglu_bf16_gdn(
    x: *const u16, weight: *const f32, gate: *const u16, dst: *mut u16,
    nrows: i32, ncols: i32, eps: f32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rms_norm_swiglu_bf16_gdn(x, weight, gate, dst, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rms_norm_swiglu_bf16_gdn(x, weight, gate, dst, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_rms_norm_swiglu_bf16_gdn", "u16,f32,u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rms_norm_swiglu_f32_gdn(
    x: *const f32, weight: *const f32, gate: *const f32, dst: *mut f32,
    nrows: i32, ncols: i32, eps: f32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rms_norm_swiglu_f32_gdn(x, weight, gate, dst, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rms_norm_swiglu_f32_gdn(x, weight, gate, dst, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_rms_norm_swiglu_f32_gdn", "f32,f32,f32", "f32", &shape, t0, dur);
    rc
}

    /// Fused residual add + RMSNorm (bf16 I/O, f32 weight).
    /// hidden[i] += attn_out[i]; normed[i] = rms_norm(hidden, weight, eps).
    /// Saves one kernel launch + one read of hidden vs separate add + norm.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_fused_add_rms_norm_bf16(hidden: *mut u16, attn_out: *const u16, weight: *const f32, normed: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_fused_add_rms_norm_bf16(hidden, attn_out, weight, normed, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_fused_add_rms_norm_bf16(hidden, attn_out, weight, normed, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_fused_add_rms_norm_bf16", "u16,f32", "u16", &shape, t0, dur);
    rc
}

    /// `laiath_fused_add_rms_norm_bf16` plus the exact f32 widening of `normed`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_fused_add_rms_norm_bf16_f32out(hidden: *mut u16, attn_out: *const u16, weight: *const f32, normed: *mut u16, normed_f32: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_fused_add_rms_norm_bf16_f32out(hidden, attn_out, weight, normed, normed_f32, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_fused_add_rms_norm_bf16_f32out(hidden, attn_out, weight, normed, normed_f32, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_fused_add_rms_norm_bf16_f32out", "u16,f32", "u16,f32", &shape, t0, dur);
    rc
}

    /// `laiath_esimd_f32_to_bf16_copy(add_f32 -> add_bf16)` then
    /// `laiath_fused_add_rms_norm_bf16_f32out`, bit for bit, one launch.
    /// `ncols % 64 != 0` returns -5 (caller keeps the two launches).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_fused_add_rms_norm_f32add_bf16_f32out(hidden: *mut u16, add_f32: *const f32, weight: *const f32, normed: *mut u16, normed_f32: *mut f32, add_bf16: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_fused_add_rms_norm_f32add_bf16_f32out(hidden, add_f32, weight, normed, normed_f32, add_bf16, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_fused_add_rms_norm_f32add_bf16_f32out(hidden, add_f32, weight, normed, normed_f32, add_bf16, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_fused_add_rms_norm_f32add_bf16_f32out", "u16,f32", "u16,f32", &shape, t0, dur);
    rc
}

    /// `laiath_fused_add_rms_norm_bf16_f32out` then `laiath_esimd_hadamard_rotate_oop(normed_f32 -> rot)`
    /// (forward, no perm), bit for bit, one launch. `ncols % 1024 != 0` or `ncols > 8192` returns -5
    /// (caller keeps the chain); bad args, misalignment or `rot` overlap return -4.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_fused_add_rms_norm_bf16_f32out_rot(hidden: *mut u16, attn_out: *const u16, weight: *const f32, normed: *mut u16, normed_f32: *mut f32, rot: *mut f32, signs: *const f32, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_fused_add_rms_norm_bf16_f32out_rot(hidden, attn_out, weight, normed, normed_f32, rot, signs, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_fused_add_rms_norm_bf16_f32out_rot(hidden, attn_out, weight, normed, normed_f32, rot, signs, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_fused_add_rms_norm_bf16_f32out_rot", "u16,f32", "u16,f32", &shape, t0, dur);
    rc
}

    /// `laiath_fused_add_rms_norm_f32add_bf16_f32out` then `laiath_esimd_hadamard_rotate_oop(normed_f32 -> rot)`,
    /// bit for bit, one launch. Same rc contract as `laiath_fused_add_rms_norm_bf16_f32out_rot`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_fused_add_rms_norm_f32add_bf16_f32out_rot(hidden: *mut u16, add_f32: *const f32, weight: *const f32, normed: *mut u16, normed_f32: *mut f32, add_bf16: *mut u16, rot: *mut f32, signs: *const f32, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_fused_add_rms_norm_f32add_bf16_f32out_rot(hidden, add_f32, weight, normed, normed_f32, add_bf16, rot, signs, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_fused_add_rms_norm_f32add_bf16_f32out_rot(hidden, add_f32, weight, normed, normed_f32, add_bf16, rot, signs, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_fused_add_rms_norm_f32add_bf16_f32out_rot", "u16,f32", "u16,f32", &shape, t0, dur);
    rc
}


    /// Fused f32 add to bf16: dst[i] = bf16(f32(dst[i]) + src[i]).
    /// Replaces separate f32->bf16 copy + bf16 add with one kernel launch.
    /// Used for FA output projection (f32) added into hidden_bf16.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_fused_f32_add_to_bf16(dst_bf16: *mut u16, src_f32: *const f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_fused_f32_add_to_bf16(dst_bf16, src_f32, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_fused_f32_add_to_bf16(dst_bf16, src_f32, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_fused_f32_add_to_bf16", "f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_fused_f32_add_rms_norm_bf16(hidden: *mut u16, addend_f32: *const f32, weight: *const f32, normed: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_fused_f32_add_rms_norm_bf16(hidden, addend_f32, weight, normed, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_fused_f32_add_rms_norm_bf16(hidden, addend_f32, weight, normed, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_fused_f32_add_rms_norm_bf16", "f32", "u16", &shape, t0, dur);
    rc
}


    /// Fused GDN 4-projection (Q4_0 SOA, bf16 I/O). One kernel launch replacing
    /// QKV/gate/alpha/beta Q4_0 SOA bf16 GEMVs. All 4 share the same bf16 input.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_fused_gdn_4proj_q4_0_bf16(qkv_scales: *const u8, qkv_qs: *const u8, qkv_rows: i32, qkv_out: *mut u16, gate_scales: *const u8, gate_qs: *const u8, gate_rows: i32, gate_out: *mut u16, alpha_scales: *const u8, alpha_qs: *const u8, alpha_rows: i32, alpha_out: *mut u16, beta_scales: *const u8, beta_qs: *const u8, beta_rows: i32, beta_out: *mut u16, input_bf16: *const u16, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_fused_gdn_4proj_q4_0_bf16(qkv_scales, qkv_qs, qkv_rows, qkv_out, gate_scales, gate_qs, gate_rows, gate_out, alpha_scales, alpha_qs, alpha_rows, alpha_out, beta_scales, beta_qs, beta_rows, beta_out, input_bf16, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_fused_gdn_4proj_q4_0_bf16(qkv_scales, qkv_qs, qkv_rows, qkv_out, gate_scales, gate_qs, gate_rows, gate_out, alpha_scales, alpha_qs, alpha_rows, alpha_out, beta_scales, beta_qs, beta_rows, beta_out, input_bf16, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("qkv_rows={qkv_rows} gate_rows={gate_rows} alpha_rows={alpha_rows} beta_rows={beta_rows} ncols={ncols}");
    crate::trace::record("laiath_fused_gdn_4proj_q4_0_bf16", "u8,u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_fused(gate_exps: *const u8, up_exps: *const u8, down_exps: *const u8, gate_shexp: *const u8, up_shexp: *const u8, down_shexp: *const u8, gate_inp_shexp: *const f32, input: *const f32, accum: *mut f32, expert_indices: *const i32, expert_weights: *const f32, n_used: i32, intermediate: i32, hidden_size: i32, shared_intermediate: i32, gate_exp_bytes: i64, up_exp_bytes: i64, down_exp_bytes: i64, s_gate: *mut f32, s_up: *mut f32, s_act: *mut f32, s_down: *mut f32, s_sg: *mut f32, s_su: *mut f32, s_sa: *mut f32, s_sd: *mut f32, s_scalar: *mut f32, down_dtype: i32, shexp_dtype: i32, gate_up_dtype: i32, down_shexp_dtype: i32, gate_shexp_sc: *const u8, gate_shexp_qs: *const u8, up_shexp_sc: *const u8, up_shexp_qs: *const u8, down_shexp_sc: *const u8, down_shexp_qs: *const u8, gate_exps_sc: *const u8, gate_exps_qs: *const u8, up_exps_sc: *const u8, up_exps_qs: *const u8, down_exps_sc: *const u8, down_exps_qs: *const u8, input_bf16: *const u16, accum_bf16: *mut u16, gate_exps_q4k_d: *const u8, gate_exps_q4k_dmin: *const u8, gate_exps_q4k_scales: *const u8, gate_exps_q4k_qs: *const u8, up_exps_q4k_d: *const u8, up_exps_q4k_dmin: *const u8, up_exps_q4k_scales: *const u8, up_exps_q4k_qs: *const u8, gate_exps_q5k_d: *const u8, gate_exps_q5k_dmin: *const u8, gate_exps_q5k_scales: *const u8, gate_exps_q5k_qh: *const u8, gate_exps_q5k_qs: *const u8, up_exps_q5k_d: *const u8, up_exps_q5k_dmin: *const u8, up_exps_q5k_scales: *const u8, up_exps_q5k_qh: *const u8, up_exps_q5k_qs: *const u8, gate_shexp_q8_scales: *const u8, gate_shexp_q8_values: *const u8, up_shexp_q8_scales: *const u8, up_shexp_q8_values: *const u8, down_shexp_q8_scales: *const u8, down_shexp_q8_values: *const u8, gate_shexp_q6k_ql: *const u8, gate_shexp_q6k_qh: *const u8, gate_shexp_q6k_scales: *const u8, gate_shexp_q6k_d: *const u8, up_shexp_q6k_ql: *const u8, up_shexp_q6k_qh: *const u8, up_shexp_q6k_scales: *const u8, up_shexp_q6k_d: *const u8, down_shexp_q6k_ql: *const u8, down_shexp_q6k_qh: *const u8, down_shexp_q6k_scales: *const u8, down_shexp_q6k_d: *const u8, down_exps_q4k_d: *const u8, down_exps_q4k_dmin: *const u8, down_exps_q4k_scales: *const u8, down_exps_q4k_qs: *const u8, down_exps_q6k_ql: *const u8, down_exps_q6k_qh: *const u8, down_exps_q6k_scales: *const u8, down_exps_q6k_d: *const u8, down_exps_q8_0_scales: *const u8, down_exps_q8_0_values: *const u8, down_exps_q5k_d: *const u8, down_exps_q5k_dmin: *const u8, down_exps_q5k_scales: *const u8, down_exps_q5k_qh: *const u8, down_exps_q5k_qs: *const u8, skip_shexp: i32, gate_shexp_q4k_d: *const u8, gate_shexp_q4k_dmin: *const u8, gate_shexp_q4k_scales: *const u8, gate_shexp_q4k_qs: *const u8, up_shexp_q4k_d: *const u8, up_shexp_q4k_dmin: *const u8, up_shexp_q4k_scales: *const u8, up_shexp_q4k_qs: *const u8, down_shexp_q4k_d: *const u8, down_shexp_q4k_dmin: *const u8, down_shexp_q4k_scales: *const u8, down_shexp_q4k_qs: *const u8) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_fused_int4(gate_exps, up_exps, down_exps, gate_shexp, up_shexp, down_shexp, gate_inp_shexp, input, accum, expert_indices, expert_weights, n_used, intermediate, hidden_size, shared_intermediate, gate_exp_bytes, up_exp_bytes, down_exp_bytes, s_gate, s_up, s_act, s_down, s_sg, s_su, s_sa, s_sd, s_scalar, down_dtype, shexp_dtype, gate_up_dtype, down_shexp_dtype, gate_shexp_sc, gate_shexp_qs, up_shexp_sc, up_shexp_qs, down_shexp_sc, down_shexp_qs, gate_exps_sc, gate_exps_qs, up_exps_sc, up_exps_qs, down_exps_sc, down_exps_qs, input_bf16, accum_bf16, gate_exps_q4k_d, gate_exps_q4k_dmin, gate_exps_q4k_scales, gate_exps_q4k_qs, up_exps_q4k_d, up_exps_q4k_dmin, up_exps_q4k_scales, up_exps_q4k_qs, gate_exps_q5k_d, gate_exps_q5k_dmin, gate_exps_q5k_scales, gate_exps_q5k_qh, gate_exps_q5k_qs, up_exps_q5k_d, up_exps_q5k_dmin, up_exps_q5k_scales, up_exps_q5k_qh, up_exps_q5k_qs, gate_shexp_q8_scales, gate_shexp_q8_values, up_shexp_q8_scales, up_shexp_q8_values, down_shexp_q8_scales, down_shexp_q8_values, gate_shexp_q6k_ql, gate_shexp_q6k_qh, gate_shexp_q6k_scales, gate_shexp_q6k_d, up_shexp_q6k_ql, up_shexp_q6k_qh, up_shexp_q6k_scales, up_shexp_q6k_d, down_shexp_q6k_ql, down_shexp_q6k_qh, down_shexp_q6k_scales, down_shexp_q6k_d, down_exps_q4k_d, down_exps_q4k_dmin, down_exps_q4k_scales, down_exps_q4k_qs, down_exps_q6k_ql, down_exps_q6k_qh, down_exps_q6k_scales, down_exps_q6k_d, down_exps_q8_0_scales, down_exps_q8_0_values, down_exps_q5k_d, down_exps_q5k_dmin, down_exps_q5k_scales, down_exps_q5k_qh, down_exps_q5k_qs, skip_shexp, gate_shexp_q4k_d, gate_shexp_q4k_dmin, gate_shexp_q4k_scales, gate_shexp_q4k_qs, up_shexp_q4k_d, up_shexp_q4k_dmin, up_shexp_q4k_scales, up_shexp_q4k_qs, down_shexp_q4k_d, down_shexp_q4k_dmin, down_shexp_q4k_scales, down_shexp_q4k_qs) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_fused_int4(gate_exps, up_exps, down_exps, gate_shexp, up_shexp, down_shexp, gate_inp_shexp, input, accum, expert_indices, expert_weights, n_used, intermediate, hidden_size, shared_intermediate, gate_exp_bytes, up_exp_bytes, down_exp_bytes, s_gate, s_up, s_act, s_down, s_sg, s_su, s_sa, s_sd, s_scalar, down_dtype, shexp_dtype, gate_up_dtype, down_shexp_dtype, gate_shexp_sc, gate_shexp_qs, up_shexp_sc, up_shexp_qs, down_shexp_sc, down_shexp_qs, gate_exps_sc, gate_exps_qs, up_exps_sc, up_exps_qs, down_exps_sc, down_exps_qs, input_bf16, accum_bf16, gate_exps_q4k_d, gate_exps_q4k_dmin, gate_exps_q4k_scales, gate_exps_q4k_qs, up_exps_q4k_d, up_exps_q4k_dmin, up_exps_q4k_scales, up_exps_q4k_qs, gate_exps_q5k_d, gate_exps_q5k_dmin, gate_exps_q5k_scales, gate_exps_q5k_qh, gate_exps_q5k_qs, up_exps_q5k_d, up_exps_q5k_dmin, up_exps_q5k_scales, up_exps_q5k_qh, up_exps_q5k_qs, gate_shexp_q8_scales, gate_shexp_q8_values, up_shexp_q8_scales, up_shexp_q8_values, down_shexp_q8_scales, down_shexp_q8_values, gate_shexp_q6k_ql, gate_shexp_q6k_qh, gate_shexp_q6k_scales, gate_shexp_q6k_d, up_shexp_q6k_ql, up_shexp_q6k_qh, up_shexp_q6k_scales, up_shexp_q6k_d, down_shexp_q6k_ql, down_shexp_q6k_qh, down_shexp_q6k_scales, down_shexp_q6k_d, down_exps_q4k_d, down_exps_q4k_dmin, down_exps_q4k_scales, down_exps_q4k_qs, down_exps_q6k_ql, down_exps_q6k_qh, down_exps_q6k_scales, down_exps_q6k_d, down_exps_q8_0_scales, down_exps_q8_0_values, down_exps_q5k_d, down_exps_q5k_dmin, down_exps_q5k_scales, down_exps_q5k_qh, down_exps_q5k_qs, skip_shexp, gate_shexp_q4k_d, gate_shexp_q4k_dmin, gate_shexp_q4k_scales, gate_shexp_q4k_qs, up_shexp_q4k_d, up_shexp_q4k_dmin, up_shexp_q4k_scales, up_shexp_q4k_qs, down_shexp_q4k_d, down_shexp_q4k_dmin, down_shexp_q4k_scales, down_shexp_q4k_qs) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_used={n_used} intermediate={intermediate} hidden_size={hidden_size} shared_intermediate={shared_intermediate} gate_exp_bytes={gate_exp_bytes} up_exp_bytes={up_exp_bytes} down_exp_bytes={down_exp_bytes} down_dtype={down_dtype} shexp_dtype={shexp_dtype} gate_up_dtype={gate_up_dtype}");
    crate::trace::record("laiath_moe_fused", "u8,f32,i32,u16", "f32,u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_fused_m(gate_exps_sc: *const u8, gate_exps_qs: *const u8, up_exps_sc: *const u8, up_exps_qs: *const u8, down_exps_sc: *const u8, down_exps_qs: *const u8, gate_shexp: *const u8, up_shexp: *const u8, down_shexp: *const u8, gate_inp_shexp: *const f32, gate_shexp_sc: *const u8, gate_shexp_qs: *const u8, up_shexp_sc: *const u8, up_shexp_qs: *const u8, down_shexp_sc: *const u8, down_shexp_qs: *const u8, input_bf16: *const u16, accum_bf16: *mut u16, expert_indices: *const i32, expert_weights: *const f32, n_used: i32, intermediate: i32, hidden_size: i32, shared_intermediate: i32, shexp_dtype: i32, s_sg: *mut f32, s_su: *mut f32, s_sa: *mut f32, s_sd: *mut f32, s_scalar: *mut f32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_fused_m(gate_exps_sc, gate_exps_qs, up_exps_sc, up_exps_qs, down_exps_sc, down_exps_qs, gate_shexp, up_shexp, down_shexp, gate_inp_shexp, gate_shexp_sc, gate_shexp_qs, up_shexp_sc, up_shexp_qs, down_shexp_sc, down_shexp_qs, input_bf16, accum_bf16, expert_indices, expert_weights, n_used, intermediate, hidden_size, shared_intermediate, shexp_dtype, s_sg, s_su, s_sa, s_sd, s_scalar, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_fused_m(gate_exps_sc, gate_exps_qs, up_exps_sc, up_exps_qs, down_exps_sc, down_exps_qs, gate_shexp, up_shexp, down_shexp, gate_inp_shexp, gate_shexp_sc, gate_shexp_qs, up_shexp_sc, up_shexp_qs, down_shexp_sc, down_shexp_qs, input_bf16, accum_bf16, expert_indices, expert_weights, n_used, intermediate, hidden_size, shared_intermediate, shexp_dtype, s_sg, s_su, s_sa, s_sd, s_scalar, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_used={n_used} intermediate={intermediate} hidden_size={hidden_size} shared_intermediate={shared_intermediate} shexp_dtype={shexp_dtype} m={m}");
    crate::trace::record("laiath_moe_fused_m", "u8,f32,u16,i32", "u16,f32", &shape, t0, dur);
    rc
}

/// Multi-M fused MoE for Q4_K_M models (Q4_K SOA routed experts).
/// Loops over M tokens internally in C, calling per-token gate+up+SwiGLU and
/// down kernels, then batches the f32->bf16 conversion and weighted accumulate.
/// Shared expert is handled externally by the caller via _m shexp kernels.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_fused_q4km_m(
    gate_exps_q4k_d: *const u8, gate_exps_q4k_dmin: *const u8,
    gate_exps_q4k_scales: *const u8, gate_exps_q4k_qs: *const u8,
    up_exps_q4k_d: *const u8, up_exps_q4k_dmin: *const u8,
    up_exps_q4k_scales: *const u8, up_exps_q4k_qs: *const u8,
    gate_exps_q5k_d: *const u8, gate_exps_q5k_dmin: *const u8,
    gate_exps_q5k_scales: *const u8, gate_exps_q5k_qh: *const u8,
    gate_exps_q5k_qs: *const u8,
    up_exps_q5k_d: *const u8, up_exps_q5k_dmin: *const u8,
    up_exps_q5k_scales: *const u8, up_exps_q5k_qh: *const u8,
    up_exps_q5k_qs: *const u8,
    down_exps: *const u8, down_exp_bytes: i64,
    down_exps_q4k_d: *const u8, down_exps_q4k_dmin: *const u8,
    down_exps_q4k_scales: *const u8, down_exps_q4k_qs: *const u8,
    down_exps_q6k_ql: *const u8, down_exps_q6k_qh: *const u8,
    down_exps_q6k_scales: *const u8, down_exps_q6k_d: *const u8,
    down_exps_q8_0_scales: *const u8, down_exps_q8_0_values: *const u8,
    down_exps_q5k_d: *const u8, down_exps_q5k_dmin: *const u8,
    down_exps_q5k_scales: *const u8, down_exps_q5k_qh: *const u8,
    down_exps_q5k_qs: *const u8,
    input_bf16: *const u16, accum_bf16: *mut u16,
    expert_indices: *const i32, expert_weights: *const f32,
    n_used: i32,
    intermediate: i32, hidden_size: i32,
    gate_up_dtype: i32,
    down_dtype: i32,
    m: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_fused_q4km_m(
            gate_exps_q4k_d, gate_exps_q4k_dmin, gate_exps_q4k_scales, gate_exps_q4k_qs,
            up_exps_q4k_d, up_exps_q4k_dmin, up_exps_q4k_scales, up_exps_q4k_qs,
            gate_exps_q5k_d, gate_exps_q5k_dmin, gate_exps_q5k_scales, gate_exps_q5k_qh, gate_exps_q5k_qs,
            up_exps_q5k_d, up_exps_q5k_dmin, up_exps_q5k_scales, up_exps_q5k_qh, up_exps_q5k_qs,
            down_exps, down_exp_bytes,
            down_exps_q4k_d, down_exps_q4k_dmin, down_exps_q4k_scales, down_exps_q4k_qs,
            down_exps_q6k_ql, down_exps_q6k_qh, down_exps_q6k_scales, down_exps_q6k_d,
            down_exps_q8_0_scales, down_exps_q8_0_values,
            down_exps_q5k_d, down_exps_q5k_dmin, down_exps_q5k_scales,
            down_exps_q5k_qh, down_exps_q5k_qs,
            input_bf16, accum_bf16, expert_indices, expert_weights,
            n_used, intermediate, hidden_size, gate_up_dtype, down_dtype, m,
        ) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_fused_q4km_m(
        gate_exps_q4k_d, gate_exps_q4k_dmin, gate_exps_q4k_scales, gate_exps_q4k_qs,
        up_exps_q4k_d, up_exps_q4k_dmin, up_exps_q4k_scales, up_exps_q4k_qs,
        gate_exps_q5k_d, gate_exps_q5k_dmin, gate_exps_q5k_scales, gate_exps_q5k_qh, gate_exps_q5k_qs,
        up_exps_q5k_d, up_exps_q5k_dmin, up_exps_q5k_scales, up_exps_q5k_qh, up_exps_q5k_qs,
        down_exps, down_exp_bytes,
        down_exps_q4k_d, down_exps_q4k_dmin, down_exps_q4k_scales, down_exps_q4k_qs,
        down_exps_q6k_ql, down_exps_q6k_qh, down_exps_q6k_scales, down_exps_q6k_d,
        down_exps_q8_0_scales, down_exps_q8_0_values,
        down_exps_q5k_d, down_exps_q5k_dmin, down_exps_q5k_scales,
        down_exps_q5k_qh, down_exps_q5k_qs,
        input_bf16, accum_bf16, expert_indices, expert_weights,
        n_used, intermediate, hidden_size, gate_up_dtype, down_dtype, m,
    ) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_used={n_used} intermediate={intermediate} hidden_size={hidden_size} gate_up_dtype={gate_up_dtype} down_dtype={down_dtype} m={m}");
    crate::trace::record("laiath_moe_fused_q4km_m", "u8,u16,i32,f32", "u16", &shape, t0, dur);
    rc
}

// @laiath-trace-END

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: framework-level kernel wrapper test, no workload
    // coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. Run on a GPU with `--test-threads=1`.
    use super::*;
    use crate::elementwise::cov_tests::{bf, close, down, gpu_serial, scratch, sig, silu_ref, unbf, up, vals};
    use crate::gpu::GpuDevice;

    type Bin = unsafe fn(*const f32, *const f32, *mut f32, i32) -> i32;
    type Un = unsafe fn(*const f32, *mut f32, i32) -> i32;
    type Norm = unsafe fn(*const f32, *const f32, *mut f32, i32, i32, f32) -> i32;

    fn run_bin(gpu: &GpuDevice, name: &str, f: Bin, f2: impl Fn(f32, f32) -> f32, tol: f32) {
        let n = 1024usize;
        let (a, b) = (vals(n, 0.1), vals(n, 1.3));
        let (da, db, dd) = (up(gpu, &a), up(gpu, &b), scratch::<f32>(gpu, n));
        let rc = unsafe { f(da.as_ptr(), db.as_ptr(), dd.as_mut_ptr(), n as i32) };
        assert_eq!(rc, 0, "{name} rc");
        let exp: Vec<f32> = a.iter().zip(&b).map(|(x, y)| f2(*x, *y)).collect();
        close(name, &down(&dd, n), &exp, tol);
    }

    fn run_un(gpu: &GpuDevice, name: &str, f: Un, f1: impl Fn(f32) -> f32, tol: f32) {
        let n = 1024usize;
        let a = vals(n, 0.7);
        let (da, dd) = (up(gpu, &a), scratch::<f32>(gpu, n));
        let rc = unsafe { f(da.as_ptr(), dd.as_mut_ptr(), n as i32) };
        assert_eq!(rc, 0, "{name} rc");
        let exp: Vec<f32> = a.iter().map(|x| f1(*x)).collect();
        close(name, &down(&dd, n), &exp, tol);
    }

    fn run_norm(gpu: &GpuDevice, name: &str, f: Norm) {
        let (nrows, ncols, eps) = (3usize, 256usize, 1e-6f32);
        let x = vals(nrows * ncols, 0.2);
        let w: Vec<f32> = (0..ncols).map(|i| 1.0 + (i as f32) * 0.001).collect();
        let (dx, dw, dd) = (up(gpu, &x), up(gpu, &w), scratch::<f32>(gpu, nrows * ncols));
        let rc = unsafe { f(dx.as_ptr(), dw.as_ptr(), dd.as_mut_ptr(), nrows as i32, ncols as i32, eps) };
        assert_eq!(rc, 0, "{name} rc");
        let mut exp = vec![0.0f32; nrows * ncols];
        for r in 0..nrows {
            let row = &x[r * ncols..(r + 1) * ncols];
            let ms = row.iter().map(|v| v * v).sum::<f32>() / ncols as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            for c in 0..ncols {
                exp[r * ncols + c] = row[c] * inv * w[c];
            }
        }
        close(name, &down(&dd, nrows * ncols), &exp, 1e-3);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn q4_0_ops_match_cpu() {
        let _g = gpu_serial();
        let gpu = GpuDevice::init().expect("GPU init");

        // f32 elementwise: plain and ESIMD arms.
        run_bin(&gpu, "add", laiath_add, |a, b| a + b, 1e-5);
        run_bin(&gpu, "mul", laiath_mul, |a, b| a * b, 1e-5);
        run_bin(&gpu, "swiglu", laiath_swiglu, |g, u| silu_ref(g) * u, 1e-4);
        run_bin(&gpu, "esimd_add", laiath_esimd_add, |a, b| a + b, 1e-5);
        run_bin(&gpu, "esimd_mul", laiath_esimd_mul, |a, b| a * b, 1e-5);
        run_bin(&gpu, "esimd_swiglu", laiath_esimd_swiglu, |g, u| silu_ref(g) * u, 1e-4);
        run_un(&gpu, "silu", laiath_silu, silu_ref, 1e-4);
        run_un(&gpu, "sigmoid", laiath_sigmoid, sig, 1e-4);
        run_un(&gpu, "esimd_silu", laiath_esimd_silu, silu_ref, 1e-4);
        run_un(&gpu, "esimd_sigmoid", laiath_esimd_sigmoid, sig, 1e-4);
        run_norm(&gpu, "rms_norm", laiath_rms_norm);
        run_norm(&gpu, "esimd_rms_norm", laiath_esimd_rms_norm);
        run_norm(&gpu, "esimd_rms_norm_mt", laiath_esimd_rms_norm_mt);

        // softmax
        {
            let (nrows, ncols) = (3usize, 64usize);
            let x = vals(nrows * ncols, 0.4);
            let (dx, dd) = (up(&gpu, &x), scratch::<f32>(&gpu, nrows * ncols));
            assert_eq!(unsafe { laiath_softmax(dx.as_ptr(), dd.as_mut_ptr(), nrows as i32, ncols as i32) }, 0);
            let got = down(&dd, nrows * ncols);
            for r in 0..nrows {
                let row = &x[r * ncols..(r + 1) * ncols];
                let m = row.iter().cloned().fold(f32::MIN, f32::max);
                let s: f32 = row.iter().map(|v| (v - m).exp()).sum();
                let exp: Vec<f32> = row.iter().map(|v| (v - m).exp() / s).collect();
                close("softmax", &got[r * ncols..(r + 1) * ncols], &exp, 1e-4);
            }
        }

        // scaled_add / zero / bf16 roundtrip
        {
            let n = 1024usize;
            let a = vals(n, 0.9);
            let b = vals(n, 2.1);
            let (da, db) = (up(&gpu, &a), up(&gpu, &b));
            assert_eq!(unsafe { laiath_scaled_add(da.as_mut_ptr(), db.as_ptr(), 0.5, n as i32) }, 0);
            let exp: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + 0.5 * y).collect();
            close("scaled_add", &down(&da, n), &exp, 1e-5);
            assert_eq!(unsafe { laiath_bf16_roundtrip(da.as_mut_ptr(), n as i32) }, 0);
            let rt: Vec<f32> = exp.iter().map(|v| unbf(bf(*v))).collect();
            close("bf16_roundtrip", &down(&da, n), &rt, 1e-2);
            assert_eq!(unsafe { laiath_zero(da.as_mut_ptr(), n as i32) }, 0);
            assert!(down(&da, n).iter().all(|v| *v == 0.0), "zero");
            let sc = up(&gpu, &vec![0.25f32; n]);
            let dz = up(&gpu, &a);
            assert_eq!(unsafe { laiath_scaled_add_ptr(dz.as_mut_ptr(), db.as_ptr(), sc.as_ptr(), n as i32) }, 0);
            let dm = up(&gpu, &a);
            assert_eq!(unsafe { laiath_scaled_add_ptr_m(dm.as_mut_ptr(), db.as_ptr(), sc.as_ptr(), 1, n as i32) }, 0);
            assert!(down(&dz, n).iter().all(|v| v.is_finite()));
            assert!(down(&dm, n).iter().all(|v| v.is_finite()));
        }

        // bf16 elementwise and copies
        {
            let n = 1024usize;
            let a = vals(n, 0.5);
            let b = vals(n, 1.7);
            let ab: Vec<u16> = a.iter().map(|v| bf(*v)).collect();
            let bb: Vec<u16> = b.iter().map(|v| bf(*v)).collect();
            let (dab, dbb) = (up(&gpu, &ab), up(&gpu, &bb));
            let dout = scratch::<u16>(&gpu, n);
            let rd = |buf: &crate::gpu::DeviceBuffer<u16>| -> Vec<f32> { down(buf, n).into_iter().map(unbf).collect() };
            let af: Vec<f32> = ab.iter().map(|u| unbf(*u)).collect();
            let bfv: Vec<f32> = bb.iter().map(|u| unbf(*u)).collect();
            assert_eq!(unsafe { laiath_esimd_add_bf16(dab.as_ptr(), dbb.as_ptr(), dout.as_mut_ptr(), n as i32) }, 0);
            let exp: Vec<f32> = af.iter().zip(&bfv).map(|(x, y)| x + y).collect();
            close("esimd_add_bf16", &rd(&dout), &exp, 2e-2);
            assert_eq!(unsafe { laiath_sigmoid_bf16(dab.as_ptr(), dout.as_mut_ptr(), n as i32) }, 0);
            let exp: Vec<f32> = af.iter().map(|x| sig(*x)).collect();
            close("sigmoid_bf16", &rd(&dout), &exp, 2e-2);
            assert_eq!(unsafe { laiath_swiglu_bf16(dab.as_ptr(), dbb.as_ptr(), dout.as_mut_ptr(), n as i32) }, 0);
            let exp: Vec<f32> = af.iter().zip(&bfv).map(|(g, u)| silu_ref(*g) * u).collect();
            close("swiglu_bf16", &rd(&dout), &exp, 2e-2);
            assert_eq!(unsafe { laiath_geglu_bf16(dab.as_ptr(), dbb.as_ptr(), dout.as_mut_ptr(), n as i32) }, 0);
            assert!(rd(&dout).iter().all(|v| v.is_finite()));
            assert_eq!(unsafe { laiath_fa_gate_apply_bf16(dab.as_ptr(), dbb.as_ptr(), dout.as_mut_ptr(), n as i32) }, 0);
            assert!(rd(&dout).iter().all(|v| v.is_finite()));

            let (da, df) = (up(&gpu, &a), scratch::<f32>(&gpu, n));
            assert_eq!(unsafe { laiath_esimd_f32_to_bf16_copy(da.as_ptr(), dout.as_mut_ptr(), n as i32) }, 0);
            close("esimd_f32_to_bf16_copy", &rd(&dout), &a, 1e-2);
            assert_eq!(unsafe { laiath_esimd_bf16_to_f32_copy(dab.as_ptr(), df.as_mut_ptr(), n as i32) }, 0);
            close("esimd_bf16_to_f32_copy", &down(&df, n), &af, 1e-6);
            assert_eq!(unsafe { laiath_bf16_to_f32_copy(dab.as_ptr(), df.as_mut_ptr(), n as i32) }, 0);
            close("bf16_to_f32_copy", &down(&df, n), &af, 1e-6);

            let dacc = up(&gpu, &ab);
            assert_eq!(unsafe { laiath_fused_f32_add_to_bf16(dacc.as_mut_ptr(), up(&gpu, &b).as_ptr(), n as i32) }, 0);
            let exp: Vec<f32> = af.iter().zip(&b).map(|(x, y)| x + y).collect();
            close("fused_f32_add_to_bf16", &rd(&dacc), &exp, 2e-2);

            // bf16 norms, smoke finite
            let w: Vec<f32> = (0..256).map(|i| 1.0 + i as f32 * 0.001).collect();
            let dw = up(&gpu, &w);
            assert_eq!(unsafe { laiath_esimd_rms_norm_bf16(dab.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), 4, 256, 1e-6) }, 0);
            assert!(rd(&dout).iter().all(|v| v.is_finite()));
            assert_eq!(unsafe { laiath_rms_norm_bf16_gdn(dab.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), 4, 256, 1e-6) }, 0);
            assert!(rd(&dout).iter().all(|v| v.is_finite()));
            let dh = up(&gpu, &ab);
            assert_eq!(unsafe { laiath_fused_add_rms_norm_bf16(dh.as_mut_ptr(), dbb.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), 4, 256, 1e-6) }, 0);
            assert!(rd(&dout).iter().all(|v| v.is_finite()));
            let dh2 = up(&gpu, &ab);
            assert_eq!(unsafe { laiath_fused_f32_add_rms_norm_bf16(dh2.as_mut_ptr(), da.as_ptr(), dw.as_ptr(), dout.as_mut_ptr(), 4, 256, 1e-6) }, 0);
            assert!(rd(&dout).iter().all(|v| v.is_finite()));
        }

        // matvec arms: f32 / f32w x bf16 in / bf16 io / batched
        {
            let (nrows, ncols, m) = (16usize, 128usize, 2usize);
            let w = vals(nrows * ncols, 0.3);
            let x = vals(ncols * m, 1.1);
            let (dw, dx) = (up(&gpu, &w), up(&gpu, &x));
            let dd = scratch::<f32>(&gpu, nrows * m);
            assert_eq!(unsafe { laiath_matvec_f32(dw.as_ptr(), dx.as_ptr(), dd.as_mut_ptr(), nrows as i32, ncols as i32) }, 0);
            let exp: Vec<f32> = (0..nrows).map(|r| (0..ncols).map(|c| w[r * ncols + c] * x[c]).sum()).collect();
            close("matvec_f32", &down(&dd, nrows), &exp, 1e-3);
            let db = scratch::<f32>(&gpu, nrows * m);
            assert_eq!(unsafe { laiath_matvec_f32_batched(dw.as_ptr(), dx.as_ptr(), db.as_mut_ptr(), m as i32, nrows as i32, ncols as i32) }, 0);
            let exp: Vec<f32> = (0..m).flat_map(|t| (0..nrows).map(move |r| (t, r))).map(|(t, r)| (0..ncols).map(|c| w[r * ncols + c] * x[t * ncols + c]).sum()).collect();
            close("matvec_f32_batched", &down(&db, nrows * m), &exp, 1e-3);

            let xb: Vec<u16> = x[..ncols].iter().map(|v| bf(*v)).collect();
            let dxb = up(&gpu, &xb);
            let dd2 = scratch::<f32>(&gpu, nrows);
            assert_eq!(unsafe { laiath_matvec_f32w_bf16in(dw.as_ptr(), dxb.as_ptr(), dd2.as_mut_ptr(), nrows as i32, ncols as i32) }, 0);
            let exp: Vec<f32> = (0..nrows).map(|r| (0..ncols).map(|c| w[r * ncols + c] * unbf(xb[c])).sum()).collect();
            close("matvec_f32w_bf16in", &down(&dd2, nrows), &exp, 1e-2);
            let dout = scratch::<u16>(&gpu, nrows * m);
            assert_eq!(unsafe { laiath_matvec_f32w_bf16io(dw.as_ptr(), dxb.as_ptr(), dout.as_mut_ptr(), nrows as i32, ncols as i32) }, 0);
            let got: Vec<f32> = down(&dout, nrows).into_iter().map(unbf).collect();
            close("matvec_f32w_bf16io", &got, &exp, 2e-2);
            let xbm: Vec<u16> = x.iter().map(|v| bf(*v)).collect();
            let dxbm = up(&gpu, &xbm);
            let dout2 = scratch::<u16>(&gpu, nrows * m);
            assert_eq!(unsafe { laiath_matvec_f32w_bf16io_m(dw.as_ptr(), dxbm.as_ptr(), dout2.as_mut_ptr(), nrows as i32, ncols as i32, m as i32) }, 0);
            assert!(down(&dout2, nrows * m).into_iter().all(|u| unbf(u).is_finite()));

            let wb: Vec<u16> = w.iter().map(|v| bf(*v)).collect();
            let dwb = up(&gpu, &wb);
            let dd3 = scratch::<f32>(&gpu, nrows * m);
            assert_eq!(unsafe { laiath_esimd_matvec_bf16(dwb.as_ptr(), dxb.as_ptr(), dd3.as_mut_ptr(), nrows as i32, ncols as i32) }, 0);
            let exp: Vec<f32> = (0..nrows).map(|r| (0..ncols).map(|c| unbf(wb[r * ncols + c]) * unbf(xb[c])).sum()).collect();
            close("esimd_matvec_bf16", &down(&dd3, nrows), &exp, 1e-2);
            assert_eq!(unsafe { laiath_esimd_matvec_bf16_m(dwb.as_ptr(), dxbm.as_ptr(), dd3.as_mut_ptr(), nrows as i32, ncols as i32, m as i32) }, 0);
            assert!(down(&dd3, nrows * m).iter().all(|v| v.is_finite()));
        }

        // argmax / top-k
        {
            let (n, m) = (256usize, 3usize);
            let mut logits = vals(n * m, 0.8);
            let peaks = [17usize, 200, 5];
            for (t, p) in peaks.iter().enumerate() {
                logits[t * n + p] = 100.0;
            }
            let dl = up(&gpu, &logits);
            let dtok = scratch::<i32>(&gpu, 1);
            assert_eq!(unsafe { laiath_argmax_f32(dl.as_ptr(), n as i32, 0, 0, dtok.as_mut_ptr()) }, 0);
            assert_eq!(down(&dtok, 1)[0], peaks[0] as i32, "argmax_f32");
            let dtoks = scratch::<i32>(&gpu, m);
            assert_eq!(unsafe { laiath_argmax_f32_m(dl.as_ptr(), n as i32, 0, 0, dtoks.as_mut_ptr(), m as i32) }, 0);
            assert_eq!(down(&dtoks, m), peaks.iter().map(|p| *p as i32).collect::<Vec<_>>(), "argmax_f32_m");
            let dtoks2 = scratch::<i32>(&gpu, m);
            assert_eq!(unsafe { laiath_argmax_f32_m_sessmask(dl.as_ptr(), n as i32, 0, 0, 1, dtoks2.as_mut_ptr(), m as i32) }, 0);
            assert_eq!(down(&dtoks2, m), peaks.iter().map(|p| *p as i32).collect::<Vec<_>>(), "argmax_f32_m_sessmask");
            let k = 4usize;
            let (dlse, dids, dlg) = (scratch::<f32>(&gpu, m), scratch::<i32>(&gpu, m * k), scratch::<f32>(&gpu, m * k));
            assert_eq!(unsafe { laiath_logprobs_topk_rows(dl.as_ptr(), n as i32, 0, 0, k as i32, dlse.as_mut_ptr(), dids.as_mut_ptr(), dlg.as_mut_ptr(), m as i32) }, 0);
            let ids = down(&dids, m * k);
            for t in 0..m {
                assert_eq!(ids[t * k], peaks[t] as i32, "logprobs_topk_rows top1 row {t}");
            }

            let (nk, kk) = (64usize, 4usize);
            let tl: Vec<f32> = (0..nk * 2).map(|i| (((i % nk) * 37) % 64) as f32 * 0.1).collect();
            let dtl = up(&gpu, &tl);
            let (di, dw) = (scratch::<i32>(&gpu, kk), scratch::<f32>(&gpu, kk));
            assert_eq!(unsafe { laiath_top_k_softmax(dtl.as_ptr(), di.as_mut_ptr(), dw.as_mut_ptr(), nk as i32, kk as i32) }, 0);
            assert!((down(&dw, kk).iter().sum::<f32>() - 1.0).abs() < 1e-3, "top_k_softmax sum");
            // The batched and decode-order router kernels accept only the router shapes: batched n in
            // {144, 192, 256}, decode_order_m n == 256, both k == 8 (element_wise_int4.cpp:1595, element_wise.cpp:2290).
            let (nr, kr) = (256usize, 8usize);
            let tr: Vec<f32> = (0..nr * 2).map(|i| (((i % nr) * 37) % nr) as f32 * 0.01).collect();
            let dtr = up(&gpu, &tr);
            let (dib, dwb) = (scratch::<i32>(&gpu, 2 * kr), scratch::<f32>(&gpu, 2 * kr));
            assert_eq!(unsafe { laiath_top_k_softmax_batched(dtr.as_ptr(), dib.as_mut_ptr(), dwb.as_mut_ptr(), 2, nr as i32, kr as i32) }, 0);
            let wsum = down(&dwb, 2 * kr);
            assert!((wsum[..kr].iter().sum::<f32>() - 1.0).abs() < 1e-3, "top_k_softmax_batched row0 sum");
            assert!((wsum[kr..].iter().sum::<f32>() - 1.0).abs() < 1e-3, "top_k_softmax_batched row1 sum");
            let (dio, dwo) = (scratch::<i32>(&gpu, 2 * kr), scratch::<f32>(&gpu, 2 * kr));
            assert_eq!(unsafe { laiath_top_k_softmax_decode_order_m(dtr.as_ptr(), dio.as_mut_ptr(), dwo.as_mut_ptr(), nr as i32, kr as i32, 2) }, 0);
            assert!(down(&dwo, 2 * kr).iter().all(|v| v.is_finite()));
        }

        // kv_write_pos: dst[pos*stride ..] = src
        {
            let (stride, pos) = (64usize, 2usize);
            let src = vals(stride, 0.2);
            let ds = up(&gpu, &src);
            let dd = scratch::<f32>(&gpu, stride * 4);
            assert_eq!(unsafe { laiath_kv_write_pos(dd.as_mut_ptr(), ds.as_ptr(), pos as i32, stride as i32) }, 0);
            close("kv_write_pos", &down(&dd, stride * 4)[pos * stride..(pos + 1) * stride], &src, 1e-6);
            let db = scratch::<u16>(&gpu, stride * 4);
            assert_eq!(unsafe { laiath_kv_write_pos_bf16_out(db.as_mut_ptr(), ds.as_ptr(), pos as i32, stride as i32) }, 0);
            let got: Vec<f32> = down(&db, stride * 4)[pos * stride..(pos + 1) * stride].iter().map(|u| unbf(*u)).collect();
            close("kv_write_pos_bf16_out", &got, &src, 1e-2);
            let src2 = vals(stride * 2, 0.9);
            let ds2 = up(&gpu, &src2);
            let db2 = scratch::<u16>(&gpu, stride * 4);
            assert_eq!(unsafe { laiath_kv_write_pos_bf16_out_m(db2.as_mut_ptr(), ds2.as_ptr(), 1, stride as i32, 2) }, 0);
            let got: Vec<f32> = down(&db2, stride * 4)[stride..3 * stride].iter().map(|u| unbf(*u)).collect();
            close("kv_write_pos_bf16_out_m", &got, &src2, 1e-2);
        }

        // Smoke (rc == 0, finite output) for GDN / split / dot / conv wrappers; scratch is far larger than any shape used.
        {
            const BIG: usize = 1 << 15;
            let f = |s: f32| up(&gpu, &vals(BIG, s));
            let (a, b, c) = (f(0.1), f(0.2), f(0.3));
            let o1 = scratch::<f32>(&gpu, BIG);
            let o2 = scratch::<f32>(&gpu, BIG);
            let o3 = scratch::<f32>(&gpu, BIG);
            let u16a = up(&gpu, &vec![bf(0.5); BIG]);
            let u16b = scratch::<u16>(&gpu, BIG);
            let u16c = scratch::<u16>(&gpu, BIG);
            let u16d = scratch::<u16>(&gpu, BIG);
            let u16e = scratch::<u16>(&gpu, BIG);
            let (n_qk, n_v, s_k) = (2i32, 4i32, 16i32);
            unsafe {
                assert_eq!(laiath_conv1d_depthwise(a.as_ptr(), b.as_ptr(), o1.as_mut_ptr(), 64, 8, 4), 0);
                assert_eq!(laiath_dot_sigmoid(a.as_ptr(), b.as_ptr(), o1.as_mut_ptr(), 256), 0);
                assert_eq!(laiath_esimd_dot_sigmoid_bf16(a.as_ptr(), u16a.as_ptr(), o2.as_mut_ptr(), 256), 0);
                assert_eq!(laiath_conv1d_decode_silu(a.as_ptr(), b.as_ptr(), c.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), 64), 0);
                assert_eq!(laiath_conv1d_decode_silu_bf16(u16a.as_ptr(), u16a.as_ptr(), c.as_ptr(), u16b.as_mut_ptr(), u16c.as_mut_ptr(), 64), 0);
                assert_eq!(laiath_conv1d_decode_silu_bf16_verify_m(u16a.as_ptr(), u16a.as_ptr(), c.as_ptr(), u16b.as_mut_ptr(), u16c.as_mut_ptr(), u16d.as_mut_ptr(), 64, 2), 0);
                assert_eq!(laiath_qkv_split_expand(a.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), o3.as_mut_ptr(), n_qk, n_v, s_k), 0);
                assert_eq!(laiath_qkv_split_expand_bf16(u16a.as_ptr(), u16b.as_mut_ptr(), u16c.as_mut_ptr(), u16d.as_mut_ptr(), n_qk, n_v, s_k), 0);
                assert_eq!(laiath_qkv_split_expand_bf16_m(u16a.as_ptr(), u16b.as_mut_ptr(), u16c.as_mut_ptr(), u16d.as_mut_ptr(), n_qk, n_v, s_k, 2), 0);
                assert_eq!(laiath_gdn_gate(a.as_ptr(), b.as_ptr(), c.as_ptr(), o1.as_mut_ptr(), 8, 8), 0);
                assert_eq!(laiath_gdn_gate_bf16(u16a.as_ptr(), b.as_ptr(), c.as_ptr(), u16e.as_mut_ptr(), 8, 8), 0);
                assert_eq!(laiath_interleaved_split(a.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), 2, 64), 0);
                assert_eq!(laiath_interleaved_split_qg(a.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), 2, 2, 64), 0);
                assert_eq!(laiath_concat_halves_2h(a.as_ptr(), b.as_ptr(), o3.as_mut_ptr(), 2, 32, 0, 32), 0);
            }
            for (nm, buf) in [("o1", &o1), ("o2", &o2), ("o3", &o3)] {
                assert!(down(buf, 256).iter().all(|v| v.is_finite()), "smoke {nm} finite");
            }
        }
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w2 {
    // WP19a (t180 wave 2): Q4_0-variant wrapper rows (K-quant batched matvec, per-head rms+rope, paged KV read,
    // fused alpha/beta matvec, fused GDN 4-projection).
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: framework-level kernel wrapper test, no workload
    // coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. Run on a GPU with `--test-threads=1`.
    use super::*;
    use crate::elementwise::cov_tests::{bf, close, down, gpu_serial, scratch, unbf, up, vals};
    use crate::gpu::GpuDevice;

    fn gpu_init() -> GpuDevice {
        GpuDevice::init().unwrap_or_else(|e| panic!("wp19a: GPU init failed (cov tests never skip): {e:?}"))
    }

    /// Zero quantised weights give zero rows by construction; output pre-filled with 7.0 proves the write.
    fn zero_k_batched(gpu: &GpuDevice, name: &str, f: unsafe fn(*const u8, *const i32, i64, *const f32, *mut f32, i32, i32, i32) -> i32, block_bytes: usize) {
        let (rows, ncols, n_batch) = (2usize, 256usize, 2usize);
        let stride = rows * (ncols / 256) * block_bytes;
        let w = scratch::<u8>(gpu, 1 << 16);
        let idx = up(gpu, &[0i32, 1]);
        let x = up(gpu, &vals(ncols, 0.3));
        let out = up(gpu, &vec![7.0f32; rows * n_batch]);
        let rc = unsafe { f(w.as_ptr(), idx.as_ptr(), stride as i64, x.as_ptr(), out.as_mut_ptr(), rows as i32, ncols as i32, n_batch as i32) };
        assert_eq!(rc, 0, "{name} rc");
        assert!(down(&out, rows * n_batch).iter().all(|v| *v == 0.0), "{name}: zero weights must give zero rows");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn wp19a_q4_0_dequant_matvec_k_batched_zero_weights() {
        let _g = gpu_serial();
        let gpu = gpu_init();
        zero_k_batched(&gpu, "q4_0 q4_k_batched", laiath_dequant_matvec_q4_k_batched, 144);
        zero_k_batched(&gpu, "q4_0 q5_k_batched", laiath_dequant_matvec_q5_k_batched, 176);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn wp19a_rms_norm_rope_neox_per_head_mrope_bf16_pos0_is_rmsnorm() {
        let _g = gpu_serial();
        let gpu = gpu_init();
        let (nt, nh, hd, nr, eps) = (2usize, 2usize, 256usize, 64usize, 1e-6f32);
        let xf = vals(nt * nh * hd, 0.35);
        let xb: Vec<u16> = xf.iter().map(|v| bf(*v)).collect();
        let w: Vec<f32> = (0..hd).map(|i| 1.0 + (i as f32) * 0.002).collect();
        let (dx, dw, dp, dd) = (up(&gpu, &xb), up(&gpu, &w), up(&gpu, &vec![0i32; 3 * nt]), scratch::<u16>(&gpu, nt * nh * hd));
        let ds = up(&gpu, &[11i32, 11, 10]);
        let rc = unsafe { laiath_rms_norm_rope_neox_per_head_mrope_bf16(dx.as_ptr(), dw.as_ptr(), dp.as_ptr(), ds.as_ptr(), dd.as_mut_ptr(), nt as i32, nh as i32, hd as i32, nr as i32, 10000.0, eps) };
        assert_eq!(rc, 0, "rms_norm_rope_neox_per_head_mrope_bf16 rc");
        // Position 0 is the identity rotation, so the result is the per-head RMSNorm of the bf16 input (same host
        // formula as `run_norm` in the sibling `cov_tests`).
        let mut exp = vec![0.0f32; nt * nh * hd];
        for r in 0..nt * nh {
            let row: Vec<f32> = xb[r * hd..(r + 1) * hd].iter().map(|u| unbf(*u)).collect();
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / hd as f32 + eps).sqrt();
            for c in 0..hd {
                exp[r * hd + c] = row[c] * inv * w[c];
            }
        }
        let got: Vec<f32> = down(&dd, nt * nh * hd).into_iter().map(unbf).collect();
        close("rms_norm_rope_neox_per_head_mrope_bf16", &got, &exp, 2e-2);
        // Only head_dim=256 / n_rot=64 is supported: other shapes return -1.
        let rc_bad = unsafe { laiath_rms_norm_rope_neox_per_head_mrope_bf16(dx.as_ptr(), dw.as_ptr(), dp.as_ptr(), ds.as_ptr(), dd.as_mut_ptr(), nt as i32, nh as i32, 128, nr as i32, 10000.0, eps) };
        assert_eq!(rc_bad, -1, "unsupported head_dim rc");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn wp19a_kv_read_paged_to_htd_bf16_gathers_pages() {
        let _g = gpu_serial();
        let gpu = gpu_init();
        let (rank, n_blocks, page, seq_k, n_kv, hd) = (1usize, 3usize, 4usize, 6usize, 2usize, 8usize);
        let kv_stride = n_kv * hd;
        let pool: Vec<u16> = (0..2 * n_blocks * page * kv_stride).map(|i| i as u16).collect();
        let table = [2i32, 0];
        let (dp, dt, dd) = (up(&gpu, &pool), up(&gpu, &table), scratch::<u16>(&gpu, n_kv * seq_k * hd));
        let rc = unsafe { laiath_kv_read_paged_to_htd_bf16(dp.as_ptr(), dt.as_ptr(), rank as i32, n_blocks as i32, page as i32, seq_k as i32, n_kv as i32, hd as i32, dd.as_mut_ptr()) };
        assert_eq!(rc, 0, "kv_read_paged_to_htd_bf16 rc");
        // Formula documented at sycl/element_wise_int4.cpp (laiath_kv_read_paged_to_htd_bf16).
        let mut exp = vec![0u16; n_kv * seq_k * hd];
        for kv in 0..n_kv {
            for t in 0..seq_k {
                let row = (rank * n_blocks + table[t / page] as usize) * page + t % page;
                for d in 0..hd {
                    exp[(kv * seq_k + t) * hd + d] = pool[row * kv_stride + kv * hd + d];
                }
            }
        }
        assert_eq!(down(&dd, exp.len()), exp, "paged gather");
        // Empty range is a no-op success; a zero page size is rejected (-2).
        assert_eq!(unsafe { laiath_kv_read_paged_to_htd_bf16(dp.as_ptr(), dt.as_ptr(), 0, 1, 4, 0, n_kv as i32, hd as i32, dd.as_mut_ptr()) }, 0);
        assert_eq!(unsafe { laiath_kv_read_paged_to_htd_bf16(dp.as_ptr(), dt.as_ptr(), 0, 1, 0, 4, n_kv as i32, hd as i32, dd.as_mut_ptr()) }, -2);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn wp19a_fused_gdn_4proj_q4_0_bf16_zero_weights() {
        let _g = gpu_serial();
        let gpu = gpu_init();
        let (ncols, rows) = (512usize, [4usize, 3, 2, 2]);
        let sc: Vec<_> = rows.iter().map(|_| scratch::<u8>(&gpu, 1 << 12)).collect();
        let qs: Vec<_> = rows.iter().map(|_| scratch::<u8>(&gpu, 1 << 14)).collect();
        let outs: Vec<_> = rows.iter().map(|r| up(&gpu, &vec![bf(7.0); *r])).collect();
        let input = up(&gpu, &vals(ncols, 0.5).iter().map(|v| bf(*v)).collect::<Vec<u16>>());
        let rc = unsafe {
            laiath_fused_gdn_4proj_q4_0_bf16(
                sc[0].as_ptr(), qs[0].as_ptr(), rows[0] as i32, outs[0].as_mut_ptr(),
                sc[1].as_ptr(), qs[1].as_ptr(), rows[1] as i32, outs[1].as_mut_ptr(),
                sc[2].as_ptr(), qs[2].as_ptr(), rows[2] as i32, outs[2].as_mut_ptr(),
                sc[3].as_ptr(), qs[3].as_ptr(), rows[3] as i32, outs[3].as_mut_ptr(),
                input.as_ptr(), ncols as i32,
            )
        };
        assert_eq!(rc, 0, "fused_gdn_4proj rc");
        // Zero fp16 scales: every projection row is exactly 0 (bf16 0x0000), overwriting the 7.0 fill.
        for (i, r) in rows.iter().enumerate() {
            assert!(down(&outs[i], *r).iter().all(|v| *v == 0), "projection {i} zero rows");
        }
        // ncols not a multiple of 512 is rejected (-1).
        let rc_bad = unsafe {
            laiath_fused_gdn_4proj_q4_0_bf16(
                sc[0].as_ptr(), qs[0].as_ptr(), 1, outs[0].as_mut_ptr(), sc[1].as_ptr(), qs[1].as_ptr(), 1, outs[1].as_mut_ptr(),
                sc[2].as_ptr(), qs[2].as_ptr(), 1, outs[2].as_mut_ptr(), sc[3].as_ptr(), qs[3].as_ptr(), 1, outs[3].as_mut_ptr(),
                input.as_ptr(), 100,
            )
        };
        assert_eq!(rc_bad, -1, "unsupported ncols rc");
    }
}
