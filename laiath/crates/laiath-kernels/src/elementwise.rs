// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for element-wise SYCL kernels.
// @laiath-trace-BEGIN (auto-generated; regenerate by parsing extern "C" blocks and generating mod raw + timing wrappers)
#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_rms_norm(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        pub fn laiath_silu(x: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_add(a: *const f32, b: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_mul(a: *const f32, b: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_swiglu(gate: *const f32, up: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_softmax(x: *const f32, dst: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_rope_neox(x: *const f32, dst: *mut f32, positions: *const i32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32) -> i32;
        /// M-RoPE (Qwen3.5/3.6-VL): 3-axis (temporal/height/width) NeoX RoPE.
        ///
        /// `positions` is `[3 * n_tokens]` i32, row-major by axis:
        /// `positions[axis*n_tokens + t]` (axis 0=T, 1=H, 2=W).
        /// `mrope_section` is `[3]` i32 = `{n_T_slots, n_H_slots, n_W_slots}`,
        /// summing to `n_rot/2`. The kernel derives the per-slot axis
        /// assignment internally via a running-budget walk (see
        /// `mrope_axis_of_slot` in element_wise.cpp), matching the host-side
        /// `axis_of_slot` port in
        /// `laiath-engine-base::model::forward::qwen::mrope`.
        ///
        /// Rotation math (pairing `(i, i+n_rot/2)`, freq formula) is
        /// otherwise identical to `laiath_rope_neox`.
        pub fn laiath_rope_neox_mrope(x: *const f32, dst: *mut f32, positions: *const i32, mrope_section: *const i32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32) -> i32;
        /// Gemma 4 proportional NeoX RoPE.
        ///
        /// Differences from `laiath_rope_neox`:
        ///   - Pair partner offset is `head_dim/2` (not `n_rot/2`).
        ///   - Frequency exponent denominator is `head_dim` (not `n_rot`).
        ///   - For dim_pair `i in [n_rot/2, head_dim/2)`: identity rotation
        ///     (cos=1, sin=0). For `i in [0, n_rot/2)`: real rotation.
        ///
        /// Used by Gemma 4 26B-A4B FA layers (head_dim=512, n_rot=128
        /// = head_dim/4 from `partial_rotary_factor=0.25`). Matches vLLM
        /// `Gemma4RotaryEmbedding`.
        ///
        /// SWA layers (full rotation) keep using `laiath_rope_neox`.
        pub fn laiath_rope_neox_proportional(x: *const f32, dst: *mut f32, positions: *const i32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32) -> i32;
        /// NeoX RoPE with explicit position offset (asymmetric Q/K ranges).
        ///
        /// Rotates each token `t`'s features using position `pos_offset + t`.
        /// The existing `laiath_rope_neox` with an identity `positions`
        /// array is equivalent to `pos_offset = 0`. For DFlash Q, caller
        /// passes `pos_offset = ctx_len` so Q's positions are
        /// `[ctx_len .. ctx_len + q_len)`.
        ///
        /// * `x`, `dst`: `[n_tokens * n_heads, head_dim]` F32
        pub fn laiath_rope_neox_asymmetric(x: *const f32, dst: *mut f32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32, pos_offset: i32) -> i32;
        /// NeoX RoPE with an explicit position offset AND a caller-supplied
        /// per-dimension inverse-frequency table (YaRN and friends).
        ///
        /// Identical to `laiath_rope_neox_asymmetric` except:
        ///   - `freq = pos * inv_freq[i]` replaces
        ///     `freq = pos * theta_base^(-2i/n_rot)`.
        ///   - `cos`/`sin` are multiplied by `out_scale` (HF YaRN's
        ///     `attention_scaling` / `mscale`, an amplitude that cannot be
        ///     folded into `inv_freq`). Pass `1.0` when unused.
        ///
        /// * `inv_freq`: **device** pointer, `[n_rot/2]` F32.
        /// * Dims `[n_rot .. head_dim)` pass through unscaled.
        pub fn laiath_rope_neox_asymmetric_invfreq(x: *const f32, dst: *mut f32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, inv_freq: *const f32, pos_offset: i32, out_scale: f32) -> i32;
        pub fn laiath_sigmoid(x: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_esimd_add(a: *const f32, b: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_esimd_mul(a: *const f32, b: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_esimd_silu(x: *const f32, dst: *mut f32, n: i32) -> i32;
        pub fn laiath_esimd_sigmoid(x: *const f32, dst: *mut f32, n: i32) -> i32;
        /// Row-invariant sigmoid over `[rows x width]`: row r is bitwise equal
        /// to `laiath_esimd_sigmoid(x + r*width, dst + r*width, width)`.
        pub fn laiath_esimd_sigmoid_rows(x: *const f32, dst: *mut f32, rows: i32, width: i32) -> i32;
        pub fn laiath_esimd_swiglu(gate: *const f32, up: *const f32, dst: *mut f32, n: i32) -> i32;
        /// `dst[i] = gate[i] * gelu_tanh(up[i])` where
        /// `gelu_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
        /// (PyTorch `gelu(approximate="tanh")`). Used by Gemma 4 dense MLP
        /// and per-expert MoE FFNs.
        pub fn laiath_esimd_geglu(gate: *const f32, up: *const f32, dst: *mut f32, n: i32) -> i32;
        /// In-place: `dst[i] = softcap * tanh(dst[i] / softcap)`. Used by
        /// Gemma 4's final-logit softcap (softcap = 30.0 in 26B-A4B).
        pub fn laiath_esimd_logit_softcap(dst: *mut f32, softcap: f32, n: i32) -> i32;
        /// In-place scalar multiply: `dst[i] *= s`. Used by Gemma 4's
        /// per-layer learned scalar at end of each layer.
        pub fn laiath_esimd_mul_scalar(dst: *mut f32, s: f32, n: i32) -> i32;
        pub fn laiath_esimd_rms_norm(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// Multi-thread RMSNorm (f32 in/out). Same math as `laiath_esimd_rms_norm`
        /// but one workgroup per row with T threads reducing via SLM. Drop-in for
        /// any `ncols > 0` / `nrows >= 1`; fixes the decode `nrows=1` single-thread
        /// reduction anti-pattern.
        pub fn laiath_esimd_rms_norm_mt(x: *const f32, weight: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// Fused residual-add + RMSNorm (f32 in/out): one launch for
        ///   hidden[i] += addend[i] (stored back);
        ///   normed[i] = hidden[i] * rms_inv * weight[i].
        /// Bit-identical to `laiath_esimd_add(hidden, addend, hidden)` then
        /// `laiath_esimd_rms_norm_mt(hidden, weight, normed)`. `normed` may
        /// alias `hidden` (in-place fuse site).
        pub fn laiath_esimd_fused_add_rms_norm_f32(hidden: *mut f32, addend: *const f32, weight: *const f32, normed: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        pub fn laiath_apply_token_bitmask(logits: *mut f32, mask_bits: *const u32, vocab_size: i32, n_positions: i32) -> i32;
        pub fn laiath_esimd_apply_token_bitmask(logits: *mut f32, mask_bits: *const u32, vocab_size: i32, n_positions: i32) -> i32;
        pub fn laiath_conv1d_depthwise(input: *const f32, weight: *const f32, output: *mut f32, channels: i32, seq_len: i32, kernel_size: i32) -> i32;
        /// P2.1-b-tail: depthwise conv1d with pre-session history.
        /// `conv_states`: `[channels, kernel_size-1]` f32. When
        /// `has_initial_state != 0`, left-out-of-bounds input taps read
        /// from `conv_states` instead of zero. Post-pass writes the last
        /// `kernel_size-1` columns of `input` back into `conv_states`
        /// so the next call resumes from them. Requires `seq_len >=
        /// kernel_size-1`. Returns -2 if not.
        pub fn laiath_conv1d_depthwise_with_state(
            input: *const f32, weight: *const f32, output: *mut f32,
            channels: i32, seq_len: i32, kernel_size: i32,
            conv_states: *mut f32, has_initial_state: i32,
        ) -> i32;
        /// Pack the last `conv_pad` columns of `[channels, seq_len]` (channels-first)
        /// into a contiguous `[channels, conv_pad]` buffer, left-padding with zeros
        /// when `seq_len < conv_pad`. Used by prefill to save GDN conv1d state
        /// without round-tripping the full qkv_conv slab (215 MB → 96 KB at seq=26K).
        pub fn laiath_gdn_save_conv_state(src: *const f32, dst: *mut f32, channels: i32, seq_len: i32, conv_pad: i32) -> i32;
        /// bf16-input variant of `laiath_gdn_save_conv_state`. `src` is bf16
        /// (`u16`) channels-first `[channels, seq_len]`; `dst` stays f32
        /// `[channels, conv_pad]`. Each loaded bf16 element is widened to f32.
        /// Lets the bf16 prefill conv-chain seed decode without reconstructing
        /// the full `seq_len * qkv_dim` slab to f32 just to read `conv_pad` cols.
        pub fn laiath_gdn_save_conv_state_bf16(src: *const u16, dst: *mut f32, channels: i32, seq_len: i32, conv_pad: i32) -> i32;
        /// Transpose [seq, qkv_dim] -> [qkv_dim, seq] (f32). Keeps GDN prefill
        /// on-GPU instead of round-tripping through a host f32 transpose loop.
        pub fn laiath_transpose_seq_chfirst_f32(src: *const f32, dst: *mut f32, seq: i32, qkv_dim: i32) -> i32;
        /// Batched QKV split + 16->32 head expansion for GDN prefill (seq > 1).
        /// Replaces the CPU split+expand + 3× H->D in the legacy prefill path.
        pub fn laiath_qkv_split_expand_seq(src: *const f32, q_exp: *mut f32, k_exp: *mut f32, v_out: *mut f32, seq: i32, n_qk: i32, n_v: i32, s_k: i32) -> i32;
        /// Per-head interleaved [Q, Gate] split into compact Q + Gate buffers.
        /// Source layout: [seq, n_heads * head_dim * 2] with [Q_h, Gate_h]
        /// concatenated per head. Replaces FA's pre-attention CPU shuffle
        /// (D2H qg + host loop + 2× H2D) with a direct USM kernel dispatch.
        pub fn laiath_interleaved_split_qg(src: *const f32, q_out: *mut f32, gate_out: *mut f32, seq: i32, n_heads: i32, head_dim: i32) -> i32;
        /// ESIMD SLM-tiled transpose: [seq, qkv_dim] -> [qkv_dim, seq] (f32).
        /// Drop-in faster variant of laiath_transpose_seq_chfirst_f32.
        pub fn laiath_esimd_transpose_seq_chfirst_f32(src: *const f32, dst: *mut f32, seq: i32, qkv_dim: i32) -> i32;
        /// ESIMD block_load+scatter variant of laiath_qkv_split_expand_seq.
        pub fn laiath_esimd_qkv_split_expand_seq(src: *const f32, q_exp: *mut f32, k_exp: *mut f32, v_out: *mut f32, seq: i32, n_qk: i32, n_v: i32, s_k: i32) -> i32;
        /// ESIMD v2: SLM-tiled transpose variant, fully coalesced dst side.
        pub fn laiath_esimd_qkv_split_expand_seq_v2(src: *const f32, q_exp: *mut f32, k_exp: *mut f32, v_out: *mut f32, seq: i32, n_qk: i32, n_v: i32, s_k: i32) -> i32;
        /// Fused f32 prefill prep: conv1d(k=4) + SiLU + Q/K/V split/expand from seq-major qkv,
        /// bit-exact with transpose -> conv1d -> silu -> split_v2. conv_state [qkv_dim,3] is
        /// read as history when has_state != 0 and always replaced. Returns 1 on an
        /// unsupported shape (caller falls back to the chain).
        pub fn laiath_esimd_gdn_prep_f32(qkv: *const f32, conv_w: *const f32, conv_state: *mut f32, has_state: i32, q_exp: *mut f32, k_exp: *mut f32, v_out: *mut f32, seq: i32, qkv_dim: i32, n_qk: i32, n_v: i32, s_k: i32, kernel_size: i32) -> i32;
        // --- PREFILL (seq>1) bf16 conv-chain: bf16 I/O mirrors of the f32 kernels above ---
        /// bf16 seq-major transpose [seq, qkv_dim] -> [qkv_dim, seq].
        pub fn laiath_esimd_transpose_seq_chfirst_bf16(src: *const u16, dst: *mut u16, seq: i32, qkv_dim: i32) -> i32;
        /// bf16 depthwise causal conv1d over [qkv_dim, seq] with optional bf16
        /// conv-history. conv_states=null => zero left-pad + no writeback.
        pub fn laiath_conv1d_depthwise_bf16(input: *const u16, weight: *const f32, output: *mut u16, channels: i32, seq_len: i32, kernel_size: i32, conv_states: *mut u16, has_initial_state: i32) -> i32;
        /// bf16 in-place SiLU over a flat buffer.
        pub fn laiath_esimd_silu_bf16(x: *const u16, dst: *mut u16, n: i32) -> i32;
        /// bf16 seq-major qkv split + GQA expand: [qkv_dim, seq] -> [seq, n_v, s_k].
        pub fn laiath_esimd_qkv_split_expand_seq_bf16(src: *const u16, q_exp: *mut u16, k_exp: *mut u16, v_out: *mut u16, seq: i32, n_qk: i32, n_v: i32, s_k: i32) -> i32;
        /// v1 (scatter-based) bf16 qkv split + GQA expand; fallback path used by
        /// laiath_esimd_qkv_split_expand_seq_bf16 for non-divisible n_v/n_qk.
        pub fn laiath_esimd_qkv_split_expand_seq_bf16_v1(src: *const u16, q_exp: *mut u16, k_exp: *mut u16, v_out: *mut u16, seq: i32, n_qk: i32, n_v: i32, s_k: i32) -> i32;
        pub fn laiath_matvec_f32(weight: *const f32, input: *const f32, output: *mut f32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_top_k_softmax(logits: *const f32, indices: *mut i32, weights: *mut f32, n: i32, k: i32) -> i32;
        /// RT2 (task 12-11-qwen38-flash-iq2-mtp): ESIMD `laiath_matvec_f32_batched`, bit-equal output.
        pub fn laiath_matvec_f32_batched_rt2(weight: *const f32, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32;
        /// RT2: m rows of top-k + softmax (row stride `stride`), row r bit-equal to `laiath_top_k_softmax`.
        pub fn laiath_top_k_softmax_rows(logits: *const f32, stride: i32, indices: *mut i32, weights: *mut f32, n: i32, k: i32, m: i32) -> i32;
        /// Element-wise F32 → BF16 (round-to-nearest-even). `dst` receives u16
        /// bit patterns matching the safetensors BF16 layout.
        pub fn laiath_f32_to_bf16(src: *const f32, dst: *mut u16, n: i32) -> i32;
        /// Strided F32 → BF16 (RNE) with optional n_avg-stream mean
        /// (DFlash2 capture, one launch per layer). Row stride 0 = contiguous.
        pub fn laiath_f32_to_bf16_strided(src: *const f32, src_row_stride: i32, dst: *mut u16, dst_row_stride: i32, row_len: i32, rows: i32, n_avg: i32) -> i32;
        /// DFlash2 GroupedDynamicCausalConv, BF16 in / BF16 out ("prepare"
        /// phase). Device replacement for the host `grouped_dynamic_convolve`
        /// (ADR-009 A16 / ADR-010 §2.2):
        ///
        /// `out[t,c] = sum_{o<kernel_size, o<=t} (base[phase,o,c] + dyn[t,phase,o,c/group_size]) * h[t-o,c]`
        ///
        /// with `h[t<0] = 0`. Takes the FULL 2-phase `dyn`
        /// `[q_len, 2, kernel_size, groups]` and `base` `[2, kernel_size,
        /// hidden]` buffers and slices both with `phase` (0 = prepare,
        /// 1 = finish). `base` is **f32**, matching the shipped host code.
        ///
        /// `out_bf16` MUST NOT alias `h_bf16` — work-items read `h[t-1,c]`.
        /// Output rounding is round-to-nearest-even, bit-identical to
        /// `laiath_f32_to_bf16`; accumulation is f32 with FP contraction
        /// disabled so the result is bit-exact vs the host oracle.
        pub fn laiath_dflash2_grouped_dyn_conv_bf16(h_bf16: *const core::ffi::c_void, dyn_kernel: *const f32, base: *const f32, out_bf16: *mut core::ffi::c_void, q_len: i32, hidden: i32, group_size: i32, kernel_size: i32, phase: i32) -> i32;
        /// F32 in / F32 out sibling of `laiath_dflash2_grouped_dyn_conv_bf16`
        /// (the "finish" phase). Same formula, layouts and aliasing rule.
        pub fn laiath_dflash2_grouped_dyn_conv_f32(h: *const f32, dyn_kernel: *const f32, base: *const f32, out: *mut f32, q_len: i32, hidden: i32, group_size: i32, kernel_size: i32, phase: i32) -> i32;
        /// Inkling2 stateful short causal conv (KD3), f32 in / f32 out.
        ///
        /// `out[t,c] = (x[t,c] + conv[t,c]) / sqrt(m*K + 1)`, with
        /// `conv = sum_j w[c*K+j] * xx(t-(K-1)+j)` (+ for dynamic mode
        /// `sum_lag dyn[t, c/(C/H), lag] * xx(t-lag)`), `xx(<0)` read from
        /// `state[(K-1+t)*state_row_stride + c]`; m = 1 static (`dyn` null),
        /// 2 dynamic. Writes the last K-1 rows of `[state | x]` back to
        /// `state` (row 0 oldest). `K` must be 4. `out` MUST NOT alias `x`.
        /// Layouts: x/out `[n_tokens, channels]`, w `[channels, 4]`,
        /// dyn `[n_tokens, n_heads, 4]`. Deterministic, bit-identical across
        /// any split of the token range into calls.
        pub fn laiath_inkling2_short_conv_f32(x: *const f32, w: *const f32, dyn_taps: *const f32, state: *mut f32, state_row_stride: i32, out: *mut f32, n_tokens: i32, channels: i32, n_heads: i32, kernel_size: i32) -> i32;
        /// `laiath_inkling2_short_conv_f32` plus the history output `hist`
        /// (`[K-1 + n_tokens]` rows, stride `state_row_stride`, same addressing
        /// as `state`): row r = `xx(r - (K-1))` (rows 0..K-2 the state before
        /// the call, then x). Null `hist` = the plain entry. Non-null needs
        /// `n_tokens <= 8`, else -2. `hist` MUST NOT alias state, x or out.
        pub fn laiath_inkling2_short_conv_hist_f32(x: *const f32, w: *const f32, dyn_taps: *const f32, state: *mut f32, state_row_stride: i32, out: *mut f32, n_tokens: i32, channels: i32, n_heads: i32, kernel_size: i32, hist: *mut f32) -> i32;
        /// Inkling2 per-head L2 clip (KD6). See the safe-side doc on
        /// `laiath_inkling2_l2clip_scale_f32`.
        pub fn laiath_inkling2_l2clip_scale_f32(x: *const f32, out: *mut f32, scale: *const f32, tau: *const f32, threshold: f32, n_tokens: i32, n_heads: i32, dim: i32) -> i32;
        /// S4 perf r4 (F4). See the safe-side doc on `laiath_inkling2_l2clip_scale_f32_bf16out`.
        pub fn laiath_inkling2_l2clip_scale_f32_bf16out(x: *const f32, out: *mut u16, scale: *const f32, tau: *const f32, threshold: f32, n_tokens: i32, n_heads: i32, dim: i32) -> i32;
        /// S4 perf r4 (F1). See the safe-side doc on `laiath_softmax_cols_scaled`.
        pub fn laiath_softmax_cols_scaled(src: *const f32, dst: *mut f32, m: i32, ns: i32, scale: f32) -> i32;
        /// S4 perf r4 (F2). See the safe-side doc on `laiath_esimd_rms_norm_mt_pair_ld`.
        pub fn laiath_esimd_rms_norm_mt_pair_ld(x0: *const f32, x1: *const f32, weight: *const f32, dst: *mut f32, m: i32, ncols: i32, eps: f32, dst_ld: i32) -> i32;
        /// Inkling2 MessageGate combine (S4 perf r2 K1). See the safe-side doc on
        /// `laiath_inkling2_message_gate_combine_f32`.
        pub fn laiath_inkling2_message_gate_combine_f32(gf: *const f32, gg: *const f32, h: *const f32, msg: *const f32, out: *mut f32, n: i32) -> i32;
        /// Fused causal-mask + scale + softmax → BF16 for GQA attention scores.
        ///
        /// `scores` layout is `[n_heads, q_len, kv_len]` row-major. For row r =
        /// h*q_len + qi, columns j > start_pos + qi are masked to -inf before
        /// the softmax (causal). `scale` is applied before masking. Output is
        /// BF16 — the pre-#83 F32-output sibling was removed once the cast got
        /// fused here. Round-to-nearest-even bit layout matches
        /// `laiath_f32_to_bf16`.
        pub fn laiath_causal_scale_softmax_bf16_out(scores: *const f32, dst: *mut u16, n_heads: i32, q_len: i32, kv_len: i32, start_pos: i32, scale: f32) -> i32;
        /// Fused scale + softmax (NO causal mask) → BF16. Used by the DFlash
        /// draft's non-causal cross-attention. `scores` layout is `[n_heads,
        /// q_len, kv_len]` row-major; softmax runs over the kv_len axis with
        /// every column participating.
        pub fn laiath_scale_softmax_bf16_out(scores: *const f32, dst: *mut u16, n_heads: i32, q_len: i32, kv_len: i32, scale: f32) -> i32;
        /// BF16-output sibling of `laiath_esimd_rms_norm`. Writes the
        /// normalized row directly as BF16, eliminating the separate
        /// F32→BF16 cast that sits between every RMSNorm and the following
        /// BF16 matmul. Drops 3 kernel launches per dense / dflash layer.
        ///
        /// **Requires `ncols` to be even** — the BF16 block store's per-row
        /// base pointer is `dst + row * ncols`, which must be at least
        /// 4-byte aligned for the 64-wide u16 block_store. All production
        /// call sites use hidden (4096), head_dim (128), or intermediate
        /// (12288), which satisfy this.
        pub fn laiath_esimd_rms_norm_bf16_out(x: *const f32, weight: *const f32, dst: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// Fused residual-add + RMSNorm, f32 hidden in/out -> BF16 normed out.
        /// One launch for the pre-fuse pair
        ///   `laiath_esimd_add(hidden, addend, hidden)` THEN
        ///   `laiath_esimd_rms_norm_bf16_out(hidden, weight, normed)`.
        ///
        /// `hidden` keeps the f32 residual stream (post-add value stored back,
        /// bit-identical to the separate add); `normed` is the BF16 activation
        /// the downstream `quant_matvec_bf16in_*` / oneDNN BF16 GEMV consumes.
        /// `normed` NEVER aliases `hidden` (different dtypes).
        ///
        /// **NOT bit-identical** to the pre-fuse pair: `sq_sum` is reduced
        /// round-robin across T=8 threads + SLM tree-reduce instead of
        /// serially on one thread, so `rms_inv` may differ by ~1 ULP and the
        /// BF16 narrowing may flip the last mantissa bit (<= 1 BF16 ULP).
        /// See `tests/fused_add_rms_norm_f32_bf16out_parity.rs`.
        ///
        /// **Requires `ncols` to be even**, same as
        /// `laiath_esimd_rms_norm_bf16_out`.
        pub fn laiath_esimd_fused_add_rms_norm_f32_bf16out(hidden: *mut f32, addend: *const f32, weight: *const f32, normed: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32;
        /// BF16-output sibling of `laiath_esimd_swiglu`. Writes the SwiGLU
        /// activation directly as BF16 — drops the cast between SwiGLU and
        /// the down_proj matmul on every MLP layer.
        pub fn laiath_esimd_swiglu_bf16_out(gate: *const f32, up: *const f32, dst: *mut u16, n: i32) -> i32;
        /// F32 `[T, H, D]` → BF16 `[H, T, D]` (transpose + cast).
        ///
        /// `dst_head_stride_elems` is the per-head stride at the destination,
        /// in element count (bf16 = 1 elem = 2 bytes). For a fresh scratch
        /// destination this is `T * D`; for a KV cache write at position `pos`
        /// where the cache is `[H, max_ctx, D]`, caller passes `max_ctx * D`
        /// and points `dst` at `cache + pos * D` so head slabs stay contiguous.
        pub fn laiath_f32_to_bf16_transpose_thd_to_htd(src: *const f32, dst: *mut u16, t: i32, h: i32, d: i32, dst_head_stride_elems: i32) -> i32;
        /// F32 `[H, T, D]` → BF16 `[T, H*D]` (inverse transpose + cast).
        ///
        /// Used on attention output before the o_proj matmul.
        pub fn laiath_f32_to_bf16_transpose_htd_to_thd(src: *const f32, dst: *mut u16, h: i32, t: i32, d: i32) -> i32;
        /// F32 `[H, T, D]` → F32 `[T, H, D]` (pure layout transpose).
        ///
        /// Used by Gemma 4 FA HD=512 prefill: oneDNN BMM2 emits attn_out as
        /// `[n_heads, q_len, head_dim]` f32, but o_proj expects `[seq, hidden]`
        /// = `[T, H, D]` f32 (same flat memory as `[seq, n_heads*head_dim]`).
        pub fn laiath_transpose_htd_to_thd_f32(src: *const f32, dst: *mut f32, h: i32, t: i32, d: i32) -> i32;
        /// GQA expansion on BF16 KV cache: copy each src head n_dst/n_src times.
        ///
        /// Both input and output are head-major `[heads, T, D]`. `src_head_stride_
        /// elems` is the per-head stride in the source (= `max_ctx * head_dim`
        /// for a KV cache read where only `T` tokens are live).
        pub fn laiath_repeat_kv_bf16(src: *const u16, dst: *mut u16, n_src_heads: i32, n_dst_heads: i32, t: i32, d: i32, src_head_stride_elems: i32) -> i32;
        /// Embedding lookup from BF16 table with on-the-fly BF16→F32 decode.
        ///
        /// `embed` is `[vocab, hidden]` BF16; `input_ids` is `[seq_len]` int32 on
        /// GPU; output is `[seq_len, hidden]` F32.
        pub fn laiath_embed_bf16_to_f32(embed: *const u16, input_ids: *const i32, out: *mut f32, seq_len: i32, hidden: i32, vocab: i32) -> i32;
        pub fn laiath_scaled_add(dst: *mut f32, src: *const f32, scale: f32, n: i32) -> i32;
        pub fn laiath_zero(dst: *mut f32, n: i32) -> i32;
        pub fn laiath_q5k_blocks_to_f32(packed: *const u8, out: *mut f32, nblocks: i32) -> i32;
        pub fn laiath_dot_sigmoid(weight: *const f32, input: *const f32, output: *mut f32, n: i32) -> i32;
        pub fn laiath_scaled_add_ptr(dst: *mut f32, src: *const f32, scale_ptr: *const f32, n: i32) -> i32;
        /// `m >= 0`: `dst[t*n+i] += scale_vec[t] * src[t*n+i]`. KD-10 sentinel `m < 0` (rows = -m):
        /// `dst[i] = sum_{t<rows} scale_vec[t] * src[t*n+i]` (overwrite, one launch), bit-equal to
        /// `laiath_zero` + rows sequential `laiath_scaled_add_ptr`. Use `laiath_weighted_sum_rows`.
        /// `top_k_softmax`: rc -4 for k < 1 or k > 16 (KD-11, LAIATH_TOPK_K_MAX).
        pub fn laiath_scaled_add_ptr_m(dst: *mut f32, src: *const f32, scale_vec: *const f32, m: i32, n: i32) -> i32;
        pub fn laiath_dequant_matvec_q4_k_batched(weight_base: *const u8, expert_indices: *const i32, expert_stride: i64, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32;
        pub fn laiath_dequant_matvec_q5_k_batched(weight_base: *const u8, expert_indices: *const i32, expert_stride: i64, input: *const f32, output: *mut f32, rows_per_batch: i32, ncols: i32, n_batch: i32) -> i32;
        pub fn laiath_conv1d_decode_silu(state: *const f32, input: *const f32, weight: *const f32, output: *mut f32, new_state: *mut f32, channels: i32) -> i32;
        pub fn laiath_qkv_split_expand(qkv: *const f32, q_exp: *mut f32, k_exp: *mut f32, v: *mut f32, n_qk_heads: i32, n_v_heads: i32, s_k: i32) -> i32;
        pub fn laiath_gdn_gate(alpha: *const f32, ssm_a: *const f32, dt_bias: *const f32, gate: *mut f32, total: i32, n_heads: i32) -> i32;
        pub fn laiath_interleaved_split(qg: *const f32, q: *mut f32, gate: *mut f32, n_heads: i32, head_dim: i32) -> i32;
        pub fn laiath_interleaved_split_bf16(qg: *const u16, q: *mut u16, gate: *mut u16, n_heads: i32, head_dim: i32) -> i32;
        pub fn laiath_kv_write_pos(dst: *mut f32, src: *const f32, pos: i32, stride: i32) -> i32;
        pub fn laiath_moe_fused(gate_exps: *const u8, up_exps: *const u8, down_exps: *const u8, gate_shexp: *const u8, up_shexp: *const u8, down_shexp: *const u8, gate_inp_shexp: *const f32, input: *const f32, accum: *mut f32, expert_indices: *const i32, expert_weights: *const f32, n_used: i32, intermediate: i32, hidden_size: i32, shared_intermediate: i32, gate_exp_bytes: i64, up_exp_bytes: i64, down_exp_bytes: i64, s_gate: *mut f32, s_up: *mut f32, s_act: *mut f32, s_down: *mut f32, s_sg: *mut f32, s_su: *mut f32, s_sa: *mut f32, s_sd: *mut f32, s_scalar: *mut f32, down_dtype: i32, shexp_dtype: i32) -> i32;
        /// Round-71: split fused α+β output [seq_len, 2*n_v_heads] into
        /// α [seq_len, n_v_heads] and β [seq_len, n_v_heads].
        pub fn laiath_split_cols_f32(src: *const f32, dst_a: *mut f32, dst_b: *mut f32, nrows: i32, ncols: i32) -> i32;
        // Qwen3.5/3.6-VL ViT kernels (Phase 4). Design doc: kernel-design-impl,
        // two-pass session 2026-07-20 (base + bf16-out-GEMM addendum). §2-§7 + §A4.
        pub fn laiath_vit_layer_norm(x: *const f32, weight: *const f32, bias: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32;
        pub fn laiath_gelu_erf(x: *const f32, dst: *mut f32, n: i32) -> i32;
        /// 2D vision RoPE fused with `laiath_f32_to_bf16_transpose_thd_to_htd`:
        /// same RoPE math, but casts to bf16 and stores directly to the HTD
        /// (head-major) layout instead of a THD f32 buffer.
        pub fn laiath_vit_rope_2d_cast_htd(x: *const f32, dst: *mut u16, cos: *const f32, sin: *const f32, p: i32, n_heads: i32, head_dim: i32, dst_head_stride_elems: i32) -> i32;
        pub fn laiath_vit_pos_embed_gather_add(hidden: *mut f32, pos_table: *const f32, indices: *const i32, weights: *const f32, p: i32, width: i32, num_pos: i32) -> i32;
        pub fn laiath_add_row_bias(src: *const f32, bias: *const f32, dst: *mut f32, m: i32, n: i32) -> i32;
        pub fn laiath_add_row_bias_bf16in(src_bf16: *const u16, bias: *const f32, dst: *mut f32, m: i32, n: i32) -> i32;
        pub fn laiath_gelu_tanh_bias_bf16(src_bf16: *const u16, bias: *const f32, dst_bf16: *mut u16, m: i32, n: i32) -> i32;
        /// Split concatenated `[p, qkv_dim]` f32 QKV matmul output into three
        /// contiguous `[p, hidden_size]` f32 buffers (Q, K, V). Pure copy, no
        /// math, no cast. `qkv_dim` = 3*hidden_size; column bands: [0,H)=Q,
        /// [H,2H)=K, [2H,3H)=V.
        pub fn laiath_vit_qkv_split_f32(qkv: *const f32, q_out: *mut f32, k_out: *mut f32, v_out: *mut f32, p: i32, hidden_size: i32) -> i32;
    }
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

/// M-RoPE (Qwen3.5/3.6-VL) — 3-axis NeoX RoPE. See raw FFI doc.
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

/// Gemma 4 proportional RoPE — pair offset = head_dim/2, exponent
/// denominator = head_dim, identity for nope_angles. See raw FFI doc.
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

        /// NeoX RoPE with explicit position offset (asymmetric Q/K ranges).
        ///
        /// Rotates each token `t`'s features using position `pos_offset + t`.
        /// The existing `laiath_rope_neox` with an identity `positions`
        /// array is equivalent to `pos_offset = 0`. For DFlash Q, caller
        /// passes `pos_offset = ctx_len` so Q's positions are
        /// `[ctx_len .. ctx_len + q_len)`.
        ///
        /// * `x`, `dst`: `[n_tokens * n_heads, head_dim]` F32
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rope_neox_asymmetric(x: *const f32, dst: *mut f32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32, pos_offset: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rope_neox_asymmetric(x, dst, n_tokens, n_heads, head_dim, n_rot, theta_base, pos_offset) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rope_neox_asymmetric(x, dst, n_tokens, n_heads, head_dim, n_rot, theta_base, pos_offset) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_heads={n_heads} head_dim={head_dim} n_rot={n_rot} theta_base={theta_base} pos_offset={pos_offset}");
    crate::trace::record("laiath_rope_neox_asymmetric", "f32", "f32", &shape, t0, dur);
    rc
}

        /// NeoX RoPE with an explicit position offset AND a caller-supplied
        /// per-dimension inverse-frequency table (YaRN and friends).
        ///
        /// Identical to `laiath_rope_neox_asymmetric` except:
        ///   - `freq = pos * inv_freq[i]` replaces
        ///     `freq = pos * theta_base^(-2i/n_rot)`.
        ///   - `cos`/`sin` are multiplied by `out_scale` (HF YaRN's
        ///     `attention_scaling` / `mscale`). Pass `1.0` when unused.
        ///
        /// * `inv_freq`: **device** pointer, `[n_rot/2]` F32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_rope_neox_asymmetric_invfreq(x: *const f32, dst: *mut f32, n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, inv_freq: *const f32, pos_offset: i32, out_scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_rope_neox_asymmetric_invfreq(x, dst, n_tokens, n_heads, head_dim, n_rot, inv_freq, pos_offset, out_scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_rope_neox_asymmetric_invfreq(x, dst, n_tokens, n_heads, head_dim, n_rot, inv_freq, pos_offset, out_scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_tokens={n_tokens} n_heads={n_heads} head_dim={head_dim} n_rot={n_rot} pos_offset={pos_offset} out_scale={out_scale}");
    crate::trace::record("laiath_rope_neox_asymmetric_invfreq", "f32", "f32", &shape, t0, dur);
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
pub unsafe fn laiath_esimd_sigmoid_rows(x: *const f32, dst: *mut f32, rows: i32, width: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_sigmoid_rows(x, dst, rows, width) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_sigmoid_rows(x, dst, rows, width) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("rows={rows},width={width}");
    crate::trace::record("laiath_esimd_sigmoid_rows", "f32", "f32", &shape, t0, dur);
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
#[allow(non_snake_case)]
pub unsafe fn laiath_esimd_geglu(gate: *const f32, up: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_geglu(gate, up, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_geglu(gate, up, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_geglu", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case)]
pub unsafe fn laiath_esimd_logit_softcap(dst: *mut f32, softcap: f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_logit_softcap(dst, softcap, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_logit_softcap(dst, softcap, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n} softcap={softcap}");
    crate::trace::record("laiath_esimd_logit_softcap", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case)]
pub unsafe fn laiath_esimd_mul_scalar(dst: *mut f32, s: f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_mul_scalar(dst, s, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_mul_scalar(dst, s, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n} s={s}");
    crate::trace::record("laiath_esimd_mul_scalar", "f32", "f32", &shape, t0, dur);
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
pub unsafe fn laiath_apply_token_bitmask(logits: *mut f32, mask_bits: *const u32, vocab_size: i32, n_positions: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_apply_token_bitmask(logits, mask_bits, vocab_size, n_positions) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_apply_token_bitmask(logits, mask_bits, vocab_size, n_positions) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("vocab_size={vocab_size} n_positions={n_positions}");
    crate::trace::record("laiath_apply_token_bitmask", "u32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_apply_token_bitmask(logits: *mut f32, mask_bits: *const u32, vocab_size: i32, n_positions: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_apply_token_bitmask(logits, mask_bits, vocab_size, n_positions) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_apply_token_bitmask(logits, mask_bits, vocab_size, n_positions) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("vocab_size={vocab_size} n_positions={n_positions}");
    crate::trace::record("laiath_esimd_apply_token_bitmask", "u32", "f32", &shape, t0, dur);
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
pub unsafe fn laiath_conv1d_depthwise_with_state(
    input: *const f32, weight: *const f32, output: *mut f32,
    channels: i32, seq_len: i32, kernel_size: i32,
    conv_states: *mut f32, has_initial_state: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_depthwise_with_state(
            input, weight, output, channels, seq_len, kernel_size,
            conv_states, has_initial_state) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_depthwise_with_state(
        input, weight, output, channels, seq_len, kernel_size,
        conv_states, has_initial_state) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("channels={channels} seq_len={seq_len} kernel_size={kernel_size} has_state={has_initial_state}");
    crate::trace::record("laiath_conv1d_depthwise_with_state", "f32", "f32", &shape, t0, dur);
    rc
}

        /// Pack the last `conv_pad` columns of `[channels, seq_len]` (channels-first)
        /// into a contiguous `[channels, conv_pad]` buffer, left-padding with zeros
        /// when `seq_len < conv_pad`. Used by prefill to save GDN conv1d state
        /// without round-tripping the full qkv_conv slab (215 MB → 96 KB at seq=26K).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gdn_save_conv_state(src: *const f32, dst: *mut f32, channels: i32, seq_len: i32, conv_pad: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gdn_save_conv_state(src, dst, channels, seq_len, conv_pad) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gdn_save_conv_state(src, dst, channels, seq_len, conv_pad) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("channels={channels} seq_len={seq_len} conv_pad={conv_pad}");
    crate::trace::record("laiath_gdn_save_conv_state", "f32", "f32", &shape, t0, dur);
    rc
}

        /// bf16-input variant of `laiath_gdn_save_conv_state`. `src` is bf16
        /// (`u16`) channels-first `[channels, seq_len]`; `dst` stays f32
        /// `[channels, conv_pad]`. Each loaded bf16 element is widened to f32.
        /// Lets the bf16 prefill conv-chain seed decode without reconstructing
        /// the full `seq_len * qkv_dim` slab to f32 just to read `conv_pad` cols.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gdn_save_conv_state_bf16(src: *const u16, dst: *mut f32, channels: i32, seq_len: i32, conv_pad: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gdn_save_conv_state_bf16(src, dst, channels, seq_len, conv_pad) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gdn_save_conv_state_bf16(src, dst, channels, seq_len, conv_pad) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("channels={channels} seq_len={seq_len} conv_pad={conv_pad}");
    crate::trace::record("laiath_gdn_save_conv_state_bf16", "bf16", "f32", &shape, t0, dur);
    rc
}

        /// Transpose [seq, qkv_dim] -> [qkv_dim, seq] (f32). Keeps GDN prefill
        /// on-GPU instead of round-tripping through a host f32 transpose loop.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_transpose_seq_chfirst_f32(src: *const f32, dst: *mut f32, seq: i32, qkv_dim: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_transpose_seq_chfirst_f32(src, dst, seq, qkv_dim) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_transpose_seq_chfirst_f32(src, dst, seq, qkv_dim) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq={seq} qkv_dim={qkv_dim}");
    crate::trace::record("laiath_transpose_seq_chfirst_f32", "f32", "f32", &shape, t0, dur);
    rc
}

        /// Batched QKV split + 16->32 head expansion for GDN prefill (seq > 1).
        /// Replaces the CPU split+expand + 3× H->D in the legacy prefill path.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_qkv_split_expand_seq(src: *const f32, q_exp: *mut f32, k_exp: *mut f32, v_out: *mut f32, seq: i32, n_qk: i32, n_v: i32, s_k: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_qkv_split_expand_seq(src, q_exp, k_exp, v_out, seq, n_qk, n_v, s_k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_qkv_split_expand_seq(src, q_exp, k_exp, v_out, seq, n_qk, n_v, s_k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq={seq} n_qk={n_qk} n_v={n_v} s_k={s_k}");
    crate::trace::record("laiath_qkv_split_expand_seq", "f32", "f32", &shape, t0, dur);
    rc
}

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
pub unsafe fn laiath_esimd_transpose_seq_chfirst_f32(src: *const f32, dst: *mut f32, seq: i32, qkv_dim: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_transpose_seq_chfirst_f32(src, dst, seq, qkv_dim) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_transpose_seq_chfirst_f32(src, dst, seq, qkv_dim) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq={seq} qkv_dim={qkv_dim}");
    crate::trace::record("laiath_esimd_transpose_seq_chfirst_f32", "f32", "f32", &shape, t0, dur);
    rc
}

// --- PREFILL (seq>1) bf16 conv-chain wrappers ---
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case)]
pub unsafe fn laiath_esimd_transpose_seq_chfirst_bf16(src: *const u16, dst: *mut u16, seq: i32, qkv_dim: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_transpose_seq_chfirst_bf16(src, dst, seq, qkv_dim) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_transpose_seq_chfirst_bf16(src, dst, seq, qkv_dim) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq={seq} qkv_dim={qkv_dim}");
    crate::trace::record("laiath_esimd_transpose_seq_chfirst_bf16", "u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_conv1d_depthwise_bf16(input: *const u16, weight: *const f32, output: *mut u16, channels: i32, seq_len: i32, kernel_size: i32, conv_states: *mut u16, has_initial_state: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_conv1d_depthwise_bf16(input, weight, output, channels, seq_len, kernel_size, conv_states, has_initial_state) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_conv1d_depthwise_bf16(input, weight, output, channels, seq_len, kernel_size, conv_states, has_initial_state) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("channels={channels} seq={seq_len} k={kernel_size} hist={has_initial_state}");
    crate::trace::record("laiath_conv1d_depthwise_bf16", "u16,f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case)]
pub unsafe fn laiath_esimd_silu_bf16(x: *const u16, dst: *mut u16, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_silu_bf16(x, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_silu_bf16(x, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_silu_bf16", "u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_qkv_split_expand_seq_bf16(src: *const u16, q_exp: *mut u16, k_exp: *mut u16, v_out: *mut u16, seq: i32, n_qk: i32, n_v: i32, s_k: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_qkv_split_expand_seq_bf16(src, q_exp, k_exp, v_out, seq, n_qk, n_v, s_k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_qkv_split_expand_seq_bf16(src, q_exp, k_exp, v_out, seq, n_qk, n_v, s_k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq={seq} n_qk={n_qk} n_v={n_v} s_k={s_k}");
    crate::trace::record("laiath_esimd_qkv_split_expand_seq_bf16", "u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_qkv_split_expand_seq_bf16_v1(src: *const u16, q_exp: *mut u16, k_exp: *mut u16, v_out: *mut u16, seq: i32, n_qk: i32, n_v: i32, s_k: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_qkv_split_expand_seq_bf16_v1(src, q_exp, k_exp, v_out, seq, n_qk, n_v, s_k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_qkv_split_expand_seq_bf16_v1(src, q_exp, k_exp, v_out, seq, n_qk, n_v, s_k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq={seq} n_qk={n_qk} n_v={n_v} s_k={s_k}");
    crate::trace::record("laiath_esimd_qkv_split_expand_seq_bf16_v1", "u16", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_qkv_split_expand_seq(src: *const f32, q_exp: *mut f32, k_exp: *mut f32, v_out: *mut f32, seq: i32, n_qk: i32, n_v: i32, s_k: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_qkv_split_expand_seq(src, q_exp, k_exp, v_out, seq, n_qk, n_v, s_k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_qkv_split_expand_seq(src, q_exp, k_exp, v_out, seq, n_qk, n_v, s_k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq={seq} n_qk={n_qk} n_v={n_v} s_k={s_k}");
    crate::trace::record("laiath_esimd_qkv_split_expand_seq", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_qkv_split_expand_seq_v2(src: *const f32, q_exp: *mut f32, k_exp: *mut f32, v_out: *mut f32, seq: i32, n_qk: i32, n_v: i32, s_k: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_qkv_split_expand_seq_v2(src, q_exp, k_exp, v_out, seq, n_qk, n_v, s_k) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_qkv_split_expand_seq_v2(src, q_exp, k_exp, v_out, seq, n_qk, n_v, s_k) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq={seq} n_qk={n_qk} n_v={n_v} s_k={s_k}");
    crate::trace::record("laiath_esimd_qkv_split_expand_seq_v2", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gdn_prep_f32(qkv: *const f32, conv_w: *const f32, conv_state: *mut f32, has_state: i32, q_exp: *mut f32, k_exp: *mut f32, v_out: *mut f32, seq: i32, qkv_dim: i32, n_qk: i32, n_v: i32, s_k: i32, kernel_size: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gdn_prep_f32(qkv, conv_w, conv_state, has_state, q_exp, k_exp, v_out, seq, qkv_dim, n_qk, n_v, s_k, kernel_size) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gdn_prep_f32(qkv, conv_w, conv_state, has_state, q_exp, k_exp, v_out, seq, qkv_dim, n_qk, n_v, s_k, kernel_size) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq={seq} qkv_dim={qkv_dim} n_qk={n_qk} n_v={n_v} s_k={s_k} ks={kernel_size} has_state={has_state}");
    crate::trace::record("laiath_esimd_gdn_prep_f32", "f32", "f32", &shape, t0, dur);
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

/// RT2 router matvec (task 12-11-qwen38-flash-iq2-mtp, perf round): `output[m, nrows]` =
/// `input[m, ncols]` x `weight[nrows, ncols]^T`, every element BIT-EQUAL to
/// [`crate::elementwise_q4_0::laiath_matvec_f32_batched`] (same per-lane order and butterfly);
/// weight rows are read once for up to 8 tokens. Falls back to that entry for `m > 8`,
/// `ncols % 128 != 0` or `LAIATH_RT2=0` (read per call). -4 on bad args.
///
/// # Safety
/// Device-readable `weight` (`nrows * ncols`), `input` (`m * ncols`); device-writable `output`
/// (`m * nrows`).
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_matvec_f32_batched_rt2(weight: *const f32, input: *const f32, output: *mut f32, m: i32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_matvec_f32_batched_rt2(weight, input, output, m, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_matvec_f32_batched_rt2(weight, input, output, m, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_matvec_f32_batched_rt2", "f32", "f32", &shape, t0, dur);
    rc
}

/// RT2 m-row top-k + softmax: row `r` of `logits` starts at `r * stride` (`stride >= n`);
/// `indices` / `weights` row `r` at `r * k`, bit-equal to [`laiath_top_k_softmax`] on that row
/// alone. One launch for `n == 512`; other `n` (or `LAIATH_RT2=0`) loop the decode entry. -4 on bad args.
///
/// # Safety
/// Device-readable `logits` (`(m - 1) * stride + n`), device-writable `indices` / `weights` (`m * k`).
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_top_k_softmax_rows(logits: *const f32, stride: i32, indices: *mut i32, weights: *mut f32, n: i32, k: i32, m: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_top_k_softmax_rows(logits, stride, indices, weights, n, k, m) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_top_k_softmax_rows(logits, stride, indices, weights, n, k, m) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n} k={k} m={m} stride={stride}");
    crate::trace::record("laiath_top_k_softmax_rows", "f32", "i32,f32", &shape, t0, dur);
    rc
}

        /// Element-wise F32 → BF16 (round-to-nearest-even). `dst` receives u16
        /// bit patterns matching the safetensors BF16 layout.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_f32_to_bf16(src: *const f32, dst: *mut u16, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_f32_to_bf16(src, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_f32_to_bf16(src, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_f32_to_bf16", "f32", "u16", &shape, t0, dur);
    rc
}

/// Strided F32 → BF16 (round-to-nearest-even), one launch for `rows` rows of
/// `row_len` elements: `dst[r*drs + c] = bf16(mean_{s<n_avg} src[r*srs + s*row_len + c])`.
/// `src_row_stride` / `dst_row_stride` are in elements; 0 = contiguous
/// (`n_avg*row_len` / `row_len`). `n_avg = 1` equals `laiath_f32_to_bf16`
/// bit for bit. Returns 1 on invalid arguments (nothing submitted).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_f32_to_bf16_strided(
    src: *const f32,
    src_row_stride: i32,
    dst: *mut u16,
    dst_row_stride: i32,
    row_len: i32,
    rows: i32,
    n_avg: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_f32_to_bf16_strided(src, src_row_stride, dst, dst_row_stride, row_len, rows, n_avg)
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "rows={rows} row_len={row_len} n_avg={n_avg} srs={src_row_stride} drs={dst_row_stride}"
    );
    crate::trace::record("laiath_f32_to_bf16_strided", "f32", "u16", &shape, t0, dur);
    rc
}

        /// DFlash2 GroupedDynamicCausalConv, BF16 in / BF16 out ("prepare"
        /// phase). See the `raw` declaration for the formula, layouts, the
        /// `out != h` aliasing requirement and the bit-exactness contract.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dflash2_grouped_dyn_conv_bf16(
    h_bf16: *const core::ffi::c_void, dyn_kernel: *const f32, base: *const f32,
    out_bf16: *mut core::ffi::c_void, q_len: i32, hidden: i32, group_size: i32,
    kernel_size: i32, phase: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_dflash2_grouped_dyn_conv_bf16(
                h_bf16, dyn_kernel, base, out_bf16, q_len, hidden, group_size, kernel_size, phase)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_dflash2_grouped_dyn_conv_bf16(
            h_bf16, dyn_kernel, base, out_bf16, q_len, hidden, group_size, kernel_size, phase)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("q_len={q_len} hidden={hidden} G={group_size} K={kernel_size} phase={phase}");
    crate::trace::record("laiath_dflash2_grouped_dyn_conv_bf16", "u16,f32", "u16", &shape, t0, dur);
    rc
}

        /// F32 in / F32 out sibling of `laiath_dflash2_grouped_dyn_conv_bf16`
        /// (the "finish" phase).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_dflash2_grouped_dyn_conv_f32(
    h: *const f32, dyn_kernel: *const f32, base: *const f32, out: *mut f32,
    q_len: i32, hidden: i32, group_size: i32, kernel_size: i32, phase: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_dflash2_grouped_dyn_conv_f32(
                h, dyn_kernel, base, out, q_len, hidden, group_size, kernel_size, phase)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_dflash2_grouped_dyn_conv_f32(
            h, dyn_kernel, base, out, q_len, hidden, group_size, kernel_size, phase)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("q_len={q_len} hidden={hidden} G={group_size} K={kernel_size} phase={phase}");
    crate::trace::record("laiath_dflash2_grouped_dyn_conv_f32", "f32", "f32", &shape, t0, dur);
    rc
}

        /// Inkling2 stateful short causal conv (KD3). Static taps when
        /// `dyn_taps` is null, dynamic per-head taps otherwise. See the `raw`
        /// declaration for formula, layouts, state contract and aliasing rule.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_inkling2_short_conv_f32(
    x: *const f32, w: *const f32, dyn_taps: *const f32, state: *mut f32,
    state_row_stride: i32, out: *mut f32, n_tokens: i32, channels: i32,
    n_heads: i32, kernel_size: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_inkling2_short_conv_f32(
                x, w, dyn_taps, state, state_row_stride, out, n_tokens, channels, n_heads, kernel_size)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_inkling2_short_conv_f32(
            x, w, dyn_taps, state, state_row_stride, out, n_tokens, channels, n_heads, kernel_size)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let mode = if dyn_taps.is_null() { "static" } else { "dynamic" };
    let shape = format!("n={n_tokens} C={channels} H={n_heads} K={kernel_size} {mode}");
    crate::trace::record("laiath_inkling2_short_conv_f32", "f32", "f32", &shape, t0, dur);
    rc
}

/// Inkling2 short conv with the optional history output (see the `raw`
/// declaration). `hist` null = `laiath_inkling2_short_conv_f32`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_inkling2_short_conv_hist_f32(
    x: *const f32, w: *const f32, dyn_taps: *const f32, state: *mut f32,
    state_row_stride: i32, out: *mut f32, n_tokens: i32, channels: i32,
    n_heads: i32, kernel_size: i32, hist: *mut f32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_inkling2_short_conv_hist_f32(
                x, w, dyn_taps, state, state_row_stride, out, n_tokens, channels, n_heads, kernel_size, hist)
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_inkling2_short_conv_hist_f32(
            x, w, dyn_taps, state, state_row_stride, out, n_tokens, channels, n_heads, kernel_size, hist)
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let mode = if dyn_taps.is_null() { "static" } else { "dynamic" };
    let h = if hist.is_null() { "" } else { " hist" };
    let shape = format!("n={n_tokens} C={channels} H={n_heads} K={kernel_size} {mode}{h}");
    crate::trace::record("laiath_inkling2_short_conv_f32", "f32", "f32", &shape, t0, dur);
    rc
}

/// Inkling2 per-head L2 clip with scale and log-tau (KD6), f32 device USM.
///
/// For every row `(t, h)` of `x [n_tokens, n_heads, dim]` (contiguous):
/// `y = x[t,h,:] * (scale ? scale[h,:] : 1)`; `y *= min(threshold / (||y||_2 + 1e-6), 1)`;
/// `out[t,h,:] = tau ? y * tau[t] : y`. `scale` `[n_heads, dim]` and `tau` `[n_tokens]` may be
/// null. One work-item per row (R2R bit-exact, a row's output does not depend on `n_tokens`).
/// Returns -1 without launching when `x`/`out` is null, `n_tokens`/`n_heads` <= 0, `dim` is not
/// 16 or 128, `threshold <= 0`, `x`/`out`/`scale` is not 16-byte aligned, or `out` partially
/// overlaps `x` (`out == x` is allowed).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_inkling2_l2clip_scale_f32(
    x: *const f32, out: *mut f32, scale: *const f32, tau: *const f32,
    threshold: f32, n_tokens: i32, n_heads: i32, dim: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_inkling2_l2clip_scale_f32(x, out, scale, tau, threshold, n_tokens, n_heads, dim) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_inkling2_l2clip_scale_f32(x, out, scale, tau, threshold, n_tokens, n_heads, dim) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "n={n_tokens} H={n_heads} D={dim} scale={} tau={}",
        !scale.is_null(), !tau.is_null());
    crate::trace::record("laiath_inkling2_l2clip_scale_f32", "f32", "f32", &shape, t0, dur);
    rc
}

/// S4 perf r4 (F4): `laiath_inkling2_l2clip_scale_f32(x, tmp, ..)` followed by
/// `laiath_f32_to_bf16(tmp, out, n_tokens*n_heads*dim)`, bit for bit, in one launch (the f32 result is
/// not written). `out` is 16-byte aligned and must not overlap `x`; -1 on a bad call.
///
/// # Safety
/// Device pointers valid for `n_tokens*n_heads*dim` elements (`scale`: `n_heads*dim`, `tau`: `n_tokens`, both nullable).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_inkling2_l2clip_scale_f32_bf16out(
    x: *const f32, out: *mut u16, scale: *const f32, tau: *const f32,
    threshold: f32, n_tokens: i32, n_heads: i32, dim: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_inkling2_l2clip_scale_f32_bf16out(x, out, scale, tau, threshold, n_tokens, n_heads, dim) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_inkling2_l2clip_scale_f32_bf16out(x, out, scale, tau, threshold, n_tokens, n_heads, dim) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "n={n_tokens} H={n_heads} D={dim} scale={} tau={}",
        !scale.is_null(), !tau.is_null());
    crate::trace::record("laiath_inkling2_l2clip_scale_f32_bf16out", "f32", "bf16", &shape, t0, dur);
    rc
}

/// S4 perf r4 (F1): `dst[t][c] = softmax_c(src[c*m + t] * scale)`, `src` `[ns][m]`, `dst` `[m][ns]`, one
/// launch. Bitwise equal per row to `laiath_transpose_htd_to_thd_f32(src, tmp, ns, m, 1)` +
/// `laiath_esimd_mul_scalar(tmp, scale, ns*m)` + `laiath_softmax(tmp, dst, m, ns)`. `src` and `dst` must not
/// overlap (-4).
///
/// # Safety
/// Device pointers valid for `m*ns` f32.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_softmax_cols_scaled(src: *const f32, dst: *mut f32, m: i32, ns: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_softmax_cols_scaled(src, dst, m, ns, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_softmax_cols_scaled(src, dst, m, ns, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} ns={ns}");
    crate::trace::record("laiath_softmax_cols_scaled", "f32", "f32", &shape, t0, dur);
    rc
}

/// S4 perf r4 (F2): `laiath_esimd_rms_norm_mt` of the `m` rows of `x0` into `dst[r*dst_ld + c]` and of `x1`
/// into `dst[r*dst_ld + ncols + c]`, one launch; every row is bitwise equal to `laiath_esimd_rms_norm_mt`.
/// `dst_ld >= 2*ncols`; `x0` or `x1` may be null (that half is not written; not both); `dst` must not
/// overlap a source (-4).
///
/// # Safety
/// Device pointers valid: sources `m*ncols`, `weight` `ncols`, `dst` `(m-1)*dst_ld + 2*ncols` f32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_rms_norm_mt_pair_ld(
    x0: *const f32, x1: *const f32, weight: *const f32, dst: *mut f32,
    m: i32, ncols: i32, eps: f32, dst_ld: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_rms_norm_mt_pair_ld(x0, x1, weight, dst, m, ncols, eps, dst_ld) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_rms_norm_mt_pair_ld(x0, x1, weight, dst, m, ncols, eps, dst_ld) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} ncols={ncols} ld={dst_ld} x0={} x1={}", !x0.is_null(), !x1.is_null());
    crate::trace::record("laiath_esimd_rms_norm_mt_pair_ld", "f32", "f32", &shape, t0, dur);
    rc
}

/// Inkling2 MessageGate combine (S4 perf round 2, K1), f32 device USM, `n` elements:
/// `out = (tanh(gg) * msg + 1 * h) + (-1) * (tanh(gf) * h)`, bit-equal to the chain
/// `laiath_esimd_logit_softcap(gf, 1)`, `laiath_esimd_logit_softcap(gg, 1)`,
/// `laiath_esimd_mul(gf, h, gt)`, `laiath_esimd_mul(gg, msg, out)`, `laiath_scaled_add(out, h, 1)`,
/// `laiath_scaled_add(out, gt, -1)` in one launch. `gf` and `gg` are read only (the chain
/// overwrote them). Returns -4 without launching when a pointer is null, `n <= 0`, or `out`
/// overlaps any input.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_inkling2_message_gate_combine_f32(
    gf: *const f32, gg: *const f32, h: *const f32, msg: *const f32, out: *mut f32, n: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_inkling2_message_gate_combine_f32(gf, gg, h, msg, out, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_inkling2_message_gate_combine_f32(gf, gg, h, msg, out, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_inkling2_message_gate_combine_f32", "f32", "f32", &shape, t0, dur);
    rc
}

        /// Fused causal-mask + scale + softmax → BF16 for GQA attention scores.
        ///
        /// `scores` layout is `[n_heads, q_len, kv_len]` row-major. For row r =
        /// h*q_len + qi, columns j > start_pos + qi are masked to -inf before
        /// the softmax (causal). `scale` is applied before masking. Output is
        /// BF16 — the pre-#83 F32-output sibling was removed once the cast got
        /// fused here. Round-to-nearest-even bit layout matches
        /// `laiath_f32_to_bf16`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_causal_scale_softmax_bf16_out(scores: *const f32, dst: *mut u16, n_heads: i32, q_len: i32, kv_len: i32, start_pos: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_causal_scale_softmax_bf16_out(scores, dst, n_heads, q_len, kv_len, start_pos, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_causal_scale_softmax_bf16_out(scores, dst, n_heads, q_len, kv_len, start_pos, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_heads={n_heads} q_len={q_len} kv_len={kv_len} start_pos={start_pos} scale={scale}");
    crate::trace::record("laiath_causal_scale_softmax_bf16_out", "f32", "u16", &shape, t0, dur);
    rc
}

        /// Fused scale + softmax (NO causal mask) → BF16. Used by the DFlash
        /// draft's non-causal cross-attention. `scores` layout is `[n_heads,
        /// q_len, kv_len]` row-major; softmax runs over the kv_len axis with
        /// every column participating.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_scale_softmax_bf16_out(scores: *const f32, dst: *mut u16, n_heads: i32, q_len: i32, kv_len: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_scale_softmax_bf16_out(scores, dst, n_heads, q_len, kv_len, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_scale_softmax_bf16_out(scores, dst, n_heads, q_len, kv_len, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_heads={n_heads} q_len={q_len} kv_len={kv_len} scale={scale}");
    crate::trace::record("laiath_scale_softmax_bf16_out", "f32", "u16", &shape, t0, dur);
    rc
}

        /// BF16-output sibling of `laiath_esimd_rms_norm`. Writes the
        /// normalized row directly as BF16, eliminating the separate
        /// F32→BF16 cast that sits between every RMSNorm and the following
        /// BF16 matmul. Drops 3 kernel launches per dense / dflash layer.
        ///
        /// **Requires `ncols` to be even** — the BF16 block store's per-row
        /// base pointer is `dst + row * ncols`, which must be at least
        /// 4-byte aligned for the 64-wide u16 block_store. All production
        /// call sites use hidden (4096), head_dim (128), or intermediate
        /// (12288), which satisfy this.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_rms_norm_bf16_out(x: *const f32, weight: *const f32, dst: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_rms_norm_bf16_out(x, weight, dst, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_rms_norm_bf16_out(x, weight, dst, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_esimd_rms_norm_bf16_out", "f32", "u16", &shape, t0, dur);
    rc
}

        /// Fused residual-add + RMSNorm, f32 hidden in/out -> BF16 normed out.
        /// See the `mod raw` declaration for the full contract (including the
        /// deliberate non-bit-identity vs the pre-fuse two-launch pair).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_fused_add_rms_norm_f32_bf16out(hidden: *mut f32, addend: *const f32, weight: *const f32, normed: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_fused_add_rms_norm_f32_bf16out(hidden, addend, weight, normed, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_fused_add_rms_norm_f32_bf16out(hidden, addend, weight, normed, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_esimd_fused_add_rms_norm_f32_bf16out", "f32", "u16", &shape, t0, dur);
    rc
}

        /// BF16-output sibling of `laiath_esimd_swiglu`. Writes the SwiGLU
        /// activation directly as BF16 — drops the cast between SwiGLU and
        /// the down_proj matmul on every MLP layer.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_swiglu_bf16_out(gate: *const f32, up: *const f32, dst: *mut u16, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_swiglu_bf16_out(gate, up, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_swiglu_bf16_out(gate, up, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_esimd_swiglu_bf16_out", "f32", "u16", &shape, t0, dur);
    rc
}

        /// F32 `[T, H, D]` → BF16 `[H, T, D]` (transpose + cast).
        ///
        /// `dst_head_stride_elems` is the per-head stride at the destination,
        /// in element count (bf16 = 1 elem = 2 bytes). For a fresh scratch
        /// destination this is `T * D`; for a KV cache write at position `pos`
        /// where the cache is `[H, max_ctx, D]`, caller passes `max_ctx * D`
        /// and points `dst` at `cache + pos * D` so head slabs stay contiguous.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_f32_to_bf16_transpose_thd_to_htd(src: *const f32, dst: *mut u16, t: i32, h: i32, d: i32, dst_head_stride_elems: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_f32_to_bf16_transpose_thd_to_htd(src, dst, t, h, d, dst_head_stride_elems) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_f32_to_bf16_transpose_thd_to_htd(src, dst, t, h, d, dst_head_stride_elems) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("t={t} h={h} d={d} dst_head_stride_elems={dst_head_stride_elems}");
    crate::trace::record("laiath_f32_to_bf16_transpose_thd_to_htd", "f32", "u16", &shape, t0, dur);
    rc
}

        /// F32 `[H, T, D]` → BF16 `[T, H*D]` (inverse transpose + cast).
        ///
        /// Used on attention output before the o_proj matmul.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_f32_to_bf16_transpose_htd_to_thd(src: *const f32, dst: *mut u16, h: i32, t: i32, d: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_f32_to_bf16_transpose_htd_to_thd(src, dst, h, t, d) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_f32_to_bf16_transpose_htd_to_thd(src, dst, h, t, d) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("h={h} t={t} d={d}");
    crate::trace::record("laiath_f32_to_bf16_transpose_htd_to_thd", "f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_transpose_htd_to_thd_f32(src: *const f32, dst: *mut f32, h: i32, t: i32, d: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_transpose_htd_to_thd_f32(src, dst, h, t, d) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_transpose_htd_to_thd_f32(src, dst, h, t, d) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("h={h} t={t} d={d}");
    crate::trace::record("laiath_transpose_htd_to_thd_f32", "f32", "f32", &shape, t0, dur);
    rc
}

        /// GQA expansion on BF16 KV cache: copy each src head n_dst/n_src times.
        ///
        /// Both input and output are head-major `[heads, T, D]`. `src_head_stride_
        /// elems` is the per-head stride in the source (= `max_ctx * head_dim`
        /// for a KV cache read where only `T` tokens are live).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_repeat_kv_bf16(src: *const u16, dst: *mut u16, n_src_heads: i32, n_dst_heads: i32, t: i32, d: i32, src_head_stride_elems: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_repeat_kv_bf16(src, dst, n_src_heads, n_dst_heads, t, d, src_head_stride_elems) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_repeat_kv_bf16(src, dst, n_src_heads, n_dst_heads, t, d, src_head_stride_elems) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_src_heads={n_src_heads} n_dst_heads={n_dst_heads} t={t} d={d} src_head_stride_elems={src_head_stride_elems}");
    crate::trace::record("laiath_repeat_kv_bf16", "u16", "u16", &shape, t0, dur);
    rc
}

        /// Embedding lookup from BF16 table with on-the-fly BF16→F32 decode.
        ///
        /// `embed` is `[vocab, hidden]` BF16; `input_ids` is `[seq_len]` int32 on
        /// GPU; output is `[seq_len, hidden]` F32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_embed_bf16_to_f32(embed: *const u16, input_ids: *const i32, out: *mut f32, seq_len: i32, hidden: i32, vocab: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_embed_bf16_to_f32(embed, input_ids, out, seq_len, hidden, vocab) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_embed_bf16_to_f32(embed, input_ids, out, seq_len, hidden, vocab) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_len={seq_len} hidden={hidden} vocab={vocab}");
    crate::trace::record("laiath_embed_bf16_to_f32", "u16,i32", "f32", &shape, t0, dur);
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

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_interleaved_split_bf16(qg: *const u16, q: *mut u16, gate: *mut u16, n_heads: i32, head_dim: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_interleaved_split_bf16(qg, q, gate, n_heads, head_dim) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_interleaved_split_bf16(qg, q, gate, n_heads, head_dim) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_heads={n_heads} head_dim={head_dim}");
    crate::trace::record("laiath_interleaved_split_bf16", "bf16", "bf16", &shape, t0, dur);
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

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_moe_fused(gate_exps: *const u8, up_exps: *const u8, down_exps: *const u8, gate_shexp: *const u8, up_shexp: *const u8, down_shexp: *const u8, gate_inp_shexp: *const f32, input: *const f32, accum: *mut f32, expert_indices: *const i32, expert_weights: *const f32, n_used: i32, intermediate: i32, hidden_size: i32, shared_intermediate: i32, gate_exp_bytes: i64, up_exp_bytes: i64, down_exp_bytes: i64, s_gate: *mut f32, s_up: *mut f32, s_act: *mut f32, s_down: *mut f32, s_sg: *mut f32, s_su: *mut f32, s_sa: *mut f32, s_sd: *mut f32, s_scalar: *mut f32, down_dtype: i32, shexp_dtype: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_moe_fused(gate_exps, up_exps, down_exps, gate_shexp, up_shexp, down_shexp, gate_inp_shexp, input, accum, expert_indices, expert_weights, n_used, intermediate, hidden_size, shared_intermediate, gate_exp_bytes, up_exp_bytes, down_exp_bytes, s_gate, s_up, s_act, s_down, s_sg, s_su, s_sa, s_sd, s_scalar, down_dtype, shexp_dtype) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_moe_fused(gate_exps, up_exps, down_exps, gate_shexp, up_shexp, down_shexp, gate_inp_shexp, input, accum, expert_indices, expert_weights, n_used, intermediate, hidden_size, shared_intermediate, gate_exp_bytes, up_exp_bytes, down_exp_bytes, s_gate, s_up, s_act, s_down, s_sg, s_su, s_sa, s_sd, s_scalar, down_dtype, shexp_dtype) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_used={n_used} intermediate={intermediate} hidden_size={hidden_size} shared_intermediate={shared_intermediate} gate_exp_bytes={gate_exp_bytes} up_exp_bytes={up_exp_bytes} down_exp_bytes={down_exp_bytes} down_dtype={down_dtype} shexp_dtype={shexp_dtype}");
    crate::trace::record("laiath_moe_fused", "u8,f32,i32", "f32", &shape, t0, dur);
    rc
}

// @laiath-trace-END

// ---------------------------------------------------------------------------
// KD-10 weighted row combine (task 11-10-qwen38-flash-next-iq2xs-s1-perf,
// kd/KD-10-11-design.md). No new FFI symbol: the `m < 0` sentinel of
// `laiath_scaled_add_ptr_m`.
// ---------------------------------------------------------------------------

/// `dst[i] = sum_{t=0..rows-1} w[t] * src[t*n + i]` for `i < n`, overwriting `dst`, in ONE launch.
/// Bit-equal to `laiath_zero(dst, n)` followed by `laiath_scaled_add_ptr(dst, src + t*n, w + t, n)`
/// for `t = 0..rows-1` (same fp32 order; one work-item per element; no atomics).
/// Returns -4 for `rows <= 0` or `n < 0`; 0 on success.
///
/// # Safety
/// GPU initialised; `dst` (n f32), `src` (rows*n f32) and `w` (rows f32) are device pointers;
/// `dst` must not overlap `src` or `w`.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_weighted_sum_rows(dst: *mut f32, src: *const f32, w: *const f32, rows: i32, n: i32) -> i32 {
    if rows <= 0 || n < 0 {
        return -4;
    }
    unsafe { laiath_scaled_add_ptr_m(dst, src, w, -rows, n) }
}

// ---------------------------------------------------------------------------
// Grammar token-bitmask — safe wrapper.
// ---------------------------------------------------------------------------

/// Apply a grammar token-bitmask to `logits` on the GPU, in place.
///
/// Disallowed tokens (bit unset in `mask_bits`) have their logits replaced
/// with `f32::NEG_INFINITY`. Prefers the ESIMD variant; falls back to the
/// scalar SYCL variant on ESIMD launch failure.
///
/// # Safety
///
/// - GPU must be initialised via `GpuDevice::init()`.
/// - `logits_device` must point to `n_positions * vocab_size` f32 elements of
///   device memory.
/// - `mask_bits_device` must point to `n_positions * ((vocab_size + 31) / 32)`
///   u32 words of device memory, in llguidance's SimpleVob convention
///   (bit set = allowed).
#[cfg(feature = "sycl")]
pub unsafe fn apply_token_bitmask_gpu(
    logits_device: *mut f32,
    mask_bits_device: *const u32,
    vocab_size: usize,
    n_positions: usize,
) -> Result<(), crate::dequant::KernelError> {
    if vocab_size == 0 || n_positions == 0 {
        return Ok(());
    }
    let rc = unsafe {
        laiath_esimd_apply_token_bitmask(
            logits_device, mask_bits_device,
            vocab_size as i32, n_positions as i32,
        )
    };
    if rc == 0 {
        return Ok(());
    }
    // Fall back to the scalar kernel if the ESIMD variant errors out
    // (handles e.g. a compiler edge case on an unusual vocab size).
    let rc = unsafe {
        laiath_apply_token_bitmask(
            logits_device, mask_bits_device,
            vocab_size as i32, n_positions as i32,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(crate::dequant::KernelError::LaunchFailed(rc))
    }
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_split_cols_f32(src: *const f32, dst_a: *mut f32, dst_b: *mut f32, nrows: i32, ncols: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_split_cols_f32(src, dst_a, dst_b, nrows, ncols) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_split_cols_f32(src, dst_a, dst_b, nrows, ncols) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols}");
    crate::trace::record("laiath_split_cols_f32", "f32", "f32", &shape, t0, dur);
    rc
}

// ---------------------------------------------------------------------------
// Qwen3.5/3.6-VL ViT kernels (Phase 4). Design doc: kernel-design-impl,
// two-pass session 2026-07-20 (base + bf16-out-GEMM addendum). §2-§7 + §A4.
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_vit_layer_norm(x: *const f32, weight: *const f32, bias: *const f32, dst: *mut f32, nrows: i32, ncols: i32, eps: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_vit_layer_norm(x, weight, bias, dst, nrows, ncols, eps) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_vit_layer_norm(x, weight, bias, dst, nrows, ncols, eps) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nrows={nrows} ncols={ncols} eps={eps}");
    crate::trace::record("laiath_vit_layer_norm", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_gelu_erf(x: *const f32, dst: *mut f32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gelu_erf(x, dst, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gelu_erf(x, dst, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n}");
    crate::trace::record("laiath_gelu_erf", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_vit_rope_2d_cast_htd(x: *const f32, dst: *mut u16, cos: *const f32, sin: *const f32, p: i32, n_heads: i32, head_dim: i32, dst_head_stride_elems: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_vit_rope_2d_cast_htd(x, dst, cos, sin, p, n_heads, head_dim, dst_head_stride_elems) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_vit_rope_2d_cast_htd(x, dst, cos, sin, p, n_heads, head_dim, dst_head_stride_elems) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("p={p} n_heads={n_heads} head_dim={head_dim} dst_head_stride_elems={dst_head_stride_elems}");
    crate::trace::record("laiath_vit_rope_2d_cast_htd", "f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_vit_pos_embed_gather_add(hidden: *mut f32, pos_table: *const f32, indices: *const i32, weights: *const f32, p: i32, width: i32, num_pos: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_vit_pos_embed_gather_add(hidden, pos_table, indices, weights, p, width, num_pos) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_vit_pos_embed_gather_add(hidden, pos_table, indices, weights, p, width, num_pos) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("p={p} width={width} num_pos={num_pos}");
    crate::trace::record("laiath_vit_pos_embed_gather_add", "f32,i32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_add_row_bias(src: *const f32, bias: *const f32, dst: *mut f32, m: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_add_row_bias(src, bias, dst, m, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_add_row_bias(src, bias, dst, m, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} n={n}");
    crate::trace::record("laiath_add_row_bias", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_add_row_bias_bf16in(src_bf16: *const u16, bias: *const f32, dst: *mut f32, m: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_add_row_bias_bf16in(src_bf16, bias, dst, m, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_add_row_bias_bf16in(src_bf16, bias, dst, m, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} n={n}");
    crate::trace::record("laiath_add_row_bias_bf16in", "bf16,f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_gelu_tanh_bias_bf16(src_bf16: *const u16, bias: *const f32, dst_bf16: *mut u16, m: i32, n: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gelu_tanh_bias_bf16(src_bf16, bias, dst_bf16, m, n) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gelu_tanh_bias_bf16(src_bf16, bias, dst_bf16, m, n) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} n={n}");
    crate::trace::record("laiath_gelu_tanh_bias_bf16", "bf16,f32", "bf16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_vit_qkv_split_f32(qkv: *const f32, q_out: *mut f32, k_out: *mut f32, v_out: *mut f32, p: i32, hidden_size: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_vit_qkv_split_f32(qkv, q_out, k_out, v_out, p, hidden_size) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_vit_qkv_split_f32(qkv, q_out, k_out, v_out, p, hidden_size) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("p={p} hidden_size={hidden_size}");
    crate::trace::record("laiath_vit_qkv_split_f32", "f32", "f32", &shape, t0, dur);
    rc
}

// ---------------------------------------------------------------------------
// Test-only CPU reference: NeoX RoPE with a position offset.
//
// Matches the production GPU kernel `laiath_rope_neox_asymmetric` and
// `kernel_rope_neox` (pos_offset=0 variant). Computes in f64 so this is a
// trustworthy ground truth for the Rust integration test.
//
// x, dst: `[n_tokens * n_heads, head_dim]` row-major.
// For each (token t, head h), rotate the first `n_rot` dims in NeoX pairs
// `(i, i + n_rot/2)` using position `pos_offset + t`:
//   freq_i = (pos_offset + t) * theta_base^(-2i / n_rot)
//   x0' = x0 * cos(freq_i) - x1 * sin(freq_i)
//   x1' = x0 * sin(freq_i) + x1 * cos(freq_i)
// Dims `[n_rot .. head_dim)` pass through unchanged.
// ---------------------------------------------------------------------------
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn rope_neox_asymmetric_ref(
    x: &[f32], dst: &mut [f32],
    n_tokens: usize, n_heads: usize, head_dim: usize, n_rot: usize,
    theta_base: f32, pos_offset: i32,
) {
    assert_eq!(x.len(), n_tokens * n_heads * head_dim);
    assert_eq!(dst.len(), n_tokens * n_heads * head_dim);
    assert!(n_rot <= head_dim);
    assert_eq!(n_rot % 2, 0, "NeoX rotation requires an even n_rot");

    let half_rot = n_rot / 2;
    let theta = theta_base as f64;
    let n_rot_f = n_rot as f64;

    for t in 0..n_tokens {
        let pos = (pos_offset + t as i32) as f64;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..half_rot {
                let freq = pos * theta.powf(-2.0 * (i as f64) / n_rot_f);
                let cos_t = freq.cos();
                let sin_t = freq.sin();
                let x0 = x[base + i] as f64;
                let x1 = x[base + i + half_rot] as f64;
                dst[base + i]            = (x0 * cos_t - x1 * sin_t) as f32;
                dst[base + i + half_rot] = (x0 * sin_t + x1 * cos_t) as f32;
            }
            // Pass-through tail.
            dst[base + n_rot..base + head_dim].copy_from_slice(&x[base + n_rot..base + head_dim]);
        }
    }
}

// ---------------------------------------------------------------------------
// Test-only CPU reference: NeoX RoPE from a per-dimension inv-freq table.
//
// Matches the production GPU kernel `laiath_rope_neox_asymmetric_invfreq` /
// `kernel_rope_neox_invfreq`. Same NeoX `(i, i + n_rot/2)` pairing as
// `rope_neox_asymmetric_ref`; only the frequency source and the cos/sin
// amplitude differ:
//   freq_i = (pos_offset + t) * inv_freq[i]
//   c = cos(freq_i) * out_scale ; s = sin(freq_i) * out_scale
// Dims `[n_rot .. head_dim)` pass through unchanged (and UNSCALED).
//
// Feeding `inv_freq[i] = theta^(-2i/n_rot)` and `out_scale = 1.0` must
// reproduce `rope_neox_asymmetric_ref` exactly — asserted below.
// ---------------------------------------------------------------------------
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn rope_neox_asymmetric_invfreq_ref(
    x: &[f32], dst: &mut [f32],
    n_tokens: usize, n_heads: usize, head_dim: usize, n_rot: usize,
    inv_freq: &[f32], pos_offset: i32, out_scale: f32,
) {
    assert_eq!(x.len(), n_tokens * n_heads * head_dim);
    assert_eq!(dst.len(), n_tokens * n_heads * head_dim);
    assert!(n_rot <= head_dim);
    assert_eq!(n_rot % 2, 0, "NeoX rotation requires an even n_rot");
    let half_rot = n_rot / 2;
    assert_eq!(inv_freq.len(), half_rot, "inv_freq must have n_rot/2 entries");

    let scale = out_scale as f64;
    for t in 0..n_tokens {
        let pos = (pos_offset + t as i32) as f64;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..half_rot {
                let freq = pos * inv_freq[i] as f64;
                let cos_t = freq.cos() * scale;
                let sin_t = freq.sin() * scale;
                let x0 = x[base + i] as f64;
                let x1 = x[base + i + half_rot] as f64;
                dst[base + i]            = (x0 * cos_t - x1 * sin_t) as f32;
                dst[base + i + half_rot] = (x0 * sin_t + x1 * cos_t) as f32;
            }
            dst[base + n_rot..base + head_dim].copy_from_slice(&x[base + n_rot..base + head_dim]);
        }
    }
}

// ---------------------------------------------------------------------------
// Test-only CPU reference: M-RoPE (Qwen3.5/3.6-VL 3-axis NeoX RoPE).
//
// Matches the production GPU kernel `laiath_rope_neox_mrope` /
// `kernel_rope_neox_mrope`. Same `(i, i + n_rot/2)` NeoX pairing as
// `rope_neox_asymmetric_ref`, but `pos = positions[axis_of_slot(i)*n_tokens+t]`
// per-slot, where `axis_of_slot` is the same running-budget derivation as
// the GPU kernel's `mrope_axis_of_slot` device helper, and mirrors the
// host-side `axis_of_slot` in
// `laiath-engine-base::model::forward::qwen::mrope` (Phase 3a).
//
// positions: `[3 * n_tokens]` i32, row-major by axis (0=T, 1=H, 2=W).
// mrope_section: `[3]`, summing to `n_rot/2`.
// ---------------------------------------------------------------------------
#[cfg(test)]
pub(crate) fn mrope_axis_of_slot(n_rot: usize, mrope_section: [usize; 3]) -> Vec<usize> {
    let half_rot = n_rot / 2;
    assert_eq!(
        mrope_section.iter().sum::<usize>(), half_rot,
        "mrope_section must sum to n_rot/2"
    );
    let mut count = [0usize; 3];
    let mut table = Vec::with_capacity(half_rot);
    for i in 0..half_rot {
        let mut axis = i % 3;
        if count[axis] == mrope_section[axis] {
            for k in 1..3 {
                let a2 = (axis + k) % 3;
                if count[a2] < mrope_section[a2] {
                    axis = a2;
                    break;
                }
            }
        }
        count[axis] += 1;
        table.push(axis);
    }
    table
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn rope_neox_mrope_ref(
    x: &[f32], dst: &mut [f32],
    n_tokens: usize, n_heads: usize, head_dim: usize, n_rot: usize,
    theta_base: f32, positions: &[i32], mrope_section: [usize; 3],
) {
    assert_eq!(x.len(), n_tokens * n_heads * head_dim);
    assert_eq!(dst.len(), n_tokens * n_heads * head_dim);
    assert_eq!(positions.len(), 3 * n_tokens);
    assert!(n_rot <= head_dim);
    assert_eq!(n_rot % 2, 0, "NeoX rotation requires an even n_rot");

    let half_rot = n_rot / 2;
    let theta = theta_base as f64;
    let n_rot_f = n_rot as f64;
    let axis_table = mrope_axis_of_slot(n_rot, mrope_section);

    for t in 0..n_tokens {
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..half_rot {
                let axis = axis_table[i];
                let pos = positions[axis * n_tokens + t] as f64;
                let freq = pos * theta.powf(-2.0 * (i as f64) / n_rot_f);
                let cos_t = freq.cos();
                let sin_t = freq.sin();
                let x0 = x[base + i] as f64;
                let x1 = x[base + i + half_rot] as f64;
                dst[base + i]            = (x0 * cos_t - x1 * sin_t) as f32;
                dst[base + i + half_rot] = (x0 * sin_t + x1 * cos_t) as f32;
            }
            // Pass-through tail.
            dst[base + n_rot..base + head_dim].copy_from_slice(&x[base + n_rot..base + head_dim]);
        }
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;
    use std::path::Path;

    // -------------------------------------------------------------------
    // GPU-free CPU-ref check for M-RoPE (Qwen3.5/3.6-VL) vs the transformers
    // 5.5.4 oracle. This does NOT exercise the SYCL kernel
    // `laiath_rope_neox_mrope` (unavailable in this sandbox, no ocloc/SYCL
    // AOT toolchain) -- it validates `rope_neox_mrope_ref`, the CPU
    // reference the GPU kernel is defined to match, against real
    // `apply_rotary_pos_emb` output for a synthetic image-bearing sequence
    // (text + image_grid_thw=(1,8,12) run + text, so T/H/W genuinely
    // diverge). See `scripts/export_mrope_rotation_reference.py` for the
    // fixture generator and `pytorch_reference_test.rs::
    // test_mrope_vs_pytorch_q_and_k` for the (sycl-feature-gated) GPU
    // counterpart.
    // -------------------------------------------------------------------

    const MROPE_REF_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/laiath_reference_data_rope");

    fn npy_header(data: &[u8]) -> (usize, String) {
        assert_eq!(&data[..6], b"\x93NUMPY", "not a .npy file");
        let major = data[6];
        let header_len = if major == 1 {
            u16::from_le_bytes([data[8], data[9]]) as usize
        } else {
            u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
        };
        let header_offset = if major == 1 { 10 } else { 12 };
        let header = std::str::from_utf8(&data[header_offset..header_offset + header_len])
            .unwrap()
            .to_string();
        (header_offset + header_len, header)
    }

    fn load_npy_f32(path: &Path) -> Vec<f32> {
        let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
        let (data_start, header) = npy_header(&data);
        assert!(
            header.contains("'<f4'") || header.contains("'float32'"),
            "{path:?} expected float32, got: {header}"
        );
        data[data_start..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    fn load_npy_i32(path: &Path) -> Vec<i32> {
        let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
        let (data_start, header) = npy_header(&data);
        assert!(
            header.contains("'<i4'") || header.contains("'int32'"),
            "{path:?} expected int32, got: {header}"
        );
        data[data_start..]
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    fn npy_shape(path: &Path) -> Vec<usize> {
        let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
        let (_, header) = npy_header(&data);
        let shape_start = header.find("'shape': (").unwrap() + "'shape': (".len();
        let shape_end = header[shape_start..].find(')').unwrap() + shape_start;
        header[shape_start..shape_end]
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>().unwrap())
            .collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="no",
        model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
        judgment="structural",
    )]
    #[test]
    fn test_rope_neox_mrope_ref_vs_pytorch_q_and_k() {
        let ref_dir = Path::new(MROPE_REF_DIR);
        let meta = ref_dir.join("mrope_section.npy");
        if !meta.exists() {
            eprintln!(
                "SKIP: M-RoPE fixtures missing at {ref_dir:?}. Regenerate with \
                 scripts/export_mrope_rotation_reference.py --output {ref_dir:?}"
            );
            return;
        }

        let section_i32 = load_npy_i32(&ref_dir.join("mrope_section.npy"));
        assert_eq!(section_i32.len(), 3, "mrope_section must have 3 entries");
        let mrope_section = [
            section_i32[0] as usize,
            section_i32[1] as usize,
            section_i32[2] as usize,
        ];

        let positions = load_npy_i32(&ref_dir.join("mrope_positions.npy"));
        let pos_shape = npy_shape(&ref_dir.join("mrope_positions.npy"));
        assert_eq!(pos_shape.len(), 2, "positions must be (3, seq)");
        assert_eq!(pos_shape[0], 3, "positions axis-0 must be T/H/W = 3");
        let seq_len = pos_shape[1];
        assert_eq!(positions.len(), 3 * seq_len);

        let head_dim = 256usize;
        let n_rot = (head_dim as f64 * 0.25) as usize; // partial_rotary_factor=0.25 -> 64
        let theta_base = 10_000_000.0_f32;

        // Q: [1, 16, seq, 256] -> our layout [seq * n_heads, head_dim].
        let q_before_pt = load_npy_f32(&ref_dir.join("mrope_q_before.npy"));
        let q_after_pt = load_npy_f32(&ref_dir.join("mrope_q_after.npy"));
        let q_shape = npy_shape(&ref_dir.join("mrope_q_before.npy"));
        assert_eq!(q_shape.len(), 4);
        let n_q_heads = q_shape[1];
        assert_eq!(q_shape[2], seq_len);
        assert_eq!(q_shape[3], head_dim);

        let n_q = seq_len * n_q_heads * head_dim;
        let mut q_input = vec![0.0f32; n_q];
        let mut q_expected = vec![0.0f32; n_q];
        for t in 0..seq_len {
            for h in 0..n_q_heads {
                for d in 0..head_dim {
                    let pt_idx = h * seq_len * head_dim + t * head_dim + d;
                    let our_idx = (t * n_q_heads + h) * head_dim + d;
                    q_input[our_idx] = q_before_pt[pt_idx];
                    q_expected[our_idx] = q_after_pt[pt_idx];
                }
            }
        }

        let mut q_result = vec![0.0f32; n_q];
        rope_neox_mrope_ref(
            &q_input, &mut q_result,
            seq_len, n_q_heads, head_dim, n_rot,
            theta_base, &positions, mrope_section,
        );

        let mut q_max_err: f32 = 0.0;
        let mut q_sum_sq: f64 = 0.0;
        for i in 0..n_q {
            let err = (q_result[i] - q_expected[i]).abs();
            q_sum_sq += (err as f64) * (err as f64);
            if err > q_max_err { q_max_err = err; }
        }
        let q_rmse = (q_sum_sq / n_q as f64).sqrt();
        println!("M-RoPE Q ref vs PyTorch: max_err={q_max_err:.4e}, RMSE={q_rmse:.4e}");

        // K: [1, 2, seq, 256] -> our layout [seq * n_kv_heads, head_dim].
        let k_before_pt = load_npy_f32(&ref_dir.join("mrope_k_before.npy"));
        let k_after_pt = load_npy_f32(&ref_dir.join("mrope_k_after.npy"));
        let k_shape = npy_shape(&ref_dir.join("mrope_k_before.npy"));
        let n_kv_heads = k_shape[1];
        assert_eq!(k_shape[2], seq_len);
        assert_eq!(k_shape[3], head_dim);

        let n_k = seq_len * n_kv_heads * head_dim;
        let mut k_input = vec![0.0f32; n_k];
        let mut k_expected = vec![0.0f32; n_k];
        for t in 0..seq_len {
            for h in 0..n_kv_heads {
                for d in 0..head_dim {
                    let pt_idx = h * seq_len * head_dim + t * head_dim + d;
                    let our_idx = (t * n_kv_heads + h) * head_dim + d;
                    k_input[our_idx] = k_before_pt[pt_idx];
                    k_expected[our_idx] = k_after_pt[pt_idx];
                }
            }
        }

        let mut k_result = vec![0.0f32; n_k];
        rope_neox_mrope_ref(
            &k_input, &mut k_result,
            seq_len, n_kv_heads, head_dim, n_rot,
            theta_base, &positions, mrope_section,
        );

        let mut k_max_err: f32 = 0.0;
        let mut k_sum_sq: f64 = 0.0;
        for i in 0..n_k {
            let err = (k_result[i] - k_expected[i]).abs();
            k_sum_sq += (err as f64) * (err as f64);
            if err > k_max_err { k_max_err = err; }
        }
        let k_rmse = (k_sum_sq / n_k as f64).sqrt();
        println!("M-RoPE K ref vs PyTorch: max_err={k_max_err:.4e}, RMSE={k_rmse:.4e}");

        // f32-vs-f32 same-precision tolerance (both PyTorch export and this
        // ref run in f32/f64; no bf16 quantization in this fixture, per
        // skills/kernel/laiath-pytorch-validation.md's "f32 kernel vs f32
        // numpy: < 1e-5" row).
        assert!(q_max_err < 1e-4, "M-RoPE Q max error {q_max_err} exceeds 1e-4");
        assert!(k_max_err < 1e-4, "M-RoPE K max error {k_max_err} exceeds 1e-4");
        println!("*** PASS *** M-RoPE CPU ref matches transformers 5.5.4 oracle");
    }

    /// Invariant smoke test: pos_offset=0 with t=0 and i=0 gives freq=0,
    /// so cos=1, sin=0 — the first pair rotation must be the identity.
    /// Also: for any integer pos, dst magnitude per (pair) equals x magnitude
    /// (rotation preserves L2 norm of each pair).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_rope_neox_asymmetric_ref_smoke() {
        let n_tokens = 3;
        let n_heads = 2;
        let head_dim = 8;
        let n_rot = 8;
        let theta = 1.0e6f32;

        let n = n_tokens * n_heads * head_dim;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).sin()).collect();
        let mut dst = vec![0f32; n];
        rope_neox_asymmetric_ref(
            &x, &mut dst, n_tokens, n_heads, head_dim, n_rot, theta, 5,
        );

        // L2 of each NeoX pair must be preserved (up to f32 noise).
        let half = n_rot / 2;
        for t in 0..n_tokens {
            for h in 0..n_heads {
                let base = (t * n_heads + h) * head_dim;
                for i in 0..half {
                    let sx = x[base + i].powi(2) + x[base + i + half].powi(2);
                    let sd = dst[base + i].powi(2) + dst[base + i + half].powi(2);
                    assert!((sx - sd).abs() < 1e-5,
                        "pair norm drift at t={t},h={h},i={i}: x={sx:.6}, d={sd:.6}");
                }
            }
        }
    }

    /// The inv-freq-table RoPE must reduce EXACTLY to the scalar-theta
    /// asymmetric RoPE when fed `inv_freq[i] = theta^(-2i/n_rot)` and
    /// `out_scale = 1.0`. This is the equivalence contract that lets the new
    /// `laiath_rope_neox_asymmetric_invfreq` entry point be trusted: any
    /// divergence is in the table, not the rotation.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_rope_invfreq_ref_reduces_to_scalar_theta() {
        let (n_tokens, n_heads, head_dim, n_rot) = (4usize, 3usize, 12usize, 8usize);
        let theta = 1.0e7f32;
        let half = n_rot / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| (theta as f64).powf(-2.0 * i as f64 / n_rot as f64) as f32)
            .collect();

        let n = n_tokens * n_heads * head_dim;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.031).cos()).collect();
        let mut a = vec![0f32; n];
        let mut b = vec![0f32; n];
        rope_neox_asymmetric_ref(&x, &mut a, n_tokens, n_heads, head_dim, n_rot, theta, 17);
        rope_neox_asymmetric_invfreq_ref(
            &x, &mut b, n_tokens, n_heads, head_dim, n_rot, &inv_freq, 17, 1.0,
        );
        let max_err = a.iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        assert!(max_err < 1e-6, "invfreq ref diverges from scalar-theta ref: {max_err:e}");

        // `out_scale` must scale the ROTATED dims and leave the tail alone.
        let mut c = vec![0f32; n];
        rope_neox_asymmetric_invfreq_ref(
            &x, &mut c, n_tokens, n_heads, head_dim, n_rot, &inv_freq, 17, 2.0,
        );
        for t in 0..n_tokens {
            for h in 0..n_heads {
                let base = (t * n_heads + h) * head_dim;
                for i in 0..n_rot {
                    assert!((c[base + i] - 2.0 * b[base + i]).abs() < 1e-5,
                        "out_scale not applied at rotated dim {i}");
                }
                for d in n_rot..head_dim {
                    assert_eq!(c[base + d], x[base + d], "tail dim {d} must be unscaled");
                }
            }
        }
    }
}

#[cfg(all(test, feature = "sycl"))]
pub(crate) mod cov_tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: framework-level kernel wrapper test, no workload
    // coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. Run on a GPU with `--test-threads=1`.
    use super::*;
    use crate::gpu::{DeviceBuffer, GpuDevice};

    /// `GpuDevice` drop shuts the process-wide runtime down, so GPU tests of this binary run one at a time.
    pub(crate) fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn up<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len().max(1)).expect("alloc");
        if !v.is_empty() {
            b.copy_from_host(v).expect("h2d");
        }
        b
    }

    pub(crate) fn down<T: Copy + Default>(b: &DeviceBuffer<T>, n: usize) -> Vec<T> {
        let mut out = vec![T::default(); n];
        b.copy_to_host(&mut out).expect("d2h");
        out
    }

    /// Zero-filled device scratch of `n` elements (large enough that a guessed shape cannot overrun it).
    pub(crate) fn scratch<T: Copy + Default>(gpu: &GpuDevice, n: usize) -> DeviceBuffer<T> {
        up(gpu, &vec![T::default(); n])
    }

    pub(crate) fn bf(x: f32) -> u16 {
        let b = x.to_bits();
        (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16
    }

    pub(crate) fn unbf(u: u16) -> f32 {
        f32::from_bits((u as u32) << 16)
    }

    pub(crate) fn close(name: &str, got: &[f32], exp: &[f32], tol: f32) {
        assert_eq!(got.len(), exp.len(), "{name}: len");
        for (i, (g, e)) in got.iter().zip(exp).enumerate() {
            assert!(g.is_finite() && (g - e).abs() <= tol * (1.0 + e.abs()), "{name}[{i}]: got {g} exp {e}");
        }
    }

    pub(crate) fn vals(n: usize, seed: f32) -> Vec<f32> {
        (0..n).map(|i| ((i as f32) * 0.37 + seed).sin() * 2.0).collect()
    }

    pub(crate) fn sig(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    pub(crate) fn silu_ref(x: f32) -> f32 {
        x * sig(x)
    }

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

    /// U6 DecodeOrderM: `laiath_esimd_sigmoid_rows` row r must be BITWISE equal
    /// to `laiath_esimd_sigmoid` on that row alone (vector-chunk / scalar-tail
    /// split relative to the row start), incl. in place (dst == x).
    #[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn esimd_sigmoid_rows_bitwise_matches_per_row() {
        let _g = gpu_serial();
        let gpu = GpuDevice::init().expect("GPU init");
        for &width in &[1usize, 48, 64, 100, 130, 192] {
            for rows in 1usize..=5 {
                let n = rows * width;
                let x = vals(n, 0.3 + width as f32 * 0.01);
                let dx = up(&gpu, &x);
                let (drow, dref) = (scratch::<f32>(&gpu, n), scratch::<f32>(&gpu, n));
                let rc = unsafe { laiath_esimd_sigmoid_rows(dx.as_ptr(), drow.as_mut_ptr(), rows as i32, width as i32) };
                assert_eq!(rc, 0, "sigmoid_rows rc");
                for r in 0..rows {
                    let rc = unsafe {
                        laiath_esimd_sigmoid(dx.as_ptr().add(r * width), dref.as_mut_ptr().add(r * width), width as i32)
                    };
                    assert_eq!(rc, 0, "sigmoid rc");
                }
                let dinp = up(&gpu, &x);
                let rc = unsafe { laiath_esimd_sigmoid_rows(dinp.as_ptr(), dinp.as_mut_ptr(), rows as i32, width as i32) };
                assert_eq!(rc, 0, "sigmoid_rows in-place rc");
                let (got, want, inp) = (down(&drow, n), down(&dref, n), down(&dinp, n));
                for i in 0..n {
                    assert_eq!(got[i].to_bits(), want[i].to_bits(), "rows={rows} width={width} i={i}");
                    assert_eq!(inp[i].to_bits(), want[i].to_bits(), "in-place rows={rows} width={width} i={i}");
                }
            }
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn elementwise_ops_match_cpu() {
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
            let rc = unsafe { laiath_softmax(dx.as_ptr(), dd.as_mut_ptr(), nrows as i32, ncols as i32) };
            assert_eq!(rc, 0, "softmax rc");
            let got = down(&dd, nrows * ncols);
            for r in 0..nrows {
                let row = &x[r * ncols..(r + 1) * ncols];
                let m = row.iter().cloned().fold(f32::MIN, f32::max);
                let s: f32 = row.iter().map(|v| (v - m).exp()).sum();
                let exp: Vec<f32> = row.iter().map(|v| (v - m).exp() / s).collect();
                close("softmax", &got[r * ncols..(r + 1) * ncols], &exp, 1e-4);
            }
        }

        // in-place scalar ops: scaled_add, mul_scalar, zero, scaled_add_ptr(_m)
        {
            let n = 1024usize;
            let a = vals(n, 0.9);
            let b = vals(n, 2.1);
            let (da, db) = (up(&gpu, &a), up(&gpu, &b));
            assert_eq!(unsafe { laiath_scaled_add(da.as_mut_ptr(), db.as_ptr(), 0.5, n as i32) }, 0);
            let exp: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + 0.5 * y).collect();
            close("scaled_add", &down(&da, n), &exp, 1e-5);
            assert_eq!(unsafe { laiath_esimd_mul_scalar(da.as_mut_ptr(), 2.0, n as i32) }, 0);
            let exp2: Vec<f32> = exp.iter().map(|x| x * 2.0).collect();
            close("mul_scalar", &down(&da, n), &exp2, 1e-5);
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

        // matvec_f32: out[r] = sum_c w[r*ncols+c] * in[c]
        {
            let (nrows, ncols) = (16usize, 128usize);
            let w = vals(nrows * ncols, 0.3);
            let x = vals(ncols, 1.1);
            let (dw, dx, dd) = (up(&gpu, &w), up(&gpu, &x), scratch::<f32>(&gpu, nrows));
            assert_eq!(unsafe { laiath_matvec_f32(dw.as_ptr(), dx.as_ptr(), dd.as_mut_ptr(), nrows as i32, ncols as i32) }, 0);
            let exp: Vec<f32> = (0..nrows).map(|r| (0..ncols).map(|c| w[r * ncols + c] * x[c]).sum()).collect();
            close("matvec_f32", &down(&dd, nrows), &exp, 1e-3);
        }

        // f32 -> bf16, bf16 silu, bf16-out swiglu
        {
            let n = 1024usize;
            let a = vals(n, 0.5);
            let (da, dd) = (up(&gpu, &a), scratch::<u16>(&gpu, n));
            assert_eq!(unsafe { laiath_f32_to_bf16(da.as_ptr(), dd.as_mut_ptr(), n as i32) }, 0);
            let got: Vec<f32> = down(&dd, n).into_iter().map(unbf).collect();
            close("f32_to_bf16", &got, &a, 1e-2);
            let ab: Vec<u16> = a.iter().map(|v| bf(*v)).collect();
            let (db, de) = (up(&gpu, &ab), scratch::<u16>(&gpu, n));
            assert_eq!(unsafe { laiath_esimd_silu_bf16(db.as_ptr(), de.as_mut_ptr(), n as i32) }, 0);
            let got: Vec<f32> = down(&de, n).into_iter().map(unbf).collect();
            let exp: Vec<f32> = ab.iter().map(|u| silu_ref(unbf(*u))).collect();
            close("esimd_silu_bf16", &got, &exp, 2e-2);
            let u = vals(n, 3.0);
            let (dg, du, dout) = (up(&gpu, &a), up(&gpu, &u), scratch::<u16>(&gpu, n));
            assert_eq!(unsafe { laiath_esimd_swiglu_bf16_out(dg.as_ptr(), du.as_ptr(), dout.as_mut_ptr(), n as i32) }, 0);
            let exp: Vec<f32> = a.iter().zip(&u).map(|(g, u)| silu_ref(*g) * u).collect();
            let got: Vec<f32> = down(&dout, n).into_iter().map(unbf).collect();
            close("esimd_swiglu_bf16_out", &got, &exp, 2e-2);
        }

        // rope_neox family: position 0 is the identity rotation.
        {
            let (nt, nh, hd, nr) = (2usize, 2usize, 64usize, 32usize);
            let n = nt * nh * hd;
            let x = vals(n, 0.6);
            let pos = up(&gpu, &vec![0i32; nt]);
            let dx = up(&gpu, &x);
            let dd = scratch::<f32>(&gpu, n);
            let rc = unsafe { laiath_rope_neox(dx.as_ptr(), dd.as_mut_ptr(), pos.as_ptr(), nt as i32, nh as i32, hd as i32, nr as i32, 10000.0) };
            assert_eq!(rc, 0, "rope_neox rc");
            close("rope_neox", &down(&dd, n), &x, 1e-4);
            let dd2 = scratch::<f32>(&gpu, n);
            let rc = unsafe { laiath_rope_neox_asymmetric(dx.as_ptr(), dd2.as_mut_ptr(), nt as i32, nh as i32, hd as i32, nr as i32, 10000.0, 0) };
            assert_eq!(rc, 0, "rope_neox_asymmetric rc");
            close("rope_neox_asymmetric t0", &down(&dd2, n)[..nh * hd], &x[..nh * hd], 1e-4);
            let invf = up(&gpu, &vec![1.0f32; nr / 2]);
            let dd3 = scratch::<f32>(&gpu, n);
            let rc = unsafe { laiath_rope_neox_asymmetric_invfreq(dx.as_ptr(), dd3.as_mut_ptr(), nt as i32, nh as i32, hd as i32, nr as i32, invf.as_ptr(), 0, 1.0) };
            assert_eq!(rc, 0, "rope_neox_asymmetric_invfreq rc");
            close("rope_neox_asymmetric_invfreq t0", &down(&dd3, n)[..nh * hd], &x[..nh * hd], 1e-4);
            let dd4 = scratch::<f32>(&gpu, n);
            let rc = unsafe { laiath_rope_neox_proportional(dx.as_ptr(), dd4.as_mut_ptr(), pos.as_ptr(), nt as i32, nh as i32, hd as i32, nr as i32, 10000.0) };
            assert_eq!(rc, 0, "rope_neox_proportional rc");
            assert!(down(&dd4, n).iter().all(|v| v.is_finite()));
            let sect = up(&gpu, &[4i32, 6, 6]);
            let pos3 = up(&gpu, &vec![0i32; nt * 3]);
            let dd5 = scratch::<f32>(&gpu, n);
            let rc = unsafe { laiath_rope_neox_mrope(dx.as_ptr(), dd5.as_mut_ptr(), pos3.as_ptr(), sect.as_ptr(), nt as i32, nh as i32, hd as i32, nr as i32, 10000.0) };
            assert_eq!(rc, 0, "rope_neox_mrope rc");
            assert!(down(&dd5, n).iter().all(|v| v.is_finite()));
        }

        // top_k_softmax: distinct logits, k=4 -> the four largest indices, weights sum to 1.
        {
            let (n, k) = (64usize, 4usize);
            let logits: Vec<f32> = (0..n).map(|i| ((i * 37) % 64) as f32 * 0.1).collect();
            let (dl, di, dw) = (up(&gpu, &logits), scratch::<i32>(&gpu, k), scratch::<f32>(&gpu, k));
            assert_eq!(unsafe { laiath_top_k_softmax(dl.as_ptr(), di.as_mut_ptr(), dw.as_mut_ptr(), n as i32, k as i32) }, 0);
            let mut have = down(&di, k);
            let w = down(&dw, k);
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap());
            let mut want: Vec<i32> = order[..k].iter().map(|v| *v as i32).collect();
            want.sort();
            have.sort();
            assert_eq!(have, want, "top_k_softmax indices");
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-3, "top_k_softmax weights sum");
        }

        // Smoke (rc == 0, finite output) for the GDN / split / layout wrappers; scratch is far larger than any shape used.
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
            let ids = up(&gpu, &[0i32, 1, 2]);
            let (seq, n_qk, n_v, s_k) = (4i32, 2i32, 4i32, 16i32);
            unsafe {
                assert_eq!(laiath_esimd_geglu(a.as_ptr(), b.as_ptr(), o1.as_mut_ptr(), 256), 0);
                assert_eq!(laiath_esimd_logit_softcap(o1.as_mut_ptr(), 30.0, 256), 0);
                assert_eq!(laiath_esimd_fused_add_rms_norm_f32(o1.as_mut_ptr(), a.as_ptr(), b.as_ptr(), o2.as_mut_ptr(), 2, 256, 1e-6), 0);
                assert_eq!(laiath_esimd_rms_norm_bf16_out(a.as_ptr(), b.as_ptr(), u16b.as_mut_ptr(), 2, 256, 1e-6), 0);
                assert_eq!(laiath_esimd_fused_add_rms_norm_f32_bf16out(o1.as_mut_ptr(), a.as_ptr(), b.as_ptr(), u16c.as_mut_ptr(), 2, 256, 1e-6), 0);
                assert_eq!(laiath_conv1d_depthwise(a.as_ptr(), b.as_ptr(), o1.as_mut_ptr(), 64, 8, 4), 0);
                assert_eq!(laiath_gdn_save_conv_state(a.as_ptr(), o1.as_mut_ptr(), 64, 8, 3), 0);
                assert_eq!(laiath_gdn_save_conv_state_bf16(u16a.as_ptr(), o1.as_mut_ptr(), 64, 8, 3), 0);
                assert_eq!(laiath_transpose_seq_chfirst_f32(a.as_ptr(), o1.as_mut_ptr(), 8, 64), 0);
                assert_eq!(laiath_esimd_transpose_seq_chfirst_f32(a.as_ptr(), o2.as_mut_ptr(), 8, 64), 0);
                assert_eq!(laiath_esimd_transpose_seq_chfirst_bf16(u16a.as_ptr(), u16b.as_mut_ptr(), 8, 64), 0);
                assert_eq!(laiath_qkv_split_expand_seq(a.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), o3.as_mut_ptr(), seq, n_qk, n_v, s_k), 0);
                assert_eq!(laiath_esimd_qkv_split_expand_seq(a.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), o3.as_mut_ptr(), seq, n_qk, n_v, s_k), 0);
                assert_eq!(laiath_esimd_qkv_split_expand_seq_v2(a.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), o3.as_mut_ptr(), seq, n_qk, n_v, s_k), 0);
                assert_eq!(laiath_esimd_qkv_split_expand_seq_bf16(u16a.as_ptr(), u16b.as_mut_ptr(), u16c.as_mut_ptr(), u16d.as_mut_ptr(), seq, n_qk, n_v, s_k), 0);
                assert_eq!(laiath_esimd_qkv_split_expand_seq_bf16_v1(u16a.as_ptr(), u16b.as_mut_ptr(), u16c.as_mut_ptr(), u16d.as_mut_ptr(), seq, n_qk, n_v, s_k), 0);
                assert_eq!(laiath_interleaved_split_qg(a.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), 2, 2, 64), 0);
                assert_eq!(laiath_interleaved_split(a.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), 2, 64), 0);
                assert_eq!(laiath_interleaved_split_bf16(u16a.as_ptr(), u16b.as_mut_ptr(), u16c.as_mut_ptr(), 2, 64), 0);
                assert_eq!(laiath_qkv_split_expand(a.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), o3.as_mut_ptr(), n_qk, n_v, s_k), 0);
                assert_eq!(laiath_conv1d_decode_silu(a.as_ptr(), b.as_ptr(), c.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), 64), 0);
                assert_eq!(laiath_gdn_gate(a.as_ptr(), b.as_ptr(), c.as_ptr(), o1.as_mut_ptr(), 8, 8), 0);
                assert_eq!(laiath_dot_sigmoid(a.as_ptr(), b.as_ptr(), o1.as_mut_ptr(), 256), 0);
                assert_eq!(laiath_kv_write_pos(o1.as_mut_ptr(), a.as_ptr(), 2, 64), 0);
                assert_eq!(laiath_split_cols_f32(a.as_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr(), 4, 64), 0);
                assert_eq!(laiath_embed_bf16_to_f32(u16a.as_ptr(), ids.as_ptr(), o1.as_mut_ptr(), 3, 64, 8), 0);
                assert_eq!(laiath_f32_to_bf16_transpose_thd_to_htd(a.as_ptr(), u16b.as_mut_ptr(), 4, 2, 16, 4 * 16), 0);
                assert_eq!(laiath_f32_to_bf16_transpose_htd_to_thd(a.as_ptr(), u16c.as_mut_ptr(), 2, 4, 16), 0);
                assert_eq!(laiath_transpose_htd_to_thd_f32(a.as_ptr(), o1.as_mut_ptr(), 2, 4, 16), 0);
                assert_eq!(laiath_repeat_kv_bf16(u16a.as_ptr(), u16b.as_mut_ptr(), 1, 2, 4, 16, 4 * 16), 0);
                assert_eq!(laiath_causal_scale_softmax_bf16_out(a.as_ptr(), u16b.as_mut_ptr(), 2, 4, 8, 4, 0.125), 0);
                assert_eq!(laiath_scale_softmax_bf16_out(a.as_ptr(), u16c.as_mut_ptr(), 2, 4, 8, 0.125), 0);
                assert_eq!(laiath_gelu_erf(a.as_ptr(), o2.as_mut_ptr(), 256), 0);
                assert_eq!(laiath_add_row_bias(a.as_ptr(), b.as_ptr(), o1.as_mut_ptr(), 4, 64), 0);
                assert_eq!(laiath_add_row_bias_bf16in(u16a.as_ptr(), b.as_ptr(), o2.as_mut_ptr(), 4, 64), 0);
                assert_eq!(laiath_gelu_tanh_bias_bf16(u16a.as_ptr(), b.as_ptr(), u16d.as_mut_ptr(), 4, 64), 0);
                assert_eq!(laiath_vit_layer_norm(a.as_ptr(), b.as_ptr(), c.as_ptr(), o3.as_mut_ptr(), 4, 64, 1e-6), 0);
            }
            for (nm, buf) in [("o1", &o1), ("o2", &o2), ("o3", &o3)] {
                assert!(down(buf, 256).iter().all(|v| v.is_finite()), "smoke {nm} finite");
            }
        }
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w2 {
    // WP19a (t180 wave 2): trace-wrapper rows of the Q4_K/Q5_K batched matvec, fused MoE and ViT 2D RoPE entries.
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: framework-level kernel wrapper test, no workload
    // coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. Run on a GPU with `--test-threads=1`.
    use super::*;
    use crate::elementwise::cov_tests::{down, gpu_serial, scratch, up, vals};
    use crate::gpu::GpuDevice;

    fn gpu_init() -> GpuDevice {
        GpuDevice::init().unwrap_or_else(|e| panic!("wp19a: GPU init failed (cov tests never skip): {e:?}"))
    }

    /// Zero quantised weights dequantise to 0 (fp16 super-block scale 0), so every output row is 0 by construction;
    /// the output is pre-filled with 7.0 so a kernel that did not write it fails the assert.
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
    fn wp19a_dequant_matvec_k_batched_zero_weights() {
        let _g = gpu_serial();
        let gpu = gpu_init();
        zero_k_batched(&gpu, "q4_k_batched", laiath_dequant_matvec_q4_k_batched, 144);
        zero_k_batched(&gpu, "q5_k_batched", laiath_dequant_matvec_q5_k_batched, 176);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference", model="model-agnostic", feature="M3-batching", exe="none", api="none", judgment="deterministic-assert")]
    #[test]
    fn wp19a_moe_fused_zero_weights_zero_accum() {
        let _g = gpu_serial();
        let gpu = gpu_init();
        let (n_used, inter, hidden, shared) = (2usize, 512usize, 512usize, 512usize);
        // (down_dtype, shexp_dtype): Q5_K/Q8_0 default arms, Q4_K down, Q6_K down + Q6_K shared expert.
        for (down_dtype, shexp_dtype) in [(13, 8), (12, 8), (14, 14)] {
            let w = scratch::<u8>(&gpu, 1 << 20);
            let gate_inp = scratch::<f32>(&gpu, hidden);
            let input = up(&gpu, &vals(hidden, 0.2));
            let accum = up(&gpu, &vec![9.0f32; hidden]);
            let idx = up(&gpu, &[0i32, 1]);
            let ew = up(&gpu, &[0.5f32, 0.5]);
            let s: Vec<_> = (0..9).map(|_| scratch::<f32>(&gpu, 4096)).collect();
            let rc = unsafe {
                laiath_moe_fused(
                    w.as_ptr(), w.as_ptr(), w.as_ptr(), w.as_ptr(), w.as_ptr(), w.as_ptr(),
                    gate_inp.as_ptr(), input.as_ptr(), accum.as_mut_ptr(), idx.as_ptr(), ew.as_ptr(),
                    n_used as i32, inter as i32, hidden as i32, shared as i32,
                    (inter * (hidden / 256) * 144) as i64, (inter * (hidden / 256) * 144) as i64, (hidden * (inter / 256) * 210) as i64,
                    s[0].as_mut_ptr(), s[1].as_mut_ptr(), s[2].as_mut_ptr(), s[3].as_mut_ptr(),
                    s[4].as_mut_ptr(), s[5].as_mut_ptr(), s[6].as_mut_ptr(), s[7].as_mut_ptr(), s[8].as_mut_ptr(),
                    down_dtype, shexp_dtype,
                )
            };
            assert_eq!(rc, 0, "moe_fused rc dtype=({down_dtype},{shexp_dtype})");
            // accum is memset to 0 then gets weighted zero-weight expert outputs: all zero by construction.
            assert!(down(&accum, hidden).iter().all(|v| *v == 0.0), "moe_fused accum dtype=({down_dtype},{shexp_dtype})");
        }
    }
}

/// Q5_K 256-value blocks -> f32 on the device (bit-identical to the f64 reference dequant cast to f32).
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_q5k_blocks_to_f32(packed: *const u8, out: *mut f32, nblocks: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_q5k_blocks_to_f32(packed, out, nblocks) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_q5k_blocks_to_f32(packed, out, nblocks) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("nblocks={nblocks}");
    crate::trace::record("laiath_q5k_blocks_to_f32", "q5_k", "f32", &shape, t0, dur);
    rc
}

// ---------------------------------------------------------------------------------------------------------------
// q4m_dec D: DFlash2 drafter small-op fusion (sycl/dgpu_df2_draft_fuse.cpp). Bit-identical to the unfused chains
// (laiath_esimd_rms_norm x2; laiath_rope_neox_asymmetric + laiath_f32_to_bf16_transpose_thd_to_htd). < 0 = shape
// not supported, caller keeps the unfused chain.
// ---------------------------------------------------------------------------------------------------------------
#[cfg(feature = "sycl")]
pub mod df2_fuse {
    mod ffi {
        unsafe extern "C" {
            pub fn laiath_df2_rms_norm2(xa: *mut f32, wa: *const f32, na: i32, xb: *mut f32, wb: *const f32, nb: i32, ncols: i32, eps: f32) -> i32;
            pub fn laiath_df2_rope_tr(
                q: *const f32, q_dst: *mut u16, hq: i32, q_stride: i32,
                k: *const f32, k_dst0: *mut u16, k_dst1: *mut u16,
                v: *const f32, v_dst0: *mut u16, v_dst1: *mut u16,
                hk: i32, t: i32, d: i32, n_rot: i32, s0: i32, s1: i32, theta: f32, pos_offset: i32) -> i32;
            pub fn laiath_df2_conv_add_rms_norm_bf16out(hidden: *mut f32, sub: *const f32, dyn_: *const f32, base: *const f32, weight: *const f32,
                normed: *mut u16, nrows: i32, ncols: i32, group_size: i32, kernel_size: i32, eps: f32) -> i32;
            pub fn laiath_df2_rms_norm_mt(x: *const f32, w: *const f32, out_f32: *mut f32, out_bf16: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32;
            pub fn laiath_df2_conv_dyn_prepare(h_bf16: *const u16, conv_proj: *const u16, dyn_: *mut f32, base: *const f32,
                out_bf16: *mut u16, q_len: i32, hidden: i32, group_size: i32, kernel_size: i32) -> i32;
            pub fn laiath_df2_rms_norm_multi(regs: *const super::NormRegions, ncols: i32, eps: f32) -> i32;
            pub fn laiath_df2_rope_tr_multi(lay: *const super::RopeLayers, hk: i32, t: i32, d: i32, n_rot: i32, s0: i32,
                theta: f32, pos_offset: i32) -> i32;
        }
    }
    /// q4m_dec G4: at most this many regions / layers per multi launch.
    pub const MULTI_MAX: usize = 8;
    /// `laiath_df2_rms_norm_multi` regions (C layout of `LaiathDf2NormRegions`).
    #[repr(C)]
    pub struct NormRegions { pub x: [*mut f32; MULTI_MAX], pub w: [*const f32; MULTI_MAX], pub rows: [i32; MULTI_MAX], pub n: i32 }
    /// `laiath_df2_rope_tr_multi` layers (C layout of `LaiathDf2RopeLayers`).
    #[repr(C)]
    pub struct RopeLayers { pub k: [*const f32; MULTI_MAX], pub v: [*const f32; MULTI_MAX], pub kd: [*mut u16; MULTI_MAX], pub vd: [*mut u16; MULTI_MAX], pub n: i32 }
    /// q4m_dec G4: in-place RMSNorm of up to 8 regions in one launch, per row bit-identical to `rms_norm2`.
    /// # Safety
    /// Device pointers sized as stated in `regs`.
    pub unsafe fn rms_norm_multi(regs: &NormRegions, ncols: i32, eps: f32) -> i32 {
        traced("laiath_df2_rms_norm_multi", || format!("n={} ncols={ncols}", regs.n),
               || unsafe { ffi::laiath_df2_rms_norm_multi(regs, ncols, eps) })
    }
    /// q4m_dec G4: `rope_tr` (hq 0, one destination each) for up to 8 layers in one launch, bit-identical per element.
    /// # Safety
    /// Device pointers sized as in `rope_tr` for every layer.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rope_tr_multi(lay: &RopeLayers, hk: i32, t: i32, d: i32, n_rot: i32, s0: i32, theta: f32, pos_offset: i32) -> i32 {
        traced("laiath_df2_rope_tr_multi", || format!("n={} hk={hk} t={t} d={d}", lay.n),
               || unsafe { ffi::laiath_df2_rope_tr_multi(lay, hk, t, d, n_rot, s0, theta, pos_offset) })
    }
    #[inline]
    fn traced(name: &'static str, shape: impl FnOnce() -> String, f: impl FnOnce() -> i32) -> i32 {
        if !crate::trace::enabled() {
            return f();
        }
        let t0 = crate::trace::now_ns();
        let rc = f();
        crate::trace::sync_if_enabled();
        let dur = crate::trace::now_ns() - t0;
        crate::trace::record(name, "f32", "f32", &shape(), t0, dur);
        rc
    }
    /// RMSNorm (in place) over rows `xa[na, ncols]` with weight `wa` and `xb[nb, ncols]` with `wb`, one launch.
    /// # Safety
    /// Device pointers sized as stated.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rms_norm2(xa: *mut f32, wa: *const f32, na: i32, xb: *mut f32, wb: *const f32, nb: i32, ncols: i32, eps: f32) -> i32 {
        traced("laiath_df2_rms_norm2", || format!("na={na} nb={nb} ncols={ncols}"),
               || unsafe { ffi::laiath_df2_rms_norm2(xa, wa, na, xb, wb, nb, ncols, eps) })
    }
    /// Neox RoPE of q `[t, hq, d]` / k `[t, hk, d]` (row r at position `pos_offset + r`, full rotation) and bf16
    /// thd->htd stores: q -> `q_dst` (head stride `q_stride`), k -> `k_dst0` (`s0`) and `k_dst1` (`s1`, nullable),
    /// v (nullable, not rotated) -> `v_dst0` (`s0`) and `v_dst1` (`s1`, nullable).
    /// # Safety
    /// Device pointers sized as stated.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rope_tr(
        q: *const f32, q_dst: *mut u16, hq: i32, q_stride: i32,
        k: *const f32, k_dst0: *mut u16, k_dst1: *mut u16,
        v: *const f32, v_dst0: *mut u16, v_dst1: *mut u16,
        hk: i32, t: i32, d: i32, n_rot: i32, s0: i32, s1: i32, theta: f32, pos_offset: i32,
    ) -> i32 {
        traced("laiath_df2_rope_tr", || format!("hq={hq} hk={hk} t={t} d={d}"),
               || unsafe { ffi::laiath_df2_rope_tr(q, q_dst, hq, q_stride, k, k_dst0, k_dst1, v, v_dst0, v_dst1, hk, t, d, n_rot, s0, s1, theta, pos_offset) })
    }
    /// Conv "finish" (phase 1 of `laiath_dflash2_grouped_dyn_conv_f32` on `sub`) + residual add into `hidden` +
    /// RMSNorm -> bf16 `normed`, one launch, bit-identical to the 2-launch chain.
    /// # Safety
    /// Device pointers sized as in the two replaced kernels.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_add_rms_norm_bf16out(hidden: *mut f32, sub: *const f32, dyn_: *const f32, base: *const f32, weight: *const f32,
        normed: *mut u16, nrows: i32, ncols: i32, group_size: i32, kernel_size: i32, eps: f32) -> i32 {
        traced("laiath_df2_conv_add_rms_norm_bf16out", || format!("nrows={nrows} ncols={ncols}"),
               || unsafe { ffi::laiath_df2_conv_add_rms_norm_bf16out(hidden, sub, dyn_, base, weight, normed, nrows, ncols, group_size, kernel_size, eps) })
    }
    /// q4m_dec G3: RMSNorm with 8 threads per row, optional f32 (may alias `x`) and bf16 outputs; draft-only
    /// (not bit-identical to `laiath_esimd_rms_norm`). `ncols % 64 != 0` returns < 0.
    /// # Safety
    /// Device pointers sized `[nrows, ncols]` / `[ncols]`.
    pub unsafe fn rms_norm_mt(x: *const f32, w: *const f32, out_f32: *mut f32, out_bf16: *mut u16, nrows: i32, ncols: i32, eps: f32) -> i32 {
        traced("laiath_df2_rms_norm_mt", || format!("nrows={nrows} ncols={ncols}"),
               || unsafe { ffi::laiath_df2_rms_norm_mt(x, w, out_f32, out_bf16, nrows, ncols, eps) })
    }
    /// q4m_dec G3: conv dyn projection (`h @ conv_proj^T` -> all of `dyn_`) + phase-0 grouped dynamic conv -> bf16,
    /// one launch (draft-only: dyn summation order differs from oneDNN). < 0 = unsupported shape, nothing submitted.
    /// # Safety
    /// Device pointers sized as for the oneDNN matmul + `laiath_dflash2_grouped_dyn_conv_bf16` pair.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_dyn_prepare(h_bf16: *const u16, conv_proj: *const u16, dyn_: *mut f32, base: *const f32,
        out_bf16: *mut u16, q_len: i32, hidden: i32, group_size: i32, kernel_size: i32) -> i32 {
        traced("laiath_df2_conv_dyn_prepare", || format!("q_len={q_len} hidden={hidden}"),
               || unsafe { ffi::laiath_df2_conv_dyn_prepare(h_bf16, conv_proj, dyn_, base, out_bf16, q_len, hidden, group_size, kernel_size) })
    }
}
