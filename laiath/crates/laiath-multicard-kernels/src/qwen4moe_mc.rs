// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Multi-card (2xB70 TP+EP) forks of the qwen4moe kernels at their per-card shapes (KDLL-2a..2d; plan.md 18.3 K2,
//! 18.4 "Forked kernels"). Source: `sycl/mc_qwen4moe_*.cpp`, exported by the `laiath_mc_kernels` library.
//! Each entry is a copy of a single-card laiath-kernels entry restricted to the per-card shape; the single-card
//! entries keep only the single-card shape (DA-31). Every entry returns 0 on success, -4 for bad args (shape, null,
//! alignment, overlap), -1/-2/-3 for a SYCL / std / foreign exception. Not used by the single-card path.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_mc_qwen4moe_gdn_inproj_tp2(
            x: *const f32,
            qkv_sc: *const u16, qkv_va: *const i8, alpha_sc: *const u16, alpha_va: *const i8,
            beta_sc: *const u16, beta_va: *const i8, gate_sc: *const u16, gate_va: *const i8,
            qkv: *mut f32, alpha: *mut f32, beta: *mut f32, gate: *mut f32,
            n_qkv: i32, n_ab: i32, n_gate: i32, k: i32, m: i32) -> i32;
        pub fn laiath_mc_qwen4moe_gdn_core_decode_tp2(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_state: *const f32, state: *mut f32, conv_w: *const f32,
            ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, conv_state_new: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32, m: i32, row_states: *mut f32) -> i32;
        pub fn laiath_mc_qwen4moe_idx_attn_decode_tp2(
            x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
            idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
            fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
            pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
            scale: f32, out: *mut f32, scratch: *mut f32, ctr: *mut u32) -> i32;
        pub fn laiath_mc_qwen4moe_moe_iq4xs_decode_ep(
            x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            hidden: i32, ffn: i32, n_experts: i32, k: i32, expert_base: i32, n_local: i32, shared_ffn: i32) -> i32;
        pub fn laiath_mc_qwen4moe_moe_q4k_decode_ep(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            xr: *mut f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, expert_base: i32, n_local: i32,
            shared_ffn: i32) -> i32;
        pub fn laiath_mc_qwen4moe_moe_q5k_decode_ep(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
            down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            xr: *mut f32, xs: *mut f32, ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32,
            expert_base: i32, n_local: i32, shared_ffn: i32) -> i32;
        pub fn laiath_mc_qwen4moe_moe_iq4_prefill_ep(
            x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            out: *mut f32, scratch: *mut u8, scratch_bytes: i64,
            m: i32, hidden: i32, ffn: i32, n_experts: i32, k: i32, expert_base: i32, n_local: i32) -> i32;
        pub fn laiath_mc_qwen4moe_moe_kq_prefill_ep(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            out: *mut f32, scratch: *mut u8, scratch_bytes: i64,
            m: i32, hidden: i32, ffn: i32, n_experts: i32, k: i32, expert_base: i32, n_local: i32) -> i32;
        pub fn laiath_mc_qwen4moe_moe_q5k_decode_rows_ep(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
            down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            xr: *mut f32, xs: *mut f32, ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32,
            expert_base: i32, n_local: i32, shared_ffn: i32) -> i32;
    }
}

// ------------------------------------------------------------------------------------------------------------------
// GDN decode, TP2 (KDLL-2a; sycl/mc_qwen4moe_gdn.cpp, forked from esimd_qwen4moe_gdn_inproj.cpp and
// esimd_qwen4moe_gdn_core_decode.cpp at c909df022).
// ------------------------------------------------------------------------------------------------------------------

/// Per-card TP2 shape of [`laiath_mc_qwen4moe_gdn_inproj_tp2`] (8 of 16 qk heads, 16 of 32 v heads per card):
/// (n_qkv, n_ab, n_gate, k). The only shape the fork accepts.
pub const GDN_INPROJ_DECODE_SHAPE_TP2: (usize, usize, usize, usize) = (4096, 16, 2048, 2048);

/// Per-card TP2 shape of [`laiath_mc_qwen4moe_gdn_core_decode_tp2`]: (n_qk_heads, n_v_heads, s_k, hidden). The only
/// shape the fork accepts. qkv [4096] = [Q 8x128 | K 8x128 | V 16x128], alpha / beta [16], gate [2048], conv states
/// [4096 * 3], state [16 * 128 * 128], conv_w [4096 * 4], ssm_a / dt_bias [16], ssm_out Q8_0 SOA [2048 rows,
/// K = 2048]; local v head h reads local qk head h % 8. Scratch [`gdn_core_decode_scratch`]`(16)`.
pub const GDN_CORE_DECODE_SHAPE_TP2: (usize, usize, usize, usize) = (8, 16, 128, 2048);

/// Largest row count `m` of the GDN TP2 entries (same bound as the single-card entries).
pub const GDN_TP2_MAX_M: usize = 5;

/// Scratch element counts of [`laiath_mc_qwen4moe_gdn_core_decode_tp2`] for `n_v_heads` v heads of 128, per row:
/// (o_scratch f32 = n_v * 128, part_scratch f32 = n_v * 64). The TP2 call uses `gdn_core_decode_scratch(16)`.
pub const fn gdn_core_decode_scratch(n_v_heads: usize) -> (usize, usize) {
    (n_v_heads * 128, n_v_heads * 64)
}

/// f32 elements of one row-state slot of the TP2 core for `n_qk_heads` (v heads 2 n_qk): state 2 n_qk * 128 * 128 +
/// conv tail 4 n_qk * 128 * 3 (`gdn_row_state_slot_f32(8)` for the TP2 call).
pub const fn gdn_row_state_slot_f32(n_qk_heads: usize) -> usize {
    2 * n_qk_heads * 128 * 128 + 4 * n_qk_heads * 128 * 3
}

/// TP2 fork of laiath-kernels `laiath_qwen4moe_gdn_inproj_decode`, over `m` rows (1..=[`GDN_TP2_MAX_M`]): four
/// Q8_0 SOA matvecs over the same x in ONE launch, qkv[r] = Wqkv[r] . x, alpha / beta[r] (r < n_ab),
/// gate[r] = Wgate[r] . x. x f32 [m][k]; weights in place (scales fp16 [rows * k / 32], values int8 [rows * k]);
/// outputs f32 [m][rows]. Fixed-order reductions, no atomics (deterministic); row r of an m-row call equals an
/// m = 1 call on x[r] bit for bit. Only (n_qkv, n_ab, n_gate, k) = [`GDN_INPROJ_DECODE_SHAPE_TP2`]; any other shape,
/// m outside 1..=5, a null pointer, a weight pointer not 64 B aligned, x not 16 B aligned or an output not 4 B
/// aligned returns -4 without launching. Runs on the calling thread's bound execution-context queue.
///
/// # Safety
/// Device pointers of the sizes above on the active queue's device.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_mc_qwen4moe_gdn_inproj_tp2(
    x: *const f32,
    qkv_sc: *const u16, qkv_va: *const i8, alpha_sc: *const u16, alpha_va: *const i8,
    beta_sc: *const u16, beta_va: *const i8, gate_sc: *const u16, gate_va: *const i8,
    qkv: *mut f32, alpha: *mut f32, beta: *mut f32, gate: *mut f32,
    n_qkv: i32, n_ab: i32, n_gate: i32, k: i32, m: i32) -> i32 {
    unsafe {
        raw::laiath_mc_qwen4moe_gdn_inproj_tp2(
            x, qkv_sc, qkv_va, alpha_sc, alpha_va, beta_sc, beta_va, gate_sc, gate_va,
            qkv, alpha, beta, gate, n_qkv, n_ab, n_gate, k, m)
    }
}

/// TP2 fork of laiath-kernels `laiath_qwen4moe_gdn_core_decode` (conv1d + SiLU, q / k L2 norm, gated delta rule on
/// the f32 state in place, RMSNorm * ssm_norm * sigmoid(gate), Q8_0 ssm_out projection; two launches) at
/// (n_qk_heads, n_v_heads, s_k, hidden) = [`GDN_CORE_DECODE_SHAPE_TP2`] only. `out` [m][2048] is this card's
/// partial of the ssm_out projection (its 16 v heads); the caller all-reduces it. conv_state / conv_state_new are
/// distinct (ping-pong). Scratch per row [`gdn_core_decode_scratch`]`(16)`, no zeroing needed. `m` in
/// 1..=[`GDN_TP2_MAX_M`]: rows run in order on one state; `row_states` (null = off, ignored at m = 1) receives the
/// state after each row t < m - 1 in slots of [`gdn_row_state_slot_f32`]`(8)` floats. Any other shape, a null or
/// misaligned pointer (16 B: qkv, gate, conv states, state, conv_w, ssm_norm, scratch, row_states; 64 B: ssm_out;
/// 4 B: the rest) or overlapping written / read ranges returns -4 without launching.
///
/// # Safety
/// Device pointers of the sizes above on the active queue's device.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_mc_qwen4moe_gdn_core_decode_tp2(
    qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
    conv_state: *const f32, state: *mut f32, conv_w: *const f32,
    ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
    ssm_out_scales: *const u16, ssm_out_values: *const i8,
    out: *mut f32, conv_state_new: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
    n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32, m: i32, row_states: *mut f32) -> i32 {
    unsafe {
        raw::laiath_mc_qwen4moe_gdn_core_decode_tp2(
            qkv, alpha, beta, gate, conv_state, state, conv_w, ssm_a, dt_bias, ssm_norm,
            ssm_out_scales, ssm_out_values, out, conv_state_new, o_scratch, part_scratch,
            n_qk_heads, n_v_heads, s_k, hidden, m, row_states)
    }
}

// ------------------------------------------------------------------------------------------------------------------
// FA-layer indexer group + sparse FA decode, TP2 (KDLL-2b; sycl/mc_qwen4moe_attn.cpp, forked from
// esimd_qwen4moe_idx_attn_decode.cpp at c909df022).
// ------------------------------------------------------------------------------------------------------------------

/// Per-card TP2 FA shape of [`laiath_mc_qwen4moe_idx_attn_decode_tp2`]: (n_heads, n_kv, kv_stride, head_dim) (8 of 16
/// q heads, 1 of 2 kv heads per card; the K / V pools hold the card's kv head only). The only FA shape the fork
/// accepts; the indexer (4 heads x 128, replicated) is the single-card one.
pub const IDX_ATTN_DECODE_SHAPE_TP2: (usize, usize, usize, usize) = (8, 1, 256, 256);

/// Fixed f32 scratch elements of [`laiath_mc_qwen4moe_idx_attn_decode_tp2`] (the source entry's layout, unchanged by
/// the fork; the scores region of `max_ctx / 4` groups follows, see [`idx_attn_decode_tp2_scratch`]).
pub const IDX_ATTN_DECODE_TP2_SCRATCH_FIXED_F32: usize = 145_408;
/// u32 arrival-ticket elements of [`laiath_mc_qwen4moe_idx_attn_decode_tp2`] (zeroed once at allocation).
pub const IDX_ATTN_DECODE_TP2_CTR_U32: usize = 128;
/// Largest `max_ctx` the fork serves (pos < 2^20).
pub const IDX_ATTN_DECODE_TP2_MAX_CTX: usize = 1 << 20;

/// Scratch element counts of [`laiath_mc_qwen4moe_idx_attn_decode_tp2`] for every pos < `max_ctx`: (scratch f32,
/// ctr u32). scratch = fixed part + roundup(max_ctx / 4, 64) + 64 scores (the select reads up to 31 floats past n_vis).
pub fn idx_attn_decode_tp2_scratch(max_ctx: usize) -> (usize, usize) {
    (IDX_ATTN_DECODE_TP2_SCRATCH_FIXED_F32 + (max_ctx / 4).div_ceil(64) * 64 + 64, IDX_ATTN_DECODE_TP2_CTR_U32)
}

/// Why [`laiath_mc_qwen4moe_idx_attn_decode_tp2`] cannot serve this per-card model / context (None: it can). The same
/// argument limits as the entry checks (it would return -4), so a caller can fail at allocation time. MC-own: does
/// not depend on the single-card `idx_attn_decode_unsupported`, which accepts the single-card heads only.
#[allow(clippy::too_many_arguments)]
pub fn idx_attn_decode_tp2_unsupported(
    max_ctx: usize, page_size: usize, hidden: usize, n_heads: usize, n_kv: usize, head_dim: usize, top_g: usize,
) -> Option<String> {
    if max_ctx == 0 || max_ctx > IDX_ATTN_DECODE_TP2_MAX_CTX {
        return Some(format!("max_ctx {max_ctx} outside 1..={IDX_ATTN_DECODE_TP2_MAX_CTX}"));
    }
    if page_size != 64 {
        return Some(format!("page_size {page_size} != 64"));
    }
    let (nh, nkv, _, hd) = IDX_ATTN_DECODE_SHAPE_TP2;
    if hidden != 2048 || n_heads != nh || n_kv != nkv || head_dim != hd {
        return Some(format!(
            "hidden {hidden} / n_heads {n_heads} / n_kv {n_kv} / head_dim {head_dim} != 2048 / {nh} / {nkv} / {hd} (per-card TP2)"));
    }
    if top_g == 0 || top_g > 512 {
        return Some(format!("top_g {top_g} outside 1..=512"));
    }
    None
}

/// TP2 fork of laiath-kernels `laiath_qwen4moe_idx_attn_decode` (m = 1; four launches: indexer q / k bf16 matvecs +
/// q_prep / kwrite (+ pooled key when pos % 4 == 3), group scores, top-`top_g` group select, GQA-8 sparse FA +
/// split-K combine) at (n_heads, n_kv, kv_stride) = (8, 1, 256) only ([`IDX_ATTN_DECODE_SHAPE_TP2`]): fa_q / out f32
/// [8, 256]; k_pool / v_pool paged bf16 rows of 256 (this card's kv head), `pool_rows` rows; the indexer inputs and
/// idx_pool row(pos) writes are the single-card ones (replicated per card). Head h of rank r equals single-card head
/// 8 r + h bit for bit. Scratch [`idx_attn_decode_tp2_scratch`]`(max_ctx)` (no zeroing; ctr zeroed once, one call at
/// a time per ctr). Fixed-order reductions, no float atomics (deterministic). Only hidden 2048, page 64, top_g
/// 1..=512, n_rot 64, freq_base 1e7, eps 1e-6, scale 1/16, pos < 2^20 with pos / 64 < n_blocks, pool_rows 64..=2^24;
/// any other value (the single-card 16 / 2 / 512 heads included), a null or misaligned pointer (64 B k_pool, v_pool;
/// 16 B the rest) returns -4 without launching. Runs on the calling thread's bound execution-context queue.
///
/// # Safety
/// Device pointers of the sizes above on the active queue's device.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_mc_qwen4moe_idx_attn_decode_tp2(
    x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
    idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
    fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
    pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
    scale: f32, out: *mut f32, scratch: *mut f32, ctr: *mut u32) -> i32 {
    unsafe {
        raw::laiath_mc_qwen4moe_idx_attn_decode_tp2(
            x, iq_w, ik_w, q_norm, k_norm, idx_pool, block_table, fa_rank, n_blocks, page_size,
            fa_q, k_pool, v_pool, kv_stride, pool_rows, pos, top_g, n_heads, n_kv, hidden, n_rot, freq_base, eps,
            scale, out, scratch, ctr)
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Fused MoE decode, EP (expert range) + TP2 shared expert (KDLL-2c; sycl/mc_qwen4moe_moe_decode.cpp, forked from
// esimd_qwen4moe_moe_decode.cpp, esimd_qwen4moe_moe_kq_decode.cpp and esimd_qwen4moe_moe_q5k_decode.cpp at c909df022).
// `MoeEp` and the three wrappers are copied from laiath-kernels src/qwen4moe.rs (the laiath-kernels copies stay
// until WP-R2b removes them); the wrappers call the forks.
// ------------------------------------------------------------------------------------------------------------------

/// EP / TP2 parameters of the fused MoE decode forks (KD3). `n_router` = router width (top-8 + softmax over all of
/// it, global weights; 256), the card holds routed experts `[expert_base, expert_base + n_local)` (its routed weight
/// tensors hold exactly `n_local` experts, card expert e = global id expert_base + e), and the shared expert has
/// `shared_ffn` intermediate rows (512 single card, 256 on a TP2 rank: its down output is a partial sum).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeEp {
    pub n_router: usize,
    pub expert_base: usize,
    pub n_local: usize,
    pub shared_ffn: usize,
}

impl MoeEp {
    /// The single-card values: every router expert local, shared expert at `shared_ffn`.
    pub fn single(n_router: usize, shared_ffn: usize) -> Self {
        Self { n_router, expert_base: 0, n_local: n_router, shared_ffn }
    }
    /// True when the fused decode forks take these values at (hidden, ffn, k): (2048, 512, 8), n_router 256,
    /// `1 <= n_local`, `expert_base + n_local <= 256`, shared_ffn 512 or 256.
    pub fn decode_ok(&self, hidden: usize, ffn: usize, k: usize) -> bool {
        (hidden, ffn, self.n_router, k) == laiath_kernels::qwen4moe::MOE_IQ4XS_DECODE_SHAPE
            && self.n_local >= 1
            && self.expert_base + self.n_local <= self.n_router
            && matches!(self.shared_ffn, 512 | 256)
    }
    /// True when the grouped prefill entries (routed part only, KD3b `_ep`) take these values at (hidden, ffn, k):
    /// (2048, 512, 8), n_router 256, `1 <= n_local`, `expert_base + n_local <= 256` (the shared expert runs apart).
    pub fn routed_ok(&self, hidden: usize, ffn: usize, k: usize) -> bool {
        (hidden, ffn, self.n_router, k) == laiath_kernels::qwen4moe::MOE_IQ4_PREFILL_SHAPE
            && self.n_local >= 1
            && self.expert_base + self.n_local <= self.n_router
    }
}

/// EP / TP2 fork of laiath-kernels `laiath_qwen4moe_moe_iq4xs_decode_ep` (three launches, m = 1). `n_experts` =
/// router width; the routed weights hold `n_local` experts; an expert outside the range of this card adds nothing
/// (its act rows are written 0); `idx` / `wgt` hold the global top-8 after the call; shared expert at `shared_ffn`
/// rows (scratch `sha` [shared_ffn]; Q8_0 scale planes 16 B aligned at 256). `out` = local routed experts + this
/// card's shared-expert part (sum over cards = the single-card output). At (expert_base 0, n_local 256, shared_ffn
/// 512) it equals the single-card base entry bit for bit. Any other shape, a null or misaligned pointer returns -4
/// without launching. Runs on the calling thread's bound execution-context queue.
///
/// # Safety
/// Device pointers of the source entry's sizes on the active queue's device, routed weights for `n_local` experts
/// and shared weights of `shared_ffn` rows.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_mc_qwen4moe_moe_iq4xs_decode_ep(
    x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
    down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    hidden: i32, ffn: i32, n_experts: i32, k: i32, expert_base: i32, n_local: i32, shared_ffn: i32) -> i32 {
    unsafe {
        raw::laiath_mc_qwen4moe_moe_iq4xs_decode_ep(
            x, router_w, gate_exps, up_exps, down_d, down_dmin, down_scales, down_qh, down_qs,
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
            out, logits, idx, wgt, act, sha, ssc, hidden, ffn, n_experts, k, expert_base, n_local, shared_ffn)
    }
}

/// EP / TP2 fork of laiath-kernels `laiath_qwen4moe_moe_q4k_decode_ep`; contract as
/// [`laiath_mc_qwen4moe_moe_iq4xs_decode_ep`] (scratch also `xr` [2048]). The integer ticket counter is the fork's
/// own: exec-ctx scratch `mc.qwen4moe.moe_kq_decode.ctr` when a context is bound, else one per (context, device).
///
/// # Safety
/// As [`laiath_mc_qwen4moe_moe_iq4xs_decode_ep`].
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_mc_qwen4moe_moe_q4k_decode_ep(
    x: *const f32, router_w_bf16: *const u16,
    gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
    up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
    down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    xr: *mut f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, expert_base: i32, n_local: i32,
    shared_ffn: i32) -> i32 {
    unsafe {
        raw::laiath_mc_qwen4moe_moe_q4k_decode_ep(
            x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs,
            down_d, down_dmin, down_scales, down_qh, down_qs,
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
            out, logits, idx, wgt, act, sha, ssc, xr, hidden, ffn, n_experts, k, expert_base, n_local, shared_ffn)
    }
}

/// EP / TP2 fork of laiath-kernels `laiath_qwen4moe_moe_q5k_decode_ep`; contract as
/// [`laiath_mc_qwen4moe_moe_iq4xs_decode_ep`] (scratch also `xr` [2048], `xs` [64], `ctr` u32 [1] zeroed once at
/// allocation; one call at a time per scratch set).
///
/// # Safety
/// As [`laiath_mc_qwen4moe_moe_iq4xs_decode_ep`].
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_mc_qwen4moe_moe_q5k_decode_ep(
    x: *const f32, router_w_bf16: *const u16,
    gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
    up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
    down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    xr: *mut f32, xs: *mut f32, ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32,
    expert_base: i32, n_local: i32, shared_ffn: i32) -> i32 {
    unsafe {
        raw::laiath_mc_qwen4moe_moe_q5k_decode_ep(
            x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qh, gate_qs,
            up_d, up_dmin, up_scales, up_qh, up_qs, down_ql, down_qh, down_scales, down_d,
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
            out, logits, idx, wgt, act, sha, ssc, xr, xs, ctr, hidden, ffn, n_experts, k, expert_base, n_local,
            shared_ffn)
    }
}

// ------------------------------------------------------------------------------------------------------------------
// MoE grouped prefill (IQ4_XS / Q4_K) and Q5_K m-row decode, EP (KDLL-2d; sycl/mc_qwen4moe_moe_prefill.cpp, forked from
// esimd_qwen4moe_moe_{iq4_prefill,kq_prefill,q5k_rows}.cpp at c909df022, KD3b ae70a62c9). Wrappers copied from
// laiath-kernels src/qwen4moe.rs :1504-1584 at c909df022 without `traced!`.
// ------------------------------------------------------------------------------------------------------------------

/// Byte offsets of the global top-8 ids and weights (i32 / f32 `[m, 8]`) inside the scratch of
/// [`laiath_mc_qwen4moe_moe_iq4_prefill_ep`] / [`laiath_mc_qwen4moe_moe_kq_prefill_ep`] after a call (copy of
/// laiath-kernels `qwen4moe::moe_prefill_topk_offsets`): the kernel `layout(m)` puts logits `[m, 256]` first, then
/// idx, then wgt (each rounded up to 256 bytes). The scratch size is laiath-kernels
/// `qwen4moe::moe_{iq4,kq}_prefill_scratch_bytes(m)` (the same `layout(m)` formula).
pub fn moe_prefill_topk_offsets(m: usize) -> (usize, usize) {
    let up = |v: usize| (v + 255) & !255;
    let idx = up(m * 256 * 4);
    (idx, idx + up(m * 8 * 4))
}

/// EP fork of laiath-kernels `laiath_qwen4moe_moe_iq4_prefill_ep` (six launches, `1 <= m <= 2048`, routed part
/// only): `n_experts` = router width (256; top-8 + softmax over all of it, global weights; the scratch idx / wgt at
/// [`moe_prefill_topk_offsets`] hold the global top-8); the routed weights hold `n_local` experts (card expert e =
/// global id `expert_base + e`); `out` = the routed sum over the experts of this card only (a row with no local slot
/// is 0). At (expert_base 0, n_local 256) it equals the single-card base entry bit for bit. `expert_base < 0`,
/// `n_local < 1`, `expert_base + n_local > 256`, any other shape, a null / misaligned pointer or too small a scratch
/// returns -4 without launching. Runs on the calling thread's bound execution-context queue.
///
/// # Safety
/// As laiath-kernels `laiath_qwen4moe_moe_iq4_prefill`, with routed weights for `n_local` experts, on the device of
/// the active queue.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_mc_qwen4moe_moe_iq4_prefill_ep(
    x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
    down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
    out: *mut f32, scratch: *mut u8, scratch_bytes: i64,
    m: i32, hidden: i32, ffn: i32, n_experts: i32, k: i32, expert_base: i32, n_local: i32) -> i32 {
    unsafe {
        raw::laiath_mc_qwen4moe_moe_iq4_prefill_ep(
            x, router_w, gate_exps, up_exps, down_d, down_dmin, down_scales, down_qh, down_qs,
            out, scratch, scratch_bytes, m, hidden, ffn, n_experts, k, expert_base, n_local)
    }
}

/// EP fork of laiath-kernels `laiath_qwen4moe_moe_kq_prefill_ep`; contract as
/// [`laiath_mc_qwen4moe_moe_iq4_prefill_ep`] (bf16 router, Q4_K gate / up SOA planes, Q5_K down SOA planes).
///
/// # Safety
/// As laiath-kernels `laiath_qwen4moe_moe_kq_prefill`, with routed weights for `n_local` experts, on the device of
/// the active queue.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_mc_qwen4moe_moe_kq_prefill_ep(
    x: *const f32, router_w_bf16: *const u16,
    gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
    up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
    down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
    out: *mut f32, scratch: *mut u8, scratch_bytes: i64,
    m: i32, hidden: i32, ffn: i32, n_experts: i32, k: i32, expert_base: i32, n_local: i32) -> i32 {
    unsafe {
        raw::laiath_mc_qwen4moe_moe_kq_prefill_ep(
            x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs,
            down_d, down_dmin, down_scales, down_qh, down_qs, out, scratch, scratch_bytes, m, hidden, ffn, n_experts, k,
            expert_base, n_local)
    }
}

/// EP / TP2 fork of laiath-kernels `laiath_qwen4moe_moe_q5k_decode_rows_ep`: row r equals
/// [`laiath_mc_qwen4moe_moe_q5k_decode_ep`] on row r bit for bit (same EP values); `2 <= m <= 5` (m = 1 returns -4);
/// scratch per row as the single-card m-row form (sha row stride stays 512 floats; ctr u32 [m] zeroed once at
/// allocation, reset by every call).
///
/// # Safety
/// As laiath-kernels `laiath_qwen4moe_moe_q5k_decode_rows`, routed weights for `n_local` experts, shared weights of
/// `shared_ffn` rows, on the device of the active queue.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_mc_qwen4moe_moe_q5k_decode_rows_ep(
    x: *const f32, router_w_bf16: *const u16,
    gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
    up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
    down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    xr: *mut f32, xs: *mut f32, ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32,
    expert_base: i32, n_local: i32, shared_ffn: i32) -> i32 {
    unsafe {
        raw::laiath_mc_qwen4moe_moe_q5k_decode_rows_ep(
            x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qh, gate_qs,
            up_d, up_dmin, up_scales, up_qh, up_qs, down_ql, down_qh, down_scales, down_d,
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
            out, logits, idx, wgt, act, sha, ssc, xr, xs, ctr, hidden, ffn, n_experts, k, m, expert_base, n_local,
            shared_ffn)
    }
}
