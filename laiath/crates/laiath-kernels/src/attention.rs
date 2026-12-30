// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for attention SYCL kernels.
// @laiath-trace-BEGIN (auto-generated; regenerate by parsing extern "C" blocks and generating mod raw + timing wrappers)
#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        /// DPAS prefill attention (XMX accelerated, for seq_q >= 8).
        /// q_start_pos: absolute position of first Q token (0 for fresh prefill,
        /// session.pos for continuation prefill).
        pub fn laiath_gqa_attention_prefill_dpas(q: *const f32, k: *const f32, v: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32) -> i32;
        pub fn laiath_gqa_attention(q: *const f32, k: *const f32, v: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32) -> i32;
        /// GQA Non-causal Cross-Attention for the DFlash draft model.
        ///
        /// Every query position attends to ALL key positions (no causal mask).
        /// Inputs are BF16 (stored as `u16` bit patterns, same layout as
        /// safetensors BF16); output is F32.
        ///
        /// **Layout is head-major, and the caller must pre-expand K/V from
        /// `n_kv_heads` to `n_q_heads` via `laiath_repeat_kv_bf16` before
        /// invoking this kernel.** `n_kv_heads` is accepted for signature
        /// clarity + debug validation (`n_q_heads % n_kv_heads == 0`).
        ///
        /// * `q_bf16`: `[n_q_heads, seq_q, head_dim]`  BF16
        /// * `k_bf16`: `[n_q_heads, seq_k, head_dim]`  BF16  (seq_k = ctx_len + seq_q)
        /// * `v_bf16`: `[n_q_heads, seq_k, head_dim]`  BF16
        /// * `dst`:    `[n_q_heads, seq_q, head_dim]`  F32
        /// * `scale`:  typically `1.0 / sqrt(head_dim)`
        pub fn laiath_gqa_attention_noncausal(q_bf16: *const u16, k_bf16: *const u16, v_bf16: *const u16, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32) -> i32;
        /// `laiath_gqa_attention_noncausal` plus a causal-tail parameter
        /// (DSpine block-causal draft attention). Same layout contract.
        ///
        /// * `causal_tail == 0`: non-causal; the exact launch sequence of
        ///   `laiath_gqa_attention_noncausal` (which forwards here with 0).
        /// * `causal_tail == seq_q` (`<= seq_k`): the last `seq_q` K/V rows are
        ///   the query block; query row `i` sees K/V rows `0..=(seq_k - seq_q) + i`.
        /// * anything else: returns -2.
        pub fn laiath_gqa_attention_noncausal_ct(q_bf16: *const u16, k_bf16: *const u16, v_bf16: *const u16, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, causal_tail: i32) -> i32;
        /// ViT tiled/flash NONCAUSAL attention (Qwen3.5/3.6-VL vision Phase 4).
        /// Plain MHA (n_q_heads == n_kv_heads, no GQA), head_dim=72 (padded to
        /// 80 in-register only — host buffers stay real 72-wide). Every Q tile
        /// sweeps ALL KV chunks (no causal skip). Q/K/V are BF16 (`u16` bit
        /// patterns, head-major layout); output is F32.
        ///
        /// * `q_bf16`: `[n_heads, q_row_count, head_dim]` HEAD-MAJOR, BF16 (Q-TILE)
        /// * `k_bf16`/`v_bf16`: `[n_heads, p, head_dim]` HEAD-MAJOR, BF16 (FULL P)
        /// * `dst`: `[n_heads, q_row_count, head_dim]` HEAD-MAJOR, F32 (Q-TILE)
        /// * `p`: K/V sequence length (real, unpadded)
        /// * `q_row_count`: K2 — # of Q rows this call owns; Q/dst buffers are
        ///   `q_row_count`-tall, K/V stay `p`-tall. For an untiled full-P call,
        ///   pass `q_row_count == p`.
        /// * `scale`: `1/sqrt(head_dim)`, FFI-provided (never hard-coded)
        pub fn laiath_vit_flash_attn_noncausal(q_bf16: *const u16, k_bf16: *const u16, v_bf16: *const u16, dst: *mut f32, p: i32, q_row_count: i32, n_heads: i32, head_dim: i32, scale: f32) -> i32;
        /// V2 multi-Q LGRF paged variant. Same algorithm + dispatch table as
        /// non-paged; K/V reads go through `block_table[logical_page] →
        /// kv_pool_{k,v}`. Caller pre-offsets `kv_pool_k/v` to the current
        /// FA layer slice (Option X reader convention).
        ///
        /// `window_len`: 0 = causal-only (Qwen). > 0 = SWA band-mask
        /// (Gemma 4 SWA layers): K/V positions older than
        /// `q_pos - window_len + 1` are masked to -INF per qi.
        pub fn laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, q_head_per_t: i32, sp_blk_size: i32, chunk_size: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32) -> i32;
        /// WP-DK2KB K6: `_multiq_v2_lgrf_paged` with the attention output gate
        /// folded into phase2: `dst[i] = sigmoid(gate[i]) * o[i]`, `gate` laid
        /// out like `dst`. Bit-identical to the ungated call followed by
        /// `laiath_esimd_sigmoid_mul(gate, dst, dst, n)`. head_dim 128 only;
        /// any other head_dim (or null gate) returns 1 before any launch.
        pub fn laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, q_head_per_t: i32, sp_blk_size: i32, chunk_size: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32, gate: *const f32) -> i32;
        /// Muse-Glimmer decode attention (esimd_muse_glimmer_decode_attn_gated_lgrf.cpp, LGRF lib): the argument
        /// list of `_multiq_v2_lgrf_paged_gated` (q_head_per_t, sp_blk_size, chunk_size, fa_layer_rank unused),
        /// `dst = sigmoid(gate) * attention`. Serves seq_q 1, 32/2/128, page 64, window 0 or 2048,
        /// attend_len = pos_start + 1 in 1..=8192; returns 1 for anything else and 2 when the attended span
        /// (attend_len, or window when attend_len > window) is shorter than the crossover, both before any launch.
        /// part_* need 32 * ceil(span / 64) slots (at most 4096).
        pub fn laiath_muse_glimmer_decode_attn_gated_lgrf(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, q_head_per_t: i32, sp_blk_size: i32, chunk_size: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32, gate: *const f32) -> i32;
        /// `laiath_muse_glimmer_decode_attn_gated_lgrf` with an explicit shortest span (`min_span <= 1` serves
        /// every span); used by the reference / R2R tests and the crossover bench.
        pub fn laiath_muse_glimmer_decode_attn_gated_lgrf_span(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, window_len: i32, gate: *const f32, min_span: i32) -> i32;
        /// Muse-Glimmer m-row verify attention (esimd_muse_glimmer_verify_attn_gated_lgrf.cpp, LGRF lib): rows r in
        /// 0..m at positions pos_start + r, `dst[r] = sigmoid(gate[r]) * attention(q[r])` over keys
        /// [lo_r, pos_start + r] (window 0 or 2048). q / gate / dst f32 [m][32][128]. Serves m 1..=16, 32/2/128,
        /// page 64, pos_start + m <= 131072; part_* capacity `part_slots` floats (part_out: times 128), m * 4096
        /// always enough. Row r depends only on its own query / gate and position (bit-equal across m, run to run).
        /// Returns -1 (declined, nothing launched or written) for anything else; -2..-4 exceptions.
        pub fn laiath_muse_glimmer_verify_attn_gated_lgrf(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, part_slots: i32, m: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, window_len: i32, gate: *const f32) -> i32;
        /// Muse-Glimmer m-row verify attention, K / V of a chunk shared by the rows
        /// (esimd_muse_glimmer_verify_attn_rows_gated_lgrf.cpp, LGRF lib): same function, arguments, declines and
        /// part-buffer sizing as `laiath_muse_glimmer_verify_attn_gated_lgrf`; row r bit-equal to that entry's row r
        /// (so to its m = 1 launch at pos_start + r). The verify forward calls it; single-token decode keeps the first.
        pub fn laiath_muse_glimmer_verify_attn_rows_gated_lgrf(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, part_slots: i32, m: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, window_len: i32, gate: *const f32) -> i32;
        /// R2R: N-session decode-order form of the paged v2 LGRF decode SDP
        /// (seq_q=1 per session). Session s's dst row is bit-equal to the 1-session
        /// `_multiq_v2_lgrf_paged` call with seq_q=1, q_head_per_t, and
        /// sp_blk_size = chunk_size = cs_arr[s]. Device arrays of length
        /// n_sessions. Returns 1 for an unsupported shape (no launch).
        pub fn laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess(
            q: *const f32, dst: *mut f32,
            part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
            part_session_stride: i32,
            n_sessions: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
            scale: f32, q_head_per_t: i32, max_chunk_num: i32,
            kv_pool_k_arr: *const *const u16, kv_pool_v_arr: *const *const u16,
            block_table_arr: *const *const i32,
            attend_arr: *const i32, cs_arr: *const i32,
            page_size: i32,
        ) -> i32;
        /// t253: grouped-rows form of the call above (no q_head_per_t, plus
        /// rows_per_group R in 1..4, n_sessions % R == 0). Pseudo-sessions
        /// [g*R, g*R+R) must share pool, block-table pointers and cs; each
        /// group's KV chunk is read once for its R rows. dst is bit-equal to
        /// the per-session call. R = 1 runs the per-session kernel.
        pub fn laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess_rows(
            q: *const f32, dst: *mut f32,
            part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
            part_session_stride: i32,
            n_sessions: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
            scale: f32, rows_per_group: i32, max_chunk_num: i32,
            kv_pool_k_arr: *const *const u16, kv_pool_v_arr: *const *const u16,
            block_table_arr: *const *const i32,
            attend_arr: *const i32, cs_arr: *const i32,
            page_size: i32,
        ) -> i32;
        /// R2R FIX1: N-session decode-order form of
        /// `laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged` (seq_q=1,
        /// window_len=0). Serves session s only when `cs_arr[s] < 0`, with
        /// chunk_size = -cs_arr[s]; its dst row is then bit-equal to the
        /// 1-session call with that chunk_size. Sessions with `cs_arr[s] >= 0`
        /// are left untouched (the v2_lgrf nsess entry serves them). Device
        /// arrays of length n_sessions. Returns 1 for an unsupported shape.
        pub fn laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess(
            q: *const f32, dst: *mut f32,
            part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
            part_session_stride: i32,
            n_sessions: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
            scale: f32, max_chunk_num: i32,
            kv_pool_k_arr: *const *const u16, kv_pool_v_arr: *const *const u16,
            block_table_arr: *const *const i32,
            attend_arr: *const i32, cs_arr: *const i32,
            page_size: i32,
        ) -> i32;
        /// Paged ESIMD bf16 KV decode (P2.2-c). Caller pre-offsets
        /// `kv_pool_k/v` to the current FA layer slice (Option X); this kernel
        /// does NOT consume `fa_layer_rank`.
        ///
        /// `window_len`: see `_multiq_v2_lgrf_paged` doc.
        pub fn laiath_esimd_gqa_attention_bf16_kv_decode_paged(q: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32) -> i32;
        /// Paged variant of the two-phase chunked decode (P2.2-c). Phase2
        /// touches no K/V so remains flat — the paged chunked wrapper reuses
        /// the flat phase2 kernel for the reduction.
        ///
        /// `window_len`: see `_multiq_v2_lgrf_paged` doc.
        pub fn laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, chunk_size: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32) -> i32;
        /// Phase1 of the paged two-phase chunked decode (P2.2-c), exposed
        /// standalone so callers can drive phase1+phase2 independently (e.g.
        /// for kernel ULTs). `seq_q` must be exactly 1. Caller supplies
        /// `chunk_num` (== `ceil(attend_len / chunk_size)`), unlike the
        /// `_chunked_paged` wrapper which computes it internally.
        pub fn laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase1_paged(q: *const f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, chunk_size: i32, chunk_num: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32) -> i32;
        /// Phase2 of the two-phase chunked decode: reduces per-chunk
        /// partials (`part_out`/`part_max`/`part_lse`) into the final `dst`.
        /// KV-free (no page/kv_pool args) — shared by both the flat and
        /// paged phase1 variants.
        pub fn laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase2(part_out: *const f32, part_max: *const f32, part_lse: *const f32, dst: *mut f32, n_q_heads: i32, head_dim: i32, chunk_num: i32) -> i32;
        /// Paged variant of the multi-Q chunked decode (P2.2-c). Used by MTP
        /// verify when routed through `fa_decode_sdp_with_paging`.
        ///
        /// `window_len`: see `_multiq_v2_lgrf_paged` doc.
        pub fn laiath_esimd_gqa_attention_bf16_kv_decode_multiq_chunked_paged(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, chunk_size: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32) -> i32;
        /// Paged scalar bf16-KV fallback (P2.2-c). Tier-3 fallback when the
        /// ESIMD paged decode path returns rc!=0 (shape not applicable).
        ///
        /// `window_len`: see `_multiq_v2_lgrf_paged` doc.
        pub fn laiath_gqa_attention_bf16_kv_paged(q: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32) -> i32;
        /// Paged bf16-KV DPAS prefill (P2.2-g A2). Radix-hit suffix-prefill
        /// uses this on the Paged variant. Caller pre-offsets `kv_pool_k/v`
        /// to this FA layer's slice (Option X reader convention); the kernel
        /// does NOT consume `fa_layer_rank`. `page_size >= N_TILE (=16)`.
        pub fn laiath_gqa_attention_prefill_dpas_bf16_paged(q: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32) -> i32;
        /// HD=128 / page 64 / GQA-group-16 paged flash prefill (doubleGRF). LGRF DLL. Returns -1 for any other shape.
        pub fn laiath_gqa_attention_prefill_dpas_bf16_paged_hd128(q: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32) -> i32;
        /// High-precision hd128 paged prefill (f32 P*V accumulator, bf16 hi+lo Q; dst must not alias q). LGRF DLL. WP-PF4A chunk-0 arm.
        pub fn laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(q: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32) -> i32;
        /// BF16 HD=256 GQA Flash Attention (prefill). Q/K/V/O are all bf16 (u16).
        /// Supports arbitrary seq_q/seq_k, optional causal mask. HD is fixed at 256.
        /// Implementation lives in the doubleGRF satellite DLL — this symbol is
        /// exported from `laiath_kernels_lgrf.dll`, not the main DLL.
        pub fn laiath_esimd_sdp_hd256_bf16_causal_lgrf(q: *const u16, k: *const u16, v: *const u16, norm_alpha: *const f32, o: *mut u16, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32) -> i32;
        /// BF16 HD=256 SWA prefill SDP — variant of `_causal_lgrf` with an
        /// additional band-mask lower bound at `q_pos - window_len + 1`.
        /// `is_causal` must be 1; `window_len` must be > 0 (caller should
        /// use `_causal_lgrf` for the no-windowing case).
        ///
        /// Used by Gemma 4 SWA layers during prefill (sliding_window=1024
        /// in 26B-A4B). Bit-exact with `_causal_lgrf` when
        /// `q_len ≤ window_len` (mask never fires).
        pub fn laiath_esimd_sdp_hd256_bf16_band_swa(q: *const u16, k: *const u16, v: *const u16, norm_alpha: *const f32, o: *mut u16, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32, window_len: i32) -> i32;
        /// Paged + causal HD=512 flash SDP — Gemma4 FA chunked prefill (P5(c)).
        /// HD=512 sibling of the paged HD=256 bf16io entry, large 64-Q tile +
        /// in-kernel paged-KV online softmax (no O(seq_k) gather scratch). Uses
        /// scaling=1.0 (QK_SCALE_INV_SQRT_HD=false) and full causal (no window).
        /// Q is bf16 in-buffer; K/V from the paged FA pool via `block_table`.
        /// `is_causal` must be 1. Caller pre-offsets `kv_pool_k/v` to the
        /// current FA layer slice; `block_table[i]` translates logical kv page
        /// `i` → pool block. `total_pool_blocks` (2026-07 OOB-read fix): the TRUE
        /// physical pool block count (`SharedKvBacking::blocks_for(fa_layer_rank)`),
        /// used for the kernel's 2D-surface height bound. Distinct from
        /// `n_blocks_per_session` (the per-session LOGICAL block-table bound).
        /// Pass 0 only for back-compat call sites (falls back to the
        /// `n_blocks_per_session` bound kernel-side). LGRF DLL.
        pub fn laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf(q: *const u16, o: *mut u16, norm_alpha: *const f32, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, n_blocks_per_session: i32, fa_layer_rank: i32, total_pool_blocks: i32) -> i32;
        /// BF16 HD=128 GQA flash prefill over the paged FA pool. Same argument
        /// contract as `laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf` (pools
        /// pre-offset to the layer slice, `page_size % 16 == 0`,
        /// `ceil(kv_len / page_size) <= n_blocks_per_session`, `total_pool_blocks`
        /// = physical blocks of the slice). The chunk's K/V must already be in
        /// the pool. LGRF DLL.
        pub fn laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf(q: *const u16, o: *mut u16, norm_alpha: *const f32, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, n_blocks_per_session: i32, fa_layer_rank: i32, total_pool_blocks: i32) -> i32;
        /// BF16 HD=128 causal GQA flash attention (Inkling2-loop) with an additive
        /// relative-position bias, a per-(query, head) sink logit and a sliding
        /// window; flat K/V `[kv_len, n_kv_heads, 128]` bf16. `rel_states`
        /// `[q_len, n_q_heads, 16]` f32 + `rel_proj` `[rel_extent][16]` f32 (null
        /// pair = no bias): score += sum_r rel_states[q,h,r] * rel_proj[q_pos-k_pos][r]
        /// for 0 <= q_pos-k_pos < rel_extent, added after the 1/sqrt(128) scale.
        /// `sink` `[q_len, n_q_heads]` f32 (null = none): extra zero-value logit,
        /// unscaled. `window` 0 = none, else key allowed iff q_pos-k_pos < window.
        /// Causal only (kv_len >= q_len); prefill, chunked prefill and decode.
        /// Returns -1 (nothing launched) on a bad argument. LGRF DLL.
        pub fn laiath_esimd_sdp_hd128_bf16_relbias_sink_lgrf(q: *const u16, k: *const u16, v: *const u16, norm_alpha: *const f32, o: *mut u16, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, rel_states: *const f32, rel_proj: *const f32, rel_extent: i32, sink: *const f32, window: i32) -> i32;
        /// Paged-pool form of `_hd128_bf16_relbias_sink_lgrf` (pool contract as
        /// `_hd128_bf16_causal_paged_lgrf`, no `is_causal` / `fa_layer_rank`). A
        /// sliding-window ring uses a modulo block table; the ring must hold
        /// `window - 1 + q_len` rows. LGRF DLL.
        pub fn laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf(q: *const u16, o: *mut u16, norm_alpha: *const f32, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, n_blocks_per_session: i32, total_pool_blocks: i32, rel_states: *const f32, rel_proj: *const f32, rel_extent: i32, sink: *const f32, window: i32) -> i32;
        /// Inkling2 global-attention cascade (hd128, GQA 3, rel-bias / sink /
        /// norm_alpha) over `n_rows` co-batched decode rows (q_len 1 each) whose
        /// block tables share the leading `prefix_blocks` page ids. Row r gets
        /// the bits of its solo `_hd128_bf16_relbias_sink_paged_lgrf` call with
        /// q_len 1, kv_len `kv_lens[r]`. q/o `[n_rows, n_q_heads, 128]` bf16;
        /// `kv_lens` HOST `[n_rows]`; `block_tables` HOST `[n_rows]` of DEVICE
        /// table pointers; rel_states `[n_rows, n_q_heads, 16]` or null; sink
        /// `[n_rows, n_q_heads]` or null; `shared_splits_out` HOST, nullable
        /// (splits per kv head served by the shared SLM stage; 0 = not engaged).
        /// Returns 0 submitted, 1 not served (nothing launched: run the per-row
        /// solo calls; window != 0, n_rows outside 1..=16, head layout, or
        /// LAIATH_SDP_RELBIAS_DECODE_SPLIT=0), -1 bad argument. See
        /// sycl/sdp_cascade_shared_lgrf.cpp. LGRF DLL.
        pub fn laiath_sdp_cascade_relbias_sink_paged_hd128(q: *const u16, o: *mut u16, norm_alpha: *const f32, n_rows: i32, kv_lens: *const i32, n_q_heads: i32, n_kv_heads: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_tables: *const *const i32, page_size: i32, n_blocks_per_session: i32, prefix_blocks: i32, rel_states: *const f32, rel_proj: *const f32, rel_extent: i32, sink: *const f32, window: i32, shared_splits_out: *mut i32) -> i32;
        /// BF16-IO hybrid HD=256 GQA Flash Attention (prefill). Q/K/V/O are bf16 (u16).
        /// Strategy: Q/K stay bf16, V converted bf16→fp16 before SxV DPAS.
        /// QK uses bf16 DPAS, SxV uses fp16 DPAS + fp16 accumulator.
        /// Compensation is native fp16 multiply. LGRF DLL.
        /// Expected: ~4% faster than pure bf16, rel_rms ~2e-3.
        pub fn laiath_esimd_sdp_hd256_bf16io_causal_lgrf(q: *const u16, k: *const u16, v: *const u16, norm_alpha: *const f32, o: *mut u16, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32) -> i32;
        /// P2.2-g A3 paged bf16io HD=256. See `laiath_esimd_sdp_hd256_bf16io_causal_lgrf`.
        /// `total_pool_blocks`: see `laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf` doc.
        pub fn laiath_esimd_sdp_hd256_bf16io_causal_paged_lgrf(q: *const u16, o: *mut u16, norm_alpha: *const f32, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, n_blocks_per_session: i32, fa_layer_rank: i32, total_pool_blocks: i32) -> i32;

        /// Fused-dequant TurboQuant-K3V4 paged SDP — V2 LGRF chunked phase1
        /// that consumes TQ-packed K/V directly (no separate decompress
        /// + bf16-scratch round-trip). Math equivalence: applies forward
        /// FWHT on Q once at kernel start (folding scale * 1/sqrt(256))
        /// then per-token reads 96 B packed K + 64 B packed V, unpacks 3-bit
        /// / 2-bit indices, gathers centroids, accumulates online-softmax.
        /// Phase 2 reduction layout matches the bf16 kernel; same `seq_q
        /// ∈ {1..4}` / `qhpt` / `cs` dispatch table (no SLM-reduce: SPB
        /// must equal CS in v1). Returns 1 on shape miss; caller falls
        /// back to decompress + bf16 SDP. LGRF DLL.
        pub fn laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
            q: *const f32,
            dst: *mut f32,
            part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
            seq_q: i32, seq_k: i32,
            n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
            scale: f32, pos_start: i32,
            q_head_per_t: i32, sp_blk_size: i32, chunk_size: i32,
            kv_pool_k_packed: *const u8,
            kv_pool_v_packed: *const u8,
            kv_pool_k_scale: *const u16,
            kv_pool_v_scale: *const u16,
            key_centroids: *const f32,
            val_centroids: *const f32,
            block_table: *const i32,
            page_size: i32,
            fa_layer_rank: i32,
        ) -> i32;


        /// OSCAR fused dequant-in-attention decode (#528 perf path, STAGE 1).
        /// Reads packed INT2 K/V directly: rotates q once by R_k, scores against
        /// stored rotated keys, accumulates weighted rotated values, applies R_v
        /// once. `skip_dequant != 0` bypasses the INT2 unpack (LSC traffic
        /// preserved) for probe attribution; output meaningless in that mode.
        /// Returns 0 = ok, 1 = shape miss (head_dim != 256 or q%kv != 0),
        /// -1 = SYCL exception. NOT wired into the engine decode loop.
        pub fn laiath_esimd_gqa_attention_oscar_decode_paged_lgrf(
            q: *const f32,
            dst: *mut f32,
            packed_k: *const u8,
            packed_v: *const u8,
            scale_k: *const u16,
            scale_v: *const u16,
            rot_k: *const f32,
            rot_v: *const f32,
            block_table: *const i32,
            page_size: i32,
            seq_k: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            scale: f32,
            skip_dequant: i32,
        ) -> i32;

        /// Multi-query CAUSAL OSCAR fused decode (#528 STAGE 2, MTP-verify).
        /// seq_q query rows (M draft tokens); row r at abs position
        /// pos_start + r attends causally to keys [0..pos_start+r]. q layout
        /// q[(row*n_q_heads + qh)*head_dim] (matches the bf16 multiq SDP).
        /// Same rc codes as the decode variant.
        pub fn laiath_esimd_gqa_attention_oscar_decode_paged_lgrf_mq(
            q: *const f32,
            dst: *mut f32,
            packed_k: *const u8,
            packed_v: *const u8,
            scale_k: *const u16,
            scale_v: *const u16,
            rot_k: *const f32,
            rot_v: *const f32,
            block_table: *const i32,
            page_size: i32,
            seq_q: i32,
            seq_k: i32,
            pos_start: i32,
            n_q_heads: i32,
            n_kv_heads: i32,
            head_dim: i32,
            scale: f32,
            skip_dequant: i32,
        ) -> i32;

        /// Cascade shared-prefix multi-session decode SDP (DPAS, LGRF DLL).
        /// Reads the SHARED radix-deduped KV prefix [0..shared_len) ONCE for all
        /// `n_sessions` sessions and emits per-session online-softmax partials
        /// into the per-session-partitioned part_* buffers. Caller then runs the
        /// per-session tail phase1 + `laiath_esimd_cascade_phase2_merge_lgrf`.
        /// See sycl/sdp_cascade_shared_lgrf.cpp for the full contract.
        pub fn laiath_esimd_cascade_shared_prefix_sdp_lgrf(
            q: *const f32,
            part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
            part_session_stride: i32,
            n_sessions: i32, seq_q: i32, shared_len: i32,
            n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
            scale: f32, chunk_size: i32,
            kv_pool_k: *const u16, kv_pool_v: *const u16,
            block_table: *const i32,
            page_size: i32,
            fa_layer_rank: i32,
        ) -> i32;
        /// Per-session phase2 LSE merge for the cascade path. Merges the
        /// {shared prefix} ∪ {tail} partials (contiguous in [0..chunk_num)) for
        /// one session. dst = fa_out at session i rows. LGRF DLL.
        pub fn laiath_esimd_cascade_phase2_merge_lgrf(
            part_out: *const f32, part_max: *const f32, part_lse: *const f32,
            dst: *mut f32,
            seq_q: i32, n_q_heads: i32, head_dim: i32, chunk_num: i32,
        ) -> i32;
        /// N-session phase2 LSE merge in ONE launch (S3 KD). Session s merges
        /// `chunk_base + chunk_nums_dev[s]` partials of its part_* region
        /// (s * part_session_stride slots) into `dst + s*seq_q*n_q_heads*head_dim`.
        /// Per-row math == `laiath_esimd_cascade_phase2_merge_lgrf`. seq_q <= 32.
        pub fn laiath_esimd_cascade_phase2_merge_nsess_lgrf(
            part_out: *const f32, part_max: *const f32, part_lse: *const f32,
            part_session_stride: i32,
            dst: *mut f32, n_sessions: i32, seq_q: i32, n_q_heads: i32, head_dim: i32,
            chunk_base: i32, chunk_nums_dev: *const i32,
        ) -> i32;

        /// N-session-BATCHED cascade tail phase1. ONE launch over all N
        /// sessions' divergent causal tails [kv_start..pos_s+seq_q). The
        /// per-session arrays are DEVICE pointers (caller uploads): pool base,
        /// block_table, attend_len, chunk_num_tail. part_* are session-
        /// partitioned by part_session_stride. See sdp_cascade_shared_lgrf.cpp.
        pub fn laiath_esimd_cascade_tail_phase1_nsess_lgrf(
            q: *const f32,
            part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
            part_session_stride: i32,
            n_sessions: i32, seq_q: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
            scale: f32,
            kv_start: i32, chunk_base: i32, chunk_size: i32, max_chunk_num: i32,
            attend_len_single: i32,
            kv_pool_k_arr: *const *const u16,
            kv_pool_v_arr: *const *const u16,
            block_table_arr: *const *const i32,
            attend_lens_dev: *const i32,
            chunk_nums_dev: *const i32,
            page_size: i32,
        ) -> i32;
        /// N-session-BATCHED NON-CAUSAL GQA attention (DFlash2 MxN batched
        /// draft). ONE fused DPAS flash launch for all `n_sessions` draft
        /// sessions; replaces the per-session 3-launch oneDNN
        /// `laiath_gqa_attention_noncausal` pipeline. K/V must be GQA-EXPANDED
        /// to `n_q_heads` rows by the caller (same contract as the oneDNN
        /// entry). `q_bf16`/`dst` are session-pooled at the FIXED stride
        /// `n_q_heads*seq_q*head_dim`; K/V come in as DEVICE pointer arrays
        /// because `kv_len_win` diverges per session. `kv_len_win_single` is
        /// used INSTEAD of `kv_len_win_arr` when `n_sessions == 1`.
        /// Shape gate: head_dim=128, (n_q_heads,n_kv_heads)=(32,8), seq_q 1..8.
        /// See sycl/sdp_gqa_noncausal_nsess_lgrf.cpp for the full contract.
        pub fn laiath_esimd_gqa_noncausal_nsess_lgrf(
            q_bf16: *const u16,
            dst: *mut f32,
            n_sessions: i32, seq_q: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
            scale: f32,
            k_exp_arr: *const *const u16,
            v_exp_arr: *const *const u16,
            kv_len_win_arr: *const i32,
            kv_len_win_single: i32,
        ) -> i32;
        /// N-session-BATCHED BLOCK-CAUSAL GQA attention (DSpine batched draft,
        /// S3 KE). ONE DPAS launch for all `n_sessions`; reads each session's
        /// n_kv-head ctx cache directly (no repeat_kv) plus a pooled
        /// `[n_kv, n*seq_q, hd]` block K/V buffer. q/dst `[n_q, n*seq_q, hd]`.
        /// `k_ctx_arr`/`v_ctx_arr`/`params_dev` are DEVICE arrays;
        /// `params_dev[s] = {ctx_len, win_start, cache_base, kv_head_stride}`,
        /// replaced by the `*_1` scalars when `n_sessions == 1`. Shape gate:
        /// head_dim 128, (32, 8) heads, seq_q 16 (DSpine), or (16, 2) heads,
        /// seq_q 8 (DFlash2 Qwen4-35B-A3B, per-row 2048 sliding window; same
        /// symbol, no new FFI). See
        /// sycl/sdp_gqa_noncausal_nsess_lgrf.cpp for the full contract.
        pub fn laiath_esimd_dspine_attn_nsess_lgrf(
            q_bf16: *const u16,
            dst: *mut f32,
            k_blk: *const u16,
            v_blk: *const u16,
            n_sessions: i32, seq_q: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
            scale: f32,
            k_ctx_arr: *const *const u16,
            v_ctx_arr: *const *const u16,
            params_dev: *const i32,
            ctx_len_1: i32, win_start_1: i32, cache_base_1: i32, kv_head_stride_1: i32,
        ) -> i32;
        /// DFlash2 draft attention (df2 shape of `laiath_esimd_dspine_attn_nsess_lgrf`
        /// only) with the output columns split over `nsplit` (1, 2, 4 or 8) threads.
        /// Same contract, bit-identical output. Returns 1 on other shapes / nsplit.
        pub fn laiath_esimd_df2_draft_attn_split(
            q_bf16: *const u16,
            dst: *mut f32,
            k_blk: *const u16,
            v_blk: *const u16,
            n_sessions: i32, seq_q: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
            scale: f32,
            k_ctx_arr: *const *const u16,
            v_ctx_arr: *const *const u16,
            params_dev: *const i32,
            ctx_len_1: i32, win_start_1: i32, cache_base_1: i32, kv_head_stride_1: i32,
            nsplit: i32,
        ) -> i32;
        pub fn laiath_df2_attn_set_thd_out(p: *mut u16);
        /// Split-KV DFlash2 draft attention (S1/perf t276): df2 shape only, ctx tiles
        /// chunked over threads (>= `kv_chunk_tiles` 16-row tiles per chunk, <= 32
        /// chunks) + an in-order merge launch; `nsplit` in {1, 2, 4}. Deterministic,
        /// session-independent, not bit-identical to the unsplit entries. Returns 1 on
        /// other shapes / arguments.
        pub fn laiath_esimd_df2_draft_attn_splitkv(
            q_bf16: *const u16,
            dst: *mut f32,
            k_blk: *const u16,
            v_blk: *const u16,
            n_sessions: i32, seq_q: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
            scale: f32,
            k_ctx_arr: *const *const u16,
            v_ctx_arr: *const *const u16,
            params_dev: *const i32,
            ctx_len_1: i32, win_start_1: i32, cache_base_1: i32, kv_head_stride_1: i32,
            nsplit: i32, kv_chunk_tiles: i32,
        ) -> i32;
        /// GQA-NATIVE split-KV non-causal flash attention (DSpark draft). Reads the n_kv-head
        /// head-major K/V cache directly (head h at + h*kv_head_stride_elems, row stride head_dim);
        /// NO repeat_kv. q [n_q,seq_q,hd] bf16, dst [n_q,seq_q,hd] f32. Returns 1 if shape
        /// unsupported (hd==256, n_q%n_kv==0, (n_q/n_kv)*seq_q<=64). LGRF DLL. See
        /// sycl/sdp_gqa_noncausal_native_lgrf.cpp.
        pub fn laiath_esimd_gqa_nc_native(
            q_bf16: *const u16, k: *const u16, v: *const u16, dst: *mut f32,
            seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
            scale: f32, kv_head_stride_elems: i64,
        ) -> i32;
        /// hd128 sibling of laiath_esimd_gqa_nc_native (MiniCPM5 DSpark draft). Returns nonzero
        /// (fallback) when unsupported. LGRF DLL. See sycl/sdp_gqa_noncausal_native_hd128_lgrf.cpp.
        pub fn laiath_esimd_gqa_nc_native_hd128(
            q_bf16: *const u16, k: *const u16, v: *const u16, dst: *mut f32,
            seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
            scale: f32, kv_head_stride_elems: i64,
        ) -> i32;
        /// GPU reference: fused scale + causal mask + softmax for DPAS prefill ULT.
        /// scores_f32 [n_q_heads * seq_q, kv_len] f32 IN/OUT (scale applied).
        /// attn_bf16  [n_q_heads * seq_q, kv_len] bf16 OUT.
        pub fn laiath_esimd_ref_causal_softmax(
            scores_f32: *mut f32,
            attn_bf16: *mut u16,
            seq_q: i32,
            n_q_heads: i32,
            kv_len: i32,
            scale: f32,
            q_start_pos: i32,
        ) -> i32;
        /// Gemma 4 N-session x M-row paged SDP phase 1 (LGRF DLL,
        /// sdp_gemma4_paged_nsess_lgrf.cpp). See the safe-ish wrapper below.
        pub fn laiath_esimd_gemma4_sdp_paged_nsess_mrows(
            q: *const f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
            k_pool_arr: *const u64, v_pool_arr: *const u64, bt_arr: *const u64,
            kv_len0_arr: *const u64, m_valid_arr: *const u64, nblk_arr: *const u64,
            n_sessions: i32, mx: i32, max_end: i32, page_size: i32, window: i32,
            n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32,
        ) -> i32;
        pub fn laiath_esimd_gemma4_sdp_paged_nsess_mrows_items(
            q: *const f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
            k_pool_arr: *const u64, v_pool_arr: *const u64, bt_arr: *const u64,
            kv_len0_arr: *const u64, m_valid_arr: *const u64, nblk_arr: *const u64,
            n_sessions: i32, mx: i32, max_end: i32, page_size: i32, window: i32,
            n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32,
        ) -> i64;
        /// Gemma 4 N-session x M-row paged SDP merge (LGRF DLL).
        pub fn laiath_esimd_gemma4_sdp_paged_nsess_merge(
            part_out: *const f32, part_max: *const f32, part_lse: *const f32, out: *mut f32,
            kv_len0_arr: *const u64, m_valid_arr: *const u64,
            n_sessions: i32, mx: i32, max_end: i32, window: i32, n_q_heads: i32, head_dim: i32,
        ) -> i32;
        pub fn laiath_esimd_gemma4_sdp_paged_nsess_merge_items(
            part_out: *const f32, part_max: *const f32, part_lse: *const f32, out: *mut f32,
            kv_len0_arr: *const u64, m_valid_arr: *const u64,
            n_sessions: i32, mx: i32, max_end: i32, window: i32, n_q_heads: i32, head_dim: i32,
        ) -> i64;
        pub fn laiath_esimd_gemma4_sdp_paged_nsess_part_slots(
            n_sessions: i32, mx: i32, max_end: i32, window: i32, n_q_heads: i32,
        ) -> i64;
        pub fn laiath_esimd_gemma4_sdp_paged_nsess_row_group() -> i32;
        pub fn laiath_esimd_gemma4_sdp_paged_nsess_last_items(which: i32) -> i64;
    }
}

#[cfg(not(feature = "sycl"))]
#[allow(dead_code)]
mod raw {}

        /// DPAS prefill attention (XMX accelerated, for seq_q >= 8).
        /// q_start_pos: absolute position of first Q token (0 for fresh prefill,
        /// session.pos for continuation prefill).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gqa_attention_prefill_dpas(q: *const f32, k: *const f32, v: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gqa_attention_prefill_dpas(q, k, v, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gqa_attention_prefill_dpas(q, k, v, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} q_start_pos={q_start_pos}");
    crate::trace::record("laiath_gqa_attention_prefill_dpas", "f32", "f32", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gqa_attention(q: *const f32, k: *const f32, v: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gqa_attention(q, k, v, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gqa_attention(q, k, v, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} q_start_pos={q_start_pos}");
    crate::trace::record("laiath_gqa_attention", "f32", "f32", &shape, t0, dur);
    rc
}

        /// GQA Non-causal Cross-Attention for the DFlash draft model.
        ///
        /// Every query position attends to ALL key positions (no causal mask).
        /// Inputs are BF16 (stored as `u16` bit patterns, same layout as
        /// safetensors BF16); output is F32.
        ///
        /// **Layout is head-major, and the caller must pre-expand K/V from
        /// `n_kv_heads` to `n_q_heads` via `laiath_repeat_kv_bf16` before
        /// invoking this kernel.** `n_kv_heads` is accepted for signature
        /// clarity + debug validation (`n_q_heads % n_kv_heads == 0`).
        ///
        /// * `q_bf16`: `[n_q_heads, seq_q, head_dim]`  BF16
        /// * `k_bf16`: `[n_q_heads, seq_k, head_dim]`  BF16  (seq_k = ctx_len + seq_q)
        /// * `v_bf16`: `[n_q_heads, seq_k, head_dim]`  BF16
        /// * `dst`:    `[n_q_heads, seq_q, head_dim]`  F32
        /// * `scale`:  typically `1.0 / sqrt(head_dim)`
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gqa_attention_noncausal(q_bf16: *const u16, k_bf16: *const u16, v_bf16: *const u16, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gqa_attention_noncausal(q_bf16, k_bf16, v_bf16, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gqa_attention_noncausal(q_bf16, k_bf16, v_bf16, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale}");
    crate::trace::record("laiath_gqa_attention_noncausal", "u16", "f32", &shape, t0, dur);
    rc
}

        /// `laiath_gqa_attention_noncausal` plus a causal-tail parameter
        /// (DSpine block-causal draft attention). `causal_tail`: 0 =
        /// non-causal (DFlash2 sentinel), `seq_q` = block-causal, else -2.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gqa_attention_noncausal_ct(q_bf16: *const u16, k_bf16: *const u16, v_bf16: *const u16, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, causal_tail: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gqa_attention_noncausal_ct(q_bf16, k_bf16, v_bf16, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, causal_tail) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gqa_attention_noncausal_ct(q_bf16, k_bf16, v_bf16, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, causal_tail) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} causal_tail={causal_tail}");
    crate::trace::record("laiath_gqa_attention_noncausal_ct", "u16", "f32", &shape, t0, dur);
    rc
}

        /// V2 multi-Q LGRF paged variant. K/V reads go through block_table.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, q_head_per_t: i32, sp_blk_size: i32, chunk_size: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, pos_start, q_head_per_t, sp_blk_size, chunk_size, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, pos_start, q_head_per_t, sp_blk_size, chunk_size, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} pos_start={pos_start} q_head_per_t={q_head_per_t} sp_blk_size={sp_blk_size} chunk_size={chunk_size} page_size={page_size}");
    crate::trace::record("laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged", "f32,u16", "f32", &shape, t0, dur);
    rc
}

        /// WP-DK2KB K6: gated paged v2 LGRF decode. See the raw declaration.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, q_head_per_t: i32, sp_blk_size: i32, chunk_size: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32, gate: *const f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, pos_start, q_head_per_t, sp_blk_size, chunk_size, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len, gate) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, pos_start, q_head_per_t, sp_blk_size, chunk_size, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len, gate) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} pos_start={pos_start} q_head_per_t={q_head_per_t} sp_blk_size={sp_blk_size} chunk_size={chunk_size} page_size={page_size}");
    crate::trace::record("laiath_esimd_gqa_attention_bf16_kv_decode_multiq_v2_lgrf_paged_gated", "f32,u16", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer decode attention (LGRF lib). See the raw declaration.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_decode_attn_gated_lgrf(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, q_head_per_t: i32, sp_blk_size: i32, chunk_size: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32, gate: *const f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_decode_attn_gated_lgrf(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, pos_start, q_head_per_t, sp_blk_size, chunk_size, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len, gate) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_decode_attn_gated_lgrf(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, pos_start, q_head_per_t, sp_blk_size, chunk_size, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len, gate) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    // rc != 0 launched nothing (the caller falls back); the shape string carries rc so the trace tells them apart.
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} pos_start={pos_start} window_len={window_len} page_size={page_size} rc={rc}");
    crate::trace::record("laiath_muse_glimmer_decode_attn_gated_lgrf", "f32,u16", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer decode attention with an explicit shortest span. See the raw declaration.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_decode_attn_gated_lgrf_span(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, window_len: i32, gate: *const f32, min_span: i32) -> i32 {
    unsafe { raw::laiath_muse_glimmer_decode_attn_gated_lgrf_span(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, pos_start, kv_pool_k, kv_pool_v, block_table, page_size, window_len, gate, min_span) }
}

/// Muse-Glimmer m-row verify attention (LGRF lib). See the raw declaration.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_attn_gated_lgrf(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, part_slots: i32, m: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, window_len: i32, gate: *const f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_attn_gated_lgrf(q, dst, part_out, part_max, part_lse, part_slots, m, n_q_heads, n_kv_heads, head_dim, scale, pos_start, kv_pool_k, kv_pool_v, block_table, page_size, window_len, gate) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_attn_gated_lgrf(q, dst, part_out, part_max, part_lse, part_slots, m, n_q_heads, n_kv_heads, head_dim, scale, pos_start, kv_pool_k, kv_pool_v, block_table, page_size, window_len, gate) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} pos_start={pos_start} window_len={window_len} page_size={page_size} rc={rc}");
    crate::trace::record("laiath_muse_glimmer_verify_attn_gated_lgrf", "f32,u16", "f32", &shape, t0, dur);
    rc
}

/// Muse-Glimmer m-row verify attention with the chunk K / V shared by the rows (LGRF lib). See the raw declaration.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_muse_glimmer_verify_attn_rows_gated_lgrf(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, part_slots: i32, m: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, window_len: i32, gate: *const f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_muse_glimmer_verify_attn_rows_gated_lgrf(q, dst, part_out, part_max, part_lse, part_slots, m, n_q_heads, n_kv_heads, head_dim, scale, pos_start, kv_pool_k, kv_pool_v, block_table, page_size, window_len, gate) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_muse_glimmer_verify_attn_rows_gated_lgrf(q, dst, part_out, part_max, part_lse, part_slots, m, n_q_heads, n_kv_heads, head_dim, scale, pos_start, kv_pool_k, kv_pool_v, block_table, page_size, window_len, gate) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("m={m} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} pos_start={pos_start} window_len={window_len} page_size={page_size} rc={rc}");
    crate::trace::record("laiath_muse_glimmer_verify_attn_rows_gated_lgrf", "f32,u16", "f32", &shape, t0, dur);
    rc
}

/// R2R: N-session decode-order paged v2 LGRF decode SDP. See the raw declaration.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess(
    q: *const f32, dst: *mut f32,
    part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
    part_session_stride: i32,
    n_sessions: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
    scale: f32, q_head_per_t: i32, max_chunk_num: i32,
    kv_pool_k_arr: *const *const u16, kv_pool_v_arr: *const *const u16,
    block_table_arr: *const *const i32,
    attend_arr: *const i32, cs_arr: *const i32,
    page_size: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess(
            q, dst, part_out, part_max, part_lse, part_session_stride,
            n_sessions, n_q_heads, n_kv_heads, head_dim, scale, q_head_per_t, max_chunk_num,
            kv_pool_k_arr, kv_pool_v_arr, block_table_arr, attend_arr, cs_arr, page_size) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess(
        q, dst, part_out, part_max, part_lse, part_session_stride,
        n_sessions, n_q_heads, n_kv_heads, head_dim, scale, q_head_per_t, max_chunk_num,
        kv_pool_k_arr, kv_pool_v_arr, block_table_arr, attend_arr, cs_arr, page_size) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_sessions={n_sessions} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} max_chunk_num={max_chunk_num} page_size={page_size}");
    crate::trace::record("laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess", "f32,u16", "f32", &shape, t0, dur);
    rc
}

/// t253: grouped-rows N-session decode-order paged v2 LGRF decode SDP. See the raw declaration.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess_rows(
    q: *const f32, dst: *mut f32,
    part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
    part_session_stride: i32,
    n_sessions: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
    scale: f32, rows_per_group: i32, max_chunk_num: i32,
    kv_pool_k_arr: *const *const u16, kv_pool_v_arr: *const *const u16,
    block_table_arr: *const *const i32,
    attend_arr: *const i32, cs_arr: *const i32,
    page_size: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess_rows(
            q, dst, part_out, part_max, part_lse, part_session_stride,
            n_sessions, n_q_heads, n_kv_heads, head_dim, scale, rows_per_group, max_chunk_num,
            kv_pool_k_arr, kv_pool_v_arr, block_table_arr, attend_arr, cs_arr, page_size) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess_rows(
        q, dst, part_out, part_max, part_lse, part_session_stride,
        n_sessions, n_q_heads, n_kv_heads, head_dim, scale, rows_per_group, max_chunk_num,
        kv_pool_k_arr, kv_pool_v_arr, block_table_arr, attend_arr, cs_arr, page_size) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_sessions={n_sessions} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} rows_per_group={rows_per_group} max_chunk_num={max_chunk_num} page_size={page_size}");
    crate::trace::record("laiath_esimd_gqa_attention_bf16_kv_decode_v2_lgrf_paged_nsess_rows", "f32,u16", "f32", &shape, t0, dur);
    rc
}

/// R2R FIX1: N-session decode-order chunked-paged (Tier-3) decode SDP. See the raw declaration.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess(
    q: *const f32, dst: *mut f32,
    part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
    part_session_stride: i32,
    n_sessions: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
    scale: f32, max_chunk_num: i32,
    kv_pool_k_arr: *const *const u16, kv_pool_v_arr: *const *const u16,
    block_table_arr: *const *const i32,
    attend_arr: *const i32, cs_arr: *const i32,
    page_size: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess(
            q, dst, part_out, part_max, part_lse, part_session_stride,
            n_sessions, n_q_heads, n_kv_heads, head_dim, scale, max_chunk_num,
            kv_pool_k_arr, kv_pool_v_arr, block_table_arr, attend_arr, cs_arr, page_size) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess(
        q, dst, part_out, part_max, part_lse, part_session_stride,
        n_sessions, n_q_heads, n_kv_heads, head_dim, scale, max_chunk_num,
        kv_pool_k_arr, kv_pool_v_arr, block_table_arr, attend_arr, cs_arr, page_size) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_sessions={n_sessions} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} max_chunk_num={max_chunk_num} page_size={page_size}");
    crate::trace::record("laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged_nsess", "f32,u16", "f32", &shape, t0, dur);
    rc
}

        /// Fused-dequant TurboQuant-K3V4 paged SDP (V2 LGRF). Same return
        /// contract as `..._bf16_kv_decode_multiq_v2_lgrf_paged`: 0 = success,
        /// 1 = shape not in dispatch table (caller falls back to decompress
        /// + bf16 SDP), -1 = SYCL exception. Eliminates the
        /// laiath_turboquant_decompress_keys/values_paged round-trip through
        /// bf16 scratch on the verify hot path.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
    q: *const f32,
    dst: *mut f32,
    part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
    seq_q: i32, seq_k: i32,
    n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
    scale: f32, pos_start: i32,
    q_head_per_t: i32, sp_blk_size: i32, chunk_size: i32,
    kv_pool_k_packed: *const u8,
    kv_pool_v_packed: *const u8,
    kv_pool_k_scale: *const u16,
    kv_pool_v_scale: *const u16,
    key_centroids: *const f32,
    val_centroids: *const f32,
    block_table: *const i32,
    page_size: i32,
    fa_layer_rank: i32,
) -> i32 {
    if !crate::trace::enabled() {
        return unsafe {
            raw::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
                q, dst, part_out, part_max, part_lse,
                seq_q, seq_k, n_q_heads, n_kv_heads, head_dim,
                scale, pos_start, q_head_per_t, sp_blk_size, chunk_size,
                kv_pool_k_packed, kv_pool_v_packed,
                kv_pool_k_scale, kv_pool_v_scale,
                key_centroids, val_centroids,
                block_table, page_size, fa_layer_rank,
            )
        };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe {
        raw::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
            q, dst, part_out, part_max, part_lse,
            seq_q, seq_k, n_q_heads, n_kv_heads, head_dim,
            scale, pos_start, q_head_per_t, sp_blk_size, chunk_size,
            kv_pool_k_packed, kv_pool_v_packed,
            kv_pool_k_scale, kv_pool_v_scale,
            key_centroids, val_centroids,
            block_table, page_size, fa_layer_rank,
        )
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} pos_start={pos_start} q_head_per_t={q_head_per_t} sp_blk_size={sp_blk_size} chunk_size={chunk_size} page_size={page_size}",
    );
    crate::trace::record(
        "laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf",
        "f32,u8", "f32", &shape, t0, dur,
    );
    rc
}

        /// Paged ESIMD bf16 KV decode (P2.2-c). Caller pre-offsets
        /// `kv_pool_k/v` to the current FA layer slice (Option X); this kernel
        /// does NOT consume `fa_layer_rank`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_bf16_kv_decode_paged(q: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_paged(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_paged(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} q_start_pos={q_start_pos} page_size={page_size} fa_layer_rank={fa_layer_rank}");
    crate::trace::record("laiath_esimd_gqa_attention_bf16_kv_decode_paged", "f32,u16,i32", "f32", &shape, t0, dur);
    rc
}

        /// Paged variant of the two-phase chunked decode (P2.2-c). Phase2
        /// touches no K/V so remains flat — the paged chunked wrapper reuses
        /// the flat phase2 kernel for the reduction.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, chunk_size: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, chunk_size, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, chunk_size, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} q_start_pos={q_start_pos} chunk_size={chunk_size} page_size={page_size} fa_layer_rank={fa_layer_rank}");
    crate::trace::record("laiath_esimd_gqa_attention_bf16_kv_decode_chunked_paged", "f32,u16,i32", "f32", &shape, t0, dur);
    rc
}

        /// Phase1 of the paged two-phase chunked decode (P2.2-c), standalone.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase1_paged(q: *const f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, chunk_size: i32, chunk_num: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase1_paged(q, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, chunk_size, chunk_num, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase1_paged(q, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, chunk_size, chunk_num, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} q_start_pos={q_start_pos} chunk_size={chunk_size} chunk_num={chunk_num} page_size={page_size} fa_layer_rank={fa_layer_rank}");
    crate::trace::record("laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase1_paged", "f32,u16,i32", "f32", &shape, t0, dur);
    rc
}

        /// Phase2 reduction of the two-phase chunked decode (KV-free).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase2(part_out: *const f32, part_max: *const f32, part_lse: *const f32, dst: *mut f32, n_q_heads: i32, head_dim: i32, chunk_num: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase2(part_out, part_max, part_lse, dst, n_q_heads, head_dim, chunk_num) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase2(part_out, part_max, part_lse, dst, n_q_heads, head_dim, chunk_num) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_q_heads={n_q_heads} head_dim={head_dim} chunk_num={chunk_num}");
    crate::trace::record("laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase2", "f32", "f32", &shape, t0, dur);
    rc
}

        /// Paged variant of the multi-Q chunked decode (P2.2-c). Used by MTP
        /// verify when routed through `fa_decode_sdp_with_paging`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_bf16_kv_decode_multiq_chunked_paged(q: *const f32, dst: *mut f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, pos_start: i32, chunk_size: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_chunked_paged(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, pos_start, chunk_size, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_gqa_attention_bf16_kv_decode_multiq_chunked_paged(q, dst, part_out, part_max, part_lse, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, pos_start, chunk_size, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} pos_start={pos_start} chunk_size={chunk_size} page_size={page_size} fa_layer_rank={fa_layer_rank}");
    crate::trace::record("laiath_esimd_gqa_attention_bf16_kv_decode_multiq_chunked_paged", "f32,u16,i32", "f32", &shape, t0, dur);
    rc
}

        /// Paged scalar bf16-KV fallback (P2.2-c). Tier-3 fallback when the
        /// ESIMD paged decode path returns rc!=0 (shape not applicable).
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gqa_attention_bf16_kv_paged(q: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, window_len: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gqa_attention_bf16_kv_paged(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gqa_attention_bf16_kv_paged(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank, window_len) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} q_start_pos={q_start_pos} page_size={page_size} fa_layer_rank={fa_layer_rank}");
    crate::trace::record("laiath_gqa_attention_bf16_kv_paged", "f32,u16,i32", "f32", &shape, t0, dur);
    rc
}

        /// Paged bf16-KV DPAS prefill (P2.2-g A2). Radix-hit suffix-prefill
        /// uses this on the Paged variant. Caller pre-offsets `kv_pool_k/v`
        /// to this FA layer's slice (Option X reader convention); the kernel
        /// does NOT consume `fa_layer_rank`. `page_size >= N_TILE (=16)`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gqa_attention_prefill_dpas_bf16_paged(q: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32) -> i32 {
    // hd128 / page 64 / GQA group 16: optimized doubleGRF kernel (LGRF DLL); other shapes keep the generic kernel.
    let use_hd128 = head_dim == 128 && page_size == 64 && n_kv_heads > 0 && n_q_heads == 16 * n_kv_heads && seq_q > 0 && seq_k > 0 && q_start_pos >= 0;
    if !crate::trace::enabled() {
        if use_hd128 {
            return unsafe { raw::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank) };
        }
        return unsafe { raw::laiath_gqa_attention_prefill_dpas_bf16_paged(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank) };
    }
    let t0 = crate::trace::now_ns();
    let rc = if use_hd128 {
        unsafe { raw::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank) }
    } else {
        unsafe { raw::laiath_gqa_attention_prefill_dpas_bf16_paged(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank) }
    };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} q_start_pos={q_start_pos} page_size={page_size} fa_layer_rank={fa_layer_rank}");
    let name = if use_hd128 { "laiath_gqa_attention_prefill_dpas_bf16_paged_hd128" } else { "laiath_gqa_attention_prefill_dpas_bf16_paged" };
    crate::trace::record(name, "f32,u16,i32", "f32", &shape, t0, dur);
    rc
}

/// Direct entry of the HD=128 / page 64 paged flash prefill (LGRF DLL): GQA group 16
/// (n_q_heads == 16 * n_kv_heads) and group 8 (n_q_heads == 8 * n_kv_heads, requires
/// `dst != q`, f32-accumulate arm); returns -1 for any other shape. Lets the ULT prove the
/// dispatching wrapper above (group 16 only) reaches this kernel; the llama layer calls this
/// entry directly for group 8.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gqa_attention_prefill_dpas_bf16_paged_hd128(q: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32) -> i32 {
    unsafe { raw::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank) }
}

/// High-precision variant of the HD=128 paged flash prefill (LGRF DLL): f32 P*V accumulator and
/// Q as a bf16 hi+lo pair; uses `dst` rows as scratch, so `dst` must not alias `q`. Returns -1 for
/// any shape the regular hd128 entry rejects (and for `q == dst`). Serves the WP-PF4A chunk-0 arm.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(q: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(q, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale, q_start_pos, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} scale={scale} q_start_pos={q_start_pos} page_size={page_size} fa_layer_rank={fa_layer_rank}");
    crate::trace::record("laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp", "f32,u16,i32", "f32", &shape, t0, dur);
    rc
}

/// Row-split driver over the HP hd128 entry above (round LS, WP-LS-A): launches the HP kernel
/// over `rows_per_launch` query rows at a time with `seq_k` unchanged and `q_start_pos` advanced
/// by the row offset, so each slice is bit-identical to the same rows of one unsplit launch.
/// Existing entry considered: the hp wrapper above (reused per slice); a new extern was rejected
/// because no kernel change is needed, the loop is host-side. `rows_per_launch <= 0` or not a
/// multiple of 16 returns -1. The first non-zero rc is returned.
/// Partial failure: earlier slices were submitted async on the shared in-order active queue
/// (sdp_gqa_prefill_paged_hd128_lgrf.cpp:29-31 `get_queue()`); the multiq fallback kernel
/// (`fa_decode_sdp_with_paging`, attention_qwen.rs; sdp_decode_multiq_v2_lgrf.cpp:35-40) takes
/// the same `laiath_get_active_queue_ptr()` queue, so its full-chunk write of the output is
/// ordered after those slices and no extra queue wait is needed.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp_rows(q: *const f32, dst: *mut f32, seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32, q_start_pos: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, fa_layer_rank: i32, rows_per_launch: i32) -> i32 {
    if rows_per_launch <= 0 || rows_per_launch % 16 != 0 {
        return -1;
    }
    let row_stride = n_q_heads as usize * head_dim as usize;
    let mut r0 = 0i32;
    while r0 < seq_q {
        let n = rows_per_launch.min(seq_q - r0);
        let off = r0 as usize * row_stride;
        let rc = unsafe {
            laiath_gqa_attention_prefill_dpas_bf16_paged_hd128_hp(
                q.add(off), dst.add(off), n, seq_k, n_q_heads, n_kv_heads, head_dim, scale,
                q_start_pos + r0, kv_pool_k, kv_pool_v, block_table, page_size, fa_layer_rank,
            )
        };
        if rc != 0 {
            return rc;
        }
        r0 += rows_per_launch;
    }
    0
}

        /// BF16 HD=256 GQA Flash Attention (prefill). Q/K/V/O are all bf16 (u16).
        /// Supports arbitrary seq_q/seq_k, optional causal mask. HD is fixed at 256.
        /// Implementation lives in the doubleGRF satellite DLL — this symbol is
        /// exported from `laiath_kernels_lgrf.dll`, not the main DLL.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_sdp_hd256_bf16_causal_lgrf(q: *const u16, k: *const u16, v: *const u16, norm_alpha: *const f32, o: *mut u16, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_sdp_hd256_bf16_causal_lgrf(q, k, v, norm_alpha, o, q_len, kv_len, n_q_heads, n_kv_heads, is_causal) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_sdp_hd256_bf16_causal_lgrf(q, k, v, norm_alpha, o, q_len, kv_len, n_q_heads, n_kv_heads, is_causal) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("q_len={q_len} kv_len={kv_len} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} is_causal={is_causal}");
    crate::trace::record("laiath_esimd_sdp_hd256_bf16_causal_lgrf", "u16,f32", "u16", &shape, t0, dur);
    rc
}

#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_sdp_hd256_bf16io_causal_lgrf(q: *const u16, k: *const u16, v: *const u16, norm_alpha: *const f32, o: *mut u16, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_sdp_hd256_bf16io_causal_lgrf(q, k, v, norm_alpha, o, q_len, kv_len, n_q_heads, n_kv_heads, is_causal) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_sdp_hd256_bf16io_causal_lgrf(q, k, v, norm_alpha, o, q_len, kv_len, n_q_heads, n_kv_heads, is_causal) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("q_len={q_len} kv_len={kv_len} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} is_causal={is_causal}");
    crate::trace::record("laiath_esimd_sdp_hd256_bf16io_causal_lgrf", "u16,f32", "u16", &shape, t0, dur);
    rc
}

        /// Paged + causal HD=512 flash SDP — Gemma4 FA chunked prefill (P5(c)).
        /// See the raw binding for the full contract. Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf(q: *const u16, o: *mut u16, norm_alpha: *const f32, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, n_blocks_per_session: i32, fa_layer_rank: i32, total_pool_blocks: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf(q, o, norm_alpha, q_len, kv_len, n_q_heads, n_kv_heads, is_causal, kv_pool_k, kv_pool_v, block_table, page_size, n_blocks_per_session, fa_layer_rank, total_pool_blocks) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf(q, o, norm_alpha, q_len, kv_len, n_q_heads, n_kv_heads, is_causal, kv_pool_k, kv_pool_v, block_table, page_size, n_blocks_per_session, fa_layer_rank, total_pool_blocks) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("q_len={q_len} kv_len={kv_len} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} is_causal={is_causal} page_size={page_size} n_blocks_per_session={n_blocks_per_session} fa_layer_rank={fa_layer_rank} total_pool_blocks={total_pool_blocks}");
    crate::trace::record("laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf", "u16,f32,i32", "u16", &shape, t0, dur);
    rc
}

        /// BF16 HD=128 GQA flash prefill over the paged FA pool. See the raw
        /// binding for the full contract. Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf(q: *const u16, o: *mut u16, norm_alpha: *const f32, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, n_blocks_per_session: i32, fa_layer_rank: i32, total_pool_blocks: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf(q, o, norm_alpha, q_len, kv_len, n_q_heads, n_kv_heads, is_causal, kv_pool_k, kv_pool_v, block_table, page_size, n_blocks_per_session, fa_layer_rank, total_pool_blocks) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf(q, o, norm_alpha, q_len, kv_len, n_q_heads, n_kv_heads, is_causal, kv_pool_k, kv_pool_v, block_table, page_size, n_blocks_per_session, fa_layer_rank, total_pool_blocks) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("q_len={q_len} kv_len={kv_len} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} is_causal={is_causal} page_size={page_size} n_blocks_per_session={n_blocks_per_session} fa_layer_rank={fa_layer_rank} total_pool_blocks={total_pool_blocks}");
    crate::trace::record("laiath_esimd_sdp_hd128_bf16_causal_paged_lgrf", "u16,f32,i32", "u16", &shape, t0, dur);
    rc
}

        /// HD=128 causal flash attention with rel-pos bias / sink / window, flat
        /// K/V. See the raw binding for the full contract. Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_sdp_hd128_bf16_relbias_sink_lgrf(q: *const u16, k: *const u16, v: *const u16, norm_alpha: *const f32, o: *mut u16, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, rel_states: *const f32, rel_proj: *const f32, rel_extent: i32, sink: *const f32, window: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_sdp_hd128_bf16_relbias_sink_lgrf(q, k, v, norm_alpha, o, q_len, kv_len, n_q_heads, n_kv_heads, rel_states, rel_proj, rel_extent, sink, window) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_sdp_hd128_bf16_relbias_sink_lgrf(q, k, v, norm_alpha, o, q_len, kv_len, n_q_heads, n_kv_heads, rel_states, rel_proj, rel_extent, sink, window) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("q_len={q_len} kv_len={kv_len} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} rel_extent={rel_extent} bias={} sink={} window={window}", !rel_states.is_null(), !sink.is_null());
    crate::trace::record("laiath_esimd_sdp_hd128_bf16_relbias_sink_lgrf", "u16,f32", "u16", &shape, t0, dur);
    rc
}

        /// HD=128 causal flash attention with rel-pos bias / sink / window over
        /// the paged FA pool. See the raw binding for the full contract.
        /// Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf(q: *const u16, o: *mut u16, norm_alpha: *const f32, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, n_blocks_per_session: i32, total_pool_blocks: i32, rel_states: *const f32, rel_proj: *const f32, rel_extent: i32, sink: *const f32, window: i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf(q, o, norm_alpha, q_len, kv_len, n_q_heads, n_kv_heads, kv_pool_k, kv_pool_v, block_table, page_size, n_blocks_per_session, total_pool_blocks, rel_states, rel_proj, rel_extent, sink, window) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf(q, o, norm_alpha, q_len, kv_len, n_q_heads, n_kv_heads, kv_pool_k, kv_pool_v, block_table, page_size, n_blocks_per_session, total_pool_blocks, rel_states, rel_proj, rel_extent, sink, window) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("q_len={q_len} kv_len={kv_len} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} page_size={page_size} n_blocks_per_session={n_blocks_per_session} total_pool_blocks={total_pool_blocks} rel_extent={rel_extent} bias={} sink={} window={window}", !rel_states.is_null(), !sink.is_null());
    crate::trace::record("laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf", "u16,f32,i32", "u16", &shape, t0, dur);
    rc
}

        /// Inkling2 global-attention cascade over co-batched decode rows sharing
        /// leading KV blocks. See the raw binding for the full contract.
        /// Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_sdp_cascade_relbias_sink_paged_hd128(q: *const u16, o: *mut u16, norm_alpha: *const f32, n_rows: i32, kv_lens: *const i32, n_q_heads: i32, n_kv_heads: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_tables: *const *const i32, page_size: i32, n_blocks_per_session: i32, prefix_blocks: i32, rel_states: *const f32, rel_proj: *const f32, rel_extent: i32, sink: *const f32, window: i32, shared_splits_out: *mut i32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_sdp_cascade_relbias_sink_paged_hd128(q, o, norm_alpha, n_rows, kv_lens, n_q_heads, n_kv_heads, kv_pool_k, kv_pool_v, block_tables, page_size, n_blocks_per_session, prefix_blocks, rel_states, rel_proj, rel_extent, sink, window, shared_splits_out) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_sdp_cascade_relbias_sink_paged_hd128(q, o, norm_alpha, n_rows, kv_lens, n_q_heads, n_kv_heads, kv_pool_k, kv_pool_v, block_tables, page_size, n_blocks_per_session, prefix_blocks, rel_states, rel_proj, rel_extent, sink, window, shared_splits_out) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_rows={n_rows} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} page_size={page_size} n_blocks_per_session={n_blocks_per_session} prefix_blocks={prefix_blocks} rel_extent={rel_extent} bias={} sink={} window={window}", !rel_states.is_null(), !sink.is_null());
    crate::trace::record("laiath_sdp_cascade_relbias_sink_paged_hd128", "u16,f32,i32", "u16", &shape, t0, dur);
    rc
}


// @laiath-trace-END

// Hand-maintained alias: the HD=256 bf16 causal prefill symbol is exported
// under the `_lgrf` suffix from the satellite DLL (doubleGRF build). Callers
// use the short name; this wrapper trampolines to the traced raw decl above.
// Lives OUTSIDE the @laiath-trace-* block so gen_traced_ffi.py does not
// erase it on regeneration.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_sdp_hd256_bf16_causal(q: *const u16, k: *const u16, v: *const u16, norm_alpha: *const f32, o: *mut u16, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32) -> i32 {
    use std::sync::atomic::{AtomicI8, Ordering};
    static BF16IO_GATE: AtomicI8 = AtomicI8::new(-1);
    let use_bf16io = match BF16IO_GATE.load(Ordering::Relaxed) {
        1 => true,
        0 => false,
        _ => {
            let v = std::env::var("LAIATH_SDP_BF16IO")
                .map(|s| matches!(s.as_str(), "1" | "true" | "True"))
                .unwrap_or(false);
            BF16IO_GATE.store(i8::from(v), Ordering::Relaxed);
            if v {
                eprintln!("[attn] LAIATH_SDP_BF16IO=1 — using bf16io hybrid SDP HD=256.");
            }
            v
        }
    };
    if use_bf16io {
        unsafe { laiath_esimd_sdp_hd256_bf16io_causal_lgrf(q, k, v, norm_alpha, o, q_len, kv_len, n_q_heads, n_kv_heads, is_causal) }
    } else {
        unsafe { laiath_esimd_sdp_hd256_bf16_causal_lgrf(q, k, v, norm_alpha, o, q_len, kv_len, n_q_heads, n_kv_heads, is_causal) }
    }
}


/// Chunked-prefill bf16io paged HD=256 kernel public alias.
/// Supports kvlen > qlen with causal_offset = kvlen - qlen (historical
/// KV unmasked, current chunk causal). Used by `prefill_from_pos` for
/// chunked cold prefill.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_sdp_hd256_bf16io_causal_paged(q: *const u16, o: *mut u16, norm_alpha: *const f32, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32, kv_pool_k: *const u16, kv_pool_v: *const u16, block_table: *const i32, page_size: i32, n_blocks_per_session: i32, fa_layer_rank: i32, total_pool_blocks: i32) -> i32 {
    unsafe { raw::laiath_esimd_sdp_hd256_bf16io_causal_paged_lgrf(q, o, norm_alpha, q_len, kv_len, n_q_heads, n_kv_heads, is_causal, kv_pool_k, kv_pool_v, block_table, page_size, n_blocks_per_session, fa_layer_rank, total_pool_blocks) }
}

/// SWA prefill band-mask SDP. Same shape as `_causal_lgrf` plus
/// `window_len` parameter. Stage C.5 entry — Gemma 4 SWA prefill.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_sdp_hd256_bf16_band_swa(q: *const u16, k: *const u16, v: *const u16, norm_alpha: *const f32, o: *mut u16, q_len: i32, kv_len: i32, n_q_heads: i32, n_kv_heads: i32, is_causal: i32, window_len: i32) -> i32 {
    unsafe { raw::laiath_esimd_sdp_hd256_bf16_band_swa(q, k, v, norm_alpha, o, q_len, kv_len, n_q_heads, n_kv_heads, is_causal, window_len) }
}

/// Cascade shared-prefix multi-session decode SDP. LGRF DLL. See the raw
/// binding for the full contract. Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_cascade_shared_prefix_sdp_lgrf(
    q: *const f32,
    part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
    part_session_stride: i32,
    n_sessions: i32, seq_q: i32, shared_len: i32,
    n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
    scale: f32, chunk_size: i32,
    kv_pool_k: *const u16, kv_pool_v: *const u16,
    block_table: *const i32,
    page_size: i32,
    fa_layer_rank: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_cascade_shared_prefix_sdp_lgrf(
            q, part_out, part_max, part_lse, part_session_stride,
            n_sessions, seq_q, shared_len, n_q_heads, n_kv_heads, head_dim,
            scale, chunk_size, kv_pool_k, kv_pool_v, block_table, page_size,
            fa_layer_rank,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_sessions={n_sessions} seq_q={seq_q} shared_len={shared_len} chunk_size={chunk_size} page_size={page_size}");
    crate::trace::record("laiath_esimd_cascade_shared_prefix_sdp_lgrf", "f32,u16", "f32", &shape, t0, dur);
    rc
}

/// Per-session cascade phase2 LSE merge. LGRF DLL. Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_cascade_phase2_merge_lgrf(
    part_out: *const f32, part_max: *const f32, part_lse: *const f32,
    dst: *mut f32,
    seq_q: i32, n_q_heads: i32, head_dim: i32, chunk_num: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_cascade_phase2_merge_lgrf(
            part_out, part_max, part_lse, dst, seq_q, n_q_heads, head_dim, chunk_num,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} n_q_heads={n_q_heads} head_dim={head_dim} chunk_num={chunk_num}");
    crate::trace::record("laiath_esimd_cascade_phase2_merge_lgrf", "f32", "f32", &shape, t0, dur);
    rc
}

/// N-session cascade phase2 LSE merge (one launch). LGRF DLL. Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_cascade_phase2_merge_nsess_lgrf(
    part_out: *const f32, part_max: *const f32, part_lse: *const f32,
    part_session_stride: i32,
    dst: *mut f32, n_sessions: i32, seq_q: i32, n_q_heads: i32, head_dim: i32,
    chunk_base: i32, chunk_nums_dev: *const i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_cascade_phase2_merge_nsess_lgrf(
            part_out, part_max, part_lse, part_session_stride, dst,
            n_sessions, seq_q, n_q_heads, head_dim, chunk_base, chunk_nums_dev,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_sessions={n_sessions} seq_q={seq_q} n_q_heads={n_q_heads} head_dim={head_dim} chunk_base={chunk_base}");
    crate::trace::record("laiath_esimd_cascade_phase2_merge_nsess_lgrf", "f32", "f32", &shape, t0, dur);
    rc
}

/// N-session-batched cascade tail phase1. LGRF DLL. Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_cascade_tail_phase1_nsess_lgrf(
    q: *const f32,
    part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
    part_session_stride: i32,
    n_sessions: i32, seq_q: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
    scale: f32,
    kv_start: i32, chunk_base: i32, chunk_size: i32, max_chunk_num: i32,
    attend_len_single: i32,
    kv_pool_k_arr: *const *const u16,
    kv_pool_v_arr: *const *const u16,
    block_table_arr: *const *const i32,
    attend_lens_dev: *const i32,
    chunk_nums_dev: *const i32,
    page_size: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_cascade_tail_phase1_nsess_lgrf(
            q, part_out, part_max, part_lse, part_session_stride,
            n_sessions, seq_q, n_q_heads, n_kv_heads, head_dim, scale,
            kv_start, chunk_base, chunk_size, max_chunk_num,
            attend_len_single,
            kv_pool_k_arr, kv_pool_v_arr, block_table_arr,
            attend_lens_dev, chunk_nums_dev, page_size,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n_sessions={n_sessions} seq_q={seq_q} kv_start={kv_start} chunk_base={chunk_base} chunk_size={chunk_size} max_chunk_num={max_chunk_num}");
    crate::trace::record("laiath_esimd_cascade_tail_phase1_nsess_lgrf", "f32,u16", "f32", &shape, t0, dur);
    rc
}

/// N-session-batched NON-CAUSAL GQA attention (DFlash2 batched draft).
/// LGRF DLL. Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_noncausal_nsess_lgrf(
    q_bf16: *const u16,
    dst: *mut f32,
    n_sessions: i32, seq_q: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
    scale: f32,
    k_exp_arr: *const *const u16,
    v_exp_arr: *const *const u16,
    kv_len_win_arr: *const i32,
    kv_len_win_single: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_gqa_noncausal_nsess_lgrf(
            q_bf16, dst,
            n_sessions, seq_q, n_q_heads, n_kv_heads, head_dim, scale,
            k_exp_arr, v_exp_arr, kv_len_win_arr, kv_len_win_single,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "n_sessions={n_sessions} seq_q={seq_q} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} \
         head_dim={head_dim} kv_len_win_single={kv_len_win_single}"
    );
    crate::trace::record("laiath_esimd_gqa_noncausal_nsess_lgrf", "u16", "f32", &shape, t0, dur);
    rc
}

/// N-session-batched BLOCK-CAUSAL GQA attention (DSpine batched draft, KE).
/// Reuse-before-new: S2's `laiath_gqa_attention_noncausal_ct` is a oneDNN
/// pipeline over one uniform seq_k and cannot take ragged per-session windows
/// in one launch; this entry extends the DFlash2 N-session DPAS kernel
/// (`laiath_esimd_gqa_noncausal_nsess_lgrf`) with GQA-native ctx reads and a
/// block-causal tail. n=1 equals the S2 entry within the bf16 tolerance.
/// LGRF DLL. Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_dspine_attn_nsess_lgrf(
    q_bf16: *const u16,
    dst: *mut f32,
    k_blk: *const u16,
    v_blk: *const u16,
    n_sessions: i32, seq_q: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
    scale: f32,
    k_ctx_arr: *const *const u16,
    v_ctx_arr: *const *const u16,
    params_dev: *const i32,
    ctx_len_1: i32, win_start_1: i32, cache_base_1: i32, kv_head_stride_1: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_dspine_attn_nsess_lgrf(
            q_bf16, dst, k_blk, v_blk,
            n_sessions, seq_q, n_q_heads, n_kv_heads, head_dim, scale,
            k_ctx_arr, v_ctx_arr, params_dev,
            ctx_len_1, win_start_1, cache_base_1, kv_head_stride_1,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "n_sessions={n_sessions} seq_q={seq_q} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} \
         head_dim={head_dim} ctx_len_1={ctx_len_1}"
    );
    crate::trace::record("laiath_esimd_dspine_attn_nsess_lgrf", "u16", "f32", &shape, t0, dur);
    rc
}

/// DFlash2 draft attention with an output-column split (S1/perf t267): the df2
/// shape of [`laiath_esimd_dspine_attn_nsess_lgrf`] (hd128, 16/2 heads, seq_q 8,
/// window 2048), `nsplit` in {1, 2, 4, 8}; output bit-identical to the unsplit
/// entry. LGRF DLL. Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_df2_draft_attn_split(
    q_bf16: *const u16,
    dst: *mut f32,
    k_blk: *const u16,
    v_blk: *const u16,
    n_sessions: i32, seq_q: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
    scale: f32,
    k_ctx_arr: *const *const u16,
    v_ctx_arr: *const *const u16,
    params_dev: *const i32,
    ctx_len_1: i32, win_start_1: i32, cache_base_1: i32, kv_head_stride_1: i32,
    nsplit: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_df2_draft_attn_split(
            q_bf16, dst, k_blk, v_blk,
            n_sessions, seq_q, n_q_heads, n_kv_heads, head_dim, scale,
            k_ctx_arr, v_ctx_arr, params_dev,
            ctx_len_1, win_start_1, cache_base_1, kv_head_stride_1, nsplit,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "n_sessions={n_sessions} seq_q={seq_q} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} \
         head_dim={head_dim} ctx_len_1={ctx_len_1} nsplit={nsplit}"
    );
    crate::trace::record("laiath_esimd_df2_draft_attn_split", "u16", "f32", &shape, t0, dur);
    rc
}

/// q4m_dec G3: one-shot bf16 [T, H*D] output for the next `laiath_esimd_df2_draft_attn_splitkv` call (the merge
/// stores bf16 THD directly instead of f32 HTD; replaces the transpose launch, bitwise).
#[cfg(feature = "sycl")]
pub unsafe fn laiath_df2_attn_set_thd_out(p: *mut u16) { unsafe { raw::laiath_df2_attn_set_thd_out(p) } }

/// Split-KV DFlash2 draft attention (S1/perf t276): same arguments as
/// [`laiath_esimd_df2_draft_attn_split`] plus `kv_chunk_tiles`; `nsplit` in
/// {1, 2, 4}. Deterministic, session-independent, NOT bit-identical to the
/// unsplit entries (draft proposal only). LGRF DLL. Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_df2_draft_attn_splitkv(
    q_bf16: *const u16,
    dst: *mut f32,
    k_blk: *const u16,
    v_blk: *const u16,
    n_sessions: i32, seq_q: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
    scale: f32,
    k_ctx_arr: *const *const u16,
    v_ctx_arr: *const *const u16,
    params_dev: *const i32,
    ctx_len_1: i32, win_start_1: i32, cache_base_1: i32, kv_head_stride_1: i32,
    nsplit: i32, kv_chunk_tiles: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_df2_draft_attn_splitkv(
            q_bf16, dst, k_blk, v_blk,
            n_sessions, seq_q, n_q_heads, n_kv_heads, head_dim, scale,
            k_ctx_arr, v_ctx_arr, params_dev,
            ctx_len_1, win_start_1, cache_base_1, kv_head_stride_1, nsplit, kv_chunk_tiles,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "n_sessions={n_sessions} seq_q={seq_q} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads}          head_dim={head_dim} ctx_len_1={ctx_len_1} nsplit={nsplit} kv_chunk_tiles={kv_chunk_tiles}"
    );
    crate::trace::record("laiath_esimd_df2_draft_attn_splitkv", "u16", "f32", &shape, t0, dur);
    rc
}

/// GQA-native split-KV non-causal attention (DSpark draft). LGRF DLL. Trace-instrumented.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_nc_native(
    q_bf16: *const u16, k: *const u16, v: *const u16, dst: *mut f32,
    seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
    scale: f32, kv_head_stride_elems: i64,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_gqa_nc_native(
            q_bf16, k, v, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale,
            kv_head_stride_elems,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim}"
    );
    crate::trace::record("laiath_esimd_gqa_nc_native", "u16", "f32", &shape, t0, dur);
    rc
}

/// GQA-native split-KV non-causal attention, head_dim 128 (MiniCPM5 DSpark draft). LGRF DLL.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_nc_native_hd128(
    q_bf16: *const u16, k: *const u16, v: *const u16, dst: *mut f32,
    seq_q: i32, seq_k: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32,
    scale: f32, kv_head_stride_elems: i64,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_gqa_nc_native_hd128(
            q_bf16, k, v, dst, seq_q, seq_k, n_q_heads, n_kv_heads, head_dim, scale,
            kv_head_stride_elems,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!(
        "seq_q={seq_q} seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim}"
    );
    crate::trace::record("laiath_esimd_gqa_nc_native_hd128", "u16", "f32", &shape, t0, dur);
    rc
}

/// GPU reference causal softmax for DPAS prefill ULT.
/// Scores are f32 [n_q_heads * seq_q, kv_len]; output is bf16 attn.
/// Hand-maintained wrapper (not auto-traced — reference-only, test-internal).
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_esimd_ref_causal_softmax(
    scores_f32: *mut f32,
    attn_bf16: *mut u16,
    seq_q: i32,
    n_q_heads: i32,
    kv_len: i32,
    scale: f32,
    q_start_pos: i32,
) -> i32 {
    unsafe { raw::laiath_esimd_ref_causal_softmax(scores_f32, attn_bf16, seq_q, n_q_heads, kv_len, scale, q_start_pos) }
}

// ---------------------------------------------------------------------------
// Test-only CPU reference: GQA non-causal cross-attention in f64.
//
// Layout:
//   q:   [q_len, n_q_heads, head_dim]
//   k,v: [kv_len, n_kv_heads, head_dim]   (kv_len = ctx_len + q_len typically)
//   out: [q_len, n_q_heads, head_dim]
//
// For every (qi, qh) we compute
//   s[kj] = scale * dot(q[qi, qh, :], k[kj, kv_h, :])     kv_h = qh / (n_q/n_kv)
//   p[kj] = softmax_over_kv(s[kj])                       // no mask
//   out[qi, qh, :] = sum_j p[j] * v[j, kv_h, :]
//
// All arithmetic in f64 so this is a trustworthy ground truth for the
// Milestone 3 SYCL kernel.
// ---------------------------------------------------------------------------

/// OSCAR fused dequant-in-attention decode (#528 perf path, STAGE 1).
/// Safe wrapper over the raw FFI; trace-instrumented. See the raw decl for the
/// contract. NOT wired into the engine decode loop — ULT-validated only.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_oscar_decode_paged_lgrf(
    q: *const f32,
    dst: *mut f32,
    packed_k: *const u8,
    packed_v: *const u8,
    scale_k: *const u16,
    scale_v: *const u16,
    rot_k: *const f32,
    rot_v: *const f32,
    block_table: *const i32,
    page_size: i32,
    seq_k: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    skip_dequant: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_gqa_attention_oscar_decode_paged_lgrf(
            q, dst, packed_k, packed_v, scale_k, scale_v, rot_k, rot_v,
            block_table, page_size, seq_k, n_q_heads, n_kv_heads, head_dim,
            scale, skip_dequant,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_k={seq_k} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} skip_dequant={skip_dequant}");
    crate::trace::record("laiath_esimd_gqa_attention_oscar_decode_paged_lgrf", "u8,f32", "f32", &shape, t0, dur);
    rc
}

/// Safe wrapper for the multi-query causal OSCAR fused decode kernel
/// (#528 STAGE 2, MTP-verify). See the raw binding for the contract.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gqa_attention_oscar_decode_paged_lgrf_mq(
    q: *const f32,
    dst: *mut f32,
    packed_k: *const u8,
    packed_v: *const u8,
    scale_k: *const u16,
    scale_v: *const u16,
    rot_k: *const f32,
    rot_v: *const f32,
    block_table: *const i32,
    page_size: i32,
    seq_q: i32,
    seq_k: i32,
    pos_start: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    skip_dequant: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_gqa_attention_oscar_decode_paged_lgrf_mq(
            q, dst, packed_k, packed_v, scale_k, scale_v, rot_k, rot_v,
            block_table, page_size, seq_q, seq_k, pos_start,
            n_q_heads, n_kv_heads, head_dim, scale, skip_dequant,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("seq_q={seq_q} seq_k={seq_k} pos_start={pos_start} n_q_heads={n_q_heads} n_kv_heads={n_kv_heads} head_dim={head_dim} skip_dequant={skip_dequant}");
    crate::trace::record("laiath_esimd_gqa_attention_oscar_decode_paged_lgrf_mq", "u8,f32", "f32", &shape, t0, dur);
    rc
}

        /// ViT tiled/flash NONCAUSAL attention (Qwen3.5/3.6-VL vision Phase 4).
        /// See the raw binding for the full contract.
#[cfg(feature = "sycl")]
#[inline]
#[allow(non_snake_case, clippy::too_many_arguments)]
pub unsafe fn laiath_vit_flash_attn_noncausal(q_bf16: *const u16, k_bf16: *const u16, v_bf16: *const u16, dst: *mut f32, p: i32, q_row_count: i32, n_heads: i32, head_dim: i32, scale: f32) -> i32 {
    if !crate::trace::enabled() {
        return unsafe { raw::laiath_vit_flash_attn_noncausal(q_bf16, k_bf16, v_bf16, dst, p, q_row_count, n_heads, head_dim, scale) };
    }
    let t0 = crate::trace::now_ns();
    let rc = unsafe { raw::laiath_vit_flash_attn_noncausal(q_bf16, k_bf16, v_bf16, dst, p, q_row_count, n_heads, head_dim, scale) };
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("p={p} q_row_count={q_row_count} n_heads={n_heads} head_dim={head_dim} scale={scale}");
    crate::trace::record("laiath_vit_flash_attn_noncausal", "u16", "f32", &shape, t0, dur);
    rc
}

/// Gemma 4 N-session x M-row paged bf16 GQA SDP, phase 1 (LGRF DLL,
/// `sycl/sdp_gemma4_paged_nsess_lgrf.cpp`). One launch for every session and row:
/// work-groups = N x C x ceil(mx / row_group) x n_kv. `q` is `[n_sessions * mx, n_q * hd]`
/// f32, session-major with row stride `mx`. The six `u64` arrays of `n_sessions` are device
/// memory: k/v pool base of this layer (pre-offset), block table (`i32` entries), `kv_len0`
/// (row-0 attend length), `m_valid`, `nblk` (block-table capacity in pages). Row
/// `j < m_valid[s]` attends `[max(0, kv_len0+j-window), kv_len0+j)`; `window` 0 = full.
/// `max_end >= kv_len0[s] + m_valid[s] - 1` for every s; the caller checks
/// `kv_len0[s] + m_valid[s] <= nblk[s] * page_size`. Partial buffers hold
/// [`laiath_esimd_gemma4_sdp_paged_nsess_part_slots`] slots. Shapes (n_q, n_kv, hd):
/// (16, 8, 256) and (16, 2, 512). Returns 0 ok, 1 not served, < 0 SYCL error. The trace
/// record carries `shape="n=<N> m=<mx> gi=<items>"` with gi from the `_items` query.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gemma4_sdp_paged_nsess_mrows(
    q: *const f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
    k_pool_arr: *const u64, v_pool_arr: *const u64, bt_arr: *const u64,
    kv_len0_arr: *const u64, m_valid_arr: *const u64, nblk_arr: *const u64,
    n_sessions: i32, mx: i32, max_end: i32, page_size: i32, window: i32,
    n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_gemma4_sdp_paged_nsess_mrows(
            q, part_out, part_max, part_lse, k_pool_arr, v_pool_arr, bt_arr,
            kv_len0_arr, m_valid_arr, nblk_arr, n_sessions, mx, max_end, page_size, window,
            n_q_heads, n_kv_heads, head_dim, scale,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let gi = unsafe {
        laiath_esimd_gemma4_sdp_paged_nsess_mrows_items(
            q, part_out, part_max, part_lse, k_pool_arr, v_pool_arr, bt_arr,
            kv_len0_arr, m_valid_arr, nblk_arr, n_sessions, mx, max_end, page_size, window,
            n_q_heads, n_kv_heads, head_dim, scale,
        )
    };
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n_sessions} m={mx} gi={gi}");
    crate::trace::record("laiath_esimd_gemma4_sdp_paged_nsess_mrows", "f32,u16", "f32", &shape, t0, dur);
    rc
}

/// Global work-items the phase-1 launch submits for these arguments (same C++ helper as
/// the launch; pointers are not read). -1 for arguments the launch does not serve.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gemma4_sdp_paged_nsess_mrows_items(
    q: *const f32, part_out: *mut f32, part_max: *mut f32, part_lse: *mut f32,
    k_pool_arr: *const u64, v_pool_arr: *const u64, bt_arr: *const u64,
    kv_len0_arr: *const u64, m_valid_arr: *const u64, nblk_arr: *const u64,
    n_sessions: i32, mx: i32, max_end: i32, page_size: i32, window: i32,
    n_q_heads: i32, n_kv_heads: i32, head_dim: i32, scale: f32,
) -> i64 {
    unsafe {
        raw::laiath_esimd_gemma4_sdp_paged_nsess_mrows_items(
            q, part_out, part_max, part_lse, k_pool_arr, v_pool_arr, bt_arr,
            kv_len0_arr, m_valid_arr, nblk_arr, n_sessions, mx, max_end, page_size, window,
            n_q_heads, n_kv_heads, head_dim, scale,
        )
    }
}

/// Gemma 4 N-session x M-row paged SDP merge (LGRF DLL): one work-item per
/// (session, row, q head), the row's chunk partials in ascending order. Same
/// `n_sessions`, `mx`, `max_end`, `window` as the phase-1 call. `out` is
/// `[n_sessions * mx, n_q * hd]` f32; rows `j >= m_valid[s]` are left untouched.
/// Trace shape `n=<N> m=<mx> gi=<items>`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gemma4_sdp_paged_nsess_merge(
    part_out: *const f32, part_max: *const f32, part_lse: *const f32, out: *mut f32,
    kv_len0_arr: *const u64, m_valid_arr: *const u64,
    n_sessions: i32, mx: i32, max_end: i32, window: i32, n_q_heads: i32, head_dim: i32,
) -> i32 {
    let call = || unsafe {
        raw::laiath_esimd_gemma4_sdp_paged_nsess_merge(
            part_out, part_max, part_lse, out, kv_len0_arr, m_valid_arr,
            n_sessions, mx, max_end, window, n_q_heads, head_dim,
        )
    };
    if !crate::trace::enabled() {
        return call();
    }
    let gi = unsafe {
        laiath_esimd_gemma4_sdp_paged_nsess_merge_items(
            part_out, part_max, part_lse, out, kv_len0_arr, m_valid_arr,
            n_sessions, mx, max_end, window, n_q_heads, head_dim,
        )
    };
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    let shape = format!("n={n_sessions} m={mx} gi={gi}");
    crate::trace::record("laiath_esimd_gemma4_sdp_paged_nsess_merge", "f32", "f32", &shape, t0, dur);
    rc
}

/// Global work-items the merge launch submits (same C++ helper as the launch).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_esimd_gemma4_sdp_paged_nsess_merge_items(
    part_out: *const f32, part_max: *const f32, part_lse: *const f32, out: *mut f32,
    kv_len0_arr: *const u64, m_valid_arr: *const u64,
    n_sessions: i32, mx: i32, max_end: i32, window: i32, n_q_heads: i32, head_dim: i32,
) -> i64 {
    unsafe {
        raw::laiath_esimd_gemma4_sdp_paged_nsess_merge_items(
            part_out, part_max, part_lse, out, kv_len0_arr, m_valid_arr,
            n_sessions, mx, max_end, window, n_q_heads, head_dim,
        )
    }
}

/// Partial slots the caller allocates for one phase-1 + merge pair (part_out: slots x
/// head_dim f32; part_max, part_lse: slots f32). -1 on invalid arguments.
#[cfg(feature = "sycl")]
pub fn laiath_esimd_gemma4_sdp_paged_nsess_part_slots(
    n_sessions: i32, mx: i32, max_end: i32, window: i32, n_q_heads: i32,
) -> i64 {
    unsafe { raw::laiath_esimd_gemma4_sdp_paged_nsess_part_slots(n_sessions, mx, max_end, window, n_q_heads) }
}

/// Query rows per phase-1 row group (constant 4).
#[cfg(feature = "sycl")]
pub fn laiath_esimd_gemma4_sdp_paged_nsess_row_group() -> i32 {
    unsafe { raw::laiath_esimd_gemma4_sdp_paged_nsess_row_group() }
}

/// Global size the last launch actually submitted: `which` 0 = phase 1, 1 = merge.
#[cfg(feature = "sycl")]
pub fn laiath_esimd_gemma4_sdp_paged_nsess_last_items(which: i32) -> i64 {
    unsafe { raw::laiath_esimd_gemma4_sdp_paged_nsess_last_items(which) }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gqa_noncausal_ref(
    q: &[f32], k: &[f32], v: &[f32], out: &mut [f32],
    q_len: usize, kv_len: usize,
    n_q_heads: usize, n_kv_heads: usize, head_dim: usize,
    scale: f32,
) {
    assert_eq!(q.len(), q_len * n_q_heads * head_dim);
    assert_eq!(k.len(), kv_len * n_kv_heads * head_dim);
    assert_eq!(v.len(), kv_len * n_kv_heads * head_dim);
    assert_eq!(out.len(), q_len * n_q_heads * head_dim);
    assert!(n_q_heads % n_kv_heads == 0);
    let heads_per_kv = n_q_heads / n_kv_heads;
    let scale = scale as f64;

    let mut scores = vec![0f64; kv_len];
    for qi in 0..q_len {
        for qh in 0..n_q_heads {
            let kv_h = qh / heads_per_kv;
            let q_off = (qi * n_q_heads + qh) * head_dim;

            // Scores: s[kj] = scale * <q, k_kj>
            let mut max_s = f64::NEG_INFINITY;
            for (kj, slot) in scores.iter_mut().enumerate().take(kv_len) {
                let k_off = (kj * n_kv_heads + kv_h) * head_dim;
                let mut dot = 0f64;
                for d in 0..head_dim {
                    dot += q[q_off + d] as f64 * k[k_off + d] as f64;
                }
                let s = dot * scale;
                *slot = s;
                if s > max_s { max_s = s; }
            }

            // Softmax (no mask).
            let mut denom = 0f64;
            for slot in scores.iter_mut().take(kv_len) {
                let e = (*slot - max_s).exp();
                *slot = e;
                denom += e;
            }
            let inv = 1f64 / denom;
            for slot in scores.iter_mut().take(kv_len) {
                *slot *= inv;
            }

            // Weighted V sum.
            let dst_off = (qi * n_q_heads + qh) * head_dim;
            for d in 0..head_dim {
                let mut acc = 0f64;
                for (kj, &w) in scores.iter().enumerate().take(kv_len) {
                    let v_off = (kj * n_kv_heads + kv_h) * head_dim;
                    acc += w * v[v_off + d] as f64;
                }
                out[dst_off + d] = acc as f32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;

    /// Smoke test: CPU f64 reference produces finite, non-zero output on
    /// a small shape without touching the GPU.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_gqa_noncausal_ref_smoke() {
        let q_len = 3;
        let kv_len = 5;
        let n_q_heads = 4;
        let n_kv_heads = 2;
        let head_dim = 16;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let q_size = q_len * n_q_heads * head_dim;
        let kv_size = kv_len * n_kv_heads * head_dim;

        let q: Vec<f32> = (0..q_size).map(|i| ((i as f32) * 0.011).sin()).collect();
        let k: Vec<f32> = (0..kv_size).map(|i| ((i as f32) * 0.017).cos()).collect();
        let v: Vec<f32> = (0..kv_size).map(|i| ((i as f32) * 0.007).sin() * 0.5).collect();

        let mut out = vec![0f32; q_size];
        gqa_noncausal_ref(&q, &k, &v, &mut out, q_len, kv_len, n_q_heads, n_kv_heads, head_dim, scale);

        // Every output row must be finite and some element non-zero.
        for qi in 0..q_len {
            for qh in 0..n_q_heads {
                let off = (qi * n_q_heads + qh) * head_dim;
                let row = &out[off..off + head_dim];
                assert!(row.iter().all(|x| x.is_finite()),
                    "row (qi={qi},qh={qh}) has non-finite values: {row:?}");
                let any_nz = row.iter().any(|&x| x.abs() > 1e-8);
                assert!(any_nz,
                    "row (qi={qi},qh={qh}) is all-zero: {row:?}");
            }
        }

        // Invariant: since softmax weights sum to 1 over kv_len, output rows
        // are a convex combination of V rows, so bounded by [min,max] of V.
        let v_min = v.iter().cloned().fold(f32::INFINITY, f32::min);
        let v_max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        for &x in &out {
            assert!(x >= v_min - 1e-5 && x <= v_max + 1e-5,
                "output {x} out of V range [{v_min}, {v_max}]");
        }
    }

    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests {
    use super::*;
    use crate::gpu::{DeviceBuffer, GpuDevice};

    const HD: usize = 256;
    const NQ: usize = 16;
    const NKV: usize = 2;
    const PAGE: usize = 64;

    /// `GpuDevice` drop shuts the process-wide runtime down: GPU tests of this binary run one at a time.
    fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// FAIL (never skip) without a device.
    fn gpu_required(test: &str) -> GpuDevice {
        match GpuDevice::init() {
            Ok(g) => {
                eprintln!("GPU_RAN={test}");
                g
            }
            Err(e) => panic!("{test}: GPU init failed (cov tests never skip): {e:?}"),
        }
    }

    fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s % 2_000_000) as f32 / 1_000_000.0 - 1.0) * scale
            })
            .collect()
    }

    fn to_bf16(v: f32) -> u16 {
        let b = v.to_bits();
        ((b.wrapping_add(((b >> 16) & 1) + 0x7FFF)) >> 16) as u16
    }

    fn from_bf16(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    }

    fn check(name: &str, got_bits: &[u16], want: &[f32]) {
        assert_eq!(got_bits.len(), want.len(), "{name}: len");
        let (mut dot, mut ng, mut nw, mut worst) = (0f64, 0f64, 0f64, 0f32);
        for (g, w) in got_bits.iter().map(|&b| from_bf16(b)).zip(want) {
            assert!(g.is_finite(), "{name}: non-finite output {g}");
            dot += g as f64 * *w as f64;
            ng += (g as f64).powi(2);
            nw += (*w as f64).powi(2);
            worst = worst.max((g - w).abs());
        }
        let cos = dot / (ng.sqrt() * nw.sqrt()).max(1e-30);
        assert!(cos > 0.999, "{name}: cossim {cos} <= 0.999");
        assert!(worst < 0.05, "{name}: max abs err {worst} >= 0.05");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn attention_variants_match_cpu() {
        let _serial = gpu_serial();
        let gpu = gpu_required("attention_variants_match_cpu");
        let seq = 192usize; // q_len == kv_len (fresh causal prefill), not a multiple of 64 * 4
        let q_f = gen_f32(seq * NQ * HD, 11, 0.5);
        let k_f = gen_f32(seq * NKV * HD, 22, 0.5);
        let v_f = gen_f32(seq * NKV * HD, 33, 1.0);
        let q: Vec<u16> = q_f.iter().map(|&x| to_bf16(x)).collect();
        let k: Vec<u16> = k_f.iter().map(|&x| to_bf16(x)).collect();
        let v: Vec<u16> = v_f.iter().map(|&x| to_bf16(x)).collect();
        // The reference sees exactly the bf16-rounded inputs the kernels see.
        let rq: Vec<f32> = q.iter().map(|&b| from_bf16(b)).collect();
        let rk: Vec<f32> = k.iter().map(|&b| from_bf16(b)).collect();
        let rv: Vec<f32> = v.iter().map(|&b| from_bf16(b)).collect();
        let mut want = vec![0f32; seq * NQ * HD];
        laiath_model::reference::attention::gqa_attention(&rq, &rk, &rv, &mut want, seq, NQ, NKV, HD, 0);

        let alpha = vec![1.0f32; NQ * HD];
        let d_q = upload(&gpu, &q);
        let d_k = upload(&gpu, &k);
        let d_v = upload(&gpu, &v);
        let d_alpha = upload(&gpu, &alpha);
        let d_o = gpu.alloc::<u16>(q.len()).expect("alloc o");
        let read = |d: &DeviceBuffer<u16>| {
            gpu.sync();
            let mut o = vec![0u16; q.len()];
            d.copy_to_host(&mut o).expect("d2h");
            o
        };
        let (sq, skv, nq, nkv) = (seq as i32, seq as i32, NQ as i32, NKV as i32);

        // Flat entry points: public default route, LGRF, bf16io.
        let rc = unsafe { laiath_esimd_sdp_hd256_bf16_causal(d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_alpha.as_ptr(), d_o.as_mut_ptr(), sq, skv, nq, nkv, 1) };
        assert_eq!(rc, 0, "sdp_hd256_bf16_causal rc");
        check("flat_default", &read(&d_o), &want);

        let rc = unsafe { laiath_esimd_sdp_hd256_bf16_causal_lgrf(d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_alpha.as_ptr(), d_o.as_mut_ptr(), sq, skv, nq, nkv, 1) };
        assert_eq!(rc, 0, "sdp_hd256_bf16_causal_lgrf rc");
        check("flat_lgrf", &read(&d_o), &want);

        let rc = unsafe { laiath_esimd_sdp_hd256_bf16io_causal_lgrf(d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_alpha.as_ptr(), d_o.as_mut_ptr(), sq, skv, nq, nkv, 1) };
        assert_eq!(rc, 0, "sdp_hd256_bf16io_causal_lgrf rc");
        check("flat_bf16io", &read(&d_o), &want);

        // Paged entry points: identity block table; pool layout [block][page][kv_head][hd] == flat KV.
        let n_blocks = seq.div_ceil(PAGE);
        let mut k_pool = k.clone();
        let mut v_pool = v.clone();
        k_pool.resize(n_blocks * PAGE * NKV * HD, 0);
        v_pool.resize(n_blocks * PAGE * NKV * HD, 0);
        let bt: Vec<i32> = (0..n_blocks as i32).collect();
        let d_kp = upload(&gpu, &k_pool);
        let d_vp = upload(&gpu, &v_pool);
        let d_bt = upload(&gpu, &bt);
        let nb = n_blocks as i32;

        let rc = unsafe { laiath_esimd_sdp_hd256_bf16io_causal_paged(d_q.as_ptr(), d_o.as_mut_ptr(), d_alpha.as_ptr(), sq, skv, nq, nkv, 1, d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(), PAGE as i32, nb, 0, nb) };
        assert_eq!(rc, 0, "sdp_hd256_bf16io_causal_paged rc");
        check("paged_bf16io", &read(&d_o), &want);
        drop(gpu);
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w2 {
    use super::*;
    use crate::gpu::{DeviceBuffer, GpuDevice};

    const HD: usize = 256;
    const NQ: usize = 16;
    const NKV: usize = 2;
    const PAGE: usize = 64;

    /// `GpuDevice` drop shuts the process-wide runtime down: GPU tests of this binary run one at a time.
    fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// FAIL (never skip) without a device.
    fn gpu_required(test: &str) -> GpuDevice {
        GpuDevice::init().unwrap_or_else(|e| panic!("{test}: GPU init failed (cov tests never skip): {e:?}"))
    }

    // Same generator/rounding helpers as `cov_tests::attention_variants_match_cpu`
    // (cited oracle: laiath_model::reference::attention::gqa_attention).
    fn gen_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s % 2_000_000) as f32 / 1_000_000.0 - 1.0) * scale
            })
            .collect()
    }

    fn to_bf16(v: f32) -> u16 {
        let b = v.to_bits();
        ((b.wrapping_add(((b >> 16) & 1) + 0x7FFF)) >> 16) as u16
    }

    fn from_bf16(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn upload<T: Copy>(gpu: &GpuDevice, v: &[T]) -> DeviceBuffer<T> {
        let b = gpu.alloc::<T>(v.len()).expect("alloc");
        b.copy_from_host(v).expect("h2d");
        b
    }

    fn check_f32(name: &str, got: &[f32], want: &[f32], min_cos: f64) {
        assert_eq!(got.len(), want.len(), "{name}: len");
        let (mut dot, mut ng, mut nw) = (0f64, 0f64, 0f64);
        for (g, w) in got.iter().zip(want) {
            assert!(g.is_finite(), "{name}: non-finite output {g}");
            dot += *g as f64 * *w as f64;
            ng += (*g as f64).powi(2);
            nw += (*w as f64).powi(2);
        }
        let cos = dot / (ng.sqrt() * nw.sqrt()).max(1e-30);
        assert!(cos > min_cos, "{name}: cossim {cos} <= {min_cos}");
    }

    struct Fixture {
        q_f: Vec<f32>,
        k: Vec<u16>,
        v: Vec<u16>,
        rk: Vec<f32>,
        rv: Vec<f32>,
    }

    fn fixture(seq_q: usize, seq_k: usize) -> Fixture {
        let q_f = gen_f32(seq_q * NQ * HD, 11, 0.5);
        let k: Vec<u16> = gen_f32(seq_k * NKV * HD, 22, 0.5).iter().map(|&x| to_bf16(x)).collect();
        let v: Vec<u16> = gen_f32(seq_k * NKV * HD, 33, 1.0).iter().map(|&x| to_bf16(x)).collect();
        let rk = k.iter().map(|&b| from_bf16(b)).collect();
        let rv = v.iter().map(|&b| from_bf16(b)).collect();
        Fixture { q_f, k, v, rk, rv }
    }

    /// Identity block table + pool padded to whole pages ([block][page][kv_head][hd] == flat KV).
    fn pool(f: &[u16], seq_k: usize, pad_blocks: usize) -> (Vec<u16>, Vec<i32>, usize) {
        let n_blocks = seq_k.div_ceil(PAGE);
        let mut p = f.to_vec();
        p.resize((n_blocks + pad_blocks) * PAGE * NKV * HD, 0);
        (p, (0..(n_blocks + pad_blocks) as i32).collect(), n_blocks)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp19b_prefill_dpas_bf16_paged_matches_cpu() {
        let _serial = gpu_serial();
        let gpu = gpu_required("wp19b_prefill_dpas_bf16_paged_matches_cpu");
        let seq = 128usize;
        let f = fixture(seq, seq);
        let mut want = vec![0f32; seq * NQ * HD];
        laiath_model::reference::attention::gqa_attention(&f.q_f, &f.rk, &f.rv, &mut want, seq, NQ, NKV, HD, 0);
        let scale = 1.0f32 / (HD as f32).sqrt();
        let (sq, nq, nkv, hd) = (seq as i32, NQ as i32, NKV as i32, HD as i32);
        let d_q = upload(&gpu, &f.q_f);
        let read = |d: &DeviceBuffer<f32>| {
            gpu.sync();
            let mut o = vec![0f32; seq * NQ * HD];
            d.copy_to_host(&mut o).expect("d2h");
            o
        };

        let (kp, bt, _) = pool(&f.k, seq, 0);
        let (vp, _, _) = pool(&f.v, seq, 0);
        let d_kp = upload(&gpu, &kp);
        let d_vp = upload(&gpu, &vp);
        let d_bt = upload(&gpu, &bt);
        let d_dst2 = gpu.alloc::<f32>(seq * NQ * HD).expect("alloc dst2");
        let rc = unsafe { laiath_gqa_attention_prefill_dpas_bf16_paged(d_q.as_ptr(), d_dst2.as_mut_ptr(), sq, sq, nq, nkv, hd, scale, 0, d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(), PAGE as i32, 0) };
        assert_eq!(rc, 0, "prefill_dpas_bf16_paged rc");
        check_f32("dpas_bf16_paged", &read(&d_dst2), &want, 0.999);
        drop(gpu);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="M3-batching", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp19b_decode_chunked_phase1_phase2_match_cpu() {
        let _serial = gpu_serial();
        let gpu = gpu_required("wp19b_decode_chunked_phase1_phase2_match_cpu");
        let pos = 300usize; // seq_q = 1, attends 0..=300
        let attend = pos + 1;
        let f = fixture(1, attend);
        let mut want = vec![0f32; NQ * HD];
        laiath_model::reference::attention::gqa_attention(&f.q_f, &f.rk, &f.rv, &mut want, 1, NQ, NKV, HD, pos);
        let (kp, bt, n_blocks) = pool(&f.k, attend, 0);
        let (vp, _, _) = pool(&f.v, attend, 0);
        let pool_pos = n_blocks * PAGE;
        let chunk_size = 128usize;
        let chunk_num = attend.div_ceil(chunk_size);
        assert_eq!(chunk_num, 3, "fixture chunk_num");
        let d_q = upload(&gpu, &f.q_f);
        let d_kp = upload(&gpu, &kp);
        let d_vp = upload(&gpu, &vp);
        let d_bt = upload(&gpu, &bt);
        let d_po = gpu.alloc::<f32>(chunk_num * NQ * HD).expect("alloc part_out");
        let d_pm = gpu.alloc::<f32>(chunk_num * NQ).expect("alloc part_max");
        let d_pl = gpu.alloc::<f32>(chunk_num * NQ).expect("alloc part_lse");
        let d_out = gpu.alloc::<f32>(NQ * HD).expect("alloc out");
        let scale = 1.0f32 / (HD as f32).sqrt();
        let rc = unsafe {
            laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase1_paged(
                d_q.as_ptr(), d_po.as_mut_ptr(), d_pm.as_mut_ptr(), d_pl.as_mut_ptr(),
                1, pool_pos as i32, NQ as i32, NKV as i32, HD as i32, scale, pos as i32,
                chunk_size as i32, chunk_num as i32,
                d_kp.as_ptr(), d_vp.as_ptr(), d_bt.as_ptr(), PAGE as i32, 0, 0,
            )
        };
        assert_eq!(rc, 0, "decode_chunked_phase1_paged rc");
        gpu.sync();
        let rc = unsafe {
            laiath_esimd_gqa_attention_bf16_kv_decode_chunked_phase2(
                d_po.as_ptr(), d_pm.as_ptr(), d_pl.as_ptr(), d_out.as_mut_ptr(),
                NQ as i32, HD as i32, chunk_num as i32,
            )
        };
        assert_eq!(rc, 0, "decode_chunked_phase2 rc");
        gpu.sync();
        let mut got = vec![0f32; NQ * HD];
        d_out.copy_to_host(&mut got).expect("d2h");
        check_f32("decode_chunked_phase1_phase2", &got, &want, 0.999);
        drop(gpu);
    }
}
