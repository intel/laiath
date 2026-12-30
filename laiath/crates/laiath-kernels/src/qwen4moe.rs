// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI bindings for the qwen4moe KD1 kernels (task 12-05-qwen4-35b-a3b-s1-quality,
// kd/KD1-design.md B.1):
//   sycl/moe_iq4xs_rows.cpp                       (E1, E2)
//   sycl/esimd_attention_qwen4moe_sparse_fa.cpp   (E3)
// Every entry returns 0 on success, -4 for bad args, -1/-2/-3 for a SYCL / std /
// foreign exception.

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_moe_iq4xs_gate_up_swiglu_rows_f32(
            gate: *const u8, up: *const u8, expert_stride: i64,
            x: *const f32, row_exp: *const i32, act: *mut f32,
            n_rows: i32, n: i32, k_dim: i32, k: i32, n_experts: i32) -> i32;
        pub fn laiath_moe_iq4xs_gate_up_rows_bf16io(
            gate: *const u8, up: *const u8, expert_stride: i64,
            x_bf16: *const u16, row_exp: *const i32, gate_out: *mut u16, up_out: *mut u16,
            n_rows: i32, n: i32, k_dim: i32, n_experts: i32) -> i32;
        pub fn laiath_qwen4moe_sparse_fa_m(
            q: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32,
            fa_rank: i32, n_blocks: i32, page_size: i32, kv_stride: i32,
            sel: *const i32, ld_sel: i32, pos_start: i32, m: i32, top_g: i32,
            n_heads: i32, n_kv: i32, scale: f32, out: *mut f32, part_acc: *mut f32, part_ml: *mut f32,
        ) -> i32;
        pub fn laiath_qwen4moe_fa_prefill_lgrf(
            q: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32,
            n_blocks: i32, page_size: i32, kv_stride: i32, pool_rows: i32,
            pos_start: i32, m: i32, n_heads: i32, n_kv: i32, scale: f32,
            mask: *const u32, ld_mask: i32, mask_row0: i32, out: *mut f32,
        ) -> i32;
        pub fn laiath_qwen4moe_fa_prefill2_lgrf(
            q: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32,
            n_blocks: i32, page_size: i32, kv_stride: i32, pool_rows: i32,
            pos_start: i32, m: i32, n_heads: i32, n_kv: i32, scale: f32,
            mask: *const u32, ld_mask: i32, mask_row0: i32, out: *mut f32, gate_qg: *const f32, out_bf16: *mut u16,
        ) -> i32;
        pub fn laiath_qwen4moe_fa_prefill_sp_lgrf(
            q: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32,
            n_blocks: i32, page_size: i32, kv_stride: i32, pool_rows: i32,
            pos_start: i32, m: i32, n_heads: i32, n_kv: i32, scale: f32,
            mask: *const u32, ld_mask: i32, plan: *mut u32, out: *mut f32, gate_qg: *const f32, out_bf16: *mut u16,
        ) -> i32;
        pub fn laiath_qwen4moe_sel_group_mask_m(
            sel: *const i32, ld_sel: i32, pos_start: i32, m: i32, top_g: i32, mask: *mut u32, ld_mask: i32,
        ) -> i32;
        pub fn laiath_qwen4moe_hc_bcde_decode(
            xn: *const f32, w_down: *const u16, w_up: *const u16,
            lo_act: *mut f32, mixed: *mut f32, hc: i32, hidden: i32, low_rank: i32) -> i32;
        pub fn laiath_qwen4moe_gdn_inproj_decode(
            x: *const f32,
            qkv_sc: *const u16, qkv_va: *const i8, alpha_sc: *const u16, alpha_va: *const i8,
            beta_sc: *const u16, beta_va: *const i8, gate_sc: *const u16, gate_va: *const i8,
            qkv: *mut f32, alpha: *mut f32, beta: *mut f32, gate: *mut f32,
            n_qkv: i32, n_ab: i32, n_gate: i32, k: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_sparse_fa_gqa8_decode(
            q: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32,
            fa_rank: i32, n_blocks: i32, page_size: i32, kv_stride: i32, sel: *const i32,
            pos: i32, top_g: i32, n_heads: i32, n_kv: i32, scale: f32,
            out: *mut f32, part_acc: *mut f32, part_ml: *mut f32, ctr: *mut u32) -> i32;
        pub fn laiath_qwen4moe_moe_iq4xs_decode(
            x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            hidden: i32, ffn: i32, n_experts: i32, k: i32) -> i32;
        pub fn laiath_qwen4moe_moe_q4k_decode(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            xr: *mut f32, hidden: i32, ffn: i32, n_experts: i32, k: i32) -> i32;
        pub fn laiath_qwen4moe_f32_to_bf16_rne(x: *const f32, dst: *mut u16, n: i64) -> i32;
        pub fn laiath_qwen4moe_hc_lowrank_act_sk(part: *const f32, lo: *mut f32, lo_bf16: *mut u16, n: i32, kg: i32, hc: i32) -> i32;
        pub fn laiath_qwen4moe_swiglu_bf16(gate: *const f32, up: *const f32, dst: *mut u16, n: i32) -> i32;
        pub fn laiath_qwen4moe_rowdot_sigmoid(x: *const f32, w: *const f32, out: *mut f32, m: i32, k: i32) -> i32;
        pub fn laiath_qwen4moe_fa_q_rmsrope_qg(
            qg: *const f32, weight: *const f32, positions: *const i32, mrope_section: *const i32, dst: *mut f32,
            n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32, eps: f32) -> i32;
        pub fn laiath_qwen4moe_fa_gate_bf16(o: *const f32, qg: *const f32, out_bf16: *mut u16, rows: i32) -> i32;
        pub fn laiath_qwen4moe_fa_q_rmsrope_qg_bf16(
            qg: *const f32, weight: *const f32, positions: *const i32, mrope_section: *const i32, dst: *mut u16,
            n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32, eps: f32) -> i32;
        pub fn laiath_qwen4moe_bf16w_gemm_bf16in(
            weight: *const u16, input_bf16: *const u16, output: *mut f32, m: i32, nrows: i32, ncols: i32,
            grain: i32) -> i32;
        pub fn laiath_qwen4moe_gdn_prefill_chunked(
            qkv: *const f32, alpha: *const f32, beta: *const f32, z: *const f32,
            conv_w: *const f32, conv_state: *mut f32, ssm_a: *const f32, dt_bias: *const f32,
            ssm_norm: *const f32, state: *mut f32, out_bf16: *mut u16, out_f32: *mut f32,
            t: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32) -> i32;
        pub fn laiath_qwen4moe_gdn_core_decode(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_state: *const f32, state: *mut f32, conv_w: *const f32,
            ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, conv_state_new: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32, m: i32, row_states: *mut f32) -> i32;
        pub fn laiath_qwen4moe_hc_mix_decode(
            mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
            w_inject: *const u16, w_down: *const u16, w_up: *const u16,
            scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
            hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32;
        pub fn laiath_qwen4moe_hc_mix_decode_q8(
            mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
            w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
            w_up_d: *const u16, w_up_q: *const i8,
            scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
            m: i32, hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32;
        pub fn laiath_qwen4moe_hc_mix_mrow_q8(
            mode: i32, m: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
            w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
            w_up_d: *const u16, w_up_q: *const i8,
            scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
            hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32;
        pub fn laiath_qwen4moe_hc_mix_rrow_q8(
            mode: i32, m: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
            w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
            w_up_d: *const u16, w_up_q: *const i8,
            scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
            hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32;
        pub fn laiath_qwen4moe_moe_q5k_decode(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
            down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            xr: *mut f32, xs: *mut f32, ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32) -> i32;
        pub fn laiath_qwen4moe_idx_attn_decode(
            x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
            idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
            fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
            pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
            scale: f32, out: *mut f32, scratch: *mut f32, ctr: *mut u32) -> i32;
        pub fn laiath_qwen4moe_moe_iq4_prefill(
            x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            out: *mut f32, scratch: *mut u8, scratch_bytes: i64,
            m: i32, hidden: i32, ffn: i32, n_experts: i32, k: i32) -> i32;
        pub fn laiath_qwen4moe_moe_kq_prefill(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            out: *mut f32, scratch: *mut u8, scratch_bytes: i64,
            m: i32, hidden: i32, ffn: i32, n_experts: i32, k: i32) -> i32;
        pub fn laiath_qwen4moe_fa_decode_glue(
            qg: *const f32, q_out: *mut f32, gate: *mut f32, k: *mut f32, v: *const f32,
            q_norm: *const f32, k_norm: *const f32, positions: *const i32, mrope_section: *const i32,
            k_pool: *mut u16, v_pool: *mut u16, block_table: *const i32,
            fa_rank: i32, n_blocks: i32, page_size: i32, pos: i32,
            idx_k_raw: *const f32, idx_pool: *mut u16,
            n_heads: i32, n_kv: i32, head_dim: i32, n_rot: i32, theta_base: f32, eps: f32) -> i32;
        pub fn laiath_qwen4moe_hc_q8_widen_bf16(
            d: *const u16, q: *const i8, out: *mut u16, rows: i32, n_in: i32) -> i32;
        pub fn laiath_q4m_hc_mix_rows_q8(
            mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
            w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
            w_up_d: *const u16, w_up_q: *const i8, scratch: *mut f32, scratch_stride: i32,
            mixed: *mut f32, inj_out: *mut f32, rows: i32, hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32;
        pub fn laiath_q4m_hc_mix_rows_q8_path(force: i32) -> i32;
        pub fn laiath_q4m_gdn_core_rows(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            sess_conv: *const u64, sess_state: *const u64, snap_state: *const u64, snap_conv: *const u64,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, conv_scratch: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            n_sess: i32, m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
        pub fn laiath_q4m_kv_idx_write_rows(
            k_pool: *mut u16, v_pool: *mut u16, idx_pool: *mut u16,
            sess_bt: *const u64, sess_pos: *const i32, n_sess: i32, m: i32, r0: i32, rows: i32,
            n_blocks: i32, page_size: i32, kv_stride: i32, kv_dim: i32,
            k_src: *const f32, v_src: *const f32, idx_k_raw: *const f32) -> i32;
        pub fn laiath_q4m_idx_attn_rows(
            x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
            idx_pool: *mut u16, sess_bt: *const u64, sess_pos: *const i32, n_sess: i32, m: i32, r0: i32, rows: i32,
            n_blocks: i32, page_size: i32, fa_q: *const f32, k_pool: *const u16, v_pool: *const u16,
            kv_stride: i32, pool_rows: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32,
            freq_base: f32, eps: f32, scale: f32, out: *mut f32, scratch: *mut f32, scratch_stride: i32,
            ctr: *mut u32) -> i32;
        pub fn laiath_q4m_ple_mix_rows_f32(
            key_x: *mut f32, value: *const f32, hidden: *mut f32,
            norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
            conv_w_f16: *const u16, sess_state: *const u64, snap_state: *const u64, gate_scratch: *mut f32,
            n_sess: i32, m: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32) -> i32;
        pub fn laiath_q4m_hc_mix_rows_bf16(
            mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
            w_inject: *const u16, w_down: *const u16, w_up: *const u16, scratch: *mut f32, scratch_stride: i32,
            mixed: *mut f32, inj_out: *mut f32, rows: i32, hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32;
        pub fn laiath_q4m_bf16w_matvec_rows_f32io(
            weight: *const u16, input: *const f32, output: *mut f32, rows: i32, nrows: i32, ncols: i32) -> i32;
        pub fn laiath_qwen4moe_moe_q5k_prefill(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
            down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
            out: *mut f32, scratch: *mut u8, scratch_bytes: i64,
            m: i32, hidden: i32, ffn: i32, n_experts: i32, k: i32) -> i32;
    }
}

#[allow(unused_macros)]
macro_rules! traced {
    ($name:literal, $in:literal, $out:literal, $shape:expr, $call:expr) => {{
        if !crate::trace::enabled() {
            return unsafe { $call };
        }
        let t0 = crate::trace::now_ns();
        let rc = unsafe { $call };
        crate::trace::sync_if_enabled();
        let dur = crate::trace::now_ns() - t0;
        crate::trace::record($name, $in, $out, &$shape, t0, dur);
        rc
    }};
}

// ---------------------------------------------------------------------------------------------------------
// KD-1 (task 12-09-qwen4-35b-a3b-concurrent-decode-s1-quality, plan.md 7.5 C-ROWS / C-CAP / C-TALLY):
// N-row (R = N x M) qwen4moe kernels, sycl/esimd_qwen4moe_rows.cpp and sycl/ple_mix.cpp.
//
// Row layout (C-ROWS): R = n_sess * m rows, session-major (rows s*m .. s*m+m-1 = session s), row t of
// session s at absolute position sess_pos[s] + t. Per-session pointers (`sess_*`) and positions are HOST
// slices of length n_sess (device pointers as u64), read at call time and passed to the kernels by value
// (no device table; the slices may be dropped right after the call). Equivalent to row_session[r] = r / m,
// row_pos[r] = sess_pos[r / m] + r % m. Row-local buffers (q, k/v sources, scores, sel, out, partials) of a
// row-range entry start at row r0 of the R rows.
//
// C-CAP: the FA write, indexer and sparse-FA entries take a row range [r0, r0 + rows) with
// rows <= Q4M_ROWS_FA_CAP; the host calls them once per range of `q4m_rows_ranges(R, cap)`. The GDN and PLE
// entries never split (all R rows in one call). C-TALLY: see `Q4M_ROWS_FFI_PER_LAYER`.
// ---------------------------------------------------------------------------------------------------------

/// Most sessions one N-row call takes (the GdnStatePool slot count, `lib.rs` 16 slots).
pub const Q4M_ROWS_MAX_SESS: usize = 16;
/// Most rows per session (M = k + 1 <= VERIFY_M_MAX).
pub const Q4M_ROWS_MAX_M: usize = 5;
/// Per-launch row cap of `laiath_q4m_kv_idx_write_rows` and `laiath_q4m_idx_attn_rows`
/// (C-CAP). >= 20 = R_max at N 4 x M 5, so the served default (max_concurrent 4) never splits.
pub const Q4M_ROWS_FA_CAP: usize = 20;

/// FFI calls per layer of each C-TALLY kind for one row range (the FA kinds are multiplied by the number of
/// ranges, `q4m_rows_ranges(R, cap).len()`): (kind, layer type, FFI calls). `conv` is fused into `gdn`.
pub const Q4M_ROWS_FFI_PER_LAYER: [(&str, &str, usize); 6] = [
    ("gdn", "gdn", 1),            // laiath_q4m_gdn_core_rows (2 launches)
    ("conv", "gdn", 0),           // inside laiath_q4m_gdn_core_rows
    ("fa_write", "fa", 1),        // laiath_q4m_kv_idx_write_rows (1 launch), per range
    ("indexer", "fa", 1),         // retired m > 1 indexer row entry (removed), per range
    ("sparse_fa", "fa", 1),       // retired m > 1 sparse FA row entry (removed), per range
    ("ple", "ple", 1),            // laiath_q4m_ple_mix_rows_f32 (3 launches), at the PLE layer only
];

/// C-TALLY at m == 1 (KD-1b): same kinds and order as
/// [`Q4M_ROWS_FFI_PER_LAYER`] (which stays the m > 1 table); the indexer is the fused
/// [`laiath_q4m_idx_attn_rows`] (4 launches) per range and the sparse FA runs inside it (0, like `conv` in `gdn`);
/// `fa_write` is [`laiath_q4m_kv_idx_write_rows`] in its K/V-only form. FA layer at m == 1: 5 launches and 2 FFI
/// calls per range (m > 1: 2 indexer matvecs + 7 launches per range, 2 + 3 FFI calls per range).
pub const Q4M_ROWS_FFI_PER_LAYER_M1: [(&str, &str, usize); 6] = [
    ("gdn", "gdn", 1),            // laiath_q4m_gdn_core_rows (2 launches)
    ("conv", "gdn", 0),           // inside laiath_q4m_gdn_core_rows
    ("fa_write", "fa", 1),        // laiath_q4m_kv_idx_write_rows K/V only (1 launch), per range
    ("indexer", "fa", 1),         // laiath_q4m_idx_attn_rows (4 launches), per range
    ("sparse_fa", "fa", 0),       // inside laiath_q4m_idx_attn_rows
    ("ple", "ple", 1),            // laiath_q4m_ple_mix_rows_f32 (3 launches), at the PLE layer only
];

/// Row ranges `(r0, rows)` covering `[0, total)` with at most `min(cap, Q4M_ROWS_FA_CAP)` rows each
/// (`cap` = the host's `LAIATH_Q4M_CB_ROW_CAP` override, `None` = the kernel cap). Split by rows, never by
/// session: a range may start inside a session.
pub fn q4m_rows_ranges(total: usize, cap: Option<usize>) -> Vec<(usize, usize)> {
    let c = cap.unwrap_or(Q4M_ROWS_FA_CAP).clamp(1, Q4M_ROWS_FA_CAP);
    (0..total).step_by(c).map(|r0| (r0, c.min(total - r0))).collect()
}

/// Scratch element counts of `laiath_q4m_gdn_core_rows` for `n_sess` x `m`:
/// (conv_scratch f32, o_scratch f32, part_scratch f32).
pub fn q4m_gdn_core_rows_scratch(n_sess: usize, m: usize) -> (usize, usize, usize) {
    let r = n_sess * m;
    (n_sess * 8192 * 3, r * 4096, r * 2048)
}

/// KD-1 GDN core over R = n_sess * m rows: per row the math of [`laiath_qwen4moe_gdn_core_decode`]
/// (conv1d + SiLU, q/k L2 norm, gates, f32 gated delta rule, RMSNorm * ssm_norm * sigmoid(gate), Q8_0 ssm_out),
/// row r = (session r / m, step r % m). Session s: f32 state `sess_state[s]` [32*128*128] and conv state
/// `sess_conv[s]` [8192*3] (channel-major, 3 taps, oldest first), both updated IN PLACE (no ping-pong); its m
/// rows run in order (= m consecutive decode steps; m == 1 is bit-identical to the decode entry).
/// qkv [R, 8192], alpha / beta [R, 32], gate [R, 4096], out [R, 2048] f32, row-major. Scratch:
/// [`q4m_gdn_core_rows_scratch`].
/// KD-2 per-token snapshots: `snap_state` / `snap_conv` both null = no snapshot (the KD-1 kernel and bytes), or
/// both HOST arrays of `n_sess * (m - 1)` device pointers (m >= 2; entry `s * (m - 1) + t`, session order of
/// `sess_state`): slot t of session s receives the f32 state [32*128*128] / conv state [8192*3] after row (s, t),
/// t in 0..m-1 (byte-equal to `state_out[t]` / `conv_out[t]` of [`laiath_qwen4moe_gdn_core1_rows`] on that session);
/// the state after the last row stays in `sess_state` / `sess_conv`. Written by the same 2 launches (any N, m).
/// Session pointers and slots 16 B aligned, pairwise disjoint and disjoint from every other buffer; n_sess <= 16,
/// m <= 5; shape = [`GDN_CORE_DECODE_SHAPE`]. -4 (nothing launched) otherwise (also: one table null, tables at
/// m == 1). Fixed-order reductions.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_q4m_gdn_core_rows(
    qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
    sess_conv: &[u64], sess_state: &[u64], snap_state: *const u64, snap_conv: *const u64,
    conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
    ssm_out_scales: *const u16, ssm_out_values: *const i8,
    out: *mut f32, conv_scratch: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
    m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32 {
    if sess_conv.len() != sess_state.len() {
        return -4;
    }
    let n_sess = sess_state.len() as i32;
    traced!("laiath_q4m_gdn_core_rows", "f32,q8_0", "f32", format!("n_sess={n_sess} m={m}"),
        raw::laiath_q4m_gdn_core_rows(
            qkv, alpha, beta, gate, sess_conv.as_ptr(), sess_state.as_ptr(), snap_state, snap_conv,
            conv_w, ssm_a, dt_bias, ssm_norm, ssm_out_scales, ssm_out_values,
            out, conv_scratch, o_scratch, part_scratch, n_sess, m, n_qk_heads, n_v_heads, s_k, hidden))
}

/// KD-1 FA write of the row range [r0, r0 + rows): bf16 (RTE) K and V rows [kv_dim] at pool row
/// `bt_s[p / page] * page + p % page` (p = the row's position, bt_s = `sess_bt[s]`, per-layer pre-offset pools,
/// fa_rank 0) and the raw index key (bf16 RNE of idx_k_raw [128]) into `idx_pool` row [0, 128).
/// K/V-only form (KD-1b): `idx_pool` and `idx_k_raw` both null writes K and V only (the m == 1 batched path, where
/// [`laiath_q4m_idx_attn_rows`] writes the raw key); exactly one of them null returns -4.
/// k_src / v_src [rows, kv_dim], idx_k_raw [rows, 128] f32 (row-local). Same bytes as
/// `laiath_kv_write_pos_bf16_paged_m` + `laiath_qwen4exp_idx_kwrite_pool_m`'s raw write per session.
/// rows <= [`Q4M_ROWS_FA_CAP`]; every row's page < n_blocks; page_size % 4 == 0. -4 otherwise.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_q4m_kv_idx_write_rows(
    k_pool: *mut u16, v_pool: *mut u16, idx_pool: *mut u16,
    sess_bt: &[u64], sess_pos: &[i32], m: i32, r0: i32, rows: i32,
    n_blocks: i32, page_size: i32, kv_stride: i32, kv_dim: i32,
    k_src: *const f32, v_src: *const f32, idx_k_raw: *const f32) -> i32 {
    if sess_bt.len() != sess_pos.len() {
        return -4;
    }
    let n_sess = sess_bt.len() as i32;
    traced!("laiath_q4m_kv_idx_write_rows", "f32", "bf16", format!("n_sess={n_sess} m={m} r0={r0} rows={rows}"),
        raw::laiath_q4m_kv_idx_write_rows(
            k_pool, v_pool, idx_pool, sess_bt.as_ptr(), sess_pos.as_ptr(), n_sess, m, r0, rows,
            n_blocks, page_size, kv_stride, kv_dim, k_src, v_src, idx_k_raw))
}

/// KD-1 PLE mix over R = n_sess * m session-major rows: `laiath_ple_mix_f32`'s math, session s's conv
/// state `sess_state[s]` ([S*D, (K-1)*dil] f32, updated in place; pairwise disjoint). key_x / hidden
/// [R, S*D], value [R, D], gate_scratch [R, S] f32. m == 1 equals one `laiath_ple_mix_f32(n_tokens 1)` call
/// per session. n_sess <= 16, m <= 5. -4 otherwise. No snapshot (see [`laiath_q4m_ple_mix_rows_snap_f32`]).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_q4m_ple_mix_rows_f32(
    key_x: *mut f32, value: *const f32, hidden: *mut f32,
    norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
    conv_w_f16: *const u16, sess_state: &[u64], gate_scratch: *mut f32,
    m: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32) -> i32 {
    let n_sess = sess_state.len() as i32;
    traced!("laiath_q4m_ple_mix_rows_f32", "f32,f16", "f32", format!("n_sess={n_sess} m={m}"),
        raw::laiath_q4m_ple_mix_rows_f32(
            key_x, value, hidden, norm_key, norm_query, norm_conv, conv_w_f16, sess_state.as_ptr(),
            std::ptr::null(), gate_scratch, n_sess, m, n_streams, dim, conv_k, dilation, eps))
}

/// KD-2 (RT-175) [`laiath_q4m_ple_mix_rows_f32`] with per-session per-slot PLE conv snapshots: `snap` is a HOST
/// array of `sess_state.len() * (m - 1)` device pointers (entry `s * (m - 1) + t`), each a [S*D, (K-1)*dil] f32
/// buffer that receives session s's conv state after its row t, t in 0..m-1 (byte-equal to the solo verify's
/// per-row `laiath_ple_mix_f32(n_tokens 1)` + `Qwen4MoeRowSnaps::save_ple` slot t); the live state after the last
/// row stays in `sess_state`. An empty `snap` = no snapshot (the plain entry's bytes and kernels). Same 3 launches
/// for any N and m. Slots 4 B aligned, pairwise disjoint and disjoint from every session state; m >= 2 when `snap`
/// is not empty. -4 (nothing launched) otherwise.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_q4m_ple_mix_rows_snap_f32(
    key_x: *mut f32, value: *const f32, hidden: *mut f32,
    norm_key: *const f32, norm_query: *const f32, norm_conv: *const f32,
    conv_w_f16: *const u16, sess_state: &[u64], snap: &[u64], gate_scratch: *mut f32,
    m: i32, n_streams: i32, dim: i32, conv_k: i32, dilation: i32, eps: f32) -> i32 {
    let n_sess = sess_state.len() as i32;
    if !snap.is_empty() && (m < 2 || snap.len() != sess_state.len() * (m as usize - 1)) {
        return -4;
    }
    let sp = if snap.is_empty() { std::ptr::null() } else { snap.as_ptr() };
    traced!("laiath_q4m_ple_mix_rows_f32", "f32,f16", "f32", format!("n_sess={n_sess} m={m} snap={}", !snap.is_empty()),
        raw::laiath_q4m_ple_mix_rows_f32(
            key_x, value, hidden, norm_key, norm_query, norm_conv, conv_w_f16, sess_state.as_ptr(), sp,
            gate_scratch, n_sess, m, n_streams, dim, conv_k, dilation, eps))
}


/// E1. Decode / small-m routed gate+up+SwiGLU for IQ4_XS AOS experts, token-major rows.
/// For r in [0, n_rows): t = r / k, e = row_exp[r];
///   act[r*n + i] = silu(G_e[i] . x[t]) * (U_e[i] . x[t])   (f32; silu(g) = g / (1 + exp(-g)))
/// e outside [0, n_experts) writes act row r = +0.0.
/// gate/up: base of [n_experts][n][k_dim/256 * 136 B]; expert_stride bytes; x [n_rows/k, k_dim] f32.
/// Requires n % 8 == 0, k_dim % 256 == 0, n_rows % k == 0, gate/up/expert_stride 8-byte aligned,
/// x 16-byte aligned. Returns 0, -4 bad args, -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_moe_iq4xs_gate_up_swiglu_rows_f32(
    gate: *const u8, up: *const u8, expert_stride: i64,
    x: *const f32, row_exp: *const i32, act: *mut f32,
    n_rows: i32, n: i32, k_dim: i32, k: i32, n_experts: i32) -> i32 {
    traced!("laiath_moe_iq4xs_gate_up_swiglu_rows_f32", "u8,f32,i32", "f32",
        format!("n_rows={n_rows} n={n} k_dim={k_dim} k={k} n_experts={n_experts}"),
        raw::laiath_moe_iq4xs_gate_up_swiglu_rows_f32(gate, up, expert_stride, x, row_exp, act, n_rows, n, k_dim, k, n_experts))
}

/// E2. Prefill small-nt routed gate+up for IQ4_XS AOS experts over expert-sorted gathered rows.
/// For r in [0, n_rows): e = row_exp[r]; e < 0 -> row untouched;
///   e >= n_experts -> gate/up rows r = +0.0;
///   else gate_out[r*n+i] = bf16_rne(G_e[i] . x[r]), up_out[r*n+i] = bf16_rne(U_e[i] . x[r]),
///   x [n_rows, k_dim] bf16 bits, f32 accumulation.
/// Same alignment/shape rules as E1 (x 16-byte aligned, gate_out/up_out 2-byte aligned).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_moe_iq4xs_gate_up_rows_bf16io(
    gate: *const u8, up: *const u8, expert_stride: i64,
    x_bf16: *const u16, row_exp: *const i32, gate_out: *mut u16, up_out: *mut u16,
    n_rows: i32, n: i32, k_dim: i32, n_experts: i32) -> i32 {
    traced!("laiath_moe_iq4xs_gate_up_rows_bf16io", "u8,bf16,i32", "bf16",
        format!("n_rows={n_rows} n={n} k_dim={k_dim} n_experts={n_experts}"),
        raw::laiath_moe_iq4xs_gate_up_rows_bf16io(gate, up, expert_stride, x_bf16, row_exp, gate_out, up_out, n_rows, n, k_dim, n_experts))
}

/// E3. Sparse paged GQA FA, any GQA = n_heads / n_kv divisible by 2. Same arguments,
/// layouts, scratch and return codes as `qwen4exp_indexer::laiath_qwen4exp_sparse_fa_m`;
/// scratch sizes from `qwen4exp_indexer::sparse_fa_scratch_floats(m, n_heads, top_g)`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_sparse_fa_m(
    q: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32,
    fa_rank: i32, n_blocks: i32, page_size: i32, kv_stride: i32,
    sel: *const i32, ld_sel: i32, pos_start: i32, m: i32, top_g: i32,
    n_heads: i32, n_kv: i32, scale: f32, out: *mut f32, part_acc: *mut f32, part_ml: *mut f32) -> i32 {
    traced!("laiath_qwen4moe_sparse_fa_m", "f32,bf16,i32", "f32",
        format!("pos_start={pos_start} m={m} top_g={top_g} n_heads={n_heads} n_kv={n_kv}"),
        raw::laiath_qwen4moe_sparse_fa_m(
            q, k_pool, v_pool, block_table, fa_rank, n_blocks, page_size, kv_stride,
            sel, ld_sel, pos_start, m, top_g, n_heads, n_kv, scale, out, part_acc, part_ml))
}

/// Cells per word of the prefill group mask (32 groups of `KPOOL` = 4 cells): one word per 128-cell
/// KV chunk of `laiath_qwen4moe_fa_prefill`.
pub const FA_PREFILL_MASK_CELLS: usize = 128;

/// u32 words per row of the prefill group mask covering `kv_len` cells.
pub fn fa_prefill_mask_words(kv_len: usize) -> usize {
    kv_len.div_ceil(FA_PREFILL_MASK_CELLS).max(1)
}

/// Leading rows of `[pos_start, pos_start + m)` whose selection is every cell `0..=p` (dense causal):
/// `laiath_qwen4exp_idx_select_m` keeps all groups while `n_vis = (p + 1) / 4 <= top_g`, i.e.
/// `p <= 4 * top_g + 2`, plus the tail cells.
pub fn fa_prefill_dense_rows(pos_start: usize, m: usize, top_g: usize) -> usize {
    (4 * top_g + 3).saturating_sub(pos_start).min(m)
}

/// Prefill attention core (sycl/sdp_q4m_fa_prefill_lgrf.cpp, LGRF DLL): causal paged GQA flash
/// attention, head dim 256, bf16 DPAS for Q.K^T (q rounded to bf16) and P.V (P rounded to bf16),
/// f32 online softmax. Rows `[pos_start, pos_start + m)`:
///   out[t, h] = softmax_j(scale * q[t, h] . K[j]) V[j]   over j <= pos_start + t,
/// restricted for rows `t >= mask_row0` (when `mask` is non-null) to cells j whose group bit
/// `mask[(t - mask_row0) * ld_mask + j / 128] >> ((j / 4) % 32) & 1` is set (built by
/// [`laiath_qwen4moe_sel_group_mask_m`]). q / out `[m, n_heads, 256]` f32 64 B aligned; K/V bf16
/// pools pre-offset to the layer slice (fa_rank 0), row stride `kv_stride == n_kv * 256`,
/// `page_size % 16 == 0`, `pool_rows` rows addressable from the base. -4 = unsupported shape.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_fa_prefill(
    q: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32,
    n_blocks: i32, page_size: i32, kv_stride: i32, pool_rows: i32,
    pos_start: i32, m: i32, n_heads: i32, n_kv: i32, scale: f32,
    mask: *const u32, ld_mask: i32, mask_row0: i32, out: *mut f32) -> i32 {
    traced!("laiath_qwen4moe_fa_prefill_lgrf", "f32,bf16,u32", "f32",
        format!("pos_start={pos_start} m={m} n_heads={n_heads} n_kv={n_kv} masked={}", !mask.is_null()),
        raw::laiath_qwen4moe_fa_prefill_lgrf(
            q, k_pool, v_pool, block_table, n_blocks, page_size, kv_stride, pool_rows,
            pos_start, m, n_heads, n_kv, scale, mask, ld_mask, mask_row0, out))
}

/// v2 of [`laiath_qwen4moe_fa_prefill`] (same bits, faster schedule). `gate_qg` non-null: q is bf16 `[m, n_heads, 256]`
/// (from [`laiath_qwen4moe_fa_q_rmsrope_qg_bf16`]) and the kernel fuses
/// [`laiath_qwen4moe_fa_gate_bf16`]: writes `out_bf16 [m, n_heads * 256]` = RNE_bf16(o * sigmoid(gate)) with the
/// gate read from the interleaved q+gate rows `[m][n_heads][q 256 | gate 256]` f32 (`out` unused); else `out` f32.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_fa_prefill2(
    q: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32,
    n_blocks: i32, page_size: i32, kv_stride: i32, pool_rows: i32,
    pos_start: i32, m: i32, n_heads: i32, n_kv: i32, scale: f32,
    mask: *const u32, ld_mask: i32, mask_row0: i32, out: *mut f32, gate_qg: *const f32, out_bf16: *mut u16) -> i32 {
    traced!("laiath_qwen4moe_fa_prefill2_lgrf", "f32,bf16,u32", "f32|bf16",
        format!("pos_start={pos_start} m={m} n_heads={n_heads} n_kv={n_kv} masked={} gated={}", !mask.is_null(), !gate_qg.is_null()),
        raw::laiath_qwen4moe_fa_prefill2_lgrf(
            q, k_pool, v_pool, block_table, n_blocks, page_size, kv_stride, pool_rows,
            pos_start, m, n_heads, n_kv, scale, mask, ld_mask, mask_row0, out, gate_qg, out_bf16))
}

/// u32 per 16-token tile of the [`laiath_qwen4moe_fa_prefill_sp`] plan scratch (= `q4mfa_sp_plan_stride`).
pub fn fa_sp_plan_stride(ld_mask: usize) -> usize {
    16 + 48 * ld_mask
}

/// q4m_dec I sparse variant of [`laiath_qwen4moe_fa_prefill2`] for rows that ALL carry a selection (mask row 0 = row
/// 0): a WG = 16 tokens x the 8 q heads of one kv head walks only the union of the tokens' selected groups (plan
/// launch + FA launch). `plan`: `ceil(m / 16) * fa_sp_plan_stride(ld_mask)` u32, 64 B aligned. GQA 8 only (-4
/// otherwise). Same cells as the masked kernel, different chunking (not bitwise vs it; deterministic).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_fa_prefill_sp(
    q: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32,
    n_blocks: i32, page_size: i32, kv_stride: i32, pool_rows: i32,
    pos_start: i32, m: i32, n_heads: i32, n_kv: i32, scale: f32,
    mask: *const u32, ld_mask: i32, plan: *mut u32, out: *mut f32, gate_qg: *const f32, out_bf16: *mut u16) -> i32 {
    traced!("laiath_qwen4moe_fa_prefill_sp_lgrf", "f32,bf16,u32", "f32|bf16",
        format!("pos_start={pos_start} m={m} n_heads={n_heads} n_kv={n_kv} gated={}", !gate_qg.is_null()),
        raw::laiath_qwen4moe_fa_prefill_sp_lgrf(
            q, k_pool, v_pool, block_table, n_blocks, page_size, kv_stride, pool_rows,
            pos_start, m, n_heads, n_kv, scale, mask, ld_mask, plan, out, gate_qg, out_bf16))
}

/// Group bitmask of the selected-cell lists `sel [m, ld_sel]` (from
/// `qwen4exp_indexer::laiath_qwen4exp_idx_select_m`) for rows `[pos_start, pos_start + m)`:
/// `mask [m, ld_mask]` u32, words `w < fa_prefill_mask_words(pos_start + m)`, bit `g % 32` of word
/// `g / 32` = group g selected or `g >= n_vis` (tail). -4 = bad arguments.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_sel_group_mask_m(
    sel: *const i32, ld_sel: i32, pos_start: i32, m: i32, top_g: i32, mask: *mut u32, ld_mask: i32) -> i32 {
    traced!("laiath_qwen4moe_sel_group_mask_m", "i32", "u32",
        format!("pos_start={pos_start} m={m} top_g={top_g}"),
        raw::laiath_qwen4moe_sel_group_mask_m(sel, ld_sel, pos_start, m, top_g, mask, ld_mask))
}

/// E4. qwen4moe decode hyper-connection mix steps B-E fused into two launches
/// (sycl/esimd_qwen4moe_hc_bcde.cpp), m = 1 only:
///   lo_act[i] = bf16_rne(silu((W_down[i] . bf16_rne(xn)) / 4))        i < low_rank
///   gate[k]   = W_up[k] . lo_act                                       k < hc * hidden
///   mixed[j]  = 0.25 * sum_s xn[s*hidden + j] * sigmoid(gate[s*hidden + j])   j < hidden
/// xn [hc * hidden] f32, w_down bf16 [low_rank, hc * hidden], w_up bf16 [hc * hidden, low_rank],
/// lo_act [low_rank] f32 scratch, mixed [hidden] f32. Fixed-order reductions (deterministic).
/// Only hc = 4, hidden = 2048, low_rank = 256 is supported; any other shape, a null pointer
/// or a misaligned pointer returns -4 without launching. -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_hc_bcde_decode(
    xn: *const f32, w_down: *const u16, w_up: *const u16,
    lo_act: *mut f32, mixed: *mut f32, hc: i32, hidden: i32, low_rank: i32) -> i32 {
    traced!("laiath_qwen4moe_hc_bcde_decode", "f32,bf16", "f32",
        format!("hc={hc} hidden={hidden} low_rank={low_rank}"),
        raw::laiath_qwen4moe_hc_bcde_decode(xn, w_down, w_up, lo_act, mixed, hc, hidden, low_rank))
}

/// Shape that `laiath_qwen4moe_hc_bcde_decode` supports: (hc, hidden, low_rank).
pub const HC_BCDE_DECODE_SHAPE: (usize, usize, usize) = (4, 2048, 256);

/// E5. qwen4moe decode GDN input projections fused into ONE launch
/// (sycl/esimd_qwen4moe_gdn_inproj.cpp), m = 1 only. Four Q8_0 SOA matvecs over the same x:
///   qkv[r] = Wqkv[r] . x (r < n_qkv), alpha[r] = Walpha[r] . x, beta[r] = Wbeta[r] . x (r < n_ab),
///   gate[r] = Wgate[r] . x (r < n_gate)
/// x [k] f32; each projection reads its own SOA pair in place (scales fp16 [rows * k / 32],
/// values int8 [rows * k]); outputs f32 [rows]. Fixed-order reductions, no atomics
/// (deterministic). Only n_qkv = 8192, n_ab = 32, n_gate = 4096, k = 2048 is supported; any other
/// shape, a null pointer, a weight pointer not 64 B aligned, x not 16 B aligned or an output not
/// 4 B aligned returns -4 without launching. -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_gdn_inproj_decode(
    x: *const f32,
    qkv_sc: *const u16, qkv_va: *const i8, alpha_sc: *const u16, alpha_va: *const i8,
    beta_sc: *const u16, beta_va: *const i8, gate_sc: *const u16, gate_va: *const i8,
    qkv: *mut f32, alpha: *mut f32, beta: *mut f32, gate: *mut f32,
    n_qkv: i32, n_ab: i32, n_gate: i32, k: i32) -> i32 {
    traced!("laiath_qwen4moe_gdn_inproj_decode", "f32,q8_0", "f32",
        format!("n_qkv={n_qkv} n_ab={n_ab} n_gate={n_gate} k={k}"),
        raw::laiath_qwen4moe_gdn_inproj_decode(
            x, qkv_sc, qkv_va, alpha_sc, alpha_va, beta_sc, beta_va, gate_sc, gate_va,
            qkv, alpha, beta, gate, n_qkv, n_ab, n_gate, k, 1))
}

/// Shape that `laiath_qwen4moe_gdn_inproj_decode` supports: (n_qkv, n_ab, n_gate, k).
pub const GDN_INPROJ_DECODE_SHAPE: (usize, usize, usize, usize) = (8192, 32, 4096, 2048);

/// E6. qwen4moe decode sparse FA (GQA 8) + split-K combine in ONE launch
/// (sycl/esimd_qwen4moe_attn_decode.cpp), m = 1 only. Same result as
/// `laiath_qwen4moe_sparse_fa_m(.., sel, ld_sel, pos, 1, top_g, ..)` over the selected-cell list of
/// `qwen4exp_indexer::laiath_qwen4exp_idx_select_m` (runs of 4 consecutive cells):
///   out[h] = softmax(scale * q[h] . K[sel]) V[sel]   h < n_heads, kv head h / 8
/// q [n_heads, 256] f32, K/V paged bf16 pools (row stride kv_stride, kv head at kvh * 256),
/// out [n_heads, 256] f32. Scratch (sizes from [`sparse_fa_gqa8_decode_scratch`]): part_acc f32,
/// part_ml f32, ctr u32 zero-initialised once (the kernel resets it itself after each call).
/// Fixed-order combine, integer arrival ticket only (deterministic). Only n_heads = 8 * n_kv,
/// page_size 64, top_g in 1..=512, kv_stride >= n_kv * 256; else -4 without launching.
/// -1 SYCL / other exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_sparse_fa_gqa8_decode(
    q: *const f32, k_pool: *const u16, v_pool: *const u16, block_table: *const i32,
    fa_rank: i32, n_blocks: i32, page_size: i32, kv_stride: i32, sel: *const i32,
    pos: i32, top_g: i32, n_heads: i32, n_kv: i32, scale: f32,
    out: *mut f32, part_acc: *mut f32, part_ml: *mut f32, ctr: *mut u32) -> i32 {
    traced!("laiath_qwen4moe_sparse_fa_gqa8_decode", "f32,bf16,i32", "f32",
        format!("pos={pos} top_g={top_g} n_heads={n_heads} n_kv={n_kv}"),
        raw::laiath_qwen4moe_sparse_fa_gqa8_decode(
            q, k_pool, v_pool, block_table, fa_rank, n_blocks, page_size, kv_stride, sel,
            pos, top_g, n_heads, n_kv, scale, out, part_acc, part_ml, ctr))
}

/// E12. qwen4moe FA decode glue in ONE launch (sycl/esimd_qwen4moe_fa_decode_glue.cpp), m = 1 only.
/// Same bytes as the six-launch chain of forward/qwen4moe_attn.rs fa_indexer_decode:
///   `elementwise::laiath_interleaved_split(qg, q_out, gate, n_heads, head_dim)`;
///   `laiath_rms_norm_rope_neox_per_head_mrope` on q_out (q_norm, n_heads) and on k in place (k_norm, n_kv);
///   `laiath_kv_write_pos_bf16_paged` of k into k_pool and of v into v_pool (kv_stride n_kv * head_dim);
///   the raw-key launch of `qwen4exp_indexer::laiath_qwen4exp_idx_kwrite_pool_m(.., pos, 1, idx_k_raw, ..)`.
/// The group pooling of that entry (pos % 4 == 3) is NOT done here: call
/// `qwen4exp_indexer::laiath_qwen4exp_idx_pool_m` after this launch.
/// `idx_k_raw` or `idx_pool` null drops the raw-key write (idx_pool untouched); the qwen4moe decode uses this
/// mode because `laiath_qwen4moe_idx_attn_decode` owns the indexer matvecs, key write and pooling.
/// qg [n_heads, 2 * 256] f32 (q | gate per head), q_out / gate [n_heads, 256] f32, k / v [n_kv, 256] f32,
/// positions [3] i32 and mrope_section [3] i32 and block_table on the device, idx_k_raw [128] f32,
/// idx_pool bf16 rows of 256. Every output element has one writer, no atomics (deterministic).
/// Only head_dim 256, n_rot 64; returns 0, -1 head_dim / n_rot, -2 bad shape, -3 pos < 0, -4 page out of
/// range, -5 SYCL exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_fa_decode_glue(
    qg: *const f32, q_out: *mut f32, gate: *mut f32, k: *mut f32, v: *const f32,
    q_norm: *const f32, k_norm: *const f32, positions: *const i32, mrope_section: *const i32,
    k_pool: *mut u16, v_pool: *mut u16, block_table: *const i32,
    fa_rank: i32, n_blocks: i32, page_size: i32, pos: i32,
    idx_k_raw: *const f32, idx_pool: *mut u16,
    n_heads: i32, n_kv: i32, head_dim: i32, n_rot: i32, theta_base: f32, eps: f32) -> i32 {
    traced!("laiath_qwen4moe_fa_decode_glue", "f32,i32", "f32,bf16",
        format!("pos={pos} n_heads={n_heads} n_kv={n_kv} head_dim={head_dim} n_rot={n_rot}"),
        raw::laiath_qwen4moe_fa_decode_glue(
            qg, q_out, gate, k, v, q_norm, k_norm, positions, mrope_section, k_pool, v_pool, block_table,
            fa_rank, n_blocks, page_size, pos, idx_k_raw, idx_pool,
            n_heads, n_kv, head_dim, n_rot, theta_base, eps))
}

/// Shape that `laiath_qwen4moe_fa_decode_glue` supports: (head_dim, n_rot).
pub const FA_DECODE_GLUE_SHAPE: (usize, usize) = (256, 64);

/// Scratch element counts of `laiath_qwen4moe_sparse_fa_gqa8_decode` for `n_heads` q heads over
/// `n_kv` kv heads: (part_acc f32, part_ml f32, ctr u32) = (n_heads*33*256, n_heads*128, n_kv*16).
pub fn sparse_fa_gqa8_decode_scratch(n_heads: usize, n_kv: usize) -> (usize, usize, usize) {
    (n_heads * 33 * 256, n_heads * 128, n_kv * 16)
}

/// E7. qwen4moe decode MoE block of an IQ4_XS layer in THREE launches
/// (sycl/esimd_qwen4moe_moe_decode.cpp), m = 1 only. Same result as the 12-launch chain of
/// forward/qwen4moe_moe.rs `moe_iq4xs_rows` at m = 1:
///   logits = Wr x; (idx, wgt) = top-8 of logits (ties -> lowest index), softmax over the 8;
///   act[j] = silu(G_e x) * (U_e x), e = idx[j] (IQ4_XS raw GGUF rows, expert stride ffn * hidden/256 * 136 B);
///   out = sum_j wgt[j] * (D_e act[j]) (Q5_K SOA planes, fixed j order)
///         + sigmoid(gsh . x) * (Sd (silu(Sg x) * (Su x)))  (Q8_0 SOA shared expert), no residual.
/// x [hidden] f32, router_w [n_experts, hidden] f32, shexp_gate_inp [hidden] f32, out [hidden] f32.
/// Scratch (device): logits f32 [n_experts], idx i32 [k], wgt f32 [k], act f32 [k * ffn], sha f32 [ffn],
/// ssc f32 [1]. Fixed-order reductions, no atomics (deterministic). Only (hidden, ffn, n_experts, k) =
/// [`MOE_IQ4XS_DECODE_SHAPE`]; any other shape, a null pointer or a misaligned pointer (16 B: x, router_w,
/// shexp_gate_inp, down_qh, down_qs, Q8 values, idx, wgt, act, sha; 8 B: gate/up, down_scales; 32 B: Q8 scales;
/// 4 B: the rest) returns -4 without launching. -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_iq4xs_decode(
    x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
    down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    hidden: i32, ffn: i32, n_experts: i32, k: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_iq4xs_decode", "f32,iq4_xs,q5_k,q8_0", "f32",
        format!("hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw::laiath_qwen4moe_moe_iq4xs_decode(
            x, router_w, gate_exps, up_exps, down_d, down_dmin, down_scales, down_qh, down_qs,
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
            out, logits, idx, wgt, act, sha, ssc, hidden, ffn, n_experts, k))
}

/// Shape that `laiath_qwen4moe_moe_iq4xs_decode` supports: (hidden, ffn, n_experts, k).
pub const MOE_IQ4XS_DECODE_SHAPE: (usize, usize, usize, usize) = (2048, 512, 256, 8);

/// E8. qwen4moe decode MoE block of a Q4_K gate/up, Q5_K down, Q8_0 shared-expert layer in THREE launches
/// (sycl/esimd_qwen4moe_moe_kq_decode.cpp), m = 1 only. Same result as the K-quant chain of
/// forward/qwen4moe_moe.rs `moe_kquant` at m = 1 (up to the chain's bf16 rounding of the routed sum):
///   xb = bf16(x) (RNE); logits = Wr_bf16 xb (f32 accumulate); (idx, wgt) = top-8 of logits (ties -> lowest
///   index), softmax over the 8; act[j] = silu(G_e xb) * (U_e xb), e = idx[j] (Q4_K SOA planes, block
///   (e * ffn + r) * hidden/256 + b); out = sum_j wgt[j] * (D_e act[j]) (Q5_K SOA planes, legacy qh, fixed j
///   order) + sigmoid(gsh . xb) * (Sd (silu(Sg xb) * (Su xb))) (Q8_0 SOA shared expert), no residual.
/// x [hidden] f32, router_w_bf16 [n_experts, hidden] bf16 bits, shexp_gate_inp [hidden] f32, out [hidden] f32.
/// Scratch (device): logits f32 [n_experts], idx i32 [k], wgt f32 [k], act f32 [k * ffn], sha f32 [ffn],
/// ssc f32 [1], xr f32 [hidden]. Fixed-order reductions, no atomics (deterministic). Only (hidden, ffn,
/// n_experts, k) = [`MOE_Q4K_DECODE_SHAPE`]; any other shape, a null pointer or a misaligned pointer (16 B: x,
/// router_w_bf16, shexp_gate_inp, down_qh, down_qs, Q8 values, idx, wgt, act, sha, xr; 8 B: gate/up qs,
/// down_scales; 4 B: gate/up scales, down d/dmin, out, logits, ssc; 2 B: gate/up d/dmin; 32 B: Q8 scales)
/// returns -4 without launching. -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_q4k_decode(
    x: *const f32, router_w_bf16: *const u16,
    gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
    up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
    down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    xr: *mut f32, hidden: i32, ffn: i32, n_experts: i32, k: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_q4k_decode", "f32,bf16,q4_k,q5_k,q8_0", "f32",
        format!("hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw::laiath_qwen4moe_moe_q4k_decode(
            x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs,
            down_d, down_dmin, down_scales, down_qh, down_qs,
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
            out, logits, idx, wgt, act, sha, ssc, xr, hidden, ffn, n_experts, k))
}

/// Shape that `laiath_qwen4moe_moe_q4k_decode` supports: (hidden, ffn, n_experts, k).
pub const MOE_Q4K_DECODE_SHAPE: (usize, usize, usize, usize) = (2048, 512, 256, 8);

/// E9. qwen4moe decode GDN core of one layer in TWO launches (sycl/esimd_qwen4moe_gdn_core_decode.cpp),
/// m = 1 only. Same result as the F32 chain of forward/qwen4moe_gdn.rs after the fused input projection
/// (conv1d+SiLU, QKV split/expand, gdn_gate, beta sigmoid, gated delta net, RMSNorm, sigmoid(gate) mul,
/// Q8_0 ssm_out):
///   conv[c] = silu(w[c,0] cs[c,0] + w[c,1] cs[c,1] + w[c,2] cs[c,2] + w[c,3] qkv[c]);
///   conv_state_new[c] = (cs[c,1], cs[c,2], qkv[c]);  v-head h uses q / k of qk head h % n_qk_heads,
///   q, k L2-normalized, q *= 1/sqrt(s_k); g = exp(ssm_a[h] softplus(alpha[h] + dt_bias[h])), b = sigmoid(beta[h]);
///   S[h][v] *= g; S[h][v] += k (v_in[v] - S[h][v] . k) b; o[v] = S[h][v] . q   (state updated in place);
///   y = o rsqrt(mean_head(o^2) + 1e-6) ssm_norm sigmoid(gate);  out = Wq8 y.
/// qkv f32 [8192], alpha / beta f32 [32], gate f32 [4096], conv_state / conv_state_new f32 [8192 * 3]
/// (distinct), state f32 [32 * 128 * 128], conv_w f32 [8192 * 4], ssm_a / dt_bias f32 [32], ssm_norm f32 [128],
/// ssm_out Q8_0 SOA (scales fp16 [2048 * 128], values int8 [2048 * 4096]), out f32 [2048].
/// Scratch (device, sizes [`GDN_CORE_DECODE_SCRATCH`]): o_scratch f32, part_scratch f32; no zeroing needed.
/// Fixed-order reductions, no atomics (deterministic). Only (n_qk_heads, n_v_heads, s_k, hidden) =
/// [`GDN_CORE_DECODE_SHAPE`]; any other shape, a null pointer, a misaligned pointer (16 B: qkv, gate, conv
/// states, state, conv_w, ssm_norm, scratch; 64 B: ssm_out scales / values; 4 B: the rest) or a written range
/// overlapping another written or read range returns -4 without launching. -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_gdn_core_decode(
    qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
    conv_state: *const f32, state: *mut f32, conv_w: *const f32,
    ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
    ssm_out_scales: *const u16, ssm_out_values: *const i8,
    out: *mut f32, conv_state_new: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
    n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32 {
    traced!("laiath_qwen4moe_gdn_core_decode", "f32,q8_0", "f32",
        format!("n_qk_heads={n_qk_heads} n_v_heads={n_v_heads} s_k={s_k} hidden={hidden}"),
        raw::laiath_qwen4moe_gdn_core_decode(
            qkv, alpha, beta, gate, conv_state, state, conv_w, ssm_a, dt_bias, ssm_norm,
            ssm_out_scales, ssm_out_values, out, conv_state_new, o_scratch, part_scratch,
            n_qk_heads, n_v_heads, s_k, hidden, 1, std::ptr::null_mut()))
}

/// E11. qwen4moe prefill GDN mixer core (sycl/esimd_qwen4moe_gdn_prefill.cpp): one launch (+ a conv-history
/// writeback launch when `conv_state` is non-null) replacing the f32 chain of layers/gdn.rs after the input
/// projections (transpose, conv1d+state, SiLU, split/expand, gdn_gate, beta sigmoid, sequential gated delta
/// net, RMSNorm, sigmoid(z) mul). Chunked delta rule (16-token chunks, WY form): f32 everywhere except the four
/// state products (S W^T, S Qg^T, D^T P^T, D^T Kd), which run as 3 bf16 DPAS each (RNE hi/lo split, f32
/// accumulate, ~2^-16 relative) - f32-level agreement with the sequential kernel.
///   conv = silu(conv1d_4(history | qkv)); q, k L2-normalised, q *= 1/sqrt(128); g = ssm_a softplus(alpha +
///   dt_bias); b = sigmoid(beta); S = e^g S; S += b (v - S k) k^T; o = S q; y = o rsqrt(mean(o^2)+1e-6) ssm_norm
///   sigmoid(z); out_f32 = y and/or out_bf16 = RNE_bf16(y). conv_state [8192][3] <- the last 3 raw qkv rows
///   (history-shifted when t < 3); state f32 [32][128][128] updated in place.
/// qkv f32 [t][8192] (raw projection), alpha / beta f32 [t][32], z f32 [t][4096], conv_w f32 [8192][4],
/// conv_state f32 [8192][3] or null (zero history, no writeback), ssm_a / dt_bias f32 [32], ssm_norm f32 [128].
/// Only (n_qk_heads, n_v_heads, s_k) = [`GDN_PREFILL_CHUNKED_SHAPE`], 1 <= t < 131072; null required pointers,
/// no output, 16 B misalignment (qkv, z, conv_w, conv_state, ssm_norm, state, outs) -> -4 without launching.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_gdn_prefill_chunked(
    qkv: *const f32, alpha: *const f32, beta: *const f32, z: *const f32,
    conv_w: *const f32, conv_state: *mut f32, ssm_a: *const f32, dt_bias: *const f32,
    ssm_norm: *const f32, state: *mut f32, out_bf16: *mut u16, out_f32: *mut f32,
    t: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32) -> i32 {
    traced!("laiath_qwen4moe_gdn_prefill_chunked", "f32", "bf16|f32",
        format!("t={t} n_qk_heads={n_qk_heads} n_v_heads={n_v_heads} s_k={s_k}"),
        raw::laiath_qwen4moe_gdn_prefill_chunked(
            qkv, alpha, beta, z, conv_w, conv_state, ssm_a, dt_bias, ssm_norm, state, out_bf16, out_f32,
            t, n_qk_heads, n_v_heads, s_k))
}

/// HC down split-K epilogue: `lo = silu(sum_g part[g] / hc)` (fixed order) + RNE bf16 copy; n = ntok * low_rank.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_hc_lowrank_act_sk(part: *const f32, lo: *mut f32, lo_bf16: *mut u16, n: i32, kg: i32, hc: i32) -> i32 {
    traced!("laiath_qwen4moe_hc_lowrank_act_sk", "f32", "f32,bf16", format!("n={n} kg={kg}"), raw::laiath_qwen4moe_hc_lowrank_act_sk(part, lo, lo_bf16, n, kg, hc))
}

/// qwen4moe prefill shared-expert glue (sycl/esimd_qwen4moe_shexp_glue.cpp): RNE_bf16(silu(gate) * up).
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_swiglu_bf16(gate: *const f32, up: *const f32, dst: *mut u16, n: i32) -> i32 {
    traced!("laiath_qwen4moe_swiglu_bf16", "f32", "bf16", format!("n={n}"), raw::laiath_qwen4moe_swiglu_bf16(gate, up, dst, n))
}

/// `out[t] = sigmoid(dot(x[t, :k], w))`, k % 64 == 0 (else -4); deterministic fixed-order dot.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_rowdot_sigmoid(x: *const f32, w: *const f32, out: *mut f32, m: i32, k: i32) -> i32 {
    traced!("laiath_qwen4moe_rowdot_sigmoid", "f32", "f32", format!("m={m} k={k}"), raw::laiath_qwen4moe_rowdot_sigmoid(x, w, out, m, k))
}

/// qwen4moe prefill FA glue (sycl/esimd_qwen4moe_fa_glue.cpp): RNE f32 -> bf16, n % 16 == 0; else -4.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_f32_to_bf16_rne(x: *const f32, dst: *mut u16, n: i64) -> i32 {
    traced!("laiath_qwen4moe_f32_to_bf16_rne", "f32", "bf16", format!("n={n}"), raw::laiath_qwen4moe_f32_to_bf16_rne(x, dst, n))
}

/// `laiath_rms_norm_rope_neox_per_head_mrope` on the q half of the interleaved q+gate rows
/// (`[t][head][q 256 | gate 256]`), contiguous q out; head_dim 256 / n_rot 64 only (else -4).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_fa_q_rmsrope_qg(
    qg: *const f32, weight: *const f32, positions: *const i32, mrope_section: *const i32, dst: *mut f32,
    n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32, eps: f32) -> i32 {
    traced!("laiath_qwen4moe_fa_q_rmsrope_qg", "f32", "f32", format!("t={n_tokens} heads={n_heads}"),
        raw::laiath_qwen4moe_fa_q_rmsrope_qg(qg, weight, positions, mrope_section, dst, n_tokens, n_heads, head_dim,
            n_rot, theta_base, eps))
}

/// [`laiath_qwen4moe_fa_q_rmsrope_qg`] with q written as RNE bf16 (input of the gated `laiath_qwen4moe_fa_prefill2`).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_fa_q_rmsrope_qg_bf16(
    qg: *const f32, weight: *const f32, positions: *const i32, mrope_section: *const i32, dst: *mut u16,
    n_tokens: i32, n_heads: i32, head_dim: i32, n_rot: i32, theta_base: f32, eps: f32) -> i32 {
    traced!("laiath_qwen4moe_fa_q_rmsrope_qg_bf16", "f32", "bf16", format!("t={n_tokens} heads={n_heads}"),
        raw::laiath_qwen4moe_fa_q_rmsrope_qg_bf16(qg, weight, positions, mrope_section, dst, n_tokens, n_heads,
            head_dim, n_rot, theta_base, eps))
}

/// `RNE_bf16(o * sigmoid(gate))`, gate read in place from the q+gate rows; `rows` = t * n_heads, head_dim 256.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_fa_gate_bf16(o: *const f32, qg: *const f32, out_bf16: *mut u16, rows: i32) -> i32 {
    traced!("laiath_qwen4moe_fa_gate_bf16", "f32", "bf16", format!("rows={rows}"),
        raw::laiath_qwen4moe_fa_gate_bf16(o, qg, out_bf16, rows))
}

/// Grain-`grain` bf16-weight GEMM on a staged bf16 input (the m >= grain tiles of `laiath_bf16w_gemm_f32io`);
/// -4 when m < grain or the LAIATH_BF16W_GRAIN override is set (callers keep the f32 path).
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_bf16w_gemm_bf16in(
    weight: *const u16, input_bf16: *const u16, output: *mut f32, m: i32, nrows: i32, ncols: i32, grain: i32) -> i32 {
    traced!("laiath_qwen4moe_bf16w_gemm_bf16in", "bf16", "f32", format!("m={m} n={nrows} k={ncols} g={grain}"),
        raw::laiath_qwen4moe_bf16w_gemm_bf16in(weight, input_bf16, output, m, nrows, ncols, grain))
}

/// Shape that `laiath_qwen4moe_gdn_prefill_chunked` supports: (n_qk_heads, n_v_heads, s_k).
pub const GDN_PREFILL_CHUNKED_SHAPE: (usize, usize, usize) = (16, 32, 128);

/// Shape that `laiath_qwen4moe_gdn_core_decode` supports: (n_qk_heads, n_v_heads, s_k, hidden).
pub const GDN_CORE_DECODE_SHAPE: (usize, usize, usize, usize) = (16, 32, 128, 2048);

/// Scratch element counts of `laiath_qwen4moe_gdn_core_decode`: (o_scratch f32, part_scratch f32).
pub const GDN_CORE_DECODE_SCRATCH: (usize, usize) = (4096, 2048);

/// E10. qwen4moe decode hyper-connection mix steps A-E (sycl/esimd_qwen4moe_hc_mix_decode.cpp), m = 1 only: one
/// fused persistent launch (all work-groups meet at a grid barrier on a device arrival counter) when the runtime's
/// co-resident work-group query admits the grid and `mixed` is 16 B aligned, else two launches (phase0 + phase1);
/// both paths give the same bits. Same result as `hc_mix::laiath_esimd_hc_combine_norm(mode, res, block_out, inj_prev, gamma,
/// w_inject, xn, NULL, inj_out, 1, hc, hidden, eps)` followed by `laiath_qwen4moe_hc_bcde_decode(xn, ..)`:
///   mode 1 COMBINE: res[s][j] += block_out[j] * 2 / (1 + exp(-inj_prev[s] / 4)); 2 INIT: res[s][j] = block_out[j];
///   0 NORM_ONLY: res read only (block_out, inj_prev unused, may be null);
///   xn[s][j] = res[s][j] / sqrt(mean_j res[s][j]^2 + eps) * gamma[s * hidden + j];
///   inj_out[k] = W_inject[k] . xn (k < hc), only when `w_inject` is non-null (then `inj_out` is required);
///   lo[r] = bf16_rne(silu((W_down[r] . bf16_rne(xn)) / 4)); mixed[j] = 0.25 * sum_s xn[s][j] * sigmoid(W_up[s * hidden + j] . lo).
/// res f32 [hc * hidden] updated in place, block_out f32 [hidden], inj_prev / inj_out f32 [hc] (distinct),
/// gamma f32 [hc * hidden], w_inject bf16 [hc, hc * hidden], w_down bf16 [low_rank, hc * hidden],
/// w_up bf16 [hc * hidden, low_rank], scratch f32 [`HC_MIX_DECODE_SCRATCH`] (no zeroing needed), mixed f32 [hidden].
/// Fixed-order reductions; atomics only for the fused path's arrival counter and its poll (deterministic). Only (hc, hidden, low_rank) = [`HC_MIX_DECODE_SHAPE`];
/// any other shape, an unknown mode, a missing pointer, a misaligned pointer (16 B: res, gamma, weights, scratch,
/// block_out, inj_prev; 8 B: mixed; 4 B: inj_out), eps <= 0 or a written range (res, scratch, mixed, inj_out)
/// overlapping another written or read range returns -4 without launching. -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_hc_mix_decode(
    mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
    w_inject: *const u16, w_down: *const u16, w_up: *const u16,
    scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
    hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32 {
    traced!("laiath_qwen4moe_hc_mix_decode", "f32,bf16", "f32",
        format!("mode={mode} hc={hc} hidden={hidden} low_rank={low_rank} inject={}", !w_inject.is_null()),
        raw::laiath_qwen4moe_hc_mix_decode(
            mode, res, block_out, inj_prev, gamma, w_inject, w_down, w_up, scratch, mixed, inj_out,
            hc, hidden, low_rank, eps))
}

/// E10q. Q8_0-SOA weight variant of [`laiath_qwen4moe_hc_mix_decode`] (same file, same op, modes, shape, scratch,
/// fused / two-launch paths and fixed reduction orders). W_inject / W_down / W_up are read in the LAIATH Q8_0 SOA
/// layout (weights.rs `split_q8_to_soa`): per weight an fp16 scale array `*_d` [rows, n_in / 32] and an int8 value
/// array `*_q` [rows, n_in], row-major; w_inject_d [hc, hc * hidden / 32], w_inject_q [hc, hc * hidden],
/// w_down_d [low_rank, hc * hidden / 32], w_down_q [low_rank, hc * hidden], w_up_d [hc * hidden, low_rank / 32],
/// w_up_q [hc * hidden, low_rank]. Each element is dequantized as w = bf16_rne(f32(d) * f32(q)), so the outputs are
/// bit-identical to the bf16 symbol on the loader-widened bf16 copies of the same Q8_0 values. w_inject_d and
/// w_inject_q both null = no inject; exactly one null = -4. Every scale and value array must be 16 B aligned; the
/// other argument checks and return codes are those of the bf16 symbol.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_hc_mix_decode_q8(
    mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
    w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
    w_up_d: *const u16, w_up_q: *const i8,
    scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
    hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32 {
    traced!("laiath_qwen4moe_hc_mix_decode_q8", "f32,q8_0", "f32",
        format!("mode={mode} hc={hc} hidden={hidden} low_rank={low_rank} inject={}", !w_inject_q.is_null()),
        raw::laiath_qwen4moe_hc_mix_decode_q8(
            mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
            scratch, mixed, inj_out, 1, hc, hidden, low_rank, eps))
}

/// K-M5 (PTL kernel). [`laiath_qwen4moe_hc_mix_decode_q8`] over `m` rows (same entry, row count)
/// `m` rows (1..=[`HC_MIX_DECODE_Q8_M_MAX`], else -4; task item K-M5, raised to 80 by task 12-10 KB3): m = 1 is the
/// decode call; m >= 2 runs ONE launch (one device submission, `crate::submit_count`) of the row-tiled kernel of
/// sycl/esimd_qwen4moe_hc_mix_mrow.cpp that reads the Q8_0 weights once for all rows (mixed must then be 16 B
/// aligned). A device that cannot hold that kernel's persistent grid (or `LAIATH_Q4M_HC_MROW_ROWLOOP=1`) runs the
/// m = 1 call per row instead (2m submissions, same bits; never -5). Row r uses res + r * hc * hidden,
/// block_out + r * hidden, inj_prev / inj_out + r * hc, scratch + r * [`HC_MIX_DECODE_SCRATCH`], mixed + r * hidden
/// (dense, row-major), and its outputs are bit-identical to an m = 1 call on that row's slices; the written-range
/// and overlap checks cover all m rows.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_hc_mix_decode_q8_m(
    mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
    w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
    w_up_d: *const u16, w_up_q: *const i8,
    scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
    m: i32, hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32 {
    traced!("laiath_qwen4moe_hc_mix_decode_q8", "f32,q8_0", "f32",
        format!("mode={mode} m={m} hc={hc} hidden={hidden} low_rank={low_rank} inject={}", !w_inject_q.is_null()),
        raw::laiath_qwen4moe_hc_mix_decode_q8(
            mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
            scratch, mixed, inj_out, m, hc, hidden, low_rank, eps))
}

/// E10w. Device widen of one Q8_0 SOA hc weight to BF16 (sycl/esimd_qwen4moe_hc_mix_decode.cpp, task item K1b), for
/// the qwen4moe prefill hc readers that take BF16 weights:
///   out[r * n_in + k] = bf16_rne(f32(d[r * (n_in / 32) + k / 32]) * f32(q[r * n_in + k])),
/// bit-equal to the engine loader's `q8_0_rows_to_bf16` (weights_qwen4moe.rs; NaN -> high half | 0x40, the same
/// `f32_to_bf16_rne` rule). d fp16 bits [rows, n_in / 32], q int8 [rows, n_in], out bf16 bits [rows, n_in], row-major,
/// the layout of weights.rs `split_q8_to_soa`. Submitted on the in-order main queue (`get_queue()`), no wait; each
/// element has one writer, nothing outside out[0, rows * n_in) is written (deterministic). A null pointer, a pointer
/// not 16 B aligned, rows <= 0, n_in <= 0, n_in % 32 != 0, or out overlapping d or q returns -4 without launching.
/// -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_qwen4moe_hc_q8_widen_bf16(d: *const u16, q: *const i8, out: *mut u16, rows: i32, n_in: i32) -> i32 {
    traced!("laiath_qwen4moe_hc_q8_widen_bf16", "q8_0", "bf16", format!("rows={rows} n_in={n_in}"),
        raw::laiath_qwen4moe_hc_q8_widen_bf16(d, q, out, rows, n_in))
}

/// E10m. m-row variant of [`laiath_qwen4moe_hc_mix_decode_q8`] for the MTP verify chunk
/// (sycl/esimd_qwen4moe_hc_mix_mrow.cpp, S2 perf round 3 hc track; task 12-10 KB3 raised the range; on the iGPU
/// m = 2..=8 is one pass over the weights, task 12-13 KD4):
/// `m` (1..=[`HC_MIX_MROW_MAX`]) independent mixes in ONE persistent launch (one device submission,
/// `crate::submit_count`) that reads the Q8_0 SOA weights once. Row t (row-major, contiguous rows) is BIT-IDENTICAL
/// to `laiath_qwen4moe_hc_mix_decode_q8` on row t's buffers: res f32 [m, hc * hidden] (in place), block_out f32
/// [m, hidden] (null for NORM_ONLY), inj_prev f32 [m, hc] (COMBINE), inj_out f32 [m, hc] (when w_inject is set),
/// scratch f32 [m, low_rank], mixed f32 [m, hidden]; gamma and the weights are shared. Every pointer except
/// inj_out (4 B) must be 16 B aligned. Returns 0; -4 bad args (shape, m, mode, null, alignment, overlapping
/// written ranges, eps <= 0; no launch); -1/-2/-3 SYCL/std/foreign exception. On the iGPU kernels a grid that
/// cannot be co-resident (or `LAIATH_Q4M_HC_MROW_ROWLOOP=1`) runs the m = 1 decode mix per row (same bits, never
/// -5); main's dGPU kernel (`*_dgpu`) still returns -5 there (no launch) and its callers run per-row mixes.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_hc_mix_mrow_q8(
    mode: i32, m: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
    w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
    w_up_d: *const u16, w_up_q: *const i8,
    scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
    hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32 {
    traced!("laiath_qwen4moe_hc_mix_mrow_q8", "f32,q8_0", "f32",
        format!("mode={mode} m={m} hc={hc} hidden={hidden} low_rank={low_rank} inject={}", !w_inject_q.is_null()),
        if crate::gpu::q4m_igpu_batch_kernels() {
            raw::laiath_qwen4moe_hc_mix_mrow_q8(
                mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                scratch, mixed, inj_out, hc, hidden, low_rank, eps)
        } else {
            raw_dgpu::laiath_qwen4moe_hc_mix_mrow_q8(
                mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                scratch, mixed, inj_out, hc, hidden, low_rank, eps)
        })
}

/// E10x. Verify-path m-row hc mix (df2-hc-opt; only the solo MTP / DFlash2 verify's `hc_mix_rows` calls it, the batched
/// and draft callers of [`laiath_qwen4moe_hc_mix_mrow_q8`] keep their bit-identical kernel). Same arguments and -4
/// contract as [`laiath_qwen4moe_hc_mix_mrow_q8`]. On a dGPU with [`hc_mrow_dpas_on`] it runs the XMX kernel
/// `laiath_qwen4moe_hc_mix_mrow_dpas_q8_dgpu` (sycl/dgpu_esimd_qwen4moe_hc_mix_mrow_dpas.cpp, m = 2..=20, one launch per
/// <= 8 rows). Numeric contract (relaxed verify contract): row r's bits do not depend on m or on the other rows, the
/// same input gives the same bits, and mixed is within tolerance of the m = 1 AR mix (the Q8_0 weights enter the XMX
/// as exact int8 and the block scale multiplies the f32 block sum, so mixed is closer to the exact Q8_0 product than
/// the AR mix, which rounds the weights to bf16); res is bit-identical, inj_out f32 ~1e-6. A -5 of the XMX kernel (grid
/// not co-resident, weights not 64 B aligned) runs [`laiath_qwen4moe_hc_mix_mrow_q8`] instead.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_hc_mix_mrow_verify_q8(
    mode: i32, m: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
    w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
    w_up_d: *const u16, w_up_q: *const i8,
    scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
    hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32 {
    #[allow(clippy::too_many_arguments)]
    unsafe fn dpas(
        mode: i32, m: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
        w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
        w_up_d: *const u16, w_up_q: *const i8,
        scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
        hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32 {
        traced!("laiath_qwen4moe_hc_mix_mrow_dpas_q8", "f32,q8_0", "f32",
            format!("mode={mode} m={m} hc={hc} hidden={hidden} low_rank={low_rank} inject={}", !w_inject_q.is_null()),
            raw_dgpu::laiath_qwen4moe_hc_mix_mrow_dpas_q8(
                mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                scratch, mixed, inj_out, hc, hidden, low_rank, eps))
    }
    if !crate::gpu::q4m_igpu_batch_kernels() && hc_mrow_dpas_on() {
        let rc = unsafe {
            dpas(mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
                 scratch, mixed, inj_out, hc, hidden, low_rank, eps)
        };
        if rc != -5 {
            return rc;
        }
    }
    unsafe {
        laiath_qwen4moe_hc_mix_mrow_q8(
            mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
            scratch, mixed, inj_out, hc, hidden, low_rank, eps)
    }
}

/// dGPU verify m-row hc mix kernel selection (df2-hc-opt): the XMX kernel `laiath_qwen4moe_hc_mix_mrow_dpas_q8_dgpu`
/// (sycl/dgpu_esimd_qwen4moe_hc_mix_mrow_dpas.cpp; tolerance contract vs the m = 1 AR mix, row bits independent of m
/// and of the other rows, run-to-run deterministic) unless `LAIATH_Q4M_HC_MROW_DPAS=0`, which selects the `_dgpu`
/// m-row kernel (bit-identical to the m = 1 mix) in [`laiath_qwen4moe_hc_mix_mrow_verify_q8`]. Read once. Unset in a
/// process that called [`q4m_request_exact_verify`] (DFlash2): off.
#[cfg(feature = "sycl")]
pub fn hc_mrow_dpas_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LAIATH_Q4M_HC_MROW_DPAS") {
        Ok(v) => v != "0",
        Err(_) => (unsafe { exact_ffi::laiath_q4m_exact_verify_latch() }) == 0,
    })
}

#[cfg(feature = "sycl")]
mod exact_ffi {
    unsafe extern "C" {
        pub fn laiath_q4m_set_exact_verify() -> i32;
        pub fn laiath_q4m_exact_verify_latch() -> i32;
    }
}
/// (Rule 9: a batched DFlash2 row is bit-equal to the solo verify row). Requests the exact
/// qwen4moe verify kernels for this PROCESS: when unset, `LAIATH_Q4M_HC_MROW_DPAS`, `LAIATH_Q4M_MOE_ROWS_FMA`,
/// `LAIATH_Q4M_MOE_IQ4_ROWS_FMA` and `LAIATH_Q4M_MOE_Q5K_ROWS_FMA` read as 0 (the m = 1 bit-equal kernels, which the
/// ragged `*_rrow` kernels equal) instead of the relaxed-contract upstream default; an explicitly set variable still
/// wins. Each knob is read once per process, so call this before the first verify: the engine calls it at start when
/// `--dflash2-draft` is configured, and the DFlash2 drafter load calls it too. Returns how many knobs were already
/// read before the call (0 = effective for all four); prints one `Q4M-EXACT-VERIFY` line. Once a call returned 0, every
/// later call returns 0: each knob read after it latched the exact kernels, so a second DFlash2 engine of the same
/// process is not refused for reads made under the exact request.
#[cfg(feature = "sycl")]
pub fn q4m_request_exact_verify() -> i32 {
    static CLEAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let raw = unsafe { exact_ffi::laiath_q4m_set_exact_verify() };
    let latched = if CLEAN.load(std::sync::atomic::Ordering::SeqCst) { 0 } else { raw };
    if latched == 0 {
        CLEAN.store(true, std::sync::atomic::Ordering::SeqCst);
    }
    eprintln!("[LAIATH] Q4M-EXACT-VERIFY requested latched_before={latched}");
    latched
}

static Q4M_SOLO_RELAXED_VERIFY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Single-stream DFlash2 (`max_concurrent` 1): no ragged batch ever puts rows of two sessions in one verify, so the
/// Rule 9 batched-equals-solo property has nothing to protect and the exact m = 1 verify kernels cost ~20% of the
/// decode round. The engine calls this INSTEAD of [`q4m_request_exact_verify`] at start; the four verify knobs then
/// keep the faster upstream default (an explicitly set variable still wins), and the DFlash2 drafter load skips its
/// own exact request (see [`q4m_solo_relaxed_verify`]). A later engine of the same process with `max_concurrent` > 1
/// still calls [`q4m_request_exact_verify`], which fails loud on the already-read knobs.
#[cfg(feature = "sycl")]
pub fn q4m_mark_solo_relaxed_verify() {
    Q4M_SOLO_RELAXED_VERIFY.store(true, std::sync::atomic::Ordering::SeqCst);
    eprintln!("[LAIATH] Q4M-EXACT-VERIFY skipped (max_concurrent 1: no batched verify rows; upstream verify kernels)");
}

/// True once the engine marked this process as single-stream DFlash2 ([`q4m_mark_solo_relaxed_verify`]).
#[cfg(feature = "sycl")]
pub fn q4m_solo_relaxed_verify() -> bool {
    Q4M_SOLO_RELAXED_VERIFY.load(std::sync::atomic::Ordering::SeqCst)
}

/// 12-11 S2 KR-K1c. B70 R-row hc mix for the ragged DFlash2 verify (sycl/dgpu_esimd_qwen4moe_hc_mix_rrow.cpp):
/// `m` = R in `1..=`[`HC_MIX_RROW_ROWS_MAX`] independent mixes (the rows of up to 4 sessions x 8) in ONE persistent
/// launch of the 64-WG grid (one device submission, `crate::submit_count`) that reads the Q8_0 SOA weights once. Row r
/// is BIT-IDENTICAL to `laiath_qwen4moe_hc_mix_decode_q8` on row r's buffers, and so to row r of the solo verify's
/// [`laiath_qwen4moe_hc_mix_mrow_q8`] call on that session's rows. Arguments, layouts, alignment and the overlap rule as
/// [`laiath_qwen4moe_hc_mix_mrow_q8`] (scratch f32 [m, low_rank]). One symbol on every device (not dGPU-split).
/// Returns 0; -4 bad args (no launch); -5 the 64-WG grid is not co-resident on this device (no launch: an error for
/// the ragged route, which has no per-row alternative); -1/-2/-3 SYCL/std/foreign exception.
///
/// # Safety
/// Device pointers of the documented sizes, as [`laiath_qwen4moe_hc_mix_mrow_q8`].
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_hc_mix_rrow_q8(
    mode: i32, m: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
    w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
    w_up_d: *const u16, w_up_q: *const i8,
    scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
    hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32 {
    traced!("laiath_qwen4moe_hc_mix_rrow_q8", "f32,q8_0", "f32",
        format!("mode={mode} m={m} hc={hc} hidden={hidden} low_rank={low_rank} inject={}", !w_inject_q.is_null()),
        raw::laiath_qwen4moe_hc_mix_rrow_q8(
            mode, m, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
            scratch, mixed, inj_out, hc, hidden, low_rank, eps))
}

/// Largest row count of [`laiath_qwen4moe_hc_mix_rrow_q8`] (`R_SERVE_MAX`: 4 sessions x 8 rows). The same cap on every
/// device (one symbol); the ragged DFlash2 host checks it (DA-2).
pub const HC_MIX_RROW_ROWS_MAX: usize = 32;

/// Largest row count of `laiath_qwen4moe_hc_mix_mrow_q8` (task 12-10 KB3: the batched MTP rows).
pub const HC_MIX_MROW_MAX: usize = 80;

/// Largest row count `laiath_qwen4moe_hc_mix_mrow_q8` takes (merge with the MTP batch branch: = [`HC_MIX_MROW_MAX`]; the batched verify's
/// N x M = `Q4M_HC_ROWS_CAP`).
pub const HC_MIX_MROW_ROWS_MAX: usize = HC_MIX_MROW_MAX;

/// Shape that `laiath_qwen4moe_hc_mix_decode` supports: (hc, hidden, low_rank).
pub const HC_MIX_DECODE_SHAPE: (usize, usize, usize) = (4, 2048, 256);

/// Scratch f32 element count of `laiath_qwen4moe_hc_mix_decode` (low_rank activation + hc rinv).
pub const HC_MIX_DECODE_SCRATCH: usize = 256 + 4;

/// Most rows one [`laiath_q4m_hc_mix_rows_q8`] call takes (C-CAP; KD-GDNIN: 20 = the batched MTP verify's N x M,
/// above [`Q4M_ROWS_MAX_SESS`]). The host splits a larger row count into
/// `q4m_rows_ranges(rows, Some(Q4M_HC_ROWS_CAP))` ranges, one call each (never by session).
pub const Q4M_HC_ROWS_CAP: usize = 20;

/// Scratch of [`laiath_q4m_hc_mix_rows_q8`] for `rows` rows: (scratch_stride f32 = [`HC_MIX_DECODE_SCRATCH`] rounded up
/// to a multiple of 16, scratch f32 = rows * stride).
pub fn q4m_hc_mix_rows_scratch(rows: usize) -> (usize, usize) {
    let stride = HC_MIX_DECODE_SCRATCH.div_ceil(16) * 16;
    (stride, rows * stride)
}

/// KD-HC R-row hc mix (sycl/esimd_qwen4moe_hc_mix_decode.cpp `laiath_q4m_hc_mix_rows_q8`), m == 1, Q8_0 SOA weights:
/// rows 1..=[`Q4M_HC_ROWS_CAP`] in TWO launches by default (phase0 + phase1 rows, row-parallel grids) or, on the test
/// selector, ONE (fused: a fixed grid of the m = 1 kernel's 16 work-groups on its own arrival counter, one grid barrier
/// per call whatever `rows`; ~3x more device time on B70, the rows run serially in phase A). Row t reads / writes `res + t * hc * hidden` (in place), `block_out + t * hidden`,
/// `inj_prev + t * hc`, `inj_out + t * hc`, `mixed + t * hidden` and the scratch set `scratch + t * scratch_stride`;
/// `gamma` and the weights are shared (the row layout of `Qwen4MoePrefillScratch`). Per row BIT-EQUAL to one
/// [`laiath_qwen4moe_hc_mix_decode_q8`] call on that row's buffers (res, mixed, inj_out). Modes, null rules (inject pair
/// both null = no inject, one null = -4), alignment (16 B res, gamma, weights, scratch, block_out, inj_prev; 8 B mixed;
/// 4 B inj_out), shape ([`HC_MIX_DECODE_SHAPE`]) and return codes as the m = 1 symbol, plus 1 <= rows <=
/// [`Q4M_HC_ROWS_CAP`] and scratch_stride >= 272 and a multiple of 16 ([`q4m_hc_mix_rows_scratch`]); written ranges
/// (over all rows) must not overlap each other or a read range. -4 = nothing launched. One call at a time (in-order
/// queue). Fixed-order reductions, atomics only for the arrival counter / lo publish (deterministic).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_q4m_hc_mix_rows_q8(
    mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
    w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
    w_up_d: *const u16, w_up_q: *const i8, scratch: *mut f32, scratch_stride: i32,
    mixed: *mut f32, inj_out: *mut f32, rows: i32, hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32 {
    traced!("laiath_q4m_hc_mix_rows_q8", "f32,q8_0", "f32",
        format!("mode={mode} rows={rows} inject={}", !w_inject_q.is_null()),
        raw::laiath_q4m_hc_mix_rows_q8(
            mode, res, block_out, inj_prev, gamma, w_inject_d, w_inject_q, w_down_d, w_down_q, w_up_d, w_up_q,
            scratch, scratch_stride, mixed, inj_out, rows, hc, hidden, low_rank, eps))
}

/// KD-2 item 2: BF16-weight R-row hc mix (sycl/esimd_qwen4moe_hc_mix_decode.cpp `laiath_q4m_hc_mix_rows_bf16`) for the
/// batched MTP draft (block-40 hc weights load as BF16, `HcWeight::Bf16`): same row layout, scratch
/// ([`q4m_hc_mix_rows_scratch`]), row cap ([`Q4M_HC_ROWS_CAP`]), modes, null rules (`w_inject` null = no inject),
/// alignment, overlap rule and return codes as [`laiath_q4m_hc_mix_rows_q8`]; weights as [`laiath_qwen4moe_hc_mix_decode`]
/// (bf16 w_inject [4, 8192], w_down [256, 8192], w_up [8192, 256]). Per row BIT-EQUAL to one
/// [`laiath_qwen4moe_hc_mix_decode`] call on that row's buffers (res, mixed, inj_out). TWO launches for any `rows`.
/// No atomics, fixed-order reductions (deterministic).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_q4m_hc_mix_rows_bf16(
    mode: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
    w_inject: *const u16, w_down: *const u16, w_up: *const u16, scratch: *mut f32, scratch_stride: i32,
    mixed: *mut f32, inj_out: *mut f32, rows: i32, hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32 {
    traced!("laiath_q4m_hc_mix_rows_bf16", "f32,bf16", "f32",
        format!("mode={mode} rows={rows} inject={}", !w_inject.is_null()),
        raw::laiath_q4m_hc_mix_rows_bf16(
            mode, res, block_out, inj_prev, gamma, w_inject, w_down, w_up, scratch, scratch_stride, mixed, inj_out,
            rows, hc, hidden, low_rank, eps))
}

/// KD-MV R-row BF16-weight matvec (sycl/esimd_qwen4moe_bf16w_rows.cpp), the batched body's PLE key / value
/// projections: `output[r, n] = sum_k W[n, k] * bf16_rne(input[r, k])` (f32 accumulate) for r < `rows`, W bf16
/// [nrows, ncols], input f32 [rows, ncols], output f32 [rows, nrows]. ONE launch for any `rows` >= 1; per row
/// BIT-EQUAL to one m = 1 decode matvec (`bf16w::laiath_bf16w_matvec_f32io_m(w, x_r, y_r, 1, nrows, ncols)`, the
/// `quant_matvec` dtype-30 row). `quant_matvec_batched_g` dtype 30 (oneDNN tiles) is not bit-equal to it (KD-MV U1).
/// -4 (nothing launched) unless rows >= 1, nrows >= 1, ncols % 64 == 0 and ncols >= 64, pointers non-null.
/// Deterministic (no atomics, fixed reduction order); in-order queue.
#[cfg(feature = "sycl")]
#[inline]
pub unsafe fn laiath_q4m_bf16w_matvec_rows_f32io(
    weight: *const u16, input: *const f32, output: *mut f32, rows: i32, nrows: i32, ncols: i32) -> i32 {
    traced!("laiath_q4m_bf16w_matvec_rows_f32io", "u16,f32", "f32",
        format!("rows={rows} n={nrows} k={ncols}"),
        raw::laiath_q4m_bf16w_matvec_rows_f32io(weight, input, output, rows, nrows, ncols))
}

/// TEST ONLY: device-path selector of [`laiath_q4m_hc_mix_rows_q8`] (not an env: one process runs both paths).
/// `force` 0 auto (= two-launch), 1 fused when the device admits it, 2 two-launch, < 0 unchanged. Returns the path the last successful
/// call took (1 fused, 2 two-launch, 0 none yet).
#[cfg(feature = "sycl")]
pub fn q4m_hc_mix_rows_q8_test_path(force: i32) -> i32 {
    unsafe { raw::laiath_q4m_hc_mix_rows_q8_path(force) }
}

/// Largest row count `m` of `laiath_qwen4moe_hc_mix_decode_q8` (task 12-10 KB3: the batched MTP rows).
pub const HC_MIX_DECODE_Q8_M_MAX: usize = 80;

/// E11. qwen4moe decode MoE block of a Q5_K gate/up, Q6_K down, Q8_0 shared-expert layer (layers 32-39) in THREE
/// launches (sycl/esimd_qwen4moe_moe_q5k_decode.cpp), m = 1 only. Same result as the K-quant chain of
/// forward/qwen4moe_moe.rs `moe_kquant` at m = 1 (up to the chain's bf16 rounding of the routed sum):
///   xb = bf16(x) (RNE); logits = Wr_bf16 xb (f32 accumulate); (idx, wgt) = top-8 of logits (ties -> lowest
///   index, a non-finite round -> expert 0), softmax over the 8; act[j] = silu(G_e xb) * (U_e xb), e = idx[j]
///   (Q5_K SOA planes, legacy qh, block (e * ffn + r) * hidden/256 + b); out = sum_j wgt[j] * (D_e act[j]) (Q6_K SOA
///   planes ql / qh / int8 scales / d, block (e * hidden + r) * ffn/256 + b, fixed j order)
///   + sigmoid(gsh . xb) * (Sd (silu(Sg xb) * (Su xb))) (Q8_0 SOA shared expert), no residual.
/// x [hidden] f32, router_w_bf16 [n_experts, hidden] bf16 bits, shexp_gate_inp [hidden] f32, out [hidden] f32.
/// Scratch (device): logits f32 [n_experts], idx i32 [k], wgt f32 [k], act f32 [k * ffn], sha f32 [ffn], ssc f32 [1],
/// xr f32 [hidden], xs f32 [hidden / 32] (no zeroing needed); ctr u32 [1] zeroed once at allocation (an integer
/// arrival ticket the kernel resets after each call; one call at a time per ctr). No float atomics, fixed-order
/// reductions (deterministic). Only (hidden, ffn, n_experts, k) = [`MOE_Q5K_DECODE_SHAPE`]; any other shape, a null
/// pointer or a misaligned pointer (32 B: gate/up scales, Q8 scales; 4 B: down d, out, ssc, ctr; 16 B: the rest)
/// returns -4 without launching. -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_q5k_decode(
    x: *const f32, router_w_bf16: *const u16,
    gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
    up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
    down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    xr: *mut f32, xs: *mut f32, ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_q5k_decode", "f32,bf16,q5_k,q6_k,q8_0", "f32",
        format!("hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw::laiath_qwen4moe_moe_q5k_decode(
            x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qh, gate_qs,
            up_d, up_dmin, up_scales, up_qh, up_qs, down_ql, down_qh, down_scales, down_d,
            sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
            out, logits, idx, wgt, act, sha, ssc, xr, xs, ctr, hidden, ffn, n_experts, k))
}

/// Shape that `laiath_qwen4moe_moe_q5k_decode` supports: (hidden, ffn, n_experts, k).
pub const MOE_Q5K_DECODE_SHAPE: (usize, usize, usize, usize) = (2048, 512, 256, 8);

/// E12. qwen4moe decode FA-layer indexer group + sparse FA (GQA 8) + combine in FOUR launches
/// (sycl/esimd_qwen4moe_idx_attn_decode.cpp), m = 1 only. Same result as the 7-call chain of
/// forward/qwen4moe_attn.rs fa_indexer_decode steps (4)-(5): `bf16w::laiath_bf16w_matvec_f32io_m` (indexer q
/// [512, hidden] and k [128, hidden] on RNE bf16(x), f32 accumulate) -> `qwen4exp_indexer::laiath_qwen4exp_idx_*`
/// kwrite_pool / q_prep / score / select -> [`laiath_qwen4moe_sparse_fa_gqa8_decode`] (up to f32 summation order):
/// writes row(pos) [0, 128) of `idx_pool` (raw RNE bf16 key) and, when pos % 4 == 3, row(pos) [128, 256) (pooled
/// key of group pos / 4 from the 4 cached bf16 raw keys); no other row. Selection: top min(n_vis, top_g) groups,
/// ties lower group first, plus the (pos + 1) % 4 tail cells; out [n_heads, 256] f32.
/// `pool_rows` = rows of the K / V pool buffers (2D load surface height). Scratch (device): scratch f32 of
/// `idx_attn_decode_scratch(max_ctx).0` elements for every call with pos < max_ctx (the scores region at its end
/// holds max_ctx / 4 groups; the kernel cannot see the buffer length, so this sizing is the caller's precondition;
/// no zeroing needed); ctr u32 [`IDX_ATTN_DECODE_CTR_U32`] zeroed once at allocation (integer arrival tickets the
/// kernels reset after each call; one call at a time per ctr). No float atomics, fixed-order reductions
/// (deterministic). Above `n_vis` = 4096 groups the select runs a one-work-group radix select (linear in n_vis)
/// instead of the exact-rank pass; same selected set, written in ascending group order. Only hidden 2048,
/// n_heads 16, n_kv 2, kv_stride 512, page 64, top_g 1..=512, n_rot 64, freq_base 1e7, eps 1e-6, scale 1/16,
/// pos < [`IDX_ATTN_DECODE_MAX_CTX`] and pos / 64 < n_blocks, pool_rows 64..=2^24; anything else, a null pointer or
/// a misaligned pointer (64 B k_pool and v_pool, 16 B the rest) returns -4 without launching (check the shape up front with
/// [`idx_attn_decode_unsupported`]). -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_idx_attn_decode(
    x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
    idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
    fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
    pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
    scale: f32, out: *mut f32, scratch: *mut f32, ctr: *mut u32) -> i32 {
    traced!("laiath_qwen4moe_idx_attn_decode", "f32,bf16,i32", "f32,bf16",
        format!("pos={pos} top_g={top_g} n_heads={n_heads} n_kv={n_kv}"),
        raw::laiath_qwen4moe_idx_attn_decode(
            x, iq_w, ik_w, q_norm, k_norm, idx_pool, block_table, fa_rank, n_blocks, page_size,
            fa_q, k_pool, v_pool, kv_stride, pool_rows, pos, top_g, n_heads, n_kv, hidden, n_rot, freq_base, eps,
            scale, out, scratch, ctr))
}

/// KD-1b / KD-IA-M fused indexer group + sparse FA of the row range [r0, r0 + rows) (sycl/esimd_qwen4moe_idx_attn_decode.cpp
/// `laiath_q4m_idx_attn_rows`): FOUR launches for all rows of the range (one per stage, a row dimension in each
/// grid). m == 1: row t = session r0 + t at position `sess_pos[r0 + t]` with block table `sess_bt[r0 + t]`
/// (host slices, device pointers as u64, read at call time); per row BIT-EQUAL to [`laiath_qwen4moe_idx_attn_decode`]
/// of that session at that position (fa_rank 0): `out` [16, 256] and the index-pool writes (row(pos) [0, 128) raw
/// key, [128, 256) pooled key when pos % 4 == 3; no other row; K / V pools only read). Row-local x [rows, 2048],
/// fa_q / out [rows, 16, 256] f32 start at row r0. Scratch: `rows` disjoint sets, row t at
/// `scratch + t * scratch_stride` f32 and `ctr + t * IDX_ATTN_DECODE_CTR_U32` u32 ([`q4m_idx_attn_rows_scratch`]
/// with max_ctx = the call's largest position + 1); ctr zero on entry (the kernels reset their tickets); one call
/// at a time per scratch set.
///
/// m in 2..=[`Q4M_ROWS_MAX_M`] (KD-IA-M, cb_spec verify / batched draft): global row r = r0 + t is session
/// r / m, step r % m, at position `sess_pos[r / m] + r % m` with block table `sess_bt[r / m]` (the m rows of a
/// session share it); per row bit-equal to [`laiath_qwen4moe_idx_attn_decode`] with the session's m calls made in
/// row order on the same pools (a group a row of the call completes is pooled and visible to that session's later
/// rows). Still four launches whatever rows / m: L1 writes every row's raw key (no pooling), L2 forms the pooled
/// keys of the groups the call completes from those raw keys (row-local, order-free) and the completing row stores
/// them. A range may start inside a session; the session's rows of an earlier range must have run first (in-order
/// queue). x / fa_q / out rows are range-local (row r0 first) as at m == 1.
///
/// Limits of the decode entry plus: 1 <= m <= [`Q4M_ROWS_MAX_M`], 1 <= rows <= [`Q4M_ROWS_FA_CAP`],
/// n_sess <= [`Q4M_ROWS_MAX_SESS`], r0 + rows <= n_sess * m, scratch_stride % 16 == 0 and >=
/// `idx_attn_decode_scratch(pos_max + 1).0`, each session block table 16 B aligned, no two DIFFERENT sessions of
/// the range on the same block table pointer (they would race on the index pool). -4 otherwise (nothing
/// launched). -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_q4m_idx_attn_rows(
    x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
    idx_pool: *mut u16, sess_bt: &[u64], sess_pos: &[i32], m: i32, r0: i32, rows: i32,
    n_blocks: i32, page_size: i32, fa_q: *const f32, k_pool: *const u16, v_pool: *const u16,
    kv_stride: i32, pool_rows: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32,
    freq_base: f32, eps: f32, scale: f32, out: *mut f32, scratch: *mut f32, scratch_stride: i32,
    ctr: *mut u32) -> i32 {
    if sess_bt.len() != sess_pos.len() {
        return -4;
    }
    let n_sess = sess_bt.len() as i32;
    traced!("laiath_q4m_idx_attn_rows", "f32,bf16,i32", "f32,bf16", format!("n_sess={n_sess} m={m} r0={r0} rows={rows}"),
        raw::laiath_q4m_idx_attn_rows(
            x, iq_w, ik_w, q_norm, k_norm, idx_pool, sess_bt.as_ptr(), sess_pos.as_ptr(), n_sess, m, r0, rows,
            n_blocks, page_size, fa_q, k_pool, v_pool, kv_stride, pool_rows, top_g, n_heads, n_kv, hidden, n_rot,
            freq_base, eps, scale, out, scratch, scratch_stride, ctr))
}

/// Scratch of [`laiath_q4m_idx_attn_rows`] for `rows` rows at positions < `max_ctx`:
/// (scratch_stride f32 = `idx_attn_decode_scratch(max_ctx).0` rounded up to a multiple of 16,
///  scratch f32 = rows * stride, ctr u32 = rows * [`IDX_ATTN_DECODE_CTR_U32`]).
pub fn q4m_idx_attn_rows_scratch(rows: usize, max_ctx: usize) -> (usize, usize, usize) {
    let stride = idx_attn_decode_scratch(max_ctx).0.div_ceil(16) * 16;
    (stride, rows * stride, rows * IDX_ATTN_DECODE_CTR_U32)
}

/// Fixed f32 scratch elements of `laiath_qwen4moe_idx_attn_decode` (y, prepped q, selected rows, split-K partials
/// and chunk stats; 568 KiB); the scores region of `max_ctx / 4` groups follows (see [`idx_attn_decode_scratch`]).
pub const IDX_ATTN_DECODE_SCRATCH_FIXED_F32: usize = 145_408;
/// u32 arrival-ticket elements of `laiath_qwen4moe_idx_attn_decode` (zeroed once at allocation).
pub const IDX_ATTN_DECODE_CTR_U32: usize = 128;
/// Largest `max_ctx` the kernel serves (pos < 2^20, the model's context_length).
pub const IDX_ATTN_DECODE_MAX_CTX: usize = 1 << 20;

/// Scratch element counts of `laiath_qwen4moe_idx_attn_decode` for every pos < `max_ctx`: (scratch f32, ctr u32).
/// scratch = fixed part + roundup(max_ctx / 4, 64) + 64 scores (the select reads up to 31 floats past n_vis).
pub fn idx_attn_decode_scratch(max_ctx: usize) -> (usize, usize) {
    (IDX_ATTN_DECODE_SCRATCH_FIXED_F32 + (max_ctx / 4).div_ceil(64) * 64 + 64, IDX_ATTN_DECODE_CTR_U32)
}

/// Why `laiath_qwen4moe_idx_attn_decode` cannot serve this model / context (None: it can). The same argument
/// limits the entry checks (it would return -4), so a caller can fail at allocation time instead of mid-generation.
#[allow(clippy::too_many_arguments)]
pub fn idx_attn_decode_unsupported(
    max_ctx: usize, page_size: usize, hidden: usize, n_heads: usize, n_kv: usize, head_dim: usize, top_g: usize,
) -> Option<String> {
    if max_ctx == 0 || max_ctx > IDX_ATTN_DECODE_MAX_CTX {
        return Some(format!("max_ctx {max_ctx} outside 1..={IDX_ATTN_DECODE_MAX_CTX}"));
    }
    if page_size != 64 {
        return Some(format!("page_size {page_size} != 64"));
    }
    if hidden != 2048 || n_heads != 16 || n_kv != 2 || head_dim != 256 {
        return Some(format!("hidden {hidden} / n_heads {n_heads} / n_kv {n_kv} / head_dim {head_dim} != 2048 / 16 / 2 / 256"));
    }
    if top_g == 0 || top_g > 512 {
        return Some(format!("top_g {top_g} outside 1..=512"));
    }
    None
}

/// E13. qwen4moe PREFILL routed MoE of an IQ4_XS layer (gate/up IQ4_XS, down Q5_K) over `m` rows in SIX launches
/// (sycl/esimd_qwen4moe_moe_iq4_prefill.cpp). Replaces the 64-row-slice chain of forward/qwen4moe_moe.rs
/// `moe_iq4xs_routed` (routed part only: no shared expert, no residual) by a grouped per-expert XMX route:
///   logits = Wr x (f32); (idx, wgt) = top-8 of logits (ties -> lowest index, a round with no logit > -inf -> expert 0),
///   softmax over the 8; pairs grouped by expert in ascending (token, slot) order (deterministic scan);
///   act = silu(G_e x) * (U_e x) and down = D_e act on XMX with x and act rounded to bf16 (RNE) and the exact
///   integer weight codes as operands (IQ4_XS kvalues; Q5_K 5-bit q entered as the exact bf16 128 + q), per-32 scales
///   d * sc and the Q5_K min term (dmin * m + 128 * d * sc) * (sum of the bf16 act sub-block) in f32;
///   out[t] = sum_{j = 0..7} wgt[t, j] * down[t, j] (f32, slot order). A NaN input row gives a NaN output row
///   (as the chain); every other row is unchanged.
/// x [m, hidden] f32, router_w [n_experts, hidden] f32, gate/up raw GGUF IQ4_XS rows (expert stride
/// ffn * hidden/256 * 136 B), down Q5_K SOA planes (legacy qh), out [m, hidden] f32 (overwritten).
/// Scratch: device bytes >= [`moe_iq4_prefill_scratch_bytes`]`(m)` (no zeroing needed; one call at a time per
/// scratch). No atomics, fixed-order reductions: deterministic, and row t of `out` depends only on row t of `x`.
/// Only (hidden, ffn, n_experts, k) = [`MOE_IQ4_PREFILL_SHAPE`] and 1 <= m <= [`MOE_IQ4_PREFILL_M_MAX`]; any other
/// shape, a null pointer, a misaligned pointer (64 B: down_qh, down_qs; 16 B: x, router_w, out, scratch; 4 B: the
/// rest) or a smaller scratch returns -4 without launching. -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_iq4_prefill(
    x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
    down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
    out: *mut f32, scratch: *mut u8, scratch_bytes: i64,
    m: i32, hidden: i32, ffn: i32, n_experts: i32, k: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_iq4_prefill", "f32,iq4_xs,q5_k", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw::laiath_qwen4moe_moe_iq4_prefill(
            x, router_w, gate_exps, up_exps, down_d, down_dmin, down_scales, down_qh, down_qs,
            out, scratch, scratch_bytes, m, hidden, ffn, n_experts, k))
}

/// Shape that `laiath_qwen4moe_moe_iq4_prefill` supports: (hidden, ffn, n_experts, k).
pub const MOE_IQ4_PREFILL_SHAPE: (usize, usize, usize, usize) = (2048, 512, 256, 8);

/// Largest row count `laiath_qwen4moe_moe_iq4_prefill` accepts (4096: one prefill chunk of up to 4K rows).
pub const MOE_IQ4_PREFILL_M_MAX: usize = 4096;

/// Device scratch bytes `laiath_qwen4moe_moe_iq4_prefill` needs for `m` rows (the kernel's `layout(m)`: logits,
/// routing tables, sorted pair list, bf16 x, bf16 act, 8-column act sums, f32 per-pair down rows, v1 pos and xinv;
/// 166.0 MB at m = 2048).
pub fn moe_iq4_prefill_scratch_bytes(m: usize) -> usize {
    let up = |v: usize| (v + 255) & !255;
    let pairs = m * 8;
    let nch = m.div_ceil(64);
    let maxt = pairs.div_ceil(32) + pairs.min(256);
    up(m * 256 * 4) + 2 * up(pairs * 4) + up(nch * 256 * 4) + 256 + up(maxt * 16) + up(pairs * 4)
        + up(m * 2048 * 2) + up(pairs * 512 * 2) + up(pairs * 64 * 4) + up(pairs * 2048 * 4)
        + up(pairs * 4) + up(m * 4)   // v1: pos (inverse pair map) + xinv (per-token f16 x scale)
}

/// E14. qwen4moe PREFILL routed MoE of a Q4_K layer (gate/up Q4_K, down Q5_K; layers 8-31) over `m` rows in SIX
/// launches (sycl/esimd_qwen4moe_moe_kq_prefill.cpp). Replaces the routed part of the shared K-quant prefill route of
/// forward/qwen4moe_moe.rs `moe_kquant` (no shared expert, no residual) by a grouped per-expert XMX route:
///   xb = bf16(x) (RNE); logits = Wr_bf16 xb (f32 accumulate, the K-quant route's bf16 router);
///   (idx, wgt) = top-8 of logits (ties -> lowest index, a round with no logit > -inf -> expert 0), softmax over the 8;
///   pairs grouped by expert in ascending (token, slot) order (deterministic scan);
///   act = silu(G_e xb) * (U_e xb) and down = D_e act on XMX with act rounded to bf16 (RNE) and the exact integer
///   weight codes as operands (Q4_K 4-bit q, Q5_K 5-bit q, each entered as the exact bf16 128 + q), per-32 scales
///   d * sc and the min terms (dmin * m + 128 * d * sc) * (sum of the bf16 operand sub-block) in f32;
///   out[t] = sum_{j = 0..7} wgt[t, j] * down[t, j] (f32, slot order). A NaN input row gives a NaN output row;
///   every other row is unchanged.
/// x [m, hidden] f32, router_w_bf16 [n_experts, hidden] bf16 bits (gate_inp_bf16), gate/up Q4_K SOA planes (block
/// (e * ffn + r) * hidden/256 + b: d / dmin fp16, scales 12 B, qs 128 B), down Q5_K SOA planes (legacy qh),
/// out [m, hidden] f32 (overwritten).
/// Scratch: device bytes >= [`moe_kq_prefill_scratch_bytes`]`(m)` (no zeroing needed; one call at a time per
/// scratch). No atomics, fixed-order reductions: deterministic, and row t of `out` depends only on row t of `x`.
/// Only (hidden, ffn, n_experts, k) = [`MOE_KQ_PREFILL_SHAPE`] and 1 <= m <= [`MOE_KQ_PREFILL_M_MAX`]; any other
/// shape, a null pointer, a misaligned pointer (64 B: x, router_w_bf16, scratch, gate_qs, up_qs, down_qh, down_qs;
/// 16 B: out, gate/up d and dmin; 4 B: the rest) or a smaller scratch returns -4 without launching. -1/-2/-3 SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_kq_prefill(
    x: *const f32, router_w_bf16: *const u16,
    gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
    up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
    down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
    out: *mut f32, scratch: *mut u8, scratch_bytes: i64,
    m: i32, hidden: i32, ffn: i32, n_experts: i32, k: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_kq_prefill", "f32,bf16,q4_k,q5_k", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw::laiath_qwen4moe_moe_kq_prefill(
            x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs,
            down_d, down_dmin, down_scales, down_qh, down_qs, out, scratch, scratch_bytes, m, hidden, ffn, n_experts, k))
}

/// Shape that `laiath_qwen4moe_moe_kq_prefill` supports: (hidden, ffn, n_experts, k).
pub const MOE_KQ_PREFILL_SHAPE: (usize, usize, usize, usize) = (2048, 512, 256, 8);

/// Largest row count `laiath_qwen4moe_moe_kq_prefill` accepts (4096: one prefill chunk of up to 4K rows).
pub const MOE_KQ_PREFILL_M_MAX: usize = 4096;

/// Device scratch bytes `laiath_qwen4moe_moe_kq_prefill` needs for `m` rows (the kernel's `layout(m)`: logits,
/// routing tables, sorted pair list, bf16 x, x sub-block sums, bf16 act, act sums, f32 per-pair down rows;
/// 166.4 MB at m = 2048, 332.9 MB at m = 4096).
pub fn moe_kq_prefill_scratch_bytes(m: usize) -> usize {
    let up = |v: usize| (v + 255) & !255;
    let pairs = m * 8;
    let nch = m.div_ceil(64);
    let maxt = pairs.div_ceil(32) + pairs.min(256);
    up(m * 256 * 4) + 2 * up(pairs * 4) + up(nch * 256 * 4) + 256 + up(maxt * 16) + up(pairs * 4)
        + up(m * 2048 * 2) + up(m * 64 * 4) + up(pairs * 512 * 2) + up(pairs * 64 * 4) + up(pairs * 2048 * 4)
        + up(m * 4) + up(pairs * 4)   // v1: xinv (per-token f16 x scale) + pos (inverse pair map)
}

// ---- S2 perf r3 (GDN track): MTP verify GDN layer over m = 2..5 rows, sycl/esimd_qwen4moe_gdn_verify_rows.cpp ----
#[cfg(feature = "sycl")]
mod raw_gdn_rows {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_gdn_inproj_rows(
            x: *const f32,
            qkv_sc: *const u16, qkv_va: *const i8, alpha_sc: *const u16, alpha_va: *const i8,
            beta_sc: *const u16, beta_va: *const i8, gate_sc: *const u16, gate_va: *const i8,
            qkv: *mut f32, alpha: *mut f32, beta: *mut f32, gate: *mut f32,
            m: i32, n_qkv: i32, n_ab: i32, n_gate: i32, k: i32) -> i32;
        pub fn laiath_qwen4moe_gdn_core_rows(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_in: *const *const f32, state_out: *const *mut f32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
    }
}

/// qwen4moe MTP batch (KB1): the row cap of the session-free m-row kernels (one launch for up to 80 rows of
/// up to 16 sessions x 5 verify rows). Each row-raised kernel's own `*_M_MAX` equals it.
pub const BATCH_ROWS_MAX: usize = 80;

/// Row counts the solo m-row GDN verify path takes: `GDN_ROWS_M_MIN..=GDN_ROWS_M_MAX` (the m-row GDN core
/// kernels and the solo gate; not row-raised). The in-proj kernel alone takes 1..=[`GDN_INPROJ_ROWS_M_MAX`].
pub const GDN_ROWS_M_MIN: usize = 2;
/// See [`GDN_ROWS_M_MIN`].
pub const GDN_ROWS_M_MAX: usize = 5;
/// Largest m of [`laiath_qwen4moe_gdn_inproj_rows`] (KB1, = [`BATCH_ROWS_MAX`]; smallest m is 1).
pub const GDN_INPROJ_ROWS_M_MAX: usize = BATCH_ROWS_MAX;
/// Largest row count of [`laiath_qwen4moe_gdn_core1_rows`] / [`laiath_qwen4moe_gdn_core1_rows_lazy`] (K-M16: the
/// DFlash2 solo verify width up to 8; m in 6..=8 runs its ssm_out K2 as two row groups of 4 in one launch, every row
/// bit-identical to the m <= 5 form). [`laiath_qwen4moe_gdn_core_rows`] stays at [`GDN_ROWS_M_MAX`]; the dGPU
/// inproj kernel (main's, `*_dgpu`) takes up to 20 rows.
pub const GDN_CORE1_ROWS_M_MAX: usize = 8;
const _: () = assert!(GDN_CORE1_ROWS_M_MAX <= GDN_INPROJ_ROWS_M_MAX && GDN_CORE1_ROWS_M_MAX <= GDN_LAZY_LOG_ROWS
    && GDN_CORE1_ROWS_M_MAX <= 20);

/// E11. qwen4moe MTP verify GDN input projections for `m` rows (1..=80) in ONE launch with one weight read
/// (sycl/esimd_qwen4moe_gdn_verify_rows.cpp). Row t of every output equals `laiath_qwen4moe_gdn_inproj_decode`
/// on row t of x bit for bit (same per-row accumulation order). x [m, k] f32 row-major; outputs row-major
/// qkv [m, n_qkv], alpha / beta [m, n_ab], gate [m, n_gate]; weights as in `laiath_qwen4moe_gdn_inproj_decode`.
/// Shape [`GDN_INPROJ_DECODE_SHAPE`] only; m outside 1..=80, a null or misaligned pointer (64 B weights, 16 B x,
/// 4 B outputs) returns -4 without launching. -1/-2/-3 SYCL/std/foreign exception. m = 2..=5: the per-m
/// instantiations; m = 1 and 6..=80: row tiles inside the work-item, weights held in registers (KB1).
/// Exactly one device submission per call (`crate::submit_count`).
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_gdn_inproj_rows(
    x: *const f32,
    qkv_sc: *const u16, qkv_va: *const i8, alpha_sc: *const u16, alpha_va: *const i8,
    beta_sc: *const u16, beta_va: *const i8, gate_sc: *const u16, gate_va: *const i8,
    qkv: *mut f32, alpha: *mut f32, beta: *mut f32, gate: *mut f32,
    m: i32, n_qkv: i32, n_ab: i32, n_gate: i32, k: i32) -> i32 {
    traced!("laiath_qwen4moe_gdn_inproj_rows", "f32,q8_0", "f32",
        format!("m={m} n_qkv={n_qkv} n_ab={n_ab} n_gate={n_gate} k={k}"),
        if crate::gpu::q4m_igpu_batch_kernels() {
            raw_gdn_rows::laiath_qwen4moe_gdn_inproj_rows(
                x, qkv_sc, qkv_va, alpha_sc, alpha_va, beta_sc, beta_va, gate_sc, gate_va,
                qkv, alpha, beta, gate, m, n_qkv, n_ab, n_gate, k)
        } else {
            raw_dgpu::laiath_qwen4moe_gdn_inproj_rows(
                x, qkv_sc, qkv_va, alpha_sc, alpha_va, beta_sc, beta_va, gate_sc, gate_va,
                qkv, alpha, beta, gate, m, n_qkv, n_ab, n_gate, k)
        })
}

/// E12. qwen4moe MTP verify GDN core over `m` rows (2..=5) in m + 1 launches
/// (sycl/esimd_qwen4moe_gdn_verify_rows.cpp): per row t the K1 of `laiath_qwen4moe_gdn_core_decode` (conv1d+SiLU
/// from `conv_in[t]` into `conv_out[t]`, gated delta rule reading the state from `state_in[t]` and writing it to
/// `state_out[t]`, y_pre / sum(o^2) partials of row t), then ONE Q8_0 ssm_out matvec for all rows (one weight
/// read). Row t of `out` [m, hidden], `conv_out[t]` and `state_out[t]` equal `laiath_qwen4moe_gdn_core_decode`
/// on row t with that conv / state input bit for bit. `conv_in`, `conv_out`, `state_in`, `state_out` are HOST
/// arrays of m device pointers (conv states f32 [8192 * 3], states f32 [32 * 128 * 128]); qkv [m, 8192],
/// alpha / beta [m, 32], gate [m, 4096] row-major; scratch o_scratch f32 [m, 4096], part_scratch f32 [m, 2048].
/// Shape [`GDN_CORE_DECODE_SHAPE`] only; m outside 2..=5, a null or misaligned pointer, or a row's written range
/// overlapping its read ranges or any shared range returns -4 without launching. -1/-2/-3 SYCL/std/foreign
/// exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_gdn_core_rows(
    qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
    conv_in: *const *const f32, conv_out: *const *mut f32,
    state_in: *const *const f32, state_out: *const *mut f32,
    conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
    ssm_out_scales: *const u16, ssm_out_values: *const i8,
    out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
    m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32 {
    traced!("laiath_qwen4moe_gdn_core_rows", "f32,q8_0", "f32",
        format!("m={m} n_qk_heads={n_qk_heads} n_v_heads={n_v_heads} s_k={s_k} hidden={hidden}"),
        raw_gdn_rows::laiath_qwen4moe_gdn_core_rows(
            qkv, alpha, beta, gate, conv_in, conv_out, state_in, state_out, conv_w, ssm_a, dt_bias, ssm_norm,
            ssm_out_scales, ssm_out_values, out, o_scratch, part_scratch, m, n_qk_heads, n_v_heads, s_k, hidden))
}

// ---- S2 perf r3 (GDN2 track): MTP verify GDN core, m rows in one recurrence launch, sycl/esimd_qwen4moe_gdn_core1_rows.cpp ----
#[cfg(feature = "sycl")]
mod raw_gdn_core1 {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_gdn_core1_rows(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_in: *const *const f32, state_out: *const *mut f32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
    }
}

/// E12b. [`laiath_qwen4moe_gdn_core_rows`] in 2 launches (sycl/esimd_qwen4moe_gdn_core1_rows.cpp): one recurrence
/// launch walks the m rows in order with the state rows and conv taps kept in registers (state read once from
/// `state_in[0]`, every `state_out[t]` / `conv_out[t]` snapshot still written), then the same m-row ssm_out matvec.
/// Every output is bit-identical to [`laiath_qwen4moe_gdn_core_rows`] (m in 2..=[`GDN_CORE1_ROWS_M_MAX`]; m > 5 rows
/// equal the per-row AR core step chain). Same arguments, plus: the rows must chain
/// (`conv_in[t] == conv_out[t - 1]`, `state_in[t] == state_out[t - 1]` for t >= 1; only row 0's inputs are read);
/// `state_out[t]` may equal `state_in[0]` exactly (no partial overlap); no written range may overlap `conv_in[0]`.
/// A violation returns -4 without launching. -1/-2/-3 SYCL/std/foreign exception.
/// KD2 (task 12-13-qwen4-dflash2-ptl): the shared PR #349 kernel was considered and split, because its m = 6..8 K2
/// streams the ssm_out weight once per 4-row group (2 fetches): on the PTL iGPU
/// ([`crate::gpu::q4m_igpu_batch_kernels`]) the iGPU variant runs (one fetch for all m rows, 2 submits at every m);
/// every other device runs PR #349's file verbatim (the B70 copy, sycl/dgpu_esimd_qwen4moe_gdn_core1_rows.cpp). Outputs
/// are bit-identical either way.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_gdn_core1_rows(
    qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
    conv_in: *const *const f32, conv_out: *const *mut f32,
    state_in: *const *const f32, state_out: *const *mut f32,
    conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
    ssm_out_scales: *const u16, ssm_out_values: *const i8,
    out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
    m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32 {
    traced!("laiath_qwen4moe_gdn_core1_rows", "f32,q8_0", "f32",
        format!("m={m} n_qk_heads={n_qk_heads} n_v_heads={n_v_heads} s_k={s_k} hidden={hidden}"),
        if crate::gpu::q4m_igpu_batch_kernels() {
            raw_gdn_core1::laiath_qwen4moe_gdn_core1_rows(
                qkv, alpha, beta, gate, conv_in, conv_out, state_in, state_out, conv_w, ssm_a, dt_bias, ssm_norm,
                ssm_out_scales, ssm_out_values, out, o_scratch, part_scratch, m, n_qk_heads, n_v_heads, s_k, hidden)
        } else {
            raw_dgpu::laiath_qwen4moe_gdn_core1_rows(
                qkv, alpha, beta, gate, conv_in, conv_out, state_in, state_out, conv_w, ssm_a, dt_bias, ssm_norm,
                ssm_out_scales, ssm_out_values, out, o_scratch, part_scratch, m, n_qk_heads, n_v_heads, s_k, hidden)
        })
}

/// K-M14 replay log of [`laiath_qwen4moe_gdn_core1_rows_lazy`]: floats per verify row (k of the 16 qk heads, v_cur of
/// the 4096 v channels, (g, b) per v-head) and rows per log buffer.
pub const GDN_LAZY_LOG_ROW: usize = 16 * 128 + 32 * 128 + 2 * 32;
pub const GDN_LAZY_LOG_ROWS: usize = 8;

#[cfg(feature = "sycl")]
mod raw_gdn_core1_lazy {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_gdn_core1_rows_lazy(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_base: *mut f32, state_final: *mut f32, log_rd: *const f32, log_wr: *mut f32,
            n_rep: i32, log_off: i32, write_base: i32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
    }
}

/// K-M14. [`laiath_qwen4moe_gdn_core1_rows`] with a lazy commit (sycl/esimd_qwen4moe_gdn_core1_rows.cpp): the state
/// is read once from `state_base`, log rows `[0, n_rep)` of `log_rd` (deferred rows of earlier verifies) are replayed
/// onto it first (stored back into `state_base` with `write_base != 0`), then the m rows run with every output
/// bit-identical to [`laiath_qwen4moe_gdn_core1_rows`], but only the state after the last row is stored
/// (`state_final`) and row t writes its log row `log_off + t` of `log_wr` ([`GDN_LAZY_LOG_ROW`] floats, 64-byte
/// aligned buffers of [`GDN_LAZY_LOG_ROWS`] rows). `m = 0` replays into `state_base` only (needs `write_base`, row
/// arguments may be null). -4 without launching on a bad argument or overlap; -1/-2/-3 exceptions.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_gdn_core1_rows_lazy(
    qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
    conv_in: *const *const f32, conv_out: *const *mut f32,
    state_base: *mut f32, state_final: *mut f32, log_rd: *const f32, log_wr: *mut f32,
    n_rep: i32, log_off: i32, write_base: i32,
    conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
    ssm_out_scales: *const u16, ssm_out_values: *const i8,
    out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
    m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32 {
    // KD2: iGPU variant / PR #349's B70 copy, as laiath_qwen4moe_gdn_core1_rows (same kernel file split).
    traced!("laiath_qwen4moe_gdn_core1_rows_lazy", "f32,q8_0", "f32",
        format!("m={m} n_rep={n_rep} log_off={log_off} write_base={write_base}"),
        if crate::gpu::q4m_igpu_batch_kernels() {
            raw_gdn_core1_lazy::laiath_qwen4moe_gdn_core1_rows_lazy(
                qkv, alpha, beta, gate, conv_in, conv_out, state_base, state_final, log_rd, log_wr, n_rep, log_off,
                write_base, conv_w, ssm_a, dt_bias, ssm_norm, ssm_out_scales, ssm_out_values, out, o_scratch,
                part_scratch, m, n_qk_heads, n_v_heads, s_k, hidden)
        } else {
            raw_dgpu::laiath_qwen4moe_gdn_core1_rows_lazy(
                qkv, alpha, beta, gate, conv_in, conv_out, state_base, state_final, log_rd, log_wr, n_rep, log_off,
                write_base, conv_w, ssm_a, dt_bias, ssm_norm, ssm_out_scales, ssm_out_values, out, o_scratch,
                part_scratch, m, n_qk_heads, n_v_heads, s_k, hidden)
        })
}

#[cfg(feature = "sycl")]
mod raw_gdn_core1_chunk {
    unsafe extern "C" {
        // The chunked K1 exists in the dGPU copy only (sycl/dgpu_esimd_qwen4moe_gdn_core1_rows.cpp).
        #[link_name = "laiath_qwen4moe_gdn_core1_chunk_dgpu"]
        pub fn laiath_qwen4moe_gdn_core1_chunk(mode: i32) -> i32;
    }
}

/// Test hook (tests only, never the engine): which K1 form [`laiath_qwen4moe_gdn_core1_rows_lazy`] and
/// `laiath_qwen4moe_gdn_core1_rows_lazy_sess` run. `mode < 0` queries, `0` selects the default row-loop K1 (bitwise
/// the AR chain), `1` the chunked (WY) K1 that `LAIATH_Q4M_GDN1_CHUNK=1` selects at start-up (tolerance vs the AR
/// chain; row m-invariant and run-to-run deterministic bitwise). Returns the previous state (1 = chunked). The
/// switch is process-wide: hold the test binary's GPU lock while it differs from the start-up value. dGPU entries only
/// (the `*_dgpu` symbols); the PTL iGPU variant has the row-loop K1 alone.
#[cfg(feature = "sycl")]
pub fn laiath_qwen4moe_gdn_core1_chunk(mode: i32) -> i32 {
    unsafe { raw_gdn_core1_chunk::laiath_qwen4moe_gdn_core1_chunk(mode) }
}

// ---- S2 perf r3 (GDN2 track): MTP verify FA glue over m rows, sycl/esimd_qwen4moe_fa_verify_glue.cpp ----
#[cfg(feature = "sycl")]
mod raw_fa_vglue {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_fa_verify_glue(
            m: i32, qg: *const f32, q_out: *mut f32, gate: *mut f32, k: *mut f32, v: *const f32,
            q_norm: *const f32, k_norm: *const f32, positions: *const i32, mrope_section: *const i32,
            k_pool: *mut u16, v_pool: *mut u16, block_table: *const i32,
            fa_rank: i32, n_blocks: i32, page_size: i32, pos_start: i32,
            n_heads: i32, n_kv: i32, head_dim: i32, n_rot: i32, theta_base: f32, eps: f32) -> i32;
    }
}

/// Row counts [`laiath_qwen4moe_fa_verify_glue`] takes: `1..=FA_VERIFY_GLUE_M_MAX` (= [`Q4M_ROWS_FA_CAP`],
/// R = N 4 x M 5; still one launch).
pub const FA_VERIFY_GLUE_M_MAX: usize = 20;
const _: () = assert!(FA_VERIFY_GLUE_M_MAX == Q4M_ROWS_FA_CAP);

/// E13. qwen4moe MTP verify FA glue for `m` rows (1..=20) in ONE launch (sycl/esimd_qwen4moe_fa_verify_glue.cpp):
/// the AR [`laiath_qwen4moe_fa_decode_glue`] no-idx mode with a row index. Replaces, bit for bit,
/// `laiath_interleaved_split` (m * n_heads rows) + `laiath_rms_norm_rope_neox_per_head_mrope` on Q and on K
/// (n_tokens = m, positions `[3 * m]` device) + two `laiath_kv_write_pos_bf16_paged_m` (K roped, V) at
/// `[pos_start, pos_start + m)`. `k` is roped in place (f32 kept). head_dim 256 / n_rot 64 only.
/// Null pools (`k_pool` and `v_pool` both null): no K / V write, the caller writes them (the batched FA layer
/// uses [`laiath_q4m_kv_idx_write_rows`]' K/V-only form, per-row session / position); `block_table`,
/// `n_blocks`, `page_size`, `pos_start` are not read and the -3 / -4 checks are skipped; q_out, gate and the roped
/// f32 k are the same bytes as with pools, so the rows may be of different sessions at any positions. One null
/// pool alone is -2. Returns 0, -1 head_dim/n_rot, -2 bad shape / m / null, -3 pos < 0, -4 page out of range,
/// -5 SYCL exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_fa_verify_glue(
    m: i32, qg: *const f32, q_out: *mut f32, gate: *mut f32, k: *mut f32, v: *const f32,
    q_norm: *const f32, k_norm: *const f32, positions: *const i32, mrope_section: *const i32,
    k_pool: *mut u16, v_pool: *mut u16, block_table: *const i32,
    fa_rank: i32, n_blocks: i32, page_size: i32, pos_start: i32,
    n_heads: i32, n_kv: i32, head_dim: i32, n_rot: i32, theta_base: f32, eps: f32) -> i32 {
    traced!("laiath_qwen4moe_fa_verify_glue", "f32", "f32,bf16",
        format!("m={m} n_heads={n_heads} n_kv={n_kv} head_dim={head_dim} pos_start={pos_start}"),
        if crate::gpu::q4m_igpu_batch_kernels() {
            raw_fa_vglue::laiath_qwen4moe_fa_verify_glue(
                m, qg, q_out, gate, k, v, q_norm, k_norm, positions, mrope_section, k_pool, v_pool, block_table,
                fa_rank, n_blocks, page_size, pos_start, n_heads, n_kv, head_dim, n_rot, theta_base, eps)
        } else {
            raw_dgpu::laiath_qwen4moe_fa_verify_glue(
                m, qg, q_out, gate, k, v, q_norm, k_norm, positions, mrope_section, k_pool, v_pool, block_table,
                fa_rank, n_blocks, page_size, pos_start, n_heads, n_kv, head_dim, n_rot, theta_base, eps)
        })
}

// ---- MoE m-row track (S2 perf r3): sycl/esimd_qwen4moe_moe_kq_rows.cpp ----
#[cfg(feature = "sycl")]
mod raw_kq_rows {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_moe_q4k_decode_rows(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            xr: *mut f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_moe_q4k_rows_launch_mask(mask: i32) -> i32;
        pub fn laiath_q4m_idx_attn_rows_launch_mask(mask: i32) -> i32;
        pub fn laiath_qwen4moe_moe_iq4xs_decode_rows(
            x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_moe_q5k_decode_rows(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
            down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            xr: *mut f32, xs: *mut f32, ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
    }
}

// ---- origin/main's exact row kernels (sycl/dgpu_*.cpp, `*_dgpu` symbols). The wrappers of
// this file call them when `crate::gpu::q4m_igpu_batch_kernels()` is false (every device but the PTL iGPU). ----
#[cfg(feature = "sycl")]
mod raw_dgpu {
    unsafe extern "C" {
        #[link_name = "laiath_qwen4moe_hc_mix_mrow_q8_dgpu"]
        pub fn laiath_qwen4moe_hc_mix_mrow_q8(
            mode: i32, m: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
            w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
            w_up_d: *const u16, w_up_q: *const i8,
            scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
            hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32;
        #[link_name = "laiath_qwen4moe_hc_mix_mrow_dpas_q8_dgpu"]
        pub fn laiath_qwen4moe_hc_mix_mrow_dpas_q8(
            mode: i32, m: i32, res: *mut f32, block_out: *const f32, inj_prev: *const f32, gamma: *const f32,
            w_inject_d: *const u16, w_inject_q: *const i8, w_down_d: *const u16, w_down_q: *const i8,
            w_up_d: *const u16, w_up_q: *const i8,
            scratch: *mut f32, mixed: *mut f32, inj_out: *mut f32,
            hc: i32, hidden: i32, low_rank: i32, eps: f32) -> i32;
        #[link_name = "laiath_qwen4moe_gdn_inproj_rows_dgpu"]
        pub fn laiath_qwen4moe_gdn_inproj_rows(
            x: *const f32,
            qkv_sc: *const u16, qkv_va: *const i8, alpha_sc: *const u16, alpha_va: *const i8,
            beta_sc: *const u16, beta_va: *const i8, gate_sc: *const u16, gate_va: *const i8,
            qkv: *mut f32, alpha: *mut f32, beta: *mut f32, gate: *mut f32,
            m: i32, n_qkv: i32, n_ab: i32, n_gate: i32, k: i32) -> i32;
        #[link_name = "laiath_qwen4moe_fa_verify_glue_dgpu"]
        pub fn laiath_qwen4moe_fa_verify_glue(
            m: i32, qg: *const f32, q_out: *mut f32, gate: *mut f32, k: *mut f32, v: *const f32,
            q_norm: *const f32, k_norm: *const f32, positions: *const i32, mrope_section: *const i32,
            k_pool: *mut u16, v_pool: *mut u16, block_table: *const i32,
            fa_rank: i32, n_blocks: i32, page_size: i32, pos_start: i32,
            n_heads: i32, n_kv: i32, head_dim: i32, n_rot: i32, theta_base: f32, eps: f32) -> i32;
        #[link_name = "laiath_qwen4moe_moe_q4k_decode_rows_dgpu"]
        pub fn laiath_qwen4moe_moe_q4k_decode_rows(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            xr: *mut f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        #[link_name = "laiath_qwen4moe_moe_q4k_rows_launch_mask_dgpu"]
        pub fn laiath_qwen4moe_moe_q4k_rows_launch_mask(mask: i32) -> i32;
        #[link_name = "laiath_qwen4moe_moe_q4k_rows_variant_dgpu"]
        pub fn laiath_qwen4moe_moe_q4k_rows_variant(v: i32) -> i32;
        #[link_name = "laiath_qwen4moe_moe_iq4xs_decode_rows_dgpu"]
        pub fn laiath_qwen4moe_moe_iq4xs_decode_rows(
            x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
            down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        #[link_name = "laiath_qwen4moe_moe_q5k_decode_rows_dgpu"]
        pub fn laiath_qwen4moe_moe_q5k_decode_rows(
            x: *const f32, router_w_bf16: *const u16,
            gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
            up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
            down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
            xr: *mut f32, xs: *mut f32, ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        // KD2 (task 12-13-qwen4-dflash2-ptl): PR #349's (c91df580d) GDN core1 kernels, sycl/dgpu_esimd_qwen4moe_gdn_core1_rows.cpp.
        #[link_name = "laiath_qwen4moe_gdn_core1_rows_dgpu"]
        pub fn laiath_qwen4moe_gdn_core1_rows(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_in: *const *const f32, state_out: *const *mut f32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
        #[link_name = "laiath_qwen4moe_gdn_core1_rows_lazy_dgpu"]
        pub fn laiath_qwen4moe_gdn_core1_rows_lazy(
            qkv: *const f32, alpha: *const f32, beta: *const f32, gate: *const f32,
            conv_in: *const *const f32, conv_out: *const *mut f32,
            state_base: *mut f32, state_final: *mut f32, log_rd: *const f32, log_wr: *mut f32,
            n_rep: i32, log_off: i32, write_base: i32,
            conv_w: *const f32, ssm_a: *const f32, dt_bias: *const f32, ssm_norm: *const f32,
            ssm_out_scales: *const u16, ssm_out_values: *const i8,
            out: *mut f32, o_scratch: *mut f32, part_scratch: *mut f32,
            m: i32, n_qk_heads: i32, n_v_heads: i32, s_k: i32, hidden: i32) -> i32;
    }
}

/// origin/main's (0711a3d3b) row caps, kept by the dGPU kernels (`*_dgpu` symbols) and by
/// main's host call sites on every device but the PTL iGPU ([`crate::gpu::q4m_igpu_batch_kernels`]).
pub mod dgpu_caps {
    /// `laiath_qwen4moe_hc_mix_mrow_q8` per-m template band of main (the solo verify / draft `HC_MIX_MROW_MAX`).
    pub const HC_MIX_MROW_MAX: usize = 5;
    /// `laiath_qwen4moe_hc_mix_mrow_q8` largest m on main (`HC_MIX_MROW_ROWS_MAX`, 6..=20 its row-group kernel).
    pub const HC_MIX_MROW_ROWS_MAX: usize = 20;
    /// `laiath_qwen4moe_q5k_mrow` rows per launch on main (`Q5K_MROW_M_MAX`).
    pub const Q5K_MROW_M_MAX: usize = 20;
    /// `laiath_qwen4moe_mtp_moe_q5k` rows per call on main (`MTP_MOE_M_MAX`).
    pub const MTP_MOE_M_MAX: usize = 20;
    /// `laiath_qwen4moe_q8_0_mrow` largest m on main (`Q8_MROW_M_MAX`).
    pub const Q8_MROW_M_MAX: usize = 5;
}

/// `igpu` on the PTL iGPU, else `dgpu` ([`crate::gpu::q4m_igpu_batch_kernels`]): picks a host row cap.
#[cfg(feature = "sycl")]
#[inline]
pub fn q4m_cap(igpu: usize, dgpu: usize) -> usize {
    if crate::gpu::q4m_igpu_batch_kernels() { igpu } else { dgpu }
}

/// TEST ONLY: launch mask of [`laiath_qwen4moe_moe_q4k_decode_rows`] (bit 0 L1, bit 1 L2, bit 2 L3; 7 = every
/// launch, the default). `mask` outside 1..=7 only reads. Returns the previous mask. Not an env: one process times
/// each launch alone on the scratch of a full call.
#[cfg(feature = "sycl")]
pub fn q4k_rows_test_launch_mask(mask: i32) -> i32 {
    unsafe {
        if crate::gpu::q4m_igpu_batch_kernels() {
            raw_kq_rows::laiath_qwen4moe_moe_q4k_rows_launch_mask(mask)
        } else {
            raw_dgpu::laiath_qwen4moe_moe_q4k_rows_launch_mask(mask)
        }
    }
}

/// TEST / BENCH ONLY (q4m-dec-A): kernel variant of the dGPU [`laiath_qwen4moe_moe_q4k_decode_rows`] m <= 8 path
/// (0 = PR #382 kernels; the default comes from `LAIATH_Q4M_MOE_ROWS_A`). `v < 0` only reads. Returns the previous
/// variant. Lets one bench process interleave the variants on the same card.
#[cfg(feature = "sycl")]
pub fn q4k_rows_test_variant(v: i32) -> i32 {
    unsafe { raw_dgpu::laiath_qwen4moe_moe_q4k_rows_variant(v) }
}

/// TEST ONLY: stage mask of [`laiath_q4m_idx_attn_rows`] (bit 0 L1, 1 L2, 2 L3, 3 L4; 15 = all, the default).
/// `mask` outside 1..=15 only reads. Returns the previous mask.
#[cfg(feature = "sycl")]
pub fn idx_attn_rows_test_launch_mask(mask: i32) -> i32 {
    unsafe { raw_kq_rows::laiath_q4m_idx_attn_rows_launch_mask(mask) }
}

/// Largest row count of [`laiath_qwen4moe_moe_q4k_decode_rows`], [`laiath_qwen4moe_moe_iq4xs_decode_rows`] and
/// [`laiath_qwen4moe_moe_q5k_decode_rows`] (MTP batch: 16 sessions x 5 verify rows; = `BATCH_ROWS_MAX`).
pub const MOE_Q4K_DECODE_ROWS_M_MAX: usize = 80;

/// u32 words of every host-owned MoE arrival-ticket buffer (`laiath_qwen4moe_moe_q5k_decode` /
/// `..._q5k_decode_rows` `ctr`: one ticket per row; `laiath_qwen4moe_mtp_moe_q5k` `ctr`: one per row). Each holds at
/// least the largest row count of its symbol ([`MOE_Q4K_DECODE_ROWS_M_MAX`],
/// [`crate::qwen4moe_mtp_moe::MTP_MOE_M_MAX`]); allocate exactly this many words, zero-filled (the kernels reset
/// every ticket they use). The Q4_K rows symbol keeps its tickets in its own device buffer.
pub const Q4M_MOE_CTR_WORDS: usize = 80;
const _: () = assert!(Q4M_MOE_CTR_WORDS >= MOE_Q4K_DECODE_ROWS_M_MAX);
const _: () = assert!(Q4M_MOE_CTR_WORDS >= crate::qwen4moe_mtp_moe::MTP_MOE_M_MAX);

/// M-row form of [`laiath_qwen4moe_moe_q4k_decode`] for the MTP verify and batch (`1 <= m <=`
/// [`MOE_Q4K_DECODE_ROWS_M_MAX`], sycl/esimd_qwen4moe_moe_kq_rows.cpp; three device submissions per call at every m):
/// the router / shared-expert weights are read once for the `m` rows, each distinct routed expert once per row group
/// of 5 rows for `m <= 30` and once per call above (union of all rows' top-8), and row r equals the m = 1 call on
/// row r bit for bit. Row r reads `x + r*2048`, writes
/// `out + r*2048` and uses scratch row r (logits r*256, idx / wgt r*8, act r*4096, sha r*512, ssc r, xr r*2048).
///
/// # Safety
/// As [`laiath_qwen4moe_moe_q4k_decode`] with every row buffer sized for `m` rows.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_q4k_decode_rows(
    x: *const f32, router_w_bf16: *const u16,
    gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qs: *const u8,
    up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qs: *const u8,
    down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    xr: *mut f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_q4k_decode_rows", "f32,bf16,q4_k,q5_k,q8_0", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        if crate::gpu::q4m_igpu_batch_kernels() {
            raw_kq_rows::laiath_qwen4moe_moe_q4k_decode_rows(
                x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs,
                down_d, down_dmin, down_scales, down_qh, down_qs,
                sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
                out, logits, idx, wgt, act, sha, ssc, xr, hidden, ffn, n_experts, k, m)
        } else {
            raw_dgpu::laiath_qwen4moe_moe_q4k_decode_rows(
                x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qs, up_d, up_dmin, up_scales, up_qs,
                down_d, down_dmin, down_scales, down_qh, down_qs,
                sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
                out, logits, idx, wgt, act, sha, ssc, xr, hidden, ffn, n_experts, k, m)
        })
}

// ---- S2 perf round 3 attention track: m-row indexer group + sparse FA for the MTP verify ----
#[cfg(feature = "sycl")]
mod raw_idx_mrow {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_idx_attn_mrow(
            m: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
            idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
            fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
            pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
            scale: f32, out: *mut f32, scratch: *mut f32, ld_s: i32, ctr: *mut u32) -> i32;
    }
}

/// E12m. m-row twin of [`laiath_qwen4moe_idx_attn_decode`] for the MTP verify chunk
/// (sycl/esimd_qwen4moe_idx_attn_mrow.cpp): positions pos .. pos + m - 1 (1 <= m <= [`IDX_ATTN_MROW_MAX`]) in four
/// launches (five when a row needs the radix select next to a rank-select row). Row t of `out` [m, 16, 256] and
/// the index-pool writes are BIT-IDENTICAL to `laiath_qwen4moe_idx_attn_decode` called at pos + t on x row t
/// ([m, hidden]) and fa_q row t ([m, 16, 256]), the m calls made in row order on the same pools; the indexer
/// weights are read once for all rows. The K / V rows of all m positions must already be in the pools.
/// Scratch: f32 [`idx_attn_mrow_scratch`]`(max_ctx).0` (scores row stride `ld_s` = [`idx_attn_mrow_ld_s`]`(max_ctx)`,
/// valid for every pos + m <= max_ctx), ctr u32 [`IDX_ATTN_DECODE_CTR_U32`] zeroed once (own tickets; do not share
/// with the AR call's ctr). Same model limits as the AR entry; -4 bad args (also m, ld_s, pos + m), no launch.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_idx_attn_mrow(
    m: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
    idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
    fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
    pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
    scale: f32, out: *mut f32, scratch: *mut f32, ld_s: i32, ctr: *mut u32) -> i32 {
    traced!("laiath_qwen4moe_idx_attn_mrow", "f32,bf16,i32", "f32,bf16",
        format!("m={m} pos={pos} top_g={top_g} n_heads={n_heads} n_kv={n_kv}"),
        raw_idx_mrow::laiath_qwen4moe_idx_attn_mrow(
            m, x, iq_w, ik_w, q_norm, k_norm, idx_pool, block_table, fa_rank, n_blocks, page_size,
            fa_q, k_pool, v_pool, kv_stride, pool_rows, pos, top_g, n_heads, n_kv, hidden, n_rot, freq_base, eps,
            scale, out, scratch, ld_s, ctr))
}

/// Largest row count of `laiath_qwen4moe_idx_attn_mrow`.
pub const IDX_ATTN_MROW_MAX: usize = 5;
/// Fixed f32 scratch elements of `laiath_qwen4moe_idx_attn_mrow` (5 rows of y, q, sel, partials, chunk stats).
pub const IDX_ATTN_MROW_SCRATCH_FIXED_F32: usize = 714_752;

/// Scores row stride (f32) of `laiath_qwen4moe_idx_attn_mrow` for every pos + m <= `max_ctx`.
pub fn idx_attn_mrow_ld_s(max_ctx: usize) -> usize {
    (max_ctx / 4).div_ceil(64) * 64 + 64
}

/// KD1 (C-IDX8): rows per call of `qwen4moe_idx_attn_mrow2::laiath_qwen4moe_idx_attn_mrow2` on the PTL iGPU (one
/// call takes every DFlash2 verify row). `laiath_qwen4moe_idx_attn_mrow` (mrow1) keeps [`IDX_ATTN_MROW_MAX`].
pub const IDX_ATTN_MROW2_IGPU_MAX: usize = 8;
/// KD1: fixed f32 scratch elements of the iGPU mrow2 kernel (8 rows of y, q, sel, partials, chunk stats); the C++
/// static_assert of sycl/esimd_qwen4moe_idx_attn_mrow2.cpp pins the same value.
pub const IDX_ATTN_MROW2_IGPU_SCRATCH_FIXED_F32: usize = 1_139_712;

/// KD1 (C-IDX8): row cap of one `laiath_qwen4moe_idx_attn_mrow2` call: 8 on the PTL iGPU, 5 elsewhere (PR #349's
/// dGPU-copy kernel). The mrow1 entry and the `_sess` entry keep 5.
#[cfg(feature = "sycl")]
pub fn idx_attn_mrow_cap() -> usize {
    q4m_cap(8, IDX_ATTN_MROW_MAX)
}
const _: () = assert!(IDX_ATTN_MROW2_IGPU_MAX == 8 && IDX_ATTN_MROW2_IGPU_MAX >= IDX_ATTN_MROW_MAX);

/// Scratch element counts of `laiath_qwen4moe_idx_attn_mrow` and of `laiath_qwen4moe_idx_attn_mrow2` (scratch f32,
/// ctr u32). KD1: on the PTL iGPU the f32 count also covers the 8-row mrow2 layout
/// ([`IDX_ATTN_MROW2_IGPU_SCRATCH_FIXED_F32`] + 8 `ld_s`), so one buffer serves both entries at [`idx_attn_mrow_cap`].
pub fn idx_attn_mrow_scratch(max_ctx: usize) -> (usize, usize) {
    let ld_s = idx_attn_mrow_ld_s(max_ctx);
    let five = IDX_ATTN_MROW_SCRATCH_FIXED_F32 + IDX_ATTN_MROW_MAX * ld_s;
    #[cfg(feature = "sycl")]
    if crate::gpu::q4m_igpu_batch_kernels() {
        let eight = IDX_ATTN_MROW2_IGPU_SCRATCH_FIXED_F32 + IDX_ATTN_MROW2_IGPU_MAX * ld_s;
        return (five.max(eight), IDX_ATTN_DECODE_CTR_U32);
    }
    (five, IDX_ATTN_DECODE_CTR_U32)
}

/// M-row form of [`laiath_qwen4moe_moe_iq4xs_decode`] for the MTP verify and batch (`1 <= m <=`
/// [`MOE_Q4K_DECODE_ROWS_M_MAX`], sycl/esimd_qwen4moe_moe_iq4_rows.cpp; three device submissions per call): each
/// distinct routed expert is read once for the `m` rows (union of experts), and row r equals the m = 1 call on row r
/// bit for bit. Row r reads `x + r*2048`, writes `out + r*2048` and uses scratch row r (logits r*256, idx / wgt r*8,
/// act r*4096, sha r*512, ssc r). Any other m returns -4.
///
/// # Safety
/// As [`laiath_qwen4moe_moe_iq4xs_decode`] with every row buffer sized for `m` rows.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_iq4xs_decode_rows(
    x: *const f32, router_w: *const f32, gate_exps: *const u8, up_exps: *const u8,
    down_d: *const u16, down_dmin: *const u16, down_scales: *const u8, down_qh: *const u8, down_qs: *const u8,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_iq4xs_decode_rows", "f32,iq4_xs,q5_k,q8_0", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        if crate::gpu::q4m_igpu_batch_kernels() {
            raw_kq_rows::laiath_qwen4moe_moe_iq4xs_decode_rows(
                x, router_w, gate_exps, up_exps, down_d, down_dmin, down_scales, down_qh, down_qs,
                sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
                out, logits, idx, wgt, act, sha, ssc, hidden, ffn, n_experts, k, m)
        } else {
            raw_dgpu::laiath_qwen4moe_moe_iq4xs_decode_rows(
                x, router_w, gate_exps, up_exps, down_d, down_dmin, down_scales, down_qh, down_qs,
                sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
                out, logits, idx, wgt, act, sha, ssc, hidden, ffn, n_experts, k, m)
        })
}

/// M-row form of [`laiath_qwen4moe_moe_q5k_decode`] for the MTP verify and batch (`1 <= m <=`
/// [`MOE_Q4K_DECODE_ROWS_M_MAX`], three device submissions per call,
/// sycl/esimd_qwen4moe_moe_q5k_rows.cpp): each distinct routed expert's gate/up rows are read once for the `m` rows
/// (union of experts), and row r equals the m = 1 call on row r bit for bit. Row r reads `x + r*2048`, writes
/// `out + r*2048` and uses scratch row r (logits r*256, idx / wgt r*8, act r*4096, sha r*512, ssc r, xr r*2048,
/// xs r*64, ctr r). Any other m returns -4.
///
/// # Safety
/// As [`laiath_qwen4moe_moe_q5k_decode`] with every row buffer sized for `m` rows (`ctr`: CTR_MIN = `m` counters;
/// allocate [`Q4M_MOE_CTR_WORDS`] words, zero at allocation; every call leaves them 0).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_q5k_decode_rows(
    x: *const f32, router_w_bf16: *const u16,
    gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
    up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
    down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    out: *mut f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, act: *mut f32, sha: *mut f32, ssc: *mut f32,
    xr: *mut f32, xs: *mut f32, ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_q5k_decode_rows", "f32,bf16,q5_k,q6_k,q8_0", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        if crate::gpu::q4m_igpu_batch_kernels() {
            raw_kq_rows::laiath_qwen4moe_moe_q5k_decode_rows(
                x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qh, gate_qs,
                up_d, up_dmin, up_scales, up_qh, up_qs, down_ql, down_qh, down_scales, down_d,
                sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
                out, logits, idx, wgt, act, sha, ssc, xr, xs, ctr, hidden, ffn, n_experts, k, m)
        } else {
            raw_dgpu::laiath_qwen4moe_moe_q5k_decode_rows(
                x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qh, gate_qs,
                up_d, up_dmin, up_scales, up_qh, up_qs, down_ql, down_qh, down_scales, down_d,
                sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
                out, logits, idx, wgt, act, sha, ssc, xr, xs, ctr, hidden, ffn, n_experts, k, m)
        })
}

// ---- MoE expert offload (task 12-10-qwen4-moe-offload-16g KD1): route / experts pairs, *_rows.cpp ----
// Per layer: route (router + top-8 + shared-expert by-products) -> host reads idx -> host fetches the m*k expert
// records and writes their base pointers, token-major (entry t*k + j = record of expert idx[t*k + j]), into a device
// table -> experts (routed gate/up + down over the records + shared expert, no residual). Row r of `out` equals the
// resident m = 1 kernel (`laiath_qwen4moe_moe_{iq4xs,q4k,q5k}_decode`) on row r bit for bit, and the route scratch
// equals the resident kernel scratch. 1 <= m <= [`MOE_OFFLOAD_M_MAX`]; scratch row layout as the `_rows` kernels.
#[cfg(feature = "sycl")]
mod raw_offload {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_moe_iq4xs_route(
            x: *const f32, router_w: *const f32,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            shexp_gate_inp: *const f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, sha: *mut f32, ssc: *mut f32,
            hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_moe_iq4xs_experts(
            x: *const f32, rec: *const *const u8, sh_down_sc: *const u16, sh_down_va: *const i8,
            out: *mut f32, idx: *const i32, wgt: *const f32, act: *mut f32, sha: *const f32, ssc: *const f32,
            hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_moe_q4k_route(
            x: *const f32, router_w_bf16: *const u16,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            shexp_gate_inp: *const f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, sha: *mut f32, ssc: *mut f32,
            xr: *mut f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_moe_q4k_experts(
            rec: *const *const u8, sh_down_sc: *const u16, sh_down_va: *const i8,
            out: *mut f32, idx: *const i32, wgt: *const f32, act: *mut f32, sha: *const f32, ssc: *const f32,
            xr: *const f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_moe_q5k_route(
            x: *const f32, router_w_bf16: *const u16,
            sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
            sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
            logits: *mut f32, idx: *mut i32, wgt: *mut f32, sha: *mut f32, ssc: *mut f32, xr: *mut f32, xs: *mut f32,
            ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
        pub fn laiath_qwen4moe_moe_q5k_experts(
            rec: *const *const u8, sh_down_sc: *const u16, sh_down_va: *const i8,
            out: *mut f32, idx: *const i32, wgt: *const f32, act: *mut f32, sha: *const f32, ssc: *const f32,
            xr: *const f32, xs: *const f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32;
    }
}

/// Largest row count of the offload route / experts entries (decode m = 1, MTP verify up to 1 + 4 drafts).
pub const MOE_OFFLOAD_M_MAX: usize = 5;

/// C-PTR record layout of one expert as `HostSoaPool` holds it (`[gate rec][up rec][down rec]`, store
/// `append_soa_only` planes, no padding between the three; the slot may be longer): (gate_len, up_len, down_len).
/// IQ4_XS gate/up verbatim + Q5_K down SOA (layers 0-7).
pub const MOE_OFFLOAD_REC_IQ4XS: (usize, usize, usize) = (557_056, 557_056, 720_896);
/// Q4_K gate/up SOA (d, dmin, scales, qs) + Q5_K down SOA (d, dmin, scales, qh, qs) (layers 8-31).
pub const MOE_OFFLOAD_REC_Q4K: (usize, usize, usize) = (589_824, 589_824, 720_896);
/// Q5_K gate/up SOA (d, dmin, scales, qh, qs) + Q6_K down SOA (ql, qh, scales, d) (layers 32-39).
pub const MOE_OFFLOAD_REC_Q5K: (usize, usize, usize) = (720_896, 720_896, 860_160);
/// Every record base in the table must be aligned to this many bytes (pool slots are separate USM allocations).
pub const MOE_OFFLOAD_REC_ALIGN: usize = 64;

/// Offload route of an IQ4_XS layer: launch 1 + the top-8 of [`laiath_qwen4moe_moe_iq4xs_decode_rows`] for m rows.
/// Writes logits [m*256], idx [m*8], wgt [m*8], sha [m*512], ssc [m]; bit-equal to the resident kernel scratch.
/// -4: m outside 1..=5, shape != [`MOE_IQ4XS_DECODE_SHAPE`], null or misaligned pointer (16 B: x, router_w,
/// shexp_gate_inp, Q8 values, idx, wgt, sha; 32 B: Q8 scales; 4 B: logits, ssc). -1/-2/-3 SYCL/std/foreign.
///
/// # Safety
/// Device pointers sized for m rows; one call at a time per scratch set (in-order queue).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_iq4xs_route(
    x: *const f32, router_w: *const f32,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    shexp_gate_inp: *const f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, sha: *mut f32, ssc: *mut f32,
    hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_iq4xs_route", "f32,q8_0", "f32,i32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw_offload::laiath_qwen4moe_moe_iq4xs_route(
            x, router_w, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, logits, idx, wgt, sha, ssc,
            hidden, ffn, n_experts, k, m))
}

/// Offload experts of an IQ4_XS layer: launches 2-3 of [`laiath_qwen4moe_moe_iq4xs_decode_rows`] with expert
/// `idx[t*8+j]` read from the record `rec[t*8+j]` ([`MOE_OFFLOAD_REC_IQ4XS`] layout). Reads x [m*2048] and the
/// route idx / wgt / sha / ssc; writes act [m*4096] and out [m*2048] (routed + sigmoid-gated shared expert, no
/// residual). -4: m outside 1..=5, bad shape, null or misaligned pointer (16 B: x, Q8 values, idx, wgt, act, sha;
/// 8 B: rec; 32 B: Q8 scales; 4 B: out, ssc).
///
/// # Safety
/// `rec` is a device-readable table of m*8 record pointers, each [`MOE_OFFLOAD_REC_ALIGN`]-aligned, device-readable
/// and holding the record of expert `idx[t*8+j]` (the route output) until the queue has run this call.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_iq4xs_experts(
    x: *const f32, rec: *const *const u8, sh_down_sc: *const u16, sh_down_va: *const i8,
    out: *mut f32, idx: *const i32, wgt: *const f32, act: *mut f32, sha: *const f32, ssc: *const f32,
    hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_iq4xs_experts", "f32,iq4_xs,q5_k,q8_0", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw_offload::laiath_qwen4moe_moe_iq4xs_experts(
            x, rec, sh_down_sc, sh_down_va, out, idx, wgt, act, sha, ssc, hidden, ffn, n_experts, k, m))
}

/// Offload route of a Q4_K layer: launch 1 of [`laiath_qwen4moe_moe_q4k_decode_rows`] (router + top-8 + shared
/// gate/up) for m rows. Writes logits [m*256], idx [m*8], wgt [m*8], sha [m*512], ssc [m], xr [m*2048] (bf16(x),
/// read by the experts call). -4 as the rows kernel route subset (16 B: x, router, gate_inp, Q8 values, logits,
/// idx, wgt, sha, xr; 32 B: Q8 scales; 4 B: ssc).
///
/// # Safety
/// As [`laiath_qwen4moe_moe_iq4xs_route`].
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_q4k_route(
    x: *const f32, router_w_bf16: *const u16,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    shexp_gate_inp: *const f32, logits: *mut f32, idx: *mut i32, wgt: *mut f32, sha: *mut f32, ssc: *mut f32,
    xr: *mut f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_q4k_route", "f32,bf16,q8_0", "f32,i32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw_offload::laiath_qwen4moe_moe_q4k_route(
            x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, shexp_gate_inp, logits, idx, wgt, sha, ssc,
            xr, hidden, ffn, n_experts, k, m))
}

/// Offload experts of a Q4_K layer: launches 2-3 of [`laiath_qwen4moe_moe_q4k_decode_rows`] over the records
/// ([`MOE_OFFLOAD_REC_Q4K`] layout). Reads the route idx / wgt / sha / ssc / xr; writes act [m*4096], out
/// [m*2048]. -4 as [`laiath_qwen4moe_moe_iq4xs_experts`] (xr 16 B, no x).
///
/// C-NULL (task 12-16-qwen4-cpu-expert-enable WP-S1q6, this band only): a null entry `rec[t*8+j]` marks a slot
/// computed on the CPU (added afterwards by [`crate::gpu::raw_moe_cpu_combine_f32`]): it contributes 0 to row t, its
/// record is not read and `act[t*8+j]` is not written; the other slots keep their fixed j order and the shared expert
/// is unchanged, so row t equals the full table with that slot's weight set to 0. A table without null entries is
/// bit-identical to the resident kernel (unchanged contract).
///
/// # Safety
/// As [`laiath_qwen4moe_moe_iq4xs_experts`], except that an entry may be null (see C-NULL above).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_q4k_experts(
    rec: *const *const u8, sh_down_sc: *const u16, sh_down_va: *const i8,
    out: *mut f32, idx: *const i32, wgt: *const f32, act: *mut f32, sha: *const f32, ssc: *const f32,
    xr: *const f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_q4k_experts", "f32,q4_k,q5_k,q8_0", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw_offload::laiath_qwen4moe_moe_q4k_experts(
            rec, sh_down_sc, sh_down_va, out, idx, wgt, act, sha, ssc, xr, hidden, ffn, n_experts, k, m))
}

/// Offload route of a Q5_K / Q6_K layer: launch 1 of [`laiath_qwen4moe_moe_q5k_decode_rows`] for m rows. Writes
/// logits, idx, wgt, sha, ssc, xr [m*2048] (bf16(x)) and xs [m*64] (32-element sums of xr); sh_down_* are only
/// prefetched. ctr: m u32, zero at allocation, every call leaves them 0. -4 as the rows kernel route subset.
///
/// # Safety
/// As [`laiath_qwen4moe_moe_iq4xs_route`].
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_q5k_route(
    x: *const f32, router_w_bf16: *const u16,
    sh_gate_sc: *const u16, sh_gate_va: *const i8, sh_up_sc: *const u16, sh_up_va: *const i8,
    sh_down_sc: *const u16, sh_down_va: *const i8, shexp_gate_inp: *const f32,
    logits: *mut f32, idx: *mut i32, wgt: *mut f32, sha: *mut f32, ssc: *mut f32, xr: *mut f32, xs: *mut f32,
    ctr: *mut u32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_q5k_route", "f32,bf16,q8_0", "f32,i32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw_offload::laiath_qwen4moe_moe_q5k_route(
            x, router_w_bf16, sh_gate_sc, sh_gate_va, sh_up_sc, sh_up_va, sh_down_sc, sh_down_va, shexp_gate_inp,
            logits, idx, wgt, sha, ssc, xr, xs, ctr, hidden, ffn, n_experts, k, m))
}

/// Offload experts of a Q5_K / Q6_K layer: launches 2-3 of [`laiath_qwen4moe_moe_q5k_decode_rows`] over the records
/// ([`MOE_OFFLOAD_REC_Q5K`] layout). Reads the route idx / wgt / sha / ssc / xr / xs; writes act, out. -4 as
/// [`laiath_qwen4moe_moe_iq4xs_experts`] (xr, xs 16 B, no x).
///
/// # Safety
/// As [`laiath_qwen4moe_moe_iq4xs_experts`].
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_q5k_experts(
    rec: *const *const u8, sh_down_sc: *const u16, sh_down_va: *const i8,
    out: *mut f32, idx: *const i32, wgt: *const f32, act: *mut f32, sha: *const f32, ssc: *const f32,
    xr: *const f32, xs: *const f32, hidden: i32, ffn: i32, n_experts: i32, k: i32, m: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_q5k_experts", "f32,q5_k,q6_k,q8_0", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw_offload::laiath_qwen4moe_moe_q5k_experts(
            rec, sh_down_sc, sh_down_va, out, idx, wgt, act, sha, ssc, xr, xs, hidden, ffn, n_experts, k, m))
}

/// E15. qwen4moe PREFILL routed MoE of a Q5_K layer (gate/up Q5_K, down Q6_K; layers 32-39) over `m` rows in SIX
/// launches (sycl/esimd_qwen4moe_moe_q5k_prefill.cpp). Same structure and semantics as
/// [`laiath_qwen4moe_moe_kq_prefill`] (bf16 router, top-8 ties -> lowest index, a round with no logit > -inf ->
/// expert 0, softmax over the 8, deterministic per-expert grouping, slot-order sum) with Q5_K SOA gate/up (legacy qh;
/// the exact 5-bit code entered as the bf16 128 + q, per-32 d * sc and min term (dmin * m + 128 * d * sc) * xs in f32)
/// and Q6_K SOA down (the exact 6-bit code as the bf16 128 + q, one K = 16 MMA step per 16-element sub-block, d * sc
/// and the offset 160 * d * sc * (sum of the bf16 act sub-block) in f32). act is rounded to bf16 (RNE) as the down MMA
/// operand. A NaN input row gives a NaN output row; every other row is unchanged.
/// x [m, hidden] f32, router_w_bf16 [n_experts, hidden] bf16 bits (gate_inp_bf16), gate/up Q5_K SOA planes (block
/// (e * ffn + r) * hidden/256 + b: d / dmin fp16, scales 12 B, qh 32 B, qs 128 B), down Q6_K SOA planes (block
/// (e * hidden + r) * ffn/256 + b: ql 128 B, qh 64 B, scales 16 i8, d fp16), out [m, hidden] f32 (overwritten).
/// Scratch: device bytes >= [`moe_q5k_prefill_scratch_bytes`]`(m)` (no zeroing needed; one call at a time per
/// scratch). No atomics, fixed-order reductions: deterministic, and row t of `out` depends only on row t of `x`.
/// Only (hidden, ffn, n_experts, k) = [`MOE_Q5K_PREFILL_SHAPE`] and 1 <= m <= [`MOE_Q5K_PREFILL_M_MAX`]; any other
/// shape, a null pointer, a misaligned pointer (64 B: x, router_w_bf16, scratch, gate/up qh and qs, down ql and qh;
/// 16 B: out, gate/up d and dmin; 4 B: the rest) or a smaller scratch returns -4 without launching. -1/-2/-3
/// SYCL/std/foreign exception.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_moe_q5k_prefill(
    x: *const f32, router_w_bf16: *const u16,
    gate_d: *const u16, gate_dmin: *const u16, gate_scales: *const u8, gate_qh: *const u8, gate_qs: *const u8,
    up_d: *const u16, up_dmin: *const u16, up_scales: *const u8, up_qh: *const u8, up_qs: *const u8,
    down_ql: *const u8, down_qh: *const u8, down_scales: *const i8, down_d: *const u16,
    out: *mut f32, scratch: *mut u8, scratch_bytes: i64,
    m: i32, hidden: i32, ffn: i32, n_experts: i32, k: i32) -> i32 {
    traced!("laiath_qwen4moe_moe_q5k_prefill", "f32,bf16,q5_k,q6_k", "f32",
        format!("m={m} hidden={hidden} ffn={ffn} n_experts={n_experts} k={k}"),
        raw::laiath_qwen4moe_moe_q5k_prefill(
            x, router_w_bf16, gate_d, gate_dmin, gate_scales, gate_qh, gate_qs, up_d, up_dmin, up_scales, up_qh, up_qs,
            down_ql, down_qh, down_scales, down_d, out, scratch, scratch_bytes, m, hidden, ffn, n_experts, k))
}

/// Shape that `laiath_qwen4moe_moe_q5k_prefill` supports: (hidden, ffn, n_experts, k).
pub const MOE_Q5K_PREFILL_SHAPE: (usize, usize, usize, usize) = (2048, 512, 256, 8);

/// Largest row count `laiath_qwen4moe_moe_q5k_prefill` accepts (4096: one prefill chunk of up to 4K rows).
pub const MOE_Q5K_PREFILL_M_MAX: usize = 4096;

/// Device scratch bytes `laiath_qwen4moe_moe_q5k_prefill` needs for `m` rows (the kernel reuses the round-P2
/// scratch layout, so this equals [`moe_kq_prefill_scratch_bytes`]).
pub fn moe_q5k_prefill_scratch_bytes(m: usize) -> usize {
    moe_kq_prefill_scratch_bytes(m)
}
