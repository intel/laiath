// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// FFI binding for the qwen4moe MTP verify m-row indexer group + sparse FA, schedule variant 2
// (sycl/esimd_qwen4moe_idx_attn_mrow2.cpp; task 12-05-qwen4-35b-a3b-s2-perf, round 4, fagdn track).
// KD1 (task 12-13-qwen4-dflash2-ptl): the PTL iGPU takes 1..=8 rows per call (sycl/esimd_qwen4moe_idx_attn_mrow2.cpp);
// every other device calls PR #349's exact 5-row kernel (sycl/dgpu_esimd_qwen4moe_idx_attn_mrow2.cpp, via the dGPU binding below).

#[cfg(feature = "sycl")]
mod raw {
    unsafe extern "C" {
        pub fn laiath_qwen4moe_idx_attn_mrow2(
            m: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
            idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
            fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
            pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
            scale: f32, out: *mut f32, scratch: *mut f32, ld_s: i32, ctr: *mut u32, rpt: i32, split: i32) -> i32;
    }
}

// (KD1) PR #349 c91df580d's exact kernel (sycl/dgpu_esimd_qwen4moe_idx_attn_mrow2.cpp), called
// by the wrapper below when `crate::gpu::q4m_igpu_batch_kernels()` is false (every device but the PTL iGPU).
#[cfg(feature = "sycl")]
mod raw_dgpu {
    unsafe extern "C" {
        #[link_name = "laiath_qwen4moe_idx_attn_mrow2_dgpu"]
        pub fn laiath_qwen4moe_idx_attn_mrow2(
            m: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
            idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
            fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
            pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
            scale: f32, out: *mut f32, scratch: *mut f32, ld_s: i32, ctr: *mut u32, rpt: i32, split: i32) -> i32;
    }
}

/// Shipped schedule of [`laiath_qwen4moe_idx_attn_mrow2`]: L1 rows per thread.
pub const IDX_MROW2_RPT: i32 = 4;
/// Shipped schedule of [`laiath_qwen4moe_idx_attn_mrow2`]: 1 = split-K combine as its own launch.
pub const IDX_MROW2_SPLIT: i32 = 1;

/// KD1 iGPU: device submissions of one [`laiath_qwen4moe_idx_attn_mrow2`] call on the PTL iGPU, each counted by
/// `LAIATH_COUNT_SUBMIT()` ([`crate::submit_count`]): L1 + L2 + rank select (row `pos` has n_vis <= 4096 or <=
/// top_g) + radix select (row `pos + 7` has n_vis > 4096 and > top_g) + sparse FA + combine (`split` = 1). The L3
/// launches are chosen on the window pos .. pos + 7, so the count is the same at every m in 1..=8 (C-IDX8). The
/// dGPU-copy kernel counts no submissions.
pub const fn idx_mrow2_igpu_submits(pos: usize, top_g: usize, split: i32) -> u64 {
    const LONG_NV: usize = 4096;
    let (nv0, nv7) = ((pos + 1) / 4, (pos + crate::qwen4moe::IDX_ATTN_MROW2_IGPU_MAX) / 4);
    let rank = !(nv0 > top_g && nv0 > LONG_NV);
    let radix = nv7 > top_g && nv7 > LONG_NV;
    3 + rank as u64 + radix as u64 + (split != 0) as u64
}

/// Same contract, scratch (`qwen4moe::idx_attn_mrow_scratch` / `idx_attn_mrow_ld_s`) and output bits as
/// `qwen4moe::laiath_qwen4moe_idx_attn_mrow` (row t = the AR decode entry at pos + t), with a schedule: `rpt` in
/// {2, 4, 8} L1 rows per thread (the mrow kernel: 8), `split` in {0, 1} (1: the L4 split-K combine as a separate
/// launch of one work-group per (row, head)). -4 for any other schedule value, nothing launched.
/// KD1: `m` in `1..=qwen4moe::idx_attn_mrow_cap()` (8 on the PTL iGPU in ONE call, [`idx_mrow2_igpu_submits`]
/// submissions at every m; 5 on every other device, PR #349's kernel); the scratch of
/// `qwen4moe::idx_attn_mrow_scratch` covers the cap of the running device.
///
/// # Safety
/// As `qwen4moe::laiath_qwen4moe_idx_attn_mrow`.
#[cfg(feature = "sycl")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn laiath_qwen4moe_idx_attn_mrow2(
    m: i32, x: *const f32, iq_w: *const u16, ik_w: *const u16, q_norm: *const f32, k_norm: *const f32,
    idx_pool: *mut u16, block_table: *const i32, fa_rank: i32, n_blocks: i32, page_size: i32,
    fa_q: *const f32, k_pool: *const u16, v_pool: *const u16, kv_stride: i32, pool_rows: i32,
    pos: i32, top_g: i32, n_heads: i32, n_kv: i32, hidden: i32, n_rot: i32, freq_base: f32, eps: f32,
    scale: f32, out: *mut f32, scratch: *mut f32, ld_s: i32, ctr: *mut u32, rpt: i32, split: i32) -> i32 {
    let igpu = crate::gpu::q4m_igpu_batch_kernels();
    let call = || unsafe {
        if igpu {
            raw::laiath_qwen4moe_idx_attn_mrow2(
                m, x, iq_w, ik_w, q_norm, k_norm, idx_pool, block_table, fa_rank, n_blocks, page_size,
                fa_q, k_pool, v_pool, kv_stride, pool_rows, pos, top_g, n_heads, n_kv, hidden, n_rot, freq_base, eps,
                scale, out, scratch, ld_s, ctr, rpt, split)
        } else {
            raw_dgpu::laiath_qwen4moe_idx_attn_mrow2(
                m, x, iq_w, ik_w, q_norm, k_norm, idx_pool, block_table, fa_rank, n_blocks, page_size,
                fa_q, k_pool, v_pool, kv_stride, pool_rows, pos, top_g, n_heads, n_kv, hidden, n_rot, freq_base, eps,
                scale, out, scratch, ld_s, ctr, rpt, split)
        }
    };
    if !crate::trace::enabled() {
        return call();
    }
    let t0 = crate::trace::now_ns();
    let rc = call();
    crate::trace::sync_if_enabled();
    let dur = crate::trace::now_ns() - t0;
    crate::trace::record("laiath_qwen4moe_idx_attn_mrow2", "f32,bf16,i32", "f32,bf16",
        &format!("m={m} pos={pos} top_g={top_g} n_heads={n_heads} n_kv={n_kv} rpt={rpt} split={split}"), t0, dur);
    rc
}
