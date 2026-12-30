// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 forward driver.
//!
//! Issue #643 audit follow-up. Lifted from the single-file
//! `forward_gemma4.rs` (1665 lines) into a per-phase sibling tree:
//!
//! - `layer.rs`   — `gemma4_layer_forward[_with_idx]`,
//!                  `gemma4_layer_decode`, `gemma4_layer_paged`
//! - `prefill.rs` — `forward_gemma4_prefill`,
//!                  `prefill_with_cache_gemma4`,
//!                  `prefill_from_pos_gemma4`
//! - `decode.rs`  — `decode_step_gemma4`
//!
//! Per-layer pipeline diagram (preserved from original
//! forward_gemma4.rs):
//!
//! ```text
//!   residual = x
//!   x = attn_norm(residual)
//!   x = gemma4_attn_forward_with_idx(x)  # plain Q/K/V/O, NO sigmoid gate
//!   x = post_attention_norm(x)
//!   x = x + residual                       # ATTN RESIDUAL
//!   residual = x
//!
//!   x_mlp = ffn_norm(residual)
//!   x_mlp = dense_mlp_forward(x_mlp)       # GeGLU, intermediate=2112
//!
//!   if enable_moe_block:
//!       x_mlp = post_ffw_norm_1(x_mlp)
//!       router_logits = router(residual)   # RMSNorm-no-weight + 1/√h + per-dim scale + F32 proj
//!       x_moe = pre_ffw_norm_2(residual)
//!       x_moe = moe_forward_gemma4(x_moe, router_logits)
//!                                          # softmax-then-topk-renorm + per_expert_scale
//!       x_moe = post_ffw_norm_2(x_moe)
//!       x = x_mlp + x_moe                  # PARALLEL MERGE
//!   else:
//!       x = x_mlp
//!
//!   x = post_ffw_norm(x)
//!   x = x + residual                       # FFN RESIDUAL
//!   x = x * layer_scalar                   # PER-LAYER SCALAR
//! ```

#![cfg(feature = "sycl")]

pub mod layer;
pub mod prefill;
pub mod decode;
pub mod verify;
pub mod batched_decode;
pub(crate) mod rows;

// Flat re-exports preserve the legacy `crate::model::forward_gemma4::<fn>`
// call paths used by forward_qwen.rs's dispatch shims and by forward.rs's
// peer-arch index — no caller-side path edits needed.
pub use layer::{
    gemma4_layer_forward,
    gemma4_layer_forward_with_idx,
    gemma4_layer_decode,
    gemma4_layer_paged,
    gemma4_attn_paged_chunk,
    gemma4_mlp_moe_fullseq,
};
pub use prefill::{
    forward_gemma4_prefill,
    prefill_with_cache_gemma4,
    prefill_from_pos_gemma4,
    prefill_fullseq_moe_gemma4,
};
pub use decode::decode_step_gemma4;
pub use verify::{verify_seq_gemma4, batched_verify_n_sessions_m_gemma4};
pub use verify::{verify_seq_gemma4_rows, batched_verify_n_sessions_m_gemma4_rows, VerifyRowsOut, VerifyRowsWant};
pub use batched_decode::{batched_decode_n_sessions_gemma4, batched_verify_n_m_gemma4};

/// oneDNN dense-projection primitive cache in
/// `prefill_gemm_quant.cpp::pgq_get_or_build` is keyed on the GEMM's M
/// (== the chunk's token count). Gemma 4's chunked prefill FINAL chunk's
/// M is `N mod prefill_chunk_size` for an N-token prompt — a value that
/// essentially never repeats across different prompts — so every
/// request's remainder chunk forces a primitive-descriptor rebuild burst
/// (~253 ms measured GPU-idle bubble).
///
/// Rounding M up to the nearest multiple of `PREFILL_M_BUCKET` collapses
/// the space of M values a given prompt-length distribution produces down
/// to a small, bounded set, so the primitive cache actually hits across
/// requests.
const PREFILL_M_BUCKET: usize = 256;

/// Returns whether Gemma 4 prefill dense-projection M-bucketing is
/// enabled. Default ON; set `LAIATH_GEMMA4_PREFILL_M_BUCKET=0` to
/// disable (falls back to today's unbucketed behavior).
pub(crate) fn gemma4_prefill_m_bucket_enabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("LAIATH_GEMMA4_PREFILL_M_BUCKET")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .unwrap_or(true)
    })
}

/// Returns whether the Lever C Increment 0 full-sequence MoE/dense-MLP
/// prefill entry (`prefill_fullseq_moe_gemma4`) is enabled. Default OFF;
/// set `LAIATH_GEMMA4_FULLSEQ_MOE=1` to opt in. `lib.rs` reads this same
/// env var to widen the scheduler's outer prefill chunk to `max_ctx` for
/// Gemma 4 so a cold prompt reaches `prefill_with_cache_qwen`'s dispatch
/// as a single chunk (the precondition this entry requires).
pub(crate) fn gemma4_fullseq_moe_enabled() -> bool {
    static CACHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("LAIATH_GEMMA4_FULLSEQ_MOE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

/// The effective `prefill_chunk_size` for Gemma 4 — mirrors the
/// resolution order used elsewhere for this arch (`LAIATH_PREFILL_CHUNK_SIZE`
/// env override, else the Gemma 4 arch default of 2048; see
/// `laiath_model::arches::default_prefill_chunk_size("gemma4")`).
fn effective_prefill_chunk_size() -> usize {
    std::env::var("LAIATH_PREFILL_CHUNK_SIZE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(2048)
}

/// Round a Gemma 4 prefill dense-projection GEMM's M (`m`) up to the next
/// multiple of `PREFILL_M_BUCKET` (256), clamped so it never exceeds the
/// effective `prefill_chunk_size` (a full chunk's M, e.g. 2048, stays
/// exactly itself — 2048 is already a multiple of 256, but the clamp is
/// explicit so a future non-256-aligned chunk size can't overshoot).
///
/// Only applied for `m > 64` — at or below that the oneDNN bf16in/f32in
/// gate in `utils.rs` already takes a different (unaffected) dispatch
/// path. Returns `m` unchanged when bucketing is disabled
/// (`LAIATH_GEMMA4_PREFILL_M_BUCKET=0`) or `m <= 64`.
pub(crate) fn prefill_dense_m_bucket(m: usize) -> usize {
    // Inside a Gemma 4 batched verify / draft (G4BatchScope) no oneDNN arm runs
    // and the scratch holds exactly the batch's own rows: no bucketing.
    if m <= 64 || !gemma4_prefill_m_bucket_enabled() || crate::model::utils::in_g4_batch_scope() {
        return m;
    }
    let bucketed = m.div_ceil(PREFILL_M_BUCKET) * PREFILL_M_BUCKET;
    bucketed.min(effective_prefill_chunk_size().max(m))
}

#[cfg(test)]
mod m_bucket_tests {
    use super::prefill_dense_m_bucket;
    use crate::model::utils::G4BatchScope;

    /// Inside a Gemma 4 batched verify / draft the dense dispatch row count is the
    /// batch's own row count: the verify scratch holds exactly those rows.
    #[test]
    fn no_bucketing_inside_g4_batch_scope() {
        for m in [1usize, 12, 64, 65, 300, 1000] {
            assert!(prefill_dense_m_bucket(m) >= m);
            let _g4 = G4BatchScope::enter(true);
            assert_eq!(prefill_dense_m_bucket(m), m, "m={m}");
        }
    }
}
