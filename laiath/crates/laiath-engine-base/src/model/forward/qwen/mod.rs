// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Forward pass orchestration for Qwen3.5-35B-A3B.
//
// Single-request prefill: embed → 40 layers → final norm → logits.
// Each layer: RMSNorm → Attention (GDN or FA) → residual → RMSNorm → MoE → residual.

// M-RoPE (multi-axis RoPE) position-id computation for Qwen3.5/3.6-VL.
// Pure host logic (no GPU/SYCL dependency) — unconditional so it can be
// unit-tested without the `sycl` feature (Phase 3, image-support epic).
pub mod mrope;

// Opt-in router capture (s5 predictor bench); off by default, ungated module.
pub mod router_capture;

// Batched AR Err routing helpers (S3 FIX8): pure host logic, unconditional.
pub mod batched_err;

// Per-layer debug instrumentation (LAIATH_LAYER_TRACE-gated). Lifted
// out of the int4 mod into a sibling file (issue #643 follow-up).
#[cfg(feature = "sycl")]
pub mod debug;

// Layer-dispatch wrappers (gdn_forward, fa_forward, moe_forward etc.).
// Sibling phase modules call them as `super::layer_dispatch::*`.
#[cfg(feature = "sycl")]
pub mod layer_dispatch;

// Flash-MoE expert-streaming prefill (prefill_streaming_qwen).
#[cfg(feature = "sycl")]
pub mod streaming;

// Cross-phase per-thread state (DFlash extract layers, dump tag,
// MoeBf16IoGuard, moe_bf16_io_ok, GpuGdnCheckpoint).
#[cfg(feature = "sycl")]
pub mod phase_state;

// N-session batched decode (Phase 3 continuous batching path).
#[cfg(feature = "sycl")]
pub mod batched_decode;

// Single-token decode (decode_step / decode_step_fast /
// decode_step_fast_logprobs / decode_step_impl_qwen).
#[cfg(feature = "sycl")]
pub mod decode;

// MTP / speculative-decode verify (batched_verify_n_sessions_m_qwen,
// fast_batched_verify_qwen).
#[cfg(feature = "sycl")]
pub mod verify;
#[cfg(feature = "sycl")]
pub mod batched_rot;

// Prefill phases (forward_qwen / prefill / prefill_with_cache_qwen /
// prefill_from_pos_qwen).
#[cfg(feature = "sycl")]
pub mod prefill;

// Batched cold prefill of N bidirectional (Instant) sequences in one forward.
#[cfg(feature = "sycl")]
pub mod prefill_multi;

// --- int4-pure public API ---
//
// When the `int4-pure` feature is active, all public int4 forward-pass symbols
// are accessible via `model::forward::int4::*`.
#[cfg(feature = "sycl")]
pub mod int4 {
    // Shared helpers extracted to utils.rs.
    #[cfg(feature = "sycl")]
    pub(crate) use crate::model::utils::embed_lookup;
    #[cfg(feature = "sycl")]
    pub(crate) use crate::model::utils::dequant_matvec_by_dtype_raw as dequant_matvec_by_dtype;

    // ----- DFlash hidden state extraction (thread-local) + MoE bf16 I/O guard -----
    // Lifted to forward/qwen/phase_state.rs (issue #643). Re-export
    // here so existing call sites resolve unchanged.
    #[cfg(feature = "sycl")]
    pub(crate) use super::phase_state::moe_bf16_io_ok;
    #[cfg(feature = "sycl")]
    pub use super::phase_state::{
        set_dump_tag, set_extract_layers_gpu, set_extract_layers_gpu_bf16, clear_extract_layers,
    };

    // GpuGdnCheckpoint lives in forward/qwen/phase_state.rs (issue #643).
    #[cfg(feature = "sycl")]
    pub use super::phase_state::GpuGdnCheckpoint;

    // Arch-neutral plumbing types live in `crate::model::forward_result` / `crate::model::scratch`.
    // Re-export them at this `int4` scope so external callers reaching
    // `model::forward::int4::*` find them where they always have, and
    // so the in-mod `fn` bodies below resolve `ForwardResult` /
    // `ScratchBuffers` / `TokenLogprobs` / `MAX_TOP_LOGPROBS_K` without
    // a path prefix.
    #[cfg(feature = "sycl")]
    pub use crate::model::forward_result::{ForwardResult, TokenLogprobs, MAX_TOP_LOGPROBS_K};

    // int4-scoped peer-shared types live in `model::session_cache` / `model::forward_result`
    // (issue #643). Re-export them inside this `int4` scope so external
    // callers reaching `model::forward::int4::*` find them where they
    // always have, and so this module's bodies resolve them without a
    // path prefix.
    #[cfg(feature = "sycl")]
    pub use crate::model::session_cache::GpuSessionCache;
    #[cfg(feature = "sycl")]
    pub use crate::model::forward_result::{
        DecodeOpts,
        FastDecodeResult,
        BatchedDecodeResult,
        BatchedVerifyResult,
    };

    // ---------------------------------------------------------------------------
    // Helpers
    // ---------------------------------------------------------------------------

    // NOTE: moe_forward_streaming moved to layers/moe.rs as part of the
    // modular layer refactor. Call sites below use the fully qualified
    // `crate::model::layers::moe::moe_forward_streaming` path.


    // Re-export streaming phase (lifted into sibling file).
    #[cfg(feature = "sycl")]
    pub use super::streaming::prefill_streaming_qwen;

    // Re-export decode phase (lifted into sibling file).
    #[cfg(feature = "sycl")]
    pub use super::decode::{
        decode_step,
        decode_step_fast,
        decode_step_fast_ar,
        decode_step_fast_logprobs,
        decode_step_fast_logprobs_ar,
    };
    // PR-0 (peer-arch decompose, issue #643) — deprecation re-exports.
    // Allow external callers to keep using the historical unsuffixed names
    // for one release while we migrate them to the *_qwen forms.
    #[cfg(feature = "sycl")]
    pub use super::streaming::prefill_streaming_qwen as prefill_streaming;
    #[cfg(feature = "sycl")]
    pub use super::batched_decode::batched_decode_n_sessions_qwen;
    #[cfg(feature = "sycl")]
    pub use super::batched_decode::batched_decode_n_sessions_lp_qwen;
    #[cfg(feature = "sycl")]
    pub use super::batched_decode::batched_decode_n_sessions_qwen as batched_decode_n_sessions;
    #[cfg(feature = "sycl")]
    pub use super::batched_decode::batched_decode_n_sessions_lp_qwen as batched_decode_n_sessions_lp;
    #[cfg(feature = "sycl")]
    pub use super::verify::batched_verify_n_sessions_m_qwen;
    #[cfg(feature = "sycl")]
    pub use super::verify::fast_batched_verify_qwen;
    #[cfg(feature = "sycl")]
    pub use super::verify::batched_verify_n_sessions_m_qwen as batched_verify_n_sessions_m;
    #[cfg(feature = "sycl")]
    pub use super::verify::fast_batched_verify_qwen as fast_batched_verify;
    #[cfg(feature = "sycl")]
    pub use super::prefill::{forward_qwen, prefill, prefill_with_cache_qwen, prefill_from_pos_qwen};
    #[cfg(feature = "sycl")]
    pub use super::prefill::forward_qwen as forward;
    #[cfg(feature = "sycl")]
    pub use super::prefill::prefill_with_cache_qwen as prefill_with_cache;
    #[cfg(feature = "sycl")]
    pub use super::prefill::prefill_from_pos_qwen as prefill_from_pos;
    #[cfg(feature = "sycl")]
    pub use super::prefill_multi::{prefill_multi_from_pos_qwen, prefill_multi_qwen, MultiSeq, MultiSeqAt};
}
