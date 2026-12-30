// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Peer-arch index for the Qwen35Moe and Gemma4 forward drivers.
//!
//! Issue #643. The two forward drivers live in sibling files:
//!
//!   model/forward_qwen.rs    <- Qwen 3.5 / 3.6 MoE forward
//!   model/forward_gemma4.rs  <- Gemma 4 26B-A4B-it forward
//!
//! This file is **not** a Qwen alias — it explicitly references BOTH
//! peers. External callers reaching `model::forward::int4::*` find the
//! Qwen entry points (`forward_qwen`, `prefill_with_cache_qwen`,
//! `prefill_from_pos_qwen`, `decode_step` / `_fast` / `_fast_logprobs`,
//! `prefill_streaming_qwen`, `fast_batched_verify_qwen`,
//! `batched_decode_n_sessions_qwen[_lp]`,
//! `batched_verify_n_sessions_m_qwen`, plus the historical un-suffixed
//! deprecation aliases like `prefill`, `prefill_with_cache`, `forward`,
//! `prefill_streaming`, etc.) **and** the Gemma 4 entry points
//! (`forward_gemma4_prefill`, `prefill_with_cache_gemma4`,
//! `prefill_from_pos_gemma4`, `decode_step_gemma4`) at the same level.
//!
//! Adding a third architecture should be: register it on `ModelArch`,
//! create `model/forward_<name>.rs`, and add a single named-import
//! block here for its phase entry points. No edits to `forward_qwen` or
//! `forward_gemma4`.
//!
//! Arch-neutral plumbing types live in dedicated sibling modules; the
//! canonical caller-facing path is `model::forward::*` (re-exported
//! here). Neither peer file owns the shared surface anymore.
//!
//! - `model::forward_result` / `model::scratch` — `ForwardResult`, `ScratchBuffers` + impl,
//!   `MAX_TOP_LOGPROBS_K`, `TokenLogprobs`.
//! - `model::session_cache` / `model::forward_result` — `GpuSessionCache` + impl,
//!   `DecodeOpts`, `FastDecodeResult`, `BatchedDecodeResult`,
//!   `BatchedVerifyResult`.

/// Qwen 3.5 / 3.6 MoE forward driver — peer of `gemma4`. Lifted
/// from the single-file `forward_qwen.rs` into the per-arch tree
/// (issue #643 audit follow-up).
///
/// Declared unconditionally (not `#[cfg(feature = "sycl")]`): the sycl-
/// dependent phase submodules (`prefill`, `decode`, `batched_decode`,
/// `verify`, `streaming`, `debug`, `layer_dispatch`, `phase_state`,
/// `int4`) are individually `#[cfg(feature = "sycl")]`-gated inside
/// `forward/qwen/mod.rs`; `qwen::mrope` is pure host logic and needs to
/// be reachable (and unit-testable) without the sycl toolchain (Phase 3,
/// image-support epic).
pub mod qwen;

/// MiniCPM5-MoE: reuses the `qwen` phases; geometry constants and docs only.
pub mod minicpm5;

/// Gemma 4 forward driver — peer of `qwen`. Lifted from the
/// single-file `forward_gemma4.rs` into a per-phase sibling tree
/// (issue #643 follow-up).
#[cfg(feature = "sycl")]
pub mod gemma4;

/// Qwen3.8 Flash-Next (qwen4exp) decode forward: hyper-connections, PLE, GDN/MoE reuse.
#[cfg(feature = "sycl")]
pub mod qwen4exp;

/// qwen4exp FA layer with the lightning indexer + sparse FA (decode step).
#[cfg(feature = "sycl")]
pub mod qwen4exp_attn;
#[cfg(feature = "sycl")]
pub mod qwen4exp_rows;

/// qwen4exp decode MoE arm: host top-10 over 512, K2/K1 from the tiered pool, sigmoid shared expert.
#[cfg(feature = "sycl")]
pub mod qwen4exp_moe;
/// qwen4exp MTP draft forward (head block at Flash-Next dims, C-DRAFT).
#[cfg(feature = "sycl")]
pub mod qwen4exp_mtp;
#[cfg(feature = "sycl")]
pub mod qwen4exp_prefill;
#[cfg(all(test, feature = "sycl"))]
mod qwen4exp_quality_tests;
/// qwen4exp M-row verify, GDN rows and the reject-rollback snapshot (S1q2b).
#[cfg(feature = "sycl")]
pub mod qwen4exp_verify;

/// Qwen4-35B-A3B (`ModelArch::Qwen4Moe`) decode forward: a separate copy-and-adapt of the qwen4exp path (C-SEP).
#[cfg(feature = "sycl")]
pub mod qwen4moe;

/// qwen4moe per-layer hidden-state dump (`LAIATH_DUMP_HIDDEN`, multicard C-DUMP); host-testable, device copy under sycl.
pub mod qwen4moe_dump;

/// qwen4moe FA layer with the lightning indexer + sparse FA at GQA 8 (decode step).
#[cfg(feature = "sycl")]
pub mod qwen4moe_attn;

/// qwen4moe GDN decode (m = 1, f32) with the four input projections fused into one launch.
#[cfg(feature = "sycl")]
pub mod qwen4moe_gdn;

/// qwen4moe decode MoE adapter: K-quant layers through the shared route, IQ4_XS layers through KD1 E1.
#[cfg(feature = "sycl")]
pub mod qwen4moe_moe;

/// qwen4moe MoE expert-offload arm (decode m = 1 and MTP verify rows): KD1 route -> host pool fetch -> KD1 experts.
#[cfg(feature = "sycl")]
pub mod qwen4moe_moe_offload;

/// qwen4moe MoE expert-offload prefill: whole-layer staging from the store into one reusable device image.
#[cfg(feature = "sycl")]
pub mod qwen4moe_moe_stage;

/// qwen4moe MTP draft forward (block 40, `m <= 64` rows, MTP KV by position).
#[cfg(feature = "sycl")]
pub mod qwen4moe_mtp;

/// qwen4moe MTP draft attention in m-row launches (`LAIATH_Q4M_MTP_BATCHED2`).
#[cfg(feature = "sycl")]
pub mod qwen4moe_mtp_attn;

/// qwen4moe MTP draft LM head through the m-row lm_head kernel (m = 1).
#[cfg(feature = "sycl")]
pub mod qwen4moe_draft_head;

/// qwen4moe prefill: the decode body batched over prompt chunks (chunk-major, resident weights).
#[cfg(feature = "sycl")]
pub mod qwen4moe_prefill;

/// qwen4moe N-row batched host (concurrent decode: N sessions x M rows through one body; AR wrapper M = 1).
#[cfg(feature = "sycl")]
pub mod qwen4moe_batched;

/// qwen4moe M-token verify forward (MTP spec decode): the prefill body over M <= 5 rows, head on every row.
#[cfg(feature = "sycl")]
pub mod qwen4moe_verify;

/// qwen4moe strict batched-verify rule, counters and totals line (R18; no device code, builds without sycl).
pub mod qwen4moe_verify_rule;

/// qwen4moe batched (M sessions x N rows) verify / draft forward (WP-S1q3).
#[cfg(feature = "sycl")]
pub mod qwen4moe_batch;

/// qwen4moe batched round: per-round session pointer bundle and row descriptors (WP-S1q4).
#[cfg(feature = "sycl")]
pub mod qwen4moe_batch_state;

/// qwen4moe batched MTP draft (WP-S1q5).
#[cfg(feature = "sycl")]
pub mod qwen4moe_mtp_batch;

/// qwen4moe batch forward tests (WP-S1q9).
#[cfg(all(test, feature = "sycl"))]
mod qwen4moe_batch_tests;

/// Llama-arch (dense, all full attention; MiniCPM5-2B) forward driver —
/// peer of `gemma4`. Declared unconditionally: the op schedule in
/// `llama::layer` is host logic and unit-testable without the sycl
/// toolchain; the GPU parts are `sycl`-gated inside.
pub mod llama;

/// muse-glimmer-arch (sliding window + NoPE global attention) forward driver —
/// peer of `llama`. Declared unconditionally: the op schedule in
/// `muse_glimmer::layer` is host logic; GPU parts are `sycl`-gated inside.
pub mod muse_glimmer;

#[cfg(feature = "sycl")]
pub use crate::model::forward_result::{
    ForwardResult,
    TokenLogprobs,
    MAX_TOP_LOGPROBS_K,
};
#[cfg(feature = "sycl")]
pub use crate::model::scratch::ScratchBuffers;

// In-crate re-export of utils helpers under the historical
// `super::super::forward::*` path used by `model::layers::*`. Keeping
// these here keeps the layers files unchanged while the helpers
// physically live in `utils`.
#[cfg(feature = "sycl")]
pub(crate) use crate::model::utils::{
    quant_matvec, quant_matvec_batched, save_npy,
};

/// Peer-arch dispatcher entry points.
///
/// Surfaces both peers' phase functions so `model::forward::int4::*`
/// resolves to whichever arch the caller addresses by name. Glob from
/// `forward_qwen::int4::*` covers the Qwen surface plus the
/// arch-neutral types `GpuSessionCache`, `DecodeOpts`, `FastDecodeResult`,
/// `BatchedDecodeResult`, `BatchedVerifyResult`, `GpuGdnCheckpoint`,
/// the historical deprecation aliases, and the debug helpers
/// (`set_dump_tag`, `set_extract_layers_gpu`, `clear_extract_layers`).
/// The named import from `forward_gemma4` covers the four Gemma 4
/// phase entry points; the file's own `gemma4_layer_forward[_with_idx]`
/// helpers are also re-exported via the crate-public path
/// `model::forward_gemma4`.
#[cfg(feature = "sycl")]
pub mod int4 {
    pub use crate::model::forward::qwen::int4::*;
    pub use crate::model::forward::gemma4::{
        forward_gemma4_prefill,
        prefill_with_cache_gemma4,
        prefill_from_pos_gemma4,
        decode_step_gemma4,
        verify_seq_gemma4,
        verify_seq_gemma4_rows,
        VerifyRowsOut,
        VerifyRowsWant,
        batched_verify_n_sessions_m_gemma4,
        batched_verify_n_sessions_m_gemma4_rows,
        batched_decode_n_sessions_gemma4,
        batched_verify_n_m_gemma4,
    };
    pub use crate::model::forward::llama::{
        forward_llama_prefill,
        prefill_with_cache_llama,
        prefill_from_pos_llama,
    };
}
