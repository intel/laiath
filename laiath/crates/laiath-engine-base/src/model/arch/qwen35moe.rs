// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen35Moe-arch peer module — PR-2 placeholder.
//!
//! The Qwen 3.5 / 3.6 MoE arch implementation today lives across several
//! flat files at the parent `model/` level and inside `model::layers`:
//!
//! - `model::forward::int4` — `forward_qwen`, `prefill_with_cache_qwen`,
//!   `prefill_from_pos_qwen`, `decode_step_impl_qwen`,
//!   `prefill_streaming_qwen`, `fast_batched_verify_qwen`,
//!   `batched_decode_n_sessions_qwen[_lp]`,
//!   `batched_verify_n_sessions_m_qwen`, `ScratchBuffers`.
//! - `model::layers::moe` — `moe_forward_qwen`,
//!   `moe_forward_streaming_qwen`,
//!   `moe_forward_prefill_group_gemm_qwen`.
//! - `model::layers::attention` — `fa_forward_qwen`,
//!   `fa_forward_kv_only_qwen`, `fa_apply_gate_and_out_qwen`.
//! - `model::mtp` — Qwen MTP forward driver, `MtpScratchBuffersQwen35Moe`.
//! - `model::weights::load_layer_impl_qwen` — Qwen GGUF loader body.
//!
//! Subsequent PRs will lift these into this module. Until then, this
//! file exists so the sibling shape vs `super::gemma4` is visible at the
//! filesystem level.
//!
//! Adding a third arch should never require editing this file.

/// Qwen35Moe-arch marker type.
///
/// Per-arch trait impls (`ArchForward`, `ArchScratch`, `ArchLoader`,
/// `ArchKvLayout` from `model::arches`) attach to this marker as PR-3..PR-10
/// migrate the corresponding dispatch surfaces. Today the impls are empty
/// because the trait surfaces themselves are empty (PR-1 stubs).
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen35MoeArch;

impl super::super::arches::ArchForward for Qwen35MoeArch {}
impl super::super::arches::ArchScratch for Qwen35MoeArch {}
impl super::super::arches::ArchLoader for Qwen35MoeArch {}
impl super::super::arches::ArchKvLayout for Qwen35MoeArch {}

/// KV-layout entry-points for the Qwen35Moe-arch — PR-10 anchor.
///
/// Qwen 3.5 / 3.6 KV layout: GDN bf16 state shadows + multi-N decode
/// scratch + verify_hidden_batch + verify_logits_batch + multi_argmax_dev,
/// all stored on `model::forward::int4::GpuSessionCache`. The full
/// per-arch session-cache split into `QwenSessionCache` /
/// `Gemma4SessionCache` lands when the `ArchKvLayout` trait method
/// signatures are filled in.
#[cfg(feature = "sycl")]
pub mod kv_layout {
    pub use crate::model::forward::int4::GpuSessionCache;
}

/// Loader entry-point for the Qwen35Moe-arch — PR-8 anchor.
///
/// Re-exports the existing `weights::load_layer_impl_qwen` body so
/// loader-side dispatch can call into it via the peer-arch path. Not yet
/// called through this path (loader-side dispatch still calls
/// `weights::load_layer_impl` directly) — kept as the peer-arch anchor
/// for when that dispatch migrates here.
#[cfg(feature = "sycl")]
pub mod loader {
    #[allow(unused_imports)]
    pub(crate) use crate::model::weights::load_layer_impl_qwen as load_layer_impl;
}

/// MTP entry-points for the Qwen35Moe-arch — PR-7 anchor.
///
/// Re-exports the Qwen MTP loader and forward-driver types so MTP
/// dispatch code can refer to them via the peer-arch path. The shared
/// MTP envelope (PrefillDone + UTF-8 + think-state + cancel +
/// finish-reason) currently lives in `laiath-engine/src/state.rs::
/// run_mtp_speculative_qwen`; lifting it into a shared
/// `engine::mtp_driver::common` is tracked separately.
#[cfg(feature = "sycl")]
pub mod mtp {
    pub use crate::model::mtp::MtpScratchBuffersQwen35Moe as MtpScratchBuffers;
}

/// Phase entry-points for the Qwen35Moe-arch — PR-6 anchor.
///
/// Each item here is a `pub use` re-export of the existing flat-file
/// `_qwen`-suffixed function. The destination is now reachable as
/// `arch::qwen35moe::phase::<name>`; the body migration in subsequent
/// PRs flips each anchor from a re-export to a real `fn` definition
/// without changing the caller signature.
#[cfg(feature = "sycl")]
pub mod phase {
    pub use crate::model::forward::int4::{
        forward_qwen as forward,
        prefill_with_cache_qwen as prefill_with_cache,
        prefill_from_pos_qwen as prefill_from_pos,
        prefill_streaming_qwen as prefill_streaming,
        fast_batched_verify_qwen as fast_batched_verify,
        batched_decode_n_sessions_qwen as batched_decode_n_sessions,
        batched_decode_n_sessions_lp_qwen as batched_decode_n_sessions_lp,
        batched_verify_n_sessions_m_qwen as batched_verify_n_sessions_m,
    };
}
