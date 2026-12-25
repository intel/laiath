// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma4-arch peer module — PR-2 placeholder.
//!
//! The Gemma 4 26B-A4B-it arch implementation today lives across several
//! flat files at the parent `model/` level and inside `model::layers`:
//!
//! - `model::forward_gemma4` — `gemma4_layer_forward[_with_idx]`.
//! - `model::forward::int4` — `forward_gemma4_prefill`,
//!   `prefill_with_cache_gemma4`, `prefill_from_pos_gemma4`,
//!   `decode_step_gemma4` (Gemma-suffixed siblings of the Qwen
//!   prefill/decode entry points).
//! - `model::layers::attention_gemma4` — `gemma4_attn_forward_with_idx`.
//! - `model::layers::attention_gemma4_decode` — paged-decode dispatch.
//! - `model::layers::moe_gemma4` — `moe_forward_gemma4`.
//! - `model::mtp_gemma4` — Gemma 4 MTP loader (Gemma4Assistant arch).
//! - `model::drafts::gemma4_mtp` — Gemma 4 MTP forward driver,
//!   `MtpScratchBuffersGemma4`.
//! - `model::weights::load_layer_impl_gemma4` — Gemma GGUF loader body.
//!
//! Subsequent PRs will lift these into this module. Until then, this
//! file exists so the sibling shape vs `super::qwen35moe` is visible at
//! the filesystem level.
//!
//! Adding a third arch should never require editing this file.

/// Gemma4-arch marker type.
///
/// Per-arch trait impls (`ArchForward`, `ArchScratch`, `ArchLoader`,
/// `ArchKvLayout` from `model::arches`) attach to this marker as PR-3..PR-10
/// migrate the corresponding dispatch surfaces. Today the impls are empty
/// because the trait surfaces themselves are empty (PR-1 stubs).
#[derive(Debug, Clone, Copy, Default)]
pub struct Gemma4Arch;

impl super::super::arches::ArchForward for Gemma4Arch {}
impl super::super::arches::ArchScratch for Gemma4Arch {}
impl super::super::arches::ArchLoader for Gemma4Arch {}
impl super::super::arches::ArchKvLayout for Gemma4Arch {}

/// KV-layout entry-points for the Gemma4-arch — PR-10 anchor.
///
/// Gemma 4 KV layout: FA HD=512 paged backing (line 5) + per-layer KV
/// strides (heterogeneous SWA HD=256 vs FA HD=512) + Gemma 4 batched
/// MoE scratch. Today these live on the same shared
/// `model::forward::int4::GpuSessionCache` via gemma4-prefixed
/// `Option<>` fields. The full per-arch session-cache split lands when
/// the `ArchKvLayout` trait method signatures are filled in.
#[cfg(feature = "sycl")]
pub mod kv_layout {
    pub use crate::model::forward::int4::GpuSessionCache;
}

/// Loader entry-point for the Gemma4-arch — PR-8 anchor.
///
/// Re-exports the existing `weights::load_layer_impl_gemma4` body so
/// loader-side dispatch can call into it via the peer-arch path. Not yet
/// called through this path (loader-side dispatch still calls
/// `weights::load_layer_impl` directly) — kept as the peer-arch anchor
/// for when that dispatch migrates here.
#[cfg(feature = "sycl")]
pub mod loader {
    #[allow(unused_imports)]
    pub(crate) use crate::model::weights::load_layer_impl_gemma4 as load_layer_impl;
}

/// MTP entry-points for the Gemma4-arch — PR-7 anchor.
///
/// Re-exports the Gemma 4 MTP scratch-buffer type so MTP dispatch code
/// can refer to it via the peer-arch path. The shared MTP envelope is
/// in `laiath-engine/src/state.rs::run_mtp_speculative_gemma4`; lifting
/// it into a shared `engine::mtp_driver::common` is tracked separately.
#[cfg(feature = "sycl")]
pub mod mtp {
    pub use crate::model::drafts::gemma4_mtp::MtpScratchBuffersGemma4 as MtpScratchBuffers;
}

/// Phase entry-points for the Gemma4-arch — PR-6 anchor.
///
/// Each item here is a `pub use` re-export of the existing flat-file
/// gemma4-suffixed function. The destination is now reachable as
/// `arch::gemma4::phase::<name>`; the body migration in subsequent PRs
/// flips each anchor from a re-export to a real `fn` definition
/// without changing the caller signature.
#[cfg(feature = "sycl")]
pub mod phase {
    pub use crate::model::forward::int4::{
        forward_gemma4_prefill as forward,
        prefill_with_cache_gemma4 as prefill_with_cache,
        prefill_from_pos_gemma4 as prefill_from_pos,
        decode_step_gemma4 as decode_step,
    };
}
