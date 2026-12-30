// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! muse-glimmer-arch (sliding-window + NoPE global attention, sigmoid gate,
//! sandwich norms) forward driver.
//!
//! Peer of `forward/llama`: the dispatch points return into this module when
//! the weights are muse-glimmer; the Qwen hot path is untouched.
//!
//! - `layer.rs` - one layer: op order (`schedule_layer`, CPU-testable) and, under
//!                `sycl`, its GPU op table.
//! - `decode.rs` - single-token decode driver (`sycl`) and the logits head
//!                (scale, then softcap).
//! - `verify.rs` - m-row speculative verify forward (`sycl`): per-row argmax or the logits rows.

pub mod decode;
pub mod layer;
#[cfg(feature = "sycl")]
pub mod prefill;
#[cfg(feature = "sycl")]
pub mod verify;

#[cfg(feature = "sycl")]
pub use prefill::{forward_muse_glimmer_prefill, prefill_from_pos_muse_glimmer, prefill_with_cache_muse_glimmer};
pub use layer::{mg_verify_uses_dpas, MgVerifyDeclined, MgVerifyOpts};
#[cfg(feature = "sycl")]
pub use verify::{verify_muse_glimmer, verify_muse_glimmer_logits};

/// Capability error for the entry points muse-glimmer does not serve
/// (batched decode, MTP, the Qwen verify entries): never falls through to the Qwen path.
pub fn muse_glimmer_capability_error(entry: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "{entry}: unsupported for arch muse-glimmer (single session, no MTP, no batched decode; verify is `verify_muse_glimmer`)"
    )
}
