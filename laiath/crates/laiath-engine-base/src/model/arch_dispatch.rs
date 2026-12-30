// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Per-arch dispatch predicate.
//!
//! Issue #643. Centralises the four `if weights.config.is_gemma4()`
//! call-sites that historically inlined the predicate at the top of
//! every Qwen entry point in `forward_qwen.rs::int4`. By routing them
//! through one wrapper here:
//!
//! - The predicate's call-sites become greppable from one place.
//! - Adding a third arch (e.g. Llama 4) is a typed `match` here, not
//!   a fan-out edit across `forward_qwen.rs` lines 394 / 774 / 1719 /
//!   5940.
//!
//! No behavior change — this is a one-line wrapper. Keeping it small
//! on purpose: a typed trait-based dispatcher is the speculative
//! "flexibility" we explicitly avoid (CLAUDE.md §2 simplicity-first).

#[cfg(feature = "sycl")]
use crate::model::weights::ModelWeights;

/// Whether the active model is the Gemma 4 family.
///
/// Caller idiom (in `forward_qwen.rs::int4`):
/// ```ignore
/// if crate::model::arch_dispatch::is_gemma4(weights) {
///     return crate::model::forward_gemma4::<phase>(...);
/// }
/// ```
#[cfg(feature = "sycl")]
#[inline]
pub(crate) fn is_gemma4(weights: &ModelWeights) -> bool {
    weights.config.is_gemma4()
}

/// Whether the active model is MiniCPM5 (`general.architecture == "minicpm5"`).
/// WP3a/WP3b forward and router branches route through this predicate.
#[cfg(feature = "sycl")]
#[inline]
#[allow(dead_code)]
pub(crate) fn is_minicpm5(weights: &ModelWeights) -> bool {
    weights.config.arch_tag() == crate::model::config::ModelArch::MiniCpm5
}

/// Whether the active model is Qwen3.8 Flash-Next (`general.architecture == "qwen4exp"`).
#[cfg(feature = "sycl")]
#[inline]
pub(crate) fn is_qwen4exp(weights: &ModelWeights) -> bool {
    weights.config.arch_tag() == crate::model::config::ModelArch::Qwen4Exp
}

/// Whether the active model is Qwen4-35B-A3B (`qwen4exp` + fused GDN role tensors).
#[cfg(feature = "sycl")]
#[inline]
#[allow(dead_code)]
pub(crate) fn is_qwen4moe(weights: &ModelWeights) -> bool {
    weights.config.arch_tag() == crate::model::config::ModelArch::Qwen4Moe
}

/// Whether the active model is the dense all-full-attention Llama family.
#[cfg(feature = "sycl")]
#[inline]
#[allow(dead_code)]
pub(crate) fn is_llama(weights: &ModelWeights) -> bool {
    weights.config.is_llama()
}

/// Whether the active model is Inkling-2 (`general.architecture == "inkling2_loop"`).
#[cfg(feature = "sycl")]
#[inline]
pub(crate) fn is_inkling2_loop(weights: &ModelWeights) -> bool {
    weights.config.is_inkling2_loop()
}

/// Whether the active model is Muse-Glimmer (`general.architecture == "muse-glimmer"`).
#[cfg(feature = "sycl")]
#[inline]
#[allow(dead_code)]
pub(crate) fn is_muse_glimmer(weights: &ModelWeights) -> bool {
    weights.config.is_muse_glimmer()
}
