// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Decomposed layer implementations.
//
// Each file contains the forward pass logic for one layer type,
// per architecture. After issue #643's peer-arch decompose, attention
// and MoE files are arch-suffixed peers — `_qwen` and `_gemma4`. The
// historical un-suffixed names `attention` / `moe` remain as
// deprecation re-export shims for one release.
//
// These are internal to laiath-core and called by forward.rs.

#[cfg(feature = "sycl")]
pub(crate) mod precision;
#[cfg(feature = "sycl")]
pub(crate) mod gdn;
#[cfg(feature = "sycl")]
pub(crate) mod gdn_q4e_core;
#[cfg(feature = "sycl")]
pub(crate) mod attention_qwen;
pub(crate) mod moe_qwen;

// Deprecation shims so existing `super::attention::*` / `super::moe::*`
// callsites keep compiling for one release while we migrate to the
// peer-suffixed paths. New code should use `attention_qwen` / `moe_qwen`
// directly so the asymmetry vs `attention_gemma4` / `moe_gemma4` is
// visible at the use site.
#[cfg(feature = "sycl")]
pub(crate) mod attention {
    pub(crate) use super::attention_qwen::*;
}
// Only the sycl forward paths (`forward/qwen/*.rs`) call through `layers::moe::`.
#[cfg(feature = "sycl")]
pub(crate) mod moe {
    pub(crate) use super::moe_qwen::*;
}
/// Gemma 4 always-on dense MLP — sibling component to `moe`.
/// (Gemma 4 layers run dense MLP and MoE in parallel; the dense MLP
/// is its own FFN block, not a fused shared expert.)
#[cfg(feature = "sycl")]
pub(crate) mod dense_mlp;
#[cfg(feature = "sycl")]
pub use dense_mlp::dense_ffn_fast_fired_wide;
/// Gemma 4 plain attention (no Qwen-style sigmoid gate) — sibling
/// component to `attention`. Stage B.3 fills this in; today it's a
/// stub so the `forward_gemma4` orchestrator can reference it.
#[cfg(feature = "sycl")]
pub(crate) mod attention_gemma4;
/// Gemma 4 single-token decode attention (Stage C.3). Reads/writes
/// the paged KV pool, dispatches through fa_decode_sdp_with_paging
/// with per-layer window_len.
#[cfg(feature = "sycl")]
pub(crate) mod attention_gemma4_decode;
/// Gemma 4 MoE — sibling to `moe.rs`. Distinct because Gemma's routing
/// is `softmax-then-topk-renorm + per_expert_scale fold`, the gate+up
/// experts are a single FUSED Q4_K tensor, and the down-projection is
/// Q5_1 (with a Q8_0 fallback on the last layer).
#[cfg(feature = "sycl")]
pub(crate) mod moe_gemma4;
