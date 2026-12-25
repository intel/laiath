// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! MiniCPM5-MoE forward driver (28 full-attention layers, block 0 dense, 1-27 MoE).
//!
//! No separate decode/prefill loop: minicpm5 reuses the `forward::qwen` phases.
//! The layer loop already dispatches `LayerType::FullAttention` to `fa_forward`
//! (no GDN / hybrid state is allocated for an all-FA model) and `ffn_forward`
//! dispatches on `dense_mlp.is_some()` (block 0 dense, others MoE). The
//! minicpm5-specific attention (separate sigmoid `attn_gate`, no QK-norm, NEOX
//! rope over 128 dims) lives in `layers::attention_qwen::fa_qkv_rope_minicpm5`
//! and is selected by `FaWeights::attn_gate.is_some()`.

/// Attention geometry the shared attention path is specialised for.
pub const N_HEADS: usize = 32;
pub const N_KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
/// Rotary dims (full head, NEOX); theta 5e6 comes from the GGUF `rope.freq_base`.
pub const N_ROT: usize = 128;
