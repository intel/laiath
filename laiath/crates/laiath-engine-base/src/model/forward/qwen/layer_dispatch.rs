// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Layer-dispatch wrappers for Qwen prefill/decode/verify.
//!
//! Issue #643. Thin pass-through fns that consume Qwen-shape
//! ScratchBuffers and delegate to the per-layer kernels in
//! `model::layers::{gdn, attention_qwen, moe_qwen}`. Lifted out of
//! the int4 mod into a sibling file so that phase modules
//! (prefill / decode / verify / streaming / batched_decode) can call
//! these wrappers as `super::layer_dispatch::*`.

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceView, GpuDevice};
use crate::model::weights::{ModelWeights, GdnWeights, FaWeights, MoeWeights, LayerWeights};
use crate::model::scratch::ScratchBuffers;
use super::int4::moe_bf16_io_ok;

// ---------------------------------------------------------------------------
// GDN (Gated DeltaNet) attention forward
// ---------------------------------------------------------------------------

/// GDN forward pass for one layer.
///
/// Data flow (from reference_data_gdn tensor shapes):
///   hidden [seq, 2048]
///   ├── dequant(attn_qkv) → qkv [seq, 8192]
///   │   └── transpose → [8192, seq] → conv1d → SiLU → transpose → split Q/K/V → expand heads
///   ├── dequant(ssm_alpha) → alpha [seq, 32] → gate = -softplus(ssm_a) * softplus(alpha + dt_bias)
///   ├── dequant(ssm_beta) → beta [seq, 32] → sigmoid
///   └── dequant(attn_gate) → z [seq, 4096]
///   → gated_delta_net(Q, K, V, gate, beta, state) → out [seq, 32, 128]
///   → RMSNorm(ssm_norm) → SiLU(z) * norm_out → dequant(ssm_out) → [seq, 2048]
/// `conv_state`: if Some, a mutable reference to [qkv_dim, kernel_size-1] in channels-first layout.
/// On entry: the last (kernel_size-1) tokens' QKV projection output from previous steps.
/// On exit: updated with the latest (kernel_size-1) tokens from this call.
/// Pass None for the initial forward() pass where conv1d processes the full sequence.
#[cfg(feature = "sycl")]
pub fn gdn_forward(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    _gpu: &GpuDevice,
    layer_idx: usize,
    conv_state: Option<&mut [f32]>,
    gpu_resident_state: bool,
    use_conv_history: bool,
    // See `layers::gdn::gdn_forward`'s doc comment: true iff the caller
    // just synced buf.scratch -> buf.scratch_bf16 for this call's normed
    // input (liveness, not mere allocation).
    scratch_bf16_live: bool,
) -> Result<(), anyhow::Error> {
    crate::model::layers::gdn::gdn_forward(gdn, weights, buf, seq_len, _gpu, layer_idx, conv_state, gpu_resident_state, use_conv_history, /*skip_attn_out_f32_sync=*/ false, scratch_bf16_live)
}

// ---------------------------------------------------------------------------
// FA (Full Attention) forward
// ---------------------------------------------------------------------------

/// Full Attention forward pass for one layer.
///
/// Data flow:
///   hidden [seq, 2048]
///   ├── dequant(attn_q) → q_gate [seq, 8192] (interleaved [Q(256), Gate(256)] × 16 heads)
///   │   └── split → Q [seq, 16, 256], gate [seq, 16, 256]
///   │   └── RMSNorm Q per-head with attn_q_norm, RoPE
///   ├── dequant(attn_k) → K [seq, 2, 256] → RMSNorm, RoPE
///   └── dequant(attn_v) → V [seq, 2, 256]
///   → GQA attention → sigmoid(gate) * output → dequant(attn_output) → [seq, 2048]
#[cfg(feature = "sycl")]
#[cfg(feature = "sycl")]
pub(crate) fn fa_forward(
    fa: &FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    layer_idx: usize,
) -> Result<(), anyhow::Error> {
    crate::model::layers::attention::fa_forward_qwen(fa, weights, buf, seq_len, gpu, layer_idx, None, None)
}

// ---------------------------------------------------------------------------
// FA helpers: compute Q/K/V only, and gate+output projection separately.
// Used by decode_step to interleave KV cache append with attention.
// ---------------------------------------------------------------------------

/// Compute Q, K, V (and gate) for `seq_len` tokens.
/// Populates buf.fa_q (Q after norm+RoPE), buf.fa_k (K after norm+RoPE),
/// buf.fa_v (V), buf.fa_gate (split gate).
/// Does NOT run attention.
/// Requires buf.scratch = normed hidden state (from attn_norm).
/// Requires buf.positions = position IDs for this token range.
#[cfg(feature = "sycl")]
#[cfg(feature = "sycl")]
pub fn fa_forward_kv_only(
    fa: &FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
) -> Result<(), anyhow::Error> {
    crate::model::layers::attention::fa_forward_kv_only_qwen(fa, weights, buf, seq_len, gpu)
}

/// Apply gate and output projection after attention.
/// Input:  buf.fa_out (attention output [seq_len, n_heads, head_dim])
///         buf.fa_gate (from fa_forward_kv_only)
/// Output: buf.attn_out [seq_len, hidden] and/or buf.attn_out_bf16.
/// Returns `true` when the Tier A K-quant bf16io fast path fired and
/// `attn_out_bf16` is authoritative (caller may skip `sync_to_bf16`).
#[cfg(feature = "sycl")]
#[cfg(feature = "sycl")]
pub fn fa_apply_gate_and_out(
    fa: &FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    propagate_to_f32: bool,
) -> Result<bool, anyhow::Error> {
    crate::model::layers::attention::fa_apply_gate_and_out_qwen(fa, weights, buf, seq_len, gpu, propagate_to_f32)
}

// ---------------------------------------------------------------------------
// MoE (Mixture of Experts) forward
// ---------------------------------------------------------------------------

/// MoE forward pass for one layer -- fully GPU-resident.
///
/// Thin wrapper: delegates to `layers::moe::moe_forward`, passing the
/// thread-local `moe_bf16_io_ok()` flag as a parameter.
#[cfg(feature = "sycl")]
pub(crate) fn moe_forward(
    moe: &MoeWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    layer_idx: usize,
) -> Result<(), anyhow::Error> {
    crate::model::layers::moe::moe_forward_qwen(moe, weights, buf, seq_len, gpu, moe_bf16_io_ok(), layer_idx)
}

// ---------------------------------------------------------------------------
// FFN dispatch: dense (Qwen3.8-27B-Dense, ADR-007) vs MoE
// ---------------------------------------------------------------------------

/// FFN forward pass for one layer — dispatches on `layer.dense_mlp.is_some()`.
///
/// Qwen35Dense layers have no MoE block at all (`layer.moe` is populated with
/// empty/placeholder views per ADR-007 §4.4), so the dense branch must be
/// checked first; `Qwen35Moe`'s `layer.dense_mlp` is `None` and falls through
/// to the existing MoE path unchanged.
///
/// Gemma 4 ALSO populates `dense_mlp` (its parallel dense-MLP branch), but it
/// never reaches this function: the Qwen phase entry points divert it to
/// `forward/gemma4/*` up front (`arch_dispatch::is_gemma4` at `prefill.rs:47`,
/// `:340`, `:1475`, `decode.rs:155`) and the batched/verify/streaming phases
/// have their own `forward/gemma4/{batched_decode,verify}.rs` bodies. If a
/// future Gemma 4 path is ever routed through here, this predicate must be
/// narrowed to `arch_tag() == Qwen35Dense` — Gemma 4's `dense_mlp_forward`
/// writes `buf.shared_down`, not the `buf.moe_accum` this call site expects.
#[cfg(feature = "sycl")]
pub(crate) fn ffn_forward(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    layer_idx: usize,
) -> Result<(), anyhow::Error> {
    // The dense FFN writes f32 only: clear a bf16-out flag left by an earlier MoE call.
    super::phase_state::set_moe_bf16_out_ran(false);
    if layer.dense_mlp.is_some() {
        crate::model::layers::dense_mlp::dense_mlp_forward(layer, weights, buf, seq_len, gpu, Some(layer_idx))
    } else {
        moe_forward(&layer.moe, weights, buf, seq_len, gpu, layer_idx)
    }
}

#[cfg(feature = "sycl")]
pub(crate) fn gdn_forward_batched_decode(
    gdn: &GdnWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
    _gpu: &GpuDevice,
    _layer_idx: usize,
    pertok_snapshots: Option<(Option<*mut u16>, *mut u16)>,
    state_pertok_f32: Option<*mut f32>,
    replay_io: Option<&crate::model::layers::gdn::GdnReplayIo>,
    propagate_to_f32: bool,
) -> Result<(), anyhow::Error> {
    crate::model::layers::gdn::gdn_forward_batched_decode(gdn, weights, buf, m, _gpu, _layer_idx, pertok_snapshots, state_pertok_f32, replay_io, propagate_to_f32)
}


#[cfg(feature = "sycl")]
pub(crate) fn fa_forward_kv_only_batched(
    fa: &FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
    _gpu: &GpuDevice,
) -> Result<(), anyhow::Error> {
    crate::model::layers::attention::fa_forward_kv_only_batched(fa, weights, buf, m, _gpu)
}


// ---------------------------------------------------------------------------
// F4c: multi-card reach (plan 18.16). Visibility-only accessors; none sets a flag true.
// ---------------------------------------------------------------------------

/// Multi-card entry (F4c, plan 18.16): reset both FA bf16 thread-local flags to false.
pub fn reset_fa_bf16_flags() {
    crate::model::layers::attention::FA_Q_BF16.with(|c| c.set(false));
    crate::model::layers::attention::FA_OUT_BF16.with(|c| c.set(false));
}

/// Multi-card entry (F4c, plan 18.16): read the FA Q bf16 thread-local flag.
pub fn fa_q_bf16() -> bool {
    crate::model::layers::attention::FA_Q_BF16.with(|c| c.get())
}

/// Multi-card entry (F4c, plan 18.16): reset the GDN bf16-prefill-ran flag to false.
pub fn reset_gdn_bf16_prefill_ran() {
    super::phase_state::set_gdn_bf16_prefill_ran(false)
}

/// Multi-card entry (F4c, plan 18.16): bf16-input quantized matvec forwarder.
///
/// # Safety
/// Same contract as `crate::model::utils::quant_matvec_bf16in`.
#[inline]
pub unsafe fn quant_matvec_bf16in(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<crate::model::weights::KQuantSoa>,
    input: *const u16,
    output: *mut f32,
    nrows: i32,
    ncols: i32,
) -> i32 {
    crate::model::utils::quant_matvec_bf16in(dtype, packed, soa, kq_soa, input, output, nrows, ncols)
}

/// Multi-card entry (F4c, plan 18.16): grain-aware batched quantized matvec forwarder.
///
/// # Safety
/// Same contract as `crate::model::utils::quant_matvec_batched_g`.
#[inline]
pub unsafe fn quant_matvec_batched_g(
    dtype: u32,
    packed: *const u8,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    input: *const f32,
    output: *mut f32,
    m: i32,
    nrows: i32,
    ncols: i32,
    grain: i32,
) -> i32 {
    crate::model::utils::quant_matvec_batched_g(dtype, packed, soa, input, output, m, nrows, ncols, grain)
}

/// Multi-card entry (F4c, plan 18.16): the IQ GEMM grain constant.
pub const IQ_GEMM_GRAIN: i32 = crate::model::utils::IQ_GEMM_GRAIN;

#[cfg(test)]
mod f4c_tests {
    #[test]
    fn f4c_accessors() {
        use crate::model::layers::attention::{FA_OUT_BF16, FA_Q_BF16};
        use super::super::phase_state as ps;
        FA_Q_BF16.with(|c| c.set(true));
        FA_OUT_BF16.with(|c| c.set(true));
        assert!(super::fa_q_bf16());
        super::reset_fa_bf16_flags();
        assert!(!FA_Q_BF16.with(|c| c.get()));
        assert!(!FA_OUT_BF16.with(|c| c.get()));
        assert!(!super::fa_q_bf16());
        FA_OUT_BF16.with(|c| c.set(true));
        assert!(!super::fa_q_bf16());
        FA_OUT_BF16.with(|c| c.set(false));

        ps::set_gdn_prep_fused_saved_conv(true);
        ps::set_gdn_bf16_prefill_ran(true);
        assert!(ps::gdn_bf16_prefill_ran());
        super::reset_gdn_bf16_prefill_ran();
        assert!(!ps::gdn_bf16_prefill_ran());
        assert!(ps::gdn_prep_fused_saved_conv());
        ps::set_gdn_prep_fused_saved_conv(false);

        assert_eq!(super::IQ_GEMM_GRAIN, crate::model::utils::IQ_GEMM_GRAIN);
    }
}
