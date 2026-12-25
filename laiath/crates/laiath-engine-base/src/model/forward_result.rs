// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Forward-pass IO types (peer-shared).
//!
//! Issue #643. The result types returned by forward bodies and the
//! options consumed by them. Used by both `forward_qwen` and
//! `forward_gemma4` (and by external callers via
//! `model::forward::*`).
//!
//!   - `ForwardResult` — the public result of a single forward pass
//!   - `TokenLogprobs` + `MAX_TOP_LOGPROBS_K` — per-token logprobs payload (#512)
//!   - `DecodeOpts` — decode-tail options (eos masking, logprobs flags, hidden capture)
//!   - `FastDecodeResult` / `BatchedDecodeResult` / `BatchedVerifyResult` — decode/verify result payloads


#[cfg(feature = "sycl")]
pub struct ForwardResult {
    /// Logits for the last token [vocab_size]
    pub logits: Vec<f32>,
    /// All logits [seq_len, vocab_size] if needed
    pub all_logits: Option<Vec<f32>>,
    /// Hidden state [hidden_size] from final layer output, before output_norm.
    /// Used by MTP speculative decoding to feed mtp_draft_step.
    pub hidden_state: Option<Vec<f32>>,
    /// All hidden states [seq_len * hidden_size] from final layer, before output_norm.
    /// Used by MTP prefill to build MTP KV cache.
    pub all_hidden_states: Option<Vec<f32>>,
    /// Argmax-next-token as computed on GPU (no eos masking applied). When
    /// set, callers that do not need logits-level control (i.e. no eos mask,
    /// no temperature sampling) can read this directly and skip the CPU scan
    /// over the full vocab. Populated by `decode_step` in the hot path.
    pub next_token: Option<u32>,
    /// #512: per-token log-probabilities for `next_token`. `Some` only when
    /// `DecodeOpts::want_logprobs` was set. The chosen token equals the
    /// kernel's top-1 (== argmax).
    #[cfg(feature = "sycl")]
    pub logprobs: Option<TokenLogprobs>,
}

/// OpenAI `top_logprobs` is capped at 20; kernel scratch is sized to this.
#[cfg(feature = "sycl")]
pub const MAX_TOP_LOGPROBS_K: usize = 20;

/// Per-token log-probability payload produced by the logprobs device kernel
/// (#512). `chosen_logprob = chosen_logit - logsumexp`; each `top` entry is
/// `(token_id, logit - logsumexp)` sorted descending.
#[cfg(feature = "sycl")]
#[derive(Debug, Clone)]
pub struct TokenLogprobs {
    pub chosen_logprob: f32,
    pub top: Vec<(u32, f32)>,
}

// =========================================================================
// pub struct DecodeOpts
// =========================================================================

/// Internal decode-tail options. Selected by the public entry points:
///   * `decode_step` uses the default (full logits D->H, optional MTP hidden).
///   * `decode_step_fast` elides the 993 KB logits D->H and MTP hidden D->H
///     when the caller only needs the GPU-picked argmax token.
///   * `fast_batched_verify` passes `skip_lm_head = true` for each of M
///     tokens, stores the final-norm hidden into a shared GPU buffer via
///     `store_hidden_to`, then runs one DPAS GEMM LM head over [M, vocab] +
///     M argmaxes afterwards.
#[cfg(feature = "sycl")]
#[derive(Clone, Copy)]
pub struct DecodeOpts {
    /// Copy `buf.logits` back to host (993 KB for Qwen3.6 vocab). `false` in
    /// the fast decode path — the GPU argmax result is returned instead.
    pub(crate) want_logits: bool,
    /// Copy the post-output_norm `scratch` to host for MTP speculative decoding.
    /// `false` in the fast decode path (bench + OpenAI-API greedy paths).
    pub(crate) want_hidden: bool,
    /// If `true`, the GPU argmax kernel treats `logits[eos_id]` as -inf. Used
    /// by the bench thinking-mode prompts to suppress EOS until `</think>` is
    /// emitted — saves the 993 KB D->H by masking on-device.
    pub(crate) mask_eos: bool,
    /// EOS token id — only consulted when `mask_eos == true`.
    pub(crate) eos_id: u32,
    /// Batched-verify: skip the LM head + argmax at the end of
    /// `decode_step_impl`. The caller is responsible for running a batched
    /// LM head over the accumulated hiddens (see `fast_batched_verify`).
    pub(crate) skip_lm_head: bool,
    /// Batched-verify: when `Some(ptr)`, copy the post-output_norm f32
    /// hidden_state (hidden_size elements) to the GPU pointer `ptr`. The
    /// copy uses the UMA memcpy entry (`h2d_raw` is a queue.memcpy on UMA).
    /// This lets `fast_batched_verify` stash each step's post-norm hidden
    /// into a shared `[M, hidden]` buffer that then feeds the batched LM head.
    pub(crate) store_hidden_to: Option<*mut f32>,
    /// #512: when `true`, run `laiath_logprobs_topk_rows` on the device
    /// logits (instead of plain argmax) and populate `ForwardResult.logprobs`.
    /// The chosen token is the kernel's top-1 (== argmax). Copies back only
    /// `1 + 2k` small entries — never the 993 KB logits tensor.
    pub(crate) want_logprobs: bool,
    /// #512: number of top-k alternatives to return (0..=20).
    pub(crate) top_logprobs_k: u8,
    /// MiniCPM5 S5 predictor prefetch (S1 quality WP4, DA-7): `true` only when the caller is
    /// single-session AR decode (`decode_step_fast_ar` / `decode_step_fast_logprobs_ar`). The
    /// verify m=1 short-circuit and every other caller leave it `false`.
    pub(crate) mc5_prefetch_ok: bool,
}

#[cfg(feature = "sycl")]
impl Default for DecodeOpts {
    fn default() -> Self {
        // Legacy `decode_step` path: return full logits + hidden, no eos mask.
        // `mask_eos = false` means callers still do their own CPU-side masking
        // over `result.logits` as before.
        Self {
            want_logits: true, want_hidden: true,
            // eos-mask-off: legacy decode_step default; callers mask on CPU over result.logits
            mask_eos: false,
            eos_id: 0,
            skip_lm_head: false, store_hidden_to: None,
            want_logprobs: false, top_logprobs_k: 0,
            mc5_prefetch_ok: false,
        }
    }
}

// =========================================================================
// pub struct FastDecodeResult
// =========================================================================

#[cfg(feature = "sycl")]
pub struct FastDecodeResult {
    /// GPU argmax over `logits[0..vocab_size]` with optional eos masking.
    pub next_token: u32,
    /// Post-output_norm hidden state. `Some` only when `want_hidden=true` was
    /// passed (e.g. MTP speculative decoding, which consumes this to seed the
    /// draft head). Bench/api greedy paths pass `false`.
    pub hidden_state: Option<Vec<f32>>,
    /// #512: per-token log-probabilities for `next_token`. `Some` only when
    /// the caller requested logprobs (see `decode_step_fast_logprobs`).
    pub logprobs: Option<TokenLogprobs>,
}

// =========================================================================
// pub struct BatchedDecodeResult
// =========================================================================

#[cfg(feature = "sycl")]
pub struct BatchedDecodeResult {
    pub next_tokens: Vec<u32>,
    pub logprobs: Vec<Option<TokenLogprobs>>,
}

// =========================================================================
// pub struct BatchedVerifyResult
// =========================================================================

pub struct BatchedVerifyResult {
    /// Per-position argmax over `logits[pos, 0..vocab]`. Size = M.
    pub next_tokens: Vec<u32>,
    /// Per-position post-output_norm hidden_state [hidden_size]. `Some(vec)`
    /// only when `want_hidden=true` was requested. Size = M * hidden_size when
    /// flattened (outer Vec has M entries).
    pub hidden_states: Option<Vec<Vec<f32>>>,
}
