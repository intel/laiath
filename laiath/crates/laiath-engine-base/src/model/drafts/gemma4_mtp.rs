// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 MTP forward path (M=1 draft step against MAIN's paged K/V).
//!
//! Companion to `mtp_gemma4.rs` (loader). Implements one draft step:
//!   token_embd lookup -> concat(prev_hidden, embd) -> pre_projection
//!   -> 4 layers (3 SWA + 1 FA) with cross-attention to MAIN K/V
//!   -> output_norm -> lm_head -> logit_softcap -> argmax
//!
//! Cross-attention reads MAIN's already-RoPE'd, already-K-normed,
//! already-V-normed bf16 K/V at fa_rank=28 (last SWA) for layers 0/1/2
//! and fa_rank=29 (last FA) for layer 3. MTP applies its OWN Q proj +
//! Q-norm + RoPE with SAME (theta, n_rot) as MAIN so Q.K rotation
//! matches.
//!
//! Phase 3 scope-cut: M=1 only. No batched draft. No `post_projection`
//! (defer to Phase 5 — only needed when chaining draft tokens). No
//! integration with `generate_speculative_soa` yet — Phase 5 handles
//! that.

#![cfg(feature = "sycl")]

use anyhow::{anyhow, Result};

use laiath_kernels::gpu::{DeviceBuffer, DeviceView, GpuDevice};

use super::super::forward::gemma4::rows::{g4_call_tag, g4_sess_pack, G4SessRow};
use super::super::mtp_gemma4::{Gemma4MtpLayerKind, MtpHeadWeightsGemma4Soa};
use super::super::utils::{G4BatchScope, RowInvariantMultiM};

// ---------------------------------------------------------------------------
// Side-channel into MAIN's paged K/V pool
// ---------------------------------------------------------------------------

/// Pointers/ints the draft step needs from MAIN's paged K/V state.
///
/// MAIN's `decode_step_gemma4` already exposes these for fa_rank 28
/// (last SWA layer in the 30-layer hybrid) and 29 (last FA layer). MTP
/// cross-attends to those exact rows — `num_kv_shared_layers=4` in the
/// gemma4_mtp config means all 4 MTP layers reuse them.
pub struct MtpMainKvSideChannel {
    pub swa_k_pool: *const u16,
    pub swa_v_pool: *const u16,
    pub swa_block_table_dev: *const i32,
    pub swa_fa_rank: i32,

    pub fa_k_pool: *const u16,
    pub fa_v_pool: *const u16,
    pub fa_block_table_dev: *const i32,
    pub fa_fa_rank: i32,

    pub page_size: i32,
    pub blocks_per_session: i32,
}

// SAFETY: matches the existing `MtpPagedSideChannel` convention in
// `mtp.rs` — raw pointers into device memory the engine state owns
// for the lifetime of the cdylib. Each kernel call serialises through
// the in-order SYCL queue, so no cross-thread racing on the underlying
// pool memory.
unsafe impl Send for MtpMainKvSideChannel {}
unsafe impl Sync for MtpMainKvSideChannel {}

// ---------------------------------------------------------------------------
// Per-session scratch (M=1)
// ---------------------------------------------------------------------------

/// Per-session scratch for Gemma 4 MTP forward (M=1 draft step only).
/// Allocated once per session, reused across draft rounds.
pub struct MtpScratchBuffersGemma4 {
    /// pre_projection input: `[2 * backbone_hidden]` f32 (= 5632 for
    /// 26B-A4B-it). Layout `[prev_hidden(BH) || embed_padded(BH)]` —
    /// the embedding row is zero-padded from `mtp_hidden=1024` up to
    /// `backbone_hidden=2816` to match the HF Gemma4Assistant convention
    /// (`pre_projection.weight` is `[hidden=1024, 2*backbone=5632]`).
    pub concat_in: DeviceBuffer<f32>,
    /// pre_projection output, also the residual hidden across layers.
    pub hidden: DeviceBuffer<f32>,
    /// Norm output / generic scratch (size = hidden).
    pub scratch: DeviceBuffer<f32>,
    /// Q after projection (sized for FA worst case: n_heads * head_dim_fa).
    pub q: DeviceBuffer<f32>,
    /// Q in bf16 (for SDP input; reserved for future fast paths — Phase 3
    /// SDP ladder takes f32 Q via fa_decode_sdp_with_paging).
    pub q_bf16: DeviceBuffer<u16>,
    /// Position index buffer for RoPE [1] i32.
    pub position: DeviceBuffer<i32>,
    /// SDP output (n_heads * max_head_dim) f32.
    pub attn_out: DeviceBuffer<f32>,
    /// O-projection output / residual scratch (size = hidden).
    pub attn_out_proj: DeviceBuffer<f32>,
    /// MLP working buffers.
    pub mlp_gate: DeviceBuffer<f32>,
    pub mlp_up: DeviceBuffer<f32>,
    pub mlp_act: DeviceBuffer<f32>,
    pub mlp_down: DeviceBuffer<f32>,
    /// LM head logits + argmax.
    pub logits: DeviceBuffer<f32>,
    pub argmax_out: DeviceBuffer<i32>,

    /// Host-side staging for the `[2 * backbone_hidden]` concat upload.
    /// Layout `[prev_hidden(BH) || embed_padded(BH)]` where the second
    /// half is `embed_row(H_mtp)` zero-padded up to `BH`. Kept resident
    /// so we don't reallocate across draft rounds.
    pub concat_host: Vec<f32>,
    /// Host-side staging for the dequantized embedding row [hidden].
    pub embed_host: Vec<f32>,
    /// Host-side staging for one Q8_0 row of token_embd
    /// (= hidden / 32 * 34 bytes). Reused for embed lookup.
    pub embed_row_q8: Vec<u8>,

    /// SDP partial buffers (matches the chunked-decode kernel layout).
    /// The Tier-0/1 multi-Q kernels in `fa_decode_sdp_with_paging`
    /// require these. Sized for the FA worst case
    /// (n_heads=16, head_dim=512, chunk_num<=64).
    pub sdp_part_out: DeviceBuffer<f32>,
    pub sdp_part_max: DeviceBuffer<f32>,
    pub sdp_part_lse: DeviceBuffer<f32>,
}

impl MtpScratchBuffersGemma4 {
    /// Allocate per-session scratch sized for M=1.
    ///
    /// `main_hidden` is the MAIN backbone hidden size (= 2816 for
    /// Gemma-4-26B-A4B-it). Asserted equal to
    /// `mtp.config.backbone_hidden` so the caller surfaces any cross-side
    /// drift (the MTP weights' `pre_projection` was trained for that
    /// specific backbone size).
    pub fn alloc(
        gpu: &GpuDevice,
        mtp: &MtpHeadWeightsGemma4Soa,
        main_hidden: usize,
    ) -> Result<Self> {
        let c = &mtp.config;
        anyhow::ensure!(
            main_hidden == c.backbone_hidden,
            "MtpScratchBuffersGemma4::alloc: main_hidden={} != mtp.config.backbone_hidden={}",
            main_hidden, c.backbone_hidden,
        );
        let max_head_dim = c.head_dim_fa.max(c.head_dim_swa);

        // SDP partials: chunked kernels in fa_decode_sdp_with_paging
        // size the partial arrays as `n_heads * head_dim * chunk_num`
        // (out), `n_heads * chunk_num` (max/lse). chunk_num is bounded
        // by 64 in the dispatch ladder. Use the FA worst case for
        // sizing so SWA layers reuse the buffer.
        let max_chunks = 64usize;
        let sdp_part_out_n = c.n_heads * max_head_dim * max_chunks;
        let sdp_part_scalar_n = c.n_heads * max_chunks;

        let concat_dim = 2 * c.backbone_hidden;
        Ok(Self {
            concat_in: gpu.alloc::<f32>(concat_dim)?,
            hidden: gpu.alloc::<f32>(c.hidden)?,
            scratch: gpu.alloc::<f32>(c.hidden)?,
            q: gpu.alloc::<f32>(c.n_heads * max_head_dim)?,
            q_bf16: gpu.alloc::<u16>(c.n_heads * max_head_dim)?,
            position: gpu.alloc::<i32>(1)?,
            attn_out: gpu.alloc::<f32>(c.n_heads * max_head_dim)?,
            attn_out_proj: gpu.alloc::<f32>(c.hidden)?,
            mlp_gate: gpu.alloc::<f32>(c.intermediate)?,
            mlp_up: gpu.alloc::<f32>(c.intermediate)?,
            mlp_act: gpu.alloc::<f32>(c.intermediate)?,
            mlp_down: gpu.alloc::<f32>(c.hidden)?,
            logits: gpu.alloc::<f32>(c.vocab)?,
            argmax_out: gpu.alloc::<i32>(1)?,

            concat_host: vec![0.0f32; concat_dim],
            embed_host: vec![0.0f32; c.hidden],
            embed_row_q8: vec![0u8; (c.hidden / 32) * 34],

            sdp_part_out: gpu.alloc::<f32>(sdp_part_out_n)?,
            sdp_part_max: gpu.alloc::<f32>(sdp_part_scalar_n)?,
            sdp_part_lse: gpu.alloc::<f32>(sdp_part_scalar_n)?,
        })
    }
}

// ---------------------------------------------------------------------------
// Batched-N scratch (Phase 3 — weight-amortized draft over N sessions)
// ---------------------------------------------------------------------------

/// Fewest rows a weight matvec of the batched draft launches with.
/// `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m` hands m == 1 to the seq=1
/// kernel, whose K split and partial-sum order differ from the m >= 2 kernel at
/// the draft's wide shapes (ncols 5632 and 8192), so a session drafted alone
/// would not get the bits it gets beside other sessions (plan contract
/// C-ROWINV). A one-session call therefore launches two rows; the second row
/// is padding whose output is never read.
#[cfg(feature = "sycl")]
const BF16IN_M_MIN_ROWS: usize = 2;

/// Working buffers for `batched_mtp_draft_step_gemma4_n_sessions`, sized for
/// `n` sessions stacked row-major (`[n, dim]`). One instance is lazily built
/// per `n` value and reused across draft rounds (allocation only on first use
/// or `n` change). Independent of the per-session `MtpScratchBuffersGemma4`
/// (which stays the authoritative N=1 / verify-reference buffer set).
///
/// All weight matvecs run through `laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m`
/// at `m = max(n, BF16IN_M_MIN_ROWS)`, so their inputs are bf16 (`*const u16`)
/// and outputs f32.
#[cfg(feature = "sycl")]
pub struct MtpBatchedScratchGemma4 {
    /// Number of stacked sessions this buffer set is sized for.
    pub n: usize,

    /// pre_projection input concat `[n, 2*backbone]` f32 + its bf16 stage.
    pub concat_in: DeviceBuffer<f32>,
    pub concat_in_bf16: DeviceBuffer<u16>,
    /// pre_projection output / residual hidden `[n, hidden]` f32.
    pub hidden: DeviceBuffer<f32>,
    /// Norm output / generic matvec input scratch `[n, hidden]` f32 + bf16 stage.
    pub scratch: DeviceBuffer<f32>,
    pub scratch_bf16: DeviceBuffer<u16>,
    /// Q after projection `[n, n_heads*max_head_dim]` f32.
    pub q: DeviceBuffer<f32>,
    /// SDP output (cross-attn) `[n, n_heads*max_head_dim]` f32 + bf16 stage for
    /// the batched o-projection input.
    pub attn_out: DeviceBuffer<f32>,
    pub attn_out_bf16: DeviceBuffer<u16>,
    /// O-projection output / residual scratch `[n, hidden]` f32.
    pub attn_out_proj: DeviceBuffer<f32>,
    /// MLP working buffers `[n, intermediate]` (+ bf16 stages for gate/up/down).
    pub mlp_gate: DeviceBuffer<f32>,
    pub mlp_up: DeviceBuffer<f32>,
    pub mlp_act: DeviceBuffer<f32>,
    pub mlp_act_bf16: DeviceBuffer<u16>,
    pub mlp_down: DeviceBuffer<f32>,
    /// LM head logits `[n, vocab]` f32 + per-row argmax `[n]` i32.
    pub logits: DeviceBuffer<f32>,
    pub argmax_out: DeviceBuffer<i32>,
    /// Per-session positions `[n]` i32 (RoPE indexes positions[row]).
    pub positions: DeviceBuffer<i32>,

    /// `[2n]` i32 of one draft step: token ids, then prev-hidden row indices.
    pub ids_rows: DeviceBuffer<i32>,
    /// Stacked host prev-hidden rows `[n, backbone]` (draft 0).
    pub prev_hidden: DeviceBuffer<f32>,
    /// Output of `mtp_post_projection_batched`, `[n, backbone]`.
    pub post_proj: DeviceBuffer<f32>,
    /// Rows of `scratch` that hold draft-0 hidden states (0: none).
    d0_hidden_rows: usize,
    /// Valid rows of `post_proj` (0: none).
    post_proj_rows: usize,
    /// Packed per-session SDP device arrays (layout of `g4_sess_pack`).
    pub sess_words: DeviceBuffer<u64>,

    /// Host staging for the `prev_hidden` upload.
    pub prev_host: Vec<f32>,

    /// SDP partials of the N-session SDP (grow-only).
    pub sdp_part_out: DeviceBuffer<f32>,
    pub sdp_part_max: DeviceBuffer<f32>,
    pub sdp_part_lse: DeviceBuffer<f32>,
}

#[cfg(feature = "sycl")]
impl MtpBatchedScratchGemma4 {
    /// Allocate batched scratch for `n` sessions. `main_hidden` must equal
    /// `mtp.config.backbone_hidden` (same invariant as the per-session alloc).
    pub fn alloc(
        gpu: &GpuDevice,
        mtp: &MtpHeadWeightsGemma4Soa,
        main_hidden: usize,
        n: usize,
    ) -> Result<Self> {
        let c = &mtp.config;
        anyhow::ensure!(
            main_hidden == c.backbone_hidden,
            "MtpBatchedScratchGemma4::alloc: main_hidden={} != backbone_hidden={}",
            main_hidden, c.backbone_hidden,
        );
        anyhow::ensure!(n >= 1, "MtpBatchedScratchGemma4::alloc: n must be >= 1");
        let max_head_dim = c.head_dim_fa.max(c.head_dim_swa);
        let max_chunks = 64usize;
        let sdp_part_out_n = c.n_heads * max_head_dim * max_chunks;
        let sdp_part_scalar_n = c.n_heads * max_chunks;
        let concat_dim = 2 * c.backbone_hidden;
        let q_dim = c.n_heads * max_head_dim;
        // Matvec inputs and outputs hold at least the launch rows of the
        // weight matvecs (see `BF16IN_M_MIN_ROWS`).
        let mm = n.max(BF16IN_M_MIN_ROWS);

        Ok(Self {
            n,
            concat_in: gpu.alloc::<f32>(n * concat_dim)?,
            concat_in_bf16: gpu.alloc::<u16>(mm * concat_dim)?,
            hidden: gpu.alloc::<f32>(mm * c.hidden)?,
            scratch: gpu.alloc::<f32>(n * c.hidden)?,
            scratch_bf16: gpu.alloc::<u16>(mm * c.hidden)?,
            q: gpu.alloc::<f32>(mm * q_dim)?,
            attn_out: gpu.alloc::<f32>(n * q_dim)?,
            attn_out_bf16: gpu.alloc::<u16>(mm * q_dim)?,
            attn_out_proj: gpu.alloc::<f32>(mm * c.hidden)?,
            mlp_gate: gpu.alloc::<f32>(mm * c.intermediate)?,
            mlp_up: gpu.alloc::<f32>(mm * c.intermediate)?,
            mlp_act: gpu.alloc::<f32>(n * c.intermediate)?,
            mlp_act_bf16: gpu.alloc::<u16>(mm * c.intermediate)?,
            mlp_down: gpu.alloc::<f32>(mm * c.hidden)?,
            logits: gpu.alloc::<f32>(mm * c.vocab)?,
            argmax_out: gpu.alloc::<i32>(n)?,
            positions: gpu.alloc::<i32>(n)?,
            ids_rows: gpu.alloc::<i32>(2 * n)?,
            prev_hidden: gpu.alloc::<f32>(n * c.backbone_hidden)?,
            post_proj: gpu.alloc::<f32>(n * c.backbone_hidden)?,
            d0_hidden_rows: 0,
            post_proj_rows: 0,
            // Two attention ranks (SWA, FA): 3 words per rank and 5 more per session.
            sess_words: gpu.alloc::<u64>(11 * n)?,
            prev_host: vec![0.0f32; n * c.backbone_hidden],
            sdp_part_out: gpu.alloc::<f32>(sdp_part_out_n)?,
            sdp_part_max: gpu.alloc::<f32>(sdp_part_scalar_n)?,
            sdp_part_lse: gpu.alloc::<f32>(sdp_part_scalar_n)?,
        })
    }
}

// ---------------------------------------------------------------------------
// Result
// ---------------------------------------------------------------------------

/// Output of one MTP draft step.
pub struct MtpDraftResultGemma4 {
    /// Argmax token id (CPU-side after a 1-element D->H copy).
    pub token_id: u32,
    /// Post-`output_norm` hidden state (h_mtp = 1024 f32), captured at the
    /// end of the MTP forward. Reserved for future chained-K drafting where
    /// step N's hidden seeds step N+1's prev_hidden. At K=1 (Phase 5 default)
    /// this is unused but populated unconditionally — the 4 KB D->H is
    /// negligible vs the per-step weight load cost.
    pub hidden_state: Option<Vec<f32>>,
}

/// Source of the prev-token embedding used in `concat(prev_hidden, embed)`
/// before `pre_projection`. Phase 5 introduces this enum to support both
/// the Phase 4 / bit-validated MTP-tied path and the HF-semantic MAIN
/// embed path used by `Gemma4Assistant.candidate_generator`.
#[derive(Clone, Copy)]
pub enum Gemma4MtpEmbedSource<'a> {
    /// Phase 4 default — embed lookup against MTP's tied `token_embd`
    /// (Q8_0, hidden=1024) with the standard `sqrt(H_mtp)=32` scale.
    /// This is the path that was bit-validated against the HF reference
    /// dump in Phase 4. Production HF actually uses MAIN's embed; we
    /// keep this as the default for back-compat with the validated path.
    MtpTied,
    /// HF-semantic — embed lookup against MAIN's `token_embd_cpu` bytes
    /// (Q4_K_M, Q8_0, etc.; arbitrary dtype) with `sqrt(BH)` scale where
    /// BH = backbone_hidden = 2816. The resulting row is BH wide and is
    /// placed into the second half of the concat input WITHOUT zero-pad
    /// (vs. the MTP-tied path which pads `embed_row(H_mtp=1024)` up to BH).
    MainEmbed {
        /// Host-side `token_embd.weight` bytes (= `weights.token_embd_cpu`).
        bytes: &'a [u8],
        /// GGUF dtype code for the bytes (Q4_K=12, Q8_0=8, Q4_0=2, etc.).
        dtype: u32,
        /// Backbone hidden width (= 2816 for Gemma 4 26B-A4B-it).
        hidden: usize,
        /// Device `(scales, values)` of the same Q8_0 table (the target's
        /// `output_soa`, tied head). Required by the batched draft.
        device_soa: Option<(&'a DeviceView<u8>, &'a DeviceView<u8>)>,
    },
}

// ---------------------------------------------------------------------------
// Forward driver
// ---------------------------------------------------------------------------

/// Q8_0 row dequantization, host-side. One row = `hidden / 32` blocks of
/// 34 bytes each (`fp16` scale + 32 i8 quants). Uses
/// `laiath_model::reference::dequant::dequantize_q8_0` for the per-block
/// step so we share the FP16 decoder with the embed_lookup path.
fn dequant_q8_0_row_host(row: &[u8], out: &mut [f32]) {
    let blocks = out.len() / 32;
    debug_assert_eq!(row.len(), blocks * 34);
    let mut tmp = [0.0_f64; 32];
    for b in 0..blocks {
        let block = &row[b * 34..(b + 1) * 34];
        laiath_model::reference::dequant::dequantize_q8_0(block, &mut tmp);
        for i in 0..32 {
            out[b * 32 + i] = tmp[i] as f32;
        }
    }
}

// ---------------------------------------------------------------------------
// Per-stage dump helper (env-gated)
// ---------------------------------------------------------------------------

/// Resolves `LAIATH_GEMMA4_MTP_DUMP=<dir>` once. When set and the directory
/// either exists or can be created, returns `Some(path)`. Stage helpers
/// no-op when this returns `None`.
#[cfg(feature = "sycl")]
fn mtp_dump_dir() -> Option<std::path::PathBuf> {
    let dir = laiath_diag::diag_env!("LAIATH_GEMMA4_MTP_DUMP").ok()?;
    let p = std::path::PathBuf::from(dir);
    if !p.exists() {
        let _ = std::fs::create_dir_all(&p);
    }
    Some(p)
}

/// D->H copy a `DeviceBuffer<f32>` slice and write to `<dir>/<name>.npy`
/// using the shared `utils::save_npy` helper. Mirrors the HF
/// reference dump's filename convention so the comparison script can do a
/// 1:1 lookup. Best-effort: copy errors are reported via stderr (we don't
/// want a dump miss to abort the forward pass).
#[cfg(feature = "sycl")]
fn dump_f32_buf(
    dir: &std::path::Path,
    name: &str,
    buf: &laiath_kernels::gpu::DeviceBuffer<f32>,
    n: usize,
    shape: &[usize],
) {
    let mut host = vec![0.0f32; n];
    if let Err(e) = buf.copy_to_host(&mut host) {
        eprintln!("[gemma4-mtp-dump] copy_to_host {name} failed: {e:?}");
        return;
    }
    super::super::utils::save_npy(&dir.join(format!("{name}.npy")), &host, shape);
}

/// Same as `dump_f32_buf` but accepts an already-host f32 slice (used for
/// host-side intermediates such as the dequantized embedding row and the
/// pre_projection input concat).
#[cfg(feature = "sycl")]
fn dump_f32_host(
    dir: &std::path::Path,
    name: &str,
    host: &[f32],
    shape: &[usize],
) {
    super::super::utils::save_npy(&dir.join(format!("{name}.npy")), host, shape);
}

/// Run one MTP draft step (M=1).
///
/// Pipeline (mirrors `forward_gemma4.rs` per-layer body):
///   1. Q8_0 embed lookup of `prev_token_id` (host) -> upload.
///   2. concat(prev_hidden, embd) -> pre_projection -> hidden.
///   3. Per layer (SWA x3, FA x1):
///        attn_norm -> Q proj -> Q-norm -> RoPE
///        -> SDP cross-attn to MAIN K/V at fa_rank 28 (SWA) / 29 (FA)
///        -> O proj -> post_attn_norm -> + residual
///        -> ffn_norm -> gate/up/GeGLU/down -> post_ffw_norm -> + residual
///        -> per-layer scalar.
///   4. output_norm -> LM head (tied embeddings) -> logit_softcap=30 ->
///      argmax -> D->H token id.
///
/// `draft_pos` is the absolute position of the new draft token in the
/// session (= MAIN's current `pos` after committing `prev_token_id`).
/// For K=1 callers, MAIN has already KV-written `draft_pos`, so
/// `seq_k = draft_pos + 1`.
///
/// Phase 6 K=2 chained drafting: a chained `draft_1` round logically
/// places Q at position `draft_pos = N` (= prev_pos + 1) but MAIN has
/// only KV-written positions [0..N-1] (no main forward has run on the
/// preceding draft token yet). The caller passes `kv_seq_k = Some(N)`
/// to freeze the K-slab length at N for both rounds; the driver then
/// uses `pos_start_eff = N - 1` for the SDP kernel (so the kernel's
/// `attend_len = pos_start_eff + seq_q = N` matches `seq_k = N` and
/// the kernel's `attend_len > seq_k` guard passes). RoPE on Q still
/// uses the full `draft_pos = N` so chained-round Q sees its true
/// absolute position; only the SDP mask's notion of "Q's position"
/// is held back by 1 — for short prompts (N << sliding_window) this
/// has no effect on the SWA window selection.
///
/// For K=1 callers (`kv_seq_k = None`) the resolved
/// `seq_k_eff = draft_pos + 1` and `pos_start_eff = draft_pos`, which
/// reproduces Phase 5 behaviour bit-exact.
#[allow(clippy::too_many_arguments)]
pub fn mtp_draft_step_gemma4_soa(
    mtp: &MtpHeadWeightsGemma4Soa,
    prev_hidden_host: &[f32],
    prev_token_id: u32,
    draft_pos: usize,
    paged: &MtpMainKvSideChannel,
    buf: &mut MtpScratchBuffersGemma4,
    gpu: &GpuDevice,
) -> Result<MtpDraftResultGemma4> {
    // Phase 4 default — MTP-tied embed lookup, K=1 (kv_seq_k = None).
    // Phase 5 callers that want the HF-semantic MAIN embed path use
    // `mtp_draft_step_gemma4_soa_with_embed`. Phase 6 chained-K callers
    // pass `kv_seq_k = Some(prev_pos + 1)` to freeze the K-slab.
    mtp_draft_step_gemma4_soa_with_embed(
        mtp, prev_hidden_host, prev_token_id, draft_pos,
        /* kv_seq_k */ None,
        paged, buf, gpu, Gemma4MtpEmbedSource::MtpTied,
    )
}

/// Phase 5 entry-point: like `mtp_draft_step_gemma4_soa` but with an
/// explicit `embed_source` so the bench can A/B the MTP-tied vs
/// MAIN-embed lookup paths (toggled in the bench by
/// `LAIATH_GEMMA4_MTP_USE_MAIN_EMBED=1`).
///
/// Phase 6 added the explicit `kv_seq_k` parameter: when `Some(k)` the
/// SDP cross-attention reads K positions [0..k-1] (and the kernel's
/// effective Q position for masking is `k-1`). When `None`, falls back
/// to `seq_k = draft_pos + 1` — the Phase 5 behaviour. See the doc
/// block on `mtp_draft_step_gemma4_soa` for the chained-draft
/// semantics.
#[allow(clippy::too_many_arguments)]
pub fn mtp_draft_step_gemma4_soa_with_embed(
    mtp: &MtpHeadWeightsGemma4Soa,
    prev_hidden_host: &[f32],
    prev_token_id: u32,
    draft_pos: usize,
    kv_seq_k: Option<usize>,
    paged: &MtpMainKvSideChannel,
    buf: &mut MtpScratchBuffersGemma4,
    _gpu: &GpuDevice,
    embed_source: Gemma4MtpEmbedSource<'_>,
) -> Result<MtpDraftResultGemma4> {
    use laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q8_0;
    use laiath_kernels::elementwise::{
        laiath_esimd_add, laiath_esimd_geglu, laiath_esimd_logit_softcap,
        laiath_esimd_mul_scalar, laiath_esimd_rms_norm, laiath_rope_neox,
        laiath_rope_neox_proportional,
    };
    use laiath_kernels::elementwise_q4_0::{
        laiath_argmax_f32, laiath_esimd_f32_to_bf16_copy,
    };

    let c = &mtp.config;
    let h_main = prev_hidden_host.len();
    let h_mtp = c.hidden;
    let bh = c.backbone_hidden;
    let eps = c.rms_eps;

    anyhow::ensure!(
        h_main == c.backbone_hidden,
        "mtp_draft_step_gemma4_soa: prev_hidden_host len {} != backbone_hidden {}",
        h_main, c.backbone_hidden,
    );

    // -----------------------------------------------------------------
    // 1. Embed lookup of prev_token_id.
    //
    //    Two modes (Phase 5 A/B per HF candidate_generator.py:1382):
    //      * MtpTied   — MTP's tied token_embd (Q8_0, hidden=1024) × sqrt(1024).
    //                    Phase 4 bit-validated path.
    //      * MainEmbed — MAIN's token_embd_cpu bytes (arbitrary dtype, hidden=BH=2816)
    //                    × sqrt(BH). HF-semantic production path.
    //    Result lands in `embed_for_concat`: a Vec<f32> of length H_mtp (MtpTied)
    //    or BH (MainEmbed). Caller assembles the concat input from this below.
    // -----------------------------------------------------------------
    let embed_for_concat: Vec<f32> = match embed_source {
        Gemma4MtpEmbedSource::MtpTied => {
            let blocks_per_row = h_mtp / 32;
            let bytes_per_row = blocks_per_row * 34;
            debug_assert_eq!(buf.embed_row_q8.len(), bytes_per_row);
            {
                let src_ptr = unsafe {
                    mtp.token_embd.as_ptr().add((prev_token_id as usize) * bytes_per_row)
                };
                let rc = laiath_kernels::gpu::raw_memcpy_d2h(
                    buf.embed_row_q8.as_mut_ptr(),
                    src_ptr,
                    bytes_per_row,
                );
                if rc != 0 {
                    return Err(anyhow!("Gemma4 MTP embed-row D->H failed (rc={rc})"));
                }
            }
            dequant_q8_0_row_host(&buf.embed_row_q8, &mut buf.embed_host);
            let scale = (h_mtp as f32).sqrt();
            for x in buf.embed_host.iter_mut() { *x *= scale; }
            buf.embed_host.clone()
        }
        Gemma4MtpEmbedSource::MainEmbed { bytes, dtype, hidden, .. } => {
            anyhow::ensure!(
                hidden == bh,
                "MainEmbed.hidden {} != backbone_hidden {}", hidden, bh,
            );
            // Re-use the shared `embed_lookup` host helper. One-row call —
            // returns a Vec<f32> of length BH (=2816).
            let mut row = super::super::utils::embed_lookup(
                bytes, dtype, &[prev_token_id], hidden,
            )?;
            let scale = (hidden as f32).sqrt();
            for x in row.iter_mut() { *x *= scale; }
            row
        }
    };

    // Resolve dump dir once (None = no dumping). Used at every stage below.
    let dump_dir = mtp_dump_dir();

    // Dump the synthetic-input-equivalent host vectors so the comparison
    // script can verify input parity before any per-stage cosine.
    if let Some(ref dir) = dump_dir {
        dump_f32_host(dir, "input_prev_hidden", prev_hidden_host, &[1, h_main]);
        // Dimension is H_mtp for MtpTied, BH for MainEmbed.
        let dim = embed_for_concat.len();
        dump_f32_host(dir, "input_embedding_row", &embed_for_concat, &[1, dim]);
    }

    // -----------------------------------------------------------------
    // 2. concat([embed_padded(BH) || prev_hidden(BH)]) -> pre_projection.
    //
    //    `pre_projection.weight` is `[hidden=1024, in=2*backbone=5632]`.
    //    HF order (candidate_generator.py:1382):
    //        inputs_embeds = torch.cat([last_token_embedding, last_hidden_state], dim=-1)
    //    i.e. EMBEDDING FIRST, hidden SECOND. Both halves are
    //    `backbone_hidden=2816` wide. For MtpTied embed (H_mtp=1024)
    //    the embed row is zero-padded from 1024 up to BH=2816 in the
    //    FIRST half; MainEmbed (BH=2816) fills the first half exactly.
    //
    //    Phase 5 root-cause fix: a previous revision swapped the halves
    //    (`[prev_hidden || embed]`) which silently got the matmul wrong
    //    against `pre_projection.weight` columns trained for HF's order.
    //    Phase 4 cosine-staircase + argmax matched only because the HF
    //    reference dump SCRIPT happened to use the same swapped order;
    //    real generation produced ~3-17% accept rate. Switching to HF's
    //    order is the highest-leverage Phase 5 fix.
    //
    //    pre_projection runs ONCE, before layer 0.
    // -----------------------------------------------------------------
    let concat_dim = 2 * bh;
    debug_assert_eq!(buf.concat_host.len(), concat_dim);
    let row_w = embed_for_concat.len();
    // First half: embed row, zero-padded if narrower than BH.
    //   * MtpTied   — row_w = H_mtp = 1024;  pad [row_w..bh] = 0.
    //   * MainEmbed — row_w = BH   = 2816;  fills exactly.
    buf.concat_host[..row_w].copy_from_slice(&embed_for_concat);
    for x in buf.concat_host[row_w..bh].iter_mut() { *x = 0.0; }
    // Second half: prev_hidden(BH).
    buf.concat_host[bh..bh + h_main].copy_from_slice(prev_hidden_host);
    buf.concat_in.copy_from_host(&buf.concat_host)
        .map_err(|e| anyhow!("concat upload failed: {e:?}"))?;

    if let Some(ref dir) = dump_dir {
        // LAIATH's concat width matches HF's: `2 * backbone_hidden = 5632`.
        // Layout `[prev_hidden(BH) || embed_padded(BH)]` where the second
        // half is `embed_row(H_mtp)` zero-padded up to BH.
        dump_f32_buf(dir, "pre_projection_in", &buf.concat_in,
            concat_dim, &[1, concat_dim]);
        // Mirror HF's `input_concat` filename so the comparator picks both
        // up under the same layout description.
        dump_f32_host(dir, "input_concat", &buf.concat_host, &[1, concat_dim]);
    }

    let rc = unsafe {
        laiath_esimd_dequant_matvec_q8_0(
            mtp.pre_projection.as_ptr(),
            buf.concat_in.as_ptr(),
            buf.hidden.as_mut_ptr(),
            h_mtp as i32,
            concat_dim as i32,
        )
    };
    if rc != 0 { return Err(anyhow!("Gemma4 MTP pre_projection failed (rc={rc})")); }
    if let Some(ref dir) = dump_dir {
        dump_f32_buf(dir, "pre_projection_out", &buf.hidden, h_mtp, &[1, h_mtp]);
    }

    // Upload position (single i32) once for use by all 4 layers' RoPE.
    buf.position.copy_from_host(&[draft_pos as i32])
        .map_err(|e| anyhow!("position upload failed: {e:?}"))?;

    // -----------------------------------------------------------------
    // 3. Per-layer body (3 SWA + 1 FA).
    // -----------------------------------------------------------------
    for li in 0..c.n_layers {
        let layer = &mtp.layers[li];
        let (n_kv, head_dim) = c.layer_dims(li);
        let q_dim = c.n_heads * head_dim;

        // (a) attn_norm: hidden -> scratch.
        if let Some(ref dir) = dump_dir {
            dump_f32_buf(dir, &format!("L{li}_input_layernorm_in"),
                &buf.hidden, h_mtp, &[1, h_mtp]);
        }
        let rc = unsafe {
            laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), layer.attn_norm.as_ptr(),
                buf.scratch.as_mut_ptr(),
                1, h_mtp as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} attn_norm rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            dump_f32_buf(dir, &format!("L{li}_input_layernorm_out"),
                &buf.scratch, h_mtp, &[1, h_mtp]);
            dump_f32_buf(dir, &format!("L{li}_q_proj_in"),
                &buf.scratch, h_mtp, &[1, h_mtp]);
        }

        // (b) Q projection: scratch -> q  [n_heads*head_dim]
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0(
                layer.attn_q.as_ptr(),
                buf.scratch.as_ptr(),
                buf.q.as_mut_ptr(),
                q_dim as i32, h_mtp as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} Q proj rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            dump_f32_buf(dir, &format!("L{li}_q_proj_out"),
                &buf.q, q_dim, &[1, c.n_heads, head_dim]);
            dump_f32_buf(dir, &format!("L{li}_q_norm_in"),
                &buf.q, q_dim, &[1, c.n_heads, head_dim]);
        }

        // (c) Q-norm per head over head_dim.
        let rc = unsafe {
            laiath_esimd_rms_norm(
                buf.q.as_ptr(), layer.attn_q_norm.as_ptr(),
                buf.q.as_mut_ptr(),
                c.n_heads as i32, head_dim as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} Q-norm rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            dump_f32_buf(dir, &format!("L{li}_q_norm_out"),
                &buf.q, q_dim, &[1, c.n_heads, head_dim]);
        }

        // (d) RoPE on Q only (K already RoPE'd by MAIN).
        //     SWA: full rotation, theta=1e4, n_rot=head_dim=256.
        //     FA:  proportional, theta=1e6, n_rot=head_dim_fa*partial_fa=128.
        let (theta, n_rot, use_proportional) = match layer.kind {
            Gemma4MtpLayerKind::SlidingWindow => (c.theta_swa, head_dim as i32, false),
            Gemma4MtpLayerKind::FullAttention => {
                let n_rot = (head_dim as f32 * c.partial_fa) as i32;
                (c.theta_fa, n_rot, true)
            }
        };
        let rc = if use_proportional {
            unsafe {
                laiath_rope_neox_proportional(
                    buf.q.as_ptr(), buf.q.as_mut_ptr(), buf.position.as_ptr(),
                    1, c.n_heads as i32, head_dim as i32, n_rot, theta,
                )
            }
        } else {
            unsafe {
                laiath_rope_neox(
                    buf.q.as_ptr(), buf.q.as_mut_ptr(), buf.position.as_ptr(),
                    1, c.n_heads as i32, head_dim as i32, n_rot, theta,
                )
            }
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} RoPE rc={rc}")); }

        // (e) f32 -> bf16 copy of Q (reserved; SDP ladder consumes f32 Q
        //     via fa_decode_sdp_with_paging directly. Kept for parity
        //     with future fast paths and to surface kernel-link errors.)
        let _ = unsafe {
            laiath_esimd_f32_to_bf16_copy(
                buf.q.as_ptr(), buf.q_bf16.as_mut_ptr(),
                q_dim as i32,
            )
        };

        // (f) SDP cross-attention to MAIN's paged K/V.
        //     - SWA layer -> last-SWA fa_rank (=28), window_len=sliding_window.
        //     - FA  layer -> last-FA  fa_rank (=29), window_len=0.
        //     For K=1 (`kv_seq_k=None`): seq_k = draft_pos + 1 and
        //     pos_start = draft_pos (MAIN already wrote KV for `draft_pos`).
        //     For Phase 6 chained K=2 (`kv_seq_k=Some(k)`): seq_k = k and
        //     pos_start = k - 1 — the kernel's `attend_len = pos_start +
        //     seq_q = k` matches `seq_k = k`, so the K-axis read length is
        //     frozen at `k` even when `draft_pos` advances. RoPE on Q used
        //     `position = draft_pos` above, independent of pos_start, so
        //     Q's content reflects its true absolute position.
        //     scale = 1.0 (Gemma 4 convention; Q-norm folds 1/sqrt(d)).
        let seq_k_eff = kv_seq_k.unwrap_or(draft_pos + 1);
        debug_assert!(
            seq_k_eff >= 1 && seq_k_eff <= draft_pos + 1,
            "kv_seq_k {} must be in [1, draft_pos+1={}] for causal validity",
            seq_k_eff, draft_pos + 1,
        );
        let pos_start_eff = seq_k_eff - 1;
        let (k_pool, v_pool, bt, fa_rank, window_len) = match layer.kind {
            Gemma4MtpLayerKind::SlidingWindow => (
                paged.swa_k_pool, paged.swa_v_pool,
                paged.swa_block_table_dev, paged.swa_fa_rank,
                c.sliding_window as i32,
            ),
            Gemma4MtpLayerKind::FullAttention => (
                paged.fa_k_pool, paged.fa_v_pool,
                paged.fa_block_table_dev, paged.fa_fa_rank,
                0i32,
            ),
        };
        super::super::layers::attention::fa_decode_sdp_with_paging(
            buf.q.as_ptr(),
            std::ptr::null(), std::ptr::null(),
            std::ptr::null(), std::ptr::null(),
            buf.attn_out.as_mut_ptr(),
            buf.sdp_part_out.as_mut_ptr(),
            buf.sdp_part_max.as_mut_ptr(),
            buf.sdp_part_lse.as_mut_ptr(),
            /* kv_is_bf16 */ true,
            /* seq_q */ 1,
            /* seq_k */ seq_k_eff,
            c.n_heads, n_kv, head_dim,
            /* scale */ 1.0f32,
            /* pos_start */ pos_start_eff,
            k_pool, v_pool, bt,
            paged.page_size, fa_rank, window_len,
        )?;
        if let Some(ref dir) = dump_dir {
            dump_f32_buf(dir, &format!("L{li}_o_proj_in"),
                &buf.attn_out, q_dim, &[1, c.n_heads, head_dim]);
        }

        // (g) O-projection: attn_out -> attn_out_proj  [hidden]
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0(
                layer.attn_output.as_ptr(),
                buf.attn_out.as_ptr(),
                buf.attn_out_proj.as_mut_ptr(),
                h_mtp as i32, q_dim as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} O proj rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            // o_proj_out is the input to post_attention_layernorm — both
            // names point at the same tensor, dump both for clarity.
            dump_f32_buf(dir, &format!("L{li}_o_proj_out"),
                &buf.attn_out_proj, h_mtp, &[1, h_mtp]);
            dump_f32_buf(dir, &format!("L{li}_post_attention_layernorm_in"),
                &buf.attn_out_proj, h_mtp, &[1, h_mtp]);
        }

        // (h) post_attention_norm in-place on attn_out_proj.
        let rc = unsafe {
            laiath_esimd_rms_norm(
                buf.attn_out_proj.as_ptr(), layer.post_attention_norm.as_ptr(),
                buf.attn_out_proj.as_mut_ptr(),
                1, h_mtp as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} post_attn_norm rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            dump_f32_buf(dir, &format!("L{li}_post_attention_layernorm_out"),
                &buf.attn_out_proj, h_mtp, &[1, h_mtp]);
        }

        // (i) attn residual: hidden = hidden + attn_out_proj.
        let rc = unsafe {
            laiath_esimd_add(
                buf.hidden.as_ptr(), buf.attn_out_proj.as_ptr(),
                buf.hidden.as_mut_ptr(), h_mtp as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} attn add rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            // Post-attn-residual hidden is the input to the FFN block,
            // which HF brackets as `pre_feedforward_layernorm_in`.
            dump_f32_buf(dir, &format!("L{li}_pre_feedforward_layernorm_in"),
                &buf.hidden, h_mtp, &[1, h_mtp]);
        }

        // (j) ffn_norm: hidden -> scratch.
        let rc = unsafe {
            laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), layer.ffn_norm.as_ptr(),
                buf.scratch.as_mut_ptr(),
                1, h_mtp as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} ffn_norm rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            dump_f32_buf(dir, &format!("L{li}_pre_feedforward_layernorm_out"),
                &buf.scratch, h_mtp, &[1, h_mtp]);
        }

        // (k,l) gate / up matvecs.
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0(
                layer.ffn_gate.as_ptr(),
                buf.scratch.as_ptr(),
                buf.mlp_gate.as_mut_ptr(),
                c.intermediate as i32, h_mtp as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} ffn_gate rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            dump_f32_buf(dir, &format!("L{li}_mlp_gate"),
                &buf.mlp_gate, c.intermediate, &[1, c.intermediate]);
        }
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0(
                layer.ffn_up.as_ptr(),
                buf.scratch.as_ptr(),
                buf.mlp_up.as_mut_ptr(),
                c.intermediate as i32, h_mtp as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} ffn_up rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            dump_f32_buf(dir, &format!("L{li}_mlp_up"),
                &buf.mlp_up, c.intermediate, &[1, c.intermediate]);
        }

        // (m) GeGLU: act = gelu_tanh(gate) * up.
        //
        // Kernel `laiath_esimd_geglu(A, B, dst)` computes
        // `dst = A * gelu_tanh(B)`. To get Gemma's HF formula
        // `gelu_tanh(gate_proj(x)) * up_proj(x)` we must pass
        // `(A=up, B=gate)` so the kernel produces `up * gelu_tanh(gate)`.
        // Mirrors the existing AR call site in `dense_mlp.rs:110-113`.
        let rc = unsafe {
            laiath_esimd_geglu(
                buf.mlp_up.as_ptr(),    // A — multiplied as-is
                buf.mlp_gate.as_ptr(),  // B — fed into gelu_tanh
                buf.mlp_act.as_mut_ptr(),
                c.intermediate as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} geglu rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            // HF captures `mlp_act` as the input to `down_proj` via a pre-hook.
            dump_f32_buf(dir, &format!("L{li}_mlp_act"),
                &buf.mlp_act, c.intermediate, &[1, c.intermediate]);
        }

        // (n) down projection: act -> mlp_down [hidden].
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0(
                layer.ffn_down.as_ptr(),
                buf.mlp_act.as_ptr(),
                buf.mlp_down.as_mut_ptr(),
                h_mtp as i32, c.intermediate as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} ffn_down rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            dump_f32_buf(dir, &format!("L{li}_mlp_down"),
                &buf.mlp_down, h_mtp, &[1, h_mtp]);
            dump_f32_buf(dir, &format!("L{li}_post_feedforward_layernorm_in"),
                &buf.mlp_down, h_mtp, &[1, h_mtp]);
        }

        // (o) post_ffw_norm in-place on mlp_down.
        let rc = unsafe {
            laiath_esimd_rms_norm(
                buf.mlp_down.as_ptr(), layer.post_ffw_norm.as_ptr(),
                buf.mlp_down.as_mut_ptr(),
                1, h_mtp as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} post_ffw_norm rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            dump_f32_buf(dir, &format!("L{li}_post_feedforward_layernorm_out"),
                &buf.mlp_down, h_mtp, &[1, h_mtp]);
        }

        // (p) ffn residual: hidden = hidden + mlp_down.
        let rc = unsafe {
            laiath_esimd_add(
                buf.hidden.as_ptr(), buf.mlp_down.as_ptr(),
                buf.hidden.as_mut_ptr(), h_mtp as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} ffn add rc={rc}")); }

        // (q) per-layer scalar (Gemma 4 quirk): hidden *= layer_scalar.
        let rc = unsafe {
            laiath_esimd_mul_scalar(
                buf.hidden.as_mut_ptr(), layer.layer_scalar, h_mtp as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("Gemma4 MTP L{li} layer_scalar rc={rc}")); }
        if let Some(ref dir) = dump_dir {
            // HF's `layer_final_out` is the layer module's forward return —
            // i.e. hidden after both residuals AND the per-layer scalar.
            dump_f32_buf(dir, &format!("L{li}_layer_final_out"),
                &buf.hidden, h_mtp, &[1, h_mtp]);
        }
    }

    // -----------------------------------------------------------------
    // 4. Final output_norm -> LM head (tied) -> softcap -> argmax.
    // -----------------------------------------------------------------
    if let Some(ref dir) = dump_dir {
        dump_f32_buf(dir, "output_norm_in", &buf.hidden, h_mtp, &[1, h_mtp]);
    }
    let rc = unsafe {
        laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), mtp.output_norm.as_ptr(),
            buf.scratch.as_mut_ptr(),
            1, h_mtp as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow!("Gemma4 MTP output_norm rc={rc}")); }
    if let Some(ref dir) = dump_dir {
        dump_f32_buf(dir, "output_norm_out", &buf.scratch, h_mtp, &[1, h_mtp]);
    }

    let rc = unsafe {
        laiath_esimd_dequant_matvec_q8_0(
            mtp.token_embd.as_ptr(), // tied with LM head
            buf.scratch.as_ptr(),
            buf.logits.as_mut_ptr(),
            c.vocab as i32, h_mtp as i32,
        )
    };
    if rc != 0 { return Err(anyhow!("Gemma4 MTP lm_head rc={rc}")); }
    if let Some(ref dir) = dump_dir {
        // Pre-softcap logits — matches HF's `lm_head_out` (lm_head produces
        // raw logits; softcap is applied after).
        dump_f32_buf(dir, "lm_head_out", &buf.logits, c.vocab, &[1, c.vocab]);
    }

    // Final logit softcap (Gemma 4 convention: 30.0).
    let rc = unsafe {
        laiath_esimd_logit_softcap(
            buf.logits.as_mut_ptr(), 30.0f32, c.vocab as i32,
        )
    };
    if rc != 0 { return Err(anyhow!("Gemma4 MTP logit_softcap rc={rc}")); }
    if let Some(ref dir) = dump_dir {
        // The reference config has `final_logit_softcapping=None`, so the
        // HF script writes `logits_no_softcap`. LAIATH unconditionally
        // applies a 30.0 softcap; we dump under both names for the
        // comparator (one of them will be the meaningful comparison).
        dump_f32_buf(dir, "logits_with_softcap", &buf.logits, c.vocab, &[1, c.vocab]);
    }

    // Argmax (no EOS masking on the draft path — verifier handles EOS).
    let rc = unsafe {
        laiath_argmax_f32(
            buf.logits.as_ptr(), c.vocab as i32,
            /*eos_id=*/ 0,
            // eos-mask-off: draft-path argmax never masks; the verifier handles EOS stops
            /*mask_eos=*/ 0,
            buf.argmax_out.as_mut_ptr(),
        )
    };
    if rc != 0 { return Err(anyhow!("Gemma4 MTP argmax rc={rc}")); }

    let mut tok_host = [0i32; 1];
    buf.argmax_out.copy_to_host(&mut tok_host)
        .map_err(|e| anyhow!("argmax D->H failed: {e:?}"))?;
    let token_id = tok_host[0] as u32;
    if let Some(ref dir) = dump_dir {
        // Dump token id as f32 (single element) — the comparator just
        // reads it and casts to int. Keeps the writer monomorphic.
        let token_host = [token_id as f32];
        dump_f32_host(dir, "output_argmax_token_id", &token_host, &[1]);
    }

    // Phase 5: bubble up the post-output_norm hidden (h_mtp = 1024 f32).
    // At K=1 (current default) this is unused, but cheap (4 KB D->H) and
    // makes Phase 6 chained-K trivial — the caller can feed this back as
    // the next step's prev_hidden after a `post_projection` mapping back
    // to backbone_hidden. `buf.scratch` holds the rms_norm output computed
    // just before the LM head.
    let hidden_state: Option<Vec<f32>> = {
        let mut h = vec![0.0f32; h_mtp];
        buf.scratch.copy_to_host(&mut h)
            .map_err(|e| anyhow!("MTP output_norm D->H failed: {e:?}"))?;
        Some(h)
    };

    Ok(MtpDraftResultGemma4 {
        token_id,
        hidden_state,
    })
}

/// Apply MTP `post_projection` (Q8_0 matvec) to a draft step's
/// post-`output_norm` hidden state, mapping `[H_mtp=1024]` -> `[BH=2816]`.
///
/// This is the chained-K bridge: HF's
/// `Gemma4AssistantForCausalLM.forward()` returns
/// `last_hidden_state = post_projection(output_norm(...))` of width
/// `BH=2816`, and `transformers/generation/candidate_generator.py:1382`
/// concatenates that as `prev_hidden(BH)` into the next round's
/// `pre_projection` input.
///
/// At K=1 this op is unused — the K=1 path commits MAIN's argmax and
/// re-uses MAIN's `decode_step_fast` hidden as the next `prev_hidden`,
/// so no `post_projection` mapping is needed. At K>=2 the chained
/// drafts cannot wait for MAIN, so MTP must perform its own
/// `output_norm -> post_projection` to produce the chained
/// `prev_hidden(BH)`.
///
/// Inputs:
///   * `mtp` — resident MTP weights (uses `mtp.post_projection`,
///     Q8_0 `[backbone=2816, hidden=1024]`).
///   * `gpu` — device handle. One scratch upload + one matvec + one
///     download are issued; allocation is per-call (cheap: 11 KB +
///     2.8 KB device + 2.8 KB host on a 4 KB page granularity).
///   * `d0_hidden_host` — post-`output_norm` hidden of width `H_mtp`
///     (= 1024). Must equal `mtp.config.hidden`.
///
/// Returns the `BH`-wide `prev_hidden` ready to drop into the next
/// chained round's `chained_hidden_pad`.
#[cfg(feature = "sycl")]
pub fn mtp_post_projection_host(
    mtp: &MtpHeadWeightsGemma4Soa,
    gpu: &GpuDevice,
    d0_hidden_host: &[f32],
) -> Result<Vec<f32>> {
    use laiath_kernels::dequant_q4_0::laiath_esimd_dequant_matvec_q8_0;

    let c = &mtp.config;
    let h_mtp = c.hidden;
    let bh = c.backbone_hidden;
    anyhow::ensure!(
        d0_hidden_host.len() == h_mtp,
        "mtp_post_projection_host: d0_hidden_host len {} != mtp.config.hidden {}",
        d0_hidden_host.len(), h_mtp,
    );

    let in_dev = gpu.alloc::<f32>(h_mtp)?;
    let out_dev = gpu.alloc::<f32>(bh)?;
    in_dev.copy_from_host(d0_hidden_host)
        .map_err(|e| anyhow!("post_projection input H->D failed: {e:?}"))?;

    let rc = unsafe {
        laiath_esimd_dequant_matvec_q8_0(
            mtp.post_projection.as_ptr(),
            in_dev.as_ptr(),
            out_dev.as_mut_ptr(),
            bh as i32,
            h_mtp as i32,
        )
    };
    if rc != 0 { return Err(anyhow!("Gemma4 MTP post_projection failed (rc={rc})")); }

    let mut out_host = vec![0.0f32; bh];
    out_dev.copy_to_host(&mut out_host)
        .map_err(|e| anyhow!("post_projection output D->H failed: {e:?}"))?;
    Ok(out_host)
}

// ---------------------------------------------------------------------------
// Batched-N draft step (Phase 3 — weight-amortized over N sessions)
// ---------------------------------------------------------------------------

/// Where the `prev_hidden` half of one session's concat input comes from. All
/// inputs of one batched call carry the same variant.
#[cfg(feature = "sycl")]
#[derive(Clone, Copy)]
pub enum Gemma4DraftPrevHidden<'a> {
    /// Host row of width `backbone_hidden` (draft 0).
    Host(&'a [f32]),
    /// Row of the scratch's post-projection buffer (chained draft).
    PostProjection { row: usize },
}

/// Per-session inputs for one batched draft step. Mirrors the scalar args of
/// `mtp_draft_step_gemma4_soa_with_embed` (one entry per stacked session).
#[cfg(feature = "sycl")]
pub struct Gemma4BatchedDraftInput<'a> {
    /// Backbone-sized prev hidden seeding this draft.
    pub prev_hidden: Gemma4DraftPrevHidden<'a>,
    /// Previous (committed / chained) token id for the embed lookup.
    pub prev_token_id: u32,
    /// Absolute draft position (RoPE position for this round).
    pub draft_pos: usize,
    /// Frozen K-slab length for the SDP (`Some(k)` for chained K; `None` =>
    /// `draft_pos + 1`). Identical semantics to the single-session driver.
    pub kv_seq_k: Option<usize>,
    /// Per-session cross-attention side-channel into MAIN's paged K/V.
    pub side_channel: &'a MtpMainKvSideChannel,
}

/// Map the scratch's draft-0 hidden rows `[n, hidden]` through
/// `post_projection` into its post-projection buffer `[n, backbone]`, in one
/// launch. The rows are those left by the last draft-0 call on `scratch`.
#[cfg(feature = "sycl")]
pub fn mtp_post_projection_batched(
    mtp: &MtpHeadWeightsGemma4Soa,
    _gpu: &GpuDevice,
    scratch: &mut MtpBatchedScratchGemma4,
    n: usize,
) -> Result<()> {
    anyhow::ensure!(
        n >= 1 && n <= scratch.d0_hidden_rows,
        "mtp_post_projection_batched: n={n}, scratch holds {} draft-0 rows", scratch.d0_hidden_rows,
    );
    let c = &mtp.config;
    let _g4 = G4BatchScope::enter(true);
    let _fwd = laiath_kernels::trace::FwdScope::new(&g4_call_tag("postproj", &[("b", n)]));
    scratch.post_proj_rows = 0;
    let (scales, values) = &mtp.post_projection_soa;
    let rc = unsafe {
        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_aosparity_m(
            scales.as_ptr(), values.as_ptr(),
            scratch.scratch.as_ptr(), scratch.post_proj.as_mut_ptr(),
            c.backbone_hidden as i32, c.hidden as i32, n as i32,
        )
    };
    if rc != 0 { return Err(anyhow!("batched post_projection rc={rc}")); }
    scratch.post_proj_rows = n;
    Ok(())
}

/// Run one MTP draft step over N sessions in one pass: every launch carries all
/// sessions, with no per-session launch, copy or host embed.
///
/// Numerically equivalent (up to bf16 rounding) to calling
/// `mtp_draft_step_gemma4_soa_with_embed` once per session. The committed token
/// is always the MAIN model's argmax, so drift here only moves the accept rate.
///
/// `inputs.len()` may be below `buf.n` (a chained draft over a subset reuses the
/// draft-0 scratch and its post-projection buffer).
///
/// Returns one `MtpDraftResultGemma4` per session, in input order. `hidden_state`
/// is always populated.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn batched_mtp_draft_step_gemma4_n_sessions(
    mtp: &MtpHeadWeightsGemma4Soa,
    inputs: &[Gemma4BatchedDraftInput<'_>],
    buf: &mut MtpBatchedScratchGemma4,
    gpu: &GpuDevice,
    embed_source: Gemma4MtpEmbedSource<'_>,
) -> Result<Vec<MtpDraftResultGemma4>> {
    use laiath_kernels::attention as sdp;
    use laiath_kernels::elementwise::{
        laiath_esimd_add, laiath_esimd_geglu, laiath_esimd_logit_softcap,
        laiath_esimd_mul_scalar, laiath_esimd_rms_norm, laiath_rope_neox,
        laiath_rope_neox_proportional, laiath_zero,
    };
    use laiath_kernels::elementwise_q4_0::{
        laiath_argmax_f32_m, laiath_esimd_f32_to_bf16_copy,
    };
    use laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m;
    use laiath_kernels::dequant_q4_0::{
        laiath_gather_rows_f32_strided, laiath_gather_rows_q8_0_soa_scaled_f32,
    };

    let c = &mtp.config;
    let n = inputs.len();
    anyhow::ensure!(
        (1..=64).contains(&n),
        "batched draft: n={n} sessions, served range is 1..=64",
    );
    anyhow::ensure!(n <= buf.n, "batched draft: scratch sized for {} < n={}", buf.n, n);

    let h_mtp = c.hidden;
    let bh = c.backbone_hidden;
    let eps = c.rms_eps;
    let concat_dim = 2 * bh;
    let max_head_dim = c.head_dim_fa.max(c.head_dim_swa);

    let chained = matches!(inputs[0].prev_hidden, Gemma4DraftPrevHidden::PostProjection { .. });
    let mut ids_rows = vec![0i32; 2 * n];
    for (s, inp) in inputs.iter().enumerate() {
        ids_rows[s] = inp.prev_token_id as i32;
        ids_rows[n + s] = match inp.prev_hidden {
            Gemma4DraftPrevHidden::Host(row) if !chained => {
                anyhow::ensure!(
                    row.len() == bh,
                    "batched draft: prev_hidden len {} != backbone_hidden {}", row.len(), bh,
                );
                buf.prev_host[s * bh..(s + 1) * bh].copy_from_slice(row);
                s as i32
            }
            Gemma4DraftPrevHidden::PostProjection { row } if chained => {
                anyhow::ensure!(
                    row < buf.post_proj_rows,
                    "batched draft: post-projection row {row} of {}", buf.post_proj_rows,
                );
                row as i32
            }
            _ => return Err(anyhow!("batched draft: inputs mix prev_hidden sources")),
        };
    }

    // Embedding table of the gather: (scales, values, row width, scale).
    let (emb_scales, emb_values, emb_width, emb_scale) = match embed_source {
        Gemma4MtpEmbedSource::MtpTied => {
            let (s, v) = &mtp.token_embd_soa;
            (s, v, h_mtp, (h_mtp as f32).sqrt())
        }
        Gemma4MtpEmbedSource::MainEmbed { dtype, hidden, device_soa, .. } => {
            anyhow::ensure!(hidden == bh,
                "MainEmbed.hidden {} != backbone_hidden {}", hidden, bh);
            if let Some(why) = super::super::utils::g4_embed_refusal(dtype, false, device_soa.is_some()) {
                return Err(anyhow!("batched draft: MainEmbed: {why} (dtype={dtype})"));
            }
            let (s, v) = device_soa.ok_or_else(|| anyhow!("batched draft: MainEmbed without device_soa"))?;
            (s, v, bh, (bh as f32).sqrt())
        }
    };
    let emb_vocab = emb_values.len() / emb_width;

    // Session arrays of the N-session SDP: rank 0 = sliding window, rank 1 = full.
    let page_size = inputs[0].side_channel.page_size;
    let mut sessions = Vec::with_capacity(n);
    for (s, inp) in inputs.iter().enumerate() {
        let sc = inp.side_channel;
        anyhow::ensure!(
            sc.page_size == page_size && page_size > 0,
            "batched draft: session {s} page_size {} != {page_size}", sc.page_size,
        );
        let kv_len0 = inp.kv_seq_k.unwrap_or(inp.draft_pos + 1);
        anyhow::ensure!(
            kv_len0 >= 1 && kv_len0 <= inp.draft_pos + 1,
            "batched draft: kv_seq_k {} must be in [1, draft_pos+1={}]", kv_len0, inp.draft_pos + 1,
        );
        sessions.push(G4SessRow {
            pools: vec![
                [sc.swa_k_pool as u64, sc.swa_v_pool as u64, sc.swa_block_table_dev as u64],
                [sc.fa_k_pool as u64, sc.fa_v_pool as u64, sc.fa_block_table_dev as u64],
            ],
            pos0: inp.draft_pos,
            kv_len0,
            m_valid: 1,
            skip_row0: false,
            nblk: sc.blocks_per_session.max(0) as usize,
        });
    }
    let packed = g4_sess_pack(&sessions, page_size as usize)?;
    let layout = packed.layout;
    let n_i32 = n as i32;
    // Rows of every weight matvec launch (`BF16IN_M_MIN_ROWS`; the scratch
    // holds them); rows >= n are padding.
    let mm = n.max(BF16IN_M_MIN_ROWS) as i32;
    let max_end = packed.max_end as i32;

    let _g4 = G4BatchScope::enter(true);
    let _row_invariant = RowInvariantMultiM::enter();
    let step = usize::from(chained);
    let _fwd = laiath_kernels::trace::FwdScope::new(&g4_call_tag("draft", &[("b", n), ("k", step)]));

    buf.d0_hidden_rows = 0;
    if !chained {
        buf.post_proj_rows = 0;
    }

    // Grow the SDP partials before the first launch. Window 0 has the most
    // chunk slots, so this size covers every layer.
    let slots = sdp::laiath_esimd_gemma4_sdp_paged_nsess_part_slots(n_i32, 1, max_end, 0, c.n_heads as i32);
    anyhow::ensure!(slots > 0, "batched draft: no SDP partial slots for n={n} max_end={max_end}");
    let slots = slots as usize;
    if buf.sdp_part_out.len() < slots * max_head_dim
        || buf.sdp_part_max.len() < slots
        || buf.sdp_part_lse.len() < slots
    {
        let cap = slots.next_multiple_of(1024);
        buf.sdp_part_out = gpu.alloc::<f32>(cap * max_head_dim)?;
        buf.sdp_part_max = gpu.alloc::<f32>(cap)?;
        buf.sdp_part_lse = gpu.alloc::<f32>(cap)?;
    }

    // Helper: stage a `[n, ncols]` f32 slab into a bf16 slab (FF-2: the f32
    // view stays authoritative; bf16 is only the matvec input).
    let stage_bf16 = |src: &DeviceBuffer<f32>, dst: &DeviceBuffer<u16>, ncols: usize|
        -> Result<()> {
        let rc = unsafe {
            laiath_esimd_f32_to_bf16_copy(src.as_ptr(), dst.as_mut_ptr(), (n * ncols) as i32)
        };
        if rc != 0 { return Err(anyhow!("batched draft f32->bf16 stage rc={rc}")); }
        Ok(())
    };

    // -----------------------------------------------------------------
    // 1. Concat input `[n, 2*backbone]` on device, per row
    //    [embed_padded(BH) || prev_hidden(BH)] (HF order).
    // -----------------------------------------------------------------
    buf.ids_rows.copy_from_host(&ids_rows)
        .map_err(|e| anyhow!("batched ids/rows upload failed: {e:?}"))?;
    let ids_ptr = buf.ids_rows.as_ptr();
    // SAFETY: `ids_rows` holds at least 2n elements.
    let rows_ptr = unsafe { ids_ptr.add(n) };
    let prev_src = if chained {
        buf.post_proj.as_ptr()
    } else {
        buf.prev_hidden.copy_from_host(&buf.prev_host[..n * bh])
            .map_err(|e| anyhow!("batched prev_hidden upload failed: {e:?}"))?;
        buf.prev_hidden.as_ptr()
    };
    // Per-session RoPE positions and SDP arrays.
    let positions: Vec<i32> = inputs.iter().map(|i| i.draft_pos as i32).collect();
    buf.positions.copy_from_host(&positions)
        .map_err(|e| anyhow!("batched positions upload failed: {e:?}"))?;
    buf.sess_words.copy_from_host(&packed.words)
        .map_err(|e| anyhow!("batched session arrays upload failed: {e:?}"))?;

    // A narrower embedding row leaves [emb_width, BH) of the first half zero.
    if emb_width < bh {
        let rc = unsafe { laiath_zero(buf.concat_in.as_mut_ptr(), (n * concat_dim) as i32) };
        if rc != 0 { return Err(anyhow!("batched concat zero rc={rc}")); }
    }
    let rc = unsafe {
        laiath_gather_rows_q8_0_soa_scaled_f32(
            emb_scales.as_ptr(), emb_values.as_ptr(), ids_ptr,
            n_i32, emb_width as i32, emb_vocab as i32,
            emb_scale, buf.concat_in.as_mut_ptr(), concat_dim as i32, 0,
        )
    };
    if rc != 0 { return Err(anyhow!("batched embed gather rc={rc}")); }
    let rc = unsafe {
        laiath_gather_rows_f32_strided(
            prev_src, bh as i32, rows_ptr, n_i32, bh as i32,
            buf.concat_in.as_mut_ptr(), concat_dim as i32, bh as i32,
        )
    };
    if rc != 0 { return Err(anyhow!("batched prev_hidden gather rc={rc}")); }

    // -----------------------------------------------------------------
    // 2. pre_projection: [n, 2*backbone] -> [n, hidden], m=n.
    // -----------------------------------------------------------------
    stage_bf16(&buf.concat_in, &buf.concat_in_bf16, concat_dim)?;
    let (pp_scales, pp_values) = &mtp.pre_projection_soa;
    let rc = unsafe {
        laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
            pp_scales.as_ptr(), pp_values.as_ptr(),
            buf.concat_in_bf16.as_ptr(), buf.hidden.as_mut_ptr(),
            h_mtp as i32, concat_dim as i32, mm,
        )
    };
    if rc != 0 { return Err(anyhow!("batched pre_projection rc={rc}")); }

    // -----------------------------------------------------------------
    // 3. Per-layer body (3 SWA + 1 FA), all weight matvecs at m=n.
    // -----------------------------------------------------------------
    for li in 0..c.n_layers {
        let layer = &mtp.layers[li];
        let (n_kv, head_dim) = c.layer_dims(li);
        let q_dim = c.n_heads * head_dim;

        // (a) attn_norm: hidden -> scratch, batched at nrows=n.
        let rc = unsafe {
            laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), layer.attn_norm.as_ptr(),
                buf.scratch.as_mut_ptr(), n as i32, h_mtp as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} attn_norm rc={rc}")); }

        // (b) Q projection: scratch -> q [n, q_dim], m=n.
        stage_bf16(&buf.scratch, &buf.scratch_bf16, h_mtp)?;
        let (q_scales, q_values) = &layer.attn_q_soa;
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                q_scales.as_ptr(), q_values.as_ptr(),
                buf.scratch_bf16.as_ptr(), buf.q.as_mut_ptr(),
                q_dim as i32, h_mtp as i32, mm,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} Q proj rc={rc}")); }

        // (c) Q-norm per head over head_dim. The Q slab is [n, n_heads*head_dim]
        //     == [n*n_heads, head_dim] row-major, so batch over n*n_heads rows.
        let rc = unsafe {
            laiath_esimd_rms_norm(
                buf.q.as_ptr(), layer.attn_q_norm.as_ptr(),
                buf.q.as_mut_ptr(),
                (n * c.n_heads) as i32, head_dim as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} Q-norm rc={rc}")); }

        // (d) RoPE on Q, n_tokens=n (positions[row] indexes per session).
        //     [n, n_heads*head_dim] == [n*n_heads, head_dim]; the kernel
        //     iterates n_tokens*n_heads rows, indexing positions[token].
        let (theta, n_rot, use_proportional) = match layer.kind {
            Gemma4MtpLayerKind::SlidingWindow => (c.theta_swa, head_dim as i32, false),
            Gemma4MtpLayerKind::FullAttention => {
                let n_rot = (head_dim as f32 * c.partial_fa) as i32;
                (c.theta_fa, n_rot, true)
            }
        };
        let rc = if use_proportional {
            unsafe {
                laiath_rope_neox_proportional(
                    buf.q.as_ptr(), buf.q.as_mut_ptr(), buf.positions.as_ptr(),
                    n as i32, c.n_heads as i32, head_dim as i32, n_rot, theta,
                )
            }
        } else {
            unsafe {
                laiath_rope_neox(
                    buf.q.as_ptr(), buf.q.as_mut_ptr(), buf.positions.as_ptr(),
                    n as i32, c.n_heads as i32, head_dim as i32, n_rot, theta,
                )
            }
        };
        if rc != 0 { return Err(anyhow!("batched L{li} RoPE rc={rc}")); }

        // (f) SDP cross-attention, all sessions in one phase-1 and one merge
        //     launch (read only: the draft writes no K/V).
        let (rank, window) = match layer.kind {
            Gemma4MtpLayerKind::SlidingWindow => (0usize, c.sliding_window as i32),
            Gemma4MtpLayerKind::FullAttention => (1usize, 0i32),
        };
        // SAFETY: every `G4SessLayout` offset lies inside the `words()` uploaded.
        let arr = |offset: usize| unsafe { buf.sess_words.as_ptr().add(offset) };
        let (k_pools, v_pools, tables) =
            (arr(layout.k_pool(rank)), arr(layout.v_pool(rank)), arr(layout.bt(rank)));
        let (kv_len0, m_valid, nblk) =
            (arr(layout.kv_len0()), arr(layout.m_valid()), arr(layout.nblk()));
        let rc = unsafe {
            sdp::laiath_esimd_gemma4_sdp_paged_nsess_mrows(
                buf.q.as_ptr(),
                buf.sdp_part_out.as_mut_ptr(), buf.sdp_part_max.as_mut_ptr(),
                buf.sdp_part_lse.as_mut_ptr(),
                k_pools, v_pools, tables, kv_len0, m_valid, nblk,
                n_i32, 1, max_end, page_size, window,
                c.n_heads as i32, n_kv as i32, head_dim as i32, 1.0,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} SDP rc={rc}")); }
        let rc = unsafe {
            sdp::laiath_esimd_gemma4_sdp_paged_nsess_merge(
                buf.sdp_part_out.as_ptr(), buf.sdp_part_max.as_ptr(), buf.sdp_part_lse.as_ptr(),
                buf.attn_out.as_mut_ptr(), kv_len0, m_valid,
                n_i32, 1, max_end, window, c.n_heads as i32, head_dim as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} SDP merge rc={rc}")); }

        // (g) O-projection: attn_out -> attn_out_proj [n, hidden], m=n.
        stage_bf16(&buf.attn_out, &buf.attn_out_bf16, q_dim)?;
        let (o_scales, o_values) = &layer.attn_output_soa;
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                o_scales.as_ptr(), o_values.as_ptr(),
                buf.attn_out_bf16.as_ptr(), buf.attn_out_proj.as_mut_ptr(),
                h_mtp as i32, q_dim as i32, mm,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} O proj rc={rc}")); }

        // (h) post_attention_norm in-place on attn_out_proj, nrows=n.
        let rc = unsafe {
            laiath_esimd_rms_norm(
                buf.attn_out_proj.as_ptr(), layer.post_attention_norm.as_ptr(),
                buf.attn_out_proj.as_mut_ptr(), n as i32, h_mtp as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} post_attn_norm rc={rc}")); }

        // (i) attn residual: hidden += attn_out_proj (elementwise over n*hidden).
        let rc = unsafe {
            laiath_esimd_add(
                buf.hidden.as_ptr(), buf.attn_out_proj.as_ptr(),
                buf.hidden.as_mut_ptr(), (n * h_mtp) as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} attn add rc={rc}")); }

        // (j) ffn_norm: hidden -> scratch, nrows=n.
        let rc = unsafe {
            laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), layer.ffn_norm.as_ptr(),
                buf.scratch.as_mut_ptr(), n as i32, h_mtp as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} ffn_norm rc={rc}")); }

        // (k,l) gate / up matvecs at m=n (shared bf16 stage of scratch).
        stage_bf16(&buf.scratch, &buf.scratch_bf16, h_mtp)?;
        let (g_scales, g_values) = &layer.ffn_gate_soa;
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                g_scales.as_ptr(), g_values.as_ptr(),
                buf.scratch_bf16.as_ptr(), buf.mlp_gate.as_mut_ptr(),
                c.intermediate as i32, h_mtp as i32, mm,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} ffn_gate rc={rc}")); }
        let (u_scales, u_values) = &layer.ffn_up_soa;
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                u_scales.as_ptr(), u_values.as_ptr(),
                buf.scratch_bf16.as_ptr(), buf.mlp_up.as_mut_ptr(),
                c.intermediate as i32, h_mtp as i32, mm,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} ffn_up rc={rc}")); }

        // (m) GeGLU: act = up * gelu_tanh(gate). Mirror single-session arg order
        //     (A=up, B=gate) per dense_mlp.rs. Elementwise over n*intermediate.
        let rc = unsafe {
            laiath_esimd_geglu(
                buf.mlp_up.as_ptr(), buf.mlp_gate.as_ptr(),
                buf.mlp_act.as_mut_ptr(), (n * c.intermediate) as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} geglu rc={rc}")); }

        // (n) down projection: act -> mlp_down [n, hidden], m=n.
        stage_bf16(&buf.mlp_act, &buf.mlp_act_bf16, c.intermediate)?;
        let (d_scales, d_values) = &layer.ffn_down_soa;
        let rc = unsafe {
            laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
                d_scales.as_ptr(), d_values.as_ptr(),
                buf.mlp_act_bf16.as_ptr(), buf.mlp_down.as_mut_ptr(),
                h_mtp as i32, c.intermediate as i32, mm,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} ffn_down rc={rc}")); }

        // (o) post_ffw_norm in-place on mlp_down, nrows=n.
        let rc = unsafe {
            laiath_esimd_rms_norm(
                buf.mlp_down.as_ptr(), layer.post_ffw_norm.as_ptr(),
                buf.mlp_down.as_mut_ptr(), n as i32, h_mtp as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} post_ffw_norm rc={rc}")); }

        // (p) ffn residual: hidden += mlp_down (elementwise over n*hidden).
        let rc = unsafe {
            laiath_esimd_add(
                buf.hidden.as_ptr(), buf.mlp_down.as_ptr(),
                buf.hidden.as_mut_ptr(), (n * h_mtp) as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} ffn add rc={rc}")); }

        // (q) per-layer scalar (same scalar for all sessions this layer):
        //     hidden *= layer_scalar over n*hidden.
        let rc = unsafe {
            laiath_esimd_mul_scalar(
                buf.hidden.as_mut_ptr(), layer.layer_scalar, (n * h_mtp) as i32,
            )
        };
        if rc != 0 { return Err(anyhow!("batched L{li} layer_scalar rc={rc}")); }
    }

    // -----------------------------------------------------------------
    // 4. output_norm -> tied LM head -> softcap -> per-row argmax.
    // -----------------------------------------------------------------
    let rc = unsafe {
        laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), mtp.output_norm.as_ptr(),
            buf.scratch.as_mut_ptr(), n as i32, h_mtp as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow!("batched output_norm rc={rc}")); }

    // LM head (tied with token_embd) at m=n.
    stage_bf16(&buf.scratch, &buf.scratch_bf16, h_mtp)?;
    let (te_scales, te_values) = &mtp.token_embd_soa;
    let rc = unsafe {
        laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(
            te_scales.as_ptr(), te_values.as_ptr(),
            buf.scratch_bf16.as_ptr(), buf.logits.as_mut_ptr(),
            c.vocab as i32, h_mtp as i32, mm,
        )
    };
    if rc != 0 { return Err(anyhow!("batched lm_head rc={rc}")); }

    // Final logit softcap (Gemma 4 convention: 30.0), elementwise over n*vocab.
    let rc = unsafe {
        laiath_esimd_logit_softcap(
            buf.logits.as_mut_ptr(), 30.0f32, (n * c.vocab) as i32,
        )
    };
    if rc != 0 { return Err(anyhow!("batched logit_softcap rc={rc}")); }

    // Per-row argmax over [n, vocab] (no EOS masking on the draft path).
    let rc = unsafe {
        laiath_argmax_f32_m(
            buf.logits.as_ptr(), c.vocab as i32,
            /*eos_id=*/ 0,
            // eos-mask-off: draft-path argmax never masks; the verifier handles EOS stops
            /*mask_eos=*/ 0,
            buf.argmax_out.as_mut_ptr(), n as i32,
        )
    };
    if rc != 0 { return Err(anyhow!("batched argmax rc={rc}")); }

    let mut tok_host = vec![0i32; n];
    buf.argmax_out.copy_to_host(&mut tok_host)
        .map_err(|e| anyhow!("batched argmax D->H failed: {e:?}"))?;

    // Post-output_norm hidden `[n, h_mtp]` for K>=2 chaining.
    let mut hidden_host = vec![0.0f32; n * h_mtp];
    buf.scratch.copy_to_host(&mut hidden_host)
        .map_err(|e| anyhow!("batched output_norm D->H failed: {e:?}"))?;

    if !chained {
        buf.d0_hidden_rows = n;
    }

    let mut out = Vec::with_capacity(n);
    for s in 0..n {
        out.push(MtpDraftResultGemma4 {
            token_id: tok_host[s] as u32,
            hidden_state: Some(hidden_host[s * h_mtp..(s + 1) * h_mtp].to_vec()),
        });
    }
    Ok(out)
}
