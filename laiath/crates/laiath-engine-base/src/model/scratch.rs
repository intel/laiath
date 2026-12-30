// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Per-forward-pass scratch buffers (peer-shared, arch-neutral).
//!
//! Issue #643. ScratchBuffers and its lazy-allocation `ensure_*` /
//! `alloc_soa` methods are consumed by both `forward_qwen` and
//! `forward_gemma4`. This file owns the type definition and ALL of
//! its impl blocks in one place.
//!
//! Previously split across `forward_types.rs` (struct + ensure_*) and
//! `forward_int4_types.rs` (alloc_soa). The split was an accident of
//! extraction history, not a responsibility boundary.

#[cfg(feature = "sycl")]
use anyhow::Result;
#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
#[cfg(feature = "sycl")]
use crate::model::weights::ModelWeights;
#[cfg(feature = "sycl")]
use crate::model::config::ModelArch;
#[cfg(any(feature = "sycl", test))]
use crate::model::utils::{CASCADE_VERIFY_M, MAX_CHUNK_TOTAL};
#[cfg(feature = "sycl")]
use crate::model::forward_result::MAX_TOP_LOGPROBS_K;

#[cfg(feature = "sycl")]
pub struct ScratchBuffers {
    // Main hidden state and scratch
    pub(crate) hidden: DeviceBuffer<f32>,       // [seq, hidden]
    pub scratch: DeviceBuffer<f32>,      // [seq, hidden] for norm output / attn input
    pub scratch2: DeviceBuffer<f32>,     // [seq, hidden] for ffn input
    pub attn_out: DeviceBuffer<f32>,     // [seq, hidden] for attention output

    // GDN buffers
    pub qkv: DeviceBuffer<f32>,          // [seq, 8192] for QKV projection
    pub(crate) qkv_conv: DeviceBuffer<f32>,     // [8192, seq] for conv1d (channels-first)
    pub(crate) q_expanded: DeviceBuffer<f32>,   // [seq, 32, 128] for Q expanded to v_heads
    pub(crate) k_expanded: DeviceBuffer<f32>,   // [seq, 32, 128] for K expanded to v_heads
    pub alpha: DeviceBuffer<f32>,        // [seq, 32] for alpha projection
    pub beta: DeviceBuffer<f32>,         // [seq, 32] for beta projection
    pub gate: DeviceBuffer<f32>,         // [seq, 4096] for z gate
    pub gdn_state: DeviceBuffer<f32>,    // [32, 128, 128] for recurrent state
    pub gdn_out: DeviceBuffer<f32>,      // [seq, 32, 128] for GDN output
    pub norm_buf: DeviceBuffer<f32>,     // [seq*32, 128] for norm output
    pub conv_state_gpu: DeviceBuffer<f32>,   // [8192, 3] for conv1d state on GPU
    pub conv_state_new: DeviceBuffer<f32>,   // [8192, 3] for updated conv1d state

    // FA buffers
    pub fa_q_gate: DeviceBuffer<f32>,    // [seq, 8192] for Q+gate projection
    pub fa_q: DeviceBuffer<f32>,         // [seq, 16, 256] for Q
    pub fa_k: DeviceBuffer<f32>,         // [seq, 2, 256] for K
    pub fa_v: DeviceBuffer<f32>,         // [seq, 2, 256] for V
    pub fa_gate: DeviceBuffer<f32>,      // [seq, 16, 256] for gate
    pub fa_out: DeviceBuffer<f32>,       // [seq, 16, 256] for attention output

    // FA bf16 scratch for the HD=256 causal kernel — allocated lazily the first
    // time a prefill at seq_len > 256 && head_dim == 256 needs it. Shared
    // across all FA layers in that prefill.
    pub(crate) fa_qbf16: Option<DeviceBuffer<u16>>,     // [seq, n_heads, 256] bf16
    // Hadamard rotation scratch (C-ROTBUF): sites copy their input here, rotate in place
    // and feed the rotated matmuls from it. Rows x width f32, grown lazily; `None` for
    // models without `prism.hadamard.*`.
    pub(crate) rot: Option<DeviceBuffer<f32>>,
    pub(crate) fa_kbf16: Option<DeviceBuffer<u16>>,     // [seq, n_kv,    256] bf16
    pub(crate) fa_vbf16: Option<DeviceBuffer<u16>>,     // [seq, n_kv,    256] bf16
    pub(crate) fa_obf16: Option<DeviceBuffer<u16>>,     // [seq, n_heads, 256] bf16
    pub(crate) fa_alpha_ones: Option<DeviceBuffer<f32>>, // [n_heads,     256] all 1.0
    // Gemma 4 FA HD=512 prefill scratch (oneDNN BMM1+softmax+BMM2).
    // Allocated lazily on first FA prefill via `ensure_fa_hd512_scratch`.
    pub(crate) fa_q_htd_bf16:  Option<DeviceBuffer<u16>>, // [n_heads, T, 512] bf16
    pub(crate) fa_k_htd_bf16:  Option<DeviceBuffer<u16>>, // [n_heads, T, 512] bf16 (post-repeat)
    pub(crate) fa_v_htd_bf16:  Option<DeviceBuffer<u16>>, // [n_heads, T, 512] bf16 (post-repeat)
    pub(crate) fa_scores_f32:  Option<DeviceBuffer<f32>>, // [n_heads, T, T] f32
    pub(crate) fa_probs_bf16:  Option<DeviceBuffer<u16>>, // [n_heads, T, T] bf16
    pub(crate) fa_out_htd_f32: Option<DeviceBuffer<f32>>, // [n_heads, T, 512] f32

    // MoE buffers
    pub(crate) router_logits: DeviceBuffer<f32>,  // [256] router output (f32 for SMOE)
    pub(crate) top_k_indices: DeviceBuffer<i32>,  // [8] top-k expert indices
    pub(crate) top_k_weights: DeviceBuffer<f32>,  // [8] top-k expert weights
    pub(crate) expert_gate: DeviceBuffer<f32>,    // [512] expert gate projection
    pub(crate) expert_up: DeviceBuffer<f32>,      // [512] expert up projection
    pub(crate) expert_act: DeviceBuffer<f32>,     // [512] expert activation
    pub(crate) expert_down: DeviceBuffer<f32>,    // [hidden] expert down projection
    /// MoE SSD-offload scattered-path multi-expert scratch (fixes a
    /// pre-existing under-allocation: `expert_act`/`expert_down` above are
    /// sized for ONE expert, but the SSD scattered gate+up+swiglu / down
    /// kernels write `n_used` experts' worth of rows in a single dispatch).
    /// Sized [n_used * intermediate] / [n_used * hidden] f32. Lazily
    /// allocated via `ensure_moe_scattered_scratch`.
    pub(crate) moe_scattered_act_f32: Option<DeviceBuffer<f32>>,
    pub(crate) moe_scattered_down_f32: Option<DeviceBuffer<f32>>,
    /// MiniCPM5 expert-grouped prefill arm scratch (WP-PF1); lazily grown.
    pub(crate) moe_mc5_grouped: Minicpm5GroupedScratch,
    /// WP-DK1 (MiniCPM5 m=1 decode launch fusion). Set only by `decode.rs`;
    /// every other path (prefill, chunked, verify) leaves them false.
    /// `dk1_scratch_f32_fresh`: the f32 `scratch` already holds the widened
    /// bf16 post-norm (K1 f32out), so `fa_qkv_rope_minicpm5` skips its resync.
    pub(crate) dk1_scratch_f32_fresh: bool,
    /// `dk1_k2`: no f32 `fa_out` reader remains, so the FA gate-apply writes
    /// bf16 straight into `gate_bf16` (K2).
    pub(crate) dk1_k2: bool,
    /// H1 per-token paged-KV-write bundle `[k,v,bt] * n_fa ++ [pos, nblk]`.
    pub(crate) dk1_kv_bundle: Option<DeviceBuffer<u64>>,
    /// Gemma 4 batched-MoE scratch. Sized [total_hits * intermediate] f32 —
    /// holds per-(token,expert) gate-up-geglu output across the prefill.
    /// Lazy: only allocated on first entry to the Gemma 4 MoE batched path.
    pub(crate) gemma4_moe_act_buf: Option<DeviceBuffer<f32>>,
    /// Gemma 4 batched-MoE scratch. Sized [total_hits * hidden] f32 — holds
    /// per-(token,expert) down output before the scatter weighted-add.
    pub(crate) gemma4_moe_down_out: Option<DeviceBuffer<f32>>,
    /// Gemma 4 GPU-side bucketing outputs. All sized [total_hits] (= seq * top_k).
    /// Replaces the host-side D2H + bucket + H2D round-trip that was the
    /// single biggest source of the second-scale bubble in Compute WL —
    /// each `copy_to_host` blocked the host until ALL prior GPU work
    /// completed, draining the queue once per layer × 30 layers.
    pub(crate) gemma4_moe_flat_tokidx: Option<DeviceBuffer<i32>>,
    pub(crate) gemma4_moe_flat_wgt:    Option<DeviceBuffer<f32>>,
    pub(crate) gemma4_moe_eidx_per_row: Option<DeviceBuffer<i32>>,
    /// Gemma 4 grouped MoE (batched verify / draft, T rows): bf16 copy of the
    /// normed input rows `[T, hidden]`, the identity row index `[T]` that copy
    /// is gathered with, and the bucket kernel's hit-expert list
    /// `[n_experts]` with its length `[1]`. Grow-only.
    pub(crate) gemma4_moe_grp_in_bf16: Option<DeviceBuffer<u16>>,
    pub(crate) gemma4_moe_grp_row_ids: Option<DeviceBuffer<i32>>,
    pub(crate) gemma4_moe_active_experts: Option<DeviceBuffer<i32>>,
    pub(crate) gemma4_moe_active_count: Option<DeviceBuffer<i32>>,
    pub moe_accum: DeviceBuffer<f32>,      // [hidden] accumulated MoE output
    // Shared-expert scratch. Sized for seq_len so the prefill path can run
    // one dense GEMM per projection instead of a per-token loop. Per-token
    // decode uses just row 0 of each.
    pub(crate) shared_gate_out: DeviceBuffer<f32>,    // [seq_len, intermediate]
    pub(crate) shared_up_out: DeviceBuffer<f32>,      // [seq_len, intermediate]
    pub(crate) shared_act: DeviceBuffer<f32>,         // [seq_len, intermediate]
    pub(crate) shared_down: DeviceBuffer<f32>,        // [seq_len, hidden]
    pub(crate) shared_gate_scalar: DeviceBuffer<f32>, // [seq_len] sigmoid-gate per token

    // Position IDs for RoPE. Widened to 3 axes (M-RoPE: temporal, height,
    // width) — Phase 3, image-support epic. Row-major by axis:
    // `[axis0(T) seq..., axis1(H) seq..., axis2(W) seq...]`, total
    // `3*seq` i32s. RoPE kernels read all 3 axes via `mrope_axis_of_slot`
    // (element_wise.cpp); for text-only requests `compute_mrope_position_ids`
    // (forward/qwen/mrope.rs) returns 3 identical `0..seq_len` copies, so
    // this is bit-identical to the pre-M-RoPE single-axis behavior.
    pub positions: DeviceBuffer<i32>,    // [3*seq]

    /// M-RoPE frequency-slot split `[T, H, W]` device constant (Phase 5e,
    /// image-support epic). Uploaded once at alloc time from
    /// `weights.config.rope.fa.mrope_section` (falls back to
    /// `QWEN35_VL_MROPE_SECTION` when the model's rope config carries no
    /// M-RoPE section, e.g. non-VL archs — the `_mrope` kernels are only
    /// ever dispatched on the Qwen3.5/3.6 FA arm, so the fallback value is
    /// never actually read on those archs). Read-only for the life of this
    /// instance; small (3 i32s), so no lazy `ensure_*`/grow machinery.
    pub mrope_section: DeviceBuffer<i32>, // [3]

    // LM head
    pub logits: DeviceBuffer<f32>,       // [vocab_size]
    // Sparse Q6_K LM-head gather (ADR-019, opt-in via LAIATH_SPARSE_LM_HEAD):
    // row indices to gather when the grammar mask allows few enough tokens.
    // Sized for the full vocab; only the first `n_rows` entries are used per
    // decode step. Persistent (not per-step-allocated) — mirrors the
    // `logits`/`argmax_out` pattern.
    pub(crate) row_idx: DeviceBuffer<u32>,      // [vocab_size]

    // === int4-pure extensions (compiled out on default path) ===

    // bf16 activation shadows
    pub(crate) hidden_bf16: Option<DeviceBuffer<u16>>,
    pub scratch_bf16: Option<DeviceBuffer<u16>>,
    pub(crate) scratch2_bf16: Option<DeviceBuffer<u16>>,
    pub attn_out_bf16: Option<DeviceBuffer<u16>>,
    pub(crate) moe_accum_bf16: Option<DeviceBuffer<u16>>,
    /// One-shot hand-off flags: the producer of `scratch` / `scratch2` (qwen4moe prefill `hc_up_collapse`) also wrote
    /// the RNE bf16 copy into `scratch_bf16` / `scratch2_bf16`; the next consumer may take it instead of restaging
    /// (layers/gdn.rs chunked stage 1, qwen4moe_moe.rs shared expert) and clears the flag.
    pub(crate) scratch_bf16_fresh: bool,
    pub(crate) scratch2_bf16_fresh: bool,
    /// ADR-007 Phase 5 dense-FFN decode fast path, variant `a`: bf16 shadow of
    /// `shared_act` (the f32 SwiGLU output, down-projection's input). Only
    /// covers the `m<=64` fast-path row band, not the full seq_len.
    pub(crate) shared_act_bf16: Option<DeviceBuffer<u16>>,

    // GDN bf16 shadows
    pub(crate) qkv_bf16: Option<DeviceBuffer<u16>>,
    /// GDN prefill (seq>1) bf16 conv-chain scratch: channels-first [qkv_dim,
    /// seq] bf16 transpose target. Aliases the dead f32 `qkv` donor
    /// (borrow_bytes) — zero owning bytes. Only used by the
    /// `LAIATH_GDN_PREFILL_BF16` path; `None` when bf16 is off.
    pub(crate) qkv_conv_bf16: Option<DeviceBuffer<u16>>,
    pub(crate) q_expanded_bf16: Option<DeviceBuffer<u16>>,
    pub(crate) k_expanded_bf16: Option<DeviceBuffer<u16>>,
    pub(crate) alpha_bf16: Option<DeviceBuffer<u16>>,
    pub(crate) beta_bf16: Option<DeviceBuffer<u16>>,
    pub(crate) gate_bf16: Option<DeviceBuffer<u16>>,
    pub(crate) gdn_out_bf16: Option<DeviceBuffer<u16>>,
    pub(crate) norm_buf_bf16: Option<DeviceBuffer<u16>>,
    pub gdn_state_bf16: Option<DeviceBuffer<u16>>,
    pub conv_state_gpu_bf16: Option<DeviceBuffer<u16>>,
    pub(crate) conv_state_new_bf16: Option<DeviceBuffer<u16>>,

    // SDP chunked decode. `cascade_part_regions` = how many MAX_CHUNK_TOTAL*
    // CASCADE_VERIFY_M*n_heads*head_dim session-regions sdp_part_* hold:
    // MAX_CASCADE_N for the batched cascade instance (seq_len≤MAX_CASCADE_N),
    // 1 (region-0 only) for prefill/single-decode instances. A non-batched
    // instance MUST NOT be used for an N-session cascade call.
    pub(crate) cascade_part_regions: usize,
    pub(crate) sdp_part_out: DeviceBuffer<f32>,
    pub(crate) sdp_part_max: DeviceBuffer<f32>,
    pub(crate) sdp_part_lse: DeviceBuffer<f32>,

    // Cascade N-session-batched tail phase1: per-session device arrays
    // (pool/block-table pointers + attend_len/chunk_num), uploaded per FA layer.
    pub(crate) cascade_tail_k_ptrs: DeviceBuffer<u64>,   // *const u16 per session
    pub(crate) cascade_tail_v_ptrs: DeviceBuffer<u64>,
    pub(crate) cascade_tail_bt_ptrs: DeviceBuffer<u64>,  // *const i32 per session
    pub(crate) cascade_tail_attend: DeviceBuffer<i32>,   // attend_len per session
    pub(crate) cascade_tail_chunkn: DeviceBuffer<i32>,   // chunk_num_tail per session

    // MoE group-GEMM scratch (bf16)
    pub(crate) moe_g_in_bf16: DeviceBuffer<u16>,
    pub(crate) moe_g_gate_bf16: DeviceBuffer<u16>,
    pub(crate) moe_g_up_bf16: DeviceBuffer<u16>,
    pub(crate) moe_g_down_bf16: DeviceBuffer<u16>,

    // MoE batched router
    pub(crate) moe_g_logits: DeviceBuffer<f32>,
    pub(crate) moe_g_topk_idx: DeviceBuffer<i32>,
    pub(crate) moe_g_topk_wgt: DeviceBuffer<f32>,
    pub(crate) moe_g_topk_raw_smoe: Option<DeviceBuffer<f32>>, // SMOE raw logits
    pub(crate) moe_g_chunks: DeviceBuffer<i32>,
    // WS-DPAS descriptor scratch for the high-nt (WS) MoE experts. Held
    // separate from moe_g_chunks: that buffer carries the CHUNKED (low-nt)
    // descriptor and is LIVE across BOTH gate/up and down stages, so the WS
    // descriptor (the HIGH-nt experts) needs its own persistent buffer.
    // Sized the same as moe_g_chunks; worst case the WS triples fit well
    // below seq_len*n_experts_used*3. Was gpu.alloc'd per layer × chunk.
    pub(crate) moe_g_ws_chunks: DeviceBuffer<i32>,
    // USM-copy-elimination experiment: a SECOND WS descriptor buffer for the
    // down stage. moe_g_ws_chunks is reused within a layer (gate/up writes it,
    // the WS gate/up GEMMs read it async, then the down stage rebuilds+writes
    // it). The old copy_from_host(...).wait() at the down site accidentally
    // serialized that by draining the gate/up GEMMs first. With a direct
    // host write (no wait), the down-stage write would race the still-async
    // gate/up GEMM reads (WAR hazard -> torn descriptor). Giving the down
    // stage its OWN buffer makes the two descriptors disjoint, eliminating
    // the intra-layer WAR. Same size as moe_g_ws_chunks.
    pub(crate) moe_g_ws_chunks_dn: DeviceBuffer<i32>,
    // R97e: persistent inverse-perm scatter scratch for MoE V2 path
    // (LAIATH_MOE_SCATTER_V2=1, the default). Was being gpu.alloc'd inside
    // moe_forward_prefill_kquant_hybrid every layer × chunk.
    pub(crate) moe_g_inv_perm: DeviceBuffer<i32>,
    pub(crate) moe_g_inv_weight: DeviceBuffer<f32>,
    // R97h: persistent expert offset/counts buffers for GPU-side MoE bucket
    // pass. Eliminates the host D2H+CPU+H2D round trip.
    pub(crate) moe_g_expert_offset: DeviceBuffer<i32>,  // [n_experts+1]
    pub(crate) moe_g_expert_counts: DeviceBuffer<i32>,  // [n_experts]
    // R97n: persistent USM arrays of per-expert pointers for batched dequant.
    // Sized for max(n_experts) entries; only n_active prefix used per call.
    // Each is `n_experts × sizeof(ptr)` = 256 × 8 = 2 KB on x86_64.
    pub(crate) moe_g_dq_d_ptrs:    DeviceBuffer<u64>, // *const u16 (fp16 d)
    pub(crate) moe_g_dq_dmin_ptrs: DeviceBuffer<u64>, // *const u16 (fp16 dmin)
    pub(crate) moe_g_dq_sc_ptrs:   DeviceBuffer<u64>, // *const u8
    pub(crate) moe_g_dq_qh_ptrs:   DeviceBuffer<u64>, // *const u8 (Q5_K only)
    pub(crate) moe_g_dq_qs_ptrs:   DeviceBuffer<u64>, // *const u8
    pub(crate) moe_g_dq_out_ptrs:  DeviceBuffer<u64>, // *mut u16 (bf16)
    /// R97n: persistent bf16 weight scratch for batched dequant. LAZY —
    /// only allocated when LAIATH_MOE_BATCHED_DEQUANT=1 is set (default OFF).
    /// At ~128 MB per ScratchBuffers instance × 32 chunks worth of state
    /// across decode/prefill caches it inflated VRAM budget by ~5 GB and
    /// broke WL-01 mem-peak gate (R97p WL-CI sweep). Now Option<>; allocation
    /// happens in moe.rs:moe_forward_prefill_kquant_hybrid only when the
    /// path is taken.
    pub(crate) moe_g_dq_scratch:   Option<DeviceBuffer<u16>>, // bf16
    pub(crate) moe_g_dq_scratch_n_experts_cap: usize, // current capacity in experts (gate/up shape: N_max=2048, K=2048)

    // GPU argmax scratch
    pub argmax_out: DeviceBuffer<i32>,

    // #512 streaming-logprobs scratch (single-session m=1, k<=20). Allocated
    // small (a handful of entries); only touched when `want_logprobs` is set.
    pub(crate) logprobs_lse: DeviceBuffer<f32>,    // [1]
    pub(crate) logprobs_ids: DeviceBuffer<i32>,    // [MAX_TOP_LOGPROBS_K]
    pub(crate) logprobs_logits: DeviceBuffer<f32>, // [MAX_TOP_LOGPROBS_K]

    /// Contiguous-arena owner for the large seq-scaling activation buffers
    /// (the 7 GDN donors + main4 f32 + 5 bf16 shadows) on the bf16-prefill
    /// path (LAIATH_GDN_PREFILL_BF16=1). When set, those 16 buffers are
    /// non-owning `borrow_bytes` aliases into this ONE owning allocation, so
    /// the L0 runtime sees one contiguous block instead of ~16 scattered
    /// allocs — eliminating the heap fragmentation that defeated the FADONOR
    /// donor-shrink. `None` on the default (gate-OFF) path: there each of
    /// those buffers is its own owning `gpu.alloc` (byte-identical f32 path).
    ///
    /// MUST be the LAST field so it drops AFTER all the alias fields above
    /// (Rust drops struct fields in declaration order; the aliases are
    /// `owns == false` no-op drops, but declaring the owner last keeps the
    /// invariant explicit and robust to future field reordering).
    pub(crate) _arena: Option<DeviceBuffer<u8>>,

    /// P2 (MTP-scratch unified arena): byte length of the F32 REGION of
    /// `_arena` — i.e. everything up to (not including) the bf16-shadow
    /// carve. Widened past the donors'+main4's own natural usage
    /// (`f32_region_bytes`) whenever `alloc_soa_opt_scoped`'s
    /// `mtp_bp_reserve` argument exceeds it, so MTP's own bp_* scratch
    /// (`mtp_qwen.rs::acquire_bp_scratch`) can `borrow_bytes` a
    /// same-or-larger region without shrinking any live donor/main4
    /// buffer. Always computed, including when `_arena` is `None` (the
    /// arena-OFF path) — meaningless there, and unreachable, since the only
    /// reader is `mtp_bp_region`, which returns `None` without it.
    pub(crate) arena_phase_bytes: usize,

    /// Exact running tally of bytes currently retagged `Tag::Other →
    /// Tag::Scratch` for this instance. Initialised at construction to the
    /// sum of `size_bytes()` over every OWNING field (aliases excluded —
    /// their `owns()` is false). Kept exactly equal to the live retagged
    /// total: every lazy `ensure_*` grow that reallocates an owning
    /// `Option<DeviceBuffer>` field decrements by the freed old bytes and
    /// increments by the allocated new bytes. `impl Drop` emits the
    /// symmetric `memtrace_free!(scratch.alloc_soa, scratch_tagged_bytes)`
    /// (Scratch→Other) BEFORE the per-field `DeviceBuffer::Drop`s subtract
    /// from Other, so Other returns to baseline after teardown.
    pub(crate) scratch_tagged_bytes: usize,

    /// qwen4exp FA-with-indexer decode scratch (WP5c2); allocated lazily by
    /// `forward::qwen4exp_attn::fa_indexer_decode`, `None` on every other arch.
    pub(crate) qwen4exp_attn: Option<crate::model::forward::qwen4exp_attn::Qwen4ExpAttnScratch>,
    /// qwen4exp decode MoE scratch (WP5b1); allocated lazily by `Qwen4ExpMoeScratch::ensure`.
    pub(crate) qwen4exp_moe: Option<crate::model::forward::qwen4exp_moe::Qwen4ExpMoeScratch>,
    /// qwen4exp decode body scratch (WP5b2: hc streams, PLE); allocated lazily by `decode_step_qwen4exp`.
    pub(crate) qwen4exp_dec: Option<crate::model::forward::qwen4exp::Qwen4ExpDecodeScratch>,
    /// qwen4exp prefill body-chunk scratch (WP6a); allocated lazily by `prefill_qwen4exp`.
    pub(crate) qwen4exp_pf: Option<crate::model::forward::qwen4exp_prefill::Qwen4ExpPrefillScratch>,
    /// qwen4moe FA-with-indexer decode scratch (WP4); allocated lazily by `qwen4moe_attn::fa_indexer_decode`.
    pub qwen4moe_attn: Option<crate::model::forward::qwen4moe_attn::Qwen4MoeAttnScratch>,
    /// qwen4moe decode body + MoE scratch (WP4: hc streams, PLE, IQ4_XS route); allocated lazily by `decode_step_qwen4moe`.
    pub qwen4moe_dec: Option<crate::model::forward::qwen4moe::Qwen4MoeDecodeScratch>,
    /// qwen4moe prefill body-chunk scratch (WP5); allocated lazily by `prefill_qwen4moe`.
    pub(crate) qwen4moe_pf: Option<crate::model::forward::qwen4moe_prefill::Qwen4MoePrefillScratch>,
}

/// Grow-aware lazy (re)allocation with exact Scratch-tag accounting.
///
/// If `slot` is None or too small for `need_elems`, this:
///   1. (grow case) emits `memtrace_free!(scratch.alloc_soa, old_bytes)`
///      to retag the OLD buffer's bytes Scratch→Other, and decrements
///      `*tally`, BEFORE the reassignment drops the old owning buffer
///      (whose `DeviceBuffer::Drop` then subtracts old_bytes from Other —
///      Other nets to zero for the old buffer);
///   2. allocates the new buffer (parks new_bytes in Other via the FFI
///      seam);
///   3. emits `memtrace_alloc!(scratch.alloc_soa, new_bytes)` to retag
///      Other→Scratch, and increments `*tally`.
///
/// The freshly-allocated buffer always `owns()` (it comes from
/// `gpu.alloc`), so its bytes belong in the Scratch tally — no alias
/// exclusion needed here.
#[cfg(feature = "sycl")]
fn ensure_tagged<T: Copy>(
    slot: &mut Option<DeviceBuffer<T>>,
    need_elems: usize,
    tally: &mut usize,
    gpu: &GpuDevice,
) -> Result<(), anyhow::Error> {
    if slot.as_ref().map_or(true, |b| b.len() < need_elems) {
        // Retag the OLD buffer's bytes Scratch→Other and drop the tally
        // BEFORE the reassignment frees it against Other (its Drop runs
        // when `*slot = Some(new)` overwrites the old value).
        if let Some(old) = slot.as_ref() {
            let old_bytes = old.size_bytes();
            memtrace_free!(scope = "scratch.alloc_soa", bytes = old_bytes, device = "gpu");
            *tally -= old_bytes;
        }
        let new = gpu.alloc::<T>(need_elems)?;
        let new_bytes = new.size_bytes();
        memtrace_alloc!(scope = "scratch.alloc_soa", bytes = new_bytes, device = "gpu");
        *tally += new_bytes;
        *slot = Some(new);
    }
    Ok(())
}

/// MiniCPM5 expert-grouped prefill buffers (WP-PF1), sized for `rows =
/// seq_len * n_used` sorted (token, slot) rows. Grow-only, lazily allocated by
/// `ensure`; `tally` is its own byte count (not folded into the arena tally).
#[cfg(feature = "sycl")]
#[derive(Default)]
pub(crate) struct Minicpm5GroupedScratch {
    /// perm[i] = token id of sorted row i.
    pub(crate) perm: Option<DeviceBuffer<i32>>,
    /// inv_perm[t * n_used + k] = sorted row of token t's k-th slot.
    pub(crate) inv_perm: Option<DeviceBuffer<i32>>,
    /// expert_offset[e] = first sorted row of expert e (n_experts + 1 entries).
    pub(crate) expert_offset: Option<DeviceBuffer<i32>>,
    pub(crate) in_bf16: Option<DeviceBuffer<u16>>,
    pub(crate) act_bf16: Option<DeviceBuffer<u16>>,
    /// Down GEMM output in expert-sorted row order [rows, hidden].
    pub(crate) down_sorted: Option<DeviceBuffer<f32>>,
    /// Down rows back in (token, slot) order [rows, hidden].
    pub(crate) down_rows: Option<DeviceBuffer<f32>>,
    pub(crate) tally: usize,
}

#[cfg(feature = "sycl")]
impl Minicpm5GroupedScratch {
    pub(crate) fn ensure(
        &mut self,
        gpu: &GpuDevice,
        rows: usize,
        n_experts: usize,
        inter: usize,
        hidden: usize,
    ) -> Result<(), anyhow::Error> {
        let t = &mut self.tally;
        ensure_tagged(&mut self.perm, rows, t, gpu)?;
        ensure_tagged(&mut self.inv_perm, rows, t, gpu)?;
        ensure_tagged(&mut self.expert_offset, n_experts + 1, t, gpu)?;
        ensure_tagged(&mut self.in_bf16, rows * hidden, t, gpu)?;
        ensure_tagged(&mut self.act_bf16, rows * inter, t, gpu)?;
        ensure_tagged(&mut self.down_sorted, rows * hidden, t, gpu)?;
        ensure_tagged(&mut self.down_rows, rows * hidden, t, gpu)?;
        Ok(())
    }
}

#[cfg(feature = "sycl")]
impl ScratchBuffers {
    /// Grow the Hadamard rotation scratch to `rows * width` f32 (decode 1 x 17408;
    /// prefill m_bucket x 17408; 6144-wide for ssm_out / attn_output). Grow-only.
    pub(crate) fn ensure_rot(
        &mut self,
        gpu: &GpuDevice,
        rows: usize,
        width: usize,
    ) -> Result<(), anyhow::Error> {
        ensure_tagged(&mut self.rot, rows * width, &mut self.scratch_tagged_bytes, gpu)
    }

    /// Lazily allocate bf16 FA scratch for the HD=256 causal kernel and
    /// prime `fa_alpha_ones` to all 1.0. Idempotent: if called twice at the
    /// same or smaller seq_len, returns without reallocating.
    pub(crate) fn ensure_fa_bf16(
        &mut self,
        gpu: &GpuDevice,
        seq_len: usize,
        w: &impl super::config::ModelParams,
    ) -> Result<(), anyhow::Error> {
        let n_heads = w.n_heads();
        // Gemma 4 hybrid layers: SWA layers use head_dim=256/n_kv=8;
        // FA layers use head_dim=512/n_kv=2. Allocate the bf16 mirrors
        // at the envelope across both so either layer type fits.
        let (q_per_token, kv_per_token, alpha_dim) =
            if let Some(g4) = w.config().gemma4.as_ref() {
                let q_swa  = n_heads * g4.swa_head_dim;
                let q_fa   = n_heads * g4.fa_head_dim;
                let kv_swa = g4.swa_kv_heads * g4.swa_head_dim;
                let kv_fa  = g4.fa_kv_heads  * g4.fa_head_dim;
                let q  = q_swa.max(q_fa);
                let kv = kv_swa.max(kv_fa);
                // alpha_ones is [n_heads, head_dim]; envelope = max head_dim.
                let alpha = n_heads * g4.swa_head_dim.max(g4.fa_head_dim);
                (q, kv, alpha)
            } else {
                let head_dim = w.head_dim();
                let n_kv = w.n_kv_heads();
                (n_heads * head_dim, n_kv * head_dim, n_heads * head_dim)
            };
        // AMORTIZED growth (decode host-bubble fix). At decode the caller passes
        // `seq_len = seq_k = pos_start + seq_q`, which grows by 1 EVERY token. A
        // raw `ensure_tagged` then reallocates these seq_k-sized bf16 envelopes
        // (q/k/v/o, up to ~hundreds of MB at long context) on EVERY decode token
        // — each `gpu.alloc` + `Drop`-free is a synchronous Level-Zero call that
        // drains the in-order queue, stalling the GPU between dispatches. Measured
        // ~140 ms of malloc/free per token at 24K (the dominant decode host bubble
        // / ~50% util). Round the requested length up to a coarse granularity so a
        // realloc happens at most once per `FA_BF16_GROW_GRAIN` tokens, not every
        // token. The extra headroom is bounded (≤ grain × per_token bytes) and is
        // reused for the rest of the generation. (These envelopes back only the
        // seq_q>4 chunk-N FA prefill / SWA-paged paths; seq_q=1 decode never reads
        // them — but the V-norm `fa_alpha_ones` below shares this call, so we keep
        // one ensure and just stop it from thrashing.)
        const FA_BF16_GROW_GRAIN: usize = 2048;
        let seq_cap = seq_len.div_ceil(FA_BF16_GROW_GRAIN) * FA_BF16_GROW_GRAIN;
        let qbytes = seq_cap * q_per_token;
        let kvbytes = seq_cap * kv_per_token;
        ensure_tagged(&mut self.fa_qbf16, qbytes, &mut self.scratch_tagged_bytes, gpu)?;
        ensure_tagged(&mut self.fa_kbf16, kvbytes, &mut self.scratch_tagged_bytes, gpu)?;
        ensure_tagged(&mut self.fa_vbf16, kvbytes, &mut self.scratch_tagged_bytes, gpu)?;
        ensure_tagged(&mut self.fa_obf16, qbytes, &mut self.scratch_tagged_bytes, gpu)?;
        // fa_alpha_ones has the extra host-copy (prime to 1.0) so it can't
        // use the generic helper, but the retag discipline is identical:
        // free old (Scratch→Other) BEFORE the reassignment drops it, then
        // alloc new (Other→Scratch). Owned f32 buffer.
        if self.fa_alpha_ones.as_ref().map_or(true, |b| b.len() < alpha_dim) {
            if let Some(old) = self.fa_alpha_ones.as_ref() {
                let old_bytes = old.size_bytes();
                memtrace_free!(scope = "scratch.alloc_soa", bytes = old_bytes, device = "gpu");
                self.scratch_tagged_bytes -= old_bytes;
            }
            let alpha = gpu.alloc::<f32>(alpha_dim)?;
            let alpha_host = vec![1.0f32; alpha_dim];
            alpha.copy_from_host(&alpha_host)?;
            let new_bytes = alpha.size_bytes();
            memtrace_alloc!(scope = "scratch.alloc_soa", bytes = new_bytes, device = "gpu");
            self.scratch_tagged_bytes += new_bytes;
            self.fa_alpha_ones = Some(alpha);
        }
        Ok(())
    }

    /// Lazily allocate Gemma 4 FA HD=512 prefill scratch (oneDNN BMM1+softmax+BMM2).
    ///
    /// All buffers are sized as a function of `(n_heads, seq_len, head_dim)`
    /// for the 5 FA layers — same shape across layers, so one allocation per
    /// prefill. Idempotent: if a previous call sized them >= the request, no
    /// reallocation. Otherwise grows.
    ///
    /// Layout:
    ///   q_htd:  [n_heads, T, D] bf16   Q in head-major (post transpose+cast)
    ///   k_htd:  [n_heads, T, D] bf16   K post repeat-to-n_heads (GQA expand)
    ///   v_htd:  [n_heads, T, D] bf16   V post repeat-to-n_heads
    ///   scores: [n_heads, T, T] f32    Q @ K^T output
    ///   probs:  [n_heads, T, T] bf16   causal-scale-softmax output
    ///   out:    [n_heads, T, D] f32    P @ V output (pre-transpose-back)
    pub(crate) fn ensure_fa_hd512_scratch(
        &mut self,
        gpu: &GpuDevice,
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), anyhow::Error> {
        let qkv_need    = n_heads * seq_len * head_dim;
        let scores_need = n_heads * seq_len * seq_len;
        let tally = &mut self.scratch_tagged_bytes;
        ensure_tagged(&mut self.fa_q_htd_bf16, qkv_need, tally, gpu)?;
        ensure_tagged(&mut self.fa_k_htd_bf16, qkv_need, tally, gpu)?;
        ensure_tagged(&mut self.fa_v_htd_bf16, qkv_need, tally, gpu)?;
        ensure_tagged(&mut self.fa_scores_f32, scores_need, tally, gpu)?;
        ensure_tagged(&mut self.fa_probs_bf16, scores_need, tally, gpu)?;
        ensure_tagged(&mut self.fa_out_htd_f32, qkv_need, tally, gpu)?;
        Ok(())
    }

    /// Like `ensure_fa_hd512_scratch` but for chunk-N where K/V cover
    /// `seq_k = pos_start + seq_q` while Q has only `seq_q` rows. Q htd is
    /// sized [n_heads, seq_q, head_dim]; K/V htd are [n_heads, seq_k, head_dim];
    /// scores are [n_heads, seq_q, seq_k]; out is [n_heads, seq_q, head_dim].
    /// Reuses the same DeviceBuffer fields (resizing them if larger needed).
    pub(crate) fn ensure_fa_hd512_scratch_chunked(
        &mut self,
        gpu: &GpuDevice,
        seq_q: usize,
        seq_k: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), anyhow::Error> {
        let q_need      = n_heads * seq_q * head_dim;
        let kv_need     = n_heads * seq_k * head_dim;
        let scores_need = n_heads * seq_q * seq_k;
        let out_need    = n_heads * seq_q * head_dim;
        let tally = &mut self.scratch_tagged_bytes;
        ensure_tagged(&mut self.fa_q_htd_bf16, q_need, tally, gpu)?;
        ensure_tagged(&mut self.fa_k_htd_bf16, kv_need, tally, gpu)?;
        ensure_tagged(&mut self.fa_v_htd_bf16, kv_need, tally, gpu)?;
        ensure_tagged(&mut self.fa_scores_f32, scores_need, tally, gpu)?;
        ensure_tagged(&mut self.fa_probs_bf16, scores_need, tally, gpu)?;
        ensure_tagged(&mut self.fa_out_htd_f32, out_need, tally, gpu)?;
        Ok(())
    }

    /// Lazily allocate Gemma 4 batched-MoE *bucketing* scratch
    /// (flat_tokidx + flat_wgt + eidx_per_row). Idempotent. Sized for
    /// `total_hits = seq_len * top_k`. Resizes if a later prefill has more
    /// hits than the existing buffer.
    ///
    /// NOTE: this NO LONGER allocates `gemma4_moe_act_buf` /
    /// `gemma4_moe_down_out`. Those are consumed ONLY by the `seq_len==1`
    /// fused decode fast path in `moe_forward_gemma4`; the prefill (seq_len>1)
    /// bucket-and-dispatch path writes its gate/up/down outputs directly into
    /// `moe_g_{gate,up,down}_bf16` and never reads act_buf/down_out. Priming
    /// them here grew them to the
    /// prefill chunk size (~46 MB act + ~184 MB down at total_hits=16384)
    /// of dead VRAM on every server. The fast path now primes them on
    /// demand via `ensure_gemma4_moe_fastpath_bufs`.
    pub(crate) fn ensure_gemma4_moe_scratch(
        &mut self,
        gpu: &GpuDevice,
        total_hits: usize,
    ) -> Result<(), anyhow::Error> {
        let tally = &mut self.scratch_tagged_bytes;
        ensure_tagged(&mut self.gemma4_moe_flat_tokidx, total_hits, tally, gpu)?;
        ensure_tagged(&mut self.gemma4_moe_flat_wgt, total_hits, tally, gpu)?;
        ensure_tagged(&mut self.gemma4_moe_eidx_per_row, total_hits, tally, gpu)?;
        Ok(())
    }

    /// Lazily allocate the input-side buffers of the Gemma 4 grouped MoE arm
    /// (the outputs reuse `ensure_gemma4_moe_fastpath_bufs`). `gemma4_moe_grp_row_ids`
    /// holds 0..len, written from the host only when the buffer is (re)allocated.
    pub(crate) fn ensure_gemma4_moe_grouped_bufs(
        &mut self,
        gpu: &GpuDevice,
        rows: usize,
        hidden: usize,
        n_experts: usize,
    ) -> Result<(), anyhow::Error> {
        let tally = &mut self.scratch_tagged_bytes;
        ensure_tagged(&mut self.gemma4_moe_grp_in_bf16, rows * hidden, tally, gpu)?;
        ensure_tagged(&mut self.gemma4_moe_active_experts, n_experts, tally, gpu)?;
        ensure_tagged(&mut self.gemma4_moe_active_count, 1, tally, gpu)?;
        if self.gemma4_moe_grp_row_ids.as_ref().map_or(true, |b| b.len() < rows) {
            ensure_tagged(&mut self.gemma4_moe_grp_row_ids, rows, tally, gpu)?;
            let ids: Vec<i32> = (0..rows as i32).collect();
            let filled = self.gemma4_moe_grp_row_ids.as_ref().map(|b| b.copy_from_host(&ids));
            if let Some(Err(e)) = filled {
                // Drop the buffer so a later call cannot read unwritten ids.
                self.gemma4_moe_grp_row_ids = None;
                return Err(e.into());
            }
        }
        Ok(())
    }

    /// Lazily allocate the MoE SSD-offload scattered-path multi-expert
    /// scratch (`moe_scattered_act_f32` / `moe_scattered_down_f32`), sized
    /// for `n_used` selected experts. Fixes a pre-existing under-allocation:
    /// the single-expert `expert_act`/`expert_down` buffers were being
    /// written with `n_used * {intermediate,hidden}` rows by the scattered
    /// gate+up+swiglu / down kernels (`moe_qwen.rs`'s SSD dispatch), an OOB
    /// write/read of up to 8x the allocated size. Idempotent / grow-only.
    /// Ensure scattered-act and scattered-down scratch buffers are sized for
    /// `n_total` expert-slots (for multi-token: `seq_len * n_used`).
    pub(crate) fn ensure_moe_scattered_scratch(
        &mut self,
        gpu: &GpuDevice,
        n_total: usize,
        intermediate: usize,
        hidden: usize,
    ) -> Result<(), anyhow::Error> {
        let act_need  = n_total * intermediate;
        let down_need = n_total * hidden;
        let tally = &mut self.scratch_tagged_bytes;
        ensure_tagged(&mut self.moe_scattered_act_f32, act_need, tally, gpu)?;
        ensure_tagged(&mut self.moe_scattered_down_f32, down_need, tally, gpu)?;
        Ok(())
    }

    /// Lazily allocate the Gemma 4 batched-MoE fast-path output buffers
    /// (`act_buf` [total_hits×intermediate] + `down_out` [total_hits×hidden]).
    /// Called ONLY from the `seq_len==1` fused decode fast path — the prefill
    /// (seq_len>1) path uses `moe_g_*_bf16` instead and never touches these.
    /// Idempotent / grow-only, same as the bucketing scratch.
    pub(crate) fn ensure_gemma4_moe_fastpath_bufs(
        &mut self,
        gpu: &GpuDevice,
        total_hits: usize,
        intermediate: usize,
        hidden: usize,
    ) -> Result<(), anyhow::Error> {
        let act_need  = total_hits * intermediate;
        let down_need = total_hits * hidden;
        let tally = &mut self.scratch_tagged_bytes;
        ensure_tagged(&mut self.gemma4_moe_act_buf, act_need, tally, gpu)?;
        ensure_tagged(&mut self.gemma4_moe_down_out, down_need, tally, gpu)?;
        Ok(())
    }

    /// P2 (MTP-scratch unified arena): expose this instance's owning
    /// contiguous arena + its f32-region byte length as a borrow target
    /// for MTP's own bp_* per-chunk prefill scratch. Returns `None` when
    /// this instance has no owning arena at all (`arena_on` was false at
    /// construction — no `LAIATH_GDN_PREFILL_BF16` and no live MTP
    /// reserve) — `acquire_bp_scratch` must fall back to its own owning
    /// allocation in that case.
    pub fn mtp_bp_region(&self) -> Option<(&DeviceBuffer<u8>, usize)> {
        self._arena.as_ref().map(|a| (a, self.arena_phase_bytes))
    }
}

// =========================================================================
// impl ScratchBuffers (alloc_soa)
// =========================================================================

/// Pure gating logic for the Stage-3 GDN-only bf16 donor shrink (qkv /
/// q_expanded / k_expanded — see `alloc_soa_opt_scoped`'s `stage3_donor_bf16`
/// local, which calls this). Extracted into its own function so the
/// `seq_len > 64` boundary (R2R nondeterminism guard) can be unit-tested
/// without a `GpuDevice` / `ModelWeights` — see `tests::stage3_donor_bf16_gate_*`
/// below.
#[cfg(feature = "sycl")]
fn stage3_donor_bf16_gate(
    bf16_overlay: bool,
    gdn_prefill_bf16: bool,
    gdn_bf16_prefill_capable: bool,
    seq_len: usize,
) -> bool {
    bf16_overlay && gdn_prefill_bf16 && gdn_bf16_prefill_capable && seq_len > 64
}

/// Pure gating logic for the in-place SwiGLU aliasing of `shared_act` onto
/// `shared_gate_out`'s memory (see the `dense_act_aliases_gate` local in
/// `alloc_soa_opt_scoped`, which calls this). Extracted so the arch gate
/// and the `LAIATH_DENSE_ACT_ALIAS=0` opt-out can be unit-tested without a
/// `GpuDevice` / `ModelWeights` — see `tests::dense_act_aliases_gate_*`
/// below.
#[cfg(feature = "sycl")]
fn dense_act_aliasing_enabled(is_qwen35_dense_arch: bool, alias_env_disabled: bool) -> bool {
    is_qwen35_dense_arch && !alias_env_disabled
}

/// Result of [`mtp_bp_layout`]: total byte size of MTP's `bp_*` scratch
/// region plus the start offset of each of its 12 sub-regions.
#[cfg(feature = "sycl")]
pub struct MtpBpLayout {
    pub bytes: usize,
    pub off: [usize; 12],
}

/// Each sub-region's start offset is padded up to a 4096-byte boundary
/// (NOT the arena's usual 256B carve alignment) — MTP prefill drives
/// batched quant matvecs and an H2D upload from these buffers, and
/// today's owning `gpu.alloc` typically gets >=4096B USM alignment; 256B
/// is not always sufficient for this consumer.
#[cfg(feature = "sycl")]
fn align4096(b: usize) -> usize {
    (b + 4095) & !4095
}

/// Pure split of the contiguous arena's total byte budget into
/// `(phase_bytes, arena_bytes)`: `phase_bytes` is the f32-region floor
/// (the donors'+main4's own natural usage, widened to fit a live MTP
/// reserve if larger), and `arena_bytes = phase_bytes + bf16_region_bytes`
/// is the full owning allocation size when the arena is on. Extracted so
/// `alloc_soa_opt_scoped`'s P2 (MTP-scratch unified arena) byte-neutrality
/// claim — `mtp_bp_reserve == 0` must never change any existing caller's
/// `arena_bytes` — is unit-testable without a `GpuDevice` / `ModelWeights`.
#[cfg(feature = "sycl")]
fn arena_phase_and_total_bytes(
    f32_region_bytes: usize,
    bf16_region_bytes: usize,
    mtp_bp_reserve: usize,
) -> (usize, usize) {
    let phase_bytes = f32_region_bytes.max(mtp_bp_reserve);
    (phase_bytes, phase_bytes + bf16_region_bytes)
}

/// Byte layout of MTP's own `bp_*` per-chunk prefill scratch (12
/// sub-regions), computed as a pure function of the model's attention
/// dims and the requested chunk capacity `cap` (positions). Mirrors the
/// owning-allocation sizes in `mtp_qwen.rs::acquire_bp_scratch`'s fallback
/// path EXACTLY — those `gpu.alloc(cap * ...)` calls just become offsets
/// into one contiguous region here.
///
/// Takes 4 scalar dims rather than `&ModelWeights` (which the original plan
/// text specified) because `ModelWeights` holds live `DeviceView` /
/// `DeviceArena` GPU handles and cannot be constructed without a real
/// `GpuDevice` — a `&ModelWeights`-taking signature would make the
/// device-free unit tests at the bottom of this file impossible. Production
/// callers should use [`mtp_bp_layout_for_weights`] instead of calling this
/// directly, so the dims are read from `ModelWeights` in exactly one place.
///
/// Sub-region order (matches `MtpScratchBuffersQwen35Moe`'s own bp_* field
/// order):
///   0 hidden, 1 embed, 2 enormed, 3 hnormed, 4 concat(2h), 5 fc_out,
///   6 attn_normed, 7 qg(2*n_heads*head_dim), 8 q(n_heads*head_dim),
///   9 k_proj(n_kv*head_dim), 10 v_proj(n_kv*head_dim), 11 pos(i32, cap).
#[cfg(feature = "sycl")]
pub fn mtp_bp_layout(h: usize, n_heads: usize, head_dim: usize, n_kv: usize, cap: usize) -> MtpBpLayout {
    let elems: [usize; 12] = [
        cap * h,                      // 0 hidden
        cap * h,                      // 1 embed
        cap * h,                      // 2 enormed
        cap * h,                      // 3 hnormed
        cap * (h * 2),                // 4 concat
        cap * h,                      // 5 fc_out
        cap * h,                      // 6 attn_normed
        cap * n_heads * head_dim * 2, // 7 qg
        cap * n_heads * head_dim,     // 8 q
        cap * n_kv * head_dim,        // 9 k_proj
        cap * n_kv * head_dim,        // 10 v_proj
        cap,                          // 11 pos (i32, 4 bytes — same width as f32)
    ];
    let mut off = [0usize; 12];
    let mut cursor = 0usize;
    for i in 0..12 {
        off[i] = cursor;
        cursor += align4096(elems[i] * 4);
    }
    MtpBpLayout { bytes: cursor, off }
}

/// [`mtp_bp_layout`] with the 4 attention dims read off `ModelWeights`.
/// The ONLY place those 4 fields are mapped onto `mtp_bp_layout`'s
/// positional args: both production call sites (`acquire_bp_scratch`'s
/// overlay gate and the reserve-byte computation in
/// `forward/qwen/prefill.rs`) go through here, so the mapping (note
/// `head_dim` BEFORE `n_kv`) can't drift between them.
#[cfg(feature = "sycl")]
pub fn mtp_bp_layout_for_weights(w: &ModelWeights, cap: usize) -> MtpBpLayout {
    mtp_bp_layout(w.hidden_size, w.n_heads, w.head_dim, w.n_kv_heads, cap)
}

#[cfg(feature = "sycl")]
impl ScratchBuffers {
    /// Mem-fit reuse (2026-06-14): expose the cascade SDP partial buffers
    /// (`sdp_part_out/max/lse`) as raw device pointers + the region count,
    /// so the batched MTP DRAFT cascade can REUSE this (verify) instance's
    /// partials instead of owning a second copy. Returns `None` unless this
    /// instance was alloc'd as the batched cascade instance
    /// (`cascade_part_regions >= n`), guarding against an OOB write on a
    /// region-0-only (prefill/single-decode) instance.
    pub fn cascade_part_ptrs(&mut self, n: usize) -> Option<(*mut f32, *mut f32, *mut f32)> {
        if self.cascade_part_regions >= n {
            Some((
                self.sdp_part_out.as_mut_ptr(),
                self.sdp_part_max.as_mut_ptr(),
                self.sdp_part_lse.as_mut_ptr(),
            ))
        } else {
            None
        }
    }

    pub fn alloc_soa(gpu: &GpuDevice, seq_len: usize, n_sessions: usize, w: &ModelWeights) -> Result<Self, anyhow::Error> {
        Self::alloc_soa_opt(gpu, seq_len, n_sessions, w, /*allow_fadonor=*/ false, /*mtp_bp_reserve=*/ 0)
    }

    /// Scratch for the N-session multi-M verify (`batched_verify_n_sessions_m_qwen`,
    /// `seq_len = m_total`). The verify GDN chain writes the f32 `qkv` result for
    /// all `m_total` rows, so the GDN-only bf16 donor shrink (`stage3_donor_bf16`,
    /// sound only for the bf16 prefill path) is never applied here: at
    /// m_total > 64 it would size `qkv` for half the rows and the f32 write would
    /// overflow into `qkv_conv` (which hosts `qkv_bf16`) from row m_total/2 on.
    pub(crate) fn alloc_soa_verify(gpu: &GpuDevice, seq_len: usize, n_sessions: usize, w: &ModelWeights) -> Result<Self, anyhow::Error> {
        Self::alloc_soa_opt_scoped(gpu, seq_len, n_sessions, w, /*allow_fadonor=*/ false,
            /*scoped_fullseq_moe=*/ false, /*mtp_bp_reserve=*/ 0, /*gdn_donor_shrink=*/ false,
            /*verify_scratch=*/ true)
    }

    /// `alloc_soa` plus a floor on the SDP partial buffers: `sdp_part_max` / `sdp_part_lse` hold at least
    /// `min_part_slots` floats and `sdp_part_out` `min_part_slots * head_dim`. Used by the muse-glimmer verify
    /// buffer (q_len 16 needs 65536 slots); the decode and prefill sizes of `alloc_soa` are unchanged.
    pub(crate) fn alloc_soa_min_part_slots(
        gpu: &GpuDevice, seq_len: usize, n_sessions: usize, w: &ModelWeights, min_part_slots: usize,
    ) -> Result<Self, anyhow::Error> {
        let mut s = Self::alloc_soa(gpu, seq_len, n_sessions, w)?;
        if s.sdp_part_max.len() < min_part_slots {
            s.sdp_part_out = gpu.alloc(min_part_slots * w.head_dim)?;
            s.sdp_part_max = gpu.alloc(min_part_slots)?;
            s.sdp_part_lse = gpu.alloc(min_part_slots)?;
        }
        Ok(s)
    }

    /// Lever C 32K-unblock: allocate a full-seq `ScratchBuffers` for
    /// `prefill_fullseq_moe_gemma4`'s `buf` instance, where attention AND
    /// the dense-MLP stage run chunked (on a SEPARATE chunk-capacity
    /// `ScratchBuffers`) and only the routed-MoE gather/staging + the
    /// residual stream + the small per-layer merge outputs need full-seq
    /// capacity here. Sizes the FA-projection buffers (`fa_q_gate`, `fa_q`,
    /// `fa_k`, `fa_v`, `fa_gate`, `fa_out`) and the dense-MLP transient
    /// buffers (`shared_gate_out`, `shared_up_out`, `shared_act`) down to a
    /// placeholder — this `buf` instance never runs attention or the dense
    /// MLP, so they are otherwise pure full-seq dead weight. Does not affect
    /// any other caller (`alloc_soa`/`alloc_soa_opt` unchanged).
    pub(crate) fn alloc_soa_fullseq_moe_scoped(gpu: &GpuDevice, seq_len: usize, n_sessions: usize, w: &ModelWeights) -> Result<Self, anyhow::Error> {
        Self::alloc_soa_opt_scoped(gpu, seq_len, n_sessions, w, /*allow_fadonor=*/ false, /*scoped_fullseq_moe=*/ true, /*mtp_bp_reserve=*/ 0, /*gdn_donor_shrink=*/ true, /*verify_scratch=*/ false)
    }

    /// `mtp_bp_reserve`: bytes (0 by default) that the arena's f32 region
    /// must hold AT LEAST, even if the donor/main4 buffers' own natural
    /// usage is smaller — widens the floor so MTP's own bp_* scratch can
    /// borrow_bytes from this same arena (P2, MTP-scratch unified arena
    /// design). Every caller except the one chunked-prefill call site in
    /// `forward/qwen/prefill.rs` passes `0` (byte-neutral no-op).
    pub(crate) fn alloc_soa_opt(gpu: &GpuDevice, seq_len: usize, n_sessions: usize, w: &ModelWeights, allow_fadonor: bool, mtp_bp_reserve: usize) -> Result<Self, anyhow::Error> {
        Self::alloc_soa_opt_scoped(gpu, seq_len, n_sessions, w, allow_fadonor, /*scoped_fullseq_moe=*/ false, mtp_bp_reserve, /*gdn_donor_shrink=*/ true, /*verify_scratch=*/ false)
    }

    #[allow(clippy::too_many_arguments)]
    fn alloc_soa_opt_scoped(gpu: &GpuDevice, seq_len: usize, n_sessions: usize, w: &ModelWeights, allow_fadonor: bool, scoped_fullseq_moe: bool, mtp_bp_reserve: usize, gdn_donor_shrink: bool, verify_scratch: bool) -> Result<Self, anyhow::Error> {
        let h = w.hidden_size;
        // GDN-specific dims come from the parsed config (no hardcoded 32/128/8192).
        // Gemma 4 has no GDN at all — fall back to size-1 placeholder allocs
        // so the buffers exist but cost virtually nothing. The GDN forward
        // path is never called on Gemma layers (LayerType::Gdn is absent
        // from the per-layer dispatch).
        let gdn_cfg_opt = w.config.gdn.as_ref();
        let n_v = gdn_cfg_opt.map(|c| c.n_v_heads).unwrap_or(1);
        let s_k = gdn_cfg_opt.map(|c| c.s_k).unwrap_or(1);
        let s_v = gdn_cfg_opt.map(|c| c.s_v).unwrap_or(1);
        let qkv_dim = gdn_cfg_opt.map(|c| c.qkv_dim()).unwrap_or(1);
        let gate_dim = gdn_cfg_opt.map(|c| c.v_dim()).unwrap_or(1);
        let conv_pad = gdn_cfg_opt.map(|c| c.conv_kernel - 1).unwrap_or(1);
        let fa_qg_dim = w.n_heads * w.head_dim * 2;
        // Gemma 4 hybrid layers: SWA layers use head_dim=256 / n_kv=8;
        // FA layers use head_dim=512 / n_kv=2. The model-global
        // `w.head_dim` and `w.n_kv_heads` are populated from the SWA
        // arm (the majority pattern) and would underflow the per-layer
        // FA scratch allocation. Compute envelope = max across both.
        //
        // For non-Gemma archs `w.config.gemma4` is None and we use the
        // model-global dims directly (envelope == w.head_dim, etc.).
        let (q_per_token, kv_per_token) = if let Some(g4) = w.config.gemma4.as_ref() {
            let q_swa = w.n_heads * g4.swa_head_dim;
            let q_fa  = w.n_heads * g4.fa_head_dim;
            let kv_swa = g4.swa_kv_heads * g4.swa_head_dim;
            let kv_fa  = g4.fa_kv_heads * g4.fa_head_dim;
            (q_swa.max(q_fa), kv_swa.max(kv_fa))
        } else {
            (w.n_heads * w.head_dim, w.n_kv_heads * w.head_dim)
        };

        // Shared expert intermediate from MoE config, widened to the leading dense
        // blocks' FFN width (MiniCPM5 block 0: 8192 vs shexp 512) because
        // `dense_mlp_forward` runs those blocks in the same `shared_*` buffers.
        // Llama (MiniCPM5-2B) has no MoeConfig (config.moe == None, `moe()` panics);
        // its SwiGLU reuses the shared_* buffers at `llama.feed_forward_length`
        //.
        let shared_intermediate = if w.config.is_llama() {
            w.gguf.get_u32("llama.feed_forward_length")? as usize
        } else if w.config.is_muse_glimmer() {
            // muse-glimmer: dense SwiGLU (no MoeConfig), same shared_* reuse as llama.
            w.gguf.get_u32("muse-glimmer.feed_forward_length")? as usize
        } else {
            w.config.moe().shared_intermediate
                .max(w.config.dense_ffn_intermediate)
        };
        // MoE-only buffer sizes. A dense arch with no MoeConfig (llama) has
        // n_experts = n_experts_used = intermediate_size = 0, and
        // `laiath_gpu_malloc_device(0)` returns null -> AllocFailed(0) at the
        // first prefill. Size them to 1 like the GDN placeholders above; MoE
        // archs already have every dim >= 1, so their sizes are unchanged.
        // (Own names: `n_used` / `inter` further down stay the unclamped dims.)
        let moe_n_exp = w.n_experts.max(1);
        let moe_n_used = w.n_experts_used.max(1);
        let moe_e_inter = w.intermediate_size.max(1);

        // --- Prefill buffer-reuse (mem_activation_opt) ---------------
        // Overlay the 4 MoE group-GEMM bf16 scratch buffers onto the GDN
        // projection buffers (qkv, qkv_conv, q_expanded, k_expanded).
        // Within every layer the dataflow is
        //   norm -> attn(GDN xor FA) -> residual -> norm -> MoE,
        // so the GDN projection buffers are provably DEAD before the MoE
        // group-GEMM of the same layer runs (and in FA layers they are
        // never touched at all). The SYCL queue is in-order, so layer
        // N+1's GDN write naturally serializes behind layer N's MoE read.
        // This reclaims the full MoE-gGEMM footprint (~336 MB at
        // chunk=4096) so large chunks fit the 26 GB UMA budget.
        //
        // Element-count contract (u16 borrowers vs f32 donors, in BYTES):
        //   moe_g_in   = (seq*n_used*h + 16*h)        u16  -> qkv        (f32)
        //   moe_g_down = (seq*n_used*h + 16*h)        u16  -> qkv_conv   (f32)
        //   moe_g_gate = (seq*n_used*inter + 16*inter)u16  -> q_expanded (f32)
        //   moe_g_up   = (seq*n_used*inter + 16*inter)u16  -> k_expanded (f32)
        // Donors are grown below to guarantee byte-capacity >= borrower.
        let buf_reuse = std::env::var("LAIATH_PREFILL_BUF_REUSE")
            .ok().as_deref() != Some("0");
        let n_used = w.n_experts_used;
        let inter = w.intermediate_size;
        // MoE expert-group streaming (LAIATH_MOE_EXPERT_STREAM, default ON).
        // When on, the four MoE group-GEMM bf16 staging buffers
        // (moe_g_in/gate/up/down_bf16) are sized to the PER-GROUP row
        // count (~total_hits/G) rather than the full total_hits =
        // seq_len*n_used. This shrinks the 4096-chunk MoE staging from
        // ~334 MB to ~50 MB.
        //
        // NOTE on the activation-peak effect: the moe_g_* buffers alias
        // (borrow_bytes) the GDN-projection donors qkv/qkv_conv/q_exp/
        // k_exp, whose allocation size is `max(GDN-f32-own-use,
        // moe-borrow)`. Streaming only lowers a donor's allocation when
        // the moe-borrow term DOMINATED its GDN own-use. On Qwen3.6
        // (qkv_dim=8192 → qkv own-use = seq*8192*4 = 128 MB == the full
        // moe_in borrow) the GDN own-use already ties/exceeds the borrow,
        // so the donors stay at 128/64 MB and the 4096-chunk activation
        // peak is unchanged: it is GDN-f32-donor-bound, not MoE-staging-
        // bound. Reaching ≤500 MB needs bf16-width GDN prefill donors
        // (out of scope; bf16-GDN regressed +290 MB via the MTP overlay).
        // Streaming DOES reduce the peak on models where the MoE staging
        // exceeds the GDN own-use (larger n_used / smaller GDN dims).
        //
        // The per-group row capacity must bound the largest possible
        // group. A single expert receives at most `seq_len` token hits
        // (one per token), so `cap_rows >= seq_len` is required for the
        // greedy expert-group packer in moe.rs to never overflow when one
        // expert alone exceeds the average group target. +16 padding rows
        // for the LGRF GGEMV clamped-replicate tail read.
        //
        // STREAM=0 → cap_rows == total_hits → byte-identical to the
        // one-shot path (the streaming loop in moe.rs degenerates to a
        // single group covering all experts).
        let moe_stream_on = std::env::var("LAIATH_MOE_EXPERT_STREAM")
            .ok().as_deref() != Some("0");
        let moe_stream_groups: usize = std::env::var("LAIATH_MOE_EXPERT_STREAM_GROUPS")
            .ok().and_then(|s| s.parse().ok()).filter(|&g| g >= 1).unwrap_or(8);
        // Only stream on the large-seq prefill path (group-GEMM /
        // kquant-hybrid run at seq_len >= MOE_GROUP_GEMM_MIN_SEQ_LEN=65).
        //
        // Gemma 4 exception: per-group buffer sizing is ONLY valid when the
        // arch's MoE consumer gathers per-group (Qwen's
        // moe_forward_prefill_group_gemm_qwen loops over expert groups, each
        // gathering <= group_rows_cap rows — moe_qwen.rs:1552). Gemma 4's
        // `moe_forward_gemma4` (moe_gemma4.rs:454) gathers ALL `total_hits`
        // rows into moe_g_in_bf16 in a SINGLE launch — it never implemented
        // per-group streaming. Sizing its buffers per-group (total_hits/G)
        // under-allocates and the gather errors out ("moe_g_in_bf16 too
        // small: need total_hits*h got total_hits/G*h") for any seq_len>=65,
        // breaking ALL prompts above ~64 tokens. Force full total_hits sizing
        // for Gemma 4 so the one-shot gather fits. (#656 regression fix.)
        let is_gemma4 = w.config.gemma4.is_some();
        // Qwen dense arch gate for the `shared_act_bf16` alloc below (ADR-007
        // Phase 5 dense-FFN decode fast path) — mirrors the `is_qwen_dense`
        // check in `dense_mlp.rs::dense_mlp_forward`, the only caller of that
        // buffer. Also require the fast path itself to be enabled
        // (`dense_ffn_m64_enabled()`), since it's the only consumer.
        let is_qwen_dense_arch = matches!(w.config.arch_tag(), ModelArch::Qwen35Dense)
            && crate::model::layers::dense_mlp::dense_ffn_m64_enabled();
        // In-place SwiGLU aliasing: `shared_act` (the SwiGLU output) is
        // dead the instant the down-projection GEMM finishes reading it,
        // and `shared_gate_out` (the gate-proj GEMM output) is dead the
        // instant SwiGLU finishes reading it. `laiath_esimd_swiglu`
        // (esimd_elementwise.cpp:177-213) is a strict index-identity
        // elementwise map: work-item k's read window and write window are
        // both `[64k, 64k+64)` — no SLM/barrier/cross-lane traffic — and
        // runs on an in-order queue, so writing SwiGLU's output back into
        // `shared_gate_out`'s own memory is safe. Only the Qwen dense arch
        // ever takes this donor/borrower pairing (Gemma4's geglu arm and
        // the MoE-Qwen paths keep separate `shared_gate_out`/`shared_act`
        // reads and must never alias — see the arch-gated `debug_assert!`
        // at this struct's construction site). Escape hatch:
        // LAIATH_DENSE_ACT_ALIAS=0 forces the old separate-buffer layout.
        let dense_act_aliases_gate = dense_act_aliasing_enabled(
            matches!(w.config.arch_tag(), ModelArch::Qwen35Dense),
            std::env::var("LAIATH_DENSE_ACT_ALIAS").ok().as_deref() == Some("0"),
        );
        let moe_stream_active = moe_stream_on && !is_gemma4 && seq_len >= 65 && moe_stream_groups > 1;
        let total_hits = seq_len * n_used;
        let moe_g_rows = if moe_stream_active {
            std::cmp::max(total_hits.div_ceil(moe_stream_groups), seq_len) + 16
        } else {
            total_hits + 16
        };
        // MoE scatter V2 (LAIATH_MOE_SCATTER_V2, default ON): when streaming,
        // the deterministic path defers the atomicless grouped scatter to
        // ONE call after all expert groups' DOWN GEMMs have written into
        // their absolute flat offset (group_base) — see
        // moe_forward_prefill_{group_gemm,kquant_hybrid}_qwen. That requires
        // moe_g_down_bf16 to hold ALL total_hits rows, not just one group's
        // worth. Gate/up/in scratch stays per-group (unchanged) since only
        // the DOWN output feeds the deferred scatter. When V2 is off, the
        // legacy per-group ATOMIC scatter reads moe_g_down_bf16 group-local,
        // so it keeps the per-group cap (unchanged behavior).
        let moe_v2_on = crate::model::layers::moe_qwen::moe_scatter_v2_enabled();
        let moe_down_rows = if moe_stream_active && moe_v2_on {
            total_hits + 16
        } else {
            moe_g_rows
        };
        // u16-element needs of each MoE buffer (per-group when streaming;
        // moe_down_rows is full total_hits under V2 streaming — see above).
        let moe_in_u16   = moe_g_rows * h;
        let moe_down_u16 = moe_down_rows * h;
        let moe_gate_u16 = moe_g_rows * inter;
        let moe_up_u16   = moe_g_rows * inter;
        // f32-element count a donor needs to hold both its own use and,
        // when reuse is on, the borrower's bytes. (u16 bytes = elems*2;
        // f32 elems = ceil(bytes/4) = ceil(u16_elems/2).)
        let donor_f32 = |own: usize, borrow_u16: usize| -> usize {
            if buf_reuse { own.max(borrow_u16.div_ceil(2)) } else { own }
        };
        let qkv_elems   = donor_f32(seq_len * qkv_dim, moe_in_u16);
        let qkvc_elems  = donor_f32(qkv_dim * seq_len, moe_down_u16);
        let qexp_elems  = donor_f32(seq_len * n_v * s_k, moe_gate_u16);
        let kexp_elems  = donor_f32(seq_len * n_v * s_k, moe_up_u16);

        // Overlay #2 — FA-projection buffers onto GDN-ONLY buffers.
        // A layer is GDN xor FA, so in an FA layer the GDN-only buffers
        // (gate, gdn_out, norm_buf) are never written, and fa_q_gate can
        // share qkv_conv (which only otherwise holds the GDN conv output
        // or the MoE moe_g_down alias — both sequential, never
        // simultaneous with the FA projection). f32 donors → f32
        // borrowers, exact element-count match on this model
        // (n_heads*head_dim == n_v*s_v == gate_dim == 4096), but we grow
        // defensively so a config where they differ still fits.
        // Lever C 32K-unblock: when `scoped_fullseq_moe`, this `buf` instance
        // never runs attention or the dense MLP (both run on a separate
        // chunk-capacity `ScratchBuffers` instead) — so the FA-projection
        // and dense-MLP-transient buffers below are placeholder-sized (1)
        // rather than full-seq, reclaiming their otherwise-dead full-seq
        // footprint. No effect on any other caller (scoped_fullseq_moe is
        // false everywhere else).
        let unused_seq = if scoped_fullseq_moe { 1 } else { seq_len };
        let fa_hd_seq = unused_seq * q_per_token; // fa_q / fa_gate / fa_out elems (FA envelope)
        let fa_qg     = unused_seq * fa_qg_dim;              // fa_q_gate elems
        let gate_elems    = if buf_reuse { (seq_len * gate_dim).max(fa_hd_seq) } else { seq_len * gate_dim };
        let gdn_out_elems = if buf_reuse { (seq_len * n_v * s_v).max(fa_hd_seq) } else { seq_len * n_v * s_v };
        let norm_buf_elems= if buf_reuse { (seq_len * n_v * s_v).max(fa_hd_seq) } else { seq_len * n_v * s_v };
        // qkv_conv must also fit fa_q_gate (f32) when reuse is on.
        let qkvc_elems    = if buf_reuse { qkvc_elems.max(fa_qg) } else { qkvc_elems };

        let bf16_on = crate::model::bf16_act::is_enabled();
        // Overlay #3 — bf16 GDN shadows borrow the f32 donors.
        // IMPORTANT (corrected 2026-06-07, see task-done-audit): the bf16
        // GDN compute path (`use_bf16_gdn`, gdn.rs:152) is gated on
        // `seq_len == 1` — i.e. it runs only at DECODE. During PREFILL
        // (seq_len > 1, e.g. the 4096-chunk path) GDN runs the f32 kernel
        // path (gdn.rs:480+), which DOES write the f32 donors qkv_conv,
        // q_expanded, k_expanded, gdn_out, norm_buf. So these donors are
        // LIVE during prefill — the bf16 shadows that alias them are the
        // ones that are dormant in prefill (they are only written/read at
        // decode). The two never collide because they belong to disjoint
        // phases (prefill: f32 donors live, bf16 shadows idle; decode:
        // bf16 shadows live, f32 donors idle).
        //
        // What this overlay actually saves: the 6 bf16 GDN shadows would
        // otherwise be ~224 MB of SEPARATE owning allocations. By aliasing
        // them (non-owning `borrow_bytes`) into the f32 donors that the
        // prefill path allocates anyway, those 224 MB are never allocated.
        // This is a real total-footprint saving, but it does NOT reduce the
        // 4096-chunk PREFILL activation peak ("other" tag ~1670 MB), which
        // is dominated by the f32 GDN donors themselves (live in prefill).
        // Reaching the ≤500 MB / 512-chunk-baseline target needs a bf16
        // batched-prefill GDN kernel (seq_len>1) so the donors can be bf16
        // width — tracked as follow-up kernel work (kernel-design-impl).
        //
        // Decode-phase per-GDN-layer timeline (bf16 shadows live; the f32
        // donors they alias are idle), SEQUENTIAL on the in-order queue:
        //   1. proj -> qkv_bf16, gate_bf16
        //   2. conv1d: qkv_bf16 -> q_expanded_bf16, k_expanded_bf16, gdn_out_bf16
        //   3. recurrence: q/k_expanded_bf16 + gdn_out_bf16 -> norm_buf_bf16
        //   4. swiglu: norm_buf_bf16 + gate_bf16 -> gdn_out_bf16
        //   5. out-proj: gdn_out_bf16 -> attn_out. [bf16 shadows then DEAD]
        // MoE #1 / FA #2 overlays (prefill phase) borrow the same f32 donor
        // bytes; within any single layer only one of {GDN-bf16-shadows
        // (decode), FA-bufs, moe_g_*} is live, so all may alias the donor.
        //
        // Offset map (donor f32 -> bf16 shadow @ byte_offset, sizes at seq):
        //   qkv_bf16        -> qkv_conv   @ 0                 (seq*qkv_dim*2 B)
        //   norm_buf_bf16   -> qkv_conv   @ seq*qkv_dim*2     (seq*n_v*s_v*2 B)
        //   gate_bf16       -> q_expanded @ 0                 (seq*gate_dim*2 B)
        //   q_expanded_bf16 -> k_expanded @ 0                 (seq*n_v*s_k*2 B)
        //   k_expanded_bf16 -> gdn_out    @ 0                 (seq*n_v*s_v*2 B)
        //   gdn_out_bf16    -> norm_buf   @ 0                 (seq*n_v*s_v*2 B)
        // qkv_bf16 must NOT alias f32 qkv (its sync TARGET), gate_bf16 must
        // NOT alias f32 gate — hence the qkv_conv / q_expanded placement.
        // qkv_conv hosts BOTH qkv_bf16 (lower) and norm_buf_bf16 (upper);
        // grow it to fit their combined bytes. Gated on gdn_cfg_opt so
        // non-GDN archs (Gemma 4) keep owning allocs.
        let bf16_overlay = buf_reuse && bf16_on && gdn_cfg_opt.is_some();

        // === STAGE 3 (partial): bf16-width GDN-ONLY donors ===
        // When LAIATH_GDN_PREFILL_BF16=1, the GDN prefill conv-chain runs in
        // bf16 (Stage 1) for seq_len > 64 and writes ONLY the bf16 shadows;
        // the f32 GDN-projection donors qkv / q_expanded / k_expanded are
        // dead at f32 width (the m<=64 f32 fallback path writes f32 qkv at
        // most 64*qkv_dim*4 B << the bf16-shadow size below, so it still
        // fits). These 3 donors are GDN-ONLY (no FA-overlay alias — only
        // qkv_conv/gate/gdn_out/norm_buf are FA-pinned, and those stay
        // f32-width until FA prefill is also bf16). So we can drop their f32
        // own-use term and size them to max(bf16-shadow, MoE-borrow):
        //   qkv        hosts qkv_conv_bf16 (transpose target, seq*qkv_dim u16)
        //   q_expanded hosts gate_bf16      (seq*gate_dim u16)
        //   k_expanded hosts q_expanded_bf16(seq*n_v*s_k u16)
        // (the MoE moe_in/gate/up borrows are already folded into the donor_f32
        // borrow term above.) Saves ~64+32+32 MB at chunk=4096.
        //
        // Gated separately from bf16_overlay so a build with the env OFF keeps
        // the full f32-width donors (byte-identical to the f32 prefill path).
        // FA-pinned donors and residual main4 stay f32 — reaching <=500 MB
        // needs FA-prefill bf16 (new bf16 FA kernels: interleaved_split,
        // rms_norm_rope_neox_per_head — kernel-design-impl) so those 4 donors
        // + main4 can also shrink. See report.
        let gdn_prefill_bf16 = std::env::var("LAIATH_GDN_PREFILL_BF16")
            .ok().as_deref() != Some("0");
        // Correctness gate (r2r nondeterminism fix): the bf16-width donor
        // shrink below is only sound if the bf16 GDN *prefill* path
        // (gdn_forward_prefill_bf16) actually runs and leaves the f32-width
        // qkv / q_expanded / k_expanded donors DEAD. Whether it runs is gated
        // in gdn.rs (~417) by `bf16_prefill_ok`, whose MODEL-STATIC subset
        // depends on the per-GDN-layer weight dtypes — NOT just the env var.
        // In particular the attn_qkv / attn_gate projections must have a
        // bf16-in→bf16-out K-quant dispatch (`has_kquant_bf16io`, i.e. a
        // populated `*_kq_soa`) and alpha/beta must be raw f32 (dtype==0).
        // For Qwen3.6-35B-A3B Q4_K_M on Arc 140V the attn KQuantSoa shadows
        // are NOT populated, so `has_kquant_bf16io` is false → bf16_prefill_ok
        // is false → the f32 GDN prefill path runs and writes the FULL
        // f32-width qkv. If we had shrunk qkv to bf16 width on the env var
        // alone, qkv_conv (carved right after qkv) would physically overlap
        // qkv's f32 footprint (~133 MB), and the f32 pre-conv SLM transpose
        // (src=qkv, dst=qkv_conv) would read/write genuinely overlapping
        // memory → thread-scheduling-dependent (nondeterministic) output.
        //
        // These donors are ONE shared set reused across ALL GDN layers, so
        // shrink only when EVERY GDN layer is bf16-prefill-capable (worst
        // case / AND-reduce); if any layer will take the f32 path, keep the
        // full f32 width. Mirrors gdn.rs:431-436 exactly.
        // `peek().is_some()` guard: if no GDN layer is observable at alloc
        // time (e.g. all offloaded — `w.layers` partial/empty under a tight
        // VRAM budget), treat as NOT capable and keep full f32 width. Being
        // conservative here only costs memory, never correctness.
        let mut gdn_iter = w.layers.iter()
            .filter_map(|l| l.gdn.as_ref())
            .peekable();
        let gdn_bf16_prefill_capable = gdn_iter.peek().is_some()
            && gdn_iter.all(|g| {
                crate::model::utils::has_kquant_bf16io(g.attn_qkv_dtype, &g.attn_qkv_kq_soa)
                    && crate::model::utils::has_kquant_bf16io(g.attn_gate_dtype, &g.attn_gate_kq_soa)
                    && g.ssm_alpha_dtype == 0
                    && g.ssm_beta_dtype == 0
            });
        // GDN-only donor shrink (qkv/q_expanded/k_expanded) is ONLY safe at
        // seq_len > 64: at seq_len <= 64, `quant_matvec_batched_soa_kq_bf16out`
        // (utils.rs) refuses to run and returns -1, so gdn.rs falls back to
        // writing the FULL f32-width qkv result via a raw pointer write —
        // shrinking these donors to bf16 width there overflows into the
        // neighboring qkv_conv donor (where qkv_bf16 is carved from),
        // aliasing qkv_bf16 onto qkv's own backing memory and causing a
        // read-after-write race in `sync_to_bf16` (R2R nondeterminism).
        // `stage3_fadonor` below is defined in terms of `stage3_donor_bf16`
        // and needs this exact same guard for the identical reason (its own
        // f32 FA fallback at seq_len<=64 overflows the bf16-shrunk donors),
        // so it inherits the guard transitively rather than repeating it.
        let stage3_donor_bf16 = gdn_donor_shrink && stage3_donor_bf16_gate(
            bf16_overlay, gdn_prefill_bf16, gdn_bf16_prefill_capable, seq_len,
        );
        let (qkv_elems, qexp_elems, kexp_elems) = if stage3_donor_bf16 {
            // f32-own term dropped; keep max(bf16-shadow-need, MoE-borrow).
            // donor_f32 already includes the MoE borrow as borrow_u16/2.
            let qkv_own_bf16  = (seq_len * qkv_dim * 2).div_ceil(4); // qkv_conv_bf16 alias
            let qexp_own_bf16 = (seq_len * gate_dim * 2).div_ceil(4); // gate_bf16 alias
            let kexp_own_bf16 = (seq_len * n_v * s_k * 2).div_ceil(4); // q_expanded_bf16 alias
            (
                donor_f32(qkv_own_bf16,  moe_in_u16),
                donor_f32(qexp_own_bf16, moe_gate_u16),
                donor_f32(kexp_own_bf16, moe_up_u16),
            )
        } else {
            (qkv_elems, qexp_elems, kexp_elems)
        };

        // q_expanded / k_expanded GDN bf16-shadow grows (always when overlay).
        let qexp_elems    = if bf16_overlay {
            qexp_elems.max((seq_len * gate_dim * 2).div_ceil(4))
        } else { qexp_elems };
        let kexp_elems    = if bf16_overlay {
            kexp_elems.max((seq_len * n_v * s_k * 2).div_ceil(4))
        } else { kexp_elems };

        // === STAGE 3 (full): bf16-width FA-co-pinned donors ===
        // With Stage 2 (FA prefill bf16) AND the gated GDN bf16 path, the f32
        // own-use of qkv_conv / gdn_out / norm_buf is DEAD and the FA buffers
        // that alias them (fa_q_gate / fa_gate / fa_out) are bf16-width. So
        // when stage3_donor_bf16, size these donors at the bf16-shadow +
        // bf16-FA + MoE-borrow max — DROPPING the f32 own/FA terms that
        // previously pinned them f32-width (the prior Stage-3 attempt left
        // the f32 base in via `.max()`, so the peak never moved). The m<=64
        // partial chunk takes the f32 FA path but writes << the chunk=4096
        // bf16 size, so it fits.
        //   qkv_conv hosts qkv_bf16 + norm_buf_bf16 (GDN) AND fa_q_gate (FA)
        //   gdn_out  hosts k_expanded_bf16 (GDN)        AND fa_gate   (FA)
        //   norm_buf hosts gdn_out_bf16   (GDN)         AND fa_out    (FA)
        // `gate` (fa_q donor) is NOT shrunk — fa_q.len() is the seq-inference
        // source (attention.rs:319); keep it f32-width.
        // Stage-3-FULL FA-donor shrink is GATED behind an extra opt-in
        // (LAIATH_GDN_PREFILL_BF16_FADONOR=1, default OFF) because, on the
        // 32K / 26GB-iGPU config, shrinking qkv_conv/gdn_out/norm_buf to
        // bf16 width (in combination with the FA bf16 path + bf16-out
        // o_proj) triggered an allocator OOM during the chunk (h2d 16384
        // memcpy fail at ~914MB headroom) — the f32 OFF path with HIGHER
        // steady peak (25459MB) succeeds, so this is a transient/
        // fragmentation regression, not a steady-peak win failing. Until
        // the fragmentation is root-caused, default keeps the FA-co-pinned
        // donors at the (working) bf16_overlay sizing. The GDN-only donor
        // shrink (qkv/q_expanded/k_expanded) stays ON under the main gate.
        // FADONOR (FA-co-pinned donor bf16 shrink) is ONLY safe at
        // seq_len > 64: there the FA prefill path is the bf16-out path
        // (fa_q_gate/fa_gate/fa_out hold bf16, written at bf16 width). At
        // seq_len <= 64 the f32 FA fallback writes those donors at FULL f32
        // width — shrinking them to bf16 width there overflows → garbage
        // (short standalone prompts). chunked_scratch is sized for the max
        // chunk (4096 > 64) so the 32K path always shrinks; only a small
        // standalone prompt (its own alloc_soa(small)) keeps full f32.
        // The `seq_len > 64` guard is now enforced upstream by
        // `stage3_donor_bf16` itself (see its definition above), so it is
        // NOT repeated here — `stage3_fadonor` inherits it transitively via
        // the `stage3_donor_bf16 &&` term below.
        let stage3_fadonor = stage3_donor_bf16
            && allow_fadonor
            && std::env::var("LAIATH_GDN_PREFILL_BF16_FADONOR").ok().as_deref() != Some("0");
        let (qkvc_elems, gdn_out_elems, norm_buf_elems) = if stage3_fadonor {
            let qkvc_bf16 = (seq_len * qkv_dim * 2 + seq_len * n_v * s_v * 2).div_ceil(4);
            let fa_qg_bf16 = (fa_qg * 2).div_ceil(4);
            let fa_hd_bf16 = (fa_hd_seq * 2).div_ceil(4);
            (
                donor_f32(qkvc_bf16.max(fa_qg_bf16), moe_down_u16),
                (seq_len * n_v * s_k * 2).div_ceil(4).max(fa_hd_bf16),
                (seq_len * n_v * s_v * 2).div_ceil(4).max(fa_hd_bf16),
            )
        } else if bf16_overlay {
            (
                qkvc_elems.max((seq_len * qkv_dim * 2 + seq_len * n_v * s_v * 2).div_ceil(4)),
                gdn_out_elems.max((seq_len * n_v * s_k * 2).div_ceil(4)),
                norm_buf_elems.max((seq_len * n_v * s_v * 2).div_ceil(4)),
            )
        } else {
            (qkvc_elems, gdn_out_elems, norm_buf_elems)
        };
        // === Contiguous-arena allocation for the LARGE seq-scaling
        // buffers (fragmentation fix for the bf16-prefill activation gate).
        // When LAIATH_GDN_PREFILL_BF16=1, the 7 GDN donors + main4 (f32) +
        // 5 bf16 shadows are carved out of ONE owning `gpu.alloc::<u8>`
        // via borrow_bytes at 256B-aligned running offsets, instead of
        // ~16 separate gpu.alloc calls. One big owning block can't be
        // fragmented, so the L0 runtime keeps contiguous headroom for
        // per-launch resources after the engine frees the redundant AOS
        // weights at load. The donor aliases remain the borrow_bytes
        // TARGETS for the existing MoE/FA/shadow sub-overlays — a
        // borrow_bytes into a borrow_bytes is just ptr+offset with a
        // bounds-check against the alias's own (correct) size_bytes, so
        // the nested overlays compose unchanged.
        //
        // Gate OFF (default) → arena is None and every buffer below takes
        // its own owning gpu.alloc, byte-identical to the prior path.
        //
        // P2 (MTP-scratch unified arena, 2026-08): also force the arena ON
        // whenever a live MTP session needs to borrow from it
        // (`mtp_bp_reserve > 0`) — otherwise `LAIATH_GDN_PREFILL_BF16=0`
        // would silently leave `_arena` as `None` while MTP still expects
        // `mtp_bp_region()` to return `Some`. `mtp_bp_reserve` is 0 for
        // every caller except the one chunked-prefill call site that
        // threads a live MTP session's reserve through, so this is a
        // byte-neutral no-op for every other caller.
        let arena_on = gdn_prefill_bf16 || mtp_bp_reserve > 0;
        // 256B-align each sub-region for kernel/oneDNN alignment safety.
        let align256 = |b: usize| -> usize { (b + 255) & !255 };
        // Element-sizes (in *elements of the buffer's own type*) for the
        // 16 arena residents, in allocation order. f32 donors first, then
        // main4 (f32), then the 5 bf16 (u16) shadows.
        // Under the bf16 residual carrier (stage3_fadonor ⇒ seq>64), the f32
        // scratch2 + attn_out main4 buffers are DEAD: the fused bf16
        // residual+norm path (laiath_fused_add_rms_norm_bf16 → scratch2_bf16)
        // replaces them, and FA/GDN o_proj write attn_out_bf16. Only f32
        // hidden (embedding seed + final LM-head resync) and f32 scratch
        // (post-loop output_norm) remain live. Size the 2 dead ones to a
        // 1-elem placeholder to reclaim 2*seq*h*4 (~64MB at 4096) — the lever
        // that brings the arena under 500MB. At seq<=64 (not stage3_fadonor)
        // they stay full f32 (the m<=64 f32-out FA fallback writes f32 attn_out).
        // CRITICAL deadness conditions (overflow → "!!!!" garbage if wrong):
        // - scratch2 f32 is dead under the RESIDUAL carrier (the fused
        //   residual+norm writes scratch2_bf16, never f32 scratch2).
        // - attn_out f32 is dead ONLY when o_proj is bf16-OUT (writes
        //   attn_out_bf16 directly). With o_proj f32-OUT (the accept-safe
        //   default — Q4_0 MTP can't bf16-out, see attention.rs/gdn.rs o_proj
        //   gates), the f32-out o_proj WRITES f32 attn_out → it stays LIVE.
        // Require seq>64 (stage3_fadonor) for both.
        let residual_carrier_on = std::env::var("LAIATH_GDN_PREFILL_BF16_RESIDUAL")
            .ok().as_deref() != Some("0");
        let oproj_bf16out_on = std::env::var("LAIATH_GDN_PREFILL_BF16OUT").ok().as_deref() == Some("1")
            || std::env::var("LAIATH_FA_OPROJ_BF16OUT").ok().as_deref() == Some("1");
        let scratch2_dead_f32 = stage3_fadonor && residual_carrier_on;
        // Lever C 32K-unblock: under `scoped_fullseq_moe` this `buf` instance
        // never runs attention (it runs on the separate chunk-capacity
        // `chunk_buf` instead — see `alloc_soa_fullseq_moe_scoped` doc above)
        // and neither `gemma4_dense_mlp_chunk` nor `gemma4_moe_merge_tail`
        // (the only two ops that run against this full-seq `buf`) ever
        // read or write `attn_out` — it is pure full-seq dead weight here
        // (~seq_len*h*4 bytes, e.g. ~256MB at seq_len=32768). Placeholder it
        // independent of the GDN bf16-residual-carrier condition (which
        // never applies to Gemma 4 — no GDN layers). `scratch2` stays live
        // (ffn_norm/pre_ffw_norm_2 output, dense-MLP/MoE input) — do not
        // extend this to scratch2_dead_f32.
        let attn_out_dead_f32 = (stage3_fadonor && residual_carrier_on && oproj_bf16out_on)
            || scoped_fullseq_moe;
        let main4_live_elems = |dead: bool| if dead { 1 } else { seq_len * h };
        // P2 (MTP-scratch unified arena): split the prior single
        // `arena_bytes` expression into the F32 REGION (the 11 f32
        // residents: 7 GDN donors + main4) and the bf16-shadow region (5
        // residents), computed unconditionally (pure math, no gpu.alloc
        // yet) so `phase_bytes` below can widen the f32 region to fit a
        // live MTP reserve without perturbing where the bf16 shadows land.
        let f32_bytes = |e: usize| align256(e * 4);
        let u16_bytes = |e: usize| align256(e * 2);
        let f32_region_bytes = f32_bytes(qkv_elems) + f32_bytes(qkvc_elems)
            + f32_bytes(qexp_elems) + f32_bytes(kexp_elems)
            + f32_bytes(gate_elems) + f32_bytes(gdn_out_elems)
            + f32_bytes(norm_buf_elems)
            + f32_bytes(seq_len * h)                          // hidden (live)
            + f32_bytes(seq_len * h)                          // scratch (live)
            + f32_bytes(main4_live_elems(scratch2_dead_f32))  // scratch2 (dead under carrier)
            + f32_bytes(main4_live_elems(attn_out_dead_f32)); // attn_out (dead iff bf16-out o_proj)
        let bf16_region_bytes = 5 * u16_bytes(seq_len * h);   // bf16 shadows
        // Widen the f32 region to at least `mtp_bp_reserve` bytes (see
        // `arena_phase_and_total_bytes`'s doc) — see
        // `tests::arena_phase_and_total_bytes_*` for the device-free
        // regression pin that this is byte-neutral when `mtp_bp_reserve==0`.
        let (phase_bytes, arena_bytes_when_on) =
            arena_phase_and_total_bytes(f32_region_bytes, bf16_region_bytes, mtp_bp_reserve);
        let arena_bytes = if arena_on { arena_bytes_when_on } else { 0 };
        if arena_on && laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
            eprintln!("[alloc_soa] seq={} arena_bytes={} MB | stage3_fadonor={} stage3_donor_bf16={} | elems(KB): qkv={} qkvc={} qexp={} kexp={} gate={} gdn_out={} norm_buf={}",
                seq_len, arena_bytes >> 20, stage3_fadonor, stage3_donor_bf16,
                (qkv_elems*4)>>10, (qkvc_elems*4)>>10, (qexp_elems*4)>>10, (kexp_elems*4)>>10,
                (gate_elems*4)>>10, (gdn_out_elems*4)>>10, (norm_buf_elems*4)>>10);
        }
        let arena: Option<DeviceBuffer<u8>> =
            if arena_on { Some(gpu.alloc::<u8>(arena_bytes)?) } else { None };
        // Running byte cursor into the arena. Each carve advances by the
        // 256B-padded size of the region just taken.
        let mut arena_off: usize = 0;
        let mut carve_f32 = |elems: usize| -> Result<DeviceBuffer<f32>, anyhow::Error> {
            let a = arena.as_ref().expect("arena present when arena_on");
            let buf = DeviceBuffer::<f32>::borrow_bytes(a, arena_off, elems);
            arena_off += align256(elems * 4);
            Ok(buf)
        };

        // bf16 shadows: arena-backed (gated) or owning alloc (default).
        // NOTE: these are carved LAST in the arena (after the donors +
        // main4), so the actual carve happens further below — here we only
        // alloc the OFF-path owning buffers; the gated carves are deferred
        // until after the donor/main4 carves to keep the offset order
        // matching the byte-budget computation above.
        let hidden_bf16    = if bf16_on && !arena_on { Some(gpu.alloc::<u16>(seq_len * h)?) } else { None };
        let scratch_bf16   = if bf16_on && !arena_on { Some(gpu.alloc::<u16>(seq_len * h)?) } else { None };
        let scratch2_bf16  = if bf16_on && !arena_on { Some(gpu.alloc::<u16>(seq_len * h)?) } else { None };
        let attn_out_bf16  = if bf16_on && !arena_on { Some(gpu.alloc::<u16>(seq_len * h)?) } else { None };
        let moe_accum_bf16 = if bf16_on && !arena_on { Some(gpu.alloc::<u16>(seq_len * h)?) } else { None };

        // memtrace: approximate total SOA scratch bytes.
        // Major f32 buffers: hidden, scratch, scratch2, attn_out, qkv, qkv_conv,
        //   q_expanded, k_expanded, alpha, beta, gate, gdn_state, gdn_out, norm_buf,
        //   conv_state_gpu, conv_state_new, fa_q_gate, fa_q, fa_k, fa_v, fa_gate,
        //   fa_out, sdp_part_*, router, topk, expert buffers, moe_g_*, positions, logits, argmax.
        // bf16 doubles for hidden/scratch/qkv/gdn when bf16_on.
        let _soa_approx: usize = {
            let f32_main = (4 * seq_len * h) // hidden, scratch, scratch2, attn_out
                + (2 * seq_len * qkv_dim) // qkv, qkv_conv
                + (2 * seq_len * n_v * s_k) // q_expanded, k_expanded
                + (2 * seq_len * n_v) // alpha, beta
                + (seq_len * gate_dim)
                + (n_v * s_k * s_v) // gdn_state
                + (2 * seq_len * n_v * s_v) // gdn_out, norm_buf
                + (2 * qkv_dim * conv_pad) // conv_state_gpu, conv_state_new
                + (seq_len * fa_qg_dim) // fa_q_gate
                + (seq_len * w.n_heads * w.head_dim) // fa_q
                + (2 * seq_len * w.n_kv_heads * w.head_dim) // fa_k, fa_v
                + (seq_len * w.n_heads * w.head_dim) // fa_gate
                + (seq_len * w.n_heads * w.head_dim) // fa_out
                + (sdp_part_slots(n_sessions, seq_len, w.n_heads, verify_scratch) * w.head_dim) // sdp_part_out (cascade-instance-gated)
                + (sdp_part_slots(n_sessions, seq_len, w.n_heads, verify_scratch) * 2) // sdp_part_max + lse
                + w.n_experts + (2 * w.n_experts_used) // router, topk
                + (3 * w.intermediate_size) + h // expert_gate/up/act + expert_down
                + (seq_len * h) // moe_accum
                + 3 * seq_len + w.vocab_size + seq_len.max(1); // positions (3 M-RoPE axes), logits, argmax
            let bf16_part = if bf16_on {
                (5 * seq_len * h * 2) // hidden/scratch/scratch2/attn_out/moe_accum bf16
                + (seq_len * qkv_dim * 2) // qkv_bf16
                + (2 * seq_len * n_v * s_k * 2) // q/k_expanded_bf16
                + (2 * seq_len * n_v * 2) // alpha/beta_bf16
                + (seq_len * gate_dim * 2) // gate_bf16
                + (2 * seq_len * n_v * s_v * 2) // gdn_out/norm_buf_bf16
                + (n_v * s_k * s_v * 2) // gdn_state_bf16
                + (2 * qkv_dim * conv_pad * 2) // conv_state_*_bf16
            } else { 0 };
            let moe_g = (2 * (seq_len * w.n_experts_used * h + 16 * h)) // in + down
                + (2 * (seq_len * w.n_experts_used * w.intermediate_size + 16 * w.intermediate_size)) // gate + up
                + (seq_len * w.n_experts) + (seq_len * w.n_experts_used) + (seq_len * w.n_experts_used) // logits, idx, wgt
                + (seq_len * w.n_experts_used * 3); // chunks
            let shared_e = (3 * seq_len * shared_intermediate) + (seq_len * h) + seq_len;
            (f32_main * 4) + bf16_part + (moe_g * 2) + (shared_e * 4)
        };
        // NOTE: the `memtrace_alloc!(scope="scratch.alloc_soa")` retag is
        // emitted at the END of this function (after the struct is built),
        // AFTER every `gpu.alloc` below has parked its bytes in `Tag::Other`
        // via the FFI seam, and with the EXACT owned-byte sum (not the
        // `_soa_approx` estimate). `memtrace_alloc!` is a retag
        // (Other→Scratch), not an allocator; emitting it here (pre-alloc)
        // would saturating-subtract from a `Tag::Other` balance that doesn't
        // yet hold those bytes (scratch is built before forward fills
        // `Other`), permanently corrupting both counters. See scope_to_tag:
        // scratch.* → Tag::Scratch.

        // Allocate the GDN-projection donor buffers as locals so the MoE
        // group-GEMM bf16 fields can borrow non-owning aliases into them
        // (buf_reuse). When reuse is off, the moe_g_* fields fall back to
        // owning allocations of their exact size.
        // Arena-backed (gated) or owning (default). Carve order MUST match
        // the arena_bytes budget computed above: 7 donors, then main4,
        // then the 5 bf16 shadows.
        let (qkv_buf, qkv_conv_buf, q_expanded_buf, k_expanded_buf,
             gate_buf, gdn_out_buf, norm_buf_buf): (
            DeviceBuffer<f32>, DeviceBuffer<f32>, DeviceBuffer<f32>,
            DeviceBuffer<f32>, DeviceBuffer<f32>, DeviceBuffer<f32>,
            DeviceBuffer<f32>,
        ) = if arena_on {
            (
                carve_f32(qkv_elems)?,
                carve_f32(qkvc_elems)?,
                carve_f32(qexp_elems)?,
                carve_f32(kexp_elems)?,
                carve_f32(gate_elems)?,
                carve_f32(gdn_out_elems)?,
                carve_f32(norm_buf_elems)?,
            )
        } else {
            (
                gpu.alloc(qkv_elems)?,
                gpu.alloc(qkvc_elems)?,
                gpu.alloc(qexp_elems)?,
                gpu.alloc(kexp_elems)?,
                gpu.alloc(gate_elems)?,
                gpu.alloc(gdn_out_elems)?,
                gpu.alloc(norm_buf_elems)?,
            )
        };
        // main4 (f32, seq*h each) — arena-backed (gated) or owning. Carved
        // AFTER the 7 donors to match the arena_bytes budget order.
        let (hidden_buf, scratch_buf, scratch2_buf, attn_out_buf): (
            DeviceBuffer<f32>, DeviceBuffer<f32>, DeviceBuffer<f32>, DeviceBuffer<f32>,
        ) = if arena_on {
            // hidden + scratch live; scratch2 + attn_out dead under the carrier
            // (placeholder size) — MUST match the arena_bytes budget order/sizes.
            (carve_f32(seq_len * h)?, carve_f32(seq_len * h)?,
             carve_f32(main4_live_elems(scratch2_dead_f32))?,
             carve_f32(main4_live_elems(attn_out_dead_f32))?)
        } else {
            (gpu.alloc(seq_len * h)?, gpu.alloc(seq_len * h)?,
             gpu.alloc(seq_len * h)?, gpu.alloc(main4_live_elems(attn_out_dead_f32))?)
        };
        // P2 (MTP-scratch unified arena): jump the byte cursor forward to
        // `phase_bytes` before carving the bf16 shadows. When
        // `mtp_bp_reserve` widened the f32-region floor past the donors'+
        // main4's own natural usage (`f32_region_bytes`), `arena_off` here
        // still only reflects the SMALLER natural usage — the extra
        // padding is dead space reserved for MTP's own bp_* borrow (see
        // `mtp_bp_region`/`acquire_bp_scratch`). The bf16 shadows must
        // start AFTER that padding, or MTP's `borrow_bytes` calls into
        // this same arena would alias live bf16-shadow bytes. No-op
        // (`arena_off` already == `phase_bytes` == `f32_region_bytes`)
        // whenever `mtp_bp_reserve <= f32_region_bytes` (every caller
        // except the one live-MTP chunked-prefill call site).
        //
        // Forward-only: `phase_bytes >= f32_region_bytes`, and the 11 f32
        // carves above advance `arena_off` by exactly the 11 terms
        // `f32_region_bytes` sums, so this can never REWIND the cursor over
        // a live f32 carve. Pinned in debug builds because a future edit
        // that adds a carve above without adding its term to
        // `f32_region_bytes` would silently overlay the bf16 shadows on top
        // of it.
        debug_assert!(
            !arena_on || arena_off <= phase_bytes,
            "arena f32 carves ({arena_off} B) overran the f32-region budget ({phase_bytes} B)",
        );
        arena_off = phase_bytes;
        // 5 bf16 shadows (u16, seq*h each) — carved LAST in the arena.
        // (OFF-path owning allocs were already taken above as
        // hidden_bf16..moe_accum_bf16; here we override them with arena
        // aliases when gated.)
        let mut carve_u16 = |elems: usize| -> DeviceBuffer<u16> {
            let a = arena.as_ref().expect("arena present when arena_on");
            let buf = DeviceBuffer::<u16>::borrow_bytes(a, arena_off, elems);
            arena_off += align256(elems * 2);
            buf
        };
        let (hidden_bf16, scratch_bf16, scratch2_bf16, attn_out_bf16, moe_accum_bf16) =
            if arena_on {
                (
                    Some(carve_u16(seq_len * h)),
                    Some(carve_u16(seq_len * h)),
                    Some(carve_u16(seq_len * h)),
                    Some(carve_u16(seq_len * h)),
                    Some(carve_u16(seq_len * h)),
                )
            } else {
                (hidden_bf16, scratch_bf16, scratch2_bf16, attn_out_bf16, moe_accum_bf16)
            };
        debug_assert!(!arena_on || arena_off <= arena_bytes,
            "arena overflow: used={} budget={}", arena_off, arena_bytes);
        let (moe_g_in_bf16, moe_g_down_bf16, moe_g_gate_bf16, moe_g_up_bf16) = if buf_reuse {
            (
                DeviceBuffer::<u16>::borrow_bytes(&qkv_buf, 0, moe_in_u16),
                DeviceBuffer::<u16>::borrow_bytes(&qkv_conv_buf, 0, moe_down_u16),
                DeviceBuffer::<u16>::borrow_bytes(&q_expanded_buf, 0, moe_gate_u16),
                DeviceBuffer::<u16>::borrow_bytes(&k_expanded_buf, 0, moe_up_u16),
            )
        } else {
            (
                gpu.alloc::<u16>(moe_in_u16)?,
                gpu.alloc::<u16>(moe_down_u16)?,
                gpu.alloc::<u16>(moe_gate_u16)?,
                gpu.alloc::<u16>(moe_up_u16)?,
            )
        };
        // Overlay #2: FA-projection buffers alias GDN-only donors when
        // reuse is on. fa_q_gate -> qkv_conv (f32, sequential vs the
        // moe_g_down alias and the GDN conv use); fa_q/fa_gate/fa_out ->
        // gate/gdn_out/norm_buf (GDN-only, untouched in FA layers).
        // fa_k/fa_v stay owning (only 8 MB each — not worth aliasing).
        //
        // Only valid when GDN donors actually exist (GDN-hybrid archs like
        // Qwen3.6). Gemma 4 has no GDN layers, so the donors above are
        // sized to 1 element and borrowing into them would be OOB — fall
        // back to owning allocs sized to the per-layer FA envelope
        // (q_per_token/kv_per_token) for that arch.
        let fa_overlay = buf_reuse && gdn_cfg_opt.is_some();
        // Stage 3: when gated, fa_q_gate/fa_gate/fa_out hold bf16 (Stage 2),
        // so their f32-typed borrow only needs bf16-width capacity (the donor
        // was shrunk to bf16 width above). fa_q stays full f32 width — its
        // `.len()` is the seq-inference source (attention.rs:319). fa_q_gate/
        // fa_gate/fa_out `.len()` are not inferred from, so a reduced count
        // is safe; the m<=64 f32 partial-chunk path writes << this capacity.
        let fa_qg_borrow = if stage3_fadonor { (fa_qg * 2).div_ceil(4) } else { fa_qg };
        let fa_hd_borrow = if stage3_fadonor { (fa_hd_seq * 2).div_ceil(4) } else { fa_hd_seq };
        let (fa_q_gate, fa_q, fa_gate, fa_out) = if fa_overlay {
            (
                DeviceBuffer::<f32>::borrow_bytes(&qkv_conv_buf, 0, fa_qg_borrow),
                DeviceBuffer::<f32>::borrow_bytes(&gate_buf, 0, fa_hd_seq),
                DeviceBuffer::<f32>::borrow_bytes(&gdn_out_buf, 0, fa_hd_borrow),
                DeviceBuffer::<f32>::borrow_bytes(&norm_buf_buf, 0, fa_hd_borrow),
            )
        } else {
            (
                gpu.alloc::<f32>(unused_seq * fa_qg_dim)?,
                gpu.alloc::<f32>(unused_seq * q_per_token)?,
                gpu.alloc::<f32>(unused_seq * q_per_token)?,
                gpu.alloc::<f32>(unused_seq * q_per_token)?,
            )
        };

        // Overlay #3 (built here so the donor *_buf locals are still in
        // scope — they move into the struct fields below). The 6 big bf16
        // GDN shadows alias the dead f32 donors per the offset map above
        // when bf16_overlay; owning allocs of exact size otherwise
        // (byte-identical when reuse is off / non-GDN arch).
        // alpha/beta/gdn_state/conv_state bf16 stay owning (tiny).
        let qkv_bf16 = if bf16_on {
            if bf16_overlay { Some(DeviceBuffer::<u16>::borrow_bytes(&qkv_conv_buf, 0, seq_len * qkv_dim)) }
            else { Some(gpu.alloc::<u16>(seq_len * qkv_dim)?) }
        } else { None };
        // GDN prefill bf16 conv-chain transpose target [qkv_dim, seq] bf16.
        // Aliases the dead f32 `qkv` donor (qkv_buf holds >= seq*qkv_dim
        // f32 = >= seq*qkv_dim*2 u16 bytes). qkv_bf16 lives in qkv_conv (not
        // qkv) under the overlay, so qkv is free during the bf16 conv-chain.
        // Owning alloc when reuse is off / non-GDN arch.
        let qkv_conv_bf16 = if bf16_on && gdn_cfg_opt.is_some() {
            if buf_reuse { Some(DeviceBuffer::<u16>::borrow_bytes(&qkv_buf, 0, seq_len * qkv_dim)) }
            else { Some(gpu.alloc::<u16>(seq_len * qkv_dim)?) }
        } else { None };
        let q_expanded_bf16 = if bf16_on {
            if bf16_overlay { Some(DeviceBuffer::<u16>::borrow_bytes(&k_expanded_buf, 0, seq_len * n_v * s_k)) }
            else { Some(gpu.alloc::<u16>(seq_len * n_v * s_k)?) }
        } else { None };
        let k_expanded_bf16 = if bf16_on {
            if bf16_overlay { Some(DeviceBuffer::<u16>::borrow_bytes(&gdn_out_buf, 0, seq_len * n_v * s_k)) }
            else { Some(gpu.alloc::<u16>(seq_len * n_v * s_k)?) }
        } else { None };
        let gate_bf16 = if bf16_on {
            if bf16_overlay { Some(DeviceBuffer::<u16>::borrow_bytes(&q_expanded_buf, 0, seq_len * gate_dim)) }
            else { Some(gpu.alloc::<u16>(seq_len * gate_dim)?) }
        } else { None };
        let gdn_out_bf16 = if bf16_on {
            if bf16_overlay { Some(DeviceBuffer::<u16>::borrow_bytes(&norm_buf_buf, 0, seq_len * n_v * s_v)) }
            else { Some(gpu.alloc::<u16>(seq_len * n_v * s_v)?) }
        } else { None };
        // norm_buf_bf16 -> upper half of qkv_conv, after qkv_bf16
        // (qkv_bf16 occupies seq*qkv_dim u16 = seq*qkv_dim*2 bytes).
        let norm_buf_bf16 = if bf16_on {
            if bf16_overlay { Some(DeviceBuffer::<u16>::borrow_bytes(&qkv_conv_buf, seq_len * qkv_dim * 2, seq_len * n_v * s_v)) }
            else { Some(gpu.alloc::<u16>(seq_len * n_v * s_v)?) }
        } else { None };

        // Build the struct first (every owning `gpu.alloc` / arena carve
        // above + below parks its bytes in Tag::Other via the FFI seam),
        // THEN tally the EXACT owned-byte sum and emit ONE
        // `memtrace_alloc!(scratch.alloc_soa)` to retag the whole base
        // footprint Other→Scratch. `_soa_approx` (computed above) is the
        // pre-exact aggregate ESTIMATE; it no longer drives the tag
        // accounting (which must be exact, or Other/Scratch drift across
        // session cycles) and is retained only as a `_`-prefixed estimate.
        // The `owns()`-gated tally below is robust to the contiguous-arena
        // overlay: arena-carved base buffers are non-owning aliases
        // (excluded) and the single owning `_arena` block is counted once.
        //
        // `shared_gate_out` is hoisted into a local (same idiom as
        // `qkv_buf`/`gate_buf`/`norm_buf_buf` above) so `shared_act` can
        // optionally borrow a non-owning alias into it (see
        // `dense_act_aliases_gate` above) instead of owning its own
        // allocation — saves one full `unused_seq * shared_intermediate`
        // f32 buffer on the Qwen dense arch.
        let shared_gate_out_buf = gpu.alloc::<f32>(unused_seq * shared_intermediate)?;
        let shared_act_buf = if dense_act_aliases_gate {
            DeviceBuffer::<f32>::borrow_bytes(&shared_gate_out_buf, 0, unused_seq * shared_intermediate)
        } else {
            gpu.alloc::<f32>(unused_seq * shared_intermediate)?
        };
        let mut s = Self {
            hidden: hidden_buf,
            scratch: scratch_buf,
            scratch2: scratch2_buf,
            attn_out: attn_out_buf,

            hidden_bf16,
            scratch_bf16,
            scratch2_bf16,
            attn_out_bf16,
            moe_accum_bf16,
            scratch_bf16_fresh: false,
            scratch2_bf16_fresh: false,
            // ADR-007 Phase 5 dense-FFN decode fast path variant `a`: not part
            // of the contiguous-arena overlay (small: see
            // `shared_act_bf16_rows`), so it is
            // always its own owning alloc when bf16 is on — but only for the
            // Qwen dense arch (see `is_qwen_dense_arch` above): Gemma4/Qwen-MoE
            // can never take the `LAIATH_DENSE_FFN_M64` fast path (dense_mlp.rs
            // gates it on `is_qwen_dense`), so allocating this for them would
            // be pure dead VRAM.
            // Rows: `shared_act_bf16_rows` (FIX16-K Goal 7, DA-14). A verify
            // scratch holds its own m_total rows (the RowInvariantMultiM verify,
            // any m_total). Any other scratch keeps min(unused_seq, 128), the
            // HEAD value: a prefill scratch (unused_seq = chunk size, e.g. 512)
            // gets 128 rows while its prefill fast path stays at the 64-row
            // bucket, so rows 65..128 are never written there: (128 - 64) x
            // intermediate x 2 B = 2228224 B dead per scratch at intermediate
            // 17408 (accepted cost; not grown by FIX16-K).
            shared_act_bf16: if bf16_on && is_qwen_dense_arch {
                Some(gpu.alloc::<u16>(shared_act_bf16_rows(unused_seq, verify_scratch) * shared_intermediate)?)
            } else { None },

            // Donors for the MoE-gGEMM overlay (see buf_reuse above).
            // Grown to max(own-use, borrower-bytes); the moe_g_* fields
            // hold non-owning aliases into these when reuse is on.
            qkv: qkv_buf,
            qkv_conv: qkv_conv_buf,
            q_expanded: q_expanded_buf,
            k_expanded: k_expanded_buf,
            alpha: gpu.alloc(seq_len * n_v)?,
            beta: gpu.alloc(seq_len * n_v)?,
            // GDN-only donors for the FA overlay (#2); grown to host the
            // fa_q/fa_gate/fa_out aliases when reuse is on.
            gate: gate_buf,
            gdn_state: gpu.alloc(n_v * s_k * s_v)?,
            gdn_out: gdn_out_buf,
            norm_buf: norm_buf_buf,
            conv_state_gpu: gpu.alloc(qkv_dim * conv_pad)?,
            conv_state_new: gpu.alloc(qkv_dim * conv_pad)?,

            qkv_bf16,
            qkv_conv_bf16,
            q_expanded_bf16,
            k_expanded_bf16,
            alpha_bf16:      if bf16_on { Some(gpu.alloc::<u16>(seq_len * n_v)?) } else { None },
            beta_bf16:       if bf16_on { Some(gpu.alloc::<u16>(seq_len * n_v)?) } else { None },
            gate_bf16,
            gdn_out_bf16,
            norm_buf_bf16,
            gdn_state_bf16:      if bf16_on { Some(gpu.alloc::<u16>(n_v * s_k * s_v)?) } else { None },
            conv_state_gpu_bf16: if bf16_on { Some(gpu.alloc::<u16>(qkv_dim * conv_pad)?) } else { None },
            conv_state_new_bf16: if bf16_on { Some(gpu.alloc::<u16>(qkv_dim * conv_pad)?) } else { None },

            // fa_q_gate/fa_q/fa_gate/fa_out are aliased onto the GDN
            // donors qkv_conv/gate/gdn_out/norm_buf when buf_reuse on a
            // GDN-hybrid arch (overlay #2, built above); otherwise owning
            // allocs sized to the per-layer FA envelope (Gemma 4:
            // max(SWA=4096, FA=8192); Qwen: w.n_heads*w.head_dim). fa_k/fa_v
            // stay owning (kv_per_token envelope — only ~8 MB each).
            fa_q_gate,
            fa_q,
            fa_k:    gpu.alloc(unused_seq * kv_per_token)?,
            fa_v:    gpu.alloc(unused_seq * kv_per_token)?,
            fa_gate,
            fa_out,

            fa_qbf16: None,
            rot: None,
            fa_kbf16: None,
            fa_vbf16: None,
            fa_obf16: None,
            fa_alpha_ones: None,
            fa_q_htd_bf16:  None,
            fa_k_htd_bf16:  None,
            fa_v_htd_bf16:  None,
            fa_scores_f32:  None,
            fa_probs_bf16:  None,
            fa_out_htd_f32: None,

            // Two-phase chunked SDP decode intermediates.
            // MAX_CHUNK_NUM=64 matches the kernel's ESIMD_DEC_MAX_CHUNK_NUM
            // (enough for kv_len up to 8192 at chunk_size=128).
            // Right-sized by the chunked-SDP Q-rows-per-launch cap (SDP_MAX_SEQ_Q=8
            // — multi-Q m<=4 contract plus headroom). Earlier code scaled by
            // seq_len.max(1), which at seq_len=26K allocated ~27GB of part_out
            // that the decode/verify kernels never touched, OOM'ing the GPU on
            // the very first RMSNorm. Prefill doesn't invoke this path at all.
            // Cascade-partitioned (Stage 3 host wiring): MAX_CASCADE_N sessions,
            // each reserving `part_session_stride = MAX_CHUNK_TOTAL * CASCADE_VERIFY_M
            // * w.n_heads` row-slots. The cascade FFI writes session s at
            // s*part_session_stride; the per-session tail phase1 + phase2 merge
            // read the same partitioning. Non-cascade callers (single-session
            // decode/prefill/verify) use region 0 slots [0..chunk_num<64) only,
            // indexed by the actual `m`≤4 (NOT CASCADE_VERIFY_M) — MAX_CHUNK_TOTAL=128
            // ≥ the old cap 64 and m≤4 == CASCADE_VERIFY_M, so they stay in bounds.
            // Right-sized (was MAX_CASCADE_N=4, SDP_MAX_SEQ_Q=8): the pool only
            // ever holds mc=3 sessions and verify M≤4, so the 4th region and the
            // 4 extra Q-rows/session were dead reservation. N=3 × M=4 at HD=256:
            // out ≈ 3*128*4*16*256*4B = 24 MB (was 64 MB); max/lse ~96 KB each.
            //
            // ★ CASCADE-INSTANCE GATE (mem fit, 2026-07-08): the N-partitioned
            // cascade partials are ONLY used by batched verify/draft paths that
            // process multiple sessions concurrently — one region per session.
            // Per-session decode (n_sessions=1) and prefill (n_sessions=1) use
            // region-0 only. The batched multi_scratch passes n_sessions=n →
            // exactly `regions_for(n)` = n regions and n-entry pointer arrays
            // (FIX14, "N is never capped": regions = n_sessions, no MAX_CASCADE_N
            // clamp; `cascade_regions_ok` turns a short scratch into an Err).
            // MAX_CHUNK_TOTAL=256 remains correct for ≥120K contexts at CS=1536.
            cascade_part_regions: regions_for(n_sessions),
            // C-VOSDP 5: the verify scratch also holds one pointer/cs entry and 64 * n_heads part
            // slots per n*m pseudo-session (seq_len = m_total); other scratches are unchanged.
            sdp_part_out: gpu.alloc(sdp_part_slots(n_sessions, seq_len, w.n_heads, verify_scratch) * w.head_dim)?,
            sdp_part_max: gpu.alloc(sdp_part_slots(n_sessions, seq_len, w.n_heads, verify_scratch))?,
            sdp_part_lse: gpu.alloc(sdp_part_slots(n_sessions, seq_len, w.n_heads, verify_scratch))?,
            cascade_tail_k_ptrs: gpu.alloc::<u64>(sdp_array_len(n_sessions, seq_len, verify_scratch))?,
            cascade_tail_v_ptrs: gpu.alloc::<u64>(sdp_array_len(n_sessions, seq_len, verify_scratch))?,
            cascade_tail_bt_ptrs: gpu.alloc::<u64>(sdp_array_len(n_sessions, seq_len, verify_scratch))?,
            cascade_tail_attend: gpu.alloc::<i32>(sdp_array_len(n_sessions, seq_len, verify_scratch))?,
            cascade_tail_chunkn: gpu.alloc::<i32>(sdp_array_len(n_sessions, seq_len, verify_scratch))?,

            // Sized for batched router proj (Gemma 4 prefill writes
            // [seq_len, n_experts] in one matvec). Qwen-style decode
            // (seq_len=1) used only `n_experts` slots; that was a
            // latent buffer overflow on Gemma multi-token prefill —
            // the matvec wrote `seq * n_experts` floats but the buffer
            // only held `n_experts`, clobbering whatever was allocated
            // next on the device arena. Symptom on the R6 staircase:
            // monotonic per-row drift in MoE output for rows 1..seq-1.
            router_logits: gpu.alloc(seq_len.max(1) * moe_n_exp)?,
            top_k_indices: gpu.alloc(moe_n_used)?,
            top_k_weights: gpu.alloc(moe_n_used)?,
            expert_gate: gpu.alloc(moe_e_inter)?,
            expert_up: gpu.alloc(moe_e_inter)?,
            expert_act: gpu.alloc(moe_e_inter)?,
            expert_down: gpu.alloc(h)?,
            moe_scattered_act_f32: None,
            moe_scattered_down_f32: None,
            moe_mc5_grouped: Minicpm5GroupedScratch::default(),
            dk1_scratch_f32_fresh: false,
            dk1_k2: false,
            dk1_kv_bundle: None,
            gemma4_moe_act_buf: None,
            gemma4_moe_down_out: None,
            gemma4_moe_flat_tokidx: None,
            gemma4_moe_flat_wgt: None,
            gemma4_moe_eidx_per_row: None,
            gemma4_moe_grp_in_bf16: None,
            gemma4_moe_grp_row_ids: None,
            gemma4_moe_active_experts: None,
            gemma4_moe_active_count: None,
            moe_accum: gpu.alloc(seq_len * h)?,

            // Phase B group-GEMM scratch. Must hold up to seq_len * n_used rows
            // (one per (token, expert) hit), since each work item is a unique
            // (expert, token) entry in the expert-sorted batch.
            // +M_TILE padding rows: the LGRF GGEMV kernel loads 16 rows per
            // chunk via lsc_gather; on the final (partial) chunk, clamped
            // replicate reads must still land inside the allocation.
            //
            // Aliased into qkv/qkv_conv/q_expanded/k_expanded when
            // buf_reuse (default); owning allocs otherwise. Built above.
            moe_g_in_bf16,
            moe_g_gate_bf16,
            moe_g_up_bf16,
            moe_g_down_bf16,
            moe_g_logits:   gpu.alloc(seq_len * moe_n_exp)?,
            moe_g_topk_idx: gpu.alloc(seq_len * moe_n_used)?,
            moe_g_topk_wgt: gpu.alloc(seq_len * moe_n_used)?,
            moe_g_topk_raw_smoe: None, // resized on first SMOE use
            moe_g_chunks:   gpu.alloc(seq_len * moe_n_used * 3)?,
            moe_g_ws_chunks: gpu.alloc(seq_len * moe_n_used * 3)?,
            moe_g_ws_chunks_dn: gpu.alloc(seq_len * moe_n_used * 3)?,
            moe_g_inv_perm: gpu.alloc(seq_len * moe_n_used)?,
            moe_g_inv_weight: gpu.alloc(seq_len * moe_n_used)?,
            moe_g_expert_offset: gpu.alloc(w.n_experts + 1)?,
            moe_g_expert_counts: gpu.alloc(moe_n_exp)?,
            // R97n: per-expert pointer arrays for batched dequant.
            moe_g_dq_d_ptrs:    gpu.alloc::<u64>(moe_n_exp)?,
            moe_g_dq_dmin_ptrs: gpu.alloc::<u64>(moe_n_exp)?,
            moe_g_dq_sc_ptrs:   gpu.alloc::<u64>(moe_n_exp)?,
            moe_g_dq_qh_ptrs:   gpu.alloc::<u64>(moe_n_exp)?,
            moe_g_dq_qs_ptrs:   gpu.alloc::<u64>(moe_n_exp)?,
            moe_g_dq_out_ptrs:  gpu.alloc::<u64>(moe_n_exp)?,
            // R97n: bf16 scratch for batched dequant. LAZY — None at alloc
            // time; created on demand only when LAIATH_MOE_BATCHED_DEQUANT=1
            // is set (path is OFF by default). Avoids ~128 MB of VRAM
            // sitting unused per ScratchBuffers (caused WL-01 mem-peak gate
            // regression in R97p WL-CI sweep).
            moe_g_dq_scratch: None,
            moe_g_dq_scratch_n_experts_cap: 0,
            shared_gate_out: shared_gate_out_buf,
            shared_up_out: gpu.alloc(unused_seq * shared_intermediate)?,
            // May be a non-owning alias into `shared_gate_out` — see
            // `dense_act_aliases_gate` above.
            shared_act: shared_act_buf,
            // Dense down-proj destination is architecture-conditional (see
            // `layers/dense_mlp.rs:305-314`): Qwen35Dense writes to
            // `moe_accum` directly and never reads `shared_down`, so on
            // that arch this is placeholder-sized (1) rather than
            // `seq_len * h` — same idiom as `unused_seq` above. Gemma4
            // and MoE-Qwen paths (real `shared_down` consumers) keep the
            // full-size allocation.
            shared_down: gpu.alloc(if matches!(w.config.arch_tag(), ModelArch::Qwen35Dense) {
                1
            } else {
                seq_len * h
            })?,
            shared_gate_scalar: gpu.alloc(seq_len)?,

            // 3 axes (M-RoPE T/H/W), row-major by axis — see field doc above.
            positions: gpu.alloc(3 * seq_len)?,

            // M-RoPE `[T,H,W]` frequency-slot split constant — see field doc.
            mrope_section: {
                let section = w.config.rope.fa.mrope_section
                    .unwrap_or(crate::model::config::QWEN35_VL_MROPE_SECTION);
                let buf = gpu.alloc::<i32>(3)?;
                let host: [i32; 3] = [section[0] as i32, section[1] as i32, section[2] as i32];
                buf.copy_from_host(&host)?;
                buf
            },

            logits: gpu.alloc(w.vocab_size)?,
            row_idx: gpu.alloc(w.vocab_size)?,
            // Sized for M slots so fast_batched_verify can do one multi-M
            // argmax launch + one M-int D→H. seq_len=1 → 1 slot, same as before.
            argmax_out: gpu.alloc::<i32>(seq_len.max(1))?,
            logprobs_lse: gpu.alloc::<f32>(1)?,
            logprobs_ids: gpu.alloc::<i32>(MAX_TOP_LOGPROBS_K)?,
            logprobs_logits: gpu.alloc::<f32>(MAX_TOP_LOGPROBS_K)?,

            // Owning contiguous-arena backing for the 16 large buffers
            // above (None on the gate-OFF path). Declared LAST so it
            // drops AFTER every alias field.
            _arena: arena,
            // P2 (MTP-scratch unified arena): f32-region byte length,
            // widened for a live MTP reserve if any (see `mtp_bp_region`).
            arena_phase_bytes: phase_bytes,
            // Tallied below to the EXACT owned-byte sum, then retagged once.
            scratch_tagged_bytes: 0,
            qwen4exp_attn: None,
            qwen4exp_moe: None,
            qwen4exp_dec: None,
            qwen4exp_pf: None,
            qwen4moe_attn: None,
            qwen4moe_dec: None,
            qwen4moe_pf: None,
        };

        // Pin: `shared_act` must only ever be a non-owning alias
        // (`dense_act_aliases_gate`) on the Qwen dense arch. If a future
        // change widens `dense_act_aliases_gate`'s condition without
        // updating this pin, this catches the leak immediately in debug
        // builds instead of silently corrupting Gemma4/MoE-Qwen's separate
        // `shared_gate_out`/`shared_act` reads.
        debug_assert!(
            !dense_act_aliases_gate || matches!(w.config.arch_tag(), ModelArch::Qwen35Dense),
            "shared_act aliasing must be gated to the Qwen dense arch only",
        );
        debug_assert_eq!(
            !s.shared_act.owns(), dense_act_aliases_gate,
            "shared_act.owns() must track dense_act_aliases_gate exactly",
        );

        // EXACT per-tag accounting: sum `size_bytes()` over every field for
        // which `owns()` is true. This auto-excludes the non-owning
        // `borrow_bytes` aliases regardless of arch:
        //   - `moe_g_{in,gate,up,down}_bf16` are aliases when `buf_reuse`
        //     (their f32 donors qkv/q_expanded/k_expanded/qkv_conv ARE owned
        //     and counted once);
        //   - `fa_{q_gate,q,gate,out}` are aliases when `fa_overlay`
        //     (GDN-hybrid archs like Qwen); on Gemma 4 (no GDN) `fa_overlay`
        //     is false so they ARE owned and counted.
        // The lazy `Option<DeviceBuffer>` fields are all `None` at
        // construction (each carries 0 bytes here); their bytes enter the
        // tally on first `ensure_*` via `ensure_tagged`.
        //
        // The owned bytes are ALREADY in Tag::Other (parked there by every
        // `gpu.alloc` above via the FFI seam). The single `memtrace_alloc!`
        // below retags exactly that sum Other→Scratch. `impl Drop` emits the
        // symmetric Scratch→Other before the per-field DeviceBuffer drops
        // subtract from Other.
        let mut owned: usize = 0;
        macro_rules! add_owned {
            ($f:expr) => {{ if $f.owns() { owned += $f.size_bytes(); } }};
        }
        add_owned!(s.hidden);
        add_owned!(s.scratch);
        add_owned!(s.scratch2);
        add_owned!(s.attn_out);
        add_owned!(s.qkv);
        add_owned!(s.qkv_conv);
        add_owned!(s.q_expanded);
        add_owned!(s.k_expanded);
        add_owned!(s.alpha);
        add_owned!(s.beta);
        add_owned!(s.gate);
        add_owned!(s.gdn_state);
        add_owned!(s.gdn_out);
        add_owned!(s.norm_buf);
        add_owned!(s.conv_state_gpu);
        add_owned!(s.conv_state_new);
        add_owned!(s.fa_q_gate);
        add_owned!(s.fa_q);
        add_owned!(s.fa_k);
        add_owned!(s.fa_v);
        add_owned!(s.fa_gate);
        add_owned!(s.fa_out);
        add_owned!(s.router_logits);
        add_owned!(s.top_k_indices);
        add_owned!(s.top_k_weights);
        add_owned!(s.expert_gate);
        add_owned!(s.expert_up);
        add_owned!(s.expert_act);
        add_owned!(s.expert_down);
        add_owned!(s.moe_accum);
        add_owned!(s.shared_gate_out);
        add_owned!(s.shared_up_out);
        add_owned!(s.shared_act);
        add_owned!(s.shared_down);
        add_owned!(s.shared_gate_scalar);
        add_owned!(s.positions);
        add_owned!(s.mrope_section);
        add_owned!(s.logits);
        add_owned!(s.row_idx);
        add_owned!(s.argmax_out);
        add_owned!(s.logprobs_lse);
        add_owned!(s.logprobs_ids);
        add_owned!(s.logprobs_logits);
        add_owned!(s.sdp_part_out);
        add_owned!(s.sdp_part_max);
        add_owned!(s.sdp_part_lse);
        add_owned!(s.moe_g_in_bf16);
        add_owned!(s.moe_g_gate_bf16);
        add_owned!(s.moe_g_up_bf16);
        add_owned!(s.moe_g_down_bf16);
        add_owned!(s.moe_g_logits);
        add_owned!(s.moe_g_topk_idx);
        add_owned!(s.moe_g_topk_wgt);
        add_owned!(s.moe_g_chunks);
        add_owned!(s.moe_g_ws_chunks);
        add_owned!(s.moe_g_ws_chunks_dn);
        add_owned!(s.moe_g_inv_perm);
        add_owned!(s.moe_g_inv_weight);
        add_owned!(s.moe_g_expert_offset);
        add_owned!(s.moe_g_expert_counts);
        add_owned!(s.moe_g_dq_d_ptrs);
        add_owned!(s.moe_g_dq_dmin_ptrs);
        add_owned!(s.moe_g_dq_sc_ptrs);
        add_owned!(s.moe_g_dq_qh_ptrs);
        add_owned!(s.moe_g_dq_qs_ptrs);
        add_owned!(s.moe_g_dq_out_ptrs);
        // The bf16 activation/GDN shadows are owned when present (bf16_on).
        macro_rules! add_owned_opt {
            ($f:expr) => {{ if let Some(b) = $f.as_ref() { if b.owns() { owned += b.size_bytes(); } } }};
        }
        add_owned_opt!(s.hidden_bf16);
        add_owned_opt!(s.scratch_bf16);
        add_owned_opt!(s.scratch2_bf16);
        add_owned_opt!(s.attn_out_bf16);
        add_owned_opt!(s.moe_accum_bf16);
        add_owned_opt!(s.shared_act_bf16);
        add_owned_opt!(s.qkv_bf16);
        add_owned_opt!(s.qkv_conv_bf16);
        add_owned_opt!(s.q_expanded_bf16);
        add_owned_opt!(s.k_expanded_bf16);
        add_owned_opt!(s.alpha_bf16);
        add_owned_opt!(s.beta_bf16);
        add_owned_opt!(s.gate_bf16);
        add_owned_opt!(s.gdn_out_bf16);
        add_owned_opt!(s.norm_buf_bf16);
        add_owned_opt!(s.gdn_state_bf16);
        add_owned_opt!(s.conv_state_gpu_bf16);
        add_owned_opt!(s.conv_state_new_bf16);
        // Contiguous-arena owner (LAIATH_GDN_PREFILL_BF16 gate ON): the 16
        // large base buffers above are then non-owning `borrow_bytes` aliases
        // (each excluded by `owns()`), and THIS single block holds their
        // bytes. Counting it here keeps the tally exact — its `DeviceBuffer`
        // (typed u16, alloc'd as u8 via from_raw) frees against Tag::Other on
        // Drop just like any owning buffer. None on the gate-OFF path (each
        // base buffer owns its own bytes and is counted individually above).
        add_owned_opt!(s._arena);

        s.scratch_tagged_bytes = owned;
        // Retag the exact owned base footprint Other→Scratch. Single emit —
        // do NOT also emit `_soa_approx` (that was the pre-exact estimate,
        // now superseded by the exact `owned` tally). Touch the `_`-prefixed
        // binding so it stays live as documentation of the prior estimate.
        let _ = _soa_approx;
        memtrace_alloc!(scope = "scratch.alloc_soa", bytes = s.scratch_tagged_bytes, device = "gpu");

        Ok(s)
    }
}

/// `shared_act_bf16` row ceiling of a non-verify (prefill / decode / solo verify)
/// scratch: the HEAD value before FIX16-K (the old 128-row RI bound), so a
/// prefill scratch gains no dead VRAM from the lifted RI bound (DA-14).
const SHARED_ACT_NON_VERIFY_MAX_ROWS: usize = 128;

/// Row count of `shared_act_bf16` (DA-14, FIX16-K Goal 7). A multi-session verify
/// scratch (`alloc_soa_verify`, `unused_seq` = its own m_total, reallocated when
/// m_total grows) holds every row: the RowInvariantMultiM verify runs the dense
/// FFN fast path at `m = m_total` with no row bound. Any other scratch keeps
/// `min(unused_seq, 128)` as before.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn shared_act_bf16_rows(unused_seq: usize, verify_scratch: bool) -> usize {
    if verify_scratch { unused_seq } else { unused_seq.min(SHARED_ACT_NON_VERIFY_MAX_ROWS) }
}

/// Cascade partial regions for an `n_sessions` scratch: one per session, never
/// capped (FIX14); 0 sessions still keeps region 0.
#[cfg(any(feature = "sycl", test))]
pub(crate) fn regions_for(n_sessions: usize) -> usize {
    n_sessions.max(1)
}

/// Entries of the five `cascade_tail_*` arrays (C-VOSDP 5): `regions_for(n_sessions)`,
/// and for the verify scratch at least `seq_len` (= m_total pseudo-sessions).
#[cfg(any(feature = "sycl", test))]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn sdp_array_len(n_sessions: usize, seq_len: usize, verify_scratch: bool) -> usize {
    if verify_scratch { regions_for(n_sessions).max(seq_len) } else { regions_for(n_sessions) }
}

/// Slots of `sdp_part_max` / `sdp_part_lse` (`sdp_part_out`: times head_dim): today's
/// `regions_for(n) * MAX_CHUNK_TOTAL * CASCADE_VERIFY_M * n_heads`, and for the verify
/// scratch at least `seq_len * 64 * n_heads` (the pseudo stride of C-VOSDP 5).
#[cfg(any(feature = "sycl", test))]
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn sdp_part_slots(n_sessions: usize, seq_len: usize, n_heads: usize, verify_scratch: bool) -> usize {
    let today = regions_for(n_sessions) * MAX_CHUNK_TOTAL * CASCADE_VERIFY_M * n_heads;
    if verify_scratch { today.max(seq_len * 64 * n_heads) } else { today }
}

/// `Err` when a scratch with `regions` cascade regions cannot serve `n`
/// sessions (a refusal, never a reroute to a per-session loop).
#[cfg(any(feature = "sycl", test))]
pub(crate) fn cascade_regions_ok(regions: usize, n: usize) -> Result<(), String> {
    if regions >= n {
        Ok(())
    } else {
        Err(format!(
            "cascade_part_regions={regions} < n_sessions={n}: batched cascade scratch too small"
        ))
    }
}

/// Bytes of one cascade region (part out + max + lse, f32).
#[cfg(any(feature = "sycl", test))]
pub(crate) fn cascade_region_bytes(n_heads: usize, head_dim: usize) -> usize {
    MAX_CHUNK_TOTAL * CASCADE_VERIFY_M * n_heads * (head_dim + 2) * 4
}

#[cfg(test)]
mod host_tests {
    use super::{cascade_region_bytes, cascade_regions_ok, regions_for, shared_act_bf16_rows};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn cascade_regions_rows() {
        assert!(cascade_regions_ok(17, 17).is_ok());
        let e = cascade_regions_ok(17, 18).unwrap_err();
        assert!(e.contains("17") && e.contains("18"), "{e}");
        assert!(cascade_regions_ok(16, 17).is_err());
        assert!(cascade_regions_ok(1, 1).is_ok());
        assert_eq!(cascade_region_bytes(24, 256), 256 * 4 * 24 * 258 * 4);
        assert_eq!(cascade_region_bytes(24, 256), 25362432);
        assert_eq!(regions_for(17), 17);
        assert_eq!(regions_for(0), 1);
        // t200 RT-215: the N=5 worst case (one n-region scratch per slot).
        assert_eq!(crate::dspine_regions_bytes(5, 25362432), 25 * 25362432);
        assert_eq!(crate::dspine_regions_bytes(5, 25362432), 634060800);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn shared_act_rows_cover_ri_cap() {
        // Verify scratch: rows = its own m_total (FIX16-K Goal 7, any m).
        assert_eq!(shared_act_bf16_rows(16, true), 16);
        assert_eq!(shared_act_bf16_rows(128, true), 128);
        assert_eq!(shared_act_bf16_rows(144, true), 144);
        assert_eq!(shared_act_bf16_rows(272, true), 272);
        // Prefill / decode / solo-verify scratch: never above HEAD's 128 rows.
        assert_eq!(shared_act_bf16_rows(16, false), 16);
        assert_eq!(shared_act_bf16_rows(64, false), 64);
        assert_eq!(shared_act_bf16_rows(80, false), 80);
        assert_eq!(shared_act_bf16_rows(128, false), 128);
        assert_eq!(shared_act_bf16_rows(512, false), 128);
    }
}

#[cfg(feature = "sycl")]
impl Drop for ScratchBuffers {
    fn drop(&mut self) {
        // Drop glue (this body) runs BEFORE the per-field `DeviceBuffer`
        // drops. Emit the symmetric Scratch→Other retag for the EXACT live
        // tally here, so when the owning `DeviceBuffer::Drop`s subsequently
        // subtract their bytes from Tag::Other, Other nets back to its
        // pre-construction baseline (and Scratch nets to 0). Non-owning
        // aliases were never added to the tally and their Drop is a no-op,
        // so they don't perturb either counter.
        //
        // ScratchBuffers has DeviceBuffer fields and is NOT Clone/Copy, so
        // Drop fires exactly once per instance — the tally is consumed once.
        memtrace_free!(
            scope = "scratch.alloc_soa",
            bytes = self.scratch_tagged_bytes,
            device = "gpu"
        );
    }
}

#[cfg(all(test, feature = "sycl"))]
mod tests {
    use super::{arena_phase_and_total_bytes, dense_act_aliasing_enabled, mtp_bp_layout, stage3_donor_bf16_gate};

    // --- P1: mtp_bp_layout (MTP's own bp_* scratch byte layout) --------
    //
    // `mtp_bp_layout` takes 4 scalar dims (h, n_heads, head_dim, n_kv)
    // rather than `&ModelWeights` — see the doc comment on `mtp_bp_layout`
    // for why (ModelWeights holds live GPU handles and cannot be
    // constructed device-free). Both pins below derive the expected byte
    // count from the SAME formula `mtp_qwen.rs::acquire_bp_scratch`'s
    // pre-existing `_bp_total_elems_corrected` comment already documents:
    //   total_elems = cap * (8*h + n_heads*head_dim*3 + n_kv*head_dim*2 + 1)
    //   total_bytes = total_elems * 4
    // (the `+1` is the i32 `pos` array, same 4-byte width as f32). At
    // cap=4096 every one of the 12 sub-region byte sizes below is already
    // a multiple of 4096, so the 4096B alignment padding this function
    // adds is a no-op for both pins (verified by cross-checking against
    // the direct per-region sum, not just the closed-form total).

    #[test]
    fn mtp_bp_layout_qwen38_27b_shape_cap_4096() {
        // Qwen3.8-27B (GQA-6 dense): hidden_size=5120, num_attention_heads=24,
        // head_dim=256, num_key_value_heads=4 (decision 007-qwen38-27b-
        // dense-gguf-enablement.md line 34's config table). This is the
        // exact arch the deleted donor_cap clamp was patching around
        // (n_heads*head_dim=6144 vs 2h=10240 — the GQA-6 case where the
        // old overlay-donor formula under-covered MTP's real need).
        let (h, n_heads, head_dim, n_kv, cap) = (5120usize, 24usize, 256usize, 4usize, 4096usize);
        let layout = mtp_bp_layout(h, n_heads, head_dim, n_kv, cap);
        // total_elems = 4096*(8*5120 + 24*256*3 + 4*256*2 + 1)
        //             = 4096*(40960 + 18432 + 2048 + 1) = 4096*61441 = 251,662,336
        // total_bytes = *4 = 1,006,649,344
        assert_eq!(layout.bytes, 1_006_649_344);
        // Sub-region offsets are strictly increasing and end exactly at
        // `bytes` minus the last region's own (already-aligned) size.
        for i in 1..12 {
            assert!(layout.off[i] > layout.off[i - 1], "offset {i} not increasing");
        }
        assert_eq!(layout.off[11] + 4096 * 4, layout.bytes, "pos region (idx 11) must end at layout.bytes");
    }

    #[test]
    fn mtp_bp_layout_qwen36_shape_cap_4096() {
        // Qwen3.6-35B-A3B (incumbent MoE): hidden_size=2048,
        // num_attention_heads=16, head_dim=256, num_key_value_heads=2
        // (same doc/table, incumbent column). This is the arch where
        // `n_heads*head_dim == 2h` holds (4096 == 4096) — the identity the
        // deleted donor_cap clamp's comments called out as the ONLY case
        // where the old per-donor overlay reached the full requested cap.
        let (h, n_heads, head_dim, n_kv, cap) = (2048usize, 16usize, 256usize, 2usize, 4096usize);
        let layout = mtp_bp_layout(h, n_heads, head_dim, n_kv, cap);
        // total_elems = 4096*(8*2048 + 16*256*3 + 2*256*2 + 1)
        //             = 4096*(16384 + 12288 + 1024 + 1) = 4096*29697 = 121,638,912
        // total_bytes = *4 = 486,555,648
        assert_eq!(layout.bytes, 486_555_648);
    }

    // --- P2: arena f32-region floor / total-byte split ------------------
    //
    // Pins the byte-neutrality claim: `mtp_bp_reserve == 0` (every caller
    // except the one live-MTP chunked-prefill site) must reproduce
    // exactly `f32_region_bytes + bf16_region_bytes` — the SAME expression
    // `alloc_soa_opt_scoped` computed before this change (just spread
    // across 3 `+`-terms it built into one `arena_bytes` local instead of
    // pre-splitting into `f32_region_bytes`/`bf16_region_bytes`).

    #[test]
    fn arena_phase_and_total_bytes_zero_reserve_is_byte_neutral() {
        let f32_region_bytes = 671_088_640usize; // arbitrary but realistic (640 MiB)
        let bf16_region_bytes = 167_772_160usize; // arbitrary (160 MiB)
        let (phase_bytes, arena_bytes) =
            arena_phase_and_total_bytes(f32_region_bytes, bf16_region_bytes, /*mtp_bp_reserve=*/ 0);
        assert_eq!(phase_bytes, f32_region_bytes);
        assert_eq!(arena_bytes, f32_region_bytes + bf16_region_bytes);
    }

    #[test]
    fn arena_phase_and_total_bytes_reserve_below_f32_region_is_noop() {
        let f32_region_bytes = 671_088_640usize;
        let bf16_region_bytes = 167_772_160usize;
        let (phase_bytes, arena_bytes) =
            arena_phase_and_total_bytes(f32_region_bytes, bf16_region_bytes, /*mtp_bp_reserve=*/ 1024);
        assert_eq!(phase_bytes, f32_region_bytes);
        assert_eq!(arena_bytes, f32_region_bytes + bf16_region_bytes);
    }

    #[test]
    fn arena_phase_and_total_bytes_reserve_above_f32_region_widens_floor() {
        let f32_region_bytes = 671_088_640usize;
        let bf16_region_bytes = 167_772_160usize;
        let mtp_bp_reserve = 1_006_649_344usize; // Qwen3.8-27B cap=4096 pin above
        let (phase_bytes, arena_bytes) =
            arena_phase_and_total_bytes(f32_region_bytes, bf16_region_bytes, mtp_bp_reserve);
        assert_eq!(phase_bytes, mtp_bp_reserve);
        assert_eq!(arena_bytes, mtp_bp_reserve + bf16_region_bytes);
    }

    // Regression test for the R2R nondeterminism fix: `stage3_donor_bf16`
    // (the GDN-only qkv/q_expanded/k_expanded donor shrink) must stay OFF at
    // seq_len <= 64, because at seq_len <= 64
    // `quant_matvec_batched_soa_kq_bf16out` refuses to run and gdn.rs falls
    // back to a full f32-width qkv write — shrinking the donor there
    // overflows into the neighboring qkv_conv donor (aliases qkv_bf16 onto
    // qkv's own backing memory), causing the read-after-write race this
    // guard exists to prevent. This is a pure boolean-logic test (no GPU
    // device needed) exercising `stage3_donor_bf16_gate` directly — the same
    // function `alloc_soa_opt_scoped` calls to compute `stage3_donor_bf16`.
    // It is behind `feature = "sycl"` only because `stage3_donor_bf16_gate`
    // itself is `#[cfg(feature = "sycl")]` (it lives next to the SYCL-only
    // `ScratchBuffers` allocator); the logic under test has no SYCL/GPU
    // dependency.

    #[test]
    fn stage3_donor_bf16_gate_seq_len_64_stays_full_f32_width() {
        // All other gating flags true; seq_len exactly at the boundary (64)
        // must NOT shrink (guard is `seq_len > 64`, not `>=`).
        assert!(!stage3_donor_bf16_gate(
            /*bf16_overlay=*/ true,
            /*gdn_prefill_bf16=*/ true,
            /*gdn_bf16_prefill_capable=*/ true,
            /*seq_len=*/ 64,
        ));
    }

    #[test]
    fn stage3_donor_bf16_gate_seq_len_65_shrinks_to_bf16_width() {
        // One token past the boundary (65) — with all other flags true this
        // must shrink. Confirms the boundary is exactly `> 64`, not off-by-one.
        assert!(stage3_donor_bf16_gate(
            /*bf16_overlay=*/ true,
            /*gdn_prefill_bf16=*/ true,
            /*gdn_bf16_prefill_capable=*/ true,
            /*seq_len=*/ 65,
        ));
    }

    #[test]
    fn stage3_donor_bf16_gate_seq_len_128_shrinks_to_bf16_width() {
        // A larger, chunk-realistic seq_len also shrinks under the same
        // other-flag conditions.
        assert!(stage3_donor_bf16_gate(true, true, true, 128));
    }

    #[test]
    fn stage3_donor_bf16_gate_off_when_any_other_flag_false() {
        // Sanity: even past the seq_len boundary, any other flag being
        // false must keep the donor at full f32 width.
        assert!(!stage3_donor_bf16_gate(false, true, true, 128));
        assert!(!stage3_donor_bf16_gate(true, false, true, 128));
        assert!(!stage3_donor_bf16_gate(true, true, false, 128));
    }

    // --- in-place SwiGLU aliasing gate (`dense_act_aliases_gate`) --------
    //
    // Device-free pins for the arch gate + `LAIATH_DENSE_ACT_ALIAS=0`
    // opt-out. Must stay OFF for every non-Qwen35Dense arch (Gemma4,
    // MoE-Qwen) regardless of the env var, since those paths read
    // `shared_gate_out` and `shared_act` as separate buffers.

    #[test]
    fn dense_act_aliases_gate_on_for_qwen35_dense_by_default() {
        assert!(dense_act_aliasing_enabled(
            /*is_qwen35_dense_arch=*/ true,
            /*alias_env_disabled=*/ false,
        ));
    }

    #[test]
    fn dense_act_aliases_gate_off_when_env_disabled() {
        assert!(!dense_act_aliasing_enabled(
            /*is_qwen35_dense_arch=*/ true,
            /*alias_env_disabled=*/ true,
        ));
    }

    #[test]
    fn dense_act_aliases_gate_off_for_non_qwen35_dense_arch() {
        // Gemma4/MoE-Qwen: must stay OFF even if the env var is unset
        // (i.e. would otherwise enable aliasing) — the arch gate must be
        // the deciding factor, not the env var alone.
        assert!(!dense_act_aliasing_enabled(
            /*is_qwen35_dense_arch=*/ false,
            /*alias_env_disabled=*/ false,
        ));
        assert!(!dense_act_aliasing_enabled(false, true));
    }
}
