// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! MTP scratch buffer pool for concurrent speculative decode sessions.
//!
//! Each MTP session needs its own `MtpScratchBuffersQwen35Moe` (~20 MB: compute
//! scratch + SDP partials + MTP KV). This pool pre-allocates N handles at
//! engine init and hands them out to RequestSlots on demand. The heavy
//! `GpuSessionCache` is NOT part of this pool — it lives on `RequestSlot.gpu_cache`.
//!
//! Thread safety: The pool is only accessed from the single driver thread.
//! No Mutex needed — plain Vec with index tracking.

#[cfg(feature = "sycl")]
use super::mtp::MtpScratchBuffersQwen35Moe;

/// Handle returned by `acquire`. Holds the pool index for release.
#[cfg(feature = "sycl")]
pub struct MtpScratchHandle {
    pub index: usize,
}

/// Pool of pre-allocated MTP scratch buffers.
///
/// Sized at engine init to `max_concurrent` (from `MtpOperatingMode`).
/// Tracks in-use state via a separate `Vec<bool>` — scratch buffers are
/// never moved out, only borrowed via index.
/// Long-lived scratch shared by the batched MTP draft dispatch. Pre-
/// allocated at engine init alongside the per-session scratches so the
/// driver doesn't pay 6 `gpu.alloc` calls per scheduler tick (each
/// USM alloc on UMA L0 syncs the queue — at N=4 the alloc overhead
/// exceeds the MoE weight-amortization win).
///
/// Sized for `MAX_N = pool_size` and `MAX_K = 8` (the engine-wide
/// `argmax_out` cap). `vocab_size`, `n_experts`, `n_used`, `hidden`
/// come from `ModelWeights` and are constant for the engine's
/// lifetime.
#[cfg(feature = "sycl")]
pub struct MtpBatchedScratch {
    /// Capacity ceiling — actual `n` used per call is ≤ this.
    pub max_n: usize,
    /// Per-step LM-head input stack, [max_n, hidden] u16.
    pub multi_normed_bf16: laiath_kernels::gpu::DeviceBuffer<u16>,
    /// LM-head output stack, [max_n, vocab] f32.
    pub multi_logits: laiath_kernels::gpu::DeviceBuffer<f32>,
    /// Per-step per-session argmax, [max_n * MAX_K] i32.
    pub multi_argmax: laiath_kernels::gpu::DeviceBuffer<i32>,
    /// MoE input stack, [max_n, hidden] u16.
    pub multi_ffn_normed_bf16: laiath_kernels::gpu::DeviceBuffer<u16>,
    /// MoE output stack, [max_n, hidden] u16.
    pub multi_moe_accum_bf16: laiath_kernels::gpu::DeviceBuffer<u16>,
    /// Router output stack, [max_n, n_experts] f32.
    pub multi_router_logits: laiath_kernels::gpu::DeviceBuffer<f32>,
    /// Top-k indices stack, [max_n, n_used] i32.
    pub multi_top_k_idx: laiath_kernels::gpu::DeviceBuffer<i32>,
    /// Top-k weights stack, [max_n, n_used] f32.
    pub multi_top_k_wgt: laiath_kernels::gpu::DeviceBuffer<f32>,
    /// Pointer-array slabs for the 4 batched attention/output Q4_0
    /// matvecs in `batched_mtp_draft_step_n_sessions_inner`. Each pair
    /// stages N device pointers (as u64) for one matvec stage so the
    /// `_n_sessions` kernel can read them as `*const *const u16` /
    /// `*const *mut f32`. Allocated once at engine init; the host writes
    /// fresh ptrs at the start of each batched draft call (per-session
    /// scratch buffers are pool-allocated, so the addresses themselves
    /// are stable across all k draft steps within one call).
    ///
    /// Layout for each pair:
    ///   - `_in_ptrs[max_n]` u64  — `*const u16` cast to u64 host-side
    ///   - `_out_ptrs[max_n]` u64 — `*mut f32`  cast to u64 host-side
    ///
    /// Stages (in pipeline order):
    ///   - fc: FC projection      (input=concat_bf16_stack, output=hidden)
    ///   - qg: Q+gate projection (input=normed_bf16, output=q_gate)
    ///   - k:  K projection      (input=normed_bf16, output=k)
    ///   - v:  V projection      (input=normed_bf16, output=v)
    ///   - op: output projection (input=ffn_normed_bf16-as-scratch, output=normed)
    pub fc_in_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub fc_out_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub qg_in_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub qg_out_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub k_in_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub k_out_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub v_in_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub v_out_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub op_in_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub op_out_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    /// Per-session bf16 staging for FC inputs: [max_n, 2*hidden] u16.
    /// The original f32-in FC (`quant_matvec`) reads buf.concat (f32);
    /// the batched ptr-array kernel is bf16-in only. Per-session loop
    /// runs an f32→bf16 copy from concat → this buffer's `[sess * 2h]`
    /// row, then the batched FC reads from these offsets via fc_in_ptrs.
    /// Math-equivalence (AC1) verified for the resulting bf16-truncation
    /// of FC inputs by the equiv test (argmax-level, not bit-identity).
    pub concat_bf16_stack: laiath_kernels::gpu::DeviceBuffer<u16>,
    /// Draft cascade (CS#draft): pooled Q for the shared-prefix DPAS call.
    /// [max_n, n_heads, head_dim] f32 — the N per-session draft Q (m=1) copied
    /// contiguously so the cascade shared FFI reads session s at stride
    /// n_heads*head_dim. `None` until first use (lazy).
    pub cascade_q_pool: laiath_kernels::gpu::DeviceBuffer<f32>,
    // Mem-fit reuse (2026-06-14): the draft cascade's N-partitioned SDP
    // partials (`cascade_part_out/max/lse`, ~6 MB) used to be owned here.
    // They are now REUSED from the VERIFY cascade's `sdp_part_*` buffer
    // (passed into `batched_mtp_draft_step_n_sessions`): draft and verify
    // run sequentially within a scheduler round and never access the
    // partials concurrently, so a single buffer serves both — reclaiming
    // the draft's separate allocation to lower the cascade resident floor.
    /// Draft batched-tail per-session device arrays (uploaded per draft step).
    pub cascade_tail_k_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub cascade_tail_v_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub cascade_tail_bt_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub cascade_tail_attend: laiath_kernels::gpu::DeviceBuffer<i32>,
    pub cascade_tail_chunkn: laiath_kernels::gpu::DeviceBuffer<i32>,
    /// I4 sync-leak fix (perf): the 10 ptr-array uploads (fc/qg/k/v/op ×
    /// in+out) in `batched_mtp_draft_step_n_sessions_inner` upload the SAME
    /// device addresses every draft step (the per-session scratch buffers +
    /// concat_bf16_stack are pool-allocated, stable for the whole call AND
    /// across rounds while the session set is unchanged). Re-uploading them
    /// per step was 10 blocking `copy_from_host` per step = the dominant
    /// per-round host-sync stall (profile: 6.7 small h2d/round). We cache a
    /// signature (the 10 host ptr-arrays hashed) and skip the upload when it
    /// matches the last call. `None` = never uploaded (force upload).
    pub ptr_sig: Option<u64>,
    /// D11 dense-FFN pointer arrays (the Bonsai dense draft head): gate/up input
    /// (`ffn_normed_bf16`), gate out (`expert_gate`), up out (`expert_up`), down input
    /// (`expert_act_bf16`) and down out (`moe_accum`). Uploaded once per call when
    /// `dense_ptr_sig` changes, like the 10 arrays above.
    pub dffn_in_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub dffn_gate_out_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub dffn_up_out_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub dffn_act_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub dffn_down_out_ptrs: laiath_kernels::gpu::DeviceBuffer<u64>,
    pub dense_ptr_sig: Option<u64>,
    /// D11 batched LM head for dtype 143: the N `normed` rows copied contiguously, then
    /// rotated by ONE `rotate_into`. [max_n, hidden] f32.
    pub multi_normed_f32: laiath_kernels::gpu::DeviceBuffer<f32>,
    /// D11: `multi_normed_f32` rotated, the input of the one batched LM-head matvec.
    pub multi_rot_f32: laiath_kernels::gpu::DeviceBuffer<f32>,
}

#[cfg(feature = "sycl")]
impl MtpBatchedScratch {
    pub fn alloc(
        gpu: &laiath_kernels::gpu::GpuDevice,
        weights: &super::weights::ModelWeights,
        max_n: usize,
    ) -> Result<Self, anyhow::Error> {
        const MAX_K: usize = 8;
        let h = weights.hidden_size;
        let vocab = weights.vocab_size;
        let moe = weights.config.moe();
        let n_experts = moe.n_experts;
        let n_used = moe.n_experts_used;

        Ok(Self {
            max_n,
            multi_normed_bf16: gpu.alloc::<u16>(max_n * h)?,
            multi_logits: gpu.alloc::<f32>(max_n * vocab)?,
            multi_argmax: gpu.alloc::<i32>(max_n * MAX_K)?,
            multi_ffn_normed_bf16: gpu.alloc::<u16>(max_n * h)?,
            multi_moe_accum_bf16: gpu.alloc::<u16>(max_n * h)?,
            multi_router_logits: gpu.alloc::<f32>(max_n * n_experts)?,
            multi_top_k_idx: gpu.alloc::<i32>(max_n * n_used)?,
            multi_top_k_wgt: gpu.alloc::<f32>(max_n * n_used)?,
            fc_in_ptrs: gpu.alloc::<u64>(max_n)?,
            fc_out_ptrs: gpu.alloc::<u64>(max_n)?,
            qg_in_ptrs: gpu.alloc::<u64>(max_n)?,
            qg_out_ptrs: gpu.alloc::<u64>(max_n)?,
            k_in_ptrs: gpu.alloc::<u64>(max_n)?,
            k_out_ptrs: gpu.alloc::<u64>(max_n)?,
            v_in_ptrs: gpu.alloc::<u64>(max_n)?,
            v_out_ptrs: gpu.alloc::<u64>(max_n)?,
            op_in_ptrs: gpu.alloc::<u64>(max_n)?,
            op_out_ptrs: gpu.alloc::<u64>(max_n)?,
            concat_bf16_stack: gpu.alloc::<u16>(max_n * 2 * h)?,
            // Draft cascade scratch (m=1). part_session_stride =
            // MAX_CHUNK_TOTAL(128) * seq_q(1) * n_heads.
            cascade_q_pool: gpu.alloc::<f32>(max_n * weights.n_heads * weights.head_dim)?,
            // cascade_part_* reclaimed — draft reuses verify's sdp_part_* (see struct doc).
            cascade_tail_k_ptrs: gpu.alloc::<u64>(max_n)?,
            cascade_tail_v_ptrs: gpu.alloc::<u64>(max_n)?,
            cascade_tail_bt_ptrs: gpu.alloc::<u64>(max_n)?,
            cascade_tail_attend: gpu.alloc::<i32>(max_n)?,
            cascade_tail_chunkn: gpu.alloc::<i32>(max_n)?,
            ptr_sig: None,
            dffn_in_ptrs: gpu.alloc::<u64>(max_n)?,
            dffn_gate_out_ptrs: gpu.alloc::<u64>(max_n)?,
            dffn_up_out_ptrs: gpu.alloc::<u64>(max_n)?,
            dffn_act_ptrs: gpu.alloc::<u64>(max_n)?,
            dffn_down_out_ptrs: gpu.alloc::<u64>(max_n)?,
            dense_ptr_sig: None,
            multi_normed_f32: gpu.alloc::<f32>(max_n * h)?,
            multi_rot_f32: gpu.alloc::<f32>(max_n * h)?,
        })
    }
}

#[cfg(feature = "sycl")]
pub struct MtpScratchPool {
    scratches: Vec<MtpScratchBuffersQwen35Moe>,
    in_use: Vec<bool>,
    /// Long-lived batched-draft scratch (Plan §6 perf instrumentation).
    /// `None` when `pool_size < 2` (batched draft never fires).
    pub batched: Option<MtpBatchedScratch>,
}

#[cfg(feature = "sycl")]
impl MtpScratchPool {
    /// Create a pool with `n` pre-allocated scratch buffers.
    pub fn new(
        n: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
        weights: &super::weights::ModelWeights,
        max_context: usize,
        mtp_backing: std::sync::Arc<super::shared_kv_backing::SharedKvBacking>,
    ) -> Result<Self, anyhow::Error> {
        let mut scratches = Vec::with_capacity(n);
        for _ in 0..n {
            let scratch = MtpScratchBuffersQwen35Moe::alloc(
                gpu,
                weights,
                max_context,
                mtp_backing.clone(),
            )?;
            scratches.push(scratch);
        }
        let in_use = vec![false; n];
        // Batched scratch only useful when N ≥ 2. Skip the alloc on
        // single-session pools (saves ~5 MB device memory).
        let batched = if n >= 2 {
            Some(MtpBatchedScratch::alloc(gpu, weights, n)?)
        } else {
            None
        };
        Ok(Self { scratches, in_use, batched })
    }

    /// Acquire a scratch buffer index. Returns `None` if all slots are in use.
    pub fn acquire(&mut self) -> Option<MtpScratchHandle> {
        for (i, used) in self.in_use.iter_mut().enumerate() {
            if !*used {
                *used = true;
                return Some(MtpScratchHandle { index: i });
            }
        }
        None
    }

    /// Get mutable reference to the scratch associated with a handle.
    pub fn get_mut(&mut self, handle: &MtpScratchHandle) -> &mut MtpScratchBuffersQwen35Moe {
        debug_assert!(self.in_use[handle.index], "accessing released scratch handle");
        &mut self.scratches[handle.index]
    }

    /// Get N distinct per-session scratches AND a mutable reference to
    /// the long-lived batched-draft scratch in one borrow. The batched
    /// scratch is kept on the pool but not aliased with any per-session
    /// scratch, so we can hand both out under one `&mut self` borrow
    /// without needing split tricks at the call site.
    pub fn get_many_mut_with_batched(
        &mut self,
        indices: &[usize],
    ) -> (Vec<&mut MtpScratchBuffersQwen35Moe>, Option<&mut MtpBatchedScratch>) {
        // Same distinctness checks as `get_many_mut`.
        debug_assert!(
            {
                let mut sorted: Vec<usize> = indices.to_vec();
                sorted.sort_unstable();
                sorted.windows(2).all(|w| w[0] != w[1])
            },
            "get_many_mut_with_batched: indices must be pairwise distinct, got {indices:?}"
        );
        for &i in indices {
            debug_assert!(
                self.in_use[i],
                "get_many_mut_with_batched: scratch slot {i} is not in_use"
            );
        }

        let base = self.scratches.as_mut_ptr();
        let len = self.scratches.len();
        let mut out = Vec::with_capacity(indices.len());
        for &i in indices {
            assert!(i < len, "scratch index {i} out of bounds (pool size {len})");
            // SAFETY: distinct indices verified; pointers don't alias.
            // Lifetime tied to `&mut self`.
            let r: &mut MtpScratchBuffersQwen35Moe = unsafe { &mut *base.add(i) };
            out.push(r);
        }
        (out, self.batched.as_mut())
    }

    /// Get N distinct mutable references to scratch buffers by index.
    /// Used by the batched MTP draft driver to pull N per-session
    /// scratches into one slice in a single call. Indexes must be
    /// pairwise distinct (debug-asserted).
    ///
    /// # Safety
    /// Aliasing is checked at debug-build time: panics if any two
    /// indices coincide. The borrow returned ties back to `&mut self`
    /// so the borrow checker prevents concurrent reborrows.
    pub fn get_many_mut(
        &mut self,
        indices: &[usize],
    ) -> Vec<&mut MtpScratchBuffersQwen35Moe> {
        // Distinctness check (debug only) — release builds rely on
        // the caller (driver thread) maintaining the invariant.
        debug_assert!(
            {
                let mut sorted: Vec<usize> = indices.to_vec();
                sorted.sort_unstable();
                sorted.windows(2).all(|w| w[0] != w[1])
            },
            "get_many_mut: indices must be pairwise distinct, got {indices:?}"
        );
        for &i in indices {
            debug_assert!(
                self.in_use[i],
                "get_many_mut: scratch slot {i} is not in_use"
            );
        }

        // Take an owned raw pointer to the Vec's buffer. The returned
        // slice has lifetime `'a` tied to `&'a mut self` so two
        // simultaneous calls into get_many_mut on the same pool
        // can't compile.
        let base = self.scratches.as_mut_ptr();
        let len = self.scratches.len();
        let mut out = Vec::with_capacity(indices.len());
        for &i in indices {
            assert!(i < len, "scratch index {i} out of bounds (pool size {len})");
            // SAFETY: indices verified distinct above; pointers don't
            // alias. Lifetime tied to `&mut self`.
            let r: &mut MtpScratchBuffersQwen35Moe = unsafe { &mut *base.add(i) };
            out.push(r);
        }
        out
    }

    /// Release a scratch buffer back to the pool.
    pub fn release(&mut self, handle: MtpScratchHandle) {
        debug_assert!(self.in_use[handle.index], "double-release of scratch handle");
        self.scratches[handle.index].kv.set_kv_pos(0);
        self.in_use[handle.index] = false;
    }

    /// Number of available (not-in-use) slots.
    pub fn available(&self) -> usize {
        self.in_use.iter().filter(|&&u| !u).count()
    }

    /// Total pool capacity.
    pub fn capacity(&self) -> usize {
        self.scratches.len()
    }
}

/// Pool of pre-allocated **Gemma 4** MTP scratch buffers for concurrent
/// speculative decode sessions (#668 tasks #2/#4).
///
/// Mirrors the Qwen `MtpScratchPool` interface (acquire / release / get_mut)
/// MINUS the `MtpBatchedScratch` — the Gemma 4 draft head is M=1-only today
/// (per-session draft loop; weight-amortised ptr-array batching is Phase 2).
/// Each `MtpScratchBuffersGemma4` is FROZEN_KV: it has NO persistent MTP-KV
/// backing (the 4-layer draft head cross-attends MAIN's KV), so there is no
/// `mtp_backing` argument and `release` does NOT reset a KV pos.
///
/// Thread safety: same single-driver-thread invariant as `MtpScratchPool`.
#[cfg(feature = "sycl")]
pub struct MtpScratchPoolGemma4 {
    scratches: Vec<super::drafts::gemma4_mtp::MtpScratchBuffersGemma4>,
    in_use: Vec<bool>,
    /// Phase-3 batched-N draft scratch (`#668` task #6). Lazily allocated /
    /// re-sized for the current co-scheduled session count `n`. Independent
    /// of the per-session `scratches` above (the N=1 / verify-reference path
    /// keeps using those). `None` until the first N>=2 draft round.
    batched: Option<super::drafts::gemma4_mtp::MtpBatchedScratchGemma4>,
}

#[cfg(feature = "sycl")]
impl MtpScratchPoolGemma4 {
    /// Create a pool with `n` pre-allocated Gemma 4 MTP scratch buffers.
    ///
    /// `main_hidden` is the MAIN backbone hidden size (asserted equal to
    /// `mtp_g4.config.backbone_hidden` inside `MtpScratchBuffersGemma4::alloc`).
    pub fn new(
        n: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
        mtp_g4: &super::mtp_gemma4::MtpHeadWeightsGemma4Soa,
        main_hidden: usize,
    ) -> Result<Self, anyhow::Error> {
        let mut scratches = Vec::with_capacity(n);
        for _ in 0..n {
            let scratch = super::drafts::gemma4_mtp::MtpScratchBuffersGemma4::alloc(
                gpu,
                mtp_g4,
                main_hidden,
            )?;
            scratches.push(scratch);
        }
        let in_use = vec![false; n];
        Ok(Self { scratches, in_use, batched: None })
    }

    /// Get (lazily allocating / re-sizing) the batched-N draft scratch sized
    /// for `n` sessions. `main_hidden` must equal `mtp_g4.config.backbone_hidden`.
    /// Reused across draft rounds; reallocated only on first use or `n` change.
    #[cfg(feature = "sycl")]
    pub fn batched_for(
        &mut self,
        n: usize,
        gpu: &laiath_kernels::gpu::GpuDevice,
        mtp_g4: &super::mtp_gemma4::MtpHeadWeightsGemma4Soa,
        main_hidden: usize,
    ) -> Result<&mut super::drafts::gemma4_mtp::MtpBatchedScratchGemma4, anyhow::Error> {
        let need_realloc = match &self.batched {
            Some(b) => b.n != n,
            None => true,
        };
        if need_realloc {
            self.batched = Some(
                super::drafts::gemma4_mtp::MtpBatchedScratchGemma4::alloc(
                    gpu, mtp_g4, main_hidden, n,
                )?,
            );
        }
        Ok(self.batched.as_mut().expect("batched scratch populated above"))
    }

    /// Acquire a scratch buffer index. Returns `None` if all slots are in use.
    pub fn acquire(&mut self) -> Option<MtpScratchHandle> {
        for (i, used) in self.in_use.iter_mut().enumerate() {
            if !*used {
                *used = true;
                return Some(MtpScratchHandle { index: i });
            }
        }
        None
    }

    /// Get mutable reference to the scratch associated with a handle.
    pub fn get_mut(
        &mut self,
        handle: &MtpScratchHandle,
    ) -> &mut super::drafts::gemma4_mtp::MtpScratchBuffersGemma4 {
        debug_assert!(self.in_use[handle.index], "accessing released gemma4 scratch handle");
        &mut self.scratches[handle.index]
    }

    /// Release a scratch buffer back to the pool. Unlike the Qwen pool there
    /// is no MTP-KV pos to reset (FROZEN_KV — the draft head only READS MAIN's
    /// paged KV via the per-session side-channel).
    pub fn release(&mut self, handle: MtpScratchHandle) {
        debug_assert!(self.in_use[handle.index], "double-release of gemma4 scratch handle");
        self.in_use[handle.index] = false;
    }

    /// Number of available (not-in-use) slots.
    pub fn available(&self) -> usize {
        self.in_use.iter().filter(|&&u| !u).count()
    }

    /// Total pool capacity.
    pub fn capacity(&self) -> usize {
        self.scratches.len()
    }
}

/// MTP operating mode, selected at engine init based on VRAM budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpOperatingMode {
    /// N concurrent MTP sessions (pool_size = max_concurrent), each sized
    /// for the full requested `max_ctx`. The MTP head is single-layer with
    /// bf16 K+V at `kv_stride` per position; even at `B=4 × 9216` the total
    /// MTP-KV footprint stays under ~150 MB for current Qwen3.6-35B-A3B
    /// dims, well inside the 28 GB UMA budget.
    Concurrent { pool_size: usize },
    /// Single MTP session, max_ctx up to full requested.
    SingleLongCtx,
    /// MTP disabled (no MTP weights loaded).
    Disabled,
}

impl MtpOperatingMode {
    /// Select mode from config and VRAM constraints.
    ///
    /// Logic:
    /// - If MTP weights not loaded -> Disabled
    /// - If env LAIATH_MTP_MODE=concurrent -> Concurrent (pool=max_concurrent)
    /// - If env LAIATH_MTP_MODE=single -> SingleLongCtx
    /// - If max_concurrent >= 2 -> Concurrent (pool=max_concurrent, ctx capped at 2048)
    /// - Otherwise -> SingleLongCtx (single user, full ctx)
    pub fn select(has_mtp: bool, max_concurrent: usize, _max_ctx: usize) -> Self {
        if !has_mtp {
            return Self::Disabled;
        }

        if let Ok(mode) = std::env::var("LAIATH_MTP_MODE") {
            match mode.as_str() {
                "concurrent" => return Self::Concurrent { pool_size: max_concurrent.max(1) },
                "single" => return Self::SingleLongCtx,
                _ => {}
            }
        }

        if max_concurrent >= 2 {
            Self::Concurrent { pool_size: max_concurrent }
        } else {
            Self::SingleLongCtx
        }
    }

    /// Pool size for this mode.
    pub fn pool_size(&self) -> usize {
        match self {
            Self::Concurrent { pool_size } => *pool_size,
            Self::SingleLongCtx => 1,
            Self::Disabled => 0,
        }
    }

    /// Effective max_ctx for MTP sessions in this mode. Both Concurrent
    /// and SingleLongCtx honor the full requested `max_ctx`. The prior
    /// 2048 cap on Concurrent silently truncated the MTP scratch KV for
    /// long-prompt B>=2 workloads (e.g. WL-07 8K×4) and made the cold-path
    /// `mtp_prefill_soa` write past capacity, which surfaced as
    /// `m5_mtp_drafted=0` and `decode_tps=null` for every session.
    pub fn effective_max_ctx(&self, requested_max_ctx: usize) -> usize {
        match self {
            Self::Concurrent { .. } => requested_max_ctx,
            Self::SingleLongCtx => requested_max_ctx,
            Self::Disabled => 0,
        }
    }

    /// Returns true iff this mode permits batched MTP-draft dispatch
    /// AND the pool has capacity for `eligible` simultaneous sessions.
    /// Used by `step_spec_draft` to gate the
    /// `step_spec_draft_batched` path; the per-session fall-through
    /// (`mtp_draft_step_chained`) remains the N=1 / SingleLongCtx /
    /// Disabled path.
    ///
    /// `SingleLongCtx` and `Disabled` always return false even when
    /// `eligible >= 2` — defense-in-depth for AC8 in plan v3.
    pub fn permits_batching(&self, eligible: usize) -> bool {
        matches!(self, Self::Concurrent { pool_size } if *pool_size >= eligible)
    }
}

#[cfg(test)]
mod permits_batching_tests {
    use super::MtpOperatingMode;

    #[test]
    fn concurrent_with_capacity_permits() {
        let m = MtpOperatingMode::Concurrent { pool_size: 4 };
        assert!(m.permits_batching(2));
        assert!(m.permits_batching(4));
    }

    #[test]
    fn concurrent_undersized_pool_rejects() {
        let m = MtpOperatingMode::Concurrent { pool_size: 2 };
        assert!(!m.permits_batching(3));
        assert!(!m.permits_batching(99));
    }

    #[test]
    fn single_long_ctx_never_permits() {
        let m = MtpOperatingMode::SingleLongCtx;
        assert!(!m.permits_batching(2));
        assert!(!m.permits_batching(0));
    }

    #[test]
    fn disabled_never_permits() {
        let m = MtpOperatingMode::Disabled;
        assert!(!m.permits_batching(2));
    }
}

/// Speculative decode phase state machine.
/// Stored in `MtpSlotState.phase` on the RequestSlot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecPhase {
    /// MTP head prefill pending (after main-model prefill completes).
    AwaitMtpPrefill,
    /// Ready to draft k tokens. Scheduler emits SpecDraft.
    ReadyToDraft,
    /// k drafts produced. Scheduler emits SpecVerify.
    ReadyToVerify,
    /// Verify complete, tokens ready to emit.
    ReadyToEmit,
}

/// Per-slot MTP speculative state. Persists across scheduler iterations.
#[cfg(feature = "sycl")]
pub struct MtpSlotState {
    /// Pool handle for the MTP scratch buffers.
    pub scratch_index: usize,
    /// Current phase in the spec-decode state machine.
    pub phase: SpecPhase,
    /// Draft tokens produced by the last SpecDraft (len = k).
    pub draft_tokens: Vec<u32>,
    /// MTP KV position checkpoint before draft (for rollback).
    pub mtp_kv_checkpoint: usize,
    /// Last verified/accepted token ID.
    pub last_confirmed: u32,
    /// Hidden state from verify bonus position (MTP head dim = 2048).
    pub last_hidden: Vec<f32>,
    /// Output tokens generated so far.
    pub generated: Vec<u32>,
    /// session.pos at the start of verify (for GDN rollback).
    pub verify_start_pos: usize,
    /// GDN snapshot tracking: previous position for interval capture.
    pub prev_pos_for_snap: usize,
    /// Stats: total tokens drafted across all rounds.
    pub total_drafted: usize,
    /// Stats: total tokens accepted across all rounds.
    pub total_accepted: usize,
    /// Stats: number of verify rounds where draft step 0 (the first
    /// draft token) survived (accepted >= 1).
    pub rounds_step0_survived: u32,
    /// Stats: number of verify rounds where draft step 1 (the second
    /// draft token, k=2 only) survived (accepted >= 2).
    pub rounds_step1_survived: u32,
    /// Stats: total number of verify rounds completed.
    pub rounds_total: u32,
    /// Max new tokens for this request.
    pub max_new_tokens: usize,
    /// MTP draft size (k).
    pub draft_size: usize,
    /// All hidden states from main-model prefill, consumed by AwaitMtpPrefill.
    /// Set during `run_prefill_chunk` when MTP scheduler path is active.
    pub all_hidden_states: Option<Vec<f32>>,
    /// Full prompt token IDs, needed by `mtp_prefill_soa`.
    pub prompt_ids: Vec<u32>,
    /// EOS token id for stopping.
    pub eos_token_id: u32,
    /// Whether stop_on_eos is enabled.
    pub stop_on_eos: bool,
    /// MTP KV was obtained via per-chunk radix block sharing (ADR-12
    /// index-aliased). When true, `step_spec_mtp_prefill` skips the
    /// forward-pass-based MTP KV build and transitions directly to
    /// ReadyToDraft — the MTP KV blocks are already populated from
    /// the shared FA blocks.
    pub mtp_kv_from_shared: bool,
}

#[cfg(feature = "sycl")]
impl MtpSlotState {
    pub fn new(
        scratch_index: usize,
        max_new_tokens: usize,
        draft_size: usize,
        prompt_ids: Vec<u32>,
        eos_token_id: u32,
        stop_on_eos: bool,
    ) -> Self {
        Self {
            scratch_index,
            phase: SpecPhase::AwaitMtpPrefill,
            draft_tokens: Vec::with_capacity(draft_size),
            mtp_kv_checkpoint: 0,
            last_confirmed: 0,
            last_hidden: Vec::new(),
            generated: Vec::new(),
            verify_start_pos: 0,
            prev_pos_for_snap: 0,
            total_drafted: 0,
            total_accepted: 0,
            rounds_step0_survived: 0,
            rounds_step1_survived: 0,
            rounds_total: 0,
            max_new_tokens,
            draft_size,
            all_hidden_states: None,
            prompt_ids,
            eos_token_id,
            stop_on_eos,
            mtp_kv_from_shared: false,
        }
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w2 {
    use super::*;

    // Host-only: a pool whose `scratches` is empty (no ModelWeights needed). `in_use` is set
    // by hand, so only the bookkeeping paths are driven.
    fn wp21b_pool(in_use: Vec<bool>) -> MtpScratchPool {
        MtpScratchPool { scratches: Vec::new(), in_use, batched: None }
    }

    fn wp21b_panic_msg(r: std::thread::Result<()>) -> String {
        let p = r.expect_err("expected a panic");
        p.downcast_ref::<String>().cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    }

    #[test]
    fn wp21b_pool_available_and_capacity() {
        let pool = wp21b_pool(vec![false, true, false]);
        assert_eq!(pool.available(), 2);
        assert_eq!(pool.capacity(), 0);
        assert_eq!(wp21b_pool(vec![true, true]).available(), 0);
    }

    #[test]
    fn wp21b_get_many_mut_empty_and_out_of_bounds() {
        let mut pool = wp21b_pool(vec![true, true]);
        assert!(pool.get_many_mut(&[]).is_empty());
        let (v, b) = pool.get_many_mut_with_batched(&[]);
        assert!(v.is_empty() && b.is_none());

        // Two distinct, in-use indices run the debug_assert distinctness closure, then the
        // bounds assert fires (the scratch vec is empty).
        let m = wp21b_panic_msg(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = pool.get_many_mut(&[0, 1]);
        })));
        assert!(m.contains("scratch index 0 out of bounds (pool size 0)"), "{m}");
        let m = wp21b_panic_msg(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = pool.get_many_mut_with_batched(&[0, 1]);
        })));
        assert!(m.contains("scratch index 0 out of bounds (pool size 0)"), "{m}");
    }
}

#[cfg(all(test, feature = "sycl"))]
mod cov_tests_w3 {
    use super::*;

    // Host-only pool as in `cov_tests_w2`: empty `scratches`, `in_use` set by hand.
    fn wp28h2_pool(in_use: Vec<bool>) -> MtpScratchPool {
        MtpScratchPool { scratches: Vec::new(), in_use, batched: None }
    }

    fn wp28h2_panic_msg(r: std::thread::Result<()>) -> String {
        let p = r.expect_err("expected a panic");
        p.downcast_ref::<String>().cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_default()
    }

    #[test]
    fn wp28h2_get_many_mut_debug_assert_messages() {
        if !cfg!(debug_assertions) {
            return;
        }
        let mut pool = wp28h2_pool(vec![true, false]);
        let m = wp28h2_panic_msg(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = pool.get_many_mut(&[0, 0]);
        })));
        assert!(m.contains("get_many_mut: indices must be pairwise distinct"), "{m}");
        let m = wp28h2_panic_msg(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = pool.get_many_mut(&[1]);
        })));
        assert!(m.contains("get_many_mut: scratch slot 1 is not in_use"), "{m}");
        let m = wp28h2_panic_msg(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = pool.get_many_mut_with_batched(&[1, 1]);
        })));
        assert!(m.contains("get_many_mut_with_batched: indices must be pairwise distinct"), "{m}");
        let m = wp28h2_panic_msg(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = pool.get_many_mut_with_batched(&[1]);
        })));
        assert!(m.contains("get_many_mut_with_batched: scratch slot 1 is not in_use"), "{m}");
    }

    #[test]
    fn wp28h2_select_env_modes() {
        let prev = std::env::var("LAIATH_MTP_MODE").ok();
        // SAFETY: --test-threads=1; the variable is restored at the end of this test.
        unsafe { std::env::remove_var("LAIATH_MTP_MODE") };
        assert_eq!(MtpOperatingMode::select(false, 4, 1024), MtpOperatingMode::Disabled);
        assert_eq!(MtpOperatingMode::select(true, 4, 1024), MtpOperatingMode::Concurrent { pool_size: 4 });
        assert_eq!(MtpOperatingMode::select(true, 1, 1024), MtpOperatingMode::SingleLongCtx);
        // SAFETY: --test-threads=1; restored below.
        unsafe { std::env::set_var("LAIATH_MTP_MODE", "concurrent") };
        assert_eq!(MtpOperatingMode::select(true, 0, 1024), MtpOperatingMode::Concurrent { pool_size: 1 });
        assert_eq!(MtpOperatingMode::select(false, 4, 1024), MtpOperatingMode::Disabled);
        // SAFETY: --test-threads=1; restored below.
        unsafe { std::env::set_var("LAIATH_MTP_MODE", "single") };
        assert_eq!(MtpOperatingMode::select(true, 8, 1024), MtpOperatingMode::SingleLongCtx);
        // SAFETY: --test-threads=1; restored below.
        unsafe { std::env::set_var("LAIATH_MTP_MODE", "bogus") };
        assert_eq!(MtpOperatingMode::select(true, 3, 1024), MtpOperatingMode::Concurrent { pool_size: 3 });
        assert_eq!(MtpOperatingMode::select(true, 1, 1024), MtpOperatingMode::SingleLongCtx);
        // SAFETY: --test-threads=1; restoring the original value.
        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAIATH_MTP_MODE", v),
                None => std::env::remove_var("LAIATH_MTP_MODE"),
            }
        }
    }
}
