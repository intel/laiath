// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 MoE branch — Stage B.3 wiring of:
//!
//!   1. Router preprocessing (RMSNorm-no-weight + per-dim scale + F32 proj)
//!   2. softmax → top-k → renormalize + per_expert_scale fold
//!      (`laiath_softmax_then_topk_renorm_batched`)
//!   3. fused gate+up + GeGLU
//!      (`laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in`)
//!   4. Q5_1 down projection
//!      (`laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch`)
//!   5. Weighted accumulation of per-expert outputs into `buf.moe_accum`
//!
//! Differences from `moe.rs::moe_forward` (Qwen):
//!   - softmax-then-topk-renorm vs Qwen's topk-then-softmax (math is
//!     equivalent for the top-k weights but the kernel folds in the
//!     per-expert scale).
//!   - Single fused gate+up Q4_K SOA stream vs Qwen's split gate/up
//!     SOA pair.
//!   - Q5_1 down projection (most layers) — needs the new Q5_1 kernel.
//!     Layer 29 ships Q8_0 and falls through to the existing Q8_0 path.
//!   - No shared expert (Gemma's "shared" is the parallel dense MLP,
//!     handled separately by `dense_mlp_forward`).
//!
//! Multi-token prefill: batched-per-prefill dispatch mirroring Qwen's
//! `moe_forward_prefill_kquant_hybrid` pattern (moe.rs:1709). One
//! launch each for routing/softmax/gather/gate-up-geglu/down/scatter,
//! instead of seq_len × ~11 launches per layer. For seq=1610, top_k=8
//! this collapses ~530k kernel submissions per prefill to ~300.
//!
//! The fused gate+up+GeGLU kernel reads `expert_indices[batch]` to
//! select the per-row expert, so we feed it the bucketed
//! `expert_indices_per_row[total_hits]` array — one launch covers
//! ALL gathered (token, expert) pairs across the prefill. The Q5_1 /
//! Q8_0 down kernels follow the same shape contract.
//!
//! Single-token decode (`seq_len=1`) takes the same code path: bucketing
//! degenerates to top_k=8 hits, all addressing the same destination row.

#![cfg(feature = "sycl")]

use anyhow::Result;
use laiath_kernels::gpu::GpuDevice;

use super::super::config::Gemma4Config;
use super::super::weights::{Gemma4RouterWeights, LayerWeights, ModelWeights};
use super::super::forward::ScratchBuffers;
use super::super::expert_ssd_store;

/// Which dispatch arm of the MoE branch a call takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MoeRoute { Pair, Grouped, Bucket, Refuse }

/// Inside a `G4BatchScope` every row count takes the grouped arm, which needs
/// resident experts. Outside it, one row is the decode pair path and more rows
/// are the bucket path.
fn g4_batch_moe_route(seq_len: usize, in_scope: bool, is_resident: bool) -> MoeRoute {
    match in_scope {
        true if crate::model::utils::g4_batch_moe_served(is_resident) => MoeRoute::Grouped,
        true => MoeRoute::Refuse,
        false if seq_len == 1 => MoeRoute::Pair,
        false => MoeRoute::Bucket,
    }
}

/// Run Gemma 4's MoE branch for `seq_len` tokens.
///
/// On entry: `buf.scratch2` holds the post-`pre_ffw_norm_2` hidden state
///   (the caller applied `pre_ffw_norm_2` to the residual).
///   `buf.hidden` (or whatever the caller passes via `router_input_ptr`)
///   is read by the router. For Gemma 4, vLLM's reference passes the
///   PRE-norm residual (not the normed version) to the router — so the
///   caller passes a separate `router_input_ptr` for that.
///
/// On exit: `buf.moe_accum` contains the weighted sum of all selected
///   experts' outputs (shape `[seq_len, hidden]`).
///
/// `seq_len = 1` is the AR-path decode case; prefill calls this once
/// per token.
pub(crate) fn moe_forward_gemma4(
    layer: &LayerWeights,
    layer_idx: usize,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    router_input_ptr: *const f32,
    seq_len: usize,
    gpu: &GpuDevice,
) -> Result<()> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    // Routing kernel + matvec_f32_batched live in elementwise_q4_0 (not dequant_q4_0).
    use laiath_kernels::elementwise_q4_0::{
        laiath_matvec_f32_batched,
        laiath_softmax_then_topk_renorm_batched,
    };

    let moe = &layer.moe;
    let router = layer
        .gemma4_router
        .as_ref()
        .expect("Gemma layer must have gemma4_router populated");

    let g4: &Gemma4Config = weights.config.gemma4.as_ref().unwrap();
    let hidden = weights.hidden_size;
    // Config-derived, NOT `MoeCounts::n_experts_count()` (that helper reads
    // `n_experts` off the resident SOA shadow and returns 0 when it's
    // absent — exactly the SSD-offload pool-path case this file now
    // supports, so it must not be used for sizing the router/topk/bucket
    // kernels below).
    let n_experts = weights.config.moe().n_experts as i32;
    let top_k = weights.config.moe().n_experts_used as i32;
    let intermediate = weights.config.moe().intermediate_size;
    debug_assert_eq!(intermediate, 704, "Gemma 4 26B-A4B routed expert intermediate=704");

    // -------------------------------------------------------------------
    // SOA shadow lookups (hoisted out of the per-token loop — they
    // don't change between tokens).
    //
    // Issue #1172 Step 4: a layer's gate-up/down experts are either
    // RESIDENT (populated at load — `gate_up_exps_q4k_soa`/`down_exps_*_soa`
    // are `Some`) or served from the SSD slot pool (`Gemma4SlotPool`, Step 3)
    // when `skip_routed_experts` left them empty and `LAIATH_MOE_SSD_ENABLE=1`.
    // The pool's per-layer arena is allocated with the SAME `nrows`/`ncols`
    // (and therefore the same per-expert byte stride) as a real resident
    // arena — see `expert_slot_pool.rs`'s module doc — so every downstream
    // kernel call below is IDENTICAL between the two cases; only the base
    // plane pointers (`GuSrc`/`DownQ51` below) and the expert-id values
    // written into `buf.moe_g_topk_idx` (real ids vs slot ids, remapped
    // right after routing below) differ.
    // -------------------------------------------------------------------
    let is_resident = moe.gate_up_exps_q4k_soa.is_some();
    if !is_resident && !expert_ssd_store::moe_ssd_enabled() {
        return Err(anyhow::anyhow!(
            "Gemma4 MoE: layer {layer_idx} has no resident gate_up_exps_q4k_soa \
             and LAIATH_MOE_SSD_ENABLE is not set — cannot serve this layer \
             (run convert_layers_to_soa, or enable SSD offload)"
        ));
    }
    let route = g4_batch_moe_route(seq_len, crate::model::utils::in_g4_batch_scope(), is_resident);
    if route == MoeRoute::Refuse {
        return Err(anyhow::anyhow!(
            "Gemma4 MoE: layer {layer_idx} experts are not resident; the batched \
             verify / draft path does not serve the SSD slot pool"
        ));
    }
    // Raw plane pointers sourced from the SSD slot pool, fetched ONCE
    // (single lock) when this layer isn't resident. `Gemma4SlotPool::planes`
    // borrows `&Gemma4SlotPool`, which cannot outlive the
    // `with_gemma4_slot_pool` closure, so the pointers are extracted here
    // rather than the borrowed refs themselves.
    let pool_planes: Option<(*const u8, *const u8, *const u8, *const u8,
                              *const u8, *const u8, *const u8, *const u8)> =
        if is_resident {
            None
        } else {
            Some(weights.with_gemma4_slot_pool(gpu, |pool| {
                let (gu, dn) = pool.planes(layer_idx)?;
                Ok((gu.d.as_ptr(), gu.dmin.as_ptr(), gu.scales.as_ptr(), gu.qs.as_ptr(),
                    dn.d.as_ptr(), dn.m.as_ptr(), dn.qh.as_ptr(), dn.qs.as_ptr()))
            })?)
        };

    enum GuSrc<'a> {
        Resident(&'a super::super::weights::Q4kSoaExperts),
        Pool { d: *const u8, dmin: *const u8, scales: *const u8, qs: *const u8 },
    }
    impl<'a> GuSrc<'a> {
        fn d(&self) -> *const u8 { match self { GuSrc::Resident(r) => r.d.as_ptr(), GuSrc::Pool { d, .. } => *d } }
        fn dmin(&self) -> *const u8 { match self { GuSrc::Resident(r) => r.dmin.as_ptr(), GuSrc::Pool { dmin, .. } => *dmin } }
        fn scales(&self) -> *const u8 { match self { GuSrc::Resident(r) => r.scales.as_ptr(), GuSrc::Pool { scales, .. } => *scales } }
        fn qs(&self) -> *const u8 { match self { GuSrc::Resident(r) => r.qs.as_ptr(), GuSrc::Pool { qs, .. } => *qs } }
    }
    let fused: GuSrc = match (moe.gate_up_exps_q4k_soa.as_ref(), pool_planes) {
        (Some(f), _) => GuSrc::Resident(f),
        (None, Some((d, dmin, scales, qs, ..))) => GuSrc::Pool { d, dmin, scales, qs },
        (None, None) => unreachable!("checked above: !is_resident implies pool_planes is Some"),
    };

    enum DownQ51<'a> {
        Resident(&'a super::super::weights::Q5_1SoaExperts),
        Pool { d: *const u8, m: *const u8, qh: *const u8, qs: *const u8 },
    }
    impl<'a> DownQ51<'a> {
        fn d(&self) -> *const u8 { match self { DownQ51::Resident(r) => r.d.as_ptr(), DownQ51::Pool { d, .. } => *d } }
        fn m(&self) -> *const u8 { match self { DownQ51::Resident(r) => r.m.as_ptr(), DownQ51::Pool { m, .. } => *m } }
        fn qh(&self) -> *const u8 { match self { DownQ51::Resident(r) => r.qh.as_ptr(), DownQ51::Pool { qh, .. } => *qh } }
        fn qs(&self) -> *const u8 { match self { DownQ51::Resident(r) => r.qs.as_ptr(), DownQ51::Pool { qs, .. } => *qs } }
    }

    enum DownSoa<'a> {
        Q5_1(DownQ51<'a>),
        Q8_0(&'a super::super::weights::Q8SoaExperts),
    }
    let down_soa = if let Some(q5) = moe.down_exps_q5_1_soa.as_ref() {
        DownSoa::Q5_1(DownQ51::Resident(q5))
    } else if let Some(q8) = moe.down_exps_q8_0_soa.as_ref() {
        DownSoa::Q8_0(q8)
    } else if let Some((_, _, _, _, d, m, qh, qs)) = pool_planes {
        // Pool path is Q5_1-only by design — layer 29's Q8_0 down always
        // stays resident (see `expert_slot_pool.rs`'s module doc), so
        // reaching here with `pool_planes: Some` means this is a pooled
        // Q5_1 layer.
        DownSoa::Q5_1(DownQ51::Pool { d, m, qh, qs })
    } else {
        return Err(anyhow::anyhow!(
            "Gemma4 MoE: neither down_exps_q5_1_soa nor down_exps_q8_0_soa \
             populated — convert_layers_to_soa must run first"
        ));
    };

    // (Previously snapshotted scratch2_bf16 here for the per-token loop's
    // `f32_to_bf16(scratch2)` then per-token gather. The new batched path
    // folds f32→bf16 into the gather kernel, so the bf16 shadow is no longer
    // touched here.)

    let scale_ptr = moe
        .down_exps_per_expert_scale
        .as_ref()
        .map(|v| v.as_ptr())
        .unwrap_or(std::ptr::null());

    let rows_half = intermediate as i32; // 704

    // Total possible (token, expert) hits when every token routes to top_k
    // distinct experts. Used for sizing the gather/gate-up/down/scatter scratch.
    let total_hits = seq_len * (top_k as usize);

    // Persistent bucketing scratch (flat_tokidx/flat_wgt/eidx_per_row).
    // Sized for total_hits rows. Promoted to ScratchBuffers because each
    // per-layer gpu.alloc + Drop hits a Level Zero queue drain (~680ms on
    // LNL). The large act_buf/down_out outputs are NOT primed here — the
    // default hybrid path writes gate/up/down into moe_g_*_bf16 directly;
    // only the seq_len==1 DECODE_FAST path needs them (primed there).
    buf.ensure_gemma4_moe_scratch(gpu, total_hits)?;

    // Zero-init moe_accum once for the whole sequence — `laiath_scatter_add_*`
    // does atomic += per (dst_row, col), so accum must start at 0. The grouped
    // arm writes moe_accum with a weighted sum that overwrites it.
    if route != MoeRoute::Grouped {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_zero(
                buf.moe_accum.as_mut_ptr(),
                (seq_len * hidden) as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 MoE accum zero failed (rc={rc})")); }
    }

    // -------------------------------------------------------------------
    // 1+2. Router preprocessing for ALL tokens at once. The RMSNorm,
    //      mul_scalar, and matvec_f32_batched kernels already handle
    //      `m = seq_len` rows, so we batch the router stage.
    // -------------------------------------------------------------------
    let inv_sqrt_h = 1.0f32 / (hidden as f32).sqrt();

    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            router_input_ptr,
            router.norm_scale.as_ptr(),
            buf.scratch.as_mut_ptr(),
            seq_len as i32,
            hidden as i32,
            weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 router norm failed (rc={rc})")); }

    let rc = unsafe {
        laiath_kernels::elementwise::laiath_esimd_mul_scalar(
            buf.scratch.as_mut_ptr(),
            inv_sqrt_h,
            (seq_len * hidden) as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 router scale failed (rc={rc})")); }

    // Project all rows: router_logits is [seq_len, n_experts] f32.
    //
    // Prefer the bf16-weight oneDNN GEMM when `proj_bf16` was materialized at
    // load (LAIATH_GEMMA4_BF16_ROUTER=1) — halves router weight DRAM traffic.
    // Input is the f32 post-RMSNorm+scale scratch; weight is the bf16 proj.
    // Dimension order mirrors Qwen's kq-hybrid bf16 router call:
    //   (a_f32=input, b_bf16=weight, c=logits, m=seq_len, k=hidden, n=n_experts).
    // Falls through to the f32 matvec on rc != 0 or when bf16 is off.
    let bf16_router_on = router.proj_bf16.is_some()
        && std::env::var("LAIATH_GEMMA4_BF16_ROUTER").ok().as_deref() == Some("1");
    let mut router_done = false;
    if bf16_router_on {
        let proj_bf16 = router.proj_bf16.as_ref().unwrap();
        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_matmul_bf16_bt_f32in(
                buf.scratch.as_ptr(),
                proj_bf16.as_ptr(),
                buf.router_logits.as_mut_ptr(),
                seq_len as i32,
                hidden as i32,
                n_experts,
            )
        };
        if rc == 0 {
            router_done = true;
        } else {
            eprintln!("[LAIATH] Gemma4 bf16 router oneDNN rc={rc}, falling through to f32 matvec");
        }
    }
    if !router_done {
        let rc = unsafe {
            laiath_matvec_f32_batched(
                router.proj.as_ptr(),
                buf.scratch.as_ptr(),
                buf.router_logits.as_mut_ptr(),
                seq_len as i32,
                n_experts,
                hidden as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 router proj failed (rc={rc})")); }
    }

    // Debug dump: LAIATH router_logits to per-layer-call file when
    // LAIATH_GEMMA4_ROUTER_DUMP=1 + LAIATH_DUMP_HIDDEN=<dir> set. Filename
    // is router_call_{N}.npy where N is a global counter — caller is the
    // test harness that ordinaarily knows which call corresponds to which
    // layer. Cheap (just download seq*n_experts f32).
    if laiath_diag::diag_env!("LAIATH_GEMMA4_ROUTER_DUMP").ok().as_deref() == Some("1") {
        if let Ok(dir) = laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN") {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let mut h = vec![0.0f32; seq_len * (n_experts as usize)];
            buf.router_logits.copy_to_host(&mut h)?;
            let path = std::path::Path::new(&dir)
                .join(format!("router_logits_{n:02}.npy"));
            crate::model::utils::save_npy(&path, &h, &[seq_len, n_experts as usize]);
        }
    }

    // -------------------------------------------------------------------
    // 3. Batched routing: softmax + top-k + per-expert-scale fold for
    //    all seq_len tokens in one launch (kernel hard-codes the fast
    //    path at n=128, k=8 for m≥1). buf.top_k_indices / top_k_weights
    //    are sized for a single token (top_k); we need full prefill-wide
    //    arrays so route through the persistent `moe_g_topk_idx` /
    //    `moe_g_topk_wgt` scratch (sized `seq_len * n_used`).
    // -------------------------------------------------------------------
    let trace_on = laiath_diag::diag_env!("LAIATH_GEMMA4_MOE_TRACE").ok().as_deref() == Some("1");
    if trace_on { eprintln!("[g4-moe] enter seq_len={seq_len} total_hits={total_hits}"); }

    let rc = unsafe {
        laiath_softmax_then_topk_renorm_batched(
            buf.router_logits.as_ptr(), scale_ptr,
            buf.moe_g_topk_idx.as_mut_ptr(),
            buf.moe_g_topk_wgt.as_mut_ptr(),
            seq_len as i32, n_experts, top_k,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 batched routing failed (rc={rc})")); }
    if trace_on { eprintln!("[g4-moe] stage1 routing submitted"); }

    // -------------------------------------------------------------------
    // GROUPED ARM (batched verify / draft). T = seq_len rows: copy the rows
    // to bf16 once, bucket on device, one grouped launch for gate+up+GeGLU,
    // one for down, one weighted sum. No host read, no queue sync; the grid
    // is sized from T, top_k and n_experts only.
    // -------------------------------------------------------------------
    if route == MoeRoute::Grouped {
        if buf.moe_g_inv_perm.len() < total_hits || buf.moe_g_inv_weight.len() < total_hits {
            return Err(anyhow::anyhow!(
                "Gemma4 grouped MoE: inv_perm/inv_weight hold {}/{} entries, need {total_hits}",
                buf.moe_g_inv_perm.len(), buf.moe_g_inv_weight.len()));
        }
        buf.ensure_gemma4_moe_grouped_bufs(gpu, seq_len, hidden, n_experts as usize)?;
        buf.ensure_gemma4_moe_fastpath_bufs(gpu, total_hits, intermediate, hidden)?;
        let (Some(in_bf16), Some(row_ids), Some(active), Some(active_count),
             Some(flat_tok), Some(flat_wgt), Some(eidx), Some(gate_up), Some(down_out)) = (
            buf.gemma4_moe_grp_in_bf16.as_ref(),
            buf.gemma4_moe_grp_row_ids.as_ref(),
            buf.gemma4_moe_active_experts.as_ref(),
            buf.gemma4_moe_active_count.as_ref(),
            buf.gemma4_moe_flat_tokidx.as_ref(),
            buf.gemma4_moe_flat_wgt.as_ref(),
            buf.gemma4_moe_eidx_per_row.as_ref(),
            buf.gemma4_moe_act_buf.as_ref(),
            buf.gemma4_moe_down_out.as_ref(),
        ) else {
            return Err(anyhow::anyhow!("Gemma4 grouped MoE: scratch buffer missing after ensure"));
        };
        let (t, h) = (seq_len as i32, hidden as i32);

        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_gather_rows_f32_to_bf16(
                buf.scratch2.as_ptr(), row_ids.as_ptr(), in_bf16.as_mut_ptr(), t, h,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 grouped MoE gather rc={rc}")); }

        let rc = unsafe {
            elementwise::laiath_moe_bucket_topk_active(
                buf.moe_g_topk_idx.as_ptr(),
                buf.moe_g_topk_wgt.as_ptr(),
                flat_tok.as_mut_ptr(),
                flat_wgt.as_mut_ptr(),
                buf.moe_g_inv_perm.as_mut_ptr(),
                buf.moe_g_inv_weight.as_mut_ptr(),
                buf.moe_g_expert_offset.as_mut_ptr(),
                buf.moe_g_expert_counts.as_mut_ptr(),
                eidx.as_mut_ptr(),
                active.as_mut_ptr(),
                active_count.as_mut_ptr(),
                t, top_k, n_experts,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 grouped MoE bucketing rc={rc}")); }

        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_esimd_moe_grouped_gate_up_geglu_q4k_soa_bf16in(
                fused.d(), fused.dmin(), fused.scales(), fused.qs(),
                in_bf16.as_ptr(),
                flat_tok.as_ptr(),
                buf.moe_g_expert_offset.as_ptr(),
                buf.moe_g_expert_counts.as_ptr(),
                active.as_ptr(),
                active_count.as_ptr(),
                gate_up.as_mut_ptr(),
                t, top_k, n_experts, h, rows_half,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 grouped MoE gate+up+geglu rc={rc}")); }

        let rc = match down_soa {
            DownSoa::Q5_1(q5_1) => unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_moe_grouped_down_q5_1_soa(
                    q5_1.d(), q5_1.m(), q5_1.qh(), q5_1.qs(),
                    gate_up.as_ptr(),
                    buf.moe_g_expert_offset.as_ptr(),
                    buf.moe_g_expert_counts.as_ptr(),
                    active.as_ptr(),
                    active_count.as_ptr(),
                    down_out.as_mut_ptr(),
                    t, top_k, n_experts, h, rows_half,
                )
            },
            DownSoa::Q8_0(q8_0) => unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_moe_grouped_down_q8_0_soa(
                    q8_0.scales.as_ptr(), q8_0.values.as_ptr(),
                    gate_up.as_ptr(),
                    buf.moe_g_expert_offset.as_ptr(),
                    buf.moe_g_expert_counts.as_ptr(),
                    active.as_ptr(),
                    active_count.as_ptr(),
                    down_out.as_mut_ptr(),
                    t, top_k, n_experts, h, rows_half,
                )
            },
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 grouped MoE down rc={rc}")); }

        // moe_accum[t] = sum_j inv_wgt[t*k+j] * down_out[inv_perm[t*k+j]], j ascending.
        let rc = unsafe {
            elementwise::laiath_moe_weighted_sum_f32_m_rows(
                down_out.as_ptr(),
                buf.moe_g_inv_perm.as_ptr(),
                buf.moe_g_inv_weight.as_ptr(),
                std::ptr::null(),
                buf.moe_accum.as_mut_ptr(),
                std::ptr::null_mut(),
                t, top_k, h,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 grouped MoE weighted sum rc={rc}")); }
        return Ok(());
    }

    // -------------------------------------------------------------------
    // 3b. SSD-offload id remap (issue #1172 Step 4). When this layer is
    //     served from the slot pool (not resident), `buf.moe_g_topk_idx`
    //     currently holds REAL expert ids (the router kernel above folded
    //     `down_exps_per_expert_scale` — indexed by real expert id — into
    //     the topk weights BEFORE this point, so that fold is unaffected by
    //     the remap below). Rewrite those ids to slot ids IN PLACE so every
    //     downstream kernel (both the seq_len==1 fast path below and the
    //     bucket/gather path further down) can stay byte-identical to the
    //     resident path — it just reads slot ids that happen to line up
    //     with the pool's plane base pointers (`fused`/`down_soa` above).
    //
    //     `moe_g_topk_idx` is USM shared (see `GpuDevice::alloc`'s UMA
    //     `malloc_shared` backing, and this file's own `moe_g_ws_chunks`
    //     host-write-in-place precedent below): sync once, then read AND
    //     write it directly from the host with no D2H/H2D copy — mirrors
    //     `moe_qwen.rs`'s identical direct-USM-read pattern for this same
    //     buffer.
    // -------------------------------------------------------------------
    if !is_resident {
        gpu.sync();
        let topk_len = seq_len * (top_k as usize);
        let topk_ids: &mut [i32] = unsafe {
            std::slice::from_raw_parts_mut(buf.moe_g_topk_idx.as_mut_ptr(), topk_len)
        };
        let mut distinct: Vec<usize> = topk_ids.iter().map(|&e| e as usize).collect();
        distinct.sort_unstable();
        distinct.dedup();
        let slot_ids = weights.with_gemma4_slot_pool(gpu, |pool| {
            pool.ensure_resident(layer_idx, &distinct)
        })?;
        let mut remap: std::collections::HashMap<i32, i32> =
            std::collections::HashMap::with_capacity(distinct.len());
        for (&eid, &slot) in distinct.iter().zip(slot_ids.iter()) {
            remap.insert(eid as i32, slot);
        }
        for id in topk_ids.iter_mut() {
            *id = *remap.get(id).expect(
                "Gemma4 MoE: routed expert id missing from its own distinct-id remap table"
            );
        }
        if trace_on { eprintln!("[g4-moe] stage1b SSD pool remap done (distinct={})", distinct.len()); }
    }

    // -------------------------------------------------------------------
    // FAST PATH: seq_len == 1 (decode). Avoids the per-layer D2H of
    // expert_counts that drives the per-expert oneDNN dispatch (each D2H
    // forces a full GPU pipeline drain — measured ~22ms × 30 layers/token
    // = ~660ms wasted per decoded token).
    //
    // At seq_len=1 each token routes to top_k=8 experts, all with nt=1.
    // The ESIMD fused kernels read `top_k_indices` (GPU-resident, 8 ints)
    // directly and dispatch over all top_k experts in one launch — no
    // bucketing, no D2H, no scatter. Output is 8 [intermediate]-row chunks
    // for gate+up+GeGLU and 8 [hidden]-row chunks for down. Final accum is
    // a per-expert weighted add (8 launches of laiath_scaled_add_ptr).
    //
    // For prefill (seq_len > 1) the per-token loop is too expensive —
    // ~530k launches at seq_len=1610 — and the bucket-and-dispatch path
    // wins despite the D2H cost.
    // R4 (catalog HF-4 fix): the fused gate+up+geglu decode path at seq_len==1.
    // Prefill (seq_len>1) uses the bucket-and-dispatch path below.
    //
    // Measured (unitrace, wl08 MTP-k2, Arc 140V LNL): MoE-segment device time
    // 23.06 -> 19.24 ms/round (-16.6%); whole decode round 63.67 -> 58.87 ms
    // (-4.8 ms, -7.5%). The win is launch-count + per-call ESIMD efficiency
    // (1 fused gate+up+geglu vs 2 chunked GGEMV + geglu + bucket + scatter;
    // perbatch down 242 vs 385 us), NOT DRAM bandwidth: the gate/up intermediate
    // kept in-register is only ~11 KB vs the ~897 MB/round of expert-weight
    // traffic that is identical either way. At decode every expert is nt=1, so
    // the legacy path never reaches oneDNN XMX — it falls to chunked ESIMD
    // GGEMV, so this is fused-ESIMD vs chunked-ESIMD (both bf16-in). bf16-IN so
    // not bit-identical to the f32 path by construction — gated on the
    // accept-rate / output A/B (byte-identical on the perf-sweep corpus anyway).
    if route == MoeRoute::Pair {
        use laiath_kernels::dequant as dq;

        // The fused gate+up+geglu kernel reads input[batch * hidden] for
        // batch in 0..top_k — one row per (token, expert) pair. At
        // seq_len=1 we have ONE token routed to top_k=8 experts, so all 8
        // rows must contain the SAME activation. Replicate scratch2 (one
        // row, hidden f32) into all top_k rows of moe_g_in_bf16 via the
        // existing gather kernel using a small index buffer of zeros.
        //
        // moe_g_in_bf16 is sized for prefill (seq_len * top_k * hidden) so
        // it has plenty of room for top_k rows at decode.
        // Prime act_buf/down_out on demand — they're allocated ONLY for this
        // fast path (the default hybrid path never reads them). total_hits =
        // top_k at seq_len==1.
        buf.ensure_gemma4_moe_fastpath_bufs(gpu, total_hits, intermediate, hidden)?;
        let topk_idx_ptr = buf.moe_g_topk_idx.as_ptr();
        let topk_wgt_ptr = buf.moe_g_topk_wgt.as_ptr();
        let act_ptr_mut = buf.gemma4_moe_act_buf.as_ref().unwrap().as_mut_ptr();
        let act_ptr     = buf.gemma4_moe_act_buf.as_ref().unwrap().as_ptr();
        let down_ptr_mut = buf.gemma4_moe_down_out.as_ref().unwrap().as_mut_ptr();
        let down_cptr    = buf.gemma4_moe_down_out.as_ref().unwrap().as_ptr();
        let accum_mut    = buf.moe_accum.as_mut_ptr();
        let s2_ptr      = buf.scratch2.as_ptr();
        let in_bf16_mut = buf.moe_g_in_bf16.as_mut_ptr();

        // Use the existing gather_rows_f32_to_bf16 kernel: it reads
        // src[idx_dev[b], :] f32 and writes dst[b, :] bf16. Pass the
        // already-bucketed flat_tokidx (which is [0,0,0,...,0] at decode
        // since all top_k experts share token 0) as the index source.
        // ensure_gemma4_moe_scratch primes flat_tokidx with garbage at
        // session start; we still need to feed it the right values here
        // before calling the gather. Bucket kernel writes flat_tokidx
        // when it runs — but in the fast path we skipped it. Instead use
        // a precomputed zero index by re-using moe_g_topk_idx slot 0 (which
        // is the routed expert ID, NOT what we want). Simplest: zero-init
        // gemma4_moe_flat_tokidx [top_k] via laiath_zero on the i32 buffer.
        let flat_tok_mut = buf.gemma4_moe_flat_tokidx.as_ref()
            .expect("ensure_gemma4_moe_scratch primes flat_tokidx").as_mut_ptr();
        let flat_tok_cst = buf.gemma4_moe_flat_tokidx.as_ref().unwrap().as_ptr();
        // Zero the first top_k i32s (treat as f32 — same byte pattern).
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_zero(
                flat_tok_mut as *mut f32, top_k)
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode flat_tok zero rc={rc}")); }
        // Replicate scratch2[0, :] into moe_g_in_bf16[0..top_k, :] bf16.
        let rc = unsafe {
            laiath_kernels::dequant_q4_0::laiath_gather_rows_f32_to_bf16(
                s2_ptr, flat_tok_cst,
                in_bf16_mut,
                top_k, hidden as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode gather rc={rc}")); }

        // Default ON: ROWS=4-tiled fused gate+up+geglu kernel replaces the
        // naive per-row kernel above (same fused-accumulator win pattern as
        // LAIATH_GEMMA4_WS_DPAS_{GU,DOWN}). Verified correct after
        // ki-gemma-geglu-rows4-r1's input-offset fix (esimd_moe_batched.cpp:1137):
        // moe_gemma4_geglu_rows4_harness.rs cossim=1.000000, rel_rms=1.56e-7 on
        // the real decode shape (rows_half=704, ncols=2816, bpr=11, top_k=8).
        // Set LAIATH_GEMMA4_DECODE_GEGLU_ROWS4=0 to fall back to the naive
        // kernel if the rows4 variant regresses or misbehaves.
        let decode_geglu_rows4: bool = std::env::var("LAIATH_GEMMA4_DECODE_GEGLU_ROWS4")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let rc = if decode_geglu_rows4 {
            unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in_rows4(
                    fused.d(), fused.dmin(),
                    fused.scales(), fused.qs(),
                    topk_idx_ptr,
                    buf.moe_g_in_bf16.as_ptr(),
                    act_ptr_mut,
                    rows_half, hidden as i32, top_k,
                )
            }
        } else {
            unsafe {
                laiath_kernels::dequant_q4_0::laiath_esimd_moe_gate_up_geglu_q4k_fused_soa_bf16in(
                    fused.d(), fused.dmin(),
                    fused.scales(), fused.qs(),
                    topk_idx_ptr,
                    buf.moe_g_in_bf16.as_ptr(),
                    act_ptr_mut,
                    rows_half, hidden as i32, top_k,
                )
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode fused gate+up+geglu rc={rc}")); }

        match down_soa {
            DownSoa::Q5_1(q5_1) => {
                let rc = unsafe {
                    dq::laiath_esimd_dequant_matvec_q5_1_soa_batched_perbatch(
                        q5_1.d(),
                        q5_1.m(),
                        q5_1.qh(),
                        q5_1.qs(),
                        topk_idx_ptr,
                        act_ptr,
                        down_ptr_mut,
                        hidden as i32,
                        intermediate as i32,
                        top_k,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode Q5_1 down rc={rc}")); }
            }
            DownSoa::Q8_0(q8_0) => {
                let rc = unsafe {
                    dq::laiath_esimd_dequant_matvec_q8_0_soa_batched_perbatch(
                        q8_0.scales.as_ptr(),
                        q8_0.values.as_ptr(),
                        topk_idx_ptr,
                        act_ptr,
                        down_ptr_mut,
                        hidden as i32,
                        intermediate as i32,
                        top_k,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode Q8_0 down rc={rc}")); }
            }
        }

        // Weighted accumulate: 8 launches of laiath_scaled_add_ptr — each adds
        // top_k_weights[j] * down_out[j, :] into moe_accum[0, :]. No host sync.
        let top_k_us = top_k as usize;
        for j in 0..top_k_us {
            let src = unsafe { down_cptr.add(j * hidden) };
            let w   = unsafe { topk_wgt_ptr.add(j) };
            let rc = unsafe {
                laiath_kernels::elementwise::laiath_scaled_add_ptr(
                    accum_mut, src, w, hidden as i32)
            };
            if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode scaled_add rc={rc}")); }
        }
        let _ = g4;
        return Ok(());
    }

    // -------------------------------------------------------------------
    // 4. GPU-side bucketing — `laiath_moe_bucket_topk`. Replaces the prior
    //    host D2H + bucket + H2D loop, which was the dominant source of
    //    host-side bubble (each `copy_to_host` blocked the host until ALL
    //    prior GPU work for the layer drained — 30 layers × ~1s wait =
    //    seconds-scale gaps in Compute WL). The kernel produces:
    //      flat_tokidx[total_hits]    — destination token per gathered pair
    //      flat_wgt[total_hits]       — router weight per gathered pair
    //      expert_indices_per_row[total_hits] — eidx per gathered pair
    //      expert_offset[n_experts+1] (unused here, but kernel writes it)
    //      expert_counts[n_experts]   (unused, kernel writes it)
    //      inv_perm/inv_wgt           (unused, throwaway via scratch fields)
    // -------------------------------------------------------------------
    let _ = n_experts as usize;
    let (flat_tokidx_dev, flat_weight_dev, _expert_indices_dev) = {
        let flat_tok = buf.gemma4_moe_flat_tokidx.as_ref()
            .expect("ensure_gemma4_moe_scratch primes flat_tokidx");
        let flat_wgt = buf.gemma4_moe_flat_wgt.as_ref()
            .expect("ensure_gemma4_moe_scratch primes flat_wgt");
        let eidx = buf.gemma4_moe_eidx_per_row.as_ref()
            .expect("ensure_gemma4_moe_scratch primes eidx_per_row");
        (flat_tok.as_ptr() as *const _, flat_wgt.as_ptr() as *const _, eidx.as_ptr() as *const _)
    };
    // Mutable pointers (separate scope — buf borrow drops between the two).
    let (flat_tokidx_mut, flat_wgt_mut, eidx_mut) = {
        let flat_tok = buf.gemma4_moe_flat_tokidx.as_ref().unwrap();
        let flat_wgt = buf.gemma4_moe_flat_wgt.as_ref().unwrap();
        let eidx = buf.gemma4_moe_eidx_per_row.as_ref().unwrap();
        (flat_tok.as_mut_ptr(), flat_wgt.as_mut_ptr(), eidx.as_mut_ptr())
    };
    let rc = unsafe {
        elementwise::laiath_moe_bucket_topk(
            buf.moe_g_topk_idx.as_ptr(),       // topk_idx (input)
            buf.moe_g_topk_wgt.as_ptr(),       // topk_wgt (input)
            flat_tokidx_mut,                    // flat_tokidx (output)
            flat_wgt_mut,                       // flat_wgt (output)
            buf.moe_g_inv_perm.as_mut_ptr(),    // inv_perm (output, unused)
            buf.moe_g_inv_weight.as_mut_ptr(),  // inv_wgt  (output, unused)
            buf.moe_g_expert_offset.as_mut_ptr(), // expert_offset (output, unused)
            buf.moe_g_expert_counts.as_mut_ptr(), // expert_counts (output, unused)
            eidx_mut,                           // expert_indices_per_row (output)
            seq_len as i32, top_k, n_experts,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 GPU bucketing rc={rc}")); }
    if trace_on { eprintln!("[g4-moe] stage2 bucket submitted"); }

    // -------------------------------------------------------------------
    // 4b. D2H expert_counts EARLY — right after bucket, BEFORE gather.
    //
    // The D2H is sync (memcpy(...).wait()) and drains the GPU pipeline of
    // ALL queued work up to this point. By placing it here we drain only:
    //   zero, rms_norm, mul_scalar, matvec, softmax, bucket
    // (~1ms of GPU work). If we instead D2H'd AFTER gather (the prior
    // arrangement), the drain would also include the gather kernel's
    // ~600µs and any leakage from heavy late-layer ops in the prior layer
    // — making each per-layer drain noticeably bigger.
    //
    // After this D2H, we submit gather + per-expert oneDNN matmuls + geglu
    // + Q5_1 down + scatter while the host is busy bucketing on CPU.
    // The gather is independent of expert_counts; per-expert dispatch
    // depends on the host-bucketed offsets but those can be computed
    // immediately after the D2H returns.
    // -------------------------------------------------------------------
    // USM-copy-elimination experiment: moe_g_expert_counts is shared USM
    // (gpu.alloc -> malloc_shared) written by the bucket kernel. The host
    // has a RAW dependency on the bucket kernel, so it MUST wait — but it
    // does NOT need a byte-copy. Drain the queue (same sync semantics the
    // old copy_to_host(...).wait() provided), then read the counts in place
    // from the shared buffer.
    let n_experts_us = n_experts as usize;
    unsafe { laiath_kernels::gpu::laiath_gpu_sync(); }
    let expert_counts: &[i32] = unsafe {
        std::slice::from_raw_parts(buf.moe_g_expert_counts.as_ptr(), n_experts_us)
    };
    let mut process_experts: Vec<(usize, i32, usize)> = Vec::with_capacity(n_experts_us);
    let mut nt_t0 = 0usize;
    for e in 0..n_experts_us {
        let nt = expert_counts[e];
        if nt > 0 {
            process_experts.push((e, nt, nt_t0));
            nt_t0 += nt as usize;
        }
    }
    if trace_on { eprintln!("[g4-moe] stage2b expert_counts in-place read done (active={}) ", process_experts.len()); }

    // -------------------------------------------------------------------
    // 5. Gather + bf16 cast in one launch: pulls token rows in expert-sorted
    //    order from buf.scratch2 (f32, post-pre_ffw_norm_2) into
    //    buf.moe_g_in_bf16 [total_hits, hidden]. Replaces the prior f32→bf16
    //    of all seq_len rows + per-token gather.
    // -------------------------------------------------------------------
    if buf.moe_g_in_bf16.len() < total_hits * hidden {
        return Err(anyhow::anyhow!(
            "moe_g_in_bf16 too small: need {} got {}",
            total_hits * hidden, buf.moe_g_in_bf16.len()));
    }
    let rc = unsafe {
        laiath_kernels::dequant_q4_0::laiath_gather_rows_f32_to_bf16(
            buf.scratch2.as_ptr(),
            flat_tokidx_dev,
            buf.moe_g_in_bf16.as_mut_ptr(),
            total_hits as i32, hidden as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 MoE gather rc={rc}")); }
    if trace_on { eprintln!("[g4-moe] stage3 gather submitted"); }

    // -------------------------------------------------------------------
    // 7. Per-active-expert gate / up via oneDNN dense GEMM (Q4_K bf16io).
    //    This mirrors Qwen's `moe_forward_prefill_kquant_hybrid`: the small
    //    ESIMD per-batch fused gate-up-geglu kernel was BW-bound and ran
    //    at ~3% of GPU peak; switching gate+up to oneDNN dense GEMM puts
    //    GPU compute on the DPAS path and saturates Compute WL.
    //
    //    Need to: (a) D2H expert_counts to drive a per-expert dispatch loop
    //    (small — n_experts × i32 = 512 bytes), (b) for each active expert,
    //    point at gate-half (rows [0..intermediate)) and up-half
    //    (rows [intermediate..2*intermediate)) of the FUSED Q4_K SOA tensor,
    //    (c) call `laiath_onednn_moe_expert_q4_k_bf16io` once per
    //    (expert, half), (d) GeGLU bf16-bf16 once over total_hits rows,
    //    (e) per-expert ESIMD Q5_1 / Q8_0 down (no oneDNN Q5_1 kernel exists
    //    on main; left for follow-up).
    // -------------------------------------------------------------------
    const QK_K: usize = 256;
    const Q4K_BLOCK_BYTES_D: usize    = 2;   // fp16
    const Q4K_BLOCK_BYTES_DMIN: usize = 2;   // fp16
    const Q4K_BLOCK_BYTES_SC: usize   = 12;  // 6-bit packed scales+mins
    const Q4K_BLOCK_BYTES_QS: usize   = 128; // packed nibbles
    let bpr = hidden / QK_K;                       // blocks_per_row, e.g. 11
    let nrows_full = 2 * intermediate;             // = 2*704 = 1408 (fused)
    // Per-expert byte strides (block-count × bytes/field × full nrows).
    let e_stride_d  = nrows_full * bpr * Q4K_BLOCK_BYTES_D;
    let e_stride_dm = nrows_full * bpr * Q4K_BLOCK_BYTES_DMIN;
    let e_stride_sc = nrows_full * bpr * Q4K_BLOCK_BYTES_SC;
    let e_stride_qs = nrows_full * bpr * Q4K_BLOCK_BYTES_QS;
    // Within an expert's slice, up-half starts after gate-half:
    let half_d  = intermediate * bpr * Q4K_BLOCK_BYTES_D;
    let half_dm = intermediate * bpr * Q4K_BLOCK_BYTES_DMIN;
    let half_sc = intermediate * bpr * Q4K_BLOCK_BYTES_SC;
    let half_qs = intermediate * bpr * Q4K_BLOCK_BYTES_QS;

    // expert_counts/process_experts already computed in stage 4b above
    // (right after bucket, before gather) to minimize the GPU pipeline
    // drain caused by the sync D2H. Reuse the host-side vector built there.

    // Need bf16 gate / up output buffers: reuse moe_g_gate_bf16 / moe_g_up_bf16
    // (sized seq_len * n_used * intermediate, big enough for total_hits rows).
    if buf.moe_g_gate_bf16.len() < total_hits * intermediate {
        return Err(anyhow::anyhow!(
            "moe_g_gate_bf16 too small: need {} got {}",
            total_hits * intermediate, buf.moe_g_gate_bf16.len()));
    }
    if buf.moe_g_up_bf16.len() < total_hits * intermediate {
        return Err(anyhow::anyhow!(
            "moe_g_up_bf16 too small: need {} got {}",
            total_hits * intermediate, buf.moe_g_up_bf16.len()));
    }

    // ───────────────────────────────────────────────────────────────────
    // Hybrid Q4_K gate / up dispatch (mirrors Qwen R97m in moe.rs:2160).
    //
    // Split each expert by per-expert nt:
    //   nt > kq_min_nt  → per-expert oneDNN matmul (DPAS GEMM, fastest at high nt)
    //   nt ≤ kq_min_nt  → chunked GGEMV (single launch covers ALL such experts)
    //
    // Why hybrid: at seq=1610 with top_k=8, the nt distribution is heavy-tailed
    // — a few "popular" experts grab 100+ tokens (oneDNN wins on big M) while
    // many low-rank experts get 1-15 tokens each (GGEMV wins via single-launch
    // amortization). Forcing all through oneDNN paid 50+ submit stalls per
    // half per layer.
    //
    // Toggle: LAIATH_GEMMA4_KQ_MIN_NT (default 32 below 1024 seq, 15 above —
    // same defaults Qwen tunes to). Set =0 to force everything through GGEMV
    // (regression check); set =9999 to force everything through oneDNN
    // (legacy behavior).
    let kq_min_nt: i32 = std::env::var("LAIATH_GEMMA4_KQ_MIN_NT")
        .ok().and_then(|s| s.parse().ok())
        .unwrap_or(if seq_len <= 1024 { 32 } else { 15 });
    // Weight-stationary DPAS GEMM gates for the high-nt (onednn_experts) path.
    // Default ON: the WS DPAS GEMM replaces the per-expert oneDNN submit loop
    // (the 32K-prefill host-bubble lever — collapses ~45% of prefill wall spent
    // in per-expert oneDNN submit gaps; LNL: -26% prefill_ms, GPU-busy 40%->96%).
    // Set LAIATH_GEMMA4_WS_DPAS_{DOWN,GU}=0 to force the legacy per-expert oneDNN
    // path (off-switch retained for the B390 perf-gate A/B and bisection).
    //   LAIATH_GEMMA4_WS_DPAS_GU   → Q4_K gate/up WS path (strided, fused tensor)
    //   LAIATH_GEMMA4_WS_DPAS_DOWN → Q5_1 down WS path
    let ws_dpas_down: bool = std::env::var("LAIATH_GEMMA4_WS_DPAS_DOWN")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(true);
    let ws_dpas_gu: bool = std::env::var("LAIATH_GEMMA4_WS_DPAS_GU")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(true);
    let mut chunked_chunks: Vec<i32> = Vec::with_capacity(process_experts.len() * 6);
    let mut onednn_experts: Vec<(usize, i32, usize)> = Vec::with_capacity(process_experts.len());
    let mut max_chunk_nt: i32 = 0;
    let chunk_cap: i32 = if seq_len <= 1024 { 32 } else { 15 };
    for &(e, nt, t0) in &process_experts {
        if nt > kq_min_nt {
            onednn_experts.push((e, nt, t0));
        } else {
            // Split nt into chunks ≤ chunk_cap (matches kernel M_MAX tiers).
            let mut off: i32 = 0;
            while off < nt {
                let this = (nt - off).min(chunk_cap);
                chunked_chunks.push(e as i32);
                chunked_chunks.push(t0 as i32 + off);
                chunked_chunks.push(this);
                if this > max_chunk_nt { max_chunk_nt = this; }
                off += this;
            }
        }
    }

    // ---- 1. Single-launch chunked GGEMV for low-nt experts (gate + up) ----
    if !chunked_chunks.is_empty() {
        if buf.moe_g_chunks.len() < chunked_chunks.len() {
            return Err(anyhow::anyhow!(
                "Gemma4 moe_g_chunks too small: need {} got {}",
                chunked_chunks.len(), buf.moe_g_chunks.len()));
        }
        buf.moe_g_chunks.copy_from_host(&chunked_chunks[..])?;
        let chunks_dev = buf.moe_g_chunks.as_ptr();
        let num_chunks = (chunked_chunks.len() / 3) as i32;

        // Per-expert strides for the FUSED gate+up Q4_K SOA tensor.
        // d/dmin: per-expert stride = nrows_full * bpr ELEMENTS (fp16 = u16)
        //         row_off_blocks for gate-half = 0, for up-half = intermediate
        // sc/qs:  per-expert stride = nrows_full * bpr * (12 / 128) BYTES
        let exp_stride_d_elems  = (nrows_full * bpr) as i64;          // fp16 elements
        let exp_stride_sc_bytes = (nrows_full * bpr * 12) as i64;
        let exp_stride_qs_bytes = (nrows_full * bpr * 128) as i64;

        // Gate-half (row_offset = 0).
        let rc = unsafe {
            laiath_kernels::dequant::laiath_esimd_ggemv_q4_k_soa_bf16io_chunked_strided(
                chunks_dev, num_chunks,
                fused.d() as *const u8,
                fused.dmin() as *const u8,
                fused.scales(),
                fused.qs(),
                buf.moe_g_in_bf16.as_ptr(),
                buf.moe_g_gate_bf16.as_mut_ptr(),
                intermediate as i32, hidden as i32, max_chunk_nt,
                exp_stride_d_elems, exp_stride_sc_bytes, exp_stride_qs_bytes,
                0, // row_off_blocks for gate-half
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 chunked Q4_K gate rc={rc}")); }

        // Up-half (row_offset = intermediate).
        let rc = unsafe {
            laiath_kernels::dequant::laiath_esimd_ggemv_q4_k_soa_bf16io_chunked_strided(
                chunks_dev, num_chunks,
                fused.d() as *const u8,
                fused.dmin() as *const u8,
                fused.scales(),
                fused.qs(),
                buf.moe_g_in_bf16.as_ptr(),
                buf.moe_g_up_bf16.as_mut_ptr(),
                intermediate as i32, hidden as i32, max_chunk_nt,
                exp_stride_d_elems, exp_stride_sc_bytes, exp_stride_qs_bytes,
                (intermediate * bpr) as i64, // row_off_blocks for up-half
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 chunked Q4_K up rc={rc}")); }
    }

    // ---- 2. Gate/up for high-nt experts (WS DPAS GEMM or per-expert oneDNN) ----
    if ws_dpas_gu && !onednn_experts.is_empty() {
        // ---- WS DPAS GEMM for the high-nt experts (replaces the per-expert
        // oneDNN gate+up loop). The Q4_K gate+up tensor is FUSED:
        // per-expert [nrows_full=2*intermediate, K=hidden], with gate-half at
        // row offset 0 and up-half at row offset intermediate. The strided WS
        // kernel derives the per-expert base from explicit strides + a row
        // offset (row_off_blocks), matching the strided chunked GGEMV above.
        //
        // n_total = intermediate, k = hidden  (gate/up projects hidden→inter;
        // this is the OPPOSITE of the down path where n_total=hidden,
        // k=intermediate).
        //
        // The WS kernel caps M (=nt) per chunk at MAX_M_PER_CHUNK_WS=256, so
        // split each expert's nt into ≤256-row sub-chunks in the descriptor
        // (flat [eid,t0,nt] i32 triples). ----
        let exp_stride_d_elems  = (nrows_full * bpr) as i64;          // fp16 elements
        let exp_stride_sc_bytes = (nrows_full * bpr * 12) as i64;
        let exp_stride_qs_bytes = (nrows_full * bpr * 128) as i64;
        const WS_MAX_M: i32 = 256;
        let mut ws_chunks: Vec<i32> = Vec::with_capacity(onednn_experts.len() * 3);
        for &(e, nt, t0) in &onednn_experts {
            let mut off: i32 = 0;
            while off < nt {
                let this = (nt - off).min(WS_MAX_M);
                ws_chunks.push(e as i32);
                ws_chunks.push(t0 as i32 + off);
                ws_chunks.push(this);
                off += this;
            }
        }
        let ws_num_chunks = (ws_chunks.len() / 3) as i32;
        if buf.moe_g_ws_chunks.len() < ws_chunks.len() {
            return Err(anyhow::anyhow!(
                "Gemma4 moe_g_ws_chunks too small: need {} got {}",
                ws_chunks.len(), buf.moe_g_ws_chunks.len()));
        }
        // USM-copy-elimination: moe_g_ws_chunks is shared USM. Write the
        // descriptor in place from the host (no memcpy_h2d, no .wait()). On
        // the in-order queue, this host write is program-ordered before the
        // subsequent kernel submit, so the kernel sees it (no fence needed for
        // host-write-then-device-read on the same queue). The prior layer's
        // GEMMs that read this buffer were already drained by the stage-2b
        // expert_counts full-queue sync above, so the cross-layer reuse of
        // this buffer is safe.
        unsafe {
            std::ptr::copy_nonoverlapping(
                ws_chunks.as_ptr(),
                buf.moe_g_ws_chunks.as_mut_ptr(),
                ws_chunks.len(),
            );
        }
        let ws_chunks_dev = buf.moe_g_ws_chunks.as_ptr();
        // Gate-half (row_off_blocks = 0).
        let rc = unsafe {
            laiath_kernels::dequant::laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_strided_lgrf(
                ws_chunks_dev, ws_num_chunks,
                fused.d() as *const u8,
                fused.dmin() as *const u8,
                fused.scales(),
                fused.qs(),
                buf.moe_g_in_bf16.as_ptr(),
                buf.moe_g_gate_bf16.as_mut_ptr(),
                intermediate as i32, hidden as i32,
                exp_stride_d_elems, exp_stride_sc_bytes, exp_stride_qs_bytes,
                0, // row_off_blocks for gate-half
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 WS DPAS Q4_K gate rc={rc}")); }
        // Up-half (row_off_blocks = intermediate).
        let rc = unsafe {
            laiath_kernels::dequant::laiath_esimd_dpas_ggemm_q4_k_soa_chunked_ws_strided_lgrf(
                ws_chunks_dev, ws_num_chunks,
                fused.d() as *const u8,
                fused.dmin() as *const u8,
                fused.scales(),
                fused.qs(),
                buf.moe_g_in_bf16.as_ptr(),
                buf.moe_g_up_bf16.as_mut_ptr(),
                intermediate as i32, hidden as i32,
                exp_stride_d_elems, exp_stride_sc_bytes, exp_stride_qs_bytes,
                (intermediate * bpr) as i64, // row_off_blocks for up-half
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 WS DPAS Q4_K up rc={rc}")); }
        if trace_on { eprintln!("[g4-moe] stage4 hybrid gate+up submitted (chunked={} ws_dpas={} chunks)",
            chunked_chunks.len() / 3, ws_num_chunks); }
    } else {
    for (e, nt, t0) in &onednn_experts {
        let in_slice = unsafe { buf.moe_g_in_bf16.as_ptr().add(t0 * hidden) };
        let gate_out = unsafe { buf.moe_g_gate_bf16.as_mut_ptr().add(t0 * intermediate) };
        let up_out   = unsafe { buf.moe_g_up_bf16.as_mut_ptr().add(t0 * intermediate) };
        let gate_d   = unsafe { fused.d().add(e * e_stride_d) } as *const u16;
        let gate_dm  = unsafe { fused.dmin().add(e * e_stride_dm) } as *const u16;
        let gate_sc  = unsafe { fused.scales().add(e * e_stride_sc) };
        let gate_qs  = unsafe { fused.qs().add(e * e_stride_qs) };
        let up_d     = unsafe { (gate_d  as *const u8).add(half_d)  } as *const u16;
        let up_dm    = unsafe { (gate_dm as *const u8).add(half_dm) } as *const u16;
        let up_sc    = unsafe { gate_sc.add(half_sc) };
        let up_qs    = unsafe { gate_qs.add(half_qs) };
        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_moe_expert_q4_k_bf16io(
                gate_d, gate_dm, gate_sc, gate_qs,
                in_slice, gate_out,
                *nt, intermediate as i32, hidden as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "Gemma4 oneDNN Q4_K gate (expert {e}) rc={rc}"
        )); }
        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_moe_expert_q4_k_bf16io(
                up_d, up_dm, up_sc, up_qs,
                in_slice, up_out,
                *nt, intermediate as i32, hidden as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "Gemma4 oneDNN Q4_K up (expert {e}) rc={rc}"
        )); }
    }
    if trace_on { eprintln!("[g4-moe] stage4 hybrid gate+up submitted (chunked={} onednn={})",
        chunked_chunks.len() / 3, onednn_experts.len()); }
    }

    // GeGLU bf16: HF Gemma4TextExperts is `act_fn(gate) * up`
    // (modeling_gemma4.py: `gate, up = ...chunk(2,-1); out = act_fn(gate)*up`).
    // The kernel `laiath_geglu_bf16(A, B, dst, n)` computes
    // `dst = A * gelu_tanh(B)`, so to get `up * gelu(gate)` we pass
    // up_bf16 as A (multiplied as-is) and gate_bf16 as B (fed to gelu_tanh).
    // This mirrors the swap done in dense_mlp.rs.
    //
    // In-place safety: dst is moe_g_up_bf16. Each thread reads its own
    // up[i] (= moe_g_up_bf16[i], A) and gate[i] (= moe_g_gate_bf16[i], B)
    // BEFORE writing dst[i] (= moe_g_up_bf16[i]), so no race.
    if total_hits > 0 {
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_geglu_bf16(
                buf.moe_g_up_bf16.as_ptr(),    // A — multiplied as-is (up)
                buf.moe_g_gate_bf16.as_ptr(),  // B — fed to gelu_tanh (gate)
                buf.moe_g_up_bf16.as_mut_ptr(),
                (total_hits * intermediate) as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 MoE geglu_bf16 rc={rc}")); }
    }
    if trace_on { eprintln!("[g4-moe] stage4b geglu_bf16 submitted"); }

    // -------------------------------------------------------------------
    // 8. Per-active-expert down projection via oneDNN dense GEMM
    //    (Q5_1 dequant→bf16 + bf16×bf16 for layers 0..28; Q8_0 with
    //    K-grouped fp16 scale for layer 29). Output stays bf16 in
    //    moe_g_down_bf16 — scatter-add converts to f32 in the next step.
    //
    //    Per-expert byte strides for the down SOA layout:
    //      Q5_1: nrows=hidden=2816, ncols=intermediate=704, blocks_per_row=22
    //      Q8_0: nrows=hidden=2816, ncols=intermediate=704, blocks_per_row=22
    // -------------------------------------------------------------------
    if buf.moe_g_down_bf16.len() < total_hits * hidden {
        return Err(anyhow::anyhow!(
            "moe_g_down_bf16 too small: need {} got {}",
            total_hits * hidden, buf.moe_g_down_bf16.len()));
    }
    // ───────────────────────────────────────────────────────────────────
    // Hybrid Q5_1 / Q8_0 down dispatch (mirrors gate+up hybrid above).
    //
    // Same threshold + chunks layout: low-nt experts → ONE chunked launch,
    // high-nt experts → per-expert oneDNN. The chunks descriptor on GPU
    // (`moe_g_chunks` populated above) is reused unchanged — gate+up and
    // down see the same expert-routing layout because they consume the
    // same flat_tokidx/expert_indices the bucket kernel produced.
    //
    // Replaces N per-expert oneDNN_moe_expert_q5_1_bf16io / _q8_0_bf16io
    // submits with one chunked launch + small remainder.
    let chunks_dev_dn = buf.moe_g_chunks.as_ptr();
    let num_chunks_dn = (chunked_chunks.len() / 3) as i32;
    match down_soa {
        DownSoa::Q5_1(q5_1) => {
            const QK5_1: usize = 32;
            let bpr_d = intermediate / QK5_1;
            let nrows_d = hidden;
            let de_stride_d  = nrows_d * bpr_d * 2; // fp16
            let de_stride_m  = nrows_d * bpr_d * 2; // fp16
            let de_stride_qh = nrows_d * bpr_d * 4;
            let de_stride_qs = nrows_d * bpr_d * 16;

            if num_chunks_dn > 0 {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_q5_1_soa_chunked_bf16io(
                        chunks_dev_dn, num_chunks_dn,
                        q5_1.d(),
                        q5_1.m(),
                        q5_1.qh(),
                        q5_1.qs(),
                        buf.moe_g_up_bf16.as_ptr(),
                        buf.moe_g_down_bf16.as_mut_ptr(),
                        hidden as i32, intermediate as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("Gemma4 chunked Q5_1 down rc={rc}")); }
            }
            if ws_dpas_down && !onednn_experts.is_empty() {
                // ---- WS DPAS GEMM for the high-nt experts (replaces the
                // per-expert oneDNN loop). The down Q5_1 tensor is NOT fused:
                // per-expert [N=hidden=2816, K=intermediate=704], per-expert
                // stride = nrows_d*bpr_d. The WS kernel derives the per-expert
                // base internally as eid*(N_total*bpr) with N_total=hidden,
                // bpr=K/32 — which MATCHES the tensor's real stride. ✓
                //
                // The WS kernel caps M (=nt) per chunk at MAX_M_PER_CHUNK_WS=256,
                // so split each expert's nt into ≤256-row sub-chunks in the
                // descriptor (flat [eid,t0,nt] i32 triples). ----
                const WS_MAX_M: i32 = 256;
                // Lever A: M-reuse variant lifts the per-chunk cap to 1024 by
                // reusing one cooperatively-dequanted SLM weight tile across
                // an in-thread m-block loop, cutting weight re-reads for
                // high-nt experts. It regresses at M=256 (0.76x, no reuse to
                // amortize the wider accumulator), so route SELECTIVELY:
                // experts with nt>256 go through the mreuse kernel (split at
                // 1024), experts with nt<=256 stay on the existing 256-cap
                // kernel. Default OFF pending the B390 perf-gate A/B.
                const WS_MREUSE_MAX_M: i32 = 1024;
                let ws_mreuse_down: bool = std::env::var("LAIATH_GEMMA4_WS_MREUSE_DOWN")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
                let mut ws_chunks: Vec<i32> = Vec::with_capacity(onednn_experts.len() * 3);
                let mut ws_chunks_mreuse: Vec<i32> = Vec::new();
                for &(e, nt, t0) in &onednn_experts {
                    if ws_mreuse_down && nt > WS_MAX_M {
                        let mut off: i32 = 0;
                        while off < nt {
                            let this = (nt - off).min(WS_MREUSE_MAX_M);
                            ws_chunks_mreuse.push(e as i32);
                            ws_chunks_mreuse.push(t0 as i32 + off);
                            ws_chunks_mreuse.push(this);
                            off += this;
                        }
                    } else {
                        let mut off: i32 = 0;
                        while off < nt {
                            let this = (nt - off).min(WS_MAX_M);
                            ws_chunks.push(e as i32);
                            ws_chunks.push(t0 as i32 + off);
                            ws_chunks.push(this);
                            off += this;
                        }
                    }
                }
                let ws_num_chunks = (ws_chunks.len() / 3) as i32;
                let ws_num_chunks_mreuse = (ws_chunks_mreuse.len() / 3) as i32;
                let total_dn_chunks = ws_chunks.len() + ws_chunks_mreuse.len();
                if buf.moe_g_ws_chunks_dn.len() < total_dn_chunks {
                    return Err(anyhow::anyhow!(
                        "Gemma4 moe_g_ws_chunks_dn too small: need {} got {}",
                        total_dn_chunks, buf.moe_g_ws_chunks_dn.len()));
                }
                // USM-copy-elimination: write the down-stage WS descriptor(s) in
                // place from the host into a SEPARATE buffer (moe_g_ws_chunks_dn).
                // Using a disjoint buffer from the gate/up descriptor avoids the
                // intra-layer WAR hazard: the gate/up WS GEMMs may still be
                // reading moe_g_ws_chunks asynchronously when we build the down
                // descriptor here. No memcpy_h2d, no .wait(); the in-order queue
                // makes this host write visible to the down GEMM(s) submitted next.
                // The two descriptors (256-cap, 1024-cap-mreuse) are packed
                // back-to-back into the one buffer at disjoint offsets.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ws_chunks.as_ptr(),
                        buf.moe_g_ws_chunks_dn.as_mut_ptr(),
                        ws_chunks.len(),
                    );
                    if !ws_chunks_mreuse.is_empty() {
                        std::ptr::copy_nonoverlapping(
                            ws_chunks_mreuse.as_ptr(),
                            buf.moe_g_ws_chunks_dn.as_mut_ptr().add(ws_chunks.len()),
                            ws_chunks_mreuse.len(),
                        );
                    }
                }
                if ws_num_chunks > 0 {
                    let ws_chunks_dev = buf.moe_g_ws_chunks_dn.as_ptr();
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_lgrf(
                            ws_chunks_dev, ws_num_chunks,
                            q5_1.d(),
                            q5_1.m(),
                            q5_1.qh(),
                            q5_1.qs(),
                            buf.moe_g_up_bf16.as_ptr(),
                            buf.moe_g_down_bf16.as_mut_ptr(),
                            hidden as i32, intermediate as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 WS DPAS Q5_1 down rc={rc}")); }
                }
                if ws_num_chunks_mreuse > 0 {
                    let ws_chunks_mreuse_dev = unsafe {
                        buf.moe_g_ws_chunks_dn.as_ptr().add(ws_chunks.len())
                    };
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_esimd_dpas_ggemm_q5_1_soa_chunked_ws_mreuse_lgrf(
                            ws_chunks_mreuse_dev, ws_num_chunks_mreuse,
                            q5_1.d(),
                            q5_1.m(),
                            q5_1.qh(),
                            q5_1.qs(),
                            buf.moe_g_up_bf16.as_ptr(),
                            buf.moe_g_down_bf16.as_mut_ptr(),
                            hidden as i32, intermediate as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 WS DPAS Q5_1 down mreuse rc={rc}")); }
                }
                if trace_on { eprintln!("[g4-moe] stage5 hybrid Q5_1 down submitted (chunked={} ws_dpas={} ws_mreuse={} chunks)",
                    num_chunks_dn, ws_num_chunks, ws_num_chunks_mreuse); }
            } else {
            // Per-expert oneDNN for outliers (nt > kq_min_nt).
            for (e, nt, t0) in &onednn_experts {
                let in_slice  = unsafe { buf.moe_g_up_bf16.as_ptr().add(t0 * intermediate) };
                let down_out  = unsafe { buf.moe_g_down_bf16.as_mut_ptr().add(t0 * hidden) };
                let d_p   = unsafe { q5_1.d().add(e * de_stride_d) } as *const u16;
                let m_p   = unsafe { q5_1.m().add(e * de_stride_m) } as *const u16;
                let qh_p  = unsafe { q5_1.qh().add(e * de_stride_qh) };
                let qs_p  = unsafe { q5_1.qs().add(e * de_stride_qs) };
                let rc = unsafe {
                    laiath_kernels::onednn::laiath_onednn_moe_expert_q5_1_bf16io(
                        d_p, m_p, qh_p, qs_p,
                        in_slice, down_out,
                        *nt, hidden as i32, intermediate as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!(
                    "Gemma4 oneDNN Q5_1 down (expert {e}) rc={rc}"
                )); }
            }
            if trace_on { eprintln!("[g4-moe] stage5 hybrid Q5_1 down submitted (chunked={} onednn={})",
                num_chunks_dn, onednn_experts.len()); }
            }
        }
        DownSoa::Q8_0(q8_0) => {
            const QK8_0: usize = 32;
            let bpr_d = q8_0.ncols / QK8_0;
            let nrows_d = q8_0.nrows;
            let de_stride_sc = nrows_d * bpr_d * 2; // fp16
            let de_stride_v  = nrows_d * (q8_0.ncols);

            if num_chunks_dn > 0 {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_q8_0_soa_chunked_bf16io(
                        chunks_dev_dn, num_chunks_dn,
                        q8_0.scales.as_ptr(),
                        q8_0.values.as_ptr(),
                        buf.moe_g_up_bf16.as_ptr(),
                        buf.moe_g_down_bf16.as_mut_ptr(),
                        hidden as i32, intermediate as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("Gemma4 chunked Q8_0 down rc={rc}")); }
            }
            if ws_dpas_down && !onednn_experts.is_empty() {
                // ---- WS DPAS GEMM for the high-nt experts (replaces the
                // per-expert oneDNN loop). Exact Q8_0 sibling of the Q5_1 down
                // WS path above. The down Q8_0 tensor is NOT fused: per-expert
                // [N=hidden=2816, K=intermediate=704]; the WS kernel derives the
                // per-expert base internally as eid*(N*bpr) for scales and
                // eid*(N*K) for values — which MATCHES this tensor's real stride
                // (de_stride_sc = nrows_d*bpr_d, de_stride_v = nrows_d*ncols). ✓
                //
                // Same WS_MAX_M=256 chunking and the same shared ws_dpas_down
                // gate + moe_g_ws_chunks_dn descriptor buffer as the Q5_1 arm. ----
                const WS_MAX_M: i32 = 256;
                let mut ws_chunks: Vec<i32> = Vec::with_capacity(onednn_experts.len() * 3);
                for &(e, nt, t0) in &onednn_experts {
                    let mut off: i32 = 0;
                    while off < nt {
                        let this = (nt - off).min(WS_MAX_M);
                        ws_chunks.push(e as i32);
                        ws_chunks.push(t0 as i32 + off);
                        ws_chunks.push(this);
                        off += this;
                    }
                }
                let ws_num_chunks = (ws_chunks.len() / 3) as i32;
                if buf.moe_g_ws_chunks_dn.len() < ws_chunks.len() {
                    return Err(anyhow::anyhow!(
                        "Gemma4 moe_g_ws_chunks_dn too small: need {} got {}",
                        ws_chunks.len(), buf.moe_g_ws_chunks_dn.len()));
                }
                // USM-copy-elimination: write the down-stage WS descriptor in
                // place from the host into the SEPARATE moe_g_ws_chunks_dn
                // buffer (disjoint from the gate/up descriptor — avoids the
                // intra-layer WAR hazard). In-order queue makes this host write
                // visible to the down GEMM submitted next. Same as Q5_1 arm.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ws_chunks.as_ptr(),
                        buf.moe_g_ws_chunks_dn.as_mut_ptr(),
                        ws_chunks.len(),
                    );
                }
                let ws_chunks_dev = buf.moe_g_ws_chunks_dn.as_ptr();
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_esimd_dpas_ggemm_q8_0_soa_chunked_ws_lgrf(
                        ws_chunks_dev, ws_num_chunks,
                        q8_0.scales.as_ptr(),
                        q8_0.values.as_ptr(),
                        buf.moe_g_up_bf16.as_ptr(),
                        buf.moe_g_down_bf16.as_mut_ptr(),
                        hidden as i32, intermediate as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("Gemma4 WS DPAS Q8_0 down rc={rc}")); }
                if trace_on { eprintln!("[g4-moe] stage5 hybrid Q8_0 down submitted (chunked={} ws_dpas={} chunks)",
                    num_chunks_dn, ws_num_chunks); }
            } else {
            for (e, nt, t0) in &onednn_experts {
                let in_slice  = unsafe { buf.moe_g_up_bf16.as_ptr().add(t0 * intermediate) };
                let down_out  = unsafe { buf.moe_g_down_bf16.as_mut_ptr().add(t0 * hidden) };
                let sc_p = unsafe { q8_0.scales.as_ptr().add(e * de_stride_sc) } as *const u16;
                let v_p  = unsafe { q8_0.values.as_ptr().add(e * de_stride_v) } as *const i8;
                let rc = unsafe {
                    laiath_kernels::onednn::laiath_onednn_moe_expert_q8_0_bf16io(
                        sc_p, v_p,
                        in_slice, down_out,
                        *nt, hidden as i32, intermediate as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!(
                    "Gemma4 oneDNN Q8_0 down (expert {e}) rc={rc}"
                )); }
            }
            if trace_on { eprintln!("[g4-moe] stage5 hybrid Q8_0 down submitted (chunked={} onednn={})",
                num_chunks_dn, onednn_experts.len()); }
            }
        }
    }

    // -------------------------------------------------------------------
    // 9. Scatter bf16 down output rows back into f32 moe_accum, weighted
    //    by router weights.
    //
    // V2 (default, deterministic): the atomicless inverse-permutation
    // scatter (`_grouped`). Each (token, col) destination slot is owned by
    // exactly ONE thread, which sums its `n_used` contributions in a FIXED
    // k-order (read via the `moe_g_inv_perm`/`moe_g_inv_weight` arrays the
    // bucket kernel already populated at step 4 — previously computed and
    // thrown away). This removes the run-to-run non-determinism of the
    // legacy path: the f32 `atomic_ref::fetch_add` below races `top_k`
    // adds per destination element in hardware-scheduled order, and f32
    // addition is non-associative → the accumulated logits jittered by
    // ~1e-2 between identical greedy runs, occasionally flipping an argmax
    // near-tie and sending generation onto a divergent (and, under MTP
    // speculation, degenerate/looping) trajectory. Mirrors the Qwen MoE
    // path (moe_qwen.rs:1760, Round 51B/77). Gate matches Qwen's
    // LAIATH_MOE_SCATTER_V2 (default ON; set =0 to revert to the atomic
    // scatter for A/B bisection).
    let scatter_v2 = std::env::var("LAIATH_MOE_SCATTER_V2")
        .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
        .unwrap_or(true);
    let rc = if scatter_v2 {
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_scatter_add_rows_weighted_bf16_to_f32_grouped(
                buf.moe_g_down_bf16.as_ptr(),
                buf.moe_g_inv_perm.as_ptr(),
                buf.moe_g_inv_weight.as_ptr(),
                buf.moe_accum.as_mut_ptr(),
                seq_len as i32, hidden as i32, top_k,
            )
        }
    } else {
        unsafe {
            laiath_kernels::dequant_q4_0::laiath_scatter_add_rows_weighted_bf16_to_f32(
                buf.moe_g_down_bf16.as_ptr(),
                flat_tokidx_dev,
                flat_weight_dev,
                buf.moe_accum.as_mut_ptr(),
                total_hits as i32, hidden as i32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 batched MoE scatter rc={rc}")); }
    if trace_on { eprintln!("[g4-moe] stage6 scatter submitted (v2={scatter_v2}) — exit"); }

    let _ = g4; // silence unused
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn g4_batch_moe_route_table() {
        use MoeRoute::{Bucket, Grouped, Pair, Refuse};
        // (seq_len, in_scope, is_resident) -> route
        let rows: [((usize, bool, bool), MoeRoute); 8] = [
            ((1, true, true), Grouped),
            ((1, true, false), Refuse),
            ((1, false, true), Pair),
            ((1, false, false), Pair),
            ((12, true, true), Grouped),
            ((12, true, false), Refuse),
            ((12, false, true), Bucket),
            ((12, false, false), Bucket),
        ];
        for ((seq_len, in_scope, is_resident), want) in rows {
            assert_eq!(g4_batch_moe_route(seq_len, in_scope, is_resident), want,
                "seq_len={seq_len} in_scope={in_scope} is_resident={is_resident}");
        }
    }
}

#[allow(unused_imports)]
use Gemma4RouterWeights as _Gemma4RouterWeights;
