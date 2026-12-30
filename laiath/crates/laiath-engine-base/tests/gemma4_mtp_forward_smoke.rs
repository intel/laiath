// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Phase 3 smoke test: Gemma 4 MTP forward path (`mtp_draft_step_gemma4_soa`).
//
// Synthetic-KV variant — does NOT invoke the full main prefill. Instead:
//   * Loads the real MTP head GGUF (so the Q/O/MLP/embed/norm tensors are
//     real Q8_0 weights, not random noise).
//   * Allocates a small `SharedKvBacking` for the SWA + FA pools that the
//     side-channel points at, zero-initialised (so cross-attention attends
//     to all-zero K/V — the kernels still execute end-to-end and the math
//     is well-defined: softmax(0)=uniform, output=0).
//   * Constructs a synthetic prev_hidden = zeros + one non-zero index
//     (just to exercise pre_projection without a real main run).
//   * Calls `mtp_draft_step_gemma4_soa` once and asserts that:
//       (a) it returns Ok,
//       (b) the returned token_id is in [0, vocab).
//
// Goal of Phase 3 verification: prove the forward driver compiles and
// runs end-to-end without kernel-link / shape-mismatch errors. Numerical
// accuracy lives in Phase 4 (vLLM bit-exact validation).

#![cfg(feature = "sycl")]

use std::path::Path;
use std::sync::Mutex;

/// Dropping an owning `GpuDevice` runs `laiath_gpu_shutdown`, which deletes the
/// process-wide queue; the test harness runs tests on parallel threads, so tests that
/// create one run one at a time. Take the guard before the device.
static GPU_LOCK: Mutex<()> = Mutex::new(());

/// Resolve the MTP head GGUF: `LAIATH_TEST_GEMMA4_MTP_GGUF` env override when that file
/// exists, else the file under the model root `$LAIATH_MODEL_DIR`.
fn mtp_gguf_path() -> String {
    if let Ok(p) = std::env::var("LAIATH_TEST_GEMMA4_MTP_GGUF") {
        if Path::new(&p).exists() { return p; }
    }
    laiath_test_meta::model_path_str("gemma-4-26B-A4B-it-GGUF/mtp-gemma-4-26B-A4B-it.gguf")
}

fn maybe_skip() -> Option<String> {
    let p = mtp_gguf_path();
    if !Path::new(&p).exists() {
        Some(format!("MTP GGUF not present at {p}; skipping"))
    } else {
        None
    }
}

#[test]
fn gemma4_mtp_forward_synthetic_kv_smoke() {
    if let Some(reason) = maybe_skip() {
        eprintln!("SKIP: {reason}");
        return;
    }

    use laiath_engine_base::model::drafts::gemma4_mtp::{
        mtp_draft_step_gemma4_soa, MtpMainKvSideChannel, MtpScratchBuffersGemma4,
    };
    use laiath_engine_base::model::mtp_gemma4::MtpHeadWeightsGemma4Soa;
    use laiath_engine_base::model::shared_kv_backing::SharedKvBacking;
    use laiath_kernels::gpu::GpuDevice;

    // ----------------------------------------------------------------
    // 0. Init SYCL device + load MTP head.
    // ----------------------------------------------------------------
    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("init SYCL device");
    let mtp = MtpHeadWeightsGemma4Soa::load(&mtp_gguf_path(), &gpu)
        .expect("load gemma4_mtp head");
    let c = &mtp.config;

    // ----------------------------------------------------------------
    // 1. Allocate two tiny SharedKvBacking pools — one for the SWA arm
    //    (n_kv=8, head_dim=256), one for the FA arm (n_kv=2, head_dim=512).
    //    We give each one a single-layer pool and pretend its fa_rank=0
    //    (since we own the pool and pass the pointers directly).
    // ----------------------------------------------------------------
    let main_hidden = c.backbone_hidden; // = 2816
    let page_size: usize = 64;
    let total_blocks: usize = 4; // capacity = 4 * 64 = 256 tokens — plenty for smoke.
    let blocks_per_session = total_blocks as i32;

    let swa_kv_stride = c.n_kv_swa * c.head_dim_swa; // 8*256 = 2048
    let fa_kv_stride = c.n_kv_fa * c.head_dim_fa;    // 2*512 = 1024

    let swa_pool = SharedKvBacking::alloc(&gpu, 1, total_blocks, page_size, swa_kv_stride)
        .expect("alloc swa pool");
    let fa_pool = SharedKvBacking::alloc(&gpu, 1, total_blocks, page_size, fa_kv_stride)
        .expect("alloc fa pool");

    // Zero-fill the K/V buffers so cross-attention reads predictable zeros.
    {
        let zeros = vec![0u16; total_blocks * page_size * swa_kv_stride];
        swa_pool.k[0].copy_from_host(&zeros).unwrap();
        swa_pool.v[0].copy_from_host(&zeros).unwrap();
    }
    {
        let zeros = vec![0u16; total_blocks * page_size * fa_kv_stride];
        fa_pool.k[0].copy_from_host(&zeros).unwrap();
        fa_pool.v[0].copy_from_host(&zeros).unwrap();
    }

    // Block tables: identity mapping [0, 1, 2, 3] — single session.
    let bt_host: Vec<i32> = (0..blocks_per_session).collect();
    let swa_bt_dev = gpu.alloc::<i32>(bt_host.len()).expect("alloc swa bt");
    swa_bt_dev.copy_from_host(&bt_host).unwrap();
    let fa_bt_dev = gpu.alloc::<i32>(bt_host.len()).expect("alloc fa bt");
    fa_bt_dev.copy_from_host(&bt_host).unwrap();

    let paged = MtpMainKvSideChannel {
        swa_k_pool: swa_pool.k_ptr(0),
        swa_v_pool: swa_pool.v_ptr(0),
        swa_block_table_dev: swa_bt_dev.as_ptr(),
        swa_fa_rank: 0,

        fa_k_pool: fa_pool.k_ptr(0),
        fa_v_pool: fa_pool.v_ptr(0),
        fa_block_table_dev: fa_bt_dev.as_ptr(),
        fa_fa_rank: 0,

        page_size: page_size as i32,
        blocks_per_session,
    };

    // ----------------------------------------------------------------
    // 2. Per-session scratch.
    // ----------------------------------------------------------------
    let mut buf = MtpScratchBuffersGemma4::alloc(&gpu, &mtp, main_hidden)
        .expect("alloc mtp scratch");

    // ----------------------------------------------------------------
    // 3. Synthetic prev_hidden + prev_token + draft_pos.
    //    Use a small non-zero pattern so pre_projection produces a non-
    //    trivial activation (zeros would trip the Q-norm rsqrt(eps) guard
    //    but still terminate cleanly — we just want exercise).
    // ----------------------------------------------------------------
    let mut prev_hidden = vec![0.0f32; main_hidden];
    for (i, x) in prev_hidden.iter_mut().enumerate() {
        *x = ((i % 13) as f32) * 0.01 - 0.06;
    }
    let prev_token_id: u32 = 1234; // arbitrary in-range id (vocab = 262144).
    let draft_pos: usize = 5;

    // ----------------------------------------------------------------
    // 4. Run the draft step.
    // ----------------------------------------------------------------
    let res = mtp_draft_step_gemma4_soa(
        &mtp, &prev_hidden, prev_token_id, draft_pos,
        &paged, &mut buf, &gpu,
    ).expect("mtp_draft_step_gemma4_soa returned Err");

    // ----------------------------------------------------------------
    // 5. Sanity-check the result.
    // ----------------------------------------------------------------
    assert!(
        (res.token_id as usize) < c.vocab,
        "drafted token_id {} out of range [0, {})", res.token_id, c.vocab,
    );
    eprintln!(
        "[gemma4-mtp-fwd-smoke] OK — drafted token_id={} (vocab={}), draft_pos={}",
        res.token_id, c.vocab, draft_pos,
    );
}

/// #668 task #6 sanity: the weight-amortized batched draft over N=2 sessions
/// runs end-to-end and produces NON-DEGENERATE per-session tokens (in range,
/// not the all-zero / all-identical artifact that would signal a dead path).
/// Two sessions seeded with DIFFERENT prev_hidden patterns + DIFFERENT positions
/// so the batched dispatch must produce per-session-distinct activations.
///
/// This is NOT the accept-rate A/B guard (that is the main agent's live run);
/// it only proves the batched dispatch is alive and per-session independent.
#[test]
fn gemma4_mtp_batched_draft_n2_smoke() {
    if let Some(reason) = maybe_skip() {
        eprintln!("SKIP: {reason}");
        return;
    }

    use laiath_engine_base::model::drafts::gemma4_mtp::{
        batched_mtp_draft_step_gemma4_n_sessions, Gemma4BatchedDraftInput, Gemma4DraftPrevHidden,
        Gemma4MtpEmbedSource, MtpBatchedScratchGemma4, MtpMainKvSideChannel,
    };
    use laiath_engine_base::model::mtp_gemma4::MtpHeadWeightsGemma4Soa;
    use laiath_engine_base::model::shared_kv_backing::SharedKvBacking;
    use laiath_kernels::gpu::GpuDevice;

    let _lock = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = GpuDevice::init().expect("init SYCL device");
    let mtp = MtpHeadWeightsGemma4Soa::load(&mtp_gguf_path(), &gpu).expect("load gemma4_mtp head");
    let c = &mtp.config;

    let main_hidden = c.backbone_hidden;
    let page_size: usize = 64;
    let total_blocks: usize = 4;
    let blocks_per_session = total_blocks as i32;
    let swa_kv_stride = c.n_kv_swa * c.head_dim_swa;
    let fa_kv_stride = c.n_kv_fa * c.head_dim_fa;

    let swa_pool = SharedKvBacking::alloc(&gpu, 1, total_blocks, page_size, swa_kv_stride)
        .expect("alloc swa pool");
    let fa_pool = SharedKvBacking::alloc(&gpu, 1, total_blocks, page_size, fa_kv_stride)
        .expect("alloc fa pool");
    {
        let zeros = vec![0u16; total_blocks * page_size * swa_kv_stride];
        swa_pool.k[0].copy_from_host(&zeros).unwrap();
        swa_pool.v[0].copy_from_host(&zeros).unwrap();
        let zeros = vec![0u16; total_blocks * page_size * fa_kv_stride];
        fa_pool.k[0].copy_from_host(&zeros).unwrap();
        fa_pool.v[0].copy_from_host(&zeros).unwrap();
    }
    let bt_host: Vec<i32> = (0..blocks_per_session).collect();
    let swa_bt_dev = gpu.alloc::<i32>(bt_host.len()).expect("alloc swa bt");
    swa_bt_dev.copy_from_host(&bt_host).unwrap();
    let fa_bt_dev = gpu.alloc::<i32>(bt_host.len()).expect("alloc fa bt");
    fa_bt_dev.copy_from_host(&bt_host).unwrap();

    // Two sessions share the same (smoke) pools but carry distinct positions.
    let mk_sc = || MtpMainKvSideChannel {
        swa_k_pool: swa_pool.k_ptr(0),
        swa_v_pool: swa_pool.v_ptr(0),
        swa_block_table_dev: swa_bt_dev.as_ptr(),
        swa_fa_rank: 0,
        fa_k_pool: fa_pool.k_ptr(0),
        fa_v_pool: fa_pool.v_ptr(0),
        fa_block_table_dev: fa_bt_dev.as_ptr(),
        fa_fa_rank: 0,
        page_size: page_size as i32,
        blocks_per_session,
    };
    let sc0 = mk_sc();
    let sc1 = mk_sc();

    // Distinct prev_hidden patterns per session.
    let mut ph0 = vec![0.0f32; main_hidden];
    let mut ph1 = vec![0.0f32; main_hidden];
    for i in 0..main_hidden {
        ph0[i] = ((i % 13) as f32) * 0.01 - 0.06;
        ph1[i] = ((i % 7) as f32) * 0.02 - 0.05;
    }

    let mut bbuf = MtpBatchedScratchGemma4::alloc(&gpu, &mtp, main_hidden, 2)
        .expect("alloc batched scratch");

    let inputs = vec![
        Gemma4BatchedDraftInput {
            prev_hidden: Gemma4DraftPrevHidden::Host(&ph0), prev_token_id: 1234, draft_pos: 5,
            kv_seq_k: Some(6), side_channel: &sc0,
        },
        Gemma4BatchedDraftInput {
            prev_hidden: Gemma4DraftPrevHidden::Host(&ph1), prev_token_id: 4321, draft_pos: 7,
            kv_seq_k: Some(8), side_channel: &sc1,
        },
    ];

    let out = batched_mtp_draft_step_gemma4_n_sessions(
        &mtp, &inputs, &mut bbuf, &gpu, Gemma4MtpEmbedSource::MtpTied,
    ).expect("batched draft returned Err");

    assert_eq!(out.len(), 2, "expected 2 per-session results");
    for (s, r) in out.iter().enumerate() {
        assert!((r.token_id as usize) < c.vocab,
            "session {s} token_id {} out of range [0,{})", r.token_id, c.vocab);
        let h = r.hidden_state.as_ref().expect("hidden_state populated");
        assert_eq!(h.len(), c.hidden, "session {s} hidden width");
        // Non-degenerate: the post-output_norm hidden must not be all-zero
        // (a dead/skipped dispatch would leave the zero-initialized buffer).
        let nonzero = h.iter().any(|&x| x.abs() > 1e-12);
        assert!(nonzero, "session {s} hidden is all-zero (degenerate dispatch)");
    }
    // Per-session independence: distinct seeds → the two hidden states must
    // differ (a broadcast bug would make them identical).
    let h0 = out[0].hidden_state.as_ref().unwrap();
    let h1 = out[1].hidden_state.as_ref().unwrap();
    let differ = h0.iter().zip(h1.iter()).any(|(a, b)| (a - b).abs() > 1e-9);
    assert!(differ, "N=2 sessions produced identical hidden — per-session rows collapsed");

    eprintln!(
        "[gemma4-mtp-batched-smoke] OK — N=2 tokens=[{}, {}] (vocab={})",
        out[0].token_id, out[1].token_id, c.vocab,
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
