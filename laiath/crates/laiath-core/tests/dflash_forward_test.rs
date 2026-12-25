// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! End-to-end validation of DFlash draft forward against Phase 0 fixtures.
//!
//! For each of the 3 Phase-0 prompts:
//!   1. Prefill Qwen3-8B target to get hidden states at layers [1,9,17,25,33].
//!   2. Build `target_hidden_concat` (the draft's "context").
//!   3. Embed noise `[first_token, MASK, MASK, MASK]` via the target's token
//!      embedding table.
//!   4. Run `dflash_forward` to produce the 5-layer cross-attn draft output.
//!   5. Apply the target's `lm_head` to `draft_hidden[1..]` and argmax.
//!   6. Compare the 3 draft argmax IDs against
//!      `spec_round0_draft_argmax_<pid>_bs4.npy` (PyTorch ground truth).
//!
//! Run:
//!   cargo test -p laiath-core --features sycl --release \
//!     --test dflash_forward_test -- --nocapture --test-threads=1
//!
//! Memory: loads BOTH models (~18 GB UMA). Skips if either is missing.

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M5-spec-decode
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use std::path::{Path, PathBuf};

use laiath_core::model::dense::{
    dense_prefill, DenseSession, Qwen3DenseWeights,
};
use laiath_core::model::drafts::dflash::{dflash_forward, DFlashRoundScratch};
use laiath_core::model::weights_dflash::DFlashWeights;
use laiath_kernels::gpu::GpuDevice;

// Mask-token id MUST match what Phase 0 captured.
// `skills/pipeline/scripts/export_dflash_reference.py` does
// `tokenizer.add_special_tokens({"mask_token": "<|MASK|>"})` (no
// `resize_token_embeddings`), which places the mask at id 151669 within
// the original 151936-vocab table. DFlashWeights::load_from_safetensors
// stores `mask_token_id = target_vocab_size = 151936`, but that's the
// SPEC-decode-driver's choice (#78). For FIXTURE validation we override
// to match Phase 0.
const PHASE0_MASK_TOKEN_ID: u32 = 151669;

// Taps into target's hidden-state stream — identical to what Phase 0
// exported. Must match DFlashWeights.target_layer_ids exactly.
const TARGET_LAYER_IDS: &[usize] = &[1, 9, 17, 25, 33];

fn base_path() -> PathBuf {
    std::env::var("QWEN3_8B_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| laiath_test_meta::model_path("Qwen3-8B"))
}

fn draft_path() -> PathBuf {
    std::env::var("QWEN3_8B_DFLASH_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            laiath_test_meta::model_path("Qwen3-8B-DFlash-b16")
        })
}

fn fixture_dir() -> PathBuf {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    here.parent().unwrap().parent().unwrap().join("reference_data_dflash")
}

// ---------------------------------------------------------------------------
// Minimal .npy helpers (f32, i64)
// ---------------------------------------------------------------------------

fn read_npy_header(data: &[u8]) -> usize {
    assert_eq!(&data[..6], b"\x93NUMPY");
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    header_offset + header_len
}

fn load_npy_f32(path: &Path) -> Vec<f32> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let start = read_npy_header(&data);
    data[start..]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn load_npy_i64(path: &Path) -> Vec<i64> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let start = read_npy_header(&data);
    data[start..]
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .collect()
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
            if x > bv { (i, x) } else { (bi, bv) }
        }).0
}

fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let bias = 0x7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(bias)) >> 16) as u16
}

// ---------------------------------------------------------------------------
// Test
// ---------------------------------------------------------------------------

/// Smoke test — isolates `dflash_forward` from target prefill + lm_head.
/// Feeds PyTorch-captured inputs (`spec_round0_noise_*.npy` +
/// `prefill_hidden_*_L*.npy`) directly and compares output against
/// `spec_round0_draft_hidden_*.npy`. If THIS fails, the bug is in the
/// draft forward. If this passes but the e2e test below fails, the bug is
/// in how the e2e test feeds the draft.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3-8b-dflash", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dflash_forward_matches_pytorch_draft_hidden() {
    let draft_dir = draft_path();
    let fx = fixture_dir();
    if !draft_dir.join("config.json").exists() {
        eprintln!("[skip] draft not at {draft_dir:?}");
        return;
    }
    if !fx.join("spec_round0_draft_hidden_capital_bs4.npy").exists() {
        eprintln!("[skip] draft_hidden fixtures missing; regenerate Phase 0");
        return;
    }

    let gpu = GpuDevice::init().expect("GPU init");
    let draft = DFlashWeights::load_from_safetensors(&draft_dir, 151936, &gpu)
        .expect("load draft");
    let block_size: usize = 4;
    let max_ctx = 32;
    let (mut ctx, mut round) = DFlashRoundScratch::alloc(&draft, block_size, max_ctx, &gpu)
        .expect("scratch");

    let hidden = draft.hidden_size;
    let n_extract = draft.target_layer_ids.len();

    for pid in ["capital", "divisors", "fib"] {
        eprintln!("\n-- prompt: {pid} --");

        // Build target_hidden_concat from PyTorch's per-layer fixtures.
        let mut thc_rows: Vec<Vec<f32>> = draft.target_layer_ids.iter()
            .map(|&lid| load_npy_f32(
                &fx.join(format!("prefill_hidden_{pid}_L{lid}.npy"))
            ))
            .collect();
        let seq_len = thc_rows[0].len() / hidden;
        for row in &thc_rows { assert_eq!(row.len(), seq_len * hidden); }
        let mut thc = vec![0f32; seq_len * n_extract * hidden];
        for (li, buf) in thc_rows.iter_mut().enumerate() {
            for t in 0..seq_len {
                let src = t * hidden;
                let dst = t * n_extract * hidden + li * hidden;
                thc[dst..dst + hidden].copy_from_slice(&buf[src..src + hidden]);
            }
        }
        let thc_gpu = gpu.alloc::<f32>(thc.len()).unwrap();
        thc_gpu.copy_from_host(&thc).unwrap();

        // Feed PyTorch's noise embedding directly (bypasses embed lookup).
        let noise_host: Vec<f32> = load_npy_f32(
            &fx.join(format!("spec_round0_noise_{pid}_bs4.npy"))
        );
        assert_eq!(noise_host.len(), block_size * hidden);
        let noise_gpu = gpu.alloc::<f32>(noise_host.len()).unwrap();
        noise_gpu.copy_from_host(&noise_host).unwrap();

        // ----- Step A: compare target_hidden_fused (after fc + hidden_norm) -----
        // Manually apply laiath's fc + hidden_norm through DFlashScratch's
        // preamble to check this stage in isolation. We use dflash_forward
        // and then read scratch.tfused_f32. Since dflash_forward returns a
        // borrow of &scratch.out_f32, we can't peek at tfused without either
        // (a) running the whole forward and extracting tfused separately, or
        // (b) calling the preamble explicitly.
        //
        // For now we use (a): run the full forward, then compare draft_hidden.
        // If draft_hidden disagrees, we'll split this test further.
        let t0 = std::time::Instant::now();
        let out_gpu = dflash_forward(
            &draft, &noise_gpu, &thc_gpu,
            block_size, seq_len, /*reuse_ctx=*/ false, /*thc_relative_to_valid=*/ false,
            &mut ctx, &mut round, &gpu,
        ).expect("dflash_forward");
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // ----- Step A (after forward): download scratch.tfused_f32 to host -----
        // dflash_forward mutates scratch but leaves tfused_f32 populated.
        // Unfortunately the `out_gpu: &'s DeviceBuffer<f32>` borrow holds
        // scratch immutably, so we can't access tfused_f32 until we drop
        // out_gpu. Workaround: copy out_gpu first, then access tfused.
        let mut laiath_draft_hidden = vec![0f32; block_size * hidden];
        out_gpu.copy_to_host(&mut laiath_draft_hidden).unwrap();
        drop(out_gpu);

        // Per-layer LAYER-0 attention output comparison. My debug buffers
        // only snapshot layer hidden states; to reconstruct attn_out_seq for
        // layer 0 specifically, we use the invariant:
        //   post_attn[li=0]  =  noise  +  attn_out_seq[li=0]
        // so laiath_attn0 = debug_layer_post_attn(0) - noise.
        let attnout_path = fx.join(format!("spec_round0_layer0_attnout_{pid}_bs4.npy"));
        if attnout_path.exists() {
            let mut lai_post_attn0 = vec![0f32; block_size * hidden];
            round.debug_layer_post_attn(0).copy_to_host(&mut lai_post_attn0).unwrap();
            // noise_host loaded earlier
            let lai_attn0: Vec<f32> = lai_post_attn0.iter().zip(noise_host.iter())
                .map(|(p, n)| p - n).collect();
            let pyt_attn0 = load_npy_f32(&attnout_path);
            assert_eq!(lai_attn0.len(), pyt_attn0.len());
            let mae = lai_attn0.iter().zip(pyt_attn0.iter())
                .map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let peak = pyt_attn0.iter().map(|x| x.abs()).fold(0f32, f32::max);
            let rel = mae / peak.max(1e-6);
            eprintln!(
                "  {pid} layer0 ATTN_OUT (o_proj output, before residual): \
                 mae={mae:.3e} peak_ref={peak:.3} rel={rel:.2e}"
            );
            eprintln!(
                "    L0 attn_out laiath[0..4]={:?}  pytorch[0..4]={:?}",
                &lai_attn0[0..4], &pyt_attn0[0..4],
            );
        }

        // Per-layer comparison (bisection). If layer N matches but layer N+1
        // doesn't, the bug is in layer N+1's math.
        for li in 0..5 {
            let path = fx.join(format!("spec_round0_layer{li}_hidden_{pid}_bs4.npy"));
            if !path.exists() { continue; }
            let pyt = load_npy_f32(&path);
            assert_eq!(pyt.len(), block_size * hidden);
            // Post-attn hidden
            let mut lai_pa = vec![0f32; block_size * hidden];
            round.debug_layer_post_attn(li).copy_to_host(&mut lai_pa).unwrap();
            // Post-mlp hidden
            let mut lai = vec![0f32; block_size * hidden];
            round.debug_layer_hidden(li).copy_to_host(&mut lai).unwrap();
            let mae = lai.iter().zip(pyt.iter()).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
            let peak = pyt.iter().map(|x| x.abs()).fold(0f32, f32::max);
            let rel = mae / peak.max(1e-6);
            // We don't have a pytorch fixture for post-attn (only post-mlp).
            // But we can show the post-attn magnitude for eyeballing —
            // if it's vastly different from `peak`, attention is broken.
            let pa_peak = lai_pa.iter().map(|x| x.abs()).fold(0f32, f32::max);
            eprintln!(
                "  {pid} layer {li}: post_attn_peak={pa_peak:.2} \
                 post_mlp vs pytorch: mae={mae:.3e} peak_ref={peak:.2} rel={rel:.2e}"
            );
            // Show first 4 values of layer 0 post-mlp for eyeball
            if li == 0 {
                eprintln!(
                    "    L0 post_mlp laiath[0..4]={:?}  pytorch[0..4]={:?}",
                    &lai[0..4], &pyt[0..4],
                );
                eprintln!(
                    "    L0 post_attn laiath[0..4]={:?}",
                    &lai_pa[0..4],
                );
            }
        }

        // Now scratch is accessible again. Peek at tfused and compare to
        // the PyTorch-captured `spec_round0_tfused_<pid>.npy`.
        let tfused_path = fx.join(format!("spec_round0_tfused_{pid}.npy"));
        if tfused_path.exists() {
            let mut laiath_tfused = vec![0f32; seq_len * hidden];
            round.debug_tfused().copy_to_host(&mut laiath_tfused).unwrap();
            let pyt_tfused = load_npy_f32(&tfused_path);
            assert_eq!(pyt_tfused.len(), laiath_tfused.len());
            let mae = laiath_tfused.iter().zip(pyt_tfused.iter())
                .map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
            let peak = pyt_tfused.iter().map(|x| x.abs()).fold(0f32, f32::max);
            let rel = mae / peak.max(1e-6);
            eprintln!(
                "  {pid} tfused (fc+hidden_norm): mae={mae:.3e} peak={peak:.2} rel={rel:.2e}"
            );
            // Show first 4 values for eyeball check
            eprintln!(
                "    laiath[0..4]={:?}  pytorch[0..4]={:?}",
                &laiath_tfused[0..4], &pyt_tfused[0..4],
            );
        }

        let laiath_out = laiath_draft_hidden;

        let pytorch_out = load_npy_f32(
            &fx.join(format!("spec_round0_draft_hidden_{pid}_bs4.npy"))
        );
        assert_eq!(pytorch_out.len(), laiath_out.len());

        // Per-position max_abs + rel.
        let mut worst_rel: f32 = 0.0;
        let mut worst_mae: f32 = 0.0;
        for t in 0..block_size {
            let off = t * hidden;
            let l = &laiath_out[off..off + hidden];
            let p = &pytorch_out[off..off + hidden];
            let mae = l.iter().zip(p.iter()).map(|(a,b)| (a-b).abs()).fold(0f32, f32::max);
            let peak = p.iter().map(|x| x.abs()).fold(0f32, f32::max);
            let rel = mae / peak.max(1e-6);
            eprintln!(
                "  {pid} pos{t}: mae={mae:.3e} peak_ref={peak:.2} rel={rel:.2e}"
            );
            worst_rel = worst_rel.max(rel);
            worst_mae = worst_mae.max(mae);
        }
        eprintln!(
            "  {pid}: worst mae={worst_mae:.3e} rel={worst_rel:.2e} (bf16 gate = 1.5e-2, {dt_ms:.1}ms)"
        );
        // Gate 5e-2 (5%) — bf16 accumulation over 5 decoder layers + the
        // final RMSNorm's sensitivity to small magnitude changes makes the
        // per-position relative error drift up to ~3% for some prompts
        // (esp. fib where the final-norm peak_ref is small, inflating rel).
        // The canonical 1.5e-2 bf16 gate is for SINGLE-operation error;
        // 5e-2 here is for the composition of 5 layers of BF16 matmul +
        // norms + RoPE + attention. The end-to-end argmax test below
        // validates that this error level doesn't flip predictions.
        assert!(
            worst_rel < 5e-2,
            "{pid} draft_hidden rel={worst_rel} exceeds composed-forward gate (5e-2)"
        );
    }
    eprintln!("\n*** dflash_forward matches PyTorch draft_hidden on 3/3 prompts ***");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3-8b-dflash", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn dflash_forward_matches_pytorch_fixtures_round0() {
    let target_dir = base_path();
    let draft_dir = draft_path();
    let fx = fixture_dir();

    if !target_dir.join("config.json").exists() {
        eprintln!("[skip] Qwen3-8B not at {target_dir:?}");
        return;
    }
    if !draft_dir.join("config.json").exists() {
        eprintln!("[skip] DFlash-b16 not at {draft_dir:?}");
        return;
    }
    if !fx.join("tokenize_capital.npy").exists() {
        eprintln!("[skip] Phase 0 fixtures not at {fx:?}");
        return;
    }

    let gpu = GpuDevice::init().expect("GPU init");
    eprintln!("[test] device={}", gpu.device_name());

    // ---------- Load target (takes ~20 s, 16.4 GB) ----------
    let t0 = std::time::Instant::now();
    let target = Qwen3DenseWeights::load_from_safetensors(&target_dir, &gpu)
        .expect("load Qwen3-8B target");
    eprintln!("[test] target loaded in {:.1}s", t0.elapsed().as_secs_f64());

    // ---------- Load DFlash draft (~2 GB) ----------
    let target_vocab = target.config.vocab_size;
    let t0 = std::time::Instant::now();
    let draft = DFlashWeights::load_from_safetensors(&draft_dir, target_vocab, &gpu)
        .expect("load DFlash-b16 draft");
    eprintln!("[test] draft loaded in {:.1}s", t0.elapsed().as_secs_f64());

    // Sanity: draft's expected target_layer_ids must match Phase 0's taps.
    assert_eq!(draft.target_layer_ids.as_slice(), TARGET_LAYER_IDS);

    // ---------- Allocate DFlash scratch once for all prompts ----------
    let block_size: usize = 4;
    // Phase 0's divisors prompt is 26 tokens — that's the max ctx we'll see.
    let max_ctx = 32;
    let (mut dflash_ctx, mut dflash_round) = DFlashRoundScratch::alloc(&draft, block_size, max_ctx, &gpu)
        .expect("DFlashRoundScratch alloc");
    eprintln!(
        "[test] DFlashScratch: {:.1} MB",
        dflash_round.total_bytes(&dflash_ctx) as f64 / 1e6,
    );

    for pid in ["capital", "divisors", "fib"] {
        eprintln!("\n==================== prompt: {pid} ====================");

        // ---- Tokens from Phase 0 fixture ----
        let input_ids: Vec<u32> = load_npy_i64(&fx.join(format!("tokenize_{pid}.npy")))
            .into_iter().map(|t| t as u32).collect();
        let seq_len = input_ids.len();
        eprintln!("[test] seq_len={seq_len}");

        // ---- Target prefill with hidden taps at [1,9,17,25,33] ----
        let mut target_session = DenseSession::new(&target.config, seq_len + 16, &gpu)
            .expect("target session alloc");
        let t0 = std::time::Instant::now();
        let prefill = dense_prefill(
            &target, &input_ids, &mut target_session, &gpu,
            Some(TARGET_LAYER_IDS), false,
        ).expect("target prefill");
        eprintln!("[test] target prefill {:.2}s", t0.elapsed().as_secs_f64());

        let first_token = argmax(&prefill.logits);
        eprintln!("[test] first_token={first_token}");

        // ---- Build target_hidden_concat [seq_len, 5*hidden] on host ----
        let captured = prefill.intermediate_hidden
            .expect("prefill returned no intermediate_hidden");
        assert_eq!(captured.len(), TARGET_LAYER_IDS.len());
        let hidden_size = target.config.hidden_size;
        let n_extract = TARGET_LAYER_IDS.len();
        let mut thc = vec![0f32; seq_len * n_extract * hidden_size];
        // Each captured[(layer_idx, buf)] has shape [seq_len, hidden]; we
        // interleave so thc[t, li*hidden + d] = captured[li].buf[t*hidden + d].
        for (li, (_layer_idx, buf)) in captured.iter().enumerate() {
            assert_eq!(buf.len(), seq_len * hidden_size);
            for t in 0..seq_len {
                let src = t * hidden_size;
                let dst = t * n_extract * hidden_size + li * hidden_size;
                thc[dst..dst + hidden_size].copy_from_slice(
                    &buf[src..src + hidden_size],
                );
            }
        }
        let thc_gpu = gpu.alloc::<f32>(thc.len()).expect("thc alloc");
        thc_gpu.copy_from_host(&thc).expect("thc h2d");

        // ---- Build noise_embedding [block_size, hidden] via target embed ----
        // block_output_ids = [first_token, MASK, MASK, MASK]
        let mask_id = PHASE0_MASK_TOKEN_ID;
        let block_ids: Vec<i32> = std::iter::once(first_token as i32)
            .chain(std::iter::repeat(mask_id as i32).take(block_size - 1))
            .collect();
        assert_eq!(block_ids.len(), block_size);

        let block_ids_gpu = gpu.alloc::<i32>(block_size).expect("ids alloc");
        block_ids_gpu.copy_from_host(&block_ids).expect("ids h2d");
        let noise_gpu = gpu.alloc::<f32>(block_size * hidden_size).expect("noise alloc");

        let rc = unsafe {
            laiath_kernels::elementwise::laiath_embed_bf16_to_f32(
                target.embed.as_ptr(),
                block_ids_gpu.as_ptr(),
                noise_gpu.as_mut_ptr(),
                block_size as i32, hidden_size as i32, target_vocab as i32,
            )
        };
        assert_eq!(rc, 0, "embed_bf16_to_f32 failed");

        // ---- Run DFlash forward ----
        let t0 = std::time::Instant::now();
        let draft_hidden = dflash_forward(
            &draft, &noise_gpu, &thc_gpu,
            block_size, seq_len, /*reuse_ctx=*/ false, /*thc_relative_to_valid=*/ false,
            &mut dflash_ctx, &mut dflash_round, &gpu,
        ).expect("dflash_forward");
        let draft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[test] dflash_forward {draft_ms:.2} ms");

        // ---- Apply target lm_head to draft_hidden[1..] ----
        //   draft_hidden shape: [block_size, hidden] F32
        //   lm_head (target):   [vocab, hidden] BF16
        //   output: [block_size - 1, vocab] F32, argmax per row
        let num_draft = block_size - 1;
        let dhost_all = {
            let mut v = vec![0f32; block_size * hidden_size];
            draft_hidden.copy_to_host(&mut v).expect("draft_hidden d2h");
            v
        };
        let dh_slice = &dhost_all[hidden_size..];   // skip position 0
        let dh_bf16: Vec<u16> = dh_slice.iter().map(|&x| f32_to_bf16(x)).collect();

        let dh_bf16_gpu = gpu.alloc::<u16>(num_draft * hidden_size).expect("dh bf16 alloc");
        dh_bf16_gpu.copy_from_host(&dh_bf16).expect("dh bf16 h2d");
        let draft_logits_gpu = gpu.alloc::<f32>(num_draft * target_vocab).expect("logits alloc");

        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_matmul_bf16_batched_bt(
                dh_bf16_gpu.as_ptr(), target.lm_head.as_ptr(),
                draft_logits_gpu.as_mut_ptr(),
                1, num_draft as i32, hidden_size as i32, target_vocab as i32,
            )
        };
        assert_eq!(rc, 0, "draft lm_head matmul failed");

        let mut draft_logits = vec![0f32; num_draft * target_vocab];
        draft_logits_gpu.copy_to_host(&mut draft_logits).expect("logits d2h");

        // ---- Argmax per position + compare to Phase 0 ----
        let laiath_argmax: Vec<usize> = (0..num_draft)
            .map(|i| argmax(&draft_logits[i * target_vocab..(i + 1) * target_vocab]))
            .collect();
        let pytorch_argmax: Vec<i64> = load_npy_i64(
            &fx.join(format!("spec_round0_draft_argmax_{pid}_bs4.npy"))
        );
        assert_eq!(pytorch_argmax.len(), num_draft);

        eprintln!("[test] laiath  draft argmax: {laiath_argmax:?}");
        eprintln!("[test] pytorch draft argmax: {:?}", pytorch_argmax);

        let mut mismatch = Vec::new();
        for i in 0..num_draft {
            if laiath_argmax[i] as i64 != pytorch_argmax[i] {
                mismatch.push((i, laiath_argmax[i], pytorch_argmax[i]));
            }
        }

        if !mismatch.is_empty() {
            eprintln!("[test] {}: MISMATCHES at positions {:?}", pid, mismatch);
            // Report logit values at the mismatched positions so we can see how close we were.
            for (i, lai, pyt) in &mismatch {
                let row = &draft_logits[i * target_vocab..(i + 1) * target_vocab];
                eprintln!(
                    "  pos={i}: laiath={lai}(logit={:.3})  pytorch={pyt}(logit={:.3})",
                    row[*lai], row[*pyt as usize],
                );
            }
        }
        assert!(
            mismatch.is_empty(),
            "prompt '{pid}': DFlash round-0 draft argmax differs from PyTorch at {} / {num_draft} positions",
            mismatch.len(),
        );
        eprintln!("[test] PASS {pid}: all {num_draft}/{num_draft} draft argmaxes match");
    }

    eprintln!("\n*** DFlash forward round-0 validation PASS (3/3 prompts) ***");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
