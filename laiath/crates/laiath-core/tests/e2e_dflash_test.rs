// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! End-to-end validation for `dflash_generate`.
//!
//! For each of the three canned prompts (capital / divisors / fib), loads
//! the PyTorch-captured prompt tokens (`tokenize_<pid>.npy`) and the full
//! reference output stream (`spec_generate_out_<pid>_bs4.npy`). Runs
//! LAIATH's `dflash_generate(greedy, block_size=4)` with the same mask /
//! stop-token conventions and asserts the produced sequence matches the
//! fixture token-for-token.
//!
//! Bit-exactness is the correctness gate for #78. This test is the last
//! gate before Phase 6 benchmarks.

#![cfg(feature = "sycl")]

use std::path::{Path, PathBuf};

use laiath_core::model::dense::{DenseSession, Qwen3DenseWeights};
use laiath_core::model::drafts::dflash::DFlashRoundScratch;
use laiath_core::model::weights_dflash::DFlashWeights;
use laiath_core::spec_decode::dflash::{
    dflash_generate, DFlashGenerateConfig,
};
use laiath_kernels::gpu::GpuDevice;

// Phase 0 / HF tokenizer conventions:
//   add_special_tokens({"mask_token": "<|MASK|>"}) places mask at 151669
//   (a reserved row in Qwen3-8B's 151936-vocab embedding table).
// DFlashWeights::load_from_safetensors stores `target_vocab_size` as a
// sentinel, but for bit-exact fixture match we override to 151669.
const MASK_TOKEN_ID: u32 = 151669;
const EOS_TOKEN_ID: u32 = 151645;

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
// Minimal .npy loader (int64 only — both fixtures we need are i64)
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

fn load_npy_i64(path: &Path) -> Vec<i64> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let start = read_npy_header(&data);
    data[start..]
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .collect()
}

// ---------------------------------------------------------------------------
// End-to-end test
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="WL-07", suite="Nightly", tier="T3", status="active", needs_gpu="inference",
    model="qwen3-8b-dflash", feature="M5-spec-decode", exe="none", api="none",
    judgment="structural",
)]
#[test]
fn dflash_generate_matches_pytorch_spec_generate_bs4() {
    let base_dir = base_path();
    let draft_dir = draft_path();
    let fx = fixture_dir();

    if !base_dir.join("config.json").exists() {
        eprintln!("[skip] Qwen3-8B target not at {base_dir:?}");
        return;
    }
    if !draft_dir.join("config.json").exists() {
        eprintln!("[skip] DFlash draft not at {draft_dir:?}");
        return;
    }
    for pid in ["capital", "divisors", "fib"] {
        if !fx.join(format!("spec_generate_out_{pid}_bs4.npy")).exists() {
            eprintln!("[skip] spec_generate fixture missing for {pid}; \
                       regenerate Phase 0 with bs=4");
            return;
        }
    }

    let gpu = GpuDevice::init().expect("GPU init");

    eprintln!("[e2e-dflash] loading Qwen3-8B target…");
    let t0 = std::time::Instant::now();
    let target = Qwen3DenseWeights::load_from_safetensors(&base_dir, &gpu)
        .expect("load Qwen3-8B target");
    eprintln!("[e2e-dflash] target loaded in {:.1}s", t0.elapsed().as_secs_f64());

    eprintln!("[e2e-dflash] loading DFlash draft…");
    let t0 = std::time::Instant::now();
    let mut draft = DFlashWeights::load_from_safetensors(
        &draft_dir, target.config.vocab_size as usize, &gpu,
    ).expect("load DFlash draft");
    eprintln!("[e2e-dflash] draft loaded in {:.1}s", t0.elapsed().as_secs_f64());

    // Override mask_token_id to match Phase 0 reference. The loader stores
    // target_vocab_size (151936) as a sentinel; Phase 0 actually uses the
    // tokenizer's add_special_tokens result (151669, a reserved row).
    draft.mask_token_id = MASK_TOKEN_ID;

    let block_size: usize = 4;
    let max_new_tokens: usize = 16;

    // Allocate session + draft scratch large enough for any of the three
    // prompts (longest is divisors at 26 tokens; 16 max_new + 4 block ≈ 46).
    let max_ctx: usize = 96;
    let mut session = DenseSession::new(&target.config, max_ctx, &gpu)
        .expect("session alloc");
    let (mut dflash_ctx, mut dflash_round) = DFlashRoundScratch::alloc(
        &draft, block_size, max_ctx, &gpu,
    ).expect("dflash scratch alloc");

    for pid in ["capital", "divisors", "fib"] {
        eprintln!("\n==== prompt: {pid} ====");

        // Fresh session per prompt (KV cache from the prior prompt must not
        // leak into this one).
        session.reset();

        let prompt_ids_i64 = load_npy_i64(&fx.join(format!("tokenize_{pid}.npy")));
        let prompt_ids: Vec<u32> = prompt_ids_i64.iter().map(|&x| x as u32).collect();
        let expected_i64 = load_npy_i64(
            &fx.join(format!("spec_generate_out_{pid}_bs4.npy"))
        );
        let expected: Vec<u32> = expected_i64.iter().map(|&x| x as u32).collect();

        eprintln!(
            "[e2e-dflash] prompt_len={}, expected_len={}",
            prompt_ids.len(), expected.len(),
        );

        let cfg = DFlashGenerateConfig {
            block_size,
            max_new_tokens,
            mask_token_id: MASK_TOKEN_ID,
            stop_token_ids: vec![EOS_TOKEN_ID],
            max_context: Some(max_ctx),
        };

        let t0 = std::time::Instant::now();
        let result = dflash_generate(
            &target, &draft, &prompt_ids, &cfg,
            &mut session, &mut dflash_ctx, &mut dflash_round, &gpu,
        ).expect("dflash_generate");
        let dt_s = t0.elapsed().as_secs_f64();

        let new_tokens = result.output_ids.len() - prompt_ids.len();
        eprintln!(
            "[e2e-dflash] {pid}: rounds={}, accepts={:?}, new={new_tokens}, \
             wallclock={dt_s:.2}s ({:.1} tok/s including verify)",
            result.rounds, result.acceptance_lengths,
            new_tokens as f64 / dt_s.max(1e-6),
        );
        eprintln!("[e2e-dflash] {pid} laiath: {:?}", result.output_ids);
        eprintln!("[e2e-dflash] {pid} ref:    {:?}", expected);

        assert_eq!(
            result.output_ids.len(), expected.len(),
            "{pid}: output length {} != expected {}",
            result.output_ids.len(), expected.len(),
        );
        for (i, (&got, &want)) in result.output_ids.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                got, want,
                "{pid}: mismatch at position {i}: laiath={got} vs pytorch={want} \
                 (full laiath={:?}, full ref={:?})",
                result.output_ids, expected,
            );
        }
        eprintln!("[e2e-dflash] {pid}: ✓ bit-exact match");
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
