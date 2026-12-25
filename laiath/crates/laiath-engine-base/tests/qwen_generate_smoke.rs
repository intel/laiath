// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen3.8-27B multi-token generation smoke test (ADR-007 Phase 4 bring-up).
//!
//! Drives the production `prefill_with_cache_qwen` + `decode_step_fast` path
//! (same entry points already verified this session in `qwen_layer_dump.rs`
//! / `qwen_verify_parity.rs`) over the pinned 64-token bring-up prompt, then
//! greedily decodes ~150-200 more tokens so a human can read the actual
//! generated text and sanity-check semantic correctness (not just first-token
//! argmax parity).
//!
//! Writes the new (non-prompt) token ids to
//! `laiath_stage8_generated_tokens.npy` inside the `LAIATH_DUMP_HIDDEN`
//! directory (int64 .npy, same format `qwen_layer_dump.rs`'s `load_npy_i64`
//! reads) — this is ADR-007 §5.2 stage 8's LAIATH-side input, consumed by
//! `laiath/tools/bringup/score_stages.py`. Also asserts a few cheap sanity
//! properties on the generated tokens (see the end of the test body).
//!
//! Heavyweight GPU test: one model load + GPU. `#[ignore]` + env vars:
//!   set LAIATH_TEST_QWEN_GGUF=C:\...\Qwen3.8-27B-Q4_K_M.gguf
//!   set LAIATH_DUMP_HIDDEN=<dump dir>\reference
//!   cargo test -p laiath-engine-base --test qwen_generate_smoke --release \
//!     --features sycl -- --nocapture --ignored

#![cfg(feature = "sycl")]

use laiath_engine_base::model::forward::int4::{
    prefill_with_cache_qwen, decode_step_fast, GpuSessionCache,
};
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_engine_base::model::generate::argmax;
use laiath_kernels::gpu::GpuDevice;
use laiath_cache::cache::Session;
use std::path::Path;

/// Qwen `<|im_end|>` — the assistant turn EOS (same constant used by
/// `qwen_verify_parity.rs`).
const QWEN_IM_END: u32 = 248046;

/// Max NEW tokens to generate beyond the prompt (steady-state decode steps).
const MAX_NEW_TOKENS: usize = 200;

fn gguf_path() -> Option<String> {
    std::env::var("LAIATH_TEST_QWEN_GGUF").ok()
}

/// Load .npy as i64 array (NumPy format v1.0/v2.0, C-contiguous, dtype '<i8').
/// Mirrors `qwen_layer_dump.rs::load_npy_i64` verbatim.
fn load_npy_i64(path: &Path) -> Vec<i64> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("Failed to read {}: {}", path.display(), e));
    assert_eq!(&data[..6], b"\x93NUMPY", "Not a .npy file: {}", path.display());
    let major = data[6];
    let header_len = if major == 1 {
        u16::from_le_bytes([data[8], data[9]]) as usize
    } else {
        u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
    };
    let header_offset = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&data[header_offset..header_offset + header_len]).unwrap();
    assert!(
        header.contains("'<i8'") || header.contains("'int64'"),
        "Expected int64 dtype, got header: {header}"
    );

    let data_start = header_offset + header_len;
    let int_data = &data[data_start..];
    assert_eq!(int_data.len() % 8, 0);

    int_data
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .collect()
}

/// Write a 1-D i64 array as a NumPy v1.0 `.npy` file (C-order, dtype '<i8').
/// Header padded to a multiple of 64 bytes total (magic+header+pad), matching
/// the NumPy convention so `numpy.load` reads it back directly.
fn save_npy_i64(path: &Path, data: &[i64]) {
    let mut header = format!(
        "{{'descr': '<i8', 'fortran_order': False, 'shape': ({},), }}",
        data.len()
    );
    // Total prefix length (10-byte fixed preamble + header + '\n') must be a
    // multiple of 64; pad the header with spaces before the trailing '\n'.
    let preamble_len = 10;
    let mut total = preamble_len + header.len() + 1;
    let pad = (64 - (total % 64)) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    total = preamble_len + header.len();
    debug_assert_eq!(total % 64, 0);

    let mut out = Vec::with_capacity(total + data.len() * 8);
    out.extend_from_slice(b"\x93NUMPY");
    out.push(1); // major version
    out.push(0); // minor version
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, &out).unwrap_or_else(|e| panic!("Failed to write {}: {}", path.display(), e));
}

/// Workspace-root-relative reference-data directory (mirrors `qwen_layer_dump.rs`).
/// Dir name is env-overridable via `LAIATH_QWEN38_REFDIR_NAME` (defaults to the
/// bf16/informational capture dir; `score_stages.py`'s gating reference is the
/// separate "realdequant" capture — see that script's module docstring) so
/// this test can still locate `prompt_token_ids.npy` when only the realdequant
/// capture has been run.
fn reference_data_dir() -> std::path::PathBuf {
    let dir_name = std::env::var("LAIATH_QWEN38_REFDIR_NAME")
        .unwrap_or_else(|_| "reference_data_qwen38".to_string());
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join("tools/bringup").join(dir_name)
}

#[test]
#[ignore] // run explicitly via --ignored; needs the GGUF env var + GPU
fn qwen_generate_smoke() {
    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_QWEN_GGUF not set — skipping");
        return;
    };

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");

    // Pinned prompt tokens (same 64-token prompt used throughout this
    // session's bring-up work).
    let prompt_path = reference_data_dir().join("prompt_token_ids.npy");
    let input_ids: Vec<u32> = load_npy_i64(&prompt_path)
        .into_iter()
        .map(|id| id as u32)
        .collect();
    eprintln!("[qwen-generate-smoke] prompt_len={}", input_ids.len());

    let layer_types = weights.layer_types.clone();
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    let prompt_len = input_ids.len();
    let max_context = prompt_len + MAX_NEW_TOKENS + 16;
    let mut session = Session::new_paged(&layer_types, n_kv, head_dim, max_context, weights.config.gdn_geometry());
    let mut cache = GpuSessionCache::from_session_standalone(&session, &weights, &gpu)
        .expect("from_session_standalone");
    if let Some(coord) = cache.coord.clone() {
        cache.allocate_paged_blocks(&coord, prompt_len).expect("alloc");
    }
    let mut computed_embeddings: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();

    let pre = prefill_with_cache_qwen(
        &weights, &input_ids, &mut session, &gpu, Some(&mut cache), Vec::new(),
        &mut computed_embeddings,
    ).expect("prefill_with_cache_qwen failed");

    let first_token = argmax(&pre.logits);
    eprintln!("[qwen-generate-smoke] first_token={first_token}");

    let mut generated: Vec<u32> = vec![first_token];
    let mut stopped_on_eos = first_token == QWEN_IM_END;

    if !stopped_on_eos {
        let mut feed = first_token;
        for step in 1..MAX_NEW_TOKENS {
            let r = decode_step_fast(
                &weights, feed, &mut session, &gpu, Some(&mut cache),
                QWEN_IM_END, /*mask_eos=*/ false, /*want_hidden=*/ false,
            ).unwrap_or_else(|e| panic!("decode_step_fast failed at step {step}: {e:?}"));
            generated.push(r.next_token);
            eprintln!("[qwen-generate-smoke] step={step} next_token={}", r.next_token);
            feed = r.next_token;
            if feed == QWEN_IM_END {
                stopped_on_eos = true;
                break;
            }
        }
    }

    eprintln!(
        "[qwen-generate-smoke] DONE: generated {} new tokens, stopped_on_eos={}",
        generated.len(), stopped_on_eos,
    );
    eprintln!("[qwen-generate-smoke] token_ids={generated:?}");

    // Sanity assertions (ADR-007 Phase 4 close-out): cheap checks that would
    // catch a badly broken decode loop even without an HF reference to diff
    // against (the actual stage 8 exact-match gate is scored out-of-process
    // by score_stages.py against capture_hf_reference_realdequant.py's
    // stage8_generated_tokens.npy).
    assert!(!generated.is_empty(), "generated no tokens");
    let vocab_size = weights.config.vocab_size as u32;
    assert!(
        generated.iter().all(|&t| t < vocab_size),
        "generated token id >= vocab_size ({vocab_size}): {generated:?}"
    );
    if generated.len() > 1 {
        assert!(
            generated.iter().any(|&t| t != generated[0]),
            "all generated tokens are identical (degenerate decode): {generated:?}"
        );
    }

    let dump_dir = std::env::var("LAIATH_DUMP_HIDDEN")
        .expect("LAIATH_DUMP_HIDDEN must be set to an output directory for this test to be useful");
    std::fs::create_dir_all(&dump_dir).ok();
    let out_path = Path::new(&dump_dir).join("laiath_stage8_generated_tokens.npy");
    let generated_i64: Vec<i64> = generated.iter().map(|&t| t as i64).collect();
    save_npy_i64(&out_path, &generated_i64);
    eprintln!("[qwen-generate-smoke] wrote {}", out_path.display());
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
