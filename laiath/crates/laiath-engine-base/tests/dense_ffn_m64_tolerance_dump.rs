// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Permanent GPU integration test — off-vs-a parity check for ADR-007 Phase 5
//! LAIATH_DENSE_FFN_M64. Dumps `fast_batched_verify_qwen`'s post-output_norm
//! hidden states (want_hidden=true) for a fixed prompt/verify-token sequence
//! under each arm and asserts the two are near-identical (cosine similarity
//! >= 0.99, the same tolerance gate as ADR-007 §5.2 stage 6).
//!
//! `dense_ffn_m64_enabled()` (dense_mlp.rs) reads `LAIATH_DENSE_FFN_M64`
//! through a `OnceLock` cached once per process, so the two arms cannot be
//! compared by flipping the env var mid-process. Instead the parent test
//! re-execs this same test binary as a child process once per arm (each
//! child does its own fresh `GpuDevice::init()`), and only the parent
//! compares the two dumps.
//!
//! `verify_tokens` (the greedy-decode continuation fed to
//! `fast_batched_verify_qwen`) is derived via `decode_step_fast`, which
//! itself takes the arm-gated fast path — so deriving it independently
//! inside each arm's child could feed the two arms different token
//! sequences if a last-bit argmax flip occurred. The parent avoids this by
//! deriving `verify_tokens` exactly once, in a dedicated reference child
//! forced to the scalar arm (`LAIATH_DENSE_FFN_M64=0` — the switch is
//! opt-out, so the literal string `off` would ENABLE the fast path), and
//! passing the fixed result to both comparison children via
//! `LAIATH_TEST_DFM64_VERIFY_TOKENS`.
//!
//!   set LAIATH_TEST_QWEN38_GGUF=<path>
//!   cargo test -p laiath-engine-base --test dense_ffn_m64_tolerance_dump \
//!     --features sycl -- --ignored --exact dense_ffn_m64_parity_off_vs_a --nocapture
//!
//! Manual-only by design: requires a real Qwen3.8-27B GGUF on disk and a
//! GPU, so it is not registered in the CI case catalog and no CI
//! profile runs it automatically.

#![cfg(feature = "sycl")]

use laiath_engine_base::model::forward::int4::{
    prefill_with_cache_qwen, decode_step_fast, fast_batched_verify_qwen, GpuSessionCache,
};
use laiath_engine_base::model::gdn_pertok_pool::GdnPertokPool;
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_engine_base::model::generate::argmax;
use laiath_kernels::gpu::GpuDevice;
use laiath_cache::cache::Session;

fn gguf_path() -> Option<String> {
    std::env::var("LAIATH_TEST_QWEN38_GGUF").ok()
}

const QWEN_IM_END: u32 = 248046;

/// Derives the fixed 40-token prompt + a GGUF-loaded `ModelWeights`, shared
/// by both child modes below.
fn load_and_prompt(path: &str, gpu: &GpuDevice) -> (ModelWeights, Vec<u32>) {
    let gguf = GgufFile::open(path).expect("open");
    let mut weights = ModelWeights::load(&gguf, gpu).expect("load");
    weights.convert_layers_q8_to_soa(gpu).expect("convert_layers_q8_to_soa");
    // Fixed deterministic prompt (40 tokens).
    let prompt: Vec<u32> = (0..40u32).map(|i| (i * 37 + 101) % 60000 + 100).collect();
    (weights, prompt)
}

/// Reference-token-mode body. Runs when `LAIATH_TEST_DFM64_TOKENS_OUT` is
/// set (the parent spawns this once, under a forced `arm=off`, before
/// spawning the two comparison children) — derives `verify_tokens` via
/// `decode_step_fast` and writes them as a comma-separated decimal list.
#[test]
#[ignore]
fn _dfm64_tokens_child() {
    let Some(out_path) = std::env::var("LAIATH_TEST_DFM64_TOKENS_OUT").ok() else {
        return;
    };
    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_QWEN38_GGUF not set — skipping");
        return;
    };
    let m: usize = 4;

    let gpu = GpuDevice::init().expect("GPU init");
    let (weights, prompt) = load_and_prompt(&path, &gpu);
    let layer_types = weights.layer_types.clone();
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    let prompt_len = prompt.len();
    let max_context = prompt_len + m + 16;

    let mut sess = Session::new_paged(&layer_types, n_kv, head_dim, max_context, weights.config.gdn_geometry());
    let mut cache = GpuSessionCache::from_session_standalone(&sess, &weights, &gpu).expect("cache");
    if let Some(coord) = cache.coord.clone() {
        cache.allocate_paged_blocks(&coord, prompt_len).expect("alloc");
    }
    let mut computed_embeddings: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
    let pre = prefill_with_cache_qwen(
        &weights, &prompt, &mut sess, &gpu, Some(&mut cache), Vec::new(),
        &mut computed_embeddings,
    ).expect("prefill");
    let first_pred = argmax(&pre.logits);

    let mut sess2 = Session::new_paged(&layer_types, n_kv, head_dim, max_context, weights.config.gdn_geometry());
    let mut cache2 = GpuSessionCache::from_session_standalone(&sess2, &weights, &gpu).expect("cache2");
    if let Some(coord) = cache2.coord.clone() {
        cache2.allocate_paged_blocks(&coord, prompt_len).expect("alloc2");
    }
    let mut computed_embeddings2: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
    prefill_with_cache_qwen(
        &weights, &prompt, &mut sess2, &gpu, Some(&mut cache2), Vec::new(),
        &mut computed_embeddings2,
    ).expect("prefill2");
    let mut verify_tokens = Vec::with_capacity(m);
    let mut feed = first_pred;
    for _ in 0..m {
        verify_tokens.push(feed);
        let r = decode_step_fast(
            &weights, feed, &mut sess2, &gpu, Some(&mut cache2),
            QWEN_IM_END, /*mask_eos=*/ false, /*want_hidden=*/ false,
        ).expect("decode_step_fast");
        feed = r.next_token;
    }
    eprintln!("[tol-tokens] verify_tokens={verify_tokens:?}");

    let text = verify_tokens.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
    std::fs::write(&out_path, text).expect("write tokens");
}

/// Child-mode dump body. Only runs when `LAIATH_TEST_DFM64_CHILD_OUT` is set
/// (the parent test sets it before re-exec'ing this binary); otherwise a
/// no-op skip so normal bulk `--ignored` runs of this file don't trigger it.
/// `verify_tokens` come from `LAIATH_TEST_DFM64_VERIFY_TOKENS` (comma-
/// separated decimal, set by the parent from the reference-token child) so
/// both arms dump under the identical token sequence.
#[test]
#[ignore]
fn _dfm64_dump_child() {
    let Some(out_path) = std::env::var("LAIATH_TEST_DFM64_CHILD_OUT").ok() else {
        return;
    };
    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_QWEN38_GGUF not set — skipping");
        return;
    };
    // Opt-out polarity (ADR-007 Phase 5): unset defaults to enabled ("a"),
    // only an explicit "0" disables.
    let arm = std::env::var("LAIATH_DENSE_FFN_M64").unwrap_or_else(|_| "a".to_string());
    let verify_tokens: Vec<u32> = std::env::var("LAIATH_TEST_DFM64_VERIFY_TOKENS")
        .expect("LAIATH_TEST_DFM64_VERIFY_TOKENS must be set by the parent test")
        .split(',')
        .map(|s| s.parse().expect("parse verify token"))
        .collect();
    let m = verify_tokens.len();

    let gpu = GpuDevice::init().expect("GPU init");
    let (weights, prompt) = load_and_prompt(&path, &gpu);
    let layer_types = weights.layer_types.clone();
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    let prompt_len = prompt.len();
    let max_context = prompt_len + m + 16;
    eprintln!("[tol-dump] arm={arm} verify_tokens={verify_tokens:?}");

    // Fresh prefill for the actual verify call under test.
    let mut sess3 = Session::new_paged(&layer_types, n_kv, head_dim, max_context, weights.config.gdn_geometry());
    let mut cache3 = GpuSessionCache::from_session_standalone(&sess3, &weights, &gpu).expect("cache3");
    if let Some(coord) = cache3.coord.clone() {
        cache3.allocate_paged_blocks(&coord, prompt_len).expect("alloc3");
    }
    let mut computed_embeddings3: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
    prefill_with_cache_qwen(
        &weights, &prompt, &mut sess3, &gpu, Some(&mut cache3), Vec::new(),
        &mut computed_embeddings3,
    ).expect("prefill3");

    let mut pool3 = GdnPertokPool::new(1);
    let res = fast_batched_verify_qwen(
        &weights, &verify_tokens, &mut sess3, &gpu, &mut cache3, &mut pool3, 0,
        QWEN_IM_END, /*mask_eos=*/ false, /*want_hidden=*/ true,
    ).expect("fast_batched_verify_qwen");
    eprintln!("[tol-dump] arm={arm} next_tokens={:?}", res.next_tokens);

    let hidden = res.hidden_states.expect("want_hidden=true must populate hidden_states");
    let hidden_size = weights.hidden_size;
    let mut flat: Vec<f32> = Vec::with_capacity(hidden.len() * hidden_size);
    for row in &hidden {
        assert_eq!(row.len(), hidden_size);
        flat.extend_from_slice(row);
    }
    let bytes: Vec<u8> = flat.iter().flat_map(|f| f.to_le_bytes()).collect();
    std::fs::write(&out_path, &bytes).expect("write dump");
    eprintln!("[tol-dump] arm={arm} wrote {} floats ({} positions x {hidden_size}) to {out_path}",
        flat.len(), hidden.len());
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn read_f32_dump(path: &std::path::Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read dump");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Parent test: spawns `_dfm64_dump_child` once for arm `off` and once for
/// arm `a`, then asserts the two dumped hidden-state vectors are near-
/// identical. Must NOT call `GpuDevice::init()` itself — only the children do.
#[test]
#[ignore]
fn dense_ffn_m64_parity_off_vs_a() {
    let Some(gguf) = gguf_path() else {
        eprintln!("LAIATH_TEST_QWEN38_GGUF not set — skipping");
        return;
    };

    let exe = std::env::current_exe().expect("current_exe");
    let tmp_off = std::env::temp_dir().join("laiath_dfm64_parity_off.bin");
    let tmp_a = std::env::temp_dir().join("laiath_dfm64_parity_a.bin");
    let tmp_tokens = std::env::temp_dir().join("laiath_dfm64_parity_tokens.txt");
    // Remove any stale dump/tokens left behind by a prior panicked/killed
    // run — otherwise a crashed child could make this pass by silently
    // comparing an old file against itself.
    std::fs::remove_file(&tmp_off).ok();
    std::fs::remove_file(&tmp_a).ok();
    std::fs::remove_file(&tmp_tokens).ok();

    // Derive verify_tokens exactly once, under a forced reference arm, so
    // both comparison children dump under the identical token sequence
    // (decode_step_fast itself takes the arm-gated fast path, so deriving
    // tokens independently per arm could diverge on a last-bit argmax flip).
    let status = std::process::Command::new(&exe)
        .args(["--ignored", "--exact", "_dfm64_tokens_child", "--nocapture"])
        .env("LAIATH_TEST_QWEN38_GGUF", &gguf)
        .env("LAIATH_DENSE_FFN_M64", "0")
        .env("LAIATH_TEST_DFM64_TOKENS_OUT", &tmp_tokens)
        .status()
        .expect("spawn tokens child");
    assert!(status.success(), "reference tokens child failed: {status:?}");
    let verify_tokens = std::fs::read_to_string(&tmp_tokens).expect("read tokens");
    std::fs::remove_file(&tmp_tokens).ok();

    // ADR-007 Phase 5 flipped LAIATH_DENSE_FFN_M64 to opt-out: "0" disables
    // (the "off" arm), any other value (including "a") enables.
    for (arm, env_val, out_path) in [("off", "0", &tmp_off), ("a", "a", &tmp_a)] {
        let status = std::process::Command::new(&exe)
            .args(["--ignored", "--exact", "_dfm64_dump_child", "--nocapture"])
            .env("LAIATH_TEST_QWEN38_GGUF", &gguf)
            .env("LAIATH_DENSE_FFN_M64", env_val)
            .env("LAIATH_TEST_DFM64_CHILD_OUT", out_path)
            .env("LAIATH_TEST_DFM64_VERIFY_TOKENS", &verify_tokens)
            .status()
            .expect("spawn child");
        assert!(status.success(), "child dump for arm={arm} failed: {status:?}");
    }

    let hidden_off = read_f32_dump(&tmp_off);
    let hidden_a = read_f32_dump(&tmp_a);
    let cos = cosine_similarity(&hidden_off, &hidden_a);
    eprintln!("[parity] cosine_similarity(off, a) = {cos:.6}");

    std::fs::remove_file(&tmp_off).ok();
    std::fs::remove_file(&tmp_a).ok();

    assert!(cos >= 0.99, "off vs a parity failed: cosine_similarity={cos:.6} < 0.99");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
