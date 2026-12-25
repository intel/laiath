// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Crash-repro test for chunked Gemma 4 prefill at >2k tokens.
//!
//! Goal: drive `prefill_with_cache_gemma4` (chunk 0) + `prefill_from_pos_gemma4`
//! (chunk N>0) on a synthetic 3.2k token stream, with stage-by-stage trace
//! enabled, so we can pinpoint where the chunked path silently dies.
//!
//! Doesn't validate output correctness — just that the calls return Ok and
//! the server doesn't deadlock/page-fault. Token IDs are arbitrary.
//!
//! Run:
//!   set LAIATH_TEST_GEMMA4_GGUF=C:\...\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
//!   set LAIATH_GEMMA4_MOE_TRACE=1
//!   set LAIATH_VERBOSE=1
//!   cargo test -p laiath-engine-base --test gemma4_chunked_repro --release \
//!     --features sycl -- --nocapture --ignored

#![cfg(feature = "sycl")]

use laiath_engine_base::model::forward::int4::{
    prefill_with_cache_gemma4, prefill_from_pos_gemma4, GpuSessionCache,
};
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;
use laiath_cache::cache::Session;

fn gguf_path() -> Option<String> {
    std::env::var("LAIATH_TEST_GEMMA4_GGUF").ok()
}

#[test]
#[ignore]  // run explicitly via --ignored; needs the GGUF env var
fn gemma4_chunked_3k_crash_repro() {
    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_GEMMA4_GGUF not set — skipping");
        return;
    };

    let prompt_len: usize = std::env::var("LAIATH_REPRO_LEN")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(3148);
    let chunk_size: usize = std::env::var("LAIATH_REPRO_CHUNK")
        .ok().and_then(|s| s.parse().ok()).unwrap_or(2048);

    // Synthetic token sequence — values don't matter for crash repro, just
    // need to be in the vocab range. Use a deterministic pattern.
    let prompt_ids: Vec<u32> = (0..prompt_len).map(|i| (i % 10000) as u32 + 100).collect();
    eprintln!("[repro] prompt_len={prompt_len} chunk_size={chunk_size}");

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    // Use `load` (eager all-layers) — it's the ONLY path that handles Gemma 4
    // fused gate+up correctly via `convert_layers_q8_to_soa`'s special case.
    // The `load_global + load_layer` path calls `convert_layer_soa` per layer,
    // which uses `intermediate=704` for the fused tensor and fails the size
    // assertion at nrows=2*704=1408.
    eprintln!("[repro] loading all layers eagerly...");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    eprintln!("[repro] running SOA convert...");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");

    let layer_types = weights.layer_types.clone();
    let max_context = (prompt_len + 64).max(2048);
    let mut session = Session::new_paged(&layer_types, 8, 256, max_context, weights.config.gdn_geometry());
    let mut cache = GpuSessionCache::from_session_standalone(&session, &weights, &gpu)
        .expect("from_session_standalone");

    let n_chunks = prompt_len.div_ceil(chunk_size);
    eprintln!("[repro] will run {n_chunks} chunks");
    let t_start = std::time::Instant::now();
    for chunk_idx in 0..n_chunks {
        let lo = chunk_idx * chunk_size;
        let hi = (lo + chunk_size).min(prompt_len);
        let chunk = &prompt_ids[lo..hi];
        let t = std::time::Instant::now();
        eprintln!("[repro] >>> chunk {chunk_idx}/{n_chunks} {lo}..{hi} (len={})",
            hi - lo);
        if chunk_idx == 0 {
            prefill_with_cache_gemma4(
                &weights, chunk, &mut session, &gpu, Some(&mut cache),
            ).expect("chunk 0 failed");
        } else {
            prefill_from_pos_gemma4(
                &weights, chunk, &mut session, &gpu, Some(&mut cache),
                /*start_pos=*/ lo,
            ).expect("chunk N>0 failed");
        };
        eprintln!("[repro] <<< chunk {chunk_idx} done in {:.2}s, session.pos={}",
            t.elapsed().as_secs_f32(), session.pos);
    }
    eprintln!("[repro] all {n_chunks} chunks done in {:.1}s — no crash",
        t_start.elapsed().as_secs_f32());
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
