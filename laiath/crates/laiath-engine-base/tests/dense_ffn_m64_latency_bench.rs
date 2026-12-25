// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Manual perf tool — short-decode A/B latency comparison for ADR-007
//! Phase 5 LAIATH_DENSE_FFN_M64. `#[ignore]`d GPU integration tool, run
//! manually (not part of automated CI). Times `decode_step_fast` (m=1)
//! over N tokens for whichever arm is set via
//! env var, after a short warm-up prefill + a few discarded warm-up decode
//! steps (JIT/cache warm-up).
//!
//!   set LAIATH_TEST_QWEN38_GGUF=<path>
//!   set LAIATH_DENSE_FFN_M64=0|a  (opt-out: unset/anything but "0" enables;
//!     "0" disables. Variant B was removed — only these two arms exist)
//!   cargo test -p laiath-engine-base --test dense_ffn_m64_latency_bench \
//!     --features sycl --release -- --nocapture --ignored

#![cfg(feature = "sycl")]

use laiath_engine_base::model::forward::int4::{
    prefill_with_cache_qwen, decode_step_fast, GpuSessionCache,
};
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_engine_base::model::generate::argmax;
use laiath_kernels::gpu::GpuDevice;
use laiath_cache::cache::Session;

fn gguf_path() -> Option<String> {
    std::env::var("LAIATH_TEST_QWEN38_GGUF").ok()
}

const QWEN_IM_END: u32 = 248046;

#[test]
#[ignore]
fn bench_decode_latency() {
    let Some(path) = gguf_path() else {
        eprintln!("LAIATH_TEST_QWEN38_GGUF not set — skipping");
        return;
    };
    // Opt-out polarity (ADR-007 Phase 5): unset defaults to enabled ("a"),
    // only an explicit "0" disables.
    let arm = std::env::var("LAIATH_DENSE_FFN_M64").unwrap_or_else(|_| "a".to_string());
    let n_warmup: usize = 5;
    let n_measure: usize = 30;

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let layer_types = weights.layer_types.clone();
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;

    let prompt: Vec<u32> = (0..64u32).map(|i| (i * 37 + 101) % 60000 + 100).collect();
    let prompt_len = prompt.len();
    let max_context = prompt_len + n_warmup + n_measure + 16;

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
    let mut feed = argmax(&pre.logits);

    // Warm-up (JIT / cache warm-up, discarded).
    for _ in 0..n_warmup {
        let r = decode_step_fast(
            &weights, feed, &mut sess, &gpu, Some(&mut cache),
            QWEN_IM_END, /*mask_eos=*/ false, /*want_hidden=*/ false,
        ).expect("decode_step_fast warmup");
        feed = r.next_token;
    }

    // Measured.
    let mut latencies_ms: Vec<f64> = Vec::with_capacity(n_measure);
    for _ in 0..n_measure {
        let t0 = std::time::Instant::now();
        let r = decode_step_fast(
            &weights, feed, &mut sess, &gpu, Some(&mut cache),
            QWEN_IM_END, /*mask_eos=*/ false, /*want_hidden=*/ false,
        ).expect("decode_step_fast");
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        latencies_ms.push(dt);
        feed = r.next_token;
    }

    let sum: f64 = latencies_ms.iter().sum();
    let mean = sum / latencies_ms.len() as f64;
    let mut sorted = latencies_ms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = sorted[sorted.len() / 2];
    let min = sorted[0];
    let max = sorted[sorted.len() - 1];
    let tok_per_s = 1000.0 / mean;

    eprintln!(
        "[latency-bench] arm={arm} n={n_measure} mean_ms={mean:.3} median_ms={median:.3} \
         min_ms={min:.3} max_ms={max:.3} tok_per_s={tok_per_s:.3}"
    );
    eprintln!("[latency-bench] arm={arm} raw_ms={latencies_ms:?}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
