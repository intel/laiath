// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! r2r investigation: cold prefill AR path at ~8K context, temperature=0
//! (greedy argmax). Runs `prefill_with_cache` / `decode_step_fast` with a
//! `GpuSessionCache::from_session(...)` (the flat, per-session-owned-buffer
//! cache — what state.rs's own fallback path builds whenever the
//! server-wide paged backend isn't available) 5x with a fresh Session each
//! time, and compares the generated token ids bit-exact across runs. This
//! is NOT the legacy `generate_cached`/D↔H-fallback path (which only fires
//! when `gpu_cache` is `None` entirely and routes decode attention through
//! a separate, unmaintained kernel, `laiath_gqa_attention`, that real
//! traffic never exercises — see issue #909); `from_session` still
//! dispatches decode through the modern `fa_decode_sdp_with_paging` kernel.
//!
//! Uses LAIATH_TEST_GGUF env var to select the model (defaults to Qwen3.6
//! Q4_K_M canonical path — GGUF weights aren't repo assets, so this must
//! stay overridable/machine-local). Prompt text is loaded from the
//! repo-committed WL-05 summary-quality fixture
//! (`workloads/prompts/prefill-determinism-8k.json`, request id
//! "summary-quality") — no external/local fixture files. The user message
//! is truncated *before* chat-templating (to a fixed user-content token
//! budget, then decoded back to text) so the templated prompt keeps its
//! closing structure and assistant-turn generation-prompt tokens intact —
//! truncating the already-templated id vector instead would cut off
//! mid-document with no generation-prompt marker, which isn't a
//! well-formed prompt and produces degenerate completions unrelated to
//! whatever this test is actually checking.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/2026.1/bin:$PATH"
//!   cargo test -p laiath-core --features sycl --test prefill_determinism_8k_test \
//!     --release -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_core::model::gguf::GgufFile;
use laiath_core::model::tokenizer::{Tokenizer, ChatMessage};
use laiath_core::model::weights::ModelWeights;
use laiath_core::model::generate::argmax;
use laiath_core::model::forward::int4::{prefill_with_cache, decode_step_fast, GpuSessionCache};
use laiath_core::model::shared_kv_backing::SharedKvBacking;
use laiath_core::model::gdn_state_pool::GdnStatePool;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::backend::KvCacheBackend;
use laiath_cache::memory::BlockPool;
use laiath_cache::shared_block_pool::SharedBlockPool;
use laiath_cache::radix::RadixTree;
use std::sync::{Arc, Mutex};
use laiath_core::cache::Session;
use laiath_kernels::gpu::GpuDevice;

fn gguf_path() -> String {
    std::env::var("LAIATH_TEST_GGUF").unwrap_or_else(|_| {
        laiath_test_meta::model_path_str("Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
    })
}

/// Repo-relative path to the WL-05 fixture (workspace root / workloads / ...).
const WL05_FIXTURE_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../workloads/prompts/prefill-determinism-8k.json"
);

/// Target token budget for the user document content alone (pre-template).
/// Chosen so the final templated prompt (system + truncated user +
/// generation-prompt) lands at ~8.1K tokens, matching the ~8K-context
/// repro window this test targets. The exact final count is logged, not
/// asserted — determinism is what's under test, not a specific length.
const USER_CONTENT_TOKEN_BUDGET: usize = 8100;

const MAX_NEW_TOKENS: usize = 128;
const PAGE_SIZE: usize = 64;

/// Load the WL-05 "summary-quality" system/user messages from the
/// repo-committed fixture (no local/external files).
fn wl05_messages() -> (String, String) {
    let raw = std::fs::read_to_string(WL05_FIXTURE_PATH)
        .unwrap_or_else(|e| panic!("read WL-05 fixture {WL05_FIXTURE_PATH}: {e}"));
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("parse WL-05 fixture JSON");
    let req = doc["requests"]
        .as_array()
        .expect("fixture requests array")
        .iter()
        .find(|r| r["id"] == "summary-quality")
        .expect("summary-quality request in WL-05 fixture");
    let messages = req["messages"].as_array().expect("messages array");
    let system = messages[0]["content"].as_str().expect("system content").to_string();
    let user = messages[1]["content"].as_str().expect("user content").to_string();
    (system, user)
}

/// Truncate `text` to at most `budget` tokens, returning valid text (decode
/// of a valid token-id prefix is always valid UTF-8) — used to shrink the
/// user document BEFORE chat-templating, so the template's closing
/// structure and generation-prompt tokens are never cut off.
fn truncate_to_token_budget(tokenizer: &Tokenizer, text: &str, budget: usize) -> String {
    let ids = tokenizer.encode(text);
    if ids.len() <= budget {
        return text.to_string();
    }
    tokenizer.decode(&ids[..budget])
}

/// Cold prefill + AR decode loop through the PRODUCTION paged path: builds
/// a fresh `BlockPool` / `SharedKvBacking` / `KVCacheCoordinator` (mirrors
/// what `EngineState::from_config` does once at server startup — done here
/// per-run for full isolation) and drives `prefill_with_cache` +
/// `decode_step_fast` with `Some(&mut gpu_cache)`, exactly like a real
/// request. No radix, no MTP — mirrors the `laiath-bench --paged` cold
/// (non-radix) reference path in `crates/laiath-bench/src/int4_pure.rs`.
fn run_paged_ar(
    weights: &ModelWeights,
    tokenizer: &Tokenizer,
    prompt_ids: &[u32],
    gpu: &GpuDevice,
) -> anyhow::Result<Vec<u32>> {
    let max_ctx = prompt_ids.len() + MAX_NEW_TOKENS + 64;

    let kv_stride = weights.n_kv_heads * weights.head_dim;
    let num_fa_layers = weights.layer_types.iter()
        .filter(|t| matches!(t, laiath_core::model::weights::LayerType::FullAttention))
        .count();
    let total_blocks = max_ctx.div_ceil(PAGE_SIZE) + 8;

    let block_pool = BlockPool::with_blocks(total_blocks, kv_stride * PAGE_SIZE * 2, PAGE_SIZE);
    let fa_descriptor = Arc::new(SharedBlockPool::new(
        0xFA_00, num_fa_layers, total_blocks, PAGE_SIZE, kv_stride,
    ));
    let radix_tree = Arc::new(RadixTree::new());
    let backend = KvCacheBackend::new(fa_descriptor, None, radix_tree);
    let coord = KVCacheCoordinator::new(block_pool, weights.layer_types.clone()).with_backend(backend);
    let coord_arc = Arc::new(Mutex::new(coord));
    let backing = Arc::new(SharedKvBacking::alloc(gpu, num_fa_layers, total_blocks, PAGE_SIZE, kv_stride)?);
    let gdn_pool = Arc::new(GdnStatePool::new(gpu, weights, 8)?);

    let mut session = Session::new(&weights.layer_types, weights.n_kv_heads, weights.head_dim, max_ctx, weights.config.gdn_geometry());
    let mut gpu_cache = {
        let guard = coord_arc.lock().map_err(|_| anyhow::anyhow!("coord mutex poisoned"))?;
        let backend = guard.backend().ok_or_else(|| anyhow::anyhow!("no backend"))?;
        GpuSessionCache::from_session_with_paged(
            &session, weights, gpu, backend,
            Some(gdn_pool), Some(backing), None, None, None,
            coord_arc.clone(),
        )?
    };
    gpu_cache.allocate_paged_blocks(&coord_arc, prompt_ids.len())?;

    let prefill_result = prefill_with_cache(weights, prompt_ids, &mut session, gpu, Some(&mut gpu_cache), Vec::new(), &mut Vec::new())?;
    let first_token = argmax(&prefill_result.logits);
    let mut generated = vec![first_token];
    if first_token == tokenizer.eos_token_id {
        return Ok(generated);
    }

    for _ in 1..MAX_NEW_TOKENS {
        let last_token = *generated.last().unwrap();
        gpu_cache.ensure_paged_block_capacity(&coord_arc, session.pos)?;
        let result = decode_step_fast(
            weights, last_token, &mut session, gpu, Some(&mut gpu_cache),
            tokenizer.eos_token_id, false, false,
        )?;
        generated.push(result.next_token);
        if result.next_token == tokenizer.eos_token_id {
            break;
        }
    }
    Ok(generated)
}

#[laiath_test_macros::laiath_test(
    wl="WL-05", suite="CI", tier="T3", status="active", needs_gpu="inference",
    model="qwen3.6", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn ar_cold_prefill_8k_is_deterministic() {
    // Mirror laiath-api's main() perf-default promotion (PR#560 suite —
    // crates/laiath-api/src/bin/laiath-api.rs:219-240): every real server
    // process runs with these 4 fast-path kernel switches ON unless the
    // caller pins them off. This in-process test binary never runs that
    // main(), so without replicating it here the test exercises the OFF-path
    // kernels while production always runs the ON-path ones — a genuine,
    // deterministic behavioral difference (confirmed via control-flow: all
    // 4 gates default OFF when unset), not a nondeterminism or KV/GDN bug.
    // Must be set before ModelWeights::load — LAIATH_GDN_AB_FUSED is read at
    // weight-load time (weights.rs:3568), the others are cached on first
    // kernel dispatch.
    for key in [
        "LAIATH_SDP_BF16IO",
        "LAIATH_DPAS_GGEMV",
        "LAIATH_GDN_AB_FUSED",
        "LAIATH_SKIP_ROUNDTRIP",
    ] {
        if std::env::var(key).is_err() {
            unsafe { std::env::set_var(key, "1"); }
        }
    }

    let gguf = GgufFile::open(&gguf_path()).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    println!("Device: {}", gpu.device_name());
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    // EngineState::from_config always chases load() with this (lib.rs:496-501)
    // — it populates the per-layer Q4_K/Q5_K SOA views (e.g. gate_exps_q4k_soa)
    // that the MoE "Option A" kquant kernel needs. Without it, every MoE layer
    // silently falls back to the slower "per-token fused" kernel
    // ("[LAIATH] kquant MoE Option A fell through: ... no gate SOA"), which is
    // what a real server request never does — this is what actually produced
    // this test's degenerate output, not a production bug.
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");

    let (system_text, user_text_full) = wl05_messages();
    let user_text = truncate_to_token_budget(&tokenizer, &user_text_full, USER_CONTENT_TOKEN_BUDGET);

    let messages = vec![
        ChatMessage::system(&system_text),
        ChatMessage::user(&user_text),
    ];
    // add_generation_prompt=true: the templated prompt keeps its proper
    // assistant-turn opener, since truncation already happened on the raw
    // user text above, not on the templated id vector.
    let prompt_ids = tokenizer.apply_chat_template(&messages, /*add_generation_prompt=*/true, Some(/*enable_thinking=*/false));
    println!("Prompt: {} tokens (user content truncated to {USER_CONTENT_TOKEN_BUDGET} tokens)", prompt_ids.len());

    let mut runs: Vec<Vec<u32>> = Vec::new();
    for run in 0..5 {
        let generated = run_paged_ar(&weights, &tokenizer, &prompt_ids, &gpu).expect("run_paged_ar");
        println!("run {run}: {} tokens generated", generated.len());
        println!("run {run} text: {:?}", tokenizer.decode(&generated));
        runs.push(generated);
    }

    let baseline = &runs[0];
    let mut any_mismatch = false;
    for (i, run) in runs.iter().enumerate().skip(1) {
        let n = baseline.len().min(run.len());
        let mut first_divergence: Option<usize> = None;
        for pos in 0..n {
            if baseline[pos] != run[pos] {
                first_divergence = Some(pos);
                break;
            }
        }
        if first_divergence.is_some() || baseline.len() != run.len() {
            any_mismatch = true;
            println!(
                "run {i} DIVERGES from run 0: first_divergence_token_idx={:?}, len0={} len{}={}",
                first_divergence, baseline.len(), i, run.len()
            );
        } else {
            println!("run {i} matches run 0 bit-exact ({} tokens)", run.len());
        }
    }

    assert!(
        !any_mismatch,
        "r2r divergence reproduced: cold-prefill AR greedy decode at ~8K context produced \
         different token sequences across 5 runs at temperature=0 (see stdout for per-run \
         divergence points and decoded text)"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
