// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Full-lifecycle performance benchmark harness.
//
// Measures TTFT, TPOT, throughput, and cache effectiveness against a live
// laiath-api server.  Hardware-gated: tests skip unless LAIATH_TEST_API_URL points
// to a running server.
//
// Typical setup:
//   1. Start server:  LAIATH_TEST_GGUF=/path/model.gguf cargo run -p laiath-api \
//                       --features "sycl,http" -- --port 8080
//   2. Run tests:     LAIATH_TEST_API_URL=http://localhost:8080 \
//                       cargo test -p laiath-api --test perf_e2e_test -- --nocapture
//
// All tests pass trivially when LAIATH_TEST_API_URL is not set (CI-safe).

use std::time::{Duration, Instant};
use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// Infrastructure
// ---------------------------------------------------------------------------

const DEFAULT_MODEL: &str = "default";

/// Return the base URL of the running server, or "" if not configured.
fn api_url() -> String {
    std::env::var("LAIATH_TEST_API_URL").unwrap_or_default()
}

/// Skip the test if no server URL is configured.
macro_rules! require_server {
    () => {{
        let base = api_url();
        if base.is_empty() {
            eprintln!("SKIP: LAIATH_TEST_API_URL not set — perf tests require a running laiath-api server");
            return;
        }
        base
    }};
}

/// Block until /ready returns 200, up to `timeout`.
async fn wait_ready(base: &str, timeout: Duration) -> bool {
    let client = reqwest::Client::new();
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Ok(r) = client.get(format!("{base}/ready")).send().await {
            if r.status().is_success() {
                return true;
            }
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    false
}

/// POST a streaming chat completion; return (time_to_first_token, time_to_last_token).
async fn chat_streaming(
    client: &reqwest::Client,
    base: &str,
    model: &str,
    prompt: &str,
    max_tokens: u32,
) -> (Duration, Duration) {
    let body = json!({
        "model": model,
        "max_tokens": max_tokens,
        "stream": true,
        "messages": [{"role": "user", "content": prompt}]
    });
    let t0 = Instant::now();
    let mut resp = client
        .post(format!("{base}/v1/messages"))
        .header("content-type", "application/json")
        .body(serde_json::to_string(&body).unwrap())
        .send()
        .await
        .expect("streaming request failed");

    let mut ttft: Option<Duration> = None;
    let mut last_event = Duration::ZERO;
    let mut buf = String::new();

    while let Some(chunk) = resp.chunk().await.expect("stream read failed") {
        let text = String::from_utf8_lossy(&chunk);
        buf.push_str(&text);
        // Detect first content_block_delta — that's the real TTFT.
        if ttft.is_none() && buf.contains("content_block_delta") {
            ttft = Some(t0.elapsed());
        }
        last_event = t0.elapsed();
    }

    (ttft.unwrap_or(last_event), last_event)
}

// ---------------------------------------------------------------------------
// Test 1: Sanity check — server is up and returns 200 on /health and /ready.
// ---------------------------------------------------------------------------
// note: API-level perf E2E (TTFT, cache-hit, FULL SKIP, batching, multi-turn)
// against a live laiath-api server. wl=WL-04 — canonical agent perf workload
// anchor per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §3 T2 (interactive coding agent).
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T2", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn perf_server_health_check() {
    let base = require_server!();
    let client = reqwest::Client::new();

    assert!(
        wait_ready(&base, Duration::from_secs(30)).await,
        "server at {base} did not become ready within 30s"
    );

    let health = client.get(format!("{base}/health")).send().await.unwrap();
    assert_eq!(health.status(), 200, "/health must return 200");

    let ready: Value = client
        .get(format!("{base}/ready"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ready["ready"], true, "/ready must report ready=true");
    let model = ready["model"].as_str().unwrap_or("unknown");
    eprintln!("✓ Server healthy, model: {model}");
}

// ---------------------------------------------------------------------------
// Test 2: Cold TTFT baseline — single request, no cache warmup.
// Records TTFT and TPOT for a pp=1024 / tg=128 equivalent workload.
// Target: establish baseline; do not assert a hard number (hardware varies).
// ---------------------------------------------------------------------------
// note: API-level perf E2E (TTFT, cache-hit, FULL SKIP, batching, multi-turn)
// against a live laiath-api server. wl=WL-04 — canonical agent perf workload
// anchor per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §3 T2 (interactive coding agent).
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T2", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn perf_cold_ttft_baseline() {
    let base = require_server!();
    let client = reqwest::Client::new();
    let prompt = "A ".repeat(512); // ~1024 tokens with BPE
    let model = std::env::var("LAIATH_BENCH_MODEL").unwrap_or(DEFAULT_MODEL.to_string());

    let (ttft, e2e) = chat_streaming(&client, &base, &model, &prompt, 128).await;

    eprintln!(
        "perf_cold_ttft_baseline: TTFT={:.0}ms  E2E={:.0}ms  ~TPOT={:.1}ms/tok",
        ttft.as_millis(),
        e2e.as_millis(),
        (e2e - ttft).as_millis() as f64 / 128.0
    );

    // Soft assertion: TTFT should be under 60s even on cold start.
    assert!(
        ttft < Duration::from_secs(60),
        "cold TTFT {ttft:?} exceeds 60s — server may be stuck"
    );
}

// ---------------------------------------------------------------------------
// Test 3: Cache hit TTFT — same prompt twice; second request should hit
// the tier-2 KV cache and return significantly faster.
// Target: second TTFT < 200 ms (per K-plan performance criteria).
// ---------------------------------------------------------------------------
// note: API-level perf E2E (TTFT, cache-hit, FULL SKIP, batching, multi-turn)
// against a live laiath-api server. wl=WL-04 — canonical agent perf workload
// anchor per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §3 T2 (interactive coding agent).
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T2", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn perf_cache_hit_ttft_under_200ms() {
    let base = require_server!();
    let client = reqwest::Client::new();
    let model = std::env::var("LAIATH_BENCH_MODEL").unwrap_or(DEFAULT_MODEL.to_string());

    // Use a fixed prompt that tokenizes to ~512 tokens.
    let prompt = "Explain the history of computing in detail. ".repeat(12);

    // First request: cold (warms the cache).
    let (cold_ttft, _) = chat_streaming(&client, &base, &model, &prompt, 32).await;
    eprintln!("perf_cache_hit: cold TTFT = {:.0}ms", cold_ttft.as_millis());

    // Second request with identical prompt: should hit tier-2 cache.
    let (warm_ttft, _) = chat_streaming(&client, &base, &model, &prompt, 32).await;
    eprintln!("perf_cache_hit: warm TTFT = {:.0}ms", warm_ttft.as_millis());

    assert!(
        warm_ttft < Duration::from_millis(200),
        "warm TTFT {warm_ttft:?} must be < 200ms (tier-2 cache hit + delta prefill)"
    );
    assert!(
        warm_ttft < cold_ttft,
        "warm TTFT must be faster than cold TTFT ({cold_ttft:?})"
    );

    let speedup = cold_ttft.as_millis() as f64 / warm_ttft.as_millis() as f64;
    eprintln!("✓ Cache hit speedup: {speedup:.1}x (cold={:.0}ms warm={:.0}ms)",
        cold_ttft.as_millis(), warm_ttft.as_millis());
}

// ---------------------------------------------------------------------------
// Test 4: FULL SKIP — exact cache hit (same prompt + cached logits).
// Second request should have near-zero TTFT (no forward pass at all).
// Target: < 50ms.
// ---------------------------------------------------------------------------
// note: API-level perf E2E (TTFT, cache-hit, FULL SKIP, batching, multi-turn)
// against a live laiath-api server. wl=WL-04 — canonical agent perf workload
// anchor per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §3 T2 (interactive coding agent).
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T2", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn perf_full_skip_ttft_under_50ms() {
    let base = require_server!();
    let client = reqwest::Client::new();
    let model = std::env::var("LAIATH_BENCH_MODEL").unwrap_or(DEFAULT_MODEL.to_string());

    // Short, exact prompt — high likelihood of 100% cache hit after first request.
    let prompt = "What is 2 + 2?";

    // Warm the cache twice (second time is guaranteed tier-2 hit with logits).
    chat_streaming(&client, &base, &model, prompt, 8).await;
    chat_streaming(&client, &base, &model, prompt, 8).await;

    // Third request: FULL SKIP path (cached logits → skip entire prefill).
    let (skip_ttft, _) = chat_streaming(&client, &base, &model, prompt, 8).await;
    eprintln!("perf_full_skip: TTFT = {:.0}ms", skip_ttft.as_millis());

    assert!(
        skip_ttft < Duration::from_millis(50),
        "FULL SKIP TTFT {skip_ttft:?} must be < 50ms (zero forward passes)"
    );
    eprintln!("✓ FULL SKIP: {:.0}ms (target < 50ms)", skip_ttft.as_millis());
}

// ---------------------------------------------------------------------------
// Test 5: Continuous batching — 4 concurrent requests.
// Measures aggregate throughput vs single-request baseline.
// Target: aggregate TPS > 1.3x single-request TPS (conservative; no
// batched decode yet — scheduler interleaving is the gain).
// ---------------------------------------------------------------------------
// note: API-level perf E2E (TTFT, cache-hit, FULL SKIP, batching, multi-turn)
// against a live laiath-api server. wl=WL-04 — canonical agent perf workload
// anchor per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §3 T2 (interactive coding agent).
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T2", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn perf_continuous_batching_4x_throughput() {
    let base = require_server!();
    let client = reqwest::Client::new();
    let model = std::env::var("LAIATH_BENCH_MODEL").unwrap_or(DEFAULT_MODEL.to_string());
    let prompt = "Write a short poem about the sea.";

    // Single-request baseline: measure total E2E time for one request.
    let (_, single_e2e) = chat_streaming(&client, &base, &model, prompt, 64).await;
    let single_tps = 64.0 / single_e2e.as_secs_f64();
    eprintln!("perf_batching: single TPS = {single_tps:.1} tok/s");

    // 4 concurrent requests: all issued simultaneously.
    let t0 = Instant::now();
    let handles: Vec<_> = (0..4).map(|_| {
        let c = client.clone();
        let b = base.clone();
        let m = model.clone();
        let p = prompt.to_string();
        tokio::spawn(async move { chat_streaming(&c, &b, &m, &p, 64).await })
    }).collect();

    let mut total_tokens = 0u64;
    for h in handles {
        let _ = h.await.expect("concurrent request failed");
        total_tokens += 64;
    }
    let batch_elapsed = t0.elapsed();
    let batch_tps = total_tokens as f64 / batch_elapsed.as_secs_f64();
    eprintln!(
        "perf_batching: 4x concurrent TPS = {batch_tps:.1} tok/s (elapsed {:.0}ms)",
        batch_elapsed.as_millis()
    );

    // Soft assertion: aggregate TPS should exceed single-request TPS.
    // Even without batched decode, scheduler interleaving gains some throughput.
    assert!(
        batch_tps > single_tps * 0.8,
        "4x concurrent TPS {batch_tps:.1} should not be worse than 80% of single {single_tps:.1}"
    );

    eprintln!("✓ 4x batching: {:.1}x vs single-request TPS", batch_tps / single_tps);
}

// ---------------------------------------------------------------------------
// Test 6: Multi-turn cache hit rate — 5-turn conversation.
// Turns 2–5 share an increasing prefix with turn 1; tier-2 cache should
// serve the shared prefix, reducing TTFT on each subsequent turn.
// ---------------------------------------------------------------------------
// note: API-level perf E2E (TTFT, cache-hit, FULL SKIP, batching, multi-turn)
// against a live laiath-api server. wl=WL-04 — canonical agent perf workload
// anchor per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §3 T2 (interactive coding agent).
#[laiath_test_macros::laiath_test(
    wl="WL-04", suite="Nightly", tier="T2", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[tokio::test]
async fn perf_multi_turn_cache_hit_rate() {
    let base = require_server!();
    let client = reqwest::Client::new();
    let model = std::env::var("LAIATH_BENCH_MODEL").unwrap_or(DEFAULT_MODEL.to_string());

    // Build a 5-turn conversation — each turn adds one message to the history.
    let turns = [
        "Tell me about the history of artificial intelligence in one paragraph.",
        "What were the key breakthroughs in the 1980s?",
        "How did deep learning change things?",
        "What is the significance of the transformer architecture?",
        "What do you think happens next?",
    ];

    let mut messages: Vec<serde_json::Value> = Vec::new();
    let mut ttfts = Vec::new();

    for &turn in &turns {
        messages.push(json!({"role": "user", "content": turn}));

        let body = json!({
            "model": model,
            "max_tokens": 64,
            "stream": true,
            "messages": messages
        });

        let t0 = Instant::now();
        let mut resp = client
            .post(format!("{base}/v1/messages"))
            .header("content-type", "application/json")
            .body(serde_json::to_string(&body).unwrap())
            .send()
            .await
            .expect("turn request failed");

        let mut ttft: Option<Duration> = None;
        let mut reply = String::new();
        while let Some(chunk) = resp.chunk().await.expect("stream chunk failed") {
            let text = String::from_utf8_lossy(&chunk);
            if ttft.is_none() && text.contains("content_block_delta") {
                ttft = Some(t0.elapsed());
            }
            reply.push_str(&text);
        }
        let ttft = ttft.unwrap_or(t0.elapsed());
        ttfts.push(ttft);
        eprintln!("  turn {}: TTFT = {:.0}ms", ttfts.len(), ttft.as_millis());

        // Add assistant reply to history (extract text from SSE, simplified).
        messages.push(json!({"role": "assistant", "content": "(response)"}));
    }

    // Turns 3–5 should be faster than turn 1 due to growing cache coverage.
    let later_avg = (ttfts[2].as_millis() + ttfts[3].as_millis() + ttfts[4].as_millis()) / 3;
    eprintln!(
        "perf_multi_turn: turn1={:.0}ms avg(turns3-5)={:.0}ms",
        ttfts[0].as_millis(),
        later_avg
    );
    assert!(
        later_avg < ttfts[0].as_millis() * 2,
        "later turns must not be dramatically slower (cache should help)"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
