// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#![cfg(all(feature = "sycl", feature = "http"))]
//! Client disconnect during a non-streaming `POST /v1/decisions` drops the handler future (V04, DA-4).
//! Real TCP connection + mock engine. Run with `--features "sycl,http"`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tracing_subscriber::fmt::MakeWriter;

use laiath_api::decisions::config::test_support::ready_gate;
use laiath_api::decisions::config::DecisionsGate;
use laiath_api::engine::{Job, Outcome};
use laiath_api::engine_metrics::EngineMetrics;
use laiath_api::protocol::openai::schema::{FinishReason, ModelCard};
use laiath_api::server::build_router;
use laiath_api::state::{AppState, EngineHandles};

fn build_state(job_tx: mpsc::Sender<Job>, gate: DecisionsGate) -> AppState {
    // These mocks answer `Job::Chat` one question at a time: pin the serial path (the batched path is `Job::Group`).
    static SERIAL: std::sync::Once = std::sync::Once::new();
    // SAFETY: runs once before the switch is first read; set to the same value by every caller of this helper.
    SERIAL.call_once(|| unsafe { std::env::set_var("LAIATH_DECISIONS_BATCHED", "off") });
    let engine_arc: Arc<OnceLock<EngineHandles>> = Arc::new(OnceLock::new());
    let _ = engine_arc.set(EngineHandles {
        job_tx,
        model_card: Arc::new(ModelCard {
            id: "test-model".to_string(),
            object: "model",
            created: 0,
            owned_by: "laiath",
        }),
        arch: "qwen35".to_string(),
        engine_metrics: Arc::new(EngineMetrics::new()),
    });
    AppState {
        engine: engine_arc,
        ready: Arc::new(AtomicBool::new(true)),
        default_max_tokens: 256,
        default_system: Arc::new("You are a helpful assistant.".to_string()),
        model_aliases: Arc::new(HashMap::new()),
        virtual_profiles: Arc::new(HashMap::new()),
        metrics: Arc::new(laiath_api::metrics::ServerMetrics::new(None)),
        engine_root: None,
        shutdown: Arc::new(tokio::sync::Notify::new()),
        max_ctx: 4096,
        request_log: None,
        response_store: Arc::new(laiath_api::protocol::responses::store::ResponseStore::new()),
        decisions: Arc::new(gate),
        model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
    }
}

#[derive(Clone)]
struct BufWriter(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for BufWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for BufWriter {
    type Writer = BufWriter;
    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

fn shared_logs() -> Arc<Mutex<Vec<u8>>> {
    static LOGS: OnceLock<Arc<Mutex<Vec<u8>>>> = OnceLock::new();
    LOGS.get_or_init(|| {
        let logs = Arc::new(Mutex::new(Vec::<u8>::new()));
        tracing::subscriber::set_global_default(
            tracing_subscriber::fmt()
                .with_writer(BufWriter(logs.clone()))
                .with_ansi(false)
                .finish(),
        )
        .expect("global subscriber");
        logs
    })
    .clone()
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Pre-Checkin,CI",
    tier = "T1",
    status = "active",
    needs_gpu = "no",
    model = "model-agnostic",
    feature = "none",
    exe = "laiath-api",
    api = "OpenAI:/v1/chat/completions",
    judgment = "deterministic-assert"
)]
#[tokio::test(flavor = "multi_thread")]
async fn decisions_disconnect_cancels() {
    let logs = shared_logs();

    let (job_tx, job_rx) = mpsc::channel::<Job>();
    let submitted = Arc::new(AtomicUsize::new(0));
    let (recv_tx, recv_rx) = mpsc::channel::<()>();
    let (cancel_tx, cancel_rx) = mpsc::channel::<bool>();
    let sub = submitted.clone();
    thread::spawn(move || {
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            let k = sub.fetch_add(1, Ordering::SeqCst);
            if k == 0 {
                let _ = recv_tx.send(());
                let start = Instant::now();
                let mut closed = false;
                while start.elapsed() < Duration::from_secs(10) {
                    if job.tok_tx.is_closed() {
                        closed = true;
                        break;
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                let _ = cancel_tx.send(closed);
            }
            // Job 1 is never answered via `done`; any later job is only counted.
        }
    });

    let app = build_router(build_state(job_tx, ready_gate()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let questions: Vec<_> = (0..5)
        .map(|i| json!({"type": "predicate", "name": format!("p{i}"), "instructions": "Is it?"}))
        .collect();
    let payload =
        serde_json::to_string(&json!({"model": "test-model", "input": "evidence", "questions": questions}))
            .unwrap();
    let req = format!(
        "POST /v1/decisions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    stream.write_all(req.as_bytes()).await.unwrap();
    stream.flush().await.unwrap();

    let recv_rx = tokio::task::spawn_blocking(move || {
        recv_rx.recv_timeout(Duration::from_secs(10)).expect("job 1 never reached the mock engine");
        recv_rx
    })
    .await
    .unwrap();
    drop(recv_rx);
    drop(stream);

    let closed = tokio::task::spawn_blocking(move || cancel_rx.recv_timeout(Duration::from_secs(10)))
        .await
        .unwrap()
        .expect("mock engine did not report within 10 s");
    assert!(closed, "job 1 tok_tx was not closed after the client disconnected");

    // Log is emitted when the handler future drops; poll for it.
    let start = Instant::now();
    loop {
        let text = String::from_utf8_lossy(&logs.lock().unwrap()).to_string();
        if text.contains("decisions_cancelled done=0 total=5") {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "decisions_cancelled done=0 total=5 not logged; captured: {text}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(submitted.load(Ordering::SeqCst), 1, "a further job was submitted after disconnect");
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Pre-Checkin,CI",
    tier = "T1",
    status = "active",
    needs_gpu = "no",
    model = "model-agnostic",
    feature = "none",
    exe = "laiath-api",
    api = "OpenAI:/v1/chat/completions",
    judgment = "deterministic-assert"
)]
#[tokio::test(flavor = "multi_thread")]
async fn decisions_error_return_does_not_log_cancelled() {
    let logs = shared_logs();
    let (job_tx, job_rx) = mpsc::channel::<Job>();
    thread::spawn(move || {
        let mut k = 0;
        while let Ok(Job::Chat(job)) = job_rx.recv() {
            k += 1;
            drop(job.tok_tx);
            let r = if k == 2 {
                Err(laiath_api::error::ApiError::bad_request("boom"))
            } else {
                Ok(Outcome {
                    prompt_tokens: 5,
                    completion_tokens: 1,
                    reasoning_tokens: 0,
                    content_tokens: 1,
                    prefill_ms: 1,
                    decode_ms: 1,
                    server_ttft_ms: 1,
                    sys_decode_active_ms: 0,
                    sys_decode_tokens: 0,
                    finish_reason: FinishReason::Length,
                    actual_prefill_tokens: 5,
                    cache_efficiency: 0.0,
                    expert_cache_hit_rate: 0.0,
                    histograms: None,
                    features: laiath_api::engine::FeatureTrace::default(),
                    error_detail: None,
                    session_slot: 0,
                    matched_stop_sequence: None,
                })
            };
            let _ = job.done.send(r);
        }
    });
    let app = build_router(build_state(job_tx, ready_gate()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let questions: Vec<_> = (0..3)
        .map(|i| json!({"type": "predicate", "name": format!("e{i}"), "instructions": "Is it?"}))
        .collect();
    let payload =
        serde_json::to_string(&json!({"model": "test-model", "input": "evidence", "questions": questions}))
            .unwrap();
    let req = format!(
        "POST /v1/decisions HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.unwrap();
    let resp = String::from_utf8_lossy(&buf).to_string();
    assert!(resp.starts_with("HTTP/1.1 502"), "{resp}");
    tokio::time::sleep(Duration::from_millis(300)).await;
    let text = String::from_utf8_lossy(&logs.lock().unwrap()).to_string();
    assert!(!text.contains("decisions_cancelled done=1 total=3"), "error return logged cancel: {text}");
}

mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
