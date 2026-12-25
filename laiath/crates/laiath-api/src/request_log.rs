// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Append-only JSONL request event logger (`--request-log`).
//!
//! When enabled, writes one JSON line per event to the specified file.
//! Zero overhead when disabled (the Option check is branch-predicted away).

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

pub struct RequestLogger {
    file: Mutex<File>,
}

impl RequestLogger {
    pub fn new(path: &std::path::Path) -> std::io::Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        Ok(Self { file: Mutex::new(file) })
    }

    pub fn log(&self, event: &impl Serialize) {
        let Ok(mut f) = self.file.lock() else { return };
        let Ok(json) = serde_json::to_string(event) else { return };
        let _ = writeln!(f, "{json}");
        let _ = f.flush();
    }
}

fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

#[derive(Serialize)]
pub struct ServerReadyEvent {
    pub ts: f64,
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub model: String,
    pub max_concurrent: usize,
    pub kv_dtype: String,
}

#[derive(Serialize)]
pub struct RequestStartEvent {
    pub ts: f64,
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub session_id: String,
    pub endpoint: &'static str,
    pub prompt_tokens: u32,
    pub stream: bool,
    pub has_tools: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lineage_request_id: Option<String>,
}

#[derive(Serialize)]
pub struct PrefillDoneEvent {
    pub ts: f64,
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub session_id: String,
    pub ttft_ms: u64,
}

#[derive(Serialize)]
pub struct RequestDoneEvent {
    pub ts: f64,
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub session_id: String,
    pub session_slot: u32,
    pub completion_tokens: u32,
    pub total_ms: u64,
    pub decode_ms: u64,
    pub tps: f64,
    pub finish_reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lineage_request_id: Option<String>,
}

#[derive(Serialize)]
pub struct ServerStartEvent {
    pub ts: f64,
    #[serde(rename = "type")]
    pub event_type: &'static str,
}

#[derive(Serialize)]
pub struct ServerShutdownEvent {
    pub ts: f64,
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub total_requests: u64,
}

impl ServerStartEvent {
    pub fn now() -> Self {
        Self { ts: now_epoch(), event_type: "server_start" }
    }
}

impl ServerReadyEvent {
    pub fn now(model: String, max_concurrent: usize, kv_dtype: String) -> Self {
        Self { ts: now_epoch(), event_type: "server_ready", model, max_concurrent, kv_dtype }
    }
}

impl RequestStartEvent {
    pub fn now(session_id: String, prompt_tokens: u32, stream: bool, has_tools: bool, lineage_request_id: Option<String>) -> Self {
        Self { ts: now_epoch(), event_type: "request_start", session_id, endpoint: "/v1/chat/completions", prompt_tokens, stream, has_tools, lineage_request_id }
    }
}

impl PrefillDoneEvent {
    pub fn now(session_id: String, ttft_ms: u64) -> Self {
        Self { ts: now_epoch(), event_type: "prefill_done", session_id, ttft_ms }
    }
}

impl RequestDoneEvent {
    pub fn now(session_id: String, session_slot: u32, completion_tokens: u32, total_ms: u64, decode_ms: u64, finish_reason: String, lineage_request_id: Option<String>) -> Self {
        let tps = if decode_ms > 0 { completion_tokens as f64 / (decode_ms as f64 / 1000.0) } else { 0.0 };
        Self { ts: now_epoch(), event_type: "request_done", session_id, session_slot, completion_tokens, total_ms, decode_ms, tps, finish_reason, lineage_request_id }
    }
}

impl ServerShutdownEvent {
    pub fn now(total_requests: u64) -> Self {
        Self { ts: now_epoch(), event_type: "server_shutdown", total_requests }
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24f_shutdown_event_now_fields() {
        let ev = ServerShutdownEvent::now(7);
        assert_eq!(ev.event_type, "server_shutdown");
        assert_eq!(ev.total_requests, 7);
        assert!(ev.ts > 0.0, "ts is epoch seconds: {}", ev.ts);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn lineage_request_id_serialized_only_when_some() {
        let s = RequestStartEvent::now("s".into(), 1, false, false, Some("r1".into()));
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(v["lineage_request_id"], "r1");
        let d = RequestDoneEvent::now("s".into(), 0, 1, 1, 1, "Stop".into(), Some("r1".into()));
        let v = serde_json::to_value(&d).unwrap();
        assert_eq!(v["lineage_request_id"], "r1");
        let s = RequestStartEvent::now("s".into(), 1, false, false, None);
        assert!(serde_json::to_value(&s).unwrap().get("lineage_request_id").is_none());
        let d = RequestDoneEvent::now("s".into(), 0, 1, 1, 1, "Stop".into(), None);
        assert!(serde_json::to_value(&d).unwrap().get("lineage_request_id").is_none());
    }
}
