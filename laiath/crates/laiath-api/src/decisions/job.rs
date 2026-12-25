// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Per-question engine job builder for `POST /v1/decisions` (plan DA-1).

use std::collections::HashMap;

use super::config::{DecisionMode, Sampling};
use super::think::STOP;
use crate::engine_request::EngineRequest;
use crate::protocol::openai::schema::Message;

/// One decision readout call: the rendered prompt as the single user message, the next-token
/// distribution restricted to the option letters, one greedy-irrelevant token, logprobs on.
/// `engine.disable_mtp`: scheduler MTP drops logprobs (RT-2).
pub fn job_request(prompt: String, letter_ids: &[u32]) -> EngineRequest {
    let mut extras: HashMap<String, String> = HashMap::new();
    extras.insert("engine.raw_prompt".to_string(), "true".to_string());
    extras.insert(
        "engine.allowed_token_ids".to_string(),
        letter_ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","),
    );
    extras.insert("engine.disable_mtp".to_string(), "true".to_string());
    EngineRequest {
        model: String::new(),
        messages: vec![Message {
            role: "user".to_string(),
            content: Some(prompt),
            content_parts: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }],
        stream: false,
        max_tokens: Some(1),
        temperature: Some(1.0),
        top_p: None,
        top_k: None,
        thinking: None,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        response_format: None,
        presence_penalty: None,
        frequency_penalty: None,
        stop: None,
        logprobs: Some(true),
        top_logprobs: Some(letter_ids.len() as u8),
        extras: Some(extras),
        prompt_ids: None,
        priority: crate::protocol::priority::DEFAULT_PRIORITY,
    }
}

/// A request is sent as one batched group job when there is more than one question and the batching switch is on
/// (CT-1). Instant needs nothing more; AutoThink (CT-A1) also needs radix prefix reuse on and the plain bf16 KV
/// (`radix_on`, `kv_plain`: callers pass `config::radix_enabled()` and `config::kv_plain_bf16()`).
pub fn use_group(mode: DecisionMode, questions: usize, batching_on: bool, radix_on: bool, kv_plain: bool) -> bool {
    if questions <= 1 || !batching_on {
        return false;
    }
    match mode {
        DecisionMode::Instant => true,
        DecisionMode::AutoThink => radix_on && kv_plain,
    }
}

/// Mark `request` as member `index` of `size` of prefill group `gid` (engine extras, decimal strings). AutoThink
/// (`prefix_suffix`) also sets `engine.prefill_group_kind=prefix_suffix`; Instant leaves it absent (= cold).
pub fn group_extras(request: &mut EngineRequest, gid: u64, size: usize, index: usize, prefix_suffix: bool) {
    let extras = request.extras.get_or_insert_with(HashMap::new);
    if prefix_suffix {
        extras.insert("engine.prefill_group_kind".to_string(), "prefix_suffix".to_string());
    }
    extras.insert("engine.prefill_group".to_string(), gid.to_string());
    extras.insert("engine.prefill_group_size".to_string(), size.to_string());
    extras.insert("engine.prefill_group_index".to_string(), index.to_string());
}

/// One chunk of a thought: the rendered prompt (thinking on, prefix and text so far) continued raw by up to
/// `max_tokens` tokens, sampled as the package samples thoughts, stopping where the model closes its think
/// block. The seed makes the chunk repeatable.
pub fn think_request(prompt: String, max_tokens: usize, sampling: &Sampling, seed: u64) -> EngineRequest {
    let mut extras: HashMap<String, String> = HashMap::new();
    extras.insert("engine.raw_prompt".to_string(), "true".to_string());
    extras.insert("engine.seed".to_string(), seed.to_string());
    let mut r = job_request(prompt, &[]);
    r.max_tokens = Some(max_tokens);
    r.temperature = Some(sampling.temperature);
    r.top_p = Some(sampling.top_p);
    r.top_k = Some(sampling.top_k);
    r.stop = Some(serde_json::json!([STOP]));
    r.logprobs = None;
    r.top_logprobs = None;
    r.extras = Some(extras);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl = "ALL",
        suite = "Pre-Checkin,CI",
        tier = "T1",
        status = "active",
        needs_gpu = "no",
        model = "model-agnostic",
        feature = "none",
        exe = "laiath-api",
        api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn decisions_job_request_fields() {
        let r = job_request("PROMPT".to_string(), &[32, 33, 34]);
        assert_eq!(r.messages.len(), 1);
        assert_eq!(r.messages[0].role, "user");
        assert_eq!(r.messages[0].content.as_deref(), Some("PROMPT"));
        assert!(!r.stream);
        assert_eq!(r.max_tokens, Some(1));
        assert_eq!(r.temperature, Some(1.0));
        assert_eq!(r.logprobs, Some(true));
        assert_eq!(r.top_logprobs, Some(3));
        assert!(r.thinking.is_none() && r.top_p.is_none() && r.top_k.is_none() && r.tools.is_none());
        assert!(r.tool_choice.is_none() && r.response_format.is_none() && r.stop.is_none());
        let e = r.extras.unwrap();
        assert_eq!(e.len(), 3);
        assert_eq!(e["engine.raw_prompt"], "true");
        assert_eq!(e["engine.allowed_token_ids"], "32,33,34");
        assert_eq!(e["engine.disable_mtp"], "true");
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
        api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn think_request_fields() {
        let s = Sampling { temperature: 0.6, top_p: 0.95, top_k: 20 };
        let r = think_request("PROMPT".to_string(), 1024, &s, 77);
        assert_eq!(r.messages[0].content.as_deref(), Some("PROMPT"));
        assert_eq!(r.max_tokens, Some(1024));
        assert_eq!((r.temperature, r.top_p, r.top_k), (Some(0.6), Some(0.95), Some(20)));
        assert_eq!(r.stop, Some(serde_json::json!(["</think>"])));
        assert!(r.logprobs.is_none() && r.top_logprobs.is_none());
        let e = r.extras.unwrap();
        assert_eq!(e["engine.raw_prompt"], "true");
        assert_eq!(e["engine.seed"], "77");
        assert!(!e.contains_key("engine.allowed_token_ids"));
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
        api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn decisions_group_job_extras() {
        // (mode, questions, batching, radix_on, kv_plain, expected)
        let rows = [
            (DecisionMode::Instant, 4, true, true, true, true),
            (DecisionMode::Instant, 2, true, true, true, true),
            (DecisionMode::Instant, 4, true, false, true, true),
            (DecisionMode::Instant, 1, true, true, true, false),
            (DecisionMode::Instant, 4, false, true, true, false),
            (DecisionMode::AutoThink, 4, true, true, true, true),
            (DecisionMode::AutoThink, 2, true, true, true, true),
            (DecisionMode::AutoThink, 1, true, true, true, false),
            (DecisionMode::AutoThink, 4, false, true, true, false),
            (DecisionMode::AutoThink, 4, true, false, true, false),
            (DecisionMode::AutoThink, 4, true, true, false, false),
        ];
        for (mode, n, b, r, kv, want) in rows {
            assert_eq!(use_group(mode, n, b, r, kv), want, "{mode:?} {n} {b} {r} {kv}");
        }
        let mut members: Vec<EngineRequest> = (0..4).map(|_| job_request("P".to_string(), &[32, 33])).collect();
        for (i, m) in members.iter_mut().enumerate() {
            group_extras(m, 42, 4, i, false);
        }
        for (i, m) in members.iter().enumerate() {
            let e = m.extras.as_ref().unwrap();
            assert_eq!(e.len(), 6);
            assert_eq!(e["engine.prefill_group"], "42");
            assert_eq!(e["engine.prefill_group_size"], "4");
            assert_eq!(e["engine.prefill_group_index"], i.to_string());
            assert_eq!(e["engine.raw_prompt"], "true");
        }
        // AutoThink members carry the kind as a seventh extra
        let mut a = job_request("P".to_string(), &[32, 33]);
        group_extras(&mut a, 43, 4, 1, true);
        let e = a.extras.as_ref().unwrap();
        assert_eq!(e.len(), 7);
        assert_eq!(e["engine.prefill_group_kind"], "prefix_suffix");
        assert!(members[0].extras.as_ref().unwrap().get("engine.prefill_group_kind").is_none());
        // an ungrouped request carries none of them
        let single = job_request("P".to_string(), &[32]);
        assert!(single.extras.unwrap().keys().all(|k| !k.starts_with("engine.prefill_group")));
    }
}
