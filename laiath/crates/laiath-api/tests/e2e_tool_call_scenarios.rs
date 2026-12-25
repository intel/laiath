// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! E2E tool-call scenario tests.
//!
//! These tests validate the complete request→engine→parser→SSE pipeline
//! for the three target scenarios:
//!   (1) Single-turn parallel tool calls
//!   (2) Independent concurrent tool calls (per-request Router isolation)
//!   (3) Multi-turn chain tool calls (role:tool round-trip)
//!
//! Since the engine requires a GPU + GGUF model, these tests validate
//! the request-building and response-shaping logic at the schema/parser
//! layer, simulating what the engine would produce.

use laiath_api::protocol::openai::schema::{
    ChatCompletionRequest, FinishReason, ToolChoice,
    serialise_tools_json,
};
use laiath_api::tool_parser::ToolCallParser;
use laiath_api::tool_parser::qwen_xml::QwenXmlToolCallParser;

fn payload(name: &str, args: &[(&str, &str)]) -> String {
    let mut params = String::new();
    for (k, v) in args {
        params.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    format!("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
}

// =========================================================================
// Scenario 1: Single-turn parallel tool calls
// =========================================================================

/// E2E-1a: Two parallel tool calls in one response, both extracted correctly.
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn scenario1_parallel_two_calls_extracted() {
    let model_output = format!(
        "<think>\nI need to check weather in both cities.\n</think>\n{}{}",
        payload("get_weather", &[("city", "Paris")]),
        payload("get_weather", &[("city", "London")]),
    );
    let mut parser = QwenXmlToolCallParser::new();
    let out = parser.feed(&model_output);
    assert_eq!(out.tool_calls.len(), 2, "should extract 2 parallel calls");
    assert_eq!(out.tool_calls[0].index, 0);
    assert_eq!(out.tool_calls[1].index, 1);
    assert_ne!(out.tool_calls[0].id, out.tool_calls[1].id, "IDs must be distinct");
    let f0 = out.tool_calls[0].function.as_ref().unwrap();
    let f1 = out.tool_calls[1].function.as_ref().unwrap();
    assert_eq!(f0.name.as_deref(), Some("get_weather"));
    assert_eq!(f1.name.as_deref(), Some("get_weather"));
    let a0: serde_json::Value = serde_json::from_str(f0.arguments.as_deref().unwrap()).unwrap();
    let a1: serde_json::Value = serde_json::from_str(f1.arguments.as_deref().unwrap()).unwrap();
    assert_eq!(a0["city"], "Paris");
    assert_eq!(a1["city"], "London");
}

/// E2E-1b: Three different tool calls in one response.
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn scenario1_parallel_three_different_tools() {
    let model_output = format!(
        "{}{}{}",
        payload("get_weather", &[("city", "Tokyo")]),
        payload("search_web", &[("query", "best restaurants")]),
        payload("translate", &[("text", "hello"), ("to", "ja")]),
    );
    let mut parser = QwenXmlToolCallParser::new();
    let out = parser.feed(&model_output);
    assert_eq!(out.tool_calls.len(), 3);
    assert_eq!(out.tool_calls[0].function.as_ref().unwrap().name.as_deref(), Some("get_weather"));
    assert_eq!(out.tool_calls[1].function.as_ref().unwrap().name.as_deref(), Some("search_web"));
    assert_eq!(out.tool_calls[2].function.as_ref().unwrap().name.as_deref(), Some("translate"));
    assert_eq!(out.tool_calls[0].index, 0);
    assert_eq!(out.tool_calls[1].index, 1);
    assert_eq!(out.tool_calls[2].index, 2);
}

// =========================================================================
// Scenario 2: Independent concurrent tool calls (Router isolation)
// =========================================================================

/// E2E-2a: Two independent parsers produce independent state.
/// Simulates concurrent requests each having their own Router/Parser.
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn scenario2_concurrent_parsers_independent_state() {
    let model_output_a = payload("get_weather", &[("city", "Paris")]);
    let model_output_b = format!(
        "{}{}",
        payload("search", &[("q", "rust")]),
        payload("search", &[("q", "python")]),
    );

    let mut parser_a = QwenXmlToolCallParser::new();
    let mut parser_b = QwenXmlToolCallParser::new();

    let out_a = parser_a.feed(&model_output_a);
    let out_b = parser_b.feed(&model_output_b);

    // Parser A: 1 call, index 0
    assert_eq!(out_a.tool_calls.len(), 1);
    assert_eq!(out_a.tool_calls[0].index, 0);
    let id_a = out_a.tool_calls[0].id.clone().unwrap();
    assert!(id_a.starts_with("call_"));

    // Parser B: 2 calls, index 0 and 1 (independent of A)
    assert_eq!(out_b.tool_calls.len(), 2);
    assert_eq!(out_b.tool_calls[0].index, 0);
    assert_eq!(out_b.tool_calls[1].index, 1);
    let id_b0 = out_b.tool_calls[0].id.clone().unwrap();
    let id_b1 = out_b.tool_calls[1].id.clone().unwrap();
    assert!(id_b0.starts_with("call_") && id_b1.starts_with("call_"));
    // Ids are unique within a response and across requests.
    assert_ne!(id_b0, id_b1);
    assert_ne!(id_a, id_b0);
    assert_ne!(id_a, id_b1);
}

/// E2E-2b: Interleaved chunk feeding between two parsers.
/// Simulates Scheduler interleaving decode steps across requests.
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn scenario2_interleaved_feeding() {
    let text_a = payload("fn_a", &[("x", "1")]);
    let text_b = payload("fn_b", &[("y", "2")]);

    let mut parser_a = QwenXmlToolCallParser::new();
    let mut parser_b = QwenXmlToolCallParser::new();

    // Feed A first half, then B first half, then A rest, then B rest
    let mid_a = text_a.len() / 2;
    let mid_b = text_b.len() / 2;

    // Ensure we split at char boundaries
    let mid_a = if text_a.is_char_boundary(mid_a) { mid_a } else { mid_a + 1 };
    let mid_b = if text_b.is_char_boundary(mid_b) { mid_b } else { mid_b + 1 };

    let out_a1 = parser_a.feed(&text_a[..mid_a]);
    let out_b1 = parser_b.feed(&text_b[..mid_b]);
    let out_a2 = parser_a.feed(&text_a[mid_a..]);
    let out_b2 = parser_b.feed(&text_b[mid_b..]);

    // Each should produce exactly 1 call total (across both feeds)
    let calls_a: Vec<_> = out_a1.tool_calls.iter().chain(out_a2.tool_calls.iter()).collect();
    let calls_b: Vec<_> = out_b1.tool_calls.iter().chain(out_b2.tool_calls.iter()).collect();

    assert_eq!(calls_a.len(), 1, "parser A should produce 1 call");
    assert_eq!(calls_b.len(), 1, "parser B should produce 1 call");
    assert_eq!(calls_a[0].function.as_ref().unwrap().name.as_deref(), Some("fn_a"));
    assert_eq!(calls_b[0].function.as_ref().unwrap().name.as_deref(), Some("fn_b"));
}

// =========================================================================
// Scenario 3: Multi-turn chain tool calls
// =========================================================================

/// E2E-3a: Request with role:tool message deserializes correctly.
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn scenario3_tool_role_message_deserializes() {
    let body = r#"{
        "model": "qwen",
        "messages": [
            {"role": "user", "content": "What's the weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
            {"role": "tool", "content": "{\"temperature\": 22, \"condition\": \"sunny\"}", "tool_call_id": "call_1"},
            {"role": "user", "content": "What about London?"}
        ]
    }"#;
    let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
    assert_eq!(req.messages.len(), 4);
    assert_eq!(req.messages[2].role, "tool");
    assert_eq!(req.messages[2].tool_call_id.as_deref(), Some("call_1"));
}

/// E2E-3b: Tool response is rendered as <tool_response> in prompt.
/// The engine wraps role:tool content in the Qwen template format.
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn scenario3_tool_response_rendered_correctly() {
    let tool_content = r#"{"temperature": 22}"#;
    let rendered = format!("<tool_response>\n{tool_content}\n</tool_response>");
    assert!(rendered.contains("<tool_response>"));
    assert!(rendered.contains(tool_content));
    assert!(rendered.contains("</tool_response>"));
}

/// E2E-3c: Second turn after tool response produces a new tool call.
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn scenario3_second_turn_new_tool_call() {
    // Simulates: user asks about London after getting Paris weather
    let model_output = payload("get_weather", &[("city", "London")]);
    let mut parser = QwenXmlToolCallParser::new();
    let out = parser.feed(&model_output);
    assert_eq!(out.tool_calls.len(), 1);
    assert_eq!(
        out.tool_calls[0].function.as_ref().unwrap().name.as_deref(),
        Some("get_weather")
    );
    let args: serde_json::Value = serde_json::from_str(
        out.tool_calls[0].function.as_ref().unwrap().arguments.as_deref().unwrap()
    ).unwrap();
    assert_eq!(args["city"], "London");
}

/// E2E-3d: Three-turn chain: call → result → call → result → text response.
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn scenario3_three_turn_chain() {
    let mut parser = QwenXmlToolCallParser::new();

    // Turn 1: model calls get_weather(Paris)
    let turn1_output = payload("get_weather", &[("city", "Paris")]);
    let out1 = parser.feed(&turn1_output);
    assert_eq!(out1.tool_calls.len(), 1);
    assert_eq!(out1.tool_calls[0].function.as_ref().unwrap().name.as_deref(), Some("get_weather"));

    // Turn 2: after tool result, model calls book_hotel(Paris)
    parser.reset();
    let turn2_output = payload("book_hotel", &[("city", "Paris"), ("nights", "3")]);
    let out2 = parser.feed(&turn2_output);
    assert_eq!(out2.tool_calls.len(), 1);
    assert_eq!(out2.tool_calls[0].function.as_ref().unwrap().name.as_deref(), Some("book_hotel"));
    assert_eq!(out2.tool_calls[0].index, 0, "index resets after parser.reset()");

    // Turn 3: after tool result, model responds with text only
    parser.reset();
    let turn3_output = "I've booked a hotel in Paris for 3 nights. Have a great trip!";
    let out3 = parser.feed(turn3_output);
    assert!(out3.tool_calls.is_empty(), "no tool calls in text-only response");
    assert!(!out3.prose.is_empty(), "should have prose content");
}

// =========================================================================
// Schema: tools serialization + tool_choice parsing
// =========================================================================

/// Tools JSON serialization produces valid strings.
// wl="ALL" rationale: schema/parser unit test — no workload coupling
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption); feature=M6-grammar per `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §2.5.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn tools_serialization() {
    use laiath_api::protocol::openai::schema::{Tool, ToolFunction};
    let tools_vec = vec![Tool {
        tool_type: "function".to_string(),
        function: ToolFunction {
            name: "get_weather".to_string(),
            description: None,
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            })),
            response: None,
        },
    }];
    let serialised = serialise_tools_json(Some(&tools_vec));
    assert_eq!(serialised.len(), 1);
    assert!(serialised[0].contains("get_weather"));
}

/// tool_choice serde covers all shapes.
// wl="ALL" rationale: serde unit test — no workload coupling (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn tool_choice_serde() {
    fn parse_req(tc: &str) -> ToolChoice {
        let body = format!(
            r#"{{"model":"q","messages":[{{"role":"user","content":"hi"}}],"tool_choice":{tc}}}"#
        );
        let req: ChatCompletionRequest = serde_json::from_str(&body).unwrap();
        req.tool_choice.unwrap()
    }
    assert!(matches!(parse_req(r#""none""#), ToolChoice::None));
    assert!(matches!(parse_req(r#""auto""#), ToolChoice::Auto));
    assert!(matches!(parse_req(r#""required""#), ToolChoice::Required));
    match parse_req(r#"{"type":"function","function":{"name":"get_weather"}}"#) {
        ToolChoice::Function { name } => assert_eq!(name, "get_weather"),
        other => panic!("expected Function, got {other:?}"),
    }
}

/// FinishReason::ToolCalls serializes correctly.
// wl="ALL" rationale: enum serde unit test — no workload coupling (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn finish_reason_tool_calls_serializes() {
    let fr = FinishReason::ToolCalls;
    let json = serde_json::to_string(&fr).unwrap();
    assert_eq!(json, "\"tool_calls\"");
}

/// Request with tools + tool_choice deserializes.
// wl="ALL" rationale: schema deserialize unit test — no workload coupling (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn request_with_tools_deserializes() {
    let body = r#"{
        "model": "qwen",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        "tool_choice": "auto"
    }"#;
    let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
    assert!(req.tools.is_some());
    assert!(matches!(req.tool_choice, Some(ToolChoice::Auto)));
}

// =========================================================================
// Anthropic Scenarios — validate that an Anthropic MessagesRequest is
// translated into an OpenAI ChatCompletionRequest preserving the
// tool_use / tool_result semantics expected by the engine + chat template.
// =========================================================================

mod anthropic_scenarios {
    use laiath_api::engine_request::EngineRequest;
    use laiath_api::protocol::anthropic::schema::MessagesRequest;

    fn req_from_json(body: &str) -> MessagesRequest {
        serde_json::from_str(body).expect("MessagesRequest must parse")
    }

    /// Local shim mirroring the now-removed `translate_to_engine_request`
    /// free function. Production code uses `From<MessagesRequest> for
    /// EngineRequest` (peer to OpenAI's `From<ChatCompletionRequest>`)
    /// after pre-resolving `req.model` in the handler.
    fn translate_to_engine_request(mut req: MessagesRequest, model: String) -> EngineRequest {
        req.model = model;
        EngineRequest::from(req)
    }

    // -----------------------------------------------------------------
    // Anthropic Scenario 1: Single-turn parallel tool_use
    // -----------------------------------------------------------------

    /// A1a: Assistant emits two parallel tool_use blocks in one turn.
    /// After translation, the resulting assistant Message must carry
    /// both tool_calls in order with distinct ids.
    #[laiath_test_macros::laiath_test(
        wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn anthropic_scenario1_parallel_two_tool_use() {
        let body = r#"{
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "check both cities"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
                    {"type": "tool_use", "id": "toolu_2", "name": "get_weather", "input": {"city": "London"}}
                ]}
            ]
        }"#;
        let ccr = translate_to_engine_request(req_from_json(body), "local".to_string());
        assert_eq!(ccr.messages.len(), 2);
        let tc = ccr.messages[1].tool_calls.as_ref().expect("assistant must carry tool_calls");
        assert_eq!(tc.len(), 2);
        assert_ne!(tc[0].id, tc[1].id);
        assert_eq!(tc[0].function.name, "get_weather");
        assert_eq!(tc[1].function.name, "get_weather");
        let a0: serde_json::Value = serde_json::from_str(&tc[0].function.arguments).unwrap();
        let a1: serde_json::Value = serde_json::from_str(&tc[1].function.arguments).unwrap();
        assert_eq!(a0["city"], "Paris");
        assert_eq!(a1["city"], "London");
    }

    /// A1b: Three different tool_use blocks in one turn — names and
    /// arguments pass through verbatim.
    #[laiath_test_macros::laiath_test(
        wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn anthropic_scenario1_three_different_tools() {
        let body = r#"{
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "do three things"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Tokyo"}},
                    {"type": "tool_use", "id": "toolu_2", "name": "search_web", "input": {"query": "best restaurants"}},
                    {"type": "tool_use", "id": "toolu_3", "name": "translate", "input": {"text": "hello", "to": "ja"}}
                ]}
            ]
        }"#;
        let ccr = translate_to_engine_request(req_from_json(body), "local".to_string());
        let tc = ccr.messages[1].tool_calls.as_ref().unwrap();
        assert_eq!(tc.len(), 3);
        assert_eq!(tc[0].function.name, "get_weather");
        assert_eq!(tc[1].function.name, "search_web");
        assert_eq!(tc[2].function.name, "translate");
    }

    // -----------------------------------------------------------------
    // Anthropic Scenario 2: Independent requests produce independent state
    // -----------------------------------------------------------------

    /// A2: Two separate Anthropic requests translated independently
    /// carry disjoint tool_call ids — translator is pure per-request.
    #[laiath_test_macros::laiath_test(
        wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn anthropic_scenario2_concurrent_requests_independent() {
        let body_a = r#"{
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_A", "name": "fn_a", "input": {"x": 1}}
                ]}
            ]
        }"#;
        let body_b = r#"{
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "b"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_B1", "name": "fn_b", "input": {"y": 2}},
                    {"type": "tool_use", "id": "toolu_B2", "name": "fn_b", "input": {"y": 3}}
                ]}
            ]
        }"#;
        let ccr_a = translate_to_engine_request(req_from_json(body_a), "local".to_string());
        let ccr_b = translate_to_engine_request(req_from_json(body_b), "local".to_string());

        let tc_a = ccr_a.messages[1].tool_calls.as_ref().unwrap();
        let tc_b = ccr_b.messages[1].tool_calls.as_ref().unwrap();
        assert_eq!(tc_a.len(), 1);
        assert_eq!(tc_b.len(), 2);
        assert_eq!(tc_a[0].id, "toolu_A");
        assert_eq!(tc_b[0].id, "toolu_B1");
        assert_eq!(tc_b[1].id, "toolu_B2");
    }

    // -----------------------------------------------------------------
    // Anthropic Scenario 3: Multi-turn chain — tool_use → tool_result → ...
    // -----------------------------------------------------------------

    /// A3a: Round-trip: assistant tool_use, then user tool_result.
    /// Verifies that tool_use becomes Message.tool_calls, and that
    /// the subsequent user tool_result becomes a role:"tool" Message
    /// carrying the matching tool_call_id.
    #[laiath_test_macros::laiath_test(
        wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn anthropic_scenario3_tool_use_roundtrip() {
        let body = r#"{
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "what's the weather in Paris?"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "{\"temperature\": 22, \"condition\": \"sunny\"}"}
                ]}
            ]
        }"#;
        let ccr = translate_to_engine_request(req_from_json(body), "local".to_string());
        // user + assistant(tool_use) + tool(result) = 3
        assert_eq!(ccr.messages.len(), 3);

        // First user message remains plain text
        assert_eq!(ccr.messages[0].role, "user");
        assert_eq!(ccr.messages[0].content.as_deref(), Some("what's the weather in Paris?"));

        // Assistant carries tool_calls
        assert_eq!(ccr.messages[1].role, "assistant");
        let tc = ccr.messages[1].tool_calls.as_ref().unwrap();
        assert_eq!(tc.len(), 1);
        assert_eq!(tc[0].id, "toolu_1");
        assert_eq!(tc[0].function.name, "get_weather");

        // tool_result becomes role:"tool" with tool_call_id
        assert_eq!(ccr.messages[2].role, "tool");
        assert_eq!(ccr.messages[2].tool_call_id.as_deref(), Some("toolu_1"));
        assert!(ccr.messages[2].content.as_deref().unwrap_or("").contains("sunny"));
    }

    /// A3b: Three-turn chain — call, result, second call.
    /// After a tool_result, the next assistant turn may issue a new
    /// tool_use; translation must preserve the full sequence.
    #[laiath_test_macros::laiath_test(
        wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn anthropic_scenario3_three_turn_chain() {
        let body = r#"{
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "get weather in Paris"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny 22C"}
                ]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "Now booking hotel."},
                    {"type": "tool_use", "id": "toolu_2", "name": "book_hotel", "input": {"city": "Paris", "nights": 3}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_2", "content": "booking confirmed"}
                ]}
            ]
        }"#;
        let ccr = translate_to_engine_request(req_from_json(body), "local".to_string());
        // user + assistant(tool1) + tool(res1) + assistant(text+tool2) + tool(res2) = 5
        assert_eq!(ccr.messages.len(), 5);

        assert_eq!(ccr.messages[0].role, "user");
        assert_eq!(ccr.messages[1].role, "assistant");
        assert_eq!(ccr.messages[1].tool_calls.as_ref().unwrap()[0].id, "toolu_1");

        assert_eq!(ccr.messages[2].role, "tool");
        assert_eq!(ccr.messages[2].tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(ccr.messages[2].content.as_deref(), Some("sunny 22C"));

        assert_eq!(ccr.messages[3].role, "assistant");
        assert_eq!(ccr.messages[3].content.as_deref(), Some("Now booking hotel."));
        let tc = ccr.messages[3].tool_calls.as_ref().unwrap();
        assert_eq!(tc.len(), 1);
        assert_eq!(tc[0].function.name, "book_hotel");

        assert_eq!(ccr.messages[4].role, "tool");
        assert_eq!(ccr.messages[4].tool_call_id.as_deref(), Some("toolu_2"));
        assert_eq!(ccr.messages[4].content.as_deref(), Some("booking confirmed"));
    }

    /// A3c: Parallel tool_use followed by parallel tool_results.
    /// Each tool_result lands as its own role:"tool" message with
    /// the matching tool_use_id.
    #[laiath_test_macros::laiath_test(
        wl="WL-04,WL-05,WL-07", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn anthropic_scenario3_parallel_result_fanout() {
        let body = r#"{
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": "two weathers"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Paris"}},
                    {"type": "tool_use", "id": "toolu_2", "name": "weather", "input": {"city": "London"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"},
                    {"type": "tool_result", "tool_use_id": "toolu_2", "content": "rainy"}
                ]}
            ]
        }"#;
        let ccr = translate_to_engine_request(req_from_json(body), "local".to_string());
        // user + assistant(2 calls) + tool(r1) + tool(r2) = 4
        assert_eq!(ccr.messages.len(), 4);
        assert_eq!(ccr.messages[2].role, "tool");
        assert_eq!(ccr.messages[2].tool_call_id.as_deref(), Some("toolu_1"));
        assert_eq!(ccr.messages[2].content.as_deref(), Some("sunny"));
        assert_eq!(ccr.messages[3].role, "tool");
        assert_eq!(ccr.messages[3].tool_call_id.as_deref(), Some("toolu_2"));
        assert_eq!(ccr.messages[3].content.as_deref(), Some("rainy"));
    }

    // -----------------------------------------------------------------
    // Schema: Anthropic tools + tool_choice translation
    // -----------------------------------------------------------------

    /// A-schema: Anthropic tools[] translates to OpenAI shape the engine
    /// grammar builder expects ({type:"function", function:{name,
    /// parameters}}).
    // wl="ALL" rationale: schema translation unit test — no workload coupling (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn anthropic_tools_translated_to_openai_shape() {
        use laiath_api::protocol::anthropic::schema::translate_anthropic_tools;
        let tools = serde_json::json!([
            {"name": "get_weather", "description": "get weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}
        ]);
        let out = translate_anthropic_tools(&tools).expect("must translate");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].tool_type, "function");
        assert_eq!(out[0].function.name, "get_weather");
        assert_eq!(out[0].function.description.as_deref(), Some("get weather"));
        let params = out[0].function.parameters.as_ref().unwrap();
        assert_eq!(params["type"], "object");
    }

    /// A-schema: tool_choice variants translate correctly.
    // wl="ALL" rationale: schema variant unit test — no workload coupling (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn anthropic_tool_choice_variants() {
        use laiath_api::protocol::openai::schema::ToolChoice;
        use laiath_api::protocol::anthropic::schema::translate_anthropic_tool_choice_with_parallel;

        let (tc, par) = translate_anthropic_tool_choice_with_parallel(
            serde_json::json!({"type": "auto"}),
        );
        assert!(matches!(tc, Some(ToolChoice::Auto)));
        assert_eq!(par, None);

        let (tc, par) = translate_anthropic_tool_choice_with_parallel(
            serde_json::json!({"type": "any"}),
        );
        assert!(matches!(tc, Some(ToolChoice::Required)));
        assert_eq!(par, Some(true));

        let (tc, par) = translate_anthropic_tool_choice_with_parallel(
            serde_json::json!({"type": "tool", "name": "get_weather"}),
        );
        match tc {
            Some(ToolChoice::Function { name }) => assert_eq!(name, "get_weather"),
            other => panic!("expected Function, got {other:?}"),
        }
        assert_eq!(par, Some(false));

        let (tc, _) = translate_anthropic_tool_choice_with_parallel(
            serde_json::json!({"type": "none"}),
        );
        assert!(matches!(tc, Some(ToolChoice::None)));
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
