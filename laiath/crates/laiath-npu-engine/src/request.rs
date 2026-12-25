// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `REngineRequest` -> driver job (plan.md §4.2): refusals, prompt tokenisation
//! with laiath-model, sampling parameter mapping and the context check.

use abi_stable::std_types::RVec;
use laiath_engine_abi::{
    REngineRequest, RKv, RKvVariantVariant, RMirostatVariant, RResponseFormatVariant,
    RRoleVariant, RToolChoiceVariant, RContentPartVariant,
};
use laiath_model::tokenizer::{ChatMessage, Tokenizer};

use crate::driver::{JobSpec, Sampling};

fn unsupported(what: &str) -> String {
    format!("NPU engine: {what} is not supported on the NPU path")
}

fn extra<'a>(extras: &'a RVec<RKv>, key: &str) -> Option<&'a RKv> {
    extras.iter().find(|kv| kv.key.as_str() == key)
}

fn truthy(s: &str) -> bool {
    matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "y")
}

/// Bool or truthy-string extras flag; absent = false.
fn extras_flag(extras: &RVec<RKv>, key: &str) -> bool {
    match extra(extras, key).map(|kv| kv.value.as_enum()) {
        Some(Ok(RKvVariantVariant::Bool(b))) => *b,
        Some(Ok(RKvVariantVariant::String(s))) => truthy(s.as_str()),
        _ => false,
    }
}

/// Tri-state `engine.thinking`: absent = `None` (template default).
fn extras_thinking(extras: &RVec<RKv>) -> Option<bool> {
    match extra(extras, "engine.thinking")?.value.as_enum() {
        Ok(RKvVariantVariant::Bool(b)) => Some(*b),
        Ok(RKvVariantVariant::String(s)) => Some(truthy(s.as_str())),
        _ => None,
    }
}

fn extras_nonempty_string(extras: &RVec<RKv>, key: &str) -> bool {
    matches!(
        extra(extras, key).map(|kv| kv.value.as_enum()),
        Some(Ok(RKvVariantVariant::String(s))) if !s.as_str().is_empty()
    )
}

/// Client seed: extras `engine.seed` (Int, or a String that parses as a
/// non-negative i64) first; `None` when the key is absent or unusable.
fn extras_seed(extras: &RVec<RKv>) -> Option<u64> {
    match extra(extras, "engine.seed")?.value.as_enum() {
        Ok(RKvVariantVariant::Int(i)) if *i >= 0 => Some(*i as u64),
        Ok(RKvVariantVariant::String(s)) => s.as_str().trim().parse::<i64>().ok().filter(|v| *v >= 0).map(|v| v as u64),
        _ => None,
    }
}

/// First unsupported feature of the request, as the full error text.
pub fn check_supported(req: &REngineRequest) -> Result<(), String> {
    if !req.tools.is_empty() {
        return Err(unsupported("tools"));
    }
    if matches!(
        req.tool_choice.as_enum(),
        Ok(RToolChoiceVariant::Required) | Ok(RToolChoiceVariant::Function { .. })
    ) {
        return Err(unsupported("tool_choice"));
    }
    if matches!(
        req.response_format.as_enum(),
        Ok(RResponseFormatVariant::JsonObject) | Ok(RResponseFormatVariant::JsonSchema { .. })
    ) {
        return Err(unsupported("response_format"));
    }
    if matches!(req.mirostat.as_enum(), Ok(RMirostatVariant::V1 { .. }) | Ok(RMirostatVariant::V2 { .. })) {
        return Err(unsupported("mirostat"));
    }
    if req.extras.iter().any(|kv| kv.key.as_str().starts_with("grammar.")) {
        return Err(unsupported("grammar"));
    }
    if extras_nonempty_string(&req.extras, "engine.allowed_token_ids") {
        return Err(unsupported("allowed_token_ids"));
    }
    let top_logprobs = matches!(
        extra(&req.extras, "engine.top_logprobs").map(|kv| kv.value.as_enum()),
        Some(Ok(RKvVariantVariant::Int(n))) if *n > 0
    );
    if extras_flag(&req.extras, "engine.logprobs") || top_logprobs {
        return Err(unsupported("logprobs"));
    }
    if !req.session_id.as_str().is_empty()
        || ["engine.lineage_session_id", "engine.cpw_session_id", "engine.plan_id"]
            .iter()
            .any(|k| extras_nonempty_string(&req.extras, k))
    {
        return Err(unsupported("cache reuse (session / prefix)"));
    }
    Ok(())
}

/// Flatten the messages to chat messages; refuses image / audio / tool parts.
fn chat_messages(req: &REngineRequest) -> Result<Vec<ChatMessage>, String> {
    let mut out = Vec::with_capacity(req.messages.len());
    for msg in req.messages.iter() {
        if msg.tool_calls.as_ref().into_option().is_some_and(|t| !t.is_empty()) {
            return Err(unsupported("tool calls"));
        }
        let mut text = String::new();
        for part in msg.content.iter() {
            match part.as_enum() {
                Ok(RContentPartVariant::Text(s)) => {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(s.as_str());
                }
                Ok(RContentPartVariant::ImageUrl { .. }) | Ok(RContentPartVariant::ImageBytes { .. }) => {
                    return Err(unsupported("image content"));
                }
                Ok(RContentPartVariant::Audio { .. }) => return Err(unsupported("audio content")),
                Ok(RContentPartVariant::VideoFrames { .. }) => return Err(unsupported("video content")),
                _ => return Err(unsupported("tool result content")),
            }
        }
        out.push(match msg.role.as_enum() {
            Ok(RRoleVariant::System) => ChatMessage::system(text),
            // ABI 0.33 appended Developer; before it the API sent User.
            Ok(RRoleVariant::User) | Ok(RRoleVariant::Developer) => ChatMessage::user(text),
            Ok(RRoleVariant::Assistant) => ChatMessage::assistant(text),
            _ => return Err(unsupported("tool messages")),
        });
    }
    Ok(out)
}

/// Resolve `max_tokens` against `n_ctx`. An explicit `max_tokens` that does not
/// fit is refused (`NPU engine: context <n> exceeds n_ctx <m>`); an implicit one
/// (api default) is clamped to the room left.
pub fn check_context(prompt_len: usize, max_tokens: u32, n_ctx: u32, explicit: bool) -> Result<u32, String> {
    let want = max_tokens.max(1) as usize;
    let room = (n_ctx as usize).saturating_sub(prompt_len);
    if room == 0 || (explicit && prompt_len + want > n_ctx as usize) {
        return Err(format!("NPU engine: context {} exceeds n_ctx {}", prompt_len + want, n_ctx));
    }
    Ok(want.min(room) as u32)
}

/// Validate and tokenise `req` into a driver job.
pub fn prepare(req: &REngineRequest, tok: &Tokenizer, n_ctx: u32) -> Result<JobSpec, String> {
    check_supported(req)?;
    let msgs = chat_messages(req)?;
    let prompt = if extras_flag(&req.extras, "engine.raw_prompt") {
        // Raw prompt: the last message's text, no template, no bos (g-special).
        let last = msgs.last().map(|m| m.content.as_str()).unwrap_or("");
        tok.encode(last)
    } else {
        tok.apply_chat_template_checked(&msgs, true, extras_thinking(&req.extras))
            .map_err(|e| format!("NPU engine: chat template render failed: {e}"))?
    };
    if prompt.is_empty() {
        return Err("NPU engine: empty prompt".to_string());
    }
    let explicit = extras_flag(&req.extras, "engine.max_tokens_explicit");
    let max_tokens = check_context(prompt.len(), req.max_tokens, n_ctx, explicit)?;
    Ok(JobSpec {
        prompt,
        max_tokens,
        stop: req.stop.iter().map(|s| s.to_string()).collect(),
        sampling: Sampling {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            seed: if extra(&req.extras, "engine.seed").is_some() {
                extras_seed(&req.extras)
            } else {
                req.seed.into_option()
            },
        },
        deadline_ms: req.deadline_ms.into_option(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use abi_stable::nonexhaustive_enum::NonExhaustive;
    use abi_stable::std_types::{ROption, RString};
    use laiath_engine_abi::{RContentPart, RMessage, RToolSpec};

    fn base_req() -> REngineRequest {
        let part: RContentPart = NonExhaustive::new(RContentPartVariant::Text(RString::from("hi")));
        REngineRequest {
            priority: 1,
            session_id: RString::new(),
            messages: vec![RMessage {
                role: NonExhaustive::new(RRoleVariant::User),
                content: vec![part].into(),
                tool_calls: ROption::RNone,
                tool_call_id: ROption::RNone,
                name: ROption::RNone,
                reasoning_content: ROption::RNone,
            }]
            .into(),
            max_tokens: 16,
            stop: RVec::new(),
            seed: ROption::RNone,
            deadline_ms: ROption::RNone,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            mirostat: NonExhaustive::new(RMirostatVariant::Off),
            tools: RVec::new(),
            tool_choice: NonExhaustive::new(RToolChoiceVariant::Auto),
            response_format: NonExhaustive::new(RResponseFormatVariant::None),
            extras: RVec::new(),
        }
    }

    fn kv(key: &str, v: RKvVariantVariant) -> RKv {
        RKv { key: RString::from(key), value: NonExhaustive::new(v) }
    }

    fn refused(r: &REngineRequest) -> String {
        check_supported(r).expect_err("request must be refused")
    }

    #[test]
    fn refuses_unsupported() {
        assert_eq!(check_supported(&base_req()), Ok(()));

        let mut r = base_req();
        let img: laiath_engine_abi::RContentPart = NonExhaustive::new(RContentPartVariant::ImageUrl {
            url: RString::from("http://x/i.png"),
            detail: ROption::RNone,
        });
        r.messages[0].content.push(img);
        assert!(!r.messages.is_empty());
        let e = chat_messages(&r).err().expect("image part");
        assert_eq!(e, "NPU engine: image content is not supported on the NPU path");

        let mut r = base_req();
        r.response_format = NonExhaustive::new(RResponseFormatVariant::JsonObject);
        assert_eq!(refused(&r), "NPU engine: response_format is not supported on the NPU path");

        let mut r = base_req();
        r.extras.push(kv("engine.logprobs", RKvVariantVariant::String(RString::from("true"))));
        assert_eq!(refused(&r), "NPU engine: logprobs is not supported on the NPU path");

        let mut r = base_req();
        r.tools.push(RToolSpec {
            name: RString::from("f"),
            description: ROption::RNone,
            parameters_json_schema: RString::from("{}"),
            response_json_schema: RString::new(),
        });
        assert_eq!(refused(&r), "NPU engine: tools is not supported on the NPU path");

        let mut r = base_req();
        r.session_id = RString::from("s1");
        assert!(refused(&r).starts_with("NPU engine: cache reuse"));
        let mut r = base_req();
        r.extras.push(kv("engine.plan_id", RKvVariantVariant::String(RString::from("p"))));
        assert!(refused(&r).starts_with("NPU engine: cache reuse"));

        let mut r = base_req();
        r.extras.push(kv("grammar.kind", RKvVariantVariant::String(RString::from("regex"))));
        assert_eq!(refused(&r), "NPU engine: grammar is not supported on the NPU path");
    }

    #[test]
    fn developer_role_is_user_and_tool_refused() {
        let mut r = base_req();
        r.messages[0].role = NonExhaustive::new(RRoleVariant::Developer);
        let dev = chat_messages(&r).expect("developer accepted");
        let user = chat_messages(&base_req()).expect("user accepted");
        assert_eq!(dev.len(), 1);
        assert_eq!(dev[0].role, user[0].role);
        assert_eq!(dev[0].content, user[0].content);

        let mut r = base_req();
        r.messages[0].role = NonExhaustive::new(RRoleVariant::Tool);
        assert_eq!(chat_messages(&r).err().expect("tool refused"), unsupported("tool messages"));
    }

    #[test]
    fn refuses_allowed_token_ids() {
        let mut r = base_req();
        r.extras.push(kv("engine.allowed_token_ids", RKvVariantVariant::String(RString::from("1,2,3"))));
        assert_eq!(refused(&r), "NPU engine: allowed_token_ids is not supported on the NPU path");
        let mut r = base_req();
        r.extras.push(kv("engine.allowed_token_ids", RKvVariantVariant::String(RString::new())));
        assert_eq!(check_supported(&r), Ok(()));
    }

    #[test]
    fn seed_from_extras() {
        assert_eq!(extras_seed(&base_req().extras), None);
        let mut r = base_req();
        r.extras.push(kv("engine.seed", RKvVariantVariant::String(RString::from("77"))));
        assert_eq!(extras_seed(&r.extras), Some(77));
        let mut r = base_req();
        r.extras.push(kv("engine.seed", RKvVariantVariant::Int(77)));
        assert_eq!(extras_seed(&r.extras), Some(77));
        let mut r = base_req();
        r.extras.push(kv("engine.seed", RKvVariantVariant::Int(-5)));
        assert_eq!(extras_seed(&r.extras), None);
        let mut r = base_req();
        r.extras.push(kv("engine.seed", RKvVariantVariant::String(RString::from("abc"))));
        assert_eq!(extras_seed(&r.extras), None);
    }

    #[test]
    fn context_exceeds() {
        // explicit max_tokens that does not fit is refused with the plan text
        assert_eq!(
            check_context(4090, 16, 4096, true),
            Err("NPU engine: context 4106 exceeds n_ctx 4096".to_string())
        );
        assert_eq!(check_context(100, 16, 4096, true), Ok(16));
        // implicit max_tokens is clamped to the room left
        assert_eq!(check_context(4090, 4096, 4096, false), Ok(6));
        // a prompt that fills n_ctx has no room either way
        assert!(check_context(4096, 16, 4096, false).is_err());
    }

    #[test]
    fn gguf_tokens() {
        let path = std::env::var("LAIATH_NPU_TEST_GGUF")
            .unwrap_or_else(|_| laiath_test_meta::model_path_str("Qwen4-4B-NPU/qwen4-4b-dsl-q4g128.gguf"));
        let g = laiath_model::gguf::GgufFile::open(&path)
            .unwrap_or_else(|e| panic!("test GGUF {path} cannot be opened: {e:?}"));
        let tok = Tokenizer::from_gguf(&g).unwrap_or_else(|e| panic!("tokenizer: {e:#}"));
        let text = "The capital of France is";
        let ids = tok.encode(text);
        assert_eq!(ids, vec![760, 6511, 314, 9338, 369]);
        assert_eq!(tok.decode(&ids), text);
        assert!(tok.eos_like_ids().contains(&248044));
        assert!(tok.is_eos_like(248046), "<|im_end|> must stop");
    }
}
