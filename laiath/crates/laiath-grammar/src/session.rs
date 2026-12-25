// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Per-request grammar session. Thin wrapper over [`llguidance::Matcher`]
//! with convenience constructors for the three gate types the API exposes:
//!
//! - `tool_choice="required"` — grammar derived from the full `tools[]` array
//! - `tool_choice={type:function,name:X}` — grammar narrowed to one function
//! - `response_format` — JSON-schema structured output

use std::sync::Arc;

use llguidance::{api::TopLevelGrammar, Matcher};
use serde_json::Value;
use toktrie::{SimpleVob, TokenId};

use crate::{
    cache::{keyed_schema_hash, GrammarCache},
    factory::GrammarSystem,
    json_schema::{response_format_base_schema, response_format_payload_to_grammar},
    qwen_envelope::{tools_to_lark_ext, tools_to_lark_named_ext},
    GrammarError,
};

/// A per-request grammar state machine. Each session owns exactly one
/// `Matcher` plus the schema-hash key that identifies the compiled
/// grammar in the shared cache.
pub struct GrammarSession {
    matcher: Matcher,
    schema_key: u128,
}

impl GrammarSession {
    /// Build a session for `tool_choice="required"`. When `parallel=true`
    /// the grammar accepts one or more tool_call blocks (`tool_call+`);
    /// when `parallel=false` it accepts exactly one (`tool_call`),
    /// matching the OpenAI `parallel_tool_calls=false` semantic.
    pub fn for_tool_choice_required(
        system: &GrammarSystem,
        tools: &[Value],
        parallel: bool,
    ) -> Result<Self, GrammarError> {
        let key_input = Value::Array(tools.to_vec());
        let key_kind = if parallel {
            "tool_choice:required"
        } else {
            "tool_choice:required:single"
        };
        let key = keyed_schema_hash(key_kind, &key_input);
        let single = !parallel;
        Self::build_from_cache(system, system.cache(), key, move || {
            let lark = tools_to_lark_ext(tools, single)?;
            Ok(TopLevelGrammar::from_lark(lark))
        })
    }

    /// Build a session for `tool_choice={type:function,name:X}`. See
    /// [`for_tool_choice_required`] for the `parallel` semantics.
    pub fn for_tool_choice_named(
        system: &GrammarSystem,
        tools: &[Value],
        name: &str,
        parallel: bool,
    ) -> Result<Self, GrammarError> {
        let key_input = Value::Array(tools.to_vec());
        let key_kind = if parallel {
            format!("tool_choice:named:{name}")
        } else {
            format!("tool_choice:named:{name}:single")
        };
        let key = keyed_schema_hash(&key_kind, &key_input);
        let name = name.to_string();
        let single = !parallel;
        Self::build_from_cache(system, system.cache(), key, move || {
            let lark = tools_to_lark_named_ext(tools, &name, single)?;
            Ok(TopLevelGrammar::from_lark(lark))
        })
    }

    /// Build a session for an OpenAI `response_format` payload. Returns
    /// `Ok(None)` for `{"type":"text"}` which is a no-op.
    pub fn for_response_format(
        system: &GrammarSystem,
        payload: &Value,
    ) -> Result<Option<Self>, GrammarError> {
        let base = match response_format_base_schema(payload) {
            Some(v) => v,
            None => return Ok(None),
        };
        let key = keyed_schema_hash("response_format", &base);
        let payload = payload.clone();
        let compiled = response_format_payload_to_grammar(&payload)?;
        let Some(_preflight) = compiled else {
            return Ok(None);
        };
        // Re-run the builder through the cache to share identical payloads.
        let session = Self::build_from_cache(system, system.cache(), key, move || {
            let g = response_format_payload_to_grammar(&payload)?;
            g.ok_or_else(|| GrammarError::Schema("response_format resolved to no-op".into()))
        })?;
        Ok(Some(session))
    }

    fn build_from_cache(
        system: &GrammarSystem,
        cache: &Arc<GrammarCache>,
        key: u128,
        build_fn: impl FnOnce() -> Result<TopLevelGrammar, GrammarError>,
    ) -> Result<Self, GrammarError> {
        let grammar = cache.get_or_build(key, build_fn)?;
        let parser = system
            .factory()
            .create_parser((*grammar).clone());
        let matcher = Matcher::new(parser);
        if let Some(err) = matcher.get_error() {
            return Err(GrammarError::Compile(err));
        }
        Ok(Self {
            matcher,
            schema_key: key,
        })
    }

    /// Returns the schema-hash key this session was built with. Used by
    /// the metrics layer to track cache hit rates across requests.
    pub fn schema_key(&self) -> u128 {
        self.schema_key
    }

    /// Compute the set of currently-allowed tokens.
    pub fn compute_mask(&mut self) -> Result<SimpleVob, GrammarError> {
        self.matcher
            .compute_mask()
            .map_err(|e| GrammarError::Runtime(format!("compute_mask failed: {e}")))
    }

    /// Like `compute_mask` but returns only `{eos}` if the parser has
    /// already reached a stopped state.
    pub fn compute_mask_or_eos(&mut self) -> Result<SimpleVob, GrammarError> {
        self.matcher
            .compute_mask_or_eos()
            .map_err(|e| GrammarError::Runtime(format!("compute_mask_or_eos failed: {e}")))
    }

    /// Advance the parser by a single token.
    pub fn consume_token(&mut self, token: TokenId) -> Result<(), GrammarError> {
        self.matcher
            .consume_token(token)
            .map_err(|e| GrammarError::Runtime(format!("consume_token failed: {e}")))
    }

    /// Advance the parser by a batch of tokens.
    pub fn consume_tokens(&mut self, tokens: &[TokenId]) -> Result<(), GrammarError> {
        self.matcher
            .consume_tokens(tokens)
            .map_err(|e| GrammarError::Runtime(format!("consume_tokens failed: {e}")))
    }

    /// Tokens llguidance will force next (no sampling needed).
    pub fn compute_ff_tokens(&mut self) -> Vec<TokenId> {
        self.matcher.compute_ff_tokens()
    }

    /// Roll back `n` tokens — used by MTP verification in slice-4 when a
    /// draft token is rejected. Underlying `Matcher::rollback` is wired
    /// now so slice-4 only has to drive it from the spec-decode loop.
    ///
    /// WARNING: with llguidance 1.9.1 a rollback followed by a different branch can
    /// reuse a stale token mask (upstream #390, fixed after 1.9.1). Do not call it
    /// from the engine until llguidance is bumped past that fix.
    pub fn rollback(&mut self, n: usize) -> Result<(), GrammarError> {
        self.matcher
            .rollback(n)
            .map_err(|e| GrammarError::Runtime(format!("rollback failed: {e}")))
    }

    /// True once the parser has reached an accepting stop state (or has
    /// errored out — callers should also check `is_error`).
    pub fn is_stopped(&self) -> bool {
        self.matcher.is_stopped()
    }

    /// True if the parser is currently in a state where EOS would be
    /// accepted — i.e. emitting EOS now closes the grammar cleanly.
    pub fn is_accepting(&mut self) -> Result<bool, GrammarError> {
        self.matcher
            .is_accepting()
            .map_err(|e| GrammarError::Runtime(format!("is_accepting failed: {e}")))
    }

    /// True if the matcher is in a terminal error state. A user of this
    /// session should surface a 422 if this becomes true mid-decode.
    pub fn is_error(&self) -> bool {
        self.matcher.is_error()
    }

    /// Error string if `is_error` is true.
    pub fn error_message(&self) -> Option<String> {
        self.matcher.get_error()
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M6-grammar
    // (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

    use super::*;
    use crate::factory::GrammarSystem;
    use serde_json::json;

    fn weather_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                }
            }
        })]
    }

    /// Drive the scenario_03 real-Qwen output through a freshly built
    /// session backed by llguidance's single-byte approximate tokenizer.
    /// Every byte of the body must be accepted.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn compute_mask_accepts_scenario03_snapshot() {
        let system = GrammarSystem::for_tests().unwrap();
        let mut session =
            GrammarSession::for_tool_choice_required(&system, &weather_tools(), true).unwrap();

        let body = include_str!("../tests/fixtures/scenario_03_snapshot/body.txt")
            .replace("\r\n", "\n");
        let tokens = system.tok_env().tokenize(&body);

        let mut idx = 0usize;
        while idx < tokens.len() {
            let mask = session.compute_mask().expect("compute_mask");
            let t = tokens[idx];
            assert!(
                mask.is_allowed(t),
                "token {t} at offset {idx} of {} was not allowed",
                tokens.len()
            );
            session.consume_token(t).expect("consume_token");
            idx += 1;

            let ff = session.compute_ff_tokens();
            if !ff.is_empty() {
                let end = (idx + ff.len()).min(tokens.len());
                assert_eq!(
                    &tokens[idx..end],
                    &ff[..end - idx],
                    "ff tokens diverge at offset {idx}"
                );
                session.consume_tokens(&ff).expect("consume_tokens");
                idx += ff.len();
            }
        }
    }

    /// Drive a session through exactly one complete `<tool_call>...</tool_call>\n`
    /// envelope (the byte sequence the model actually emits — note the trailing
    /// newline matched by the grammar's `tool_call: ... NL?`) using the
    /// approximate single-byte tokenizer, mirroring the
    /// `compute_mask`/`consume_token`/`compute_ff_tokens` walk used by
    /// `compute_mask_accepts_scenario03_snapshot`. Returns the session
    /// positioned right after the first tool_call so the caller can probe the
    /// next-token masks.
    fn drive_one_tool_call(parallel: bool) -> (GrammarSystem, GrammarSession) {
        let system = GrammarSystem::for_tests().unwrap();
        let mut session =
            GrammarSession::for_tool_choice_required(&system, &weather_tools(), parallel).unwrap();

        // The fixture body has no trailing newline; the real envelope ends in
        // "</tool_call>\n". Append the NL so the single grammar fully reduces
        // and the parser commits to its terminal (stopped) state.
        let body = include_str!("../tests/fixtures/scenario_03_snapshot/body.txt")
            .replace("\r\n", "\n")
            + "\n";
        let tokens = system.tok_env().tokenize(&body);

        let mut idx = 0usize;
        while idx < tokens.len() {
            // Once the single grammar reaches its terminal state, compute_mask
            // refuses to extend (Err); that is exactly the divergence the
            // *_terminal_state test below asserts. Stop driving at that point.
            let mask = match session.compute_mask() {
                Ok(m) => m,
                Err(_) => break,
            };
            let t = tokens[idx];
            assert!(
                mask.is_allowed(t),
                "token {t} at offset {idx} of {} was not allowed",
                tokens.len()
            );
            session.consume_token(t).expect("consume_token");
            idx += 1;

            let ff = session.compute_ff_tokens();
            if !ff.is_empty() {
                let end = (idx + ff.len()).min(tokens.len());
                session.consume_tokens(&ff).expect("consume_tokens");
                idx += end - idx;
            }
        }
        (system, session)
    }

    /// ROOT-CAUSE REPRO for `parallel_tool_calls=false` not being enforced.
    ///
    /// After one complete `</tool_call>\n` the single (`start: tool_call`)
    /// parser commits to its terminal stopped state (`StopReason::NoExtension`).
    /// At that state plain `compute_mask()` returns **Err** ("parser stopped in
    /// compute_mask"). The engine's `sample_logits` Err-arm (state.rs) treats
    /// that as a failure and falls back to UNCONSTRAINED sampling, leaving the
    /// model free to open a SECOND `<tool_call>` — the observed 2-calls bug.
    ///
    /// `compute_mask_or_eos()` instead returns `Ok({eos})` at the stopped
    /// state, which masks the logits down to EOS and forces exactly one call.
    /// This is the divergence the decode path must rely on.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn single_call_compute_mask_errs_but_or_eos_forces_eos_at_terminal_state() {
        let (system, mut session) = drive_one_tool_call(/* parallel */ false);

        let eos = system.tok_env().tok_trie().eos_token();
        let open_byte = system.tok_env().tokenize("<")[0];

        // After exactly one complete tool_call the single grammar is stopped.
        assert!(
            session.is_stopped(),
            "single tool_call parser must be stopped after one complete call"
        );

        // FIX: on the (fresh) terminal-state matcher, compute_mask_or_eos
        // returns Ok({eos}) — it masks logits down to EOS so decoding stops
        // after one call and does NOT allow opening a 2nd <tool_call>.
        // (Probe this BEFORE compute_mask: a failed compute_mask poisons the
        // matcher into a terminal Error state.)
        let or_eos = session
            .compute_mask_or_eos()
            .expect("compute_mask_or_eos must succeed at the terminal state");
        assert!(
            or_eos.is_allowed(eos),
            "compute_mask_or_eos must allow EOS at the terminal state"
        );
        assert!(
            !or_eos.is_allowed(open_byte),
            "compute_mask_or_eos must forbid a 2nd <tool_call> at the terminal state"
        );

        // BUG: on an independent session at the same terminal state, plain
        // compute_mask errors out. In the engine that Err downgrades to
        // UNCONSTRAINED sampling, which is what lets a 2nd call through.
        let (_system2, mut session2) = drive_one_tool_call(/* parallel */ false);
        assert!(session2.is_stopped());
        let plain = session2.compute_mask();
        assert!(
            plain.is_err(),
            "compute_mask must Err at the terminal state (got {plain:?}); \
             this Err is what unconstrains decoding and lets a 2nd call through"
        );
    }

    /// NO-REGRESSION GUARD: with `parallel_tool_calls=true`
    /// (`start: tool_call+`) the parser is NOT terminal after one call, so the
    /// fix (`compute_mask_or_eos`) behaves exactly like `compute_mask` and
    /// STILL permits a 2nd `<tool_call>`. The fix must not truncate legitimate
    /// parallel calls.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parallel_mask_or_eos_still_permits_second_call() {
        let (system, mut session) = drive_one_tool_call(/* parallel */ true);

        let open_byte = system.tok_env().tokenize("<")[0];

        // tool_call+ is continuable: one call does not stop the parser.
        assert!(
            !session.is_stopped(),
            "parallel tool_call+ parser must NOT be stopped after one call"
        );

        // The fix (compute_mask_or_eos) still permits a 2nd <tool_call>.
        let or_eos = session.compute_mask_or_eos().expect("compute_mask_or_eos");
        assert!(
            or_eos.is_allowed(open_byte),
            "compute_mask_or_eos must still permit a 2nd <tool_call> for parallel=true"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn response_format_json_schema_round_trip() {
        let system = GrammarSystem::for_tests().unwrap();
        let payload = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "person",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": { "name": {"type": "string"} },
                    "required": ["name"]
                }
            }
        });
        let mut session = GrammarSession::for_response_format(&system, &payload)
            .expect("build")
            .expect("not a no-op");

        let body = r#"{"name":"alice"}"#;
        let tokens = system.tok_env().tokenize(body);
        let mut idx = 0usize;
        while idx < tokens.len() {
            let mask = session.compute_mask().unwrap();
            let t = tokens[idx];
            assert!(
                mask.is_allowed(t),
                "token {t} at offset {idx} rejected; already consumed {idx} bytes"
            );
            session.consume_token(t).unwrap();
            idx += 1;

            let ff = session.compute_ff_tokens();
            if !ff.is_empty() {
                let end = (idx + ff.len()).min(tokens.len());
                assert_eq!(&tokens[idx..end], &ff[..end - idx]);
                session.consume_tokens(&ff).unwrap();
                idx += ff.len();
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cache_hits_on_same_schema_hash() {
        let system = GrammarSystem::for_tests().unwrap();
        let tools = weather_tools();
        let s1 = GrammarSession::for_tool_choice_required(&system, &tools, true).unwrap();
        let s2 = GrammarSession::for_tool_choice_required(&system, &tools, true).unwrap();
        assert_eq!(s1.schema_key(), s2.schema_key());
        // Second build should have been served out of the cache — there is
        // still only one entry.
        assert_eq!(system.cache().len(), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn named_function_mismatch_errors() {
        let system = GrammarSystem::for_tests().unwrap();
        let res =
            GrammarSession::for_tool_choice_named(&system, &weather_tools(), "not_a_tool", true);
        match res {
            Ok(_) => panic!("expected error for missing tool"),
            Err(e) => assert!(format!("{e}").contains("not found")),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn response_format_text_is_no_op() {
        let system = GrammarSystem::for_tests().unwrap();
        let payload = json!({"type":"text"});
        let got = GrammarSession::for_response_format(&system, &payload).unwrap();
        assert!(got.is_none());
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use serde_json::json;

    fn json_object_session() -> (GrammarSystem, GrammarSession) {
        let system = GrammarSystem::for_tests().unwrap();
        let session = GrammarSession::for_response_format(&system, &json!({"type": "json_object"}))
            .expect("build")
            .expect("not a no-op");
        (system, session)
    }

    /// Poison the matcher: 'Z' is not a legal first byte of a JSON object.
    fn poisoned_session() -> GrammarSession {
        let (system, mut s) = json_object_session();
        let z = system.tok_env().tokenize("Z")[0];
        assert!(s.consume_token(z).is_err());
        s
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_consume_token_rejects_illegal_byte_and_sets_error() {
        let s = poisoned_session();
        assert!(s.is_error());
        assert!(s.error_message().is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_consume_tokens_rejects_illegal_batch() {
        let (system, mut s) = json_object_session();
        let toks = system.tok_env().tokenize("Z");
        let e = s.consume_tokens(&toks).unwrap_err();
        assert!(format!("{e}").contains("consume_tokens failed"), "{e}");
        assert!(s.is_error());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_compute_mask_or_eos_errs_on_errored_matcher() {
        let mut s = poisoned_session();
        let e = s.compute_mask_or_eos().unwrap_err();
        assert!(format!("{e}").contains("compute_mask_or_eos failed"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_rollback_ok_then_err_beyond_history() {
        let (system, mut s) = json_object_session();
        let open = system.tok_env().tokenize("{")[0];
        s.consume_token(open).unwrap();
        s.rollback(1).expect("rollback of one consumed token");
        let e = s.rollback(1000).unwrap_err();
        assert!(format!("{e}").contains("rollback failed"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_is_accepting_false_then_true_and_err_on_error() {
        let (system, mut s) = json_object_session();
        assert!(!s.is_accepting().unwrap());
        for t in system.tok_env().tokenize("{}") {
            s.consume_token(t).unwrap();
        }
        assert!(s.is_accepting().unwrap());
        let mut bad = poisoned_session();
        let e = bad.is_accepting().unwrap_err();
        assert!(format!("{e}").contains("is_accepting failed"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp27b1_named_single_builds_and_keys_differ_from_parallel() {
        let system = GrammarSystem::for_tests().unwrap();
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}
        })];
        let a = GrammarSession::for_tool_choice_named(&system, &tools, "f", false).unwrap();
        let b = GrammarSession::for_tool_choice_named(&system, &tools, "f", true).unwrap();
        assert_ne!(a.schema_key(), b.schema_key());
        assert_eq!(system.cache().len(), 2);
    }
}
