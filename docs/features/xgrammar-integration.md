---
feature_id: xgrammar-integration
feature_name: Grammar-Constrained Decoding (llguidance, crate laiath-grammar)
status: IN_PROGRESS
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
type: feature_spec
---

# Feature: Grammar-Constrained Decoding (llguidance)

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`.
The feature_id keeps the historical name; there is no xgrammar in the code. The backend is llguidance
(`Matcher`, `ParserFactory`) and toktrie (`SimpleVob`), in the crate `laiath-grammar`. An earlier
`laiath-xgrammar` crate was deleted (`laiath-grammar/tests/recursion_depth_test.rs`).
`state.rs` = `laiath-engine/src/state.rs`.

## 1. Summary

- Status IN_PROGRESS (partial): CPU-mask constrained decoding for three request kinds works end to end on the autoregressive (AR) path. The GPU bitmask kernel, force-forward tokens, MTP/spec-decode rollback, and compile-error-to-HTTP-422 mapping exist as code or error variants but are NOT wired into the request path (section 8).
- Request kinds (`grammar.kind` extra): `response_format` (json_object / json_schema), `tool_choice_required`, `tool_choice_named`. Tool grammars are a Lark grammar of the Qwen `<tool_call>` XML envelope generated from the OpenAI `tools` array.
- Per decode step on the host: compute an llguidance token mask, set disallowed logits to `-inf`, sample (greedy or top-p), `consume_token`, then precompute the next step's mask (`state.rs`).
- A grammar request never uses MTP, DFlash2 or DSpark speculation, never joins the batched AR decode, and never takes the on-device greedy fast path; it decodes per session through the host-logits path.
- Any grammar failure inside the engine (bad `grammar.spec`, compile error, no `GrammarSystem`, mask error) downgrades the request to unconstrained sampling with a `tracing::warn!`; the client is not told.

## 2. Scope

| Piece | State | Where |
|---|---|---|
| Tokenizer adapter, parser factory, 256-entry LRU grammar cache, `GrammarSession` | implemented | `laiath-grammar/src/{tokenizer,factory,cache,session}.rs` |
| JSON-schema / json_object grammar | implemented | `laiath-grammar/src/json_schema.rs` |
| Qwen tool-call Lark generator | implemented | `laiath-grammar/src/qwen_envelope.rs` |
| API -> engine transport (`grammar.*` extras) | implemented | `laiath-api/src/engine.rs` |
| Host mask-and-sample in the AR decode path | implemented | `state.rs` |
| Grammar-guided sparse Q6_K LM head | implemented, opt-in, default OFF | `laiath-engine-base/src/model/forward/qwen/decode.rs` |
| GPU `apply_token_bitmask` kernel | kernel exists; no caller outside the kernel crate, no dedicated test | `laiath-kernels/sycl/apply_token_bitmask.cpp` |
| `compute_ff_tokens`, `rollback` | `GrammarSession` methods exist; no engine caller | `session.rs` |
| Pre-engine compile validation -> HTTP 422 `grammar_compile_failed` | NOT IMPLEMENTED (variant defined, never constructed) | `laiath-api/src/error.rs`; constructors found: none |
| Prometheus `laiath_grammar_*` metrics, log markers `grammar-session-created` etc. | NOT IMPLEMENTED | no match under `laiath/crates/**/*.rs` |

## 3. Mechanism

### 3.1 API side

- `validate_grammar_request` (OpenAI chat handler `protocol/openai/handler.rs`; the Responses handler has a mirror, `protocol/responses/handler.rs`) rejects: `response_format: json_schema` together with `tool_choice` required/named -> `GrammarConflict` (422, code `grammar_conflict`); `tool_choice` naming a function absent from `tools` -> `ToolNotFound` (422, code `tool_not_found`) (`error.rs`). It does not compile anything and does not look at `json_object`.
- `encode_grammar_extras` (`engine.rs`): `response_format` json_object / json_schema wins over tool_choice (`Text`/absent -> none). It writes `grammar.kind` and `grammar.spec` (the payload; for json_schema `{type, json_schema:{name, schema, strict}}`; for tool kinds the whole `tools` array), plus `grammar.parallel_tool_calls` only when the client set `parallel_tool_calls`, and `grammar.named_function` for named. `tool_choice` required/named with an empty `tools` array produces no grammar. `tool_choice: auto/none` produces none.
- `merge_request_extras` (`engine.rs`, shadow check ): a client-supplied extra cannot override an already-set key, so a client cannot inject `grammar.kind` itself.

### 3.2 Engine session construction

- `GrammarSystem` (one `ParserFactory` + one `GrammarCache`) is built at engine init from a second tokenizer copy and installed globally; failure is ignored and leaves grammar disabled (`laiath-engine-base/src/lib.rs`). Vocabulary comes from the model tokenizer (`LaiathTokenizerEnv`, EOS/BOS/PAD from the tokenizer, `tokenize_is_canonical = true`, `tokenizer.rs`).
- `build_grammar_session` (`state.rs`) is called once per request at slot creation (`state.rs`). It returns `None` (unconstrained) when: `grammar.kind` or `grammar.spec` is missing, `grammar.spec` is not JSON, no global `GrammarSystem`, the `tools` spec is not an array, `grammar.named_function` is missing for named, `grammar.kind` is unknown, `response_format` is `{"type":"text"}`, or llguidance/Lark compilation fails (`GrammarSession::build_from_cache` returns `Compile` when the matcher has an error, `session.rs`).
- Defaults when `grammar.parallel_tool_calls` is absent: required -> true (`tool_call+`), named -> false (`tool_call`) (`state.rs`).
- Cache key: first 16 bytes (u128) of the `crypto::Fingerprinter` fingerprint (SHA-256) of `kind || 0x00 || canonical JSON` (`cache.rs`). Kinds: `response_format`, `tool_choice:required` / `tool_choice:required:single`, `tool_choice:named:<name>` / `...:single` (`session.rs`). Canonical JSON relies on `serde_json` `preserve_order` (key order of the client payload). The cache stores the compiled `TopLevelGrammar`; each request still builds its own `Matcher` (`session.rs`). LRU capacity 256 (`cache.rs`).

### 3.3 Grammars

- JSON schema (`json_schema.rs`): `TopLevelGrammar::from_json_schema`. If `strict: true`, `additionalProperties: false` is added to every object schema (type object or having `properties`) that lacks it. `json_object` is `{"type":"object"}`. Missing `type`, missing `json_schema.schema`, or an unknown `type` -> `GrammarError::Schema`, which `build_grammar_session` downgrades to unconstrained.
- Tool calls (`qwen_envelope.rs`): `start: tool_call+` (or `tool_call`), `tool_call: "<tool_call>\n" func_any "\n</tool_call>" NL?`, one rule per function `"<function=NAME>\n" params "</function>"`, each parameter `"<parameter=KEY>\n" value "\n</parameter>\n"`. Value rule by schema: `enum` -> alternation of the literals; `boolean` -> `true|false`; `integer` -> `/-?[0-9]+/`; everything else (string, number, object, array, no type) -> a lazy terminal `/(.|\n)+/` ending before `"\n</parameter>"`, i.e. unconstrained free text. Required parameters are mandatory in declaration order; optional ones are `?` in the same order. The grammar is Qwen-specific and the engine does not check the model family before using it (`build_grammar_session` has no model gate); UNVERIFIED: behavior on non-Qwen models (Gemma 4 uses a different tool-call format, not checked).

### 3.4 Decode loop (host mask)

`sample_logits` (`state.rs`):
1. If a precomputed `pending_grammar_mask` exists, use it; else `compute_mask_or_eos()` (collapses to `{eos}` once the parser is stopped, so a single-call grammar ends cleanly instead of falling to unconstrained).
2. `apply_mask_to_logits_cpu` sets disallowed logits (index < `min(logits.len(), mask.len())`) to `-inf`; indices beyond the mask are untouched (`laiath-grammar/src/lib.rs`).
3. Sample: `Greedy` -> argmax; `TopP` -> penalties then top-p/top-k.
4. `consume_token(tok)`; on success precompute the next mask and stash it in `pending_grammar_mask`; on `consume_token` error log a warning, clear the pending mask and continue (the next call recomputes).
5. A `compute_mask_or_eos` error logs `falling back to unconstrained sample` for that step only.

The first token after prefill goes through the same function (`state.rs`; EOS logit is set to `-inf` before the mask is applied). Each later step goes through the host-logits path (`state.rs`, which passes `pending_grammar_mask` to `decode_step`). `grammar_constrained_tokens` is incremented for every sampled token while a grammar session exists, whether or not the mask succeeded. There is no explicit termination check on the grammar (`is_stopped` is not called by the engine); generation ends via EOS, which the stopped-state mask forces, or `max_tokens`.

### 3.5 Sparse LM head (opt-in)

With `LAIATH_SPARSE_LM_HEAD=1`, a Q6_K output weight, the bf16 LM-head path, and an active grammar mask, the decoder builds the row list = allowed ids + tail ids beyond the mask length (`decode.rs`); if that list is smaller than 3 % of the vocabulary it runs `laiath_esimd_dequant_matvec_q6_k_soa_bf16in_rows` only on those rows and the kernel fills the other rows with `-inf`. Source comment: "PROPOSED, not validated". Parity tests: `laiath-kernels/tests/gpu_sparse_lm_head_q6k_parity.rs`. No measured speedup is committed.

## 4. Eligibility and fallback

| Situation | Behavior | Site |
|---|---|---|
| `grammar.kind` present | `needs_grammar = true` | `state.rs` |
| MTP (Qwen / Gemma 4), DFlash2, DSpark bypass or scheduler admission | all require `!needs_grammar`; grammar requests fall to the AR scheduler path | `state.rs`; `config.rs` |
| Batched AR decode | requires `slot.grammar.is_none()` | `state.rs` |
| Batched MTP verify / draft | sessions with grammar skipped | `state.rs` |
| On-device greedy fast path | requires `slot.grammar.is_none()` | `state.rs` |
| Forced `</think>` injection (thinking budget) | skipped while a grammar is active (token would bypass the matcher) | `state.rs` |
| Compile / schema / runtime error | warn log, unconstrained sampling, request succeeds | `state.rs` |
| `GrammarSystem` not installed | unconstrained | `state.rs` |

## 5. Lifecycle

One `GrammarSession` per request, created at slot creation, stored in `RequestSlot.grammar` with `grammar_was_active` and `grammar_constrained_tokens` (`state.rs`); dropped with the slot. It is not stored in the radix cache or any session. `GrammarCache` entries persist for the process (LRU 256). The matcher is not rolled back anywhere.

## 6. Interactions

- Thinking/reasoning: the grammar mask applies from the first generated token; there is no handling that lets a `<think>` block precede constrained output (UNVERIFIED: not traced; the forced `</think>` injection is skipped, `state.rs`).
- Radix prefix cache: grammar state is per request and not cached; one comment in the engine notes an identical-prompt re-request path adjusted for grammar tests (`state.rs`), not analysed here.
- Streaming tool calls: the model emits the Qwen XML as content text; the API-side tool parser converts it (`laiath-api/src/engine.rs`, `laiath-api/src/tool_parser/qwen_xml.rs`).

## 7. Config and observability

- No CLI flag or env var turns grammar on or off; it is driven by request fields (`response_format`, `tool_choice`, `parallel_tool_calls`). Only env knob: `LAIATH_SPARSE_LM_HEAD=1` (section 3.5).
- Observability: `laiath_metrics.features.m6_grammar_active` (bool) and `m6_grammar_constrained` (u32 count) in the OpenAI chat response body (`laiath-engine/src/state.rs` -> ABI `RFeatureTrace` `laiath-engine-abi/src/lib.rs` -> `laiath-api/src/engine.rs`, serialized at `protocol/openai/handler.rs`). Whether the streaming and Anthropic paths carry it: UNVERIFIED (`anthropic/handler.rs` uses a default trace).
- Log lines (all `tracing::warn!`, emitted in the engine cdylib; source notes they may be dropped until cdylib tracing forwarding exists, `state.rs`): `grammar.spec failed to parse`, `grammar system not initialised`, `grammar response_format compile failed`, `grammar tool_choice_required compile failed`, `grammar tool_choice_named compile failed`, `grammar compute_mask_or_eos failed`, `grammar consume_token(..) failed`, `unknown grammar.kind`.

## 8. Limits

- Compile and runtime errors are silent to the client; the response may violate the requested schema. `ApiError::GrammarCompileFailed` (422) is defined but nothing constructs it.
- Free-text tool parameters (string, number, object, array) are not constrained to a JSON value; only enums, booleans and integers are (section 3.3).
- No speculative decoding or batching with grammar; per-step cost is a host llguidance mask + CPU logits mask (the sparse head and GPU bitmask kernel are not the default path).
- The GPU mask kernel and `compute_ff_tokens`/`rollback` are unused by the engine; MTP-with-grammar does not exist.
- The cache key is 64 bits; a collision would serve the wrong compiled grammar (no equality check on hit, `cache.rs`).
- Tool grammar is Qwen-envelope only.

## 9. Tests

- `laiath-grammar/src/{lib,session,cache,factory,qwen_envelope}.rs` (`#[cfg(test)]`; fixtures in `laiath-grammar/tests/fixtures/`), `laiath-grammar/tests/recursion_depth_test.rs`.
- `laiath-api/src/engine.rs` `grammar_extras_tests` (extras encoding), `laiath-api/src/error.rs` (error codes), `laiath-api/tests/e2e_tool_call_scenarios.rs`, `streaming_tool_calls_test.rs`, `mock_engine_test.rs`.
- GPU (need a device): `laiath-kernels/tests/gpu_sparse_lm_head_q6k_parity.rs`.
