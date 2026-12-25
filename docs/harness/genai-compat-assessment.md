---
id: genai-compat-assessment
spec_id: genai-compat-assessment
type: design
domain: [api, architecture, openvino, genai]
tags: [openvino-genai, api-design, refactor, boundary-audit, llm-pipeline, streamer, engine-request]
status: active
audit_verdict: N/A
related: [authoritative-architecture]
lifecycle: CANONICAL
authority_policy: OBSERVED_BEHAVIOR
---

# OpenVINO GenAI API Compatibility Assessment

> Assessment of what it takes to support the OpenVINO GenAI API as a third API frontend for
> LAIATH, with a recommended refactor plan that pays for itself independently of GenAI.
> Tracking issue: #48. Analysis frozen against code snapshot: 2026-04-25.

---

## 1. What OpenVINO GenAI Actually Is

A thin C++/Python library on top of OpenVINO Runtime. Narrow public surface:

| Class | Role |
|---|---|
| `LLMPipeline` | Constructor takes a model directory. `generate()` overloaded on string / `ChatHistory` / pre-tokenized IDs. |
| `GenerationConfig` | Rich sampling: `max_new_tokens`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `stop_strings`, `stop_token_ids`, beam-search family, `logprobs`, `structured_output_config`, LoRA adapters, speculative-decoding knobs. |
| `StreamerBase` | Callback interface: `write(token_id) -> StreamingStatus { RUNNING \| STOP \| CANCEL }`. |
| `Tokenizer` | IR-compiled (`openvino_tokenizer.xml`), not JSON-based. |
| `ContinuousBatchingPipeline` | `add_request(id, ...) / step() / has_non_finished_requests()` |
| C ABI | `src/c/include/openvino/genai/c/llm_pipeline.h` — opaque-handle `ov_genai_llm_pipeline` with create/generate/start_chat/finish_chat/free + streamer callback struct. |

**Two constraints for planning:**

1. **HTTP is not in GenAI itself.** OpenAI-compatible REST is served by OVMS (OpenVINO Model Server)
   which wraps `ContinuousBatchingPipeline`. HTTP-level GenAI compatibility is essentially what
   LAIATH's OpenAI handler already delivers.

2. **Model format is OpenVINO IR** via `optimum-cli export openvino`. GGUF is demo-only, not a
   first-class runtime loader path.

---

## 2. LAIATH Boundary Audit

Mapping is unusually clean:

| GenAI concept | LAIATH | Quality |
|---|---|---|
| `LLMPipeline` | `laiath-api::engine::Engine` + `laiath-core::forward` | ✅ clean |
| `StreamerBase` | `TokenEvent` mpsc at `engine.rs:50-61` | ✅ already API-neutral |
| `Tokenizer` | `laiath-model::tokenizer` (engine-owned) | ✅ clean |
| `GenerationConfig` | `laiath-sampling::GenerateConfig` + private `Sampling` enum | ⚠ strict subset, ~6 knobs missing |
| `ContinuousBatchingPipeline` | `laiath-runtime::Scheduler` | ✅ clean |
| `session_key` | `xxh64(prompt_tokens)` at `tiered.rs:58` | ✅ fully API-agnostic |
| `start_chat` / `finish_chat` | — (server is stateless) | ❌ real gap (~500 LoC) |

**Strong positives:** `TokenEvent` variants (`Content`, `Reasoning`, `ToolCall`, `PrefillDone`) are
conceptual, not wire-format-typed. Both OpenAI and Anthropic translate freely from them — GenAI
slots in identically. The Anthropic handler at `handlers/anthropic.rs:223` is itself the proof point:
it translates `MessagesRequest → ChatCompletionRequest` and submits the same `Job::Chat`.

**Warts:**
- `ChatJob.request` is typed `ChatCompletionRequest` (OpenAI DTO), so Anthropic re-encodes itself
  as OpenAI before submit.
- `sse.rs` and `sse_anthropic.rs` are ~450 LoC of parallel implementations with no shared trait.
- Neither hurts today; a third handler would compound both.

---

## 3. Options Considered

### Option A — Status Quo
Pay the full ~1,680 LoC bill when a GenAI user appears. Risk: every new OpenAI/Anthropic-specific
leak grows the future port cost non-linearly.

### Option B — Preventive Refactors Only (~480 LoC)
Four items that pay for themselves independently:

| ID | Description | Est. LoC |
|----|-------------|---------|
| R1 | Split `ApiError` logical type from envelope rendering | ~80 |
| R2 | Introduce `EngineRequest` between handlers and `Job::Chat` | ~200 |
| R3 | Add `Job::Raw { prompt_ids, sampling, ... }` bypass variant | ~50 |
| R4 | Grow `Sampling` to cover `repetition_penalty`, `stop_strings`, `presence/frequency_penalty` | ~150 |

Plus policy P1: new endpoints translate into `EngineRequest`, not a new `Job` variant.

### Option C — Design-for-GenAI Proactive Restructuring (~1,300 LoC)
Adds `GenerationConfig` superset, `Streamer` trait, `laiath-pipeline` crate, `SessionStore`,
`Metrics`, `Device` enum, `ModelLoader` trait.

Risks: C3 (`laiath-pipeline`) is trait-with-one-impl premature abstraction; C1 (`GenerationConfig`
superset) means carrying ~20 `Err(Unimplemented)` fields that mislead users.

---

## 4. Recommended Approach — B + C2 + C5

All of B, plus two C items that are justified independently:

| ID | Description | Est. LoC | Justification |
|----|-------------|---------|---|
| C2 | Extract `Streamer` trait | ~180 | Kills ~450 LoC duplication in `sse.rs` vs `sse_anthropic.rs` today |
| C5 | `Scheduler::get_metrics()` | ~100 | Needed for observability roadmap H4 regardless |

**Net today:** ~760 LoC.
**Future GenAI port cost (after these land):** ~1,400–1,800 LoC (down from ~2,400–3,200 under status quo).

---

## 5. Phase Plan

> **⚠ Plan v3 update (2026-04-25):** After Task Force research mapped each item to concrete
> file:line evidence, the Phase 1 slate was revised. C2 (Streamer trait) is **deferred** —
> `sse.rs` is 144 LoC and uses a different wire protocol from `sse_anthropic.rs`; the "~450 LoC
> duplication" claim was overstated. R3 (Job::Raw) is **deferred** and will land as
> `EngineRequest.prompt_ids: Option<Vec<u32>>` (no new Job variant) per Policy P3. R4 is **split**:
> R4a (presence/frequency penalties — Phase 1) and R4b (stop_strings — Phase 2, streaming-text-match).
> C5 is **split**: C5a (Scheduler::stats() in laiath-runtime) and C5b (TTFT/ITL hdrhistogram in
> laiath-api per `docs/architecture/authoritative-architecture.md` §3.6 — that section number no longer exists as originally cited (§7.1); the current TTFT/ITL hdrhistogram content lives at §3.6). Revised Phase 1 LoC: 830–1,200 across 5 PRs. See
> the engine-request and sampling code for the current state; this page is an assessment snapshot, not a plan.

### Phase 1 — Boundary Hardening (post-Qwen3.6-35B-A3B release)

**Revised plan (plan v3):** PR-0 (CI) → PR-1 (R1) → PR-2a (R2) → PR-2b (R4a) → PR-3 (C5a + C5b).
Original note below preserved as the pre-research analysis snapshot.

**R1 — ApiError split (~80 LoC)**
Separate `ApiError` logical variants (e.g., `InvalidRequest`, `ContextLengthExceeded`) from the
envelope rendering (OpenAI `{"error": {...}}` vs Anthropic `{"type": "error", ...}`). Each handler
renders its own envelope from the logical type.

**R2 — EngineRequest DTO (~200 LoC)**
Introduce a handler-neutral `EngineRequest` struct between API handlers and `Job::Chat`.
Anthropic handler stops re-encoding as `ChatCompletionRequest` before submitting.

**R3 — Job::Raw bypass (~50 LoC)**
Add `Job::Raw { prompt_ids: Vec<u32>, sampling: Sampling, ... }` variant to let a future GenAI
adapter bypass tokenization (GenAI's `Tokenizer` is IR-compiled and runs client-side).

**R4 — Sampling enum extension (~150 LoC)**
Add `repetition_penalty`, `stop_strings`, `presence_penalty`, `frequency_penalty` to `Sampling`.
These are in GenAI's `GenerationConfig` and missing from `laiath-sampling::GenerateConfig`.

**C2 — Streamer trait (~180 LoC)**
Extract a `Streamer` trait with `write(event: &TokenEvent) -> StreamingStatus`. Unify `sse.rs`
and `sse_anthropic.rs` around a shared token-event loop. Expected ~200 LoC reduction per file.

**C5 — Scheduler::get_metrics() (~100 LoC)**
Expose queue depth, active request count, TTFT/ITL histograms from `laiath-runtime::Scheduler`.
Required for observability roadmap H4 regardless of GenAI.

### Phase 2 — GenAI API Adapter (when a user appears, ~1,400–1,800 LoC)

- `LLMPipeline` wrapper backed by `Engine`
- `GenerationConfig` → `EngineRequest` translator
- `SessionStore` for `start_chat` / `finish_chat` statefulness (~500 LoC of the total)
- C ABI shim if ISV tight-integration is required

### Deferred — Omni-Pipeline

`VLMPipeline`, `WhisperPipeline`, `Text2ImagePipeline`, `Text2VideoPipeline`,
`Text2SpeechPipeline`, `TextEmbeddingPipeline`, `TextRerankPipeline`.

Only justified when LAIATH goes multi-modal. At that point the `laiath-pipeline` crate (C3)
becomes justified — multiple `Pipeline` implementors instead of trait-with-one-impl.

---

## 6. Issue Answers

> Quick assessment — it should not be a heavy lifting work if underlying engine already works.

**Confirmed.** The engine path is reusable; the work is API-adapter plumbing + four small
refactors. ~800–1,200 LoC for the GenAI surface itself after the Phase 1 refactors land.

> Pipeline builder? Watch out in omni pipeline support.

GenAI's pipeline family is broader than `LLMPipeline`: `VLMPipeline`, `WhisperPipeline`,
`Text2ImagePipeline`, `Text2VideoPipeline`, `Text2SpeechPipeline`, `TextEmbeddingPipeline`,
`TextRerankPipeline`. LAIATH's current scope is LLM-only. Lead with `LLMPipeline`-only, keep
`Engine` as the direct backing type; defer `laiath-pipeline` crate until multiple implementors
actually exist.
