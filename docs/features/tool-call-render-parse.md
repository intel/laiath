---
feature_id: tool-call-render-parse
feature_name: Tool-Call Render and Parse (chat-template render, model-output parse)
status: IN_PROGRESS
last_reviewed: 2026-12-01
type: feature_spec
---

# Tool-Call Render and Parse

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-01
    model: gemma-4-26b-a4b-it
    quant: Q4_K_M
    direction: neutral
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

Tool calling changes the prompt, not the decode kernels. The chat template of the GGUF (rendered by the engine's minijinja path) turns the request `tools` and prior `tool_calls` / tool results into the model's own token surface. The model then emits a call block, which a per-arch parser extracts into OpenAI `tool_calls` (non-streaming and streaming) and ends the turn with `finish_reason: tool_calls`. Multi-turn tool conversations re-send the earlier turns, so the radix cache reuses the shared prefix when the render is byte-stable.

## gemma4 (path ar, stage S1)

- Render: the GGUF template, checked against HF `apply_chat_template` goldens (`laiath/crates/laiath-model/tests/gemma4_hf_apply.rs`); no separate Rust template.
- Parse: `Gemma4ToolCallParser` (`laiath/crates/laiath-api/src/tool_parser/gemma4.rs`) extracts `<|tool_call>call:name{...}<tool_call|>`, parallel calls, nested args, mixed text, streaming and finish-cut cases.
- Stop id 50 ends a tool-call turn; `supports_tools("gemma4")` is true (`laiath/crates/laiath-model/src/arches.rs`).
- Prompt-offset hint: map-only on the gemma4 template (`laiath/crates/laiath-engine/src/prompt_hint.rs`).
- Known limit (A4): `tool_choice` required or named is unconstrained on gemma4 (no grammar).
- Thinking is unchanged (A9): `supports_thinking("gemma4")` stays false.

## 2. Exposed Metrics

No metrics declared because this feature adds no counter; the request and `tool_calls` fields are the observation surface.

## 3. Test Log Markers

No markers declared because the stage cases assert on API responses and server logs captured by the task drivers, not on registered `workloads/test_markers.yaml` entries.

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `radix-attention`
- Feature: `xgrammar-integration` (constrained-decoding side, not used on gemma4)

### 4.2 Impacts

```yaml
impacts: []
# impacts_examined: "Reviewed the gemma4 render, parse and gate changes; other archs' tool paths are untouched."
```

### 4.3 Triggered by others

None recorded.

## 5. Status and Evidence

- Status: IN_PROGRESS
- Covering tests: `laiath/crates/laiath-api/src/tool_parser/gemma4.rs::tests`, `laiath/crates/laiath-model/tests/gemma4_hf_apply.rs`, `laiath/crates/laiath-model/tests/gguf_guard.rs`, `laiath/crates/laiath-api/tests/tool_registry_test.rs`
- Known gaps: `tool_choice` unconstrained on gemma4.

## 6. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "Stage S1 in progress; the invariants are pinned by the HF-golden and parser tests listed in section 5."
```
