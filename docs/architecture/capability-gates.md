---
type: arch_decision
---
# Capability gate inventory

Inventory of every existing capability gate or fallback in the engine and API,
one row per capability id of `docs/architecture/capability-graph.json` (17 ids).
Line numbers verified 2026-10-25 against the working tree; entries for `arches.rs` name the function instead.

Machine-read: the unit test `capability_gate_inventory_matches` in
`laiath/crates/laiath-api/src/protocol/capability_gate.rs` reads the table
below. Column `gate` is the state the code reaches:

- `gate` = request-level opt-in; the request is rejected with the coded 4xx
  `capability_unsupported_for_model` (`require_capability`, `CapId::GATED`).
- `degrade` = server-level fallback that is correct but must leave a visible
  marker (`report_degrade`); not a request gate.
- `none` = no gate or fallback exists, nor is one wanted.

The ids marked `gate` MUST equal `CapId::GATED`. Four rows have `gate` (tools, thinking, logprobs, vision).

| id | gate | today | site (file:line) |
|----|------|-------|------------------|
| `ar_decode` | none | layer-type classification picks the decode path | `laiath/crates/laiath-engine-base/src/model/config.rs:774` |
| `thinking` | gate | per-arch helper `supports_thinking`; 400 `thinking_unsupported_for_model:` | `laiath/crates/laiath-model/src/arches.rs` (`supports_thinking`); openai `laiath/crates/laiath-api/src/protocol/openai/handler.rs:131`, anthropic `protocol/anthropic/handler.rs:277`, responses `protocol/responses/handler.rs:79` |
| `tool_calling` | gate | per-arch helper `supports_tools` (true for qwen35moe, qwen35 and gemma4: GGUF template renders tools, `tool_parser/gemma4.rs` extracts calls); 400 `tools_unsupported_for_model:` | `laiath/crates/laiath-model/src/arches.rs` (`supports_tools`); openai `protocol/openai/handler.rs:113`, anthropic `protocol/anthropic/handler.rs:258`, responses `protocol/responses/handler.rs:69` |
| `logprobs` | gate | only argument validation (`top_logprobs` needs `logprobs:true`, range [0,20]); no per-arch gate yet; engine path differs per arch (gemma4 logprobs excluded from co-batching) | `laiath/crates/laiath-api/src/protocol/openai/handler.rs:159`; `laiath/crates/laiath-engine/src/state.rs:4693` |
| `streaming` | none | `stream` flag handled in the chat handler for every arch | `laiath/crates/laiath-api/src/protocol/openai/handler.rs:211` |
| `completions_api` | none | `/v1/completions` route registered unconditionally; it renders the prompt with thinking off (`completions.rs:completion_engine_request`, `thinking: Some(Thinking::Off)`), so on a thinking-by-default arch the text is the answer, not reasoning | `laiath/crates/laiath-api/src/server.rs:376` |
| `mtp_spec` | none | `spec_decode` enabled only when an MTP gguf path is set; `--no-mtp` disables it entirely; chosen at startup, not per request | `laiath/crates/laiath-engine/src/state.rs:87`; `laiath/crates/laiath-api/src/bin/laiath-api.rs:no_mtp` |
| `radix_cache` | degrade | machinery only: `arches::degraded_capabilities` is empty on this branch, so no arch reports a radix degrade; no static degrade site on this branch; NemotronH entries are added by the Nemotron branch; prefix reuse needs snapshot slots (cache capacity > 0) | `laiath/crates/laiath-model/src/arches.rs` (`degraded_capabilities`); `laiath/crates/laiath-engine-base/src/model/gdn_reserve.rs:23` |
| `batched_decode` | degrade | machinery only: the degrade table is empty on this branch; rows ineligible for the batched-N host (e.g. gemma4 logprobs, `state.rs:4719`) take the solo `run_decode_step` path unreported (known gap) | `laiath/crates/laiath-engine/src/state.rs:4709` |
| `max_concurrency` | none | slot plan derives `num_slots` from `max_concurrent`; DSpark clamps any value > 1 to 1 | `laiath/crates/laiath-engine-base/src/model/gdn_reserve.rs:96`; `laiath/crates/laiath-engine-base/src/model/config.rs:1072` |
| `long_context` | none | session `max_context` bound and TurboQuant adaptive gate | `laiath/crates/laiath-api/src/bin/laiath-api.rs:tq_min_context` |
| `turboquant_kv` | none | `--kv-cache-dtype turboquant_k3v4` / `turboquant_k8v4` option | `laiath/crates/laiath-api/src/bin/laiath-api.rs:kv_cache_dtype` |
| `vision` | gate | image urls (https only; `http://` is 400) resolved by `image_fetch::resolve_image_urls`; no per-arch gate yet | `laiath/crates/laiath-api/src/protocol/openai/handler.rs:204` |

## Notes

- The two `degrade` rows are server-level facts decided from the arch string through
  `arches::degraded_capabilities`; they are reported once per request at entry (plan L2-2),
  not per decode step. The table is empty on this branch.
- Existing gate comments say HTTP 422 (openai `handler.rs:104`) but the code
  returns 400; the coded error keeps 400.
- A `none` row that later needs a gate must be flipped to `gate` here and added
  to `CapId::GATED` in the same change; `capability_gate_inventory_matches`
  fails otherwise.
