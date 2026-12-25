---
feature_id: native-decisions-api
feature_name: Native Decisions API (POST /v1/decisions, phase 1)
status: IN_PROGRESS
last_reviewed: 2026-10-23
type: feature_spec
---

# Feature: Native Decisions API

LAIATH serves `POST /v1/decisions` itself for "Instant" decision models (bidirectional
prompt, `attention.causal=false`) and, since section 9, for "AutoThink" models (causal GGUF). Validation, prompt rendering, letter readout, softmax/confidence
and answer assembly run in `laiath/crates/laiath-api/src/decisions/`. Before this feature the gateway
sidecar did the same work in Python and called LAIATH's raw `/v1/completions` once per question.
Phase 1 changes where the pipeline runs, not per-question latency. Phase 2 (section 11) coalesces the
questions of one Instant request into one engine group with one batched prefill forward.

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-04
    model: decision-model-4B-Instant
    quant: Q8_0
    direction: neutral
    magnitude: null
    roofline_ref: null
    confidence: projected
```

Each question becomes one internal raw-prompt job (`engine.raw_prompt`, `max_tokens=1`,
`allowed_token_ids` = the letter ids of its options, `logprobs` on). The handler reads the masked
log-probabilities of the option letters straight from the job's `ContentLogprob` event, so no HTTP or
JSON hop sits between handler and engine. Because the shift of a log-softmax is constant over the allowed
set, `softmax(lp/T)` equals `softmax(z/T)`, which is what the trained readout needs. Questions run
serially, one prefill at a time, the way the engine already processes them, so latency per question is
not expected to change.

## 2. Exposed Metrics

No metrics declared because this feature adds no `laiath_*` Prometheus series; the existing request and
token counters cover the underlying jobs.

## 3. Test Log Markers

```yaml
markers:
  - name: decisions_gate
    regex: "decisions_gate enabled=(true|false) source=(explicit|sibling|none)"
    emitted_by: laiath-api startup (decisions/config.rs load_gate)
    log_artifact: server log of the validation run (V08, V12)
  - name: decisions_cancelled
    regex: "decisions_cancelled done=[0-9]+ total=[0-9]+"
    emitted_by: decisions/handler.rs drop guard
    log_artifact: server log of V13; test-subscriber capture in decisions_api_test.rs
  - name: decisions_preflight
    regex: "decisions_preflight supported=(true|false) model_id=\\S+"
    emitted_by: decisions/preflight.rs handler (one line per preflight)
    log_artifact: server log of the preflight validation run
  - name: decisions_preflight_rejected
    regex: "decisions_preflight_rejected status=(400|403) code=\\S+"
    emitted_by: decisions/preflight.rs handler (400/403 rejections)
    log_artifact: server log of the preflight validation run
  - name: decisions_preflight_roots
    regex: "decisions_preflight_roots n=[0-9]+"
    emitted_by: laiath-api startup (canonicalized --model-root count)
    log_artifact: server log of the preflight validation run
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `radix-attention` (the raw-prompt path reuses prefix entries; bidirectional prompts run with radix off)
- No other feature dependency; it uses the raw prompt path: `engine.raw_prompt` / `engine.allowed_token_ids` from the
  vLLM-compatible `/v1/completions` base commits of this branch.

### 4.2 Impacts

```yaml
impacts: []
# impacts_examined: "Adds an api-crate module, one laiath-model string fn (render_chat_template_text,
# existing apply_chat_template* behaviour unchanged) and a capabilities field on the model card; no engine change."
```

### 4.3 Triggered by others

None recorded.

## 5. Status and Evidence

- Status: IN_PROGRESS (code complete locally; GPU acceptance cases listed below)
- Merge PR / commit: not yet merged (branch `feat/native-decisions-p1`)
- Covering tests: `laiath/crates/laiath-api/tests/decisions_api_test.rs`,
  `laiath/crates/laiath-api/tests/decisions_prompt_parity.rs`, schema/prompt/readout/config unit tests in
  `laiath/crates/laiath-api/src/decisions/`, `laiath/crates/laiath-model/src/tokenizer.rs` (render tests).
- Phase-1 acceptance evidence: prompt byte parity against a reference prompt renderer plus the HF template (fixture), 4B and 0.8B golden checks, an OpenAI SDK smoke test, and a native-versus-raw equivalence check over 137 rows.
- Phase 2 (batched multi-sequence prefill, the batched-prefill decisions task): GPU-verified V06, V07,
  V08, V10, V12; measured numbers and limits in section 11.
- Known gaps: see section 11.5.

## 6. Correctness Contract

```yaml
correctness_claims:
  - id: job-shape
    type: design_invariant
    claim: "Every question job carries raw_prompt, allowed_token_ids, disable_mtp, max_tokens=1, logprobs"
    correctness_axis: api_contract
    code_refs:
      - laiath/crates/laiath-api/src/decisions/job.rs
    expected_tests:
      - laiath/crates/laiath-api/src/decisions/job.rs::decisions_job_request_fields
    negative_tests: []
    counterexample_paths:
      - "scheduler MTP active drops logprobs, turning every answer into a refusal"
    failure_mode: "answers are refusals on a default-knob server"
    metrics_or_markers: []
    owner_lens: features
```

## 7. Interface

### 7.1 Endpoint

`POST /v1/decisions`, JSON body `{"model", "state"?, "questions": [...]}`. Question kinds: predicate
(noul), choice (`choices[]`, 2 to 26, values string or bool), score (`levels[]`, up to 10). Limits:
at most 32 questions (`MAX_QUESTIONS`), 26 choices, 10 levels. Unknown body fields (such as `engine`)
are ignored. Response:

```json
{"model": "<served id>", "answers": [ ... ], "usage": {"input_tokens": 0,
 "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
 "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 0}}
```

The shapes are identical to what the gateway exposes. A question whose letters cannot all be read out gets a
refusal answer. Usage is summed over the request's jobs; per-question cached tokens are
`prompt_tokens - actual_prefill_tokens`.

### 7.2 Errors

Envelope `{"error":{"message","type","param","code"}}`, `code` defaults to `type`.

| status | type / code | when |
|---|---|---|
| 400 | `invalid_request_error` (codes `too_many_questions`, `too_many_choices`, `too_many_levels`) | validation and limits |
| 409 | `capability_unsupported` | image part in input, or the decisions gate is Unavailable (param `model`) |
| 400 | `invalid_request_error` (param `think`) | `think` is not `"auto"` or `"never"` |
| 404 | `not_found` / `model_not_found` | unknown model |
| 502 | `backend_error` | an engine job failed |

### 7.3 decision_config discovery

Order of precedence:

1. `LAIATH_DECISION_CONFIG` environment variable (an explicit env wins).
2. `--decision-config <path>` on `laiath-api`, which sets that variable.
3. `decision_config.json` beside the GGUF (`<dir of --gguf>/decision_config.json`). The GGUF path is used
   as given and is not canonicalized: a symlinked GGUF looks beside the link.
4. None: decisions disabled.

An AutoThink model's file may also carry an `auto_think` block (section 9); an Instant model's file must not.

A missing or invalid file never stops the server; chat is unaffected and `/v1/decisions` answers 409.
Format `lodestar-letter-readout-v1`: 26 distinct `letter_token_ids` and positive per-type temperatures
`noul`, `choice`, `score`. There are no default temperatures.

### 7.4 Gate conditions

The gate is Ready only when all 7 named checks pass. They are evaluated in this order by one shared
function (`decisions::config::evaluate`), used by both the startup gate and the preflight:

1. `file_readable`: the GGUF is a regular file and can be opened.
2. `gguf_parse`: the GGUF header parses (header caps apply, see §7.7).
3. `architecture_supported`: `general.architecture` is one of qwen35, qwen35moe, gemma4.
4. `attention_causal_false`: GGUF `{arch}.attention.causal` is false and `LAIATH_FORCE_CAUSAL_PROMPT` is not `1`.
5. `decision_config_valid`: the config parses and validates; a config over 1 MiB is rejected before reading.
6. `template_think_off`: rendering `[system, user]` with `enable_thinking=false` ends with `<think>\n\n</think>\n\n`.
7. `letter_tokens`: engine-tokenizer `encode(letter)` equals `[config id]` for all 26 letters.

Dependency rule: every check always appears in the result. A check whose inputs failed is not run and reports
`ok:false`, detail `not evaluated: <blocking check> failed` (2 needs 1; 3, 4 and 6 need 2; 7 needs 2 and 5;
5 is independent of the GGUF). A panic inside a check becomes `ok:false`, detail `internal error: ...`.

One startup line is logged either way (format unchanged):
`decisions_gate enabled=<bool> source=<explicit|sibling|none> config=<path or -> reason=<text or ok>`.
`reason` is `ok` when all checks pass, else the detail of the first failing check in the order above.
The gate line ends with `mode=instant|autothink`. Check name `attention_mode` (was `attention_causal_false`).

### 7.5 Capability probe (for the gateway sidecar)

`GET /v1/models` (also `GET /v1/models/{id}`) carries `data[i].capabilities.decisions` on the physical
model card, true iff the gate is Ready. Virtual and alias cards are unchanged.

```bash
curl --noproxy '*' -s http://<host>:<port>/v1/models | jq '.data[0].capabilities.decisions'
```

When false, `POST /v1/decisions` answers 409 `capability_unsupported`.

### 7.6 Orchestration, cancel and failure 

- Serial: question k+1 is submitted only after job k's `done`.
- Each job sets `engine.raw_prompt`, `engine.allowed_token_ids` (letter ids of the question's options),
  `engine.disable_mtp` per job (with scheduler MTP active the engine drops logprobs and every answer
  would become a refusal), `max_tokens=1`, `temperature=1.0`, `logprobs=true`, `top_logprobs=n`.
- Any job failure stops the loop and fails the request with the gateway-identical status 502 `backend_error`,
  message `the engine rejected a decision readout call (<status>): <msg>`; no partial answers.
- A client disconnect drops the handler future, which drops the token channel and cancels the running
  engine job; the loop runs inside the handler future. A drop guard logs `decisions_cancelled done=<k> total=<N>`.
- The prompt is the GGUF chat template rendered with `enable_thinking=false`, not re-templated by the engine.

### 7.7 Preflight (POST /v1/admin/decisions/preflight)

Admin routes are mounted only when the server runs with `--enable-admin` (off by default; they change process, telemetry or cache state and the server has no authentication); requests carrying an `Origin` header are refused on admin routes. The launch line for the example below needs `--enable-admin`.

Answers "would the decisions gate be Ready for this GGUF?" without loading the model into the engine. The
handler reads only `AppState.model_roots`; it touches no engine, scheduler or job channel.

Request body (JSON, parsed from bytes regardless of Content-Type): `gguf_path` (required, absolute string),
`decision_config_path` (optional absolute string; `null` = omitted; unknown keys ignored). Explicit config =
this field only; the server's `--decision-config` / `LAIATH_DECISION_CONFIG` are ignored. Without it the
sibling `<gguf dir>/decision_config.json` is used.

Response 200: exactly `{"supported": bool, "model_id": str, "reason": str, "checks": [{"name","ok","detail"}x7]}`
(7 checks in §7.4 order; `reason` = `ok` or the first failing detail).

Path rules: both paths must be absolute JSON strings, else 400 `invalid_request_error` naming the param (`body` for a body that is not a JSON object).
A path is contained when its canonical form (for a missing leaf, the nearest existing ancestor plus the
remaining components, no `..` allowed in the missing tail) starts with a `--model-root`; otherwise 403
`path_outside_model_root` (type `forbidden`; existence is not disclosed). A GGUF inside a root that does not
exist gives 200 with `file_readable ok:false`. A sibling config resolving outside every root is not read and
fails `decision_config_valid`.

`--model-root <dir>` (repeatable) is canonicalized at launch; a value that is not an existing directory
aborts startup before engine load. Without any root the route answers 403 `model_root_not_configured`.

Limits: 30 s for permit wait plus run, at most 2 concurrent preflights; on expiry the response is 200 with
the unfinished checks `ok:false` and a time-limit detail. GGUF header caps (also applied at startup and engine
load) and the 1 MiB config cap bound memory.

`model_id` = file stem of `gguf_path` as given (not canonicalized), else `local-model`.

```bash
curl --noproxy "*" -s -X POST http://127.0.0.1:<port>/v1/admin/decisions/preflight -d '{"gguf_path": "/models/m.gguf"}'
```

## 8. Attribution

`decisions/prompt.rs` and `decisions/readout.rs` port the project's own earlier Python decisions
implementation (`prompt.py`, `readout.py`, used by the gateway sidecar). They carry the project license header.

## 9. AutoThink mode (causal GGUF)

A GGUF whose `{arch}.attention.causal` is absent or true is served as an AutoThink model; the preflight
(`POST /v1/admin/decisions/preflight`) reports `mode: "instant" | "autothink"` for a supported file.
Extra gate checks: the chat template must also end with `<think>\n` when rendered with thinking on, and a
config's `auto_think` block must parse (same names and ranges as the upstream decision package; unknown names are errors).
An Instant file with an `auto_think` block is refused.

Per question (all in `decisions/handler.rs`, `think.rs`, `loops.rs`, `job.rs`):

1. First read-out `p0` (the Instant job: raw prompt, thinking off, `max_tokens=1`, letters allowed).
2. Think when `think_mode=auto` and `max(p0) < gate` (default 0.6), `always`, or never. The thought is generated
   raw in chunks of `chunk_tokens` (1024) from the thinking-on prompt plus the forced prefix, sampled at
   T0.6/top_p0.95/top_k20, stopping at `</think>`, seed = first 4 bytes (big-endian u32) of the `crypto::fingerprint` (SHA-256, `FINGERPRINT_ALG`) of the prompt plus
   `7919 * chunk`. After each full chunk the loop detector (`loops.rs`) may cut the thought.
   Budget per question = min(`budget` 4096, remaining request budget, context room).
3. Second read-out `p1` on the prompt `base + thought tail (4000 chars) + CLOSE|CUT`, re-tempered by
   `think_temperature`, and `p = (1 - mix) * p0 + mix * p1` (mix 0.75).

Controls: request `think: "auto" | "never"` (default auto); per request the thought tokens of all questions
share one budget (`LAIATH_DECISIONS_THINK_BUDGET`, default 8192, at about 78 tokens/s on the B70 about 105 s).
Questions are served in order; later ones fall back to the first read-out when the budget is spent.

Response: an AutoThink answer carries `x_meta.decisions[i]` = `{mode: "one_pass"|"thought", reason, think_tokens,
first_pass_top}`; `usage.output_tokens` and `reasoning_tokens` are the thought tokens. Reasons:
`confident`, `think_never`, `thought_closed` (normal), and the degraded cases `question_budget_exhausted`,
`request_budget_exhausted`, `loop_cut`, `context_limit`, `no_context_room`, `post_thought_readout_failed`
(each also logged as `decisions_degraded reason=...`), `readout_unavailable` (the question is a refusal).
Instant responses carry no `x_meta` and are unchanged.

Evidence (4B AutoThink Q8_0, B70; measured before the seed changed from the former 20-byte hand-written digest to the SHA-256 fingerprint, so the seeds differ from today's): hard set 69/77 (one pass only 67/77), 6 of 77 questions think, about 340 tokens
each, 4.4 s each; 32 questions with gate 0.99: 108.5 s, budget enforced at 8192 (4 questions degraded and
reported); client disconnect cancels the thought job; 4 concurrent requests fine; versus the upstream decision package
pipeline run over this engine (same seeds): 30/30 same thinking decisions, mean |dp| 0.0011, max 0.010
(engine run-to-run noise on the same prompts is 0.0016).

## 10. Exact result cache (Value Case 2)

A request may carry `cache: {scope: "tenant", ttl_s?, versions: {...}}`. The engine then looks the request up in an
in-process cache of final answers (`decisions/cache.rs`) and, on a hit, answers with no engine job at all. Without a
`cache` object, or with `scope: "none"`, nothing is cached and the response is unchanged.

- Required: `X-Laiath-Tenant` header (an opaque digest set by the gateway; missing is a 400 `cache_tenant_required`) and a `versions`
  object holding all of `schema`, `policy`, `external_state` (string or integer tags; these three tag names are our assumption of
  the contract, one constant list `REQUIRED_VERSION_TAGS`). A `tenant` request with `versions` absent, empty or lacking any of them
  is not refused (a tag whose value is an empty string is malformed and still a 400): it is served from the model, neither read from nor written to the cache, `degradation_reason: "versions_missing"`.
  A malformed `cache` object (unknown field, bad tag value, bad `ttl_s`) is a 400. `ttl_s` defaults to 300 and is at most 3600.
- Key (`crypto::Fingerprinter`, SHA-256 `FINGERPRINT_ALG`, length-prefixed): content digest of the GGUF and of the decision config, mode and AutoThink settings,
  the parsed request (`input` and `questions`, so JSON formatting does not matter), `think` and the request think
  budget, the tenant, the version tags, and `KEY_SCHEMA_VERSION` (bumped whenever key construction changes; the tokenizer is read
  from the GGUF, so its digest is already in). `ttl_s` is not part of the key.
- Stored only for a normal answer: no refusal, and for AutoThink only `confident`, `thought_closed` or `think_never`
  questions. Limits: 1024 entries, 64 MB, least recently used first; in memory only (lost on restart).
- Response: `x_meta.cache = {result_source: "model" | "exact_cache", key_version, ttl_s, stored?, age_s?, expires_in_s?, not_stored_reason?}`; an
  AutoThink hit replays the original `x_meta.decisions`.
- Evidence (4B, development B70): engine-direct hit p50 0.14 ms / p95 0.84 ms / max 2.2 ms (200 hits) against about
  130 ms for an Instant miss; an AutoThink question that thinks: 4564 ms miss, 1-2 ms hit with an identical answer.
  Timings are development-machine measurements, not design constraints.
- Tests: `decisions/cache.rs` unit tests, `tests/decisions_cache_test.rs`.
- Tunables (environment, read once at startup; an invalid value is logged and the defaults are used):
  `LAIATH_DECISIONS_CACHE_DEFAULT_TTL_S` (300), `..._MAX_TTL_S` (3600), `..._MAX_ENTRIES` (1024), `..._MAX_MB` (64).
- Metrics on `/v1/metrics` (present when the decisions gate is Ready): `laiath_decisions_cache_{hits,misses,stores,skipped,evictions,expirations}_total{scope="process"}`
  and gauges `laiath_decisions_cache_entries`, `laiath_decisions_cache_bytes`.
- Evaluation (4B AutoThink, 7752-token state, think never; development B70): cold 1.35 s, prefix-KV hit p50 114 ms
  (7680 of 7752 tokens from radix), exact-result hit p50 0.11-0.13 ms (p95 0.4-0.65 ms). Repeat-ratio sweep (60 requests,
  Instant): model work per request equals `1 - hit rate` (1.00, 0.75, 0.67, 0.20) and total time falls 0%, 25%, 34%, 79%;
  cross-tenant hits on a first ask: 0. A prompt shorter than one prefill chunk gets `cached_tokens` 0 on repeat: the hybrid (GDN) model
  reuses a prefix only at prefill-chunk boundaries (`--prefill-chunk-size`), so cached tokens are always a multiple of the
  chunk size (604 tokens -> 512, 1164 -> 1024, 2845 -> 2560, 7752 -> 7680 at 512; with 128: 228 -> 128, 383 -> 256).
  The cost of a smaller chunk on long-prompt prefill was not measured. Scripts: `eval_cache.py`, `eval_cache_tiers.py` (not part of the repo).
- Flush: `POST /v1/admin/decisions/cache/flush`, optional body `{"tenant": "<digest>"}` drops only that tenant's entries, an
  empty body or `{}` drops all; answers `{flushed, scope}` (409 `capability_unsupported` when decisions are unavailable,
  400 for a bad body). Counter `laiath_decisions_cache_flushed_total`. the gateway exposes it as `POST /v1/decisions/cache/flush`
  (tenant header = own entries only, no tenant = operator, everything).
- Single-flight: identical cache-enabled requests (same key) that arrive while one is computing wait for it and are answered from
  its stored answer (`x_meta.cache = {result_source: "exact_cache", coalesced: true, ...}`), so concurrent identical requests
  get one computation and one answer. The waiter owns nothing: if the computing request fails, is cancelled (client gone) or
  its answer is not stored (refusal, degraded), the next waiter computes for itself, so no reservation is ever left behind.
  Requests with other keys (another tenant, version or question) never wait. Waiting has no time limit of its own: it lasts
  as long as the computing request.
- Extra counters: `laiath_decisions_cache_coalesced_total` (waiters, also counted as hits), `_bypass_total` (requests without
  the cache), `_avoided_questions_total`, `_avoided_input_tokens_total` (what hits saved the engine). `misses_total` now counts
  requests that went to the model after the cache lookup, not lookups.
- A hit returns the stored answer bit for bit: `serde_json` is built with `float_roundtrip` because its default float parser can
  differ from the original in the last digit, which showed up once as "a hit differs from the model run" in a concurrent test.
  Check: `exact_replay.py` (60 items, first ask vs hit, 0 differences) and a unit test over 200,000 values.
- Receipt (every `/v1/decisions` response, `x_meta.cache`): `status` = `hit` | `miss` | `bypass`; `result_source` = `exact_cache`
  | `model`; `requested` = `{scope, ttl_s}` as asked (absent when the request had no `cache` object); `applied` = `{scope, ttl_s?}`
  as done (`tenant` only for a hit or a miss, otherwise `{scope: "none"}`); `degradation_reason` when the cache was asked for and
  not used: `scope_unsupported` (`request` and `session` are accepted, not offered, and answered as `none`), `cache_disabled`
  (the switch is off) or `versions_missing`. Every receipt carries `key_version` (the integer `KEY_SCHEMA_VERSION`; never the key).
  Hits add `age_s`, `expires_in_s` (age_s + expires_in_s = the entry's ttl_s, which is what `ttl_s` then reports) and `coalesced`;
  misses add `stored` / `not_stored_reason`, and `expires_in_s` when stored. `scope: "none"` and no
  object are plain bypasses without a reason. An unknown scope is still a 400. A TTL above the maximum is still a 400 (the
  request is refused, not shortened).
- Switch: `LAIATH_DECISIONS_CACHE=on|off` (default on, read once). Off: nothing is served from or stored in the cache; the flush
  endpoint still works. A value other than `on`/`off` is logged and treated as off (a switch that cannot be read fails closed).
- Capability: `GET /v1/models` shows `capabilities.decision_cache` (true when decisions are ready and the switch is on).
- Latency and degradation metrics: `laiath_decisions_cache_lookup_seconds` (histogram: the first cache lookup of each cache-enabled
  request, hit or miss; buckets 50 us to 250 ms), `laiath_decisions_cache_hit_seconds` (histogram: arrival to a ready cached
  response; requests that waited for another request are not counted), and `laiath_decisions_cache_degraded_total{reason}` with
  `scope_unsupported`, `cache_disabled` and `versions_missing`. On the development machine 19 of 20 hits were ready within 0.25 ms.

## 11. Phase 2: Instant question coalescing (batched prefill) and the gateway contract

### 11.1 Behaviour

- An Instant request with N questions submits ONE engine group: the N question prompts (same State, different question
  tail) run in one batched prefill forward when they fit. The group splits by token budget and slots, so a large State
  can need more than one forward (V08: 2 forwards at State ~5413 tokens). N=1 behaves as before.
- Switch: `LAIATH_DECISIONS_BATCHED`, default on. Off restores the serial path (N engine jobs, N forwards) and the card
  reports `shares_state: "none"` (mirror of `LAIATH_DECISIONS_CACHE`).
- No varlen SDP kernel was added: the group forward makes N per-sequence SDP calls (per-sequence SDP; measured
  0.19-2.02 ms per forward). Batching removes the per-forward fixed cost, not the prompt-token cost.
- AutoThink N>1 uses a different group kind (`prefix_suffix`, section 11.7): leader plus one batched suffix forward.

### 11.2 Capabilities (`GET /v1/models`, per decisions model)

- `capabilities.decision_multi_question`: `{supported, max_questions, atomic, check_fields, shares_state}`.
  `check_fields` is the sorted list of optional `x_coalesce_check` keys this build validates: `["state_digest", "tenant"]` when decisions are served, `[]` otherwise. the gateway sends only the keys listed.
  `max_questions` equals the request validation limit; `atomic` is true; `shares_state` is `batched_forward` (Instant,
  switch on and the KV cache is plain bf16: `LAIATH_KV_FORMAT` not `turboquant_*`/`oscar_int2`), `prefix_cache` (AutoThink) or `none` (serial). the gateway coalesces only when it is not `none`.
- `capabilities.decision_model_revision`: read-only content digest (`DecisionModel::identity`, the Case 2 digest). The digest is the `crypto` fingerprint (SHA-256 since CT10), so the revision of an unchanged model changed once at that upgrade, and changes again only on a fingerprint algorithm switch.
- `capabilities.decision_mode`: `"instant"` or `"autothink"` (`DecisionMode::name`, the value `x_coalesce_check.mode` is validated against); `null` when no decisions model is loaded.

### 11.3 Receipt `x_meta.coalesce`

Present on every success body (cache miss, hit, waiter, N=1, AutoThink). Error bodies keep the error envelope with no
receipt.

| field | meaning |
|---|---|
| `questions` | N of this request |
| `engine_jobs` | `Job` submissions: 1 per group, although the engine opens N request handles under one group id (serial path: N) |
| `prefill_forwards` | prefill forwards used (serial path: N) |
| `state_tokens` | real sum of prompt tokens read over the request's forwards (= `usage.input_tokens`), e.g. ~2086 for 4 questions on a ~517-token State, not the contract example 517 |
| `cached_tokens` | prompt tokens taken from the prefix cache |
| `mode` | `none` / `prefix_cache` / `batched_forward`, same vocabulary as `shares_state` |

A result-cache hit reports `engine_jobs: 0, prefill_forwards: 0` (and 0 `state_tokens`) and keeps `x_meta.cache`.

### 11.4 Request check and errors

- `x_coalesce_check` `{model_revision, mode, questions, tenant?, state_digest?}` (optional): a mismatching value is HTTP 409
  `capability_unsupported` naming the field, before the cache and any engine job; a bad value (unknown mode, wrong type) or
  an unknown key is 422. `tenant` is compared with the `X-Laiath-Tenant` request header (missing = `""`); `state_digest` is the
  lowercase hex sha256 of the UTF-8 bytes of the request `input` string exactly as received.
- Atomic failure: any failing question fails the whole request with no partial `answers`. Everything is released.
  `error.param` differs by path. Single and serial failures name the real failing question (`questions[i]`). When the
  whole group fails at once (the Instant N>1 group path) it names `questions[0]`. DIVERGENCE from the gateway contract text
  ('the first failing question'): the group path cannot tell which member failed, so it always names `questions[0]`
  (an open assumption). Awaiting gateway confirmation.
- Divergence from the contract: over-limit `too_many_questions` stays HTTP 400; the gateway contract text
  says 422. Awaiting gateway confirmation.

### 11.5 Measured results (V08, N=4) and known limits

Wall time, batched vs serial, by State size:

| State tokens | ~89 | ~517 | ~1334 | ~5413 |
|---|---|---|---|---|
| batched wall (ms) | 268 | 549 | 1161 | 4448 |
| serial wall (ms) | 507 | 768 | 1355 | 4723 |

Engine jobs 1 vs 4; prefill forwards 1, 1, 1, 2 vs 4; mean abs probability difference <= 0.007 (max observed 0.00687 at State ~5413 tokens, against the 0.011 noise bound).

Known limits and follow-ups:
- Every Instant request with N>1 fails with HTTP 502 `backend_error` under TQ/OSCAR KV or without a shared FA backing
  (the engine refuses the group with "prefill group needs the plain paged KV backing", `laiath-engine/src/state.rs`
  `admit`). The card now reports `shares_state: "none"` when `LAIATH_KV_FORMAT` is TQ/OSCAR
  (`decisions/config.rs` `kv_plain_bf16`), so a client that follows the card does not send groups. It does not see a
  missing backing for other reasons (a DFlash2/DSpark draft), and the handler itself does not fall back to the serial
  path: a client that sends N>1 anyway still gets the 502. N=1 does not use the group path.
- After a non-cancel fault in a later sub-group, members of earlier sub-groups that were already forwarded keep
  decoding until the API handler drops them; the request still fails as a whole.
- Residual cancel window: `fail_all` (`state.rs`) fails the members whose `prefill_group_fwd_id == 0`. A cancel
  that reaches only already-forwarded members in the instant their forward ends can be missed. Very small since
  (a cancel is no longer queued behind other handles' polls).
- The gain shrinks as the State grows (prompt-token cost is not removed).
- Not built: Phase A overhead reduction. AutoThink batching is section 11.7.
- Pre-existing shared-code bugs A/B/C under `LAIATH_PREFILL_M64_ONEDNN=0`, all under
  `laiath/crates/laiath-engine-base/src/model/`: A = `layers/attention_qwen.rs` (FA output projection reads the
  bf16 `fa_out` through the f32 pointer), B = `layers/attention_qwen.rs` (bf16 Q+gate projection `rc != 0` is a hard
  error), C = `scratch.rs` (donor shrink overflows at seq_len <= 64; the guard is `stage3_donor_bf16_gate`).

### 11.6 Validation notes

What the green cases mean:
- V03 (engine-level multi-sequence prefill vs single-sequence prefill) uses noise-calibrated bounds: default-config
  oneDNN dense GEMMs are not run-to-run deterministic above 64 tokens
  (a known property of the oneDNN GEMM path). Its default-config isolation check
  has a fixed 0.5-logit cap, so a leak below 0.5 that keeps the letter argmax is invisible there.
- Exact isolation is gated by the deterministic twin V03-det (`LAIATH_V03_DET=1` with `LAIATH_PREFILL_M64_ONEDNN=0
  LAIATH_GDN_PREFILL_BF16=0`): seq 1 logits are bitwise identical when seq 2 changes (`MULTI_DET_ISOLATION ... seq1_bitwise_equal=true`).
- V07 (group stress + cancel) is timing-sensitive and requires two passes (`passes: 2`); windows `release_ms <= 6000`
  and `wall_ms <= 60000`.
- V08's saving gate is `saving_same_ms >= ~115` ms (`SAVING_SAME_MIN_MS`), with an upper edge at about the serial N=4 wall.
- Accelerator-time savings were NOT measured (not a target); the figures above are wall time.

### 11.7 AutoThink batching (`prefix_suffix` group kind)

Same switch as Instant: `LAIATH_DECISIONS_BATCHED` (default on).

Design:
- An AutoThink request with N>1 questions submits ONE `Job::Group` (engine_jobs 1 for the first read-out pass) when the
  switch is on, radix is on and the KV cache is plain bf16 (`job::use_group`). Every member carries
  `engine.prefill_group_kind=prefix_suffix`; Instant groups stay kind `cold`.
- The scheduler splits the group into a leader (member 0) and followers. `split = floor(min(LCP(all prompts), min_len - 65)
  / 64) * 64`, kept only if `>= GROUP_SPLIT_MIN_TOKENS` (128), else 0. The split is rounded down to the 64-token KV block
  so the leader never publishes a non-page-aligned snapshot (see the COW-tail limit below); `min_len - 65` keeps every
  member window and the leader tail above 64 rows, because windows of 64 rows or fewer take a per-row GEMV path costing
  about 12 ms/row. The leader's chunk rule (`group_leader_chunk_end`): no chunk ends with 1..64 rows to go. The leader
  runs the ordinary chunked radix path with one
  forced chunk boundary at `split`; its prefill-end publish puts the shared prefix in the radix tree. The leader's
  snapshot at `split` is protected from the geometric snapshot ladder (`protect_snap_pos`, `session_cache.rs`).
- Followers are held until the leader leaves `Prefilling`, then released as `PrefillGroup` sub-groups (partitioned by
  window `len - split`). Each follower radix-hits `split`, and the sub-group's suffix windows `[split, len_i)` run in ONE
  causal multi-sequence forward with per-member `start_pos` (`prefill_multi_from_pos_qwen`, `prefill_multi.rs`). Every
  member then takes the ordinary post-prefill tail (radix publish, first read-out). With `split = 0` (State too small to
  share, e.g. ~91 tokens) the followers batch whole cold windows.
- Log line, once per gid when the first follower sub-group is released:
  `prefill_group_prefix gid=.. n=.. share_len=.. split=.. leader_chunks=..`. Declines print
  `prefill_group_declined gid=.. reason=.. members=..`.

Receipt (`x_meta.coalesce`) for a grouped AutoThink request:
- `cached_tokens` = sum over members of prompt minus actually prefilled tokens, so the followers' radix hit of the
  shared prefix is what shows up.
- `prefill_forwards` = the leader's own forwards (its chunks) + one per distinct non-zero forward id of the followers.
- `mode` = `batched_forward` iff a non-zero forward id is shared by >= 2 jobs of the request, else `prefix_cache` iff
  `cached_tokens > 0`, else `none`.
- `shares_state` on the card stays `prefix_cache` iff radix is enabled (and the KV is not TQ/OSCAR), with the switch on or
  off: the State is shared through radix either way.

Known limits:
- TQ/OSCAR KV (or no shared FA backing): the API does not submit a group (`use_group` false), so AutoThink runs the
  serial path; the card reports `shares_state: "none"` for TQ/OSCAR. The engine itself refuses a group on such a backing.
- Cold-window fallback: a follower without a usable radix hit at `split` (e.g. the leader's snapshot was not usable)
  runs a cold window from position 0 inside the group forward, which costs the whole prompt.
- Declined members (a window over the group token limit, an image, DFlash2 tap, `session.pos != 0`, radix off): they are
  `ungroup`ed and run the ordinary path, re-prefilling their whole prompt (or radix hit). Fewer than 2 survivors ungroup
  the whole sub-group. When members decline for different reasons the single `prefill_group_declined` line prints one
  generic reason for the whole declined set.
- The think stage stays serial (`handler.rs` runs `think_stage` per question): a question that thinks adds engine jobs
  (1 per think chunk plus a read-out), so engine_jobs 1 holds only for the first read-out pass, and wall time with
  thinking is dominated by think decode (baseline: 14-100 s at State >= 1334 on the hard item set).
- With `--max-concurrent` below N, follower sub-groups are partitioned at the batch size and start only once enough slots
  are free. The Decoding leader holds one slot, so N>=5 at `--max-concurrent 4` waits for the leader's read-out decode
  (1-2 tokens, longer with thinking on). N=4 (leader plus a sub-group of 3) is unaffected.
- Leader removed (cancel, error, timeout) before it leaves `Prefilling`: the held followers are failed with
  `leader_removed` and the whole request fails (atomic; `error.param` = `questions[0]` for a group failure).
- The leader's radix replay is capped at `split`, so its chunk plan gets one extra chunk boundary. The scheduler's pooled
  ms-per-token EWMA is fed by every chunk timing, and a chunk cut at the split can skew that estimate slightly; this is
  not measured.
- The three oneDNN/shared-code notes of 11.5 (bugs A/B/C under `LAIATH_PREFILL_M64_ONEDNN=0`) and the oneDNN dense GEMM
  non-determinism above 64 tokens (the dense pgq primitives are deterministic by default since issue 301, opt-out
  `LAIATH_PREFILL_ONEDNN_DETERMINISTIC=0`; the bf16-input `_det` GEMM follows the same default, and only the f32-input
  fallback skip stays opt-in under `=1`) apply to the grouped forward too:
  answers match the serial path within oneDNN noise (bound 0.011), not bitwise.
- Cancel/fault semantics of 11.4 and 11.5 apply (atomic failure, residual cancel window).

Baseline (measured, think=never first read-out, pre-trim build, p50 wall ms, N=4 in one request, today's
serial behaviour; `scope/baseline-autothink.md`):

| State tokens | ~91 | ~519 | ~1334 | ~5414 |
|---|---|---|---|---|
| 1 question (n1) | 155 | 288 | 375 | 976 |
| 4 questions, one request (serial today) | 611 | 1196 | 794 | 1495 |

Grouped numbers (measured, second run; the first run is similar). 4B AutoThink Q8_0 model, one B70, think: never,
one State per arm (cold), N=4 in one request, grouped vs serial wall ms:

| State tokens | ~91 | ~519 | ~1334 | ~5414 |
|---|---|---|---|---|
| grouped | 357 | 451 | 597 | 1208 |
| serial | 602 | 839 | 799 | 1498 |
| saving | 244 | 388 | 202 | 290 |
| engine_jobs grouped vs serial | 1 vs 4 | 1 vs 4 | 1 vs 4 | 1 vs 4 |
| prefill_forwards (grouped) | 2 | 3 | 5 | 13 |
| split | 0 | 384 | 1216 | 5312 |
| mean abs probability diff vs serial | 0.00005 | 0.00188 | 0.0025 | 0.00347 |

The probability diff bound is 0.011. N=1 is unchanged (151/214/376/973 ms); with batching off N=4 takes 596/760/793/1503 ms.
Questions that think still add serial engine jobs, so these numbers cover the first read-out pass only.

Further known limits of the grouped path:
- A split below 128 after rounding shares nothing (e.g. State ~91: m_total 249, cold windows).
- Shared COW-tail reuse/publish defect: a radix hit from a snapshot at a non-64-multiple position returned wrong answers
  (0.3-0.44 probability diff) in a plain serial repro (`--prefill-chunk-size 509`, no group). The faulty step is not
  isolated. It is reachable in ordinary traffic because the adaptive effective prefill chunk
  (`floor(max_decode_latency_ms / ewma ms_per_tok)`, >= 128) is not rounded to 64. The group path avoids it by aligning the
  split. Not yet scoped.
- Shared per-row GEMV path for m <= 64 (`laiath-engine-base/src/model/utils.rs` guard; per-token loop nearby): any
  prefill window of 64 rows or fewer is about 50x slower per row (plain N=1 with a 30-row tail: 522-547 ms vs ~175 ms). Not
  changed.
- Measured only on the 4B AutoThink Q8_0 model; Q4_K_M, other sizes, TQ and OSCAR KV are not covered (TQ/OSCAR refuse
  groups, the card reports `shares_state` none).
- N>=5 at `--max-concurrent 4` waits for the leader's read-out decode (see above).
- The V10 cancel-after-leader phase accepts either a failed line or a forward line (cancel delivery to the engine is bounded
  by a 200 ms poll), so "a mid-prepare cancel fails the whole group" is proven by the leader phase and a unit test, not by
  that phase.

### 11.8 Batched-path trim (Instant batched prefill: D1, D2, D3)

Source: the batched-path trim. It trims
host/device traffic of the Instant batched forward of section 11.1; the prompt-token cost is not touched.
The measurements were taken before a rebase onto main; after it the stage counts of D1/D2/D3, the V03 bit-identity and the merged-vs-serial agreement were re-checked.

What changed:
- D1: group admission skips the host zero-state upload. The group members are built with the constructor
  `from_session_with_paged_gdn_overwritten` (the GDN state is fully overwritten by the forward, so the zeroed host copy
  is dead).
- D2: the Instant batched GDN state is device-resident. The gc buffers are swapped into the scratch, with no per-member
  copies and no per-layer sync.
- D3: the read-out copies only each member's last hidden row, not the whole hidden matrix.
- The host `Session` GDN copies are NOT valid after an Instant batched forward (the state lives on the device only).
- Dropped: D4 (lm_head change) (small gain, numerics risk); D6 (bf16 GDN path) not applicable
  on this model (`gdn_bf16_events=0`: the f32 GDN path runs); D5 (device embedding gather) dropped. D7
  (delta-net batch occupancy) is measurement-only (case V17, INFO, no gate). V17 (8 cells):
  launching the delta-net for 4 sessions in one batched launch takes 0.64x of 4 serial launches at K=1 (1.83 vs 2.87 ms)
  and 0.70x at K=0 (0.28 vs 0.40 ms); an estimate from these cells, not an end-to-end measurement, puts the best case of a
  production batched f32 kernel at about 25 ms at K=1, so it was not pursued.

Stage counts, untrimmed base to the trimmed code: pre-forward H2D 96 to 0; in-forward D2H
96 to 0; in-forward D2D 192 to 0; syncs 24 to 0; whole-hidden D2H 1 to 0.

Parity: V03 `mode=verify` against the base golden is bit-identical (`logits_equal=true`, `gc_state_equal=true`,
`host_state_equal=true`, `cache_state_equal=true`). V18 (live merged vs serial):
14 members, `state_rel_l2_max=9.65e-3` (bound 0.05), `conv_rel_l2_max=9.30e-3`, `cont_dp_mean=1.80e-3` (bound 0.011),
argmax equal everywhere; isolation, boundary (65/64 tokens) and default-env checks PASS. The merged arm is compared
with the serial path, so it is a tolerance check, not bit-identity.

Measured result (N=4 questions merged into one request vs 4 independent requests, 12 scenarios per size,
three sizes, D1+D2+D3):

| tokens per question | ~210 | ~729 | ~1967 |
|---|---|---|---|
| independent P50 (ms) | 586.1 | 907.7 | 1825.6 |
| merged P50 (ms) | 284.2 | 640.2 | 1546.3 |
| saving P50 (ms) | 301.9 | 267.5 | 279.3 |
| P50 change | -51.5% | -29.5% | -15.3% |
| P95 change | -46.4% | -26.2% | -15.9% |

The independent arm reproduces the status report within 3%. The issue target of TTVA P95 >= 35% saving is met at the
short size only. V08 (K=0/K=1 engine-level, 4 members): saving 47.2 / 70.4 ms against need 5.0 / 7.7 ms (an earlier run gave 45.0 / 66.7 ms), forwards 1
vs 4 jobs, `TRIM_AGREE max_mean_abs_dp=0.00007`. The serial guard uses `SERIAL_TOL = max(need_ms, 3% of base serial
p50)` (15.7 / 22.7 ms); it detects a serial-path slowdown beyond that tolerance only, so a smaller serial regression
and a change that leaves the merged and serial arms equally slow are not detected.

Measurement gaps:
- One run, 12 scenarios per size; P95 is the second slowest sample.
- The status report numbers go through the gateway, so they are not comparable one to one with these.
- The savings were measured on a discrete GPU (B70). D1/D2/D3 are not discrete-GPU gated; smaller gains are expected on
  shared-memory iGPUs (unmeasured).
