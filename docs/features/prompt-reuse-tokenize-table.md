---
feature_id: prompt-reuse-tokenize-table
feature_name: Prompt-reuse tokenizer table (incremental BPE encode of the rendered chat template)
status: IN_PROGRESS
last_reviewed: 2026-11-07
type: feature_spec
scope_components: [C1, C2, C3]
---

# Feature: Prompt-reuse tokenizer table

Contracts: C-TOK, C-RENDER, C-INTAKE, C-TABLE, C-METRICS.
Paths are under `laiath/crates/`.

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-04
    model: Qwen3.6-35B-A3B
    quant: Q4_K_M
    direction: raises_ttft
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

Only the `rendered chat-template text -> token ids` step changes. A multi-turn or shared-prefix request re-renders the
whole conversation, and a full BPE encode of a 30k-token prompt costs host time before prefill starts. The table keeps,
per session, the previous rendered text, its ids and encode checkpoints (word ends with the furthest byte the
pretokenizer scanned). On the next request the byte-level longest common prefix (LCP) of the two rendered texts picks the
last checkpoint that is safe (`t + max_special_len <= LCP`), copies the earlier ids and encodes only the tail. The result
equals full `Tokenizer::encode` element-wise for every request; any mismatch is a bug, never a tolerance. Radix lookup,
the `conv_token_cache` splice and prefill are unchanged, and the table stores no radix node handle. The measured TTFT
share is a performance-stage result; no magnitude is claimed here.

## 2. Exposed Metrics

- `/v1/chat/completions` response `laiath_metrics.features.tokenize_ms` (f64, milliseconds spent in the tokenize step).
- `laiath_metrics.features.tokenize_reused_tokens` (u64, ids copied from a table entry; 0 on a miss).
- `laiath_metrics.features.prompt_ids_hash` (16 hex chars, FNV-1a 64 over the u32 LE bytes of the ids; present only when
  `LAIATH_PROMPT_IDS_HASH=1`, absent otherwise). Debug switch for the T-1 identical-token-ids check.
- Structured log event: `tokenize_reuse source=<own|cpw|miss|off> reused=<n> ids=<n> cpw_hint=<yes|no>`, one line per request.
- Tunables (env, read once): `LAIATH_TOKENIZE_REUSE` (laiath-api default off; `--tokenize-reuse` turns the table on; an explicit non-empty env value wins; an empty value counts as unset; `0` = always full encode, source `off`),
  `LAIATH_TOKENIZE_REUSE_BUDGET_MB` (default 256), `LAIATH_TOKENIZE_REUSE_TTL_S` (default 1800). None affects
  correctness: a miss is a full encode.
- Precondition: the tc_pr_s1 T-3 check (and any table-ON measurement) needs laiath-api started with `--tokenize-reuse`; with the shipped default the table is off and C reuses 0.

## 3. Test Log Markers

```yaml
markers:
  - name: tokenize_reuse_decision
    regex: "tokenize_reuse source=(own|cpw|miss|off) reused=[0-9]+ ids=[0-9]+ cpw_hint=(yes|no)"
    emitted_by: laiath-api serving a request (laiath-engine tokenize_reuse.rs encode_rendered)
    log_artifact: laiath-api server log of scenarios/pr_direct.py runs
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `prefix-caching` (the request flow downstream of the tokenize step is unchanged; the table is independent of it).
- Feature: `continuous-batching` (admission in `handle_open` hosts the call site).

### 4.2 Impacts

```yaml
impacts:
  - feature_id: prefix-caching
    kind: no-impact-known
    reason: "radix, conv_token_cache splice and prefill are unchanged; ids feed the existing prompt_ids binding"
    coverage_added: null
```

## 5. Request lookup and keys

- Lookup order per request: (a) the own session's previous entry via `execution_plan.lineage.session_id`, then (b)
  `execution_plan.workload.common_prefix_with.session_id`, else full tokenize. The api carries these as four engine
  extras (`engine.lineage_session_id`, `engine.lineage_request_id`, `engine.cpw_session_id`, `engine.cpw_request_id`)
  parsed in `laiath-api/src/protocol/openai/execution_plan.rs`; client-supplied copies are stripped.
- Upsert is under the own session only: a request without lineage is neither looked up by own key nor stored.
- The frontend `common_prefix_length` is never a cut point and is not carried; the LCP is a byte memcmp on the rendered text.
- An entry records a `tokenizer_fp` (vocab + merges + chat_template_hash); a mismatch is a miss.
- Eviction = byte-budget LRU + TTL; entries of a plan are also released on a priority-0 evict hint (the frontend DONE
  request: `execution_plan.placement_hints=[{action:evict, priority:0}]`). The release drops the entries recorded with that
  `plan_id` and, on a request with messages, the lineage session's own entry; the evict request itself is never stored.
  Log line: `tokenize_reuse release plan_id=<id> by_session=<yes|no> dropped=<n> bytes=<b>`. Flag off = no-op.
- Scope v1 is the BPE path. gemma4 (`encode_sentencepiece*`) always takes the full-encode fallback with reuse 0.

## 6. Trust boundary

laiath-api is single-tenant, behind the frontend. A `common_prefix_with` hint may name any session, and the backend does
not authenticate the name. The reuse count exposes no prefix length beyond what `m2_radix_kv_matched_tokens` /
`actual_prefill_tokens` already return for the cross-session radix match. There is no tenant key: the frontend egress
carries none and this design forbids adding one. The ordering own-then-hint is exercised by
`tokenize_reuse::tests::lookup_order_own_then_cpw`.

## 7. Covering tests

- `laiath/crates/laiath-model/src/tokenizer.rs::tests::incremental_matches_full_encode_gguf` (differential, first WP)
- `laiath/crates/laiath-model/src/tokenizer.rs::tests::incremental_matches_full_encode_synthetic`
- `laiath/crates/laiath-model/src/tokenizer.rs::tests::gemma4_never_incremental`
- `laiath/crates/laiath-engine/src/tokenize_reuse.rs::tests::encode_rendered_equals_full_encode`
- `laiath/crates/laiath-engine/src/tokenize_reuse.rs::tests::lookup_order_own_then_cpw`
- `laiath/crates/laiath-api/src/protocol/openai/execution_plan.rs::tests::lineage_and_cpw_carried_as_extras`
- End to end: `tc_pr_s1.py` T-1..T-4 (task scenarios `pr_direct.py`, `pr_frontend.py`) (laiath-api must run with `--tokenize-reuse` for T-3).

```yaml
correctness_claims:
  - "ids from the reuse path equal full Tokenizer::encode element-wise for every request"
```
