# Release-notes Case Generator — Parsers, Overrides, and Prompt Synthesis

Reference companion for `.claude/commands/laiath/release-notes-wl-case-gen.md`.

---

## MD cell parsers (plan Section 6)

The parser locks onto specific section headers + table-row labels (no body-text regex). The four release-headline metadata items (`roofline targets`, `memory footprint`, `concurrency setting`, `advanced features`) live as H3 subsections under `## Summary` in the WL MD; the TC to run lives in `## N. Test Cases` -> `### TC-release`.

- `canonical_quant`: `## Summary` row `Quantization` / `Quantizations`; split on `/`, strip parentheticals, keep leading `Qx_y_z` token (`"Q4_K_M UD"` -> `"Q4_K_M"`, `"Q5_K_M (24.56 GB)"` -> `"Q5_K_M"`).
- `input_tokens_design` / `output_tokens_design`: `## Summary` row `Input / Output` split on `/` (`"4x1024 / 4x128"` encodes concurrency=4).
- `turns_design`: `## Summary` row `Turns` (`"3+"` -> `3`); fallback matches `<N>-turn` in `Workload` cell (`"5-turn multi-turn"` -> `5`). Drives runner multi-turn dispatch when `>= 2`.
- `concurrency_design`: `## Summary` row `Concurrency` (`single -> 1`, `batch-4 -> 4`).
- `cache_profile`: `## Summary` row `Cache State` -> `cold_start` | `warm_from_turn_2` | `warm_prefix` | `full_cache_hit`.
- `tps_threshold`: first fenced YAML block under H2 `Expected Metrics and Thresholds` / `Performance Targets` or H3 `### Thresholds`; priority chain: `decode_tok_s_target` -> `decode_tok_s_min` -> `decode_tps_target` -> `decode_tps_min` -> `decode_tps_80pct_target` -> `single_tps_target` (else `null`).
- `roofline_ceiling_peak_tps` / `roofline_ceiling_tps`: AR baseline row, 100% Roofline column (`135` GB/s peak; `roofline_ceiling_tps = round(peak * 105 / 135, 1)`, sentinel `0` when absent).
- `advanced_features`: **Required-only** feature names from `### Advanced Features & Roofline Impact` (rows whose `Status`/`Required`/`Priority`/`Necessity` column is `Required`/`Mandatory`/`Must`, or legacy rows/bullets when no status column exists; `Recommended`/`Optional`/`Future`/`Nice-to-have`/`-` dropped; bold and trailing parentheticals stripped, e.g. `**MTP (M5)**` -> `MTP`).
- `memory_footprint`: `{total_gb, target_gb, headroom_gb, uma_capacity_gb}` from `### Memory Footprint` (`**TOTAL (act × 1)**`, `**TARGET (act × 2)**`, `**Headroom (target vs N GB)**`). Multi-column MDs prefer the column with `headroom_gb >= 0` (viable chunked prefill), falling back to largest `TARGET` when all columns overflow (`N/A (over by 8.50)` -> `-8.50`).
- **Capacity-blocked guard:** when `memory_footprint.headroom_gb < 0`, sets `plan["capacity_blocked"] = True`, `plan["capacity_blocked_reason"]`, initializes skeleton `status: "BLOCKED"` with a `capacity_blocked` `failures[]` entry, and logs to `case-gen.log`.
- **`tc_release` fields:** extracted from `### TC-Release: <title>` into `plan["tc_release"]` and `<wl_id>.json -> analysis.tc_release` (`null` when heading absent):
  - `title`: heading suffix.
  - `purpose`: `**Purpose**:` paragraph.
  - `reported_metric`: `list[str]` from singular `**Reported metric**:` (`[paragraph]`) or plural `**Reported metrics**:` bullet list.
  - `pass_criteria_table`: `{headers: [...], rows: [{...}]}` following `**Pass criteria**` (`**bold**` stripped, strings preserved).

---

## TC selection rules and WL-specific overrides

1. **Rule 1 (`_RELEASE_TC_NAME = "TC-release"`):** exact case-insensitive `tc_id` match only; drops non-matching TCs (count logged to `case-gen.log`). Missing `TC-release` yields `test_cases: []`, `messages: []`.
2. **Rule 2 (Full cartesian sub-case expansion):** expands sweepable HTTP axes (`input_tokens`, `output_tokens`, `temperature`) in ascending order with no cap; non-sweepable axes ride in `sub_cases[i].constraints`.
3. **Rule 3 (Round 5 per-WL overrides):**
   - **WL-04:** marks `Mode == "AR baseline"` row `skip_run: True` in `pass_criteria_table.rows[*]` and drops it from `sub_cases[]` (only `MTP k=2` runs).
   - **WL-06:** emits 2 sequenced `sub_cases` (`cold` `sequence_order=1`, `cache_hit` `sequence_order=2` `shared_prefix_with="cold"`) sharing an identical `_synthesize_article(input_design - 30)` prefix with distinct trailing questions.
   - **WL-08 (2 × 32K long-context headline):** emits `hit_arm` (`restart_server_before=False`, `concurrency=2`) and `miss_arm` (`restart_server_before=True`, `concurrency=2`) from `workloads/prompts/wl-08-parallel-sessions-32k.json`, placing `shared_system_prompt` into user content (with `<session-{i}-{uuid5}>\n\n` prepended on `miss_arm` for byte-0 radix divergence), and appends `"Turbo Quant"` to `engine_config.advanced_features`.
   - **WL-07 (4 × 8K):** emits `hit_arm` (`concurrency=4`, shared 7,500-token prefix + 680-token per-session tails) and `miss_arm` (`concurrency=4`, `restart_server_before=True`, `<session-{i}-{uuid5}>` prefix + rotated 8,180-token body).
   - **`_synthesize_article`:** deterministic Moby Dick seed repeater using `cl100k_base` (falls back to 4-char/token `_synthesize_article_approx` when `tiktoken` is absent).

---

## Prompt synthesis, pass criteria, and Anthropic routing

- **Property-driven topic dispatch on `wl_name`:** `coding` -> `code_review` (routes to `"anthropic"` `/v1/messages`; all other WLs route to `"openai"` `/v1/chat/completions`), `rag` -> `rag` (~300-token `_RAG_DOC` + 3-H3 explainer), `summari` -> `summarization` (5-H3 literary summary over Moby Dick carrier), `cache` / `parallel` / `concurrent` -> `short_qa`, `conversational` / `multi-turn` / `chat` -> `multi_turn`, `128k` / `long-context` -> `long_context`, default -> `qa` (~200-token `_QA_TECH_PRIMER` + 4-H3 explainer).
- **MTP-aware prompt discipline:** (1) output framing matches WL artifact shape, (2) H3 subsection headers instead of numbered lists for predictable MTP draft-verify transitions, (3) constraint-only primers that never pre-state the numerical answers.
- **Anthropic `system` lift:** for `target_api == "anthropic"`, `role: "system"` messages are lifted out of `messages[]` and joined into `tc["system"]`, `sub_case["system"]`, and `plan["system"]`.
- **Pass criteria taxonomy (priority order):** `stability` -> `speedup` -> `acceptance_rate` -> `memory_peak` -> `ttft_gate` -> `tps_gate` -> `boolean_error` -> `manual_eval` -> `unknown` (`scope` = `q5` | `q4` | `any`; `threshold` = float adjacent to comparison operator). Supports bullet, table, and table + trailing-bullets forms.
- **Multi-quant reconciliation:** `_session.json.baseline.quant` picks the mode across discovered WLs (`Q4_K_M` tie-breaker).
