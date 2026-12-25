---
type: reference
---

# Prompt: Enable a Major Feature (`feature-enable`)

**Use when:** Building a new engine feature larger than 2 work packages or ~8 files, touching an on-disk format, public API, or shared contract, or requiring a performance acceptance target.  
**Pipeline:** Heavy (`S0`–`S10p`: host readiness → platform profile → `scope` → `analysis-summary.md` → Path mode roadmap confirm → `plan` + `red-team` → `implement` → `Build+ULT` → `check` \|\| `tier0` → `tier1` → `tier2` perf sweep → finish).  
**Hardware needed:** Target Intel GPU (Panther Lake iGPU or Arc Pro B70), local or remote.  
**Typical artifacts:** `scope/scope.json`, `analysis-summary.md`, `path-handoff.json`, `plan.md`, `wp/`, `validation-testset.yaml`, `validation-status.json`, `design-alignment.md`, `check-findings.md`.

---

## What the harness will run

```text
Your prompt (behaviour + target models/paths + observable acceptance criteria)
  │
  ├─▶ S0 / S0b / S1   Type task -> host_ready.py check -> declare & confirm platform profile
  ├─▶ S3 / S4 Scope   scope (opus) reads docs/features/ & ref repos -> scope.json + analysis-summary.md
  │                   (no GGUF analysis unless the feature loads its own weights)
  ├─▶ S5p Path Mode   Default for multi-part features: you confirm roadmap once
  │                   -> path-handoff.json + path-prd.md (runs stages in ONE task)
  ├─▶ S7 Plan         plan (L1 + testset w/ mandatory perf sweep) || research (L2 facts) + red-team
  │                   + runner runs probe, runtime-assumption checks (ra), and --at-base perf baselines
  ├─▶ S8 Implement    implement (Rust) / kernel-design-impl (SYCL) -> Build+ULT -> commit cluster
  ├─▶ Review || S9    check (design-alignment) || tier0 -> tier1 -> tier2 (perf sweep)
  │     └─(any FAIL)──▶ Debug Fix Loop (debug -> Build+ULT -> fix-verify -> code gate -> commit)
  └─▶ S10p Exit       gate_clear + task-done-audit -> optional perf optimization session
```

---

## Copy-and-fill template

Fill in the `{{BLANKS}}` and paste everything between the dashed lines into Claude Code.

```text
--- copy from here ---
Task type: feature-enable

Add {{FEATURE NAME}} to the engine.

Behaviour:
{{WHAT SHOULD HAPPEN IN 2-4 SENTENCES, INCLUDING PUBLIC API / CLI / CONFIG FLAGS}}

Applies to:
- Models: {{e.g. Qwen3.6-35B-A3B, gemma-4-26B-A4B-it}}
- Execution paths: {{single request, continuous batching, chunked prefill, speculative decoding}}
- Target hardware: {{Panther Lake iGPU (Linux/Windows) or Arc Pro B70 (Linux, local or remote)}}
- Model GGUF path: {{PATH TO GGUF FILE ON THE TARGET BOX}}

Acceptance criteria:
1. {{FUNCTIONAL CHECK — EXACT OBSERVABLE API OUTPUT, LOG EVENT, OR METRIC}}
2. {{PARITY CHECK — SAME GREEDY OUTPUT AS BASELINE ACROSS ALL AFFECTED PATHS}}
3. {{PERFORMANCE CHECK — e.g. NO DECODE/PREFILL REGRESSION > 3% AT 1K/4K/8K, OR TARGET TOK/S}}
4. {{DOCS / REGISTRY — UPDATE docs/features/feature-registry.yaml AND FEATURE DOC}}

Out of scope:
- {{PATHS, MODELS, OR FOLLOW-UP WORK TO LEAVE ALONE}}
--- copy to here ---
```

> **Reminders:**
> - **Perf sweep is mandatory** on every `feature-enable` task, so always name the target model, context lengths, and hardware box.
> - **Exact semantics on perf paths:** Optimization paths must preserve the exact operation over the full input domain across single, batched, chunked, and speculative paths (`.claude/rules/behavioral-guidelines.md` §9).
> - If `scope` or `plan` discovers the change fits `<= 2` work packages and `<= ~8` files with no contract/perf impact, it suggests switching to `feature-lite`.

---

## Filled-in example

```text
Task type: feature-enable

Add per-request KV-cache lifecycle placement hints (`execution_plan`) to the OpenAI and Anthropic HTTP APIs and radix cache scheduler.

Behaviour:
Allow agent clients to pass an optional `execution_plan` object specifying agent role, retention policy, and placement priority (`p0`–`p3`, up to pinning) so high-value shared system prefixes are retained in GPU/host KV tiers ahead of short-lived subagent turns. When omitted, behaviour matches the existing LRU radix eviction policy.

Applies to:
- Models: Qwen3.6-35B-A3B (`Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`)
- Execution paths: single request, continuous batching (`--max-concurrent 4`), chunked prefill, MTP speculative decoding
- Target hardware: Local Intel Panther Lake iGPU (Linux)
- Model GGUF path: /home/user/models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf

Acceptance criteria:
1. Requests with `execution_plan` parse cleanly on `/v1/chat/completions` and `/v1/messages`, and pinned blocks are not evicted under memory pressure from lower-priority concurrent sessions.
2. Greedy output with hints enabled matches baseline output token-for-token across single-session and 4-session batched replay.
3. Mandatory perf sweep (1K, 4K, 8K prompts) shows zero regression (> 2%) when `execution_plan` is omitted.
4. Register the feature in `docs/features/feature-registry.yaml` and document request fields and limits under `docs/features/`.

Out of scope:
- Changing MoE SSD expert offloading or non-Qwen architectures' SWA ring eviction.
```

---

## Check it yourself when done

- Check the current Path/Stage state:
  ```bash
  python .laiath/scripts/stage_io.py next .laiath/tasks/<task>
  ```
- Confirm all tiers (`tier0`, `tier1`, `tier2`) are fresh PASS at HEAD:
  ```bash
  python .laiath/scripts/validation_status.py summary .laiath/tasks/<task>
  ```
- Review the design-alignment checklist and findings in `.laiath/tasks/<task>/design-alignment.md` and `check-findings.md`.

← Back to [Try the harness](../try-the-harness.md) · [All prompt templates](README.md)
