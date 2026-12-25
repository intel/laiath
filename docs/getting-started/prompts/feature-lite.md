---
type: reference
---

# Prompt: Add a Small Feature (`feature-lite`)

**Use when:** Adding a small, self-contained engine feature (`<= 2` work packages, `<= ~8` files, **no** on-disk format / public API / shared-contract change, **no** performance acceptance target).  
**Pipeline:** Lite (`plan-lite` → `implement` → `Build+ULT` → `check` \|\| `tier0` → fix loop lite → finish). Skips `scope`, `red-team`, `tier1`/`tier2`, and `repo-ult`.  
**Hardware needed:** Target Intel GPU for `tier0` GPU E2E verification (capped at `<= 10` cases, `<= 15` min/case, `<= 30` min total).  
**Typical artifacts:** `plan-lite.md`, `wp/`, `validation-testset.yaml` (`task_type: [FL]`), `validation-status.json`, `design-alignment.md`, `check-findings.md`.

---

## What the harness will run

```text
Your prompt ("Small feature (lite)" + behaviour + starting files + checks)
  │
  ├─▶ plan-lite (opus) ──▶ plan-lite.md + LITE-CHECK + WP briefs + tier0 testset (<= 10 cases)
  │                        (checks host_ready.py if targeting a GPU box)
  ├─▶ implement (sonnet) ──▶ edits code per WP brief (builds/tests nothing itself)
  ├─▶ Build+ULT ──▶ builds touched crates + changed-code unit tests -> commit cluster
  ├─▶ check (opus) || runner (tier0) ──▶ independent diff review in parallel with GPU E2E smoke
  │     └─(on FAIL or FIX brief)──▶ Fix Loop Lite:
  │           debug / implement fix -> Build+ULT -> fix-verify -> check code gate -> commit -> re-check tier0
  └─▶ Finish (summary.gate_clear=true)
```

> **Upgrade trigger:** If `plan-lite` sees `> 2` work packages, `> 8` files, a contract/API change, or a perf target, it upgrades the task to `feature-enable` — **unless** you explicitly say *"use lite mode"* in your prompt, in which case it stays lite and prints an informational suggestion.

---

## Copy-and-fill template

Fill in the `{{BLANKS}}` and paste everything between the dashed lines into Claude Code.

```text
--- copy from here ---
Task type: feature-lite (please use lite mode)

Goal: {{ONE-SENTENCE SUMMARY OF THE SMALL FEATURE}}
Target hardware & model: {{e.g. Local Panther Lake iGPU (Linux), /home/user/models/<model>.gguf}}

Starting points (files you expect to touch):
- {{FILE PATH 1}}
- {{FILE PATH 2}}

Requirements:
1. {{CONCRETE BEHAVIOUR REQUIREMENT 1}}
2. {{CONCRETE BEHAVIOUR REQUIREMENT 2}}
3. {{EDGE CASE OR NO-REGRESSION REQUIREMENT}}

Verification checks:
- Unit tests: {{UNIT TESTS TO ADD/PASS}}
- GPU E2E check: {{EXACT REQUEST OR BEHAVIOUR TO VERIFY END TO END}}

Out of scope:
- {{WHAT TO LEAVE ALONE}}
--- copy to here ---
```

---

## Filled-in example

```text
Task type: feature-lite (please use lite mode)

Goal: Enable OpenAI-style tool calling for Gemma 4 (`gemma4` arch) in LAIATH.
Target hardware & model: Local Panther Lake iGPU (Linux), /home/user/models/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf

Starting points (files expected to change):
- `laiath/crates/laiath-model/src/arches.rs` (`supports_tools()`)
- `laiath/crates/laiath-api/src/protocol/capability_gate.rs`
- `laiath/crates/laiath-api/src/protocol/openai/handler.rs` and `laiath/crates/laiath-api/src/protocol/responses/handler.rs`
- Follow `laiath/crates/laiath-model/src/tokenizer.rs` (`apply_chat_template_with_tools_checked`) and existing `qwen_xml` / `minicpm5_xml` tool parsers under `laiath/crates/laiath-api/src/tool_parser/`.

Requirements:
1. Prompt rendering: render OpenAI `tools`, parallel `tool_calls`, `role: tool` results, and consecutive system messages token-for-token identically to the official HF `gemma4` `chat_template.jinja` (with golden unit tests).
2. Output parsing: parse non-streaming and streaming (`delta.tool_calls`) tool calls, including parallel calls, nested JSON arguments, prose mixed with tool calls, and `finish_reason: "tool_calls"`.
3. Capability gate: allow `tool_calling` on `gemma4` and update tests and capability docs (`docs/architecture/capability-graph.json`, `docs/architecture/capability-gates.md`).
4. `prompt_offset_hint`: confirm `prompt_hint.rs::rendered_offset` resolves (`outcome=resolved`) on `gemma4` requests with tools.
5. Radix / SWA prefix reuse: verify repeating a multi-turn tool conversation hits the radix cache on the second replay.
6. Thinking: optional — leave unchanged if non-trivial and state status in the summary.

Verification checks:
- Unit tests: HF render parity, streaming & non-streaming parser, capability gate, and `prompt_offset_hint`.
- GPU E2E check: start `laiath-api` with the Gemma 4 GGUF and verify non-streaming tool round-trip, streaming round-trip, parallel tool calls, `prompt_offset_hint` `outcome=resolved`, and radix cache hit on replay.

Out of scope:
- Do not alter `qwen35`, `qwen35moe`, or GDN KV-cache paths.
```

---

## Check it yourself when done

- Confirm `gate_ready: true` across all `tier0` cases at HEAD:
  ```bash
  python .laiath/scripts/validation_status.py summary .laiath/tasks/<task>
  ```
- Inspect the branch commits and diff summary:
  ```bash
  git -C .laiath/tmp/worktrees/<slug> log --oneline -n 6
  ```

← Back to [Try the harness](../try-the-harness.md) · [All prompt templates](README.md)
