---
type: reference
---

# Prompt: Debug a Failure (`debug`)

**Use when:** Something crashes, produces wrong output, or fails a test (1–10 known failing cases).  
**Pipeline:** Lite (`plan-lite` → `debug` → `Build+ULT` → `fix-verify` → `check` → promote & commit).  
**Hardware needed:** Matches the failing command (CPU-only for Rust unit / Python harness bugs; Panther Lake iGPU or Arc Pro B70 for GPU / E2E bugs).  
**Typical artifacts:** `.laiath/tasks/<task>/validation-testset.yaml`, `debug-graph.json`, `check-findings.md`, `validation-status.json`.

---

## What the harness will run

```text
Your prompt (failing command + raw log)
  │
  ├─▶ [if no command given] debug reproduces the failure first
  │
  ├─▶ plan-lite ──▶ writes debug-lite testset (failing command = test case)
  │                 + minimal Build+ULT brief
  │
  ├─▶ debug (opus) ──▶ verifies the failure signal is trustworthy
  │                    ──▶ isolates root cause ──▶ writes minimal patch
  │                    (if SYCL kernel bug: hands diagnosis to kernel-design-impl)
  │
  ├─▶ Build+ULT ──▶ builds touched crates + unit tests
  ├─▶ runner / executor ──▶ proves the fix on the failing case (1x or 2x passes)
  ├─▶ check (opus) ──▶ reviews diff on the pinned uncommitted fix
  └─▶ promote + commit on feat/<slug>
```

---

## Copy-and-fill template

Fill in the `{{BLANKS}}` and paste everything between the dashed lines into Claude Code.

```text
--- copy from here ---
Task type: debug

Fix: {{ONE-LINE SYMPTOM}}
Model / Target: {{MODEL NAME AND HARDWARE, e.g. Qwen3.6-35B-A3B on Panther Lake iGPU (Linux), or "CPU-only"}}

Reproduce:
{{EXACT COMMAND THAT FAILS}}

Observed output (raw):
{{PASTE EXACT STDERR / LOG TAIL, OR PATH TO A LOG FILE}}

Expected behaviour:
{{WHAT SHOULD HAPPEN INSTEAD}}

Out of scope:
{{UNRELATED PATHS OR MODELS TO LEAVE ALONE}}
--- copy to here ---
```

> **Tip:** Always give raw logs or exact stderr instead of a summary — `debug` first checks whether the failure signal or test script itself is wrong before theorizing a root cause. For SYCL kernel bugs, `debug` still owns root-cause diagnosis and hands `kernel-debug-handoff.json` to `kernel-design-impl` for the kernel fix.

---

## Filled-in example

```text
Task type: debug

Fix: Streaming chat completions leak raw `<|turn>` control markers when thinking is disabled on gemma-4-26B-A4B-it.
Model / Target: gemma-4-26B-A4B-it-UD-Q4_K_M.gguf on Arc Pro B70 (Linux, local GPU)

Reproduce:
curl -sS -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma-4-26B-A4B-it-UD-Q4_K_M","stream":true,"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":32}'

Observed output (raw):
data: {"choices":[{"delta":{"content":"<|thought>\nOkay..."}}]}
data: {"choices":[{"delta":{"content":"<|turn>model\nOK"}}]}

Expected behaviour:
With `enable_thinking: false` (or unset), streaming and non-streaming `/v1/chat/completions` responses emit only `"OK"` with zero `<|thought>` or `<|turn>` markers. Raw `/v1/completions` keeps the full unstripped text.

Out of scope:
Do not change Qwen3.5 / Qwen3.6 reasoning parsers or non-Gemma4 models.
```

---

## Check it yourself when done

- Confirm the validation summary shows `gate_ready: true` at HEAD:
  ```bash
  python .laiath/scripts/validation_status.py summary .laiath/tasks/<task>
  ```
- Inspect the branch commits (one clean fix commit on `feat/<slug>`, never on `main`):
  ```bash
  git -C .laiath/tmp/worktrees/<slug> log --oneline -n 5
  ```
- Confirm the failure is gone by re-running your exact `Reproduce` command against the built binary.

← Back to [Try the harness](../try-the-harness.md) · [All prompt templates](README.md)
