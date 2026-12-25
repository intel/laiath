---
type: reference
---

# Prompt: Enable a New Model (`model-enable`)

**Use when:** Bringing up a new model family, architecture variant, quantization, or multimodal head in LAIATH.  
**Pipeline:** Heavy (`S0`–`S10`: host readiness → platform profile → GGUF analysis → `scope` → `analysis-summary.md` → Epic roadmap confirm → sequential `Quality → Perf` sessions).  
**Hardware needed:** Target Intel GPU (Panther Lake iGPU or Arc Pro B70), local or on a named remote box, plus the model GGUF weights.  
**Typical artifacts:** `gguf-analysis.md`, `scope/scope.json`, `analysis-summary.md`, `session-prompts.md`, `plan.md`, `wp/`, `validation-testset.yaml`, `validation-status.json`, `monitor-final/`.

---

## What the harness will run

```text
Your prompt (model GGUF / HF URL / arXiv paper + target Intel GPU)
  │
  ├─▶ S0 / S0b / S1  Type task -> host_ready.py check -> declare & confirm platform profile
  ├─▶ S2 Analysis    model_intake.py -> plan (GGUF-analysis mode) writes gguf-analysis.md
  │                  (paper-only URL: scope mark pass proposes candidate GGUFs -> Main picks one; verified by scope_validate.py --mark)
  ├─▶ S3 / S4 Scope  scope (opus) -> scope/scope.json -> epic.py summary -> analysis-summary.md
  │
  ├─▶ S5 Epic Split  You confirm the multi-stage roadmap once -> epic.py create
  │     │            writes session-prompts.md (sequential Quality -> Perf sessions)
  │     │
  │     └─▶ Each session (pasted into a clean Claude session):
  │           ├─▶ S7 Plan & Review  plan (L1 + testset) || research (L2 facts) + red-team
  │           ├─▶ S8 Implement      kernel-design-impl (SYCL kernels) + implement (Rust) + Build+ULT
  │           ├─▶ Prep              one-shot reference oracle capture (--tier prep)
  │           ├─▶ Review || Tier 0  check (design alignment) in parallel with GPU boot/smoke
  │           ├─▶ S9 Tier 1 -> 2    conformance, cosine staircase, parity -> long-context & perf
  │           │     └─(any FAIL)──▶ Debug Fix Loop (debug -> Build+ULT -> verify -> code gate -> commit)
  │           └─▶ S10 Stage Exit    gate_clear -> monitor-final.zip -> auto PR -> next session
```

> **Notes:**
> - `model_intake.py` does not auto-convert Hugging Face safetensors to GGUF — supply a `.gguf` (or a converter command) in your prompt. Disagreements between GGUF metadata, vendor code, and model cards are flagged in `gguf-analysis.md`.
> - Weight licenses are recorded as preconditions; missing weights download automatically in headless runs and ask for authorization interactively.
> - SYCL kernels are designed and reviewed exclusively by `kernel-design-impl` with `>= 2x` run-to-run determinism; per-model specs live under [`docs/models/`](../../models/).

---

## Copy-and-fill template

Fill in the `{{BLANKS}}` and paste everything between the dashed lines into Claude Code.

```text
--- copy from here ---
Task type: model-enable

Enable {{MODEL NAME}} in LAIATH.
Model source: {{LOCAL .GGUF PATH, HUGGING FACE URL, OR ARXIV PAPER URL}}
Draft / extra weights (if any): {{MTP / DSPARK / MMPROJ PATH OR "none"}}
Reference code / oracle (optional): {{HF REPO URL OR LOCAL REFERENCE PATH}}
Target hardware: {{Panther Lake iGPU (Linux/Windows) or Arc Pro B70 (Linux, local or remote)}}

Stages / capabilities wanted (in order):
1. {{e.g. Plain autoregressive (AR) prefill + decode + chat/tool/streaming API}}
2. {{e.g. Multi-session batch_decode}}
3. {{e.g. Speculative decoding (MTP / DSpark / DFlash2) — or "none"}}

Hard invariants:
- {{e.g. Keep recurrent/conv state in f32; no silent downcasting}}

Acceptance criteria:
- Loads GGUF cleanly on the target GPU and runs greedy prefill + decode.
- Per-layer cosine similarity and greedy output match the reference oracle on fixed prompts.
- Tokenizer and chat-template conformance passes.
- No regression on existing supported models (e.g. Qwen3.6-35B-A3B).

Out of scope:
- {{e.g. Vision / mmproj path, other quantizations}}
--- copy to here ---
```

---

## Filled-in example

```text
Task type: model-enable

Enable MiniCPM-V-5-15B-A2.5B (text path) in LAIATH. Plan this as a multi-stage epic and deliver each stage in order on its own commits:

1. Plain autoregressive (AR) prefill + decode and client API (thinking, tool calling, logprobs, streaming, completions, long context).
2. `batch_decode`: M sessions x 1 token in one batched dispatch chain.
3. DSpark speculative decoding: add a re-runnable safetensors-to-GGUF converter for the draft weights, verify tensor parity, and match AR greedy output token-for-token.
4. `batch_draft` and `batch_verify_M_N`: M sessions x N tokens in one kernel with mixed per-session acceptance and in-batch state rollback.

Model source: /home/user/models/MiniCPM-V-5-15B-A2.5B-GGUF/MiniCPM5-16a3-1113opd-it164-q3gud.gguf
Draft / extra weights:
- Draft: /home/user/models/MiniCPM-V-5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-1113-Dspark.safetensors
- Co-located predictor: /home/user/models/MiniCPM-V-5-15B-A2.5B-GGUF/predictor-1113opd-current_prev-bf16train-f32.gguf (inspect reference code during Scope to decide whether DSpark uses it and record the rationale).
Reference code / oracle: /home/user/models/minicpm4-moe-15b
Target hardware: Local Intel Panther Lake iGPU (Linux)

Hard invariants:
- Every GDN recurrent/conv state buffer across AR, batch_decode, draft, verify, and rollback must stay `f32`.
- All batched paths must be true batched launches (dispatch count independent of M and N), verified with dispatch-count assertions and greedy parity against single-session AR.

Acceptance criteria:
- Loads GGUF on the local GPU and runs text-only prefill + decode.
- Per-layer cosine staircase against CPU/HF reference oracle shows no single-layer collapse; greedy output matches reference.
- Tokenizer and chat-template conformance (S-586) passes.
- No regression on existing architectures (Qwen3.6-35B-A3B MTP and Qwen3.8-27B).

Out of scope:
- Vision path (`mmproj` / image input) and other quantizations beyond the provided GGUF.
```

---

## Check it yourself when done

- Check the current stage or next epic session:
  ```bash
  python .laiath/scripts/stage_io.py next .laiath/tasks/<task>
  ```
- Inspect the validation gate summary at HEAD:
  ```bash
  python .laiath/scripts/validation_status.py summary .laiath/tasks/<task>
  ```
- For a multi-stage epic, open `.laiath/tasks/<parent-task>/session-prompts.md` to copy the ready-made prompt for the next `Quality` or `Perf` session.

← Back to [Try the harness](../try-the-harness.md) · [All prompt templates](README.md)
