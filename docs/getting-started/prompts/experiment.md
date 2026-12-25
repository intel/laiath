---
type: reference
---

# Prompt: Run an Experiment or Measurement (`experiment`)

**Use when:** You want to run a benchmark, A/B comparison, memory measurement, or diagnostic probe and get back exact raw numbers — without shipping a code feature.  
**Pipeline:** Direct light (`runner` / `executor` → raw logs; optional `debug` for diagnosis).  
**Hardware needed:** Target Intel GPU (Panther Lake iGPU or Arc Pro B70) for GPU measurements, or local CPU for host/script measurements.  
**Typical artifacts:** `.laiath/tasks/<task>/prd.md`, raw logs under `.laiath/tmp/t/<task>/` (`python3 .laiath/scripts/laiath_tmp.py --task-dir`) or `.laiath/tasks/<task>/runs/`, concise numeric report.

---

## What the harness will run

```text
Your prompt (command + matrix + metrics to record)
  │
  ├─▶ Main creates task (--type experiment)
  ├─▶ host_ready.py check (when targeting a GPU box)
  ├─▶ runner (short) or executor (long) ──▶ executes exact matrix, saves raw logs
  │     (execution agents report raw measurements only; they do not interpret)
  ├─▶ [optional] debug ──▶ analyzes raw artifacts if you asked for root-cause
  └─▶ Report with raw log paths and measured table (no production code committed)
```

---

## Copy-and-fill template

```text
--- copy from here ---
Task type: experiment

Question to measure: {{WHAT YOU WANT TO COMPARE OR MEASURE}}
Target box / hardware: {{local / remote box, Panther Lake iGPU or Arc Pro B70, Linux or Windows}}
Model: {{PATH TO GGUF FILE}}

Matrix / commands to run:
- Arm A (baseline): {{EXACT FLAGS / ENV VARS / COMMAND}}
- Arm B (variant):  {{EXACT FLAGS / ENV VARS / COMMAND}}

Metrics to capture:
- {{e.g. prefill tok/s, decode tok/s, server_ttft_ms, peak GPU memory, output determinism}}
- Runs per arm: {{e.g. 2 runs each at temperature 0}}

Rules:
- Keep raw logs and report their file paths.
- Stop `laiath-api` cleanly between arms so GPU memory is freed before each run.
- Do not modify engine source code.
--- copy to here ---
```

---

## Filled-in example

```text
Task type: experiment

Question to measure: Compare single-session decode throughput and peak GPU memory of Qwen3.6-35B-A3B with MTP enabled vs. `--no-mtp` across 1K and 4K prompt lengths.
Target box / hardware: Local Panther Lake iGPU (Linux, 32 GB unified memory)
Model: /home/user/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf

Matrix / commands to run:
- Arm A (MTP on, auto-detect sibling MTP file):
  `laiath-api --gguf /home/user/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --max-concurrent 1 --max-ctx 8192 --port 8080`
- Arm B (AR baseline):
  `laiath-api --gguf /home/user/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf --no-mtp --max-concurrent 1 --max-ctx 8192 --port 8080`
- Send 1K and 4K prompts from `workloads/perf-sweep/prompts.json` with `temperature: 0`, `max_tokens: 256`, 2 runs each.

Metrics to capture:
- `laiath_metrics.prefill_ms`, `decode_ms`, `decode_tps`, `server_ttft_ms`
- Peak memory from `GET /v1/stats`
- First 100 characters of each reply to verify coherence

Rules:
- Save full stdout/stderr and JSON responses under the task temp directory (`python3 .laiath/scripts/laiath_tmp.py --task-dir`).
- Stop `laiath-api` via `/laiath:stop-laiath-api` between arms.
- Do not modify engine source code.
--- copy to here ---
```

---

## Check it yourself when done

- Confirm the final table cites the exact raw log file paths and binary commit SHA.
- Confirm no lingering `laiath-api` process is still holding GPU memory:
  ```bash
  pgrep -a laiath-api || echo "No server running"
  ```

← Back to [Try the harness](../try-the-harness.md) · [All prompt templates](README.md)
