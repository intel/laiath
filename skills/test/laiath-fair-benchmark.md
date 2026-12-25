---
name: laiath-fair-benchmark
description: Use when comparing LAIATH against llama.cpp, vLLM, SGLang, OpenVINO GenAI, Ollama, or any other inference engine. Enforces fairness — same GPU, same weights, same tokenizer, same precision, same prompt distribution, same sampling, same SLA. Failed candidates are reported, not discarded.
---

# LAIATH Fair Benchmark Skill

> **⚠️ ABI v0.7 cleanup (2026-05-30).** This skill's guidance below
> ("Always set `--kv-tier2-mb`...") is OBSOLETE. The session-level
> tier cache was removed; there is no tier-2 to size. The radix prefix
> cache is now always on (paged KV is the sole backend; `--radix-cache`
> flag removed 2026-06-01) — when comparing against another engine,
> match its prefix-cache configuration to LAIATH's always-on radix
> tree. Drop the `--kv-tier2-mb` guidance from the worked examples.

Fairness charter for any cross-engine comparison. LAIATH's published wins
have to survive a hostile reader: a llama.cpp maintainer who will ask
"same GGUF? same tokenizer? same sampling seed? what was your SLA?" before
conceding the number.

This SKILL codifies what must match, what may legitimately differ, and
what to do with candidates that failed the SLA (keep them in the report,
not discard them).

Preflight: run `skills/test/laiath-fallback-gate.md` first. A tainted LAIATH run
cannot anchor a fairness claim.

---

## When to use

- Any benchmark that puts a LAIATH number next to a non-LAIATH number.
- Release blog posts, K-articles, marketing charts, conference submissions.
- Internal "should we switch to engine X?" investigations.

Do NOT use for LAIATH-vs-LAIATH comparisons across commits (that's a
regression check, not a fairness comparison).

---

## Same everything

Every field below must match across all engines in the comparison. If a
field cannot match (e.g., a competitor does not support the same
tokenizer), the run becomes an `incomparable` row, not a silent skip.

### Hardware
- GPU SKU and generation: `Arc 140V (Lunar Lake, Xe2)` — not "Intel iGPU".
- Driver version: `xpu-smi discovery` must be captured and cited.
- Level-Zero version: from `sycl-ls`.
- oneAPI compiler major.minor (engines that compile kernels depend on it).
- CPU, RAM, PL1/PL2 power limits — iGPU shares the package, and a PL1 set
  to 30W vs 65W produces a different curve. Report both.

### Model
- **GGUF SHA256 pinned** — not filename. `Qwen3.5-35B-A3B-Q4_K_M.gguf`
  exists at multiple SHA256s across the ecosystem. The report cites the
  SHA256.
- For non-GGUF engines (vLLM, SGLang), the equivalent safetensors SHA256
  of every shard.
- Precision: `Q4_K_M`, `Q8_0`, `FP16`, `BF16`. Never compare across
  precisions without explicit labelling.

### Tokenizer
- Tokenizer SHA (either the `tokenizer.model` SHA256 or the Hugging Face
  tokenizer-config commit hash).
- If tokenizers disagree (one engine uses a fused BPE, another uses a
  split version), the comparison is incomparable — report as such.

### Prompt distribution
- Exact prompt set, stored under `ext_bench/prompts/` or equivalent, with
  `prompts.sha256`.
- If prompts are generated, fix the seed: `--prompt-gen-seed 42`.
- Length distribution reported: `min / p50 / p95 / max` token count.

### Sampling
- Greedy (`temperature=0`) is preferred for fairness.
- If non-greedy is required for realism, pin `top_p`, `top_k`, `seed` —
  and every engine must honor the same seed (not all do; surface the
  ones that don't as incomparable for that axis).

### SLA
- TTFT threshold: e.g., `TTFT ≤ 300 ms`.
- Decode floor: e.g., `decode ≥ 25 tok/s sustained`.
- Steady-state window definition: "median of 10 runs after 3 warmup runs".
- Burst definition: "single-shot run with cold KV cache, cold model
  weights, cold compile".

---

## What can legitimately differ

The comparison is fair only if each engine runs its best configuration.
Document the differences transparently:

- Engine-specific flags tuned per engine (e.g., llama.cpp `-ngl 40`,
  LAIATH `--kv-tier2-mb 256`). Each engine's tuning doc cited.
- Runtime config: thread count for CPU offload, batch size, quantization
  kernel choice.
- Scheduling policy: if engine A supports continuous batching and engine
  B does not, run both in their native mode and label the difference.

These differences are the point of comparing engines. They're only
unfair when the LAIATH side got tuning and the competitor got defaults.
A fair report shows: "LAIATH best config vs llama.cpp best config, as
tuned by a reader familiar with each."

---

## Output rules

1. **Keep failed SLA candidates in the report.** Verbatim rule:

   > "The fastest SLA-failing candidate is not the best deployment
   > command."

   A run that hits 80 tok/s decode but crashes on 10% of requests is a
   data point about the engine's operating range, not a winner. It stays
   in the table with an `SLA: FAIL` column.

2. **Separate steady-state from burst.** Two tables, not one. Steady-state
   is median over N ≥ 10 runs after ≥ 3 warmup runs. Burst is a single
   cold-cache run. Combining them hides the ramp behavior that matters
   for user-visible TTFT.

3. **Report tokenizer disagreement as `incomparable`.** Do not silently
   skip the row. The reader needs to know the comparison could not be
   made, not that the competitor was worse.

4. **Cite the GGUF/safetensors SHA256, not the filename.** The reader
   must be able to reproduce bit-identically.

5. **Cite the help snapshot.** The sweep must have passed
   `skills/test/laiath-help-flag-validator.md` and cite the snapshot SHA256
   in the report header.

6. **Emit a fallback gate result.** The sweep must have passed
   `skills/test/laiath-fallback-gate.md` or have an explicit
   `intentional-fallback` declaration. Every cell in the LAIATH column
   carries a `[TAINTED]` prefix if tainted.

---

## LAIATH-specific pitfalls

- **`--kv-tier2-mb` not set** — LAIATH falls back to the cold tier-3
  disk path. llama.cpp keeps KV in RAM by default. Comparing a tier-3
  LAIATH against a RAM-resident llama.cpp is unfair to LAIATH and
  produces a misleading negative result. Always set `--kv-tier2-mb`
  explicitly for fair runs.
- **Arc 140V thermal throttling** — sustained load after ~90s downclocks
  the iGPU. Run sweeps with steady-state windows ≤ 60s, cool-down ≥ 30s,
  re-run.
- **Level-Zero driver reload between runs** — forces cold kernel
  compile, inflates the next-run TTFT by seconds. Pin the driver; do NOT
  `xpu-smi reset` mid-sweep.
- **MTP enabled while comparing non-MTP engines** — LAIATH's
  multi-token prediction is a scheduling advantage. Comparing
  `LAIATH + MTP` to `llama.cpp` (no MTP) is fair only if labelled as
  such. Emit MTP-on and MTP-off rows separately.
- **Expert cache cold-start** — MoE models (Qwen3.5-35B-A3B) benefit
  from warm expert caches. Run ≥ 3 warmup requests before steady-state
  measurement. Cite hit rate ≥ 80% or declare the run tainted.

---

## Canonical fair-run config template

Every fair comparison ships with this YAML pinned at the top of the
report:

```yaml
fair_run:
  id: "laiath-vs-llama-cpp-20260426"
  hardware:
    gpu: "Arc 140V (Lunar Lake)"
    gpu_driver: "31.0.101.5518"
    l0_version: "1.17.6"
    cpu: "Core Ultra 7 258V"
    pl1_watts: 30
    pl2_watts: 37
  model:
    name: "Qwen3.5-35B-A3B"
    precision: "Q4_K_M"
    gguf_sha256: "8c9a…e102"
    tokenizer_sha: "5d1b…c37f"
  prompts:
    path: "ext_bench/prompts/release-v2.jsonl"
    sha256: "ff02…4a91"
    count: 128
    length_p50: 410
    length_p95: 1650
  sampling:
    mode: "greedy"
    seed: 42
  sla:
    ttft_ms: 300
    decode_tok_s: 25
    steady_state_window_runs: 10
    warmup_runs: 3
  engines:
    - id: "laiath"
      commit: "d0f10dff75db"
      help_snapshot_sha256: "3f4a…e201"
      flags: "--kv-tier2-mb 256 --max-concurrent 4"
      fallback_gate: "PASS"
    - id: "llama-cpp"
      commit: "b3100"
      flags: "-ngl 40 -c 4096 --batch-size 512"
```

---

## Output contract

- **Problem class**: fairness charter audit
- **What was checked**: [fields from the "Same everything" block that
  were verified, each with anchor to the config YAML or the run log]
- **Strongest signal**: [the single most load-bearing fairness
  violation, or the single most convincing match; quote + location]
- **Current best hypothesis**: [1 sentence — e.g., "comparison is fair
  as configured" / "tokenizer SHA mismatch makes row incomparable", with
  confidence]
- **Ruled out**: [axes that looked concerning but were shown equivalent
  across engines, with why]
- **Next step**: [one concrete action — e.g., "re-run llama.cpp with
  `-c 4096` to match LAIATH max-ctx"], whose
- **Production risk**: None / Low / Medium / High (risk is the
  reputational exposure if a published number is later shown unfair;
  with one-sentence justification)
