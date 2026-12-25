---
type: reference
---

# Prompt: Performance Optimization Session (`perf`)

**Use when:** A model or feature **already passes quality validation**, and you want to profile hotspots and optimize decode or prefill speed toward the hardware roofline.  
**Pipeline:** Two-stage performance loop (`profiling` → `kernel-perf-optimization` → `kernel-design-impl` diff review + R2R >= 2x → verify & keep/revert).  
**Hardware needed:** Target Intel GPU (Panther Lake iGPU or Arc Pro B70) with oneAPI 2026.1.0, `skills/optimization/kernel_optimizer`, and optionally `vtune-lite` / VTune for hardware counters.  
**Typical artifacts:** `platform-derived.json`, `perf-targets.yaml`, hotspot table, `perf-reuse-ledger.md`, before/after `PERF_RATIO` records.

> **Important guardrail:** Never route a brand-new model bring-up, new feature, or correctness bug to `profiling` / `kernel-perf-optimization`. Those must pass quality validation first (either as a standalone quality task or as the quality session of an Epic/Path).

---

## What the harness will run

```text
Your prompt (already quality-ready model/feature + target metric)
  │
  ├─▶ Basis & Baseline ──▶ compute roofline bound + measure starting tok/s
  │
  ├─▶ Round loop (up to 5 prefill + 5 decode rounds; stops on target met or 3-round plateau):
  │     ├─▶ profiling (sonnet, read-only) ──▶ LAIATH host trace + vtune-lite
  │     │     ──▶ ranked kernel / host-overhead hotspot table
  │     ├─▶ Select ONE top hotspot & reuse level (G0-G3 -> kernel-design-impl; G4-G7 -> KO)
  │     ├─▶ kernel-perf-optimization (opus) ──▶ prepares kernel_optimizer workflow args
  │     ├─▶ Main launches kernel_optimizer workflow (auto in perf session; asks elsewhere)
  │     │     └─▶ Accept -> Reference -> [Propose -> Write -> Test -> Keep/Drop] -> Integrate
  │     ├─▶ kernel-design-impl (opus) ──▶ diff-reviews integrated kernel (race/OOB) + R2R >= 2x
  │     └─▶ Verify ──▶ re-measure end-to-end tok/s + full-domain semantics check
  │           (keep if >= 1.12x gain on target point and >= 0.95x on all other points)
  │
  └─▶ EXIT-REPORT (% of roofline, before/after tok/s) + commit on feat/<slug>
```

---

## Copy-and-fill template

```text
--- copy from here ---
Optimize performance for {{MODEL / FEATURE NAME}} (already quality-ready).

Model: {{PATH TO GGUF FILE}}
Target hardware: {{Panther Lake iGPU (Linux/Windows) or Arc Pro B70 (Linux)}}
Workload & context points: {{e.g. single-session decode and prefill at 4K and 8K context, temperature 0}}
Current baseline: {{e.g. 38 tok/s decode at 4K (or "measure baseline first")}}
Target: {{e.g. reach >= 75% of achievable decode roofline / >= 60% of prefill roofline}}

Optimization rules:
- Run `profiling` first to produce a ranked hotspot table before optimizing any kernel.
- Preserve exact greedy semantics over the full input domain across single, batched, chunked, and speculative paths (no hidden vocabulary/top-k approximations).
- You have my approval to run the `kernel_optimizer` workflow on the top ranked hotspot once profiling finishes.
- Every integrated kernel must pass `kernel-design-impl` diff review (race/OOB) and >= 2x run-to-run determinism checks.
--- copy to here ---
```

---

## Filled-in example

```text
Optimize performance for Qwen3.6-35B-A3B decode (quality validation already passed on HEAD).

Model: /home/user/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
Target hardware: Panther Lake iGPU (Linux, local GPU)
Workload & context points: Single-session MTP decode at 4096 and 8192 context (`workloads/perf-sweep/prompts.json`, temperature 0)
Current baseline: Measure baseline at HEAD first.
Target: Reach >= 65% of achievable speculative decode roofline at 4K and 8K without regressing 1K decode or prefill by more than 5%.

Optimization rules:
- Run `profiling` first to rank kernel and host-overhead hotspots.
- Preserve exact semantics over the full input domain (no approximate argmax or pruned candidate subsets).
- You have my approval to launch the `kernel_optimizer` workflow on the top ranked GPU kernel hotspot.
- Gate every kernel integration on `kernel-design-impl` race/OOB diff review, >= 2x R2R determinism, and quality tripwire parity.
```

---

## Check it yourself when done

- Check the `EXIT-REPORT` percentages against the achievable roofline and the before/after tok/s comparison.
- Confirm every kernel change has a matching reference test (`pytorch_reference_test.rs`) and passed `>= 2x` determinism runs.
- Inspect the live/final perf lane in the Harness Monitor (`/laiath:harness-monitor`) under **Perf profiling & tuning**.

← Back to [Try the harness](../try-the-harness.md) · [All prompt templates](README.md)
