---
description: "Companion status-table template for per-workload and per-feature LAIATH release notes."
---

# LAIATH Workload & Feature Status

**Companion document**: `release_notes.md`

This document carries the per-workload and per-feature status tables
that accompany the release-notes announcement. The release-notes
narrative (achievements, headlines) lives in `release_notes.md`; this
document is the structured data view of the same run.

All status cells below are populated **only** from a tracked CI run on
Intel Panther Lake iGPU SKU1 ({{HW_VALUE}}, {{QUANT_VALUE}}
quantization). Empty `—` cells await the next tracked run; **Enabled**
means the listed acceptance test passed in that run.

---

## Workload status — Long-Context Release Headline

**Current data-collection target** (for the Measured / State columns below):

| Item | Value |
|---|---|
| Hardware | {{HW_VALUE}} |
| Memory bandwidth | {{BW_VALUE}} |
| Model | {{MODEL_VALUE}} |
| Quantization | {{QUANT_VALUE}} |
| Workload shape | 2 concurrent sessions × 32K input + 512 output (66,560 tokens served) |

{{WL_STATUS_SUMMARY}}

| ID | Workload | Shape | Target metric | Measured | Roofline reference (@105 GB/s, 100% column) | State |
|---|---|---|---|---|---|---|
| WL-08 | Parallel Sessions 32K (release headline) | 2 × 32K in / 2 × 512 out, batch-2 | Total throughput boost ≥ 1.30× (radix hit / miss) **and** decode-time TPS ≥ 56.2 tok/s system / 28.1 tok/s per-session (B=2 MTP, ctx_avg=33,024) | — | 56.2 tok/s system / 28.1 tok/s per-session (B=2 MTP k=2) / 45.2 tok/s system (B=2 AR baseline) | — |

**Notes**

- **Roofline reference (single-column policy)** — for WL-08 the
  release headline is the **B=2 MTP-on, 100% @ 105 GB/s** cell from
  the WL-08 MD's `### Roofline Targets — Decode Phase` table
  (`workloads/def/wl-08-parallel-sessions-32k.md` rows 203–208). The
  80%-target column lives in the same table but is **not** the
  release gate — it is shown only in the MD's own pass-criteria
  appendix for budget-derivation provenance.
- **Total served** — 66,560 tokens per release run
  (2 × 32,768 input + 2 × 512 output).
- **Per-session decode TPS** — derived as system TPS ÷ concurrency
  (concurrency = 2), matching the WL-08 MD's "Reported metrics"
  block (rows 239–243).
- **Boost ratio** — `hit_arm.tps_median / miss_arm.tps_median`,
  BW-independent.

---

## Enabled features (all co-running within the 28 GiB UMA budget)

{{M_FEATURES_SUMMARY}}

| Feature | Acceptance test | State |
|---|---|---|
| **Continuous Batching** | WL-08 hit_arm sustains 2-session B=2 throughput within 5% of the B=2 MTP @105 roofline (56.2 tok/s system) | — |
| **Speculative Decoding (MTP k=2, α=0.928)** | WL-08 hit_arm `m5_mtp_drafted > 0` AND `m5_mtp_accepted_rate ≥ 0.85` AND B=2 MTP system TPS ≥ 1.20× B=2 AR baseline (1.245× headline) | — |
| **Prefix Attention (Radix)** | WL-08 hit_arm `n_radix_hits ≥ 1`, `shared_prefix_tokens ≥ 7000`, total wall reduced ≥ 1.30× vs miss_arm | — |
| **Chunked Prefill (T_chunk = 512)** | WL-08 reports `chunked_prefill_active = true` AND peak memory ≤ 28 GiB UMA (mandatory: full-prefill activation at 2 × 32K pushes target to 50.4 GiB → NOT_VIABLE) | — |
| **Turbo Quant (KV cache k3v4)** | WL-08 engine spawn carries `--kv-cache-dtype turboquant_k3v4` AND runtime `kv_cache_dtype = turboquant_k3v4` in the per-iter metrics trace | — |

> **Note on retired features** — the M1–M6 / A1–A5 capability axes
> from the prior multi-WL release rubric are not surfaced here: the
> 2026-05-26 release-notes pipeline focuses on the single WL-08
> long-context release headline. The five features above are exactly
> the set declared "Required" by the WL-08 MD's
> `### Advanced Features & Roofline Impact` table plus the Turbo
> Quant feature injected by the release-notes pipeline at plan-build
> time (see `release-notes-wl-case-gen.md` § "WL-08 hit_arm +
> miss_arm long-context sub_cases (2 × 32K)" → "Turbo Quant
> injection").
