# Roofline and step accounting for a multi-GPU persistent decode kernel

## 1. Three roofline levels (B70, 600.24 GB/s measured stream bandwidth)

| level | definition | Qwen3.8 TP4 | Qwen3.6 TP2 ref |
|---|---|---:|---:|
| (a) | bytes/rank ÷ stream BW | 4.171 ms | 3.074 ms |
| (b) | per-segment stream time from a measured t_bar(length) curve + end barrier | 4.822 ms | 3.459 ms |
| (c) | (b) + all-reduce model | **5.803 ms** | 3.746 ms (AR proxy) |

(c) = memory 4.515758 ms + 402 × 0.76205 µs + 99 × (10.6666 − 0.76205) µs (402 segments = 303
barriers + 99 AR boundaries). (c) is fixed as the reference time for this historical table, and the ratio is T_ref / T_measured; it does not include extra
grid barriers beyond the 402 segments, so model-inherent sync shows up as lost efficiency.

## 2. Residual budget — the most useful view

Subtract measured/proxied fixed costs from TPOT and express the remainder as effective GB/s:

| block | ms/step |
|---|---:|
| all-reduce proxy (72 × 15.2 + 25 × 8.6 µs + PLE extra) | 1.310 |
| non-AR barrier tail proxy (619 × 0.47 µs) | 0.291 |
| interlayer gap | 0.174 |
| logits | 0.570 |
| other outside-decoder | 0.338 |
| **residual: weight stream + compute + skew** | **6.332** (2.149 GB → ~340 GB/s) |

Targets then become bandwidth requirements: 7.99 ms needs ~405 GB/s logical on the residual,
7.25 ms ~470 GB/s — compare with the best single stage (456 GB/s) and no-compute read
(500–530 GB/s) to judge feasibility. Error of this split ≥ ±0.3 ms.

## 3. Overlap ratio R — use for ranking only

R = (NULL + t_bar − cold) / min(NULL, t_bar). Negative values occur (−93% … −168%) because NULL
and memory time are not additive; report them raw, never clip, never use R as a proof.

## 4. Gate sequence (each step can reject)

math → uninstrumented full-layer cold A/B (3 pairs) → full final-ISA audit (UC/atomic sites,
selected zebin, resources) → real 4-GPU 8 replays + cross-rank SHA → same-service
formal→off→on→formal A/B/A + GSM8K → install → MTP regression. Attribute gains only to the
same-SO switch delta (one line: 138.3 µs total ABA, only 61.9 µs attributable to the switch).

## 5. Boundaries between mono per-stage and model-level references (2026-11-16)

- The numbers and gate order above belong to the historical TP4 INT4. New campaigns proceed by the
  [L0/L1/milestone workflow](mono-optimization-workflow.md); do not load the full model for every small candidate.
- Distinguish the pure-operator `max(bytes/BW, compute/peak)`, the segment/sync reference, and the model
  reference that includes a measured communication proxy. The coverage of launch, handoff, extra partials, and fixed costs must be stated clearly. A communication proxy is not
  a proven physical lower bound, and copy bandwidth is not necessarily a strict upper bound for a read-only kernel.
- `p = T_ref / T_measured`; a target p corresponds to `T_target = T_ref / p`. Report the fixed historical reference and the corrected
  reference separately; raising the percentage by changing the reference is not an optimization. This ratio is also not HBM/EU utilization.
- Compute the workload of each model by its own TopK, attention/GDN, TP, dtype, and rounding semantics. Some front
  segment of the reference implementation may also be far below 70%; do not apply its overall ratio requirement to every small stage.
- When preloading crosses stages, compare the merged interval. If a single segment's ratio exceeds 100%, first check the accounting/boundaries; do not discard the raw value
  or call it exceeding the physical limit. Phase maxima of different WGs cannot be added directly.
- The residual budget is a diagnostic decomposition with error. An independent device-event decoder and the frontend TPOT
  cannot be strictly subtracted to get CPU time. Event intervals may also contain host submission gaps.
- When hardware counters are missing, record unknown. Logically repeated KV requests, active branch slots, and busy-span cannot
  substitute for actual HBM traffic, occupancy, or hardware utilization.
