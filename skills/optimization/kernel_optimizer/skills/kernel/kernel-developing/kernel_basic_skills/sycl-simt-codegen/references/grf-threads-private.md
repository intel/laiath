# GRF mode, work-group size, private memory (SYCL SIMT on Xe2)

Conditions: B70, 32 persistent WGs (one per resident slot), SIMD16, cold read-only eviction.

## 1. Doubling GRF does not hide halving the sub-group count

Moving a phase-rich kernel from 1024 threads / 128 GRF to 512 / 256 GRF (to make room for
register-resident data): cold +12.11 µs (no spill, instructions 38290→42006) and +22.94 µs for a
second mapping (15 GRF-spilled declarations). Active SGs/WG 64→32 turned single-wave phases into
2 waves (routed UP) and 4 waves (Tile8 DOWN). *observation, 2 versions*

## 2. The best configuration is per phase — and a persistent kernel can only have one

| phase (standalone) | 1024 / 128 | 512 / 256 |
|---|---:|---:|
| MoE DOWN | 8.89 µs | 12.40 µs |
| router GEMV | 5.30 µs | 4.72 µs |
| v7 routed UP | 9.00 µs | 10.99 µs |

A whole-step persistent kernel cannot switch GRF mode between layers/phases; pick by the
dominant phases, or keep one kernel per layer type.

## 3. Report private_size and spill separately

- `private_size` can be a pre-existing argument/parameter area (29.5 KB in one kernel) — not spill.
- Zero spill does not mean a good schedule: +6.17 µs and +26 µs regressions had no spill.
- Typical spill trigger: keeping an activation slice resident (2 KiB/SG → 6.6 KB spill,
  1 KiB/SG → 3.9 KB spill); whole-row shared-expert variants spilled 8.9–9.2 KB.
- **Spill only when stages are combined (trap, 2026-12-06):** each stage alone had 0 spill, the whole
  decode step in one kernel spilled 26 KB (SIMT) / 3.9 KB (ESIMD). Locals written only under a
  condition (a prefetch buffer loaded under `if`, an array filled under `if (sgid < 30)`) became
  loop-carried phis of the layer loop and stayed live through every stage. Count the phis in the
  loop header of the dumped LLVM IR; zero-initialize those locals (26 KB → 0; ESIMD 3.9 → 1.1 KB).
  The icpx "spilled around N" warning had disappeared while the real spill was 26 KB: read
  `.spill size` from the IGC ISA dump ([case](../../../kernel_specific_skills/megakernel-decode/references/case-minicpm5-2b-whole-step-b70.md)).
- 2026-11-16 addendum: a missing metadata field is unknown, not 0. Record GRF spill, flag spill,
  private area and actual dynamic SLM separately. Zero spill is a resource observation; on its own it
  does not prove the kernel is faster. If the task has a pre-declared hard resource gate, follow that
  gate; do not change it ad hoc after seeing the performance.

## 4. Checklist when changing GRF/WG size

- Recompute waves per phase (tasks ÷ active SGs) — a wave boundary costs a full stage latency.
- Re-audit the first-wait window (`inflight-and-load-shape.md`) — it changes with the allocator.
- Re-measure cross-WG sync and in-kernel communication; their cost depends on SG count of the
  communicating sub-groups.
