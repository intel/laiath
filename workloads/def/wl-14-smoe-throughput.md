# WL-14: SMOE SSD Expert Offload Throughput

## Summary

Benchmarks SMOE (Substitution-based Mixture of Experts) SSD offload against 
a no-offload baseline on the Qwen3.6-35B-A3B Q4_K_M model with MTP k=2.

The workload runs as a 5-turn multi-turn conversation (same OOP prompts as
WL-02), comparing **decode TPS at turns 2-4** between:
- **SMOE ON**: expert SSD pool at 60% capacity, alpha≤0.35 substitution,
  pool stats enabled (`--ssd-moe-enable --ssd-pool-stats`).
- **SSD OFF**: standard inference without SSD expert offloading.

## CI Profile

- **SMOE ON**: `Q4_K_M-RADIX-MTP-SMOE` — `--ssd-moe-enable --ssd-pool-stats`
- **SSD OFF**: `Q4_K_M-RADIX-MTP` (standard) — reused, no SSD flags
- **Pruned-v2 (192-expert)**: SMOE ON `Q4_K_M-RADIX-MTP-SMOE-PRUNEDV2`, SSD OFF
  `Q4_K_M-RADIX-MTP-PRUNEDV2` — runs under `test_wl_14_prunedv2`, report stem
  `WL-14-prunedv2-*`. Verified passing ≥2x on real hardware (see
  `docs/features/moe-expert-ssd-offload.md` §2.1 Model coverage), but left as
  on-demand (`suite=none`) rather than promoted to Nightly.

## Key Metrics

| Metric | Source |
|--------|--------|
| `decode_tps` (per-turn) | `per_turn_tps` in WL JSON |
| `per_turn_mtp_accept` | MTP draft acceptance per turn |
| `ssd_expert_misses` | Expert pool miss count in feature trace |
| `ssd_expert_hits` | Expert pool hit count in feature trace |

## Configuration

| Parameter | Value |
|-----------|-------|
| Pool fraction | 60% (default) |
| SMOE alpha | 0.35 |
| Prefetch | OFF |
| MTP draft | k=2 |
| Output tokens | 1024 |
| Turns | 5 |
| Input tokens | 256 |
| Concurrency | 1 |
| Cache | NOT cleared between runs (expert cache persists) |
| Server restart | Between SMOE ON and SSD OFF legs |
