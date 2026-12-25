# Grid barriers and phase structure in a persistent decode kernel

Conditions: B70, 32 WGs, SIMD16; production barrier with bounded wait + sticky health.

## 1. Cost of one barrier

| config | full round | last arrival → all released |
|---|---:|---:|
| 1024 thr / 128 GRF | 0.6274 µs | 0.4675 µs |
| 512 thr / 256 GRF | 0.5817 µs | 0.4641 µs |
| health check removed (not acceptable) | 0.4325 µs | 0.2784 µs |

Method: slope of (512 rounds − 32 rounds) / 480 in one kernel. Implementation: epoch counter,
plain L1-UC load polling (not `atomic_ref::load`, which is an RMW), one poller per WG, SLM
broadcast. Conclusion: optimizing the primitive itself is low value; the count and the
**residency around it** (drain, refill, skew) matter more.

## 2. Pure barrier time vs residency

- 741 barriers × pure round ≈ 0.45 ms/step, but the waterfall measured ~1.19 ms of residency
  around barriers (includes prefetch, drain, arrival skew). Do not budget barriers at 0.47 µs only.
- Final count: 35×13 + 1×22 + 12×20 = 717 per step; 98 of them sit inside the all-reduces.
  Non-AR barrier tail proxy (717−98)×0.47 µs = 0.29 ms.

## 3. Ways to cut barriers that worked / did not

| idea | result |
|---|---|
| replace a producer join by a WG barrier where only the WG's own data is consumed | 22→20 per sparse-attention layer, 741→717 per step (kept) |
| defer RMS-norm scaling: accumulate x² inside the DOWN pass, multiply by rs after the barrier (removes norm→DOWN barrier) | **+36.3 µs GDN / +26.0 µs QSA cold**: feedback/RNE work grew 51,200 → 3,317,760 ops (64.8×), 110 GRF-spilled decls; 4 repaired versions still ≥ +5.6 µs |
| sub-group-local redundant norm | +105 µs (SG1) / +28.7 µs (SG4) |
| replace the two grids around an AR by WG barriers | AR 16.0 → 31.1 µs |
| delete the terminal grid after the MLP AR (kernel end synchronizes) | +0.70 µs (no gain) |
| independent head/grid round restructure | −1.4 µs cold but +0.007 ms E2E |

**Superseded (2026-11-16)**: the old rule required "no cross-WG data dependency, no added work/live registers" before a barrier
could be removed; that scope was too strong. Prove that the dependency of the removed synchronization is eliminated or covered by other legal synchronization, then measure the net cost.
A small amount of redundant compute may be worth it, or may regress heavily as in the experiments in the table. kernel completion can cover the tail handoff only when there is no
consumer inside the current kernel and later users have an execution dependency. See the specific conditions in
[mono math/synchronization contract](mono-correctness-contract.md). The rejection results in the table still belong to the original TP4 INT4 baseline.

## 4. Work packing per wave

- Empty tasks in the first wave are pure latency: attention partitions mapped 192 tasks onto 128
  teams with empty parts in wave 1; scheduling only the 120 live tasks gave −10.5 µs cold per layer.
- Phase-wise thread-count trade-offs: `kernel_basic_skills/sycl-simt-codegen/references/grf-threads-private.md`.

## 5. Entry epoch

Reading the previous launch's epoch once per WG (L1-UC) + SLM broadcast beat per-SG reads
(+0.55…+1.56 µs when every SG read it). Four interlayer-entry variants gave ≤0.03 µs —
the 0.17 ms/step interlayer gap is not in the entry code.
