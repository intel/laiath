# Scheduling, residency and power under real prefill kernels (2026-12)

Observations (O unless marked) from the Qwen4-35B-A3B prefill kernels (ESIMD, 256 GRF where noted),
LAIATH draft PR #298; details in the linked skills.

| Fact | Evidence | Consequence |
|---|---|---|
| **WGs are not dispatched in group-id order** | a cross-WG ordered combine waiting on predecessors by group id was 2× slower than with in-order tickets | take a ticket (atomic) for the tile index when a WG waits on a predecessor (`kernel/kernel-developing/kernel_basic_skills/deterministic-reduction-and-bit-identity` §2) |
| **Full residency at 256 GRF = 64 WGs** (16-thread WGs, 4 threads / EU) | a persistent grid of 128 WGs deadlocked (not all resident); 64 ran | size persistent / waiting grids to the resident count |
| SLM > ~64 KB per 16-thread WG → 1 WG per core | MoE gate_up 1.5× slower | keep SLM ≤ 64 KB per WG for 2 WGs / core (160 KB per core, 128 KB per WG max) |
| `fence(gpu)` latency is exposed at 4 threads / EU | fused MoE down: 1082 → 944 µs without the fence (not usable) | count fences per thread in latency-bound kernels |
| **2800 MHz pin under prefill load: PL2 gives 2400–2800 MHz** (mostly 2500 in a hot loop; 93–94% of e2e busy samples at 2800 with dips to 2600–2700) | 200 reps 1135 vs 10 reps 1052 µs for one kernel | report the measured clock with every number; prefer short interleaved A/B |
| Fewer instructions → higher clock under PL2 | one kernel pair (O) | count clocks on every A/B; a variant can win on clock alone |
| Same kernel, different data / power state | oneDNN HC down config: 97 µs standalone (random data), 88 µs in layer 0, 130 µs in layers 1–39 | accept on in-engine per-kernel time, not a standalone harness |
| JIT (`spir64`, `-fsycl-link`) on B70 compiles at **128 GRF regardless of `grf_size<256>`** (R) | 256-GRF kernels spilled in two independent kernels (4.2 → ~23 ms per layer; 1.1 → 7.2 ms) | AOT / directly linked TU for 256-GRF kernels (`kernel/kernel-developing/kernel_toolchain_skills/sycl-esimd-build`) |
