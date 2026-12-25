---
name: sycl-pooling
description: Plain-SYCL (SIMT) version of the intel-esimd-pooling max-pooling kernel (block max over a score row with a halo window), with the load-everything-first pattern that took the ESIMD template from ~half to near DRAM roofline. Use when a non-ESIMD pooling kernel is wanted.
---

# SYCL max pooling

ESIMD counterpart: [`intel-esimd-pooling`](../intel-esimd-pooling/SKILL.md) (template + `assets/pooling_v2_bench.cpp`, the tuned
ESIMD v2). Internal platform notes: `an internal-only file`.

## Kernel (`assets/pooling_sycl_bench.cpp`)

Same semantics as the template (window start max(i*PS-1, 0), WINDOW_SIZE 6, upper clamp to nb-1). One work-item =
OPW consecutive outputs: one vector load of 4*OPW inputs plus two halo elements (L1 hits), then a 4-wide max per
output plus the halos. Requires nb % (4*OPW) == 0 and np == nb / 4 (else it falls back to the template).

The decisive rule (it holds for the ESIMD v2 too): **issue every load before any store.** Stores may alias loads,
so the compiler serializes a load-store-load chain; loading the whole tile first doubled bandwidth.

Build: `icpx -fsycl -O3 -fsycl-targets=spir64_gen -Xs "-device <dev>" -I$KO_ROOT -Iassets assets/pooling_sycl_bench.cpp`.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
