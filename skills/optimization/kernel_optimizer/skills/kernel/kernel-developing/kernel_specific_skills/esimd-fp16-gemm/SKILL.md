---
name: esimd-fp16-gemm
description: "Write, optimize, benchmark, and debug high-performance FP16/BF16 GEMM and dense-compute SYCL ESIMD kernels on Intel Xe2/Xe3 GPUs. Covers XMX DPAS tile layouts, VNNI packing, double-buffering, payload CSE, index increments, branchless loop splitting, barrier symmetry, doubleGRF spill checks, split dequant + oneDNN BF16 trade-offs, and performance methodology."
---

# ESIMD FP16/BF16 GEMM Skill

> Internal platform notes: see `an internal-only file`.


Internal platform notes: see `an internal-only file`.

Cross-platform knowledge for authoring and optimizing SYCL ESIMD matrix-multiply kernels on Intel Xe2/Xe3 GPUs (Lunar Lake/LNL, Battlemage/BMG on Xe2; Panther Lake/PTL on Xe3).
Reference files hold detail; this file holds the critical rules and workflow.

---

## Quick-Reference Rules (must follow every time)

### First-try rule: split dequant + oneDNN BF16 (2026-08-26, PTL-validated)

For a quantized-weight GEMM, the FIRST attempt must be the two-kernel
pipeline: (1) a cheap bandwidth-bound dequant kernel that converts weights
to bf16 once — O(N·K), M-independent; (2) oneDNN bf16xbf16 matmul (measured
19.55 ms / 73% roofline on PTL). Pick this whenever dequant cost < the gap
between oneDNN and a hand-written fused ESIMD kernel:

- PTL/Q4K numbers: fused ESIMD node 23 = 26.93 ms; oneDNN bf16 = 19.55 ms;
  gap = **7.4 ms**. Q4K dequant is bandwidth-bound (~222 MB traffic: read
  44.5 MB q4k + write 178 MB bf16 @ ~104 GB/s) ≈ **2-3 ms** → split pipeline
  ≈ 22-23 ms < 26.93 ms. The gap grows in favor of the split when:
- **M is large**: dequant cost is M-independent, matmul cost grows with M →
  dequant share shrinks; and
- **dequant is complex**: q4k's 6-bit scale/min unpacking is the hard part —
  splitting keeps the dequant kernel simple (pure bandwidth) and the matmul
  in oneDNN's proven bf16 path instead of re-implementing DPAS dequant.

Only hand-write the fused dequant+DPAS ESIMD kernel when the split's dequant
cost dominates (small M where dequant per call matters) or oneDNN is
unavailable. Validate the split pipeline's dequant kernel against the
reference `run()` (dequant + matmul) with the same tolerance gate before
benchmarking the matmul half.

### Hardware limits
- **Max WG threads = 32** when `doubleGRF` is on (256 × 64-byte GRF = 16 KB/thread). Never set `nd_range` work-group size > 32. See `references/hardware-constraints.md`.
- **Always compile with `doubleGRF`** — it is mandatory for large tile kernels. Do not remove it.
- **C_tile (per-thread m×n accumulator tile) as large as the doubleGRF GRF
  budget allows — sweep it upward** (e.g. N_SPAN 8 → 16 → 32, toward the
  reference 256×256-WG / 32×64-per-thread design). A bigger C_tile improves
  the DPAS/load ratio and is the primary GEMM structure win, but it
  REQUIRES doubleGRF: at 128-GRF the same kernel spills catastrophically
  (measured on PTL/Xe3, Q4K GEMM: N_SPAN=16 → 26,624 B spill → 291 ms vs
  41 ms with doubleGRF — 7x from the flag alone). Rule: build std first
  only as a spill probe; the deliverable for a large-tile GEMM is the
  doubleGRF build, and every mode switch must be re-measured, never
  assumed (128-GRF numbers do not predict 256-GRF rankings).
- **The winning GEMM structure is the COMPOSITE: large per-thread C_tile +
  doubleGRF + SLM weight-stationary staging.** Explicit, operator-validated
  direction for large-tile DPAS GEMM (Q4K/BF16 alike, Xe2 and Xe3):
  - **A large per-thread C_tile ONLY works in doubleGRF.** A big tile at
    128-GRF does not just lose — it collapses: measured on PTL, a
    (16,16)-per-thread n_span=16 Q4K variant "fit into the 8 KB std-GRF
    budget" measured 132 ms (0.56x, worse than baseline) while the same
    tile family in doubleGRF reaches 41 ms; the n_span=16 tile at 128-GRF
    spilled 26,624 B (291 ms). If a design says "shrink the tile to fit
    std-GRF", that design is wrong — enlarge the tile AND switch to
    doubleGRF instead.
  - **Per-candidate GRF choice is allowed and expected**: the golden
    ULT's manifest grf does NOT constrain candidates; `grf=double` with
    an AOT device is a valid, effective build (see the golden-ULT
    build.bat, which applies `-Xs "-device <dev> -options -doubleGRF"`
    at the link step). When the pattern is large-tile, DECLARE double —
    the tooling now makes declared mode = built mode = shipped mode.
  - **The supply mechanism stays SLM (weight-stationary cooperative
    staging)** — a no-SLM direct-gather variant was proposed and retracted
    as too extreme (2026-08-25); direct reads are only the initial load
    path inside the WS design, never a replacement for staging.
  - Every new GEMM pattern must contain at least one of
    {large C_tile, doubleGRF}; a std-GRF small-tile variant is only
    acceptable as a deliberate comparison, never the primary direction.
- **Barriers**: every thread in a WG must execute the same number of `barrier()` calls. Unequal counts cause GPU hang.

### Inner-loop rules
- **No `if`, no `?:`** inside the K-loop body. Move all runtime conditionals to the host or split the loop into phases.
- **Use `index +=` increments** instead of recomputing full expressions each iteration. Saves XVE ALU ops.
- **Minimize XVE ops inside the K-loop**; DPAS should dominate. XVE pressure costs ALU throughput and can throttle the clock — the measured frequency effect is platform-specific (see platform-observed evidence below).

### API namespace
- Use `sycl::ext::intel::experimental::esimd` (xesimd) for `lsc_load_2d`, `lsc_prefetch_2d`, `config_2d_mem_access`, `xmx::dpas`.
- `lsc_prefetch_2d` does **not** accept a payload object (`config_2d_mem_access`) — use the inline 6-argument form: `lsc_prefetch_2d<T,BW,BH,N,L1H,L2H>(ptr, surfW, surfH, surfPitch, x, y)`.
- `lsc_load_2d` supports the payload object API (`config_2d_mem_access`) with `set_x()` / `set_y()`.

### Payload CSE (critical optimization)
- Construct `config_2d_mem_access` once **outside** the K-loop with static fields (ptr, surfW, surfH, surfPitch). Only call `set_x()` / `set_y()` inside the loop. This eliminates per-call descriptor rebuilds and dramatically reduces XVE activity.

### DPAS / VNNI
- See `references/kernel-patterns.md` for tile sizes, VNNI packing, double-buffer pattern, and dpas call signature.

### Performance testing
- **Use different buffers** (cache-busting) for memory-bound kernels; rotate through an array of input buffer pairs each iteration.
- **Random non-zero init** — avoid all-zero inputs; they hide NaN/denormal bugs and give unrealistically fast cache results.
- **Warmup**: run ≥ 20 iterations before timing.
- **Iteration count**: 100 iters minimum; 1000 iters preferred for stable measurement on compute-bound kernels.
- **Sleep before timing** (5 s) to let GPU reach steady frequency before measurement begins.
- See `references/perf-testing.md` for boilerplate.

### Correctness testing
- Check for **NaN in output** before computing relative error (NaN denominator silently passes threshold checks).
- Use an FP32 CPU reference; compare half-precision GPU output with `rel_rms < 0.5%` as pass criterion.
- Test at M=N=K=256 (fast) before benchmarking at 4096.

### Tile walk order
- Hilbert / Z-order (Morton) walk of work-group indices can improve L2 reuse **only** when not all WGs run concurrently. Whether a given problem size runs all WGs concurrently is platform/workload-dependent (the measured BMG conclusion is in platform-observed evidence below).
- Z-order walk: `wg_m = z_deinterleave_even(wg_id)`, `wg_n = z_deinterleave_odd(wg_id)`. Keep index compute light (bit ops only).

### Compile command
```bash
icpx <src>.cpp -o <out>.exe \
  -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device <ptl|bmg> -options -doubleGRF"
```
(device target follows the resolved platform — ptl for Xe3-PTL contracts, bmg for Xe2-BMG)
Do **not** use `-fsycl-targets=intel_gpu_bmg_g21` (wrong target string).
Do **not** use `-O3` or `-doubleGRF` as top-level flags — they are ignored or warn.

### SPIR-V linker errors
- Cause: kernel contains a runtime branch (`if`) whose condition can be evaluated on the host. Move the branch outside the SYCL kernel (template or host-side dispatch) to eliminate the SPIR-V link-time issue.

---

## Workflow

1. **Write kernel** following inner-loop rules above.
2. **Compile** with the command above; check for spill warnings (`warning: ... spilled ... bytes`). Spill > 0 usually means GRF budget exceeded — reduce tile size or payload count.
3. **Correctness test** at small size (M=N=K=256). Check NaN, check rel RMS.
4. **Benchmark** at production size (M=N=K=4096) with 20 warmup + 1000 timed iters, 5 s pre-sleep.
5. **Profile** with VTune or `--collect gpu-hotspots` to measure XVE ALU2 activity; the goal is to minimize XVE so DPAS dominates (the BMG-measured "5% XVE" operating point is example evidence, not a universal target — see below).
6. **Iterate**: reduce XVE ops via payload CSE, index increment, loop splitting.

---

## Sample code (ready to compile)

Copy assets to a working directory, then compile and run:

```bash
icpx <file>.cpp -o <file>.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device <ptl|bmg> -options -doubleGRF"
powershell.exe -Command "& './<file>.exe'"
```
(device target follows the resolved platform — ptl for Xe3-PTL contracts, bmg for Xe2-BMG)

| Asset | Purpose |
|-------|---------|
| `assets/fp16_gemm_nopf_v2.cpp` | **Best kernel (current)** — B_T[K,N] layout, correct `a_tile`/`b_tile` naming, payload CSE |
| `assets/fp16_gemm_gather_v2.cpp` | **Gather variant (current)** — B[N,K] layout (no transpose), `lsc_gather<u32,8,N=16>` for b_tile |
| `assets/fp16_gemm_nopf.cpp` | Original nopf — old `aa`/`bb` naming (see _v2 for corrected names) |
| `assets/fp16_gemm_nopf3.cpp` | Highest measured — induction-var XVE reduction; also tests L1UC (catastrophic, see evidence) |
| `assets/fp16_gemm_nopf_verify.cpp` | Correctness checker (M=N=K=256, CPU ref). Run before benchmarking. |
| `assets/fp16_gemm_noif.cpp` | Pre-optimization baseline showing 40% XVE problem (inline descriptor rebuild) |

To reproduce all results in order, see `references/code-index.md`.

---

## Reference files

| File | Contents |
|------|----------|
| `references/code-index.md` | Per-file annotations, key patterns, performance ladder, failed experiments |
| `references/hardware-constraints.md` | GRF, L1, SLM, WG, barrier limits (measured on Xe2/BMG — see header) |
| `references/kernel-patterns.md` | DPAS tile layout, VNNI packing, double-buffer pattern, payload CSE code, persistent-workgroup (one WG per XE core + global atomic job pickup) pattern |
| `references/lsc-memory-ops.md` | Full LSC API: `lsc_load_2d`, `lsc_store_2d`, `lsc_prefetch_2d`, `lsc_gather`, `lsc_scatter`, `config_2d_mem_access`, cache hints |
| `references/perf-testing.md` | Cache-bust boilerplate, timing harness, random init, NaN check (BMG expected-results table — see header) |
| `references/optimization-history.md` | Exhaustive record of every optimization tried on this GEMM with TFLOPS results (measured on BMG — see header) |
| `references/platform-evidence-and-onednn.md` | oneDNN BF16 GEMM comparison on PTL, hw-fallback selection notes, untried Q4K-BF16 axes, and BMG/Xe2 platform-observed evidence |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
