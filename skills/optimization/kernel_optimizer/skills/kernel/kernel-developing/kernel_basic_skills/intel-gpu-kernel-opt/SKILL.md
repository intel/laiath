---
name: intel-gpu-kernel-opt
description: >
  General Intel GPU kernel optimization methodology. Use this skill when
  profiling or optimizing any ESIMD or SYCL kernel on Intel GPUs, performing
  roofline analysis, diagnosing bottlenecks (register spill, SLM bank conflicts,
  barrier overhead, memory coalescing), comparing Xe2 vs Xe3 hardware, or
  planning an optimization workflow. Covers VTune and GTPin profiling, key
  metrics (TFLOPS, GB/s, peak %), hardware comparison (Xe2: LNL/BMG vs Xe3: PTL/PTLH), and
  optimization patterns (prefetch, load/compute separation, loop unrolling,
  SIMD width selection). Xe2 is the architecture for Lunar Lake (LNL) and Battlemage (BMG);
  Xe3 is the architecture for Panther Lake (PTL) and Panther Lake-H (PTLH).
  Trigger for any Intel GPU performance question.
---

# Intel GPU Kernel Optimization Methodology

Internal platform notes: see `an internal-only file`.

Systematic approach to profiling, diagnosing, and optimizing GPU kernels on Intel Xe2 (Lunar Lake/LNL, Battlemage/BMG) and Xe3 (Panther Lake/PTL, Panther Lake-H/PTLH) architectures. Covers roofline analysis, bottleneck identification, profiling tools, hardware comparison, and proven optimization patterns.

**Version**: 1.0.0
**Last Updated**: 2026-03-12

---

## Table of Contents

1. [Optimization Workflow](#optimization-workflow)
2. [Roofline Analysis](#roofline-analysis)
3. [Key Performance Metrics](#key-performance-metrics)
4. [Hardware Comparison: Xe2 vs Xe3](#hardware-comparison-xe2-vs-xe3)
5. [Occupancy Planning](#occupancy-planning)
6. [Common Bottlenecks](#common-bottlenecks)
7. [Profiling Tools](#profiling-tools)
8. [Optimization Patterns](#optimization-patterns)
9. [Optimization Priority Checklist](#optimization-priority-checklist)
10. [Case Study: SDP HD=256 Optimization Journey](#case-study-sdp-hd256-optimization-journey)

---

## Optimization Workflow

The fundamental cycle for GPU kernel optimization:

```
Profile --> Identify Bottleneck --> Optimize --> Verify --> Repeat
```

### Step-by-Step

1. **Baseline**: Establish a correct, reproducible benchmark with warmup iterations
2. **Profile**: Capture hardware metrics (VTune GPU Compute Hotspots or GTPin)
3. **Identify bottleneck**: Classify as compute-bound, memory-bound, or host-dispatch-bound (a short elapsed time alone doesn't prove host-dispatch-bound -- confirm via the dispatch-gap/profiler timeline, since a preceding kernel can give the host a head start)
4. **Hypothesize**: Form a specific hypothesis about what limits performance
5. **Optimize**: Apply a single targeted optimization
6. **Verify**: Measure both correctness AND performance
7. **Record**: Document the result (positive or negative) for future reference
8. **Repeat**: Return to step 2

**Critical rule**: Apply ONE optimization at a time. Multiple simultaneous changes make it impossible to attribute performance differences.

---

## Roofline Analysis

### Classification

A kernel is either **compute-bound** or **memory-bound**:

```
Arithmetic Intensity (AI) = FLOPs / Bytes_transferred
Ridge Point = Peak_TFLOPS / Peak_BW_TB/s

If AI > Ridge Point: compute-bound (optimize ALU utilization)
If AI < Ridge Point: memory-bound (optimize memory access)
```

### Xe2 (BMG) Roofline

```
Peak FP16 XMX:  135 TFLOPS
Peak BW:        520 GB/s = 0.52 TB/s
Ridge Point:    135 / 0.52 = ~260 FLOPs/byte
```

Most attention/GEMM kernels with HEAD_DIM >= 128 are compute-bound on BMG.

### Xe3 (PTLH 12XE / "B390") Roofline -- when the contract declares Xe3-PTL 12XE

Canonical numbers: `skills/HW/xe3-ptl-12xe-b390/SKILL.md`. At the locked
2100 MHz benchmark operating point (not the 2500 MHz turbo spec):

```
Peak FP16 XMX:  ~50.4 TFLOPS @2100 MHz (60 TFLOPS @2500 MHz turbo)
Peak BW:        ~104.5 GB/s measured via tools/bw_probe/bw_probe.exe (clock-independent)
```

### Xe2 BMG (B70 / Arc Pro B70) Roofline -- when the contract declares Xe2-BMG B70

Canonical numbers: `skills/HW/bmg-b70/SKILL.md`. At the locked 2600 MHz
benchmark operating point (not the 2800 MHz turbo spec):

```
Peak FP16 XMX:  ~155 TFLOPS @2600 MHz locked (183.5 TFLOPS paper @2800 MHz
                turbo -- not sustainable under full XMX load)
Peak BW:        ~581 GB/s measured via tools/bw_probe/bw_probe.exe (clock-independent)
XVE (derived):  XMX/4 = ~38.7 TFLOPS (clpeak-measured ~40.8; the /4
                convention now within ~5% of the measurement)
```

Every "Xe3"/"PTL" reference in this file currently means this specific 12XE
PTLH SKU. PTL's lower bandwidth vs BMG makes more workloads memory-bound
compared to BMG.

### Practical Roofline Calculation

```cpp
// GEMM: C[M,N] = A[M,K] x B[K,N]
double flops = 2.0 * M * N * K;
double bytes = (M*K + K*N + M*N) * sizeof(half);  // read A, B; write C
double ai = flops / bytes;

// Flash Attention: 4*q*kv*d*heads + 2*q*kv*heads (softmax)
double attn_flops = 4.0 * q_len * kv_len * head_dim * num_heads
                  + 2.0 * q_len * kv_len * num_heads;
```

---

## Key Performance Metrics

| Metric | Formula | Target |
|--------|---------|--------|
| TFLOPS | FLOPs / (time_ms * 1e9) | Higher is better |
| GB/s | Bytes / (time_ms * 1e6) | Compare to peak BW |
| % of Peak Compute | Measured TFLOPS / Peak TFLOPS * 100 | > 60% is good |
| % of Peak BW | Measured GB/s / Peak GB/s * 100 | > 70% is good |
| XMX Utilization | (from VTune) XMX busy cycles / total cycles | > 50% for GEMM |
| Register Spill | (from compiler output or VTune) | 0 is ideal |
| Occupancy | Active threads / Max threads | Higher generally better |

### Benchmarking Best Practices

```cpp
// Standard benchmark pattern
constexpr int WARMUP = 5;
constexpr int ITERATIONS = 100;

// Warmup (let GPU clock stabilize, populate caches)
for (int i = 0; i < WARMUP; i++) {
    kernel.execute();
    q.wait();
}

// Timed iterations
auto start = std::chrono::high_resolution_clock::now();
for (int i = 0; i < ITERATIONS; i++) {
    kernel.execute();
    q.wait();
}
auto end = std::chrono::high_resolution_clock::now();
double avg_ms = std::chrono::duration<double, std::milli>(end - start).count() / ITERATIONS;
```

- Correctness runs: allocate outputs and scratch at the **exact** size the caller uses, with a sentinel
  after the end. Tile-rounded tail writes hide in allocator padding and fault only at page-exact sizes
  (`kernel_specific_skills/moe-kernels/moe-prefill-gguf-grouped/references/long-prompt-round-2.md` §4).
- Check outputs on every timed iteration, not only before the loop
  (`hw-profile-and-asm-analysis/references/serving-step-measurement-traps.md` §3).

---

## Hardware Comparison: Xe2 vs Xe3

| Parameter | Xe2 BMG B70 (per `skills/HW/bmg-b70`) | Xe3 (PTLH 12XE / "B390", per `skills/HW/xe3-ptl-12xe-b390`) |
|-----------|----------------------|------------------------|
| GPU Type | Discrete (dGPU) | Integrated (iGPU) |
| XE Cores | 32 (256 EUs) | 12 |
| Memory BW | ~581 GB/s measured (spec 608) | measured via `tools/bw_probe/bw_probe.exe` (clock-independent) |
| Max Threads | 2048 | 768 (384 doubleGRF) |
| SLM per XE Core | 160 KB (shared by resident WGs) | 192 KB |
| GRF Mode | doubleGRF (256 regs/thread) | doubleGRF: 16384 B/thread (8192 B/thread non-doubleGRF) |
| FP16 XMX Peak | ~155 TFLOPS @2600 MHz locked (183.5 TFLOPS paper @2800 turbo -- not sustainable under full XMX load) | 60 TFLOPS @2500 MHz turbo (~50.4 TFLOPS @2100 MHz locked) |
| DPAS Systolic Depth | 8 | 8 (same convention, confirmed via header + probe) |
| L3 Cache | 24 MB IP spec (~26 MB measured) | 16 MB |
| Power | ~150-225W TDP | ~15-30W (shared package) |

### Architecture Implications

**BMG (Xe2)**:
- Compute-rich: 32 XE cores, high TFLOPS ceiling
- High bandwidth: 520 GB/s dedicated GDDR6
- Optimization focus: maximize XMX utilization, minimize register spill
- doubleGRF essential for large tile sizes (256 GRF entries per thread)

**PTL (Xe3)**:
- Bandwidth-constrained: 112 GB/s shared with CPU
- Fewer cores: 12 XE cores, lower absolute throughput
- Optimization focus: minimize memory traffic, maximize data reuse
- Shared memory: CPU activity impacts GPU bandwidth

---

## Occupancy Planning

Usage guidance for sizing workgroups and thread counts; the hardware limits
it references (thread counts, GRF sizes, SLM budget) live in the relevant
per-SKU HW skill -- `skills/HW/xe3-ptl-12xe-b390/SKILL.md` for a
`Xe3-PTL 12XE` contract or `skills/HW/bmg-b70/SKILL.md` for a `Xe2-BMG B70`
contract, resolved from the declared platform (never a "current box"
assumption) -- not repeated here.

### GRF Budget

- Don't design against the full nominal GRF ceiling (e.g. 8192/16384 B/thread
  on the 12XE PTLH SKU) -- the compiler's own GRF usage doesn't use 100% of
  it in practice. Leave margin; check compiler spill/fill output, not just
  the nominal limit.
- doubleGRF is an explicit trade: half the threads/EU for double the GRF per
  thread. Use it when tile sizes need the extra registers to avoid spill, not
  as a default.

### Workgroup Sizing

- A workgroup's thread count must not exceed one XE core's thread limit --
  a workgroup cannot span multiple XE cores.
- If a workgroup's thread count is below that per-core limit, multiple
  workgroups can co-reside on the same XE core.
- Per-XE-core resident workgroup count:
  ```
  resident_wgs_per_core = min(
      thread_limit_per_core / threads_per_workgroup,
      slm_budget_per_core / slm_used_per_workgroup
  )
  ```
  SLM usage is shared across all threads within one workgroup, not counted
  per-thread.

### Occupancy Target

Aim for 8-16 resident threads per XE core:

```
total_dispatched_threads = num_workgroups * threads_per_workgroup
target: total_dispatched_threads >= xe_core_num * 8   (prefer * 16)
```

On a low-core-count platform (e.g. 12 XE cores), wave count is the dominant
performance factor -- undersized dispatch leaves cores idle rather than
merely underutilized.

---

## Common Bottlenecks

### 1. Register Spill

**Symptom**: Performance far below compute roofline despite high arithmetic intensity.

**Diagnosis**: Build with `-save-temps`, check compiler output for spill/fill counts. In VTune, look for high "Send" cycle counts from register spill loads/stores.

**Solutions**:
- Reduce tile sizes (e.g., M=16 to M=8)
- Use doubleGRF (`-Xs "-options -doubleGRF"`)
- Reduce live register ranges (reorder computations)
- Split large kernels

### 2. SLM Bank Conflicts

**Symptom**: SLM access latency higher than expected, visible in VTune shared memory stalls.

**Diagnosis**: Check SLM access patterns for stride conflicts. 32 banks, 4 bytes/bank on Intel GPUs.

**Solutions**:
- Pad SLM rows to avoid stride conflicts
- Ensure consecutive threads access consecutive banks
- Rearrange data layout in SLM

### 3. Barrier Overhead

**Symptom**: Many barriers per iteration, visible as synchronization stalls in profiler.

**Diagnosis**: Count barriers per kernel iteration. Each barrier has 50-100 cycle overhead.

**Solutions**:
- Minimize barrier count (combine phases)
- Use named barriers for subset synchronization
- Use split arrive/wait to overlap independent work
- Eliminate redundant barriers (e.g., double-buffered SLM may remove a barrier that was never blocking)

### 4. Memory Coalescing Issues

**Symptom**: Bandwidth utilization far below peak.

**Diagnosis**: Check access patterns. Consecutive threads should access consecutive addresses.

**Solutions**:
- Ensure contiguous `block_load` patterns
- Use `lsc_load_2d` for 2D tiled access (hardware handles coalescing)
- Avoid scatter/gather when block operations suffice

### 5. Low DPAS/XMX Utilization

**Symptom**: Compute-bound kernel with low XMX busy percentage.

**Diagnosis**: In ISA, check for consecutive DPAS instructions vs intervening sends/movs. VTune XMX busy metric.

**Solutions**:
- Increase DPAS density (more consecutive DPAS without interruption)
- Pipeline data loads with compute (prefetch next tile, compute current)
- Reduce register transpose overhead between DPAS phases
- Use `{Atomic}` annotations where possible (compiler-dependent)

### 6. Instruction Overhead (mov Instructions)

**Symptom**: Large blocks of `mov(4|M0)` instructions in ISA dump, especially for data shuffling.

**Diagnosis**: ISA disassembly analysis. Common in register transpose operations.

**Solutions**:
- Use SLM for data layout transformations (write one layout, read another)
- `lsc_slm_scatter` for transposing via SLM (proved +1.7 TFLOPS in SDP HD=256)
- Separate type conversion from data movement (FP32->FP16 before transpose)

---

## Profiling Tools

### VTune GPU Compute/Media Hotspots

Full-featured profiler for Intel GPUs. Captures hardware counters, timeline, and per-kernel metrics.

```powershell
# Capture GPU Compute Hotspots
vtune -collect gpu-hotspots -knob gpu-sampling-interval=1 -- ./kernel.exe

# Key metrics to examine:
# - XMX Busy %
# - EU Active %
# - L3 Bandwidth
# - SLM Bandwidth
# - GPU Occupancy
# - Stall reasons (Scoreboard, Send, Inst Fetch, etc.)
```

See `intel-gpu-vtune-profiling` skill for detailed VTune workflow.

### GTPin (ISA-Level Profiling)

Instruction-level profiling showing cycle counts per ISA instruction. Essential for micro-optimization.

```powershell
# GTPin profiling (Windows)
set GTPIN_KIT=C:\path\to\gtpin
%GTPIN_KIT%\Bin\gtpin.exe --installDir %GTPIN_KIT%\Bin ^
    -t LatencyProfiler -- ./kernel.exe
# Linux: GTPIN_KIT=/path/to/gtpin; $GTPIN_KIT/Bin/gtpin --installDir \
#   $GTPIN_KIT/Bin -t LatencyProfiler -- ./kernel  (Linux kit exists;
#   not installed on B60x4-01 — optional)
```

See `gtpin-profiling` skill for GTPin setup and ISA analysis.

### ISA Disassembly

```powershell
# Build with ISA dump
icpx kernel.cpp -o kernel.exe -fsycl -fsycl-targets=spir64_gen `
    -Xs "-device bmg -options -doubleGRF" -O2 -w -save-temps

# Disassemble
ocloc disasm -file <spirv_file> -device bmg -dump isa_dump/

# Key things to look for:
# - DPAS instruction count and density (consecutive DPAS)
# - mov instruction count (especially mov(4|M0) for register shuffles)
# - send instruction count (memory operations)
# - Spill/fill patterns (stack access)
```

---

## Optimization Patterns, Case Study, Tuning Levers & Rig Rules

Read [`references/optimization-patterns-and-case-study.md`](references/optimization-patterns-and-case-study.md) for:
- **7 Core Optimization Patterns**: load/compute separation, cross-phase prefetch, pipelined K loads, `#pragma unroll`, SIMD width selection, deferred softmax compensation, and FP32→FP16 conversion before transpose.
- **Optimization Priority Checklist & SDP HD=256 Case Study** (`64 → 88 TFLOPS` via FP16 pre-transpose and `lsc_slm_scatter`).
- **ESIMD-Specific Regioning & `ESIMD_REGISTER` Levers** and **Tiny-Shape Smoke Rig / Shared-Constant / Numerics-Matching Guardrails**.

---

## Related Skills

| Skill | Relevance |
|-------|-----------|
| `bmg-b70` (`skills/HW/...`) | Canonical measured numbers for Xe2 BMG B70 (`Xe2-BMG B70`) |
| `xe3-ptl-12xe-b390` (`skills/HW/...`) | Canonical measured numbers for 12XE PTLH (`Xe3-PTL 12XE`) |
| `roofline` (`skills/roofline/...`) | Deterministic roofline calculation script |
| `intel-gpu-vtune-profiling` | Detailed VTune GPU profiling workflow |
| `gtpin-profiling` | GTPin ISA-level profiling on Xe2 |
| `intel-esimd-base` | Foundational ESIMD programming |
| `esimd-lsc-2d-gather-scatter` | LSC 2D/1D/gather/scatter operations |
| `esimd-lsc-slm` | SLM operations and patterns |
| `sdp-hd256` / `sdp-kernels` | HD=256 and HD=128 SDP kernels |
| `dpas-operand-patterns` | DPAS/XMX tiling and VNNI layout |
| `esimd-nbarrier-pipelining` | Named barrier arrive/wait patterns |
| `sycl-esimd-build` | Build flags, doubleGRF, spill detection |

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
