---
name: intel-gpu-hw-info
description: >
  Definitive reference for Intel GPU hardware specifications across architectures.
  Covers Xe2 (Lunar Lake/LNL, Battlemage/BMG) and Xe3 (Panther Lake/PTL,
  Panther Lake-H/PTLH) GPU hardware: XE core counts, memory bandwidth, XMX/DPAS
  compute, GRF sizes, SLM limits, thread counts, EU layout, L3 cache, TDP. Use
  whenever the user asks about Intel GPU specs, hardware comparison, architecture
  differences, roofline parameters, or thread/memory limits. Trigger for questions
  like "how many XE cores", "what is BMG bandwidth", "PTL vs BMG", "Xe2 specs",
  "LNL GPU", etc.
---

# Intel GPU Hardware Specifications

Definitive reference for Intel GPU hardware across Xe2 and Xe3 architectures. All values sourced from kernel optimization work, profiling results, and verified benchmarks.

**Version**: 1.0.0
**Last Updated**: 2026-03-12

---

## Architecture Overview

- **Xe2** is a GPU architecture used in multiple products:
  - **Battlemage (BMG)**: Discrete GPU (dGPU), Intel Arc B-series
  - **Lunar Lake (LNL)**: Integrated GPU (iGPU), Intel Core Ultra 200V series
- **Xe3** is a GPU architecture used in:
  - **Panther Lake (PTL)**: Integrated GPU (iGPU)
  - **Panther Lake-H (PTLH)**: High-performance integrated GPU

- **Internal platform**: internal hardware numbers in `an internal-only file`.

All Xe2 and Xe3 products share the same ISA and programming model. Code is portable across dGPU and iGPU variants, though performance tuning differs significantly.

---

## Xe2 Architecture -- Battlemage (BMG) Discrete GPU

**Canonical numbers for the 32-core BMG SKU now on this box (Arc Pro B70,
PCI `8086:E223`) live in `skills/HW/bmg-b70/SKILL.md`** -- measured/validated
via native probes at the locked 2600 MHz operating point, not repeated here
to avoid drift. The table below is the general/older BMG summary (B570/B580,
plus pre-B70 estimates for the 32-core config); where it disagrees with
`skills/HW/bmg-b70/SKILL.md`, the measured skill wins.

| Parameter | Value |
|---|---|
| GPU Type | Discrete (dGPU), Intel Arc B570/B580/B70 |
| XE Cores | 20 (B570) / 20 (B580) / 32 (B70) |
| EUs per XE Core | 8 |
| Threads per EU | 8 |
| Total HW Threads | up to 2048 (32-core config) |
| GRF Mode | doubleGRF: 256 regs x 64 bytes = 16 KB/thread |
| Max WG Threads | 32 (with doubleGRF) |
| SLM per XE Core | 160 KB, shared by the WGs resident on the core (max 128 KB per WG; see `skills/HW/bmg-b70`) |
| Memory Type | GDDR6 |
| Memory Bandwidth | ~581 GB/s measured on B70 (spec 608) |
| FP16 XMX (DPAS) Peak | ~155 TFLOPS @2600 MHz locked (B70, 4-chain probe, measured) |
| FP16 ALU (non-XMX) | ~40.8 TFLOPS @2600 MHz (B70, clpeak-measured; pipeline prices XVE as XMX/4 = 38.7, within ~5% of clpeak) |
| DPAS Systolic Depth | 8 |
| DPAS Repeat Count | 8 |
| L3/LLC Cache | 18 MB (20-XE) / 24 MB IP spec (32-XE; ~26 MB measured on B70) |
| TDP | ~150-225W (B70: 230W) |

### BMG Notes
- B70 = 32 XE cores x 8 EU x 8 threads = 2048 hardware threads total; SYCL
  `max_compute_units` reports 256 EUs on the B70 (some third-party summaries
  cite "512 EUs" for this SKU -- wrong for this card)
- doubleGRF is mandatory for large tile GEMM/attention kernels (256 GRF entries per thread)
- Without doubleGRF, max WG threads is 64 but register pressure becomes the bottleneck
- Practical peak BW is ~581 GB/s measured on the B70; theoretical spec is 608 GB/s
- Last-level cache: 18 MB (20-XE) / 24 MB IP spec (32-XE, ~26 MB measured); older notes call it L2 or L3 interchangeably

---

## Xe2 Architecture -- Lunar Lake (LNL) Integrated GPU

| Parameter | Value |
|---|---|
| GPU Type | Integrated (iGPU), Intel Core Ultra 200V |
| XE Cores | 8 |
| EUs per XE Core | 8 |
| Threads per EU | 8 |
| Total HW Threads | 512 |
| Memory Type | LPDDR5x (shared with CPU) |
| Memory Bandwidth | ~90 GB/s |
| Same ISA as BMG | Yes -- same Xe2 architecture |

### LNL Notes
- Shared system memory means CPU activity impacts GPU bandwidth
- Fewer cores require careful workgroup sizing to avoid underutilization
- Same doubleGRF, SLM, and DPAS capabilities as BMG at the per-core level

---

## Xe3 Architecture -- Panther Lake (PTL) Integrated GPU

| Parameter | Value |
|---|---|
| GPU Type | Integrated (iGPU) |
| XE Cores | 12 |
| EUs per XE Core | 8 |
| Threads per EU | 8 |
| Total HW Threads | 768 |
| GRF Mode | doubleGRF: 256 regs x 64 bytes = 16 KB/thread |
| Max WG Threads | 32 (with doubleGRF) |
| SLM per XE Core | 192 KB (see `skills/HW/xe3-ptl-12xe-b390`) |
| Memory Type | LPDDR5x (shared with CPU) |
| Memory Bandwidth | ~104-105 GB/s measured (112 GB/s was an older spec-sheet figure) |
| FP16 XMX (DPAS) Peak | ~50.4 TFLOPS @2100 MHz locked (60 @2500 MHz turbo) |
| FP16 ALU (non-XMX) | ~12.6 TFLOPS @2100 MHz locked (15 @2500 MHz turbo) |
| Concurrent WGs/Core | 1 (32t WG), 2 (16t WG), 4 (8t WG) |
| Wave count critical | Yes -- only 12 cores, thread config matters |

### PTL Notes
- Only 12 XE cores means wave count is the dominant performance factor
- Concurrent WG capacity per core depends on threads per WG:
  - 32 threads/WG: 1 WG per core, 12 concurrent WGs total
  - 16 threads/WG: 2 WGs per core, 24 concurrent WGs total
  - 8 threads/WG: 4 WGs per core, 48 concurrent WGs total
- For recurrent kernels bound by serial per-step dependency latency, 8 threads/WG is optimal (fewer waves)
- For decode (throughput-bound) kernels at batch >= 4, 32 threads/WG is better
- Shared system RAM: budget approximately 1 GB for device buffers to avoid OOM
- Same ISA as BMG (Xe2), but different microarchitecture generation (Xe3)

---

## Xe3 Architecture -- Panther Lake-H (PTLH) Integrated GPU

**Canonical numbers for the 12XE PTLH SKU ("Intel(R) Arc(TM) B390 GPU") live in
`skills/HW/xe3-ptl-12xe-b390/SKILL.md`** -- measured/validated via native
probes and frequency locking, not repeated here to avoid drift. Every "Xe3"
reference elsewhere in this skill and in `intel-gpu-kernel-opt/SKILL.md`
currently means this specific platform. Summary (see that skill for full
detail and derivations):

| Parameter | Value |
|---|---|
| GPU Type | Integrated (iGPU), high-performance variant |
| XE Cores | 12 |
| SLM per XE Core | 192 KB (Xe2 BMG is 160 KB; shared by the resident WGs, max 128 KB per WG) |
| L3 Cache | 16 MB |
| Stable locked clock | 2100 MHz (2500 MHz turbo/spec reference) |
| FP16 XVE Peak | 15 TFLOPS @2500 MHz (~12.6 TFLOPS @2100 MHz locked) |
| FP16 XMX Peak | 60 TFLOPS @2500 MHz (~50.4 TFLOPS @2100 MHz locked) |
| Memory Bandwidth | measured via `tools/bw_probe/bw_probe.exe` (clock-independent) |

---

## Architecture Comparison

| Parameter | Xe2 BMG (dGPU) | Xe2 LNL (iGPU) | Xe3 PTL (iGPU) |
|---|---|---|---|
| XE Cores | 20-32 (B70: 32) | 8 | 12 |
| Memory BW | ~581 GB/s (B70, measured) | ~90 GB/s | ~104-105 GB/s (measured) |
| FP16 XMX | ~155 TFLOPS @2600 MHz (B70, measured) | TBD | ~50.4 TFLOPS @2100 MHz locked |
| Memory Type | GDDR6 dedicated | LPDDR5x shared | LPDDR5x shared |
| TDP | 150-225W | 15-30W | 15-30W |
| SLM/Core | 160 KB | 160 KB | 192 KB |
| GRF | 16 KB/thread | 16 KB/thread | 16 KB/thread |
| HW Threads | 2048 | 512 | 768 |
| EUs/Core | 8 | 8 | 8 |
| Threads/EU | 8 | 8 | 8 |

---

## Roofline Parameters

### BMG (B70, 32-core dGPU -- measured canonical numbers in `skills/HW/bmg-b70/SKILL.md`)
```
Peak FP16 XMX: ~155 TFLOPS @2600 MHz locked (measured, 4-chain probe;
                183.5 TFLOPS paper @2800 turbo -- NOT sustainable under
                full XMX load: resolved clock caps ~2450 MHz, see
                skills/HW/bmg-b70/SKILL.md)
Peak BW:       581 GB/s = 0.581 TB/s (measured; spec 608)
Ridge Point:   155 / 0.581 = ~267 FLOPs/byte
```
- Kernels with arithmetic intensity (AI) < ~267 are memory-bound
- Kernels with AI > ~267 are compute-bound
- Most attention/GEMM kernels with HEAD_DIM >= 128 are compute-bound on BMG
- Practical peak BW is ~581 GB/s measured; theoretical spec is 608 GB/s
- XVE FP16 (non-XMX): ~40.8 TFLOPS clpeak-measured @2600; the pipeline
  prices XVE as XMX/4 = 38.7 (within ~5% of clpeak; cross-platform
  convention)
- Kernel launch overhead: approximately 5-10 microseconds

### PTL (12-core iGPU)
```
Peak FP16 XMX: 50.4 TFLOPS @2100 MHz locked
Peak BW:       104.5 GB/s = 0.1045 TB/s (measured)
Ridge Point:   50.4 / 0.1045 = ~482 FLOPs/byte
```
- Higher ridge point means a wider memory-bound regime
- PTL's lower bandwidth makes more workloads memory-bound compared to BMG
- Shared memory with CPU means effective bandwidth varies with system load

### Roofline Calculation Examples

**GEMM: C[M,N] = A[M,K] x B[K,N]**
```
FLOPs = 2 * M * N * K
Bytes  = (M*K + K*N + M*N) * sizeof(half)
AI     = FLOPs / Bytes
```

**Flash Attention:**
```
FLOPs = 4 * q_len * kv_len * head_dim * num_heads
      + 2 * q_len * kv_len * num_heads  (softmax)
```

### Roofline Classification Thresholds
```
actual_ms > bw_limit_ms * 3.0  --> SERIAL-DEP OR HOST-DISPATCH BOUND (confirm host-boundedness via dispatch-gap/profiler check -- don't infer it from this ratio alone)
actual_ms > bw_limit_ms * 1.5  --> PARTIALLY BW BOUND (stalls or contention)
actual_ms <= bw_limit_ms * 1.1 --> AT BW ROOFLINE
```

---

## DPAS/XMX Instruction Details (Xe2 and Xe3)

### Instruction Format
```cpp
xmx::dpas<SD, RC, T_dst, T_src0, T_src1, T_src2>(acc, src1, src2)
```
- **SD = 8**: Systolic depth (fixed for Xe2/Xe3)
- **RC = 8**: Repeat count
- **T_dst, T_src0**: Accumulator type (typically float)
- **T_src1, T_src2**: Input types (typically half or bfloat16)

### Compute Per DPAS Call
- FP16: K = SD x 2 = 16 elements per systolic step
- BF16: K = SD x 2 = 16 elements per systolic step
- Output tile: M = RC rows x N = 16 cols per DPAS call

### VNNI Layout Requirement
- B operand requires VNNI layout (interleaved 2-element packing)
- Use Transposed 2D load with uint32_t to get hardware VNNI transform
- VNNI packing: two FP16 values stored in one uint32_t, alternating across the K dimension

### DPAS Pipeline Optimization
- Consecutive DPAS instructions without intervening sends/movs maximize XMX utilization
- Minimize XVE ALU operations inside DPAS loops (XVE + XMX parallelism lowers frequency)
- Use payload CSE: construct `config_2d_mem_access` once outside K-loop, only call `set_x()`/`set_y()` inside

---

## Memory Subsystem

### Global Memory
- **block_load**: Contiguous 1D loads, up to 256 bytes per load for D32 (FP32)
  - `block_load<float, 64>` = 256 bytes (maximum for D32)
  - `block_load<float, 128>` = 512 bytes -- EXCEEDS LSC limit, must split to 2 x 64
  - `block_load<half, 128>` = 256 bytes (within limit)
- **gather**: Non-contiguous loads via scatter/gather
- **lsc_load_2d**: 2D block loads with hardware coalescing (preferred for tiled access)
- **lsc_prefetch_2d**: 2D prefetch (uses inline 6-argument form, not payload object)

### SLM (Shared Local Memory)
- 160 KB per XE core on Xe2 BMG (192 KB on Xe3 PTL), shared across all WGs on the same core (max 128 KB per WG)
- 32 banks, 4 bytes per bank
- Bank conflict avoidance: pad SLM rows, ensure consecutive threads access consecutive banks
- `slm_init(SLM_SIZE)` must be the very first statement in the kernel

### L3/LLC Cache
- BMG: 18 MB (20-XE) / 24 MB IP spec (32-XE, ~26 MB measured), acts as implicit cache for global reads; PTL 12-XE: 16 MB
- Without cache busting, L2 can inflate bandwidth measurements by 2-3x

### GRF (General Register File)
- 16 KB/thread in doubleGRF mode (256 registers x 64 bytes)
- Without doubleGRF: 128 registers x 64 bytes = 8 KB/thread
- **std (128-GRF) is the DEFAULT. doubleGRF is a conditional optimization,
  not a free upgrade.** doubleGRF halves max WG threads (64 -> 32): if the
  kernel's live state fits in 128 GRF, the occupancy loss usually makes
  doubleGRF SLOWER (memory-bound kernels hide latency with more threads).
- Measured on PTL (multi-Q paged decode, 20526): qhpt2 (small live state,
  no spill at std) = 0.835 ms std vs 1.40 ms double; qhpt6 (HD=512 live
  state, 8.5 KB spill at std) = 1.19 ms double vs 3.78 ms std. Same
  kernels, mode-only difference -- mode choice is a real per-kernel
  trade-off, not "double is better".
- **Decision rule: build std first; switch to double ONLY when the std
  build spills** (compiler spill warning; >512 B is a strong signal) or the
  live state provably exceeds 128 GRF. A kernel that fits in 128 GRF must
  stay std. Large-tile GEMM/attention kernels with big per-thread tiles
  typically need doubleGRF; small-state/memory-bound kernels must not use it.
- Register spill to stack memory kills performance -- always check compiler output

### Cache Hints for Stores
- For `lsc_block_store`: L2 must be `uncached` or `write_back` -- NOT `cached`
- Valid store hints: `(streaming, uncached)`, `(write_through, uncached)`, `(write_back, write_back)`
- For loads: `(streaming, cached)` and `(cached, cached)` are both valid

---

## Key Differences: dGPU vs iGPU

| Aspect | dGPU (BMG) | iGPU (LNL, PTL) |
|---|---|---|
| Memory | Dedicated GDDR6 | Shared system RAM |
| Bandwidth | High (520 GB/s) | Limited (90-112 GB/s) |
| Core Count | High (20-32) | Low (8-12) |
| Power Budget | 150-225W | 15-30W (shared package) |
| Memory Budget | Full VRAM | ~1 GB safe allocation |
| Wave Count | Less critical | Dominant perf factor |
| WG Sizing | Larger WGs fine | Smaller WGs often better |
| CPU Contention | None | CPU impacts GPU BW |

### Portability
- Same ISA and programming model -- code compiles and runs on both
- Same ESIMD intrinsics, DPAS instructions, SLM operations
- Performance tuning differs: iGPU needs smaller WG sizes, wave count optimization matters more
- Compile target differs: `-device bmg` vs `-device ptl`

---

## Thread Configuration Quick Reference

### BMG (32 XE Cores)
```
32 cores x 8 EU/core x 8 threads/EU = 2048 HW threads
With doubleGRF: max 32 threads per WG
Design WG sizes so num_groups x local_size fills 2048 threads
```

### PTL (12 XE Cores)
```
12 cores x 8 EU/core x 8 threads/EU = 768 HW threads
With doubleGRF: max 32 threads per WG

Threads/WG | EUs/WG | WGs/Core | Concurrent WGs (12 cores) | Waves for H=36
32         | 8      | 1        | 12                        | 3
16         | 4      | 2        | 24                        | 2
8          | 2      | 4        | 48                        | 1
```

### LNL (8 XE Cores)
```
8 cores x 8 EU/core x 8 threads/EU = 512 HW threads
```

---

## Compilation Targets

```bash
# BMG (Xe2 dGPU)
icpx kernel.cpp -o kernel.exe -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device bmg -options -doubleGRF"

# PTL (Xe3 iGPU)
icpx kernel.cpp -o kernel.exe -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device ptl -options -doubleGRF"
```

- Do NOT use `-fsycl-targets=intel_gpu_bmg_g21` (wrong target string)
- Do NOT use `-O3` or `-doubleGRF` as top-level flags (they are ignored or warn)
- Check for spill warnings in compiler output: any spill > 0 indicates GRF pressure

---

## Execution-model mapping and occupancy (concepts; numbers per-SKU in `skills/HW/`)

The oneAPI GPU Optimization Guide's execution-model pages are the concept
reference (work-item -> SIMD lane, sub-group -> one hardware thread on a
Vector Engine, work-group -> one XE core; hardware-threads-per-WG =
WG size / SG size). **Do NOT copy the guide's concrete numbers** (Xe-LP
4 KB GRF, Xe-HPC 64 threads/XE-core, 128 KB SLM, etc.) - they describe
older architectures. For Xe2/Xe3 the canonical numbers are in
`skills/HW/{xe3-ptl-12xe-b390,bmg-b70}/SKILL.md`:

- threads per EU / XE core, incl. the doubleGRF halving
- GRF per thread (8 KB std / 16 KB doubleGRF on both Xe2 and Xe3)
- SLM per XE core: 160 KB on BMG, 192 KB on PTL (Xe3), split among resident WGs (an older "64 KB BMG" note was wrong)
- XVE / XMX peak throughput
- DPAS convention (Xe2 `SD=8, RC=8`, applies unchanged on Xe3)

Occupancy rule of thumb that IS architecture-generic: the two limiting
resources are VE-thread count (a large register file / doubleGRF halves
concurrent threads) and SLM per XE core (allocations round UP to the
[2,4,8,16,24,32,48,64,96,128] KB grid; over-budget fails the launch with
OUT_OF_RESOURCES). Barrier-register pressure can further limit concurrent
work-groups per XE core.

## Related Skills

| Skill | What it covers |
|---|---|
| `bmg-b70` (`skills/HW/...`) | Canonical, measured numbers for the 32-core BMG SKU (Arc Pro B70), used when the contract declares `Xe2-BMG B70` |
| `bmg-b60` (`skills/HW/...`) | Measured numbers for the 20-core BMG SKU B60 (PCI E210), used when the contract declares `Xe2-BMG B60` |
| `bmg-b65` (`skills/HW/...`) | Measured numbers for the 20-core BMG SKU Arc Pro B65 (PCI E222, 32 GB, locked 2000 MHz), used when the contract declares `Xe2-BMG B65` |
| `xe3-ptl-12xe-b390` (`skills/HW/...`) | Canonical, measured numbers for the 12XE PTLH ("B390") SKU, used when the contract declares `Xe3-PTL 12XE` |
| `intel-gpu-kernel-opt` | General optimization methodology using these HW specs |
| `esimd-fp16-gemm` | GEMM tuning specific to Xe2 |
| `esimd-quantized-gemv` | GEMV tuning specific to Xe2/BMG |
| `xe3-esimd-kernels` | Kernel patterns specific to Xe3/PTL |
| `dpas-operand-patterns` | DPAS tile patterns for Xe2 |
| `intel-esimd-base` | Foundational ESIMD programming |


---

## External references

Moved to references/external-references.md: the oneAPI optimization guide and ESIMD spec links, and the path legend.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
