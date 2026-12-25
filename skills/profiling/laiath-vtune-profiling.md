# LAIATH VTune GPU Profiling Skill

Using Intel VTune Profiler for GPU kernel performance analysis on Intel Arc 140V (Xe2 iGPU).

---

## Quick Start

```bash
VTUNE="/c/Program Files (x86)/Intel/oneAPI/vtune/latest/bin64/vtune.exe"

# 1. Build a profiling target (the dedicated `vtune_target` bin was removed in 1e279c6e;
#    use any bin from `laiath/crates/laiath-bench/src/bin`, e.g. `perf_sweep`)
export PATH="/c/Program Files (x86)/Intel/oneAPI/compiler/latest/bin:$PATH"
cargo build -p laiath-bench --features sycl --release --bin <bench-bin>

# 2. Collect GPU Compute/Media Hotspots
"$VTUNE" -collect gpu-hotspots \
  -result-dir ./vtune_result \
  -- powershell.exe -Command "& './target/release/<bench-bin>.exe'"

# 3. Export per-kernel CSV
"$VTUNE" -report hotspots \
  -result-dir ./vtune_result \
  -group-by computing-task \
  -format csv -csv-delimiter comma \
  -report-output ./vtune_result.csv
```

**Windows note**: Must launch via `powershell.exe -Command` for proper GPU enumeration.

---

## Profiling Target Design

The former `vtune_target` bin (one prefill + one decode step, then exit) was removed in `1e279c6e`.
When choosing a replacement target, keep the profiled window minimal (model load outside the collection
window, then one prefill and a few decode steps) so VTune captures kernel behavior, not startup overhead.

---

## CSV Analysis Script

```python
import csv
rows = []
with open('vtune_result.csv') as f:
    for r in csv.DictReader(f):
        name = r['Computing Task'].split('::')[0].replace('laiath_','')
        total = float(r['Computing Task:Total Time'] or 0)
        count = int(r['Computing Task:Instance Count'] or 0)
        active = r.get('XVE Array:Active(%)', '')
        stall = r.get('XVE Array:Stalled(%)', '')
        rows.append((total, name, count, active, stall))

rows.sort(key=lambda x: -x[0])
total_gpu = sum(r[0] for r in rows)

for total, name, count, active, stall in rows:
    pct = total / total_gpu * 100
    print(f'{name:35s} {total:7.3f}s ({pct:5.1f}%) calls={count} Active={active} Stall={stall}')
```

---

## Key Metrics Decision Tree

```
Step 1: What's eating time?
  → Sort by Computing Task:Total Time
  → Top entry is zeCommandListAppendMemoryCopy? → Memory transfer problem
  → Top entry is a kernel? → Kernel optimization needed

Step 2: For the hottest kernel:
  Active% > 50% + XMX% = 0? → Using XVE ALU only, could benefit from DPAS
  Active% < 20%? → Underutilized, launch-overhead or occupancy issue
  Stalled% > 30%? → Memory or sync bottleneck
    SBID% dominant → Memory latency, need prefetch/pipelining
    Barrier% dominant → Too many sync points

Step 3: Instance Count
  > 10000? → Launch overhead may dominate. Batch into fewer launches.
  < 100? → Per-launch time matters more. Optimize kernel internals.

Step 4: Compare before/after
  XMX instructions constant? → All gains are overhead reduction (Amdahl's Law)
  ALU0 dropped? → Eliminated register shuffles
  Total Time dropped but Active% also dropped? → Removed unproductive "busy work" (good!)
```

---

## LAIATH-Specific VTune Findings

### Finding 1: Memory Copy Dominance (64% → addressed by resident loading)
```
zeCommandListAppendMemoryCopy: 5.24s (64.2%)
  2247 H2D copies, 43.5 GB total
  Root cause: layer offloading copies ~500MB per layer per forward
  Fix: load_all_layers_resident() — 30/40 layers stay in shared memory
```

### Finding 2: MoE Launch Overhead (26K+ launches)
```
Q4_K matvec: 26,240 instances, EU active = 8%
Q5_K matvec: 13,120 instances, EU active = 10%
  Root cause: 8 experts × 3 projections × 40 layers × 2 passes
  Fix: batched expert matvec (24→4 launches per token)
```

### Finding 3: XMX = 0% Everywhere
```
All kernels use XVE ALU only. No DPAS/XMX utilization.
  Opportunity: ESIMD migration for attention and GEMM kernels
  Expected gain: significant for compute-bound prefill operations
```

### Finding 4: Q8_0 Near BW Roofline
```
Q8_0 matvec [4096,2048]: Active=58%, SBID=40%, L3 Read=60 GB/s
  Already near memory bandwidth peak (~80% of 90 GB/s)
  Minimal optimization opportunity without changing algorithm
```

### Finding 5: Separate host idle from kernel time by aligning the GPU timeline to the server log
```
MiniCPM5-2B prefill, 8145 tokens at chunk 4096, Arc Pro B65, VTune xpu-offload (per-kernel times):
  request window 1.174 s = GPU kernel time 981.7 ms + ~190 ms non-kernel
  (chunk-1 pre-kernel idle 118 ms, of which ~100 ms scratch allocation; in-layer inter-kernel idle
   19-22 ms per chunk; request overhead ~41 ms)
```
- Align the GPU event timeline to the server log at one known anchor (good to about 1 ms), then read
  the gaps: idle before a chunk's first kernel, idle between kernels inside a layer, time outside the
  chunk timers. Each gap class has its own fix (`skills/optimization/trace_skill/host_trace_BKM.md`
  §3.5-3.7).
- VTune adds about 4% to the measured window; quote the untraced window for tok/s and use the traced
  run only for the split.
- A binary without the `diagnostics` feature ignores `LAIATH_TRACE_*`; VTune `xpu-offload` still gives
  per-kernel times.
