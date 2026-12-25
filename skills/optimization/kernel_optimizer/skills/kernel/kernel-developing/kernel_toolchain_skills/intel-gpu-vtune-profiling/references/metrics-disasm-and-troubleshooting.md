# Intel VTune GPU Profiling — CSV Columns, ISA Disassembly, Workflow & Issues

Extracted from `SKILL.md` for `intel-gpu-vtune-profiling`.

## Key CSV Columns and What They Mean

### Kernel Identification
| Column | Meaning |
|--------|---------|
| `Computing Task` | Kernel function name (mangled C++ lambda) |
| `Work Size:Global` | Global ND-range (e.g., `128 x 1024`) |
| `Work Size:Local` | Local workgroup size (e.g., `1 x 32` = 32 threads/WG) |
| `Computing Task:Total Time` | Total wall-clock GPU time for all instances |
| `Computing Task:Average Time` | Average per-instance time |
| `Computing Task:Instance Count` | How many times the kernel was dispatched |

### XVE Activity (EU Utilization)
| Column | Meaning | What to look for |
|--------|---------|-----------------|
| `XVE Array:Active(%)` | % of cycles with at least one EU thread executing | Higher = more utilization. But "active" includes unproductive ALU (movs, address calc) |
| `XVE Array:Stalled(%)` | % of cycles all EU threads are stalled | **Primary bottleneck indicator.** High = memory-bound or sync-bound |
| `XVE Array:Idle(%)` | % of cycles no threads scheduled | Should be <5%. High = occupancy problem |

**Key insight:** Active% measures utilization, NOT productivity. A kernel with 50% Active and 32% XMX can outperform one with 60% Active and 26% XMX — the latter wastes cycles on unproductive ALU work.

### XVE Pipelines (What the EUs are doing)
| Column | Meaning | Optimization clue |
|--------|---------|------------------|
| `XVE Pipelines:XMX active(%)` | Matrix engine utilization | **The metric to maximize** for GEMM/attention kernels |
| `XVE Pipelines:ALU0 active(%)` | Integer/mov pipe | High = lots of register shuffles or address math |
| `XVE Pipelines:ALU1 active(%)` | FP32/FP16 ALU pipe | High = softmax/non-matmul FP work |
| `XVE Pipelines:ALU0 and XMX active(%)` | Both pipes simultaneously | Good — hiding ALU behind XMX |
| `XVE Pipelines:Multiple pipes active(%)` | Any 2+ pipes simultaneously | Higher = better ILP |

**Captured into `hw_profile`**: `XMX active`/`ALU0 active`/`ALU1 active` are in the
curated inline `hw_profile.xve.{xmx_active_pct,alu0_active_pct,alu1_active_pct}` (fast
cross-node diffing). `ALU0 and ALU1 active`, `ALU0 and XMX active`, and `Multiple pipes
active` are three genuinely distinct overlap categories VTune reports — only captured in
full at `hw_profile_full.json`'s `xve.{alu0_alu1_active_pct,alu0_xmx_active_pct,
multiple_pipes_active_pct}` (the curated inline summary keeps just one collapsed
`alu_xmx_overlap_pct` for the `ALU0 and XMX` case).

### XVE Instruction Counts
| Column | Meaning | Optimization clue |
|--------|---------|------------------|
| `XVE Instructions:ALU0 Instructions` | Total ALU0 instructions executed | **Register mov indicator.** Dramatic drops = eliminated unnecessary data movement |
| `XVE Instructions:ALU1 Instructions` | Total ALU1 instructions executed | FP computation volume |
| `XVE Instructions:XMX instructions` | Total XMX (DPAS) instructions | **Should be constant** across optimization versions if workload is fixed |
| `XVE Instructions:Barrier and Sync Instructions` | Barrier/fence count | High = too many sync points |
| `XVE Instructions:Send Instructions` | Total send-message instructions (loads/stores/SLM ops) | High relative to compute = memory-op-heavy kernel shape |
| `XVE Instructions:Control Instructions` | Branch instructions | High = complex control flow / poor predication |
| `XVE Instructions by Data Type:{FP16,FP32,FP64,INT16,INT32,INT64}` | Instruction volume by scalar/vector datatype | Confirms actual compute datatype matches what you intended (e.g. no accidental fp32 promotion) |
| `XVE Instructions by Data Type:{FP16,BF16,INT8,INT4,INT2} XMX Instructions` | XMX instruction volume by DPAS input precision | Confirms which DPAS precision variant is actually being issued |

**Amdahl's Law check:** If XMX instruction count stays constant across kernel versions, all performance gains come from reducing overhead (ALU0/ALU1 instructions) around fixed matmul work.

**Captured into `hw_profile`**: ALU0/ALU1/XMX instruction counts are in the curated
inline `hw_profile.instructions.{alu0,alu1,xmx}`. `Barrier and Sync Instructions` has no
home in the curated summary — only in `hw_profile_full.json`'s
`instructions.barrier_sync`.

### Stall Reasons (Why the EUs are stuck)

**CLI caveat (verified the hard way):** the CLI only exposes stall reasons as
**raw sample counts** (`Stall Count:<reason>`), via the separate
`gpu-profiling-mode=source-analysis -knob source-analysis=stall-sampling`
collection (Quick Start Pass B — ~1 min, cheap enough to always run; the
compute-extended pass alone only gives the aggregate `XVE Array:Stalled(%)`
without the reason split) — there is no CLI report that emits the `(%)`
form directly. Compute the percentage yourself: `pct = Stall Count:<reason> /
sum(Stall Count:<all reasons except Active>) * 100`.

| Column | Meaning | Action |
|--------|---------|--------|
| `Stall Count:SBID` | Scoreboard dependency — waiting for data from memory or long-latency ops | **#1 bottleneck for optimized kernels.** Fix: deeper pipelining, prefetch, larger tiles |
| `Stall Count:Synchronization` | Waiting at barrier/fence | Fix: named barriers (arrive/wait split), reduce sync frequency |
| `Stall Count:Dist or Acc` | Distributed accumulator bank conflict | Fix: restructure register allocation, avoid tight dependency chains |
| `Stall Count:Send` | Waiting for send (load/store/SLM) to issue | Fix: reduce send count, batch operations, avoid SLM bank conflicts |
| `Stall Count:Instruction Fetch` | I-cache miss | Fix: reduce code size, less aggressive unrolling |
| `Stall Count:Pipe` | Pipeline structural hazard | Usually low; indicates HW pipe conflict |
| `Stall Count:Control` | Branch/control flow | Fix: branchless code, predication |
| `Stall Count:Active` | Samples where the EU was actually active (not stalled) | Denominator reference only — not a stall reason itself |

**Captured into `hw_profile`**: the 7 reasons above (`Instruction Fetch`, `Barrier`
[as `Synchronization`], `SBID`, `Dist or Acc`, `Send`, `Pipe`, `Control`) are in the
curated inline `hw_profile.stalls.*_pct`. The 8th VTune-reported reason, `Other`, has no
home in the curated summary — only in `hw_profile_full.json`'s `stalls.other_pct`.

### Occupancy
| Column | Meaning |
|--------|---------|
| `XVE Threads Occupancy(%)` | Actual thread occupancy (% of max HW threads in use) |
| `Peak XVE Threads Occupancy(%)` | Maximum achievable given WG size, SLM, barriers |
| `Peak XVE Threads Occupancy:Work Size Limit(%)` | Occupancy limit from workgroup size |
| `Peak XVE Threads Occupancy:SLM Use Limit(%)` | Occupancy limit from SLM usage |
| `Peak XVE Threads Occupancy:Barriers Use Limit(%)` | Occupancy limit from barrier count |

Check which limit is the binding constraint. If SLM Use Limit is lowest, the kernel uses too much SLM.

**Captured into `hw_profile`**: `XVE Threads Occupancy(%)` (actual) is the curated
inline `hw_profile.xve.occupancy_pct`. `Peak XVE Threads Occupancy(%)` (max achievable)
and `Thread Dispatcher Active(%)` have no home in the curated summary — only in
`hw_profile_full.json`'s `xve.{peak_occupancy_pct,thread_dispatcher_active_pct}`.

### GPU L3 Cache (= L2 in Xe2 terminology)
| Column | Meaning | Optimization clue |
|--------|---------|------------------|
| `GPU L3:Miss Ratio(%)` | L3 cache miss rate | <2% = well-cached. >5% = consider prefetching or tiling |
| `GPU L3:Average Bandwidth, GB/s:Read` | L3 read throughput | Tracks inversely with kernel time — faster kernel = higher observed BW |
| `GPU L3:Average Bandwidth, GB/s:Write` | L3 write throughput | Usually low for compute kernels |
| `GPU L3:Busy(%)` | L3 utilization | >90% = L3-bandwidth-bound |
| `GPU L3:SQ Full(%)` | Stall queue full | >0 = L3 cannot accept more requests |
| `GPU L3:Input Available(%)` / `Output Ready(%)` | % of cycles L3's input/output ports had data ready to move | Low values alongside high Busy% = L3 itself is the bottleneck, not its neighbors |
| `GPU L3:L3 Atomics` | Atomic op count through L3 | High = contended atomic-heavy kernel (e.g. histogram, reduction via atomics) |
| `GPU Instruction cache L3 Miss Ratio(%)` / `L3 Instruction Cache Bandwidth, GB/sec` | Instruction-side L3 traffic | High miss ratio on a small kernel = code too large / poor I-cache reuse across invocations |

Only available from Pass C (`characterization-mode=global-memory-accesses` — required, not optional) — Pass A's basic `GPU Memory Bandwidth` columns do not include the L3 breakdown.

**Captured into `hw_profile`**: `Miss Ratio(%)` (as its inverse, `l3_hit_rate_pct`) and
one collapsed `Average Bandwidth` number are in the curated inline
`hw_profile.memory.{l3_hit_rate_pct,l3_bandwidth_gbs}`. `Busy(%)`, `SQ Full(%)`,
`Input Available(%)`/`Output Ready(%)`, the raw `Miss Ratio(%)` value itself, `TLB
Misses`, and the Read/Write split of `Average Bandwidth` have no home in the curated
summary — only in `hw_profile_full.json`'s `memory.{l3_busy_pct,l3_sq_full_pct,
l3_input_available_pct,l3_output_ready_pct,l3_miss_ratio_pct,l3_tlb_misses,
l3_bandwidth_read_gbs,l3_bandwidth_write_gbs}`. `L3 Atomics` and the instruction-side
`GPU Instruction cache L3 Miss Ratio(%)` (captured once, top-level, as
`instruction_cache_miss_ratio_pct`) are not currently tracked per-node beyond that one
field.

### GPU Shared Local Memory (SLM) and Load-Store Cache (LSC)
| Column | Meaning | Optimization clue |
|--------|---------|------------------|
| `GPU Shared Local Memory:Average Bandwidth, GB/s:Read/Write` | SLM (workgroup-local scratchpad) traffic | Zero if the kernel doesn't explicitly use SLM (e.g. plain global-memory ESIMD kernels) |
| `GPU Shared Local Memory:Bank Conflicts` | SLM bank conflict count | High = restructure SLM access stride/layout |
| `GPU Shared Local Memory:Atomics` / `Fences` | SLM atomic/fence op counts | High Fences = redundant workgroup barriers around SLM |
| `GPU Load Store Cache:Average Bandwidth, GB/s:Read/Write` | Traffic through the load/store cache (in front of L3) | Compare against `GPU L3:...:Read/Write` — a gap indicates LSC is absorbing repeat accesses before they reach L3 |
| `GPU Load Store Cache:L3 Average Bandwidth, GB/s:Read/Write` | The portion of LSC traffic that actually spilled through to L3 | Large gap vs. total LSC BW = LSC is caching effectively |
| `GPU Load Store Cache:Miss Ratio(%)` / `L3 Miss Ratio(%)` | LSC's own miss rate vs. its L3-level miss rate | High LSC miss + low L3 miss = LSC itself too small/thrashing, not a real memory-subsystem problem |
| `GPU Load Store Cache:Partial Writes` | Sub-cacheline write count | High = unaligned/scattered stores, consider widening store granularity |

### Sampler (texture unit — only relevant if the kernel uses image/sampler reads)
| Column | Meaning |
|--------|---------|
| `Sampler:Busy(%)` / `Bottleneck(%)` | Sampler utilization / whether it's the actual bottleneck |
| `Sampler:L3 Sampler Bandwidth, GB/sec` | Sampler traffic reaching L3 |
| `Sampler:Miss Ratio(%)` / `L3 Miss Ratio(%)` | Sampler-side and L3-side miss rates for texture fetches |

All near-zero for a plain compute kernel that never issues an image read — that's expected, not a bug.

### DRAM / GPU Memory
| Column | Meaning |
|--------|---------|
| `GPU Memory Bandwidth, GB/sec:Read` | DRAM read bandwidth — the real, measured counterpart to `roofline_calc.py`'s estimated `memory_ms` |
| `GPU Memory Bandwidth, GB/sec:Write` | DRAM write bandwidth |
| `TLB Misses` | Page table misses — high count = scattered/non-sequential access pattern across pages, not just within a cacheline |

For compute-bound kernels, DRAM BW should be low (most data from L3/SLM). High DRAM BW + high L3 miss ratio = poor caching.

**Captured into `hw_profile`**: one collapsed `GPU Memory Bandwidth` number is in the
curated inline `hw_profile.memory.dram_bandwidth_gbs`. `Busy(%)` and the Read/Write split
have no home in the curated summary — only in `hw_profile_full.json`'s
`memory.{dram_busy_pct,dram_bandwidth_read_gbs,dram_bandwidth_write_gbs}`. `TLB Misses`
is captured as `memory.l3_tlb_misses` (VTune reports it alongside the L3 block in this
export). Sampler columns are deliberately not captured anywhere per explicit instruction.

---

## Assembly / ISA Disassembly via VTune's Own Zebin Dump

VTune can also give you the kernel's real compiled ISA — but **not** via its
own CLI "Assembly" export. Use this route instead:

```bash
# 1. VTune's default dump-compute-task-binaries=true knob (on by default for
#    gpu-hotspots) already dumped the real kernel binary as a Level-Zero
#    "zebin" during the compute-extended pass. The archive holds an OUTER
#    container DIRECTORY named <hash>.zebin wrapping an INNER module FILE
#    at <hash>.zebin/<subhash>/<hash>.zebin. Find the INNER FILE (-type f —
#    without it, find returns the outer container dir first and disasm
#    degrades to sections.txt only / bad_alloc):
find ./vtune_compute/archive/binaries -type f -name '*.zebin'
# -> ./vtune_compute/archive/binaries/<hash>.zebin/<subhash>/<hash>.zebin

# 2. Disassemble the INNER FILE with ocloc -- NOT VTune's own CLI assembly export.
#    Windows: cmd /c "call "<oneAPI>\setvars.bat" >nul 2>&1 && ocloc disasm ..."
#    Linux:   source <oneAPI>/setvars.sh --force first
#    If the inner module lacks .text (captured pre-JIT), use the offline
#    recompile route: find the dumped .spv (inside the inner module), then
#    ocloc compile -file kernel.spv -spirv_input -device <platform> \
#        -options "-doubleGRF" -output <bin>     # platform: ptl-h|bmg|lnl
#    ocloc disasm -file <bin> -dump ./zebin_dump -device <platform>
ZEBIN=$(find ./vtune_compute/archive/binaries -type f -name '*.zebin' | head -1)
ocloc disasm -file "$ZEBIN" -dump ./zebin_dump -device <platform>
# -> ./zebin_dump/.text.<mangled_kernel_symbol>.asm  -- real Xe/Gen ISA
#    (send.ugm, mov, mad, dpas.8x8, register file r*/acc0/cr0, etc.)
#    NOTE: the output files start with a DOT -- hidden from plain `ls *`.
```

**Do NOT use `vtune -source-object "computing-task=<name>" -group-by
address`.** This CLI export runs without error and returns 1500+ rows, but
its "Assembly" column text is x86-mnemonic garbage (`orl %edx,(%rax)`,
`andb $0x42,(%rax)`, `Block N:` labels, `Source Line: 0` on every row). The
one thing this broken export *does* get right is per-address `Stall
Count:*` attribution (cross-referencing against the `stall-sampling` pass). For anything that
requires reading real instructions (DPAS density, spill/fill, mov/send
counts — see `hw-profile-and-asm-analysis`), always use the `ocloc disasm` route above.
This is a different route from `gtpin-profiling`'s ISA dump (which
disassembles a `.spv` produced at **build time** via `icpx -save-temps`).
Both end in the same `ocloc disasm` step; the difference is the source
artifact — `gtpin-profiling`'s route requires a special build flag ahead
of time, while this route disassembles the exact binary VTune already
captured from a normal profiling run, with no special build step needed.

### Build-time vc-codegen fallback (when the zebin never materializes)

Compile the candidate once more with the vc-codegen path:

```
icpx <src> -fsycl -fsycl-targets=spir64_gen -Xs "-device <platform> -options -vc-codegen -doubleGRF"
```

Three confirmed failure modes to avoid:
- `-vc-codegen` MUST sit INSIDE the quoted `-options` string, not as a
  separate `-Xs` token.
- The invocation must be a LINK, not `-c` compile-only.
- `ocloc` must be on PATH in that subshell.

IGC then dumps `*.asm` files next to the output.

---

## Analysis Workflow: How to Find Clues

### Step 1: Classify the bottleneck
```
Active% high + XMX% low → ALU-overhead-bound (too many movs/address calc)
Stalled% high + SBID dominant → Bound by memory access latency (GPU-side stalls, confirmed by the SBID share -- not a host-dispatch conclusion)
Stalled% high + Barrier dominant → Sync-bound
Idle% high → Occupancy problem (WG size, SLM, or barriers limit HW threads)
```

### Step 2: Check instruction efficiency
```
XMX instructions constant across versions? → All gains are overhead reduction (Amdahl's Law)
ALU0 dropped significantly? → Eliminated register shuffles (movs, transposes)
ALU1 dropped significantly? → Eliminated redundant FP computation
Barrier instructions high? → Too many sync points per iteration
```

### Step 3: Check memory subsystem
```
L3 Miss Ratio > 5%? → Add prefetch or improve tiling
L3 Busy > 90%? → L3-bandwidth-bound — consider reducing data volume
DRAM Read BW high? → Data not fitting in L3 — tile sizes too large or bad reuse
TLB Misses high? → Non-sequential access patterns
```

### Step 4: Check stall breakdown for remaining potential
```
SBID > 20%? → Memory latency hiding needed (pipeline loads ahead of compute)
Barrier > 5%? → Named barriers or fewer sync points
Send > 3%? → Too many send messages (batch SLM ops, use NElts > 1)
IFetch > 3%? → Code too large (reduce unrolling, or align loop headers)
DistAcc > 5%? → Register bank conflicts (restructure data layout)
```

### Step 5: Compare versions A vs B
```
1. What changed in stall profile? (Did we trade one stall for another?)
2. What changed in instruction counts? (Did we reduce ALU0/ALU1?)
3. Did XMX% increase? (Good — more time in productive matmul)
4. Did Active% drop while TFLOPS rose? (Removed unproductive "busy work")
```

---

## Batch Profiling Multiple Kernels

```bash
VTUNE="C:/Program Files (x86)/Intel/oneAPI/vtune/2025.4/bin64/vtune.exe"
DUMPS="./vtune_dumps"
mkdir -p "$DUMPS"

for EXE in kernel_v1.exe kernel_v2.exe kernel_v3.exe; do
  NAME="${EXE%.exe}"
  "$VTUNE" -collect gpu-hotspots -result-dir "$DUMPS/$NAME" -- powershell.exe -Command "& './$EXE'" > "$DUMPS/${NAME}_collect.log" 2>&1
  "$VTUNE" -report hotspots -result-dir "$DUMPS/$NAME" -group-by=gpu-stack -format csv -csv-delimiter comma -report-output "$DUMPS/${NAME}.csv" > "$DUMPS/${NAME}_export.log" 2>&1
done
```

Each collection takes ~2-3 minutes for a typical benchmark. Run sequentially (not parallel) — VTune needs exclusive GPU access.

---

## Common Issues

| Issue | Cause | Fix |
|-------|-------|-----|
| "Analysis result will not show detailed GPU Utilization" | No admin privileges | Cosmetic warning only — `-group-by=gpu-stack` XVE/XMX/stall/L3 columns collect fine non-elevated |
| "Cannot load data file ... corrupted" | A per-process `.trace` file never got instruction-level tracing data | **Caution:** `-group-by=computing-task` can return "Empty request output" even though `-group-by=gpu-stack` works; verify against `gpu-stack` and re-collect if per-kernel view is missing |
| "Remote Desktop warning" | VTune detects RDP session | Cosmetic for `-group-by=gpu-stack` GPU-counter data |
| All metrics show 0 for a kernel | Kernel too short (< 1ms) | Run more iterations or larger problem size |
| Result dir locked after kill | Orphaned VTune processes | `taskkill /F /IM vtune.exe /IM amplxe-runss.exe` then retry |
| `-report hotspots -group-by=computing-task` returns "Empty request output" (`0x40000023`) | Corrupted/torn-down result dir (`Data file is corrupted` child-process `.trace` warning) | Re-collect the pass (check `RUN_RC` sanity first); a healthy collect exports BOTH `computing-task` and `gpu-stack` |
| `-source-object ... -group-by address` "Assembly" column is x86 garbage | VTune's CLI disassembler misapplies an x86 decoder to Gen/Xe ISA bytes | Use `ocloc disasm` on VTune's dumped zebin instead |
| `-knob collect-memory-bandwidth=true` errors "requires the sampling driver" | No admin/sampling driver installed | Drop the knob — `global-memory-accesses` mode already provides L3/SLM/LSC/DRAM bandwidth |
| Pass finishes implausibly fast | Candidate crashed/exited early under VTune hooks or relative `-File ./run.ps1` cwd bug | Propagate `$LASTEXITCODE` to `run_rc.txt` + `exit $LASTEXITCODE` and pass `-File "$PWD/run.ps1"` by absolute path |
| Exe hangs in process teardown under Pin instrumentation | VTune Pin tracing failing to unwind Level-Zero exit path | Per-kernel `computing-task` rows are unaffected; omit diluted `gpu-stack` merged row if inconsistent |

---

## Interpreting "Paradoxical" Results

- **Lower Active% but Higher TFLOPS:** Removing unproductive ALU shuffles/movs reduces EU "active" cycles while raising XMX% and reducing wall-clock time.
- **Higher Stalled% but Higher TFLOPS:** Removing ALU overhead exposes latent memory stalls in % terms even as AvgTime drops. Always compare wall-clock time alongside percentages.
- **L3 Bandwidth Increases When Kernel Gets Faster:** Same data volume consumed in less time = higher observed bandwidth; check L3 Miss Ratio and DRAM BW for cache efficiency.

## VTune Path Reference

```bash
VTUNE="C:/Program Files (x86)/Intel/oneAPI/vtune/2025.4/bin64/vtune.exe"
"$VTUNE" --version
"$VTUNE" -collect-list   # gpu-hotspots, gpu-offload
```
