# 0b. Launch-shape / occupancy tuning

## 0b. Launch-shape / occupancy tuning — the shape of the machine

The launch shape (workgroup size, thread count, per-thread work amount,
GRF mode, row/column grouping) is a tuning dimension **orthogonal to the
algorithm**: the same kernel body at different shapes routinely differs
10-30%. It is a common-skill pattern because EVERY kernel family (GEMV,
SDP, GEMM, MoE, elementwise) has a shape axis — the decision procedure is
identical, only the dimension names change.

**When to tune shape (read these signals in `verify.hw_profile`):**

| Signal | What it means | Shape lever |
|---|---|---|
| `occupancy_pct` low (< 60-70%) AND `idle_pct` high | Not enough concurrent work to hide latency — threads finish and sit idle | More threads (finer per-thread work), smaller WG granularity, fill the machine |
| Dominant stall (`sbid_pct`/`pipe_pct`) while occupancy is NOT full | Stalled threads occupy slots; extra concurrent threads can issue loads in parallel | Raise occupancy (more threads or k-split; prefetch attacks a different limit) |
| `asm.spill_fill_detected` / high `mov_count` | Per-thread register footprint too big for the shape | Skinny the threads (less per-thread work, smaller tile), or doubleGRF only if the working set genuinely needs it |
| Tiny kernels / launch overhead dominant (`dispatch_count > 1`, per-call latency flat across sizes) | Shape too fine — the launch/scheduling cost swamps the work | Fatter threads, fewer of them; merge passes |
| Tail imbalance (some threads finish far before others; `idle_pct` late-phase) | Work split unevenly across the grid | Regroup rows/columns per core (L3-aware), pad or reorder the split, coarser unit of work |

**The dimensions (in the order a kernel usually exposes them):**

1. **Per-thread work amount** (rows/elements/tiles per thread) — the biggest
   lever. Fat threads amortize input/weight reuse and launch overhead but
   raise register pressure and lower concurrency; skinny threads maximize
   parallelism. The right point is where the dominant stall type changes:
   register-bound (spill) -> skinny down; latency-bound with occupancy headroom
   -> skinny up (more threads); overhead-bound -> fatten.
2. **Workgroup size** — affects scheduling granularity and barrier scope.
   No-barrier kernels tolerate (even prefer) large WGs (fewer scheduling
   events); barrier-heavy kernels want small WGs so a barrier does not stall
   a whole core. On Xe2/Xe3 the per-core thread budget (64 HW threads) and
   the WG-to-core mapping decide whether a shape fills the machine: target
   threads = cores x threads-per-core for full occupancy.
3. **Occupancy target — the precise model (resident slots vs queued
   threads vs per-thread work).** Xe EUs have a hard per-EU hardware thread
   SLOT count (e.g. 8 slots/EU; PTL 12XE = 768 resident threads total).
   Threads beyond the slot count do NOT run concurrently — they queue at
   the grid level and enter as slots free. Consequences, stated precisely:
   - **Concurrent latency hiding scales with RESIDENT threads only.** A
     queued thread contributes zero outstanding memory ops. For a
     homogeneous stall (every resident thread stalled on the same kind of
     dependency) extra waves genuinely add nothing — "N threads only queue
     behind them" is CORRECT in that narrow case.
   - **But it is wrong to conclude "no extra latency hiding" in general.**
     Stalls are heterogeneous (L3 hit variance, memory-latency jitter,
     unsynchronized dependency chains): when some resident threads finish
     or become ready early, queued threads backfill immediately — wave
     rotation IS tail-fill load balancing, and it hides the variance that
     the resident set alone leaves exposed.
   - **Per-thread work is an independent axis.** Splitting work across more
     threads (split-K, k-slices) shortens each thread's serial critical
     path (e.g. the dequant->staging->DPAS chain halves with a 2-way K
     split) — a real win that has NOTHING to do with resident counts. When
     evaluating a multi-thread cooperation form, price BOTH the per-thread
     critical-path change AND the partial-reduction cost; never reject on
     thread-count arithmetic alone.
   - A stall-dominated kernel wants the machine full (more resident
     threads -> more concurrent in-flight loads); a throughput-dominated
     kernel only needs enough resident threads to cover ALU dependency
     chains. Measure with `occupancy_pct` + `idle_pct`, not by counting
     launch configs.
4. **GRF mode (std vs doubleGRF)** — doubles the register budget per thread
   at half the occupancy. Pays when register-pressure-bound AND the extra
   footprint buys a working-set win (bigger tile, deeper staging). Halved
   thread count is NOT a rejection — split work finer (k-split, smaller
   tiles, M/N partitions) to restore parallelism (item 3).
5. **Grouping / core affinity** — for large grids, the row/column-to-thread
   mapping decides L3 locality (threads on one core should touch nearby
   data) and tail balance (no thread should own a wildly different amount of
   work). A dispatch-ladder or a reordered index map is the tool
   (see `cross-arch-hw-optimization-patterns`).

**How shape composes with everything else:** overlap (0a) decides how each
thread hides latency inside its own pipeline; shape decides HOW MANY such
pipelines run in parallel. A stall-bound kernel that is already overlapped
but still stalled is telling you the machine is not full — the next lever
is shape, not another prefetch depth. Conversely, tuning shape on a
kernel whose per-thread pipeline is still serialized moves the stall, it
does not remove it. The order that works: structure -> overlap -> shape ->
sweep, but when `hw_profile` explicitly shows low occupancy or spill,
shape jumps the queue.
