# ESIMD Codegen Hygiene — Alignment, GRF/Barriers, Reuse, ASM Sanity & Capabilities

Extracted from [`../SKILL.md`](../SKILL.md) (§§ 4–9 and shared capability/style tables). Read alongside §§ 0–3 in `SKILL.md` before proposing or building any candidate.

## 4. Alignment

**Violation signature:** `block_load`/`block_store` on a `half`/`bfloat16`
pointer at an odd element offset, or on any `uint8_t` pointer, without an
`alignment<>` property.

**Canonical fix:** default alignment is 4 bytes; annotate
`properties{alignment<2>}` (2-byte types at odd offsets) or `alignment<1>`
(byte types, always) — silently wrong results otherwise
(`intel-esimd-base` "Block Load / Store" + alignment table).

**Spec-exact alignment rule (functions reference — read this before
"fixing" an alignment):** `block_load`/`block_store` ASSUME alignment
`max(4, sizeof(T))` when no `props` are passed. If the actual pointer is
LESS aligned than assumed, you must pass the real alignment in `props` —
the spec does not say "the compiler checks", it says the programmer owns
it. `(slm-bl-*)` and `(lacc-bl-*)` variants assume 16-byte alignment.
Minimally required alignment when no cache-hints are used is `sizeof(T)`;
with cache-hints it rises to `max(4, sizeof(T))`.

**N-value restrictions (functions reference Table1) — the silent-crash trap:
`N` for `block_load`/`block_store` is ANY positive number only when (no
cache-hints) AND (no `pred`).** Once you pass cache-hint properties or a
predicate, `N` must be from this set (DG2/PVC and newer):

| sizeof(T) | Valid N |
|---|---|
| 1 | 4, 8, 12, 16, 32, 64, 128, 256 (PVC: 512, needs alignment>=8) |
| 2 | 2, 4, 6, 8, 16, 32, 64, 128 (PVC: 256) |
| 4 | 1, 2, 3, 4, 8, 16, 32, 64 (PVC: 128) |
| 8 | 1, 2, 3, 4, 8, 16, 32 (PVC: 64) |

A `simd<T, N>` with cache-hints whose N is not in the table fails to
compile (static assert in the headers) — so "just add a cache hint" to a
weird-width load is not free; pick N from the table or drop the hint.

**Cache-hint legality (functions reference "Cache-hint properties"):** L1
and L2 hints are set independently, and only certain (L1, L2) combinations
are legal per operation — e.g. `cache_hint::cached` + `cache_hint::cached`
for loads, distinct rules for prefetch vs store vs atomic_update. Read the
tables before composing hints; the headers also enforce them.

## 4a. SLM address: no term that can make the runtime base negative

**Status:** observed (O) in one ESIMD kernel on B70; the mechanism below is
our reading of the ISA, not confirmed by the IGC team. Other code paths
(plain SYCL, the scalar IGC path, global `a64` addresses) were not checked.

**Violation signature:** an SLM offset written with a subtraction of a
runtime value, e.g. `OFF + (2 - g) * 1024 + j * 64` (g, j runtime).

**What happens:** IGC folds the constant part of an LSC address into the
message's immediate offset. For the expression above the ISA becomes
`store.slm... [rX:1+0x6A00]` with `rX = j*64 - g*1024`, which is negative
for most threads. The access is lost: the store does not land and a load
at such an address returns 0. The sum is the right address, so
the source looks correct, and reading it back in the same thread with a
different expression can even hide the bug.

**Evidence (GDN prefill kernel, B70, 64-thread work-group):**
- k/q sum-of-squares stored this way; the readers got 0, so 1/||k|| = 1e6,
  the Gram matrix was 1e12 too large, the triangular inverse overflowed,
  and the whole output was NaN (an LLM printed only token 0, `!`).
- Bisect by IGC version with the same runtime: IGC 2.34.4 correct,
  2.35.5 to 2.43.9 (driver 26.x) NaN; IGC 2.22.2 (driver 25.44) correct.
  A 20-line repro with the same address form lost the store on every IGC
  version tried, so "it worked on our driver" proves nothing.
- Fix: `OFF + (g == 1 ? 1024u : 0u) + j * 64`. Output bit-identical to
  the old-driver result, no perf change.

**Rule:** build SLM offsets only from non-negative runtime terms (select
between constants, `lane * stride`, `p * stride` with unsigned p). If a
term can be negative, compute the full offset first and make it opaque to
reassociation, or rewrite the layout so it is not needed.

**Check:** in the IGC dump (`IGC_ShaderDumpEnable=1`, and
`NEO_CACHE_PERSISTENT=0` on driver 26.x or the cached binary is reused),
every `load.slm` / `store.slm` with `[rX:1+0x...]` needs a runtime part
that cannot be negative.

**Test on more than one driver:** a kernel that passes on the box's
driver can fail on a newer one. The newer user-mode driver (compute-runtime
`libze_intel_gpu` plus `libigc`, `libigdfcl`) can be extracted from the
release `.deb` files without installing and selected per process with
`LD_LIBRARY_PATH`; keep the box's runtime and swap only `libigc*` to bisect
IGC versions. Reproduce with a stand-alone harness (the kernel TU plus a
small `main`, one `icpx` call, seconds per build) instead of the full
library build or an end-to-end run.

## 5. Register footprint and GRF mode

**Violation signatures:** a candidate that loads its whole input tile to
registers before computing (footprint scales with tile size, no streaming);
GRF-spill warnings during build; a design that ignores `-g` / GRF-mode as a
first-class knob; a compute-bound kernel whose measured XVE Active% is high
but whose sends sit directly in the dependency chain of the next DPAS.

**Canonical fixes:**
- Separate load and compute loops (`intel-esimd-base` Rule 4); stream
  sub-tiles rather than materializing full tiles in registers.
- Treat a GRF-spill diagnostic as a BUILD FAILURE (never ship a spilling
  build to `verify_agent`) — per `sycl-esimd-build`.
- **GRF tight → open double GRF as the FIRST lever, not the last resort.**
  When per-thread live state is large (fully-unrolled tile bodies, deep
  intermediate chains, big rolling windows) and the build spills or
  `peak_occupancy_pct` is GRF-capped, recompile in large-GRF mode
  (`-g`/GRF size flag per `sycl-esimd-build`; 256 regs × 64 B = 16 KB/thread
  on this target) and compare measured occupancy both ways — on Xe3-PTLH
  max WG threads with doubleGRF is 32, so the mode choice also caps your
  WG shape (see §0). Shrinking the tile is the fallback when double GRF
  still spills, not the default response.
- **Verify the GRF mode in the selected ISA, not in the source.** A kernel that asks for large GRF
  through a kernel-level property (`grf_size<256>` / per-kernel GRF attribute) can lose it when it
  is JIT-compiled as part of a module (shared library) built in default-GRF mode. On B70
  (2026-12-22, two independent DPAS GEMV kernels) the JIT image came out at 128 GRF with an 8.8 KB
  spill: gate/up ran 107 us instead of 68 us, and a verify LM-head kernel made the whole decode
  step slower. The fix is to compile large-GRF kernels in their own module/library built with the
  large-GRF flag (and load it separately), then re-check the ISA header for the GRF count and spill
  size. See also the module-split note: kernels co-compiled in one module can reschedule each other.
- **At 256 GRF a B70 Xe-core holds 32 hardware threads.** A launch that needs all its threads
  resident at once (cross-thread waits, a K-split with 40 threads per Xe-core) cannot become
  resident and hung the GPU. Cap threads per Xe-core at 32 for 256-GRF builds (and re-derive any
  occupancy-based tuning, e.g. NT=2 was best at 128 GRF but NT=1 at 256 GRF: 28.9 vs 37.9 us).
- **Hide memory latency by overlap, especially when compute-bound with
  heavy intermediate state:** prefetch the next tile's loads while DPAS/ALU
  works on the current one (software-pipelined prefetch with tuned depth —
  `cross-arch-hw-optimization-patterns` §3a, `esimd-nbarrier-pipelining`), or
  stage reused data through SLM so the register file only ever holds one
  tile's worth of working set (`esimd-lsc-slm`).

## 6. Load/compute separation, meaningful per-thread work, barriers

**Violation signatures:** a thread doing one scalar element per iteration;
loads interleaved with compute in a way the compiler cannot reorder;
`barrier()`/`slm_init` inside a branch not all threads take.

**Canonical fixes:**
- Each thread must do meaningful vector work (`intel-esimd-base` Rule 2).
- `barrier()` must be reached by ALL threads in the workgroup — never inside a
  data-dependent branch; `slm_init` must be called unconditionally.

### 6a. Hang prevention — sync/barrier/atomic deadlock checklist (MANDATORY)

A hung kernel shows as a process at 0% CPU that never exits. Check EVERY one before building whenever the candidate uses a barrier, fence, or atomic:

- **Barrier count divergence = instant hang.** Every thread in the WG must
  execute the SAME number of `barrier()`/`nbarrier` arrive+wait pairs, in
  the same order. Keep barriers in straight-line code with compile-time-uniform
  trip counts only (never inside divergent `if`/`?:`/loop-exit or double-arrive).
- **Spin-wait atomics need a forward-progress guarantee.** Only busy-poll when
  the producer is provably concurrent, and prefer `lsc_atomic_update<iadd>` over
  load-compare-store loops.
- **Trap: a plain-load poll loop can be deleted, not only hoisted.** A cross-WG grid barrier
  (ESIMD, IGC 2.22.2, B70) polled an arrival counter with a plain L1-uncached `lsc_block_load` in a
  bounded loop with no side effects. The compiler removed the loop (ISA: one load, no compare, no
  back edge), so no WG waited; some WGs read another launch's partials from the scratch slot. It
  showed only as m-invariance / R2R failures under back-to-back launches, not as a hang. Fix: poll
  with an atomic load (lowered to `atomic_or`, kept inside the loop); check the ISA for the
  compare and back edge. Keep the poll bounded and fail-stop visibly on timeout (write NaN to the
  outputs instead of plausible values). The SIMT version of this trap (hoisted loads) is in
  `sycl-simt-codegen/references/sync-fences-polling.md`.
- **SLM producer/consumer: `barrier()` between write and read**, and verify
  double-buffer index parity across the barrier boundary.
- **Cross-WG sync is illegal.** Barriers only synchronize within a WG; `fence`
  orders memory, it does not make one WG wait for another.
- **Oversized WG vs HW thread slots.** Keep barrier-using WGs ≤ the resident-slot
  budget per core (64 threads std, 32 threads under doubleGRF on PTL/BMG).
- **Runtime DLL missing** (blocking GUI dialog on Windows) — PATH setup is
  mandatory before ANY execution.
- **Always run the built ULT under a timeout** (`timeout <s> ./ult.exe` on Linux;
  `WaitForExit(<ms>)` + `Kill()` on Windows). On timeout, kill the process and
  treat the node as failed — never retry the same binary.
  (See the gtpin-profiling skill for the same rule applied to GTPin runs.)

## 7. Memory-reuse discipline (the rule mem-bound kernels live or die by)

- **Expensive repetition — don't re-read at all.** Read the dominant byte-volume
  operand once per consumer scope in big blocks (`block_load`/2D loads) and
  consume it fully before it leaves registers.
- **Cheap repetition — route through the cheapest layer:** WG-internal reuse via
  **L1/SLM**, cross-WG reuse via **L3** (16 MB on PTL), DRAM only as last resort.
- **Keep the small operand resident, stream the big one** (e.g. keep Q resident
  in registers/SLM across the whole KV walk; stream KV once). Fix GRF tightness
  via doubleGRF / SLM staging / occupancy shaping (§5), not by re-reading DRAM.
- Verify with `hw_profile.memory` (`dram_bandwidth_gbs`, `l3_hit_rate_pct`,
  `lsc_miss_ratio_pct`, `slm_bandwidth_gbs`).

## 8. Assembly sanity — what good generated code looks like

- **DPAS runs should be consecutive** (`dpas.8x8`, ideally `{Atomic}`-chained,
  with no intervening `send`/`mov`).
- **Sync instructions should be minimal** (high `barrier_sync` + high
  `stalls.barrier_pct` → reduce barriers or use split arrive/wait).
- **`mov` should not be doing real work** (high `mov_count` means register
  shuffling → use `lsc_slm_scatter`, convert before transpose, or strided
  `select<N,stride>` widening; spilling scratch `send`/`mov` is a build failure).

## 9. Debugging methodology — when a probe fails, don't just write probe N+1

If a correctness probe targeting a specific call/operand/layout fails twice in a
row, STOP after the second failure and re-read that suspect's operand/addressing
contract skill (`esimd-lsc-2d-gather-scatter`, `dpas-operand-patterns`) before
writing probe 3 — two consecutive probe failures on the same call site indicate
the suspect assumption itself is wrong.

## Common capabilities extracted from kernel-specific skills

| Common idiom | Canonical statement | Worked example in |
|---|---|---|
| merge-select branchless elementwise ops | `merge(a, b, simd_mask)` per-lane select, no divergence | intel-esimd-qk-gemm-gqa, sdp-bf16, intel-esimd-topk |
| SLM-as-LUT replaces deep register select chains | publish table once, `slm_gather` per lane | quantized-kv-fused-sdp §1.2 |
| strided `select<N,stride>` + implicit SIMD widening | interleave/deinterleave nibble/bitfield data without scalar loops | quantized-kv-fused-sdp §2.4 |
| bit-exact branch-free accumulate | overlap-safe fixed-point sums, no inner-loop branch | quantized-kv-fused-sdp §3 |
| hoist rare branch / rolling boundary window | coarse outer loop + rolling (cur,next) register pair | cross-arch-hw-optimization-patterns §3b / §2a |
| DPAS regime decision (SDP) | profile ALU vs BW vs launch-bound first; XMX is the ~4x lever once m_eff clears M>=4 | sdp-xmx-dpas-patterns §1 (sdp-paged-decode-prefill-cascade §3/§4) |
| per-token short-lived state / local mask rebuild | re-declare per-token temps; rebuild masks per block instead of hoisting across blocks | quantized-kv-fused-sdp §1.6 |
| scalar sub-dword gather is catastrophic | vectorize or restage; never per-element scalar gather in a hot loop | cross-arch-hw-optimization-patterns §2d' |
| dispatch ladders over template instantiations | macro-generated switch over compile-time shapes | cross-arch-hw-optimization-patterns §1a |
| fold orthogonal transform onto smaller operand | transform-on-Q rather than transform-on-KV | cross-arch-hw-optimization-patterns §3c |

## The template/asset code corpus is a shared style reference

Treat every kernel skill's `assets/*.cpp`/`*.sycl` and `templates/` files as a
production SYCL-ESIMD **codegen style corpus** (`dpas-operand-patterns/assets/`,
`gemv-gguf-quant/assets/`, `moe-kernels/moe-decode/assets/`): grep
`skills/kernel/kernel-developing/` for the exact ESIMD API (`merge(`,
`block_load`, `xmx::dpas`) and copy the **style** of the best-formed hit, never
an unrelated operator's algorithm.
