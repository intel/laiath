---
name: moe-hybrid-decode-patterns
description: >
  MoE hybrid-dispatch and decode-mode (1-16 token) tuning patterns mined from
  production grouped-GEMM, m-batched GEMV, and scatter-add kernels. Use this
  skill for adaptive rows-per-thread dispatch keyed on token count, atomic vs
  atomicless expert-output scatter-add, and what "hybrid mode" actually means
  at the kernel-dispatch level (batching multiple low-token-count experts into
  one launch for occupancy, not a special kernel variant). This extends
  moe-kernels (routing + W4A16 decode/prefill stack) with grouped-GEMM and
  quantized-expert patterns that skill doesn't cover — read both.
---

# MoE Hybrid Dispatch and Decode-Mode Tuning

`moe-kernels` documents the routing → decode/prefill dispatch → shared-expert
pipeline for W4A16 MoE. This skill adds patterns specific to GGUF-quantized
grouped-GEMM prefill, low-token-count ("1-16 tokens") decode/verify tuning, and
expert-output accumulation — mined from production's production kernels.

---

## 1. What "hybrid mode" actually means at the kernel level

There is no single kernel-level "hybrid" toggle in the mined codebase. The
term names a **host-side dispatch/batching strategy**: rather than looping the
device kernel once per (token, expert) pair, dispatch **one** flat grid whose
size is `M tokens × n_used experts × rows_per_batch`, so the EU array runs all
of that work in parallel in a single launch. The actual mechanism that makes
"batching multiple low-token-count experts together improves occupancy" true
is this 2D `(token, expert-row)` grid shape (see
`cross-arch-hw-optimization-patterns` section 1c): **work items belonging to
different tokens but the same expert can land on the same subslice and share
that expert's weight pages from L3** — this is where the bandwidth
amortization actually comes from, not from any expert-mixing logic inside a
kernel body.

When you (or a proposing design_agent) reach for "hybrid mode" as an
optimization idea, the concrete, implementable version of it is: **replace a
per-(token,expert) kernel-launch loop with one 2D-dispatch kernel over the
whole (tokens × active-experts) set for this layer**, verified against the
production case where this exact change collapsed roughly 530,000 kernel
launches (naive per-token loop over one prefill pass) down to a few thousand.

**Caveat — batching for correctness reasons (e.g. eliminating a device-to-
device weight copy in a cache-offload path) can cost real throughput.** A
production "fully-fused scattered" MoE variant — reading each expert's weights
directly via a per-expert pointer array instead of gathering into a
contiguous buffer first — was adopted specifically to eliminate a D2D copy for
correctness/architecture reasons under memory pressure, and measured a large
throughput regression (roughly -68%) vs. the non-scattered baseline. Treat
this as an accepted cost for a specific constraint (SSD/cache-offloaded expert
weights), not evidence that scattered dispatch is generally competitive —
don't propose it as a pure performance win.

---

## 2. Adaptive tiling keyed on token count (the "1-16 tokens" tuning)

For decode/verify-shaped MoE kernels that must handle both very small token
counts (speculative-decode verify, typically 2-4 tokens, occasionally up to
~8) and large token counts (AR-prefill chunking, up to thousands), use a
**different rows-per-thread (RPT) tiling for each regime**:

- **Low M (e.g. M<=8)**: increase RPT (fold more output rows per thread) —
  at low M there isn't enough parallelism from the token dimension alone to
  saturate the EU array, so making each thread do more work (fewer, "fatter"
  threads) measurably improves bandwidth utilization (a documented production
  case: 73.5% vs 65% BW utilization from choosing a larger RPT specifically
  for the low-M regime).
- **High M (e.g. M>8)**: decrease RPT back down — once the token dimension
  alone supplies enough parallelism, a smaller RPT (matching whatever the
  pre-existing untiled kernel used) keeps occupancy from the natural thread
  count.

**Verify the RPT choice against realistic traffic, not just a synthetic
microbenchmark.** A wide-load RPT variant that won on a small synthetic expert
pool measurably *lost* on the realistic verify-shaped workload (moderate M,
many mostly-cold/distinct experts) because the realistic case is genuinely
bandwidth-bound on true DRAM traffic, where narrow loads win — a synthetic
benchmark with a small, cache-friendly expert pool can hide this. When
sweeping RPT/tile-size candidates for a decode-mode MoE kernel, include a
realistic-shape benchmark (large, mostly-distinct expert set) in the sweep,
not only a small synthetic one.

---

## 3. SLM-reduction vs flat-RPT-no-barrier — pick per format, verify don't assume

Two distinct low-level reduction strategies coexist for MoE GEMV
down-projection/gate-up kernels across quant formats:

- **K-split + SLM reduce** (see `cross-arch-hw-optimization-patterns` section 4.3):
  split the K-dimension across `K_SPLIT` cooperating threads, each stores its
  partial to SLM, one thread reduces. Wins when a single-thread-per-row kernel
  can't generate enough total threads to fill the EU array on its own.
- **Flat RPT, no SLM/barrier**: each thread just owns `RPT` disjoint output
  rows and loops over them with no cross-thread communication at all. This is
  simpler and was the **deliberate choice** for at least one quant format's
  batched MoE path after an earlier SLM+K_SPLIT attempt for that same format
  hit a real SLM-sizing/race bug — the team accepted a smaller theoretical
  speedup in exchange for eliminating the race-bug risk class entirely.

Don't assume SLM+K_SPLIT is strictly better because it "does more parallelism
work" — for a given quant format and shape, sweep both, and factor in that
SLM+barrier introduces a real correctness-risk class (sizing bugs, race
conditions) that flat-RPT does not.

**Row-tiling (ILP via shared-input-reuse across output rows) is workload-
shape dependent — verify per shape.** Two directly conflicting production
findings for structurally similar kernels: for one model's fused gate/up
projection, adding 4-row ILP tiling (reusing one loaded activation across 4
output rows) gave a measurable bandwidth win. For a different quant format's
gate/up kernel, the same style of row-tiling measured **no improvement at
all**, because for that shape the activation vector is already tiny relative
to the weight volume being read — sharing it across more rows has nothing
left to amortize. Always check whether the kernel is bound by weight-read
volume or by something else before adding row-tiling; it is not a free win.

**Static-assert format-incompatible configurations at compile time, not
silently truncate.** One production kernel found that its default `K_SPLIT=2`
would silently truncate a K-block for a model whose per-row block count is
prime (not evenly divisible by 2) — fixed with a compile-time
`static_assert` rejecting that config for that shape, rather than allowing a
silent correctness bug. When adding a new K_SPLIT/tiling parameter, check for
non-power-of-two or otherwise "doesn't evenly divide" shape parameters and
guard against them explicitly.

---

## 4. Expert-output accumulation: atomic vs atomicless scatter-add

After per-(token, active-expert) contributions are computed, they must be
summed back into a per-token output (each of the `topk` active experts for a
token contributes a weighted partial). Two implementations:

- **Atomic scatter-add**: each contributing (token, expert) thread does an
  atomic `fetch_add` into the shared per-token output — simple, but every
  destination element is touched by `n_used` racing threads.
- **Atomicless gather via inverse permutation**: precompute (host-side) an
  inverse permutation mapping each `(token, output-column)` destination to the
  list of `n_used` source rows that must sum into it; the device kernel then
  has each destination owned by exactly **one** thread, which reads all
  `n_used` of its own contributions and does one plain (non-atomic) store. No
  race, because no destination is written by more than one thread.

The atomicless form is a direct, generalizable "scatter → gather
reformulation to eliminate atomics" pattern applicable to any accumulate-style
MoE (or general segmented-reduction) output step, not specific to one
quantization format — prefer it over an atomic scatter whenever the
destination→source mapping can be precomputed.

---

## 5. Small-m decode MoE: split the time into fixed + per-expert before tuning

For multi-row decode/verify MoE (m = 2..8 rows, the union of routed experts per layer as the work
list), sweep the number of distinct experts U in a standalone bench with real routing and fit
`time = fixed + U × marginal`. Compare the marginal bytes/time with the card's read roofline.

Measured on B70 (Qwen4-35B-A3B, m = 5, ~22 experts per layer, 2026-12-22):

| kernel | fit | marginal BW |
|---|---|---|
| IQ4_XS gate/up | 22 us + 2.34 us/expert | 476 GB/s |
| same, all compute removed | 7.7 us + 1.94 us/expert | 574 GB/s |
| IQ4_XS down | 15 us + 1.03 us/expert | ~700 GB/s (LLC help) |

- When the marginal cost is already near roofline, the loss is the **fixed cost per launch**
  (ramp, first-wave load latency without compute overlap, barriers, tail). Micro-tuning the inner
  loop does not move it: on that kernel 8 forms (cheaper LUT decode, SIMD32 gathers, 2D block loads,
  cross-WG prefetch, half-block threads, persistent WGs) all failed to beat the baseline.
- Levers that target the fixed cost: skip empty work-groups (publish the expert list from the
  router kernel; ~47% of WGs were empty), batch the router's serialized weight loads, block-load
  the small scale arrays instead of 16-address gathers (L2 was 62% send-queue stall on them), fewer
  launches per MoE block, overlapping the ramp with the neighbouring kernel. Together these took a
  Q4_K block from 105.2 to 99.15 us (bit-identical).
- Fusing the combine into the down kernel cost **+11..14 us** there (the publish fence/evict), and
  inter-WG spin waits in a fused down + combine have caused hangs before. If you fuse, use a
  last-arriver ticket (atomic counter, the last WG does the combine), not a spin.
- IQ4_XS on XMX does not help when the decode is lookup-bound (m = 7, real routing, B70,
  2026-12-23): L2 gate/up 95.2 -> 99.1 µs although ALU0 instructions halved; the kernel was bound by
  the SLM codebook lookups (30.4M byte lookups in 89 µs ≈ 341 G lookups/s, the rate measured in
  `gemv-mx-quant/mxfp4`), not by FMA. Count lookups per second before moving such a kernel to DPAS.
- At **prefill** m (4096) a last-arriver down + combine was bitwise but slower (+540..640 µs vs a
  575 µs separate combine): the rows had left L3 before the last arriver summed them
  (`moe-kernels/moe-prefill-gguf-grouped/references/long-prompt-round-2.md` §3).
- Get the real baseline first: event-profiled engine timings showed this block at ~55% of
  roofline; the standalone bench showed 72%
  (`kernel_basic_skills/hw-profile-and-asm-analysis/references/serving-step-measurement-traps.md`).

## Cross-references

- `moe-kernels` — routing (sigmoid/top-K), the W4A16 decode/prefill dispatch
  stack, and vLLM integration this skill's patterns slot into.
- `quantized-gemm-gemv-patterns` — the weight-stationary SLM dequant pattern
  used by MoE grouped-GEMM prefill kernels (same mechanism, applied per-expert
  here instead of per-single-weight-matrix).
- `cross-arch-hw-optimization-patterns` sections 1c, 4, 6 — the general 2D
  dispatch, SLM-role taxonomy, and adaptive-occupancy patterns this skill's
  MoE-specific tuning builds on.
