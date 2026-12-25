---
name: cross-arch-hw-optimization-patterns
description: >
  Cross-cutting, architecture-tagged (Xe2/Xe3/common) GPU kernel optimization
  patterns mined from production SYCL-ESIMD kernels (SDP decode/prefill/
  cascade, quantized GEMM/GEMV, MoE, KV-cache compression). Use this skill for
  dispatch-pattern design, memory-access choreography, instruction ordering,
  prefetch/fence usage, SLM-as-lookup-table vs SLM-as-reduction-scratchpad vs
  SLM-as-weight-cache, reduction splitting, and thread/EU occupancy tuning —
  whenever design_agent needs a menu of proven cross-kernel-family techniques
  rather than a single kernel-type-specific recipe. Read alongside the relevant
  kernel_specific_skills file (SDP/GEMM/GEMV/MoE) for the concrete application.
  design_agent and impl_agent both read this; it is basic/foundational knowledge,
  not toolchain mechanics. Applies to both Xe2 and Xe3; per-platform hardware
  numbers come from the resolved skills/HW/<platform>/SKILL.md.
---

# Cross-Architecture Hardware Optimization Patterns 

Internal platform notes: see `an internal-only file`.

This skill catalogs optimization patterns that recur across multiple, otherwise
unrelated kernel families in production SYCL-ESIMD codebases — dispatch
shape, memory-access choreography, SLM usage, reduction splitting, and occupancy
tuning. Each pattern is tagged **Xe2**, **Xe3**, or **common** based on what the
mining pass found; in practice almost everything below is **common**, and the
production codebase validates the same binaries against both Arc B390
(Xe2/BMG) and PTL (Xe3) rather than branching kernels per generation via
`#ifdef`. Where a pattern IS generation-specific, it is called out explicitly.

For kernel-family-specific application of these patterns, see:
- **sdp-paged-decode-prefill-cascade** (attention/SDP)
- **quantized-gemm-gemv-patterns** (GGUF quantized GEMM/GEMV)
- **moe-hybrid-decode-patterns** (MoE)
- **intel-esimd-fuse**'s "KV-cache compression fusion" section (TurboQuant/OSCAR)

---

## 1. Dispatch patterns

### 1a. Dispatch ladders (common — the standard idiom for variable tile shapes)

Because ESIMD/SYCL kernels are templated on compile-time tile-shape constants
(QLEN, head count, chunk size, M-sub-tile count...), production kernels enumerate
every viable `(shape-parameter)` combination as a distinct template instantiation
and dispatch at runtime via a macro-generated `if`/switch chain — e.g.
`DISPATCH_LGRF_PAGED(QLEN, qhpt, sp_blk, chunk_size) in the production paged decode kernels,
with hundreds of instantiations. **Explain dispatch-table gaps in terms of
register pressure**, not just "not implemented yet": some (QLEN, qhpt)
combinations are deliberately excluded because the fused kernel already carries
a fully-unrolled unpack + a fully-unrolled transform + `qhpt×HD` live output
registers, and adding more shapes there hits an IGC VISA register-allocation
cliff.

### 1b. Chunk-driven grouped dispatch with over-provisioned grid + early exit (common)

For MoE-style variable-per-group work (variable tokens per expert, variable KV
length per session), launch a grid sized for the worst case
(`MAX_M_PER_CHUNK`/`MAX_M_TILES`), then have each work item early-exit
(`if (m_tile_start >= nt) return;`) if its slice is out of range for this
group's actual size. This avoids a second, ragged kernel launch per group while
keeping per-work-item logic simple. production grouped-GEMM kernels collapsed what
would otherwise be one launch per (expert × projection) — thousands of launches
per model forward pass — into one launch per projection.

### 1c. 2D (token × row) dispatch for cross-work-item cache sharing (common)

When multiple independent "rows" of work (tokens, or expert-projection rows) can
share an upstream read (e.g. multiple tokens routed to the same expert, or
multiple output rows of the same GEMV), dispatch a flat 2D grid over
`(row_group, output_row)` rather than looping serially per row inside one work
item. Work items that land on the same subslice and reference the same
upstream data (e.g. the same expert's weight pages) benefit from L3 sharing —
this is the actual mechanism that makes batching low-token-count MoE experts
together improve occupancy, not any special "hybrid" kernel logic.

### 1d'. On-device histogram + parallel-scan + scatter for routing (common)

Replacing a CPU-side round-trip that buckets tokens by routing decision (e.g.
MoE expert assignment) with a fully on-device sequence — per-bucket
histogram, a Hillis-Steele parallel prefix scan over bucket counts to derive
offsets, then a scatter of each token into its bucket's offset-addressed
slot — eliminates a device→host→device synchronization round-trip entirely.
Generalizes beyond MoE to any "sort/bucket small routing keys, then group the
associated payload contiguously" step that would otherwise force a host
round-trip.

### 1d. Piggyback "extra thread" for a small dependent scalar (common)

If a kernel already computes N rows of real work, and a downstream stage needs
one small scalar derived from the same input (e.g. a shared-expert gate
sigmoid), dispatch `N+1` work items instead of a second kernel launch — the
`N`-th item does the real per-row work, the `+1`-th item computes the small
scalar. Saves a launch (~microseconds) and a redundant re-read of the input.

---

## 2. Memory access patterns

### 2a. Hoist/cache repeated indirect lookups out of the hot loop (common)

Any per-iteration dependent lookup (paged block-table `block_table[page]`,
per-row expert-index resolution) should be resolved **once** per coarser scope
(once per page-crossing, once per row-group) and kept in a small fixed register
window, not re-derived every inner iteration. A rolling 2-register
`(cur_blk_id, next_blk_id)` window advanced only on page-boundary crossing keeps
per-token overhead constant regardless of chunk/page-size ratio; a naive
per-token `block_table[]` dereference measurably stalls the load pipeline
(quantified in production: 1.18-1.26x slowdown from the naive form) and a
full-window array cache can itself GRF-spill if sized too large — prefer the
minimal rolling window over a larger cache array.

**Resolve the lookup on-device, not via a host round-trip.** A related but
distinct win: resolving a paged-KV `block_table` lookup *inside* the kernel
(rather than requiring the host to synchronize, read the table, and pass
resolved pointers before launch) avoids a host-device sync point entirely —
documented as avoiding roughly an 8% decode-throughput cost from that
round-trip alone, separate from the in-loop hoisting technique above.

### 2b. Hardware 2D/VNNI loads are a real win but a correctness minefield (common)

`lsc_load_2d`/hardware-VNNI block loads cut per-tile load instruction count by
roughly an order of magnitude vs. scalar gather + manual VNNI repack, but two
independent, real production correctness bugs came from getting the load's
operand transpose/axis order wrong. Critically, a wrong-axis 2D-VNNI load's
numerical error can **average out over a long reduction** (masking the bug on
a long shared-prefix read) while **not averaging out on a short read** (a
per-session tail) — meaning a bug can ship silently if only tested against the
long-context case. Treat any new 2D-VNNI load as requiring a dedicated
bisect-with-selfcheck test (compare against a scalar/gather reference on both a
long and a short input shape) before trusting it, not just "enable and it
compiles."

### 2c. SOA layouts that give VNNI packing "for free" (common)

If activations/weights can be laid out SOA (struct-of-arrays) such that
gathering a lane already produces the VNNI-required interleave (adjacent
element pairs already contiguous in the gather stride), a hardware gather can
feed DPAS directly with zero repack instructions — contrast with an AOS/packed
layout that needs a manual scalar VNNI-pack loop (nested unrolled loops writing
individual lanes) before every DPAS call. When you control the host-side buffer
layout, prefer designing it to be gather-native for VNNI over paying a
per-tile repack cost.

### 2d'. Scalar sub-dword gather/scatter inside a serial hot loop is catastrophically slow, not just "a bit slower" (common)

Narrower dtype does not automatically mean faster: scalar sub-dword (2-byte)
gather/scatter issued every step of a serial per-token recurrence doesn't
coalesce the way a wider op does, and in a serial loop there's no overlap to
hide it behind. **Fix**: batch the whole per-thread vector into one coalesced
`block_load`/`block_store`, doing any narrow-type packing (e.g. f32→bf16
round-to-nearest-even) by hand with bit manipulation rather than relying on an
implicit per-element narrow-type cast. Treat any scalar sub-dword
gather/scatter inside a hot serial loop as a candidate for this rewrite before
accepting its cost as inherent to the narrower dtype.

- *Measured example (Xe2-BMG, a GDN state read/write)*: the naive form
  measured a **3.27x kernel slowdown** vs. the f32 equivalent; the
  block_load/block_store rewrite measured 2.35x recovery (3.27x → 1.38x
  overhead vs. f32). These are platform-specific figures — re-measure on the
  resolved platform (`skills/HW/<platform>/SKILL.md`).

### 2e. Bit-mask gather + merge for structured/grammar-constrained output (common)

For applying a large sparse allow/deny bitmask to a vocab-sized logit vector
(grammar-constrained decoding, structured-output token masking), gather the
mask in fixed-width aligned chunks (e.g. 64 bits/EPT at a time) and merge into
the logit vector via a predicated `merge()`/select rather than a per-element
branch — with a scalar tail-loop fallback for any remainder that doesn't fill
a full aligned chunk. This is a low-optimization-content, mechanically simple
pattern (the production token-bitmask kernel has little further tuning history)
but the aligned-chunk-gather-then-merge shape generalizes to any
large-bitmask-onto-a-vector masking op.

### 2d. Store-path hardware bugs are real — keep a documented workaround (common)

When a hardware-intrinsic store misbehaves (wrong output, crash, or a
suspicious VISA/compiler diagnostic), check for a plain-store fallback via an
explicit transpose before assuming the algorithm is wrong.

- *Per-platform note (found on Xe3-PTL)*: a specific `lsc_scatter` shape hit a
  VISA codegen bug on PTL; the production fix was a plain `block_store` after
  an in-register transpose instead of a scatter store. The same workaround
  shape applies wherever a store path misbehaves.

---

## 3. Load/compute/store choreography, instruction ordering, prefetch, fence

### 3a. Software-pipelined prefetch, tuned prefetch depth (common)

Explicit `lsc_prefetch` for the *next* iteration's data, issued before the
*current* iteration's compute, overlaps prefetch latency with reduce/softmax
work. Prefetch depth (`DIST`) is a real tunable with a measured sweet spot, not
"more is always better" — a production run found `DIST=2` regressed at large context
because its L2 footprint caused eviction, while `DIST=1` only marginally
underperformed at small context. Always sweep prefetch depth against at least
two context-length regimes before picking one.

### 3b. Hoist the rare branch out of the hot per-token loop (common)

Restructure a per-token loop that contains a rare, expensive branch (page
rollover, block-table re-lookup) into an outer loop over the *coarse* boundary
and an inner loop over the common case, so the rare branch fires only
`ceil(N/boundary_size)` times instead of `N` times.

### 3c. Fold an orthogonal transform onto the smaller operand (common,
algorithmically general — not just for KV compression)

If a per-token/per-key operation applies an **orthogonal** transform R (a
Hadamard/Walsh transform, or a learned orthogonal rotation matrix) before a dot
product — `⟨q, R·k⟩` — the identity `⟨q, R·k⟩ = ⟨R^T·q, k⟩` lets you apply R
**once**, to the smaller/less-frequently-read operand (typically the query,
read once per launch), instead of applying its inverse to every large/
frequently-read operand (every key, read once per token). This is the single
biggest lever for fusing a compression/rotation step directly into a downstream
reduction without paying its cost per-element of the large operand. Before
committing to such a fusion, measure what fraction of the *unfused* pipeline's
time the transform actually costs (measured 3-7% at prefill vs 96-98%
at decode-verify for the same op) — fusing pays off only where the transform
is a large fraction of total time; it can lose badly in a regime (e.g. large
seq_q prefill with matrix-engine matmul available) where the un-fused op
already runs fast on dedicated hardware and the fused scalar path can't match
it.

### 3d. fp32 reduction/multiply order is a correctness constraint when feeding
an argmax-sensitive consumer (common)

Reordering when a scale multiply happens relative to an accumulation (pre-scale
vs post-scale) changes floating-point rounding by roughly 1 ULP — usually
irrelevant, but if the result feeds a downstream **argmax** decision consumed
across many steps (e.g. speculative-decode accept/reject, or greedy sampling
compared against a reference), that 1-ULP difference can flip the decision and
compound. When rewriting or fusing a kernel, replicate the *exact* operation
order of whatever reference kernel your output must match bit-for-bit-adjacent
behavior with — don't assume "mathematically equivalent" implies "safe to
reorder" once an argmax-sensitive consumer is downstream.

### 3e. Fence/barrier usage (common)

Across every file mined, only `barrier()` (workgroup barrier, for SLM
visibility) was used — no additional explicit memory fence beyond that.
Barriers are needed: (1) after a cooperative SLM write, before any thread reads
back what other threads wrote; (2) before overwriting an SLM region that other
threads may still be draining from the previous iteration (a "fill" barrier and
a separate "drain" barrier, one per direction, per K-block in
weight-stationary designs — see `quantized-gemm-gemv-patterns`).

---

## 4–7. SLM Roles, Reduction Splitting, Occupancy & Shape-Array Guardrails

Detailed guidance for Sections 4–7 is in [`references/slm-reduction-and-occupancy.md`](references/slm-reduction-and-occupancy.md):

- **§ 4. SLM usage (four distinct roles)**: (1) LUT via `slm_gather`, (2) weight-stationary shared cache, (3) cross-thread reduction scratchpad, (4) transpose/reshape staging buffer — plus ordered byte-budget planning and register-only sub-group shuffle alternatives.
- **§ 5. Reduction splitting**: two-phase flash-decoding split-K, SLM `K_SPLIT`, skip-self SLM reduce, per-thread long-run streaming reduction, and output-slot amortization up to the GRF cliff.
- **§ 6. Thread/EU occupancy tuning**: doubleGRF/LGRF tradeoff, adaptive tiling by token/row count, per-shape occupancy ceilings, and workload-dependent row/ILP reuse.
- **§ 7. Fixed-size register arrays**: mandatory design check against shape-constant doubling across models.

---

## Cross-references

- `dpas-operand-patterns`, `hw-profile-and-asm-analysis` — DPAS operand mechanics
  and how to read verify_agent's hw_profile/asm summary to spot which of the
  patterns above is actually the missing piece for a given regressed/plateaued
  node.
- `esimd-lsc-slm`, `esimd-lsc-2d-gather-scatter` — the underlying LSC/SLM API
  surface these patterns are built from.

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
