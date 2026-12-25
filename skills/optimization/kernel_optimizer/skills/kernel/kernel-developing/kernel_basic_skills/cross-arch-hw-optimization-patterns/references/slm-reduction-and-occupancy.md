# Cross-Architecture Optimization Patterns — SLM Roles, Reduction Splitting & Occupancy

Extracted from [`../SKILL.md`](../SKILL.md) (§§ 4–7). Read alongside §§ 1–3 in `SKILL.md`.

## 4. SLM usage — four distinct roles, don't conflate them

Mining across the whole codebase found four distinct SLM usage
patterns; a given kernel typically needs only one:

1. **Lookup table (scatter/gather-by-index)**: a small centroid/scale table
   (e.g. 8 dequantization centroids) is published to SLM once per workgroup,
   then read per-element via `slm_gather` indexed by an unpacked bit-field —
   this is the literal "SLM as LUT" pattern the task asked about, seen in
   fused quantized-KV-cache attention (see `intel-esimd-fuse`).
2. **Weight-stationary shared cache**: a subset of threads in the workgroup
   cooperatively dequantize/load one shared weight tile into SLM once, `barrier()`,
   then *every* thread in the workgroup reuses that same tile for its own
   DPAS/dot-product calls, `barrier()` again before the tile is overwritten
   for the next K-block. This converts an O(M·N·K) redundant-dequant cost into
   O(N·K) (see `quantized-gemm-gemv-patterns`).
3. **Cross-thread partial-sum reduction scratchpad**: each of `K_SPLIT`
   cooperating threads computes a partial dot-product/online-softmax result
   and stores it to its own SLM slot; `barrier()`; a single designated thread
   (or all of them, for a merge) reads back all `K_SPLIT` partials and
   combines them. This is "reduction splitting" (section 5) implemented via
   SLM rather than sub-group shuffle.
4. **Transpose/reshape staging buffer**: stage a tile through SLM purely to
   convert a strided/uncoalesced access pattern into a coalesced one (e.g.
   sequence-major ↔ channel-major layout conversion via a write-then-gather
   round trip) — no reduction, no lookup-by-index, no cross-K-block weight
   reuse involved. Seen in GDN/linear-attention transpose helpers
   (`esimd_transpose_seq_chfirst_{bf16,f32}`, see
   `gla-gdn-linear-attention`'s "Production GDN Additions" section). Its sizing
   tradeoff is a footprint-vs-occupancy question distinct from role 3's
   fanout question: halving this tile's SLM footprint (staging as a narrower
   native type instead of a wider intermediate) directly buys more concurrent
   per-XeCore occupancy, measured as a 2x occupancy gain from a 16KB→8KB
   tile-size cut in one production case.

**When a kernel combines several SLM roles, lay the buffer out as an ordered
budget**: reduction slots first (only when the split needs them), then LUT
tables, then cooperative publish slots — sum the bytes per role BEFORE
choosing the split factor, because the budget math (not intuition) is what
says a deeper split doesn't fit. The cooperative publish role (2) is cheap
specifically because the workgroup is small: a barrier among 4 threads per
token costs far less than the 3x dequant work it eliminates — keep the WG
tiny when you use it (see `quantized-kv-fused-sdp` §1.0 for the full layout
worked example).

**When SLM is not needed at all**: a reduction split that fits within one
sub-group can use a register-only butterfly/XOR-shuffle (`permute_group_by_xor`)
instead of any SLM+barrier — cheaper, since sub-group shuffles need no barrier.
Reserve SLM-based reduction for splits that cross sub-group/workgroup
boundaries. Also: a documented negative result exists where SLM+K_SPLIT
reduction was *tried and abandoned* for one MoE kernel family after a real SLM
sizing/race bug, in favor of a simpler flat single-thread-per-row loop with no
barrier at all — SLM reduction is not free, and the simpler alternative is
sometimes the right call once correctness risk is weighed against the modest
BW gain.

---

## 5. Reduction splitting

Splitting a reduction (K-dimension dot product, or a KV-direction online-softmax
merge) across multiple cooperating threads is the most repeated
performance-recovery pattern in the whole codebase, appearing in three forms:

- **Two-phase flash-decoding split-K**: phase 1 launches one work item per
  (output-row, KV-chunk), each producing an online-softmax partial
  `(accumulator, running_max, running_sum)`; phase 2 launches one work item per
  output-row, merging all chunk partials via the standard online-softmax
  correction formula. This is how every decode-shaped kernel in this codebase
  removes the O(seq_k) per-request serial dependency.
- **SLM K_SPLIT**: see pattern 4.3 above — used for plain (non-online-softmax)
  dot-product reductions in GEMV kernels.
- **"Skip-self" SLM reduce**: when splitting one chunk further across
  `sp_blk_num_per_t` sub-threads, only the non-zero sub-thread indices stage
  their partial to SLM; sub-thread 0 keeps its own partial in registers and
  folds in the SLM-staged ones — halves the SLM footprint vs. having every
  thread (including thread 0) round-trip through SLM.
- **Per-thread long-run streaming reduction (the fourth form)**: instead of
  tiling a long reduction axis across threads with staging buffers, give each
  thread a **long contiguous segment** (hundreds to thousands of elements) that
  it walks sequentially with its accumulators **resident in registers for the
  whole run**, flushing exactly one partial at the end. No per-subtile staging,
  no per-subtile barrier — the only in-loop sync (if any) is a cooperative
  precompute publish (SLM role 2) among a small workgroup. This is the
  skeleton behind the fused quantized-KV decode kernel family (worked example:
  `quantized-kv-fused-sdp` §1.0) and generalizes to any long-axis fused
  reduction (quantized GEMV K-walks, sequence-axis softmax, cascade prefix
  scans). Its sibling family — axis-tiled with per-subtile SLM staging and a
  barrier pair per subtile — is legitimate too; the tie-breaker is measured:
  SLM bandwidth, `stalls.barrier_pct`, and occupancy in `hw_profile`.
- **Output-slot amortization**: hold several independent output vectors per
  thread (the "axis slots per thread" parameter — qhpt in the decode family)
  so that every per-element precompute (a dequant, a transform, an unpack) is
  amortized over that many dot products before the element leaves registers.
  The per-shape slot count is pinned by an engine dispatch table, and the
  table stops at the register cliff: doubling slots past the per-thread GRF
  budget produces a step-function regression (spill), not a smooth slowdown —
  sweep the boundary once, then pin (see §1a).

**Tuning note**: the split factor (K_SPLIT, chunk size, sub-block count) has a
real, shape-dependent sweet spot, not a monotonic "more parallelism is better"
relationship — production comments repeatedly show K_SPLIT=2 beating both
K_SPLIT=1 (not enough occupancy) and K_SPLIT=4 (barrier/SLM overhead exceeds
the marginal occupancy gain). Always treat the split factor as a swept
parameter (a `node_type: "sweep"` candidate, in this workflow's terms), not a
constant to guess once.

---

## 6. Thread/EU occupancy tuning

- **GRF mode ("doubleGRF"/"LGRF") is a register-pressure escape hatch, not a
  GPU-generation distinction.** Use it when per-thread live state (large tile
  buffers, multi-row pooled accumulators, a fused unpack+transform+accumulate
  body) exceeds the standard 128-GRF budget and would otherwise spill/fill —
  not as a default "go faster" switch. It typically *reduces* the number of
  concurrent threads a core can run (fewer, fatter threads), so it's a genuine
  tradeoff against occupancy, applied only when the alternative (spilling) is
  worse.
- **Adaptive tiling keyed on token/row count**: for decode-shaped kernels that
  must handle both very small token counts (1-16, e.g. speculative-decode
  verify) and large token counts (prefill chunks), use a *different*
  rows-per-thread or tile size for each regime — at low token counts, fold
  *more* work per thread (fewer, fatter threads) because raw parallelism from
  the token dimension alone is too small to saturate the EU array; at high
  token counts, reduce work-per-thread back down since the token dimension
  itself already supplies enough parallelism.
- **Occupancy tuning is per-shape, not universally "more occupancy is
  better."** A production case found that further increasing thread count once
  a shape was already near an architectural occupancy ceiling (~64% of
  available SIMD slots) caused a net *slowdown* because the GPU serializes the
  excess rather than gaining anything — always verify with a real
  measurement per shape, don't assume a change that increases nominal
  occupancy is a win in isolation.
- **Row/ILP tiling (shared-input reuse across output rows) is workload-shape
  dependent, not universally beneficial.** Sharing one loaded activation
  across multiple output rows (multiple weight rows dequantized/DPAS'd against
  the same input) wins when weight-read volume dominates activation-read
  volume (the common case for MoE/GEMV). It measurably buys *nothing* when
  activation size is already negligible relative to per-row weight size for
  that specific shape — verify the BW-bound-by-what regime before adding this
  tiling, don't apply it reflexively.

---

## 7. Fixed-size register arrays tied to one model's shape recur as a bug class

Any per-thread accumulator/register array sized from one model's head_dim (or
other shape constant) silently overflows once a second model with a larger
value for that constant is onboarded onto the same kernel — this recurred
independently across at least three unrelated kernel files whenever
a larger-head-dim model was added to a codebase originally sized for a
smaller one. When writing or reviewing a kernel with a fixed-size register
array derived from a shape constant, treat "what happens when this constant
doubles" as a mandatory design question, not an edge case to defer.
