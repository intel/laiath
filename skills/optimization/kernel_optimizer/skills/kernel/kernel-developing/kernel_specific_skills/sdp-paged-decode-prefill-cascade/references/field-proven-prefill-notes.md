# Field-Proven Notes — Paged GQA Prefill on B70 (oneAPI 2026.1)

Extracted from `SKILL.md` for `sdp-paged-decode-prefill-cascade`.

## Field-proven notes (B70 + oneAPI 2026.1, 2026-08-18 — paged GQA PREFILL)

The paged-KV rules in `SKILL.md` are mostly decode-oriented; prefill
bring-up on page_size=64, hd=128, GQA 32:8 added these verified facts:

- **Paged prefill needs NO new access pattern**: a paged KV cache is a
  contiguous array of 64-token pages, so the same 2D/gather loads work with
  only the BASE address changed — fold `phys_page*PS*KV_TOK_B` (from the
  block_table) into the pointer, keep pitch/width/height/x/y identical.
  Bitwise-verified on scrambled block_tables. Pre-gathering K/V into
  logical order is unnecessary for correctness.
- **The sample kernel `flash.attn.b.mha128.gqa.precomputed.h` is
  contiguous-KV only** (zero block_table references). To use it for paged
  input either pre-gather, or graft a per-page base hop onto its structure.
  Its `normAlpha` input is a per-head 128-float array applied to the scores
  (NOT a scalar scale) — feed the pipeline's actual attn_scale per element.
  Its 2D x-coordinates use the element-unit convention (see
  `kernel_basic_skills/xe2-dpas-patterns` field notes).
- **Boundary-tile mask**: for causal prefill with 16-token tiles over
  64-token pages, the causal cutoff usually lands mid-page. Mask the walk's
  LAST tile always; never leave a full page unmasked wholesale.
- **Reference-scale gotcha — MANDATORY correctness-check shape**: eager
  references built with a chunked softmax + fp16 output are only
  comparable to fp16-IO kernels at abs ~1e-3. **Never gate correctness on
  raw `max_rel` alone** — a kernel can be numerically perfect (max_abs at
  the fp16-ULP floor, ~0.001-0.002) and still show `max_rel` in the
  billions from near-zero reference entries (`ref≈-0.0000`, any nonzero
  `got` divides to a huge relative error). Always report BOTH `max_abs`
  and a `max_rel` computed only over `|ref| > 0.05` (or similar), and
  treat a "WRONG" verdict from unfiltered `max_rel` as inconclusive until
  you've checked `max_abs` against the fp16-ULP floor for the output's
  magnitude range. Measured example: max_abs=0.001953 (1 ULP) but
  unfiltered max_rel=1.7e26 on a numerically-correct kernel.
- **Causal SDP FLOP formula — check this before quoting any %-of-floor**:
  `flops = 4 * B * Sq * Hq * L_eff * HD * causal_frac` (QK^T matmul +
  PV matmul, each `2*Sq*L_eff*HD`, hence the `4`, not `2`) `* causal_frac`
  where `causal_frac = 0.5` for the square `Sq==L_eff` case. Dropping the
  factor of 4 down to 2 (forgetting PV is a SECOND matmul, not free)
  silently halves the computed floor and DOUBLES the reported roofline
  percentage of a real measurement — caught this session after a first
  pass reported "24.7% of floor" that should have read "49.3%". See
  `roofline/SKILL.md`'s causal-masking note for the sibling bug this
  same session found in `workflow/tools/roofline_calc.py` itself (the
  *tool* had the identical missing-causal-halving bug, independently, in
  its `ATTENTION_DECODE_OP_KINDS` FLOP model).

**CORRECTION (2026-08-18 evening, measured):** the sample
`flash.attn.b.mha128.gqa.precomputed.h` is NOT a drop-in for 32K q_len
GQA-8 prefill. Its launch contract (`grid {groupH, groupV*16}`, `local {1,16}`
per the kernel's own comment) encodes **q-coverage = 16*headQ = 512 queries**
and `groupV` = kv-head count — the stock wrapper's `(q_len+255)/256` formula
only equals the kv-head count at q_len=512/headKv=2 (its validated config).
Launched per its own contract on the 32:8 op it covers q 0..511 and is
wrong there because its thread shape is hard-wired to groupSize=16 (its
validated headKv=2): "16 heads per thread" = one GQA group only when
headKv=2, and `vCoordX = kvHeadIdx*128 + hhv*32` (64 B) matches the 2-head
row chunking, covering half the dims on 8-head rows.
(**Retraction**: the earlier note that this was "still 99.7% wrong with
IS_CAUSAL=false, proving a second/structural defect independent of causal"
was itself contaminated — the non-causal probe host-prescaled Q by
1/sqrt(128) in ADDITION to the kernel's own self-scaling
(`attnScoreMul = 1/sqrt(128)*log2e`), i.e. it fed the softmax scores
divided by 128 instead of by sqrt(128), collapsing softmax toward uniform
and manufacturing a "wrong" verdict independent of the real mapping bug.
The groupSize=16 mapping defect above is real and sufficient on its own;
just don't cite the non-causal q=0 numbers as separate evidence.)
Treat the sample as a STRUCTURE reference (prefetch, SLM V-staging,
fp16-acc PV = ~2x XMX rate), not a usable kernel for this op.

**RESOLVED (2026-08-18 night): built a correct, faster GQA-general kernel.**
See `sdp-kernels/references/thread-tile-patterns.md` for the full,
canonical writeup of this (Pattern A vs Pattern B, decision rule,
validated numbers) — summary here: root cause of the "16 heads per
thread" trap is that it's the WRONG axis to put in the 16-wide thread
tile for arbitrary GQA ratios. The fix is to transpose the thread shape —
put **16 CONSECUTIVE QUERIES** in the tile instead of 16 heads, one KV
head per workgroup (`kvHeadIdx = qHeadIdx / groupSize`). This shape is
exactly `flash.attn.b.mha128.h` (Pattern B in the sdp-kernels skill;
ships at headQ==headKv, NOT structurally GQA-limited) generalized with
one extra division — and it works for ANY headQ/headKv ratio because the
per-thread softmax/DPAS tile layout is IDENTICAL either way (same
`kk*128+m*16` tile-address math); only the *meaning* of the 16 lanes
changes (queries vs
heads), so the causal-masking code ports verbatim — just feed it
per-query boundaries (16 distinct values: `history+qpos+lane`) instead of
per-head-same-query boundaries (16 identical values).
Built and validated on real 32:8, hd=128, 32K/32K causal contiguous
(non-paged) data: **max_abs=0.001953 (1 fp16 ULP), 0% bad at |ref|>0.1**
— passes this skill's own SDP threshold (`max(0.1,0.088*1.5)=0.132`) by
67x. **86.2 ms/call.** No GRF spill.

**Roofline gotcha (caught and fixed the same session)**: my first
roofline calc used `causal_flop = Q*KV*headQ*HD*2.0*0.5`, missing the
QK-matmul + PV-matmul doubling (each is its own `2*Q*KV*HD`, total `4x`,
not `2x`) — this silently HALVED the computed FLOPs and made the kernel
look 2x worse than it is (a wrongly-reported "24.7% of floor" that should
have read **49.3%**). Lesson: when a kernel's own% looks suspiciously low
right after a fresh flop-formula change, re-derive the formula from the
two matmuls explicitly before trusting the number.

**Fair same-box comparison** (measured together, same B70 + oneAPI 2026.1,
same flat-135-TFLOPS-peak formula as `sdp-kernels/assets/
sdp_perf_all.cpp` Section 3, so the percentages are apples-to-apples):
| Kernel | Shape | Causal 32Kx32K | Roofline% (flat 135TF) |
|---|---|---|---|
| `flash.attn.b.mha128.gqa.precomputed.h` (native) | 32:2, groupSize=16 | 80.89 ms | **80.9%** |
| This new transposed kernel | 32:8, groupSize=4 | 86.40 ms | **75.4%** |

So the new kernel is NOT far off the native sample's efficiency — only
~5.5 points lower, not the "much lower" impression the buggy number gave.
**Perf ceiling identified**: the remaining gap is BANDWIDTH, not compute
— at groupSize=4, each of the 4 Q-head workgroups sharing a kv-head
re-reads that kv-head's K/V independently (no sharing across workgroups),
~4x redundant KV traffic (~34 GB total, ~66 ms at 520 GB/s peak — close to
the measured 86.4 ms, i.e. this kernel is close to ITS OWN memory
roofline already). This is the SAME 93.75%-waste problem documented in
`infllmv2-sparse-attention/prefill-sparse-sdp/references/
gqa-optimization.md` for sparse prefill, just less severe here
(groupSize=4 vs groupSize=16 there). **Next lever**: batch `groupSize`
heads into each workgroup/thread (16 queries x groupSize heads in
registers) so the K/V load is shared across the group — same fix
principle as the "16 heads per thread" kernel used, just bounded to the
real groupSize instead of hard-coded to 16. Not yet implemented; register
pressure (headQ tile grows by groupSize) needs checking against doubleGRF
budget before attempting.

**Paged variant built and validated (`gqa_transposed_paged.h`)**: added
`page_size=64` paging (== the KV tile size, so every loop iteration maps
to exactly one whole page, never crossing a page boundary) by replacing
the contiguous kernel's THREE running `+=64` Y-coordinate accumulators
(K, V, K-prefetch) with a `pageY(logical_block) = block_table[logical_block]
* 64` lookup — nothing else changes (pitch/width/height/X untouched, same
base-address-only rule proven earlier this session). The one subtlety:
V and K-prefetch are pipelined ONE BLOCK AHEAD of K (V for logical block
`b` is loaded during iteration `b-1`, matching the contiguous kernel's
pre-loop-then-advance pattern) — so their `pageY` calls must use
`clampBlk(loopIdx+1)`/`clampBlk(loopIdx+2)`, not `loopIdx` directly; get
this indexing wrong and it's a silent one-block-stale bug, not a crash.
**Result: numerically IDENTICAL to the non-paged kernel** (max_abs=0.001953,
same worst index) and **performance-identical** (86.29 ms vs 86.2-86.4 ms,
75.5% vs 75.4% flat-135TF roofline) — paging truly costs nothing here,
confirming the base-address-only rule end to end on a real production-shape
kernel (not just the earlier micro-probes).

## Observation: GQA group 8 on the group-16 paged prefill kernel (Xe2, 2026-12)

Observed once (one kernel, one model: MiniCPM5-2B, hd 128, 16 q / 2 kv heads = GQA group 8, page 64,
bf16 KV), measured on an Arc Pro B65 dGPU and a PTL iGPU; unconfirmed on other shapes.

- Starting point: the production kernel launched one work group per (q block, q head), so each KV
  head's K/V was reloaded 8x; 26-31% of XMX peak. The older kernel that shares K/V across the GQA
  heads of a KV head (`nd_range {ceil(seq_q/16), n_kv_heads*16}`, local `{1,16}`) was built for
  group 16 and its host guard returned -1 for group 8.
- Change: template the shared-K/V kernel on G in {8, 16}. G=8: each thread handles 2 queries x 8
  heads (16 DPAS lanes = query-in-pair x head), 16 threads per work group cover 32 queries,
  `nd_range {ceil(seq_q/32), n_kv_heads*16}`; same SLM and barrier structure; a per-lane causal limit
  vector and a masked epilogue for the second query. G=16 output stayed bit-identical (7 shapes).
- Causal skip bound: the scalar mask-skip bound must be the first (minimum) query limit of the
  pair; using the maximum failed 7 cases on diagonal blocks.
- Accuracy vs speed (B65, 4096 q / 8192 kv / 4096 offset): fp16 P x V accumulation 3,568 us
  (58.8% of XMX peak, 1.9x faster than the per-q-head kernel) but 3x the error of the old kernel
  against a CPU f32 oracle (6.6e-3 vs 2.0e-3 max abs) and it flipped near-tie greedy tokens;
  f32 accumulation 4,682 us (44.8%), 1.2e-5 against the oracle, 0.695x of the old kernel's time.
  Skipping the rescale when no row max moved was tried and lost (spill 1536 -> 2048 B, slower).
- End to end (prefill of 8145 tokens at chunk 4096): +9.9% on the B65, +12.5% on the PTL iGPU.
- Lesson for KO: check whether an existing kernel is excluded only by a host guard before designing
  a new one (`optimization-strategy` "Reuse first"); validate a reduced-precision accumulator
  against an f32 oracle, not only against the production kernel.
