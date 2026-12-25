# Two Prefill Thread-Tile Patterns — Pick By `group_size`, Not By Habit

This repo's SDP prefill assets use one of two thread-tile shapes. They
look superficially similar (both are 16-wide SIMD tiles, both use the
same DPAS call structure, both use the same `merge(FP32_MIN, mask)`
causal pattern) but encode **completely different axes into the 16
lanes**, and mixing them up produces silently wrong output, not a build
error or a crash — this is exactly the mistake that cost a full session
of debugging (2026-08-18) before it was correctly diagnosed.

## Pattern A — 1 query × 16 heads per thread

`flash.attn.b.mha128.gqa.precomputed.h`. Each of the 16 threads in
a workgroup handles ONE query position, computing scores/output for ALL
16 heads of one GQA group in registers simultaneously. The workgroup
loads K/V for its one kv-head ONCE and reuses it across all 16 grouped
Q-heads — this is the best possible KV-bandwidth amortization for GQA
(16x reduction vs loading K/V once per Q-head).

**The "16" in every tile constant in this file — Q tile size, score tile
size, causal-boundary array, output scatter — literally IS the group
size.** It is not a parameter. It only produces correct output when
`headQ / headKv == 16` exactly (validated config: headQ=32, headKv=2).

Why it silently breaks at a different ratio (e.g. headQ=32, headKv=8,
group_size=4): the kernel's head-index math (`headIdx = v * group_size`,
`kvHeadIdx = v`) assumes each workgroup's 16 Q-heads all belong to ONE kv
group. At group_size=4, workgroup `v` actually needs kv-head `v`, but
computes 16 heads `v*4 .. v*4+15` — 12 of those 16 heads belong to
DIFFERENT kv-heads than the one loaded, so they silently compute against
the wrong K/V. Worse, consecutive workgroups' 16-head output ranges
overlap (workgroup 0 writes heads 0-15, workgroup 1 writes heads 4-19),
so scattered writes race and the last writer wins. Net effect measured
this session: ~99% of output positions wrong, with NO exception, NO NaN,
NO build warning — the only way to catch it is a numerical correctness
check against a real reference.

## Pattern B — 16 queries × 1 head per thread

`flash.attn.b.mha128.h` (ships at headQ==headKv, historically mislabeled
"legacy non-GQA" as if that were a structural limit) and
`gqa_transposed.h`/`gqa_transposed_paged.h` (this session's generalized,
validated version). Each of the 16 threads handles 16 CONSECUTIVE query
positions, for ONE head — no head-batching at all. The workgroup loads
K/V for its one Q-head's kv-head, but does NOT share that load with the
other `group_size - 1` Q-head-workgroups that also map to the same
kv-head — each reads independently.

**The "16" here is query-tile granularity — it has nothing to do with the
GQA ratio.** Generalizing to real GQA is one extra line:
`kvHeadIdx = qHeadIdx / groupSize`. Nothing else in the tile/softmax/DPAS
code needs to change, because those 16 lanes were never heads to begin
with. This is the crucial insight the wrong turn missed: the ratio
constraint lives entirely in Pattern A's choice of what the 16 lanes mean,
not in some fundamental limit of "16-wide SIMD flash attention."

The cost of this shape at a wide GQA ratio is BANDWIDTH, not
correctness: at group_size G, G separate workgroups (one per Q-head in
the group) each independently re-read the same kv-head's K/V, i.e. `G`x
redundant KV traffic. This is real but bounded and diagnosable (measure
bytes moved vs peak BW), unlike Pattern A's silent wrong-answer failure
mode.

## Causal masking: SAME code, DIFFERENT lane meaning

Both patterns use the identical tile-address math for causal masking
(`base_idx = kk*128 + m*16`, `merge(FP32_MIN, v_kv_pos > causal_boundaries)`)
because both patterns compute the same 16(lanes)×64(kv) score tile shape
via the same DPAS call sequence. The ONLY difference is what
`causal_boundaries` holds:
- Pattern A: all 16 lanes are the SAME query → `causal_boundaries` is 16
  IDENTICAL values (`history + qpos`).
- Pattern B: each lane is a DIFFERENT query → `causal_boundaries` is 16
  DISTINCT values (`history + qpos_base + lane`).

Porting the causal-masking block from one pattern to the other is safe
and correct as long as this substitution is made — it was ported verbatim
into `gqa_transposed.h` this way.

## Decision rule

| Your `group_size = headQ/headKv` | Use |
|---|---|
| exactly 16 | Pattern A (`flash.attn.b.mha128.gqa.precomputed.h`) — best bandwidth, 83-86% roofline |
| anything else (1, 2, 4, 8, ...) | Pattern B, generalized (`gqa_transposed.h` / `gqa_transposed_paged.h`) — 75%+ roofline, correct at any ratio |

Do not try to adapt Pattern A to a different ratio by changing a
`group_size` constant — every other `16` in that file's tile/softmax/
output code assumes the SAME value, and there is no single parameter that
controls it. Pattern B has no such ceiling.

## Validated numbers (same B70 box, same oneAPI 2026.1 toolchain, same
`sdp_perf_all.cpp` flat-135-TFLOPS-peak roofline formula, so these are
apples-to-apples)

| Kernel | Pattern | group_size | Causal 32K×32K | Roofline % |
|---|---|---|---|---|
| `flash.attn.b.mha128.gqa.precomputed.h` | A | 16 (32:2, native) | 80.89 ms | 80.9% |
| `gqa_transposed.h` | B, generalized | 4 (32:8) | 86.40 ms | 75.4% |
| `gqa_transposed_paged.h` | B, generalized + paged | 4 (32:8), page_size=64 | 86.29 ms | 75.5% |

The ~5.5-point gap between the two is explained entirely by Pattern B's
`group_size`x redundant KV traffic (measured: kernel's runtime is close
to its own memory-bandwidth roofline for that redundancy factor, not
short of it) — it is not a sign Pattern B is a worse implementation, it's
the structural cost of not sharing KV loads across the group.

## Next lever (not yet built)

Batch `group_size` heads per workgroup/thread in Pattern B (16 queries ×
`group_size` heads in registers, instead of 16 queries × 1 head) so the
K/V load is shared across the group — same amortization principle
Pattern A uses, just correctly bounded to the real `group_size` instead
of hard-coded to 16. Register pressure grows by `group_size`x (Q tile,
output tile, score tile) and needs checking against the doubleGRF budget
before attempting.
