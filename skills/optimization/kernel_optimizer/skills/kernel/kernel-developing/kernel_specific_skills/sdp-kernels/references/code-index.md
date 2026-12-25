# Code Index — BMG SDP Kernels

## Asset Files

### flash.attn.b.mha128.gqa.precomputed.h
**Production GQA Prefill — PATTERN A: 1 query × 16 heads per thread**

**HARD CONSTRAINT: only correct when `group_size == headQ/headKv == 16`
exactly** (its validated config: headQ=32, headKv=2). The "16" in every
tile size below IS the group size, hardcoded — it is not a tunable
parameter. Using this kernel at a different ratio (e.g. 32:8, group=4)
produces **silently wrong output** (~99% mismatch, not a crash): each
workgroup's 16 batched heads no longer correspond to one kv-head's group,
so most heads read/accumulate against the wrong kv-head's K/V, and
adjacent workgroups' output-head ranges overlap (last-writer-wins
corruption). See `references/thread-tile-patterns.md` for the full
derivation and how this was discovered.

| Item | Value |
|------|-------|
| Entry point | `flashAttnBMha128GQAPrecomputed<IS_CAUSAL>()` |
| Functor | `FlashAttnFunctor<IS_CAUSAL>` |
| Host launcher | `launch_flash_attention<IS_CAUSAL>()` (note: its `groupV=(q_len+255)/256` formula is ALSO only correct at q_len=512 for headKv=2 — for other sizes, construct the grid manually as `{headQ, headKv*16}` local `{1,16}`, don't trust the wrapper) |
| Template params | `IS_CAUSAL` (bool) |
| Key runtime args | `qState, kState, vState, normAlpha, out, activationLength, kvSeqLen, history_len, headQ, headKv` |
| Dispatch | `nd_range<2>({q_blocks, headKv*16}, {1, 16})` |
| WG threads | 16 |
| Tile: Q | `simd<fp16, 16*128>` — 16 HEADS × 128 dims (one query position) |
| Tile: V (SLM) | 2 × 64 × 128 fp16 = 32 KB ping-pong |
| Tile: Scores | `simd<float, 16*64>` — 16 heads × 64 KV positions |
| Causal-lane meaning | all 16 lanes share the SAME query position → IDENTICAL causal boundary broadcast to all 16 |
| KV bandwidth | best possible: 1 KV load shared across all `group_size=16` Q-heads (0% redundancy) |
| KV block size | 64 tokens per iteration |
| Performance | 83–86% roofline (validated at group_size=16 only) |

Key patterns:
- `kvSeqOutLoopCount` pre-computed in preamble (causal shortcut)
- Main loop (iter 0..N-2): no boundary checks, always executes
- Last loop (iter N-1): boundary mask + causal mask applied after DPAS
- Exactly 1 `barrier()` per iteration (symmetry guaranteed)
- Output via `lsc_scatter` with `valid_q` predicate mask

---

### decode_sdp_gqa.h
**Production GQA Decode Full Dense**

| Item | Value |
|------|-------|
| Phase 1 entry | `flashAttnMha128GQAdecode<HD, headQ, headKv, Q_HEAD_PER_T, sp_blk_size, chunk_size>()` |
| Phase 2 entry | `flashAttnMha128GQADecodeReduce<HD, headQ>()` |
| Best config | Q_HEAD_PER_T=8, sp_blk_size=32, chunk_size=256 |
| Phase 1 dispatch | `nd_range<3>({1, chunk_num*8, headKv*2}, {1, 8, 2})` |
| Phase 2 dispatch | `nd_range<3>({1, 1, headQ/16}, {1, 1, 1})` |
| WG threads (phase 1) | sp_blk_num_per_t × head_groups_per_g = 8 × 2 = 16 |
| SLM layout | reduce + max + lse buffers, 64 KB total |
| Intermediate buffers | `[chunk_num, headQ, HD]` fp32 + lse + max |
| Performance | ~11.5 µs at kv=4K (66% BW) |

Key patterns:
- `valid_t` clamping handles non-aligned kv_len
- SLM intra-WG reduction after `barrier()`
- Only `sp_blk_idx==0` threads do the SLM reduction
- Phase 2 uses `pow(2.718f, ...)` for correction (not exp2 — only 16 ops so cost is minor)

---

### flash.attn.b.mha128.h
**PATTERN B: 16 queries × 1 head per thread** (ships at headQ==headKv;
NOT actually GQA-limited — see `gqa_transposed.h` below)

Despite the "non-GQA" label this file has carried historically, its
THREAD-TILE SHAPE has no GQA-ratio constraint at all — the "16" here is
16 CONSECUTIVE QUERY POSITIONS for one head, unrelated to any head-group
math. `headQ==headKv` is just the config it happens to ship with (no
`kvHeadIdx = qHeadIdx/group_size` division in the code), not a structural
limit of the shape. Generalizing it to real GQA is a small, mechanical
change — see `gqa_transposed.h`.

| Item | Value |
|------|-------|
| Entry point | `flashAttnBMha128()` |
| Dispatch | `nd_range<2>({headQkv, q_len/256}, {16, 1})` |
| Tile: Q | `simd<fp16, 16*128>` — 16 QUERIES × 128 dims (one head) |
| Causal-lane meaning | each of the 16 lanes is a DIFFERENT query position → DISTINCT causal boundary per lane (`history+qpos+lane`) |
| KV bandwidth | at group_size G, G separate Q-head-workgroups sharing a kv-head each re-read it independently → Gx redundant KV traffic (this is the real cost of using this shape at a wide ratio, not correctness) |
| Performance | ~60% roofline (as shipped, headQ==headKv==1:1, no causal shortcut in the original) |
| Status | Structure reference for BOTH plain MHA and (via `gqa_transposed.h`) general GQA prefill |

---

### gqa_transposed.h / gqa_transposed_paged.h
**PATTERN B generalized to real GQA** (built and validated 2026-08-18,
this session — see `references/thread-tile-patterns.md` for the full
derivation)

`flash.attn.b.mha128.h`'s Pattern-B shape plus one line
(`kvHeadIdx = qHeadIdx / groupSize`) — everything else (DPAS tile layout,
softmax, SLM ping-pong) is untouched, because a Pattern-B thread's 16
lanes are queries, not heads, so the GQA head lookup only affects which
K/V surface offset the workgroup reads, never the tile math itself.
`gqa_transposed_paged.h` additionally supports `page_size==64` paged KV
(base-address-only addressing, proven cost-free).

| Item | Value |
|------|-------|
| Entry point | `flashAttnGQATransposed<IS_CAUSAL>()` / `flashAttnGQATransposedPaged<IS_CAUSAL>()` |
| Functor | `GQATransposedFunctor<IS_CAUSAL>` / `GQATransposedPagedFunctor<IS_CAUSAL>` |
| Extra param (paged only) | `const int32_t* block_table` — page_size MUST equal the KV tile size (64) so every loop iteration is exactly one page |
| Validated config | headQ=32, headKv=8 (group_size=4), HD=128, causal, 32K×32K, real op data |
| Correctness | max_abs=0.001953 (1 fp16 ULP) vs a 268 MB fp32-eager reference; identical contiguous vs paged |
| Performance | 75.4% roofline (contiguous), 75.5% (paged) — flat 135 TFLOPS methodology, same as this file's own `sdp_perf_all.cpp` |
| Perf ceiling | BANDWIDTH-bound at this group_size (4x redundant KV reads); next lever is batching `group_size` heads per workgroup to amortize the KV load — not yet built |

---

### sdp_perf_all.cpp
**Unified Performance Test**

Sections:
1. Mask convert perf
2. Prefill sparse perf
3. Prefill full perf
4. Decode full perf (N_BUF=4 cache-bust)
5. Decode sparse perf (N_BUF=4 cache-bust)

Compile:
```bash
icpx sdp_perf_all.cpp -o sdp_perf_all.exe -fsycl -fsycl-targets=spir64_gen -Xs "-device <ptl|bmg> -options -doubleGRF" -O3
```

---

### sdp_correctness_all.cpp
**Unified Correctness Test (86 cases)**

Sections:
1. (19 cases) Mask convert correctness
2. (30 cases) Prefill sparse
3. (8 cases)  Prefill full
4. (15 cases) Decode full (various kv_len, aligned/non-aligned)
5. (12 cases) Decode sparse
6. (2 cases)  End-to-end: mask_convert → sparse SDP

Expected: `86/86 PASSED -- ALL PASSED`

---

## Parameter Summary

| Parameter | Typical | Range |
|-----------|---------|-------|
| HD (head dim) | 128 | Fixed at 128 for these kernels |
| headQ | 32 | Must be multiple of 16 |
| headKv | 2 | headQ/headKv = group_size |
| group_size | 16 | headQ / headKv |
| Q_HEAD_PER_T (decode) | 8 | 4, 8, 16 tested |
| chunk_size (decode) | 256 | 128, 256 tested |
| sp_blk_size (decode) | 32 | Fixed |
| KV block size (prefill) | 64 | Fixed (1 iteration = 64 KV tokens) |
| attscale | 1/sqrt(128) ≈ 0.0884 | Application-specific |

## Compile Command

```bash
icpx <file>.cpp -o <file>.exe \
  -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device <ptl|bmg> -options -doubleGRF" -O3
```

- Do NOT use `-doubleGRF` as a top-level flag
- Spill warning → reduce tile sizes or Q_HEAD_PER_T
