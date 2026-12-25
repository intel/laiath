# QSA prefill at short context, paged KV, gated epilogue (Qwen4-35B-A3B, B70, 2026-12)

Evidence grade: **O** (one model, one card, one prompt length) unless marked otherwise.
Source: LAIATH draft PR #298 (`laiath/crates/laiath-kernels/sycl/sdp_q4m_fa_prefill_lgrf.cpp`,
`esimd_attention_qwen4exp_indexer.cpp`, `esimd_qwen4moe_fa_glue.cpp`), 4K perf prompt (2548 tokens),
one Arc Pro B70, harness at m = 2548 plus e2e 5–7 reps.

## Shape and how it differs from the pilot

| | this case (Qwen4-35B-A3B FA layers) | pilot `workflow/pilot_cases/qsa_sparse_sdp_prefill` (assets winner) |
|---|---|---|
| heads | 16 q / 2 kv, HD 256, G = 8 | 24 q / 2 kv, HD 256, G = 12 |
| KV | **paged** bf16 pool, block table | unpaged |
| context | one 4K prefill chunk (m = 2548) | long context (q = 4096 rows of a long prefix) |
| selection | top 512 groups of 4 cells (2048 cells) per query | 2048-token budget as 512 pooled 4-token runs |
| epilogue | gated: `RNE_bf16(o * sigmoid(gate))`, gate from the interleaved q+gate projection | plain O |
| result | 660 µs ≈ 48% of peak | 32.82 ms = 89.2% roofline (node 3), node 4 = direct 2D-VNNI V |

## 1. Regime: when the selection covers ≈ the whole prefix, run masked dense tiles

A query at position p sees `n_vis = (p+1)/4` groups. If `n_vis ≤ top_g` (p ≤ 4·top_g + 2 = 2050
here), the selector returns every group: the attention is **exactly dense causal**. At 4K
(2548 rows) that is ~80% of the rows; the rest select 2048 of ≤ 2548 cells.

So the form is: dense causal flash attention over all rows, with an optional per-query
**group bitmask** for the rows past the dense range (bit g = group g selected, or g ≥ n_vis for
the partial tail); unselected scores are set to FP32_MIN before the softmax. Same selected cells
per query, dense DPAS tiles, no gathers. This agrees with SKILL.md §1/§3: the sort-and-coalesce
Form A pays when the selection is a small fraction of a long context; at selection ≈ context it
degenerates to a mask.

Measured: replacing the decode-shaped kernel (one work-item per token × 2 heads × 64 cells,
~50× off the FLOP roofline at prefill shapes) with this form took the e2e 4K prefill from
890 → 721 ms (−169 ms, all 10 FA layers).

**Group reuse still applies in this regime.** The masked-dense kernel is still a GQA kernel; see
§4.

## 2. Paging and masking details that mattered

- **One block-table gather per KV chunk** (KV chunk 128) instead of a dependent scalar
  block-table load before every K/V 2D load; page shift instead of divide.
- **Causal mask only on diagonal chunks** (the chunks that reach past the WG's first row).
- **Heavy q blocks first**: causal work grows with the row index; dispatch the late q blocks
  first so the tail of the grid is short.
- **One launch over all m rows** after the indexer (when the masked rows fit one sub-batch).
- **Zero V rows ≥ kv_len after the load**: their P is exactly 0, but stale pool rows may hold
  NaN/Inf and 0 · NaN = NaN in the DPAS.
- Unselected positions inside the causal range are removed through the score; their V still
  enters the DPAS × 0, so a NaN already in a written V row propagates (documented, not guarded).

## 3. FA v1 → v2 and the gated epilogue (K7)

| step | harness m = 2548 |
|---|---|
| v1 core (f32 q in, f32 O) + separate gate kernel | 905 + 208 µs |
| v2: block-table gather per chunk, diagonal-only mask, heavy-first, gated epilogue, bf16 q in | **660 µs** |

- Gated epilogue: `out_bf16 = RNE_bf16(o · sigmoid(gate))` written straight into the output
  projection's input; **gate tiles prefetched in the last KV iteration** (prefetch at kernel start,
  L1 or L2 hint: no help).
- q input as the bf16 RNE copy produced by the q-norm + rope kernel (the kernel rounded f32 q to
  bf16 anyway): bit-identical, saves the f32 read.
- All v2 changes were bit-identical to v1 (greedy short/1K/2K/4K same; harness 0 differing words).
- e2e: FA layer 7.84 → 7.23 ms, 4K median 292 → 286 ms (with the indexer v2 below).
- **Negative** (base: v2): a 2–4 deep K-tile ring in the QK loops, 650 → 673–717 µs.
- **IGC**: some harmless variants segfault the compiler (−11), e.g. gate prefetch two iterations
  early.

## 4. Where it stands and the next lever

660 µs ≈ 48% of peak at the measured 2633 MHz. Ablations (harness): **no DPAS at all still
456 µs**, no barriers −50, no Q load −40, no exp −8 → issue / latency-bound with one 32-thread WG
(104 KB SLM) per Xe core. The kernel was derived from `sdp-hd256`'s causal paged kernel
(`sdpHd256Bf16Causal`) with its mapping unchanged: one WG = 128 Q rows × **one q head**, so each
of the G = 8 heads of a KV head streams and transposes the same K/V.

Next levers, in order (not built or measured):
1. **GQA group on M** (SKILL.md §5): one K/V tile load + operand setup feeds the 8 heads; this
   cuts the K/V load / transpose instruction count per DPAS by G, which is what an issue-bound
   kernel needs. `sdp-kernels` Pattern A is the HD 128 analogue.
2. Then compare with the pilot's direct 2D-VNNI V (assets `qsa_sparse_sdp_tcoop_2dvnni_winner.cpp`),
   which removed the V staging arena.
3. 2 WGs per core / a oneDNN-style subgroup split (cf. `sycl-tla-sdp-prefill`, D256 61–62%).

## 5. Indexer at prefill (score + select)

- Score v2: 162 → 98 µs. **The compute loop must stay `#pragma unroll 1`**: unrolled under
  `-fp-model=fast`, the reassociation differs and 9% of the output words change.
- Select v2 (group-scan bin search): 103 → 38 µs.
- Both bit-identical to v1.
- The indexer's grain-256 projection GEMMs (20 launch-bound small GEMMs, ~230 µs window) could be
  one batched-broadcast oneDNN GEMM (123 → 47 µs), but the bits differ from the per-tile GEMMs
  that the grain numerics contract fixes → not used (see
  `kernel_basic_skills/deterministic-reduction-and-bit-identity/`).
