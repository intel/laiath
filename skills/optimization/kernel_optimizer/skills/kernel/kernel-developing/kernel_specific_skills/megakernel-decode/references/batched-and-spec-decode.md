# Batched rows, spec-decode verify, MTP prologue and candidate sampling

The one-row kernel is the design center (`resident-grid-and-handoffs.md`, `dataflow-and-overlap.md`).
This file is what changes when a step carries more than one row: batched decode (2/4/8 requests),
speculative-decoding verify (requests × tokens), the MTP drafter's prologue, and the
vocabulary-parallel candidate exchange that replaces the logits all-gather. Source: POC stage A/B
(2026-10-31 to 11-03, vLLM 0.31, 2×B70 TP2), the public kernels in vllm-project/vllm-xpu-kernels#685
(`mono_layers_b.hpp`, `mono_layers_s.hpp`, `mono_mtp.hpp`, `mono_lmhead_xe2.cpp`) and the SGLang port
(11-06 to 11-13). Evidence level in brackets as in `SKILL.md`.

## 1. Batched decode (2/4/8 rows)

- **Same stage plan, different GEMV engine.** Every GEMV becomes DPAS: activations are the A matrix
  (rows zero-padded to 8), weights are B (`[N][K]` rows via 16-byte loads; routed `[K][N]` experts via 2D
  block reads with the u8 transform). At M = 1 the XVE GEMV stays faster (rule 7 in `SKILL.md`); from
  2 rows the DPAS version wins because each weight byte is used M times. [obs: one kernel family]
- **Only the supported row counts get kernels** (1/2/4/8); other batch sizes are padded up to the next
  one (padding rows: slot −1 / sequence length 0, or an unused state index) and the graph is captured
  for exactly those sizes. A separate kernel per row count, not a runtime loop over rows: the row
  count sets the register tiling.
- **MoE over the union of the rows' top-8 experts**: (expert, column quarter) tasks dealt to the WGs,
  the routing weights folded into the activations, down split by output columns. Time grows linearly
  with the union: ~2.8 µs per expert ≈ 1.57 MB at full BW [rule: measured in batched and verify kernels].
  Consequence for benchmarks: random-token inputs collapse the union (all rows route alike) and make
  the layer look *faster* (GDN 8 rows 290 → 281 µs) — use real text.
- **Attention split for several rows**: static chunks when contexts are short/equal; per-row dynamic
  units (tickets touched by few WGs, never one global ticket) once cached tokens ≥ ~96K and lengths
  are unequal [obs].
- **The gain shrinks with rows** and why: each layer carries ~15 µs of fixed serial work in which no
  expert bytes stream — router GEMV + cross-WG reduce + top-8 (5–6 µs), the C_GU whole-card hand-off,
  the short down stage plus AR #2's round trip (3–5 µs). That cost is per step, not per row, so at 8
  rows the bytes dominate and both paths approach the same roofline. MoE stage efficiency: 63% one-row,
  57–66% batched, vs a per-expert stream at BW. [rule: MKPROF stage stamps, 1K and 32K]
  → If batch ≥ 8 matters, the next lever is that serial MoE head (start streaming experts before
  routing finishes / overlap the router with the shared expert), not the GEMV.
- **Batched kernels are more layout-sensitive** (9–13K instructions): +12 B of kernel argument struct
  = +10 µs; carry extra information in spare fields; sample builds over layouts
  (`hw-profile-and-asm-analysis/references/resident-kernel-timing-methods.md` §1) [rule].
- **Bandwidth check before prefetch tuning** (SGLang port, batched GDN 4 rows 4% slower than the vLLM
  build): the cause was the routed down weights in a different layout (`[E][N][K]`, K-rows of 128 B)
  read as 32 K × 4 tiles — half a 64 B line per load, the same line fetched twice. A 64 K (whole line)
  × 2-row tile with 4 blocks in flight, and block scales loaded ahead of their weight stream, fixed it
  (≤ 4% everywhere, GDN 4 rows +0.8%). Moving only scales or only prefetches did nothing.
  Symptom that points at a shared weight stream: *every* sub-stage slower by the same ratio, including
  identical code (input norm +30%). [trap]
- **Counter-example by M: split the layer again for 2–8 rows** (observation, second kernel family,
  [case-qwen38-tp4-int4-awq.md](case-qwen38-tp4-int4-awq.md)). At TP4 the GDN and QSA layers for
  M > 1 can run as front kernel → existing collective → tail kernel → collective. The point is
  a better work-item / GRF shape per part: front 512 work-items with 256 GRF, tail 1024 with
  128 GRF. They reuse an existing in-place collective with no extra global scratch. Before
  submit, each part must show 32 resident WGs, zero spill and SLM ≤ 64 KiB. M1 and the PLE layer
  stay one kernel. Measured: B8 40.96 → 32.21 ms; the mono path as a whole gave TPOT −2.9 … −12%
  over M1–8 against the separate-kernel path. Also from there: porting the M=1 tagged all-reduce
  to M rows was slower (31 / 68 / 134 µs at M2 / 4 / 8) — the library collective was reused for
  M > 1; and an M=1 owner silently runs row-serial `MP==1` paths at M > 1 (first version +45% at
  B8 vs stock). Details: `../../sycl-persistent-decode-multirow-mtp/`. Rule this supports: the
  fusion boundary is a per-M decision. One kernel per layer is not a goal in itself; measure the
  split against the whole-layer kernel with the same FP16 order (case 2 kept a four-call GDN
  variant for exactly that A/B).

Measured (2×B70 TP2, ShareGPT prompts of ~1K / ~32K tokens, 256 output tokens, TPOT ms, mono / stock vLLM
separate kernels with graphs, 2026-11-03):

| rows (c) | 1K | 32K |
|---|---|---|
| 1 | 5.36 / 6.82 (+27%) | 5.68 / 7.04 (+24%) |
| 2 | 6.77 / 8.87 (+31%) | 7.86 / 10.34 (+32%) |
| 4 | 8.63 / 10.73 (+24%) | 11.24 / 13.16 (+17%) |
| 8 | 12.23 / 13.83 (+13%) | 17.17 / 18.86 (+10%) |

(percent = stock/mono − 1). Whole-step roofline at 32K: 64–69% of 591 GB/s, kernel sum 66–78%; the
attention layer alone goes from 68% (B1) to 95% (B8) because KV bytes take over.

## 2. Speculative-decoding verify (requests × tokens)

- Shapes implemented: 2×2, 3×3, 4×2, 4×4, 6×3, 8×2, 8×4, 8×8 (requests × tokens, request-major);
  anything else returns `false` and the caller runs the separate-kernel layer. Projections, the MoE
  and the tail are the batched code with M = requests × tokens.
- **The recurrent (GDN) mixer must run each request's tokens in order**: read the state from slot
  `[b][acc − 1]` (`num_accepted_tokens` of the last step), write after token t to slot `[b][t]`; the
  conv line holds T + 2 rows, the window starts at row `acc − 1` and is rewritten as the two kept rows
  plus the T new inputs. Engines differ here (vLLM: `spec_state_indices[b][t]` + accepted count;
  SGLang: scratch slots + scatter after verify) — map the convention before writing the kernel.
  The standalone GDN kernels' state-snapshotting for verify is in
  [`../../gla-gdn-linear-attention/SKILL.md`](../../gla-gdn-linear-attention/SKILL.md) (bf16 production pipeline).
- **Odd row counts break power-of-two assumptions**: T = 3 needed mailbox regions for 3 and 6 rows
  (own tag counters, `in-kernel-p2p-allreduce/references/protocol.md`) and the attention merge's
  thread width was `WGS/NB` = 170 for NB = 3 (not a multiple of 64 → out of bounds) → round to 64 and
  let the extra work-items idle. [trap]
- Verify time is linear in the expert union (above); the MTP layer's pass 0 has the verify shape and
  the same efficiency as the main-model attention layer.
- Correctness traps of the surrounding engine (row ↔ draft off-by-one, acceptance as the numeric
  probe, page-vs-token units) are in `toolchain-and-integration-traps.md` "Framework integration".

## 3. MTP drafter prologue

- `x = fc([norm_e(e); norm_h(h)])` (two RMSNorms + an fp8 fc `[4096 → 1024]`), 1/2/3/4/6/8 rows; the fc
  is column-parallel across the two ranks and its halves are exchanged through the mailbox, so both
  ranks hold the full output. The drafter's own decoder layer then runs as an ordinary mono layer
  (decode or verify kernel).
- Qwen3.6 is multimodal: the proposer passes `inputs_embeds`, so the embedding lookup stays outside
  the kernel.
- It is latency-bound, not byte-bound (4.2 MB; 17–19 µs at 1 row, ~42 µs at 8 rows = 17–43% of
  roofline): a GEMV plus one cross-card exchange of fixed latency. [obs]
- **Give every row width its own tag counter and mailbox region — here too.** The first prologue
  shared one counter and one region across its six widths (1/2/3/4/6/8 rows): a narrow call leaves the
  upper rows with old words, and when a row was last written a multiple of 65,536 calls ago its 16-bit
  tag matches the current one → the stale value is taken silently and the ranks diverge (no timeout).
  Tag 0 also matches never-written zeroed memory. The layer kernels never had this because each width
  rewrites its whole region every call. Fix as in the layers: per-width counters and regions
  (+0.65 µs per prologue call). [trap: found in code review, rare (~1/65,536 per long gap), silent]
- **Draft extend reuses the verify kernel**: after verify, the drafter is re-run on the target's real
  hidden states for the D = k + 1 verified positions (SGLang EAGLE V2 / vLLM drafter pass 0). Its
  metadata equals a verify step's (sequence lengths already include the D new tokens), so the drafter
  layer is `verify(D)` after a `prologue(bs·D)`; all (requests, D) pairs fell into the existing shape
  table. 32K k=3 c=1 TPOT 5.34 → 4.22 ms in SGLang. [obs]
- **First draft: compute MoE only on rows that feed the next draft** (case 2, `DRAFT_MOE_ROWS`). The
  first FULL draft pass has K+1 rows, but only the last-token rows feed the next draft. Every
  cache and front-end update stays full-sized. Only MoE rows whose output is never read are
  skipped, and the existing MoE grid already orders the zero stores before DOWN writes the
  selected rows. [obs]
- **Verify row budget**: case 2 caps B × (K+1) ≤ 8 (one batched owner, capture sizes `(K+1),
  2(K+1), …`), so the target reuses the 1–8-row batched kernels. MTP K=4 at TP4 gave TPOT
  6.43 / 5.05 ms (V1 / V2 runner) vs 9.11 ms without MTP. The HC weights (FP16, half of the bytes
  per step) are read once per step regardless of rows, which is why MTP pays off there. [obs]
- Approximations that skip draft extend (keep the drafter's own hidden states as its KV) are not
  equivalent: the drafter KV entry depends on the hidden it was computed from.

## 4. Vocabulary-parallel candidates (instead of the logits all-gather)

- Each rank's lm_head shard yields its own top-k over its vocabulary half; several WGs per row, each
  on a vocabulary slice: threshold = the k-th largest of the work-items' maxima, logits above it
  collected in SLM and ranked; the last WG of the row (arrival counter) merges the slices. Keys order
  by value, then by the smaller token id (distinct keys). Ranks swap their k candidates through the
  mailbox and both write `[rank 0's k | rank 1's k]`; the global top-k lies within these 2k, so greedy
  / top-k / top-p sampling on the list is exact. k = 1 has its own kernel (WG max reduction).
- **Spec decode with candidates**: map draft ids to candidate positions (+1 column of −inf for a draft
  outside the list), run the engine's stock rejection sampler on the small table, map back.
- **The cross-WG merge must be ordered by the RMW itself**: release stores of the keys + one acq_rel
  counter RMW per call; a standalone fence between relaxed stores and a relaxed counter let the last
  WG read the previous call's partials in ~0.5% of calls (E2E only). The strong variant (per-key
  acq_rel + acquire loads, system scope) was correct but +47% per call (acquire loads invalidate L1);
  the light one costs +1.0–1.4%. Details: `resident-grid-and-handoffs.md`. [trap]
- Single-buffered candidate mailbox was overwritten by the peer's next call → double-buffer by tag
  parity. [trap]
- Validate in the server: compare full-logits argmax vs the candidate path for hundreds of steps
  (260 steps, 0 mismatches before shipping); rank agreement alone proves nothing, since rank 0's half
  of the table is computed by rank 0 and copied to rank 1. [rule]
- Falsified (base: candidate path, production): a sort-based small-width top-k/top-p (slower than the
  Triton sampler at width 128); drafter top-1 by local argmax (saves only ~10 µs).

## 5. Step-level expectations with MTP

- Per-step floor = (1 + k) × the fp16 lm_head (0.86 ms here, already ~596 GB/s), identical for both
  paths → the gain over separate kernels shrinks with k (1K, 1 request, stock/mono step period:
  k1 +31%, k2 +26%, k3 +21%, k7 +12%; MTP off +27%). An fp8 draft lm_head would lift it; lm_head precision was a product decision.
- Measure MTP by **step period** (XPU events around the whole verify + draft cycle) or per-step time
  from stream chunk gaps, not TPOT: with temperature > 0 the acceptance varies per run (32K k=7:
  mono 4.06 / 3.79 in two runs) and moves TPOT by more than the kernel difference.
  32K k=7 B=1: period 20.51 vs 22.78 ms (stock/mono +11%) while the TPOT ratio showed only +7%.
- Acceptance must match the separate-kernel path on real text (k = 1/2/3/7: 1.85 / 2.5 / 3.07 /
  4.05). Random-token prompts give 1.3–1.6 with large run-to-run variance — useless.
- At c = 1 check whether the host is on the critical path once the draft graph gets short: in SGLang
  a host `Tensor.cpu()` of the sequence lengths (~5 ms per cycle, `needs_cpu_seq_lens`) left the GPU
  idle ~1 ms per step at k = 1 but was hidden at k = 3 (2.6 ms draft graph). Found with busy-wait
  injection (`resident-kernel-timing-methods.md` §7). [obs]
- Memory: with MTP the engine may count only torch allocations; mailboxes, IPC imports and graphs use
  physical VRAM outside that count. When VRAM is full the KMD evicts the peer's IPC import and the
  resident kernel waits forever → budget that memory explicitly and keep the fail-stop deadline. [trap]
