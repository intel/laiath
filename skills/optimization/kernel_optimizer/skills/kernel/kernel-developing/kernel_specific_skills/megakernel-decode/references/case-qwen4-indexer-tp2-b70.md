# Case 4: a model with an indexer (Qwen4 QSA layer) as a decode megakernel, TP2 on 2 × B70

Measured 2026-12-10 / 11 on top of the public mono kernels of vllm-project/vllm-xpu-kernels#755
(`csrc/xpu/qwen4_mono`, head `2623528`). Code: [`../assets/case_qwen4_indexer_tp2/`](../assets/case_qwen4_indexer_tp2/README.md)
(patch against that head, build script, select bench). Evidence grade per section: *rule* = reproduced in
at least two independent contexts, *observation* = one context.

## Setting

| item | value |
|---|---|
| model | Qwen4 35B-A3B class: hidden 2048; hyper-connections with 4 branches (streams 8192, rank 256, down width 272); MoE 256 experts top-8 (width 256) plus shared expert. QSA layer: 8 q heads, 1 KV head, head dim 256; **indexer 4 heads × 128, one compressed key per 4 tokens, top-512 blocks = 2048 tokens**. GDN layer: 16 v heads, 8 k heads, 128 dims |
| weights / activations | dummy FP8 e4m3 per-tensor weights; BF16 activations and KV |
| hardware | 2 × Arc Pro B70 (32 Xe cores each), TP2, in-kernel P2P mailbox all-reduce |
| workload | decode, batch 1 (one row), context 32K (main target), 128K, 256K |
| timing | per-layer device time: XPU graph replay of 10 iterations, median; candidates compared in **interleaved A/B rounds** (3–5 rounds) on the same box; differences ≤ 1% are treated as noise |
| roofline | weights + indexer bytes (64 B per position) + 2.1 MB of selected KV, at 587.4 GB/s, no penalty: 32K 88.2 µs, 128K 98.9 µs, 256K 113.2 µs (QSA layer); GDN layer 87.8 µs |

## Result

| layer, context | start | best | % roofline |
|---|---|---|---|
| QSA + MoE, 32K | 184 µs (PR kernels), 179.8 µs (mono with local fixes) | **147.4 µs** | 59.9% |
| QSA + MoE, 128K | 250.1 µs (long-context mono kernel) | **176.3 µs** | 56.1% |
| QSA + MoE, 256K | 329.6 µs | **196.5 µs** | 57.6% |
| GDN + MoE | 136.5 µs | 134.3 µs (one run; re-check pending) | 65.4% |

All QSA results check against the PR kernel's dumps: the selection and logits match, the attention output
within BF16 rounding (cos ≥ 0.999996). The 32K numbers are from the local box; a second box of the same
type read 147.8 µs in the morning and 148.8 µs in the afternoon for the same library (machine drift, see
"Method").

## 1. Why an indexer layer needs a different cut (observation)

Stage time of the 32K QSA layer in the original one-kernel design, per rank (stamps):

| stage | bytes | roofline µs | measured µs |
|---|---|---|---|
| hC #0 (BF16) | 8.65 MB | 14.7 | 22 |
| qkv projection (5248 columns) | 10.75 MB | 18.3 | 22 |
| **indexer: index q + score of 8192 keys + top-512** | ~0.5 MB | ~0.9 | **35** |
| **sparse attention: tiles + merge + syncs** | 2.1 MB | 3.6 | **23** |
| out projection | 4.2 MB | 7.1 | 8.6 |
| AR1 + AR2 | — | 0 | ~10 |
| hC #1 | 8.65 MB | 14.7 | 19.6 |
| MoE (router + gate_up + shared) | 10.5 MB | 17.9 | 22.7 |
| down (without AR2) | 4.7 MB | 8.0 | ~12.5 |

The GEMV / MoE stages already ran at 75–85% of bandwidth. The gap was the **indexer chain** (iq → score →
select → prepare): a latency-bound chain that moves almost no bytes, executed by the whole grid between
two bandwidth-bound stages. The chain only needs the 640 index columns of the projection, so it can start
as soon as those are done and run beside the rest of the projection.

## 2. What did not work: a second kernel on a side stream (observation)

Two persistent kernels co-running (P = hC + projection on the main stream, I = indexer on a side stream,
then the back half), bit-exact:

| variant | QSA µs |
|---|---|
| one kernel | 180.4 |
| co-run, index columns Split 2 (exact) | 214 |
| co-run, index columns Split 8 | 209 |
| co-run rebuilt with one kernel per device image | 201 |

Causes found with stamps:
1. **Per-core streaming is the limit, about 15 GB/s per Xe core**: hC #0 and the projection already use
   32 cores × ~15 GB/s ≈ 480 GB/s. Any spatial split (P on 24 cores, or P and I sharing cores) takes
   bandwidth from P. The 640 index columns form only 10 × 64-column chunks, so 10 cores, ≥ 9 µs.
2. **Contention:** I's score went 18 → 31 µs while P streamed the projection.
3. The same I code was slower as its own kernel (44.5 vs 35.5 µs inside the mono, even at 256 GRF; cause
   not found).
4. Kernel boundary in the real layer: 3.5–4.9 µs (a back-to-back empty kernel in a graph costs 0.6–1.2 µs;
   the rest is the persistent grid's ramp-up / drain and the lost overlap of the next stage's preload).
5. Host submission order matters: submitting the spinning consumer before the producer deadlocked
   deterministically (around call 70).

Also negative: sub-group roles inside one 1024-thread WG (a role-local barrier built on SLM atomics cost
~1650 clock ticks against ~90 for a hardware barrier; named barriers would be needed).

## 3. What worked: WG-specialized front kernel (the `Spec` design)

One launch of **64 WGs × 512 threads at 128 GRF** (two WGs per Xe core, resident together), role chosen
once at entry: `if (gid < 32) P(gid) else I(gid - 32)`.

- **P (WGs 0–31):** hC #0, then the 640 index columns first (all 32 WGs: WGs 0–7 take 32 columns,
  WGs 8–31 take 16, K split 16) → publish `co_proj_done`; then the 4608 main columns (q / gate 128 per WG
  with K split 4, then one 16-column k/v tile with K split 32) → publish `co_main_done`, exit.
- **I (WGs 32–63):** while P runs hC #0: preload the prepare constants (norm weights, MRoPE), L2-prefetch
  this SG's score tiles of the compressed-key cache, spin on `co_proj_done`. Then the new compressed key
  (one owner WG), index q (every I WG redundantly), score (16-key tile per SG, `dpas.bf.8.4` with A = 4 index
  heads, fused 12-bit histogram), I-only grid barrier, select, prepare (I WGs 0–9: q heads, KV row, raw key;
  I WGs 10–31 L2-prefetch the out-projection weights and exit).
- **Back half `K3` (32 WGs, 256 GRF):** sparse tiles → merge → out → AR1 → hC #1 → MoE → down → AR2
  (unchanged code shared with the GDN layer).
- Separate barrier counters for the roles (`arrivals` vs `co_arrivals`) and a virtual group id per role.
- **Wait targets must count fast-path calls only.** `Spec` and `K3` run only for one-row steps, so
  their epochs come from `co_launches` (advanced by `K3` at the end of each call), not from
  `launches[0]`, which every row count advances. With `launches[0]` the first one-row step after a
  multi-row step waits for a `co_proj_done` value that is never reached (health `0x170` in the layer
  harness after 8 rows → 1 row; `0x570` at vLLM warm-up). The distributed-select tag comes from
  `co_dist_launches` for the same reason. Fixed in the patch 2026-12-15; one-row results are unchanged.

Progress at 32K (each row adds to the previous, interleaved A/B, bit-exact):

| step | QSA µs |
|---|---|
| one kernel (baseline with an 8-way select) | 179.8 |
| `Spec` (64 WG, P/I roles) + score tile mapping fix | 175.9 |
| I L2-prefetches its score tiles during the wait; owner compression next to iq | 172.7 |
| I preloads the norm / RoPE inputs of iq and of the owner compression | 169.5 |
| plain (non-volatile) BF16 preloads | 168.7 |
| sparse attention rewrite (tiles 15.2 → 9.7 µs, merge 6.1 → 0.9 µs) | 160.6 |
| I runs the prepare after P publishes `co_main_done` (P drops its own grid sync + prepare) | 156.8 |
| idle I WGs L2-prefetch the out-projection weights at the end of `Spec` | 155.3 |
| owner norm loads issued first | 153.9 |
| out-projection prefetch depth 8 | 152.4 |
| P main and index passes at depth 2 | 150.3 |
| out prefetch issued before waiting on `co_main_done`; early prepare preload | 148.8 |
| only half of the out weights prefetched; prefetching WGs exit at once | 148.0 |
| score builds the select's first histogram (SLM → global, double-buffered by launch parity) + P main pass as one 128-column Split-4 pass | 147.5 |
| 3/4 of the out weights prefetched | **147.4** |

Cost of the specialization: P at 128 GRF was ~10 µs slower than the same code at 256 GRF in the first
measurement (hC #0 29 vs 22 µs, projection 25 vs 22 µs). A later single-card hC bench at 128 and 256 GRF
ran in the same time (19.1 / 18.9 µs), and in-layer hC #0 at 32K was 19.6 µs; so the GRF mode itself is
not the limiter (see §6 counters).

Negatives on this design (base about 150 µs): I prefetching the hC #0 weights +3.2 µs or the whole
projection +7 µs (DRAM contention with P); I computing the index columns (152.9) or the k/v columns
(153.7); per-head readiness flags instead of one counter (150.7); hC down split over K on 32 WGs
(171.6 at depth 4); prefetching hC #1 down too at the end of `Spec` (158.4).

## 4. Top-k selection inside the megakernel

The selection is the latency core of the indexer chain. Three forms were used (the standalone kernel form
is in [`qsa-indexer-selection`](../../qsa-indexer-selection/SKILL.md)):

| form | where | how | measured |
|---|---|---|---|
| redundant per-WG radix select | 32K | every I WG selects over all 8448 scores (17 per thread, SG s owns 272 contiguous keys): pass 0 = bits 31:20 from the histogram that score built, pass 1 = bits 19:8 (SLM atomics), pass 2 = bits 7:0, ballot compaction, ties → lower index | ~5 µs in layer; building pass 0 in score saved 2.9 µs on the slower rank |
| one-WG streaming select | long context, original | WG 0 selects, 31 WGs wait | 61 µs (32K keys) / 130 µs (64K keys), single card |
| **distributed select** (`select_dist.h`) | long context | each WG owns n/32 keys; pass 0 from the score histogram; passes 1–2 publish per-WG suffix counts as tagged words `(tag << 16) \| count` and every WG polls them (coarse 65 then fine), **no grid barrier inside**; every WG writes its own part of the selection | **7.7 µs (32K keys) / 8.7 µs (64K keys)** single card, exact on 128 data sets × 8 distributions |

In the layer the distributed select took 12.6–12.8 µs at 128K, not 7–8: the I WGs share the Xe cores
(and their load queues) with P's projection. Two traps met during integration: the I role's WG ids are
32..63, so a select written for 32 WGs must use `gid % 32`; and the tagged words need a per-launch tag
(`epoch / 32`), not a reset, so that stale words from the previous launch never match.

The redundant per-WG select does not scale: at 128K / 256K each thread would hold ~64 / ~128 cached scores
(spills) and every WG would repeat the work.

## 5. Long context: the same kernel, a different critical path (observation)

Steps at 128K / 256K (µs):

| step | 128K | 256K |
|---|---|---|
| original long-context kernel (scores in global memory, streaming select) | 250.1 | 329.6 |
| `Spec` design for long context, select still the one-WG form | 214 | 321 |
| + distributed select | 181.0 | 203.2 |
| long-context kernel in its own shared library (§7) | 181.2 | — |
| + never-taken store at the I role's index entry (§7) | **176.3** | **196.5** |

Stamp breakdown at 128K (rank 1, FENCE build, µs relative to the start of `K3`):

| chain | stage | time |
|---|---|---|
| P | hC #0 (shares bandwidth with I's score-tile prefetch) | −91 → −48.5 (43 µs; 19.6 at 32K) |
| P | index columns published → main projection done | −42 → −18 |
| P | idle until the kernel ends | ~15 µs |
| I (critical) | score | −40 → −27.7 |
| I | select | −24.3 → −11.5 (12.8 µs) |
| I | prepare, after the select, on I WGs 0–9 | −11 → −3.4 (2–7.6 µs) |
| — | `Spec` end → `K3` start | ~3.4 µs |
| K3 | tiles 8.1, merge 3.1, out 7.6, AR1 5.5, hC #1 20, MoE 22, down 11.6, AR2 4.4 | 82.6 µs, independent of context |

Reading:
- At 32K, P is the critical path and I hides behind it; at 128K the order flips. The `Spec` phase moves
  ~42 MB (hC #0 8.66 + projection ~25 + scores 8.4) in ~88 µs, about 82% of bandwidth, so reordering inside
  `Spec` has little left; the remaining budget is the I tail (select + prepare) and `K3`.
- The prepare only needs P's main columns, not the selection, but sits after the select on I while P idles.
  Moving it onto idle P WGs (`Q4_SPEC_PPREP` in the patch) is built and checks correct; **its time was not
  measured**.

Negatives at long context (base = the row above them): K3-entry L2 prefetch of tail weights 1 / 2 / 4 /
8 MB: +0.5 / +1.1 / +3.0 / +7.2 µs (32K); P prefetching tail weights after its projection 1 / 2 / 4 / 8 MB:
0 / +0.9 / +6.2 / +6.2 µs (32K); I prefetching the selected KV rows: 0; capping or removing the score-tile
prefetch, a long-context-only out-prefetch amount: all within 1%.

## 6. Counters: why hC streams at ~320 GB/s (observation)

unitrace on a single-card bench of the production hC (`docker exec --privileged`, one card):

| | 128 GRF | 256 GRF |
|---|---|---|
| time | 19.08 µs | 18.94 µs |
| DRAM read | 306–351 GB/s | 309–384 GB/s |
| `MEMORY_REQUEST_QUEUE_FULL` | 0% | 0% |
| XVE stall (SBID / barrier / send-write) | 92% (57 / 40 / 1) | 92% (55 / 37 / 24) |
| occupancy | 50% | 98% |

The memory queue is never full and doubling occupancy changes nothing: the stage is limited by bytes in
flight per thread and by WG barriers, not by GRF mode or thread count. Pure streaming of the same 8.66 MB
takes 15.75 µs. Per core, loads complete roughly in issue order and more than ~3 tiles in flight per
sub-group stall the thread; a global fence (and a grid barrier or kernel end) waits for the thread's
outstanding loads **and prefetches**, which is why every prefetch placed before a barrier above cost time.

## 7. Compiler effects that dominated the last 5%

- **Kernels in one `.so` are compiled together per device module (rule).** Editing one kernel moved the
  others by 1–3% and once by +21%. Mechanism and fixes:
  [`sycl-simt-codegen/references/igc-scheduling-and-isa-audit.md`](../../../kernel_basic_skills/sycl-simt-codegen/references/igc-scheduling-and-isa-audit.md)
  §4. In this case the long-context kernel was moved into its own shared library (`build_split2.sh`).
- **A never-taken side-effecting store as a scheduling barrier (observation, site-specific).** One debug
  timestamp at the I role's index entry made 128K 180.8 → 176.3 µs. Replacing it by a store that never
  executes in production (`if (p.stamps && lid == 0) p.stamps[...] = clock();`, `Q4_SCHED_FENCE36`) kept the
  gain at both 128K and 256K (3 interleaved rounds each). The same barrier at 4 other sites of `K3` and in
  the 32K `Spec` changed nothing (≤ 1%). Details in the same file §5.

## 8. GDN layer (observation)

The GDN layer stays one kernel (32 WGs, 256 GRF): hC #0 → in-projection (6144 columns, 192 per WG) →
conv1d + β/α (spread over 32 WGs along K) → delta rule (WG = v head × half head, state in registers) →
gated norm packed into the out-projection input → the same back half as `K3`. There is no long chain to
hide, so the `Spec` idea gains less. Best so far 136.5 → 134.3 µs by L2-prefetching 2 MB of out weights
after the projection (one run; later runs on a shared box were invalid). Negatives (base ~136.5 µs, +0.6 to
+10 µs each): K split of hC, deferred norm, owner loads, AR prefetch 2 MB, expert prefetch, hC idle-WG
prefetch, MoE down prefetch. Findings: hC down is not limited by the WG count (17 or 32 WGs both ~9.3 µs
for 4.46 MB); the shared-expert WGs are the MoE critical path.

## Method notes

- **Stamps (in-kernel clock per WG) are the main tool**, but a stamp is also a scheduling barrier: compare
  with an unstamped build before attributing time.
- **Interleave A/B rounds and ignore ≤ 1%.** The same library read 147.8 and 148.8 µs on one box within
  a day while other users loaded the other cards.
- **Check the selection, not only the output**: every step was checked against dumps of the PR kernel
  (selection exact, logits exact, attention output cos ≥ 0.999996).
