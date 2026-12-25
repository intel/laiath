# Case: Qwen3.6-35B-A3B decode layer as one kernel, 1 and 2 × B70

Layer = real layer 3 (first full-attention layer) of Qwen3.6-35B-A3B; weights fp8 e4m3 per-tensor
(vLLM online fp8; joint gate|up scale per expert); fp16 activations/KV; 32768 cached tokens + 1 new;
block 64; decode M = 1. Plain SYCL + DPAS (no ESIMD, no CuTe). Golden ULT = 3 rotating buffer
copies, warmup 20 / 800 iterations. Public final code: vllm-project/vllm-xpu-kernels#685.

## Design spec given up front (architecture statement by the user, 2026-10-23)

The POC did not search for the architecture; these were the user's instructions, and the
measured results above/below are what the hand-written kernel achieved inside them:
- WGs resident for the whole call (baseline 32 WG = 32 Xe cores; more only if threads AND SLM fit;
  large GRF allowed); inside a WG SLM + barriers/fences, across WGs global atomics;
- intermediate activations stay in registers/SLM, global memory only for cross-WG reductions;
- dense GEMVs = TP inside the card, routed experts = EP inside the card, attention split along the
  KV (DCP-like);
- weights fp8 e4m3 per-tensor, w8a16 (vLLM online fp8);
- roofline method (user-corrected 2026-10-26): byte roofline at the measured BW plus an explicit
  comm term for the two all-reduces.
Ideas found during the work itself (preload after signal, PRT, KPF, contiguous AR blocks, dual
16-bit tags, the RoPE table) are in the adopted-steps table.

## Results

| step | per layer | note |
|---|---|---|
| TP1 roofline | 211 µs | 123.8 MB at 587 GB/s |
| TP1 vLLM, fastest separate-kernel stack, graph on | 361–367 µs | fmha 212 + reduce 13 µs (54% BW), GEMVs ~109 µs, glue ~36 µs |
| **TP1 mono** | **265.4 µs (79.5%)** | 2026-10-23 |
| TP2 rank-0 shard, no comm | 153.4 µs | vLLM same shard 175–178 µs |
| TP2 vLLM (XCCL, graph on, 8L vs 12L delta) | 196.5 µs | 2 XCCL ARs 17–19 µs per layer |
| TP2 mono, 2 cards, first version | 161.5 µs | 2026-10-26 |
| TP2 mono v4 | 159.1 µs | gm02 + MOE2 |
| **TP2 mono v5** | **154.9 µs** (6 layouts 154.1–155.8) | KPF; single card no-comm 147.4 µs |
| GDN+MoE layer TP2: vLLM / mono | 134 / 99.5 µs | 2026-10-29 |

At TP1 nearly all of the gain was attention (mono non-attention ~137 µs vs ~142 µs separate);
at TP2 rank-0 the attention gap shrank to ~9 µs (vLLM fmha reaches 513 GB/s with 1 kv head) and
the rest is ~35 µs of glue removed minus ~23 µs of hand-off waits.

Unprofiled cumulative stops of v5 (single card, no comm): start→C_QKV 14.4, q-norm 1.3, KV loop
57.0, SG barrier 7.7, combine+gkv 6.2, merge 12.6, o + PRT 11.0, router..gate|up 34.9, down 7.6 µs.

## Adopted steps (chronological)

| version | change | per layer |
|---|---|---|
| TP1 v1 | straightforward resident kernel, XVE attention | 469 µs |
| | DPAS attention (M = 8 q heads per kv head) | 305 |
| | o_proj rows preloaded into registers **after** the signal | 290 |
| | q rows first + gate/k/v during attention + RoPE table | 281 |
| | dynamic gkv tickets | 278 |
| TP1 v19 | SLM-staged router/shared during the merge wait, static+dynamic gkv, row-pipelined q/gate_up GEMVs, EP-fused MoE | 265.4 |
| TP2 | push all-reduce: per-SG 2-row sends (~1000 writes/card) | 12–16 µs per AR |
| TP2 | one contiguous 64-row block per WG | ~4 µs per AR → 161.5 |
| TP2 | PRT (router/shared partials on the AR rows, deferred RMSNorm) + S7 split | −5.6 µs of the 20.4 µs chain |
| TP2 v4 | gm02 (2 gate/k/v rows per SG loaded after the attention loop) + MOE2 (64 output rows per WG; down rows of 8 experts + shared after routing) | 159.1 |
| TP2 v5 | KPF: after signal C_QKV each SG pair L2-prefetches tile 0 of its K page (16 rows) | 154.9 |

Production (#685) added: batched 2/4/8-row and verify kernels (DPAS GEMVs), dual-16-bit-tag
mailboxes, fail-stop, bf16, long-context passes, candidate top-k exchange, MTP prologue. The batched,
verify, MTP and candidate parts, with their TPOT / step-period tables, are in
[batched-and-spec-decode.md](batched-and-spec-decode.md).

## Falsified (all relative to the named base; layout-sampled where stated)

| idea | base | result |
|---|---|---|
| L2 prefetch of weights | TP1 | prefetch sends cost DRAM time and fence waits |
| down-row preload at routing | TP1 (before MOE2) | whole kernel slower (later MOE2 variant won at TP2) |
| full-256-dim attention per SG | TP1 DPAS | 142 vs 136 µs |
| DPAS GEMV for gate_up (M = 1) | TP1 | 37.7 vs 35.5 µs |
| other KPF row counts, KPF at start, L1 hint, V-tile / 2nd K prefetch | v5 | flat or worse (layouts) |
| q preload (QPRE) | v5 | flat |
| o rows in registers during attention (OWB) | v5 | spills, 171 µs |
| o L2 prefetch at attention tail / o load after C_ATT | v5 | 165+ / 159.5 µs |
| RTOPK (parallel top-k ranking) | v5 | 165.5 µs |
| redundant merge, barrier/fence variants, o split, gkv mid/rows sweep, late down, L3 hints | v5 | flat or worse |
| top-8 parallel rank | production | +11.9 µs |
| 64-bit key single reduction | production | +3.2 µs (int64 emulated) |
| one global ticket for dynamic attention pages | v4 | +20–38 µs (L2 serialization) |
| cross-layer fusion of GDN layers (grid sync between layers) | production | no gain |
| next-layer L2 prefetch | production | +40 µs/layer (counter-example on another base: bounded prefetch inside TP4 all-reduce waits, see `dataflow-and-overlap.md`) |
| register preload of the next layer | production | spills |
| lm_head inside the megakernel | production | already ~596 GB/s, no bytes saved |

## What a strong general model did not find by itself (observation: 3 no-hint trials, 2026-11)

Three no-hint attempts (an LLM agent with a compile/test harness, 3.5–5 h each, same layer, TP2)
reached 182–216 µs/layer (vs 157.9 µs for #685 measured the same way). Found independently in at least one attempt: one WG
per Xe core, DPAS attention, local-only polling, contiguous AR writes, a tag scheme against torn
peer writes (one attempt arrived at 16-bit tags after measuring that 64-bit peer stores tear). Never found: PRT (ownership + deferred RMSNorm), preload *after* signal
(a preload before the barrier was tried and reverted because the barrier waited for it), 256 GRF
layout (stayed at 128 GRF with spills), in-card EP for the MoE, the RoPE table. These are the
rules a design agent should apply first.
