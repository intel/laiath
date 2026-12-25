# Dataflow, ownership and overlap inside the layer kernel

Worked case: Qwen3.5/3.6 MoE 35B-A3B decode layer (hidden 2048; attention 16 q / 2 kv heads of
256, partial RoPE 64 dims; GDN 16 key / 32 value heads of 128; 256 experts, top-8, expert and
shared intermediate 512). TP2 = per rank 8 q / 1 kv heads, half of every sharded weight.
Public code: vllm-project/vllm-xpu-kernels#685, `mono_layers.hpp`.

## Stage map (one row; TP2; 32 WG × 512)

```
front (attention)                         front (GDN)
 S1 q rows (2/SG); warm L2 with K tiles    S1 in_proj q|k|v rows (4/SG)
 S2 q/k norm + RoPE; attention split        S2 conv1d+SiLU, L2 norm, gated delta rule
    along the context, SG pair per range,      (state in registers)
    DPAS QK^T and PV                        S3 gated RMSNorm -> o (SLM)
 S3 merge partials + new token, sigmoid
    gate, KV write; S4 o -> SLM
tail (shared)
 o_proj / out_proj: 64 rows per WG  -> AR #1 on the same 64 rows
 residual + RMSNorm partial; router + shared gate|up partials on the WG's own 64 rows   (PRT)
 S5' fixed-order reduction of partials -> logits, top-8, shared slice, gate
 S6 routed gate|up (w13 [E][K][N]) + shared expert, SiLU*mul (WG = (expert, column quarter))
 S7 down for this WG's 64 output rows -> AR #2
```

## Ownership rules

- **Make one stage's output split the next stage's input split.** o_proj is split by output rows
  (64 per WG); AR #1 is done per WG on exactly those 64 rows; the residual add and everything that
  is linear in the normalized vector is then computed on those rows without another hand-off.
- **PRT (partial-row tail)**: RMSNorm needs the full-vector sum of squares, but
  `router(x * rs * (1+w)) = rs * router(x * (1+w))` — so each WG computes the router logits and the
  shared expert gate|up partial dots over its own 64 rows of the *un-normalized* `(1+w) * res`,
  plus its partial sum of squares; after one hand-off, S5' reduces the partials in a fixed WG order
  and multiplies by `rs`. This removed a gather → norm → GEMV chain from the critical path
  (5.1 µs of the 5.6 µs chain cut in the POC). The next-stage weight columns (`load_prt`: router fp16
  and shared w13 fp8 blocks of the WG's 64 columns) are preloaded into registers before AR #1.
- **MoE inside the card is expert-parallel**: after top-8, WGs take (expert, column quarter) tasks
  for gate|up; down is split by output rows (64 per WG, the down rows of all 8 experts + shared
  preloaded). This is EP inside one card, TP across cards.
- **Down-projection rows of all experts are loaded right after routing** (MOE2 in the POC); h is
  exchanged via global after gate|up.
- **Fixed-order reductions everywhere** (partials summed in WG order; AR as rank0 + rank1 on both
  ranks): both ranks then produce bitwise identical outputs and choose identical experts, which
  removes a whole class of TP divergence bugs.

## Overlap: what to issue while waiting

| while waiting for | preload | effect |
|---|---|---|
| the attention / mixer to finish | o_proj rows into registers (after the signal) | 305 → 290 µs (TP1) |
| attention | gate/k/v rows (2 per SG) loaded after the attention loop, dots after the in-WG combine (gm02) | part of v4 159.1 µs (TP2) |
| AR #1 | router + shared gate|up column blocks (PRT) | part of the 5.6 µs chain cut |
| routing (top-8) | down rows of the 8 experts + shared | MOE2, part of v4 |
| C_QKV hand-off | each SG pair L2-prefetches tile 0 of its K page (KPF, 16 rows) | v4 159.2–163.7 → v5 154.1–155.8 µs (6 layouts) |

Rule: a load issued **before** a release fence makes the fence wait for it; a load issued **just
before a poll** delays the poll (seen with prefetch before a hand-off poll in batched kernels);
any o/extra load before the attention merge steals bandwidth from straggler WGs. Preloads that
spill registers cost more than they hide (o rows held in registers through attention: 171 µs vs 155).

**Counter-example to the case-1 negative "next-layer L2 prefetch +40 µs/layer"** (observation,
second kernel family, [case-qwen38-tp4-int4-awq.md](case-qwen38-tp4-int4-awq.md)). At TP4,
after a WG publishes its all-reduce payload, the sub-groups that do not carry the transport
(SG5..63 of 1024 work-items) L2-prefetch weights for the next stage. These are the FP16 HC DOWN
rows the next HC will read, ~6.6 MB unique, mapped to the same WG/task split as the consumer.
They can also take the next layer's DOWN (3.3 MB) and half of its QKV rows (2.7 MB), through
pointers registered between adjacent layers. The window is sized to what one all-reduce wait
can stream (TP4 all-reduces are long: ~10–13 µs × ~600 GB/s ≈ 6–8 MB). It ships as part of the
default "common profile". Their isolated measurements: −0.154 ms and −0.065 ms per step in two
cases, while the same `prefetch_hint_L2` inside a saturated stream was 0.05–1.3 µs slower for every
segment length (`../../../kernel_basic_skills/sycl-simt-codegen/references/sync-fences-polling.md` §6).
Why the two results differ (bases): case 1 prefetched the next layer's whole first stage at TP2
(~4 µs waits), from every sub-group, at the layer boundary, and contended with the current stage.
Case 2 prefetches a bounded, consumer-shaped window, only after publication, from idle SGs,
inside a long wait. Rule that covers both: prefetch only fixed-address weights, only after
the release, sized ≤ wait × BW, from SGs that are not on the critical path.

**In-flight weight banks** (case 2, opt-in, no isolated number): issue the current 512 B weight
bank before the activation bank that it multiplies, then consume both (routed UP, QKV). There is
no next-iteration bank, no extra barrier, and no repacking. This is the same "loads in flight
before use" idea as software pipelining, at one bank of depth.

## Attention at decode (fp16 KV, 8 q heads per kv head)

- XVE attention was compute-bound (208 µs even cache-resident, TP1 32K) → DPAS 8×16×16 with M = 8 =
  q heads per kv head: 135 µs; final kernels use 2D block loads for K/V tiles of 16 tokens.
- Split along the context: each sub-group pair owns a contiguous token range (one-row kernel: 80
  tokens of each 40,960-token pass; longer contexts take further passes — the first version only
  read the first 40,960 tokens, which a residual-dominated test did not catch).
- Batched kernels: static chunks for short/equal contexts, per-row dynamic units for long unequal
  ones (≥96K cached tokens).
- RoPE: `sycl::cos/sin/pow` with arguments ~32768 cost ~16 µs on the critical path → precompute a
  32-entry table once per step (stage 0).
- KV streaming already ran at ~576 GB/s; the attention-phase loss was q-norm, combine and tail
  waits, not the stream.

## GEMV inside the kernel (M = 1)

- fp8 weights in vLLM's `[K, N]` view are read as `[N][K]` rows, 16 fp8 per lane (uint4), fp16
  products, fp32 accumulation, software-pipelined (next batch's loads before this batch's math).
- Activations in SLM in a permuted order matching the fp8→fp16 unpack (`store_perm`: swap bits 0
  and 1 of k), so the unpack needs no shuffles.
- Batched rows (2/4/8): every GEMV as DPAS with activations as A (rows zero-padded to 8) and
  weights as B; routed `[K][N]` experts via 2D block reads with the u8 transform.
- Bandwidth-bound GEMV: first check that every 64 B line is used whole and fetched once, then
  think about prefetch (SGLang port: 64 K × 2-row tiles with 4 blocks in flight fixed a 4% loss
  that moving scales/prefetches did not).

## GRF and SLM

- 256 GRF per thread: one 512-work-item WG per core uses all thread slots anyway, so the large
  register file is free and holds the cross-hand-off preloads.
- Per-layer arguments read from global inside the fused kernel spilled ~170 GRF; passing them by
  value as kernel arguments did not.
- SLM holds activations (natural + permuted copies), partials, o; B70 SLM per WG is 128 KB.

## Tried without gain (each on one base — "no gain from that base", not "never helps")

Cross-layer fusion of GDN layers into one kernel with a grid sync: no gain (production kernels,
2026-11-02). Next-layer L2 prefetch: +40 µs/layer (same base). Register preload of the next
layer: spills (same base). DPAS for the M=1 gate_up GEMV: 37.7 vs 35.5 µs (TP1 POC). Full list
with bases: [case-qwen36-tp2-b70.md](case-qwen36-tp2-b70.md).
