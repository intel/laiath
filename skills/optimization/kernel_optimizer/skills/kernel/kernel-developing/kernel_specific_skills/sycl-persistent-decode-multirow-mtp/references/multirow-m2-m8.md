# Ordinary batch M2–8 on a persistent per-layer kernel

Context: the M=1 owner of `sycl-persistent-decode-layer` reused for M>1 (stock path already used a FULL
graph, so launch savings were small). First M>1 version, B1/B2/B4/B8 TPOT: stock 9.78/14.90/20.69/32.85 ms,
mono 9.19/15.49/25.01/47.48 ms.

## 1. Where the M=1 code becomes row-serial

| stage | M=1 code at M>1 | fix |
|---|---|---|
| MoE top-k | every WG did 22 full-WG reductions per row (GDN 1024 thr, QSA 512 thr), rows in series | one SG16 per row, reusing the parallel top-k already validated in the MTP owner; same ids/weights bitwise, same −inf/NaN/+inf rules |
| INT4 projections | narrow per-lane gathers, repeated unpack | 2D block reads of weights and activations + DPAS; same layout, group128, FP16 dequant boundary; reject unaligned shapes before submit |
| BA (narrow projection) | one SG per output column looping over M rows | different SGs of the WG take different rows; per-dot order unchanged, no new barrier |
| AR | send/wait/reduce on WG0's 128 threads | see §4 — moved out of the kernel for M>1 |
| MoE DOWN, gated norm, shared | per-row loop with two WG barriers per row; head work on few WGs; shared expert as scalar GEMV | M8-only multirow DOWN with SLM scheduling; others measured and mostly rejected |

GDN diagnostic cold layer (loopback) M1/2/4/8 ≈ 161/232/333/505 µs; at M8 the WG-max per stage was HC ~37/40,
QKV+BA ~73, GDN core ~68, router/shared/top-k ~104, routed UP ~87, DOWN ~70 µs. WG-max values locate work;
they do not add up to the critical path.

## 2. Cold-layer A/B of the candidates (same GPU, 3 alternating pairs, µs, negative = faster)

| candidate | GDN M2/M4/M8 | QSA M2/M4/M8 | decision |
|---|---|---|---|
| parallel top-k | −13.4 / −32.6 / −72.1 | −12.2 / −28.4 / −76.6 | keep |
| + Q4 block DPAS | −15.6 / −40.1 / −105.0 | −26.3 / −53.9 / −112.6 | keep |
| + routed UP magic unpack | −22.4 / −51.9 / −117.9 | −31.2 / −61.8 / −137.8 | keep |
| Q4/top-k + BA row-parallel | −19.6 / −52.6 / −132.3 | — | keep |
| Q4/top-k + multirow DOWN | −15.9 / −43.2 / −113.9 | −26.8 / −47.6 / −118.1 | M8 only (QSA M4 regresses) |
| Q4/top-k + pre-normalized Q/K | −16.3 / −37.6 / −101.7 | — | reject, no extra gain |
| Q4/top-k + GDN state rows4 | M4 −41.4 / M8 −99.1 | — | reject, M8 slower |
| Q4/top-k + routed UP DPAS | slower than baseline at M2/M4 | not better | reject (magic unpack wins) |
| shared expert FP16 DPAS (batched) | +27.9 / +25.2 / +33.5 | +8.4 / +19.7 / +20.7 | reject although math passed |
| deferred GDN final norm | +0.4 / +1.9 / +1.6 | — | reject |
| M8 DOWN dedicated schedule (final) | M8 −5.05 | M8 −4.87 | keep, M8 only |

Compute fixes alone: B8 47.71 → 40.96 ms TPOT. Predicted from cold layers (36 × 146.6 + 12 × 139.9 µs ≈
6.96 ms) vs measured ITL gain 6.85 ms — the cold-layer gains carried into the service. B4/B8 were still
slower than stock.

## 3. Split the layer: front → collective → tail → collective

For non-PLE GDN and QSA layers at M>1:

- Front part ends with the attention output projection writing the reducible input directly; the
  existing library collective reduces it; the tail part runs HC / MoE / injection and writes `out_block`
  for the second collective.
- QSA front keeps 512 threads / 256 GRF and all QSA cache/history semantics; the tail uses 1024
  threads / 128 GRF (doubling threads for attention would also double its SLM).
- Part 1 does not commit the epoch; part 2 commits. Every original phase is still reached once per
  decoder epoch; no new protocol, weight copy or intermediate buffer.
- Test fixture: independent control with the existing peer reduce; reducer epoch +2 per layer, compute
  control +1, so mailbox tags never repeat. Fixture timing is not production collective timing.

Same-service result (B1/B2/B4/B8 TPOT ms): stock 9.70/15.12/20.81/33.01 → GDN split 9.14/13.86/20.29/34.32 →
GDN+QSA split + M8 DOWN 9.13/13.46/19.32/32.21. Part of the gain is occupancy and compiler scheduling, not
only AR latency. M=1 keeps the whole-layer kernel; PLE layers are not split.

## 4. In-kernel AR at M>1 (real 4 GPUs, same FP16 accumulation order, all ranks bitwise)

- Original M>1 AR inside the GDN layer (1024/128): M8 ≈ 89–119 µs per AR, far above M1.
- Reusing the M1 tagged two-hop for M rows: M2/M4/M8 ≈ 31/68/134 µs — slower, rejected.
- 4 → 16 dwords per lane: M8 ~100 µs vs 89–98 control — no gain.
- 4 → 8 dwords per lane: 111 vs 116–119 µs, but the M1 control drifted 25–32 → 17 µs in the same run;
  not stable evidence, not kept.
- Owned-buffer AR (collective writes into the consumer's buffer, 3 ARs × M1–8 × 8 replays bitwise):
  B2 13.186 → 13.288 → 13.182 ms (+0.10 ms stable), B8 flat → rejected.

## 5. Correctness gates used

- Real 4-GPU oracle for GDN/QSA M2/M4/M8, 8 replays, cache and output SHA; bounded fault injection at the
  end of the fixture (health ≠ 0 there is intentional, do not report it as a failure).
- A fixture that enabled the next-layer prefetch without registering the neighbour layer was rejected by
  the pre-submit check; single-layer fixtures run with NEXT=0, the real service with NEXT=1.
- Full-layer CPU golden at M5 differed by 0.243 in one row for old and new kernels identically: the
  reference router had an exact FP16 tie (1.4501953125) between ranks 10 and 11, and a 0.00195 difference
  in the mixed input flipped expert 73 ↔ 434. Check MoE against the real intermediate input; do not call
  the full golden passed.
- After installation: selected-zebin per-wait ISA gates (UC, 32-bit atomics, GRF/spill/SLM/occupancy) for
  every part, four-rank `output_block` SHA after the performance runs, GSM8K-100 / BFCL-10.
