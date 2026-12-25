# MTP verify and draft on the persistent kernel

## 1. Geometry and state

- Target verify: B requests × T = K+1 tokens (B×T ≤ 8). The first draft pass also has B×T rows; serial
  draft passes have B rows.
- Tokens inside a request are causal: GDN state advances token by token, PLE keeps per-token state, QSA
  history is appended; accepted length differs per request and rejected tokens roll back. B2×T4 is
  **not** B8 independent decodes — never relax the ordinary-batch eligibility to cover verify.
- Draft layers carry their own prologue (two norms, two FP16 FCs, HC) and final HC inside the draft QSA
  kernel; some M1 specializations are guarded by `MP==1 && !Mtp`, so ordinary M1 timing is not serial-draft
  timing.

## 2. The target must use the multirow owner

A separate older verify owner was used by MTP target while ordinary batch got the new multirow owner.
Result with real text: acceptance equal (B1 3.556 vs 3.524, B2 3.519 vs 3.552), but per-round chunk interval
21.1 vs 22.2 ms (B1) and 28.1 vs 33.9 ms (B2) → mono MTP was 5% / 19% slower than stock.

Fix (opt-in): when the original verify eligibility holds and B×(K+1) ≤ 8, run target layers with the batch
owner — front → collective → tail → collective for non-PLE GDN/QSA, full kernel for PLE, all tokens /
accepted / metadata / cache arguments passed through. B2/K3 10.09 → 7.44 ms in isolation; installed K3 B1
5.953 → 5.737, B2 8.580 → 7.474, K4 B1 5.556 → 5.168 ms vs stock.

Later additions (exact packed-half INT4 decode, candidate sampling, first-draft row pruning) → final K3 B1
5.256, B2 7.256, K5 B1 4.901 ms.

## 3. First draft pass: compute MoE only for rows that are read

The first draft pass must process all B×T rows (they feed QSA/GDN caches), but `_prefill` samples and feeds
back only rows `last_token_indices[:B]`. Keep prologue / HC / QSA / cache / communication for every row; run
MoE only for selected rows.

- Pass the GPU view of `last_token_indices` as an extra tensor (keep the old 9-tensor ABI); selector
  views held by the workspace, no Python / H2D / sync during replay.
- Only valid with a single MTP layer (otherwise unselected rows become cache input of the next layer); not
  for ordinary batch or target.
- Duplicate selectors: one owner writes; −1 writes nothing; out-of-range → bounded exit with a health code.
- Separate child owner for the pruned pass; weights/caches aliased, scratch/graphs separate; cache-phase
  reset must visit the child owner too.
- Cold layer B1 T4/T6/T8 ≈ −87/−222/−316 µs; B2 T2/T3/T4 ≈ −44/−152/−247 µs; same GRF256 / SLM 37952 /
  private 512, no new spill. Service: B2 K3 7.368 → 7.221 ms, B1 within noise.

## 4. Per-round accounting and roofline

- Effective TPOT ≈ (verify + all draft passes + sampling/state/exposed host) / acceptance length.
- Same-service device clock, K3 rank 0, per verify round: B1 target decoder 13.897 ms + outside 4.595 ms =
  18.494 ms; B2 17.900 + 5.454 = 23.341 ms. "Outside" contains draft, lm_head, sampling, embedding; it is
  not host idle.
- lm_head is a hard byte cost: one target + K draft heads per round, FP16; measured M1–8 head 534–541 µs =
  588–595 GB/s (at the stream limit). Local top-1 removes logits traffic, not head weight reads.
- Do not divide MTP TPOT by the M=1 roofline (5.803 ms) and do not reuse an old AR model; a valid MTP (c)
  needs the current split collective, route distribution, draft cost and head. A stale byte model with
  current acceptance gave ~1.98 ms/token (38% "efficiency") — an order-of-magnitude check only.
- A TP2 FP8 reference's ordinary-decode TPOT is not an MTP number; compare MTP only at the same K, input
  and acceptance.

## 5. K sweep (installed, B×(K+1) ≤ 8, mono vs stock)

K1 B1–B4 −11…−16%; K2 B1/B2 −10.6/−15.9%; K3 B1/B2 −10.9/−13.8%; K4–K6 B1 −7…−9%. Best B1 here was K5
(4.98 ms); larger K does not keep improving. Max model length differed for one K, so this is not a strict
K ranking.
