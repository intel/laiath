# Achievable roofline: TPOT-tier penalty and targets

Two rooflines are used. The **raw roofline (no-penalty roofline)** is bytes per step / bandwidth, plus communication on several cards; older text calls it the ideal roofline or the pure ceiling, and the tools' fields `tpot_raw_ms` / `decode_bound_raw_tok_s` (legacy aliases `tpot_ideal_ms` / `decode_bound_ideal_tok_s`) carry it. The **penalized roofline** is the raw roofline lowered by the tier penalty below; **roofline %** always means measured / penalized roofline, and **no-penalty roofline %** means measured / raw roofline.

The raw roofline assumes that every kernel streams at full bandwidth. That holds for large models on low-bandwidth parts. It does not hold for small models on high-bandwidth parts. A decode step runs about 400-500 kernels, so the mean kernel time is about TPOT / N_kernels. When TPOT is a few ms, every dependent stage of the step moves only a few MB, small against the bytes in flight needed to fill the bandwidth (BW x memory latency), so ramp-up, tail and launch / host submission become a large share of the step.

Example: a 2B Q4_K_M model reads about 1.3 GB per token.

| Platform | Raw TPOT |
|---|---|
| ~105 GB/s iGPU | 12.6 ms |
| ~587 GB/s dGPU | 2.3 ms |

The same 75% target is routine on the iGPU and out of reach on the dGPU.

The fix keeps the target fixed and lowers the roofline instead. The raw roofline is multiplied by an efficiency taken from a tier of the raw TPOT. Batch and speculative width reduce the penalty, because the fixed cost is paid per step and shared by more tokens.

Calculator: `scripts/tier_penalty.py` (stdlib only).

## 1. Byte split per decode step

| Side | Contents |
|---|---|
| `ma` | Routed MoE experts: union over T = batch x verify width tokens, `E_union(T) = E x (1 - (1 - k/E)^T)` per layer. Plus batch x (attention KV read + recurrent / GDN / Mamba state). |
| `dense` | Every other weight read per step: attention projections, dense FFN, shared experts, router, lm_head, one embedding row. |

Weights are read once per step for the whole batch. KV and state are read once per sequence.

Top-k sparse attention layers (an indexer selects S = `attn_select_positions` positions per query) read only
`min(ctx, S)` KV positions per step, plus, once ctx > S, the indexer keys of every position and the selection index:
`kv_bytes_per_pos_sparse x min(ctx, S) + [ctx > S] x (indexer_key_bytes_per_pos x ctx + index_bytes)`
(`scripts/tier_penalty.py decode_kv_read_bytes`; SKILL.md "Sparse decode rule"). Pricing them as a dense read of the
whole context prices traffic that never happens: the bound comes out too slow and the roofline % too high. Prefill keeps the whole prefix (5a).

## 1a. Speculative round: the draft is part of the bound

With a verify width W > 1 (MTP, DFlash / block drafter, DSpark) the unit is one **round** = the verify step over W
rows + the draft that proposed them. A bound without the draft is too fast: on Qwen4-35B-A3B (B70) the MTP K = 2
draft is ~0.7 GB per round against ~4.4 GB of verify bytes (W = 3), and the draft LM head alone is 0.29 GB (4-bit shadow) to
0.54 GB (Q8_0) per call.

| Term | MTP (built-in MTP / NextN layers, K = W - 1 drafts) | DFlash / block drafter (one forward proposes the block) |
|---|---|---|
| draft calls per round | K, in sequence (catch-up over the accepted rows, then K - 1 chained 1-row calls) | 1 |
| `dense` += per call | MTP-layer non-expert weights + the LM head the draft route runs | drafter weights (GPU-resident tensors, not the file size) + the target LM head (one m-row pass for W - 1 rows) |
| `ma` += | routed experts: union over the catch-up rows + (K - 1) x union over 1 row; + batch x MTP-layer KV / indexer read per call | batch x drafter KV over `min(ctx, window)` |

- Price the MTP layers here `calls` times (`capability_probe.py --model-info` `mtp_*` keys). The target step keeps
  them once as before (AR basis unchanged), so an MTP round counts them once more than it reads them (~60 MB on
  Qwen4-35B-A3B, < 1 point).
- Count each weight once per call and only what the algorithm reads: never a dequantized copy, an f32 logits round
  trip or a second read of the same weight (those are implementation losses, reported apart).
- The head is the one the engine's draft route really runs (full Q8_0 vocab, a 4-bit shadow + exact rescore, or a
  vocabulary subset); say which.
- One tier penalty for the whole round: the tier at the round's raw time, the decay at T = batch x W (section 3).
- `accept_len` = measured tokens per round = sum(accepted + rounds) / sum(rounds); never `1 + K x rate` (a round
  may draft fewer than K).
- W is the width the run verifies (MTP: K + 1; DFlash2: the configured verify width, e.g. 3 or 5); A <= W always.
- `scripts/tier_penalty.py --spec-width W --accept-len A --draft-dense-gb D --draft-ma-gb M` (refused without the
  draft); the LAIATH gate: `roofline_basis.py --draft mtp|model`.

## 2. Tier table (per-card raw TPOT)

`t_raw = (dense + ma) / (BW x cards)` in ms (raw TPOT; `t_ideal` in older text), at the batch, context and width being graded. It is per card: tensor parallel shrinks the bytes per card, so the per-card TPOT drops into a stricter tier.

| raw TPOT (ms) | eta_ma (experts, KV, state) | eta_dense |
|---:|---:|---:|
| >= 20 | 1.00 | 1.00 |
| 10 | 0.90 | 1.00 |
| 5 | 0.80 | 0.87 |
| 4 | 0.78 | 0.84 |
| 3 | 0.74 | 0.80 |
| 2.5 | 0.72 | 0.77 |
| 2 | 0.70 | 0.73 |
| 1.5 | 0.66 | 0.67 |
| 1 | 0.57 | 0.57 |
| 0.75 | 0.50 | 0.50 |
| <= 0.5 | 0.40 | 0.40 |

- Between rows, interpolate linearly in log(TPOT). This avoids a cliff where a slightly longer context jumps a tier.
- Below 5 ms the rows follow `eta_dense = t / (t + 0.75 ms)` and `eta_ma = min(eta_ma of the coarse table, eta_dense)`. The loss is not a fixed cost per kernel: every dependent stage of a decode step (QKV, attention, o, gate/up, down) moves only a few MB, while filling the bandwidth needs about BW x memory latency in flight (~2 MB at 587 GB/s). A stage of S bytes runs at about S / (S + 2 MB); the smaller the model (the shorter the raw TPOT), the smaller S. 0.75 ms = 42 layers x 5 stages x 2 MB / 587 GB/s (MiniCPM5-2B, whose single-launch whole-step decode megakernel reached ~60% of the byte roofline at 2.7 / 3.0 ms, ~77% of these rows).
- Longer context raises the raw TPOT and so moves the step into a milder row: no separate KV term.
- Below 0.5 ms the 0.5 ms row holds and the gate prints `below_min_tier=1`: a missed target there needs an explanation in the report (stage bytes too small, dependency chain too long), not a further relief.
- Experts, KV and state take the larger penalty. They are scattered or paged reads, many small kernels and low parallelism at small T.
- Dense GEMVs are penalized too in the small tiers. In a small dense model they are small kernels as well. Penalizing only the expert and KV side would leave a 2B dense model almost unpenalized, because KV is ~13% of its bytes at 4K.

## 3. Decay with batch and speculative width

```
T = batch x verify width                        (verify width 1 for plain autoregressive)
d(T) = (1 - hw_eff(T)) / (1 - hw_eff(1))        hw_eff = [(1,0.70),(2,0.75),(4,0.80),(8,0.95),(12,1.0)]
     = 1, 0.833, 0.667, 0.167, 0 at T = 1, 2, 4, 8, >= 12 (linear in between)
eta' = 1 - (1 - eta) x d(T)
t_pen = (dense / eta_dense' + ma / eta_ma') / (BW x cards)
```

`hw_eff` is the multi-card skill's table. The same curve drives both skills.

Longer context, a larger batch or more experts all make the raw TPOT larger. That moves the step into a milder tier on top of the decay.

## 4. Multi-card

```
t_mc   = (ma / hw_eff(T) + dense) / 0.9 / (BW x cards)       (multi-card skill compute part)
t_step = max(t_pen, t_mc) + comm_ms                         (comm + host sync from the multi-card skill)
```

- Take the larger penalty; do not multiply the two. Both describe the same loss (small per-stage traffic and kernel dependencies against a large bandwidth), seen two ways.
- Single card: use t_pen alone.

## 5. Targets

| Phase | Target |
|---|---|
| Decode, autoregressive | 75% of the penalized roofline |
| Decode, MTP / DSpark / any speculative verify | 65% at any width |
| Batch | minus 1 point per extra concurrent sequence, at most minus 10 (AR floor 65, speculative floor 55) |
| Prefill | 60% of the **per-chunk prefill roofline** (section 5a) **at the measured prefill clock**, times the **chunk penalty** `chunk_eta(chunk)`. No tier penalty: the per-chunk model already carries the memory-bound parts, and the lower clock under a power limit lowers the compute terms. |

Notes on the table:
- The verify width changes only the decay, never the target.
- Decode targets are a percent of the penalized roofline.
- Speculative tok/s uses the accepted tokens per step (`accept_len`, upper bound = width).
- Prefill clock: `f_prefill` is the median clock of the prefill windows of the same run (every measurement, the acceptance run too; never a clock from an earlier run, the profile or a lock setting). Use the steady state, which is PL1 on a power-capped iGPU. `f_ref` is the clock the TF figure was measured or specified at. Only the compute terms scale with `f_prefill / f_ref`; bandwidth terms do not. No valid clock for any reason: assume `f_prefill / f_ref = 0.75` (`NO_CLOCK_FACTOR`, 25% below the reference) and say so next to the number.
- Prefill chunk penalty: a short chunk re-reads every weight for a few hundred tokens. MoE models (any routed experts; hybrid + MoE too): `chunk_eta` is 0.70 at a chunk of 512 tokens or less, 0.85 at 2048 and 1.00 at 4096 or more, linear in log2(chunk) between (1024 = 0.775). Dense models keep 20% of that loss: `1 - (1 - eta) x 0.2` = 0.94 / 0.955 / 0.97 / 1.00. The chunk is the one the measured run uses; a measurement at another chunk is not comparable (`scripts/tier_penalty.py --prefill-chunk N [--dense]`).

- **Prefill raw roofline (no-penalty roofline)** = the per-chunk model of section 5a (weights re-read every chunk, glue included, causal attention with the prefix, lm_head once, TP all-reduces) at the reference clock `f_ref`: no `chunk_eta`, no clock scaling. It changes with the chunk, so always report it together with the chunk. The penalized prefill roofline (the gate) = raw x `chunk_eta(C)` with the compute terms at `f_prefill / f_ref`.
- Chunk source: the chunk the measured run uses (run log, engine config). No chunk source found: the skill assumes 4096 (`SKILL_DEFAULT_PREFILL_CHUNK` in `scripts/tier_penalty.py`); the LAIATH gate uses the engine's arch default instead (`roofline_basis.py` `ARCH_PREFILL_CHUNK`, else 512).

## 5a. Prefill roofline per chunk (glue segments)

A prompt of L tokens runs as `n = ceil(L / C)` chunks; chunk k has `m_k = min(C, L - kC)` tokens. Per chunk:

| Term | Time |
|---|---|
| Weight GEMMs (re-read every chunk) | `max(2 x params x m_k / peak, weight_bytes / BW)`, dense and routed experts apart; experts read their union over the m_k tokens (`E x (1 - (1 - top_k / E)^m_k)`). Per-MMA peak ([`quantization-precision.md`](quantization-precision.md) section 3): the dense GEMM FLOPs that run as int8 x int8 under the engine's default activation policy (`d8`) take the int8 peak `P8`, the rest the bf16 peak `P`: compute = `(d - d8) x m_k / P + d8 x m_k / P8` |
| Glue (residual + RMSNorm or hyper-connection sites, rope, SwiGLU, MoE gather / combine) | `m_k x g_floor / BW` at every M, bf16 activations: glue ops fuse only among themselves, never into a GEMM / SDP; `g_floor` counts each glue segment between two GEMMs once at its boundary tensors (GEMM output read, next GEMM input write), no intermediates; a cast or an activation quant belongs to its glue segment |
| Attention, causal with the prefix | `max(4 x heads x head_dim x layers x A_k / peak, kv_bytes_per_pos x (kC + m_k) / BW)`, `A_k` = sum over the chunk's queries (positions `p = kC + 1 .. kC + m_k`) of the positions each attends. Dense causal: `A_k = m_k x (kC + (m_k + 1) / 2)`. Top-k sparse (QSA-style, each query attends `S` selected positions): `A_k = sum_p min(p, S)` (closed form below); the KV bytes stay the whole prefix (the selection reads it) |
| Sparse indexer (top-k sparse only) | chunks whose last position exceeds `S`: `indexer_flops_per_kv_pos x m_k x (kC + (m_k + 1) / 2) / peak` (the indexer scores every query against the whole prefix) |
| Recurrent state (GDN / Mamba) | `max(state FLOPs x m_k / peak, 2 x state_bytes / BW)` |

Sparse closed form: with `p0 = kC + 1`, `p1 = kC + m_k` and `lo = max(0, min(p1, S) - p0 + 1)` (queries that still attend their whole prefix), `A_k = (2 x p0 + lo - 1) x lo / 2 + (m_k - lo) x S`. A prompt that never exceeds `S` gives the dense value.

Peaks: `P` = the bf16 XMX peak, `P8` = the int8 XMX peak ([`hardware.md`](hardware.md) section 3). When no int8 peak is measured, `P8 = 2 x P` and the output records the source as assumed (`xmx_int8_source = "assumed:2x-bf16"`). Both scale with the prefill clock; bandwidth does not. Weight-only engines (W4A16 / W8A16) have `d8 = 0`: every GEMM at `P`.

### 5a.1 Hyper-connection (mHC) glue

A model with `HC` hyper-connection residual streams and a low-rank hc projection of width `r` (GGUF `{arch}.hyper_connection.count`, `{arch}.hyper_connection.low_rank`) keeps `HC x emb` residual values per token. Each of the two residual sites per layer (before the mixer, before the FFN) is no longer one residual + RMSNorm segment (`4 x emb x act`: read the block output and the residual, write the residual and the normed input). It is three glue segments around the hc `down` (HC x emb -> r) and `up` (r -> HC x emb) GEMMs:

| Segment | Reads | Writes | Bytes / act |
|---|---|---|---|
| combine + norm (before `down`) | block output `emb`, HC residual `HC x emb` | HC residual `HC x emb`, HC normed `HC x emb` | `emb + 3 x HC x emb` |
| low-rank activation (between `down` and `up`) | `r` | `r` | `2 x r` |
| collapse (after `up`) | HC gate `HC x emb`, HC normed `HC x emb` | sublayer input `emb` | `emb + 2 x HC x emb` |

Per site: `(2 x emb + 5 x HC x emb + 2 x r) x act`. The final output site stands in for the final norm (`2 x emb x act`) and is the same without the dead HC residual write: `(2 x emb + 4 x HC x emb + 2 x r) x act`, once per token. So

```
g_floor(HC) = g_floor(plain) + layers x 2 x ((2 + 5 HC) emb + 2 r - 4 emb) x act + ((2 + 4 HC) emb + 2 r - 2 emb) x act
```

The glue-only fusion rule holds: each segment counts its boundary tensors once; the HC normed tensor is written by combine + norm and read by both `down` (a GEMM input, counted in the GEMM) and collapse (counted here). The small per-site mixing logits (`HC` values per token) are not counted. Under TP the HC residual streams and the whole site are replicated on every card (they sit in `glue_replicated_bytes_per_token`, like the plain residual + RMSNorm site). Example: hidden 2048, 40 layers, HC 4, r 256, top-8 of 512-wide experts plus a 512-wide shared expert, bf16, no attention-rope term: `g_floor` 7,667,712 -> 13,714,432 B per token, replicated part 1,318,912 -> 7,365,632 B.

### 5a.2 Model-info keys

`capability_probe.py --model-info` (LAIATH) writes the v3 keys; the skill reads the same JSON. Optional keys (absent = the dense / bf16 / plain behaviour, bit-identical to the model without them):

| Key | Meaning | Producer |
|---|---|---|
| `attn_select_positions` | `S`, positions each query attends under top-k sparse attention; absent or 0 = dense causal | GGUF `{arch}.attention.indexer.top_k` |
| `indexer_flops_per_kv_pos` | indexer score FLOPs per (query, prefix position), summed over the layers | `2 x indexer q_proj width / KPOOL` (pooled keys, KPOOL 4 is an engine constant) |
| `gemm_int8_flops_per_token` | dense (non-routed) GEMM FLOPs per token that run int8 x int8 under the engine's default activation policy; default 0 | the engine's activation policy (not in the GGUF); weight-only engines leave it absent |
| `hyper_connection_count`, `hyper_connection_low_rank` | the HC streams and low rank used in `g_floor` (information only) | GGUF `{arch}.hyper_connection.*` |

Once per request: lm_head for the last token only (`max(2 x vocab x hidden / peak, lm_head_bytes / BW)`); never lm_head for every prompt token. `t_prefill = sum_k (...) + t_lm_head`; prefill roofline = `L / t_prefill x chunk_eta(C)`.

Glue fuses only among itself. A chain of glue ops between two GEMMs (residual add -> RMSNorm -> activation quant, silu x mul -> quant, rope -> KV write) fused into one kernel reads its inputs once and writes its outputs once; nothing fuses into a GEMM or SDP (an output tile leaves the chip before a norm has its full-row statistics, and a GEMM prologue cannot hold a row reduction). So the glue bytes are `M x g_floor` at every M, with no fusion discount by M. The M tier names only the launch regime of the glue kernels:

| Tier | M (tokens per forward) | Glue kernels | Glue bytes in the bound |
|---|---|---|---|
| D | <= 8 (AR decode, small verify) | launch-bound: fuse glue with glue (or the whole layer in one mono / mega kernel) to cut launches | M x g_floor |
| V | 9-64 (wide verify, batched decode, draft) | glue segments fused among themselves | M x g_floor |
| T | 65-511 (small-chunk prefill) | same | M x g_floor |
| P | >= 512 (prefill) | same | M x g_floor |

Tensor parallel (TP N, per-card peak and bandwidth): GEMM, attention, indexer, state and lm_head FLOPs and weight / KV / state bytes divide by N (column / row split, heads split); the residual + RMSNorm (or hyper-connection) glue is replicated on every card, the rest of the glue divides by N; each chunk adds the TP all-reduces, `m_k x 2 x hidden x act_bytes x layers / link_bw` (attention-out and MLP-out per layer; link_bw = the PCIe mode bandwidth of the multi-card skill section 3.2.1, default pix 57 GB/s, or a measured value). The chunk penalty and the clock rule are unchanged.

Launch overhead is not in the bound (the target assumes the fusion is done); report the measured launch share instead. Implementation: `scripts/tier_penalty.py --prefill-model-info F --prefill-tokens L --prefill-chunk C --xmx TF --bw GB/s [--clock X] [--xmx-int8 TF] [--cards N --link-gbps X]` (the "prefill model v3" block, byte-equal with the LAIATH gate; the gate test asserts that both give the same `t_s` and parts over dense, sparse, int8-split, hyper-connection and TP cases). Worked example (MiniCPM5-2B, 8145 tokens, 98.3 TF, chunk 4096): the flat `peak / (2 x all weights)` bound gives 372.7 ms (lm_head on every token, no attention); layer GEMMs 328.4 ms + causal attention 116.1 ms = 444.5 ms, plus glue at its floor (~59 ms at ~456 GB/s).

Every point carries two numbers. A % of roofline without its basis is not a result.
- **Roofline %** = measured / penalized roofline: the score. Targets, grading and the pass / fail verdict use it only. Report it with the penalized roofline, its tier and the target.
- **No-penalty roofline %** = measured / raw roofline: for analysis and for comparing cases with different penalties. It is always computed; whether a report shows it is the consumer's rule: an analysis report lists it next to the roofline %, the LAIATH harness keeps it in its trace / JSON and gives it to the user only on request.

## 6. Self-checks

| Condition | Meaning | Action |
|---|---|---|
| measured > raw x 1.05 | The byte basis undercounts | Invalid result; fix the bytes |
| measured > penalized x 1.05 | The tier penalty is too high for this case | Warning: record it, then revisit the tier row |

## 7. Report columns

| Metric | Raw roofline (no-penalty) | Penalized (tier, eta) | Target (pct x penalized) | Bottleneck |
|---|---|---|---|---|

Throughput targets are `pct x penalized tok/s`. Latency targets are `penalized TPOT / pct`.

## 8. Worked examples

These are illustrative byte counts at 4K context:
- 2B dense: 1.15 GB weights, KV 43 KB/token.
- 35B-A3B MoE: 0.8 GB dense, 1.4 GB active of 11.2 GB experts (top-k/E = 1/8), KV 20 KB/token.
- 27B dense: 16.4 GB weights, KV 16 KB/token.

Bandwidths: iGPU 105 GB/s, dGPU 587 GB/s (measured).

| Model | BW | B | W | raw TPOT ms | eta_ma / eta_dense | eta total | raw tok/s | penalized tok/s | target % | target tok/s | = % of raw |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 2B dense | 105 | 1 | 1 | 12.63 | 0.934 / 1.000 | 0.991 | 79 | 78 | 75 | 58 | 74% |
| 2B dense | 105 | 8 | 1 | 24.37 | 1.000 / 1.000 | 1.000 | 328 | 328 | 68 | 223 | 68% |
| 2B dense | 587 | 1 | 1 | 2.26 | 0.711 / 0.752 | 0.746 | 443 | 330 | 75 | 248 | 56% |
| 2B dense | 587 | 4 | 1 | 3.16 | 0.831 / 0.871 | 0.856 | 1266 | 1084 | 72 | 780 | 62% |
| 2B dense | 587 | 8 | 1 | 4.36 | 0.965 / 0.975 | 0.969 | 1835 | 1779 | 68 | 1210 | 66% |
| 2B dense | 587 | 1 | 2 | 2.26 | 0.759 / 0.793 | 0.789 | 885 | 698 | 65 | 454 | 51% |
| 35B-A3B | 105 | 1 | 1 | 21.73 | 1.000 / 1.000 | 1.000 | 46 | 46 | 75 | 34 | 75% |
| 35B-A3B | 587 | 1 | 1 | 3.89 | 0.776 / 0.836 | 0.796 | 257 | 205 | 75 | 154 | 60% |
| 35B-A3B | 587 | 4 | 1 | 9.82 | 0.932 / 0.998 | 0.940 | 407 | 383 | 72 | 276 | 68% |
| 35B-A3B | 587 | 8 | 1 | 15.00 | 0.993 / 1.000 | 0.994 | 533 | 530 | 68 | 360 | 68% |
| 35B-A3B | 587 | 1 | 2 | 5.97 | 0.855 / 0.919 | 0.869 | 335 | 291 | 65 | 189 | 56% |
| 27B dense | 105 | 1 | 1 | 156.81 | 1.000 / 1.000 | 1.000 | 6.4 | 6.4 | 75 | 4.8 | 75% |
| 27B dense | 587 | 1 | 1 | 28.05 | 1.000 / 1.000 | 1.000 | 36 | 36 | 75 | 27 | 75% |
| 27B dense | 587 | 8 | 1 | 28.83 | 1.000 / 1.000 | 1.000 | 277 | 277 | 68 | 188 | 68% |

Two of the columns:
- Speculative rows (W = 2) assume both drafted tokens are accepted (upper bound).
- For the MoE rows, the expert union grows with B, so the raw TPOT grows too.

Two dGPU cards (tensor parallel), B = 1, compute part only; comm is added afterwards:

| Model | per-card raw TPOT ms | penalty used | eta total | raw tok/s | penalized tok/s |
|---|---:|---|---:|---:|---:|
| 2B dense | 1.13 | tier | 0.600 | 885 | 531 |
| 35B-A3B | 1.94 | multi-card | 0.704 | 514 | 362 |
| 27B dense | 14.03 | multi-card (/0.9) | 0.898 | 71 | 64 |

## 9. Where the constants come from

They are experience values, not a calibration:
- the tier rows;
- the 75 / 65 / 60 targets (decode lowered from 80 / 70 on 2026-12-06);
- the -1 per batch, capped at -10.

Change them in one place: `scripts/tier_penalty.py` here, and the consumer's copy (for example a validation gate that implements the same formula). Keep the copies identical.
