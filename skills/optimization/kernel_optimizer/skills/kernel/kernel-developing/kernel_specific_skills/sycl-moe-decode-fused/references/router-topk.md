# Router GEMV + top-k in SYCL

Code: `csrc/moe/moe_router_decode.cpp`, `csrc/xpu/grouped_gemm/gemma_moe_fused_interface.cpp:41-103`,
`csrc/qwen38/moe_sycl.cpp:199-223`, `fp8.cpp:247-300` (all copied in [`../../sycl-persistent-decode-layer/assets/source/`](../../sycl-persistent-decode-layer/assets/source/README.md)).

## 1. One launch, last WG does top-k (no grid barrier)

Every WG writes its logits, does a device-scope release fence, then `ticket.fetch_add`; the WG that draws
the last ticket runs top-k and resets the counter itself — nothing passed from the host, no WG waits.
Counters are per queue (`static unordered_map<queue*>`), first allocation does `memset().wait()` ⇒ warm up
before graph capture.

## 2. GEMV decomposition

WG of 32 SGs; each SG = 4 experts × one 128-wide K block; 16 SGs cover K=2048. Issue W loads first; read x
once for the 4 experts; `group_load` striped. M maps to compile-time MR (M5–6 → 3, M≥7 → 4).
Compiler traps: writing elements of a `sycl::vec` kept it in private memory — use a plain array
(`Scalar8`); `?:` on aggregates also goes through memory — use index clamping.

## 3. Keys and selection

- Key = `order16(logit) << 16 | (0xffff − e)` (ties → lower id); logit first rounded to the input dtype to
  match the unfused semantics. Order mapping: negative → invert all bits, positive → flip sign bit, ±0
  normalized.
- top-k ≤ 8: each lane `sort8`s its keys, then a 4-level `permute_group_by_xor` bitonic merge — every lane
  ends with the full top-8. top-k ≤ 16: repeated argmax.
- 512 experts (Qwen3.8): SG32, 16 keys per lane, key `order16 << 9 | (511 − id)`, one
  `reduce_over_group(max)` per round; non-finite → ids = r, probs = NaN. 3.93 µs vs 5.43 µs.
- Softmax only over selected entries; full denominator only when renormalize = false.

## 4. Matching a Triton reference exactly (Gemma)

One WG per token, 128 lanes = 128 experts; 64-bit key = flipped float bits + expert id, rank counted in SLM;
max excludes NaN; softmax via `exp2(x * log2e)` times the active per-expert scale. FP16-internal top-k
picked different experts at near-ties (GSM8K 5/5 → 4/5); FP32-internal restored 5/5.

## 5. norm + router fusion with in-place outputs

No spin: each WG reading its row group of x/residual increments `reads_done[rg]`; the last reader writes
`normed_out` / `residual_out`. Only exact same-view in-place pairs are allowed (`normed_out == x`,
`residual_out == residual`); any other overlap is rejected. On Gemma a single-launch norm+router+top-k was
−0.10 ms graph-off but **+0.26 ms graph-on** (regression); a Gemma-specific sycl-tla router gave eager TPOT
34.34 → 31.78 ms.
