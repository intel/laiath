# INT4 GEMV phases inside the persistent kernel (SIMT)

## 1. Unpack

- Signed S4 (routed experts): `(packed & 0x000f000f) ^ 0x64086408` → two FP16 `1024+8+s`, subtract
  1032. Offset-encoded S4 (`nibble−8`, router) must **not** get the XOR — reusing the routed
  formula there made all 512 values wrong (CPU exhaustive check).
- Pre-biased XOR8 nibbles + dword re-layout at load time cut format MOVs per 16 weights
  59.25→11.25 and bit ops 32→16.5: hot 8.32→6.41 µs, cold −0.99 µs (1024 thr) / +0.52 µs (512 thr).
  Rejected for production (needs a loader change for every consumer, cold gain too small).
- Remaining per-16-weight cost after that: 10 HF→F32, 16 magic subtracts, 16 scale MULs, 16 FMAs.

## 2. Scales are a first-class cost

W/X/S ablation (K512, cold read-only, 1024 thr): normal 9.88, NULL-W 7.90, NULL-WX 5.84,
NULL-WS 7.06, NULL-WXS 5.18 µs. Nulling scales removes 0.8–2.8 µs per stage.
- Two extra `d16u32` scale loads per iteration were the whole ~10 µs regression of a K640 bank.
- Lane-0 scale read + SG broadcast: +0.73 µs (QKV) / +0.16 µs (UP).
- Lane-distributed scale read + broadcast: best standalone (UP −0.74 µs), but all 4 full-layer
  candidates regressed (+0.16…+1.69 µs). Ablation deltas cannot be summed into E2E gains.
- Not yet tried on this INT4 base: a physical scale+weight co-located format.
  **Superseded (2026-11-16)**: the old "never duplicate persistent weights" was a capacity trade-off at that time,
  not a ban. The original layout can be kept for other consumers while a derived packed weight is stored for the hot path,
  counting VRAM, conversion, reload, and fallback costs; see [FP8 layout counter-example](fp8-dataflow-and-layout.md).

## 3. Accumulation order and gates

- At that time, the FP32 summation-tree change used an independent math tolerance (atol 1e-3 / rtol 4e-3).
  **Correction (2026-11-16)**: this tolerance alone cannot approve routing/generation changes for other models. When exact
  equivalence is required, keep the canonical order; when numerical changes are allowed, intermediate values and model acceptance are still required; see
  [mono math contract](mono-correctness-contract.md).
- Keep scale application and FP16 output boundaries unchanged; removing an intermediate FP16
  rounding (e.g. deferred norm) is a numerics change and needs model-level checks (GSM8K etc.).

## 4. What did not fit M=1 INT4

- FP8-reference "half-pair" multiply: +0.96 µs cold GDN.
- DPAS for M=1: +17.7 µs GDN / +5.5 µs QSA cold.
- SLM activation publish / pre-permutation: +4.1 / +5.2 µs (98 extra scalar SLM reads).
