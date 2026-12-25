# Quantized-KV Attention — Footprint, Prefill, Quantization & Guard Rails

Extracted from `SKILL.md` for `quantized-kv-fused-sdp`.

### 1.6 Per-thread footprint discipline (avoid the spill cliff)

The fused body carries a heavy per-thread register footprint (fully-unrolled
256-element 3-bit unpack + one-time FWHT + `qhpt × HD` output regs). Hard-won
rules baked into the code:

- **Production dispatch instantiates ONLY the qhpt the engine pins** (seq_q=1→2,
  2→4, 3→6, 4→4). qhpt=8/12/16 hit an IGC register-allocation cliff; out-of-table
  shapes return `rc=1` and the caller falls back to decompress + bf16 SDP. A
  qhpt sweep at the 32K hot shape showed a large step-function regression once
  the per-thread footprint crossed the doubleGRF spill cliff between the
  in-table qhpt values and the next one up.
- **No long-lived hoisted state** in the per-token loop. Causal-mask temps
  (`qi_local`, `ki_vec`) are re-declared per token even though it looks
  redundant — hoisting them above the loop tripped a doubleGRF spill at the
  production qhpt value. The softmax-block mask is rebuilt locally rather than
  reusing the kq_out-block `causal_mask` for the same reason.
- **cs ladder** (derived from a threshold sweep): ≤4K→128, ≤8K→256,
  ≤24K→512, ≤48K→1024, else→2048. `sp_blk = cs` (no-SLM) beats `cs/2` (SLM-on)
  clearly at the 32K hot shape once cooperative dequant is wired.
⇒ `intel-gpu-kernel-opt` (roofline + occupancy), `sdp-hd256` (HD=256 reg pressure).

### 1.7 The SKIP_DEQUANT attribution probe

A `SKIP_DEQUANT` template param + `…_no_dequant` FFI entry synthesize K/V from a
single loaded byte while **preserving the block_load shapes** (identical LSC
traffic), feeding the synthesized value into the QK·V chain so IGC cannot DCE
the load. This is how the dequant-compute cost was isolated from the SDP shell
(a 3-way TQ / TQ-no-dequant / bf16 comparison probe).
**Pattern worth reusing: to attribute "memory vs compute" in a fused kernel,
keep the loads, fake the math, prove the dependency chain survives.**

---

## 2 — PREFILL: reuse the fused kernel, batched

`prefill_from_pos` formerly decompressed TQ KV to scratch then called
`fa_decode_sdp_with_paging` with null block_table/pool pointers — which broke
once the flat KV backend was removed (paged multi-Q kernels require valid
device pointers). The fix (`611de0d1`): dispatch the **same fused v2-LGRF TQ
kernel** used by decode, processing queries in **batches of 4** (same pattern
as `batched_n_sessions` decode). This *avoids the separate decompress pass
entirely* — no regression, less traffic. Prefill K/V are compressed per chunk
via `turboquant_compress_{keys,values}_paged` as they are written
(`forward.rs` §prefill TQ-paged write path). ⇒ `sdp-kernels` (paged KV,
GQA, chunked-prefill batching).

---

## 3 — QUANT: compress / decompress kernels

Files: `turboquant_compress.cpp` (flat), `turboquant_paged.cpp` (paged — same
math, block_table indirection), `turboquant_decompress.cpp`. WG mapping: **1 WG
per (head, position), 256 work-items (one per HD element)**.

### 3.1 Cooperative butterfly FWHT in SLM

Each work-item owns one of the 256 dims. The Hadamard transform runs as a
log₂(256)=8-stage butterfly over SLM, partner = `lid ^ stride`:

```cpp
for (int stride = 1; stride < 256; stride <<= 1) {
    float my = slm[lid]; int partner = lid ^ stride; float pv = slm[partner];
    group_barrier(g);
    slm[lid] = (lid & stride) ? (pv - my) : (my + pv);   // (lo+hi, lo-hi)
    group_barrier(g);
}
float rotated = slm[lid] * FWHT_NORM;                     // 1/√256
```

This is the **same op** as the in-register FWHT in the decode kernel (§1.1) —
Hadamard butterfly is its own inverse up to global 1/N. ⇒ `esimd-lsc-slm`,
`esimd-nbarrier-pipelining`.

### 3.2 Per-vector RMS scale (the correctness keystone)

Lloyd-Max centroids are tuned for σ = 1/√256 = 0.0625, but RMSNorm→RoPE output
fed to `fa_k/fa_v` has per-element σ that can be well over an order of
magnitude larger. Without rescaling, the vast majority of post-FWHT K elements
saturate to the outer centroids — the quantizer collapses to near-1-bit. Fix:
cooperative sum-of-squares reduce → `rms`, store `scale = rms / (1/16)` as
fp16 per (head, position). Decode reconstructs `K_recon = centroid · scale`,
giving the vLLM-equivalent `score = ‖x‖ · dot(q_unit_rot, c) · (1/√D)`.

- **K** also gets **norm correction**: divide the centroid-lookup vector by
  ‖C‖₂ so the centroid direction is unit-norm before the per-vector scale —
  fixes quantization-induced norm drift per layer (mirrors vLLM `_nc` preset).
- **V (k3v4)**: per-vector min/max → uniform 4-bit, `scale = (vmax−vmin)/15`,
  store `(scale, zero=vmin)` fp16 pair; dequant `val = idx·scale + zero`.

These design points yield cossim indistinguishable from bf16 (fp32 reorder
noise only) across the shapes measured. **Do not "simplify" the per-vector
scale or norm correction away — they are why TQ is near-lossless, not a
tuning knob.**

### 3.3 Cooperative bit-packing

3-bit K: each of the 96 packed-byte work-items (`lid < 96`) computes its byte
by scanning the ≤3 source 3-bit indices that overlap its 8-bit window
(bit-exact overlap math, no branches in the inner accumulate). 4-bit V: byte
`lid` packs `idx[2·lid] | (idx[2·lid+1] << 4)`. ⇒ `gemv-gguf-quant` (bit-pack
layouts), `esimd-lsc-slm`.

---

## 4 — Extractable patterns (reusable beyond TQ)

1. **Fuse dequant into the consumer kernel** — never round-trip a decompressed
   tensor through DRAM when the consumer can unpack inline.
2. **Transform-on-the-other-operand** — when one operand carries an orthogonal
   transform, move it to the small/once-loaded operand (FWHT-on-Q once vs
   IFWHT-on-K per token).
3. **Publish small shared tables to SLM once + gather** — replaces deep
   per-element merge chains (slm_gather over an 8-entry centroid table); see
   §1.2 for *why* this beats a register-only merge tree on Xe2/Xe3
   specifically (no efficient variable-length register select).
4. **Cooperative slice + barrier + reload** — when N threads redundantly compute
   the same per-token quantity, split the work 1/N and share via SLM.
5. **Strided `select<N,stride>` + implicit SIMD widening** for nibble/bitfield
   unpack — never a scalar `for(e) vec[e]=…` loop (IGC scalar-scatter trap).
6. **Keep-loads-fake-math probe** to attribute memory vs compute in a fused
   kernel without changing its LSC footprint.
7. **Footprint discipline**: instantiate only the dispatch shapes you ship;
   keep per-token temps short-lived; respect the spill cliff.

---

## 5 — Verify / guard rails before you ship a TQ kernel change

- **Cossim ULTs** must stay at parity with the bf16 reference:
  `tests/gpu_turboquant_paged_sdp_ult.rs` (fused vs bf16),
  `tests/gpu_turboquant_radix_mtp_integration.rs` (shared-block reuse).
- **Per-call attribution**: rerun the no-dequant probe (TQ / TQ-no-dequant /
  bf16) — a regression in TQ/bf16 with a flat no-dequant reading means you put
  compute back in the per-token loop.
- **cs ladder** still needs re-sweeping if you touch SLM budget or dispatch.
- **E2E**: single-session and concurrent-session decode shapes at the hot
  context lengths for your target model.

This skill records shipped design patterns only. It intentionally omits any
absolute or relative performance numbers for the fused kernel — a Design Loop
candidate exploring this space (`design_agent`/`impl_agent`) must be judged
solely on its own measured attempt-tree results (`verify.perf.*` in this
run's own node memory), never against a figure recorded in this reference.
