---
name: quantized-kv-fused-sdp
description: "Optimize quantized-KV-cache attention kernels on Intel Xe2/Xe3 GPUs by fusing KV dequantization directly into the paged SDP loop. Using TurboQuant (TQ) K3V4 as the worked example, covers (1) fused decode SDP with in-register FWHT-on-Q, SLM centroid slm_gather, cooperative slice dequant, and vectorized nibble unpack; (2) batched query reuse for prefill; and (3) cooperative FWHT, per-vector RMS scale, and bit-packing compression kernels."
---

# Quantized-KV Attention Kernel Optimization — Reference

How to make quantized-KV-cache attention fast on Intel Xe2/Xe3: fuse the KV
dequant into the consumer SDP kernel rather than materializing a decompressed
bf16 tensor in DRAM, then manage SLM, gather, nibble-unpack, and register
footprint so the fused kernel actually beats the unfused one.

**TurboQuant (TQ) K3V4** is the worked example used throughout — it is
the only quantized-KV scheme shipped today, so every concrete
code snippet below is from it. The *patterns* (§4) are written to generalize
to any quantized-KV scheme (different bit-widths, centroid vs uniform,
rotated vs plain); the TQ specifics (FWHT, Lloyd-Max boundaries, K3V4 layout)
are called out as example-specific where they are.

Distilled from the git history of the TQ kernel work on `kernel_skill_kv_quant`
(commits `5135380f`, `eec6f6ec`, `611de0d1`, `f7516c33`, `44382840`,
`c0890635`, `01515c0b`, `c90daea3`). This is a **reference of shipped design
patterns**, not a performance baseline to reproduce or a mandate to copy any
one of these choices verbatim — a Design Loop candidate targeting a
quantized-KV kernel should be scored purely on its own measured attempt-tree
results, never compared against a number recorded here. Before changing one
of these kernels, read this so you do not re-derive a known dead end. For
the underlying ESIMD primitives (SDP shell, SLM, gather/scatter, dequant),
follow the cross-links into the **kernel-developing** skill suite (§6).

**Target HW:** Intel Xe2 / Xe3 iGPU — Panther Lake (B390) and Arc 140V, UMA,
64 KB SLM/WG, doubleGRF (LGRF). **Example model:** Qwen3.6-35B-A3B, HD=256,
16 Q heads / 2 KV heads (GQA), 10 Full-Attention layers (only FA-layer KV is
TQ-compressed).

**What the TQ example stores per (token, head):** K = 96 packed bytes (256 ×
3-bit Lloyd-Max indices) + 1 fp16 per-vector scale. V (k3v4) = 128 packed bytes
(256 × 4-bit uniform indices, 2 idx/byte) + 2 fp16 (scale, zero). Centroids:
8 K-centroid f32 table (shared, FA-rank-independent); V has no centroid table
(uniform-affine).

---

> **dGPU decode on B70 (Xe2), MTP seq_q=3, 64K context**: a register-direct DPAS variant
> (K/V dequantized straight into DPAS B layouts, no SLM staging; 74.7% of DRAM roofline) with
> assets, attempt log and the host-overhead measurement trap lives in the sub-skill
> **[`tq-k3v4-decode-b70/`](tq-k3v4-decode-b70/SKILL.md)**.

## 0 — The three kernel surfaces at a glance

| Surface | Kernel file | Strategy |
|---------|-------------|----------|
| **Decode** (AR + MTP verify) | `esimd_attention_turboquant_decode_paged_v2_lgrf.cpp` | **Fused** SDP that consumes TQ-packed K/V directly — no bf16 scratch materialization. FWHT-on-Q once + slm_gather centroid lookup + cooperative slice dequant. |
| **Prefill** | dispatched from `forward.rs::prefill_from_pos` | **Reuses the decode fused kernel**, batched over queries (4 at a time). Existing high-perf bf16 LGRF SDP shell, fed by inline TQ dequant. NOT a separate decompress + SDP. |
| **Quant** (compress/decompress) | `turboquant_compress.cpp`, `turboquant_paged.cpp`, `turboquant_decompress.cpp` | Cooperative butterfly FWHT in SLM, per-vector RMS scale, Lloyd-Max 3-bit K / uniform 4-bit V, cooperative bit-packing. |

Fusing the dequant into the consumer SDP kernel (instead of a separate
decompress → bf16-scratch → bf16-SDP pipeline) cuts DRAM traffic roughly 3×
(see §1) and closes most of the gap to an unquantized bf16-paged kernel on
this hardware family — the mechanism, not a specific ratio, is the
reusable result.

---

## 1 — DECODE: fused-dequant TQ-K3V4 paged SDP

The pre-fuse pipeline was `TQ-decompress → bf16 scratch → bf16 SDP`, costing
**2272 B/token** of DRAM traffic (read 224 B packed + write 1024 B bf16 +
read 1024 B bf16). The fused kernel reads only the **224 B packed** and
dequantizes *inline* inside the SDP phase-1 loop → **~3× less DRAM traffic**.
Phase-2 reduction is byte-identical to the bf16 V2-LGRF reducer, so callers
reuse the existing `submit_multiq_phase2_lgrf`. ⇒ see [intel-esimd-fuse],
[sdp-hd256].

### 1.0 The dispatch skeleton — the assembly every step below bolts onto

The optimization steps 1.1-1.7 are pieces; this is the structure they fit
into. **When a candidate for this kernel family does not start from this
skeleton, it is in a different structural family and should justify that
choice against measured `hw_profile`, not by habit.**

- **3D grid**: `GlobalRange(1, chunk_num × sp_blk, HEADKV × axis_groups)`,
  `LocalRange(1, sp_blk, axis_groups)` — a workgroup is
  `axis_groups × sp_blk` threads (for the production no-SLM shape: 4
  threads). `get_group(1)` = chunk index, `get_local_id(1)` = sp_blk slot,
  `get_group(2)` = kv_head, `get_local_id(2)` = axis_group.
- **Per-thread long sequential run**: each thread owns `QHPT` contiguous
  Q-axis slots (`axis_base = axis_group × QHPT`) and walks `SPB` tokens
  **sequentially**, keeping `output[QHPT×HD]` + `maxKq` + `lse` **in
  registers for the whole run**, flushing exactly one partial to the global
  `part_*` buffers at the end. There is **no per-subtile SLM token staging
  and no per-subtile barrier**; the only in-loop sync is the cooperative
  dequant publish barrier (§1.3), or none at all when that's disabled.
- **QHPT pinning by seq_q** (§1.6's table) and the **cs ladder** drive the
  template instantiations; the engine picks `sp_blk = cs` (no-SLM reduce)
  as the hot path once §1.3 is wired, with `cs/2` (skip-self SLM reduce) as
  the occupancy-starved fallback — see the skip-self layout below.
- **Skip-self intra-chunk reduce** (only when `sp_blk > 1`): `sp_blk=0`
  keeps its partial in registers and folds the other `sp_blk-1` slots'
  SLM-staged `(out, max, lse)` back into its live state with the same fp32
  ordering, then writes the single merged partial. SLM budget per extra
  slot is `Q_AXIS×HD×4 + Q_AXIS×8` bytes — the split-2 shape fits
  comfortably under the per-core cap; deeper splits exceed it for
  QLEN=3, which is why the ladder stops at 2.
- **SLM layout is a budget, in order**: skip-self reduce slots (when
  `sp_blk>1`), the 8-entry K centroid table (32 B, §1.2), then the coop
  K/V publish slots (1 KB each, §1.3).
- **Page walk**: rolling `(cur, next)` block-id window with boundary
  handling **outside** the inner token loop, and `lsc_prefetch` of the next
  slot (including the first slot of the next page) — §1.5.
- **Causal mask**: per-token SIMD compare + `merge` (no scalar branches),
  with mask temps rebuilt locally per token — §1.6.

**Contrast with the WG-per-page × wide-thread × subtile-staging family:**
in this skeleton each dequant byte is amortized over `QHPT` dot products
and the SLM carries only publish/lookup traffic; in a subtile-staging
design the SLM carries whole K/V token traffic and the WG pays 2 barriers
per subtile. Both are legitimate families — the tie-breaker is measured:
SLM bandwidth, `stalls.barrier_pct`, and occupancy in the node's
`hw_profile` (`hw-profile-and-asm-analysis`).

**This skeleton carries the DPAS body too.** If a windowed WG-staging DPAS
candidate (any SDP family) has been swept and micro-refined to a plateau,
restructure it onto this skeleton rather than tweaking the window again —
the DPAS tiles slot into the per-thread consume loop unchanged, the change
is purely the thread mapping and staging. See
`sdp-xmx-dpas-patterns` §4's "Plateau rule" for the decision trigger.

### 1.1 FWHT-on-Q once (math equivalence trick)

K compression applies a forward Walsh–Hadamard Transform. Naively the decode
kernel would inverse-FWHT every loaded K per token. Instead, exploit that FWHT
is orthogonal and self-inverse up to 1/N:

```
<q, IFWHT(c) · (1/√256)>  ==  <FWHT(q) · (1/√256), c>
```

So apply FWHT to **Q once per kernel launch** (per loaded q-head), fold
`scale · FWHT_NORM (= 1/16)` into that one transform's post-multiply, then per
token compute `kq = dot(q_fwht, c_K_lookup)` with **no per-token FWHT and no
per-token bf16 materialization**.

- In-register FWHT is 8 explicit butterfly stages (`fwht_inplace_simd<256>`),
  unrolled to straight-line code — friendlier to the IGC register allocator
  than templated recursion.
- **Scale ordering matters:** the bf16 reference keeps `scale` OUT of the
  inner dot (`kq = dot(q,k) * scale`) to avoid a ~1 ULP shift that dropped MTP
  accept rate ~88%→~70%. The TQ kernel mirrors this exactly: per-token reduce
  returns the *unscaled* dot, then `* (scale · FWHT_NORM)`. **Do not pre-scale
  Q.** ⇒ [sdp-bf16] (V-conversion / accumulation-order rules).

### 1.2 slm_gather centroid lookup (OPT step 1)

The 8 K-centroid f32 table is published to SLM **once per WG** (by the
`sp_blk=0, axis_group=0` thread, then a barrier). Per-token K dequant becomes:
build a `simd<uint32_t, HD>` of `(idx << 2) + slm_kCent_off` and issue a single
`slm_gather<float, 256>` — **replacing the prior 7-deep K-merge chain** (and a
3-deep V-merge chain). V (k3v4 uniform) needs no table — dequant is inline
`idx * v_scale + v_zero`. ⇒ [esimd-lsc-slm] (SLM init, layout, block_load/gather).

**Why gather beats merge on this HW:** the deep per-element `merge(a, b, mask)`
select chain it replaced (7-deep for the K case) is a variable-length
register-select pattern — Xe2/Xe3 EUs do not have an efficient
register-resident variable-length select primitive, so an N-deep merge tree
lowers to N sequential predicated-select instructions per lane with no way to
collapse them. Publishing the (tiny, 8-entry) table to SLM once per workgroup
and letting every lane resolve its own index via a single vectorized
`slm_gather` turns an O(log2(table_size)) chain of serial per-lane selects
into one parallel indexed load — this is *why* the SLM-as-LUT pattern exists
and is not a stylistic preference. A register-only merge-tree LUT (however
few levels) is not a free "no-SLM-roundtrip-therefore-faster" alternative on
this hardware family — measure before assuming it wins.

### 1.3 Cooperative slice dequant (OPT step 2)

4 axis-group threads share the same KV head and previously each did the **full**
256-element K+V dequant per token (4× redundant — pinned by the `SKIP_DEQUANT`
probe). Fix, gated on `sp_blk_num_per_t == 1` (the no-SLM-reduce hot dispatch):

1. Each thread dequants `HD / axis_groups_per_g = 64` elements (its slice).
2. Writes its slice to a shared SLM slot.
3. `barrier()`.
4. All 4 threads `slm_block_load<float, 256>` the full K and V back.

Trades **1 barrier/token for 3× dequant-work elimination**. Only enabled for
`sp_blk_num_per_t == 1`; the SLM-reduce path (CS/SPB=2) keeps step-1-only
because each sp_blk thread works on different tokens. ⇒ [esimd-lsc-slm],
[esimd-nbarrier-pipelining].

### 1.4 Vectorized nibble unpack (the K3V4 regression killer)

The K3V2→K3V4 change left two **scalar** unpack loops (`for(e) vSlice[e] =
(float)vIdx[e]` and a 128-iter `vDequant[2b]=…`). IGC lowered both to
per-element scalar convert+scatter — a real regression at the 32K/64K hot
shapes, dominant enough to erase most of the fused kernel's win. Replace with
SIMD:

```cpp
// 4-bit V, 2 idx/byte → 256 floats in ~3 ESIMD instrs (no scalar loop):
simd<uint8_t,128> idx_lo = packV & (uint8_t)0x0F;
simd<uint8_t,128> idx_hi = (packV >> 4) & (uint8_t)0x0F;
simd<float,128>   f_lo   = idx_lo;          // implicit u8→f32 widening
simd<float,128>   f_hi   = idx_hi;
vDequant.select<128,2>(0) = f_lo;            // even positions
vDequant.select<128,2>(1) = f_hi;            // odd positions
```

**Lesson: any `for(e) vec[e]=…` in an ESIMD hot loop is a scalar-scatter
trap — use strided `select<N,stride>` + implicit SIMD widening.** ⇒
[gemv-gguf-quant] (nibble unpack / pre-shuffle), [esimd-lsc-2d-gather-scatter].

### 1.5 LSC traffic shaping

- Merge V load + prefetch from 2× 64 B sends into **one 128 B LSC send**
  (Xe2/Xe3 LSC supports 128 B/send for u8). K stays 96 B = 64 + 32.
- Page-internal prefetch of the next slot's K/V (no page-boundary branch
  inside the inner loop — see §1.6). ⇒ [esimd-lsc-2d-gather-scatter].

### 1.6–1.7 & 2–5 — Footprint, Prefill, Quantization, Patterns & Guard Rails

Per-thread footprint discipline (`qhpt` table, `cs` ladder), the `SKIP_DEQUANT` attribution probe, batched prefill reuse, cooperative butterfly FWHT + per-vector RMS scale + bit-packing compress/decompress kernels, the 7 reusable patterns, and verification guard rails live in [`references/prefill-quant-and-guardrails.md`](references/prefill-quant-and-guardrails.md).

---

## 6 — Underlying kernel skills (kernel-developing suite)

TQ-SDP and the other TQ kernels are built on the generic ESIMD primitives
documented in
`skills/kernel/kernel-developing/`. Follow these for the
mechanics this skill references by name:

**Specific** (`kernel_specific_skills/`):
- `sdp-hd256` — HD=256 SDP architecture, register pressure, S^T, the base
  for the fused TQ phase-1 loop.
- `sdp-bf16` — the bf16 V2-LGRF reference kernel; accumulation-order /
  scale-ordering rules the TQ kernel mirrors bit-for-bit.
- `sdp-kernels` — paged KV, GQA, chunked-prefill batching (prefill reuse).
- `gemv-gguf-quant` — nibble unpacking, bit-pack layouts, dequant-dot fusion.

**Basic** (`kernel_basic_skills/`):
- `esimd-lsc-slm` — SLM init, layout, block_load/store, slm_gather, barriers.
- `esimd-lsc-2d-gather-scatter` — block_load/prefetch (LSC send shaping).
- `intel-esimd-fuse` — fused-kernel methodology (minimize DRAM traffic).
- `esimd-nbarrier-pipelining` — barrier discipline (cooperative dequant / FWHT).
- `intel-gpu-kernel-opt` — roofline + occupancy + spill diagnosis.
- `intel-gpu-hw-info` — Xe2/Xe3 SLM/GRF/BW limits (B390, Arc 140V).

[intel-esimd-fuse]: ../../kernel_basic_skills/intel-esimd-fuse/SKILL.md
[esimd-lsc-slm]: ../../kernel_basic_skills/esimd-lsc-slm/SKILL.md
[esimd-lsc-2d-gather-scatter]: ../../kernel_basic_skills/esimd-lsc-2d-gather-scatter/SKILL.md
[esimd-nbarrier-pipelining]: ../../kernel_basic_skills/esimd-nbarrier-pipelining/SKILL.md
[intel-gpu-kernel-opt]: ../../kernel_basic_skills/intel-gpu-kernel-opt/SKILL.md
[sdp-hd256]: ../sdp-hd256/SKILL.md
[sdp-bf16]: ../sdp-bf16/SKILL.md
[sdp-kernels]: ../sdp-kernels/SKILL.md
[gemv-gguf-quant]: ../gemv-gguf-quant/SKILL.md
