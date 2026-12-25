---
name: gemv-mx-quant
description: >
  GEMV / small-M GEMM with OCP microscaling (MX) weight formats on Intel Xe2 — blocks of 32
  low-precision elements sharing one E8M0 (power-of-two) scale. Category index; formats live
  in sub-skills: mxfp4/ (FP4 E2M1, also GGUF block_mxfp4; ESIMD + sycl-tla, M=1/8/16).
  Trigger for MXFP4 / MXFP6 / MXFP8 / FP4-E2M1 weights, E8M0 scales, or gpt-oss-style MX
  checkpoints.
---

# MX-format quantized GEMV (category)

> Choosing by weight x activation pair (W4A4 / W8A8 / W8A16 / W4A16 / W4A8) and the compute-precision rule: see [quantized-matmul-wxa-selection](../quantized-matmul-wxa-selection/SKILL.md).

MX formats (OCP Microscaling spec) differ from GGUF k-/i-quants in two ways that drive the
kernel design: the scale is a pure power of two (E8M0 → build the fp32 scale from bits, no
multiply-add of mins), and the element is a tiny float (E2M1 / E3M2 / E4M3 ...), so dequant is
a value decode (LUT or bit build), not an integer unpack + affine.

| sub-skill | format | status |
|---|---|---|
| [`mxfp4/`](mxfp4/SKILL.md) | MXFP4: E2M1 elements, 32/block, E8M0 scale (= GGUF `block_mxfp4`, 17 B / 32 w) | ESIMD 85.8/77.4/72.8%, sycl-tla 81.1/75.8/69.9% at M=1/8/16 on B70 (N=K=4096) |

The shared GEMV skeleton (weights as DPAS B with lane = row, persistent K-split WG,
LATE1, K reduction variants) is documented once in
`gemv-gguf-quant/iq2-xxs/references/design.md`; MX sub-skills only list their deltas.
