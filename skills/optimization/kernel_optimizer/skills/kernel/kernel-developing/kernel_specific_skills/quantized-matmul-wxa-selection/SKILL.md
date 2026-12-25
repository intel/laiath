---
name: quantized-matmul-wxa-selection
description: >
  Entry point for quantized linear layers, organized by the weight x activation precision pair
  (W4A4, W8A8, W8A16, W4A16, W4A8; decode GEMV M = 1..16 and prefill GEMM). States the compute-
  precision rule (compute in the higher of W and A, fp32 accumulation, never down-convert the
  higher side), how each pair maps onto Intel Xe DPAS / block-scaled DPAS instructions, which
  kernel path to try first per scenario, and which existing skill holds the kernel. Read this
  before picking a quantized GEMV/GEMM skill.
---

# Quantized matmul: choose by W x A

A quantized linear layer is defined by two precisions: the stored **weight** format W and the
**activation** format A that the model feeds it. The pair, not the weight format alone, decides
the instruction, the roofline and the kernel family.

## 1. The precision rule

- **Compute in the higher of W and A; accumulate in fp32.** The lower side is up-converted
  (dequantized) to the higher side's type before the multiply.
- **Never down-convert the higher side to reach a faster instruction.** Examples that break the
  rule: quantizing bf16/fp16 activations to fp8 so that a weight-only fp8 layer can use fp8 DPAS;
  quantizing bf16 activations to MXFP4 for a W4A16 layer; re-quantizing int4 weights to MXFP4.
  These change the operator's numerics; a reported speed-up from them does not count.
- **W4A4 / W8A8 run natively only when the model itself is W4A4 / W8A8** (activation
  quantization is part of the model definition, e.g. per-token MXFP4/MXFP8 activations). Then
  the low-precision instruction is the operator, not a shortcut.
- Scales: apply them in fp32 (on the decoded value before the multiply, or on the fp32
  accumulator per scale group). A scale format the instruction does not take natively (for
  example an e4m3 scale per 16 when the block-scaled instruction takes E8M0 per 32) is applied
  in software; it does not license re-quantizing the scales.

## 2. Pair -> instruction (Intel Xe, DPAS family)

| W x A | Compute type | Instruction | Notes |
|---|---|---|---|
| W8A16 (fp8 / int8 weights, bf16/fp16 act) | bf16/fp16 | bf16/fp16 DPAS after weight dequant | dequant is XVE work per weight |
| W4A16 (int4 / Q4_K / MXFP4 / IQ2 weights, bf16/fp16 act) | bf16/fp16 | bf16/fp16 DPAS (or FMA at M = 1) after dequant | decode cost of the format dominates (IQ2 > Q4_K > int4) |
| W8A8 fp8 x fp8 | fp8 | fp8 DPAS (hf8/bf8) where the GPU has it; block-scaled DPAS for MXFP8 | per-tensor / per-channel scales on the fp32 accumulator |
| W8A8 int8 x int8 | int8 | int8 DPAS, int32 accumulation | scales after the int32 result |
| W4A4 MXFP4 x MXFP4 | fp4 | block-scaled DPAS (e2m1 x e2m1, E8M0 per 32) where available | only if the model's activations are MXFP4 |
| W4A8 (fp4 weights, fp8 act) | fp8 | up-convert e2m1 weights to e4m3 (exact), then fp8 / block-scaled fp8 DPAS | no mixed e2m1 x e4m3 instruction assumed |
| W4A8 int4 x int8 | int8 | unpack s4 to s8, int8 DPAS | |

Check the target GPU's DPAS operand list before choosing: which fp8 encodings, whether block-scaled
DPAS exists and which scale formats it accepts. Internal per-GPU tables are linked in §5.

## 3. First path per scenario

| Scenario | Bound by | First path | Then |
|---|---|---|---|
| Decode GEMV, M = 1..16, any W x A16 | DRAM read of weights + scales | fused dequant in registers, weights as DPAS B (M >= 4) or FMA (M = 1); oneDNN weight-only matmul as baseline | split-K when N gives too few work-groups; long K needs it |
| Decode GEMV, W8A8 / W4A4 | DRAM read | oneDNN with src + wei scales as baseline; hand kernel with native DPAS | same read-pattern rules as WxA16 |
| Prefill GEMM, W x A16 | XMX (large M) | **split pipeline**: one dequant kernel to bf16 (M-independent, bandwidth-bound), then the best bf16 GEMM (sycl-tla / oneDNN) | fuse the dequant into the GEMM mainloop only if the split costs more than the gap |
| Prefill GEMM, W8A8 / W4A4 | XMX | native low-precision GEMM (sycl-tla / oneDNN) | tile tuning, block-scale placement |
| MoE (grouped) | as above per expert | grouped GEMM of the matching pair | see `moe-quant-gemm-kernels` |

Roofline denominators: GEMV uses bytes read (weights + scales + activations) over the measured
read bandwidth; GEMM uses flops over the peak of the **compute type** (bf16 peak for WxA16, fp8
peak for W8A8, fp4 peak for W4A4).

## 4. Where the kernels are

| Pair / scenario | Skill |
|---|---|
| W4A16 GGUF (Q4_0/Q4_K/Q5_K/Q6_K/Q8_0) GEMV | [gemv-gguf-quant](../gemv-gguf-quant/SKILL.md), [esimd-quantized-gemv](../esimd-quantized-gemv/SKILL.md), [sycl-tla-quantized-gemv](../sycl-tla-quantized-gemv/SKILL.md) |
| W4A16 IQ2_XXS GEMV | [gemv-gguf-quant/iq2-xxs](../gemv-gguf-quant/iq2-xxs/) |
| W4A16 MXFP4 GEMV (and an NVFP4-style e4m3-per-16 variant) | [gemv-mx-quant/mxfp4](../gemv-mx-quant/mxfp4/SKILL.md) |
| WxA16 small-M plain SYCL | [sycl-small-m-gemv](../sycl-small-m-gemv/SKILL.md) |
| W8A16 / W4A16 prefill (dequant + GEMM, oneDNN scale API) | [onednn-fp8-gemm](../onednn-fp8-gemm/SKILL.md), [quantized-gemm-gemv-patterns](../quantized-gemm-gemv-patterns/SKILL.md) §0 |
| bf16 GEMM for the split pipeline | [sycl-tla-dense-gemm](../sycl-tla-dense-gemm/SKILL.md), [onednn-fp16-gemm](../onednn-fp16-gemm/SKILL.md) |
| MoE quantized grouped GEMM | [moe-quant-gemm-kernels](../moe-quant-gemm-kernels/SKILL.md) |

## 5. Internal per-GPU data

With the internal tree present: `an internal-only file`
(measured W x A matrix on the internal platform: instruction support, % of roofline per pair and scenario, gaps).

> Path legend: `an internal-only file...` is the repository-root `embargo/` mirror of internal-only
> kernel_optimizer files: `embargo/` in the standalone repo, `embargo/skills/optimization/kernel_optimizer/`
> from the LAIATH repository root (workflow agents: the EMBARGO_DIR input). `<ko>/...` is the
> kernel_optimizer root. An open-source tree has no `embargo/`; such paths are then absent by design.
