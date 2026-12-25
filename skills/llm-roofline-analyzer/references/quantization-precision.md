# Quantization and precision rules for the Roofline skills

Mirror of the xpu skills Roofline reference (`skills/Roofline/llm-roofline-analyzer-single-card/references/quantization-precision.md`, `main` at `3311560`), shared with the three xpu Roofline skills. For each GEMM, this file decides:
- how many bytes its weights cost;
- which MMA format it runs in;
- which compute peak applies;
- which extra operators the quantization adds.

Hardware rates come from [`hardware.md`](hardware.md).

## 1. Weight precision comes from the checkpoint, per tensor group

Never infer the format from the repository name, and never assume one format for the whole model.

1. **GGUF:** run `scripts/parse_gguf.py` ([`workflow-and-checklist.md`](workflow-and-checklist.md) Step 3).
2. **safetensors:**
   - Read `config.json` → `quantization_config`. Note `quant_method`, the format (`mxfp4`, `fp8`, `nvfp4`, `int4` …), the group size, and every **ignore / exclude / `modules_to_not_convert` / per-layer `layer_config`** entry.
   - Read the dtype and shape of one tensor per group from the safetensors headers (xpu skills `multi-card-roofline-analyzer-llm` Step 0 §0.3):
     - `q/k/v/o`
     - router
     - one expert's `gate/up/down` (and the shared expert, if any)
     - `lm_head`
     - `embed`
     - one layer per distinct layer type
3. **When the README and the headers disagree, the headers win.** Report the disagreement.
4. **Bytes per weight include the block scales:**

   | Format | Bytes / weight |
   |---|---|
   | MXFP4 (E2M1 + one E8M0 per 32) | 0.5 + 1/32 = **0.53125** |
   | MXFP8 (E4M3 + one E8M0 per 32) | 1 + 1/32 = **1.03125** |
   | FP8 per-tensor / per-channel | 1 (+ the scale tensor, usually negligible) |
   | INT4 group g, FP16 scale (+ zero point) | 0.5 + 2/g (+ 2/g) |

   Count the scale tensors the same way for the KV cache.

### 1.1 The user names a format but no repository

Example: "Qwen3-235B MXFP4".

1. Enumerate the derived checkpoints on Hugging Face / hf-mirror and ModelScope.
2. Verify each one with step 1.
3. Pick the primary in this order:
   - the checkpoint the user or the E2E team runs;
   - else the most-downloaded one from the model vendor or Intel;
   - say which rule you used.
4. Report every verified variant as an extra column or table.

Variants of one "MXFP4" model can differ by more than 1.5× in decode TPOT. They differ in which groups stay BF16.

## 2. Activation precision policy (input)

The policy says which format activations are quantized to online.
- Ask for it.
- If the user, a deployment note, or the E2E team gives one, use it and quote it in the report.

| Policy | Meaning |
|---|---|
| `follow-weight` (**default**) | Each activation is quantized online to its weight's format when the hardware has a native MMA for it (W4A4, W8A8). A BF16 weight keeps a BF16 activation. |
| `A=<fmt>` (e.g. `A=mxfp4`) | Activations are quantized online to `<fmt>` everywhere. Where a weight is wider than `<fmt>`, the GEMM rule (section 3) applies: the activation is quantized to the weight's format instead. |
| `A=bf16` (weight-only) | W4A16 / W8A16: weights are dequantized to BF16 inside the kernel. |

Example: "all weights and activations are FP4; where a weight is not FP4, quantize the activation online and follow the GEMM rule". That is `A=mxfp4`.

## 3. The GEMM rule: MMA format = the wider of the two operands

For every GEMM (and for attention's QKᵀ and PV):

```
mma_format = wider(weight_format, activation_format)      # width: FP4 < FP8 = INT8 < BF16
if the hardware has no native MMA for mma_format:          # hardware.md §4
    mma_format = the next wider format that is native      # e.g. FP8 on Xe2 -> FP16
peak = peak[mma_format]                                    # per-dtype table, not one TFLOPS
```

- Accumulation is FP32. The output is BF16 unless the next consumer is fused.
- **Mixed pairs without a native instruction run at the wider rate.** Examples: W4A8 on hardware with native FP8 but no mixed W4A8 instruction runs at the FP8 rate; W4A16 runs at the BF16 rate.
- **Attention:**
  - `QKᵀ` uses `wider(Q_format, K_cache_format)`. `PV` uses `wider(P_format, V_cache_format)`.
  - Under `A=mxfp4` with an FP8 KV cache, Q and P are quantized online to FP8, so attention runs at the FP8 rate.
  - With a BF16 Q (weight-only policy), an FP8 KV cache is dequantized and attention runs at BF16.
  - Then apply the attention XVE floor (section 5).
- **Keep these at high precision unless the checkpoint quantizes them:**
  - router / gate
  - `lm_head`
  - embedding
  - norms, residual, softmax
  - recurrent / SSM state
- **Prefill code:** the per-chunk prefill model (`scripts/tier_penalty.py`, [`achievable-roofline-penalty.md`](achievable-roofline-penalty.md) section 5a) applies this rule to the dense GEMMs: the FLOPs whose `mma_format` is INT8 under the engine's default activation policy go in `gemm_int8_flops_per_token` and run at the INT8 peak (`--xmx-int8`; unmeasured: 2 x BF16, labeled assumed), the rest at BF16.
- **Never change the checkpoint's weight precision in a roofline.** Do not price an FP8 checkpoint as MXFP4, for example. Only do it as a labeled "what if" row that the user asked for.

## 4. Online activation quantization is an operator

Every GEMM input whose MMA format is narrower than BF16 needs a dynamic quantization:
- per block of 32 (MX) or per token;
- find amax → compute the scale → convert.

Count it as its own operator, or as glue fused into the producer:

```
bytes = rows × K × (2 + bytes_per_elem(fmt))     # read BF16, write quantized + scales
xve   = rows × K × ~6 ops                        # amax, scale, convert
```

- One quantization per **distinct** input tensor, not per consumer. In an MoE, the token is quantized once for all its experts' gate/up GEMMs, then once more for `down` (rows = tokens × top_k).
- If the framework fuses it into the previous norm / activation epilogue, drop the read term and say so in the feature table.
- Decode: negligible (well under 1% of a step), but list it.
- Prefill: list it next to the vector / glue operators.
- Activation quantization speeds up only compute-bound GEMMs on hardware with a native MMA. In decode, a memory-bound GEMM runs at the speed set by its weight bytes, whatever the activation format.

## 5. Attention XVE floor

When attention runs at FP8 or FP4, softmax and P quantization on the vector units can take longer than the MMA. This is a roofline term, derived from an operation count, not from measured kernels.

Model attention as `max(T_mem, T_xmx, T_xve)`:
- `T_xve = scores × c / XVE_FP16_peak`.
- Count c with the kernel_optimizer rule: mac 1, other 2, nonlinear (exp) 10 ops at the FP32 XVE rate. Softmax = 1 mac + 1 exp + 1 other, plus the P quantization when PV runs below BF16.
- The values of c and the bound per head dim are in the hardware file of the device (internal-only devices: `an internal-only file`). On B70 / B390 there is no FP8 MMA, so attention runs at BF16 and the XMX term stays larger than the XVE term.

Measured attention speed-ups belong in the calibrated tier only.

## 6. Report

Put a **precision table** in the report, before the per-operator breakdown:

| Group | Stored weight (headers) | Activation | MMA format | Peak used | Online quant op |
|---|---|---|---|---|---|
| q/k/v | … | … | … | … | yes / no / fused |
| o | … | … | … | … | … |
| experts gate/up, down | … | … | … | … | … |
| attention QKᵀ / PV | KV format | Q / P format | … | … | Q, P |
| router, lm_head | … | BF16 | BF16 | … | no |

Also list:
- the activation policy and its source;
- every verified checkpoint variant (§1.1);
- the hardware file and commit used.

Add the activation policy to the optimization-features table (xpu skills `multi-card-roofline-analyzer-llm` Step 0 §0.6) as a deployment feature.
