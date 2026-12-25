# LLM Roofline Analyzer — Multimodal, MTP/DFlash/DDTree, Formulas & Examples

Extracted from [`../skill.md`](../skill.md). Read when analyzing multimodal vision+text models, MTP/DFlash/DDTree speculative decoding, or reviewing quick formulas and report hygiene rules.

## Multimodal-Specific DO NOTs

- **DO NOT confuse visual tokens with image pixels** — `visual_tokens = (height / patch_size / spatial_merge) × (width / patch_size / spatial_merge)` (e.g. `960×540` → `480` tokens at `patch=16, merge=2`).
- **DO NOT forget vision encoder bandwidth in TTFT** — `TTFT = vision_prefill + text_prefill + first_decode`.
- **DO NOT assume TPS scales strongly with visual tokens** — text model weights dominate decode BW (~96–97%), so 15× visual token variation typically shifts TPS by < 5%.
- **DO NOT omit multi-configuration comparison** — always compare at least 3 configs (text+image, multi-image, video).
- **DO NOT materialize raw RGB float32 images in GPU memory** — `vision_activations = raw_patches × vision_hidden × 2` (peak single layer, FP16, `raw_patches = visual_tokens × spatial_merge²`).
- **DO NOT forget vision model weights in total model size** (`total_model = text_model + vision_model`).
- **DO NOT use compute-only time for vision encoding** — always take `vision_time = max(FLOPs / compute, weights_BW / bandwidth)`.
- **DO NOT present theoretical roofline numbers as measured performance** — report `100% Roofline | Penalized (tier) | Target | Bottleneck` columns (MTP / DFlash / DDTree decode target 70% of the penalized roofline, minus 1 per extra batch; [`achievable-roofline-penalty.md`](achievable-roofline-penalty.md)) rather than Measured/Pass badges.

---

## MTP / DFlash Speculative Decoding DO NOTs

- **DO NOT assume verification loads only `top_k` experts** — parallel verification of `N` draft tokens loads `E_union(N)` experts (birthday problem), which dominates MoE verify BW.
- **DO NOT use a layer-proportional ratio for drafter speed** — calculate full drafter BW (`draft_layer_weights + shared_lm_head/embedding_if_applicable + draft_kv + draft_state`), per draft call (MTP: K calls per round, each reads the LM head again).
- **DO NOT grade a speculative run against a verify-only bound** — the target bound is per round with the draft inside it (`achievable-roofline-penalty.md` section 1a).
- **DO NOT assume constant acceptance rate across draft steps** — use cascading acceptance `E[tokens] = 1 + α₁ + α₁α₂ + ...`.
- **DO NOT skip the HuggingFace model card page, `config.json` (both base and draft), or `modeling_*.py` source code** — verify `FROZEN_KV` sharing, centroid compression, and draft hidden dimension compatibility.
- **DO NOT analyze only a single draft length `N`** — sweep `N ∈ [1, 2, 3, 4, 6, 8]` (or `16`), show the explicit birthday-problem derivation table, check per-block `AI_max` vs `ridge`, show explicit component breakdowns, and compare quantization formats (e.g. Q4_0 vs FP16) where relevant.

---

## DFlash & DDTree Speculative Decoding

### DFlash: Block Diffusion Drafting

- **Single draft forward pass** over `[bonus_token, mask_1, ..., mask_L]` produces `L` parallel marginal distributions `{q_1, ..., q_L}` (typically **fixed `L = 16`**, NOT variable like MTP `N`, and `q_i` is NOT conditioned on `y_{1:i-1}`).
- **Draft model**: typically 5–8 layers (Q4_0), ~0.5–1 GB memory overhead (heavier than 1-layer MTP head), run **once** per block.
- **Verification**: single target forward pass over `L + 1 = 17` tokens with fixed expert union `E_union(16)` (e.g. `256 × (1 - (248/256)^16) ≈ 103` experts).

### DDTree: Diffusion Draft Tree

- Uses the **same single DFlash block-diffusion forward pass** `{q_1, ..., q_L}`, then constructs an optimal prefix tree `T_B` of budget `B` via best-first heap (`O(B log B)`) maximizing `E[α_T(Y)] = Σ_{u∈T} Π_{i=1}^{|u|} q_i(u_i)`.
- **Verification**: **one** target forward pass over `B` tree nodes using an **ancestor-only tree attention mask** (past KV + bonus root + ancestors + self), with `E_union(tree_depth)`.
- Vary `B ∈ [16, 32, 64, 128, 256, 512, 1024]` to find optimal `B` (typically `256–512`, yielding ~20–30% higher throughput than vanilla DFlash, NOT 2–3×).

| Dimension | MTP | DFlash | DDTree |
|-----------|-----|--------|--------|
| Draft mechanism | Sequential (`N` passes, 1-layer head) | Block diffusion (1 pass, 5–8L model) | Block diffusion + tree (1 pass + `O(B log B)`) |
| Verification | `N+1` tokens (`E_union(N+1)`) | `L+1=17` tokens (`E_union(16)` fixed) | `B` tree nodes (ancestor mask) |
| Typical optimal | `N=1–4` for MoE | `L=16` fixed | `B=256–512` |

---

## Output Format & Key Formulas Reference

Save the report to `{model_name}_Roofline_Analysis.md` alongside `quantization_analysis.txt` and `tensor_list_parsed.txt`.

| Quantity | Formula |
|----------|---------|
| Ridge point (per MMA format) | `peak_TFLOPs[fmt] × 1e12 / (BW_GBps × 1e9)` |
| Expert union | `num_experts × (1 - (1 - top_k/num_experts)^T)` |
| KV cache BW/step | `batch × num_FA_layers × 2 × num_kv_heads × head_dim × 2 × context` (top-k sparse layers: `min(context, S)` positions + the indexer keys of the whole context, `workflow-and-checklist.md` Step 5) |
| State/session | `num_linear_layers × num_key_heads × key_head_dim × value_head_dim × 4` |
| TTFT | `prefill_time + first_decode_time` |
| TPS | `(output_tokens - 1) / remaining_decode_time` |
| Memory deficit | `total_demand - (capacity - 2GB OS - 1GB activations)` |
| Offload penalty | `(component_size / NVMe_BW) - (component_size / GPU_BW)` |

## Examples & Report Hygiene Notes

- **MoE mixed-quant**: extract per-tensor GGUF quant (`Q8_0` attn, `Q4_K`/`Q5_K` experts, `Q6_K` LM head, `F32` router), compute binary GiB capacity (`/ 1024³`) + decimal GB/s decode BW (`/ 10⁹`), and quantify quality vs uniform-Q4_K speed tradeoff.
- **Recurrent state sweep**: compare save frequencies `[1, 32, 128, 512, 1024]` tokens.
- **Multimodal**: compare 3 visual configs (`1× 960×540`, `4× 1920×960`, `10s video @ 1fps`) showing TTFT dominated by vision prefill while TPS varies < 5%.
- **MTP**: sweep `N ∈ [1, 2, 3, 4, 6, 8]` with birthday-problem `E_union(N)` and cascading `α_i` to identify optimal `N`.
- **Pure roofline report hygiene — DO NOT include**:
  - Local filesystem paths (e.g. `crates/`, `laiath/`, host paths)
  - Retired internal IDs (e.g. `NFR-xxx` or retired `K-NNN` IDs)
  - Project management paths or implementation status markers (`status: implemented`, PR numbers)
  - Always run the **Post-Generation Self-Validation Checklist** (`references/workflow-and-checklist.md`) before delivering!
