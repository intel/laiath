# LLM Roofline Analyzer — Validation Checklist & Step-by-Step Workflow

Extracted from [`../skill.md`](../skill.md). Follow the mandatory self-validation pass and steps 1–11 below alongside the core unit and pre-flight principles in `skill.md`.

## Post-Generation Self-Validation Checklist (MANDATORY)

**After writing the full report, you MUST run this validation pass before delivering to the user.**

This checklist was derived from a cross-document consistency audit of 13 roofline reports that found systematic errors in 5 of them (38% failure rate). The root cause in every case: Executive Summary values diverged from detailed calculation sections.

### Step 1: Extract Key Values from Detailed Sections

Read these values directly from the detailed calculation sections (NOT from the exec summary):

```
From §3 (Memory Capacity):
  model_size_gb = ?          (from §3.1 or §2 total)
  peak_memory_gb = ?         (from §3.2 total row)
  memory_utilization_pct = ? (from §3.2)

From §4 (Memory Bandwidth):
  total_decode_bw_mb = ?     (from §4.2 total row)
  ffn_bw_mb = ?              (from §4.1.2 subtotal)
  attention_bw_mb = ?        (from §4.1.1 subtotal)

From §6 (TTFT and TPS):
  ttft_seconds = ?           (from §6.3 or §6.5 final calculation)
  tps_tok_s = ?              (from §6.4 final TPS line)
  e2e_seconds = ?            (from §7.1 total E2E row)

From §6.1 (Vision, if multimodal):
  vision_time_ms = ?         (from §6.1 final time)
```

### Step 2: Compare Against Executive Summary

For EACH value, verify the exec summary matches EXACTLY:

| Exec Summary Field | Must Equal | Section Source |
|--------------------|------------|----------------|
| `model_size_gb` in YAML | model_size_gb from §3 | §3.1 total |
| `Total Size` in config table | model_size_gb from §3 | §3.1 total |
| `Peak Memory` in config table | peak_memory_gb from §3 | §3.2 total |
| `Memory Utilization` in config table | peak/capacity × 100 | §3.2 |
| `ttft_seconds` in perf YAML | ttft from §6.3/§6.5 | §6.3 |
| `tps_tokens_per_second` in perf YAML | tps from §6.4 | §6.4 |
| `total_e2e_seconds` in perf YAML | e2e from §7.1 | §7.1 |
| TTFT in Performance Summary table | ttft from §6.3/§6.5 | §6.3 |
| TPS in Performance Summary table | tps from §6.4 | §6.4 |
| E2E in Performance Summary table | e2e from §7.1 | §7.1 |
| Decode BW in Performance Summary | total_decode_bw from §4.2 | §4.2 |
| FFN in Bottleneck table | ffn_bw from §4.1.2 | §4.1.2 |
| Attention in Bottleneck table | attn_bw from §4.1.1 | §4.1.1 |
| Vision time (if multimodal) | vision_time from §6.1 | §6.1 |

### Step 3: Verify Component Sums

```
attention_bw + ffn_bw + lm_head_bw + kv_cache_bw + norms_bw = total_decode_bw  (±1 MB rounding)
text_model_size + vision_model_size = total_model_size  (if multimodal)
weights + kv_cache + activations + os_overhead = peak_memory  (±10 MB rounding)
```

### Step 4: Verify Cross-References

If the report references other models (comparison tables):
- Verify referenced values exist in a CURRENT (non-deleted) sibling report
- If the sibling report was updated/deleted, update or remove the cross-reference
- Never cite values from deleted analyses

### Step 5: Fix Any Discrepancies

If ANY mismatch is found:
1. The detailed section is ALWAYS the source of truth (it shows the math)
2. Update the Executive Summary to match
3. Re-run this checklist after fixes

**DO NOT deliver a report that fails this checklist.**

### Common Failure Modes (from audit of 13 reports)

| Failure | Frequency | Example | Root Cause |
|---------|-----------|---------|------------|
| TTFT wrong in exec | 3/13 (23%) | 0.118s vs 0.075s | Used compute-only time, missed BW-bound phase |
| TPS wrong in exec | 4/13 (31%) | 28.4 vs 27.5; 50.2 vs 48.5 | Used preliminary estimate before detailed calc |
| Model size wrong | 2/13 (15%) | 5.46 vs 5.82 GB | Component sum error (wrong text+vision split) |
| Peak memory wrong | 2/13 (15%) | 6.90 vs 7.33 GB | Omitted OS overhead or used wrong KV cache |
| Vision time wrong | 1/13 (8%) | 14ms vs 5.8ms | Used FLOPs-only estimate, real bottleneck is BW |
| Component BW wrong | 2/13 (15%) | 3,348 vs 3,510 MB | Used earlier draft numbers in exec summary |
| Cross-ref stale | 1/13 (8%) | 50.0/92.0/1.84× | Referenced deleted sibling analysis |

## Workflow

### Step 1: Gather Inputs

Ask the user for missing information:

```markdown
I need the following to perform roofline analysis:

**Model**:
- Model name or HuggingFace URL: [user provides]
- Model type: [text-only / multimodal / MTP-enabled]
- Quantization format: [if GGUF, will extract; if not, ask]

**Workload**:
- Input tokens: [default: 8192]
- Output tokens: [default: 1024]
- Concurrency/batch size: [default: 1]
- Sweep: [optional] a concurrency × context grid (e.g. B = 1, 2, 4, 8, 16, 32 × ctx = 8K, 16K, 64K, 128K, 256K); every cell gives TPOT, tok/s and memory, OOM cells marked
- Framework memory policy: [default: physical capacity − fixed reserve; for vLLM also report `gpu_memory_utilization` (default 0.9) × capacity]

**For multimodal models**:
- Visual input configurations to analyze:
  * Config 1: [e.g., "300 text + 1 960×540 image"]
  * Config 2: [e.g., "4× 1920×960 images"]
  * Config 3: [e.g., "10s video @ 1fps, 640×540"]
- Output tokens per config: [default: 512 for multimodal]

**Hardware** (take every number from [`hardware.md`](hardware.md), which mirrors the kernel_optimizer HW skills; internal-only devices are in `an internal-only file`):
- Device and SKU (Xe-core count): [default: Panther Lake B390 12 Xe]
- Compute per data type (BF16 / INT8 / FP8 / FP4 TFLOPs) and which MMA formats are native: [default PTL: BF16 60 @2500 MHz (spec row) / 50.4 @2100 locked; no FP8 / FP4 MMA]
- Memory bandwidth (GB/s): spec and measured read [default PTL: 135 spec / 105 measured]
- Memory capacity (GB): [default: 28 for Panther Lake SKU1]

**Quantization** ([`quantization-precision.md`](quantization-precision.md)):
- Activation precision policy: [default `follow-weight`; e.g. `A=mxfp4` = "all activations FP4, wider weights follow the GEMM rule"]
- Checkpoint: [repository; if only a format is named, enumerate and verify the published variants]

**For models with linear attention**:
- State save frequency: [default: every token, or comparative analysis?]

**For MTP/speculative decoding models**:
- Draft model URL: [if external draft model]
- Draft token counts to analyze: [default: [1, 2, 3, 4, 6, 8]]

Please confirm or provide missing values.
```

### Step 2: Fetch Model Architecture

**CRITICAL**: Always start from the model card page, not directly downloading config!

1. **Visit model card page first**:
   ```
   https://huggingface.co/{org}/{model}
   ```
   - Record **Model Download URL**, **GGUF filename**, and **Base Model URL** for report header.
   - Check for pipeline code examples, paper links, architecture description, related models, and `modeling_*.py` source code under "Files and versions".
2. **Get config.json**:
   ```
   Primary URL: https://huggingface.co/{org}/{model}/raw/main/config.json
   Fallback URL: https://hf-mirror.com/{org}/{model}/raw/main/config.json
   ```
   If all sources fail: **STOP and ask user**; NEVER proceed with a different model's architecture or similar models as "reference".
3. **Extract architecture parameters**:
   - **Text model**: `num_hidden_layers`, `hidden_size`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `vocab_size`
   - **Hybrid attention**: `linear_num_key_heads`, `linear_num_value_heads`, `linear_key_head_dim`, `linear_value_head_dim`, `layer_types` array
   - **MoE**: `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `shared_expert_intermediate_size`
   - **Multimodal (`vision_config`)**: `depth`/`num_vision_layers`, `hidden_size`, `intermediate_size`, `out_hidden_size`, `patch_size`, `spatial_merge_size`
   - **MTP/speculative**: `mtp_num_hidden_layers`, draft model config separately
4. **Verify model identity**: confirm `model_type`/`architectures`, check layer count matches model size, and verify layer schedule counts sum to `num_hidden_layers`.

### Step 3: Extract Quantization Format

**For GGUF models**:
1. Download first 100MB of GGUF header (`curl -L -r 0-104857600 "{gguf_url}" -o header.gguf`).
2. Run bundled parser (`python scripts/parse_gguf.py header.gguf > quantization_analysis.txt`).
3. Extract per-layer quantization types (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F32`), total model size, and component breakdown table (`Component | Quantization | Bytes/Weight | Count | Total Size`).

**For HuggingFace (safetensors) models**: follow [`quantization-precision.md`](quantization-precision.md):
1. `config.json` → `quantization_config` (format, group size, ignore / per-layer lists).
2. safetensors header dtype and shape of one tensor per group (q/k/v/o, router, expert gate/up/down, shared expert, lm_head, embed). Headers win over the README.
3. Bytes per weight include block scales (MXFP4 0.53125 B, MXFP8 1.03125 B).
4. If the user named only a format, enumerate the published variants, verify each, pick a primary and report the others.
5. Fill the precision table (stored weight, activation, MMA format, peak, online quant op) for every group. Only if the checkpoint is unreachable, ask the user.

### Step 4: Calculate Memory Capacity

Per the **Golden Unit Rule** (`skill.md` §0): **memory capacity is BINARY** (`/ 1024³` for GiB displayed as "GB"). Re-multiply `parse_gguf.py` decimal MB by `10⁶` to raw bytes first.

1. **Weights** (fixed): Total model size from GGUF or calculated (+ draft GGUF if MTP enabled).
2. **Paged KV pool** (the *only* KV term allowed; do NOT also add `batch × ctx × per-token`):
   ```
   page_size      = 64
   total_blocks   = C × ceil(max_ctx / page_size) × cushion + 8
   total_slots    = total_blocks × page_size
   FA_layers_eff  = num_FA_layers + (1 if MTP_enabled and MTP draft has its own FA layer else 0)
   shared_FA_backing = 2 × FA_layers_eff × total_slots × (num_kv_heads × head_dim) × bytes_per_kv
   ```
   Knobs: `C` (default `1`, except WL-07 `C=4` or explicit WL concurrency); `cushion = 1` if `radix_enabled = no`, `3` if `yes`.
3. **GDN / linear-attention state pool** (the *only* GDN state term allowed, fp32):
   ```
   state_elems_per_layer = num_value_heads × key_head_dim × value_head_dim
   conv_elems_per_layer  = qkv_dim × (conv_kernel - 1)
   elems_per_slot_per_layer = state_elems_per_layer + conv_elems_per_layer
   GDN_pool_bytes = num_linear_layers × num_slots × elems_per_slot_per_layer × 4
   ```
   Knob: `num_slots = C` if `radix_enabled = no`, `8` if `yes`. Every report MUST show this formula with substituted numbers.
4. **Activations** — per-block-type pool, conservative upper bound, NO cross-type reuse:
   ```
   FA_pool  = (Q_dim + gate_dim + K_dim + V_dim + attn_out_dim) × bytes_per_act
   GDN_pool = (qkv_fused_dim + gate_dim + conv_out_dim + q_expanded_dim + k_expanded_dim + norm_buf_dim + GDN_out_dim) × bytes_per_act
   MoE_pool = (router_dim + topk_concurrent × (H + up_I + gate_I + H) + sh_gate_I + sh_up_I + sh_act_I + sh_down_H) × bytes_per_act
   FFN_pool = (gate_I + up_I + act_I + down_H) × bytes_per_act
   activation_per_token = hidden × bytes_per_act + Σ pool (distinct block-types)
   activation_chunked = activation_per_token × B × T_chunk + logits_T1   # default T_chunk=512
   activation_full    = activation_per_token × B × T_full  + logits_T1
   ```
   Restate in §3: element-wise ops fold into adjacent matmuls; attention scores stay in fused SDPA; SSM state is in GDN pool.
5. **OS overhead**: `1 × 1024³` to `2 × 1024³` B (1–2 GiB).
6. **Total**: compute and report BOTH `total_chunked` and `total_full` in `/ 1024³` GB.

### Step 5: Calculate Memory Bandwidth (Decode)

Verify ALL components are calculated (ZERO `"TBD"` placeholders!). Use **decimal MB** (`/ 1e6`) matching `parse_gguf.py`. Exclude embedding matrix from per-token decode BW (row lookup only) and exclude M=1 activation R+W (cache-resident).

- **Shared weights** (once per batch step): `attention_BW`, `LM_head_BW`, `router_BW` (F32!), `shared_experts`, `norms` — summed from `parse_gguf.py`.
- **Expert weights** (birthday problem): `E_union(batch) × expert_size × num_layers`.
- **KV cache BW** (ALL layer types): `KV_BW_FA + KV_BW_SW + KV_BW_SP`. Top-k sparse attention layers (an indexer
  selects S = `attn_select_positions` positions per query: DSA / NSA / QSA / InfLLMv2) read only the selected KV plus
  the indexer keys of every context position: `KV_BW_SP = batch x (kv_bytes_per_pos_sparse x min(context, S) +
  [context > S] x (indexer_key_bytes_per_pos x context + index_bytes))` (`scripts/tier_penalty.py
  decode_kv_read_bytes`; the LAIATH model-info carries it as `kv_read_bytes_per_token`). `context <= S` is the dense
  read. The indexer term grows with context, the selected KV does not. Never price a sparse layer as `KV_BW_FA` (the
  bound comes out too slow, the roofline % too high). Prefill keeps the whole prefix (section 5a of
  `achievable-roofline-penalty.md`); the KV pool still stores every position (capacity).
- **Linear attention state BW**: `batch × state_per_session / save_frequency`.
- **Quantization byte widths**: `F32=4`, `F16=2`, `Q8_0=1.0625`, `Q8_1=1.125`, `Q8_K=1.140625`, `Q6_K=0.8203125` (`210/256`), `Q5_K=0.6875`, `Q4_K=0.5625`, `Q3_K=0.4296875` (`110/256`), `Q2_K=0.328125` (`84/256`), `Q5_0=0.6875`, `Q5_1=0.75`, `Q4_0=0.5625`, `Q4_1=0.625`.
- `time_per_token = total_BW / hardware_bandwidth`; `TPS = 1000 / time_per_token` (the **ideal** decode roofline).
- **Achievable (tier-penalized) decode roofline (MANDATORY for every decode target)**: [`achievable-roofline-penalty.md`](achievable-roofline-penalty.md), calculator `scripts/tier_penalty.py`. Split bytes into `ma` (routed experts, union over T = batch x verify width, + batch x KV/state) and `dense`; take the tier from the per-card ideal TPOT and interpolate in log(TPOT): `>=20 ms 1.0/1.0`, `10 ms 0.9/1.0`, `5 ms 0.8/0.95`, `2 ms 0.7/0.9`, `1 ms 0.6/0.85`, `<=0.5 ms 0.5/0.8` (eta_ma / eta_dense); decay `eta' = 1 - (1 - eta) x d(T)` with d = 1/0.833/0.667/0.167/0 at T = 1/2/4/8/>=12; `t_pen = (dense/eta_dense' + ma/eta_ma') / BW`; multi-card: max with the multi-card skill's `(ma/hw_eff + dense)/0.9`. Decode target = 80% (AR) / 70% (speculative, any width) of the penalized roofline, minus 1 per extra batch (max -10). The LAIATH gate implements the same constants in `.laiath/scripts/roofline_basis.py` (v2).

### Step 6: Calculate Compute Roofline

- `ridge[fmt] = peak_TFLOPs[fmt] × 10^12 / (bandwidth × 10^9)` [FLOP/byte], **per MMA format**. Each GEMM uses the peak of its own MMA format = wider(weight format, activation format), falling back to the next native format ([`quantization-precision.md`](quantization-precision.md) §3, [`hardware.md`](hardware.md) §4). A W4A16 GEMM uses the BF16 peak; a W4A4 GEMM on hardware with native FP4 uses the FP4 peak. Attention takes `max(T_mem, T_xmx, T_xve)`: at FP8 its softmax / P-quantization XVE time can be larger than the MMA time (quantization-precision §5).
- `AI = FLOPs / bytes_loaded` (`AI > ridge` → compute-bound; `AI < ridge` → memory-bound)
- MoE expert prefill AI: `expert_AI(T) = (T × top_k × 2 × hidden × moe_intermediate) / (E_union(T) × expert_bytes)`

### Step 7: Calculate TTFT and TPS

- `TTFT = prefill_time + first_decode_time` (for TTFT, `lm_head` scores ONLY the last position, 1 row).
- **Per-kernel rooflining (CRITICAL)**: `chunk_time = Σ_k max(kernel_BW[k] / hardware_BW, kernel_FLOPs[k] / hardware_TFLOPs)`. Never use black-box `max(total_FLOPs/TF, total_BW/BW)` across the whole forward pass — Q8_0 projections and SDP flip to compute-bound at `@30 TF` measured while MoE stays memory-bound!
- **MoE prefill memory MUST include BF16 expert activations** (`M·topk·dim_out·2 + M·dim_in·topk·2 + weight_reload`), not weight reload alone.
- **Causal SDP per chunk `i`**: `SDP_FLOPs(i) = 4 × H_q × (T_chunk × prior_K + T_chunk × (T_chunk+1)/2) × d_h × num_FA_layers` (do NOT apply flat `×0.5` to `prior_K` history!). Top-k sparse attention (each query attends `S` selected positions): replace the causal position sum by `Σ_p min(p, S)` over the chunk's query positions and add the indexer score FLOPs over the whole prefix (`achievable-roofline-penalty.md` section 5a).
- **Three Panther Lake hardware anchors** (recompute `max(compute, mem)` independently at each anchor — anchors do NOT scale uniformly):
  - **Peak (spec)**: `135 GB/s`, `60 TFLOPs FP16`
  - **Measured**: `105 GB/s`, `30 TFLOPs FP16` (DVFS thermal cap under sustained prefill). The 30 TF is empirical, not derived: kernel_optimizer (`skills/HW/xe3-ptl-12xe-b390`) measures it as the PL2 tier (1650–1690 MHz, first ~32 s of load); after ~32 s of sustained load the PL1 tier holds 1420–1450 MHz (~26 TF). A prefill longer than ~32 s should use ~26 TF; name the tier in the report.
  - **Production target**: decode = target pct (75 AR / 65 speculative, -1 per extra batch, max -10) × the **tier-penalized** roofline at 105 GB/s; prefill = **60%** of the compute roofline at the **measured prefill clock** (30 TF is that clock-scaled figure; re-scale to the measured prefill clock when known: `TF × f_prefill / f_ref`), no tier penalty
- **Decision tree**: if `total_full > SKU_capacity`, use chunked prefill (`N_chunks = ceil(T_input / T_chunk)`, reloading weights each chunk); otherwise single-shot prefill.
- **TPS**: `remaining_decode_tokens = output_tokens - 1`; account for KV cache context growth from `input_tokens + 1` to `input_tokens + output_tokens - 1`. Break down all BW components explicitly.

### Step 8: Offloading Analysis (If Memory Insufficient)

1. `usable_GPU = capacity - 2GB (OS) - 1GB (activations)`; `deficit = total_demand - usable_GPU`.
2. **2-tier memory model** (GPU + NVMe Gen4 `7 GB/s` default; NO system RAM tier).
3. Categorize Hot / Warm / Cold components; for MoE offload inactive experts with LRU hit-rate penalty (`expected_misses = top_k × (1 - hit_rate)`).
4. Viability: `< -20%` acceptable, `-20%` to `-50%` marginal, `> -50%` unusable.

### Step 9: State Frequency Analysis (If Applicable)

Compare save frequencies `[1, 32, 128, 512, 1024]` tokens (`state_BW_per_token = state_size / save_frequency`), reporting State BW/Token, TPS, TTFT, and quality tradeoff.

### Step 10: Multimodal Analysis (If Applicable)

1. Visual tokens: `merged_h × merged_w = (height // patch_size // spatial_merge) × (width // patch_size // spatial_merge)` (typically `(H/32) × (W/32)`).
2. Vision encoder weights + prefill time (`max(FLOPs/compute, weights_BW/bandwidth)`).
3. Compare at least 3 configs (single image, multi-image, video) for Memory, TTFT, TPS, E2E, and Bottleneck; highlight why TPS stays insensitive to visual token count (text weights dominate decode BW).

### Step 11: MTP/Speculative Decoding Analysis (If Applicable)

1. Extract draft layers, hidden dim, quant, and `FROZEN_KV` sharing.
2. Compute `E_union(N)` birthday problem for `N ∈ [1, 2, 3, 4, 6, 8]`.
3. Use cascading acceptance `E[accepted] = 1 + Σ_{i=1}^N Π_{j=1}^i α_j` (`[0.87, 0.72, 0.62, 0.52, ...]`), never a flat `α`.
4. Compute `draft_time + verify_time(E_union(N))`, speedup, and effective TPS for every `N`, and highlight optimal `N`.
