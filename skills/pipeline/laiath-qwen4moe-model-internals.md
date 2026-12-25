# LAIATH Qwen4-35B-A3B (`qwen4moe`) prefill internals

Model and engine facts that mattered for the 4K prefill work on one Arc Pro B70 (2026-12, draft PR
#298). Values come from the GGUF header, the forward code (`laiath-engine-base/src/model/forward/
qwen4moe_prefill.rs`, `layers/gdn.rs`) and the kernels' contracts. Kernel internals: kernel_optimizer
skills named in `laiath-new-arch-prefill-playbook.md` §6.

## Shape

| item | value |
|---|---|
| hidden | 2048 |
| layers | 40: 30 GDN (linear attention) + 10 full attention (QSA sparse, gated output) |
| MoE | 256 routed experts, top-8, expert FF 512; one shared expert (FF 512, gated by a sigmoid row dot) |
| mHC | 4 residual streams × 2048; HC down to low rank 256 and back up around each sub-block (80 down + 80 up per prefill) |
| GDN | n_qk 16, n_v 32 heads, s_k = s_v = 128, conv kernel 4; state f32 `[32][128][128]` + conv history `[8192][3]` per layer |
| attention | 16 q / 2 kv heads (GQA 8), HD 256, paged bf16 KV pool + block table; q and gate from one interleaved projection |
| QSA indexer | selects the top 512 groups of 4 cells (2048 cells) per query; rows with ≤ 512 visible groups are exactly dense causal |
| PLE | per-layer embedding (`per_layer_token_embd`, IQ4_NL) mixed into the 4 streams (norms, sign-sqrt gate, dilated causal conv with state) |
| MTP | one MTP layer; **not used in prefill** (keep it out of the prefill inventory and roofline) |

## Per-layer weight formats (GGUF Q4_K_M mix)

| tensor | format |
|---|---|
| MoE gate_up | IQ4_XS (layers 0-7), Q4_K (8-31), Q5_K (32-39) |
| MoE down | Q5_K (layers with Q4_K / IQ4_XS gate_up), Q6_K (layers 32-39) |
| dense projections (attention, GDN, shared expert) | Q8_0 (HC weights are 16-bit) |
| token embedding | Q5_K (~437 MB; kept quantized, the chunk's rows dequantized on device) |
| PLE table | IQ4_NL |

The format → kernel mapping is kernel_optimizer's (`moe-kernels/moe-prefill-gguf-grouped`).

## Data paths that cost host time (fixed in PR #298)

- **PLE**: the host gathers only the packed IQ4_NL rows of the chunk's tokens into a pinned buffer and
  copies them asynchronously; the device dequantizes them. Upload 21 → 2.9 MB per 4K chunk.
- **Token embedding**: same pattern for Q5_K rows (host f64 dequant before: up to +100 ms with a loaded CPU).
- **GDN state of a cold request**: 30 layers × (2 MB state + 96 KB conv history) ≈ 63 MB of zeros; build
  it with a device memset, not a host upload (the upload took 26 ms; e2e 432 → 416 ms).
- **GDN arena and block tables**: one arena kept between requests, views per layer / rank; the block-table
  rank stride is rounded to 16 entries (an unaligned stride broke decode).
- **Scratch**: process-wide reuse between requests (−122 ms); declared scratch, no weight copy.

## Chunking

The default split a 4K prompt into 2 chunks; every kernel now supports m ≤ 4096, so one chunk reads each
layer's weights once (−33 ms). Rows per chunk: `LAIATH_Q4M_PF_M`.

## Env switches of the prefill paths

Default = new path, 0 = old (unless noted): `LAIATH_MOE_PF_V1`, `LAIATH_MOE_GU_OPT`, `LAIATH_MOE_DN_V2`,
`LAIATH_MOE_RT_V2`, `LAIATH_GDN_CHUNKED`, `LAIATH_GDN_PF_V2`, `LAIATH_GDN_ZERO_INIT`, `LAIATH_GDN_SPARE`,
`LAIATH_Q4M_HC_FUSED`, `LAIATH_Q4M_HC_BF16OUT`, `LAIATH_Q4M_HC_DOWN_SK` (2; 0/1 = old), `LAIATH_Q4M_FA_GLUE`,
`LAIATH_Q4M_FA_V2`, `LAIATH_Q4M_IDX_V2`, `LAIATH_Q4M_FA_PREFILL_LEGACY` (1 = old), `LAIATH_Q4M_SHEXP_GLUE`,
`LAIATH_Q4M_PAIR_GEMM`, `LAIATH_Q4M_PF_PIN`, `LAIATH_Q4M_PF_SMALL`, `LAIATH_Q4M_PLE_CONV_TB`, `LAIATH_PLE_RAW`,
`LAIATH_EMB_DEV`, `LAIATH_EMB_GATHER_MT`, `LAIATH_PGQ_Q8_WOQ` (1 = old WOQ), `LAIATH_PF_LAYER_TIMING`
(diagnostic, adds 1-2 ms).

## Where the 265 ms goes (4K, kernel efficiency at m = 2548)

MoE down ~80%, MoE gate_up Q4_K / Q5_K 50-54%, IQ4_XS 34%, HC combine_norm 89%, HC up_collapse 70-77%,
GDN core ~60%, FA core ~48%, big Q8_0 GEMMs 146-162 TF. Open items and their levers are in the kernel
skills; the largest remaining e2e gaps were FA (GQA group reuse) and IQ4 gate_up.
