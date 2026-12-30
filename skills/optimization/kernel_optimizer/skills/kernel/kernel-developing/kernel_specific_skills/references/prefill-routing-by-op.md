# Prefill (large M): route by op before designing

Many sub-skills below were written for decode or small M. For a prefill / chunk-prefill kernel
(M = hundreds to thousands of rows), start from this table: it names the skill that has the
large-M form and the main lever to keep (or drop with a measured reason, see
`optimization-strategy` → "Start from the op's existing skill"). Worked case for most rows:
Qwen4-35B-A3B GGUF 4K prefill on one B70 (2026-12, 1155 → 265 ms).

| Op (prefill) | Skill | Main lever |
|---|---|---|
| Dense causal attention, HD 128 | `sdp-kernels` (§"Two prefill thread-tile patterns") | pick the tile pattern by `group_size`; Pattern B re-reads KV `group_size`× |
| Dense causal attention, HD 256, GQA group G > 1 | `sdp-hd256` (§"GQA group > 1") + `dsa-qsa-sparse-attention` §5 | the S^T kernel maps one q head per WG → KV read G×; put the group's heads on M |
| Attention, HD 128/256, sycl-tla | `sycl-tla-sdp-prefill` | tile config + GRF budget; D256 subgroup split |
| Token-sparse attention (DSA / QSA), long context | `dsa-qsa-sparse-attention` (Form A, assets winner 89.2%) | GQA group on M, sort-and-coalesce, direct 2D-VNNI V |
| Token-sparse attention, short context (selection ≈ whole prefix), paged | `dsa-qsa-sparse-attention/references/prefill-short-context-paged-b70.md` | masked dense tiles; group reuse still applies |
| Token-sparse attention, long context (selection union per 16-row tile < ~0.7), paged | `dsa-qsa-sparse-attention/references/prefill-long-context-sparse-b70.md` | 16-token x 8-head tiles over the union; NBlocks = 1 2D group loads |
| QSA indexer score at long context | `dsa-qsa-sparse-attention/references/prefill-long-context-sparse-b70.md` §3 | DPAS with an exact 3-term bf16 split of the f32 q |
| QSA indexer (score + select) at prefill | `dsa-qsa-sparse-attention/references/prefill-short-context-paged-b70.md` §indexer | keep `#pragma unroll 1` in the score loop (bits) |
| GDN chunked prefill (WY form) | `gla-gdn-linear-attention/references/chunked-prefill-fused.md` | one launch per mixer, XMX state products as 3× bf16, f32 state |
| MoE, GGUF mixed formats, ≥128 experts, top-k ≥ 8 | `moe-kernels/moe-prefill-gguf-grouped/` | grouped XMX gate_up per format, exact scale folding, fused deterministic down+combine |
| MoE, GPTQ / few experts / host routing allowed | `moe-kernels/moe-prefill/`, `moe-quant-gemm-kernels` | per-expert oneDNN (read their scope notes first) |
| mHC / hyper-connection mix, large M | `sycl-cooperative-multistage-fusion/references/hc-prefill-large-m.md` | fuse up + collapse on DPAS; rms-only combine_norm |
| Per-layer embedding (PLE) at prefill | `per-layer-embedding/` | multi-token conv items; device dequant of packed rows |
| Dense GGUF Q8_0 projections, large M | `quantized-gemm-gemv-patterns/references/q8_0-prefill-gemm-b70.md` | dequant → bf16 + oneDNN bf16 GEMM (not s8 WOQ) |

Method skills for these kernels: ablation ladder
(`../../kernel_basic_skills/hw-profile-and-asm-analysis/references/ablation-ladder.md`), deterministic
reductions (`../../kernel_basic_skills/deterministic-reduction-and-bit-identity/`), exact scale folding
(`quantized-gemm-gemv-patterns/references/exact-scale-folding.md`), and the 256-GRF / JIT trap
(`../../kernel_toolchain_skills/sycl-esimd-build`).
