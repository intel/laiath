---
feature_id: quant-q5-k-m
feature_name: Q5_K Weight Loading (Q5_K_M GGUFs)
status: DONE
last_reviewed: 2026-10-26
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: Q5_K Weight Loading (Q5_K_M GGUFs)

Symbols and file names are cited without line numbers. Paths are under `laiath/crates/`;
`weights.rs`, `utils.rs`, `kernels.rs` = `laiath-engine-base/src/model/{weights,utils,kernels}.rs`;
`moe_qwen.rs` = `laiath-engine-base/src/model/layers/moe_qwen.rs`; `dequant.rs` = `laiath-kernels/src/dequant.rs`.

## 1. Summary

- "Q5_K_M" is a GGUF file type (`general.file_type` 17, labeled only in `laiath-api/src/engine_autodetect.rs`). The engine does not branch on it. It works per tensor: GGML dtype 13 (`Q5_K`, 176 bytes per 256 weights, `weight_util.rs`, `kernels.rs`) is one of the K-quant dtypes (12 Q4_K, 13 Q5_K, 14 Q6_K) handled everywhere a K-quant is. So any GGUF that carries Q5_K tensors (a Q5_K_M model, or e.g. the UD-Q4_K_M mix whose `ffn_down_exps` is Q5_K) goes through the same code.
- Weights are loaded packed (AOS), then split on the host into separate SOA planes `d, dmin, scales(12 B), qh(32 B), qs(128 B)` and re-uploaded (`split_q5k_to_soa`, `weights.rs`). `qh` is copied verbatim; no pre-shuffle (`weights.rs`).
- Dense tensors (GDN projections, FA q/k/v/output, dense MLP, shared experts, LM head) become `KQuantSoa::Q5K` (`weights.rs`); routed MoE experts become `Q5kSoaExperts` for gate, up and down (`weights.rs`, populated).
- Decode, verify and prefill all have Q5_K kernels; there is no dequantize-to-bf16-at-load path.
- Not supported for Q5_K: routed gate/up of a model with SSD offload must be Q4_K or Q5_K (others error, `weights.rs`); the CPU-expert path takes gate/up Q4_K only (down Q5_K or Q6_K).

## 2. Scope

| Tensor class | Q5_K handling | Where |
|---|---|---|
| GDN `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_out` | `convert_kquant` -> `KQuantSoa::Q5K` | `weights.rs` |
| FA `attn_q`, `attn_k`, `attn_v`, `attn_output` | same | `weights.rs` |
| dense MLP gate / up / down | same | `weights.rs` |
| shared experts (gate/up share `shexp_dtype`, down has its own) | same | `weights.rs` |
| LM head (`output`) | same when dtype is a K-quant | `weights.rs` |
| routed experts gate / up / down | `Q5kSoaExperts::convert_moe_q5k_to_soa` (5 planes) | `weights.rs` |
| offloaded routed experts (SSD / host pool) | stored as SOA planes, read back via `from_prefetched_soa` | `expert_ssd_store.rs`, `weights.rs` |

`convert_kquant` accepts only dtypes 12, 13, 14 and errors on anything else (`weights.rs`); the same conversion exists for the offload/warm-start load path as `soa_convert_kquant` (`weights.rs`), and for warm-start MoE at `weights.rs`.

## 3. Mechanism

### 3.1 Block layout

176 bytes = `[d:fp16, dmin:fp16, scales:u8[12], qh:u8[32], qs:u8[128]]` (`weights.rs`, `esimd_moe_batched.cpp`). SOA keeps each plane contiguous per tensor; for MoE experts the planes are concatenated per expert with the strides computed from `nrows * blocks_per_row` (`moe_qwen.rs`). `LAIATH_Q5K_SHUFFLE=1` opts into a qh pre-shuffle in `convert_moe_q5k_to_soa` only (`weights.rs`); the engine default keeps verbatim qh.

### 3.2 Dense matvec by row count M

Dispatch uses the `KQuantSoa::Q5K` planes; the packed AOS pointer is only a fallback.

| Phase / M | Kernel | Site |
|---|---|---|
| m = 1 decode, bf16 in -> f32 out | `laiath_esimd_dequant_matvec_q5_k_soa_bf16in` via the dtype table hook | `kernels.rs` |
| m = 1 decode, bf16 in -> bf16 out (FA output, GDN) | `laiath_esimd_dequant_matvec_q5_k_soa_bf16io` | `kernels.rs` |
| 2 <= m <= 15 (verify, draft) | `laiath_esimd_dequant_matvec_q5_k_soa_bf16in_m` (SOA kernel, hard cap m <= 15) | `utils.rs` (`quant_matvec_bf16in_kq_m`, `utils.rs`) |
| 16 <= m <= 32 | wide DPAS `laiath_esimd_dpas_ggemv_q5_k_m_fp16_lgrf` when `LAIATH_DPAS_GGEMV_M32` and `LAIATH_DPAS_GEMV_M` are not `0`, `nrows >= 1024`, `nrows % 8 == 0`, `ncols % 256 == 0`; else recursive split into <= 15-row SOA calls | `utils.rs` |
| prefill, m > 64 | oneDNN `laiath_onednn_prefill_dense_q5_k_f32in` (also `_q5_k`, `_q5_k_bf16out` variants) unless `LAIATH_PREFILL_M64_ONEDNN=0` or `LAIATH_PREFILL_M64_ONEDNN_Q5K=0`; on non-zero rc falls through | `utils.rs` |
| prefill, m <= 64 or oneDNN skipped | per-token loop of the scalar `laiath_dequant_matvec_q5_k_soa_aosparity` (gate `LAIATH_PREFILL_SOA_KQ` and `LAIATH_PREFILL_SOA_KQ_Q5K`, default on) | `utils.rs` (`quant_matvec_batched_soa_kq`, `utils.rs`) |
| no SOA populated | AOS scalar `laiath_dequant_matvec_q5_k` (the dtype-table `matvec` deliberately uses the scalar kernel, not the ESIMD one) | `kernels.rs`, `utils.rs` |

The code comments give two numerical reasons for these choices. The SOA aosparity kernel is bit-identical to the AOS kernel (`LAIATH_DBG_AOSPARITY=1` compares; the comment reports 0 diff for Q5_K, `utils.rs`). The oneDNN bf16 path observed a small MTP accept-rate drop for Q5_K, hence the per-dtype kill switch (`utils.rs`; not re-measured here).

### 3.3 Routed MoE experts (Qwen)

- Fused decode path: `routed_gate_up_fused_ok` accepts gate and up dtypes in {Q4_0, Q4_K, Q5_K} (`moe_qwen.rs`). The fused C kernel dispatches on `have_q5k_soa` for gate/up (`element_wise_int4.cpp`) and on `down_exp_dtype` (Q4_K / Q5_K / Q6_K) for down; Q5_K down uses a batched SOA kernel (`esimd_moe_batched.cpp`).
- Prefill, `seq_len >= moe_group_gemm_min_seq_len()`, gate and up each Q4_K or Q5_K, `LAIATH_KQUANT_MOE_OPTA` not `0`: `moe_forward_prefill_kquant_hybrid` (`moe_qwen.rs`, gate). Per active expert, token count `nt` above `kquant_opta_min_nt` goes to oneDNN (`laiath_onednn_moe_expert_q5_k_bf16io`), otherwise to chunked GGEMV (`laiath_esimd_ggemv_q5_k_soa_bf16io_chunked`, or the DPAS variant `laiath_esimd_dpas_ggemv_q5_k_chunked_lgrf` only when `LAIATH_DPAS_GGEMV=1`, default off). `kquant_opta_min_nt` defaults to 16 (seq_len <= 1024), 64 with DPAS GGEMV, 32 otherwise; `LAIATH_KQUANT_MOE_OPTA_MIN_NT` overrides (`moe_qwen.rs`). The grouped dequant path uses `laiath_dequant_q5k_to_bf16_grouped` (`moe_qwen.rs`).
- If the hybrid returns an error: with MoE SSD offload and empty routed AOS it errors out; otherwise it logs `kquant MoE Option A fell through` and uses the per-token fused arm (`moe_qwen.rs`).
- The first M-batched fused arm in the same function (`LAIATH_BATCHED_MOE_FUSED_M`) requires all routed dtypes Q4_0 (`moe_qwen.rs`), so it never takes Q5_K. UNVERIFIED: whether the later K-quant M-batched arm (`moe_qwen.rs`) accepts Q5_K layouts; only its Q4_K/Q6_K naming was read.
- Chunked gate/up GGEMV needs gate dtype == up dtype in {Q4_K, Q5_K} and `LAIATH_KQUANT_MOE_CHUNKED` not `0`; chunked down needs down in {Q4_K, Q5_K} with its SOA populated, else per-expert fallback (`moe_qwen.rs`).

### 3.4 Offload and CPU experts

- SSD store / host pool / expert cache keep Q5_K experts as SOA planes in a single record per expert; down dtype varies per layer (`expert_ssd_store.rs`, `expert_cache.rs`).
- CPU experts (`laiath-kernels/cpu/cpu_expert.cpp`): gate/up Q4_K only, down Q5_K (`T_Q5K = 13`) or Q6_K; any other down dtype returns -3 (`cpu_expert.cpp`; header `cpu_expert.h`).

## 4. Interactions

- Models seen in the code comments: Qwen3.6-35B-A3B Q5_K_M has gate/up Q5_K on every layer and, on 3 layers, a Q8_0 routed down instead of Q6_K (`weights.rs`, comments only; the GGUF itself was not inspected here).
- Gemma 4: the oneDNN prefill prewarm treats dtypes 12, 13, 14 as plain bf16 weights (`lib.rs`). UNVERIFIED: end-to-end Q5_K on Gemma 4.
- DFlash2 wide-m batching depends on the Q5_K wide-DPAS arm (`utils.rs`, `dflash.rs`).

## 5. Config

| Env var | Default | Effect |
|---|---|---|
| `LAIATH_PREFILL_M64_ONEDNN`, `LAIATH_PREFILL_M64_ONEDNN_Q5K` | on | oneDNN dense prefill for m > 64 |
| `LAIATH_PREFILL_SOA_KQ`, `LAIATH_PREFILL_SOA_KQ_Q5K` | on | scalar SOA aosparity prefill loop |
| `LAIATH_DPAS_GGEMV_M32`, `LAIATH_DPAS_GEMV_M` | on | wide DPAS m-batched dense GEMV (m 16..32) |
| `LAIATH_DPAS_GGEMV` | off (`=1` enables) | DPAS chunked GGEMV in MoE prefill |
| `LAIATH_KQUANT_MOE_OPTA`, `LAIATH_KQUANT_MOE_OPTA_MIN_NT` | on / see 3.3 | K-quant MoE prefill hybrid |
| `LAIATH_Q5K_SHUFFLE` | off | qh pre-shuffle in `convert_moe_q5k_to_soa` |
| `LAIATH_DBG_DISPATCH`, `LAIATH_DBG_AOSPARITY` | off | dispatch log; SOA-vs-AOS compare |

## 6. Limits

- The qh pre-shuffle is not consumed by the default kernels (`weights.rs`).
- Gate/up of routed experts must be Q4_0, Q4_K or Q5_K for the fused and hybrid paths; mixed other dtypes use the per-expert fallback.
- No CI case named for Q5_K_M exists in `workloads/ci-profiles/` (only Q4_K_M profiles; `git grep Q5_K` finds no profile). `workloads/ci-profiles/wl_capacity_model.py` lists Q5_K_M as unmeasured.

## 7. Tests

- Kernels: `laiath-kernels/tests/q5k_multi_m_bitexact.rs`, `q4k_q5k_dpas_m_ult.rs`, `q5k_ggemv_dpas_and_scalar_ult.rs`.
- Model level: `laiath-core/tests/pytorch_q5k_fa_output_test.rs`; `moe_qwen.rs` unit tests `routed_gate_up_fused_ok_*` (`moe_qwen.rs`).
- Reference: `laiath/scripts/export_q5k_dequant_reference.py`.
